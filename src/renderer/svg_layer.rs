use super::layer_renderer::{LayerRenderResult, LayerRenderer};
use super::render_tree::RenderLayerInfo;
use super::svg::{
    LayerDebugOverlayProjection, OverlayBounds, OverlayImageInfo, OverlayTableInfo,
    OverlayVposReset, SvgPaintDisposition, SvgRenderer,
};
use crate::error::HwpError;
use crate::paint::replay_order::{ReplayPlanes, ReplaySpan};
use crate::paint::{
    paint_op_replay_plane_with_layer, text_visual_replay_role, validate_text_variant_scope,
    ClipKind, LayerNode, LayerNodeKind, PageLayerTree, PaintOp, PaintReplayPlane,
    TextVisualReplayRole,
};

/// Translates the canonical `PageLayerTree` paint contract into SVG syntax.
///
/// `LayerBuilder` has already decided visibility, output profile, paint variants, and structural
/// clips. This backend owns only SVG serialization: it replays the shared plane order, preserves
/// nested clip scopes, and never reconstructs a `PageRenderTree` that could reinterpret those
/// decisions.
pub struct SvgLayerRenderer {
    renderer: SvgRenderer,
    next_generated_id: u32,
    generated_node_ids: std::collections::HashMap<usize, u32>,
    clip_enabled: bool,
    y_band_cull: Option<(f64, f64)>,
}

fn clip_may_intersect_y_band(
    clip: crate::renderer::render_tree::BoundingBox,
    y_min: f64,
    y_max: f64,
) -> bool {
    if !clip.x.is_finite()
        || !clip.y.is_finite()
        || !clip.width.is_finite()
        || !clip.height.is_finite()
        || clip.width <= 0.0
        || clip.height <= 0.0
    {
        return true;
    }
    let margin = 2.0;
    clip.y + clip.height + margin >= y_min && clip.y - margin <= y_max
}

fn bbox_may_intersect_y_band(
    bbox: crate::renderer::render_tree::BoundingBox,
    y_min: f64,
    y_max: f64,
    extra_pad: f64,
) -> bool {
    if !bbox.x.is_finite()
        || !bbox.y.is_finite()
        || !bbox.width.is_finite()
        || !bbox.height.is_finite()
        || bbox.width <= 0.0
        || bbox.height <= 0.0
    {
        return true;
    }
    let pad = extra_pad.max(6.0);
    bbox.y + bbox.height + pad >= y_min && bbox.y - pad <= y_max
}

fn text_run_has_unbounded_vertical_ink(run: &crate::renderer::render_tree::TextRunNode) -> bool {
    run.rotation.abs() > f64::EPSILON
        || run.is_vertical
        || run.char_overlap.is_some()
        || run.style.outline_type > 0
        || run.style.shadow_type > 0
        || run.style.emboss
        || run.style.engrave
}

fn op_may_intersect_y_band(op: &PaintOp, y_min: f64, y_max: f64) -> bool {
    match op {
        PaintOp::PageBackground { .. } => true,
        PaintOp::TextRun {
            bbox,
            run,
            paint_transform,
            ..
        }
        | PaintOp::CharOverlap {
            bbox,
            run,
            paint_transform,
            ..
        } => {
            if paint_transform.is_some() || text_run_has_unbounded_vertical_ink(run) {
                return true;
            }
            let font_pad = run.style.font_size.max(12.0) * 0.6 + 6.0;
            bbox_may_intersect_y_band(*bbox, y_min, y_max, font_pad)
        }
        PaintOp::TextControlMark { bbox, run, .. }
        | PaintOp::TabLeader { bbox, run, .. }
        | PaintOp::TextDecoration { bbox, run, .. } => {
            if text_run_has_unbounded_vertical_ink(run) {
                return true;
            }
            let font_pad = run.style.font_size.max(12.0) * 0.6 + 6.0;
            bbox_may_intersect_y_band(*bbox, y_min, y_max, font_pad)
        }
        PaintOp::GlyphRun {
            bbox,
            paint_transform,
            ..
        }
        | PaintOp::GlyphOutline {
            bbox,
            paint_transform,
            ..
        } => {
            if paint_transform.is_some() {
                return true;
            }
            bbox_may_intersect_y_band(*bbox, y_min, y_max, 6.0)
        }
        PaintOp::Line { line, .. } => {
            if line.transform.rotation.abs() > f64::EPSILON
                || !line.y1.is_finite()
                || !line.y2.is_finite()
            {
                return true;
            }
            let stroke_pad = line.style.width.max(1.0) + 3.0;
            let min_y = line.y1.min(line.y2);
            let max_y = line.y1.max(line.y2);
            max_y + stroke_pad >= y_min && min_y - stroke_pad <= y_max
        }
        PaintOp::Rectangle { bbox, rect } => {
            if rect.transform.rotation.abs() > f64::EPSILON {
                return true;
            }
            bbox_may_intersect_y_band(*bbox, y_min, y_max, 6.0)
        }
        PaintOp::Ellipse { bbox, ellipse } => {
            if ellipse.transform.rotation.abs() > f64::EPSILON {
                return true;
            }
            bbox_may_intersect_y_band(*bbox, y_min, y_max, 6.0)
        }
        PaintOp::Image { bbox, image, .. } => {
            if image.transform.rotation.abs() > f64::EPSILON {
                return true;
            }
            bbox_may_intersect_y_band(*bbox, y_min, y_max, 6.0)
        }
        PaintOp::Path { bbox, .. }
        | PaintOp::Equation { bbox, .. }
        | PaintOp::FormObject { bbox, .. }
        | PaintOp::Placeholder { bbox, .. }
        | PaintOp::RawSvg { bbox, .. }
        | PaintOp::ControlLabel { bbox, .. }
        | PaintOp::FootnoteMarker { bbox, .. } => bbox_may_intersect_y_band(*bbox, y_min, y_max, 6.0),
    }
}

fn project_debug_overlay(root: &LayerNode) -> LayerDebugOverlayProjection {
    fn extend_paragraph_bounds(
        projection: &mut LayerDebugOverlayProjection,
        section_index: usize,
        para_index: usize,
        bounds: crate::renderer::render_tree::BoundingBox,
    ) {
        let key = section_index * 100000 + para_index;
        let entry = projection
            .paragraph_bounds
            .entry(key)
            .or_insert(OverlayBounds {
                section_index,
                x: bounds.x,
                y: bounds.y,
                width: bounds.width,
                height: bounds.height,
            });
        let min_x = entry.x.min(bounds.x);
        let min_y = entry.y.min(bounds.y);
        let max_x = (entry.x + entry.width).max(bounds.x + bounds.width);
        let max_y = (entry.y + entry.height).max(bounds.y + bounds.height);
        entry.x = min_x;
        entry.y = min_y;
        entry.width = max_x - min_x;
        entry.height = max_y - min_y;
    }

    fn visit(projection: &mut LayerDebugOverlayProjection, node: &LayerNode, skip_depth: u32) {
        match &node.kind {
            LayerNodeKind::Group {
                children,
                group_kind,
                ..
            } => {
                let mut child_skip_depth = skip_depth;
                match group_kind {
                    crate::paint::GroupKind::TextLine(line) if skip_depth == 0 => {
                        if let (Some(para_index), Some(section_index)) =
                            (line.para_index, line.section_index)
                        {
                            if projection.page_section == -1 {
                                projection.page_section = section_index as i32;
                            }
                            if projection.page_section == section_index as i32 {
                                extend_paragraph_bounds(
                                    projection,
                                    section_index,
                                    para_index,
                                    node.bounds,
                                );
                                if let (Some(line_index), Some(vpos)) = (line.line_index, line.vpos)
                                {
                                    if line_index > 0 && vpos == 0 {
                                        projection.vpos_resets.push(OverlayVposReset {
                                            section_index,
                                            para_index,
                                            line_index,
                                            y: node.bounds.y,
                                            x: node.bounds.x,
                                            width: node.bounds.width,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    crate::paint::GroupKind::Table(table) => {
                        if skip_depth == 0 {
                            if let (Some(para_index), Some(control_index)) =
                                (table.para_index, table.control_index)
                            {
                                let section_index = table.section_index.unwrap_or(0);
                                if projection.page_section == -1 {
                                    projection.page_section = section_index as i32;
                                }
                                if projection.page_section == section_index as i32 {
                                    projection.table_bounds.push(OverlayTableInfo {
                                        section_index,
                                        para_index,
                                        control_index,
                                        x: node.bounds.x,
                                        y: node.bounds.y,
                                        width: node.bounds.width,
                                        height: node.bounds.height,
                                        row_count: table.row_count,
                                        col_count: table.col_count,
                                    });
                                    extend_paragraph_bounds(
                                        projection,
                                        section_index,
                                        para_index,
                                        node.bounds,
                                    );
                                }
                            }
                        }
                        child_skip_depth += 1;
                    }
                    crate::paint::GroupKind::Header
                    | crate::paint::GroupKind::Footer
                    | crate::paint::GroupKind::MasterPage
                    | crate::paint::GroupKind::FootnoteArea
                    | crate::paint::GroupKind::TextBox
                    | crate::paint::GroupKind::Group(_) => child_skip_depth += 1,
                    _ => {}
                }
                for child in children {
                    visit(projection, child, child_skip_depth);
                }
            }
            LayerNodeKind::ClipRect { child, .. } | LayerNodeKind::ClipPath { child, .. } => {
                visit(projection, child, skip_depth)
            }
            LayerNodeKind::Leaf { ops } if skip_depth == 0 => {
                for op in ops {
                    if let PaintOp::Image { bbox, image, .. } = op {
                        if let (Some(para_index), Some(control_index)) =
                            (image.para_index, image.control_index)
                        {
                            let section_index = image.section_index.unwrap_or(0);
                            if projection.page_section == -1 {
                                projection.page_section = section_index as i32;
                            }
                            if projection.page_section == section_index as i32 {
                                projection.image_bounds.push(OverlayImageInfo {
                                    section_index,
                                    para_index,
                                    control_index,
                                    x: bbox.x,
                                    y: bbox.y,
                                    width: bbox.width,
                                    height: bbox.height,
                                });
                            }
                        }
                    }
                }
            }
            LayerNodeKind::Leaf { .. } => {}
        }
    }

    let mut projection = LayerDebugOverlayProjection {
        paragraph_bounds: std::collections::HashMap::new(),
        table_bounds: Vec::new(),
        image_bounds: Vec::new(),
        vpos_resets: Vec::new(),
        page_section: -1,
    };
    visit(&mut projection, root, 0);
    projection
}

impl SvgLayerRenderer {
    pub fn new() -> Self {
        Self {
            renderer: SvgRenderer::new(),
            next_generated_id: 1_000_000,
            generated_node_ids: std::collections::HashMap::new(),
            clip_enabled: true,
            y_band_cull: None,
        }
    }

    /// Conservatively cull paint operations outside the vertical logical range
    /// `[y_min, y_max]` (in 96-DPI CSS pixels). `None` renders the full page.
    pub fn set_y_band_cull(&mut self, band: Option<(f64, f64)>) {
        self.y_band_cull = band.filter(|(a, b)| a.is_finite() && b.is_finite() && b >= a);
    }

    pub fn output(&self) -> &str {
        self.renderer.output()
    }

    /// Configures SVG-only serialization such as font embedding. Paint decisions must enter
    /// through `PageLayerTree`, not this escape hatch.
    pub fn inner_mut(&mut self) -> &mut SvgRenderer {
        &mut self.renderer
    }

    pub fn inner(&self) -> &SvgRenderer {
        &self.renderer
    }

    fn active_layer(
        node: &LayerNode,
        inherited_layer: Option<RenderLayerInfo>,
    ) -> Option<RenderLayerInfo> {
        // LayerBuilder publishes master-page provenance and every backend inherits exactly the
        // same metadata. SVG must not synthesize a private replay-plane decision from group kind.
        node.layer.or(inherited_layer)
    }

    fn svg_emits_paint_op(op: &PaintOp) -> bool {
        !matches!(op, PaintOp::GlyphRun { .. } | PaintOp::GlyphOutline { .. })
    }

    fn render_node(
        &mut self,
        node: &LayerNode,
        inherited_layer: Option<RenderLayerInfo>,
        plane: PaintReplayPlane,
        spans: &mut &[ReplaySpan],
    ) -> LayerRenderResult<()> {
        let (planes, span_len) = if let Some((span, rest)) = spans.split_first() {
            if !span.planes.contains(plane) {
                *spans = &spans[usize::from(span.len)..];
                return Ok(());
            }
            *spans = rest;
            (span.planes, usize::from(span.len))
        } else {
            // 색인 상한을 넘긴 노드도 같은 판정으로 직접 읽는다.
            let planes =
                ReplayPlanes::classify(node, inherited_layer, Self::svg_emits_paint_op, None, None);
            if !planes.contains(plane) {
                return Ok(());
            }
            (planes, 0)
        };
        let active_layer = Self::active_layer(node, inherited_layer);
        match &node.kind {
            LayerNodeKind::Group {
                children,
                group_kind,
                ..
            } => {
                let matrix = match group_kind {
                    crate::paint::GroupKind::Group(group) => group.paint_transform,
                    _ => None,
                };
                let saved_cull = if matrix.is_some() {
                    self.y_band_cull.take()
                } else {
                    None
                };
                if let Some(matrix) = matrix {
                    if !matrix.iter().all(|value| value.is_finite()) {
                        self.y_band_cull = saved_cull;
                        return Err(HwpError::RenderError(
                            "invalid PageLayerTree group affine".into(),
                        ));
                    }
                    self.renderer.begin_layer_transform(matrix);
                }
                for child in children {
                    let res = self.render_node(child, active_layer, plane, spans);
                    if res.is_err() {
                        if matrix.is_some() {
                            self.y_band_cull = saved_cull;
                        }
                        return res;
                    }
                }
                if matrix.is_some() {
                    self.renderer.end_layer_transform();
                    self.y_band_cull = saved_cull;
                }
            }
            LayerNodeKind::ClipPath { paths, child } => {
                let id = format!("source-text-clip-{}-{}", self.node_id(node), plane.as_str());
                let out_before = self.renderer.output_len();
                let defs_before = self.renderer.defs_len();
                self.renderer.begin_layer_path_clip(paths, &id);
                let out_after_open = self.renderer.output_len();
                self.render_node(child, active_layer, plane, spans)?;
                if self.y_band_cull.is_some() && self.renderer.output_len() == out_after_open {
                    self.renderer.truncate_output_and_defs(out_before, defs_before);
                } else {
                    for _ in paths {
                        self.renderer.end_layer_clip();
                    }
                }
            }
            LayerNodeKind::ClipRect {
                clip,
                child,
                clip_kind,
            } => {
                if !self.clip_enabled {
                    return self.render_node(child, active_layer, plane, spans);
                }
                if let Some((y_min, y_max)) = self.y_band_cull {
                    if plane != PaintReplayPlane::Background
                        && !clip_may_intersect_y_band(*clip, y_min, y_max)
                    {
                        if span_len > 1 {
                            let skip = (span_len - 1).min(spans.len());
                            *spans = &spans[skip..];
                        }
                        return Ok(());
                    }
                }
                let node_id = self.node_id(node);
                let prefix = match clip_kind {
                    ClipKind::Body => "body",
                    ClipKind::TableCell => "cell",
                    ClipKind::TextBox => "textbox",
                    ClipKind::Generic => "generic",
                    ClipKind::PrintBitmapFill => "print-bitmap-fill",
                };
                // ClipRect의 평면 집합은 이 clip을 상속한 자식의 집합과 같다.
                let clip_id = if planes.multiple() {
                    format!("{prefix}-clip-{node_id}-{}", plane.as_str())
                } else {
                    format!("{prefix}-clip-{node_id}")
                };
                let out_before = self.renderer.output_len();
                let defs_before = self.renderer.defs_len();
                self.renderer.begin_layer_clip(*clip, &clip_id);
                let out_after_open = self.renderer.output_len();
                self.render_node(child, active_layer, plane, spans)?;
                if self.y_band_cull.is_some() && self.renderer.output_len() == out_after_open {
                    self.renderer.truncate_output_and_defs(out_before, defs_before);
                } else {
                    self.renderer.end_layer_clip();
                }
            }
            LayerNodeKind::Leaf { ops } => {
                let cull = if plane == PaintReplayPlane::Background {
                    None
                } else {
                    self.y_band_cull
                };
                for op in ops {
                    if paint_op_replay_plane_with_layer(op, active_layer) != plane {
                        continue;
                    }
                    if text_visual_replay_role(op) == TextVisualReplayRole::SuppressedFallback {
                        // `CharOverlap` is the selected visual for this paint-order slot. Its
                        // paired TextRun is metadata/fallback only and must not paint base glyphs.
                        continue;
                    }
                    if let Some((y_min, y_max)) = cull {
                        if !op_may_intersect_y_band(op, y_min, y_max) {
                            continue;
                        }
                    }
                    match self.renderer.render_layer_paint_op(op, node.source_node_id) {
                        SvgPaintDisposition::Rendered => {}
                        SvgPaintDisposition::UnsupportedTextVariant => {
                            // `validate_text_variant_scope` proves this equivalence group has a
                            // TextRun fallback in the same leaf. SVG chooses it explicitly while
                            // retaining glyph-native variants for capable CanvasKit/Skia backends.
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn node_id(&mut self, node: &LayerNode) -> u32 {
        if let Some(id) = node.source_node_id {
            return id;
        }
        let key = std::ptr::from_ref(node) as usize;
        if let Some(id) = self.generated_node_ids.get(&key) {
            return *id;
        }
        let id = self.next_generated_id;
        self.next_generated_id += 1;
        self.generated_node_ids.insert(key, id);
        id
    }
}

impl Default for SvgLayerRenderer {
    fn default() -> Self {
        Self::new()
    }
}

/// Replays one in-memory layer tree without JSON or legacy render-tree reconstruction.
impl LayerRenderer for SvgLayerRenderer {
    fn render_page(&mut self, tree: &PageLayerTree) -> LayerRenderResult<()> {
        validate_text_variant_scope(tree).map_err(|error| {
            HwpError::RenderError(format!("invalid PageLayerTree text variants: {error}"))
        })?;
        self.next_generated_id = 1_000_000;
        self.generated_node_ids.clear();
        self.clip_enabled = tree.output_options.clip_enabled;
        self.renderer.show_paragraph_marks = tree.output_options.show_paragraph_marks;
        self.renderer.show_control_codes = tree.output_options.show_control_codes;
        self.renderer.debug_overlay = tree.output_options.debug_overlay;
        // Presence in the canonical tree is the visibility decision. The serializer must not
        // apply a second profile gate to missing-picture placeholders.
        self.renderer.show_missing_picture_placeholder = true;
        self.renderer.profile = tree.profile;
        self.renderer
            .begin_layer_page(tree.page_width, tree.page_height);
        if tree.output_options.debug_overlay {
            self.renderer
                .apply_layer_debug_overlay(project_debug_overlay(&tree.root));
        }
        let mut spans = Vec::new();
        let planes = ReplayPlanes::classify(
            &tree.root,
            None,
            Self::svg_emits_paint_op,
            None,
            Some(&mut spans),
        );
        for plane in PaintReplayPlane::ORDERED {
            if planes.contains(plane) {
                self.render_node(&tree.root, None, plane, &mut spans.as_slice())?;
            }
        }
        self.renderer.end_layer_page();
        self.renderer.check_output()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::renderer::render_tree::{BoundingBox, LineNode, ShapeTransform};
    use crate::renderer::{LineStyle, StrokeDash};

    fn make_line_leaf(y: f64) -> LayerNode {
        let bbox = BoundingBox::new(10.0, y, 100.0, 0.0);
        let line = LineNode {
            x1: 10.0,
            y1: y,
            x2: 110.0,
            y2: y,
            style: LineStyle {
                color: 0,
                width: 1.0,
                dash: StrokeDash::Solid,
                double_line: false,
            },
            underpaint_color: None,
            section_index: None,
            para_index: None,
            control_index: None,
            transform: ShapeTransform {
                rotation: 0.0,
                horz_flip: false,
                vert_flip: false,
            },
            cell_index: None,
            cell_para_index: None,
        };
        LayerNode {
            source_node_id: None,
            bounds: bbox,
            layer: None,
            editor_only: false,
            cache_hint: crate::paint::CacheHint::None,
            kind: LayerNodeKind::Leaf {
                ops: vec![PaintOp::Line {
                    bbox,
                    line: Box::new(line),
                }],
            },
        }
    }

    #[test]
    fn y_band_cull_skips_outside_clip_and_keeps_in_band_ops() {
        let near_clip = LayerNode {
            source_node_id: Some(1),
            bounds: BoundingBox::new(0.0, 100.0, 200.0, 40.0),
            layer: None,
            editor_only: false,
            cache_hint: crate::paint::CacheHint::None,
            kind: LayerNodeKind::ClipRect {
                clip: BoundingBox::new(0.0, 100.0, 200.0, 40.0),
                clip_kind: ClipKind::TableCell,
                child: Box::new(make_line_leaf(120.0)),
            },
        };
        let far_clip = LayerNode {
            source_node_id: Some(2),
            bounds: BoundingBox::new(0.0, 800.0, 200.0, 40.0),
            layer: None,
            editor_only: false,
            cache_hint: crate::paint::CacheHint::None,
            kind: LayerNodeKind::ClipRect {
                clip: BoundingBox::new(0.0, 800.0, 200.0, 40.0),
                clip_kind: ClipKind::TableCell,
                child: Box::new(make_line_leaf(820.0)),
            },
        };
        let root = LayerNode {
            source_node_id: None,
            bounds: BoundingBox::new(0.0, 0.0, 794.0, 1123.0),
            layer: None,
            editor_only: false,
            cache_hint: crate::paint::CacheHint::None,
            kind: LayerNodeKind::Group {
                group_kind: crate::paint::GroupKind::Page,
                children: vec![near_clip, far_clip],
            },
        };
        let tree = PageLayerTree::new(794.0, 1123.0, root);
        let mut renderer = SvgLayerRenderer::new();
        renderer.set_y_band_cull(Some((90.0, 160.0)));
        renderer.render_page(&tree).unwrap();
        let svg = renderer.output();
        assert!(svg.contains("cell-clip-1"), "in-band clip must be kept");
        assert!(!svg.contains("cell-clip-2"), "out-of-band clip must be culled");
        assert!(svg.contains("y1=\"120\""), "in-band line must be kept");
        assert!(!svg.contains("y1=\"820\""), "out-of-band line must be culled");
    }
}
