fn rtrace(msg: &str) {
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("sdmc:/3ds/ruffle/render_trace.log")
    {
        let _ = writeln!(f, "{msg}");
        let _ = f.flush();
    }
}

use crate::gpu_commands::{Batch as GpuBatch, Plan as GpuPlan};
use std::cell::RefCell;
use std::collections::HashMap;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use ruffle_render::backend::{
    BitmapCacheEntry, Context3D, Context3DProfile, PixelBenderOutput, PixelBenderTarget,
    RenderBackend, ShapeHandle, ShapeHandleImpl, ViewportDimensions,
};
use crate::downscale;
use ruffle_render::bitmap::{
    BitmapFormat,
    Bitmap, BitmapHandle, BitmapHandleImpl, BitmapSource, PixelRegion, RgbaBufRead, SyncHandle,
};
use ruffle_render::commands::CommandList;
use ruffle_render::error::Error;
use ruffle_render::pixel_bender::{PixelBenderShader, PixelBenderShaderHandle};
use ruffle_render::pixel_bender_support::PixelBenderShaderArgument;
use ruffle_render::quality::StageQuality;
use ruffle_render::shape_utils::DistilledShape;
use ruffle_render::tessellator::{DrawType, Gradient as TessGradient, ShapeTessellator};
use ruffle_render::transform::Transform;
use swf::{Color, GradientInterpolation, GradientSpread};

pub type Cursor = Arc<Mutex<Option<(f32, f32)>>>;

const TOP_W: usize = 400;
const TOP_H: usize = 240;

/// The SWF stage is tessellated in stage pixels, then scaled down to the
/// 400x240 screen (a 500x400 movie ends up at ~0.6x). Lyon's stock 0.1px
/// tolerance is therefore ~0.06px on screen, which is far finer than the
/// ~0.25px used by typical rasterizers. Loosening it trades a little curve
/// smoothness for fewer triangles, which still costs CPU time to expand into
/// the vertex buffer and bandwidth on the PICA200. Overridable with
/// sdmc:/3ds/ruffle/tess.
const DEFAULT_TESSELLATION_SCALE: f32 = 3.0;

fn tessellation_scale() -> f32 {
    std::fs::read_to_string("/3ds/ruffle/tess")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|s| *s >= 0.25 && *s <= 16.0)
        .unwrap_or(DEFAULT_TESSELLATION_SCALE)
}

/// Longest side kept for bitmaps. Override with a number in
/// `sdmc:/3ds/ruffle/texmax` (lower saves memory, higher looks sharper).
fn max_texture_side() -> u32 {
    std::fs::read_to_string("/3ds/ruffle/texmax")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .filter(|v| (64..=1024).contains(v))
        .unwrap_or(512)
}

#[derive(Debug)]
struct FbBitmap {
    /// Logical size, as the SWF sees it.
    width: u32,
    height: u32,
    /// Size of the (possibly downscaled) pixels in `rgba`.
    tex_width: u32,
    tex_height: u32,
    /// Straight (not premultiplied) alpha.
    rgba: Vec<u8>,
    /// Bumped on every change, so GPU copies know when to refresh.
    version: u32,
}

/// The pixels live in the handle, so they are freed when Ruffle drops it.
#[derive(Debug)]
struct FbBitmapHandle {
    id: u32,
    data: RefCell<FbBitmap>,
}

impl BitmapHandleImpl for FbBitmapHandle {}

fn bitmap_of(handle: &BitmapHandle) -> Option<&FbBitmapHandle> {
    (handle.0.as_ref() as &dyn std::any::Any).downcast_ref::<FbBitmapHandle>()
}

#[derive(Clone, Debug)]
struct FbShape {
    draws: Vec<FbDraw>,
}

impl ShapeHandleImpl for FbShape {}

#[derive(Clone, Debug)]
struct FbDraw {
    kind: FbDrawKind,
    vertices: Box<[FbVertex]>,
    indices: Box<[u32]>,
    /// Local-space box of the vertices: min x, min y, max x, max y.
    bounds: [f32; 4],
    mask_index_count: usize,
}

#[derive(Clone, Debug)]
enum FbDrawKind {
    Color,
    /// Bitmap fills, and gradients baked into small textures.
    Bitmap {
        /// Local coordinates -> normalized texture coordinates.
        matrix: [[f32; 3]; 3],
        handle: Option<BitmapHandle>,
        is_smoothed: bool,
        is_repeating: bool,
    },
}

#[derive(Clone, Copy, Debug)]
struct FbVertex {
    x: f32,
    y: f32,
    color: Color,
}

#[derive(Default, Clone)]
struct CommandStats {
    draw_rect: u32,
    draw_line: u32,
    draw_line_rect: u32,
    render_bitmap: u32,
    render_shape: u32,
    render_stage3d: u32,
    alpha_mask: u32,
    blend: u32,
    mask_push: u32,
    mask_activate: u32,
    mask_deactivate: u32,
    mask_pop: u32,
    collect_ms: f64,
    gpu_draw_ms: f64,
    gpu_vertices: u64,
    unsupported: HashMap<String, u32>,
    unsupported_blends: HashMap<String, u32>,
}

impl CommandStats {
    fn bump_unsupported_command(&mut self, name: &str) {
        *self.unsupported.entry(name.to_owned()).or_insert(0) += 1;
    }
}

/// Raw top-screen framebuffer snapshot. All fields come from libctru after
/// format/double-buffer configuration, never from hard-coded assumptions.
#[derive(Clone, Copy)]
pub struct TopFb {
    pub ptr: *mut u8,
    pub width: usize,
    pub height: usize,
    pub stride_bytes: usize,
    pub bpp: usize,
    pub format: ctru_sys::GSPGPU_FramebufferFormat,
}

impl TopFb {
    pub unsafe fn as_mut_slice(self) -> &'static mut [u8] {
        let len = self.stride_bytes.saturating_mul(self.height);
        if self.ptr.is_null() || len == 0 {
            return &mut [];
        }
        unsafe { std::slice::from_raw_parts_mut(self.ptr, len) }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuVertex {
    x: f32,
    y: f32,
    r: u8,
    g: u8,
    b: u8,
    a: u8,
    u: f32,
    v: f32,
}

impl From<RasterVertex> for GpuVertex {
    fn from(v: RasterVertex) -> Self {
        Self {
            x: v.x,
            y: v.y,
            r: v.color.r,
            g: v.color.g,
            b: v.color.b,
            a: v.color.a,
            u: 0.0,
            v: 0.0,
        }
    }
}

unsafe extern "C" {
    fn ruffle_gpu_init() -> bool;
    fn ruffle_gpu_draw(
        vertices: *const GpuVertex,
        count: u32,
        clear: u32,
        batches: *const GpuBatch,
        batch_count: u32,
    ) -> bool;
    fn ruffle_gpu_texture(id: u32, pixels: *const u8, width: u32, height: u32) -> bool;
    fn ruffle_gpu_invalidate_texture(id: u32);
    fn ruffle_gpu_delete_texture(id: u32);
    fn ruffle_gpu_exit();
    fn ruffle_gpu_sync();
}

const MAX_GPU_TEXTURES: usize = 256;

struct CachedGpuTexture {
    handle: u32,
    transform: swf::ColorTransform,
    version: u32,
    last_frame: u32,
}

pub struct FramebufferRenderer {
    dimensions: ViewportDimensions,
    gpu: bool,
    gpu_vertices: Vec<GpuVertex>,
    gpu_plan: GpuPlan,
    /// Slot `i` is GPU texture id `i + 1`.
    gpu_texture_cache: RefCell<Vec<Option<CachedGpuTexture>>>,
    gpu_texture_pressure: std::cell::Cell<bool>,
    frame_number: u32,
    /// Off-screen target of the CPU renderer, so half-drawn frames never show.
    back_buffer: Vec<u8>,
    gradients: HashMap<String, BitmapHandle>,
    gpu_frame_logged: bool,
    gpu_last_frame: bool,
    fallback_logged: bool,
    tessellator: ShapeTessellator,
    max_texture_side: u32,
    next_bitmap_id: u32,
    cursor: Cursor,
    presents: Arc<AtomicU32>,
    frame_stats: CommandStats,
    summary_stats: CommandStats,
    frames_in_window: u32,
    summary_timer: std::time::Instant,
}

impl FramebufferRenderer {
    pub fn new(dimensions: ViewportDimensions, cursor: Cursor, presents: Arc<AtomicU32>) -> Self {
        // The GPU path hangs on real Old 3DS hardware, so it is opt-in.
        let gpu =
            std::path::Path::new("/3ds/ruffle/gpu").exists() && unsafe { ruffle_gpu_init() };
        crate::rlog!(
            "renderer: Citro3D vector acceleration {}",
            if gpu { "ready" } else { "disabled/unavailable" }
        );
        Self {
            dimensions,
            gpu,
            gpu_vertices: Vec::new(),
            gpu_plan: GpuPlan::default(),
            gpu_texture_cache: RefCell::new((0..MAX_GPU_TEXTURES).map(|_| None).collect()),
            gpu_texture_pressure: Default::default(),
            frame_number: 0,
            back_buffer: Vec::new(),
            gradients: HashMap::new(),
            gpu_frame_logged: false,
            gpu_last_frame: false,
            fallback_logged: false,
            tessellator: ShapeTessellator::new().with_tolerance_scale(tessellation_scale()),
            max_texture_side: max_texture_side(),
            next_bitmap_id: 1,
            cursor,
            presents,
            frame_stats: CommandStats::default(),
            summary_stats: CommandStats::default(),
            frames_in_window: 0,
            summary_timer: std::time::Instant::now(),
        }
    }

    fn alloc_bitmap(&mut self, bitmap: FbBitmap) -> BitmapHandle {
        let id = self.next_bitmap_id;
        self.next_bitmap_id += 1;
        BitmapHandle(Arc::new(FbBitmapHandle {
            id,
            data: RefCell::new(bitmap),
        }))
    }

    /// Release GPU textures that have not been drawn lately.
    fn trim_gpu_textures(&mut self) {
        let pressure = self.gpu_texture_pressure.replace(false);
        let mut cache = self.gpu_texture_cache.borrow_mut();
        let used = cache.iter().filter(|slot| slot.is_some()).count();
        if !pressure && used <= 64 {
            return;
        }
        let max_age = if pressure { 1 } else { 90 };
        for (index, slot) in cache.iter_mut().enumerate() {
            if slot
                .as_ref()
                .is_some_and(|t| self.frame_number.wrapping_sub(t.last_frame) > max_age)
            {
                *slot = None;
                // SAFETY: the C side drains the GPU before freeing.
                unsafe { ruffle_gpu_delete_texture(index as u32 + 1) };
            }
        }
    }

    /// Bake a gradient into a small texture. Returns the handle and the factor
    /// to apply to the horizontal texture coordinate.
    fn gradient_texture(&mut self, gradient: &TessGradient) -> (BitmapHandle, f32) {
        use ruffle_render::shape_utils::GradientType;
        let linear = gradient.gradient_type == GradientType::Linear;
        let mirrored = linear && gradient.repeat_mode == GradientSpread::Reflect;
        let factor = if mirrored { 0.5 } else { 1.0 };
        let key = format!("{gradient:?}");
        if let Some(handle) = self.gradients.get(&key) {
            return (handle.clone(), factor);
        }
        let (width, height) = if linear { (128u32, 1u32) } else { (64, 64) };
        let focal = gradient.focal_point.to_f32().clamp(-0.98, 0.98);
        let mut rgba = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let u = (x as f32 + 0.5) / width as f32;
                let v = (y as f32 + 0.5) / height as f32;
                let mut t = match gradient.gradient_type {
                    GradientType::Linear if mirrored => 1.0 - (1.0 - u * 2.0).abs(),
                    GradientType::Linear => u,
                    GradientType::Radial => (u * 2.0 - 1.0).hypot(v * 2.0 - 1.0),
                    GradientType::Focal => {
                        let (dx, dy) = (focal - (u * 2.0 - 1.0), -(v * 2.0 - 1.0));
                        let length = dx.hypot(dy).max(0.0001);
                        let (dx, dy) = (dx / length, dy / length);
                        length / ((1.0 - focal * focal * dy * dy).sqrt() + focal * dx)
                    }
                };
                if !linear {
                    t = match gradient.repeat_mode {
                        GradientSpread::Pad => t,
                        GradientSpread::Repeat => t.fract(),
                        GradientSpread::Reflect => 1.0 - (1.0 - t % 2.0).abs(),
                    };
                }
                rgba.extend_from_slice(&gradient_color(gradient, t.clamp(0.0, 1.0) * 255.0));
            }
        }
        let handle = self.alloc_bitmap(FbBitmap {
            width,
            height,
            tex_width: width,
            tex_height: height,
            rgba,
            version: 0,
        });
        if self.gradients.len() >= 160 {
            self.gradients.clear();
        }
        self.gradients.insert(key, handle.clone());
        (handle, factor)
    }
}

fn gradient_color(gradient: &TessGradient, position: f32) -> [u8; 4] {
    let records = &gradient.records;
    let Some(first) = records.first() else {
        return [0; 4];
    };
    let mut previous = first;
    for record in records {
        if position <= f32::from(record.ratio) {
            let span = f32::from(record.ratio) - f32::from(previous.ratio);
            let k = if span > 0.0 {
                ((position - f32::from(previous.ratio)) / span).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let mix = |a: u8, b: u8| (f32::from(a) + (f32::from(b) - f32::from(a)) * k) as u8;
            let (a, b) = (previous.color, record.color);
            return [mix(a.r, b.r), mix(a.g, b.g), mix(a.b, b.b), mix(a.a, b.a)];
        }
        previous = record;
    }
    let c = previous.color;
    [c.r, c.g, c.b, c.a]
}

/// Plain fades and tints run on the GPU through the vertex color. Only
/// transforms that add or brighten need their own copy of the texture.
fn split_color_transform(cx: &swf::ColorTransform) -> (Color, swf::ColorTransform) {
    let multiply = cx.mult_rgba_normalized();
    let simple = cx.r_add == 0
        && cx.g_add == 0
        && cx.b_add == 0
        && cx.a_add == 0
        && multiply.iter().all(|m| (0.0..=1.0).contains(m));
    if simple {
        let byte = |v: f32| (v * 255.0).round() as u8;
        let color = Color {
            r: byte(multiply[0]),
            g: byte(multiply[1]),
            b: byte(multiply[2]),
            a: byte(multiply[3]),
        };
        (color, swf::ColorTransform::IDENTITY)
    } else {
        (Color::WHITE, *cx)
    }
}

impl Drop for FramebufferRenderer {
    fn drop(&mut self) {
        if self.gpu {
            unsafe {
                ruffle_gpu_exit();
            }
        }
    }
}

/// Returns the GPU texture id and sampler flags.
fn gpu_texture(
    renderer: &FramebufferRenderer,
    handle: &BitmapHandle,
    cx: &swf::ColorTransform,
    smooth: bool,
    repeat: bool,
) -> Option<(u32, u32)> {
    let bitmap = bitmap_of(handle)?;
    let data = bitmap.data.borrow();
    if data.width == 0 || data.height == 0 || data.tex_width > 1024 || data.tex_height > 1024 {
        return None;
    }
    let mut cache = renderer.gpu_texture_cache.borrow_mut();
    let found = cache.iter().position(|slot| {
        slot.as_ref()
            .is_some_and(|t| t.handle == bitmap.id && t.transform == *cx)
    });
    let index = match found {
        Some(index) => index,
        None => match cache.iter().position(Option::is_none) {
            Some(index) => index,
            None => {
                renderer.gpu_texture_pressure.set(true);
                return None;
            }
        },
    };
    let id = index as u32 + 1;
    let fresh = cache[index]
        .as_ref()
        .is_some_and(|t| t.handle == bitmap.id && t.version == data.version);
    if !fresh {
        // SAFETY: the id is in range and `pixels` holds tex_width * tex_height RGBA.
        unsafe { ruffle_gpu_invalidate_texture(id) };
        let converted;
        let pixels = if *cx == swf::ColorTransform::IDENTITY {
            data.rgba.as_slice()
        } else {
            let add = [
                cx.r_add as f32,
                cx.g_add as f32,
                cx.b_add as f32,
                cx.a_add as f32,
            ];
            converted =
                crate::texture_pixels::transform(&data.rgba, cx.mult_rgba_normalized(), add);
            &converted
        };
        if !unsafe { ruffle_gpu_texture(id, pixels.as_ptr(), data.tex_width, data.tex_height) } {
            renderer.gpu_texture_pressure.set(true);
            cache[index] = None;
            return None;
        }
    }
    cache[index] = Some(CachedGpuTexture {
        handle: bitmap.id,
        transform: *cx,
        version: data.version,
        last_frame: renderer.frame_number,
    });
    Some((id, u32::from(smooth) | (u32::from(repeat) << 1)))
}

fn collect_gpu_commands(
    commands: &CommandList,
    parent: &Transform,
    output: &mut Vec<GpuVertex>,
    stats: &mut CommandStats,
    plan: &mut GpuPlan,
    renderer: &FramebufferRenderer,
) -> bool {
    use ruffle_render::commands::{Command, RenderBlendMode};
    for command in &commands.commands {
        match command {
            Command::RenderShape { shape, transform } => {
                stats.render_shape += 1;
                let Some(shape) =
                    (shape.0.as_ref() as &dyn std::any::Any).downcast_ref::<FbShape>()
                else {
                    return false;
                };
                let transform = compose_transform(parent, transform);
                // The affine runs on the PICA200; vertices stay in local space.
                plan.set_transform(matrix_of(&transform.matrix), output.len());
                let ct = &transform.color_transform;
                let color_identity = *ct == Default::default();
                for draw in &shape.draws {
                    let texture = match &draw.kind {
                        FbDrawKind::Bitmap {
                            matrix,
                            handle,
                            is_smoothed,
                            is_repeating,
                        } => {
                            let Some(handle) = handle else {
                                continue;
                            };
                            let (color, texture_cx) = split_color_transform(ct);
                            let Some((id, flags)) = gpu_texture(
                                renderer,
                                handle,
                                &texture_cx,
                                *is_smoothed,
                                *is_repeating,
                            ) else {
                                stats.bump_unsupported_command("GPU texture unsupported");
                                return false;
                            };
                            if !plan.texture(id, flags, output.len()) {
                                return false;
                            }
                            Some((matrix, color))
                        }
                        FbDrawKind::Color => {
                            if !plan.texture(0, 0, output.len()) {
                                return false;
                            }
                            None
                        }
                    };
                    let indices = if plan.writing_mask {
                        &draw.indices[..draw.mask_index_count.min(draw.indices.len())]
                    } else {
                        &draw.indices[..]
                    };
                    if output.len() + indices.len() > crate::gpu_commands::MAX_VERTICES {
                        stats.bump_unsupported_command("GPU vertex limit");
                        return false;
                    }
                    stats.gpu_vertices += indices.len() as u64;
                    output.reserve(indices.len());
                    for &index in indices {
                        let Some(src) = draw.vertices.get(index as usize) else {
                            return false;
                        };
                        let (color, u, v) = match texture {
                            Some((m, color)) => (
                                color,
                                m[0][0] * src.x + m[1][0] * src.y + m[2][0],
                                1.0 - (m[0][1] * src.x + m[1][1] * src.y + m[2][1]),
                            ),
                            None if color_identity => (src.color, 0.0, 0.0),
                            None => (apply_color_transform(src.color, ct), 0.0, 0.0),
                        };
                        output.push(GpuVertex {
                            x: src.x,
                            y: src.y,
                            r: color.r,
                            g: color.g,
                            b: color.b,
                            a: color.a,
                            u,
                            v,
                        });
                    }
                }
            }
            Command::RenderBitmap {
                bitmap,
                transform,
                smoothing,
                ..
            } => {
                stats.render_bitmap += 1;
                let transform = compose_transform(parent, transform);
                let (color, texture_cx) = split_color_transform(&transform.color_transform);
                let Some((id, flags)) =
                    gpu_texture(renderer, bitmap, &texture_cx, *smoothing, false)
                else {
                    return false;
                };
                let Some(handle) = bitmap_of(bitmap) else {
                    return false;
                };
                let (width, height) = {
                    let data = handle.data.borrow();
                    (data.width as f32, data.height as f32)
                };
                if !plan.texture(id, flags, output.len()) {
                    return false;
                }
                plan.set_transform(matrix_of(&transform.matrix), output.len());
                for (u, v) in [(0., 0.), (1., 0.), (1., 1.), (0., 0.), (1., 1.), (0., 1.)] {
                    let mut vertex: GpuVertex = RasterVertex {
                        x: u * width,
                        y: v * height,
                        color,
                    }
                    .into();
                    vertex.u = u;
                    vertex.v = 1.0 - v;
                    output.push(vertex);
                }
            }
            Command::DrawRect { color, matrix } => {
                stats.draw_rect += 1;
                if !plan.texture(0, 0, output.len()) {
                    return false;
                }
                let transform = compose_transform(
                    parent,
                    &Transform {
                        matrix: *matrix,
                        ..Default::default()
                    },
                );
                let color = apply_color_transform(*color, &transform.color_transform);
                plan.set_transform(matrix_of(&transform.matrix), output.len());
                for (x, y) in [(0., 0.), (1., 0.), (1., 1.), (0., 0.), (1., 1.), (0., 1.)] {
                    output.push(RasterVertex { x, y, color }.into());
                }
            }
            Command::Blend(nested, _) => {
                stats.blend += 1;
                if !collect_gpu_commands(nested, parent, output, stats, plan, renderer) {
                    return false;
                }
            }
            Command::RenderAlphaMask {
                maskee_commands,
                mask_commands,
            } => {
                stats.alpha_mask += 1;
                if !collect_gpu_commands(mask_commands, parent, output, stats, plan, renderer)
                    || !collect_gpu_commands(maskee_commands, parent, output, stats, plan, renderer)
                {
                    return false;
                }
            }
            Command::DrawLine { .. } | Command::DrawLineRect { .. } => {
                stats.draw_line += 1;
            }
            Command::PushMask => {
                stats.mask_push += 1;
                if !plan.mask(1, output.len()) {
                    return false;
                }
            }
            Command::ActivateMask => {
                stats.mask_activate += 1;
                if !plan.mask(2, output.len()) {
                    return false;
                }
            }
            Command::DeactivateMask => {
                stats.mask_deactivate += 1;
                if !plan.mask(3, output.len()) {
                    return false;
                }
            }
            Command::PopMask => {
                stats.mask_pop += 1;
                if !plan.mask(4, output.len()) {
                    return false;
                }
            }
            _ => {
                stats.bump_unsupported_command("GPU unsupported command");
                return false;
            }
        }
    }
    output.len() <= crate::gpu_commands::MAX_VERTICES
}

impl RenderBackend for FramebufferRenderer {
    fn viewport_dimensions(&self) -> ViewportDimensions {
        self.dimensions
    }

    fn set_viewport_dimensions(&mut self, dimensions: ViewportDimensions) {
        self.dimensions = dimensions;
    }

    fn register_shape(
        &mut self,
        shape: DistilledShape,
        bitmap_source: &dyn BitmapSource,
    ) -> ShapeHandle {
        let mesh = self.tessellator.tessellate_shape(shape, bitmap_source);
        let mut draws = Vec::new();
        for draw in mesh.draws {
            if draw.indices.len() < 3 {
                continue;
            }
            let kind = match draw.draw_type {
                DrawType::Color => FbDrawKind::Color,
                DrawType::Gradient { mut matrix, gradient } => {
                    let Some(gradient) = mesh.gradients.get(gradient) else {
                        continue;
                    };
                    let (handle, factor) = self.gradient_texture(gradient);
                    for column in &mut matrix {
                        column[0] *= factor;
                    }
                    FbDrawKind::Bitmap {
                        matrix,
                        handle: Some(handle),
                        is_smoothed: true,
                        is_repeating: gradient.repeat_mode != GradientSpread::Pad
                            && gradient.gradient_type
                                == ruffle_render::shape_utils::GradientType::Linear,
                    }
                }
                DrawType::Bitmap(bitmap) => {
                    let handle = bitmap_source.bitmap_handle(bitmap.bitmap_id, self);
                    FbDrawKind::Bitmap {
                        matrix: bitmap.matrix,
                        handle,
                        is_smoothed: bitmap.is_smoothed,
                        is_repeating: bitmap.is_repeating,
                    }
                }
            };
            let bounds = draw.vertices.iter().fold(
                [f32::MAX, f32::MAX, f32::MIN, f32::MIN],
                |b, v| [b[0].min(v.x), b[1].min(v.y), b[2].max(v.x), b[3].max(v.y)],
            );
            draws.push(FbDraw {
                kind,
                bounds,
                vertices: draw
                    .vertices
                    .into_iter()
                    .map(|v| FbVertex {
                        x: v.x,
                        y: v.y,
                        color: v.color,
                    })
                    .collect(),
                mask_index_count: draw.mask_index_count as usize,
                indices: draw.indices.into_boxed_slice(),
            });
        }
        ShapeHandle(Arc::new(FbShape { draws }))
    }

    fn render_offscreen(
        &mut self,
        _handle: BitmapHandle,
        _commands: CommandList,
        _quality: StageQuality,
        _bounds: PixelRegion,
    ) -> Option<Box<dyn SyncHandle>> {
        self.frame_stats
            .bump_unsupported_command("render_offscreen");
        None
    }

    fn submit_frame(
        &mut self,
        clear: Color,
        commands: CommandList,
        _cache_entries: Vec<BitmapCacheEntry>,
    ) {
        self.frame_stats = CommandStats::default();
        self.frame_number = self.frame_number.wrapping_add(1);
        if self.gpu {
            self.trim_gpu_textures();
        }
        let collect_start = std::time::Instant::now();
        let mut vertices = std::mem::take(&mut self.gpu_vertices);
        vertices.clear();
        let mut gpu_stats = CommandStats::default();
        let mut plan = std::mem::take(&mut self.gpu_plan);
        plan.reset();
        let eligible = self.gpu
            && collect_gpu_commands(
                &commands,
                &Transform::default(),
                &mut vertices,
                &mut gpu_stats,
                &mut plan,
                self,
            )
            && plan.balanced();
        if eligible {
            plan.texture(0, 0, vertices.len());
            if let Some((x, y)) = self.cursor.lock().ok().and_then(|g| *g) {
                // Cursor spans are already in screen space, so draw them with
                // an identity model matrix rather than the last shape's.
                plan.set_transform(crate::gpu_commands::IDENTITY, vertices.len());
                cursor_spans(x, y, |x, y, w, color| {
                    let v = |x, y| RasterVertex { x, y, color }.into();
                    vertices.extend_from_slice(&[
                        v(x, y),
                        v(x + w, y),
                        v(x + w, y + 1.0),
                        v(x, y),
                        v(x + w, y + 1.0),
                        v(x, y + 1.0),
                    ]);
                });
            }
        }
        let collect_ms = collect_start.elapsed().as_secs_f64() * 1000.0;
        let clear_rgba = (clear.r as u32) << 24
            | (clear.g as u32) << 16
            | (clear.b as u32) << 8
            | clear.a as u32;
        let draw_start = std::time::Instant::now();
        let accelerated = eligible
            && plan.finish(vertices.len())
            && unsafe {
                ruffle_gpu_draw(
                    vertices.as_ptr(),
                    vertices.len() as u32,
                    clear_rgba,
                    plan.batches.as_ptr(),
                    plan.batches.len() as u32,
                )
            };
        let draw_ms = draw_start.elapsed().as_secs_f64() * 1000.0;
        self.gpu_plan = plan;
        self.gpu_vertices = vertices;
        if accelerated {
            self.gpu_last_frame = true;
            if !self.gpu_frame_logged {
                crate::rlog!(
                    "renderer: GPU vector frame, {} vertices",
                    self.gpu_vertices.len()
                );
                self.gpu_frame_logged = true;
            }
            self.frame_stats = gpu_stats;
            self.frame_stats.collect_ms += collect_ms;
            self.frame_stats.gpu_draw_ms += draw_ms;
            self.presents.fetch_add(1, Ordering::Relaxed);
            self.frames_in_window += 1;
            self.merge_stats();
            self.maybe_log_summary();
            return;
        }
        self.frame_stats.collect_ms += collect_ms;
        self.frame_stats.gpu_draw_ms += draw_ms;
        if self.gpu_last_frame {
            crate::rlog!("renderer: GPU-to-software wait begin");
            unsafe {
                ruffle_gpu_sync();
            }
            crate::rlog!("renderer: GPU-to-software wait end");
            self.gpu_last_frame = false;
        }
        if self.gpu && !self.fallback_logged {
            crate::rlog!(
                "renderer: software fallback eligible={} vertices={} batches={} balanced={} reasons={:?}",
                eligible,
                self.gpu_vertices.len(),
                self.gpu_plan.batches.len(),
                self.gpu_plan.balanced(),
                gpu_stats.unsupported
            );
            self.fallback_logged = true;
        }
        let Some(fb) = top_framebuffer() else {
            return;
        };
        let mut back = std::mem::take(&mut self.back_buffer);
        back.resize(fb.stride_bytes * fb.height, 0);
        let target = TopFb {
            ptr: back.as_mut_ptr(),
            ..fb
        };
        clear_framebuffer(target, &mut back, clear);
        self.execute_commands(target, &mut back, &commands, &Transform::default());
        if let Some((x, y)) = self.cursor.lock().ok().and_then(|g| *g) {
            draw_cursor(target, &mut back, x as i32, y as i32);
        }
        // SAFETY: both buffers cover the whole top framebuffer.
        unsafe {
            let buf = fb.as_mut_slice();
            buf.copy_from_slice(&back);
            let _ = ctru_sys::GSPGPU_FlushDataCache(buf.as_ptr() as *mut _, buf.len() as u32);
            ctru_sys::gfxScreenSwapBuffers(ctru_sys::GFX_TOP, false);
        }
        self.back_buffer = back;
        self.presents.fetch_add(1, Ordering::Relaxed);
        self.frames_in_window += 1;
        self.merge_stats();
        self.maybe_log_summary();
    }

    fn create_empty_texture(
        &mut self,
        width: NonZeroU32,
        height: NonZeroU32,
    ) -> Result<BitmapHandle, Error> {
        let w = width.get();
        let h = height.get();
        if w > 4096 || h > 4096 {
            crate::rlog!("renderer: rejected huge texture {}x{}", w, h);
            return Err(Error::Unimplemented("Texture too large for 3DS".into()));
        }
        let (tw, th) = downscale::target_size(w, h, self.max_texture_side);
        let mut rgba = Vec::new();
        let bytes = (tw as usize).saturating_mul(th as usize).saturating_mul(4);
        if rgba.try_reserve_exact(bytes).is_err() {
            crate::rlog!("renderer: OOM prevented on texture {}x{}", w, h);
            return Err(Error::Unimplemented("Out of 3DS FCRAM".into()));
        }
        rgba.resize(bytes, 0);
        Ok(self.alloc_bitmap(FbBitmap {
            width: w,
            height: h,
            tex_width: tw,
            tex_height: th,
            rgba,
            version: 0,
        }))
    }

    fn register_bitmap(&mut self, bitmap: Bitmap<'_>) -> Result<BitmapHandle, Error> {
        let bitmap = shrink_bitmap(bitmap, self.max_texture_side)?;
        Ok(self.alloc_bitmap(bitmap))
    }

    fn update_texture(
        &mut self,
        handle: &BitmapHandle,
        bitmap: Bitmap<'_>,
        _region: PixelRegion,
    ) -> Result<(), Error> {
        let Some(target) = bitmap_of(handle) else {
            return Err(Error::Unimplemented("Unknown bitmap handle".into()));
        };
        // `bitmap` holds the whole image, so rebuild the downscaled copy.
        let mut new = shrink_bitmap(bitmap, self.max_texture_side)?;
        let mut data = target.data.borrow_mut();
        new.version = data.version.wrapping_add(1);
        *data = new;
        Ok(())
    }

    fn create_context3d(
        &mut self,
        _profile: Context3DProfile,
    ) -> Result<Box<dyn Context3D>, Error> {
        Err(Error::Unimplemented("createContext3D".into()))
    }

    fn debug_info(&self) -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed("3DS Software Framebuffer (CPU, diagnostic)")
    }

    fn name(&self) -> &'static str {
        "3ds-framebuffer"
    }

    fn set_quality(&mut self, _quality: StageQuality) {}

    fn compile_pixelbender_shader(
        &mut self,
        _shader: PixelBenderShader,
    ) -> Result<PixelBenderShaderHandle, Error> {
        Err(Error::Unimplemented("PixelBender".into()))
    }

    fn run_pixelbender_shader(
        &mut self,
        _shader: PixelBenderShaderHandle,
        _arguments: &[PixelBenderShaderArgument<'_>],
        _target: &PixelBenderTarget,
    ) -> Result<PixelBenderOutput, Error> {
        Err(Error::Unimplemented("PixelBender".into()))
    }

    fn resolve_sync_handle(
        &mut self,
        _handle: Box<dyn SyncHandle>,
        _with_rgba: RgbaBufRead,
    ) -> Result<(), Error> {
        Err(Error::Unimplemented("SyncHandle".into()))
    }
}

impl FramebufferRenderer {
    fn execute_commands(
        &mut self,
        fb_info: TopFb,
        fb: &mut [u8],
        commands: &CommandList,
        parent: &Transform,
    ) {
        for command in &commands.commands {
            match command {
                ruffle_render::commands::Command::DrawRect { color, matrix } => {
                    self.frame_stats.draw_rect += 1;
                    draw_unit_rect(fb_info, fb, *color, matrix, parent);
                }
                ruffle_render::commands::Command::DrawLine { .. } => {
                    self.frame_stats.draw_line += 1;
                    self.frame_stats.bump_unsupported_command("DrawLine");
                }
                ruffle_render::commands::Command::DrawLineRect { .. } => {
                    self.frame_stats.draw_line_rect += 1;
                    self.frame_stats.bump_unsupported_command("DrawLineRect");
                }
                ruffle_render::commands::Command::RenderBitmap {
                    bitmap,
                    transform,
                    smoothing,
                    ..
                } => {
                    self.frame_stats.render_bitmap += 1;
                    let combined = compose_transform(parent, transform);
                    if let Some(bmp) = bitmap_of(bitmap) {
                        let data = bmp.data.borrow();
                        draw_bitmap(fb_info, fb, &data, &combined);
                    } else {
                        self.frame_stats
                            .bump_unsupported_command("RenderBitmap(missing)");
                    }
                }
                ruffle_render::commands::Command::RenderStage3D { .. } => {
                    self.frame_stats.render_stage3d += 1;
                    self.frame_stats.bump_unsupported_command("RenderStage3D");
                }
                ruffle_render::commands::Command::RenderShape { shape, transform } => {
                    self.frame_stats.render_shape += 1;
                    let combined = compose_transform(parent, transform);
                    let downcast = shape.0.clone();
                    if let Some(shape) =
                        (downcast.as_ref() as &dyn std::any::Any).downcast_ref::<FbShape>()
                    {
                        draw_shape(fb_info, fb, shape, &combined);
                    } else {
                        self.frame_stats
                            .bump_unsupported_command("RenderShape(downcast)");
                    }
                }
                ruffle_render::commands::Command::RenderAlphaMask {
                    maskee_commands,
                    mask_commands,
                } => {
                    self.frame_stats.alpha_mask += 1;
                    self.frame_stats.bump_unsupported_command("RenderAlphaMask");
                    self.execute_commands(fb_info, fb, mask_commands, parent);
                    self.execute_commands(fb_info, fb, maskee_commands, parent);
                }
                ruffle_render::commands::Command::PushMask => {
                    self.frame_stats.mask_push += 1;
                    mask_push();
                }
                ruffle_render::commands::Command::ActivateMask => {
                    self.frame_stats.mask_activate += 1;
                    mask_activate();
                }
                ruffle_render::commands::Command::DeactivateMask => {
                    self.frame_stats.mask_deactivate += 1;
                    mask_deactivate();
                }
                ruffle_render::commands::Command::PopMask => {
                    self.frame_stats.mask_pop += 1;
                    mask_pop();
                }
                ruffle_render::commands::Command::Blend(commands, blend_mode) => {
                    self.frame_stats.blend += 1;
                    let name = format!("{blend_mode:?}");
                    let is_normal = match blend_mode {
                        ruffle_render::commands::RenderBlendMode::Builtin(b) => {
                            matches!(b, swf::BlendMode::Normal | swf::BlendMode::Layer)
                        }
                        ruffle_render::commands::RenderBlendMode::Shader(_) => false,
                    };
                    if !is_normal {
                        *self.frame_stats.unsupported_blends.entry(name).or_insert(0) += 1;
                    }
                    self.execute_commands(fb_info, fb, commands, parent);
                }
            }
        }
    }

    fn merge_stats(&mut self) {
        let s = &self.frame_stats;
        let d = &mut self.summary_stats;
        d.draw_rect += s.draw_rect;
        d.draw_line += s.draw_line;
        d.draw_line_rect += s.draw_line_rect;
        d.render_bitmap += s.render_bitmap;
        d.render_shape += s.render_shape;
        d.render_stage3d += s.render_stage3d;
        d.alpha_mask += s.alpha_mask;
        d.blend += s.blend;
        d.mask_push += s.mask_push;
        d.mask_activate += s.mask_activate;
        d.mask_deactivate += s.mask_deactivate;
        d.mask_pop += s.mask_pop;
        d.collect_ms += s.collect_ms;
        d.gpu_draw_ms += s.gpu_draw_ms;
        d.gpu_vertices += s.gpu_vertices;
        for (k, v) in &s.unsupported {
            *d.unsupported.entry(k.clone()).or_insert(0) += v;
        }
        for (k, v) in &s.unsupported_blends {
            *d.unsupported_blends.entry(k.clone()).or_insert(0) += v;
        }
    }

    fn maybe_log_summary(&mut self) {
        if self.summary_timer.elapsed().as_secs_f64() < 5.0 {
            return;
        }
        let frames = self.frames_in_window.max(1) as f64;
        let s = &self.summary_stats;
        let unsupported = if s.unsupported.is_empty() {
            "none".to_owned()
        } else {
            let mut items: Vec<_> = s.unsupported.iter().collect();
            items.sort_by_key(|(_, v)| std::cmp::Reverse(**v));
            items
                .into_iter()
                .take(6)
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(",")
        };
        let blends = if s.unsupported_blends.is_empty() {
            "none".to_owned()
        } else {
            let mut items: Vec<_> = s.unsupported_blends.iter().collect();
            items.sort_by_key(|(_, v)| std::cmp::Reverse(**v));
            items
                .into_iter()
                .take(4)
                .map(|(k, v)| format!("{k}={v}"))
                .collect::<Vec<_>>()
                .join(",")
        };
        crate::rlog!(
            "render cmds/frame: rect {:.1} shape {:.1} bitmap {:.1} alpha_mask {:.1} blend {:.1} mask(p/a/d/p) {:.1}/{:.1}/{:.1}/{:.1} | collect {:.1}ms gpu {:.1}ms verts {:.0}/frame ; unsupported {} ; unsupported_blends {}",
            s.draw_rect as f64 / frames,
            s.render_shape as f64 / frames,
            s.render_bitmap as f64 / frames,
            s.alpha_mask as f64 / frames,
            s.blend as f64 / frames,
            s.mask_push as f64 / frames,
            s.mask_activate as f64 / frames,
            s.mask_deactivate as f64 / frames,
            s.mask_pop as f64 / frames,
            s.collect_ms / frames,
            s.gpu_draw_ms / frames,
            s.gpu_vertices as f64 / frames,
            unsupported,
            blends,
        );
        self.frames_in_window = 0;
        self.summary_stats = CommandStats::default();
        self.summary_timer = std::time::Instant::now();
    }
}

/// Configure the top screen for software BGR8 rendering and return the active
/// framebuffer. The caller owns flush/swap while in game/render mode.
pub fn configure_top_for_software() -> Option<TopFb> {
    unsafe {
        ctru_sys::gfxSetScreenFormat(ctru_sys::GFX_TOP, ctru_sys::GSP_BGR8_OES);
        ctru_sys::gfxSetDoubleBuffering(ctru_sys::GFX_TOP, false);
        // Commit format/buffer config.
        ctru_sys::gfxScreenSwapBuffers(ctru_sys::GFX_TOP, false);
    }
    top_framebuffer()
}

/// Configure the top screen for Console text mode (RGB565, double buffering off).
pub fn configure_top_for_console() -> Option<TopFb> {
    unsafe {
        ctru_sys::gfxSetScreenFormat(ctru_sys::GFX_TOP, ctru_sys::GSP_RGB565_OES);
        ctru_sys::gfxSetDoubleBuffering(ctru_sys::GFX_TOP, false);
        ctru_sys::gfxScreenSwapBuffers(ctru_sys::GFX_TOP, false);
    }
    top_framebuffer()
}

pub fn top_framebuffer() -> Option<TopFb> {
    framebuffer_for_screen(ctru_sys::GFX_TOP)
}

pub fn bottom_framebuffer() -> Option<TopFb> {
    framebuffer_for_screen(ctru_sys::GFX_BOTTOM)
}

pub fn framebuffer_for_screen(screen: ctru_sys::gfxScreen_t) -> Option<TopFb> {
    unsafe {
        let mut width: u16 = 0;
        let mut height: u16 = 0;
        let ptr = ctru_sys::gfxGetFramebuffer(screen, ctru_sys::GFX_LEFT, &mut width, &mut height);
        if ptr.is_null() {
            return None;
        }
        let format = ctru_sys::gfxGetScreenFormat(screen);
        let bpp = match format {
            ctru_sys::GSP_RGBA8_OES => 4,
            ctru_sys::GSP_BGR8_OES => 3,
            ctru_sys::GSP_RGB565_OES | ctru_sys::GSP_RGB5_A1_OES | ctru_sys::GSP_RGBA4_OES => 2,
            _ => 3,
        };
        let width = width as usize;
        let height = height as usize;
        let stride_bytes = width.saturating_mul(bpp);
        Some(TopFb {
            ptr,
            width,
            height,
            stride_bytes,
            bpp,
            format,
        })
    }
}

#[allow(dead_code)]
pub fn present_top_framebuffer() {
    unsafe {
        if let Some(fb) = top_framebuffer() {
            let buf = fb.as_mut_slice();
            let _ = ctru_sys::GSPGPU_FlushDataCache(buf.as_ptr() as *mut _, buf.len() as u32);
        }
        ctru_sys::gfxScreenSwapBuffers(ctru_sys::GFX_TOP, false);
    }
}

/// Draw the diagnostic pattern requested for framebuffer validation.
/// Returns the framebuffer info used, for logging.
pub fn draw_diagnostic_pattern() -> Option<String> {
    let fb = configure_top_for_software()?;
    unsafe {
        let buf = fb.as_mut_slice();
        // Fill black.
        for b in buf.iter_mut() {
            *b = 0;
        }
        let info = format!(
            "fb {}x{} bpp={} stride={} fmt={:?}",
            fb.width, fb.height, fb.bpp, fb.stride_bytes, fb.format
        );

        // Quadrants: top-left red, top-right green, bottom-left blue, bottom-right white.
        for sy in 0..TOP_H {
            for sx in 0..TOP_W {
                let color = match (sx < TOP_W / 2, sy < TOP_H / 2) {
                    (true, true) => Color::from_rgb(0xFF0000, 255), // TL red
                    (false, true) => Color::from_rgb(0x00FF00, 255), // TR green
                    (true, false) => Color::from_rgb(0x0000FF, 255), // BL blue
                    (false, false) => Color::from_rgb(0xFFFFFF, 255), // BR white
                };
                write_screen_pixel(fb, buf, sx, sy, color);
            }
        }

        // Corner markers and asymmetric direction marker.
        fill_screen_rect(fb, buf, 0, 0, 24, 24, Color::from_rgb(0xFFFF00, 255)); // TL yellow
        fill_screen_rect(
            fb,
            buf,
            TOP_W - 24,
            0,
            24,
            24,
            Color::from_rgb(0x00FFFF, 255),
        ); // TR cyan
        fill_screen_rect(
            fb,
            buf,
            0,
            TOP_H - 24,
            24,
            24,
            Color::from_rgb(0xFF00FF, 255),
        ); // BL magenta
        fill_screen_rect(
            fb,
            buf,
            TOP_W - 24,
            TOP_H - 24,
            24,
            24,
            Color::from_rgb(0x808080, 255),
        ); // BR gray

        // Asymmetric arrow-like marker pointing to screen-right and down.
        for i in 0..80 {
            write_screen_pixel(fb, buf, 40 + i, 120, Color::from_rgb(0x000000, 255));
            write_screen_pixel(fb, buf, 40 + i, 121, Color::from_rgb(0x000000, 255));
        }
        for i in 0..50 {
            write_screen_pixel(fb, buf, 60, 100 + i, Color::from_rgb(0x000000, 255));
            write_screen_pixel(fb, buf, 61, 100 + i, Color::from_rgb(0x000000, 255));
        }
        // Arrow head to the right
        for i in 0..12 {
            write_screen_pixel(fb, buf, 120 - i, 120 - i, Color::from_rgb(0x000000, 255));
            write_screen_pixel(fb, buf, 120 - i, 121 + i, Color::from_rgb(0x000000, 255));
        }
        // Down marker near vertical line
        for i in 0..10 {
            write_screen_pixel(fb, buf, 60 - i, 150 - i, Color::from_rgb(0x000000, 255));
            write_screen_pixel(fb, buf, 61 + i, 150 - i, Color::from_rgb(0x000000, 255));
        }

        // Border
        for x in 0..TOP_W {
            write_screen_pixel(fb, buf, x, 0, Color::from_rgb(0x000000, 255));
            write_screen_pixel(fb, buf, x, TOP_H - 1, Color::from_rgb(0x000000, 255));
        }
        for y in 0..TOP_H {
            write_screen_pixel(fb, buf, 0, y, Color::from_rgb(0x000000, 255));
            write_screen_pixel(fb, buf, TOP_W - 1, y, Color::from_rgb(0x000000, 255));
        }

        let _ = ctru_sys::GSPGPU_FlushDataCache(buf.as_ptr() as *mut _, buf.len() as u32);
        ctru_sys::gfxScreenSwapBuffers(ctru_sys::GFX_TOP, false);
        Some(info)
    }
}

fn fill_screen_rect(
    fb: TopFb,
    buf: &mut [u8],
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    color: Color,
) {
    for dy in 0..h {
        for dx in 0..w {
            write_screen_pixel(fb, buf, x + dx, y + dy, color);
        }
    }
}

fn clear_framebuffer(fb: TopFb, buf: &mut [u8], color: Color) {
    match fb.format {
        ctru_sys::GSP_BGR8_OES => {
            let b = color.b;
            let g = color.g;
            let r = color.r;
            for chunk in buf.chunks_exact_mut(3) {
                chunk[0] = b;
                chunk[1] = g;
                chunk[2] = r;
            }
        }
        ctru_sys::GSP_RGB565_OES => {
            let src = rgb565(color.r, color.g, color.b).to_le_bytes();
            for chunk in buf.chunks_exact_mut(2) {
                chunk[0] = src[0];
                chunk[1] = src[1];
            }
        }
        _ => {
            for y in 0..TOP_H {
                for x in 0..TOP_W {
                    write_screen_pixel(fb, buf, x, y, color);
                }
            }
        }
    }
}

#[inline(always)]
fn screen_to_fb_index(fb: TopFb, x: usize, y: usize) -> Option<usize> {
    if x >= TOP_W || y >= TOP_H {
        return None;
    }
    let fb_x = fb.width.checked_sub(1)?.checked_sub(y)?;
    let fb_y = x;
    let idx = fb_y
        .checked_mul(fb.stride_bytes)?
        .checked_add(fb_x.checked_mul(fb.bpp)?)?;
    if idx + fb.bpp <= buf_len_for(fb) {
        Some(idx)
    } else {
        None
    }
}

#[inline(always)]
fn buf_len_for(fb: TopFb) -> usize {
    fb.stride_bytes.saturating_mul(fb.height)
}

struct SwMaskState {
    buf: Vec<u8>,
    depth: u8,
    writing: bool,
    active_bits: u8,
}

impl SwMaskState {
    fn new() -> Self {
        Self {
            buf: vec![0u8; TOP_W * TOP_H],
            depth: 0,
            writing: false,
            active_bits: 0,
        }
    }
}

std::thread_local! {
    static SW_MASK: std::cell::RefCell<SwMaskState> = std::cell::RefCell::new(SwMaskState::new());
}

fn mask_push() {
    SW_MASK.with(|m| {
        let mut s = m.borrow_mut();
        if s.depth < 8 {
            let bit = 1u8 << s.depth;
            for b in s.buf.iter_mut() {
                *b &= !bit;
            }
            s.depth += 1;
            s.writing = true;
        }
    });
}

fn mask_activate() {
    SW_MASK.with(|m| {
        let mut s = m.borrow_mut();
        s.writing = false;
        if s.depth > 0 && s.depth <= 8 {
            s.active_bits |= 1u8 << (s.depth - 1);
        }
    });
}

fn mask_deactivate() {
    SW_MASK.with(|m| {
        let mut s = m.borrow_mut();
        // Ruffle redraws the mask shape now; it must stay invisible.
        s.writing = true;
        if s.depth > 0 && s.depth <= 8 {
            s.active_bits &= !(1u8 << (s.depth - 1));
        }
    });
}

fn mask_pop() {
    SW_MASK.with(|m| {
        let mut s = m.borrow_mut();
        s.writing = false;
        if s.depth > 0 {
            s.depth -= 1;
            let bit = 1u8 << s.depth;
            s.active_bits &= !bit;
            for b in s.buf.iter_mut() {
                *b &= !bit;
            }
        }
    });
}

#[inline(always)]
fn write_screen_pixel(fb: TopFb, buf: &mut [u8], x: usize, y: usize, color: Color) {
    if color.a == 0 || x >= TOP_W || y >= TOP_H {
        return;
    }
    let blocked = SW_MASK.with(|m| {
        let mut s = m.borrow_mut();
        if s.writing {
            if s.depth > 0 && s.depth <= 8 {
                let bit = 1u8 << (s.depth - 1);
                s.buf[y * TOP_W + x] |= bit;
            }
            return true;
        }
        if s.active_bits != 0 {
            let v = s.buf[y * TOP_W + x];
            return (v & s.active_bits) != s.active_bits;
        }
        false
    });
    if blocked {
        return;
    }
    let fb_x = fb.width - 1 - y;
    let fb_y = x;
    let idx = fb_y * fb.stride_bytes + fb_x * fb.bpp;
    if idx + fb.bpp > buf.len() {
        return;
    }
    match fb.format {
        ctru_sys::GSP_BGR8_OES => {
            if color.a >= 255 {
                buf[idx] = color.b;
                buf[idx + 1] = color.g;
                buf[idx + 2] = color.r;
            } else {
                let a = color.a as u32;
                let ia = 255 - a;
                buf[idx] = ((color.b as u32 * a + buf[idx] as u32 * ia + 127) / 255) as u8;
                buf[idx + 1] = ((color.g as u32 * a + buf[idx + 1] as u32 * ia + 127) / 255) as u8;
                buf[idx + 2] = ((color.r as u32 * a + buf[idx + 2] as u32 * ia + 127) / 255) as u8;
            }
        }
        ctru_sys::GSP_RGB565_OES => {
            let src = rgb565(color.r, color.g, color.b);
            if color.a >= 255 {
                buf[idx] = (src & 0xFF) as u8;
                buf[idx + 1] = (src >> 8) as u8;
            } else {
                let dst = u16::from(buf[idx]) | (u16::from(buf[idx + 1]) << 8);
                let blended = blend_rgb565(dst, src, color.a);
                buf[idx] = (blended & 0xFF) as u8;
                buf[idx + 1] = (blended >> 8) as u8;
            }
        }
        _ => {
            if fb.bpp >= 3 {
                buf[idx] = color.b;
                buf[idx + 1] = color.g;
                buf[idx + 2] = color.r;
            }
        }
    }
}

fn rgb565(r: u8, g: u8, b: u8) -> u16 {
    ((u16::from(r) >> 3) << 11) | ((u16::from(g) >> 2) << 5) | (u16::from(b) >> 3)
}

fn blend_rgb565(dst: u16, src: u16, alpha: u8) -> u16 {
    let a = u16::from(alpha);
    let ia = 255 - a;
    let dr = (dst >> 11) & 0x1F;
    let dg = (dst >> 5) & 0x3F;
    let db = dst & 0x1F;
    let sr = (src >> 11) & 0x1F;
    let sg = (src >> 5) & 0x3F;
    let sb = src & 0x1F;
    let r = (sr * a + dr * ia + 127) / 255;
    let g = (sg * a + dg * ia + 127) / 255;
    let b = (sb * a + db * ia + 127) / 255;
    (r << 11) | (g << 5) | b
}

fn transform_point(matrix: &ruffle_render::matrix::Matrix, x: f32, y: f32) -> (f32, f32) {
    (
        matrix.a * x + matrix.c * y + matrix.tx.to_pixels() as f32,
        matrix.b * x + matrix.d * y + matrix.ty.to_pixels() as f32,
    )
}

/// Affine as (a, b, c, d, tx, ty) in viewport pixels, matching the PICA200
/// `model` uniform: `x' = a*x + c*y + tx`, `y' = b*x + d*y + ty`.
fn matrix_of(matrix: &ruffle_render::matrix::Matrix) -> [f32; 6] {
    [
        matrix.a,
        matrix.b,
        matrix.c,
        matrix.d,
        matrix.tx.to_pixels() as f32,
        matrix.ty.to_pixels() as f32,
    ]
}

#[derive(Clone, Copy, Debug)]
struct RasterVertex {
    x: f32,
    y: f32,
    color: Color,
}

fn rasterize_solid_triangle(
    fb: TopFb,
    buf: &mut [u8],
    a: RasterVertex,
    b: RasterVertex,
    c: RasterVertex,
) {
    if a.color.a == 0 {
        return;
    }
    let x0 = (a.x.min(b.x).min(c.x) - 0.5).ceil().max(0.0) as i32;
    let x1 = (a.x.max(b.x).max(c.x) - 0.5).ceil().min(TOP_W as f32) as i32;
    let edges = [(a, b), (b, c), (c, a)].map(|(p, q)| {
        (
            p,
            q,
            if p.x == q.x {
                0.0
            } else {
                (q.y - p.y) / (q.x - p.x)
            },
        )
    });
    // The fast fills below write straight into the framebuffer, so anything
    // involving a mask has to go pixel by pixel through `write_screen_pixel`.
    let masked = SW_MASK.with(|m| {
        let m = m.borrow();
        m.writing || m.active_bits != 0
    });
    for x in x0..x1 {
        let sample_x = x as f32 + 0.5;
        let mut low = f32::INFINITY;
        let mut high = f32::NEG_INFINITY;
        for &(p, q, slope) in &edges {
            // Half-open edges keep shared triangle boundaries from blending twice.
            if sample_x >= p.x.min(q.x) && sample_x < p.x.max(q.x) {
                let y = p.y + (sample_x - p.x) * slope;
                low = low.min(y);
                high = high.max(y);
            }
        }
        let y0 = (low - 0.5).ceil().max(0.0) as i32;
        let y1 = (high - 0.5).ceil().min(TOP_H as f32) as i32;
        if y0 >= y1 {
            continue;
        }
        if !masked && fb.format == ctru_sys::GSP_BGR8_OES && a.color.a == 255 {
            // A vertical screen span is contiguous in the rotated framebuffer.
            // Expand a BGR pattern with bulk copies instead of per-pixel stores.
            let start = x as usize * fb.stride_bytes + (fb.width - y1 as usize) * fb.bpp;
            let end = x as usize * fb.stride_bytes + (fb.width - y0 as usize) * fb.bpp;
            let span = &mut buf[start..end];
            span[..3].copy_from_slice(&[a.color.b, a.color.g, a.color.r]);
            let mut filled = 3;
            while filled < span.len() {
                let count = filled.min(span.len() - filled);
                span.copy_within(..count, filled);
                filled += count;
            }
        } else if !masked && fb.format == ctru_sys::GSP_BGR8_OES {
            let mut index = x as usize * fb.stride_bytes + (fb.width - 1 - y0 as usize) * fb.bpp;
            let alpha = a.color.a as u32;
            let inverse = 255 - alpha;
            for y in y0..y1 {
                if alpha == 255 {
                    buf[index] = a.color.b;
                    buf[index + 1] = a.color.g;
                    buf[index + 2] = a.color.r;
                } else {
                    buf[index] = ((a.color.b as u32 * alpha + buf[index] as u32 * inverse + 127)
                        / 255) as u8;
                    buf[index + 1] =
                        ((a.color.g as u32 * alpha + buf[index + 1] as u32 * inverse + 127) / 255)
                            as u8;
                    buf[index + 2] =
                        ((a.color.r as u32 * alpha + buf[index + 2] as u32 * inverse + 127) / 255)
                            as u8;
                }
                if y + 1 < y1 {
                    index -= fb.bpp;
                }
            }
        } else {
            for y in y0..y1 {
                write_screen_pixel(fb, buf, x as usize, y as usize, a.color);
            }
        }
    }
}

#[inline(always)]
fn rasterize_triangle(
    fb: TopFb,
    buf: &mut [u8],
    a: RasterVertex,
    b: RasterVertex,
    c: RasterVertex,
) {
    let area = edge(a.x, a.y, b.x, b.y, c.x, c.y);
    if area.abs() < 0.0001 {
        return;
    }
    if a.color == b.color && a.color == c.color {
        rasterize_solid_triangle(fb, buf, a, b, c);
        return;
    }
    let sign = if area > 0.0 { 1.0 } else { -1.0 };

    let x0 = (a.x.min(b.x).min(c.x) - 0.5).ceil().max(0.0) as i32;
    let x1 = (a.x.max(b.x).max(c.x) - 0.5).ceil().min(TOP_W as f32) as i32;
    if x0 >= x1 {
        return;
    }

    let area_inv = 1.0 / (area.abs().max(0.0001));
    let ar = a.color.r as f32;
    let ag = a.color.g as f32;
    let ab = a.color.b as f32;
    let aa = a.color.a as f32;
    let brc = (b.color.r as f32 - ar) * area_inv;
    let bgc = (b.color.g as f32 - ag) * area_inv;
    let bbc = (b.color.b as f32 - ab) * area_inv;
    let bac = (b.color.a as f32 - aa) * area_inv;
    let crc = (c.color.r as f32 - ar) * area_inv;
    let cgc = (c.color.g as f32 - ag) * area_inv;
    let cbc = (c.color.b as f32 - ab) * area_inv;
    let cac = (c.color.a as f32 - aa) * area_inv;

    let dw1_dy = (a.x - c.x) * sign;
    let dw2_dy = (b.x - a.x) * sign;
    let edges = [(a, b), (b, c), (c, a)].map(|(p, q)| {
        (
            p,
            q,
            if p.x == q.x {
                0.0
            } else {
                (q.y - p.y) / (q.x - p.x)
            },
        )
    });

    for x in x0..x1 {
        let px = x as f32 + 0.5;
        let mut low = f32::INFINITY;
        let mut high = f32::NEG_INFINITY;
        for &(p, q, slope) in &edges {
            if px >= p.x.min(q.x) && px < p.x.max(q.x) {
                let y = p.y + (px - p.x) * slope;
                low = low.min(y);
                high = high.max(y);
            }
        }
        let y0 = (low - 0.5).ceil().max(0.0) as i32;
        let y1 = (high - 0.5).ceil().min(TOP_H as f32) as i32;
        if y0 >= y1 {
            continue;
        }
        let py0 = y0 as f32 + 0.5;
        let mut w1 = edge(c.x, c.y, a.x, a.y, px, py0) * sign;
        let mut w2 = edge(a.x, a.y, b.x, b.y, px, py0) * sign;
        for y in y0..y1 {
            let color = Color {
                r: (ar + brc * w1 + crc * w2).clamp(0.0, 255.0) as u8,
                g: (ag + bgc * w1 + cgc * w2).clamp(0.0, 255.0) as u8,
                b: (ab + bbc * w1 + cbc * w2).clamp(0.0, 255.0) as u8,
                a: (aa + bac * w1 + cac * w2).clamp(0.0, 255.0) as u8,
            };
            write_screen_pixel(fb, buf, x as usize, y as usize, color);
            w1 += dw1_dy;
            w2 += dw2_dy;
        }
    }
}

fn edge(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (bx - ax) * (py - ay) - (by - ay) * (px - ax)
}

fn compose_transform(parent: &Transform, child: &Transform) -> Transform {
    Transform {
        matrix: parent.matrix * child.matrix,
        tz: parent.tz + child.tz,
        color_transform: parent.color_transform * child.color_transform,
        perspective_projection: parent
            .perspective_projection
            .clone()
            .or_else(|| child.perspective_projection.clone()),
    }
}

fn apply_color_transform(color: Color, cx: &swf::ColorTransform) -> Color {
    let mult = |m: swf::Fixed8, base: u8| f32::from(m.to_f32()) * f32::from(base);
    let add = |a: i16| f32::from(a);
    let clamp = |v: f32| v.clamp(0.0, 255.0) as u8;
    Color {
        r: clamp(mult(cx.r_multiply, color.r) + add(cx.r_add)),
        g: clamp(mult(cx.g_multiply, color.g) + add(cx.g_add)),
        b: clamp(mult(cx.b_multiply, color.b) + add(cx.b_add)),
        a: clamp(mult(cx.a_multiply, color.a) + add(cx.a_add)),
    }
}

fn draw_unit_rect(
    fb: TopFb,
    buf: &mut [u8],
    color: Color,
    matrix: &ruffle_render::matrix::Matrix,
    parent: &Transform,
) {
    let combined = parent.matrix * *matrix;
    let color = apply_color_transform(color, &parent.color_transform);
    let tl = transform_point(&combined, 0.0, 0.0);
    let tr = transform_point(&combined, 1.0, 0.0);
    let br = transform_point(&combined, 1.0, 1.0);
    let bl = transform_point(&combined, 0.0, 1.0);
    let v = |p: (f32, f32)| RasterVertex {
        x: p.0,
        y: p.1,
        color,
    };
    rasterize_triangle(fb, buf, v(tl), v(tr), v(br));
    rasterize_triangle(fb, buf, v(tl), v(br), v(bl));
}

fn shrink_bitmap(bitmap: Bitmap<'_>, max_side: u32) -> Result<FbBitmap, Error> {
    let bitmap = match bitmap.format() {
        BitmapFormat::Rgb | BitmapFormat::Rgba => bitmap,
        _ => bitmap.to_rgba(),
    };
    let channels = if bitmap.format() == BitmapFormat::Rgb { 3 } else { 4 };
    let (w, h) = (bitmap.width(), bitmap.height());
    let (tw, th) = downscale::target_size(w, h, max_side);
    let mut rgba = downscale::to_rgba(bitmap.data(), channels, w, h, tw, th).ok_or_else(|| {
        crate::rlog!("renderer: could not store bitmap {}x{}", w, h);
        Error::Unimplemented("Out of 3DS memory".into())
    })?;
    if channels == 4 {
        // Ruffle hands over premultiplied alpha; both renderers blend straight.
        for pixel in rgba.chunks_exact_mut(4) {
            let alpha = u32::from(pixel[3]);
            if alpha > 0 && alpha < 255 {
                for c in &mut pixel[..3] {
                    *c = (u32::from(*c) * 255 / alpha).min(255) as u8;
                }
            }
        }
    }
    Ok(FbBitmap {
        width: w,
        height: h,
        tex_width: tw,
        tex_height: th,
        rgba,
        version: 0,
    })
}

fn sample_bitmap(bmp: &FbBitmap, u: f32, v: f32, repeat: bool, smoothed: bool) -> Option<Color> {
    let w = bmp.width as i32;
    let h = bmp.height as i32;
    if w <= 0 || h <= 0 {
        return None;
    }
    let mut x = if repeat { u.rem_euclid(w as f32) } else { u };
    let mut y = if repeat { v.rem_euclid(h as f32) } else { v };
    if !repeat && (x < 0.0 || y < 0.0 || x >= w as f32 || y >= h as f32) {
        return None;
    }
    // Logical coordinates -> stored (downscaled) coordinates.
    x *= bmp.tex_width as f32 / w as f32;
    y *= bmp.tex_height as f32 / h as f32;
    let (w, h) = (bmp.tex_width as i32, bmp.tex_height as i32);
    x = x.clamp(0.0, (w - 1) as f32);
    y = y.clamp(0.0, (h - 1) as f32);

    let sample = |ix: i32, iy: i32| -> [f32; 4] {
        let ix = ix.clamp(0, w - 1) as u32;
        let iy = iy.clamp(0, h - 1) as u32;
        let idx = ((iy * bmp.tex_width + ix) * 4) as usize;
        let p = &bmp.rgba[idx..idx + 4];
        [p[0] as f32, p[1] as f32, p[2] as f32, p[3] as f32]
    };

    let rgba = if false && smoothed {
        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let x1 = x0 + 1;
        let y1 = y0 + 1;
        let tx = x - x0 as f32;
        let ty = y - y0 as f32;
        let c00 = sample(x0, y0);
        let c10 = sample(x1, y0);
        let c01 = sample(x0, y1);
        let c11 = sample(x1, y1);
        let mut out = [0f32; 4];
        for i in 0..4 {
            let top = c00[i] * (1.0 - tx) + c10[i] * tx;
            let bot = c01[i] * (1.0 - tx) + c11[i] * tx;
            out[i] = top * (1.0 - ty) + bot * ty;
        }
        out
    } else {
        sample(x as i32, y as i32)
    };

    Some(Color {
        r: rgba[0].clamp(0.0, 255.0) as u8,
        g: rgba[1].clamp(0.0, 255.0) as u8,
        b: rgba[2].clamp(0.0, 255.0) as u8,
        a: rgba[3].clamp(0.0, 255.0) as u8,
    })
}

fn draw_bitmap(fb: TopFb, buf: &mut [u8], bmp: &FbBitmap, transform: &Transform) {
    let corner = |u: f32, v: f32| {
        let (x, y) = transform_point(&transform.matrix, u * bmp.width as f32, v * bmp.height as f32);
        RasterVertex {
            x,
            y,
            color: Color::WHITE,
        }
    };
    let cx = &transform.color_transform;
    for uv in [
        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)],
        [(0.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
    ] {
        rasterize_textured(fb, buf, uv.map(|(u, v)| corner(u, v)), uv, bmp, cx, false);
    }
}

thread_local! {
    /// Screen-space vertices of the draw being rasterized, reused between draws.
    static SCRATCH: RefCell<Vec<RasterVertex>> = const { RefCell::new(Vec::new()) };
}

/// Whether a local-space box can touch the top screen at all.
fn on_screen(matrix: &ruffle_render::matrix::Matrix, bounds: [f32; 4]) -> bool {
    let [x0, y0, x1, y1] = bounds;
    let corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)].map(|(x, y)| transform_point(matrix, x, y));
    !(corners.iter().all(|c| c.0 < 0.0)
        || corners.iter().all(|c| c.0 > TOP_W as f32)
        || corners.iter().all(|c| c.1 < 0.0)
        || corners.iter().all(|c| c.1 > TOP_H as f32))
}

fn draw_shape(fb: TopFb, buf: &mut [u8], shape: &FbShape, transform: &Transform) {
    let cx = &transform.color_transform;
    let identity = *cx == swf::ColorTransform::IDENTITY;
    for draw in &shape.draws {
        // Levels are far wider than the screen: most shapes can be skipped.
        if !on_screen(&transform.matrix, draw.bounds) {
            continue;
        }
        SCRATCH.with(|scratch| {
            let mut screen = scratch.borrow_mut();
            screen.clear();
            let tint = matches!(draw.kind, FbDrawKind::Color) && !identity;
            screen.extend(draw.vertices.iter().map(|v| {
                let (x, y) = transform_point(&transform.matrix, v.x, v.y);
                let color = if tint {
                    apply_color_transform(v.color, cx)
                } else {
                    v.color
                };
                RasterVertex { x, y, color }
            }));
            for tri in draw.indices.chunks_exact(3) {
                let [ia, ib, ic] = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
                let (Some(&a), Some(&b), Some(&c)) = (screen.get(ia), screen.get(ib), screen.get(ic))
                else {
                    continue;
                };
                if (a.x < 0.0 && b.x < 0.0 && c.x < 0.0)
                    || (a.y < 0.0 && b.y < 0.0 && c.y < 0.0)
                    || (a.x > TOP_W as f32 && b.x > TOP_W as f32 && c.x > TOP_W as f32)
                    || (a.y > TOP_H as f32 && b.y > TOP_H as f32 && c.y > TOP_H as f32)
                {
                    continue;
                }
                match &draw.kind {
                    FbDrawKind::Color => rasterize_triangle(fb, buf, a, b, c),
                    FbDrawKind::Bitmap {
                        matrix: m,
                        handle,
                        is_repeating,
                        ..
                    } => {
                        let Some(bmp) = handle.as_ref().and_then(bitmap_of) else {
                            continue;
                        };
                        let uv = |v: &FbVertex| {
                            (
                                m[0][0] * v.x + m[1][0] * v.y + m[2][0],
                                m[0][1] * v.x + m[1][1] * v.y + m[2][1],
                            )
                        };
                        rasterize_textured(
                            fb,
                            buf,
                            [a, b, c],
                            [
                                uv(&draw.vertices[ia]),
                                uv(&draw.vertices[ib]),
                                uv(&draw.vertices[ic]),
                            ],
                            &bmp.data.borrow(),
                            cx,
                            *is_repeating,
                        );
                    }
                }
            }
        });
    }
}

/// Affine texture mapping, one vertical screen span (contiguous in the rotated
/// framebuffer) at a time, stepping 16.16 fixed-point texel coordinates.
fn rasterize_textured(
    fb: TopFb,
    buf: &mut [u8],
    p: [RasterVertex; 3],
    uv: [(f32, f32); 3],
    bmp: &FbBitmap,
    cx: &swf::ColorTransform,
    repeat: bool,
) {
    let (dx1, dy1) = (p[1].x - p[0].x, p[1].y - p[0].y);
    let (dx2, dy2) = (p[2].x - p[0].x, p[2].y - p[0].y);
    let det = dx1 * dy2 - dx2 * dy1;
    if det.abs() < 0.0001 || bmp.rgba.is_empty() {
        return;
    }
    let (w, h) = (bmp.tex_width as i32, bmp.tex_height as i32);
    let plane = |t0: f32, t1: f32, t2: f32, size: i32| {
        let (d1, d2) = ((t1 - t0) * size as f32, (t2 - t0) * size as f32);
        (
            t0 * size as f32,
            (d1 * dy2 - d2 * dy1) / det,
            (d2 * dx1 - d1 * dx2) / det,
        )
    };
    let u_plane = plane(uv[0].0, uv[1].0, uv[2].0, w);
    let v_plane = plane(uv[0].1, uv[1].1, uv[2].1, h);
    let x0 = (p[0].x.min(p[1].x).min(p[2].x) - 0.5).ceil().max(0.0) as i32;
    let x1 = (p[0].x.max(p[1].x).max(p[2].x) - 0.5).ceil().min(TOP_W as f32) as i32;
    let edges = [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])].map(|(a, b)| {
        let slope = if a.x == b.x {
            0.0
        } else {
            (b.y - a.y) / (b.x - a.x)
        };
        (a, b, slope)
    });
    let masked = SW_MASK.with(|m| {
        let m = m.borrow();
        m.writing || m.active_bits != 0
    });
    let direct = !masked && fb.format == ctru_sys::GSP_BGR8_OES;
    let identity = *cx == swf::ColorTransform::IDENTITY;
    let fixed = |value: f32| (value * 65536.0) as i64;
    let (wide_w, wide_h) = (i64::from(w) << 16, i64::from(h) << 16);
    for x in x0..x1 {
        let sample_x = x as f32 + 0.5;
        let mut low = f32::INFINITY;
        let mut high = f32::NEG_INFINITY;
        for &(a, b, slope) in &edges {
            if sample_x >= a.x.min(b.x) && sample_x < a.x.max(b.x) {
                let y = a.y + (sample_x - a.x) * slope;
                low = low.min(y);
                high = high.max(y);
            }
        }
        let y0 = (low - 0.5).ceil().max(0.0) as i32;
        let y1 = (high - 0.5).ceil().min(TOP_H as f32) as i32;
        if y0 >= y1 {
            continue;
        }
        let (dx, dy) = (sample_x - p[0].x, y0 as f32 + 0.5 - p[0].y);
        let mut u = fixed(u_plane.0 + u_plane.1 * dx + u_plane.2 * dy);
        let mut v = fixed(v_plane.0 + v_plane.1 * dx + v_plane.2 * dy);
        let (mut du, mut dv) = (fixed(u_plane.2), fixed(v_plane.2));
        if repeat {
            // Wrap once here so the inner loop only needs a compare.
            u = u.rem_euclid(wide_w);
            v = v.rem_euclid(wide_h);
            du = du.rem_euclid(wide_w);
            dv = dv.rem_euclid(wide_h);
        }
        let mut index = if direct {
            x as usize * fb.stride_bytes + (fb.width - 1 - y0 as usize) * fb.bpp
        } else {
            0
        };
        for y in y0..y1 {
            let tx = ((u >> 16) as i32).clamp(0, w - 1);
            let ty = ((v >> 16) as i32).clamp(0, h - 1);
            let texel = &bmp.rgba[((ty * w + tx) * 4) as usize..][..4];
            let mut color = Color {
                r: texel[0],
                g: texel[1],
                b: texel[2],
                a: texel[3],
            };
            if !identity {
                color = apply_color_transform(color, cx);
            }
            if !direct {
                write_screen_pixel(fb, buf, x as usize, y as usize, color);
            } else if color.a == 255 {
                buf[index..index + 3].copy_from_slice(&[color.b, color.g, color.r]);
            } else if color.a != 0 {
                let alpha = u32::from(color.a);
                for (target, source) in buf[index..index + 3].iter_mut().zip([color.b, color.g, color.r]) {
                    // Same as dividing by 255, without the division.
                    let mix = u32::from(source) * alpha + u32::from(*target) * (255 - alpha) + 128;
                    *target = ((mix + (mix >> 8)) >> 8) as u8;
                }
            }
            index = index.wrapping_sub(fb.bpp);
            u += du;
            v += dv;
            if repeat {
                if u >= wide_w {
                    u -= wide_w;
                }
                if v >= wide_h {
                    v -= wide_h;
                }
            }
        }
    }
}

// Both render paths use exactly the same outlined arrow and tip hotspot.
fn cursor_spans(x: f32, y: f32, mut draw: impl FnMut(f32, f32, f32, Color)) {
    const ROWS: [&[u8]; 18] = [
        b"X           ",
        b"XX          ",
        b"XOX         ",
        b"XOOX        ",
        b"XOOOX       ",
        b"XOOOOX      ",
        b"XOOOOOX     ",
        b"XOOOOOOX    ",
        b"XOOOOOOOX   ",
        b"XOOOOOOOOX  ",
        b"XOOOOOOOOOX ",
        b"XOOOOOXXXXXX",
        b"XOOXOOX     ",
        b"XOX XOOX    ",
        b"XX  XOOX    ",
        b"X    XOOX   ",
        b"     XOOX   ",
        b"      XX    ",
    ];
    for (row, bytes) in ROWS.into_iter().enumerate() {
        let mut start = 0;
        while start < bytes.len() {
            let value = bytes[start];
            let mut end = start + 1;
            while end < bytes.len() && bytes[end] == value {
                end += 1;
            }
            if value != b' ' {
                let color = if value == b'X' {
                    Color {
                        r: 0,
                        g: 0,
                        b: 0,
                        a: 255,
                    }
                } else {
                    Color {
                        r: 255,
                        g: 230,
                        b: 0,
                        a: 255,
                    }
                };
                draw(
                    x.round() + start as f32,
                    y.round() + row as f32,
                    (end - start) as f32,
                    color,
                );
            }
            start = end;
        }
    }
}

fn draw_cursor(fb: TopFb, buf: &mut [u8], x: i32, y: i32) {
    cursor_spans(x as f32, y as f32, |x, y, w, color| {
        for dx in 0..w as i32 {
            let px = x as i32 + dx;
            let py = y as i32;
            if px >= 0 && py >= 0 {
                write_screen_pixel(fb, buf, px as usize, py as usize, color);
            }
        }
    });
}

/// Explicit developer capture of the emulated device framebuffer, at native size.
pub fn capture_ppm(screen: ctru_sys::gfxScreen_t, path: &str) -> std::io::Result<()> {
    use std::io::Write;
    let fb = framebuffer_for_screen(screen)
        .ok_or_else(|| std::io::Error::other("framebuffer unavailable"))?;
    if fb.format != ctru_sys::GSP_BGR8_OES && fb.format != ctru_sys::GSP_RGB565_OES {
        return Err(std::io::Error::other("capture format unsupported"));
    }
    let mut image = format!("P6\n{} {}\n255\n", fb.height, fb.width).into_bytes();
    let buf = unsafe { std::slice::from_raw_parts(fb.ptr, fb.stride_bytes * fb.height) };
    for y in 0..fb.width {
        for x in 0..fb.height {
            let index = x * fb.stride_bytes + (fb.width - 1 - y) * fb.bpp;
            if fb.bpp == 3 {
                image.extend_from_slice(&[buf[index + 2], buf[index + 1], buf[index]]);
            } else {
                let pixel = u16::from_le_bytes([buf[index], buf[index + 1]]);
                image.extend_from_slice(&[
                    (((pixel >> 11) & 31) * 255 / 31) as u8,
                    (((pixel >> 5) & 63) * 255 / 63) as u8,
                    ((pixel & 31) * 255 / 31) as u8,
                ]);
            }
        }
    }
    std::fs::File::create(path)?.write_all(&image)
}
