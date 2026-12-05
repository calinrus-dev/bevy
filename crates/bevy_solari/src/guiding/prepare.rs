use super::{extract::ExtractedRadianceCascadeGuiding, GuidingPipelines, RadianceCascadeGuiding};
use crate::realtime::SolariLighting;
use bevy_ecs::{
    component::Component,
    entity::Entity,
    system::{Commands, Query, Res},
};
use bevy_math::Vec3;
use bevy_render::{
    render_resource::{
        BindGroup, BindGroupEntries, Buffer, BufferDescriptor, BufferInitDescriptor, BufferUsages,
        PipelineCache,
    },
    renderer::{RenderDevice, RenderQueue},
};
use bytemuck::{Pod, Zeroable};
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use tracing::warn;

/// Minimum supported `grid_log2` (`16^3` C0 probes, 3 cascades).
pub const MIN_GRID_LOG2: u32 = 4;

/// Maximum supported `grid_log2` (`64^3` C0 probes, 5 cascades).
pub const MAX_GRID_LOG2: u32 = 6;

/// Fixed cascade-0 angular resolution (`4x4` octahedral texels per probe).
pub const C0_ANGULAR_RES: u32 = 4;

/// Maximum number of cascades supported (`MAX_GRID_LOG2 - 1 = 5`).
pub const MAX_CASCADES: usize = 5;

/// Lifetime (in frames) assigned to a probe when touched by a camera path or child cascade.
pub const PROBE_LIFETIME: u32 = 16;

/// Finite ray distance upper bound used for the coarsest cascade interval.
pub const RAY_T_MAX: f32 = 1.0e20;

/// Maximum supported bounding cube side length in world units so parallax interval
/// bounds (`l / sin(theta_min)`) remain strictly finite and well below [`RAY_T_MAX`].
pub const MAX_GUIDING_EXTENT: f32 = 1.0e12;

/// wgpu's default `max_storage_buffer_binding_size` limit (128 MiB = `2^27` bytes).
pub const MAX_STORAGE_BUFFER_BINDING_SIZE: u64 = 1 << 27;

/// Byte stride between per-cascade `DispatchIndirectArgs` entries (padded to 16 bytes).
pub const DISPATCH_INDIRECT_STRIDE: u64 = 16;

/// Size in bytes of the `active_counts` storage buffer (`array<atomic<u32>, 8>`).
pub const ACTIVE_COUNTS_BUFFER_SIZE: u64 = 8 * size_of::<u32>() as u64;

/// Size in bytes of the `dispatch_indirect` buffer (5 cascades × 16 bytes).
pub const DISPATCH_INDIRECT_BUFFER_SIZE: u64 = MAX_CASCADES as u64 * DISPATCH_INDIRECT_STRIDE;

/// `GuidingUniforms::control[2]` bit 0: reset all temporal probe history and radiance.
pub const FLAG_RESET: u32 = 1 << 0;
/// `GuidingUniforms::control[2]` bit 1: include direct emissive hits in cascade probes.
pub const FLAG_INCLUDE_EMISSIVES: u32 = 1 << 1;
/// `GuidingUniforms::control[2]` bit 2: shade probe hits recursively with previous C0 cascade.
pub const FLAG_RECURSIVE_MULTI_BOUNCE: u32 = 1 << 2;
/// `GuidingUniforms::control[2]` bit 3: at least one previous non-reset frame has executed.
pub const FLAG_HAS_PREV_FRAME: u32 = 1 << 3;

/// Minimum octahedral angular spacing (in radians) for probe resolutions
/// `[2, 4, 8, 16, 32, 64, 128]`, matching Tauray's `octahedral_theta_table[].x`
/// (Ikkala et al. 2026, §3.2).
pub const OCTAHEDRAL_THETA_MIN: [f32; 7] = [
    core::f32::consts::FRAC_PI_2, // 2
    core::f32::consts::FRAC_PI_4, // 4
    0.3217506,                    // 8
    0.1418971,                    // 16
    0.06656816,                   // 32
    0.03224688,                   // 64
    0.01587168,                   // 128
];

/// GPU uniform block for Radiance Cascade Path Guiding (exact 224-byte `std140`/WGSL layout).
///
/// Field order and types must match `struct GuidingUniforms` in `grid.wesl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GuidingUniforms {
    /// Minimum world-space corner of the bounding cube.
    pub min_corner: [f32; 3],
    /// Side length of the bounding cube in world units.
    pub extent: f32,
    /// Per-cascade `(t_start, t_end, cell_size, angular_res as f32)` for `c in 0..5`.
    pub intervals: [[f32; 4]; MAX_CASCADES],
    /// Per-cascade `(texel_offset, probe_offset, cascade_size, angular_res)` for `c in 0..5`.
    pub cascade_layout: [[u32; 4]; MAX_CASCADES],
    /// R5 quasirandom jitter for this frame: `xyz` = origin jitter in `[0, 1)^3`, `w` = direction jitter `u` in `[0, 1)`.
    pub jitter_a: [f32; 4],
    /// `x` = direction jitter `v` in `[0, 1)`, `y` = `temporal_alpha`, `z` = `floor_gamma`, `w` = `pathtracer_guide_fraction`.
    pub params: [f32; 4],
    /// `x` = `cascade_count`, `y` = `frame_index`, `z` = `flags`, `w` = `max_probe_updates`.
    pub control: [u32; 4],
}

/// Returns the number of cascades for a validated `grid_log2` (`4..=6` -> `3..=5`).
pub const fn cascade_count(grid_log2: u32) -> u32 {
    grid_log2 - 1
}

/// Computes the flat buffer offsets and dimensions per cascade:
/// `[texel_offset, probe_offset, cascade_size, angular_res]` for `c in 0..MAX_CASCADES`.
pub const fn cascade_layout(grid_log2: u32) -> [[u32; 4]; MAX_CASCADES] {
    let count = cascade_count(grid_log2) as usize;
    let c0_size = 1u32 << grid_log2;
    let mut layout = [[0u32; 4]; MAX_CASCADES];
    let mut texel_offset = 0u32;
    let mut probe_offset = 0u32;

    let mut c = 0usize;
    while c < count {
        let size = c0_size >> c;
        let ang = C0_ANGULAR_RES << c;
        layout[c] = [texel_offset, probe_offset, size, ang];
        let probes = size * size * size;
        let texels = probes * ang * ang;
        probe_offset += probes;
        texel_offset += texels;
        c += 1;
    }

    layout
}

/// Total number of octahedral texels across all cascades for `grid_log2`.
pub const fn total_texels(grid_log2: u32) -> u64 {
    let count = cascade_count(grid_log2) as usize;
    let c0_size = 1u64 << grid_log2;
    let mut total = 0u64;

    let mut c = 0usize;
    while c < count {
        let size = c0_size >> c;
        let ang = (C0_ANGULAR_RES as u64) << c;
        total += size * size * size * ang * ang;
        c += 1;
    }

    total
}

/// Total number of probes across all cascades for `grid_log2`.
pub const fn total_probes(grid_log2: u32) -> u64 {
    let count = cascade_count(grid_log2) as usize;
    let c0_size = 1u64 << grid_log2;
    let mut total = 0u64;

    let mut c = 0usize;
    while c < count {
        let size = c0_size >> c;
        total += size * size * size;
        c += 1;
    }

    total
}

// Compile-time invariants ensuring exact WGSL uniform size and strict compliance with
// wgpu's default 128 MiB (`2^27` bytes) `max_storage_buffer_binding_size` for every buffer.
const _: () = assert!(size_of::<GuidingUniforms>() == 224);
const _: () = assert!(size_of::<GuidingUniforms>().is_multiple_of(16));
const _: () = assert!(
    total_texels(MAX_GRID_LOG2) * size_of::<f32>() as u64 <= MAX_STORAGE_BUFFER_BINDING_SIZE
);
const _: () = assert!(
    total_texels(MAX_GRID_LOG2) * size_of::<u32>() as u64 <= MAX_STORAGE_BUFFER_BINDING_SIZE
);
const _: () = assert!(
    total_probes(MAX_GRID_LOG2) * size_of::<u32>() as u64 <= MAX_STORAGE_BUFFER_BINDING_SIZE
);
const _: () = assert!(ACTIVE_COUNTS_BUFFER_SIZE <= MAX_STORAGE_BUFFER_BINDING_SIZE);
const _: () = assert!(DISPATCH_INDIRECT_BUFFER_SIZE <= MAX_STORAGE_BUFFER_BINDING_SIZE);
const _: () = assert!(total_texels(MAX_GRID_LOG2) <= u32::MAX as u64);
const _: () = assert!(total_probes(MAX_GRID_LOG2) <= u32::MAX as u64);

/// Computes exact parallax-bounded ray intervals `(t_start, t_end, cell_size, angular_res)`
/// for each cascade, matching Tauray (`radiance_cascades_stage::get_cascade_t0`) and RCPG §3.2:
///
/// - `t_start(0) = 0.0`
/// - `t_start(c) = l / sin(OCTAHEDRAL_THETA_MIN[c])` for `c >= 1`, where
///   `l = (1 << (c - 1)) * extent / (1 << grid_log2)` (includes the paper's 2× switchover factor).
/// - `t_end(c) = t_start(c + 1)` for `c + 1 < cascade_count`, else [`RAY_T_MAX`].
pub fn compute_cascade_intervals(extent: f32, grid_log2: u32) -> [[f32; 4]; MAX_CASCADES] {
    let grid_log2 = grid_log2.clamp(MIN_GRID_LOG2, MAX_GRID_LOG2);
    let count = cascade_count(grid_log2) as usize;
    let c0_size = (1u32 << grid_log2) as f32;

    let mut t_starts = [0.0f32; MAX_CASCADES];
    for (c, t_start) in t_starts.iter_mut().enumerate().take(count).skip(1) {
        let l = (1u32 << (c - 1)) as f32 * extent / c0_size;
        // Since c0_angular_res = 4, findMSB(4) - 2 == 0, so theta_idx == c.
        *t_start = l / bevy_math::ops::sin(OCTAHEDRAL_THETA_MIN[c]);
    }

    let mut intervals = [[0.0f32; 4]; MAX_CASCADES];
    for c in 0..count {
        let t_start = t_starts[c];
        let t_end = if c + 1 < count {
            t_starts[c + 1]
        } else {
            RAY_T_MAX
        };
        let cell_size = extent * (1u32 << c) as f32 / c0_size;
        let angular_res = (C0_ANGULAR_RES << c) as f32;
        intervals[c] = [t_start, t_end, cell_size, angular_res];
    }

    intervals
}

/// Evaluates the 5D Martin Roberts R5 quasirandom sequence at `frame_index`,
/// returning 5 low-discrepancy values strictly in `[0.0, 1.0)`.
pub fn r5_jitter(frame_index: u32) -> [f32; 5] {
    /// Positive real root of `phi_5^6 = phi_5 + 1` (5D generalized golden ratio).
    const PHI_5: f64 = 1.1347241384015195;
    /// Largest `f32` strictly less than `1.0`.
    const MAX_BELOW_ONE: f32 = f32::from_bits(1.0f32.to_bits() - 1);

    let n = frame_index as f64;
    let mut out = [0.0f32; 5];
    let mut inv_phi_pow = 1.0f64;

    for slot in &mut out {
        inv_phi_pow /= PHI_5;
        let alpha = inv_phi_pow.fract();
        let v = (0.5 + n * alpha).fract() as f32;
        *slot = if v >= 1.0 {
            MAX_BELOW_ONE
        } else if v < 0.0 {
            0.0
        } else {
            v
        };
    }

    out
}

impl GuidingUniforms {
    /// Builds a [`GuidingUniforms`] snapshot for the current frame.
    pub fn new(
        settings: &RadianceCascadeGuiding,
        frame_index: u32,
        reset: bool,
        has_prev_frame: bool,
    ) -> Self {
        let defaults = RadianceCascadeGuiding::default();
        let grid_log2 = settings.clamped_grid_log2();
        let count = cascade_count(grid_log2);
        let intervals = compute_cascade_intervals(settings.extent, grid_log2);
        let layout = cascade_layout(grid_log2);
        let jitter = r5_jitter(frame_index);

        let temporal_alpha = if settings.temporal_alpha.is_finite() {
            settings.temporal_alpha.clamp(0.0, 1.0)
        } else {
            defaults.temporal_alpha
        };
        let floor_gamma = if settings.floor_gamma.is_finite() {
            settings.floor_gamma.max(0.0)
        } else {
            defaults.floor_gamma
        };
        let pathtracer_guide_fraction = if settings.pathtracer_guide_fraction.is_finite() {
            settings.pathtracer_guide_fraction.clamp(0.0, 1.0)
        } else {
            defaults.pathtracer_guide_fraction
        };

        let mut flags = 0u32;
        if reset {
            flags |= FLAG_RESET;
        }
        if settings.include_emissives_in_probes {
            flags |= FLAG_INCLUDE_EMISSIVES;
        }
        if settings.recursive_multi_bounce {
            flags |= FLAG_RECURSIVE_MULTI_BOUNCE;
        }
        if has_prev_frame {
            flags |= FLAG_HAS_PREV_FRAME;
        }

        Self {
            min_corner: settings.min_corner.to_array(),
            extent: settings.extent,
            intervals,
            cascade_layout: layout,
            jitter_a: [jitter[0], jitter[1], jitter[2], jitter[3]],
            params: [
                jitter[4],
                temporal_alpha,
                floor_gamma,
                pathtracer_guide_fraction,
            ],
            control: [
                count,
                frame_index,
                flags,
                settings.max_probe_updates_per_frame,
            ],
        }
    }
}

/// Per-camera GPU buffers, cached bind groups, and temporal frame state for RCPG.
#[derive(Component)]
pub struct GuidingResources {
    pub uniforms: Buffer,
    pub ema_lum: Buffer,
    pub final_lum: Buffer,
    pub trace_lum: Buffer,
    pub vis_packed: Buffer,
    pub probe_life: Buffer,
    pub probe_history: Buffer,
    pub active_probes: Buffer,
    pub active_counts: Buffer,
    pub dispatch_indirect: Buffer,

    pub compact_bind_group: BindGroup,
    pub trace_bind_group: BindGroup,
    pub gather_bind_group: BindGroup,
    pub sample_bind_group: BindGroup,

    pub grid_log2: u32,
    pub cascade_count: u32,
    pub cascade_layout: [[u32; 4]; MAX_CASCADES],
    pub c0_probes: u64,
    pub total_probes: u64,
    pub total_texels: u64,

    pub frame_index: u32,
    pub has_prev_frame: bool,
    pub needs_gpu_reset: AtomicBool,
    pub has_dispatched_once: AtomicBool,
    pub prepared_frame_id: u32,
    pub last_dispatched_frame_id: AtomicU32,
    pub last_min_corner: Vec3,
    pub last_extent: f32,
}

/// Advances CPU-side frame/reset tracking for an existing [`GuidingResources`] without
/// clearing `needs_gpu_reset` until the GPU actually dispatches the reset frame.
///
/// Returns `(frame_index, reset, has_prev_frame)` to encode into [`GuidingUniforms`].
pub(crate) fn advance_prepared_frame_state(
    frame_index: &mut u32,
    has_prev_frame: &mut bool,
    prepared_frame_id: &mut u32,
    needs_gpu_reset: &AtomicBool,
    has_dispatched_once: &AtomicBool,
    trigger_reset: bool,
) -> (u32, bool, bool) {
    if trigger_reset {
        needs_gpu_reset.store(true, Ordering::Release);
        has_dispatched_once.store(false, Ordering::Release);
        *frame_index = 0;
    } else if has_dispatched_once.load(Ordering::Acquire) {
        *frame_index = frame_index.wrapping_add(1);
    }

    let reset = needs_gpu_reset.load(Ordering::Acquire);
    let has_prev = !reset && has_dispatched_once.load(Ordering::Acquire);
    *has_prev_frame = has_prev;

    let next = prepared_frame_id.wrapping_add(1);
    *prepared_frame_id = if next == u32::MAX { 0 } else { next };

    (*frame_index, reset, has_prev)
}

/// Records that the GPU compute passes for `prepared_frame_id` were dispatched.
pub(crate) fn mark_frame_dispatched(
    prepared_frame_id: u32,
    needs_gpu_reset: &AtomicBool,
    has_dispatched_once: &AtomicBool,
    last_dispatched_frame_id: &AtomicU32,
) {
    needs_gpu_reset.store(false, Ordering::Release);
    has_dispatched_once.store(true, Ordering::Release);
    last_dispatched_frame_id.store(prepared_frame_id, Ordering::Release);
}

/// Allocates per-camera [`GuidingResources`] and uploads [`GuidingUniforms`] each frame.
pub fn prepare_guiding_resources(
    mut query: Query<(
        Entity,
        &ExtractedRadianceCascadeGuiding,
        Option<&SolariLighting>,
        Option<&mut GuidingResources>,
    )>,
    guiding_pipelines: Option<Res<GuidingPipelines>>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut commands: Commands,
) {
    let Some(pipelines) = guiding_pipelines else {
        return;
    };

    for (entity, extracted, solari_lighting, guiding_resources) in &mut query {
        let settings = &extracted.settings;
        if !settings.is_valid() {
            warn!(
                "Skipping RadianceCascadeGuiding on camera {entity:?}: invalid bounding volume (min_corner={:?}, extent={}).",
                settings.min_corner, settings.extent
            );
            if guiding_resources.is_some() {
                commands.entity(entity).remove::<GuidingResources>();
            }
            continue;
        }

        let grid_log2 = settings.clamped_grid_log2();
        let solari_reset = solari_lighting.is_some_and(|s| s.reset);
        let requested_reset = extracted.pathtracer_reset || solari_reset;

        if let Some(mut resources) = guiding_resources
            && resources.grid_log2 == grid_log2
        {
            let volume_changed = resources.last_min_corner != settings.min_corner
                || resources.last_extent != settings.extent;
            let trigger_reset = requested_reset || volume_changed;
            if trigger_reset {
                resources.last_min_corner = settings.min_corner;
                resources.last_extent = settings.extent;
            }

            let res = &mut *resources;
            let (frame_index, reset, has_prev) = advance_prepared_frame_state(
                &mut res.frame_index,
                &mut res.has_prev_frame,
                &mut res.prepared_frame_id,
                &res.needs_gpu_reset,
                &res.has_dispatched_once,
                trigger_reset,
            );

            let uniforms = GuidingUniforms::new(settings, frame_index, reset, has_prev);
            render_queue.write_buffer(&res.uniforms, 0, bytemuck::bytes_of(&uniforms));
            continue;
        }

        // First allocation or `grid_log2` changed: create buffers and pre-built bind groups.
        let count = cascade_count(grid_log2);
        let layout = cascade_layout(grid_log2);
        let texel_count = total_texels(grid_log2);
        let probe_count = total_probes(grid_log2);
        let c0_size = 1u64 << grid_log2;
        let c0_probes = c0_size * c0_size * c0_size;

        let texel_bytes = texel_count * size_of::<f32>() as u64;
        let probe_bytes = probe_count * size_of::<u32>() as u64;

        let uniforms_data = GuidingUniforms::new(settings, 0, true, false);
        let uniforms = render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("solari_guiding_uniforms"),
            contents: bytemuck::bytes_of(&uniforms_data),
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        });

        let ema_lum = render_device.create_buffer(&BufferDescriptor {
            label: Some("solari_guiding_ema_lum"),
            size: texel_bytes,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let final_lum = render_device.create_buffer(&BufferDescriptor {
            label: Some("solari_guiding_final_lum"),
            size: texel_bytes,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let trace_lum = render_device.create_buffer(&BufferDescriptor {
            label: Some("solari_guiding_trace_lum"),
            size: texel_bytes,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let vis_packed = render_device.create_buffer(&BufferDescriptor {
            label: Some("solari_guiding_vis_packed"),
            size: texel_bytes,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let probe_life = render_device.create_buffer(&BufferDescriptor {
            label: Some("solari_guiding_probe_life"),
            size: probe_bytes,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let probe_history = render_device.create_buffer(&BufferDescriptor {
            label: Some("solari_guiding_probe_history"),
            size: probe_bytes,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let active_probes = render_device.create_buffer(&BufferDescriptor {
            label: Some("solari_guiding_active_probes"),
            size: probe_bytes,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let active_counts = render_device.create_buffer(&BufferDescriptor {
            label: Some("solari_guiding_active_counts"),
            size: ACTIVE_COUNTS_BUFFER_SIZE,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let dispatch_indirect = render_device.create_buffer(&BufferDescriptor {
            label: Some("solari_guiding_dispatch_indirect"),
            size: DISPATCH_INDIRECT_BUFFER_SIZE,
            usage: BufferUsages::STORAGE | BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });

        let compact_bind_group = render_device.create_bind_group(
            "solari_guiding_compact_bind_group",
            &pipeline_cache.get_bind_group_layout(&pipelines.compact_layout),
            &BindGroupEntries::sequential((
                uniforms.as_entire_binding(),
                probe_life.as_entire_binding(),
                probe_history.as_entire_binding(),
                active_probes.as_entire_binding(),
                active_counts.as_entire_binding(),
                dispatch_indirect.as_entire_binding(),
                ema_lum.as_entire_binding(),
                vis_packed.as_entire_binding(),
            )),
        );

        let trace_bind_group = render_device.create_bind_group(
            "solari_guiding_trace_bind_group",
            &pipeline_cache.get_bind_group_layout(&pipelines.trace_layout),
            &BindGroupEntries::sequential((
                uniforms.as_entire_binding(),
                trace_lum.as_entire_binding(),
                vis_packed.as_entire_binding(),
                active_probes.as_entire_binding(),
                active_counts.as_entire_binding(),
                ema_lum.as_entire_binding(),
                probe_history.as_entire_binding(),
            )),
        );

        let gather_bind_group = render_device.create_bind_group(
            "solari_guiding_gather_bind_group",
            &pipeline_cache.get_bind_group_layout(&pipelines.gather_layout),
            &BindGroupEntries::sequential((
                uniforms.as_entire_binding(),
                trace_lum.as_entire_binding(),
                ema_lum.as_entire_binding(),
                final_lum.as_entire_binding(),
                vis_packed.as_entire_binding(),
                active_probes.as_entire_binding(),
                active_counts.as_entire_binding(),
                probe_history.as_entire_binding(),
            )),
        );

        let sample_bind_group = render_device.create_bind_group(
            "solari_guiding_sample_bind_group",
            &pipeline_cache.get_bind_group_layout(&pipelines.sample_layout),
            &BindGroupEntries::sequential((
                uniforms.as_entire_binding(),
                final_lum.as_entire_binding(),
                vis_packed.as_entire_binding(),
                probe_life.as_entire_binding(),
                probe_history.as_entire_binding(),
            )),
        );

        commands.entity(entity).insert(GuidingResources {
            uniforms,
            ema_lum,
            final_lum,
            trace_lum,
            vis_packed,
            probe_life,
            probe_history,
            active_probes,
            active_counts,
            dispatch_indirect,
            compact_bind_group,
            trace_bind_group,
            gather_bind_group,
            sample_bind_group,
            grid_log2,
            cascade_count: count,
            cascade_layout: layout,
            c0_probes,
            total_probes: probe_count,
            total_texels: texel_count,
            frame_index: 0,
            has_prev_frame: false,
            needs_gpu_reset: AtomicBool::new(true),
            has_dispatched_once: AtomicBool::new(false),
            prepared_frame_id: 0,
            last_dispatched_frame_id: AtomicU32::new(u32::MAX),
            last_min_corner: settings.min_corner,
            last_extent: settings.extent,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guiding_uniforms_size_and_pod() {
        assert_eq!(size_of::<GuidingUniforms>(), 224);
        assert_eq!(size_of::<GuidingUniforms>() % 16, 0);

        let settings = RadianceCascadeGuiding::default();
        let u = GuidingUniforms::new(&settings, 7, false, true);
        let bytes = bytemuck::bytes_of(&u);
        assert_eq!(bytes.len(), 224);
        assert_eq!(u.control[0], 4); // grid_log2=5 -> 4 cascades
        assert_eq!(u.control[1], 7);
        assert_eq!(
            u.control[2],
            FLAG_RECURSIVE_MULTI_BOUNCE | FLAG_HAS_PREV_FRAME
        );
        assert_eq!(u.control[3], 32768);
    }

    #[test]
    fn cascade_intervals_monotonic_and_exact() {
        let extent = 16.0;

        // grid_log2 = 5: 4 cascades (32^3 .. 4^3)
        let iv5 = compute_cascade_intervals(extent, 5);
        assert_eq!(iv5[0][0], 0.0);
        for c in 0..4 {
            let [t_start, t_end, cell_size, ang] = iv5[c];
            assert!(t_start.is_finite() && t_end.is_finite());
            assert!(t_end > t_start, "cascade {c}: {t_end} <= {t_start}");
            if c > 0 {
                let expected_l = (1u32 << (c - 1)) as f32 * extent / 32.0;
                let expected_start = expected_l / bevy_math::ops::sin(OCTAHEDRAL_THETA_MIN[c]);
                assert!((t_start - expected_start).abs() < 1e-6);
                assert_eq!(t_start, iv5[c - 1][1]);
            }
            assert!((cell_size - extent * (1u32 << c) as f32 / 32.0).abs() < 1e-6);
            assert_eq!(ang, (4u32 << c) as f32);
        }
        assert_eq!(iv5[3][1], RAY_T_MAX);
        assert_eq!(iv5[4], [0.0; 4]);

        // grid_log2 = 6: 5 cascades (64^3 .. 4^3)
        let iv6 = compute_cascade_intervals(extent, 6);
        assert_eq!(iv6[0][0], 0.0);
        for c in 0..5 {
            let [t_start, t_end, _, ang] = iv6[c];
            assert!(t_end > t_start);
            if c > 0 {
                let expected_l = (1u32 << (c - 1)) as f32 * extent / 64.0;
                let expected_start = expected_l / bevy_math::ops::sin(OCTAHEDRAL_THETA_MIN[c]);
                assert!((t_start - expected_start).abs() < 1e-6);
                assert_eq!(t_start, iv6[c - 1][1]);
            }
            assert_eq!(ang, (4u32 << c) as f32);
        }
        assert_eq!(iv6[4][1], RAY_T_MAX);
    }

    #[test]
    fn buffer_sizes_within_128_mib() {
        for grid_log2 in MIN_GRID_LOG2..=MAX_GRID_LOG2 {
            let texels = total_texels(grid_log2);
            let probes = total_probes(grid_log2);
            let texel_bytes = texels * 4;
            let probe_bytes = probes * 4;

            assert!(texel_bytes <= MAX_STORAGE_BUFFER_BINDING_SIZE);
            assert!(probe_bytes <= MAX_STORAGE_BUFFER_BINDING_SIZE);

            let layout = cascade_layout(grid_log2);
            let count = cascade_count(grid_log2) as usize;
            let last = layout[count - 1];
            let last_probes = (last[2] as u64).pow(3);
            let last_texels = last_probes * (last[3] as u64).pow(2);
            assert_eq!(last[0] as u64 + last_texels, texels);
            assert_eq!(last[1] as u64 + last_probes, probes);
        }

        // Exact expected counts for 32^3 and 64^3
        assert_eq!(total_texels(5), 983_040); // 3.75 MiB per f32 buffer
        assert_eq!(total_probes(5), 37_440);
        assert_eq!(total_texels(6), 8_126_464); // 31.00 MiB per f32 buffer
        assert_eq!(total_probes(6), 299_584);
    }

    #[test]
    fn r5_jitter_strictly_in_unit_interval() {
        let mut means = [0.0f64; 5];
        let samples = 4096u32;
        for frame in 0..samples {
            let j = r5_jitter(frame);
            for (k, &v) in j.iter().enumerate() {
                assert!(
                    (0.0..1.0).contains(&v),
                    "frame {frame}, dim {k}: {v} not in [0, 1)"
                );
                means[k] += v as f64;
            }
        }
        // Quasirandom mean over 4096 frames should be very close to 0.5, and
        // 2D direction jitter `(jitter[3], jitter[4])` must populate all 4 quadrants
        // (guards against accidentally using phi_4 where a4 + a5 == 1).
        for (k, mean) in means.iter().enumerate() {
            let avg = *mean / samples as f64;
            assert!((avg - 0.5).abs() < 0.01, "dim {k}: mean {avg} drifted");
        }
        let mut dir_quadrants = [0u32; 4];
        for frame in 0..256u32 {
            let j = r5_jitter(frame);
            let q = ((j[3] >= 0.5) as usize) | (((j[4] >= 0.5) as usize) << 1);
            dir_quadrants[q] += 1;
        }
        for (q, &count) in dir_quadrants.iter().enumerate() {
            assert!(
                count >= 40,
                "dir jitter quadrant {q} underpopulated ({count}/256)"
            );
        }

        // Edge frame indices
        for frame in [u32::MAX - 2, u32::MAX - 1, u32::MAX] {
            for v in r5_jitter(frame) {
                assert!((0.0..1.0).contains(&v));
            }
        }
    }

    #[test]
    fn guiding_validation_and_clamping() {
        let default = RadianceCascadeGuiding::default();
        assert!(default.is_valid());
        assert_eq!(default.clamped_grid_log2(), 5);

        let bad_extent = RadianceCascadeGuiding {
            extent: 0.0,
            ..default
        };
        assert!(!bad_extent.is_valid());

        let nan_extent = RadianceCascadeGuiding {
            extent: f32::NAN,
            ..default
        };
        assert!(!nan_extent.is_valid());

        let huge_corner = RadianceCascadeGuiding {
            min_corner: Vec3::splat(f32::MAX),
            extent: 16.0,
            ..default
        };
        assert!(!huge_corner.is_valid());

        let huge_extent = RadianceCascadeGuiding {
            extent: 1.0e37,
            ..default
        };
        assert!(!huge_extent.is_valid());

        let max_valid_extent = RadianceCascadeGuiding {
            extent: MAX_GUIDING_EXTENT,
            ..default
        };
        assert!(max_valid_extent.is_valid());
        for grid_log2 in MIN_GRID_LOG2..=MAX_GRID_LOG2 {
            let count = cascade_count(grid_log2) as usize;
            let iv = compute_cascade_intervals(MAX_GUIDING_EXTENT, grid_log2);
            for (c, &[t_start, t_end, cell_size, ang]) in iv.iter().enumerate().take(count) {
                assert!(
                    t_start.is_finite()
                        && t_end.is_finite()
                        && cell_size.is_finite()
                        && ang.is_finite(),
                    "grid_log2={grid_log2}, cascade={c}: non-finite interval"
                );
                assert!(
                    t_end > t_start,
                    "grid_log2={grid_log2}, cascade={c}: {t_end} <= {t_start}"
                );
            }
        }

        let low_log2 = RadianceCascadeGuiding {
            grid_log2: 2,
            ..default
        };
        assert_eq!(low_log2.clamped_grid_log2(), MIN_GRID_LOG2);

        let high_log2 = RadianceCascadeGuiding {
            grid_log2: 9,
            ..default
        };
        assert_eq!(high_log2.clamped_grid_log2(), MAX_GRID_LOG2);
    }

    #[test]
    fn lifecycle_reset_warmup_and_dual_consumer_dedup() {
        let mut frame_index = 0u32;
        let mut has_prev_frame = false;
        let mut prepared_frame_id = 0u32;
        let needs_gpu_reset = AtomicBool::new(true);
        let has_dispatched_once = AtomicBool::new(false);
        let last_dispatched_frame_id = AtomicU32::new(u32::MAX);

        // Warmup frame while pipelines are still compiling: reset must remain pending
        // and frame_index must not advance before the GPU has ever dispatched.
        let (idx, reset, has_prev) = advance_prepared_frame_state(
            &mut frame_index,
            &mut has_prev_frame,
            &mut prepared_frame_id,
            &needs_gpu_reset,
            &has_dispatched_once,
            false,
        );
        assert_eq!((idx, reset, has_prev), (0, true, false));
        assert_eq!(prepared_frame_id, 1);
        assert_ne!(
            last_dispatched_frame_id.load(Ordering::Acquire),
            prepared_frame_id
        );

        // First GPU dispatch completes the reset frame.
        mark_frame_dispatched(
            prepared_frame_id,
            &needs_gpu_reset,
            &has_dispatched_once,
            &last_dispatched_frame_id,
        );
        // Second consumer on the same camera/frame sees matching prepared_frame_id.
        assert_eq!(
            last_dispatched_frame_id.load(Ordering::Acquire),
            prepared_frame_id
        );

        // Next normal frame advances frame_index and enables has_prev_frame.
        let (idx, reset, has_prev) = advance_prepared_frame_state(
            &mut frame_index,
            &mut has_prev_frame,
            &mut prepared_frame_id,
            &needs_gpu_reset,
            &has_dispatched_once,
            false,
        );
        assert_eq!((idx, reset, has_prev), (1, false, true));
        assert_eq!(prepared_frame_id, 2);
        assert_ne!(
            last_dispatched_frame_id.load(Ordering::Acquire),
            prepared_frame_id
        );

        // Mid-run reset re-arms needs_gpu_reset, clears has_dispatched_once, zeroes frame_index.
        let (idx, reset, has_prev) = advance_prepared_frame_state(
            &mut frame_index,
            &mut has_prev_frame,
            &mut prepared_frame_id,
            &needs_gpu_reset,
            &has_dispatched_once,
            true,
        );
        assert_eq!((idx, reset, has_prev), (0, true, false));
        assert!(needs_gpu_reset.load(Ordering::Acquire));
        assert!(!has_dispatched_once.load(Ordering::Acquire));

        // Sentinel wraparound: prepared_frame_id skips u32::MAX.
        prepared_frame_id = u32::MAX - 1;
        advance_prepared_frame_state(
            &mut frame_index,
            &mut has_prev_frame,
            &mut prepared_frame_id,
            &needs_gpu_reset,
            &has_dispatched_once,
            false,
        );
        assert_eq!(prepared_frame_id, 0);
    }
}
