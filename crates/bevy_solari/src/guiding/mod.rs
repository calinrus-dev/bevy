mod extract;
pub mod prepare;

#[cfg(test)]
mod math_tests;

pub use extract::ExtractedRadianceCascadeGuiding;
pub use prepare::{
    cascade_count, cascade_layout, compute_cascade_intervals, r5_jitter, total_probes,
    total_texels, GuidingResources, GuidingUniforms, ACTIVE_COUNTS_BUFFER_SIZE, C0_ANGULAR_RES,
    DISPATCH_INDIRECT_BUFFER_SIZE, DISPATCH_INDIRECT_STRIDE, FLAG_HAS_PREV_FRAME,
    FLAG_INCLUDE_EMISSIVES, FLAG_RECURSIVE_MULTI_BOUNCE, FLAG_RESET, MAX_CASCADES, MAX_GRID_LOG2,
    MAX_GUIDING_EXTENT, MAX_STORAGE_BUFFER_BINDING_SIZE, MIN_GRID_LOG2, OCTAHEDRAL_THETA_MIN,
    PROBE_LIFETIME, RAY_T_MAX,
};

use crate::{scene::RaytracingSceneBindings, SolariPlugins};
use alloc::vec;
use bevy_app::{App, Plugin};
use bevy_asset::{embedded_asset, load_embedded_asset, AssetServer};
use bevy_ecs::{
    component::Component,
    reflect::ReflectComponent,
    resource::Resource,
    schedule::IntoScheduleConfigs,
    system::{Commands, Res},
};
use bevy_math::Vec3;
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_render::{
    diagnostic::RecordDiagnostics,
    init_gpu_resource,
    render_resource::{
        binding_types::{
            storage_buffer_read_only_sized, storage_buffer_sized, uniform_buffer_sized,
        },
        BindGroup, BindGroupLayoutDescriptor, BindGroupLayoutEntries, CachedComputePipelineId,
        ComputePass, ComputePipelineDescriptor, PipelineCache, ShaderStages,
    },
    renderer::RenderDevice,
    ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems,
};
use bevy_shader::load_shader_library;
use bevy_utils::default;
use core::{num::NonZeroU64, sync::atomic::Ordering};
use extract::extract_guiding;
use prepare::{mark_frame_dispatched, prepare_guiding_resources};
use tracing::warn;
use wgpu::CommandEncoder;

/// Radiance Cascade Path Guiding (RCPG) plugin for Bevy Solari.
///
/// Registers the guiding WESL libraries and compute passes so cameras with
/// [`RadianceCascadeGuiding`] can guide indirect bounce sampling in both
/// realtime [`SolariLighting`](crate::realtime::SolariLighting) and
/// [`Pathtracer`](crate::pathtracer::Pathtracer).
pub struct GuidingPlugin;

impl Plugin for GuidingPlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "octahedral.wesl");
        load_shader_library!(app, "ltc.wesl");
        load_shader_library!(app, "grid.wesl");
        load_shader_library!(app, "traverse.wesl");
        embedded_asset!(app, "compact.wesl");
        embedded_asset!(app, "trace.wesl");
        embedded_asset!(app, "gather.wesl");
    }

    fn finish(&self, app: &mut App) {
        let render_app = app.sub_app_mut(RenderApp);
        let features = render_app.world().resource::<RenderDevice>().features();
        if !features.contains(SolariPlugins::required_wgpu_features()) {
            warn!(
                "GuidingPlugin not loaded. GPU lacks support for required features: {:?}.",
                SolariPlugins::required_wgpu_features().difference(features)
            );
            return;
        }

        render_app
            .add_systems(
                RenderStartup,
                init_guiding_pipelines.after(init_gpu_resource::<RaytracingSceneBindings>),
            )
            .add_systems(ExtractSchedule, extract_guiding)
            .add_systems(
                Render,
                prepare_guiding_resources.in_set(RenderSystems::PrepareResources),
            );
    }
}

/// Enables Radiance Cascade Path Guiding (RCPG) on a 3D camera entity.
///
/// Attach alongside [`SolariLighting`](crate::realtime::SolariLighting) or
/// [`Pathtracer`](crate::pathtracer::Pathtracer) to guide indirect path bounces
/// using a sparse 3D hierarchy of octahedral radiance cascades (Ikkala et al. 2026).
#[derive(Component, Clone, Copy, PartialEq, Debug, Reflect)]
#[reflect(Component, Default, Clone)]
pub struct RadianceCascadeGuiding {
    /// Minimum world-space corner of the bounding cube.
    pub min_corner: Vec3,
    /// Side length of the bounding cube in world units (`0 < extent <= 1e12`, finite).
    pub extent: f32,
    /// Log2 of cascade-0 spatial resolution: `5` => `32^3` (4 cascades, ~15.5 MiB),
    /// `6` => `64^3` (5 cascades, ~127.5 MiB). Clamped to `4..=6`.
    pub grid_log2: u32,
    /// EMA blend ratio alpha (default `1.0 / 30.0`).
    pub temporal_alpha: f32,
    /// Anti-zero luminance floor gamma (default `0.05`).
    pub floor_gamma: f32,
    /// Max active probes updated per cascade per frame (default `32768`, `0` = all).
    pub max_probe_updates_per_frame: u32,
    /// Guide selection probability for defensive MIS in `Pathtracer` (default `0.75`,
    /// 25% defensive BRDF mixture + 75% RCPG product guiding).
    /// Ignored in realtime Solari, which uses an 85% RCPG / 15% BRDF defensive mixture
    /// to cap edge and moving-light fireflies while preserving product concentration.
    pub pathtracer_guide_fraction: f32,
    /// Whether to include direct emissive hits in cascade probes (default `false` when NEE handles emissives).
    pub include_emissives_in_probes: bool,
    /// Whether to shade probe hits recursively with previous frame's C0 cascade (default `true`).
    pub recursive_multi_bounce: bool,
}

impl Default for RadianceCascadeGuiding {
    fn default() -> Self {
        Self {
            min_corner: Vec3::splat(-8.0),
            extent: 16.0,
            grid_log2: 5,
            temporal_alpha: 1.0 / 30.0,
            floor_gamma: 0.05,
            max_probe_updates_per_frame: 32768,
            pathtracer_guide_fraction: 0.75,
            include_emissives_in_probes: false,
            recursive_multi_bounce: true,
        }
    }
}

impl RadianceCascadeGuiding {
    /// Returns `true` if the bounding volume is finite, positive, and within [`MAX_GUIDING_EXTENT`].
    pub fn is_valid(&self) -> bool {
        if !self.min_corner.is_finite()
            || !self.extent.is_finite()
            || self.extent <= 0.0
            || self.extent > MAX_GUIDING_EXTENT
        {
            return false;
        }
        let max_corner = self.min_corner + Vec3::splat(self.extent);
        max_corner.is_finite() && max_corner.cmpgt(self.min_corner).all()
    }

    /// Returns `grid_log2` clamped to the supported range [`MIN_GRID_LOG2`]`..=`[`MAX_GRID_LOG2`].
    pub fn clamped_grid_log2(&self) -> u32 {
        self.grid_log2.clamp(MIN_GRID_LOG2, MAX_GRID_LOG2)
    }
}

/// Returns the shared sampling bind group layout attached at `@group(2)` (pathtracer /
/// non-DLSS realtime) or `@group(3)` (DLSS-RR realtime) by guiding consumers.
pub fn guiding_sample_bind_group_layout() -> BindGroupLayoutDescriptor {
    let uniforms_size = NonZeroU64::new(size_of::<GuidingUniforms>() as u64);
    BindGroupLayoutDescriptor::new(
        "solari_guiding_sample_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer_sized(false, uniforms_size),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_read_only_sized(false, None),
            ),
        ),
    )
}

/// Resource holding all RCPG compute pipeline handles and bind group layout descriptors.
#[derive(Resource)]
pub struct GuidingPipelines {
    pub compact_layout: BindGroupLayoutDescriptor,
    pub trace_layout: BindGroupLayoutDescriptor,
    pub gather_layout: BindGroupLayoutDescriptor,
    pub sample_layout: BindGroupLayoutDescriptor,

    reset_active_counts_pipeline: CachedComputePipelineId,
    reset_upper_life_pipeline: CachedComputePipelineId,
    decay_c0_pipeline: CachedComputePipelineId,
    propagate_compact_pipelines: [CachedComputePipelineId; MAX_CASCADES - 1],
    write_dispatch_indirect_pipeline: CachedComputePipelineId,

    trace_pipelines: [CachedComputePipelineId; MAX_CASCADES],
    bootstrap_pipelines: [CachedComputePipelineId; MAX_CASCADES],
    gather_pipelines: [CachedComputePipelineId; MAX_CASCADES],
}

/// Initializes all RCPG compute pipelines at render startup.
pub fn init_guiding_pipelines(
    mut commands: Commands,
    pipeline_cache: Res<PipelineCache>,
    scene_bindings: Res<RaytracingSceneBindings>,
    asset_server: Res<AssetServer>,
) {
    let uniforms_size = NonZeroU64::new(size_of::<GuidingUniforms>() as u64);

    let compact_layout = BindGroupLayoutDescriptor::new(
        "solari_guiding_compact_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer_sized(false, uniforms_size),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
            ),
        ),
    );

    let trace_layout = BindGroupLayoutDescriptor::new(
        "solari_guiding_trace_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer_sized(false, uniforms_size),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
            ),
        ),
    );

    let gather_layout = BindGroupLayoutDescriptor::new(
        "solari_guiding_gather_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer_sized(false, uniforms_size),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_read_only_sized(false, None),
            ),
        ),
    );

    let sample_layout = guiding_sample_bind_group_layout();

    let compact_shader = load_embedded_asset!(asset_server.as_ref(), "compact.wesl");
    let trace_shader = load_embedded_asset!(asset_server.as_ref(), "trace.wesl");
    let gather_shader = load_embedded_asset!(asset_server.as_ref(), "gather.wesl");

    let queue_compact = |label: &'static str, entry_point: &'static str| {
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(label.into()),
            layout: vec![compact_layout.clone()],
            shader: compact_shader.clone(),
            entry_point: Some(entry_point.into()),
            ..default()
        })
    };

    let queue_trace = |label: &'static str, entry_point: &'static str| {
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(label.into()),
            layout: vec![
                scene_bindings.bind_group_layout.clone(),
                trace_layout.clone(),
            ],
            shader: trace_shader.clone(),
            entry_point: Some(entry_point.into()),
            ..default()
        })
    };

    let queue_gather = |label: &'static str, entry_point: &'static str| {
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(label.into()),
            layout: vec![gather_layout.clone()],
            shader: gather_shader.clone(),
            entry_point: Some(entry_point.into()),
            ..default()
        })
    };

    commands.insert_resource(GuidingPipelines {
        compact_layout: compact_layout.clone(),
        trace_layout: trace_layout.clone(),
        gather_layout: gather_layout.clone(),
        sample_layout,
        reset_active_counts_pipeline: queue_compact(
            "solari_guiding_reset_active_counts",
            "reset_active_counts",
        ),
        reset_upper_life_pipeline: queue_compact(
            "solari_guiding_reset_upper_life",
            "reset_upper_life",
        ),
        decay_c0_pipeline: queue_compact("solari_guiding_decay_c0", "decay_c0"),
        propagate_compact_pipelines: [
            queue_compact(
                "solari_guiding_propagate_compact_c1",
                "propagate_and_compact_c1",
            ),
            queue_compact(
                "solari_guiding_propagate_compact_c2",
                "propagate_and_compact_c2",
            ),
            queue_compact(
                "solari_guiding_propagate_compact_c3",
                "propagate_and_compact_c3",
            ),
            queue_compact(
                "solari_guiding_propagate_compact_c4",
                "propagate_and_compact_c4",
            ),
        ],
        write_dispatch_indirect_pipeline: queue_compact(
            "solari_guiding_write_dispatch_indirect",
            "write_dispatch_indirect",
        ),
        trace_pipelines: [
            queue_trace("solari_guiding_trace_c0", "trace_c0"),
            queue_trace("solari_guiding_trace_c1", "trace_c1"),
            queue_trace("solari_guiding_trace_c2", "trace_c2"),
            queue_trace("solari_guiding_trace_c3", "trace_c3"),
            queue_trace("solari_guiding_trace_c4", "trace_c4"),
        ],
        bootstrap_pipelines: [
            queue_gather("solari_guiding_bootstrap_c0", "bootstrap_c0"),
            queue_gather("solari_guiding_bootstrap_c1", "bootstrap_c1"),
            queue_gather("solari_guiding_bootstrap_c2", "bootstrap_c2"),
            queue_gather("solari_guiding_bootstrap_c3", "bootstrap_c3"),
            queue_gather("solari_guiding_bootstrap_c4", "bootstrap_c4"),
        ],
        gather_pipelines: [
            queue_gather("solari_guiding_gather_c0", "gather_c0"),
            queue_gather("solari_guiding_gather_c1", "gather_c1"),
            queue_gather("solari_guiding_gather_c2", "gather_c2"),
            queue_gather("solari_guiding_gather_c3", "gather_c3"),
            queue_gather("solari_guiding_gather_c4", "gather_c4"),
        ],
    });
}

/// Returns `true` if all RCPG compute pipelines (`compact`, `trace`, `bootstrap`, `gather`)
/// required for `0..cascade_count` have finished compiling in `pipeline_cache`.
pub fn guiding_pipelines_ready(
    pipelines: &GuidingPipelines,
    pipeline_cache: &PipelineCache,
    cascade_count: u32,
) -> bool {
    let cascade_count = (cascade_count as usize).min(MAX_CASCADES);
    if cascade_count == 0 {
        return false;
    }

    if pipeline_cache
        .get_compute_pipeline(pipelines.reset_active_counts_pipeline)
        .is_none()
        || pipeline_cache
            .get_compute_pipeline(pipelines.reset_upper_life_pipeline)
            .is_none()
        || pipeline_cache
            .get_compute_pipeline(pipelines.decay_c0_pipeline)
            .is_none()
        || pipeline_cache
            .get_compute_pipeline(pipelines.write_dispatch_indirect_pipeline)
            .is_none()
    {
        return false;
    }

    for c in 1..cascade_count {
        if pipeline_cache
            .get_compute_pipeline(pipelines.propagate_compact_pipelines[c - 1])
            .is_none()
        {
            return false;
        }
    }

    for c in 0..cascade_count {
        if pipeline_cache
            .get_compute_pipeline(pipelines.trace_pipelines[c])
            .is_none()
            || pipeline_cache
                .get_compute_pipeline(pipelines.bootstrap_pipelines[c])
                .is_none()
            || pipeline_cache
                .get_compute_pipeline(pipelines.gather_pipelines[c])
                .is_none()
        {
            return false;
        }
    }

    true
}

/// Records the full RCPG per-frame update sequence
/// (`compact -> trace c=0..N-1 -> bootstrap+gather c=N-1..0`)
/// inside an active compute pass, wrapped in GPU diagnostic time spans.
///
/// Returns `true` if all pipelines for `resources.cascade_count` were ready and recorded
/// (or were already dispatched earlier this frame for the same camera), or `false`
/// (recording nothing and leaving reset/dispatch state untouched) if any pipeline is still compiling.
///
/// Note: This modifies bind groups `0` and `1` on `pass`; callers should re-bind their own
/// bind groups before subsequent dispatches in the same compute pass.
pub fn record_guiding_passes<D: RecordDiagnostics>(
    pass: &mut ComputePass<'_>,
    diagnostics: &D,
    pipelines: &GuidingPipelines,
    pipeline_cache: &PipelineCache,
    scene_bind_group: &BindGroup,
    resources: &GuidingResources,
) -> bool {
    let cascade_count = (resources.cascade_count as usize).min(MAX_CASCADES);
    if cascade_count == 0 {
        return false;
    }

    let (
        Some(reset_active_counts),
        Some(reset_upper_life),
        Some(decay_c0),
        Some(write_dispatch_indirect),
    ) = (
        pipeline_cache.get_compute_pipeline(pipelines.reset_active_counts_pipeline),
        pipeline_cache.get_compute_pipeline(pipelines.reset_upper_life_pipeline),
        pipeline_cache.get_compute_pipeline(pipelines.decay_c0_pipeline),
        pipeline_cache.get_compute_pipeline(pipelines.write_dispatch_indirect_pipeline),
    )
    else {
        return false;
    };

    let mut propagate_compact = [None; MAX_CASCADES - 1];
    for c in 1..cascade_count {
        let Some(p) =
            pipeline_cache.get_compute_pipeline(pipelines.propagate_compact_pipelines[c - 1])
        else {
            return false;
        };
        propagate_compact[c - 1] = Some(p);
    }

    let mut trace = [None; MAX_CASCADES];
    let mut bootstrap = [None; MAX_CASCADES];
    let mut gather = [None; MAX_CASCADES];
    for c in 0..cascade_count {
        let (Some(tp), Some(bp), Some(gp)) = (
            pipeline_cache.get_compute_pipeline(pipelines.trace_pipelines[c]),
            pipeline_cache.get_compute_pipeline(pipelines.bootstrap_pipelines[c]),
            pipeline_cache.get_compute_pipeline(pipelines.gather_pipelines[c]),
        ) else {
            return false;
        };
        trace[c] = Some(tp);
        bootstrap[c] = Some(bp);
        gather[c] = Some(gp);
    }

    if resources.last_dispatched_frame_id.load(Ordering::Acquire) == resources.prepared_frame_id {
        return true;
    }

    // 1. Compact & propagate active probes bottom-up (C0 -> C_{N-1}).
    let d = diagnostics.time_span(pass, "solari_guiding/compact");
    pass.set_bind_group(0, &resources.compact_bind_group, &[]);

    pass.set_pipeline(reset_active_counts);
    pass.dispatch_workgroups(1, 1, 1);

    let upper_probes = resources.total_probes.saturating_sub(resources.c0_probes) as u32;
    if upper_probes > 0 {
        pass.set_pipeline(reset_upper_life);
        pass.dispatch_workgroups(upper_probes.div_ceil(64), 1, 1);
    }

    pass.set_pipeline(decay_c0);
    pass.dispatch_workgroups((resources.c0_probes as u32).div_ceil(64), 1, 1);

    for c in 1..cascade_count {
        let size = resources.cascade_layout[c][2];
        let probes = size * size * size;
        pass.set_pipeline(propagate_compact[c - 1].unwrap());
        pass.dispatch_workgroups(probes.div_ceil(64), 1, 1);
    }

    pass.set_pipeline(write_dispatch_indirect);
    pass.dispatch_workgroups(1, 1, 1);
    d.end(pass);

    // 2. Trace active probes across all cascades (C0 .. C_{N-1}).
    let d = diagnostics.time_span(pass, "solari_guiding/trace");
    pass.set_bind_group(0, scene_bind_group, &[]);
    pass.set_bind_group(1, &resources.trace_bind_group, &[]);
    for (c, pipeline) in trace.iter().enumerate().take(cascade_count) {
        pass.set_pipeline(pipeline.unwrap());
        pass.dispatch_workgroups_indirect(
            &resources.dispatch_indirect,
            c as u64 * DISPATCH_INDIRECT_STRIDE,
        );
    }
    d.end(pass);

    // 3. Bootstrap cold probes & gather/filter top-down (C_{N-1} .. C0).
    let d = diagnostics.time_span(pass, "solari_guiding/gather");
    pass.set_bind_group(0, &resources.gather_bind_group, &[]);
    for c in (0..cascade_count).rev() {
        let indirect_offset = c as u64 * DISPATCH_INDIRECT_STRIDE;
        pass.set_pipeline(bootstrap[c].unwrap());
        pass.dispatch_workgroups_indirect(&resources.dispatch_indirect, indirect_offset);
        pass.set_pipeline(gather[c].unwrap());
        pass.dispatch_workgroups_indirect(&resources.dispatch_indirect, indirect_offset);
    }
    d.end(pass);

    mark_frame_dispatched(
        resources.prepared_frame_id,
        &resources.needs_gpu_reset,
        &resources.has_dispatched_once,
        &resources.last_dispatched_frame_id,
    );

    true
}

/// Records GPU readback diagnostics for the cascade-0 active probe count.
///
/// Must be called after ending the compute pass that invoked [`record_guiding_passes`].
pub fn record_guiding_diagnostics<D: RecordDiagnostics>(
    command_encoder: &mut CommandEncoder,
    diagnostics: &D,
    resources: &GuidingResources,
) {
    diagnostics.record_u32(
        command_encoder,
        &resources.active_counts.slice(0..size_of::<u32>() as u64),
        "solari_guiding/c0_active_probes",
    );
}
