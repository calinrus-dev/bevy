// Radiance Cascade Path Guiding (RCPG) — sparse active probe ray tracing pass.
// Uses R5 5D quasirandom jitter, double-sided-aware hit shading, NEE-aware emissive control,
// top-cascade environment map sampling, and optional recursive C0 multi-bounce shading.

import bevy_core_pipeline::tonemapping::tonemapping_luminance as luminance;
import package::scene::bindings::{
    light_sources,
    RAY_T_MIN,
    resolve_ray_hit_full,
    trace_ray,
};
import package::scene::brdf::{
    evaluate_diffuse_brdf,
    F_AB,
};
import package::scene::sampling::{
    emission_cone_attenuation,
    generate_random_light_sample,
    LightContribution,
    ResolvedLightSample,
    sample_environment_map_light,
    trace_visibility,
};
import package::guiding::grid::{
    GuidingUniforms,
    grid_contains_rcpg,
    guiding_flag_has_prev,
    guiding_flag_include_emissives,
    guiding_flag_recursive,
    probe_coord_from_linear,
    probe_global_index,
    probe_linear_index,
    visible_probe_fast,
};
import package::guiding::octahedral::{
    create_ltc_tangent_space,
    uv_to_direction_rcpg,
};
import package::guiding::ltc::integrate_quad_diffuse;

enable wgpu_ray_query;

@group(1) @binding(0) var<uniform> guiding: GuidingUniforms;
@group(1) @binding(1) var<storage, read_write> trace_lum: array<f32>;
@group(1) @binding(2) var<storage, read_write> vis_packed: array<u32>;
@group(1) @binding(3) var<storage, read> active_probes: array<u32>;
@group(1) @binding(4) var<storage, read> active_counts: array<u32>;
@group(1) @binding(5) var<storage, read> prev_ema_lum: array<f32>;
@group(1) @binding(6) var<storage, read> probe_history: array<u32>;

// R5 quasirandom step constants (a_k = 1 / phi_5^k, where phi_5^6 = phi_5 + 1)
// used to stratify extra cold-start samples in 5D (3D cell origin + 2D texel direction).
const R5_ORIGIN_STEP: vec3<f32> = vec3<f32>(0.88127146, 0.77663939, 0.68443013);
const R5_DIR_STEP: vec2<f32> = vec2<f32>(0.60316874, 0.53155539);
const MAX_TRACE_LUMINANCE: f32 = 1e6;

fn is_finite_f32(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn sanitize_luminance(lum: f32) -> f32 {
    return select(0.0, clamp(lum, 0.0, MAX_TRACE_LUMINANCE), is_finite_f32(lum) && lum > 0.0);
}

fn pcg_seed(idx: u32, frame_index: u32, cascade: u32) -> u32 {
    var state = (idx * 747796405u + 2891336453u) ^ (frame_index * 277803737u + cascade * 1597334677u);
    state = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (state >> 22u) ^ state;
}

/// Evaluates `ResolvedLightSample` identically to `scene::sampling::calculate_resolved_light_contribution`,
/// intentionally omitting per-view atmosphere transmittance so `trace_bind_group` remains view-independent
/// for scalar luminance guidance (`@group(1) @binding(0..6)` only).
fn calculate_probe_light_contribution(
    resolved_light_sample: ResolvedLightSample,
    ray_origin: vec3<f32>,
) -> LightContribution {
    let ray = resolved_light_sample.world_position.xyz - (resolved_light_sample.world_position.w * ray_origin);
    let light_distance = max(length(ray), 1e-4);
    let wi = ray / light_distance;

    let cos_theta_light = saturate(dot(-wi, resolved_light_sample.world_normal));
    let light_distance_squared = light_distance * light_distance;

    var emission = select(1.0, cos_theta_light, resolved_light_sample.emission_cosine_exponent == 1.0);
    emission *= emission_cone_attenuation(
        dot(-wi, resolved_light_sample.emission_axis),
        resolved_light_sample.cone_cos_inner,
        resolved_light_sample.cone_cos_outer,
    );

    let radiance = resolved_light_sample.radiance * (emission / light_distance_squared);
    let inverse_solid_angle_pdf = resolved_light_sample.inverse_pdf * (cos_theta_light / light_distance_squared);

    return LightContribution(
        radiance,
        resolved_light_sample.inverse_pdf,
        inverse_solid_angle_pdf,
        wi,
        resolved_light_sample.brdf_rays_can_hit,
    );
}

/// Evaluates previous frame's raw C0 EMA irradiance at a probe hit point using diffuse quad integrals.
fn evaluate_recursive_c0_irradiance(
    position: vec3<f32>,
    world_normal: vec3<f32>,
    geometric_normal: vec3<f32>,
    wo: vec3<f32>,
) -> f32 {
    if !grid_contains_rcpg(guiding.min_corner, guiding.extent, position) {
        return 0.0;
    }

    let c0_layout = guiding.cascade_layout[0];
    let c0_texel_offset = c0_layout.x;
    let c0_probe_offset = c0_layout.y;
    let c0_size = c0_layout.z;
    let c0_ang = c0_layout.w;

    let c0_probe = visible_probe_fast(
        guiding.min_corner,
        guiding.extent,
        c0_size,
        position,
        wo,
        geometric_normal,
    );
    let c0_global_probe = probe_global_index(c0_probe_offset, c0_probe, c0_size);

    // Require history > 1 so prev_ema_lum is guaranteed freshly gathered from a prior frame
    // (never stale after probe rebirth or reset).
    if probe_history[c0_global_probe] <= 1u {
        return 0.0;
    }

    let c0_probe_lin = probe_linear_index(c0_probe, c0_size);
    let c0_base = c0_texel_offset + c0_probe_lin * c0_ang * c0_ang;
    let inv_c0_ang = 1.0 / f32(c0_ang);
    let tbn = create_ltc_tangent_space(world_normal, wo);

    var irradiance = 0.0;
    for (var qy = 0u; qy < c0_ang; qy += 2u) {
        for (var qx = 0u; qx < c0_ang; qx += 2u) {
            let r0 = c0_base + qy * c0_ang + qx;
            let r1 = r0 + c0_ang;
            let vals = max(
                vec4<f32>(
                    prev_ema_lum[r0],
                    prev_ema_lum[r0 + 1u],
                    prev_ema_lum[r1],
                    prev_ema_lum[r1 + 1u],
                ),
                vec4<f32>(0.0),
            );
            let diff = integrate_quad_diffuse(
                tbn,
                inv_c0_ang,
                vec2<f32>(f32(qx), f32(qy)) * inv_c0_ang,
            );
            irradiance += dot(diff, vals);
        }
    }

    return max(irradiance, 0.0);
}

fn trace_cascade(
    cascade: u32,
    workgroup_id: vec3<u32>,
    num_workgroups: vec3<u32>,
    local_id: vec3<u32>,
) {
    let cascade_count = guiding.control.x;
    if cascade >= cascade_count {
        return;
    }

    let cascade_info = guiding.cascade_layout[cascade];
    let texel_offset = cascade_info.x;
    let probe_offset = cascade_info.y;
    let cascade_size = cascade_info.z;
    let ang_res = cascade_info.w;

    let tiles_per_side = ang_res >> 2u;
    let tiles_per_probe = tiles_per_side * tiles_per_side;
    let tile_global = (workgroup_id.y * num_workgroups.x + workgroup_id.x) * 4u + local_id.x;
    let probe_slot = tile_global / tiles_per_probe;
    let tile_index = tile_global - probe_slot * tiles_per_probe;
    if probe_slot >= active_counts[cascade] {
        return;
    }

    let tile_y = tile_index / tiles_per_side;
    let tile_x = tile_index - tile_y * tiles_per_side;
    let texel = vec2<u32>(tile_x * 4u + local_id.y, tile_y * 4u + local_id.z);

    let probe_lin = active_probes[probe_offset + probe_slot];
    let probe = probe_coord_from_linear(probe_lin, cascade_size);
    let global_probe = probe_offset + probe_lin;
    let idx = texel_offset + ((probe_lin * ang_res + texel.y) * ang_res + texel.x);

    let interval = guiding.intervals[cascade];
    let t_start = interval.x;
    let t_end = interval.y;
    let cell_size = interval.z;
    let inv_ang = 1.0 / f32(ang_res);

    let is_top_cascade = (cascade + 1u) == cascade_count;
    let include_emissives = guiding_flag_include_emissives(guiding);
    let do_recursive = guiding_flag_recursive(guiding) && guiding_flag_has_prev(guiding);
    let history = probe_history[global_probe];

    // Cold-start probes take stratified multi-samples (4 on C0, 2 on C1..C4) for a clean first frame;
    // steady-state EMA probes trace 1 sample/frame.
    let num_samples = select(1u, select(2u, 4u, cascade == 0u), history <= 1u);

    let base_origin_jitter = guiding.jitter_a.xyz;
    let base_dir_jitter = vec2<f32>(guiding.jitter_a.w, guiding.params.x);
    let has_lights = arrayLength(&light_sources) > 0u;

    var rng = pcg_seed(idx, guiding.control.y, cascade);
    var lum_acc = 0.0;
    var vis_acc = 0.0;

    for (var s = 0u; s < num_samples; s++) {
        let sf = f32(s);
        let origin_jitter = select(fract(base_origin_jitter + R5_ORIGIN_STEP * sf), base_origin_jitter, s == 0u);
        let dir_jitter = select(fract(base_dir_jitter + R5_DIR_STEP * sf), base_dir_jitter, s == 0u);

        let probe_origin = guiding.min_corner + (vec3<f32>(probe) + origin_jitter) * cell_size;
        let map_uv = (vec2<f32>(texel) + dir_jitter) * inv_ang;
        let ray_dir = uv_to_direction_rcpg(map_uv);

        // Trace without backface culling so double-sided backfaces shade properly while
        // single-sided interior backfaces stay opaque black (vis=1, lum=0, preventing light leaks).
        let ray = trace_ray(
            probe_origin,
            ray_dir,
            t_start,
            t_end,
            RAY_FLAG_NONE,
        );

        if ray.kind != RAY_QUERY_INTERSECTION_NONE {
            vis_acc += 1.0;

            let wo = -ray_dir;
            let hit = resolve_ray_hit_full(ray, wo, 0.0);

            if ray.front_face || hit.double_sided {
                var hit_radiance = vec3<f32>(0.0);

                // Emissive surfaces are included only when explicitly requested (e.g. non-NEE mode).
                if include_emissives && dot(hit.world_normal, wo) > 0.0 {
                    hit_radiance += hit.material.emissive;
                }

                // Direct lighting at probe hit: 1 random light sample shaded with diffuse BRDF.
                if has_lights {
                    let hit_origin = hit.world_position + hit.geometric_world_normal * RAY_T_MIN;
                    let NdotV = max(dot(hit.world_normal, wo), 0.0001);
                    let F_ab = F_AB(hit.material.perceptual_roughness, NdotV);

                    let light_sample = generate_random_light_sample(&rng);
                    let light_contrib = calculate_probe_light_contribution(
                        light_sample.resolved_light_sample,
                        hit_origin,
                    );
                    if dot(hit.world_normal, light_contrib.wi) > 0.0 && any(light_contrib.radiance > vec3<f32>(0.0)) {
                        let shadow = trace_visibility(
                            hit_origin,
                            light_sample.resolved_light_sample.world_position,
                            RAY_FLAG_NONE,
                        );
                        if shadow > 0.0 {
                            let brdf = evaluate_diffuse_brdf(
                                wo,
                                light_contrib.wi,
                                hit.world_normal,
                                hit.material,
                                F_ab,
                            );
                            hit_radiance += shadow * light_contrib.radiance * light_contrib.inverse_pdf * brdf;
                        }
                    }
                }

                // Recursive C0 multi-bounce shading (integrate_quad_diffuse already includes 1/PI).
                if do_recursive {
                    let diffuse_albedo = hit.material.base_color * (1.0 - hit.material.metallic);
                    if any(diffuse_albedo > vec3<f32>(0.0)) {
                        let rec_irrad = evaluate_recursive_c0_irradiance(
                            hit.world_position,
                            hit.world_normal,
                            hit.geometric_world_normal,
                            wo,
                        );
                        hit_radiance += diffuse_albedo * rec_irrad;
                    }
                }

                lum_acc += sanitize_luminance(luminance(hit_radiance));
            }
        } else if is_top_cascade {
            // Miss on the top cascade samples the environment map light (vis remains 0.0).
            let env_rad = sample_environment_map_light(ray_dir);
            lum_acc += sanitize_luminance(luminance(env_rad));
        }
    }

    let inv_samples = 1.0 / f32(num_samples);
    let avg_lum = sanitize_luminance(lum_acc * inv_samples);
    let avg_vis = clamp(vis_acc * inv_samples, 0.0, 1.0);

    trace_lum[idx] = avg_lum;
    let old_ema_vis = unpack2x16unorm(vis_packed[idx]).x;
    vis_packed[idx] = pack2x16unorm(vec2<f32>(old_ema_vis, avg_vis));
}

@compute @workgroup_size(4, 4, 4)
fn trace_c0(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    trace_cascade(0u, workgroup_id, num_workgroups, local_id);
}

@compute @workgroup_size(4, 4, 4)
fn trace_c1(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    trace_cascade(1u, workgroup_id, num_workgroups, local_id);
}

@compute @workgroup_size(4, 4, 4)
fn trace_c2(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    trace_cascade(2u, workgroup_id, num_workgroups, local_id);
}

@compute @workgroup_size(4, 4, 4)
fn trace_c3(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    trace_cascade(3u, workgroup_id, num_workgroups, local_id);
}

@compute @workgroup_size(4, 4, 4)
fn trace_c4(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    trace_cascade(4u, workgroup_id, num_workgroups, local_id);
}
