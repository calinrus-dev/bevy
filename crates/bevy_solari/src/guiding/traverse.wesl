// Radiance Cascade Path Guiding (RCPG) — unified Algorithms 1–3 hierarchical WRS traversal
// & exact matching PDF evaluation, diffuse fast path, exact stochastic lobe selection,
// Pathtracer cached-context MIS API, and Realtime Solari Product API.

import bevy_core_pipeline::tonemapping::tonemapping_luminance as luminance;
import bevy_pbr::render::pbr_functions::calculate_F0_dielectric;
import bevy_pbr::render::utils::{rand_f, rand_vec2f};
import package::scene::bindings::ResolvedMaterial;
import package::scene::brdf::{
    brdf_pdf,
    evaluate_and_sample_brdf,
    evaluate_brdf,
    EvaluateAndSampleBrdfResult,
    lobe_reflectances,
};
import package::guiding::grid::{
    GuidingUniforms,
    PROBE_LIFETIME,
    grid_contains_rcpg,
    guiding_flag_has_prev,
    probe_coord_for_position,
    probe_global_index,
    probe_linear_index,
    texel_global_index,
    visible_probe_fast,
};
import package::guiding::octahedral::{
    create_ltc_tangent_space,
    direction_to_uv_rcpg,
    octahedral_abs_inv_jacobian,
    uv_to_direction_rcpg,
};
import package::guiding::ltc::{
    integrate_quad_ltc_opt,
    ltc_ggx_transform,
};

@if(!GUIDING_GROUP_3) {
@group(2) @binding(0) var<uniform> guiding: GuidingUniforms;
@group(2) @binding(1) var<storage, read> guiding_final_lum: array<f32>;
@group(2) @binding(2) var<storage, read> guiding_vis_packed: array<u32>;
@group(2) @binding(3) var<storage, read_write> guiding_probe_life: array<atomic<u32>>;
@group(2) @binding(4) var<storage, read> guiding_probe_history: array<u32>;
}

@if(GUIDING_GROUP_3) {
@group(3) @binding(0) var<uniform> guiding: GuidingUniforms;
@group(3) @binding(1) var<storage, read> guiding_final_lum: array<f32>;
@group(3) @binding(2) var<storage, read> guiding_vis_packed: array<u32>;
@group(3) @binding(3) var<storage, read_write> guiding_probe_life: array<atomic<u32>>;
@group(3) @binding(4) var<storage, read> guiding_probe_history: array<u32>;
}

/// Strictly above the 0.0625 PSR / DLSS-RR specular motion-vector threshold.
const RCPG_MIN_GUIDING_ROUGHNESS: f32 = 0.07;

/// Pathtracer guides bounces 0 and 1; bounces >= 2 fall back to stock BRDF identically
/// in both `rcpg_bounce_pdf_mis_ctx` and `rcpg_sample_bounce_mis_ctx`.
const RCPG_MAX_PATHTRACER_GUIDED_BOUNCES: u32 = 2u;

/// Realtime Solari defensive MIS fraction (85% RCPG / 15% BRDF) capping worst-case firefly weight.
const RCPG_REALTIME_GUIDE_FRACTION: f32 = 0.85;

struct RcpgSample {
    wi: vec3<f32>,
    pdf: f32,
    diffuse_selected: bool,
    valid: bool,
}

struct RcpgLobeAmps {
    diffuse: f32,
    specular: f32,
}

struct RcpgHitContext {
    c0_probe: vec3<u32>,
    amps: RcpgLobeAmps,
    g: f32,
    can_guide: bool,
}

struct RcpgQuadEval {
    weights: vec4<f32>,
    diff: vec4<f32>,
    spec: vec4<f32>,
}

struct RcpgTraverseResult {
    wi: vec3<f32>,
    pdf: f32,
    diffuse_selected: bool,
    valid: bool,
}

fn rcpg_is_finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}

fn rcpg_lobe_amplitudes(material: ResolvedMaterial, F_ab: vec2<f32>) -> RcpgLobeAmps {
    let F0_metal = material.base_color;
    let F0_dielectric = calculate_F0_dielectric(vec3<f32>(material.reflectance));
    let rho = lobe_reflectances(F0_metal, F0_dielectric, material, F_ab);
    return RcpgLobeAmps(
        max(luminance(rho.diffuse), 0.0),
        max(luminance(rho.specular), 0.0),
    );
}

fn rcpg_quad_component(v: vec4<f32>, off: vec2<u32>) -> f32 {
    if off.y == 0u {
        return select(v.x, v.y, off.x == 1u);
    }
    return select(v.z, v.w, off.x == 1u);
}

/// Loads a 2x2 texel quad from `guiding_final_lum` in exact `(x=(0,0), y=(1,0), z=(0,1), w=(1,1))` order.
fn rcpg_load_quad_lum(cascade: u32, probe: vec3<u32>, base_texel: vec2<u32>) -> vec4<f32> {
    let cascade_info = guiding.cascade_layout[cascade];
    let probe_lin = probe_linear_index(probe, cascade_info.z);
    let ang = cascade_info.w;
    let row0 = cascade_info.x + (probe_lin * ang + base_texel.y) * ang + base_texel.x;
    let row1 = row0 + ang;
    return max(
        vec4<f32>(
            guiding_final_lum[row0],
            guiding_final_lum[row0 + 1u],
            guiding_final_lum[row1],
            guiding_final_lum[row1 + 1u],
        ),
        vec4<f32>(0.0),
    );
}

/// Loads transmittance `(1.0 - ema_vis)` for a probe texel.
fn rcpg_load_transmittance(cascade: u32, probe: vec3<u32>, texel: vec2<u32>) -> f32 {
    let cascade_info = guiding.cascade_layout[cascade];
    let idx = texel_global_index(cascade_info.x, probe, cascade_info.z, texel, cascade_info.w);
    let ema_vis = unpack2x16unorm(guiding_vis_packed[idx]).x;
    return clamp(1.0 - ema_vis, 0.0, 1.0);
}

/// Exact RCPG Algorithm 2 residual reconstruction for a child 2x2 quad.
fn rcpg_reconstruct_quad_values(
    selected_value: f32,
    raw_values: vec4<f32>,
    total_transmittance: f32,
) -> vec4<f32> {
    let local_residual = max(selected_value - dot(raw_values, vec4<f32>(0.25)) * total_transmittance, 0.0);
    return vec4<f32>(local_residual) + raw_values * total_transmittance;
}

/// Evaluates 2x2 quad product weights using a single `integrate_quad_ltc_opt` call
/// (computing corners + horizon mask + diffuse once, and specular only when `use_specular`).
fn rcpg_eval_quad(
    values: vec4<f32>,
    tbn: mat3x3<f32>,
    ltc_xform: vec3<f32>,
    inv_ang: f32,
    base_uv: vec2<f32>,
    amps: RcpgLobeAmps,
    use_specular: bool,
) -> RcpgQuadEval {
    let q = integrate_quad_ltc_opt(tbn, ltc_xform, inv_ang, base_uv, use_specular);
    let brdf_integrals = amps.diffuse * q.diffuse + amps.specular * q.specular;
    return RcpgQuadEval(
        max(values * brdf_integrals, vec4<f32>(0.0)),
        q.diffuse,
        q.specular,
    );
}

fn rcpg_mark_probe_coord_active(c0_probe: vec3<u32>) {
    let c0_layout = guiding.cascade_layout[0];
    let c0_global = probe_global_index(c0_layout.y, c0_probe, c0_layout.z);
    atomicStore(&guiding_probe_life[c0_global], PROBE_LIFETIME);
}

fn rcpg_probe_coord_ready(c0_probe: vec3<u32>) -> bool {
    let c0_layout = guiding.cascade_layout[0];
    let c0_global = probe_global_index(c0_layout.y, c0_probe, c0_layout.z);
    return guiding_probe_history[c0_global] > 0u;
}

/// Marks the C0 probe containing `position` alive for `PROBE_LIFETIME` frames.
fn rcpg_mark_active(position: vec3<f32>) {
    if guiding.control.x == 0u {
        return;
    }
    if !grid_contains_rcpg(guiding.min_corner, guiding.extent, position) {
        return;
    }
    let c0_layout = guiding.cascade_layout[0];
    let c0_probe = probe_coord_for_position(guiding.min_corner, guiding.extent, c0_layout.z, position);
    rcpg_mark_probe_coord_active(c0_probe);
}

/// Returns true when the containing C0 probe at `position` is inside the grid and has been gathered.
fn rcpg_probe_ready(position: vec3<f32>) -> bool {
    if guiding.control.x == 0u || !guiding_flag_has_prev(guiding) {
        return false;
    }
    if !grid_contains_rcpg(guiding.min_corner, guiding.extent, position) {
        return false;
    }
    let c0_layout = guiding.cascade_layout[0];
    let c0_probe = probe_coord_for_position(guiding.min_corner, guiding.extent, c0_layout.z, position);
    return rcpg_probe_coord_ready(c0_probe);
}

/// Unified RCPG Algorithms 1–3 hierarchical WRS sampler (`eval_pdf == false`) and
/// exact matching solid-angle PDF evaluator (`eval_pdf == true`).
fn rcpg_traverse_at_probe(
    c0_probe: vec3<u32>,
    wo: vec3<f32>,
    normal: vec3<f32>,
    wi_query: vec3<f32>,
    material: ResolvedMaterial,
    amps: RcpgLobeAmps,
    eval_pdf: bool,
    rng: ptr<function, u32>,
) -> RcpgTraverseResult {
    let cascade_count = guiding.control.x;
    let NdotV = dot(normal, wo);
    if cascade_count == 0u || NdotV < 0.0001 || (amps.diffuse + amps.specular) <= 0.0 {
        return RcpgTraverseResult(vec3<f32>(0.0), 0.0, false, false);
    }
    if eval_pdf && dot(wi_query, wi_query) < 1e-12 {
        return RcpgTraverseResult(vec3<f32>(0.0), 0.0, false, false);
    }

    let top_res = guiding.cascade_layout[cascade_count - 1u].w;
    var uv = vec2<f32>(0.0);
    var leaf_texel = vec2<u32>(0u);
    var c0_target = vec2<u32>(0u);
    if eval_pdf {
        uv = clamp(direction_to_uv_rcpg(wi_query), vec2<f32>(0.0), vec2<f32>(1.0));
        leaf_texel = min(vec2<u32>(floor(uv * f32(top_res))), vec2<u32>(top_res - 1u));
        c0_target = leaf_texel >> vec2<u32>(cascade_count - 1u);
    }

    let use_specular = amps.specular > 0.005 * (amps.diffuse + amps.specular);
    let tbn = create_ltc_tangent_space(normal, wo);
    var ltc_xform = vec3<f32>(1.0, 0.0, 1.0);
    if use_specular {
        ltc_xform = ltc_ggx_transform(NdotV, max(material.roughness, 0.001));
    }

    var cur_probe = c0_probe;
    var sum_weight = 0.0;
    var selected_weight = 0.0;
    var selected_value = 0.0;
    var selected_diff = 0.0;
    var selected_spec = 0.0;
    var selected_cell = c0_target;

    // Cascade 0: loop over the 2x2 quads covering the 4x4 octahedral map.
    for (var qy = 0u; qy < 4u; qy += 2u) {
        for (var qx = 0u; qx < 4u; qx += 2u) {
            let base_cell = vec2<u32>(qx, qy);
            let values = rcpg_load_quad_lum(0u, cur_probe, base_cell);
            let quad_eval = rcpg_eval_quad(
                values,
                tbn,
                ltc_xform,
                0.25,
                vec2<f32>(base_cell) * 0.25,
                amps,
                use_specular,
            );
            let weights = quad_eval.weights;

            let row0 = weights.x + weights.y;
            let row1 = weights.z + weights.w;
            let w_quad = row0 + row1;
            sum_weight += w_quad;

            if eval_pdf {
                if c0_target.x >= qx && c0_target.x < qx + 2u && c0_target.y >= qy && c0_target.y < qy + 2u {
                    let off = c0_target - base_cell;
                    selected_weight = rcpg_quad_component(weights, off);
                    selected_value = rcpg_quad_component(values, off);
                }
            } else if w_quad > 0.0 {
                let u = rand_f(rng);
                if u * sum_weight < w_quad || sum_weight == w_quad {
                    var qr = rand_f(rng) * w_quad;
                    var off = vec2<u32>(0u, 0u);
                    if qr >= row0 && row1 > 0.0 {
                        qr -= row0;
                        off.y = 1u;
                        off.x = select(0u, 1u, (qr >= weights.z && weights.w > 0.0) || weights.z <= 0.0);
                    } else {
                        off.y = 0u;
                        off.x = select(0u, 1u, (qr >= weights.x && weights.y > 0.0) || weights.x <= 0.0);
                    }
                    selected_cell = base_cell + off;
                    selected_weight = rcpg_quad_component(weights, off);
                    selected_value = rcpg_quad_component(values, off);
                    selected_diff = rcpg_quad_component(quad_eval.diff, off);
                    selected_spec = rcpg_quad_component(quad_eval.spec, off);
                }
            }
        }
    }

    var pdf: f32;
    if sum_weight > 0.0 {
        if eval_pdf && selected_weight <= 0.0 {
            return RcpgTraverseResult(vec3<f32>(0.0), 0.0, false, false);
        }
        pdf = selected_weight / sum_weight;
    } else {
        // Uniform 1/16 fallback shared identically by sampling and PDF evaluation.
        if !eval_pdf {
            let u_idx = min(u32(rand_f(rng) * 16.0), 15u);
            selected_cell = vec2<u32>(u_idx & 3u, u_idx >> 2u);
            let c0_layout = guiding.cascade_layout[0];
            let c0_idx = texel_global_index(c0_layout.x, cur_probe, c0_layout.z, selected_cell, 4u);
            selected_value = max(guiding_final_lum[c0_idx], 0.0);
            selected_diff = 0.0;
            selected_spec = 0.0;
        }
        pdf = 0.0625;
    }

    // Cascades 1 .. cascade_count - 1: hierarchical 2x2 refinement with transmittance residual.
    var total_transmittance = 1.0;
    if cascade_count > 1u {
        total_transmittance = rcpg_load_transmittance(0u, cur_probe, selected_cell);
    }
    var inv_ang = 0.25;

    for (var cascade = 1u; cascade < cascade_count; cascade++) {
        cur_probe = cur_probe >> vec3<u32>(1u);
        inv_ang *= 0.5;
        let base_cell = selected_cell << vec2<u32>(1u);

        let raw_values = rcpg_load_quad_lum(cascade, cur_probe, base_cell);
        let values = rcpg_reconstruct_quad_values(selected_value, raw_values, total_transmittance);
        let quad_eval = rcpg_eval_quad(
            values,
            tbn,
            ltc_xform,
            inv_ang,
            vec2<f32>(base_cell) * inv_ang,
            amps,
            use_specular,
        );
        let weights = quad_eval.weights;

        let row0 = weights.x + weights.y;
        let row1 = weights.z + weights.w;
        let quad_sum = row0 + row1;

        var off = vec2<u32>(0u, 0u);
        if eval_pdf {
            let target_cell = leaf_texel >> vec2<u32>((cascade_count - 1u) - cascade);
            off = target_cell - base_cell;
            if quad_sum > 0.0 {
                let w = rcpg_quad_component(weights, off);
                if w <= 0.0 {
                    return RcpgTraverseResult(vec3<f32>(0.0), 0.0, false, false);
                }
                pdf *= w / quad_sum;
            } else {
                pdf *= 0.25;
            }
            selected_cell = target_cell;
        } else {
            if quad_sum > 0.0 {
                var qr = rand_f(rng) * quad_sum;
                if qr >= row0 && row1 > 0.0 {
                    qr -= row0;
                    off.y = 1u;
                    off.x = select(0u, 1u, (qr >= weights.z && weights.w > 0.0) || weights.z <= 0.0);
                } else {
                    off.y = 0u;
                    off.x = select(0u, 1u, (qr >= weights.x && weights.y > 0.0) || weights.x <= 0.0);
                }
                pdf *= rcpg_quad_component(weights, off) / quad_sum;
            } else {
                // Uniform 1/4 fallback shared identically by sampling and PDF evaluation.
                let u_idx = min(u32(rand_f(rng) * 4.0), 3u);
                off = vec2<u32>(u_idx & 1u, u_idx >> 1u);
                pdf *= 0.25;
            }
            selected_cell = base_cell + off;
            selected_diff = rcpg_quad_component(quad_eval.diff, off);
            selected_spec = rcpg_quad_component(quad_eval.spec, off);
        }

        selected_value = rcpg_quad_component(values, off);

        if cascade + 1u < cascade_count {
            total_transmittance *= rcpg_load_transmittance(cascade, cur_probe, selected_cell);
        }
    }

    var wi = wi_query;
    var diffuse_selected = false;
    if !eval_pdf {
        // Clamp local UV away from texel edges to prevent octahedral cell flips at top_res = 64.
        let local_u = clamp(rand_vec2f(rng), vec2<f32>(1e-4), vec2<f32>(1.0 - 1e-4));
        uv = (vec2<f32>(selected_cell) + local_u) * inv_ang;
        wi = uv_to_direction_rcpg(uv);

        let lobe_u = rand_f(rng);
        let w_d = amps.diffuse * selected_diff;
        let w_s = amps.specular * selected_spec;
        let w_tot = w_d + w_s;
        let fallback_diff = lobe_u * (amps.diffuse + amps.specular) < amps.diffuse;
        let leaf_diff = lobe_u * w_tot < w_d;
        diffuse_selected = select(fallback_diff, leaf_diff, w_tot > 0.0);
    }

    let top_res_f = f32(top_res);
    pdf *= top_res_f * top_res_f * 0.25 * octahedral_abs_inv_jacobian(uv * 2.0 - 1.0);
    let ok = rcpg_is_finite(pdf) && pdf > 0.0;
    return RcpgTraverseResult(wi, select(0.0, pdf, ok), diffuse_selected, ok);
}

fn sample_rcpg_at_probe(
    c0_probe: vec3<u32>,
    wo: vec3<f32>,
    normal: vec3<f32>,
    material: ResolvedMaterial,
    amps: RcpgLobeAmps,
    rng: ptr<function, u32>,
) -> RcpgSample {
    let r = rcpg_traverse_at_probe(c0_probe, wo, normal, vec3<f32>(0.0), material, amps, false, rng);
    return RcpgSample(r.wi, r.pdf, r.diffuse_selected, r.valid);
}

fn rcpg_pdf_at_probe(
    c0_probe: vec3<u32>,
    wo: vec3<f32>,
    normal: vec3<f32>,
    wi: vec3<f32>,
    material: ResolvedMaterial,
    amps: RcpgLobeAmps,
) -> f32 {
    var dummy_rng = 0u;
    let r = rcpg_traverse_at_probe(c0_probe, wo, normal, wi, material, amps, true, &dummy_rng);
    return r.pdf;
}

fn sample_rcpg(
    position: vec3<f32>,
    wo: vec3<f32>,
    normal: vec3<f32>,
    material: ResolvedMaterial,
    F_ab: vec2<f32>,
    rng: ptr<function, u32>,
) -> RcpgSample {
    if guiding.control.x == 0u || !guiding_flag_has_prev(guiding) {
        return RcpgSample(vec3<f32>(0.0), 0.0, false, false);
    }
    if !grid_contains_rcpg(guiding.min_corner, guiding.extent, position) {
        return RcpgSample(vec3<f32>(0.0), 0.0, false, false);
    }
    let c0_size = guiding.cascade_layout[0].z;
    let c0_probe = visible_probe_fast(guiding.min_corner, guiding.extent, c0_size, position, wo, normal);
    if !rcpg_probe_coord_ready(c0_probe) {
        return RcpgSample(vec3<f32>(0.0), 0.0, false, false);
    }
    let amps = rcpg_lobe_amplitudes(material, F_ab);
    return sample_rcpg_at_probe(c0_probe, wo, normal, material, amps, rng);
}

fn rcpg_pdf(
    position: vec3<f32>,
    wo: vec3<f32>,
    normal: vec3<f32>,
    wi: vec3<f32>,
    material: ResolvedMaterial,
    F_ab: vec2<f32>,
) -> f32 {
    if guiding.control.x == 0u || !guiding_flag_has_prev(guiding) {
        return 0.0;
    }
    if !grid_contains_rcpg(guiding.min_corner, guiding.extent, position) {
        return 0.0;
    }
    let c0_size = guiding.cascade_layout[0].z;
    let c0_probe = visible_probe_fast(guiding.min_corner, guiding.extent, c0_size, position, wo, normal);
    if !rcpg_probe_coord_ready(c0_probe) {
        return 0.0;
    }
    let amps = rcpg_lobe_amplitudes(material, F_ab);
    return rcpg_pdf_at_probe(c0_probe, wo, normal, wi, material, amps);
}

/// Pathtracer consumer: resolves the visible-side C0 probe once per hit, marks it active,
/// and caches guiding eligibility for both NEE MIS PDF and bounce sampling.
fn rcpg_prepare_pathtracer_hit(
    position: vec3<f32>,
    wo: vec3<f32>,
    normal: vec3<f32>,
    triangle_normal: vec3<f32>,
    material: ResolvedMaterial,
    F_ab: vec2<f32>,
    bounce: u32,
) -> RcpgHitContext {
    let empty = RcpgHitContext(vec3<u32>(0u), RcpgLobeAmps(0.0, 0.0), 0.0, false);
    if bounce >= RCPG_MAX_PATHTRACER_GUIDED_BOUNCES || guiding.control.x == 0u {
        return empty;
    }
    if !grid_contains_rcpg(guiding.min_corner, guiding.extent, position) {
        return empty;
    }

    let c0_size = guiding.cascade_layout[0].z;
    let c0_probe = visible_probe_fast(
        guiding.min_corner,
        guiding.extent,
        c0_size,
        position,
        wo,
        triangle_normal,
    );
    rcpg_mark_probe_coord_active(c0_probe);

    let g = clamp(guiding.params.w, 0.0, 0.99);
    let amps = rcpg_lobe_amplitudes(material, F_ab);
    let can_guide = guiding_flag_has_prev(guiding)
        && g > 0.0
        && material.roughness > RCPG_MIN_GUIDING_ROUGHNESS
        && dot(normal, wo) >= 0.0001
        && (amps.diffuse + amps.specular) > 0.0
        && rcpg_probe_coord_ready(c0_probe);

    return RcpgHitContext(c0_probe, amps, g, can_guide);
}

/// Exact matching mixture PDF for `rcpg_sample_bounce_mis_ctx` (for NEE MIS against emissives).
fn rcpg_bounce_pdf_mis_ctx(
    ctx: RcpgHitContext,
    wo: vec3<f32>,
    normal: vec3<f32>,
    wi: vec3<f32>,
    material: ResolvedMaterial,
    material_pdf: f32,
) -> f32 {
    if !ctx.can_guide {
        return material_pdf;
    }
    let p_rcpg = rcpg_pdf_at_probe(ctx.c0_probe, wo, normal, wi, material, ctx.amps);
    return (1.0 - ctx.g) * material_pdf + ctx.g * p_rcpg;
}

/// Shared defensive one-sample MIS mixture between BRDF (`1 - g`) and RCPG (`g`),
/// branching on a caller-supplied warp-coherent `use_guide_coin` in `[0, 1)`.
fn rcpg_sample_defensive_mis(
    c0_probe: vec3<u32>,
    wo: vec3<f32>,
    normal: vec3<f32>,
    material: ResolvedMaterial,
    F_ab: vec2<f32>,
    amps: RcpgLobeAmps,
    g: f32,
    use_guide_coin: f32,
    rng: ptr<function, u32>,
) -> EvaluateAndSampleBrdfResult {
    if use_guide_coin < g {
        let s = sample_rcpg_at_probe(c0_probe, wo, normal, material, amps, rng);
        if !s.valid || s.pdf <= 0.0 || dot(normal, s.wi) <= 0.0 {
            return EvaluateAndSampleBrdfResult(vec3<f32>(0.0), vec3<f32>(0.0), 0.0, false);
        }
        let p_brdf = max(brdf_pdf(wo, s.wi, normal, material, F_ab), 0.0);
        let p_mix = (1.0 - g) * p_brdf + g * s.pdf;
        if !rcpg_is_finite(p_mix) || p_mix <= 0.0 {
            return EvaluateAndSampleBrdfResult(vec3<f32>(0.0), vec3<f32>(0.0), 0.0, false);
        }
        let throughput = evaluate_brdf(wo, s.wi, normal, material, F_ab) / p_mix;
        if !rcpg_is_finite(throughput.x + throughput.y + throughput.z) {
            return EvaluateAndSampleBrdfResult(vec3<f32>(0.0), vec3<f32>(0.0), 0.0, false);
        }
        return EvaluateAndSampleBrdfResult(s.wi, throughput, p_mix, s.diffuse_selected);
    } else {
        let brdf_res = evaluate_and_sample_brdf(wo, normal, material, F_ab, rng);
        if brdf_res.pdf <= 0.0 || !rcpg_is_finite(brdf_res.pdf) {
            return brdf_res;
        }
        let p_rcpg = rcpg_pdf_at_probe(c0_probe, wo, normal, brdf_res.wi, material, amps);
        let p_mix = (1.0 - g) * brdf_res.pdf + g * p_rcpg;
        if !rcpg_is_finite(p_mix) || p_mix <= 0.0 {
            return EvaluateAndSampleBrdfResult(vec3<f32>(0.0), vec3<f32>(0.0), 0.0, false);
        }
        let throughput = evaluate_brdf(wo, brdf_res.wi, normal, material, F_ab) / p_mix;
        if !rcpg_is_finite(throughput.x + throughput.y + throughput.z) {
            return EvaluateAndSampleBrdfResult(vec3<f32>(0.0), vec3<f32>(0.0), 0.0, false);
        }
        return EvaluateAndSampleBrdfResult(brdf_res.wi, throughput, p_mix, brdf_res.diffuse_selected);
    }
}

/// Pathtracer consumer: warp-coherent defensive one-sample MIS mixture between BRDF (`1 - g`)
/// and RCPG (`g`), using a caller-supplied `use_guide_coin` in `[0, 1)`.
fn rcpg_sample_bounce_mis_ctx(
    ctx: RcpgHitContext,
    wo: vec3<f32>,
    normal: vec3<f32>,
    material: ResolvedMaterial,
    F_ab: vec2<f32>,
    use_guide_coin: f32,
    rng: ptr<function, u32>,
) -> EvaluateAndSampleBrdfResult {
    if !ctx.can_guide {
        return evaluate_and_sample_brdf(wo, normal, material, F_ab, rng);
    }

    return rcpg_sample_defensive_mis(
        ctx.c0_probe,
        wo,
        normal,
        material,
        F_ab,
        ctx.amps,
        ctx.g,
        use_guide_coin,
        rng,
    );
}

/// Realtime Solari consumer: 85% RCPG / 15% BRDF defensive MIS mixture when `roughness > 0.07`
/// and probe is ready, falling back to Solari's BRDF sampling otherwise.
fn rcpg_sample_bounce_product(
    position: vec3<f32>,
    wo: vec3<f32>,
    normal: vec3<f32>,
    geometric_normal: vec3<f32>,
    material: ResolvedMaterial,
    F_ab: vec2<f32>,
    use_guide_coin: f32,
    rng: ptr<function, u32>,
) -> EvaluateAndSampleBrdfResult {
    let in_grid = guiding.control.x > 0u && grid_contains_rcpg(guiding.min_corner, guiding.extent, position);

    var c0_probe = vec3<u32>(0u);
    if in_grid {
        let c0_size = guiding.cascade_layout[0].z;
        c0_probe = visible_probe_fast(
            guiding.min_corner,
            guiding.extent,
            c0_size,
            position,
            wo,
            geometric_normal,
        );
        rcpg_mark_probe_coord_active(c0_probe);
    }

    let amps = rcpg_lobe_amplitudes(material, F_ab);
    let can_guide = in_grid
        && guiding_flag_has_prev(guiding)
        && material.roughness > RCPG_MIN_GUIDING_ROUGHNESS
        && dot(normal, wo) >= 0.0001
        && (amps.diffuse + amps.specular) > 0.0
        && rcpg_probe_coord_ready(c0_probe);

    if !can_guide {
        return evaluate_and_sample_brdf(wo, normal, material, F_ab, rng);
    }

    return rcpg_sample_defensive_mis(
        c0_probe,
        wo,
        normal,
        material,
        F_ab,
        amps,
        RCPG_REALTIME_GUIDE_FRACTION,
        use_guide_coin,
        rng,
    );
}

/// Exact matching mixture PDF for `rcpg_sample_bounce_product` (for NEE MIS against emissives).
fn rcpg_bounce_pdf_product(
    position: vec3<f32>,
    wo: vec3<f32>,
    normal: vec3<f32>,
    geometric_normal: vec3<f32>,
    wi: vec3<f32>,
    material: ResolvedMaterial,
    F_ab: vec2<f32>,
    material_pdf: f32,
) -> f32 {
    if guiding.control.x == 0u
        || !guiding_flag_has_prev(guiding)
        || material.roughness <= RCPG_MIN_GUIDING_ROUGHNESS
        || dot(normal, wo) < 0.0001
        || !grid_contains_rcpg(guiding.min_corner, guiding.extent, position)
    {
        return material_pdf;
    }

    let amps = rcpg_lobe_amplitudes(material, F_ab);
    if (amps.diffuse + amps.specular) <= 0.0 {
        return material_pdf;
    }

    let c0_size = guiding.cascade_layout[0].z;
    let c0_probe = visible_probe_fast(
        guiding.min_corner,
        guiding.extent,
        c0_size,
        position,
        wo,
        geometric_normal,
    );
    if !rcpg_probe_coord_ready(c0_probe) {
        return material_pdf;
    }

    let p_rcpg = rcpg_pdf_at_probe(c0_probe, wo, normal, wi, material, amps);
    return (1.0 - RCPG_REALTIME_GUIDE_FRACTION) * material_pdf + RCPG_REALTIME_GUIDE_FRACTION * p_rcpg;
}
