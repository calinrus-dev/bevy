// Radiance Cascade Path Guiding (RCPG) — Algorithms 1–3 hierarchical WRS traversal,
// exact matching PDF evaluation, and Pathtracer MIS / Realtime Product consumers.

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
    visible_probe_26,
};
import package::guiding::octahedral::{
    create_ltc_tangent_space,
    direction_to_uv_rcpg,
    octahedral_abs_inv_jacobian,
    uv_to_direction_rcpg,
};
import package::guiding::ltc::{
    integrate_quad_ltc,
    ltc_ggx_transform,
    QuadLtcIntegrals,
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

const RCPG_MIN_GUIDING_ROUGHNESS: f32 = 0.05;

struct RcpgSample {
    wi: vec3<f32>,
    pdf: f32,
    valid: bool,
}

struct RcpgLobeAmps {
    diffuse: f32,
    specular: f32,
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

/// Exact product weights `L * (rho_d * I_d + rho_s * I_s)` shared by both sampling and PDF evaluation.
fn rcpg_quad_weights(
    values: vec4<f32>,
    q: QuadLtcIntegrals,
    amps: RcpgLobeAmps,
) -> vec4<f32> {
    let brdf_integrals = amps.diffuse * q.diffuse + amps.specular * q.specular;
    return max(values * brdf_integrals, vec4<f32>(0.0));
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

/// Core RCPG hierarchical WRS traversal (Algorithms 1–3) starting from an already-resolved C0 probe.
fn sample_rcpg_at_probe(
    c0_probe: vec3<u32>,
    wo: vec3<f32>,
    normal: vec3<f32>,
    material: ResolvedMaterial,
    amps: RcpgLobeAmps,
    rng: ptr<function, u32>,
) -> RcpgSample {
    let cascade_count = guiding.control.x;
    let NdotV = dot(normal, wo);
    if cascade_count == 0u || NdotV < 0.0001 || (amps.diffuse + amps.specular) <= 0.0 {
        return RcpgSample(vec3<f32>(0.0), 0.0, false);
    }

    let tbn = create_ltc_tangent_space(normal, wo);
    let ltc_xform = ltc_ggx_transform(NdotV, max(material.roughness, 0.001));

    var cur_probe = c0_probe;
    var sum_weight = 0.0;
    var selected_weight = 0.0;
    var selected_value = 0.0;
    var selected_cell = vec2<u32>(0u, 0u);

    // Cascade 0: loop over the 2x2 quads covering the 4x4 octahedral map.
    for (var qy = 0u; qy < 4u; qy += 2u) {
        for (var qx = 0u; qx < 4u; qx += 2u) {
            let base_cell = vec2<u32>(qx, qy);
            let values = rcpg_load_quad_lum(0u, cur_probe, base_cell);
            let q = integrate_quad_ltc(tbn, ltc_xform, 0.25, vec2<f32>(base_cell) * 0.25);
            let weights = rcpg_quad_weights(values, q, amps);

            let row0 = weights.x + weights.y;
            let row1 = weights.z + weights.w;
            let w_quad = row0 + row1;
            sum_weight += w_quad;

            if w_quad > 0.0 {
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
                }
            }
        }
    }

    var pdf: f32;
    if sum_weight > 0.0 {
        pdf = selected_weight / sum_weight;
    } else {
        // Uniform 1/16 fallback matching rcpg_pdf_at_probe identically so PDF integrates to 1.
        let u_idx = min(u32(rand_f(rng) * 16.0), 15u);
        selected_cell = vec2<u32>(u_idx & 3u, u_idx >> 2u);
        let c0_layout = guiding.cascade_layout[0];
        let c0_idx = texel_global_index(c0_layout.x, cur_probe, c0_layout.z, selected_cell, 4u);
        selected_value = max(guiding_final_lum[c0_idx], 0.0);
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
        let q = integrate_quad_ltc(tbn, ltc_xform, inv_ang, vec2<f32>(base_cell) * inv_ang);
        let weights = rcpg_quad_weights(values, q, amps);

        let row0 = weights.x + weights.y;
        let row1 = weights.z + weights.w;
        let quad_sum = row0 + row1;

        var off = vec2<u32>(0u, 0u);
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
            // Uniform 1/4 fallback matching rcpg_pdf_at_probe identically.
            let u_idx = min(u32(rand_f(rng) * 4.0), 3u);
            off = vec2<u32>(u_idx & 1u, u_idx >> 1u);
            pdf *= 0.25;
        }

        selected_cell = base_cell + off;
        selected_value = rcpg_quad_component(values, off);

        if cascade + 1u < cascade_count {
            total_transmittance *= rcpg_load_transmittance(cascade, cur_probe, selected_cell);
        }
    }

    // Uniform octahedral UV sampling inside the selected finest-cascade texel.
    let top_res = guiding.cascade_layout[cascade_count - 1u].w;
    let local_u = clamp(rand_vec2f(rng), vec2<f32>(1e-6), vec2<f32>(1.0 - 1e-6));
    let uv = (vec2<f32>(selected_cell) + local_u) * inv_ang;
    let wi = uv_to_direction_rcpg(uv);

    let top_res_f = f32(top_res);
    pdf *= top_res_f * top_res_f * 0.25 * octahedral_abs_inv_jacobian(uv * 2.0 - 1.0);

    return RcpgSample(wi, pdf, rcpg_is_finite(pdf) && pdf > 0.0);
}

/// Exact matching solid-angle PDF for `sample_rcpg_at_probe` at direction `wi`.
fn rcpg_pdf_at_probe(
    c0_probe: vec3<u32>,
    wo: vec3<f32>,
    normal: vec3<f32>,
    wi: vec3<f32>,
    material: ResolvedMaterial,
    amps: RcpgLobeAmps,
) -> f32 {
    let cascade_count = guiding.control.x;
    let NdotV = dot(normal, wo);
    if cascade_count == 0u || NdotV < 0.0001 || dot(wi, wi) < 1e-12 || (amps.diffuse + amps.specular) <= 0.0 {
        return 0.0;
    }

    let top_res = guiding.cascade_layout[cascade_count - 1u].w;
    let uv = clamp(direction_to_uv_rcpg(wi), vec2<f32>(0.0), vec2<f32>(1.0));
    let leaf_texel = min(vec2<u32>(floor(uv * f32(top_res))), vec2<u32>(top_res - 1u));
    let c0_target = leaf_texel >> vec2<u32>(cascade_count - 1u);

    let tbn = create_ltc_tangent_space(normal, wo);
    let ltc_xform = ltc_ggx_transform(NdotV, max(material.roughness, 0.001));

    var cur_probe = c0_probe;
    var sum_weight = 0.0;
    var selected_weight = 0.0;
    var selected_value = 0.0;

    // Cascade 0: exact same 2x2 quad loop and parenthesization as sample_rcpg_at_probe.
    for (var qy = 0u; qy < 4u; qy += 2u) {
        for (var qx = 0u; qx < 4u; qx += 2u) {
            let base_cell = vec2<u32>(qx, qy);
            let values = rcpg_load_quad_lum(0u, cur_probe, base_cell);
            let q = integrate_quad_ltc(tbn, ltc_xform, 0.25, vec2<f32>(base_cell) * 0.25);
            let weights = rcpg_quad_weights(values, q, amps);

            let row0 = weights.x + weights.y;
            let row1 = weights.z + weights.w;
            sum_weight += row0 + row1;

            if c0_target.x >= qx && c0_target.x < qx + 2u && c0_target.y >= qy && c0_target.y < qy + 2u {
                let off = c0_target - base_cell;
                selected_weight = rcpg_quad_component(weights, off);
                selected_value = rcpg_quad_component(values, off);
            }
        }
    }

    var pdf: f32;
    if sum_weight > 0.0 {
        if selected_weight <= 0.0 {
            return 0.0;
        }
        pdf = selected_weight / sum_weight;
    } else {
        pdf = 0.0625;
    }

    // Cascades 1 .. cascade_count - 1: exact matching descent.
    var cur_cell = c0_target;
    var total_transmittance = 1.0;
    if cascade_count > 1u {
        total_transmittance = rcpg_load_transmittance(0u, cur_probe, cur_cell);
    }
    var inv_ang = 0.25;

    for (var cascade = 1u; cascade < cascade_count; cascade++) {
        cur_probe = cur_probe >> vec3<u32>(1u);
        inv_ang *= 0.5;
        let base_cell = cur_cell << vec2<u32>(1u);
        let target_cell = leaf_texel >> vec2<u32>((cascade_count - 1u) - cascade);
        let off = target_cell - base_cell;

        let raw_values = rcpg_load_quad_lum(cascade, cur_probe, base_cell);
        let values = rcpg_reconstruct_quad_values(selected_value, raw_values, total_transmittance);
        let q = integrate_quad_ltc(tbn, ltc_xform, inv_ang, vec2<f32>(base_cell) * inv_ang);
        let weights = rcpg_quad_weights(values, q, amps);

        let quad_sum = (weights.x + weights.y) + (weights.z + weights.w);
        if quad_sum > 0.0 {
            let w = rcpg_quad_component(weights, off);
            if w <= 0.0 {
                return 0.0;
            }
            pdf *= w / quad_sum;
        } else {
            pdf *= 0.25;
        }

        cur_cell = target_cell;
        selected_value = rcpg_quad_component(values, off);

        if cascade + 1u < cascade_count {
            total_transmittance *= rcpg_load_transmittance(cascade, cur_probe, cur_cell);
        }
    }

    let top_res_f = f32(top_res);
    pdf *= top_res_f * top_res_f * 0.25 * octahedral_abs_inv_jacobian(uv * 2.0 - 1.0);

    return select(0.0, pdf, rcpg_is_finite(pdf) && pdf > 0.0);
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
        return RcpgSample(vec3<f32>(0.0), 0.0, false);
    }
    if !grid_contains_rcpg(guiding.min_corner, guiding.extent, position) {
        return RcpgSample(vec3<f32>(0.0), 0.0, false);
    }
    let c0_size = guiding.cascade_layout[0].z;
    let c0_probe = visible_probe_26(guiding.min_corner, guiding.extent, c0_size, position, wo, normal);
    if !rcpg_probe_coord_ready(c0_probe) {
        return RcpgSample(vec3<f32>(0.0), 0.0, false);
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
    let c0_probe = visible_probe_26(guiding.min_corner, guiding.extent, c0_size, position, wo, normal);
    if !rcpg_probe_coord_ready(c0_probe) {
        return 0.0;
    }
    let amps = rcpg_lobe_amplitudes(material, F_ab);
    return rcpg_pdf_at_probe(c0_probe, wo, normal, wi, material, amps);
}

/// Pathtracer consumer: defensive one-sample MIS mixture between BRDF (`1 - g`) and RCPG (`g`),
/// using `visible_probe_26` for C0 lookup and exact mixture PDF for zero bias.
fn rcpg_sample_bounce_mis(
    position: vec3<f32>,
    wo: vec3<f32>,
    normal: vec3<f32>,
    triangle_normal: vec3<f32>,
    material: ResolvedMaterial,
    F_ab: vec2<f32>,
    rng: ptr<function, u32>,
) -> EvaluateAndSampleBrdfResult {
    let g = clamp(guiding.params.w, 0.0, 0.99);
    let in_grid = guiding.control.x > 0u && grid_contains_rcpg(guiding.min_corner, guiding.extent, position);

    var c0_probe = vec3<u32>(0u);
    if in_grid {
        let c0_size = guiding.cascade_layout[0].z;
        c0_probe = visible_probe_26(guiding.min_corner, guiding.extent, c0_size, position, wo, triangle_normal);
        rcpg_mark_probe_coord_active(c0_probe);
    }

    let amps = rcpg_lobe_amplitudes(material, F_ab);
    let can_guide = in_grid
        && guiding_flag_has_prev(guiding)
        && g > 0.0
        && material.roughness > RCPG_MIN_GUIDING_ROUGHNESS
        && dot(normal, wo) >= 0.0001
        && (amps.diffuse + amps.specular) > 0.0
        && rcpg_probe_coord_ready(c0_probe);

    if !can_guide {
        return evaluate_and_sample_brdf(wo, normal, material, F_ab, rng);
    }

    if rand_f(rng) < g {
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
        return EvaluateAndSampleBrdfResult(s.wi, throughput, p_mix, amps.diffuse >= amps.specular);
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

/// Exact matching mixture PDF for `rcpg_sample_bounce_mis` (for NEE MIS against emissives).
fn rcpg_bounce_pdf_mis(
    position: vec3<f32>,
    wo: vec3<f32>,
    normal: vec3<f32>,
    triangle_normal: vec3<f32>,
    wi: vec3<f32>,
    material: ResolvedMaterial,
    F_ab: vec2<f32>,
    material_pdf: f32,
) -> f32 {
    let g = clamp(guiding.params.w, 0.0, 0.99);
    if guiding.control.x == 0u
        || !guiding_flag_has_prev(guiding)
        || g <= 0.0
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
    let c0_probe = visible_probe_26(guiding.min_corner, guiding.extent, c0_size, position, wo, triangle_normal);
    if !rcpg_probe_coord_ready(c0_probe) {
        return material_pdf;
    }

    let p_rcpg = rcpg_pdf_at_probe(c0_probe, wo, normal, wi, material, amps);
    return (1.0 - g) * material_pdf + g * p_rcpg;
}

/// Realtime Solari consumer: 100% RCPG product sampling when `roughness > 0.05` and probe is ready,
/// falling back to Solari's BRDF sampling otherwise.
fn rcpg_sample_bounce_product(
    position: vec3<f32>,
    wo: vec3<f32>,
    normal: vec3<f32>,
    material: ResolvedMaterial,
    F_ab: vec2<f32>,
    rng: ptr<function, u32>,
) -> EvaluateAndSampleBrdfResult {
    let in_grid = guiding.control.x > 0u && grid_contains_rcpg(guiding.min_corner, guiding.extent, position);

    var c0_probe = vec3<u32>(0u);
    if in_grid {
        let c0_size = guiding.cascade_layout[0].z;
        c0_probe = visible_probe_26(guiding.min_corner, guiding.extent, c0_size, position, wo, normal);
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

    let s = sample_rcpg_at_probe(c0_probe, wo, normal, material, amps, rng);
    if !s.valid || s.pdf <= 0.0 || dot(normal, s.wi) <= 0.0 {
        return EvaluateAndSampleBrdfResult(vec3<f32>(0.0), vec3<f32>(0.0), 0.0, false);
    }

    let throughput = evaluate_brdf(wo, s.wi, normal, material, F_ab) / s.pdf;
    if !rcpg_is_finite(throughput.x + throughput.y + throughput.z) {
        return EvaluateAndSampleBrdfResult(vec3<f32>(0.0), vec3<f32>(0.0), 0.0, false);
    }
    return EvaluateAndSampleBrdfResult(s.wi, throughput, s.pdf, amps.diffuse >= amps.specular);
}

/// Exact matching PDF for `rcpg_sample_bounce_product` (for NEE MIS against emissives).
fn rcpg_bounce_pdf_product(
    position: vec3<f32>,
    wo: vec3<f32>,
    normal: vec3<f32>,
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
    let c0_probe = visible_probe_26(guiding.min_corner, guiding.extent, c0_size, position, wo, normal);
    if !rcpg_probe_coord_ready(c0_probe) {
        return material_pdf;
    }

    return rcpg_pdf_at_probe(c0_probe, wo, normal, wi, material, amps);
}
