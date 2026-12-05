// Radiance Cascade Path Guiding (RCPG) — two-pass race-free neighbor bootstrap
// (`bootstrap_c0..c4`) and top-down cascade gathering (`gather_c0..c4`),
// temporal EMA accumulation, and anti-zero luminance floor.

import package::guiding::grid::{
    GuidingUniforms,
    probe_coord_from_linear,
    probe_global_index,
    probe_linear_index,
    texel_global_index,
};

@group(0) @binding(0) var<uniform> guiding: GuidingUniforms;
@group(0) @binding(1) var<storage, read> trace_lum: array<f32>;
@group(0) @binding(2) var<storage, read_write> ema_lum: array<f32>;
@group(0) @binding(3) var<storage, read_write> final_lum: array<f32>;
@group(0) @binding(4) var<storage, read_write> vis_packed: array<u32>;
@group(0) @binding(5) var<storage, read> active_probes: array<u32>;
@group(0) @binding(6) var<storage, read> active_counts: array<u32>;
@group(0) @binding(7) var<storage, read> probe_history: array<u32>;

var<workgroup> local_values: array<array<array<f32, 4>, 4>, 4>;

/// Pass 1 (`bootstrap_c{c}`): cold-start neighbor bootstrap for newly active probes (`history <= 1u`).
/// Readers only inspect face neighbors with `n_hist > 1u` while writers only update `history <= 1u`
/// slots, so read and write sets are strictly disjoint with zero same-dispatch data races.
fn bootstrap_cascade(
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
    if probe_slot >= active_counts[cascade] {
        return;
    }

    let probe_lin = active_probes[probe_offset + probe_slot];
    let global_probe = probe_offset + probe_lin;
    if probe_history[global_probe] > 1u {
        return;
    }

    let tile_index = tile_global - probe_slot * tiles_per_probe;
    let tile_y = tile_index / tiles_per_side;
    let tile_x = tile_index - tile_y * tiles_per_side;
    let texel = vec2<u32>(tile_x * 4u + local_id.y, tile_y * 4u + local_id.z);
    let probe = probe_coord_from_linear(probe_lin, cascade_size);
    let idx = texel_offset + ((probe_lin * ang_res + texel.y) * ang_res + texel.x);

    var prev_col = 0.0;
    var prev_vis = 0.0;
    var sum_weight = 0.0;

    let size_i = i32(cascade_size);
    let probe_i = vec3<i32>(probe);
    let neighbor_offsets = array<vec3<i32>, 6>(
        vec3<i32>(-1, 0, 0),
        vec3<i32>(1, 0, 0),
        vec3<i32>(0, -1, 0),
        vec3<i32>(0, 1, 0),
        vec3<i32>(0, 0, -1),
        vec3<i32>(0, 0, 1),
    );

    for (var i = 0u; i < 6u; i++) {
        let np = probe_i + neighbor_offsets[i];
        if any(np < vec3<i32>(0)) || any(np >= vec3<i32>(size_i)) {
            continue;
        }
        let np_u = vec3<u32>(np);
        let n_global_probe = probe_global_index(probe_offset, np_u, cascade_size);
        let n_hist = probe_history[n_global_probe];
        if n_hist > 1u {
            let w = f32(n_hist - 1u);
            let n_idx = texel_global_index(texel_offset, np_u, cascade_size, texel, ang_res);
            let n_col = max(ema_lum[n_idx], 0.0);
            let n_vis = unpack2x16unorm(vis_packed[n_idx]).x;
            sum_weight += w;
            prev_col += n_col * w;
            prev_vis += n_vis * w;
        }
    }

    if sum_weight > 0.0 {
        let inv_w = 1.0 / sum_weight;
        let dst_vis = unpack2x16unorm(vis_packed[idx]).y;
        ema_lum[idx] = prev_col * inv_w;
        vis_packed[idx] = pack2x16unorm(vec2<f32>(prev_vis * inv_w, dst_vis));
    } else {
        // Sentinel indicating no converged neighbors were available for bootstrap.
        ema_lum[idx] = -1.0;
    }
}

/// Pass 2 (`gather_c{c}`): blends trace samples with previous/bootstrapped EMA, carries upper-cascade
/// radiance from `cascade + 1`, and writes the anti-zero floored `final_lum`.
fn gather_cascade(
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
    let active_count = active_counts[cascade];
    let is_active = probe_slot < active_count;

    var idx = 0u;
    var ema_col = 0.0;

    if is_active {
        let tile_y = tile_index / tiles_per_side;
        let tile_x = tile_index - tile_y * tiles_per_side;
        let texel = vec2<u32>(tile_x * 4u + local_id.y, tile_y * 4u + local_id.z);

        let probe_lin = active_probes[probe_offset + probe_slot];
        let probe = probe_coord_from_linear(probe_lin, cascade_size);
        let global_probe = probe_offset + probe_lin;
        idx = texel_offset + ((probe_lin * ang_res + texel.y) * ang_res + texel.x);

        var dst_col = max(trace_lum[idx], 0.0);
        let vis_pair = unpack2x16unorm(vis_packed[idx]);
        let dst_vis = vis_pair.y;
        let history = probe_history[global_probe];
        let alpha = clamp(guiding.params.y, 0.001, 1.0);

        var prev_col: f32;
        var prev_vis: f32;
        var blend_ratio: f32;
        if history <= 1u {
            let boot_col = ema_lum[idx];
            if boot_col < 0.0 {
                prev_col = 0.0;
                prev_vis = 0.0;
                blend_ratio = 1.0;
            } else {
                prev_col = boot_col;
                prev_vis = vis_pair.x;
                blend_ratio = max(0.5, alpha);
            }
        } else {
            prev_col = max(ema_lum[idx], 0.0);
            prev_vis = vis_pair.x;
            blend_ratio = max(1.0 / f32(history), alpha);
        }

        let ema_vis = clamp(mix(prev_vis, dst_vis, blend_ratio), 0.0, 1.0);

        if cascade + 1u < cascade_count {
            let upper_layout = guiding.cascade_layout[cascade + 1u];
            let upper_texel_offset = upper_layout.x;
            let upper_probe_offset = upper_layout.y;
            let upper_size = upper_layout.z;
            let upper_ang = upper_layout.w;
            let upper_probe = probe >> vec3<u32>(1u);
            let upper_probe_lin = probe_linear_index(upper_probe, upper_size);
            let upper_global_probe = upper_probe_offset + upper_probe_lin;

            if probe_history[upper_global_probe] > 0u {
                let upper_base_texel = texel << vec2<u32>(1u);
                let row0 = upper_texel_offset + (upper_probe_lin * upper_ang + upper_base_texel.y) * upper_ang + upper_base_texel.x;
                let row1 = row0 + upper_ang;

                let r0 = max(ema_lum[row0], 0.0);
                let r1 = max(ema_lum[row0 + 1u], 0.0);
                let r2 = max(ema_lum[row1], 0.0);
                let r3 = max(ema_lum[row1 + 1u], 0.0);
                dst_col += 0.25 * (r0 + r1 + r2 + r3) * (1.0 - ema_vis);
            }
        }

        ema_col = max(mix(prev_col, dst_col, blend_ratio), 0.0);
        ema_lum[idx] = ema_col;
        vis_packed[idx] = pack2x16unorm(vec2<f32>(ema_vis, ema_vis));
        local_values[local_id.x][local_id.y][local_id.z] = ema_col;
    } else {
        local_values[local_id.x][local_id.y][local_id.z] = 0.0;
    }

    workgroupBarrier();

    if is_active {
        var l_avg = 0.0;
        if cascade == 0u {
            for (var y = 0u; y < 4u; y++) {
                for (var x = 0u; x < 4u; x++) {
                    l_avg += local_values[local_id.x][x][y];
                }
            }
            l_avg *= 0.0625;
        } else {
            let bx = local_id.y & ~1u;
            let by = local_id.z & ~1u;
            l_avg = (
                local_values[local_id.x][bx][by] +
                local_values[local_id.x][bx + 1u][by] +
                local_values[local_id.x][bx][by + 1u] +
                local_values[local_id.x][bx + 1u][by + 1u]
            ) * 0.25;
        }

        let floor_gamma = max(guiding.params.z, 0.0);
        final_lum[idx] = max(ema_col + l_avg * floor_gamma, 1e-4);
    }
}

@compute @workgroup_size(4, 4, 4)
fn bootstrap_c0(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    bootstrap_cascade(0u, workgroup_id, num_workgroups, local_id);
}

@compute @workgroup_size(4, 4, 4)
fn bootstrap_c1(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    bootstrap_cascade(1u, workgroup_id, num_workgroups, local_id);
}

@compute @workgroup_size(4, 4, 4)
fn bootstrap_c2(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    bootstrap_cascade(2u, workgroup_id, num_workgroups, local_id);
}

@compute @workgroup_size(4, 4, 4)
fn bootstrap_c3(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    bootstrap_cascade(3u, workgroup_id, num_workgroups, local_id);
}

@compute @workgroup_size(4, 4, 4)
fn bootstrap_c4(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    bootstrap_cascade(4u, workgroup_id, num_workgroups, local_id);
}

@compute @workgroup_size(4, 4, 4)
fn gather_c0(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    gather_cascade(0u, workgroup_id, num_workgroups, local_id);
}

@compute @workgroup_size(4, 4, 4)
fn gather_c1(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    gather_cascade(1u, workgroup_id, num_workgroups, local_id);
}

@compute @workgroup_size(4, 4, 4)
fn gather_c2(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    gather_cascade(2u, workgroup_id, num_workgroups, local_id);
}

@compute @workgroup_size(4, 4, 4)
fn gather_c3(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    gather_cascade(3u, workgroup_id, num_workgroups, local_id);
}

@compute @workgroup_size(4, 4, 4)
fn gather_c4(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    gather_cascade(4u, workgroup_id, num_workgroups, local_id);
}
