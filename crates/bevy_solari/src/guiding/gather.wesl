// Radiance Cascade Path Guiding (RCPG) — top-down cascade gathering,
// temporal EMA accumulation, neighbor bootstrap, and anti-zero luminance floor.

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

fn gather_cascade(cascade: u32, global_id: vec3<u32>, local_id: vec3<u32>) {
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
    let tile_global = global_id.x;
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
        var prev_col = max(ema_lum[idx], 0.0);
        let vis_pair = unpack2x16unorm(vis_packed[idx]);
        var prev_vis = vis_pair.x;
        let dst_vis = vis_pair.y;
        let history = probe_history[global_probe];
        let alpha = clamp(guiding.params.y, 0.001, 1.0);

        var blend_ratio: f32;
        if history <= 1u {
            // Cold-start neighbor bootstrap from up to 6 face neighbors with converged history.
            prev_col = 0.0;
            prev_vis = 0.0;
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
                prev_col *= inv_w;
                prev_vis *= inv_w;
                blend_ratio = max(0.5, alpha);
            } else {
                // No converged neighbors yet: accept first-frame sample at full weight.
                blend_ratio = 1.0;
            }
        } else {
            blend_ratio = max(1.0 / f32(history), alpha);
        }

        let ema_vis = clamp(mix(prev_vis, dst_vis, blend_ratio), 0.0, 1.0);

        if cascade + 1u < cascade_count {
            let upper_layout = guiding.cascade_layout[cascade + 1u];
            let upper_texel_offset = upper_layout.x;
            let upper_size = upper_layout.z;
            let upper_ang = upper_layout.w;
            let upper_probe = probe >> vec3<u32>(1u);
            let upper_base_texel = texel << vec2<u32>(1u);
            let upper_probe_lin = probe_linear_index(upper_probe, upper_size);
            let row0 = upper_texel_offset + (upper_probe_lin * upper_ang + upper_base_texel.y) * upper_ang + upper_base_texel.x;
            let row1 = row0 + upper_ang;

            let r0 = max(ema_lum[row0], 0.0);
            let r1 = max(ema_lum[row0 + 1u], 0.0);
            let r2 = max(ema_lum[row1], 0.0);
            let r3 = max(ema_lum[row1 + 1u], 0.0);
            dst_col += 0.25 * (r0 + r1 + r2 + r3) * (1.0 - ema_vis);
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
fn gather_c0(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    gather_cascade(0u, global_id, local_id);
}

@compute @workgroup_size(4, 4, 4)
fn gather_c1(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    gather_cascade(1u, global_id, local_id);
}

@compute @workgroup_size(4, 4, 4)
fn gather_c2(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    gather_cascade(2u, global_id, local_id);
}

@compute @workgroup_size(4, 4, 4)
fn gather_c3(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    gather_cascade(3u, global_id, local_id);
}

@compute @workgroup_size(4, 4, 4)
fn gather_c4(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    gather_cascade(4u, global_id, local_id);
}
