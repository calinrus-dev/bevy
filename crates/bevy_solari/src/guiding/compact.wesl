import package::guiding::grid::{
    GuidingUniforms,
    PROBE_LIFETIME,
    MAX_CASCADES,
    FLAG_RESET,
    probe_coord_from_linear,
    probe_linear_index,
};

@group(0) @binding(0) var<uniform> guiding: GuidingUniforms;
@group(0) @binding(1) var<storage, read_write> probe_life: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> probe_history: array<u32>;
@group(0) @binding(3) var<storage, read_write> active_probes: array<u32>;
@group(0) @binding(4) var<storage, read_write> active_counts: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> dispatch_indirect: array<u32>;
@group(0) @binding(6) var<storage, read_write> ema_lum: array<f32>;
@group(0) @binding(7) var<storage, read_write> vis_packed: array<u32>;

const MAX_PROBE_HISTORY: u32 = 0xFFFFu;
const MAX_COMPUTE_WORKGROUPS_X: u32 = 65535u;

/// Returns the per-cascade active probe budget, bounded by the cascade's total probe count.
fn effective_max_probe_updates(cascade: u32) -> u32 {
    let size = guiding.cascade_layout[cascade].z;
    let probe_count = size * size * size;
    let user_max = guiding.control.w;
    return select(min(user_max, probe_count), probe_count, user_max == 0u);
}

/// Power-of-two bijection that fairly rotates which probes claim slots under a
/// per-frame update budget while keeping identity sequential order when uncapped.
fn rotated_probe_linear(gid: u32, probe_count: u32, max_updates: u32) -> u32 {
    if max_updates >= probe_count {
        return gid;
    }
    let step = (probe_count >> 1u) + (probe_count >> 3u) + 1u;
    let offset = guiding.control.y * step;
    return (gid + offset) & (probe_count - 1u);
}

fn clear_probe_texels(cascade: u32, probe_linear: u32) {
    let cascade_info = guiding.cascade_layout[cascade];
    let ang = cascade_info.w;
    let texels_per_probe = ang * ang;
    let base = cascade_info.x + probe_linear * texels_per_probe;
    for (var i = 0u; i < texels_per_probe; i++) {
        ema_lum[base + i] = 0.0;
        vis_packed[base + i] = 0u;
    }
}

/// Marks the exact enclosing parent probe (`coord >> 1u`) in `cascade + 1` alive,
/// matching the parent voxel read by `gather.wesl` and `traverse.wesl`.
fn propagate_parent_life(cascade: u32, probe_linear: u32, size: u32) {
    let next_cascade = cascade + 1u;
    if next_cascade >= guiding.control.x {
        return;
    }
    let coord = probe_coord_from_linear(probe_linear, size);
    let parent_coord = coord >> vec3<u32>(1u);
    let parent_layout = guiding.cascade_layout[next_cascade];
    let parent_global_idx = parent_layout.y + probe_linear_index(parent_coord, parent_layout.z);
    atomicStore(&probe_life[parent_global_idx], PROBE_LIFETIME);
}

@compute @workgroup_size(1, 1, 1)
fn reset_active_counts() {
    for (var c = 0u; c < MAX_CASCADES; c++) {
        atomicStore(&active_counts[c], 0u);
        let base = c * 4u;
        dispatch_indirect[base + 0u] = 0u;
        dispatch_indirect[base + 1u] = 1u;
        dispatch_indirect[base + 2u] = 1u;
        dispatch_indirect[base + 3u] = 0u;
    }
}

/// Clears `probe_life` for all upper cascades (`c >= 1`) prior to bottom-up
/// propagation so upper probes die cleanly once all of their C0 descendants die.
@compute @workgroup_size(64, 1, 1)
fn reset_upper_life(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let cascade_count = guiding.control.x;
    if cascade_count <= 1u {
        return;
    }
    let c0_size = guiding.cascade_layout[0].z;
    let c0_probes = c0_size * c0_size * c0_size;
    let last_layout = guiding.cascade_layout[cascade_count - 1u];
    let last_size = last_layout.z;
    let total_probes = last_layout.y + last_size * last_size * last_size;

    let global_idx = c0_probes + global_id.x;
    if global_idx >= total_probes {
        return;
    }
    atomicStore(&probe_life[global_idx], 0u);
}

@compute @workgroup_size(64, 1, 1)
fn decay_c0(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let cascade_info = guiding.cascade_layout[0];
    let size = cascade_info.z;
    let probe_count = size * size * size;
    if global_id.x >= probe_count {
        return;
    }

    let max_updates = effective_max_probe_updates(0u);
    let probe_linear = rotated_probe_linear(global_id.x, probe_count, max_updates);
    let global_idx = cascade_info.y + probe_linear;
    let is_reset = (guiding.control.z & FLAG_RESET) != 0u;

    var life = atomicLoad(&probe_life[global_idx]);
    if is_reset {
        life = 0u;
        atomicStore(&probe_life[global_idx], 0u);
    } else if life > 0u {
        life -= 1u;
        atomicStore(&probe_life[global_idx], life);
    }

    if life > 0u {
        propagate_parent_life(0u, probe_linear, size);
        let slot = atomicAdd(&active_counts[0], 1u);
        if slot < max_updates {
            active_probes[cascade_info.y + slot] = probe_linear;
            probe_history[global_idx] = min(probe_history[global_idx] + 1u, MAX_PROBE_HISTORY);
        }
    } else {
        let old_history = probe_history[global_idx];
        if old_history > 0u || is_reset {
            probe_history[global_idx] = 0u;
            clear_probe_texels(0u, probe_linear);
        }
    }
}

fn propagate_and_compact_cascade(cascade: u32, gid: u32) {
    if cascade >= guiding.control.x {
        return;
    }
    let cascade_info = guiding.cascade_layout[cascade];
    let size = cascade_info.z;
    let probe_count = size * size * size;
    if gid >= probe_count {
        return;
    }

    let max_updates = effective_max_probe_updates(cascade);
    let probe_linear = rotated_probe_linear(gid, probe_count, max_updates);
    let global_idx = cascade_info.y + probe_linear;
    let is_reset = (guiding.control.z & FLAG_RESET) != 0u;

    var life = atomicLoad(&probe_life[global_idx]);
    if is_reset {
        life = 0u;
        atomicStore(&probe_life[global_idx], 0u);
    }

    if life > 0u {
        propagate_parent_life(cascade, probe_linear, size);
        let slot = atomicAdd(&active_counts[cascade], 1u);
        if slot < max_updates {
            active_probes[cascade_info.y + slot] = probe_linear;
            probe_history[global_idx] = min(probe_history[global_idx] + 1u, MAX_PROBE_HISTORY);
        }
    } else {
        let old_history = probe_history[global_idx];
        if old_history > 0u || is_reset {
            probe_history[global_idx] = 0u;
            clear_probe_texels(cascade, probe_linear);
        }
    }
}

@compute @workgroup_size(64, 1, 1)
fn propagate_and_compact_c1(@builtin(global_invocation_id) global_id: vec3<u32>) {
    propagate_and_compact_cascade(1u, global_id.x);
}

@compute @workgroup_size(64, 1, 1)
fn propagate_and_compact_c2(@builtin(global_invocation_id) global_id: vec3<u32>) {
    propagate_and_compact_cascade(2u, global_id.x);
}

@compute @workgroup_size(64, 1, 1)
fn propagate_and_compact_c3(@builtin(global_invocation_id) global_id: vec3<u32>) {
    propagate_and_compact_cascade(3u, global_id.x);
}

@compute @workgroup_size(64, 1, 1)
fn propagate_and_compact_c4(@builtin(global_invocation_id) global_id: vec3<u32>) {
    propagate_and_compact_cascade(4u, global_id.x);
}

@compute @workgroup_size(1, 1, 1)
fn write_dispatch_indirect() {
    let cascade_count = guiding.control.x;
    for (var c = 0u; c < MAX_CASCADES; c++) {
        let base = c * 4u;
        if c < cascade_count {
            let raw_count = atomicLoad(&active_counts[c]);
            let max_updates = effective_max_probe_updates(c);
            let count = min(raw_count, max_updates);
            atomicStore(&active_counts[c], count);

            let ang = guiding.cascade_layout[c].w;
            let tiles_per_side = ang / 4u;
            let tiles_per_probe = tiles_per_side * tiles_per_side;
            let total_tiles = count * tiles_per_probe;
            let total_wgs = (total_tiles + 3u) / 4u;
            var dispatch_x = total_wgs;
            var dispatch_y = 1u;
            if total_wgs > MAX_COMPUTE_WORKGROUPS_X {
                dispatch_y =
                    (total_wgs + MAX_COMPUTE_WORKGROUPS_X - 1u) / MAX_COMPUTE_WORKGROUPS_X;
                dispatch_x = (total_wgs + dispatch_y - 1u) / dispatch_y;
            }

            dispatch_indirect[base + 0u] = dispatch_x;
            dispatch_indirect[base + 1u] = dispatch_y;
            dispatch_indirect[base + 2u] = 1u;
            dispatch_indirect[base + 3u] = 0u;
        } else {
            atomicStore(&active_counts[c], 0u);
            dispatch_indirect[base + 0u] = 0u;
            dispatch_indirect[base + 1u] = 1u;
            dispatch_indirect[base + 2u] = 1u;
            dispatch_indirect[base + 3u] = 0u;
        }
    }
}
