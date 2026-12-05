// Radiance Cascade Path Guiding (RCPG) — grid addressing, uniform layout, and
// 26-neighbor visible-side probe selection.

const PROBE_LIFETIME: u32 = 16u;
const MAX_CASCADES: u32 = 5u;

const FLAG_RESET: u32 = 1u;
const FLAG_INCLUDE_EMISSIVES: u32 = 2u;
const FLAG_RECURSIVE_MULTI_BOUNCE: u32 = 4u;
const FLAG_HAS_PREV_FRAME: u32 = 8u;

/// Uniform layout shared between CPU (`prepare.rs`) and all RCPG compute/sampling shaders.
/// Total size: 224 bytes (16-byte aligned, zero implicit padding).
struct GuidingUniforms {
    min_corner: vec3<f32>,
    extent: f32,
    /// intervals[c] = vec4(t_start, t_end, cell_size, f32(angular_res)) for c in 0..5
    intervals: array<vec4<f32>, 5>,
    /// cascade_layout[c] = vec4(texel_offset, probe_offset, cascade_size, angular_res) for c in 0..5
    cascade_layout: array<vec4<u32>, 5>,
    /// R5 quasirandom jitter for this frame: xyz = origin jitter in [0,1)^3, w = dir jitter u in [0,1)
    jitter_a: vec4<f32>,
    /// x = dir jitter v in [0,1), y = temporal_alpha, z = floor_gamma, w = pathtracer_guide_fraction
    params: vec4<f32>,
    /// x = cascade_count, y = frame_index, z = flags, w = max_probe_updates
    control: vec4<u32>,
}

fn guiding_flag_reset(u: GuidingUniforms) -> bool {
    return (u.control.z & FLAG_RESET) != 0u;
}

fn guiding_flag_include_emissives(u: GuidingUniforms) -> bool {
    return (u.control.z & FLAG_INCLUDE_EMISSIVES) != 0u;
}

fn guiding_flag_recursive(u: GuidingUniforms) -> bool {
    return (u.control.z & FLAG_RECURSIVE_MULTI_BOUNCE) != 0u;
}

fn guiding_flag_has_prev(u: GuidingUniforms) -> bool {
    return (u.control.z & FLAG_HAS_PREV_FRAME) != 0u;
}

fn grid_contains_rcpg(min_corner: vec3<f32>, extent: f32, position: vec3<f32>) -> bool {
    let max_corner = min_corner + vec3<f32>(extent);
    return extent > 0.0 && all(position >= min_corner) && all(position <= max_corner);
}

fn probe_coord_for_position(
    min_corner: vec3<f32>,
    extent: f32,
    cascade_size: u32,
    position: vec3<f32>,
) -> vec3<u32> {
    let inv_extent = 1.0 / max(extent, 1e-6);
    let fcoord = (position - min_corner) * inv_extent;
    let max_idx = f32(max(cascade_size, 1u) - 1u);
    let clamped = clamp(floor(fcoord * f32(cascade_size)), vec3<f32>(0.0), vec3<f32>(max_idx));
    return vec3<u32>(clamped);
}

fn probe_linear_index(probe: vec3<u32>, cascade_size: u32) -> u32 {
    return (probe.z * cascade_size + probe.y) * cascade_size + probe.x;
}

fn probe_coord_from_linear(linear: u32, cascade_size: u32) -> vec3<u32> {
    let plane = cascade_size * cascade_size;
    let z = linear / plane;
    let rem = linear - z * plane;
    let y = rem / cascade_size;
    let x = rem - y * cascade_size;
    return vec3<u32>(x, y, z);
}

fn probe_global_index(cascade_probe_offset: u32, probe: vec3<u32>, cascade_size: u32) -> u32 {
    return cascade_probe_offset + probe_linear_index(probe, cascade_size);
}

fn texel_global_index(
    cascade_texel_offset: u32,
    probe: vec3<u32>,
    cascade_size: u32,
    texel: vec2<u32>,
    angular_res: u32,
) -> u32 {
    let p_lin = probe_linear_index(probe, cascade_size);
    return cascade_texel_offset + ((p_lin * angular_res + texel.y) * angular_res + texel.x);
}

/// Selects the closest C0 probe strictly on the viewer-facing side of the triangle plane.
/// Checks the containing cell first, then all 26 neighbors in the 3x3x3 neighborhood
/// (face, edge, and corner neighbors) so oblique 3D corners such as (1,1,1) always find
/// a valid visible-side probe inside the grid.
fn visible_probe_26(
    min_corner: vec3<f32>,
    extent: f32,
    cascade_size: u32,
    position: vec3<f32>,
    wo: vec3<f32>,
    triangle_normal: vec3<f32>,
) -> vec3<u32> {
    let base = probe_coord_for_position(min_corner, extent, cascade_size, position);
    let cell_size = extent / f32(max(cascade_size, 1u));

    var oriented = triangle_normal;
    let n_len2 = dot(oriented, oriented);
    if n_len2 < 1e-12 {
        oriented = wo;
    } else {
        oriented *= inverseSqrt(n_len2);
        if dot(oriented, wo) < 0.0 {
            oriented = -oriented;
        }
    }

    let base_center = min_corner + (vec3<f32>(base) + vec3<f32>(0.5)) * cell_size;
    let base_side = dot(base_center - position, oriented);
    if base_side > 0.0 {
        return base;
    }

    let size_i = i32(cascade_size);
    let base_i = vec3<i32>(base);

    var found_visible = false;
    var best_probe = base;
    var best_dist2 = 1e30;

    var best_fallback_probe = base;
    var best_fallback_side = base_side;

    for (var dz: i32 = -1; dz <= 1; dz++) {
        let nz = base_i.z + dz;
        if nz < 0 || nz >= size_i {
            continue;
        }
        for (var dy: i32 = -1; dy <= 1; dy++) {
            let ny = base_i.y + dy;
            if ny < 0 || ny >= size_i {
                continue;
            }
            for (var dx: i32 = -1; dx <= 1; dx++) {
                if dx == 0 && dy == 0 && dz == 0 {
                    continue;
                }
                let nx = base_i.x + dx;
                if nx < 0 || nx >= size_i {
                    continue;
                }

                let cand = vec3<u32>(u32(nx), u32(ny), u32(nz));
                let cand_center = min_corner + (vec3<f32>(cand) + vec3<f32>(0.5)) * cell_size;
                let delta = cand_center - position;
                let side = dot(delta, oriented);

                if side > 0.0 {
                    let dist2 = dot(delta, delta);
                    if !found_visible || dist2 < best_dist2 {
                        found_visible = true;
                        best_dist2 = dist2;
                        best_probe = cand;
                    }
                } else if !found_visible && side > best_fallback_side {
                    best_fallback_side = side;
                    best_fallback_probe = cand;
                }
            }
        }
    }

    return select(best_fallback_probe, best_probe, found_visible);
}
