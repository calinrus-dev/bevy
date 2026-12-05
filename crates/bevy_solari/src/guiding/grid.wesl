// Radiance Cascade Path Guiding (RCPG) — grid addressing, uniform layout, and
// unrolled 7-neighbor octant visible-side probe selection.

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

struct VisibleProbeSearch {
    found_visible: bool,
    best_probe: vec3<u32>,
    best_dist2: f32,
    fallback_probe: vec3<u32>,
    fallback_side: f32,
}

fn consider_visible_candidate(
    state: ptr<function, VisibleProbeSearch>,
    cand: vec3<u32>,
    side: f32,
    dist2: f32,
) {
    if side > 0.0 {
        if !(*state).found_visible || dist2 < (*state).best_dist2 {
            (*state).found_visible = true;
            (*state).best_dist2 = dist2;
            (*state).best_probe = cand;
        }
    } else if !(*state).found_visible && side > (*state).fallback_side {
        (*state).fallback_side = side;
        (*state).fallback_probe = cand;
    }
}

/// Selects the closest C0 probe strictly on the viewer-facing side of the triangle plane.
///
/// Since `base` contains `position` (`|delta_k| <= 0.5 * cell_size`), stepping opposite to
/// `sign(oriented.k)` strictly worsens both `dist^2` and `dot(delta, oriented)` compared to `0`.
/// Therefore the exact closest visible-side probe in the full 3x3x3 neighborhood is guaranteed
/// to be either `base` (fast path) or one of the 7 non-zero offsets in `{0, sx} x {0, sy} x {0, sz}`,
/// including oblique 3D corners such as `(1, 1, 1)`.
fn visible_probe_fast(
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

    let d0 = min_corner + (vec3<f32>(base) + vec3<f32>(0.5)) * cell_size - position;
    let s0 = d0 * oriented;
    let base_side = s0.x + s0.y + s0.z;
    if base_side > 0.0 {
        return base;
    }

    let size_i = i32(cascade_size);
    let base_i = vec3<i32>(base);
    let step_dir = select(vec3<i32>(-1), vec3<i32>(1), oriented >= vec3<f32>(0.0));
    let next_i = base_i + step_dir;

    let ok_x = next_i.x >= 0 && next_i.x < size_i;
    let ok_y = next_i.y >= 0 && next_i.y < size_i;
    let ok_z = next_i.z >= 0 && next_i.z < size_i;

    let d1 = d0 + vec3<f32>(step_dir) * cell_size;
    let d0_sq = d0 * d0;
    let d1_sq = d1 * d1;
    let s1 = d1 * oriented;

    var search = VisibleProbeSearch(false, base, 1e30, base, base_side);

    // 3 face neighbors in the positive-oriented octant.
    if ok_x {
        let nx = u32(next_i.x);
        consider_visible_candidate(
            &search,
            vec3<u32>(nx, base.y, base.z),
            s1.x + s0.y + s0.z,
            d1_sq.x + d0_sq.y + d0_sq.z,
        );
    }
    if ok_y {
        let ny = u32(next_i.y);
        consider_visible_candidate(
            &search,
            vec3<u32>(base.x, ny, base.z),
            s0.x + s1.y + s0.z,
            d0_sq.x + d1_sq.y + d0_sq.z,
        );
    }
    if ok_z {
        let nz = u32(next_i.z);
        consider_visible_candidate(
            &search,
            vec3<u32>(base.x, base.y, nz),
            s0.x + s0.y + s1.z,
            d0_sq.x + d0_sq.y + d1_sq.z,
        );
    }

    // 3 edge neighbors in the positive-oriented octant.
    if ok_x && ok_y {
        let nx = u32(next_i.x);
        let ny = u32(next_i.y);
        consider_visible_candidate(
            &search,
            vec3<u32>(nx, ny, base.z),
            s1.x + s1.y + s0.z,
            d1_sq.x + d1_sq.y + d0_sq.z,
        );
    }
    if ok_x && ok_z {
        let nx = u32(next_i.x);
        let nz = u32(next_i.z);
        consider_visible_candidate(
            &search,
            vec3<u32>(nx, base.y, nz),
            s1.x + s0.y + s1.z,
            d1_sq.x + d0_sq.y + d1_sq.z,
        );
    }
    if ok_y && ok_z {
        let ny = u32(next_i.y);
        let nz = u32(next_i.z);
        consider_visible_candidate(
            &search,
            vec3<u32>(base.x, ny, nz),
            s0.x + s1.y + s1.z,
            d0_sq.x + d1_sq.y + d1_sq.z,
        );
    }

    // 1 corner neighbor in the positive-oriented octant.
    if ok_x && ok_y && ok_z {
        let nx = u32(next_i.x);
        let ny = u32(next_i.y);
        let nz = u32(next_i.z);
        consider_visible_candidate(
            &search,
            vec3<u32>(nx, ny, nz),
            s1.x + s1.y + s1.z,
            d1_sq.x + d1_sq.y + d1_sq.z,
        );
    }

    return select(search.fallback_probe, search.best_probe, search.found_visible);
}
