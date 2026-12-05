/// Octahedral direction encoding/decoding, inverse Jacobian, and LTC tangent frame
/// for Radiance Cascade Path Guiding (RCPG V9).
///
/// Uses Y-up octahedral parameterization matching Tauray (`math.glsl`).
/// Pure standard f32 WGSL (no f16 or ray query extensions).

const INV_SQRT_3: f32 = 0.57735027;

/// Maps packed octahedral coordinates `packed` in `[-1, 1]^2` to a unit direction on `S^2` (Y-up).
fn octahedral_decode_rcpg(packed: vec2<f32>) -> vec3<f32> {
    let p = clamp(packed, vec2<f32>(-1.0), vec2<f32>(1.0));
    var n = vec3<f32>(
        p.x,
        1.0 - abs(p.x) - abs(p.y),
        p.y,
    );
    let ny = clamp(n.y, -1.0, 0.0);
    n.x += select(-ny, ny, n.x >= 0.0);
    n.z += select(-ny, ny, n.z >= 0.0);
    return normalize(n);
}

/// Maps a world-space direction `dir` to packed octahedral coordinates in `[-1, 1]^2` (Y-up).
/// Safely returns `vec2(0.0)` for degenerate near-zero input vectors.
fn octahedral_encode_rcpg(dir: vec3<f32>) -> vec2<f32> {
    let l1 = abs(dir.x) + abs(dir.y) + abs(dir.z);
    if l1 < 1e-8 {
        return vec2<f32>(0.0, 0.0);
    }
    let p = dir / l1;
    if p.y >= 0.0 {
        return p.xz;
    }
    let signs = select(vec2<f32>(-1.0), vec2<f32>(1.0), p.xz >= vec2<f32>(0.0));
    return (vec2<f32>(1.0) - abs(p.zx)) * signs;
}

/// Maps probe UV coordinates in `[0, 1]^2` to a unit direction on `S^2` (Y-up).
fn uv_to_direction_rcpg(uv: vec2<f32>) -> vec3<f32> {
    return octahedral_decode_rcpg(uv * 2.0 - 1.0);
}

/// Maps a world-space direction to probe UV coordinates in `[0, 1]^2`.
fn direction_to_uv_rcpg(dir: vec3<f32>) -> vec2<f32> {
    return saturate(octahedral_encode_rcpg(dir) * 0.5 + 0.5);
}

/// Returns `|d(packed)/d(omega)| = d * sqrt(d)` for `packed` in `[-1, 1]^2`,
/// where `d = ||v(packed)||^2` is the squared radius on the unit octahedron (`d in [1/3, 1]`).
///
/// For uniform sampling within a texel of an `N x N` octahedral probe chosen with discrete
/// probability `P(texel)`, the solid-angle PDF is:
/// `p(omega) = P(texel) * N^2 * 0.25 * octahedral_abs_inv_jacobian(uv * 2.0 - 1.0)`.
fn octahedral_abs_inv_jacobian(packed: vec2<f32>) -> f32 {
    let p = clamp(packed, vec2<f32>(-1.0), vec2<f32>(1.0));
    let u = abs(p.x);
    let v = abs(p.y);

    let t = 1.0 - u - v;
    let d_inner = select(1.0, 2.0, t < 0.0) * t + (u * u + u * v + v * v);
    let d = max(2.0 * d_inner - 1.0, 1e-6);
    return d * sqrt(d);
}

/// Constructs an arbitrary unit tangent perpendicular to `normal`.
fn create_fallback_tangent(normal: vec3<f32>) -> vec3<f32> {
    var major: vec3<f32>;
    if abs(normal.x) < INV_SQRT_3 {
        major = vec3<f32>(1.0, 0.0, 0.0);
    } else if abs(normal.y) < INV_SQRT_3 {
        major = vec3<f32>(0.0, 1.0, 0.0);
    } else {
        major = vec3<f32>(0.0, 0.0, 1.0);
    }
    return normalize(cross(normal, major));
}

/// Constructs a right-handed tangent-space basis aligned with the view direction `view` (`wo`),
/// matching Tauray's LTC convention:
/// - `col0` (`tbn[0]`): tangent aligned with projected `view` (`dot(view, tangent) >= 0`),
///   with an orthonormal fallback when `view` is parallel to `normal`.
/// - `col1` (`tbn[1]`): bitangent `cross(normal, tangent)`.
/// - `col2` (`tbn[2]`): normalized `normal`.
fn create_ltc_tangent_space(normal: vec3<f32>, view: vec3<f32>) -> mat3x3<f32> {
    let n_len2 = dot(normal, normal);
    let n = select(vec3<f32>(0.0, 1.0, 0.0), normal * inverseSqrt(n_len2), n_len2 > 1e-12);
    var tangent = view - n * dot(view, n);
    let len2 = dot(tangent, tangent);
    if len2 < 1e-7 {
        tangent = create_fallback_tangent(n);
    } else {
        tangent = tangent * inverseSqrt(len2);
    }
    let bitangent = cross(n, tangent);
    return mat3x3<f32>(tangent, bitangent, n);
}
