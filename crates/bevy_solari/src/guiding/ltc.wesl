/// Linearly Transformed Cosines (LTC) analytical GGX polynomial fit and
/// 2x2 octahedral texel quad integration for RCPG V9.
///
/// Ported to standard f32 WGSL (no f16 extensions) from Tauray (`ltc.glsl`, `radiance_cascades.glsl`).
///
/// Normalization convention:
/// `angle_per_sin_angle_fast` includes `1 / (2 * PI)` (Baum et al. 1989 Eq. 2), so each component of
/// `QuadLtcIntegrals` equals the unit-normalized hemispherical integral:
/// - `diffuse[k]  = (1 / PI) * integral_{texel_k} max(0, dot(w, N)) d_omega`
/// - `specular[k] = (1 / PI) * integral_{M^-1(texel_k)} max(0, w'_z) d_omega' = integral_{texel_k} D_LTC(w) d_omega`
/// Both `diffuse` and `specular` sum to `~1.0` over the upper hemisphere of a probe.

import package::guiding::octahedral::uv_to_direction_rcpg;

/// Analytical diffuse and GGX-LTC specular integrals over a 2x2 block of probe texels.
///
/// Explicit component layout (eliminates Tauray's `zxwy` textureGather swizzle):
/// - `x`: texel `(0, 0)` at `base_uv + (0, 0) * inv_probe_res`
/// - `y`: texel `(1, 0)` at `base_uv + (1, 0) * inv_probe_res`
/// - `z`: texel `(0, 1)` at `base_uv + (0, 1) * inv_probe_res`
/// - `w`: texel `(1, 1)` at `base_uv + (1, 1) * inv_probe_res`
struct QuadLtcIntegrals {
    diffuse: vec4<f32>,
    specular: vec4<f32>,
}

/// Evaluates Tauray's 3-parameter horizon-preserving GGX LTC inverse transform `(a, b, c)`:
///
/// ```
/// M^-1 = [ a  0  b ]
///        [ 0  1  0 ]
///        [ 0  0  c ]
/// ```
///
/// Arguments:
/// - `vdotn`: cosine of view angle `dot(wo, normal)`, clamped to `[0.0001, 1.0]`.
/// - `roughness`: linear GGX roughness alpha (`material.roughness = perceptual_roughness^2`),
///   clamped to `[0.001, 1.0]`.
///
/// Outputs `(a, b, c)` with `a >= 1e-4` and `c >= 1e-4` so `M^-1` is always non-singular and
/// orientation-preserving (`det = a * c > 0`).
fn ltc_ggx_transform(vdotn: f32, roughness: f32) -> vec3<f32> {
    let x = clamp(vdotn, 0.0001, 1.0);
    let r = clamp(roughness, 0.001, 1.0);
    let y = sqrt(r);

    let x2 = x * x;
    let x4 = x2 * x2;
    let x5 = x4 * x;

    let y2 = r;
    let y3 = y2 * y;
    let y4 = r * r;
    let y5 = y4 * y;
    let y8 = y4 * y4;

    var a = 0.439155 * y2 - 0.452528;
    a = a * y4 + 0.013373;
    a = a * x4 + y4 * (1.479211 * y2 - 2.465839) + 0.986627;
    a = a * x2 + y4 * (-1.918366 * y2 + 2.918366);

    var b = y3 * (11.695919 * y5 + 1.158242) - 12.854162;
    b = b * x - 23.287031 * y8 + 23.287031;
    b = b * x + 11.372538 * y8 - 11.372538;
    b = b * x5 + y3 * (0.980265 * y5 - 1.919935) + 0.939669;
    b = b * x + y3 * (0.761692 - 0.761692 * y5);

    var c = 1.160692 * y + 1.702139;
    c = c * y + x * (3.131133 * x - 5.134411);
    c = c * y + 0.972169;
    c = x * (-2.467024 * x + 4.108407) + c;
    c = c * y2;

    return vec3<f32>(max(a, 1e-4), b, max(c, 1e-4));
}

/// Applies the 3-parameter LTC inverse transform `(a, b, c)` to a tangent-space direction `dir`
/// and normalizes the result onto the unit sphere. Returns `vec3(0.0)` for degenerate inputs.
fn ltc_transform_dir3(transform: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    let new_dir = vec3<f32>(
        dir.x * transform.x + dir.z * transform.y,
        dir.y,
        dir.z * transform.z,
    );
    let len2 = dot(new_dir, new_dir);
    return select(vec3<f32>(0.0), new_dir * inverseSqrt(len2), len2 > 1e-12);
}

/// Fast cubic approximation to `(theta / sin(theta)) / (2 * PI)` where `theta = acos(cos_theta)`.
fn angle_per_sin_angle_fast(cos_theta: f32) -> f32 {
    let d = clamp(cos_theta, -0.9999, 1.0);
    let poly = ((-0.709693 * d + 3.787823) * d + 20.448902) * d + 15.951386;
    return inverseSqrt(max(poly, 1e-6));
}

/// Signed z-component of the Baum et al. spherical edge vector form factor between unit vectors
/// `a` and `b` on the `+z` hemisphere, already scaled by `1 / (2 * PI)`.
///
/// Uses the Hill/Heitz rational fit for `(theta / sin(theta)) / (2 * PI)` together with the
/// cancellation-free cross-product norm `||a x b|| = sin(theta)` on obtuse edges (`dot(a, b) < 0`)
/// so that strongly LTC-stretched specular edges at grazing angles remain exact without drop-outs.
///
/// Positive for a counter-clockwise edge `(a -> b)` in the tangent `xy` plane (`a.x * b.y - a.y * b.x > 0`).
fn edge_integral_f32(a: vec3<f32>, b: vec3<f32>) -> f32 {
    let d = clamp(dot(a, b), -1.0, 1.0);
    let act = abs(d);
    let num = (0.01436124 * act + 0.49788271) * act + 0.86266946;
    let denom = (act + 4.18814979) * act + 3.45068008;
    let t = num / denom;
    let cz = a.x * b.y - a.y * b.x;
    if d < 0.0 {
        let c = cross(a, b);
        let sin2 = dot(c, c);
        let inv_sin = select(0.0, inverseSqrt(sin2), sin2 > 1e-14);
        return (0.5 * inv_sin - t) * cz;
    }
    return t * cz;
}

/// Decodes an octahedral probe texel corner into tangent space with horizon clamping (`z >= 0`)
/// and safe renormalization.
fn get_clamped_tangent_corner(
    tbn: mat3x3<f32>,
    base_uv: vec2<f32>,
    offset: vec2<f32>,
    inv_probe_res: f32,
) -> vec3<f32> {
    let uv = base_uv + offset * inv_probe_res;
    let dir = uv_to_direction_rcpg(uv);
    let t = vec3<f32>(
        dot(dir, tbn[0]),
        dot(dir, tbn[1]),
        max(dot(dir, tbn[2]), 0.0),
    );
    let len2 = dot(t, t);
    return select(vec3<f32>(0.0), t * inverseSqrt(len2), len2 > 1e-12);
}

/// Sums the 12 unique directed spherical edges of a 2x2 quad of tangent-space unit corners
/// into the 4 cell integrals ordered `x=(0,0), y=(1,0), z=(0,1), w=(1,1)`.
///
/// Because `uv_to_direction_rcpg` has negative Jacobian determinant `d . (du x dv) < 0` on all
/// 8 octants, the UV loop `v00 -> v01 -> v11 -> v10 -> v00` is counter-clockwise in right-handed
/// tangent space and yields strictly positive integrals for upper-hemisphere quads.
fn integrate_quad_edges(
    v00: vec3<f32>, v10: vec3<f32>, v20: vec3<f32>,
    v01: vec3<f32>, v11: vec3<f32>, v21: vec3<f32>,
    v02: vec3<f32>, v12: vec3<f32>, v22: vec3<f32>,
) -> vec4<f32> {
    // 8 outer boundary edges (CCW around each cell)
    let e_10_00 = edge_integral_f32(v10, v00); // top of (0,0)
    let e_00_01 = edge_integral_f32(v00, v01); // left of (0,0)
    let e_20_10 = edge_integral_f32(v20, v10); // top of (1,0)
    let e_21_20 = edge_integral_f32(v21, v20); // right of (1,0)
    let e_01_02 = edge_integral_f32(v01, v02); // left of (0,1)
    let e_02_12 = edge_integral_f32(v02, v12); // bottom of (0,1)
    let e_12_22 = edge_integral_f32(v12, v22); // bottom of (1,1)
    let e_22_21 = edge_integral_f32(v22, v21); // right of (1,1)

    // 4 shared interior edges (reused with opposite sign in adjacent cells)
    let e_11_10 = edge_integral_f32(v11, v10); // right of (0,0), -left of (1,0)
    let e_01_11 = edge_integral_f32(v01, v11); // bottom of (0,0), -top of (0,1)
    let e_11_21 = edge_integral_f32(v11, v21); // bottom of (1,0), -top of (1,1)
    let e_11_12 = edge_integral_f32(v11, v12); // left of (1,1), -right of (0,1)

    let c00 = e_00_01 + e_01_11 + e_11_10 + e_10_00;
    let c10 = -e_11_10 + e_11_21 + e_21_20 + e_20_10;
    let c01 = e_01_02 + e_02_12 - e_11_12 - e_01_11;
    let c11 = e_11_12 + e_12_22 + e_22_21 - e_11_21;

    return vec4<f32>(c00, c10, c01, c11);
}

/// Analytically integrates the clamped cosine (diffuse) and GGX LTC (specular) lobes over a 2x2
/// block of octahedral probe texels starting at `base_uv`.
///
/// Shares the 9 corner evaluations and 4 interior edges across all 4 texels, and zeroes any cell
/// whose 4 corners all lie on or below the horizon (`z == 0`).
fn integrate_quad_ltc(
    tbn: mat3x3<f32>,
    ltc_transform: vec3<f32>,
    inv_probe_res: f32,
    base_uv: vec2<f32>,
) -> QuadLtcIntegrals {
    let v00 = get_clamped_tangent_corner(tbn, base_uv, vec2<f32>(0.0, 0.0), inv_probe_res);
    let v10 = get_clamped_tangent_corner(tbn, base_uv, vec2<f32>(1.0, 0.0), inv_probe_res);
    let v20 = get_clamped_tangent_corner(tbn, base_uv, vec2<f32>(2.0, 0.0), inv_probe_res);

    let v01 = get_clamped_tangent_corner(tbn, base_uv, vec2<f32>(0.0, 1.0), inv_probe_res);
    let v11 = get_clamped_tangent_corner(tbn, base_uv, vec2<f32>(1.0, 1.0), inv_probe_res);
    let v21 = get_clamped_tangent_corner(tbn, base_uv, vec2<f32>(2.0, 1.0), inv_probe_res);

    let v02 = get_clamped_tangent_corner(tbn, base_uv, vec2<f32>(0.0, 2.0), inv_probe_res);
    let v12 = get_clamped_tangent_corner(tbn, base_uv, vec2<f32>(1.0, 2.0), inv_probe_res);
    let v22 = get_clamped_tangent_corner(tbn, base_uv, vec2<f32>(2.0, 2.0), inv_probe_res);

    // Mask out any cell whose 4 corners all lie on or below the horizon (z == 0).
    // Without this mask, clamped below-horizon cells can wrap around the equator or pick up
    // positive rounding residuals.
    var mask = vec4<f32>(1.0);
    if v11.z == 0.0 {
        if v00.z == 0.0 && v10.z == 0.0 && v01.z == 0.0 {
            mask.x = 0.0;
        }
        if v10.z == 0.0 && v20.z == 0.0 && v21.z == 0.0 {
            mask.y = 0.0;
        }
        if v01.z == 0.0 && v02.z == 0.0 && v12.z == 0.0 {
            mask.z = 0.0;
        }
        if v12.z == 0.0 && v21.z == 0.0 && v22.z == 0.0 {
            mask.w = 0.0;
        }
    }

    let diff_raw = integrate_quad_edges(v00, v10, v20, v01, v11, v21, v02, v12, v22);

    let s00 = ltc_transform_dir3(ltc_transform, v00);
    let s10 = ltc_transform_dir3(ltc_transform, v10);
    let s20 = ltc_transform_dir3(ltc_transform, v20);
    let s01 = ltc_transform_dir3(ltc_transform, v01);
    let s11 = ltc_transform_dir3(ltc_transform, v11);
    let s21 = ltc_transform_dir3(ltc_transform, v21);
    let s02 = ltc_transform_dir3(ltc_transform, v02);
    let s12 = ltc_transform_dir3(ltc_transform, v12);
    let s22 = ltc_transform_dir3(ltc_transform, v22);

    let spec_raw = integrate_quad_edges(s00, s10, s20, s01, s11, s21, s02, s12, s22);

    return QuadLtcIntegrals(
        max(diff_raw * mask, vec4<f32>(0.0)),
        max(spec_raw * mask, vec4<f32>(0.0)),
    );
}
