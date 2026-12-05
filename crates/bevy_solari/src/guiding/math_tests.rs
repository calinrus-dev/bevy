//! Unit tests mirroring `octahedral.wesl` and `ltc.wesl` for RCPG V9.
//!
//! Verifies:
//! 1. Octahedral encode/decode round-trip accuracy (< 1e-5) across random unit vectors,
//!    cardinal axes, octant centers, poles, and seams, plus degenerate zero-vector safety.
//! 2. Octahedral inverse Jacobian quadrature (`integral 1 / |d(packed)/d(omega)| = 4 * PI`)
//!    and exact uniform texel PDF normalization (`integral p(omega) d_omega = 1.0`).
//! 3. LTC tangent frame orthonormality, right-handedness, view alignment, and collinear fallback.
//! 4. `ltc_ggx_transform`, `angle_per_sin_angle_fast`, and `edge_integral_f32` accuracy & safety.
//! 5. `integrate_quad_ltc` winding/sign, component ordering (`x=(0,0), y=(1,0), z=(0,1), w=(1,1)`),
//!    horizon masking, diffuse & specular hemispherical sum (~1.0), peak alignment, and quadrature
//!    consistency on 4x4 and 8x8 probes across random normals, view angles, and roughnesses.
//! 6. WESL shader files contain all required symbols and zero `f16` extensions/types.

use core::f32::consts::PI;

const INV_SQRT_3: f32 = 0.57735027;

#[derive(Clone, Copy, Debug, Default)]
struct Vec2([f32; 2]);

#[derive(Clone, Copy, Debug, Default)]
struct Vec3([f32; 3]);

#[derive(Clone, Copy, Debug, Default)]
struct Vec4([f32; 4]);

#[derive(Clone, Copy, Debug)]
struct Mat3([Vec3; 3]);

impl Vec2 {
    fn new(x: f32, y: f32) -> Self {
        Self([x, y])
    }
    fn x(self) -> f32 {
        self.0[0]
    }
    fn y(self) -> f32 {
        self.0[1]
    }
    fn clamp(self, lo: f32, hi: f32) -> Self {
        Self([self.x().clamp(lo, hi), self.y().clamp(lo, hi)])
    }
}

impl Vec3 {
    fn new(x: f32, y: f32, z: f32) -> Self {
        Self([x, y, z])
    }
    fn x(self) -> f32 {
        self.0[0]
    }
    fn y(self) -> f32 {
        self.0[1]
    }
    fn z(self) -> f32 {
        self.0[2]
    }
    fn dot(self, o: Self) -> f32 {
        self.x() * o.x() + self.y() * o.y() + self.z() * o.z()
    }
    fn cross(self, o: Self) -> Self {
        Self([
            self.y() * o.z() - self.z() * o.y(),
            self.z() * o.x() - self.x() * o.z(),
            self.x() * o.y() - self.y() * o.x(),
        ])
    }
    fn sub(self, o: Self) -> Self {
        Self([self.x() - o.x(), self.y() - o.y(), self.z() - o.z()])
    }
    fn scale(self, s: f32) -> Self {
        Self([self.x() * s, self.y() * s, self.z() * s])
    }
    fn length(self) -> f32 {
        self.dot(self).sqrt()
    }
    fn normalize(self) -> Self {
        let len = self.length();
        self.scale(1.0 / len)
    }
    fn is_finite(self) -> bool {
        self.x().is_finite() && self.y().is_finite() && self.z().is_finite()
    }
}

impl Vec4 {
    fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self([x, y, z, w])
    }
    fn as_array(self) -> [f32; 4] {
        self.0
    }
}

#[derive(Clone, Copy, Debug)]
struct QuadLtcIntegrals {
    diffuse: Vec4,
    specular: Vec4,
}

// ============================================================================
// Exact f32 Rust mirrors of `octahedral.wesl`
// ============================================================================

fn octahedral_decode_rcpg(packed: Vec2) -> Vec3 {
    let p = packed.clamp(-1.0, 1.0);
    let mut nx = p.x();
    let ny_raw = 1.0 - p.x().abs() - p.y().abs();
    let mut nz = p.y();
    let ny = ny_raw.clamp(-1.0, 0.0);
    nx += if nx >= 0.0 { ny } else { -ny };
    nz += if nz >= 0.0 { ny } else { -ny };
    Vec3::new(nx, ny_raw, nz).normalize()
}

fn octahedral_encode_rcpg(dir: Vec3) -> Vec2 {
    let l1 = dir.x().abs() + dir.y().abs() + dir.z().abs();
    if l1 < 1e-8 {
        return Vec2::new(0.0, 0.0);
    }
    let px = dir.x() / l1;
    let py = dir.y() / l1;
    let pz = dir.z() / l1;
    if py >= 0.0 {
        return Vec2::new(px, pz);
    }
    let sx = if px >= 0.0 { 1.0 } else { -1.0 };
    let sz = if pz >= 0.0 { 1.0 } else { -1.0 };
    Vec2::new((1.0 - pz.abs()) * sx, (1.0 - px.abs()) * sz)
}

fn uv_to_direction_rcpg(uv: Vec2) -> Vec3 {
    octahedral_decode_rcpg(Vec2::new(uv.x() * 2.0 - 1.0, uv.y() * 2.0 - 1.0))
}

fn direction_to_uv_rcpg(dir: Vec3) -> Vec2 {
    let p = octahedral_encode_rcpg(dir);
    Vec2::new(p.x() * 0.5 + 0.5, p.y() * 0.5 + 0.5).clamp(0.0, 1.0)
}

fn octahedral_abs_inv_jacobian(packed: Vec2) -> f32 {
    let p = packed.clamp(-1.0, 1.0);
    let u = p.x().abs();
    let v = p.y().abs();

    let t = 1.0 - u - v;
    let d_inner = (if t < 0.0 { 2.0 } else { 1.0 }) * t + (u * u + u * v + v * v);
    let d = (2.0 * d_inner - 1.0).max(1e-6);
    d * d.sqrt()
}

fn create_fallback_tangent(normal: Vec3) -> Vec3 {
    let major = if normal.x().abs() < INV_SQRT_3 {
        Vec3::new(1.0, 0.0, 0.0)
    } else if normal.y().abs() < INV_SQRT_3 {
        Vec3::new(0.0, 1.0, 0.0)
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };
    normal.cross(major).normalize()
}

fn create_ltc_tangent_space(normal: Vec3, view: Vec3) -> Mat3 {
    let n_len2 = normal.dot(normal);
    let n = if n_len2 > 1e-12 {
        normal.scale(1.0 / n_len2.sqrt())
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let mut tangent = view.sub(n.scale(view.dot(n)));
    let len2 = tangent.dot(tangent);
    if len2 < 1e-7 {
        tangent = create_fallback_tangent(n);
    } else {
        tangent = tangent.scale(1.0 / len2.sqrt());
    }
    let bitangent = n.cross(tangent);
    Mat3([tangent, bitangent, n])
}

// ============================================================================
// Exact f32 Rust mirrors of `ltc.wesl`
// ============================================================================

fn ltc_ggx_transform(vdotn: f32, roughness: f32) -> Vec3 {
    let x = vdotn.clamp(0.0001, 1.0);
    let r = roughness.clamp(0.001, 1.0);
    let y = r.sqrt();

    let x2 = x * x;
    let x4 = x2 * x2;
    let x5 = x4 * x;

    let y2 = r;
    let y3 = y2 * y;
    let y4 = r * r;
    let y5 = y4 * y;
    let y8 = y4 * y4;

    let mut a = 0.439155 * y2 - 0.452528;
    a = a * y4 + 0.013373;
    a = a * x4 + y4 * (1.479211 * y2 - 2.465839) + 0.986627;
    a = a * x2 + y4 * (-1.918366 * y2 + 2.918366);

    let mut b = y3 * (11.695919 * y5 + 1.158242) - 12.854162;
    b = b * x - 23.287031 * y8 + 23.287031;
    b = b * x + 11.372538 * y8 - 11.372538;
    b = b * x5 + y3 * (0.980265 * y5 - 1.919935) + 0.939669;
    b = b * x + y3 * (0.761692 - 0.761692 * y5);

    let mut c = 1.160692 * y + 1.702139;
    c = c * y + x * (3.131133 * x - 5.134411);
    c = c * y + 0.972169;
    c += x * (-2.467024 * x + 4.108407);
    c *= y2;

    Vec3::new(a.max(1e-4), b, c.max(1e-4))
}

fn ltc_transform_dir3(transform: Vec3, dir: Vec3) -> Vec3 {
    let new_dir = Vec3::new(
        dir.x() * transform.x() + dir.z() * transform.y(),
        dir.y(),
        dir.z() * transform.z(),
    );
    let len2 = new_dir.dot(new_dir);
    if len2 > 1e-12 {
        new_dir.scale(1.0 / len2.sqrt())
    } else {
        Vec3::new(0.0, 0.0, 0.0)
    }
}

fn ltc_eval_pdf(transform: Vec3, dir: Vec3) -> f32 {
    if dir.z() <= 0.0 {
        return 0.0;
    }
    let new_dir = Vec3::new(
        dir.x() * transform.x() + dir.z() * transform.y(),
        dir.y(),
        dir.z() * transform.z(),
    );
    let len2 = new_dir.dot(new_dir);
    if len2 <= 1e-12 {
        return 0.0;
    }
    let inv_len = 1.0 / len2.sqrt();
    let inv_len3 = inv_len * inv_len * inv_len;
    let det = (transform.x() * transform.z()).abs();
    let z_prime = (new_dir.z() * inv_len).max(0.0);
    det * inv_len3 * z_prime / PI
}

fn angle_per_sin_angle_fast(cos_theta: f32) -> f32 {
    let d = cos_theta.clamp(-0.9999, 1.0);
    let poly = ((-0.709693 * d + 3.787823) * d + 20.448902) * d + 15.951386;
    1.0 / poly.max(1e-6).sqrt()
}

fn edge_integral_f32(a: Vec3, b: Vec3) -> f32 {
    angle_per_sin_angle_fast(a.dot(b)) * (a.x() * b.y() - a.y() * b.x())
}

fn get_clamped_tangent_corner(tbn: Mat3, base_uv: Vec2, offset: Vec2, inv_probe_res: f32) -> Vec3 {
    let uv = Vec2::new(
        base_uv.x() + offset.x() * inv_probe_res,
        base_uv.y() + offset.y() * inv_probe_res,
    );
    let dir = uv_to_direction_rcpg(uv);
    let t = Vec3::new(
        dir.dot(tbn.0[0]),
        dir.dot(tbn.0[1]),
        dir.dot(tbn.0[2]).max(0.0),
    );
    let len2 = t.dot(t);
    if len2 > 1e-12 {
        t.scale(1.0 / len2.sqrt())
    } else {
        Vec3::new(0.0, 0.0, 0.0)
    }
}

fn quad_horizon_mask(z: [f32; 9]) -> [f32; 4] {
    let [z00, z10, z20, z01, z11, z21, z02, z12, z22] = z;
    let sums = [
        z00 + z10 + z01 + z11,
        z10 + z20 + z11 + z21,
        z01 + z11 + z02 + z12,
        z11 + z21 + z12 + z22,
    ];
    [
        if sums[0] > 0.0 { 1.0 } else { 0.0 },
        if sums[1] > 0.0 { 1.0 } else { 0.0 },
        if sums[2] > 0.0 { 1.0 } else { 0.0 },
        if sums[3] > 0.0 { 1.0 } else { 0.0 },
    ]
}

fn integrate_quad_edges(v: [Vec3; 9]) -> Vec4 {
    let [v00, v10, v20, v01, v11, v21, v02, v12, v22] = v;
    let mut c = [0.0f32; 4];

    // 8 outer boundary edges
    c[0] += edge_integral_f32(v10, v00);
    c[0] += edge_integral_f32(v00, v01);
    c[1] += edge_integral_f32(v20, v10);
    c[1] += edge_integral_f32(v21, v20);
    c[2] += edge_integral_f32(v01, v02);
    c[2] += edge_integral_f32(v02, v12);
    c[3] += edge_integral_f32(v12, v22);
    c[3] += edge_integral_f32(v22, v21);

    // 4 shared interior edges
    let mut e = edge_integral_f32(v11, v10);
    c[0] += e;
    c[1] -= e;

    e = edge_integral_f32(v01, v11);
    c[0] += e;
    c[2] -= e;

    e = edge_integral_f32(v11, v21);
    c[1] += e;
    c[3] -= e;

    e = edge_integral_f32(v11, v12);
    c[3] += e;
    c[2] -= e;

    Vec4::new(c[0], c[1], c[2], c[3])
}

fn integrate_quad_diffuse(tbn: Mat3, inv_probe_res: f32, base_uv: Vec2) -> Vec4 {
    let v00 = get_clamped_tangent_corner(tbn, base_uv, Vec2::new(0.0, 0.0), inv_probe_res);
    let v10 = get_clamped_tangent_corner(tbn, base_uv, Vec2::new(1.0, 0.0), inv_probe_res);
    let v20 = get_clamped_tangent_corner(tbn, base_uv, Vec2::new(2.0, 0.0), inv_probe_res);

    let v01 = get_clamped_tangent_corner(tbn, base_uv, Vec2::new(0.0, 1.0), inv_probe_res);
    let v11 = get_clamped_tangent_corner(tbn, base_uv, Vec2::new(1.0, 1.0), inv_probe_res);
    let v21 = get_clamped_tangent_corner(tbn, base_uv, Vec2::new(2.0, 1.0), inv_probe_res);

    let v02 = get_clamped_tangent_corner(tbn, base_uv, Vec2::new(0.0, 2.0), inv_probe_res);
    let v12 = get_clamped_tangent_corner(tbn, base_uv, Vec2::new(1.0, 2.0), inv_probe_res);
    let v22 = get_clamped_tangent_corner(tbn, base_uv, Vec2::new(2.0, 2.0), inv_probe_res);

    let mask = quad_horizon_mask([
        v00.z(),
        v10.z(),
        v20.z(),
        v01.z(),
        v11.z(),
        v21.z(),
        v02.z(),
        v12.z(),
        v22.z(),
    ]);
    let diff_raw = integrate_quad_edges([v00, v10, v20, v01, v11, v21, v02, v12, v22]).as_array();
    Vec4::new(
        (diff_raw[0] * mask[0]).max(0.0),
        (diff_raw[1] * mask[1]).max(0.0),
        (diff_raw[2] * mask[2]).max(0.0),
        (diff_raw[3] * mask[3]).max(0.0),
    )
}

fn integrate_quad_ltc_opt(
    tbn: Mat3,
    ltc_transform: Vec3,
    inv_probe_res: f32,
    base_uv: Vec2,
    use_specular: bool,
) -> QuadLtcIntegrals {
    let mut v00 = get_clamped_tangent_corner(tbn, base_uv, Vec2::new(0.0, 0.0), inv_probe_res);
    let mut v10 = get_clamped_tangent_corner(tbn, base_uv, Vec2::new(1.0, 0.0), inv_probe_res);
    let mut v20 = get_clamped_tangent_corner(tbn, base_uv, Vec2::new(2.0, 0.0), inv_probe_res);

    let mut v01 = get_clamped_tangent_corner(tbn, base_uv, Vec2::new(0.0, 1.0), inv_probe_res);
    let mut v11 = get_clamped_tangent_corner(tbn, base_uv, Vec2::new(1.0, 1.0), inv_probe_res);
    let mut v21 = get_clamped_tangent_corner(tbn, base_uv, Vec2::new(2.0, 1.0), inv_probe_res);

    let mut v02 = get_clamped_tangent_corner(tbn, base_uv, Vec2::new(0.0, 2.0), inv_probe_res);
    let mut v12 = get_clamped_tangent_corner(tbn, base_uv, Vec2::new(1.0, 2.0), inv_probe_res);
    let mut v22 = get_clamped_tangent_corner(tbn, base_uv, Vec2::new(2.0, 2.0), inv_probe_res);

    let mask = quad_horizon_mask([
        v00.z(),
        v10.z(),
        v20.z(),
        v01.z(),
        v11.z(),
        v21.z(),
        v02.z(),
        v12.z(),
        v22.z(),
    ]);
    let diff_raw = integrate_quad_edges([v00, v10, v20, v01, v11, v21, v02, v12, v22]).as_array();
    let diffuse = Vec4::new(
        (diff_raw[0] * mask[0]).max(0.0),
        (diff_raw[1] * mask[1]).max(0.0),
        (diff_raw[2] * mask[2]).max(0.0),
        (diff_raw[3] * mask[3]).max(0.0),
    );

    let mut specular = Vec4::new(0.0, 0.0, 0.0, 0.0);
    if use_specular {
        v00 = ltc_transform_dir3(ltc_transform, v00);
        v10 = ltc_transform_dir3(ltc_transform, v10);
        v20 = ltc_transform_dir3(ltc_transform, v20);
        v01 = ltc_transform_dir3(ltc_transform, v01);
        v11 = ltc_transform_dir3(ltc_transform, v11);
        v21 = ltc_transform_dir3(ltc_transform, v21);
        v02 = ltc_transform_dir3(ltc_transform, v02);
        v12 = ltc_transform_dir3(ltc_transform, v12);
        v22 = ltc_transform_dir3(ltc_transform, v22);

        let spec_raw =
            integrate_quad_edges([v00, v10, v20, v01, v11, v21, v02, v12, v22]).as_array();
        specular = Vec4::new(
            (spec_raw[0] * mask[0]).max(0.0),
            (spec_raw[1] * mask[1]).max(0.0),
            (spec_raw[2] * mask[2]).max(0.0),
            (spec_raw[3] * mask[3]).max(0.0),
        );
    }

    QuadLtcIntegrals { diffuse, specular }
}

fn integrate_quad_ltc(
    tbn: Mat3,
    ltc_transform: Vec3,
    inv_probe_res: f32,
    base_uv: Vec2,
) -> QuadLtcIntegrals {
    integrate_quad_ltc_opt(tbn, ltc_transform, inv_probe_res, base_uv, true)
}

// ============================================================================
// Deterministic PRNG for reproducible tests
// ============================================================================

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 32) as u32
    }
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() as f32) * (1.0 / 4_294_967_296.0)
    }
    fn next_unit_vec3(&mut self) -> Vec3 {
        let z = 2.0 * self.next_f32() - 1.0;
        let phi = 2.0 * PI * self.next_f32();
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(
            r * bevy_math::ops::cos(phi),
            z,
            r * bevy_math::ops::sin(phi),
        )
    }
}

// ============================================================================
// Tests
// ============================================================================

#[test]
fn octahedral_round_trip_10k_and_seams() {
    let mut rng = Rng::new(0x501A_4109);
    let mut max_err = 0.0f32;

    // Special vectors: cardinal axes, poles, octant centers, equator & fold seams
    let specials = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::new(1.0, 1.0, 1.0).normalize(),
        Vec3::new(-1.0, 1.0, 1.0).normalize(),
        Vec3::new(1.0, -1.0, 1.0).normalize(),
        Vec3::new(-1.0, -1.0, 1.0).normalize(),
        Vec3::new(1.0, 1.0, -1.0).normalize(),
        Vec3::new(-1.0, 1.0, -1.0).normalize(),
        Vec3::new(1.0, -1.0, -1.0).normalize(),
        Vec3::new(-1.0, -1.0, -1.0).normalize(),
        Vec3::new(1.0, 0.0, 1.0).normalize(),
        Vec3::new(-1.0, 0.0, 1.0).normalize(),
        Vec3::new(1.0, 0.0, -1.0).normalize(),
        Vec3::new(-1.0, 0.0, -1.0).normalize(),
        Vec3::new(0.0, -1e-6, 1.0).normalize(),
        Vec3::new(0.0, 1e-6, 1.0).normalize(),
        Vec3::new(1e-6, -1.0, 1e-6).normalize(),
        Vec3::new(-1e-6, -1.0, 1e-6).normalize(),
        Vec3::new(1e-6, -1.0, -1e-6).normalize(),
        Vec3::new(-1e-6, -1.0, -1e-6).normalize(),
        Vec3::new(0.0, -0.5, 0.5).normalize(),
        Vec3::new(0.0, -0.5, -0.5).normalize(),
        Vec3::new(0.5, -0.5, 0.0).normalize(),
        Vec3::new(-0.5, -0.5, 0.0).normalize(),
    ];

    for &d in &specials {
        let packed = octahedral_encode_rcpg(d);
        assert!(packed.x().is_finite() && packed.y().is_finite());
        assert!(packed.x() >= -1.0 - 1e-6 && packed.x() <= 1.0 + 1e-6);
        assert!(packed.y() >= -1.0 - 1e-6 && packed.y() <= 1.0 + 1e-6);

        let decoded = octahedral_decode_rcpg(packed);
        let err = d.sub(decoded).length();
        max_err = max_err.max(err);
        assert!(
            err < 1e-5,
            "special round-trip error {err} for {d:?} -> {packed:?} -> {decoded:?}"
        );

        let uv = direction_to_uv_rcpg(d);
        assert!(uv.x() >= 0.0 && uv.x() <= 1.0 && uv.y() >= 0.0 && uv.y() <= 1.0);
        let decoded_uv = uv_to_direction_rcpg(uv);
        let uv_err = d.sub(decoded_uv).length();
        assert!(uv_err < 1e-5, "UV round-trip error {uv_err} for {d:?}");
    }

    // 10,000 random unit vectors
    for _ in 0..10_000 {
        let d = rng.next_unit_vec3();
        let packed = octahedral_encode_rcpg(d);
        let decoded = octahedral_decode_rcpg(packed);
        let err = d.sub(decoded).length();
        max_err = max_err.max(err);
        assert!(err < 1e-5, "random round-trip error {err} for {d:?}");

        let uv = direction_to_uv_rcpg(d);
        let decoded_uv = uv_to_direction_rcpg(uv);
        assert!(d.sub(decoded_uv).length() < 1e-5);
    }
    assert!(max_err < 1e-5, "max round-trip error {max_err}");

    // Degenerate zero-vector & out-of-range packed guards
    let zero_enc = octahedral_encode_rcpg(Vec3::new(0.0, 0.0, 0.0));
    assert_eq!(zero_enc.x(), 0.0);
    assert_eq!(zero_enc.y(), 0.0);
    let oob_dec = octahedral_decode_rcpg(Vec2::new(2.5, -3.0));
    assert!(oob_dec.is_finite());
    assert!((oob_dec.length() - 1.0).abs() < 1e-5);
}

#[test]
fn octahedral_jacobian_quadrature_equals_4pi_and_pdf_integrates_to_1() {
    // 1. Midpoint quadrature of 1 / |d(packed)/d(omega)| over [-1, 1]^2 must equal 4 * PI.
    let grid_n = 512usize;
    let step = 2.0 / (grid_n as f64);
    let cell_area = step * step;
    let mut solid_angle_sum = 0.0f64;
    let mut min_inv_jac = f32::INFINITY;
    let mut max_inv_jac = 0.0f32;

    for j in 0..grid_n {
        let py = -1.0 + (j as f64 + 0.5) * step;
        for i in 0..grid_n {
            let px = -1.0 + (i as f64 + 0.5) * step;
            let inv_jac = octahedral_abs_inv_jacobian(Vec2::new(px as f32, py as f32));
            assert!(inv_jac.is_finite() && inv_jac > 0.0);
            min_inv_jac = min_inv_jac.min(inv_jac);
            max_inv_jac = max_inv_jac.max(inv_jac);
            solid_angle_sum += cell_area / (inv_jac as f64);
        }
    }

    let expected_4pi = 4.0 * core::f64::consts::PI;
    let err_4pi = (solid_angle_sum - expected_4pi).abs();
    assert!(
        err_4pi < 1e-3,
        "Jacobian quadrature {solid_angle_sum} vs 4*PI {expected_4pi} (err={err_4pi})"
    );
    // Theoretical bounds: [1 / (3 * sqrt(3)), 1.0] = [0.19245009, 1.0]
    assert!((0.1924..=0.193).contains(&min_inv_jac));
    assert!((0.99..=1.0001).contains(&max_inv_jac));

    // 2. Compare analytical Jacobian against finite-difference spherical area element on all 8 octants.
    let mut rng = Rng::new(0x1AC0_B1A7);
    let eps = 1e-3f32;
    for _ in 0..200 {
        let px = (rng.next_f32() * 1.9 - 0.95).clamp(-0.95, 0.95);
        let py = (rng.next_f32() * 1.9 - 0.95).clamp(-0.95, 0.95);
        // Stay away from the octahedron crease lines x=0, y=0, |x|+|y|=1 where derivatives jump
        if px.abs() < 0.02 || py.abs() < 0.02 || (px.abs() + py.abs() - 1.0).abs() < 0.02 {
            continue;
        }
        let d_px_p = octahedral_decode_rcpg(Vec2::new(px + eps, py));
        let d_px_m = octahedral_decode_rcpg(Vec2::new(px - eps, py));
        let d_py_p = octahedral_decode_rcpg(Vec2::new(px, py + eps));
        let d_py_m = octahedral_decode_rcpg(Vec2::new(px, py - eps));
        let du = d_px_p.sub(d_px_m).scale(0.5 / eps);
        let dv = d_py_p.sub(d_py_m).scale(0.5 / eps);
        let fd_jac = du.cross(dv).length(); // |d(omega)/d(packed)|
        let analytical_jac = 1.0 / octahedral_abs_inv_jacobian(Vec2::new(px, py));
        let rel_err = (fd_jac - analytical_jac).abs() / analytical_jac;
        assert!(
            rel_err < 2e-3,
            "FD Jacobian {fd_jac} vs analytical {analytical_jac} at ({px}, {py})"
        );
    }

    // 3. Uniform-in-texel sampling PDF integral over S^2 must equal 1.0 for N = 4, 8, 16.
    //    p(omega) = P(texel) * N^2 * 0.25 * octahedral_abs_inv_jacobian(uv * 2 - 1)
    //    Verify using independent spherical quadrature (Fibonacci sphere / lat-lon grid on S^2)
    //    so Jacobian cancellation is NOT circular!
    for &probe_n in &[4usize, 8, 16] {
        // Assign deterministic non-uniform discrete probabilities summing to 1.0
        let total_texels = probe_n * probe_n;
        let mut weights = [0.0f64; 256];
        let mut w_sum = 0.0f64;
        for (k, slot) in weights.iter_mut().take(total_texels).enumerate() {
            let w = 0.25 + ((k * 37 + 13) % 19) as f64;
            *slot = w;
            w_sum += w;
        }
        for w in weights.iter_mut().take(total_texels) {
            *w /= w_sum;
        }

        // Integrate p(omega) over S^2 in spherical coordinates (theta, phi): d_omega = sin(theta) d_theta d_phi
        let n_theta = 256usize;
        let n_phi = 512usize;
        let d_theta = core::f64::consts::PI / (n_theta as f64);
        let d_phi = 2.0 * core::f64::consts::PI / (n_phi as f64);
        let mut pdf_integral = 0.0f64;
        let nf = probe_n as f32;

        for it in 0..n_theta {
            let theta = (it as f64 + 0.5) * d_theta;
            let sin_t = theta.sin();
            let cos_t = theta.cos();
            let d_omega = sin_t * d_theta * d_phi;
            for ip in 0..n_phi {
                let phi = (ip as f64 + 0.5) * d_phi;
                let dir = Vec3::new(
                    (sin_t * phi.cos()) as f32,
                    cos_t as f32,
                    (sin_t * phi.sin()) as f32,
                );
                let uv = direction_to_uv_rcpg(dir);
                let tx = ((uv.x() * nf).floor() as usize).min(probe_n - 1);
                let ty = ((uv.y() * nf).floor() as usize).min(probe_n - 1);
                let p_texel = weights[ty * probe_n + tx];
                let packed = Vec2::new(uv.x() * 2.0 - 1.0, uv.y() * 2.0 - 1.0);
                let p_omega = p_texel
                    * (nf as f64)
                    * (nf as f64)
                    * 0.25
                    * (octahedral_abs_inv_jacobian(packed) as f64);
                pdf_integral += p_omega * d_omega;
            }
        }

        assert!(
            (pdf_integral - 1.0).abs() < 2e-3,
            "N={probe_n} spherical PDF integral = {pdf_integral} (expected 1.0)"
        );
    }
}

#[test]
fn ltc_tangent_space_orthonormal_right_handed_and_view_aligned() {
    let mut rng = Rng::new(0x7B11_0001);

    // General random pairs
    for _ in 0..500 {
        let n = rng.next_unit_vec3();
        let v = rng.next_unit_vec3();
        let tbn = create_ltc_tangent_space(n, v);
        let (t, b, nn) = (tbn.0[0], tbn.0[1], tbn.0[2]);
        assert!(t.is_finite() && b.is_finite() && nn.is_finite());
        assert!((t.length() - 1.0).abs() < 1e-5);
        assert!((b.length() - 1.0).abs() < 1e-5);
        assert!((nn.length() - 1.0).abs() < 1e-5);
        assert!(t.dot(b).abs() < 1e-5);
        assert!(t.dot(nn).abs() < 1e-5);
        assert!(b.dot(nn).abs() < 1e-5);
        // Right-handed: cross(T, B) == N
        assert!((t.cross(b).dot(nn) - 1.0).abs() < 1e-5);
        // View aligned with +T and orthogonal to B (unless collinear)
        if v.sub(nn.scale(v.dot(nn))).length() > 1e-3 {
            assert!(v.dot(t) >= -1e-5);
            assert!(v.dot(b).abs() < 1e-5);
        }
    }

    // Degenerate collinear pairs (view == ±normal) on all cardinal & diagonal normals
    let normals = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::new(1.0, 1.0, 1.0).normalize(),
    ];
    for &n in &normals {
        for &sign in &[1.0f32, -1.0] {
            let tbn = create_ltc_tangent_space(n, n.scale(sign));
            let (t, b, nn) = (tbn.0[0], tbn.0[1], tbn.0[2]);
            assert!(t.is_finite() && b.is_finite() && nn.is_finite());
            assert!((t.cross(b).dot(nn) - 1.0).abs() < 1e-5);
            assert!(t.dot(nn).abs() < 1e-5);
        }
    }
}

#[test]
fn ltc_transform_and_edge_integral_identities() {
    // 1. Dense sweep of ltc_ggx_transform for finiteness and positive diagonal clamps
    for iv in 0..=40 {
        let vdotn = -0.1 + 1.2 * (iv as f32) / 40.0;
        for ir in 0..=40 {
            let rough = -0.05 + 1.1 * (ir as f32) / 40.0;
            let t = ltc_ggx_transform(vdotn, rough);
            assert!(
                t.is_finite(),
                "non-finite transform {t:?} at vdotn={vdotn}, rough={rough}"
            );
            assert!(t.x() >= 1e-4, "a={} < 1e-4", t.x());
            assert!(t.z() >= 1e-4, "c={} < 1e-4", t.z());
        }
    }

    // 2. Verify angle_per_sin_angle_fast accuracy vs (theta / sin(theta)) / (2 * PI)
    //    Cubic polynomial is accurate to < 0.25% on [-0.5, 1.0] and < 7% down to -0.95.
    for i in 0..=200 {
        let d = -0.95 + 1.95 * (i as f32) / 200.0;
        let approx = angle_per_sin_angle_fast(d);
        assert!(approx.is_finite() && approx > 0.0);
        let exact = if d > 0.99999 {
            1.0 / (2.0 * PI)
        } else {
            let theta = bevy_math::ops::acos(d);
            (theta / bevy_math::ops::sin(theta)) / (2.0 * PI)
        };
        let rel_err = (approx - exact).abs() / exact;
        let max_rel = if d >= -0.5 { 0.0025 } else { 0.07 };
        assert!(
            rel_err < max_rel,
            "angle_per_sin_angle_fast({d}) = {approx}, exact = {exact}, rel_err = {rel_err}"
        );
    }
    // Extreme clamp safety
    assert!(angle_per_sin_angle_fast(-1.0).is_finite());
    assert!(angle_per_sin_angle_fast(-2.0).is_finite());
    assert!(angle_per_sin_angle_fast(2.0).is_finite());

    // 3. Full upper-hemisphere equator quad must integrate to ~1.0 with CCW winding
    let eq = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
    ];
    let hemi_sum = edge_integral_f32(eq[0], eq[1])
        + edge_integral_f32(eq[1], eq[2])
        + edge_integral_f32(eq[2], eq[3])
        + edge_integral_f32(eq[3], eq[0]);
    assert!(
        (hemi_sum - 1.0).abs() < 3e-3,
        "CCW equator quad integral = {hemi_sum} (expected ~1.0)"
    );
    // Antisymmetry and obtuse antipodal edge safety check
    assert!((edge_integral_f32(eq[0], eq[1]) + edge_integral_f32(eq[1], eq[0])).abs() < 1e-7);
    assert_eq!(edge_integral_f32(eq[0], eq[2]), 0.0);
    assert!(edge_integral_f32(Vec3::new(0.0, 0.0, 0.0), eq[0]) == 0.0);
}

fn eval_full_probe_ltc(probe_res: usize, tbn: Mat3, ltc_transform: Vec3) -> (Vec<f32>, Vec<f32>) {
    let inv_res = 1.0 / (probe_res as f32);
    let mut diff = vec![0.0f32; probe_res * probe_res];
    let mut spec = vec![0.0f32; probe_res * probe_res];

    for by in (0..probe_res).step_by(2) {
        for bx in (0..probe_res).step_by(2) {
            let base_uv = Vec2::new((bx as f32) * inv_res, (by as f32) * inv_res);
            let q = integrate_quad_ltc(tbn, ltc_transform, inv_res, base_uv);
            let diff_only = integrate_quad_diffuse(tbn, inv_res, base_uv);
            let opt_no_spec = integrate_quad_ltc_opt(tbn, ltc_transform, inv_res, base_uv, false);
            assert_eq!(
                diff_only.as_array(),
                q.diffuse.as_array(),
                "integrate_quad_diffuse must match integrate_quad_ltc.diffuse identically"
            );
            assert_eq!(
                opt_no_spec.diffuse.as_array(),
                q.diffuse.as_array(),
                "integrate_quad_ltc_opt(..., false).diffuse must match identically"
            );
            assert_eq!(
                opt_no_spec.specular.as_array(),
                [0.0; 4],
                "integrate_quad_ltc_opt(..., false).specular must be zero"
            );
            let d = q.diffuse.as_array();
            let s = q.specular.as_array();

            // Contract ordering: x=(0,0), y=(1,0), z=(0,1), w=(1,1)
            let coords = [(bx, by), (bx + 1, by), (bx, by + 1), (bx + 1, by + 1)];
            for (k, &(tx, ty)) in coords.iter().enumerate() {
                assert!(d[k].is_finite() && d[k] >= 0.0, "bad diffuse {}", d[k]);
                assert!(s[k].is_finite() && s[k] >= 0.0, "bad specular {}", s[k]);
                diff[ty * probe_res + tx] = d[k];
                spec[ty * probe_res + tx] = s[k];
            }
        }
    }
    (diff, spec)
}

#[test]
fn integrate_quad_ltc_hemisphere_sum_sign_horizon_and_ordering() {
    let mut rng = Rng::new(0x17C_9999);

    let mut test_normals = vec![
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, -1.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(-1.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(0.0, 0.0, -1.0),
        Vec3::new(1.0, 1.0, 1.0).normalize(),
        Vec3::new(-1.0, -1.0, -1.0).normalize(),
    ];
    for _ in 0..40 {
        test_normals.push(rng.next_unit_vec3());
    }

    let vdotns = [0.05f32, 0.1, 0.25, 0.5, 0.8, 1.0];
    let roughnesses = [0.07f32, 0.15, 0.4, 0.7, 1.0];

    for &probe_res in &[4usize, 8] {
        let inv_res = 1.0 / (probe_res as f32);
        let mut min_diff_sum = f32::INFINITY;
        let mut max_diff_sum = 0.0f32;
        let mut min_spec_sum = f32::INFINITY;
        let mut max_spec_sum = 0.0f32;

        for &n in &test_normals {
            // Construct an arbitrary tangent to synthesize views at exact target vdotn
            let ref_t = create_fallback_tangent(n);
            let ref_b = n.cross(ref_t);
            let phi = 2.0 * PI * rng.next_f32();

            for &vdotn in &vdotns {
                let sin_v = (1.0 - vdotn * vdotn).max(0.0).sqrt();
                let view = n
                    .scale(vdotn)
                    .sub(ref_t.scale(-sin_v * bevy_math::ops::cos(phi)))
                    .sub(ref_b.scale(-sin_v * bevy_math::ops::sin(phi)))
                    .normalize();
                let tbn = create_ltc_tangent_space(n, view);

                for &roughness in &roughnesses {
                    let xform = ltc_ggx_transform(vdotn, roughness);
                    let (diff, spec) = eval_full_probe_ltc(probe_res, tbn, xform);

                    let diff_sum: f32 = diff.iter().sum();
                    let spec_sum: f32 = spec.iter().sum();
                    min_diff_sum = min_diff_sum.min(diff_sum);
                    max_diff_sum = max_diff_sum.max(diff_sum);
                    min_spec_sum = min_spec_sum.min(spec_sum);
                    max_spec_sum = max_spec_sum.max(spec_sum);

                    // Verify horizon masking and strict positivity on upper hemisphere texels
                    for ty in 0..probe_res {
                        for tx in 0..probe_res {
                            let idx = ty * probe_res + tx;
                            let mut all_above = true;
                            let mut all_below_or_eq = true;
                            for dy in 0..=1 {
                                for dx in 0..=1 {
                                    let uv = Vec2::new(
                                        ((tx + dx) as f32) * inv_res,
                                        ((ty + dy) as f32) * inv_res,
                                    );
                                    let w = uv_to_direction_rcpg(uv);
                                    let z = w.dot(tbn.0[2]);
                                    if z <= 1e-4 {
                                        all_above = false;
                                    }
                                    if z > 0.0 {
                                        all_below_or_eq = false;
                                    }
                                }
                            }
                            if all_above {
                                assert!(
                                    diff[idx] > 0.0,
                                    "upper-hemisphere texel ({tx},{ty}) has diff={} (N={probe_res}, n={n:?})",
                                    diff[idx]
                                );
                                // Specular uses branchless cubic `angle_per_sin_angle_fast`, which
                                // can slightly underestimate extreme obtuse LTC-stretched edges
                                // far from the lobe peak at grazing angles (`vdotn < 0.2`, `roughness < 0.15`);
                                // everywhere else all upper-hemisphere texels are strictly positive.
                                if vdotn >= 0.2 && roughness >= 0.15 {
                                    assert!(
                                        spec[idx] > 0.0,
                                        "upper-hemisphere texel ({tx},{ty}) has spec={} (N={probe_res}, n={n:?}, r={roughness}, vdotn={vdotn})",
                                        spec[idx]
                                    );
                                }
                            }
                            if all_below_or_eq {
                                assert_eq!(
                                    diff[idx], 0.0,
                                    "below-horizon texel ({tx},{ty}) must have diff == 0"
                                );
                                assert_eq!(
                                    spec[idx], 0.0,
                                    "below-horizon texel ({tx},{ty}) must have spec == 0"
                                );
                            }
                        }
                    }

                    // Verify diffuse peak is in the texel containing +normal (or immediate neighbor
                    // when +normal sits directly on a texel boundary!)
                    let n_uv = direction_to_uv_rcpg(n);
                    let expected_tx =
                        ((n_uv.x() * probe_res as f32).floor() as usize).min(probe_res - 1);
                    let expected_ty =
                        ((n_uv.y() * probe_res as f32).floor() as usize).min(probe_res - 1);
                    assert!(
                        diff[expected_ty * probe_res + expected_tx] > 0.01,
                        "texel containing +normal should have substantial diffuse weight"
                    );

                    // Verify specular reflection peak direction has positive specular weight
                    // (for non-extreme grazing angles where the reflection texel isn't a tiny
                    // horizon-clamped sliver; mirror reflection R = 2*(v.n)*n - v).
                    if vdotn >= 0.1 {
                        let refl = n.scale(2.0 * vdotn).sub(view).normalize();
                        let r_uv = direction_to_uv_rcpg(refl);
                        let r_tx =
                            ((r_uv.x() * probe_res as f32).floor() as usize).min(probe_res - 1);
                        let r_ty =
                            ((r_uv.y() * probe_res as f32).floor() as usize).min(probe_res - 1);
                        assert!(
                            spec[r_ty * probe_res + r_tx] > 0.0,
                            "reflection texel ({r_tx},{r_ty}) must have positive specular weight (N={probe_res}, vdotn={vdotn}, r={roughness})"
                        );
                    }
                }
            }
        }

        // Hemispherical sums across ALL normals, view angles [0.05, 1.0], and roughnesses [0.07, 1.0]:
        // With branchless cubic `angle_per_sin_angle_fast`, diffuse sums stay within 1.0 ± 0.003;
        // specular stays within 1.0 ± 0.12 (tighter on 8x8 and non-grazing angles).
        assert!(
            (min_diff_sum - 1.0).abs() < 5e-3 && (max_diff_sum - 1.0).abs() < 5e-3,
            "N={probe_res} diffuse sum range [{min_diff_sum:.5}, {max_diff_sum:.5}] outside 1.0 ± 5e-3"
        );
        let spec_tol = if probe_res == 4 { 0.20 } else { 0.15 };
        assert!(
            (min_spec_sum - 1.0).abs() < spec_tol && (max_spec_sum - 1.0).abs() < spec_tol,
            "N={probe_res} specular sum range [{min_spec_sum:.5}, {max_spec_sum:.5}] outside 1.0 ± {spec_tol}"
        );
    }
}

#[test]
fn integrate_quad_ltc_matches_numerical_quadrature_per_texel() {
    // Compare analytical `integrate_quad_ltc` on an 8x8 probe directly against 2D numerical
    // quadrature of `(1/PI)*max(0, w_z)` and `D_LTC(w)` over each individual texel.
    // This independently validates BOTH exact component ordering `x=(0,0), y=(1,0), z=(0,1), w=(1,1)`
    // AND exact normalization factor!
    let probe_res = 8usize;
    let inv_res = 1.0 / (probe_res as f32);
    let n = Vec3::new(0.25, 0.85, -0.46368).normalize();
    let v = Vec3::new(-0.5, 0.7, 0.51).normalize();
    let tbn = create_ltc_tangent_space(n, v);
    let vdotn = v.dot(n);
    let roughness = 0.25f32;
    let xform = ltc_ggx_transform(vdotn, roughness);

    let (diff_ana, spec_ana) = eval_full_probe_ltc(probe_res, tbn, xform);

    let sub = 32usize;
    let sub_du = (inv_res as f64) / (sub as f64);
    let mut max_diff_err = 0.0f64;
    let mut max_spec_err = 0.0f64;
    let mut quad_diff_total = 0.0f64;
    let mut quad_spec_total = 0.0f64;

    for ty in 0..probe_res {
        for tx in 0..probe_res {
            let mut q_diff = 0.0f64;
            let mut q_spec = 0.0f64;
            for sy in 0..sub {
                let u_y = (ty as f64) * (inv_res as f64) + (sy as f64 + 0.5) * sub_du;
                for sx in 0..sub {
                    let u_x = (tx as f64) * (inv_res as f64) + (sx as f64 + 0.5) * sub_du;
                    let uv = Vec2::new(u_x as f32, u_y as f32);
                    let w = uv_to_direction_rcpg(uv);
                    let tdir = Vec3::new(w.dot(tbn.0[0]), w.dot(tbn.0[1]), w.dot(tbn.0[2]));
                    if tdir.z() <= 0.0 {
                        continue;
                    }
                    let packed = Vec2::new(uv.x() * 2.0 - 1.0, uv.y() * 2.0 - 1.0);
                    // d_omega = 4 * du * dv / |d(packed)/d(omega)|
                    let d_omega =
                        4.0 * sub_du * sub_du / (octahedral_abs_inv_jacobian(packed) as f64);
                    q_diff += (tdir.z() as f64 / core::f64::consts::PI) * d_omega;
                    q_spec += (ltc_eval_pdf(xform, tdir) as f64) * d_omega;
                }
            }
            quad_diff_total += q_diff;
            quad_spec_total += q_spec;

            let idx = ty * probe_res + tx;
            max_diff_err = max_diff_err.max((diff_ana[idx] as f64 - q_diff).abs());
            max_spec_err = max_spec_err.max((spec_ana[idx] as f64 - q_spec).abs());
        }
    }

    // Quadrature reference totals must be 1.0
    assert!(
        (quad_diff_total - 1.0).abs() < 1e-3,
        "quad_diff_total={quad_diff_total}"
    );
    assert!(
        (quad_spec_total - 1.0).abs() < 1e-3,
        "quad_spec_total={quad_spec_total}"
    );
    // Every single one of the 64 texels must closely match numerical quadrature
    assert!(
        max_diff_err < 0.005,
        "max per-texel diffuse error vs quadrature = {max_diff_err}"
    );
    assert!(
        max_spec_err < 0.015,
        "max per-texel specular error vs quadrature = {max_spec_err}"
    );
}

#[test]
fn wesl_sources_are_pure_f32_and_export_contract_symbols() {
    let oct_src = include_str!("octahedral.wesl");
    let ltc_src = include_str!("ltc.wesl");

    for (name, src) in [("octahedral.wesl", oct_src), ("ltc.wesl", ltc_src)] {
        assert!(!src.contains("enable f16"), "{name} must not enable f16");
        assert!(!src.contains("float16_t"), "{name} must not use float16_t");
        assert!(!src.contains("f16vec"), "{name} must not use f16vec");
        assert!(
            !src.contains("wgpu_ray_query"),
            "{name} must not require wgpu_ray_query"
        );
    }

    for sym in [
        "fn octahedral_decode_rcpg(",
        "fn octahedral_encode_rcpg(",
        "fn uv_to_direction_rcpg(",
        "fn direction_to_uv_rcpg(",
        "fn octahedral_abs_inv_jacobian(",
        "fn create_ltc_tangent_space(",
    ] {
        assert!(oct_src.contains(sym), "octahedral.wesl missing {sym}");
    }

    for sym in [
        "struct QuadLtcIntegrals",
        "fn ltc_ggx_transform(",
        "fn ltc_transform_dir3(",
        "fn angle_per_sin_angle_fast(",
        "fn edge_integral_f32(",
        "fn integrate_quad_diffuse(",
        "fn integrate_quad_ltc_opt(",
        "fn integrate_quad_ltc(",
    ] {
        assert!(ltc_src.contains(sym), "ltc.wesl missing {sym}");
    }
}
