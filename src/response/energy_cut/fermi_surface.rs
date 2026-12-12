//! Fermi-surface energy-cut integration (dipole and intrinsic).

use ndarray::prelude::*;
use num_complex::Complex;
use rayon::prelude::*;

use super::{
    ENERGY_CUT_EPS, ThermalQuadrature, tet_vol_from_pts, thermal_quadrature, triangle_area,
};
use crate::response::kernel::{
    BerryTransition, IntrinsicRow, berry_quadrature, eval_berry_complex_at_lam_buf, intrinsic_g3,
    prepare_berry_row, prepare_intrinsic_row,
};
use crate::response::quadrature::{TRI_QUAD_PTS_3, TRI_QUAD_WTS_3};
use crate::response::tracking::{build_tetrahedra_3d_diagavg, build_triangles_2d_diagavg};
use crate::response::types::{SIMPLEX_GAP_TOL, TrackedSimplex, VertexKernel};

// ── K‑quadrature line‑cut helpers ──────────────────────────────────────

/// Squared length and endpoint barycentrics of the cut segment. An edge
/// through a vertex can report that vertex twice, but a line has at most
/// two distinct endpoints on a nondegenerate triangle.
fn line_segment(xy: &[[f64; 3]; 3], energy_v: [f64; 3], energy: f64) -> (f64, [[f64; 3]; 2]) {
    let mut first = None::<([f64; 2], [f64; 3])>;
    let mut segment = (0.0, [[0.0; 3]; 2]);
    if !energy.is_finite() || energy_v.iter().any(|e| !e.is_finite()) {
        return (f64::NAN, [[f64::NAN; 3]; 2]);
    }
    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        let (ei, ej) = (energy_v[i], energy_v[j]);
        // Test the original bracket before division. Clamping a near miss
        // can create a spurious third point far from the physical segment.
        if energy < ei.min(ej) || energy > ei.max(ej) {
            continue;
        }
        let denom = ej - ei;
        if denom.abs() < ENERGY_CUT_EPS {
            continue;
        }
        let t = (energy - ei) / denom;
        if !denom.is_finite() || !t.is_finite() {
            return (f64::NAN, [[f64::NAN; 3]; 2]);
        }
        let px = xy[i][0] + t * (xy[j][0] - xy[i][0]);
        let py = xy[i][1] + t * (xy[j][1] - xy[i][1]);
        if !px.is_finite() || !py.is_finite() {
            return (f64::NAN, [[f64::NAN; 3]; 2]);
        }
        let mut lam = [0.0; 3];
        lam[i] = 1.0 - t;
        lam[j] = t;
        if let Some(([x, y], start)) = first {
            let dx = x - px;
            let dy = y - py;
            let distance2 = dx * dx + dy * dy;
            if !distance2.is_finite() {
                return (f64::NAN, [[f64::NAN; 3]; 2]);
            }
            if distance2 >= 1e-24 && segment.0 == 0.0 {
                segment = (distance2, [start, lam]);
            }
        } else {
            first = Some(([px, py], lam));
        }
    }
    segment
}

#[test]
fn line_cut_near_a_vertex_rejects_spurious_edges() {
    let coords = [[0., 0., 0.], [0.5, 0., 0.], [0., 0.5, 0.]];
    for (middle, mu) in [(1., 1. - 4e-12), (1e-11, 2e-12)] {
        let (length2, [a, b]) = line_segment(&coords, [0., middle, 10.], mu);
        // The second edge clamps to vertex 1. The true endpoints are on
        // edges 0 and 2; taking the longest pair would give 5x in case 2.
        assert_eq!(a[1], mu / middle);
        assert!((b[2] - mu / 10.).abs() < 1e-15);
        let expected = (0.5 * mu / middle).powi(2) + (mu / 20.).powi(2);
        assert!((length2 - expected).abs() < 1e-15);
    }
    // An off-edge hit previously survived deduplication against the vertex
    // itself or turned a sub-tolerance segment into a half-cell cut.
    for mu in [-1e-12, 0., 1e-24] {
        assert_eq!(line_segment(&coords, [0., 5e-12, 10.], mu).0, 0.);
    }
    let (length2, _) = line_segment(&coords, [0., 1., 2.], 1.);
    assert_eq!(length2, 0.3125); // genuine vertex and opposite edge
}

/// The affine energy gradient is constant throughout a triangle. Its
/// nonfinite sentinel matters only when the plane actually cuts the band.
fn energy_gradient_2d(coords: &[[f64; 3]; 3], energy_v: [f64; 3]) -> f64 {
    let [[x0, y0, _], [x1, y1, _], [x2, y2, _]] = *coords;
    let det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
    if !det.is_finite() {
        return f64::NAN;
    }
    if det.abs() < ENERGY_CUT_EPS {
        return 0.0;
    }
    let de1 = energy_v[1] - energy_v[0];
    let de2 = energy_v[2] - energy_v[0];
    let grad_x = (de1 * (y2 - y0) - de2 * (y1 - y0)) / det;
    let grad_y = ((x1 - x0) * de2 - (x2 - x0) * de1) / det;
    let grad_norm = grad_x.hypot(grad_y);
    if [de1, de2, grad_x, grad_y, grad_norm]
        .iter()
        .any(|x| !x.is_finite())
    {
        return f64::NAN;
    }
    grad_norm
}

/// Reuse the occupied-Berry rule for both Gauss points. Only extreme rows
/// need the full complex scratch (including the diagonal) for validation.
#[derive(Default)]
pub(super) struct DipoleRow {
    transitions: Vec<BerryTransition<3>>,
    gaps: Vec<f64>,
    kernels: Vec<Complex<f64>>,
}

impl DipoleRow {
    fn prepare(&mut self, vertices: [&VertexKernel; 3], n: usize) {
        // A cut interpolates three vertices with weights in [0, 1] up to
        // rounding. Even a difference of two such energies, and either
        // component of any kernel (including the diagonal), stay finite.
        let bounded = vertices.iter().all(|v| {
            v.band.iter().all(|e| e.abs() <= 1e300)
                && v.k_ab
                    .row(n)
                    .iter()
                    .all(|z| z.re.abs() <= 1e300 && z.im.abs() <= 1e300)
        });
        if bounded {
            self.gaps.clear();
            prepare_berry_row(vertices, n, &mut self.transitions);
        } else {
            let nsta = vertices[0].band.len();
            self.gaps.resize(nsta, 0.);
            self.kernels.resize(nsta, Complex::default());
        }
    }
}

/// Two-point Gauss-Legendre integral of $v^c_n \Omega_n$ along a cut.
pub(super) fn kquad_line_cut_dipole(
    coords: &[[f64; 3]; 3],
    energy_v: [f64; 3],
    vertices: [&VertexKernel; 3],
    vdiag_v: [f64; 3],
    energy: f64,
    eta: f64,
    n: usize,
    gradient: &mut Option<f64>,
    row: &mut DipoleRow,
) -> f64 {
    let (best_l2, [lam0, lam1]) = line_segment(coords, energy_v, energy);
    if !best_l2.is_finite() || best_l2 == 0.0 {
        return best_l2;
    }
    // Prepare both caches together, only on the first actual cut of this band.
    let grad_norm = *gradient.get_or_insert_with(|| {
        row.prepare(vertices, n);
        energy_gradient_2d(coords, energy_v)
    });
    if !grad_norm.is_finite() {
        return f64::NAN;
    }
    if grad_norm < ENERGY_CUT_EPS || best_l2 <= ENERGY_CUT_EPS * ENERGY_CUT_EPS {
        return 0.0;
    }
    let length = best_l2.sqrt();
    const SQ3: f64 = 0.5773502691896257; // 1/√3
    let points = [0.5 * (1.0 - SQ3), 0.5 * (1.0 + SQ3)]
        .map(|t| std::array::from_fn(|v| (1.0 - t) * lam0[v] + t * lam1[v]));
    let curvature = if row.gaps.is_empty() {
        berry_quadrature(&row.transitions, &points, eta)
    } else {
        let bands = vertices.map(|v| v.band.as_slice().unwrap());
        let kmats = vertices.map(|v| &v.k_ab);
        points.map(|lam| {
            let (_, berry) = eval_berry_complex_at_lam_buf(
                n,
                &bands,
                &kmats,
                &lam,
                eta,
                bands[0].len(),
                &mut row.gaps,
                &mut row.kernels,
            );
            if row.gaps.iter().any(|x| !x.is_finite())
                || row
                    .kernels
                    .iter()
                    .any(|x| !x.re.is_finite() || !x.im.is_finite())
            {
                f64::NAN
            } else {
                berry
            }
        })
    };
    let mut amp_sum = 0.0;
    for (lam, berry) in points.into_iter().zip(curvature) {
        let vc = lam[0] * vdiag_v[0] + lam[1] * vdiag_v[1] + lam[2] * vdiag_v[2];
        if !berry.is_finite() || !vc.is_finite() {
            return f64::NAN;
        }
        amp_sum += vc * berry;
    }
    // Gauss weights are 0.5 each
    let integral = 0.5 * length * amp_sum / grad_norm;
    if integral.is_finite() {
        integral
    } else {
        f64::NAN
    }
}

#[test]
fn dipole_checks_both_gauss_points_and_resets_masked_rows() {
    let xy = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let mut row = DipoleRow::default();
    let mut cut = |vertices: &[VertexKernel; 3], gradient: &mut Option<f64>, mu, velocity| {
        kquad_line_cut_dipole(
            &xy,
            vertices.each_ref().map(|v| v.band[0]),
            vertices.each_ref(),
            [velocity; 3],
            mu,
            1.,
            0,
            gradient,
            &mut row,
        )
    };
    let mut vertices = [0., 0., 1.].map(|e| {
        let mut k_ab = Array2::zeros((2, 2));
        k_ab[[0, 1]] = Complex::new(0., -1.);
        VertexKernel {
            band: array![e, e + 1.],
            k_ab,
            nonlinear: None,
        }
    });
    // A real component that overflows only at the first Gauss point must
    // poison the result, even on the diagonal. The segment is just above EPS.
    let near = 1. - 10011. * (f64::EPSILON / 2.);
    assert_eq!(cut(&vertices, &mut None, near, 1.), 1. - near);
    for m in [0, 1] {
        for v in &mut vertices {
            v.k_ab[[0, m]].re = f64::MAX;
        }
        vertices[0].k_ab[[0, m]].re *= 1. - 1. / 8192.;
        assert!(cut(&vertices, &mut None, near, 1.).is_nan());
        vertices.swap(0, 1); // Now only the second Gauss point overflows.
        assert!(cut(&vertices, &mut None, near, 1.).is_nan());
        for v in &mut vertices {
            v.k_ab[[0, m]].re = 0.;
        }
    }
    // Overflowing vertex gap: the same checked row must work on the
    // opposite edge, where this vertex has exactly zero weight.
    vertices[2].band = array![f64::MAX, -f64::MAX];
    let mut gradient = None;
    assert!(cut(&vertices, &mut gradient, f64::MAX / 2., 1.).is_nan());
    assert_eq!(cut(&vertices, &mut gradient, 0., f64::MAX / 4.), 0.25);
    vertices[2].band = array![1., 2.];
    for v in &mut vertices {
        v.k_ab[[0, 1]].im = 2.;
    }
    assert_eq!(cut(&vertices, &mut None, 0.5, 1.), -1.);
}

/// Line and surface cuts vanish outside the closed vertex energy range.
/// Keep endpoints (an entire edge may lie there) and the original node order.
fn thermal_cut<const NV: usize>(
    thermal: Option<&ThermalQuadrature>,
    mu: f64,
    energies: [f64; NV],
    mut cut: impl FnMut(f64) -> f64,
) -> f64 {
    let Some(thermal) = thermal else {
        return cut(mu);
    };
    let mut nodes = thermal.nodes.as_slice();
    let first = mu + nodes[0].0;
    let last = mu + nodes[nodes.len() - 1].0;
    // Positive beta gives sorted shifts, possibly repeated after rounding.
    // Compare the actual shifted energies, not shift vs. a rounded (E - mu).
    // Nonfinite cuts must still reach the geometry checks.
    if first.is_finite() && last.is_finite() && energies.iter().all(|x| x.is_finite()) {
        let lo = energies.into_iter().fold(f64::INFINITY, f64::min);
        let hi = energies.into_iter().fold(f64::NEG_INFINITY, f64::max);
        if last < lo || first > hi {
            return 0.0;
        }
        if first < lo {
            nodes = &nodes[nodes.partition_point(|&(shift, _)| mu + shift < lo)..];
        }
        if last > hi {
            nodes = &nodes[..nodes.partition_point(|&(shift, _)| mu + shift <= hi)];
        }
    }
    let mut sum = 0.0;
    for &(shift, weight) in nodes {
        sum += weight * cut(mu + shift);
    }
    sum
}

#[test]
fn thermal_cut_keeps_rounded_endpoints_and_propagates_overflow() {
    // A large offset rounds several distinct shifts to the same endpoint.
    // Comparing shift with lo - mu or hi - mu would drop some of them.
    let mu = (1_u64 << 53) as f64;
    let rule = thermal_quadrature(0.25).unwrap();
    let hi = mu.next_up();
    let mut visits = Vec::new();
    let got = thermal_cut(Some(&rule), mu, [hi, mu, hi], |e| {
        visits.push(e);
        e - mu + 1.
    });
    let mut expected = 0.;
    let mut active = Vec::new();
    for (shift, weight) in rule.nodes {
        let e = mu + shift;
        if (mu..=hi).contains(&e) {
            active.push(e);
            expected += weight * (e - mu + 1.);
        }
    }
    assert!(active.len() > 2 && active.len() < rule.nodes.len());
    assert_eq!(visits, active);
    assert_eq!(got.to_bits(), expected.to_bits());
    // The bracket lies between consecutive nodes.
    assert_eq!(
        thermal_cut(Some(&rule), 0., [0.; 4], |_| unreachable!()),
        0.
    );
    assert!(thermal_cut(Some(&rule), 42., [0., 1., f64::NAN], |_| f64::NAN).is_nan());
    let wide = thermal_quadrature(f64::MAX).unwrap();
    assert!(thermal_cut(Some(&wide), 0., [0.; 4], |e| e * 0.).is_nan());
}

/// K‑quadrature dipole accumulator (zero-clone, borrows simplex vertices).
pub(super) fn accumulate_triangle_dipole_kquad(
    sim: &TrackedSimplex<'_, 3>,
    eta: f64,
    mu: &Array1<f64>,
    thermal: Option<&ThermalQuadrature>,
    acc: &mut Array1<f64>,
    row: &mut DipoleRow,
) {
    let area = triangle_area(&sim.coords);
    if area < ENERGY_CUT_EPS {
        return;
    }
    let volume_scale = sim.volume / area;
    let nsta = sim.vertices[0].band.len();

    // Borrow vertex data (no clone).
    let nonlinear = sim
        .vertices
        .map(|v| v.nonlinear.as_ref().expect("nonlinear primitives required"));
    for n in 0..nsta {
        let e_v = sim.vertices.map(|v| v.band[n]);
        let vdiag_v = nonlinear.map(|v| v.vdiag[n]);
        let mut gradient = None;
        for im in 0..mu.len() {
            acc[im] += volume_scale
                * thermal_cut(thermal, mu[im], e_v, |energy| {
                    kquad_line_cut_dipole(
                        &sim.coords,
                        e_v,
                        sim.vertices,
                        vdiag_v,
                        energy,
                        eta,
                        n,
                        &mut gradient,
                        row,
                    )
                });
        }
    }
}

/// Integrate the Berry-curvature dipole using K‑quadrature energy cuts.
///
/// The per-band amplitude $A_n = v^c_n \cdot \Omega^{ab}_n$ is evaluated
/// via 2‑point Gauss‑Legendre quadrature along the $E_n=\mu$ line inside
/// each triangle.  $K^{ab}_{nm}$, $E_m$, and $v^c_n$ are barycentrically
/// interpolated at each quadrature point so the $1/\Delta^2$ structure is
/// preserved.
/// `all_pts` must have been band‑tracked via [`global_band_track`].
/// The public `Model`‑level methods handle this automatically.
pub(crate) fn integrate_dipole_energy_cut_2d(
    all_pts: &[VertexKernel],
    k_mesh: &Array1<usize>,
    mu: &Array1<f64>,
    thermal_width: f64,
    eta: f64,
) -> (Array1<f64>, usize) {
    assert!(
        mu.as_slice().unwrap().windows(2).all(|w| w[0] <= w[1]),
        "mu must be sorted ascending"
    );
    assert_eq!(
        k_mesh.len(),
        2,
        "energy-cut dipole currently supports 2D only"
    );
    let thermal = thermal_quadrature(thermal_width);
    let (nx, ny) = (k_mesh[0], k_mesh[1]);
    let inv_nx = 1.0 / nx as f64;
    let inv_ny = 1.0 / ny as f64;
    let n_mu = mu.len();
    let (acc, unsafe_count) = (0..nx * ny)
        .into_par_iter()
        .fold(
            || (Array1::<f64>::zeros(n_mu), 0usize, DipoleRow::default()),
            |(mut local_acc, mut local_us, mut row), idx| {
                let iy = idx % ny;
                let ix = idx / ny;
                let sims = build_triangles_2d_diagavg(ix, iy, nx, ny, inv_nx, inv_ny, all_pts);
                for sim in &sims {
                    if sim.diag.min_gap < SIMPLEX_GAP_TOL {
                        local_us += 1;
                    }
                    accumulate_triangle_dipole_kquad(
                        sim,
                        eta,
                        mu,
                        thermal.as_ref(),
                        &mut local_acc,
                        &mut row,
                    );
                }
                (local_acc, local_us, row)
            },
        )
        .map(|(acc, count, _)| (acc, count))
        .reduce(
            || (Array1::zeros(n_mu), 0),
            |(mut a1, u1), (a2, u2)| {
                a1 += &a2;
                (a1, u1 + u2)
            },
        );

    (acc, unsafe_count)
}

// ── Intrinsic NLH energy‑cut ────────────────────────────────────────────

/// K‑quadrature line‑cut for the intrinsic NLH kernel
/// $Q^{ab;c}_n = 2 v^c_n G^{ab}_n - \frac12(v^a_n G^{bc}_n + v^b_n G^{ac}_n)$
/// along the $E_n=\mu$ line.
fn kquad_line_cut_intrinsic(
    coords: &[[f64; 3]; 3],
    energy_v: [f64; 3],
    row: &IntrinsicRow<3>,
    vdiag_c: [f64; 3],
    vdiag_a: [f64; 3],
    vdiag_b: [f64; 3],
    energy: f64,
    n: usize,
    grad_norm: f64,
) -> f64 {
    let (best_l2, [lam0, lam1]) = line_segment(coords, energy_v, energy);
    if !best_l2.is_finite() || best_l2 == 0.0 {
        return best_l2;
    }
    if !grad_norm.is_finite() {
        return f64::NAN;
    }

    if best_l2 <= ENERGY_CUT_EPS * ENERGY_CUT_EPS {
        return 0.0;
    }
    let length = best_l2.sqrt();

    const SQ3: f64 = 0.5773502691896257;
    let t_vals = [0.5 * (1.0 - SQ3), 0.5 * (1.0 + SQ3)];

    let mut amp_sum = 0.0;
    for t in &t_vals {
        let lam = [
            (1.0 - t) * lam0[0] + t * lam1[0],
            (1.0 - t) * lam0[1] + t * lam1[1],
            (1.0 - t) * lam0[2] + t * lam1[2],
        ];
        let [g_ab, g_bc, g_ac] = intrinsic_g3(row, n, &lam);
        let va = lam[0] * vdiag_a[0] + lam[1] * vdiag_a[1] + lam[2] * vdiag_a[2];
        let vb = lam[0] * vdiag_b[0] + lam[1] * vdiag_b[1] + lam[2] * vdiag_b[2];
        let vc = lam[0] * vdiag_c[0] + lam[1] * vdiag_c[1] + lam[2] * vdiag_c[2];
        let q = 2.0 * vc * g_ab - 0.5 * (va * g_bc + vb * g_ac);
        if [g_ab, g_bc, g_ac, va, vb, vc, q]
            .iter()
            .any(|x| !x.is_finite())
        {
            return f64::NAN;
        }
        amp_sum -= q; // sign convention: direct sum returns −Q, so EC returns −∫ δ Q dk
    }
    let integral = 0.5 * length * amp_sum / grad_norm;
    if integral.is_finite() {
        integral
    } else {
        f64::NAN
    }
}

/// K‑quadrature intrinsic accumulator, reusing one packed row across cuts.
pub(super) fn accumulate_triangle_intrinsic_kquad(
    sim: &TrackedSimplex<'_, 3>,
    mu: &Array1<f64>,
    thermal: Option<&ThermalQuadrature>,
    acc: &mut Array1<f64>,
    row: &mut IntrinsicRow<3>,
) {
    let area = triangle_area(&sim.coords);
    if area < ENERGY_CUT_EPS {
        return;
    }
    let volume_scale = sim.volume / area;
    let nsta = sim.vertices[0].band.len();

    let nonlinear = sim
        .vertices
        .map(|v| v.nonlinear.as_ref().expect("nonlinear primitives required"));

    for n in 0..nsta {
        let e_v = sim.vertices.map(|v| v.band[n]);
        let vc_v = nonlinear.map(|v| v.vdiag[n]);
        let va_v = nonlinear.map(|v| v.vdiag_a[n]);
        let vb_v = nonlinear.map(|v| v.vdiag_b[n]);
        let e_min = e_v.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        let e_max = e_v.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));

        let grad_norm = energy_gradient_2d(&sim.coords, e_v);

        let mu_slice = mu.as_slice().unwrap();
        let window = thermal.map_or(0.0, |t| t.window);
        let start = mu_slice.partition_point(|&x| x < e_min - window - ENERGY_CUT_EPS);
        let end = mu_slice.partition_point(|&x| x <= e_max + window + ENERGY_CUT_EPS);
        if start >= end {
            continue;
        }
        prepare_intrinsic_row(sim.vertices, n, row);
        for im in start..end {
            acc[im] += volume_scale
                * thermal_cut(thermal, mu[im], e_v, |energy| {
                    kquad_line_cut_intrinsic(
                        &sim.coords,
                        e_v,
                        row,
                        vc_v,
                        va_v,
                        vb_v,
                        energy,
                        n,
                        grad_norm,
                    )
                });
        }
    }
}

/// 2D intrinsic NLH via K‑quadrature energy‑cut.
/// `all_pts` must have been band‑tracked via [`global_band_track`].
/// The public `Model`‑level methods handle this automatically.
pub(crate) fn integrate_intrinsic_cut_2d(
    all_pts: &[VertexKernel],
    k_mesh: &Array1<usize>,
    mu: &Array1<f64>,
    thermal_width: f64,
) -> Array1<f64> {
    assert!(
        mu.as_slice().unwrap().windows(2).all(|w| w[0] <= w[1]),
        "mu must be sorted ascending"
    );
    assert_eq!(k_mesh.len(), 2);
    let (nx, ny) = (k_mesh[0], k_mesh[1]);
    let inv_nx = 1.0 / nx as f64;
    let inv_ny = 1.0 / ny as f64;
    let thermal = thermal_quadrature(thermal_width);
    let n_mu = mu.len();
    let acc = (0..nx * ny)
        .into_par_iter()
        .fold(
            || (Array1::<f64>::zeros(n_mu), IntrinsicRow::default()),
            |(mut local_acc, mut row), idx| {
                let iy = idx % ny;
                let ix = idx / ny;
                let sims = build_triangles_2d_diagavg(ix, iy, nx, ny, inv_nx, inv_ny, all_pts);
                for sim in &sims {
                    accumulate_triangle_intrinsic_kquad(
                        sim,
                        mu,
                        thermal.as_ref(),
                        &mut local_acc,
                        &mut row,
                    );
                }
                (local_acc, row)
            },
        )
        .map(|(acc, _)| acc)
        .reduce(
            || Array1::zeros(n_mu),
            |mut a, b| {
                a += &b;
                a
            },
        );

    acc
}

// ── 3D intrinsic NLH energy‑cut ─────────────────────────────────────────

/// Gradient $\nabla E$ (3D) computed from tetrahedron vertex coordinates
/// and energies.  Returns `(gx, gy, gz, |∇E|)`.
pub(super) fn energy_gradient_3d(coords: &[[f64; 3]; 4], de: [f64; 3]) -> (f64, f64, f64, f64) {
    let [x0, y0, z0] = coords[0];
    let [[dx1, dy1, dz1], [dx2, dy2, dz2], [dx3, dy3, dz3]] =
        [coords[1], coords[2], coords[3]].map(|[x, y, z]| [x - x0, y - y0, z - z0]);
    // J = [dr1, dr2, dr3] as columns; solve J^T · grad = de
    // Cramer's rule for 3×3
    let det = dx1 * (dy2 * dz3 - dz2 * dy3) - dy1 * (dx2 * dz3 - dz2 * dx3)
        + dz1 * (dx2 * dy3 - dy2 * dx3);
    if !det.is_finite() || de.iter().any(|x| !x.is_finite()) {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    if det.abs() < ENERGY_CUT_EPS {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let (e1, e2, e3) = (de[0], de[1], de[2]);
    let gx = ((dy2 * dz3 - dz2 * dy3) * e1
        + (dz1 * dy3 - dy1 * dz3) * e2
        + (dy1 * dz2 - dz1 * dy2) * e3)
        / det;
    let gy = ((dz2 * dx3 - dx2 * dz3) * e1
        + (dx1 * dz3 - dz1 * dx3) * e2
        + (dz1 * dx2 - dx1 * dz2) * e3)
        / det;
    let gz = ((dx2 * dy3 - dy2 * dx3) * e1
        + (dy1 * dx3 - dx1 * dy3) * e2
        + (dx1 * dy2 - dy1 * dx2) * e3)
        / det;
    let norm = gx.hypot(gy).hypot(gz);
    if [gx, gy, gz, norm].iter().any(|x| !x.is_finite()) {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    (gx, gy, gz, norm)
}

/// Find the intersection polygon of the $E=\mu$ plane with a tetrahedron.
/// Returns vertices as barycentric coordinates in the original tet.
pub(super) fn tet_plane_intersection(
    energy_v: [f64; 4],
    [a, b, c, d]: [usize; 4],
    mu: f64,
) -> ([[f64; 4]; 4], usize) {
    let eps = ENERGY_CUT_EPS;
    if !mu.is_finite() || energy_v.iter().any(|e| !e.is_finite()) {
        return ([[f64::NAN; 4]; 4], 3);
    }

    if mu <= energy_v[a] + eps || mu >= energy_v[d] - eps {
        return ([[0.0f64; 4]; 4], 0);
    }

    let cut = |i: usize, j: usize| -> [f64; 4] {
        let de = energy_v[j] - energy_v[i];
        let offset = mu - energy_v[i];
        if !de.is_finite() || !offset.is_finite() {
            return [f64::NAN; 4];
        }
        let t = if de.abs() < eps { 0.5 } else { offset / de };
        if !t.is_finite() {
            return [f64::NAN; 4];
        }
        let t = t.clamp(0.0, 1.0);
        let mut l = [0.0; 4];
        l[i] = 1.0 - t;
        l[j] = t;
        l
    };

    if mu <= energy_v[b] + eps {
        // 1 below (a), 3 above → triangle
        let verts = [cut(a, b), cut(a, c), cut(a, d), [0.0; 4]];
        (verts, 3)
    } else if mu <= energy_v[c] + eps {
        // 2 below (a,b), 2 above → quadrilateral
        let verts = [cut(a, c), cut(a, d), cut(b, d), cut(b, c)];
        (verts, 4)
    } else {
        // 3 below (a,b,c), 1 above → triangle
        let verts = [cut(a, d), cut(b, d), cut(c, d), [0.0; 4]];
        (verts, 3)
    }
}

/// Area of a polygon in 3D defined by barycentric vertices.
/// Triangulates by fan from vertex 0.
fn polygon_area_3d(coords: &[[f64; 3]; 4], verts: &[[f64; 4]]) -> f64 {
    if verts.len() < 3 {
        return 0.0;
    }
    let to_xyz = |lam: &[f64; 4]| -> [f64; 3] {
        std::array::from_fn(|d| {
            lam[0] * coords[0][d]
                + lam[1] * coords[1][d]
                + lam[2] * coords[2][d]
                + lam[3] * coords[3][d]
        })
    };
    let v0 = to_xyz(&verts[0]);
    let mut area = 0.0;
    for i in 1..verts.len() - 1 {
        let v1 = to_xyz(&verts[i]);
        let v2 = to_xyz(&verts[i + 1]);
        let dx1 = v1[0] - v0[0];
        let dy1 = v1[1] - v0[1];
        let dz1 = v1[2] - v0[2];
        let dx2 = v2[0] - v0[0];
        let dy2 = v2[1] - v0[1];
        let dz2 = v2[2] - v0[2];
        let cx = dy1 * dz2 - dz1 * dy2;
        let cy = dz1 * dx2 - dx1 * dz2;
        let cz = dx1 * dy2 - dy1 * dx2;
        let norm = cx.hypot(cy).hypot(cz);
        if [cx, cy, cz, norm].iter().any(|x| !x.is_finite()) {
            return f64::NAN;
        }
        area += 0.5 * norm;
    }
    if area.is_finite() { area } else { f64::NAN }
}

/// Combine sub‑triangle barycentrics $\alpha$ with the polygon vertex
/// barycentrics to get barycentrics in the original tetrahedron.
fn combine_bary_3d(alpha: &[f64; 3], lam: &[[f64; 4]]) -> [f64; 4] {
    let mut out = [0.0; 4];
    for k in 0..3 {
        for i in 0..4 {
            out[i] += alpha[k] * lam[k][i];
        }
    }
    out
}

/// K‑quadrature surface integral for intrinsic NLH over the $E=\mu$ plane
/// intersection with one tetrahedron.
pub(super) fn kquad_surface_cut_intrinsic(
    coords: &[[f64; 3]; 4],
    energy_v: [f64; 4],
    order: [usize; 4],
    row: &IntrinsicRow<4>,
    vdiag_c: [f64; 4],
    vdiag_a: [f64; 4],
    vdiag_b: [f64; 4],
    mu: f64,
    n: usize,
    grad_norm: f64,
) -> f64 {
    let (verts, n_verts) = tet_plane_intersection(energy_v, order, mu);
    if verts.iter().flatten().any(|x| !x.is_finite()) {
        return f64::NAN;
    }
    if n_verts < 3 {
        return 0.0;
    }
    if !grad_norm.is_finite() {
        return f64::NAN;
    }

    // K‑quadrature over polygon (fan triangulation from vertex 0)
    let mut amp_sum = 0.0;
    for i in 1..n_verts - 1 {
        let sub_tri = [&verts[0], &verts[i], &verts[i + 1]];
        let sub_area = {
            let lam_ref: [[f64; 4]; 3] = [*sub_tri[0], *sub_tri[1], *sub_tri[2]];
            polygon_area_3d(coords, &lam_ref)
        };
        if !sub_area.is_finite() {
            return f64::NAN;
        }
        if sub_area < 1e-30 {
            continue;
        }
        for iq in 0..3 {
            let alpha = &TRI_QUAD_PTS_3[iq];
            let w = TRI_QUAD_WTS_3[iq];
            let lam = combine_bary_3d(alpha, &[*sub_tri[0], *sub_tri[1], *sub_tri[2]]);
            let [g_ab, g_bc, g_ac] = intrinsic_g3(row, n, &lam);
            let va = lam[0] * vdiag_a[0]
                + lam[1] * vdiag_a[1]
                + lam[2] * vdiag_a[2]
                + lam[3] * vdiag_a[3];
            let vb = lam[0] * vdiag_b[0]
                + lam[1] * vdiag_b[1]
                + lam[2] * vdiag_b[2]
                + lam[3] * vdiag_b[3];
            let vc = lam[0] * vdiag_c[0]
                + lam[1] * vdiag_c[1]
                + lam[2] * vdiag_c[2]
                + lam[3] * vdiag_c[3];
            let q = 2.0 * vc * g_ab - 0.5 * (va * g_bc + vb * g_ac);
            if [g_ab, g_bc, g_ac, va, vb, vc, q]
                .iter()
                .any(|x| !x.is_finite())
            {
                return f64::NAN;
            }
            amp_sum -= sub_area * w * q;
        }
    }

    let integral = amp_sum / grad_norm;
    if integral.is_finite() {
        integral
    } else {
        f64::NAN
    }
}

/// K‑quadrature intrinsic accumulator for tetrahedra, with one packed row.
pub(super) fn accumulate_tetrahedron_intrinsic_kquad(
    sim: &TrackedSimplex<'_, 4>,
    mu: &Array1<f64>,
    thermal: Option<&ThermalQuadrature>,
    acc: &mut Array1<f64>,
    row: &mut IntrinsicRow<4>,
) {
    let [a, b, c, d] = sim.coords;
    let volume = tet_vol_from_pts(a, b, c, d);
    if volume < ENERGY_CUT_EPS {
        return;
    }
    let volume_scale = sim.volume / volume;
    let nsta = sim.vertices[0].band.len();

    let nonlinear = sim
        .vertices
        .map(|v| v.nonlinear.as_ref().expect("nonlinear primitives required"));

    for n in 0..nsta {
        let e_v = sim.vertices.map(|v| v.band[n]);
        let vc_v = nonlinear.map(|v| v.vdiag[n]);
        let va_v = nonlinear.map(|v| v.vdiag_a[n]);
        let vb_v = nonlinear.map(|v| v.vdiag_b[n]);
        let e_min = e_v.iter().fold(f64::INFINITY, |a, &b| a.min(b));
        let e_max = e_v.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));

        // Precompute |∇E| once per band (same for all μ).
        let de = [e_v[1] - e_v[0], e_v[2] - e_v[0], e_v[3] - e_v[0]];
        let (_, _, _, grad_norm) = energy_gradient_3d(&sim.coords, de);
        if grad_norm < ENERGY_CUT_EPS {
            continue;
        }

        let mu_slice = mu.as_slice().unwrap();
        let window = thermal.map_or(0.0, |t| t.window);
        let start = mu_slice.partition_point(|&x| x < e_min - window - ENERGY_CUT_EPS);
        let end = mu_slice.partition_point(|&x| x <= e_max + window + ENERGY_CUT_EPS);
        if start >= end {
            continue;
        }
        // Every plane for this band has the same stable vertex order. Keep
        // equal energies (including signed zeros) in their original order.
        let mut order = [0, 1, 2, 3];
        if e_v.iter().all(|e| e.is_finite()) {
            order.sort_by(|&i, &j| e_v[i].partial_cmp(&e_v[j]).unwrap());
        }
        prepare_intrinsic_row(sim.vertices, n, row);
        for im in start..end {
            acc[im] += volume_scale
                * thermal_cut(thermal, mu[im], e_v, |energy| {
                    kquad_surface_cut_intrinsic(
                        &sim.coords,
                        e_v,
                        order,
                        row,
                        vc_v,
                        va_v,
                        vb_v,
                        energy,
                        n,
                        grad_norm,
                    )
                });
        }
    }
}

/// 3D intrinsic NLH via K‑quadrature surface energy‑cut.
/// `all_pts` must have been band‑tracked via [`global_band_track`].
/// The public `Model`‑level methods handle this automatically.
pub(crate) fn integrate_intrinsic_cut_3d(
    all_pts: &[VertexKernel],
    k_mesh: &Array1<usize>,
    mu: &Array1<f64>,
    thermal_width: f64,
) -> Array1<f64> {
    assert!(
        mu.as_slice().unwrap().windows(2).all(|w| w[0] <= w[1]),
        "mu must be sorted ascending"
    );
    assert_eq!(k_mesh.len(), 3);
    let (nx, ny, nz) = (k_mesh[0], k_mesh[1], k_mesh[2]);
    let inv_nx = 1.0 / nx as f64;
    let inv_ny = 1.0 / ny as f64;
    let inv_nz = 1.0 / nz as f64;
    let thermal = thermal_quadrature(thermal_width);
    let n_mu = mu.len();
    let acc = (0..nx * ny * nz)
        .into_par_iter()
        .fold(
            || (Array1::<f64>::zeros(n_mu), IntrinsicRow::default()),
            |(mut local_acc, mut row), idx| {
                let iz = idx % nz;
                let iy = (idx / nz) % ny;
                let ix = idx / (ny * nz);
                let sims = build_tetrahedra_3d_diagavg(
                    ix, iy, iz, nx, ny, nz, inv_nx, inv_ny, inv_nz, all_pts,
                );
                for sim in &sims {
                    accumulate_tetrahedron_intrinsic_kquad(
                        sim,
                        mu,
                        thermal.as_ref(),
                        &mut local_acc,
                        &mut row,
                    );
                }
                (local_acc, row)
            },
        )
        .map(|(acc, _)| acc)
        .reduce(
            || Array1::zeros(n_mu),
            |mut a, b| {
                a += &b;
                a
            },
        );

    acc
}
