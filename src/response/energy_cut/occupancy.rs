//! Occupancy-cut (AHC) integration and thermal convolution.

use ndarray::prelude::*;
use rayon::prelude::*;

use super::{ENERGY_CUT_EPS, FERMI_X_CUT, FERMI_X_STEPS, fermi_window_x, tet_vol_from_pts};
use crate::response::kernel::{BerryTransition, berry_quadrature, prepare_berry_row, vertex_berry};
use crate::response::quadrature::{TET_QUAD_PTS_4, TET_QUAD_WTS_4, TRI_QUAD_PTS_3, TRI_QUAD_WTS_3};
use crate::response::tracking::{build_tetrahedra_3d_diagavg, build_triangles_2d_diagavg};
use crate::response::types::VertexKernel;

// ── Fermi‑window energy‑cut (AHC) ───────────────────────────────────────

/// Map barycentric coordinates in the original triangle to physical coords.
fn bary_to_phys_2d(coords: &[[f64; 3]; 3], lam: &[f64; 3]) -> [f64; 2] {
    [
        lam[0] * coords[0][0] + lam[1] * coords[1][0] + lam[2] * coords[2][0],
        lam[0] * coords[0][1] + lam[1] * coords[1][1] + lam[2] * coords[2][1],
    ]
}

/// Area of a sub‑triangle defined by 3 barycentric points.
fn sub_tri_area_2d(coords: &[[f64; 3]; 3], tri: &[[f64; 3]; 3]) -> f64 {
    let p0 = bary_to_phys_2d(coords, &tri[0]);
    let p1 = bary_to_phys_2d(coords, &tri[1]);
    let p2 = bary_to_phys_2d(coords, &tri[2]);
    0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])).abs()
}

/// Clip the original triangle by $E_n(k)\le\mu$ for a partially occupied
/// triangle. Return one triangle, a pair covering a quadrilateral, or two
/// alternative pairs to average when neither diagonal is preferred.
///
/// The caller guarantees `min(E) + eps < mu < max(E) - eps`, so the empty and
/// fully occupied cases are handled before this function is called.
fn clip_triangle_partial(
    energy_v: [f64; 3],
    [a, b, c]: [usize; 3],
    mu: f64,
) -> ([[[f64; 3]; 3]; 4], usize) {
    let eps = ENERGY_CUT_EPS;
    let mut out = [[[0.0; 3]; 3]; 4];

    // Barycentric unit vector at original vertex i
    let unit = |i: usize| -> [f64; 3] {
        let mut l = [0.0; 3];
        l[i] = 1.0;
        l
    };

    // Barycentrics of the intersection on edge i→j at energy μ
    let cut = |i: usize, j: usize| -> [f64; 3] {
        let de = energy_v[j] - energy_v[i];
        let t = if de.abs() < eps {
            0.5
        } else {
            ((mu - energy_v[i]) / de).clamp(0.0, 1.0)
        };
        let mut l = [0.0; 3];
        l[i] = 1.0 - t;
        l[j] = t;
        l
    };

    if mu <= energy_v[b] + eps {
        // 1 vertex below (a) → sub‑triangle {a, cut(a,b), cut(a,c)}
        out[0] = [unit(a), cut(a, b), cut(a, c)];
        (out, 1)
    } else {
        let ac = cut(a, c);
        let bc = cut(b, c);
        out[0] = [unit(a), unit(b), ac];
        out[1] = [unit(b), ac, bc];
        // Swapping the low vertices flips the quadrilateral's diagonal.
        // For a tie, average both splits so eigensolver roundoff cannot
        // change the quadrature of a nonconstant Berry kernel.
        if energy_v[b] - energy_v[a] <= eps {
            out[2] = [unit(b), unit(a), bc];
            out[3] = [unit(a), bc, ac];
            (out, 4)
        } else {
            (out, 2)
        }
    }
}

/// Combine sub‑triangle barycentrics $\alpha$ with vertex barycentrics
/// $\lambda_i$ to get the overall barycentrics in the original triangle:
/// $\lambda = \sum_i \alpha_i \lambda_i$.
fn combine_bary(alpha: &[f64; 3], lam0: &[f64; 3], lam1: &[f64; 3], lam2: &[f64; 3]) -> [f64; 3] {
    [
        alpha[0] * lam0[0] + alpha[1] * lam1[0] + alpha[2] * lam2[0],
        alpha[0] * lam0[1] + alpha[1] * lam1[1] + alpha[2] * lam2[1],
        alpha[0] * lam0[2] + alpha[1] * lam1[2] + alpha[2] * lam2[2],
    ]
}

/// K-quadrature on a clipped polygon for a partially occupied triangle.
///
/// The caller only invokes this when `mu` lies strictly between the band's
/// triangle vertices, so there is no empty/full fast path here and the
/// triangle area does not enter the partial result.
fn triangle_partial_hybrid(
    coords: &[[f64; 3]; 3],
    e_v: [f64; 3],
    order: [usize; 3],
    row: &[BerryTransition<3>],
    mu: f64,
    eta: f64,
) -> f64 {
    let (sub_tris, n_sub_tris) = clip_triangle_partial(e_v, order, mu);
    let split_weight = if n_sub_tris == 4 { 0.5 } else { 1.0 };
    let mut total = 0.0;
    for sub_tri in &sub_tris[..n_sub_tris] {
        let sub_area = sub_tri_area_2d(coords, sub_tri);
        if sub_area < 1e-30 {
            continue;
        }
        let lambda =
            TRI_QUAD_PTS_3.map(|alpha| combine_bary(&alpha, &sub_tri[0], &sub_tri[1], &sub_tri[2]));
        let berry = berry_quadrature(row, &lambda, eta);
        for (value, weight) in berry.into_iter().zip(TRI_QUAD_WTS_3) {
            total += split_weight * sub_area * weight * value;
        }
    }
    total
}

#[test]
fn nearly_tied_low_vertices_average_the_two_quadrilateral_splits() {
    let coords = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]];
    let mut k = Array2::zeros((2, 2));
    k[[0, 1]] = num_complex::Complex::new(0., -0.5);
    let integral = |shift: f64| {
        // Unequal gaps make the two quadratures distinguishable even
        // when the two occupied energies coincide.
        let vertices = [[-1. + shift, 0.], [-1., 2.], [1., 3.]].map(|band| VertexKernel {
            band: Array1::from_vec(band.to_vec()),
            k_ab: k.clone(),
            nonlinear: None,
        });
        let mut row = Vec::new();
        prepare_berry_row(vertices.each_ref(), 0, &mut row);
        let energies = vertices.each_ref().map(|v| v.band[0]);
        let mut order = [0, 1, 2];
        order.sort_by(|&i, &j| energies[i].partial_cmp(&energies[j]).unwrap());
        triangle_partial_hybrid(&coords, energies, order, &row, 0., 0.1)
    };
    let left = integral(-2. * ENERGY_CUT_EPS);
    let right = integral(2. * ENERGY_CUT_EPS);
    assert!((left - right).abs() > 1e-6);
    for shift in [-f64::EPSILON, 0., f64::EPSILON] {
        assert!((integral(shift) - 0.5 * (left + right)).abs() < 1e-11);
    }
}

#[test]
fn flat_band_at_repeated_mu_uses_full_vertex_average() {
    let mut k_ab = Array2::zeros((2, 2));
    k_ab[[0, 1]] = num_complex::Complex::new(0., -0.5);
    let pts = [VertexKernel {
        band: array![0., 1.],
        k_ab,
        nonlinear: None,
    }];
    let mu = array![-2. * ENERGY_CUT_EPS, 0., 0., 0.5];
    for result in [
        integrate_fermi_cut_2d(&pts, &array![1, 1], &mu, 0., 0.),
        integrate_fermi_cut_3d(&pts, &array![1, 1, 1], &mu, 0., 0.),
    ] {
        assert_eq!(result[0], 0.0);
        for &value in result.iter().skip(1) {
            assert!((value - 1.).abs() < 1e-14);
        }
    }
}

/// T=0 occupancy‑cut with hybrid vertex‑Ω / K‑quadrature.
fn integrate_fermi_cut_2d_t0(
    all_pts: &[VertexKernel],
    k_mesh: &Array1<usize>,
    mu: &Array1<f64>,
    eta: f64,
) -> Array1<f64> {
    #[cfg(test)]
    let _zero_t_guard = crate::response::config::profile::zero_t();
    let (nx, ny) = (k_mesh[0], k_mesh[1]);
    let inv_nx = 1.0 / nx as f64;
    let inv_ny = 1.0 / ny as f64;
    let n_mu = mu.len();
    let mu_slice = mu.as_slice().unwrap();

    let result = (0..nx * ny)
        .into_par_iter()
        .fold(
            || (Array1::<f64>::zeros(n_mu), Vec::new()),
            |(mut local_acc, mut row), idx| {
                let iy = idx % ny;
                let ix = idx / ny;
                let sims = build_triangles_2d_diagavg(ix, iy, nx, ny, inv_nx, inv_ny, all_pts);
                for sim in &sims {
                    let area = super::triangle_area(&sim.coords);
                    if area < ENERGY_CUT_EPS {
                        continue;
                    }
                    let volume_scale = sim.volume / area;
                    let nsta = sim.vertices[0].band.len();

                    for n in 0..nsta {
                        let e_v = sim.vertices.map(|v| v.band[n]);
                        let e_min = e_v.iter().fold(f64::INFINITY, |a, &b| a.min(b));
                        let e_max = e_v.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));

                        // Sorted-μ sweep: empty / partial / full.
                        let i_partial = mu_slice.partition_point(|&x| x <= e_min + ENERGY_CUT_EPS);
                        let i_full = mu_slice.partition_point(|&x| x < e_max - ENERGY_CUT_EPS);

                        if i_partial < i_full {
                            let mut order = [0, 1, 2];
                            order.sort_by(|&i, &j| e_v[i].partial_cmp(&e_v[j]).unwrap());
                            prepare_berry_row(sim.vertices, n, &mut row);
                            for im in i_partial..i_full {
                                local_acc[im] += volume_scale
                                    * triangle_partial_hybrid(
                                        &sim.coords,
                                        e_v,
                                        order,
                                        &row,
                                        mu[im],
                                        eta,
                                    );
                            }
                        }

                        // Full region μ[i_full..]: range add.
                        if i_full < n_mu {
                            let [a, b, c] = sim.vertices.map(|v| vertex_berry(v, n, eta));
                            let add = volume_scale * (area * (a + b + c) / 3.0);
                            for value in &mut local_acc.as_slice_mut().unwrap()[i_full..] {
                                *value += add;
                            }
                        }
                    }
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

    result
}

/// 2D Fermi‑window integration via per‑μ triangle occupancy cut.
///
/// At zero thermal width the occupation is a step function; the integral is
/// computed exactly within each triangle (no energy binning). At finite width
/// the zero-width result is thermally convolved:
///
/// ```math
/// \sigma_T(\mu) = \int_{-\infty}^\infty w(x)\,\sigma_0(\mu + x/\beta)\,dx,
/// \qquad w(x)=\frac{e^x}{(1+e^x)^2}
/// ```
///
/// Returns $\sigma(\mu_i)$ for each $\mu$ in `mu` (fractional BZ volume;
/// divide by $\det(L)$ for Cartesian).
/// `all_pts` must have been band‑tracked via [`global_band_track`].
/// The public `Model`‑level methods handle this automatically.
pub(crate) fn integrate_fermi_cut_2d(
    all_pts: &[VertexKernel],
    k_mesh: &Array1<usize>,
    mu: &Array1<f64>,
    thermal_width: f64,
    eta: f64,
) -> Array1<f64> {
    assert!(
        mu.as_slice().unwrap().windows(2).all(|w| w[0] <= w[1]),
        "mu must be sorted ascending"
    );
    assert_eq!(k_mesh.len(), 2);

    occupancy_cuts(mu, thermal_width, |points| {
        integrate_fermi_cut_2d_t0(all_pts, k_mesh, points, eta)
    })
}

/// Diagnostic counters for hybrid energy‑cut.
#[derive(Default, Clone)]
#[cfg(test)]
pub(crate) struct FermiCutCounts {
    pub empty: usize,
    pub full: usize,
    pub partial: usize,
}

#[cfg(debug_assertions)]
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(debug_assertions)]
static CNT_EMPTY: AtomicUsize = AtomicUsize::new(0);
#[cfg(debug_assertions)]
static CNT_FULL: AtomicUsize = AtomicUsize::new(0);
#[cfg(debug_assertions)]
static CNT_PARTIAL: AtomicUsize = AtomicUsize::new(0);

/// Read and reset the internal hybrid energy‑cut counters (debug builds only).
/// In release builds returns all zeros.
#[cfg(test)]
pub(crate) fn read_reset_fermi_cut_counts() -> FermiCutCounts {
    #[cfg(debug_assertions)]
    {
        FermiCutCounts {
            empty: CNT_EMPTY.swap(0, Ordering::Relaxed),
            full: CNT_FULL.swap(0, Ordering::Relaxed),
            partial: CNT_PARTIAL.swap(0, Ordering::Relaxed),
        }
    }
    #[cfg(not(debug_assertions))]
    {
        FermiCutCounts::default()
    }
}

// ── 3D tetrahedron occupancy cut ─────────────────────────────────────────

/// Map 4 barycentrics to physical 3D coords.
fn bary_to_phys_3d(coords: &[[f64; 3]; 4], lam: &[f64; 4]) -> [f64; 3] {
    std::array::from_fn(|d| {
        lam[0] * coords[0][d]
            + lam[1] * coords[1][d]
            + lam[2] * coords[2][d]
            + lam[3] * coords[3][d]
    })
}

/// Volume of a sub‑tet defined by 4 barycentric vertices.
fn sub_tet_vol_3d(coords: &[[f64; 3]; 4], sub_lam: &[[f64; 4]; 4]) -> f64 {
    tet_vol_from_pts(
        bary_to_phys_3d(coords, &sub_lam[0]),
        bary_to_phys_3d(coords, &sub_lam[1]),
        bary_to_phys_3d(coords, &sub_lam[2]),
        bary_to_phys_3d(coords, &sub_lam[3]),
    )
}

/// Combine sub‑tet barycentrics $\alpha$ (4‑vector) with vertex
/// barycentrics $\lambda_i$ to get barycentrics in the original tet.
fn combine_bary_4(alpha: &[f64; 4], lam: &[[f64; 4]; 4]) -> [f64; 4] {
    let mut out = [0.0; 4];
    for k in 0..4 {
        for i in 0..4 {
            out[i] += alpha[k] * lam[k][i];
        }
    }
    out
}

/// K‑quadrature over a single sub‑tetrahedron defined by barycentric vertices.
fn sub_tet_k_quad(
    sub_lam: &[[f64; 4]; 4],
    row: &[BerryTransition<4>],
    eta: f64,
    coords: &[[f64; 3]; 4],
) -> f64 {
    let sub_vol = sub_tet_vol_3d(coords, sub_lam);
    if sub_vol < 1e-30 {
        return 0.0;
    }
    let mut lambda = [[0.0; 4]; 4];
    for q in 0..4 {
        lambda[q] = combine_bary_4(&TET_QUAD_PTS_4[q], sub_lam);
    }
    let berry = berry_quadrature(row, &lambda, eta);
    let mut total = 0.0;
    for (value, weight) in berry.into_iter().zip(TET_QUAD_WTS_4) {
        total += sub_vol * weight * value;
    }
    total
}

/// Only the partially occupied interval reaches this function. The sorted
/// indices, vertex average and transition row are shared across all its cuts.
fn tetrahedron_partial_hybrid(
    coords: &[[f64; 3]; 4],
    e_v: [f64; 4],
    [a, b, c, d]: [usize; 4],
    full_val: f64,
    row: &[BerryTransition<4>],
    mu: f64,
    eta: f64,
) -> f64 {
    let eps = ENERGY_CUT_EPS;
    let quad = |sub| sub_tet_k_quad(&sub, row, eta, coords);

    let unit = |i: usize| -> [f64; 4] {
        let mut l = [0.0; 4];
        l[i] = 1.0;
        l
    };

    let cut_bary = |i: usize, j: usize| -> [f64; 4] {
        let de = e_v[j] - e_v[i];
        let t = if de.abs() < eps {
            0.5
        } else {
            ((mu - e_v[i]) / de).clamp(0.0, 1.0)
        };
        let mut l = [0.0; 4];
        l[i] = 1.0 - t;
        l[j] = t;
        l
    };

    if mu <= e_v[b] + eps {
        // 1 below (a) → sub‑tet {a, cut(a,b), cut(a,c), cut(a,d)}
        quad([unit(a), cut_bary(a, b), cut_bary(a, c), cut_bary(a, d)])
    } else if mu <= e_v[c] + eps {
        // Average the two diagonals of the cut prism. Either triangulation
        // is valid, but using only one makes quadrature depend on how nearly
        // equal vertex energies are ordered (including k / -k partners).
        let split = |c, d| {
            let ac = cut_bary(a, c);
            let bd = cut_bary(b, d);
            quad([unit(a), unit(b), ac, bd])
                + quad([unit(a), ac, cut_bary(a, d), bd])
                + quad([unit(b), cut_bary(b, c), bd, ac])
        };
        0.5 * (split(c, d) + split(d, c))
    } else {
        // 3 below (a,b,c) → full − sub‑tet(d, cut(a,d), cut(b,d), cut(c,d))
        full_val - quad([unit(d), cut_bary(a, d), cut_bary(b, d), cut_bary(c, d)])
    }
}

#[test]
fn cut_prism_averages_both_diagonals_in_vertex_order() {
    let coords = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let energy = [1., -3., 5., -1.];
    let mut k_ab = Array2::zeros((2, 2));
    k_ab[[0, 1]] = num_complex::Complex::new(0., -0.5);
    let vertices = std::array::from_fn(|i| VertexKernel {
        band: array![energy[i], energy[i] + [6., 0.5, 1., 4.][i]],
        k_ab: k_ab.clone(),
        nonlinear: None,
    });
    let mut row = Vec::new();
    prepare_berry_row(vertices.each_ref(), 0, &mut row);
    // Edge intersections at mu = 0 in the original (c, a, d, b) order.
    let a = [0., 1., 0., 0.];
    let b = [0., 0., 0., 1.];
    let ac = [0.75, 0.25, 0., 0.];
    let ad = [0., 0.625, 0.375, 0.];
    let bc = [0.5, 0., 0., 0.5];
    let bd = [0., 0., 1. / 6., 1. - 1. / 6.];
    let q = |sub| sub_tet_k_quad(&sub, &row, 0.125, &coords);
    let first = q([a, b, ac, bd]) + q([a, ac, ad, bd]) + q([b, bc, bd, ac]);
    let second = q([a, b, ad, bc]) + q([a, ad, ac, bc]) + q([b, bd, bc, ad]);
    assert!((first - second).abs() > 1e-4);
    let got = occupancy_cuts(&array![0., 0.], 0., |points| {
        assert_eq!(points.len(), 1);
        points.mapv(|mu| {
            tetrahedron_partial_hybrid(&coords, energy, [1, 3, 0, 2], 0., &row, mu, 0.125)
        })
    });
    assert_eq!(got, Array1::from_elem(2, 0.5 * (first + second)));
}

/// T=0 3D hybrid occupancy‑cut integration.
fn integrate_fermi_cut_3d_t0(
    all_pts: &[VertexKernel],
    k_mesh: &Array1<usize>,
    mu: &Array1<f64>,
    eta: f64,
) -> Array1<f64> {
    #[cfg(test)]
    let _zero_t_guard = crate::response::config::profile::zero_t();
    let (nx, ny, nz) = (k_mesh[0], k_mesh[1], k_mesh[2]);
    let inv_nx = 1.0 / nx as f64;
    let inv_ny = 1.0 / ny as f64;
    let inv_nz = 1.0 / nz as f64;
    let n_mu = mu.len();
    let mu_slice = mu.as_slice().unwrap();

    let result = (0..nx * ny * nz)
        .into_par_iter()
        .fold(
            || (Array1::<f64>::zeros(n_mu), Vec::new()),
            |(mut local_acc, mut row), idx| {
                let iz = idx % nz;
                let iy = (idx / nz) % ny;
                let ix = idx / (ny * nz);
                let sims = build_tetrahedra_3d_diagavg(
                    ix, iy, iz, nx, ny, nz, inv_nx, inv_ny, inv_nz, all_pts,
                );
                for sim in &sims {
                    let [p0, p1, p2, p3] = sim.coords;
                    let vol = tet_vol_from_pts(p0, p1, p2, p3);
                    if vol < ENERGY_CUT_EPS {
                        continue;
                    }
                    let volume_scale = sim.volume / vol;
                    let nsta = sim.vertices[0].band.len();

                    for n in 0..nsta {
                        let e_v = sim.vertices.map(|v| v.band[n]);
                        let e_min = e_v.iter().fold(f64::INFINITY, |a, &b| a.min(b));
                        let e_max = e_v.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));

                        // Sorted-μ sweep: binary search for break points.
                        let i_partial = mu_slice.partition_point(|&x| x <= e_min + ENERGY_CUT_EPS);
                        let i_full = mu_slice.partition_point(|&x| x < e_max - ENERGY_CUT_EPS);

                        #[cfg(debug_assertions)]
                        {
                            CNT_EMPTY.fetch_add(i_partial, Ordering::Relaxed);
                            CNT_FULL.fetch_add(n_mu.saturating_sub(i_full), Ordering::Relaxed);
                            CNT_PARTIAL
                                .fetch_add(i_full.saturating_sub(i_partial), Ordering::Relaxed);
                        }

                        if i_partial == n_mu && i_full == n_mu {
                            continue;
                        }
                        // Three occupied vertices also need the full integral, for the complement.
                        let [a, b, c, d] = sim.vertices.map(|v| vertex_berry(v, n, eta));
                        let full_val = vol * (a + b + c + d) / 4.0;
                        if i_partial < i_full {
                            let mut order = [0, 1, 2, 3];
                            order.sort_by(|&i, &j| e_v[i].partial_cmp(&e_v[j]).unwrap());
                            prepare_berry_row(sim.vertices, n, &mut row);
                            for im in i_partial..i_full {
                                local_acc[im] += volume_scale
                                    * tetrahedron_partial_hybrid(
                                        &sim.coords,
                                        e_v,
                                        order,
                                        full_val,
                                        &row,
                                        mu[im],
                                        eta,
                                    );
                            }
                        }

                        if i_full < n_mu {
                            let add = volume_scale * full_val;
                            for value in &mut local_acc.as_slice_mut().unwrap()[i_full..] {
                                *value += add;
                            }
                        }
                    }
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

    result
}

/// 3D Fermi‑window integration via per‑μ tetrahedron occupancy cut.
///
/// Same algorithm as [`integrate_fermi_cut_2d`] but for tetrahedra.
/// At zero thermal width each tetrahedron's linearly-interpolated $E(k)$ and
/// $\Omega(k)$ are integrated exactly over the occupied sub-region; finite
/// width uses thermal convolution of the zero-width result.
/// `all_pts` must have been band‑tracked via [`global_band_track`].
/// The public `Model`‑level methods handle this automatically.
pub(crate) fn integrate_fermi_cut_3d(
    all_pts: &[VertexKernel],
    k_mesh: &Array1<usize>,
    mu: &Array1<f64>,
    thermal_width: f64,
    eta: f64,
) -> Array1<f64> {
    assert!(
        mu.as_slice().unwrap().windows(2).all(|w| w[0] <= w[1]),
        "mu must be sorted ascending"
    );
    assert_eq!(k_mesh.len(), 3);

    occupancy_cuts(mu, thermal_width, |points| {
        integrate_fermi_cut_3d_t0(all_pts, k_mesh, points, eta)
    })
}

/// Share only bit-identical cuts, including repeated mu and shifts below
/// one ulp. Restore the sorted columns before applying any thermal weights.
fn occupancy_cuts(
    mu: &Array1<f64>,
    thermal_width: f64,
    integrate: impl FnOnce(&Array1<f64>) -> Array1<f64>,
) -> Array1<f64> {
    let evaluate = |points: &Array1<f64>| {
        let sorted = points.as_slice().unwrap();
        if !sorted.windows(2).any(|w| w[0].to_bits() == w[1].to_bits()) {
            return integrate(points);
        }
        let mut distinct = sorted.to_vec();
        distinct.dedup_by_key(|x| x.to_bits());
        let distinct = Array1::from_vec(distinct);
        let values = integrate(&distinct);
        let mut expanded = distinct.into_raw_vec_and_offset().0;
        expanded.clear();
        for (group, value) in sorted
            .chunk_by(|a, b| a.to_bits() == b.to_bits())
            .zip(values)
        {
            expanded.extend(std::iter::repeat_n(value, group.len()));
        }
        Array1::from_vec(expanded)
    };
    if thermal_width == 0.0 {
        evaluate(mu)
    } else {
        thermal_convolution(mu, thermal_width, evaluate)
    }
}

// Evaluate only the chemical potentials used by the thermal quadrature. The
// work is bounded by mu.len() * FERMI_X_STEPS, independently of 1/T or the
// distance between requested chemical potentials. Sorting preserves the
// zero-temperature integrators' ascending-mu contract; no table extrapolation.
pub(super) fn thermal_convolution(
    mu: &Array1<f64>,
    thermal_width: f64,
    zero_temperature: impl FnOnce(&Array1<f64>) -> Array1<f64>,
) -> Array1<f64> {
    #[cfg(test)]
    let _thermal_guard = crate::response::config::profile::thermal();
    let dx = 2.0 * FERMI_X_CUT / FERMI_X_STEPS as f64;
    let mut samples = Vec::new();
    for (index, &m) in mu.iter().enumerate() {
        for iq in 0..FERMI_X_STEPS {
            let x = -FERMI_X_CUT + (iq as f64 + 0.5) * dx;
            samples.push((m + thermal_width * x, index, dx * fermi_window_x(x)));
        }
    }
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let shifted_mu = Array1::from_iter(samples.iter().map(|sample| sample.0));
    let values = zero_temperature(&shifted_mu);
    let mut result = Array1::zeros(mu.len());
    for ((_, index, weight), value) in samples.into_iter().zip(values) {
        result[index] += weight * value;
    }
    result
}

#[test]
fn thermal_cuts_share_rounded_positions_not_weights() {
    let cut = |x: f64| if x > 1.0 { -2.7 } else { 0.3 + x };
    for (mu, width, count) in [
        // Only nodes near zero remain distinct, plus two adjacent cuts.
        (
            array![0., 1., 1., 1.0_f64.next_up()],
            1e-20,
            FERMI_X_STEPS + 2,
        ),
        // Adjacent windows share all but one position with different weights.
        (array![0., 0.125], 0.25, FERMI_X_STEPS + 1),
    ] {
        let values = occupancy_cuts(&mu, width, |points| {
            assert_eq!(points.len(), count);
            points.mapv(cut)
        });
        let expected = thermal_convolution(&mu, width, |points| points.mapv(cut));
        assert_eq!(values.mapv(f64::to_bits), expected.mapv(f64::to_bits));
    }
    let mu = array![-0., -0., 0., 0., 1., 1., 1.0_f64.next_up()];
    let values = occupancy_cuts(&mu, 0., |points| {
        assert_eq!(points.len(), 4);
        points.clone()
    });
    assert_eq!(values.mapv(f64::to_bits), mu.mapv(f64::to_bits));
}
