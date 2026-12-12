//! Kernel evaluators at quadrature points.
//!
//! The evaluators use band energies $E_n(q)$ and the gauge‑invariant
//! velocity kernel $K^{ab}_{nm}(q) = v^a_{nm}v^b_{mn}$ to evaluate the
//! singular denominator at each quadrature point $q$:
//!
//! | Function | Denominator | Returns |
//! |----------|-------------|---------|
//! | `vertex_berry` | $\Delta_{nm}^2 + \eta^2$ | $\Omega_n$ at one vertex |
//! | `berry_quadrature` | $\Delta_{nm}^2 + \eta^2$ | $\Omega_n$ at each supplied quadrature point |
//! | `eval_berry_complex_at_lam_buf` | $\Delta_{nm}^2 + \eta^2$ | $(g_n, \Omega_n)$ (single band) |
//! | `eval_intrinsic_G_at_lam` | $\Delta_{nm}^3$ | $G^{ij}_n$ (single band, no $\eta$) |
//! | `optical_spectrum` | $\Delta_{nm}(\Delta_{nm}+\omega+i\eta)$ | $\sum_{nm} -i(f_n-f_m)K_{nm}/{\rm denom}$ |
//!
//! The single‑band functions interpolate only the $n$‑th row
//! of $K$ and avoid allocating the full $nsta\times nsta$ matrix.
//!
//! The single‑simplex quadrature helpers (`quadrature_berry_simplex`
//! etc.) loop over all quadrature points, interpolate, call the
//! evaluator, and accumulate with quadrature weights.

use ndarray::prelude::*;
use num_complex::Complex;

use crate::thermodynamics::{Occupation, fermi_derivative_from_width, fermi_from_width};

use super::quadrature::*;
use super::types::{TrackedSimplex, VertexKernel};

// ── Fermi functions ─────────────────────────────────────────────────────

// Shared hard cutoff for the isolated-band intrinsic response. This is an
// energy-gap tolerance in eV, not lifetime broadening. Both integration paths
// omit these terms; degenerate subspaces require a separate prescription.
pub(crate) const INTRINSIC_GAP_TOL: f64 = 1e-10;

#[inline]
pub(crate) fn intrinsic_inverse_gap(gap: f64) -> f64 {
    if gap.abs() <= INTRINSIC_GAP_TOL {
        0.0
    } else {
        1.0 / gap
    }
}

#[inline]
pub(crate) fn fermi(e: f64, mu: f64, thermal_width: f64) -> f64 {
    fermi_from_width(e, mu, thermal_width)
}

#[inline]
pub(crate) fn fermi_deriv(e: f64, mu: f64, thermal_width: f64) -> f64 {
    if thermal_width == 0.0 {
        0.0
    } else {
        fermi_derivative_from_width(e, mu, thermal_width)
    }
}

// ── Berry / QGT kernel ──────────────────────────────────────────────────

/// Fully occupied bands need only the imaginary part at the vertices.
pub(crate) fn vertex_berry(vertex: &VertexKernel, n: usize, eta: f64) -> f64 {
    let en = vertex.band[n];
    let mut sum = 0.0;
    for (m, (&em, k)) in vertex.band.iter().zip(vertex.k_ab.row(n)).enumerate() {
        let gap = en - em;
        let denom = gap * gap + eta * eta;
        if m == n || denom < 1e-30 {
            continue;
        }
        sum += k.im / denom;
    }
    -2.0 * sum
}

/// One interband transition, shared by all cuts of band n in this simplex.
/// Interpolate vertex gaps, not separately rounded absolute energies.
pub(crate) struct BerryTransition<const NV: usize> {
    gap: [f64; NV],
    imag: [f64; NV],
}

pub(crate) fn prepare_berry_row<const NV: usize>(
    vertices: [&VertexKernel; NV],
    n: usize,
    row: &mut Vec<BerryTransition<NV>>,
) {
    row.clear();
    for m in 0..vertices[0].band.len() {
        if m != n {
            row.push(BerryTransition {
                gap: vertices.map(|v| v.band[n] - v.band[m]),
                imag: vertices.map(|v| v.k_ab[[n, m]].im),
            });
        }
    }
}

/// Evaluate `NQ` quadrature points in parallel SIMD lanes, one per point.
/// Each lane sums the `NV` vertices and the bands in input order.
/// Separating this loop from the sub-simplex geometry avoids a measured
/// slowdown of the four-point rule on x86-64.
#[inline(never)]
pub(crate) fn berry_quadrature<const NV: usize, const NQ: usize>(
    row: &[BerryTransition<NV>],
    lambda: &[[f64; NV]; NQ],
    eta: f64,
) -> [f64; NQ] {
    let eta2 = eta * eta;
    let mut sum = [0.0; NQ];
    // For multiple transitions check the weights once per sub-simplex.
    // Interior points use every vertex, and eta² can rule out the denominator
    // cutoff for the entire row. Keep the two-band case on the short path.
    if row.len() > 1 && eta2 >= 1e-30 && !lambda.as_flattened().contains(&0.0) {
        let weights: [[_; NQ]; NV] = std::array::from_fn(|v| lambda.map(|p| p[v]));
        for transition in row {
            let mut gap = [0.0; NQ];
            let mut imag = [0.0; NQ];
            for v in 0..NV {
                for q in 0..NQ {
                    gap[q] += transition.gap[v] * weights[v][q];
                    imag[q] += transition.imag[v] * weights[v][q];
                }
            }
            for q in 0..NQ {
                let denom = gap[q] * gap[q] + eta2;
                sum[q] += imag[q] / denom;
            }
        }
    } else {
        for transition in row {
            let mut gap = [0.0; NQ];
            let mut imag = [0.0; NQ];
            for v in 0..NV {
                for q in 0..NQ {
                    let w = lambda[q][v];
                    // A zero-weight vertex can have an overflowing gap.
                    gap[q] += if w == 0.0 { 0.0 } else { transition.gap[v] * w };
                    imag[q] += if w == 0.0 {
                        0.0
                    } else {
                        transition.imag[v] * w
                    };
                }
            }
            for q in 0..NQ {
                let denom = gap[q] * gap[q] + eta2;
                sum[q] += if denom < 1e-30 { 0.0 } else { imag[q] / denom };
            }
        }
    }
    sum.map(|value| -2.0 * value)
}

/// The independent columns of a contiguous kernel row can use packed
/// multiply/add. Do not assume a particular layout after band tracking.
#[inline]
fn add_weighted_row(dst: &mut [Complex<f64>], mat: &Array2<Complex<f64>>, n: usize, w: f64) {
    let row = mat.row(n);
    debug_assert_eq!(dst.len(), row.len());
    if let Some(src) = row.as_slice() {
        for (y, &x) in dst.iter_mut().zip(src) {
            *y += x * w;
        }
    } else {
        for (y, &x) in dst.iter_mut().zip(row) {
            *y += x * w;
        }
    }
}

/// Evaluate $G_n = \Sigma_{m\ne n} K_{nm} / (\Delta_{nm}^2 + \eta^2)$
/// for a single band at barycentrics, returning `(metric_n, berry_n)`.
/// Interpolates only vertex gaps $E_n-E_m$ and the $n$-th row of $K$
/// into caller-provided buffers; the energy scratch buffer stores gaps.
#[inline]
pub(crate) fn eval_berry_complex_at_lam_buf(
    n: usize,
    bands: &[&[f64]],
    kmats: &[&Array2<Complex<f64>>],
    lam: &[f64],
    eta: f64,
    nsta: usize,
    e_buf: &mut [f64],
    k_buf: &mut [Complex<f64>],
) -> (f64, f64) {
    e_buf[..nsta].fill(0.0);
    k_buf[..nsta].fill(Complex::new(0.0, 0.0));
    for v in 0..bands.len() {
        let lv = lam[v];
        if lv == 0.0 {
            continue;
        }
        // Subtract before interpolation to preserve small gaps at large offsets.
        let en = bands[v][n];
        for (gap, &em) in e_buf[..nsta].iter_mut().zip(&bands[v][..nsta]) {
            *gap += (en - em) * lv;
        }
        add_weighted_row(&mut k_buf[..nsta], kmats[v], n, lv);
    }
    let eta2 = eta * eta;
    let mut g_sum = Complex::new(0.0, 0.0);
    for m in 0..nsta {
        if m == n {
            continue;
        }
        let de = e_buf[m];
        let denom = de * de + eta2;
        if denom < 1e-30 {
            continue;
        }
        g_sum += k_buf[m] / denom;
    }
    (g_sum.re, -2.0 * g_sum.im)
}

/// Evaluate $G^{ij}_n = \operatorname{Re} \sum_{m\ne n} K_{nm} / (E_n-E_m)^3$
/// for a single band at barycentrics (no $\eta$ regularization — used for
/// intrinsic NLH).
#[inline]
#[allow(dead_code)]
pub(crate) fn eval_intrinsic_G_at_lam(
    n: usize,
    bands: &[Vec<f64>],
    kmats: &[Array2<Complex<f64>>],
    lam: &[f64],
    nsta: usize,
) -> f64 {
    let mut e_q = vec![0.0; nsta];
    for v in 0..bands.len() {
        let lv = lam[v];
        if lv == 0.0 {
            continue;
        }
        for m in 0..nsta {
            e_q[m] += bands[v][m] * lv;
        }
    }
    let mut k_row = vec![Complex::new(0.0, 0.0); nsta];
    for v in 0..kmats.len() {
        let lv = lam[v];
        if lv == 0.0 {
            continue;
        }
        for m in 0..nsta {
            k_row[m] += kmats[v][[n, m]] * lv;
        }
    }
    let mut g_sum = 0.0f64;
    for m in 0..nsta {
        if m == n {
            continue;
        }
        let de = e_q[n] - e_q[m];
        let inv_de3 = intrinsic_inverse_gap(de).powi(3);
        g_sum += k_row[m].re * inv_de3;
    }
    g_sum
}

/// One intrinsic row, shared by all cuts of the active band in a simplex.
/// Each vertex stores [E, Re(ab, bc, ac), Im(ab, bc, ac)] in that order.
#[derive(Default)]
pub(super) struct IntrinsicRow<const NV: usize> {
    columns: Vec<[[f64; 7]; NV]>,
    bounded: bool,
}

pub(super) fn prepare_intrinsic_row<const NV: usize>(
    vertices: [&VertexKernel; NV],
    n: usize,
    row: &mut IntrinsicRow<NV>,
) {
    row.columns.clear();
    row.bounded = NV <= 4;
    row.columns.extend((0..vertices[0].band.len()).map(|m| {
        vertices.map(|v| {
            let nl = v.nonlinear.as_ref().expect("nonlinear primitives required");
            let [ab, bc, ac] = [v.k_ab[[n, m]], nl.k_bc[[n, m]], nl.k_ac[[n, m]]];
            let data = [v.band[m], ab.re, bc.re, ac.re, ab.im, bc.im, ac.im];
            row.bounded &= data.iter().fold(true, |ok, x| ok & (x.abs() <= 1e300));
            data
        })
    }));
}

/// Unlike Berry, apply the intrinsic gap cutoff *after* interpolating both
/// absolute energies. Keep vertex and band sums in their original order.
#[inline]
pub(super) fn intrinsic_g3<const NV: usize>(
    row: &IntrinsicRow<NV>,
    n: usize,
    lam: &[f64; NV],
) -> [f64; 3] {
    let mut en = 0.0;
    for (vertex, &w) in row.columns[n].iter().zip(lam) {
        if w != 0.0 {
            en += vertex[0] * w;
        }
    }
    // At most four terms of magnitude <= 2e300: the interpolated components
    // (including imaginary and diagonal) and energy differences cannot overflow.
    // The final products and sums are still checked by the caller.
    let bounded = row.bounded && lam.iter().all(|w| *w != 0.0 && w.abs() <= 2.0);
    let mut g = [0.0; 3];
    for (m, terms) in row.columns.iter().enumerate() {
        let mut data = [0.0; 7];
        if bounded {
            for (vertex, &w) in terms.iter().zip(lam) {
                for j in 0..4 {
                    data[j] += vertex[j] * w;
                }
            }
        } else {
            for (vertex, &w) in terms.iter().zip(lam) {
                if w != 0.0 {
                    for j in 0..7 {
                        data[j] += vertex[j] * w;
                    }
                }
            }
        }
        let gap = en - data[0];
        if !bounded && (!gap.is_finite() || data[1..].iter().any(|x| !x.is_finite())) {
            return [f64::NAN; 3];
        }
        if m != n {
            let inv_de3 = intrinsic_inverse_gap(gap).powi(3);
            for j in 0..3 {
                g[j] += data[j + 1] * inv_de3;
            }
        }
    }
    g
}

// ── Optical kernel ──────────────────────────────────────────────────────

/// Evaluate the optical conductivity kernel at one quadrature point.
///
/// ```text
/// σ_nm = -i (f_n − f_m) · K_nm / [d (d + ω + iη)]
/// ```
/// This is the interband Kubo conductivity with `e²/hbar` omitted. Exactly
/// degenerate pairs and intraband Drude terms are excluded. Unbroadened poles
/// propagate nonfinite values, which the public entry point reports as an error.
#[cfg(test)]
fn eval_optical_kernel(
    band_q: &[f64],
    k_ab_q: &Array2<Complex<f64>>,
    omega: f64,
    eta: f64,
    mu: f64,
    thermal_width: f64,
    nsta: usize,
) -> Complex<f64> {
    debug_assert_eq!(band_q.len(), nsta);
    debug_assert_eq!(k_ab_q.nrows(), nsta);
    let mut total = Complex::new(0.0, 0.0);
    let w_plus_ieta = Complex::new(omega, eta);
    for (n, &energy_n) in band_q.iter().enumerate() {
        let fn_val = fermi(energy_n, mu, thermal_width);
        let kernel_row = k_ab_q.row(n);
        for (m, (&energy_m, &kernel_nm)) in band_q.iter().zip(kernel_row.iter()).enumerate() {
            if m == n {
                continue;
            }
            let d = energy_n - energy_m;
            if d == 0.0 || kernel_nm == Complex::new(0.0, 0.0) {
                continue;
            }
            let fm_val = fermi(energy_m, mu, thermal_width);
            // The midpoint derivative avoids cancellation in the divided
            // difference at finite T; its error is O((d/thermal_width)^2).
            let df_over_d = if thermal_width > 0.0 && d.abs() < 1e-5 * thermal_width {
                -fermi_deriv(energy_n.midpoint(energy_m), mu, thermal_width)
            } else {
                (fn_val - fm_val) / d
            };
            if df_over_d == 0.0 {
                continue;
            }
            total += Complex::new(0.0, -df_over_d) * kernel_nm / (d + w_plus_ieta);
        }
    }
    total
}

/// Evaluate all samples at one mesh or quadrature point. Only one axis can
/// vary: either frequencies or (chemical potential, thermal width) pairs.
/// Reuse occupations for every transition; keep each sample's n,m order.
pub(super) fn optical_spectrum(
    band_q: &[f64],
    k_ab_q: &Array2<Complex<f64>>,
    frequencies: &[f64],
    eta: f64,
    states: &[(f64, f64)],
    occupations: &mut [f64],
    spectrum: &mut [Complex<f64>],
) {
    debug_assert_eq!(k_ab_q.dim(), (band_q.len(), band_q.len()));
    let count = states.len();
    debug_assert_eq!(occupations.len(), band_q.len() * count);
    debug_assert!(count == 1 || frequencies.len() == 1);
    debug_assert_eq!(spectrum.len(), count * frequencies.len());
    spectrum.fill(Complex::default());
    for (&energy, row) in band_q.iter().zip(occupations.chunks_exact_mut(count)) {
        for (value, &(mu, width)) in row.iter_mut().zip(states) {
            *value = fermi(energy, mu, width);
        }
    }
    // Equal occupations suppress a transition only outside every sample's
    // midpoint window. Comparing rows also works for unordered scans.
    let midpoint_limit = 1e-5 * states.iter().map(|&(_, w)| w).fold(0.0, f64::max);
    let bands = band_q.iter().zip(occupations.chunks_exact(count));
    for (n, (&en, fn_values)) in bands.clone().enumerate() {
        let kernel_row = k_ab_q.row(n);
        for (m, ((&em, fm_values), &kernel_nm)) in bands.clone().zip(kernel_row).enumerate() {
            let d = en - em;
            if m == n || d == 0.0 || kernel_nm == Complex::default() {
                continue;
            }
            // Use the midpoint derivative before testing for a zero occupation
            // difference: nearly degenerate levels can round to the same f.
            let slope = |a: f64, b: f64, (mu, width): (f64, f64)| {
                if width > 0.0 && d.abs() < 1e-5 * width {
                    -fermi_deriv(en.midpoint(em), mu, width)
                } else {
                    (a - b) / d
                }
            };
            if count == 1 {
                let df = slope(fn_values[0], fm_values[0], states[0]);
                if df == 0.0 {
                    continue;
                }
                let factor = Complex::new(0.0, -df) * kernel_nm;
                for (total, &omega) in spectrum.iter_mut().zip(frequencies) {
                    *total += factor / (d + Complex::new(omega, eta));
                }
            } else {
                if d.abs() >= midpoint_limit && fn_values == fm_values {
                    continue;
                }
                let denom = d + Complex::new(frequencies[0], eta);
                for (((total, &state), &a), &b) in spectrum
                    .iter_mut()
                    .zip(states)
                    .zip(fn_values)
                    .zip(fm_values)
                {
                    let df = slope(a, b, state);
                    if df != 0.0 {
                        *total += Complex::new(0.0, -df) * kernel_nm / denom;
                    }
                }
            }
        }
    }
}

// ── Quadrature over single simplex ──────────────────────────────────────

/// Reused for the whole mesh; no allocations per simplex or quadrature point.
pub(crate) struct GeometryQuadratureBuffers {
    energies: Vec<f64>,
    gaps: Vec<f64>,
    row_kernel: Vec<Complex<f64>>,
    metric: Vec<f64>,
    berry: Vec<f64>,
}

impl GeometryQuadratureBuffers {
    pub(crate) fn new(nsta: usize, samples: usize) -> Self {
        Self {
            energies: vec![0.0; nsta],
            gaps: vec![0.0; nsta],
            row_kernel: vec![Complex::default(); nsta],
            metric: vec![0.0; samples],
            berry: vec![0.0; samples],
        }
    }
}

/// Occupation-weighted Berry curvature and quantum metric on one simplex.
pub(crate) fn quadrature_occupied_geometry_simplex<const NV: usize>(
    sim: &TrackedSimplex<'_, NV>,
    eta: f64,
    occupations: &[(Occupation, f64)],
    buffers: &mut GeometryQuadratureBuffers,
    total_g: &mut Array1<f64>,
    total_o: &mut Array1<f64>,
) {
    let dimension = NV - 1;
    let nsta = sim.vertices[0].band.len();
    let bands = sim.vertices.map(|v| v.band.as_slice().unwrap());
    let kernels = sim.vertices.map(|v| &v.k_ab);
    let GeometryQuadratureBuffers {
        energies,
        gaps,
        row_kernel,
        metric,
        berry,
    } = buffers;
    metric.fill(0.0);
    berry.fill(0.0);
    let mut accumulate = |lambda: &[f64], weight: f64| {
        bary_interp_band_refs_into(&bands, lambda, nsta, energies);
        for band in 0..nsta {
            let (metric_n, berry_n) = eval_berry_complex_at_lam_buf(
                band, &bands, &kernels, lambda, eta, nsta, gaps, row_kernel,
            );
            for (index, &(occupation, mu)) in occupations.iter().enumerate() {
                let f = occupation.value_unchecked(energies[band], mu);
                metric[index] += weight * f * metric_n;
                berry[index] += weight * f * berry_n;
            }
        }
    };

    if dimension == 2 {
        for index in 0..TRI_QUAD_PTS_3.len() {
            accumulate(&TRI_QUAD_PTS_3[index], TRI_QUAD_WTS_3[index]);
        }
    } else {
        for index in 0..TET_QUAD_PTS_4.len() {
            accumulate(&TET_QUAD_PTS_4[index], TET_QUAD_WTS_4[index]);
        }
    }
    for index in 0..occupations.len() {
        total_g[index] += metric[index] * sim.volume;
        total_o[index] += berry[index] * sim.volume;
    }
}

/// Reusable scratch buffers for one optical quadrature point.
///
/// The simplex loop processes many simplices with the same band and frequency
/// counts; allocating these buffers once per chunk instead of four times per
/// simplex removes the remaining non-thermal simplex allocations.
pub(crate) struct OpticalQuadratureBuffers {
    band_q: Vec<f64>,
    k_ab_q: Array2<Complex<f64>>,
    occupations: Vec<f64>,
    spectrum: Vec<Complex<f64>>,
}

impl OpticalQuadratureBuffers {
    pub(crate) fn new(nsta: usize, states: usize, frequencies: usize) -> Self {
        Self {
            band_q: vec![0.0; nsta],
            k_ab_q: Array2::zeros((nsta, nsta)),
            occupations: vec![0.0; nsta * states],
            spectrum: vec![Complex::new(0.0, 0.0); states * frequencies],
        }
    }
}

pub(crate) fn quadrature_optical_simplex<const NV: usize>(
    sim: &TrackedSimplex<'_, NV>,
    frequencies: &[f64],
    eta: f64,
    states: &[(f64, f64)],
    total: &mut Array1<Complex<f64>>,
    buffers: &mut OpticalQuadratureBuffers,
) {
    let d = NV - 1;
    let nsta = sim.vertices[0].band.len();
    let bands: [&[f64]; NV] = std::array::from_fn(|v| sim.vertices[v].band.as_slice().unwrap());
    let kmats: [&Array2<Complex<f64>>; NV] = std::array::from_fn(|v| &sim.vertices[v].k_ab);
    let OpticalQuadratureBuffers {
        band_q,
        k_ab_q,
        occupations,
        spectrum,
    } = buffers;
    let mut accumulate = |lam: &[f64], weight: f64| {
        bary_interp_band_refs_into(&bands, lam, nsta, band_q);
        bary_interp_matrix_refs_into(&kmats, lam, k_ab_q);
        optical_spectrum(
            band_q,
            k_ab_q,
            frequencies,
            eta,
            states,
            occupations,
            spectrum,
        );
        for (out, value) in total.iter_mut().zip(spectrum.iter()) {
            *out += weight * sim.volume * *value;
        }
    };
    if d == 2 {
        for iq in 0..3 {
            accumulate(TRI_QUAD_PTS_3[iq].as_slice(), TRI_QUAD_WTS_3[iq]);
        }
    } else {
        for iq in 0..4 {
            accumulate(TET_QUAD_PTS_4[iq].as_slice(), TET_QUAD_WTS_4[iq]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn packed_berry_points_match_scalar_rows_including_zero_weights() {
        fn check<const NV: usize, const NQ: usize>(mut rule: [[f64; NV]; NQ]) {
            // Non-symmetric, column-major matrices expose accidental transposes.
            // Include an exactly degenerate pair and a gap near the cutoff.
            let vertices: [_; NV] = std::array::from_fn(|v| VertexKernel {
                band: array![0., 0., 1e-15, 0.7 + v as f64, -0.2 * v as f64],
                k_ab: Array2::from_shape_fn((5, 5).f(), |(i, j)| {
                    Complex::new(0.3, (i * 5 + j) as f64 - 2.7 * v as f64)
                }),
                nonlinear: None,
            });
            let mut interior = rule;
            interior.rotate_left(1); // A symmetric weight matrix hides a transpose.
            rule[0] = [0.; NV];
            rule[0][1] = 1.;
            let bands = vertices.each_ref().map(|v| v.band.as_slice().unwrap());
            let kernels = vertices.each_ref().map(|v| &v.k_ab);
            let mut row = Vec::new();
            for n in 0..5 {
                prepare_berry_row(vertices.each_ref(), n, &mut row);
                for eta in [0., 1e-15_f64.next_down(), 1e-15, 0.05] {
                    for points in [rule, interior] {
                        let packed = berry_quadrature(&row, &points, eta);
                        for (q, lam) in points.iter().enumerate() {
                            let (_, expected) = eval_berry_complex_at_lam_buf(
                                n,
                                &bands,
                                &kernels,
                                lam,
                                eta,
                                5,
                                &mut [0.; 5],
                                &mut [Complex::default(); 5],
                            );
                            assert_eq!(packed[q].to_bits(), expected.to_bits());
                        }
                        if points == rule {
                            assert_eq!(packed[0], vertex_berry(&vertices[1], n, eta));
                        }
                    }
                }
            }
        }
        check([[0.125, 0.25, 0.625], [0.5, 0.375, 0.125]]);
        check(TRI_QUAD_PTS_3);
        check(TET_QUAD_PTS_4);
        let row = [
            BerryTransition {
                gap: [f64::INFINITY, 1., 2.],
                imag: [4., 2., 3.],
            },
            BerryTransition {
                gap: [0.; 3],
                imag: [0.; 3],
            },
        ];
        assert_eq!(berry_quadrature(&row, &[[0., 1., 0.]; 3], 0.), [-4.; 3]);
        // Only the last point has a zero weight. Even -0.0 must mask infinity.
        let mut points = TRI_QUAD_PTS_3;
        points[2] = [-0., 0.5, 0.5];
        assert_eq!(berry_quadrature(&row, &points, 1.)[2], -5.0 / 3.25);
        // A nonzero weight must not suppress an indeterminate interpolated gap.
        let mut row = row;
        row[0].gap[1] = f64::NEG_INFINITY;
        assert!(berry_quadrature(&row, &TRI_QUAD_PTS_3, 1.)[0].is_nan());

        // A 2 eV splitting at 2^53 is one ULP. Interpolating the absolute
        // energies first could erase it even for three identical vertices.
        let origin = (1_u64 << 53) as f64;
        let vertex = VertexKernel {
            band: array![origin, origin + 2.],
            k_ab: Array2::from_elem((2, 2), Complex::new(0., -2.)),
            nonlinear: None,
        };
        let mut packed = Vec::new();
        prepare_berry_row([&vertex; 3], 0, &mut packed);
        assert_eq!(berry_quadrature(&packed, &[[1. / 3.; 3]; 3], 0.), [1.; 3]);
    }

    #[test]
    fn packed_intrinsic_matches_three_scalar_sums_and_checks_the_diagonal() {
        let bands = [0., 1., 2.].map(|v| vec![0., INTRINSIC_GAP_TOL, 1.1e-10, 1. + v, -0.3 - v]);
        let matrices = [0.3, -2.1, 4.5].map(|scale| {
            [0., 1., 2.].map(|v| {
                Array2::from_shape_fn((5, 5).f(), |(i, j)| {
                    Complex::new(scale * (v + (5 * i + j) as f64), v - 1.)
                })
            })
        });
        let mut vertices: [_; 3] = std::array::from_fn(|v| VertexKernel {
            band: Array1::from_vec(bands[v].clone()),
            k_ab: matrices[0][v].clone(),
            nonlinear: Some(crate::response::types::NonlinearKernel {
                k_bc: matrices[1][v].clone(),
                k_ac: matrices[2][v].clone(),
                vdiag: Array1::zeros(5),
                vdiag_a: Array1::zeros(5),
                vdiag_b: Array1::zeros(5),
            }),
        });
        let mut row = IntrinsicRow::default();
        for n in 0..5 {
            prepare_intrinsic_row(vertices.each_ref(), n, &mut row);
            assert!(row.bounded);
            for lam in [[1., 0., 0.], [0.2, 0.3, 0.5]] {
                let expected = matrices
                    .each_ref()
                    .map(|k| eval_intrinsic_G_at_lam(n, &bands, k, &lam, 5));
                assert_eq!(
                    intrinsic_g3(&row, n, &lam).map(f64::to_bits),
                    expected.map(f64::to_bits)
                );
            }
            vertices[2].nonlinear.as_mut().unwrap().k_bc[[n, n]].im = f64::INFINITY;
            prepare_intrinsic_row(vertices.each_ref(), n, &mut row);
            assert!(!row.bounded);
            assert!(intrinsic_g3(&row, n, &[0., 0., 1.])[0].is_nan());
            assert!(intrinsic_g3(&row, n, &[1., 0., 0.])[0].is_finite());
            assert!(intrinsic_g3(&row, n, &[0.2, 0.3, 0.5])[0].is_nan());
            vertices[2].nonlinear.as_mut().unwrap().k_bc[[n, n]].im = matrices[1][2][[n, n]].im;
        }
        // Each input is finite, but the last imaginary lane overflows even
        // though the three weights sum to 1.0 in floating-point arithmetic.
        for v in &mut vertices {
            v.nonlinear.as_mut().unwrap().k_ac[[0, 0]].im = f64::MAX;
        }
        prepare_intrinsic_row(vertices.each_ref(), 0, &mut row);
        let lam = [0.5, 0.5, f64::EPSILON / 2.];
        assert!(intrinsic_g3(&row, 0, &lam).iter().all(|g| g.is_nan()));
    }

    #[test]
    fn bounded_intrinsic_interpolation_does_not_clamp_the_final_product() {
        let mut row = IntrinsicRow::default();
        for (exponent, gap, bounded, expected) in [
            (996, -9, true, -2_f64.powi(1023)),
            (996, -10, true, f64::NEG_INFINITY),
            (998, -8, false, -2_f64.powi(1022)),
        ] {
            let vertices = [0., 1., 1., 1.].map(|e| {
                let mut ac = Array2::zeros((2, 2));
                ac[[0, 1]] = Complex::new(2_f64.powi(exponent), 0.);
                VertexKernel {
                    band: array![e, e + 2_f64.powi(gap)],
                    k_ab: Array2::zeros((2, 2)),
                    nonlinear: Some(crate::response::types::NonlinearKernel {
                        k_bc: Array2::zeros((2, 2)),
                        k_ac: ac,
                        vdiag: Array1::zeros(2),
                        vdiag_a: Array1::zeros(2),
                        vdiag_b: Array1::zeros(2),
                    }),
                }
            });
            prepare_intrinsic_row(vertices.each_ref(), 0, &mut row);
            assert_eq!(row.bounded, bounded);
            assert_eq!(
                intrinsic_g3(&row, 0, &[0.25, 0.125, 0.125, 0.5]),
                [0., 0., expected]
            );
        }
    }

    #[test]
    fn precomputed_occupations_match_direct_kernel() {
        let band_q = [0.13, 0.71, 1.93];
        let k_ab_q = array![
            [
                Complex::new(0.0, 0.0),
                Complex::new(0.3, 0.2),
                Complex::new(-0.1, 0.05)
            ],
            [
                Complex::new(0.3, -0.2),
                Complex::new(0.0, 0.0),
                Complex::new(0.4, -0.03)
            ],
            [
                Complex::new(-0.1, -0.05),
                Complex::new(0.4, 0.03),
                Complex::new(0.0, 0.0)
            ]
        ];
        let states = [(0.62, 0.08), (0.71, 0.0), (4., 0.0), (0.62, 0.08)];
        let eta = 0.03;
        let mut scratch = [f64::NAN; 12];
        let mut totals = [Complex::new(f64::NAN, f64::NAN); 4];
        for omega in [0.11, 0.73, 1.91] {
            optical_spectrum(
                &band_q,
                &k_ab_q,
                &[omega],
                eta,
                &states,
                &mut scratch,
                &mut totals,
            );
            for (&actual, (mu, width)) in totals.iter().zip(states) {
                assert_eq!(
                    actual,
                    eval_optical_kernel(&band_q, &k_ab_q, omega, eta, mu, width, 3)
                );
            }
        }
    }

    #[test]
    fn multi_frequency_kernel_matches_scalar_calls() {
        let band_q = [0.13, 0.71, 1.93];
        let k_ab_q = array![
            [
                Complex::new(0.0, 0.0),
                Complex::new(0.3, 0.2),
                Complex::new(-0.1, 0.05)
            ],
            [
                Complex::new(0.3, -0.2),
                Complex::new(0.0, 0.0),
                Complex::new(0.4, -0.03)
            ],
            [
                Complex::new(-0.1, -0.05),
                Complex::new(0.4, 0.03),
                Complex::new(0.0, 0.0)
            ]
        ];
        let (eta, mu, thermal_width) = (0.03, 0.62, 0.08);
        let frequencies = [0.11, 0.73, 1.91];
        let mut totals = vec![Complex::new(0.0, 0.0); frequencies.len()];
        optical_spectrum(
            &band_q,
            &k_ab_q,
            &frequencies,
            eta,
            &[(mu, thermal_width)],
            &mut [f64::NAN; 3],
            &mut totals,
        );
        for (index, &omega) in frequencies.iter().enumerate() {
            assert_eq!(
                totals[index],
                eval_optical_kernel(&band_q, &k_ab_q, omega, eta, mu, thermal_width, 3),
            );
        }
    }
}
