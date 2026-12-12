//! Symmetric simplex quadrature rules and barycentric interpolation.

use ndarray::prelude::*;
use num_complex::Complex;

// ── Quadrature rules ────────────────────────────────────────────────────

/// Degree‑2 symmetric 3‑point rule for the reference triangle.
/// Barycentric coordinates; weights sum to 1.
pub(crate) const TRI_QUAD_PTS_3: [[f64; 3]; 3] = [
    [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
    [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
    [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
];
pub(crate) const TRI_QUAD_WTS_3: [f64; 3] = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];

/// Degree‑2 symmetric 4‑point rule for the reference tetrahedron.
/// Barycentric coordinates; weights sum to 1.
pub(crate) const TET_QUAD_PTS_4: [[f64; 4]; 4] = [
    [
        0.5854101966249685,
        0.1381966011250105,
        0.1381966011250105,
        0.1381966011250105,
    ],
    [
        0.1381966011250105,
        0.5854101966249685,
        0.1381966011250105,
        0.1381966011250105,
    ],
    [
        0.1381966011250105,
        0.1381966011250105,
        0.5854101966249685,
        0.1381966011250105,
    ],
    [
        0.1381966011250105,
        0.1381966011250105,
        0.1381966011250105,
        0.5854101966249685,
    ],
];
pub(crate) const TET_QUAD_WTS_4: [f64; 4] = [0.25, 0.25, 0.25, 0.25];

// ── Barycentric interpolation ───────────────────────────────────────────

/// Interpolate band energies into the reusable quadrature buffer.
pub(crate) fn bary_interp_band_refs_into(
    bands: &[&[f64]],
    lam: &[f64],
    nsta: usize,
    out: &mut [f64],
) {
    debug_assert_eq!(out.len(), nsta);
    for n in 0..nsta {
        let origin = bands[0][n];
        // Affine form preserves constant bands exactly, including occupations
        // at their chemical potential. Avoid overflowing opposite-sign shifts.
        if bands.iter().all(|band| (band[n] - origin).is_finite()) {
            out[n] = origin
                + bands
                    .iter()
                    .zip(lam)
                    .filter(|(_, w)| **w != 0.0)
                    .map(|(band, w)| (band[n] - origin) * w)
                    .sum::<f64>();
        } else {
            out[n] = bands
                .iter()
                .zip(lam)
                .filter(|(_, w)| **w != 0.0)
                .map(|(band, w)| band[n] * w)
                .sum();
        }
    }
}

/// Interpolate a matrix field `mats[d+1]` each `(nsta, nsta)` at
/// barycentric coords `lam` from borrowed vertex matrices.
pub(crate) fn bary_interp_matrix_refs_into(
    mats: &[&Array2<Complex<f64>>],
    lam: &[f64],
    out: &mut Array2<Complex<f64>>,
) {
    let n = mats[0].nrows();
    debug_assert_eq!(out.dim(), (n, n));
    out.fill(Complex::new(0.0, 0.0));
    for (mat, &w) in mats.iter().zip(lam.iter()) {
        if w == 0.0 {
            continue;
        }
        if let (Some(dst), Some(src)) = (out.as_slice_mut(), mat.as_slice()) {
            for (y, &x) in dst.iter_mut().zip(src) {
                *y += x * w;
            }
        } else {
            // A column-major or sliced matrix must be traversed in logical order.
            out.zip_mut_with(*mat, |y, &x| *y += x * w);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_interpolation_respects_logical_layout_and_zero_weights() {
        let a = Array2::from_shape_fn((9, 9), |(i, j)| Complex::new(i as f64, -(j as f64)));
        let b = a.t().to_owned();
        let unused = Array2::from_elem(a.dim(), Complex::new(f64::INFINITY, 0.));
        let expected = &a * 0.25 + &b * 0.75;
        for mut dst in [a.clone(), b.clone()] {
            bary_interp_matrix_refs_into(&[&a, &b, &unused], &[0.25, 0.75, 0.], &mut dst);
            assert_eq!(dst, expected);
        }
    }
}
