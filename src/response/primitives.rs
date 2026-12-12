//! Per‑k‑point velocity kernel computation.
//!
//! Extracts band‑basis velocity matrix elements `v^a_nm` and builds the
//! gauge‑invariant product `K^{ab}_nm = v^a_nm · v^b_mn`.

use crate::ndarray_lapack::eigh_full;
use ndarray::linalg::general_mat_mul;
use ndarray::prelude::*;
use ndarray::{ArrayBase, Data};
use ndarray_linalg::*;
use num_complex::Complex;

use crate::Gauge;
use crate::Model;
use crate::RMatrixData;
use crate::error::{Result, TbError};
use crate::math::anti_comm;

use super::types::{NonlinearKernel, VertexKernel};

/// Transform every projection as C* (v Cᵀ) for row kets C. The eigensolve
/// has finished, so reuse H for the bra and one scratch for every direction.
/// Only the first direction is a spin current, when requested.
pub(crate) fn band_velocities(
    projected: Array3<Complex<f64>>,
    mut ham: Array2<Complex<f64>>,
    evec: &Array2<Complex<f64>>,
    spin: Option<&Array2<Complex<f64>>>,
) -> Array3<Complex<f64>> {
    ham.zip_mut_with(evec, |h, z| *h = z.conj());
    let bra = ham;
    let ket = evec.t();
    let mut output = Array3::zeros(projected.raw_dim());
    let mut scratch = Array2::zeros(evec.raw_dim());
    let one = Complex::new(1.0, 0.0);
    let zero = Complex::new(0.0, 0.0);
    for (i, (v, mut out)) in projected
        .outer_iter()
        .zip(output.outer_iter_mut())
        .enumerate()
    {
        if i == 0
            && let Some(matrix) = spin
        {
            let current = anti_comm(matrix, &v) * 0.5;
            general_mat_mul(one, &current, &ket, zero, &mut scratch);
        } else {
            general_mat_mul(one, &v, &ket, zero, &mut scratch);
        }
        general_mat_mul(one, &bra, &scratch, zero, &mut out);
    }
    output
}

// ponytail: interpolators store raw velocity products; reject overflow
// and off-diagonal underflow instead of inventing a zero response.
// Raw subnormals also cannot preserve relative accuracy when weighted.
// A scaled primitive representation is needed to extend this domain.
fn checked_velocity_product(
    a: ArrayView2<'_, Complex<f64>>,
    b: ArrayView2<'_, Complex<f64>>,
) -> Result<Array2<Complex<f64>>> {
    let nsta = a.nrows();
    let mut product = Array2::<Complex<f64>>::zeros((nsta, nsta));
    checked_velocity_product_into(a, b, &mut product)?;
    Ok(product)
}

pub(super) fn checked_velocity_product_into(
    a: ArrayView2<'_, Complex<f64>>,
    b: ArrayView2<'_, Complex<f64>>,
    product: &mut Array2<Complex<f64>>,
) -> Result<()> {
    debug_assert_eq!(a.dim(), b.dim());
    debug_assert_eq!(a.dim(), product.dim());
    debug_assert_eq!(a.nrows(), a.ncols());
    // Each separately rounded nonzero real product in this interval has
    // magnitude between 2^-931 and 2^931. Its spacing is at least 2^-983, so
    // a sum or difference cannot overflow or become subnormal even after cancellation.
    // Outside this interval keep the exact per-element checks below.
    let moderate = |x: f64| (x == 0.) | ((x.abs() >= 1e-140) & (x.abs() <= 1e140));
    let safe = |data: &[Complex<f64>]| {
        data.iter()
            .fold(true, |ok, z| ok & moderate(z.re) & moderate(z.im))
    };
    if a.as_slice().is_some_and(safe) && b.as_slice().is_some_and(safe) {
        ndarray::Zip::from(product)
            .and(a)
            .and(b.t())
            .for_each(|dst, &l, &r| *dst = l * r);
        return Ok(());
    }
    // Test the four real products as well as the combined result. A tiny
    // term can disappear into a normal sum; exact zero factors are allowed.
    let lost = |x: f64, y: f64| (x * y).abs() < f64::MIN_POSITIVE && x != 0.0 && y != 0.0;
    for (n, (mut row, left)) in product.outer_iter_mut().zip(a.outer_iter()).enumerate() {
        let right = b.column(n);
        for (m, ((dst, &l), &r)) in row.iter_mut().zip(left).zip(right).enumerate() {
            let value = l * r;
            if !value.is_finite()
                || (n != m
                    && (lost(l.re, r.re)
                        || lost(l.im, r.im)
                        || lost(l.re, r.im)
                        || lost(l.im, r.re)
                        || value.re.is_subnormal()
                        || value.im.is_subnormal()))
            {
                return Err(TbError::InvalidResponseParameter {
                    parameter: "velocity_kernel",
                    message: format!(
                        "velocity product ({n}, {m}) is outside the f64 numerical range"
                    ),
                });
            }
            *dst = value;
        }
    }
    Ok(())
}

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Model<SPIN, DIM, R> {
    /// Compute band‑basis velocity primitives at one k‑point.
    ///
    /// Returns row-ket eigenvectors separately from the kernel containing energies,
    /// the gauge‑invariant `K^{ab}_nm = v^a_nm · v^b_mn`, and optionally
    /// the diagonal velocity `v^c_n`.
    ///
    /// # Arguments
    /// * `k_vec` — single k‑point in fractional reciprocal coords.
    /// * `dir_a`, `dir_b` — direction pair for `K^{ab}`.
    /// * `dir_c` — optional diagonal velocity direction (for dipoles).
    /// * `gauge` — `Atom` or `Lattice`.
    /// * `spin_matrix` — optional model-basis `S / ℏ`, constructed once by
    ///   the spinful caller and shared across its k-points.
    pub(crate) fn compute_velocity_kernel<S: Data<Elem = f64>>(
        &self,
        k_vec: &ArrayBase<S, Ix1>,
        dir_a: &Array1<f64>,
        dir_b: &Array1<f64>,
        dir_c: Option<&Array1<f64>>,
        gauge: Gauge,
        spin_matrix: Option<&Array2<Complex<f64>>>,
    ) -> Result<(VertexKernel, Array2<Complex<f64>>)> {
        if k_vec.len() != DIM {
            return Err(TbError::KVectorLengthMismatch {
                expected: DIM,
                actual: k_vec.len(),
            });
        }
        for (name, dir) in [("dir_a", dir_a), ("dir_b", dir_b)] {
            if dir.len() != DIM {
                return Err(TbError::DimensionMismatch {
                    context: name.into(),
                    expected: DIM,
                    found: dir.len(),
                });
            }
        }
        if let Some(dir_c) = dir_c {
            if dir_c.len() != DIM {
                return Err(TbError::DimensionMismatch {
                    context: "dir_c".into(),
                    expected: DIM,
                    found: dir_c.len(),
                });
            }
        }

        // Build direction matrix: [dir_a, dir_b, (opt) dir_c]
        let n_dir = if dir_c.is_some() { 3 } else { 2 };
        let mut directions = Array2::<f64>::zeros((n_dir, DIM));
        directions.row_mut(0).assign(dir_a);
        directions.row_mut(1).assign(dir_b);
        if let Some(dc) = dir_c {
            directions.row_mut(2).assign(dc);
        }

        let (v_proj, hamk) = self.gen_v_projected(k_vec, gauge, &directions);
        #[cfg(test)]
        super::config::counters::count_eigen_decomposition();
        let (band, evec) = eigh_full(&hamk, UPLO::Lower)?;
        let velocities = band_velocities(v_proj, hamk, &evec, spin_matrix);
        let va = velocities.index_axis(Axis(0), 0);
        let vb = velocities.index_axis(Axis(0), 1);
        let k_ab = checked_velocity_product(va, vb)?;

        let nonlinear = if dir_c.is_some() {
            let vc = velocities.index_axis(Axis(0), 2);
            Some(NonlinearKernel {
                k_bc: checked_velocity_product(vb, vc)?,
                k_ac: checked_velocity_product(va, vc)?,
                vdiag: vc.diag().mapv(|z| z.re),
                vdiag_a: va.diag().mapv(|z| z.re),
                vdiag_b: vb.diag().mapv(|z| z.re),
            })
        } else {
            None
        };
        Ok((
            VertexKernel {
                band,
                k_ab,
                nonlinear,
            },
            evec,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64 as C;

    #[test]
    fn product_reuses_storage_and_keeps_extreme_value_checks() {
        let mut out = Array2::from_elem((2, 2), C::new(f64::NAN, f64::NAN));
        let mut a = array![
            [C::new(1e140, 1e140), C::new(1e-140, -1e-140)],
            [C::new(2., 3.), C::new(-0., 0.)]
        ];
        let mut b = array![
            [C::new(1e140, -1e140), C::new(5., 2.)],
            [C::new(1e-140, 1e-140), C::new(0., 1.)]
        ];
        checked_velocity_product_into(a.view(), b.view(), &mut out).unwrap();
        assert_eq!(out, &a * &b.t());
        assert_eq!(out[[1, 1]].re.to_bits(), (-0.0f64).to_bits());
        assert_eq!(out[[1, 1]].im.to_bits(), 0);
        // Only b is out of range. Its transpose must report (0, 1) first.
        let mut invalid = b.clone();
        invalid[[1, 0]].im = f64::INFINITY;
        invalid[[0, 1]].im = f64::NAN;
        assert!(
            matches!(checked_velocity_product_into(a.view(), invalid.view(), &mut out),
            Err(TbError::InvalidResponseParameter { parameter: "velocity_kernel", message })
            if message.contains("(0, 1)"))
        );
        // Outside the fast interval is not itself a rejection. Subnormal
        // results on the diagonal and true off-diagonal zeroes are allowed.
        a[[0, 0]] = C::new(f64::MIN_POSITIVE, 0.);
        b[[0, 0]] = C::new(0.5, 0.);
        a[[0, 1]] = C::default();
        checked_velocity_product_into(a.view(), b.view(), &mut out).unwrap();
        assert_eq!(out, &a * &b.t());
        assert!(out[[0, 0]].re.is_subnormal());
        for (l, r) in [
            (C::new(1e-200, 1.), C::new(1e-200, 1.)), // lost term hidden in a normal sum
            (C::new(f64::MIN_POSITIVE, 0.), C::new(0.5, 0.)),
            (
                C::new(f64::MIN_POSITIVE, f64::MIN_POSITIVE),
                C::new(1., 1.0f64.next_up()),
            ),
            (C::new(f64::MAX, 0.), C::new(2., 0.)),
            (C::new(1., f64::NAN), C::new(0., 1.)),
        ] {
            a[[0, 1]] = l;
            b[[1, 0]] = r;
            assert!(
                matches!(checked_velocity_product_into(a.view(), b.view(), &mut out),
                Err(TbError::InvalidResponseParameter { parameter: "velocity_kernel", message })
                if message.contains("(0, 1)"))
            );
        }
    }
}
