//! Finite-order, zero-mean van Vleck recursion for an input harmonic cutoff.
//!
//! Unlike the optimized low-order kernel, H_m is zero outside the supplied
//! input window. Generated harmonics are NOT truncated to that window.
//! In the repository's exp(-im theta) convention the inverse of -i d/dtheta
//! is -1/m. With dimensionless input H/W, the recurrence reads
//!
//! E - i dS/dtheta = H/W + [S, H/W + E]/2
//!                    + sum_{j>=1} c_{2j} ad_S^{2j}(H/W - E).
//!
//! Arrays indexed by n hold inverse-frequency order n for E and degree n for
//! S; E_n has degree n+1 in H/W. T[r,n] caches the coefficient of
//! ad_S^r(H/W-E). This avoids enumerating ordered compositions repeatedly.

use super::{C, KSPACE_MEMORY_HARD_LIMIT};
use crate::error::{Result, TbError};
use ndarray::linalg::general_mat_mul;
use ndarray::{Array2, Array3, ArrayView3, ArrayView4, ArrayViewMut3, Axis, Slice, Zip};
use rayon::prelude::*;

/// Scalar layout shared by the public preflight and each worker's scratch.
/// No order-specific formula table or arbitrary maximum expansion order.
pub(super) struct Plan {
    order: usize,
    h: usize,
    pub(super) scratch_blocks: u128,
    coefficients: Vec<f64>,
}

impl Plan {
    pub(super) fn new(order: usize, h: isize, nsta: usize) -> Result<Self> {
        let invalid =
            || TbError::Other("recursive Floquet order or harmonic range is too large".into());
        let h = usize::try_from(h).map_err(|_| invalid())?;
        let degree = order.checked_add(1).ok_or_else(invalid)?;
        let max_h = degree.checked_mul(h).ok_or_else(invalid)?;
        max_h
            .checked_mul(2)
            .and_then(|x| x.checked_add(1))
            .filter(|&x| x <= isize::MAX as usize)
            .ok_or_else(invalid)?;
        // Grid/support helpers also use a signed degree and twice the degree.
        degree
            .checked_mul(2)
            .filter(|&x| x <= isize::MAX as usize)
            .ok_or_else(invalid)?;
        let n = order as u128;
        let h128 = h as u128;
        // S_1..S_N: sum (2kh+1).
        let generators = h128
            .saturating_mul(n)
            .saturating_mul(n + 1)
            .saturating_add(n);
        // T[r,n], 1<=r<=n<=N: sum n * (2(n+1)h+1).
        let nested = h128
            .saturating_mul(2)
            .saturating_mul(n)
            .saturating_mul(n + 1)
            .saturating_mul(n + 2)
            / 3
            + n.saturating_mul(n + 1) / 2;
        let slots = 2 * max_h as u128 + 1;
        // Dimensionless H, E_0..E_N, Phi, a convolution sum, two GEMM products.
        let scratch_blocks = generators
            .saturating_add(nested)
            .saturating_add(2 * h128 + 1)
            .saturating_add(n + 1)
            .saturating_add(2 * slots)
            .saturating_add(2);
        // Include Array headers and vector metadata conservatively as matrix blocks.
        let headers = n.saturating_mul(n + 1) / 2 + 4 * n + 8;
        let matrix_bytes = (nsta as u128)
            .saturating_mul(nsta as u128)
            .saturating_mul(size_of::<C>() as u128);
        let bytes = scratch_blocks
            .saturating_mul(matrix_bytes)
            .saturating_add(headers.saturating_mul(256));
        if bytes > KSPACE_MEMORY_HARD_LIMIT.min(isize::MAX as u128) {
            return Err(TbError::Other(
                "recursive Floquet scratch exceeds the memory budget; reduce order or harmonic_max"
                    .into(),
            ));
        }
        let scratch_blocks = scratch_blocks
            .saturating_add(headers.saturating_mul(256).div_ceil(matrix_bytes.max(1)));
        let coefficients = bernoulli_coefficients(order)?;
        Ok(Self {
            order,
            h,
            scratch_blocks,
            coefficients,
        })
    }

    pub(super) fn assemble(
        &self,
        harmonics: ArrayView4<'_, C>,
        omega: f64,
        mut out: ArrayViewMut3<'_, C>,
    ) -> Result<()> {
        let (slots, points, rows, cols) = harmonics.dim();
        if slots != 2 * self.h + 1 || rows != cols || out.dim() != (points, rows, cols) {
            return Err(TbError::Other(
                "recursive Floquet harmonic/output shape mismatch".into(),
            ));
        }
        if !omega.is_finite() || omega == 0.0 {
            return Err(TbError::Other(
                "recursive Floquet requires finite nonzero omega0_ev".into(),
            ));
        }
        // Chunking reuses the complete table across points, without retaining
        // one table per point. Netlib products stay serial as in the old kernel.
        if cfg!(any(feature = "netlib-static", feature = "netlib-system")) {
            let mut scratch = Scratch::new(self, rows);
            for (point, mut target) in out.outer_iter_mut().enumerate() {
                scratch.solve(
                    self,
                    harmonics.index_axis(Axis(1), point),
                    omega,
                    &mut target,
                )?;
            }
        } else {
            let chunk_len = points
                .div_ceil(rayon::current_num_threads().saturating_mul(4))
                .max(1);
            out.axis_chunks_iter_mut(Axis(0), chunk_len)
                .into_par_iter()
                .enumerate()
                .try_for_each(|(chunk, mut targets)| -> Result<()> {
                    let mut scratch = Scratch::new(self, rows);
                    for (offset, mut target) in targets.outer_iter_mut().enumerate() {
                        let point = chunk * chunk_len + offset;
                        scratch.solve(
                            self,
                            harmonics.index_axis(Axis(1), point),
                            omega,
                            &mut target,
                        )?;
                    }
                    Ok(())
                })?;
        }
        Ok(())
    }
}

/// c_{2j}=B_{2j}/(2j)! from the Riccati equation for x/2 coth(x/2).
/// All summands have the same sign: unlike factorial/Bernoulli generation,
/// this recurrence has neither huge intermediates nor alternating cancellation.
fn bernoulli_coefficients(order: usize) -> Result<Vec<f64>> {
    let mut c = vec![0.0; order + 1];
    if order >= 2 {
        c[2] = 1.0 / 12.0;
    }
    for n in (4..=order).step_by(2) {
        let sum: f64 = (2..n).step_by(2).map(|k| c[k] * c[n - k]).sum();
        c[n] = -sum / (n + 1) as f64;
        if !c[n].is_normal() {
            return Err(TbError::Other("recursive Floquet Bernoulli coefficient exceeds the supported floating-point range; lower order".into()));
        }
    }
    Ok(c)
}

struct Scratch {
    input: Array3<C>,
    generators: Vec<Array3<C>>,
    effective: Vec<Array2<C>>,
    nested: Vec<Vec<Array3<C>>>,
    phi: Array3<C>,
    work: Array3<C>,
    products: [Array2<C>; 2],
}

impl Scratch {
    fn new(plan: &Plan, d: usize) -> Self {
        let harmonic = |degree: usize| Array3::zeros((2 * degree * plan.h + 1, d, d));
        Self {
            input: harmonic(1),
            generators: (1..=plan.order).map(harmonic).collect(),
            effective: (0..=plan.order).map(|_| Array2::zeros((d, d))).collect(),
            nested: (1..=plan.order)
                .map(|n| (1..=n).map(|_| harmonic(n + 1)).collect())
                .collect(),
            phi: harmonic(plan.order + 1),
            work: harmonic(plan.order + 1),
            products: [Array2::zeros((d, d)), Array2::zeros((d, d))],
        }
    }

    fn solve(
        &mut self,
        plan: &Plan,
        harmonics: ArrayView3<'_, C>,
        omega: f64,
        out: &mut ndarray::ArrayViewMut2<'_, C>,
    ) -> Result<()> {
        let zero = C::new(0.0, 0.0);
        out.fill(zero);
        // Divide components separately: complex division's squared denominator
        // can overflow even when the dimensionless components are representable.
        Zip::from(&mut self.input)
            .and(harmonics)
            .for_each(|dst, &z| {
                *dst = C::new(z.re / omega, z.im / omega);
            });
        if self.input.iter().zip(harmonics.iter()).any(|(a, b)| {
            !a.re.is_finite()
                || !a.im.is_finite()
                || (b.re != 0.0 && !a.re.is_normal())
                || (b.im != 0.0 && !a.im.is_normal())
        }) {
            return Err(TbError::Other(
                "recursive Floquet H/omega normalization is outside the representable range".into(),
            ));
        }
        self.effective[0].assign(&self.input.index_axis(Axis(0), plan.h));
        self.input.index_axis_mut(Axis(0), plan.h).fill(zero); // V/W
        if plan.order == 0 {
            return Ok(());
        }
        self.generators[0].assign(&self.input);
        inverse_derivative(self.generators[0].view_mut())?;
        let radius = (plan.order + 1) * plan.h;
        for n in 1..=plan.order {
            let width = (n + 1) * plan.h;
            let range = Slice::from(radius - width..=radius + width);
            let mut phi = self.phi.slice_axis_mut(Axis(0), range);
            let mut work = self.work.slice_axis_mut(Axis(0), range);
            phi.fill(zero);
            work.fill(zero);
            let (prior, current) = self.nested.split_at_mut(n - 1);
            let current = &mut current[0];
            let t1 = &mut current[0];
            t1.fill(zero);
            add_commutator(
                self.generators[n - 1].view(),
                self.input.view(),
                t1.view_mut(),
                1.0,
                &mut self.products,
            )?;
            for (dst, &z) in phi.iter_mut().zip(t1.iter()) {
                *dst = checked_scale(z, 0.5)?;
            }
            // R = sum_{a=1}^{n-1} [S_a,E_{n-a}]. Compute once, use twice.
            for a in 1..n {
                add_commutator(
                    self.generators[a - 1].view(),
                    self.effective[n - a].view().insert_axis(Axis(0)),
                    work.view_mut(),
                    1.0,
                    &mut self.products,
                )?;
            }
            t1.scaled_add(C::new(-1.0, 0.0), &work);
            for (dst, &z) in phi.iter_mut().zip(work.iter()) {
                *dst += checked_scale(z, 0.5)?;
            }
            add_commutator(
                self.generators[n - 1].view(),
                self.effective[0].view().insert_axis(Axis(0)),
                phi.view_mut(),
                1.0,
                &mut self.products,
            )?;
            for r in 2..=n {
                let target = &mut current[r - 1];
                target.fill(zero);
                for a in 1..=n - r + 1 {
                    add_commutator(
                        self.generators[a - 1].view(),
                        prior[n - a - 1][r - 2].view(),
                        target.view_mut(),
                        1.0,
                        &mut self.products,
                    )?;
                }
                if r % 2 == 0 {
                    for (dst, &z) in phi.iter_mut().zip(target.iter()) {
                        *dst += checked_scale(z, plan.coefficients[r])?;
                    }
                }
            }
            if phi
                .iter()
                .chain(current.iter().flat_map(|x| x.iter()))
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
            {
                return Err(TbError::Other(format!(
                    "recursive Floquet order {n} produced non-finite coefficients; lower order or increase omega0_ev"
                )));
            }
            self.effective[n].assign(&phi.index_axis(Axis(0), width));
            // Restore units per coefficient, retaining the unrounded baseline
            // in real space rather than sending H_0 through the spatial FFT.
            for (dst, &z) in out.iter_mut().zip(self.effective[n].iter()) {
                *dst += checked_scale(z, omega)?;
            }
            if n < plan.order {
                self.generators[n].assign(&phi);
                inverse_derivative(self.generators[n].view_mut())?;
            }
        }
        if out.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
            return Err(TbError::Other(
                "recursive Floquet correction exceeds the representable range".into(),
            ));
        }
        Ok(())
    }
}

// Deliberately reject subnormal/underflowed intermediates: restoring W later
// can amplify a lost term into a representable answer. This is a conservative
// arithmetic-domain check, not a conditioning/error bound or a rescaling retry.
fn checked_scale(z: C, factor: f64) -> Result<C> {
    let result = C::new(z.re * factor, z.im * factor);
    if [(z.re, result.re), (z.im, result.im)]
        .into_iter()
        .any(|(before, after)| {
            !after.is_finite() || (before != 0.0 && factor != 0.0 && !after.is_normal())
        })
    {
        return Err(TbError::Other(
            "recursive Floquet scaling is outside the normal f64 range; rescale the problem or lower the order".into(),
        ));
    }
    Ok(result)
}

fn inverse_derivative(mut series: ArrayViewMut3<'_, C>) -> Result<()> {
    let radius = (series.shape()[0] / 2) as isize;
    for (slot, mut block) in series.outer_iter_mut().enumerate() {
        let m = slot as isize - radius;
        if m == 0 {
            block.fill(C::new(0.0, 0.0));
        } else {
            for z in &mut block {
                *z = checked_scale(*z, -1.0 / m as f64)?;
            }
        }
    }
    Ok(())
}

/// Full linear harmonic convolution, not a circular/truncated convolution.
fn add_commutator(
    left: ArrayView3<'_, C>,
    right: ArrayView3<'_, C>,
    mut out: ArrayViewMut3<'_, C>,
    weight: f64,
    products: &mut [Array2<C>; 2],
) -> Result<()> {
    let shift = out.shape()[0] / 2 - left.shape()[0] / 2 - right.shape()[0] / 2;
    let zero = C::new(0.0, 0.0);
    let one = C::new(1.0, 0.0);
    let [forward, backward] = products;
    for (i, a) in left.outer_iter().enumerate() {
        if a.iter().all(|&z| z == zero) {
            continue;
        }
        let a_min = a
            .iter()
            .flat_map(|z| [z.re.abs(), z.im.abs()])
            .filter(|&v| v != 0.0)
            .fold(f64::INFINITY, f64::min);
        for (j, b) in right.outer_iter().enumerate() {
            if b.iter().all(|&z| z == zero) || a == b {
                continue;
            }
            // Check the actual operands, including cancellation-generated small
            // components. This bound can reject products involving structural
            // zeros unnecessarily, but never knowingly feeds underflowing real
            // scalar products to GEMM. Overflow is caught after the contraction.
            let b_min = b
                .iter()
                .flat_map(|z| [z.re.abs(), z.im.abs()])
                .filter(|&v| v != 0.0)
                .fold(f64::INFINITY, f64::min);
            if !(a_min * b_min).is_normal() {
                return Err(TbError::Other(
                    "recursive Floquet matrix products exceed the normal f64 range; rescale the problem or lower the order".into(),
                ));
            }
            general_mat_mul(one, &a, &b, zero, forward);
            general_mat_mul(one, &b, &a, zero, backward);
            let mut dst = out.index_axis_mut(Axis(0), i + j + shift);
            for ((dst, &ab), &ba) in dst.iter_mut().zip(forward.iter()).zip(backward.iter()) {
                *dst += checked_scale(ab - ba, weight)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "recursive_checks.rs"]
mod checks;

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array4, array};

    #[test]
    fn normalized_bernoulli_coefficients_and_preflight() {
        let c = bernoulli_coefficients(12).unwrap();
        for (n, expected) in [
            (2, 1.0 / 12.0),
            (4, -1.0 / 720.0),
            (6, 1.0 / 30240.0),
            (8, -1.0 / 1209600.0),
            (10, 1.0 / 47900160.0),
            (12, -691.0 / 1307674368000.0),
        ] {
            assert!((c[n] / expected - 1.0).abs() < 2e-15, "{n}: {}", c[n]);
        }
        assert!(Plan::new(usize::MAX, 1, 2).is_err());
        assert!(Plan::new(5, isize::MAX, 2).is_err());
        assert!(Plan::new(10_000, 2, 100).is_err());
        assert!(Plan::new(5, -1, 2).is_err());
    }

    #[test]
    fn recursive_extreme_intermediates_fail_instead_of_losing_corrections() {
        let plan = Plan::new(1, 1, 2).unwrap();
        let mut h = Array4::zeros((3, 1, 2, 2));
        h[[0, 0, 1, 0]] = C::new(1.0, 0.0);
        h[[2, 0, 0, 1]] = C::new(1.0, 0.0);
        let mut out = Array3::zeros((1, 2, 2));
        // The exact first corrections ±1/W are normal f64, but the H/W
        // products underflow/overflow. We must reject, not return zero/NaN.
        for omega in [1e200, 1e-200] {
            assert!(plan.assemble(h.view(), omega, out.view_mut()).is_err());
        }
        h.mapv_inplace(|z| z * 1e-200);
        assert!(plan.assemble(h.view(), 1e200, out.view_mut()).is_err());
        assert!(checked_scale(C::new(1e-300, 0.0), 1e-100).is_err());
        assert!(checked_scale(C::new(1e-300, 0.0), 1e-10).is_err());
        assert!(checked_scale(C::new(0.0, 0.0), 1e300).is_ok());
        // Two individually lost subnormal contributions can have a nonzero
        // sum. Reject this domain rather than silently returning that zero.
        let tiny = f64::from_bits(1);
        let mut h = Array4::zeros((7, 1, 2, 2));
        h[[3, 0, 0, 0]] = C::new(tiny, 0.0);
        h[[3, 0, 1, 1]] = C::new(-tiny, 0.0);
        h[[6, 0, 0, 1]] = C::new(tiny, 0.0);
        h[[0, 0, 1, 0]] = C::new(tiny, 0.0);
        assert!(
            Plan::new(2, 3, 2)
                .unwrap()
                .assemble(h.view(), tiny, out.view_mut())
                .is_err()
        );
    }

    #[test]
    fn rotating_two_level_reproduces_coefficients_through_seventh_order() {
        let omega = 8.0;
        let mut harmonics = Array4::zeros((3, 1, 2, 2));
        // H_-1 = sigma_- and H_+1 = sigma_+: repo's first term is -sigma_z/W.
        harmonics[[0, 0, 1, 0]] = C::new(1.0, 0.0);
        harmonics[[2, 0, 0, 1]] = C::new(1.0, 0.0);
        let mut previous = Array3::zeros((1, 2, 2));
        for n in 1_i32..=7 {
            let mut out = Array3::zeros((1, 2, 2));
            Plan::new(n as usize, 1, 2)
                .unwrap()
                .assemble(harmonics.view(), omega, out.view_mut())
                .unwrap();
            let coefficient = (&out - &previous).mapv(|z| z * omega.powi(n));
            let z = match n {
                1 => -1.0,
                3 => 1.0,
                5 => -2.0,
                7 => 5.0,
                _ => 0.0,
            };
            let expected = array![
                [C::new(z, 0.0), C::new(0.0, 0.0)],
                [C::new(0.0, 0.0), C::new(-z, 0.0)]
            ];
            for (a, b) in coefficient
                .index_axis(Axis(0), 0)
                .iter()
                .zip(expected.iter())
            {
                assert!((*a - *b).norm() < 2e-9, "order {n}: {coefficient:?}");
            }
            previous = out;
        }
    }
}
