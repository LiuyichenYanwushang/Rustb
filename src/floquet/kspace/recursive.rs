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
        // Only n<N is cached. Even T[r,N-1] has no later consumer: its
        // contribution to Phi_(N-1) is evaluated in the reusable work buffer.
        let k = n.saturating_sub(1);
        let nested = (h128
            .saturating_mul(2)
            .saturating_mul(k)
            .saturating_mul(k + 1)
            .saturating_mul(k + 2)
            / 3
            + k.saturating_mul(k + 1) / 2)
            .saturating_sub((k / 2).saturating_mul(2 * (k + 1) * h128 + 1));
        let ranged_blocks = generators
            .saturating_add(nested)
            .saturating_add(2 * h128 + 1)
            .saturating_add(n.max(1));
        // Phi_n is built directly in S_(n+1). Only one terminal mean remains.
        let scratch_blocks = ranged_blocks
            .saturating_add(2 * n * h128 + 1)
            .saturating_add(3);
        let range_bytes = ranged_blocks.saturating_mul(size_of::<f64>() as u128);
        // Include Array headers and vector metadata conservatively as matrix blocks.
        let headers = n.saturating_mul(n + 1) / 2 + 4 * n + 8;
        let matrix_bytes = (nsta as u128)
            .saturating_mul(nsta as u128)
            .saturating_mul(size_of::<C>() as u128);
        let bytes = scratch_blocks
            .saturating_mul(matrix_bytes)
            .saturating_add(range_bytes)
            .saturating_add(headers.saturating_mul(256));
        if bytes > KSPACE_MEMORY_HARD_LIMIT.min(isize::MAX as u128) {
            return Err(TbError::Other(
                "recursive Floquet scratch exceeds the memory budget; reduce order or harmonic_max"
                    .into(),
            ));
        }
        let scratch_blocks = scratch_blocks.saturating_add(
            range_bytes
                .saturating_add(headers.saturating_mul(256))
                .div_ceil(matrix_bytes.max(1)),
        );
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
        if cfg!(any(feature = "netlib-static", feature = "netlib-system"))
            || rayon::current_num_threads() == 1
        {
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

// A coefficient is immutable while consumed by convolutions. Cache its minimum
// nonzero component once after construction, instead of rescanning every pair.
struct Series {
    data: Array3<C>,
    minimum: Vec<f64>, // zero means the whole matrix block is exactly zero
}

impl Series {
    fn new(radius: usize, d: usize) -> Self {
        Self {
            data: Array3::zeros((2 * radius + 1, d, d)),
            minimum: vec![0.0; 2 * radius + 1],
        }
    }

    fn refresh(&mut self) -> Result<()> {
        for (minimum, block) in self.minimum.iter_mut().zip(self.data.outer_iter()) {
            let mut value = f64::INFINITY;
            for z in block {
                for x in [z.re, z.im] {
                    if !x.is_finite() {
                        return Err(TbError::Other(
                            "recursive Floquet produced a non-finite coefficient".into(),
                        ));
                    }
                    if x != 0.0 {
                        value = value.min(x.abs());
                    }
                }
            }
            *minimum = if value.is_infinite() { 0.0 } else { value };
        }
        Ok(())
    }
}

struct Scratch {
    input: Series,
    generators: Vec<Series>,
    effective: Vec<Series>,
    nested: Vec<Vec<Option<Series>>>,
    mean: Array3<C>,
    work: Array3<C>,
    products: [Array2<C>; 2],
}

impl Scratch {
    fn new(plan: &Plan, d: usize) -> Self {
        Self {
            input: Series::new(plan.h, d),
            generators: (1..=plan.order)
                .map(|n| Series::new(n * plan.h, d))
                .collect(),
            effective: (0..plan.order.max(1)).map(|_| Series::new(0, d)).collect(),
            nested: (1..plan.order)
                .map(|n| {
                    (1..=n)
                        .map(|r| {
                            (n + 1 < plan.order || r % 2 == 1)
                                .then(|| Series::new((n + 1) * plan.h, d))
                        })
                        .collect()
                })
                .collect(),
            mean: Array3::zeros((1, d, d)),
            work: Array3::zeros((2 * plan.order * plan.h + 1, d, d)),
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
        Zip::from(&mut self.input.data)
            .and(harmonics)
            .for_each(|dst, &z| {
                *dst = C::new(z.re / omega, z.im / omega);
            });
        if self.input.data.iter().zip(harmonics.iter()).any(|(a, b)| {
            !a.re.is_finite()
                || !a.im.is_finite()
                || (b.re != 0.0 && !a.re.is_normal())
                || (b.im != 0.0 && !a.im.is_normal())
        }) {
            return Err(TbError::Other(
                "recursive Floquet H/omega normalization is outside the representable range".into(),
            ));
        }
        // No tolerance-based projection of input: arbitrary complex coefficients
        // retain the generic path. Exact parity is propagated by paired updates.
        let paired = exact_hermitian_series(harmonics);
        self.effective[0]
            .data
            .index_axis_mut(Axis(0), 0)
            .assign(&self.input.data.index_axis(Axis(0), plan.h));
        self.effective[0].refresh()?;
        self.input.data.index_axis_mut(Axis(0), plan.h).fill(zero);
        self.input.refresh()?;
        if plan.order == 0 {
            return Ok(());
        }
        self.generators[0].data.assign(&self.input.data);
        inverse_derivative(self.generators[0].data.view_mut())?;
        self.generators[0].refresh()?;
        let radius = plan.order * plan.h;
        for n in 1..plan.order {
            let width = (n + 1) * plan.h;
            let range = Slice::from(radius - width..=radius + width);
            let mut work = self.work.slice_axis_mut(Axis(0), range);
            let (generators, next) = self.generators.split_at_mut(n);
            let next = &mut next[0];
            let mut phi = next.data.view_mut();
            let (prior, current) = self.nested.split_at_mut(n - 1);
            let current = &mut current[0];
            let t1 = current[0].as_mut().expect("T[1,n<N] has consumers");
            t1.data.fill(zero);
            if n == 1 {
                add_first_commutator(
                    &self.input,
                    t1.data.view_mut(),
                    1.0,
                    paired,
                    &mut self.products,
                )?;
            } else {
                add_commutator(
                    &generators[n - 1],
                    &self.input,
                    t1.data.view_mut(),
                    1.0,
                    paired,
                    &mut self.products,
                )?;
            }
            for (dst, &z) in phi.iter_mut().zip(t1.data.iter()) {
                *dst = checked_scale(z, 0.5)?;
            }
            work.fill(zero);
            for a in 1..n {
                add_commutator(
                    &generators[a - 1],
                    &self.effective[n - a],
                    work.view_mut(),
                    1.0,
                    paired,
                    &mut self.products,
                )?;
            }
            t1.data.scaled_add(C::new(-1.0, 0.0), &work);
            t1.refresh()?;
            for (dst, &z) in phi.iter_mut().zip(work.iter()) {
                *dst += checked_scale(z, 0.5)?;
            }
            add_commutator(
                &generators[n - 1],
                &self.effective[0],
                phi.view_mut(),
                1.0,
                paired,
                &mut self.products,
            )?;
            for r in 2..=n {
                let mut target = match &mut current[r - 1] {
                    Some(series) => series.data.view_mut(),
                    None => work.view_mut(),
                };
                target.fill(zero);
                for a in 1..=n - r + 1 {
                    let source = prior[n - a - 1][r - 2].as_ref().expect("live T dependency");
                    add_commutator(
                        &generators[a - 1],
                        source,
                        target.view_mut(),
                        1.0,
                        paired,
                        &mut self.products,
                    )?;
                }
                if r % 2 == 0 {
                    for (dst, &z) in phi.iter_mut().zip(target.iter()) {
                        *dst += checked_scale(z, plan.coefficients[r])?;
                    }
                }
                if let Some(series) = &mut current[r - 1] {
                    series.refresh()?;
                }
            }
            self.effective[n]
                .data
                .index_axis_mut(Axis(0), 0)
                .assign(&phi.index_axis(Axis(0), width));
            self.effective[n].refresh()?;
            for (dst, &z) in out.iter_mut().zip(self.effective[n].data.iter()) {
                *dst += checked_scale(z, omega)?;
            }
            inverse_derivative(next.data.view_mut())?;
            next.refresh()?;
        }
        // At the final order, P0[S_a,E_b]=[S_a,0,E_b]=0. No generator
        // follows, so neither nonzero Phi harmonics nor any final T row is live.
        self.mean.fill(zero);
        if plan.order == 1 {
            add_first_commutator(
                &self.input,
                self.mean.view_mut(),
                0.5,
                paired,
                &mut self.products,
            )?;
        } else {
            add_commutator(
                &self.generators[plan.order - 1],
                &self.input,
                self.mean.view_mut(),
                0.5,
                paired,
                &mut self.products,
            )?;
        }
        for r in (2..=plan.order).step_by(2) {
            for a in 1..=plan.order - r + 1 {
                let source = self.nested[plan.order - a - 1][r - 2]
                    .as_ref()
                    .expect("final even T uses a live odd predecessor");
                add_commutator(
                    &self.generators[a - 1],
                    source,
                    self.mean.view_mut(),
                    plan.coefficients[r],
                    paired,
                    &mut self.products,
                )?;
            }
        }
        for (dst, &z) in out.iter_mut().zip(self.mean.iter()) {
            *dst += checked_scale(z, omega)?;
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

fn exact_hermitian_series(series: ArrayView3<'_, C>) -> bool {
    let last = series.len_of(Axis(0)) - 1;
    series
        .indexed_iter()
        .all(|((m, i, j), &z)| z == series[[last - m, j, i]].conj())
}

// Generic linear convolution; a one-block output requests ONLY its mean.
// With verified input parity, S is anti-Hermitian and V/E/T are Hermitian.
// Hence the result obeys C_-q=C_q†. Only half the pairs need two GEMMs.
fn add_commutator(
    left: &Series,
    right: &Series,
    mut out: ArrayViewMut3<'_, C>,
    weight: f64,
    paired: bool,
    products: &mut [Array2<C>; 2],
) -> Result<()> {
    let ha = (left.minimum.len() / 2) as isize;
    let hb = (right.minimum.len() / 2) as isize;
    let mean_only = out.len_of(Axis(0)) == 1;
    for (i, &a_min) in left.minimum.iter().enumerate() {
        if a_min == 0.0 {
            continue;
        }
        let m = i as isize - ha;
        let (start, end) = if mean_only {
            let j = hb - m;
            if j < 0 || j >= right.minimum.len() as isize || (paired && m < 0) {
                continue;
            }
            (j as usize, j as usize + 1)
        } else {
            (
                (if paired { hb - m } else { 0 }).max(0) as usize,
                right.minimum.len(),
            )
        };
        for j in start..end {
            let b_min = right.minimum[j];
            let q = m + j as isize - hb;
            if b_min == 0.0 || (paired && q == 0 && m < 0) {
                continue;
            }
            add_product(
                left.data.index_axis(Axis(0), i),
                right.data.index_axis(Axis(0), j),
                a_min * b_min,
                out.view_mut(),
                q,
                weight,
                paired,
                q == 0 && m != 0,
                products,
            )?;
        }
    }
    Ok(())
}

// [S1,V]: combine (m,l) and (l,m) BEFORE matrix multiplication. S1_m=-V_m/m,
// so their joint weight is (m-l)/(m*l). This also works for generic input.
fn add_first_commutator(
    input: &Series,
    mut out: ArrayViewMut3<'_, C>,
    scale: f64,
    paired: bool,
    products: &mut [Array2<C>; 2],
) -> Result<()> {
    let h = (input.minimum.len() / 2) as isize;
    let mean_only = out.len_of(Axis(0)) == 1;
    for i in 0..input.minimum.len() {
        if input.minimum[i] == 0.0 {
            continue;
        }
        let m = i as isize - h;
        let (start, end) = if mean_only {
            let j = 2 * h - i as isize;
            if j <= i as isize {
                continue;
            }
            (j as usize, j as usize + 1)
        } else {
            (i + 1, input.minimum.len())
        };
        for j in start..end {
            if input.minimum[j] == 0.0 {
                continue;
            }
            let l = j as isize - h;
            let q = m + l;
            if paired && q < 0 {
                continue;
            }
            let weight = ((m - l) as f64 / m as f64 / l as f64) * scale;
            add_product(
                input.data.index_axis(Axis(0), i),
                input.data.index_axis(Axis(0), j),
                input.minimum[i] * input.minimum[j],
                out.view_mut(),
                q,
                weight,
                paired,
                false,
                products,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_product(
    a: ndarray::ArrayView2<'_, C>,
    b: ndarray::ArrayView2<'_, C>,
    minimum_product: f64,
    mut out: ArrayViewMut3<'_, C>,
    q: isize,
    weight: f64,
    paired: bool,
    pair_zero: bool,
    products: &mut [Array2<C>; 2],
) -> Result<()> {
    if a == b || a.iter().zip(b.iter()).all(|(x, y)| *x == -*y) {
        return Ok(());
    }
    // The same actual-operand guard as before, now using cached block minima.
    if !minimum_product.is_normal() {
        return Err(TbError::Other("recursive Floquet matrix products exceed the normal f64 range; rescale the problem or lower the order".into()));
    }
    let [forward, backward] = products;
    let zero = C::new(0.0, 0.0);
    let one = C::new(1.0, 0.0);
    general_mat_mul(one, &a, &b, zero, forward);
    general_mat_mul(one, &b, &a, zero, backward);
    let center = (out.len_of(Axis(0)) / 2) as isize;
    let slot = (center + q) as usize;
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            let mut z = checked_scale(forward[[i, j]] - backward[[i, j]], weight)?;
            if paired && q == 0 {
                let adj = checked_scale((forward[[j, i]] - backward[[j, i]]).conj(), weight)?;
                z = if pair_zero {
                    z + adj
                } else {
                    // The unordered first-order pair already includes its
                    // partner. Restore only generated roundoff, not the input.
                    C::new(z.re.midpoint(adj.re), z.im.midpoint(adj.im))
                };
            }
            out[[slot, i, j]] += z;
            if paired && q > 0 {
                out[[(center - q) as usize, j, i]] += z.conj();
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "recursive_checks.rs"]
mod checks;

#[cfg(test)]
#[path = "recursive_optimization_tests.rs"]
mod optimization_tests;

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
