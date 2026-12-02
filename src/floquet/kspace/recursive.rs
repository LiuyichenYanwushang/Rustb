//! Finite-order, zero-mean van Vleck recursion for an input harmonic cutoff.
//!
//! H_m is zero outside the supplied input window. Generated harmonics are
//! not truncated to that window.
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
use ndarray::{
    Array2, Array3, ArrayView2, ArrayView3, ArrayView4, ArrayViewMut3, ArrayViewMut4, Axis, Slice,
    Zip,
};
use rayon::prelude::*;

/// Scalar layout shared by the public preflight and each worker's scratch.
/// No order-specific formula table or arbitrary maximum expansion order.
pub(super) struct Plan {
    order: usize,
    h: usize,
    nsta: usize,
    pub(super) scratch_blocks: u128,
    // True only when the physical model's FFT constructs exactly paired blocks.
    pub(super) paired_fft: bool,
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
        let final_degree = n + 1;
        // A zero-orbital model allocates nothing but must not bypass the
        // absurd-order rejection below, so the scale is at least one state.
        let state = nsta.max(1) as u128;
        let matrix_bytes = state
            .saturating_mul(state)
            .saturating_mul(size_of::<C>() as u128);
        // Exact block accounting walks the orders, so reject an absurd order
        // first: the nested table alone holds at least (N-2)(N-1)/2 blocks.
        if n.saturating_sub(1)
            .saturating_mul(n.saturating_sub(2))
            .saturating_div(2)
            .saturating_mul(matrix_bytes)
            > KSPACE_MEMORY_HARD_LIMIT
        {
            return Err(TbError::Other(
                "recursive Floquet scratch exceeds the memory budget; reduce order or harmonic_max"
                    .into(),
            ));
        }
        // A degree-p intermediate can still reach the final zero harmonic
        // through at most final_degree - p further input factors, each moving
        // the harmonic index by at most h. Keep only that window: a generated
        // harmonic outside it can never return to P_0.
        let window = |degree: u128| -> u128 {
            h128.saturating_mul(degree.min(final_degree.saturating_sub(degree)))
        };
        // S_n has degree n; sum its window over 1..=N.
        let mut generators = 0u128;
        for degree in 1..=n {
            generators = generators.saturating_add(2 * window(degree) + 1);
        }
        // Only n<N is cached. Even T[r,N-1] has no later consumer: its
        // contribution to Phi_(N-1) is evaluated in the reusable work buffer.
        let mut nested = 0u128;
        for row in 1..n {
            let live = if row + 1 < n { row } else { row.div_ceil(2) };
            nested = nested.saturating_add(live.saturating_mul(2 * window(row + 1) + 1));
        }
        let active_blocks = generators
            .saturating_add(nested)
            .saturating_add(2 * h128 + 1)
            .saturating_add(n.max(1))
            .saturating_add(1);
        // Phi_n is built directly in S_(n+1), so the widest transient table is
        // the middle order. Only one terminal mean remains.
        let work_blocks = if n <= 1 {
            1
        } else {
            2 * h128.saturating_mul(n.div_ceil(2)) + 1
        };
        let scratch_blocks = active_blocks.saturating_add(work_blocks).saturating_add(2);
        let activity_bytes = active_blocks.saturating_mul(size_of::<bool>() as u128);
        // Include Array headers and vector metadata conservatively as matrix blocks.
        let headers = n.saturating_mul(n + 1) / 2 + 4 * n + 8;
        let bytes = scratch_blocks
            .saturating_mul(matrix_bytes)
            .saturating_add(activity_bytes)
            .saturating_add(headers.saturating_mul(256));
        if bytes > KSPACE_MEMORY_HARD_LIMIT.min(isize::MAX as u128) {
            return Err(TbError::Other(
                "recursive Floquet scratch exceeds the memory budget; reduce order or harmonic_max"
                    .into(),
            ));
        }
        let scratch_blocks = scratch_blocks.saturating_add(
            activity_bytes
                .saturating_add(headers.saturating_mul(256))
                .div_ceil(matrix_bytes.max(1)),
        );
        let coefficients = bernoulli_coefficients(order)?;
        Ok(Self {
            order,
            h,
            nsta,
            scratch_blocks,
            paired_fft: false,
            coefficients,
        })
    }

    pub(super) fn key(&self) -> (usize, isize) {
        (self.order, self.h as isize)
    }

    #[cfg(test)]
    fn assemble(
        &self,
        harmonics: ArrayView4<'_, C>,
        omega: f64,
        out: ArrayViewMut3<'_, C>,
    ) -> Result<()> {
        self.assemble_slab(harmonics, omega, out, &mut SlabScratch::default())
    }

    pub(super) fn assemble_slab(
        &self,
        harmonics: ArrayView4<'_, C>,
        omega: f64,
        out: ArrayViewMut3<'_, C>,
        table: &mut SlabScratch,
    ) -> Result<()> {
        self.assemble_recording(harmonics, omega, out, table, |_, _, _| {})
    }

    /// With one table, stay on the calling slice worker. Otherwise this is
    /// the *only* parallel stage: each task borrows consecutive k points of
    /// the same transformed harmonics and writes those points on every plane.
    pub(super) fn assemble_tiles(
        &self,
        mut harmonics: ArrayView4<'_, C>,
        omega: f64,
        keys: &[(usize, isize)],
        mut out: ArrayViewMut4<'_, C>,
        tables: &mut [SlabScratch],
    ) -> Result<()> {
        let run = |h: ArrayView4<'_, C>, dst: ArrayViewMut4<'_, C>, table: &mut SlabScratch| {
            if keys == [self.key()] && dst.len_of(Axis(0)) == 1 {
                self.assemble_slab(h, omega, dst.index_axis_move(Axis(0), 0), table)
            } else {
                self.assemble_prefix_slab(h, omega, keys, dst, table)
            }
        };
        if let [table] = tables {
            return run(harmonics, out, table);
        }
        let points = harmonics.len_of(Axis(1));
        let count = tables.len();
        if count == 0 || count > points || out.len_of(Axis(1)) != points {
            return Err(TbError::Other(
                "invalid recursive Floquet k-point partition".into(),
            ));
        }
        let mut tiles = Vec::with_capacity(count);
        for (i, table) in tables.iter_mut().enumerate() {
            let len = points / count + usize::from(i < points % count);
            let (h, next_h) = harmonics.split_at(Axis(1), len);
            let (dst, next_dst) = out.split_at(Axis(1), len);
            tiles.push((h, dst, table));
            (harmonics, out) = (next_h, next_dst);
        }
        // Keep the first failing k in a slice, not whichever task fails first.
        match tiles
            .into_par_iter()
            .find_map_first(|(h, dst, t)| run(h, dst, t).err())
        {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    /// One input polynomial, one solve per k. Write requested partial sums
    /// into the sweep's disjoint output planes, including repeated orders.
    pub(super) fn assemble_prefix_slab(
        &self,
        harmonics: ArrayView4<'_, C>,
        omega: f64,
        keys: &[(usize, isize)],
        out: ArrayViewMut4<'_, C>,
        table: &mut SlabScratch,
    ) -> Result<()> {
        let Some(peak) = keys.iter().position(|&key| key == self.key()) else {
            return Err(TbError::Other("missing highest Floquet sweep order".into()));
        };
        if keys.len() != out.len_of(Axis(0))
            || keys
                .iter()
                .any(|&(n, h)| n == 0 || n > self.order || h != self.h as isize)
        {
            return Err(TbError::Other("incompatible Floquet prefix outputs".into()));
        }
        // Use the highest-order plane as the running sum: no additional matrix
        // or per-point allocation, even when the output order is not sorted.
        let (mut left, rest) = out.split_at(Axis(0), peak);
        let (accumulator, mut right) = rest.split_at(Axis(0), 1);
        self.assemble_recording(
            harmonics,
            omega,
            accumulator.index_axis_move(Axis(0), 0),
            table,
            |point, n, sum| {
                for (i, &(wanted, _)) in keys.iter().enumerate() {
                    if wanted == n && i != peak {
                        let mut slab = if i < peak {
                            left.index_axis_mut(Axis(0), i)
                        } else {
                            right.index_axis_mut(Axis(0), i - peak - 1)
                        };
                        slab.index_axis_mut(Axis(0), point).assign(&sum);
                    }
                }
            },
        )
    }

    fn assemble_recording(
        &self,
        harmonics: ArrayView4<'_, C>,
        omega: f64,
        mut out: ArrayViewMut3<'_, C>,
        table: &mut SlabScratch,
        mut emit: impl FnMut(usize, usize, ArrayView2<'_, C>),
    ) -> Result<()> {
        let (slots, points, rows, cols) = harmonics.dim();
        if slots != 2 * self.h + 1 || rows != cols || out.dim() != (points, rows, cols) {
            return Err(TbError::Other(
                "recursive Floquet harmonic/output shape mismatch".into(),
            ));
        }
        if rows != self.nsta {
            return Err(TbError::Other(
                "recursive Floquet state count does not match the plan".into(),
            ));
        }
        if !omega.is_finite() || omega == 0.0 {
            return Err(TbError::Other(
                "recursive Floquet requires finite nonzero omega0_ev".into(),
            ));
        }
        if points == 0 {
            return Ok(());
        }
        // The caller owns this entire slice or k tile and its reusable table.
        // Never split the recurrence or reorder sums at a single point.
        let scratch = table.for_plan(self);
        for (point, mut target) in out.outer_iter_mut().enumerate() {
            scratch.solve_recording(
                self,
                harmonics.index_axis(Axis(1), point),
                omega,
                &mut target,
                |n, sum| emit(point, n, sum),
            )?;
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

// Cache only block activity to skip zero products. Dense blocks stop at their
// first nonzero entry; no component magnitudes or arithmetic ranges are scanned.
struct Series {
    data: Array3<C>,
    nonzero: Vec<bool>,
}

impl Series {
    fn new(radius: usize, d: usize) -> Self {
        Self {
            data: Array3::zeros((2 * radius + 1, d, d)),
            nonzero: vec![false; 2 * radius + 1],
        }
    }

    fn refresh(&mut self) {
        for (nonzero, block) in self.nonzero.iter_mut().zip(self.data.outer_iter()) {
            *nonzero = block.iter().any(|&z| z != C::new(0.0, 0.0));
        }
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

/// The slab owns its table. A sweep can change its shape between requests;
/// release the old one before allocating the next, as in the workspace budget.
#[derive(Default)]
pub(super) struct SlabScratch(Option<((usize, usize, usize), Scratch)>);

// Extra heap slots used only by the point scheduler: its table handles and
// the disjoint views queued by assemble_tiles. Matrix payloads are costed by Plan.
pub(super) const TILE_BYTES: u128 = (size_of::<SlabScratch>()
    + size_of::<(ArrayView4<'_, C>, ArrayViewMut4<'_, C>, &mut SlabScratch)>())
    as u128;

impl SlabScratch {
    fn for_plan(&mut self, plan: &Plan) -> &mut Scratch {
        let key = (plan.order, plan.h, plan.nsta);
        if self.0.as_ref().is_some_and(|(old, _)| *old != key) {
            self.0 = None;
        }
        &mut self
            .0
            .get_or_insert_with(|| (key, Scratch::new(plan, plan.nsta)))
            .1
    }
}

#[cfg(test)]
thread_local! {
    static SCRATCH_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Scratch {
    fn new(plan: &Plan, d: usize) -> Self {
        #[cfg(test)]
        SCRATCH_BUILDS.with(|count| count.set(count.get() + 1));
        let final_degree = plan.order + 1;
        // Match `Plan`'s pruned window: only harmonics that can still reach the
        // final zero harmonic are stored, so the dense generated range is never
        // allocated. Every retained contribution has an exact image here.
        let window =
            |degree: usize| -> usize { plan.h * degree.min(final_degree.saturating_sub(degree)) };
        let work_radius = if plan.order <= 1 {
            0
        } else {
            plan.h * plan.order.div_ceil(2)
        };
        Self {
            input: Series::new(plan.h, d),
            generators: (1..=plan.order)
                .map(|n| Series::new(window(n), d))
                .collect(),
            effective: (0..plan.order.max(1)).map(|_| Series::new(0, d)).collect(),
            nested: (1..plan.order)
                .map(|n| {
                    (1..=n)
                        .map(|r| {
                            (n + 1 < plan.order || r % 2 == 1)
                                .then(|| Series::new(window(n + 1), d))
                        })
                        .collect()
                })
                .collect(),
            mean: Array3::zeros((1, d, d)),
            work: Array3::zeros((2 * work_radius + 1, d, d)),
            products: [Array2::zeros((d, d)), Array2::zeros((d, d))],
        }
    }

    #[cfg(test)]
    fn solve(
        &mut self,
        plan: &Plan,
        harmonics: ArrayView3<'_, C>,
        omega: f64,
        out: &mut ndarray::ArrayViewMut2<'_, C>,
    ) -> Result<()> {
        self.solve_recording(plan, harmonics, omega, out, |_, _| {})
    }

    fn solve_recording(
        &mut self,
        plan: &Plan,
        harmonics: ArrayView3<'_, C>,
        omega: f64,
        out: &mut ndarray::ArrayViewMut2<'_, C>,
        mut emit: impl FnMut(usize, ArrayView2<'_, C>),
    ) -> Result<()> {
        let shift = self.solve_coefficients(plan, harmonics, omega)?;
        out.fill(C::new(0.0, 0.0));
        // The recurrence already needs every lower-order mean. Restore each
        // once, in ascending order; snapshots are corrections, without H_0.
        let means = self
            .effective
            .iter()
            .skip(1)
            .map(|e| &e.data)
            .chain(std::iter::once(&self.mean));
        for (i, mean) in means.take(plan.order).enumerate() {
            add_energy_mean(out, mean, omega, shift * (i + 2) as i32);
            emit(i + 1, out.view());
        }
        if out.iter().any(|z| !z.is_finite()) {
            return Err(TbError::Other(
                "recursive Floquet correction exceeds the representable range".into(),
            ));
        }
        Ok(())
    }

    fn solve_coefficients(
        &mut self,
        plan: &Plan,
        harmonics: ArrayView3<'_, C>,
        omega: f64,
    ) -> Result<i32> {
        let zero = C::new(0.0, 0.0);
        // Divide components separately: complex division's squared denominator
        // can overflow even when the dimensionless components are representable.
        let mut peak_bits = 0_u64;
        Zip::from(&mut self.input.data)
            .and(harmonics)
            .for_each(|dst, &z| {
                *dst = C::new(z.re / omega, z.im / omega);
                // Unsigned absolute-value bits order NaN and infinity above
                // every finite component, unlike a floating-point maximum.
                peak_bits = peak_bits
                    .max(dst.re.abs().to_bits())
                    .max(dst.im.abs().to_bits());
            });
        if !f64::from_bits(peak_bits).is_finite() {
            return Err(TbError::Other(
                "recursive Floquet H/omega normalization is outside the representable range".into(),
            ));
        }
        // Each order n is homogeneous of degree n+1. Move a common power of
        // two into H/W, then return W / gain^(n+1) times each computed mean.
        // Move the peak toward unity by at most half of W's exponent: the
        // lowest correction is quadratic, so a larger shift needlessly loses
        // headroom for weak harmonics. This choice is independent of order.
        let exponent = |bits: u64| {
            if bits < f64::MIN_POSITIVE.to_bits() {
                // A subnormal has value bits * 2^-1074 (zero sorts below all).
                63 - bits.leading_zeros() as i32 - 1074
            } else {
                (bits >> 52) as i32 - 1023
            }
        };
        let half_exp = exponent(omega.abs().to_bits()) / 2;
        let shift = (-exponent(peak_bits)).clamp(half_exp.min(0), half_exp.max(0));
        if let Some(first) = self.generators.first_mut() {
            if shift == 0 {
                first.data.assign(&self.input.data);
            } else {
                let unit = omega / 2.0_f64.powi(shift);
                Zip::from(&mut first.data)
                    .and(&mut self.input.data)
                    .and(harmonics)
                    .for_each(|dst, work, &z| {
                        // Go back to H, not (H/W)*gain: H/W can round to zero.
                        *work = C::new(z.re / unit, z.im / unit);
                        *dst = *work;
                    });
            }
            inverse_derivative(first.data.view_mut());
            first.refresh();
        }
        // Paired FFT slices satisfy parity by construction. Other input is
        // never projected: use adjoint reuse only when it is already exact.
        let paired = plan.paired_fft || exact_hermitian_series(harmonics);
        self.effective[0]
            .data
            .index_axis_mut(Axis(0), 0)
            .assign(&self.input.data.index_axis(Axis(0), plan.h));
        self.effective[0].refresh();
        self.input.data.index_axis_mut(Axis(0), plan.h).fill(zero);
        self.input.refresh();
        if plan.order == 0 {
            return Ok(shift);
        }
        let work_radius = if plan.order <= 1 {
            0
        } else {
            plan.h * plan.order.div_ceil(2)
        };
        for n in 1..plan.order {
            // Degree n+1 transient: same window as the stored S_(n+1).
            let width = plan.h * (n + 1).min(plan.order - n);
            let range = Slice::from(work_radius - width..=work_radius + width);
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
                );
            } else {
                add_commutator(
                    &generators[n - 1],
                    &self.input,
                    t1.data.view_mut(),
                    1.0,
                    paired,
                    &mut self.products,
                );
            }
            for (dst, &z) in phi.iter_mut().zip(t1.data.iter()) {
                *dst = z * 0.5;
            }
            // At n=1 the sum over 1 <= a < n is empty.
            if n > 1 {
                work.fill(zero);
                for a in 1..n {
                    add_commutator(
                        &generators[a - 1],
                        &self.effective[n - a],
                        work.view_mut(),
                        1.0,
                        paired,
                        &mut self.products,
                    );
                }
                t1.data.scaled_add(C::new(-1.0, 0.0), &work);
                for (dst, &z) in phi.iter_mut().zip(work.iter()) {
                    *dst += z * 0.5;
                }
            }
            t1.refresh();
            add_commutator(
                &generators[n - 1],
                &self.effective[0],
                phi.view_mut(),
                1.0,
                paired,
                &mut self.products,
            );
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
                    );
                }
                if r % 2 == 0 {
                    for (dst, &z) in phi.iter_mut().zip(target.iter()) {
                        *dst += z * plan.coefficients[r];
                    }
                }
                if let Some(series) = &mut current[r - 1] {
                    series.refresh();
                }
            }
            self.effective[n]
                .data
                .index_axis_mut(Axis(0), 0)
                .assign(&phi.index_axis(Axis(0), width));
            self.effective[n].refresh();
            if n + 1 < plan.order {
                inverse_derivative(next.data.view_mut());
            } else {
                // Only P0[S_N,V] would consume S_N. Since S_N,m=-Phi_m/m
                // and S_1,-m=V_-m/m, this mean equals P0[S_1,Phi]. Fold
                // every terminal term with left operand S_1 into one product
                // sum. The last generator slot now holds its Hermitian RHS
                // (for paired input), not S_N. S_1,0=0 discards its mean.
                phi.mapv_inplace(|z| z * 0.5);
                for r in (2..=plan.order).step_by(2) {
                    let source = current[r - 2].as_ref().expect("live odd T");
                    Zip::from(&mut phi).and(&source.data).for_each(|dst, &z| {
                        *dst += z * plan.coefficients[r];
                    });
                }
            }
            next.refresh();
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
            );
        } else {
            add_commutator(
                &self.generators[0],
                &self.generators[plan.order - 1],
                self.mean.view_mut(),
                1.0,
                paired,
                &mut self.products,
            );
        }
        for r in (2..=plan.order).step_by(2) {
            // a=1 is already in the combined right operand above.
            for a in 2..=plan.order - r + 1 {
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
                );
            }
        }
        Ok(shift)
    }
}

// ponytail: use ordinary f64 arithmetic inside the recurrence; intermediate
// underflow is not diagnosed. Rescale extreme inputs instead of adding hot-loop
// range scans; input normalization and the final correction remain finite-checked.
/// Add W * 2^(-shift) * mean without materializing an overflowing or
/// underflowing conversion factor. No intermediate matrix products are scaled.
fn add_energy_mean(
    out: &mut ndarray::ArrayViewMut2<'_, C>,
    mean: &Array3<C>,
    omega: f64,
    shift: i32,
) {
    // Bring even the smallest subnormal W into normal range before extracting
    // its exponent. The usual unshifted path keeps W untouched.
    let (factor, second, last) = if shift == 0 {
        (omega, 1.0, 1.0)
    } else {
        let (normal, bump) = if omega.is_subnormal() {
            (omega * 2.0_f64.powi(52), 52)
        } else {
            (omega, 0)
        };
        let exp = ((normal.abs().to_bits() >> 52) as i32) - 1023;
        let target = exp - bump - shift;
        let first = target.clamp(-1022, 1023);
        let second = (target - first).clamp(-1022, 1023);
        // Three normal factors span more than the entire f64 exponent range
        // in either direction, even starting from a minimum subnormal.
        let last = (target - first - second).clamp(-1022, 1023);
        (
            (normal / 2.0_f64.powi(exp)) * 2.0_f64.powi(first),
            2.0_f64.powi(second),
            2.0_f64.powi(last),
        )
    };
    if second == 1.0 {
        for (dst, &z) in out.iter_mut().zip(mean.iter()) {
            *dst += z * factor;
        }
    } else {
        for (dst, &z) in out.iter_mut().zip(mean.iter()) {
            // Apply the small exponent remainder first. The last multiply
            // does the rounding when conversion lands in the subnormal range.
            *dst += ((z * last) * second) * factor;
        }
    }
}

fn inverse_derivative(mut series: ArrayViewMut3<'_, C>) {
    let radius = (series.shape()[0] / 2) as isize;
    for (slot, mut block) in series.outer_iter_mut().enumerate() {
        let m = slot as isize - radius;
        if m == 0 {
            block.fill(C::new(0.0, 0.0));
        } else {
            let weight = -1.0 / m as f64;
            for z in &mut block {
                *z *= weight;
            }
        }
    }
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
) {
    let ha = (left.nonzero.len() / 2) as isize;
    let hb = (right.nonzero.len() / 2) as isize;
    let ho = (out.len_of(Axis(0)) / 2) as isize;
    let count = right.nonzero.len() as isize;
    let mean_only = out.len_of(Axis(0)) == 1;
    for (i, &active) in left.nonzero.iter().enumerate() {
        if !active {
            continue;
        }
        let m = i as isize - ha;
        let (start, end) = if mean_only {
            let j = hb - m;
            if j < 0 || j >= count || (paired && m < 0) {
                continue;
            }
            (j as usize, j as usize + 1)
        } else {
            (
                (if paired { hb - m } else { 0 }).max(0) as usize,
                right.nonzero.len(),
            )
        };
        // The target keeps a pruned window, so skip pairs whose sum leaves it
        // instead of computing a matrix product that cannot be stored.
        let low = (hb - ho - m).clamp(0, count) as usize;
        let high = (hb + ho - m + 1).clamp(0, count) as usize;
        let (start, end) = (start.max(low), end.min(high));
        if start >= end {
            continue;
        }
        for j in start..end {
            let q = m + j as isize - hb;
            if !right.nonzero[j] || (paired && q == 0 && m < 0) {
                continue;
            }
            add_product(
                left.data.index_axis(Axis(0), i),
                right.data.index_axis(Axis(0), j),
                out.view_mut(),
                q,
                weight,
                paired,
                q == 0 && m != 0,
                products,
            );
        }
    }
}

// [S1,V]: combine (m,l) and (l,m) BEFORE matrix multiplication. S1_m=-V_m/m,
// so their joint weight is (m-l)/(m*l). This also works for generic input.
fn add_first_commutator(
    input: &Series,
    mut out: ArrayViewMut3<'_, C>,
    scale: f64,
    paired: bool,
    products: &mut [Array2<C>; 2],
) {
    let h = (input.nonzero.len() / 2) as isize;
    let ho = (out.len_of(Axis(0)) / 2) as isize;
    let count = input.nonzero.len() as isize;
    let mean_only = out.len_of(Axis(0)) == 1;
    for i in 0..input.nonzero.len() {
        if !input.nonzero[i] {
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
            (i + 1, input.nonzero.len())
        };
        // Same pruned-window clamp as `add_commutator`; q = m + l = m + j - h.
        let low = (h - ho - m).clamp(0, count) as usize;
        let high = (h + ho - m + 1).clamp(0, count) as usize;
        let (start, end) = (start.max(low), end.min(high));
        if start >= end {
            continue;
        }
        for j in start..end {
            if !input.nonzero[j] {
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
                out.view_mut(),
                q,
                weight,
                paired,
                false,
                products,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn add_product(
    a: ndarray::ArrayView2<'_, C>,
    b: ndarray::ArrayView2<'_, C>,
    mut out: ArrayViewMut3<'_, C>,
    q: isize,
    weight: f64,
    paired: bool,
    pair_zero: bool,
    products: &mut [Array2<C>; 2],
) {
    if a == b || a.iter().zip(b.iter()).all(|(x, y)| *x == -*y) {
        return;
    }
    let [forward, backward] = products;
    let zero = C::new(0.0, 0.0);
    let one = C::new(1.0, 0.0);
    general_mat_mul(one, &a, &b, zero, forward);
    general_mat_mul(one, &b, &a, zero, backward);
    let center = (out.len_of(Axis(0)) / 2) as isize;
    let slot = (center + q) as usize;
    let n = a.nrows();
    // Hoist the pairing decision out of the element loops: the per-element
    // predicate is loop-invariant, and the split lets each pass run without an
    // inner branch. The paired passes still write one transposed slot, so treat
    // this as a small-channel win rather than a guaranteed vectorization.
    if paired && q > 0 {
        let neg = (center - q) as usize;
        for i in 0..n {
            for j in 0..n {
                let z = (forward[[i, j]] - backward[[i, j]]) * weight;
                out[[slot, i, j]] += z;
                out[[neg, j, i]] += z.conj();
            }
        }
    } else if paired && q == 0 {
        if pair_zero {
            for i in 0..n {
                for j in 0..n {
                    let z = (forward[[i, j]] - backward[[i, j]]) * weight;
                    let adj = (forward[[j, i]] - backward[[j, i]]).conj() * weight;
                    out[[slot, i, j]] += z + adj;
                }
            }
        } else {
            for i in 0..n {
                for j in 0..n {
                    let z = (forward[[i, j]] - backward[[i, j]]) * weight;
                    let adj = (forward[[j, i]] - backward[[j, i]]).conj() * weight;
                    // The unordered first-order pair already includes its
                    // partner. Restore only generated roundoff, not the input.
                    out[[slot, i, j]] += C::new(z.re.midpoint(adj.re), z.im.midpoint(adj.im));
                }
            }
        }
    } else {
        Zip::from(out.index_axis_mut(Axis(0), slot))
            .and(forward.view())
            .and(backward.view())
            .for_each(|dst, &ab, &ba| *dst += (ab - ba) * weight);
    }
}

#[cfg(test)]
#[path = "recursive_checks.rs"]
pub(super) mod checks;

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
        assert!(bernoulli_coefficients(1000).is_err());
    }

    #[test]
    fn recursive_boundary_validation_remains() {
        let mut h = Array4::zeros((3, 1, 2, 2));
        let mut out = Array3::zeros((1, 2, 2));
        for order in [0, 1] {
            let plan = Plan::new(order, 1, 2).unwrap();
            for omega in [0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(plan.assemble(h.view(), omega, out.view_mut()).is_err());
            }
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                for z in [C::new(bad, 0.0), C::new(0.0, bad)] {
                    h[[1, 0, 0, 0]] = z;
                    assert!(plan.assemble(h.view(), 1.0, out.view_mut()).is_err());
                }
            }
            h[[1, 0, 0, 0]] = C::new(1.0, 0.0);
            assert!(plan.assemble(h.view(), 1e-320, out.view_mut()).is_err());
            h.fill(C::new(0.0, 0.0));
            for shape in [(1, 1, 2, 2), (3, 1, 2, 3), (3, 2, 2, 2)] {
                assert!(
                    plan.assemble(Array4::zeros(shape).view(), 1.0, out.view_mut())
                        .is_err()
                );
            }
        }
    }

    #[test]
    fn point_tiles_report_the_first_bad_k_in_slice_order() {
        if cfg!(any(feature = "netlib-static", feature = "netlib-system")) {
            return; // Netlib is never scheduled across point tiles.
        }
        let plan = Plan::new(1, 1, 2).unwrap();
        let mut h = Array4::zeros((3, 7, 2, 2));
        let mut out = Array4::zeros((1, 7, 2, 2));
        // At k=1 normalization succeeds but the commutator overflows.
        // A later tile would fail for a different reason (non-finite input).
        h[[0, 1, 1, 0]] = C::new(1e200, 0.0);
        h[[2, 1, 0, 1]] = C::new(1e200, 0.0);
        h[[1, 4, 0, 0]].re = f64::INFINITY;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        pool.install(|| {
            for n in [1, 4] {
                let mut tables: Vec<_> = (0..n).map(|_| SlabScratch::default()).collect();
                let err = plan
                    .assemble_tiles(h.view(), 1.0, &[plan.key()], out.view_mut(), &mut tables)
                    .unwrap_err();
                assert!(err.to_string().contains("correction exceeds"), "{err}");
            }
        });
    }

    #[test]
    fn scratch_table_is_reused_within_the_owning_slab() {
        let mut table = SlabScratch::default();
        let plan = Plan::new(2, 1, 2).unwrap();
        let mut first_input = Array4::zeros((3, 1, 2, 2));
        first_input[[0, 0, 1, 0]] = C::new(0.3, 0.0);
        first_input[[2, 0, 0, 1]] = C::new(0.3, 0.0);
        let mut second_input = first_input.clone();
        second_input[[0, 0, 1, 0]] = C::new(0.5, 0.0);
        second_input[[2, 0, 0, 1]] = C::new(0.5, 0.0);
        let mut out = Array3::zeros((1, 2, 2));
        let mut again = Array3::zeros((1, 2, 2));
        SCRATCH_BUILDS.with(|count| count.set(0));
        plan.assemble_slab(first_input.view(), 1.0, out.view_mut(), &mut table)
            .unwrap();
        plan.assemble_slab(second_input.view(), 1.0, again.view_mut(), &mut table)
            .unwrap();
        assert_eq!(SCRATCH_BUILDS.with(|count| count.get()), 1);
        assert_ne!(out, again);
        Plan::new(3, 1, 2)
            .unwrap()
            .assemble_slab(second_input.view(), 1.0, again.view_mut(), &mut table)
            .unwrap();
        assert_eq!(SCRATCH_BUILDS.with(|count| count.get()), 2);
    }

    #[test]
    fn recursive_final_nonfinite_corrections_are_rejected() {
        let plan = Plan::new(1, 1, 2).unwrap();
        let mut h = Array4::zeros((3, 1, 2, 2));
        let mut out = Array3::zeros((1, 2, 2));
        // First overflow GEMM with finite H/W; then overflow only restoration
        // of W. Both the paired and generic paths reach the final output check.
        for (amplitude, omega) in [(1e200, 1.0), (8e307, 1e307)] {
            h[[0, 0, 1, 0]] = C::new(amplitude, 0.0);
            h[[2, 0, 0, 1]] = C::new(amplitude, 0.0);
            for imaginary_static in [0.0, 0.25] {
                h[[1, 0, 0, 0]] = C::new(0.0, imaginary_static);
                let error = plan.assemble(h.view(), omega, out.view_mut()).unwrap_err();
                assert!(error.to_string().contains("correction exceeds"), "{error}");
            }
        }
    }

    #[test]
    fn rotating_drive_retains_representable_corrections_at_extreme_frequencies() {
        let mut h = Array4::zeros((3, 1, 2, 2));
        let mut out = Array3::zeros((1, 2, 2));
        h[[0, 0, 1, 0]] = C::new(1.0, 0.0);
        h[[2, 0, 0, 1]] = C::new(1.0, 0.0);
        for order in [1, 2] {
            let plan = Plan::new(order, 1, 2).unwrap();
            // -Z/W, with no second-order contribution. Check both the terminal
            // mean and a lower-order correction when the energy unit changes.
            let huge = 2.0_f64.powi(1000);
            for omega in [
                1e-200,
                -1e-200,
                1e200,
                -1e200,
                huge,
                -huge,
                huge.recip(),
                -huge.recip(),
            ] {
                plan.assemble(h.view(), omega, out.view_mut()).unwrap();
                assert!((out[[0, 1, 1]] * omega - C::ONE).norm() < 2e-15);
                assert_eq!(out[[0, 0, 0]], -out[[0, 1, 1]]);
                assert_eq!(out[[0, 0, 1]], C::ZERO);
                assert_eq!(out[[0, 1, 0]], C::ZERO);
            }
        }
        let plan = Plan::new(1, 1, 2).unwrap();
        // Even the smallest W can have finite H/W and a normal first-order term.
        h[[0, 0, 1, 0]] = C::from(2.0_f64.powi(-51));
        h[[2, 0, 0, 1]] = h[[0, 0, 1, 0]];
        plan.assemble(h.view(), f64::from_bits(1), out.view_mut())
            .unwrap();
        assert_eq!(out[[0, 1, 1]], C::from(2.0_f64.powi(972)));
        // The true correction 1e-600 is below even the subnormal range.
        h[[0, 0, 1, 0]] = C::new(1e-200, 0.0);
        h[[2, 0, 0, 1]] = C::new(1e-200, 0.0);
        plan.assemble(h.view(), 1e200, out.view_mut()).unwrap();
        assert!(out.iter().all(|&z| z == C::ZERO));
        let tiny = 1e-310;
        h[[0, 0, 1, 0]] = C::new(tiny, 0.0);
        h[[2, 0, 0, 1]] = C::new(tiny, 0.0);
        plan.assemble(h.view(), tiny, out.view_mut()).unwrap();
        assert_eq!(out[[0, 0, 0]], C::new(-tiny, 0.0));
        assert_eq!(out[[0, 1, 1]], C::new(tiny, 0.0));

        // Normal input at m=±2 becomes subnormal under inverse differentiation;
        // the second-order recurrence still runs, with quadratic terms lost to zero.
        let mut h = Array4::zeros((5, 1, 2, 2));
        h[[2, 0, 0, 0]] = C::new(1.0, 0.0);
        h[[2, 0, 1, 1]] = C::new(-1.0, 0.0);
        h[[0, 0, 1, 0]] = C::new(f64::MIN_POSITIVE, 0.0);
        h[[4, 0, 0, 1]] = C::new(f64::MIN_POSITIVE, 0.0);
        Plan::new(2, 2, 2)
            .unwrap()
            .assemble(h.view(), 1.0, out.view_mut())
            .unwrap();
        assert!(out.iter().all(|&z| z == C::new(0.0, 0.0)));
    }

    #[test]
    fn restoring_a_subnormal_rounds_only_at_the_last_factor() {
        // W * 2² = 2^-1023. The mean times that factor is just above
        // half a minimum subnormal; prematurely rounding to a subnormal loses it.
        let x = 2.0_f64.powi(-52) * (1.0 + 2.0_f64.powi(-20));
        let mean = Array3::from_elem((1, 1, 1), C::new(x, -x));
        let mut out = Array2::zeros((1, 1));
        add_energy_mean(&mut out.view_mut(), &mean, f64::from_bits(1 << 49), -2);
        let tiny = f64::from_bits(1);
        assert_eq!(out[[0, 0]], C::new(tiny, -tiny));
    }

    #[test]
    fn commuting_spectator_preserves_the_weak_rotating_doublet() {
        let w = 2.0_f64.powi(-800);
        let mut h = Array4::zeros((5, 1, 3, 3));
        h[[1, 0, 1, 0]] = C::from(w);
        h[[3, 0, 0, 1]] = C::from(w);
        // An uncoupled third state at harmonic ±2 changes the peak |H/W|
        // by 700 binary exponents but contributes no first-order correction.
        for slot in [0, 4] {
            h[[slot, 0, 2, 2]] = C::from(2.0_f64.powi(-100));
        }
        let mut out = Array3::zeros((1, 3, 3));
        Plan::new(1, 2, 3)
            .unwrap()
            .assemble(h.view(), w, out.view_mut())
            .unwrap();
        assert_eq!(out[[0, 0, 0]], C::from(-w));
        assert_eq!(out[[0, 1, 1]], C::from(w));
        assert_eq!(out[[0, 2, 2]], C::ZERO);
    }

    #[test]
    fn cubic_pauli_drive_keeps_the_third_harmonic_at_extreme_energy_scales() {
        // H_{±1}=a X and H_{±3}=±i a Z give no lower terms and
        // K3/W³ = (8/3) a⁴/W³ Y. Neither a⁴ nor W³ need fit in f64.
        let plan = Plan::new(3, 3, 2).unwrap();
        let mut h = Array4::zeros((7, 1, 2, 2));
        let mut out = Array3::zeros((1, 2, 2));
        for (a, w, correction) in [
            (
                2.0_f64.powi(200),
                2.0_f64.powi(600),
                (8.0 / 3.0) * 2.0_f64.powi(-1000),
            ),
            (5e307, 1e308, 5e307 / 3.0),
            (f64::from_bits(3), f64::from_bits(3), f64::from_bits(8)),
        ] {
            for slot in [2, 4] {
                h[[slot, 0, 0, 1]] = C::new(a, 0.0);
                h[[slot, 0, 1, 0]] = C::new(a, 0.0);
            }
            for (slot, im) in [(0, -a), (6, a)] {
                h[[slot, 0, 0, 0]] = C::new(0.0, im);
                h[[slot, 0, 1, 1]] = C::new(0.0, -im);
            }
            for sign in [-1.0, 1.0] {
                plan.assemble(h.view(), sign * w, out.view_mut()).unwrap();
                assert!((out[[0, 1, 0]].im / correction - sign).abs() < 1e-14);
                assert_eq!(out[[0, 1, 0]].re, 0.0);
                assert_eq!(out[[0, 0, 1]], out[[0, 1, 0]].conj());
                assert_eq!(out[[0, 0, 0]], C::ZERO);
                assert_eq!(out[[0, 1, 1]], C::ZERO);
            }
        }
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
