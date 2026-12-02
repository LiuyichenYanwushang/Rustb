//! Streaming k-space evaluation of the Floquet effective Hamiltonian.
//!
//! A finite-order van Vleck polynomial can be evaluated independently at each
//! k point on a zero-aliasing spatial grid. The Bernoulli recurrence returns
//! the correction; the driven time average is added in real space.
//!
//! Stream the last resolved axis. Workers own either disjoint slices or, for
//! an underfilled pool, disjoint k ranges of one transformed slice. After the
//! pointwise assembly and in-slice inverse, a batched FFT along the last axis
//! completes the inverse before gathering R.

use super::*;
use ndarray::linalg::general_mat_mul;
use ndarray::{Array3, Array4, ArrayView3, ArrayViewMut3};
use num_complex::Complex;
use std::sync::OnceLock;

mod blocks;
mod grid;
mod recursive;
mod sweep;
mod transform;

use grid::KspaceGrid;

/// Complex scalar used throughout the Floquet kernels.
pub(super) type C = Complex<f64>;

// Bound the FFT working set. For sweep batches, also include the shared
// harmonic cache and the position array for the current callback model.
pub(super) const KSPACE_MEMORY_HARD_LIMIT: u128 = 64 * 1024 * 1024 * 1024;

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Model<SPIN, DIM, R> {
    fn effective_plan(&self, order: usize, h: isize) -> Result<recursive::Plan> {
        check_effective_harmonic_max(h)?;
        recursive::Plan::new(order, effective_cache_max(order, h), self.nsta())
    }

    pub(super) fn validate_effective_request(&self, order: usize, h: isize) -> Result<()> {
        self.effective_plan(order, h).map(drop)
    }

    fn workspace_for_cache(&self, bytes: u128, order: usize) -> Result<SweepWorkspace> {
        Ok(SweepWorkspace {
            requests: 1,
            cache_bytes: recursive_retained_bytes(
                bytes,
                self.hamR.nrows(),
                DIM,
                order,
                R::HAS_RMATRIX,
            )?,
            has_position: R::HAS_RMATRIX,
        })
    }

    /// A mode-resolved caller subtracts bare H from the driven mean *before*
    /// adding the recurrence's correction, to preserve small differences.
    pub(super) fn floquet_effective_blocks(
        &self,
        drive: &FloquetDrive,
        options: &FloquetEffectiveOptions,
        subtract_bare: bool,
    ) -> Result<(Array3<C>, Array2<isize>)> {
        if options.target_hamR.is_some() {
            return Err(TbError::Other(
                "the Floquet model determines its own support; target_hamR is unsupported".into(),
            ));
        }
        let has_ac = drive_has_ac_components(drive);
        let used_max = if has_ac {
            effective_cache_max(options.order, options.harmonic_max)
        } else {
            0
        };
        let bytes = validate_effective_cache_layout(used_max, self.hamR.nrows(), self.nsta())?;
        let plan = self.effective_plan(options.order, options.harmonic_max)?;
        self.workspace_for_cache(bytes as u128, options.order)?;
        let cache_start = std::time::Instant::now();
        let cache = self.effective_harmonics_for_window(drive, used_max, has_ac)?;
        if std::env::var("RUSTB_FLOQUET_STAGES").is_ok_and(|value| value != "0") {
            eprintln!(
                "harmonic cache built in {:.2}s",
                cache_start.elapsed().as_secs_f64()
            );
        }
        self.floquet_effective_blocks_kspace(drive, &cache, has_ac, subtract_bare, plan)
    }

    fn floquet_effective_blocks_kspace(
        &self,
        drive: &FloquetDrive,
        harmonic_cache: &FloquetHarmonicCache,
        has_time_dependence: bool,
        subtract_bare: bool,
        mut plan: recursive::Plan,
    ) -> Result<(Array3<C>, Array2<isize>)> {
        let (order, harmonic_max) = plan.key();
        let used_max = if has_time_dependence { harmonic_max } else { 0 };
        let budget = self.workspace_for_cache(
            harmonic_cache.blocks.len() as u128 * size_of::<C>() as u128,
            order,
        )?;
        self.validate_kspace_cache(harmonic_cache, used_max)?;
        let slots = (2 * used_max + 1) as usize;
        let nsta = self.nsta();
        let h0 = harmonic_cache.harmonic_blocks(0);
        let degree = if harmonic_max > 0 { order + 1 } else { 1 };
        let rows = self.sorted_effective_rows();
        // A window whose AC harmonics are zero carries no correction, even
        // when the inverse frequency is not representable. Still keep every
        // documented Minkowski layer, exactly zero outside the input rows.
        // Scalar harmonics also commute identically at every k.
        let has_corrections =
            nsta > 1 && first_active_harmonic(harmonic_cache, harmonic_max.min(used_max)).is_some();
        if !has_corrections {
            let support = if degree == 1 {
                self.hamR.select(Axis(0), &rows)
            } else {
                blocks::zero_padded_support::<DIM>(&self.hamR, degree, |rows| {
                    budget.check_static_support_growth(rows, nsta, DIM)
                })?
            };
            // Allocate directly in origin-first order. The input support need
            // not contain the origin; never grow or reorder the dense output.
            let origin = support.outer_iter().position(|r| r.iter().all(|&x| x == 0));
            let output_rows = support.nrows() + usize::from(origin.is_none());
            budget.check_static_output(output_rows, nsta, DIM)?;
            let mut ham = Array3::<C>::zeros((output_rows, nsta, nsta));
            let mut ham_r = Array2::zeros((output_rows, DIM));
            let mut inputs = rows.iter().copied().peekable();
            let mut next_row = 1;
            for (index, row) in support.outer_iter().enumerate() {
                let dst = if Some(index) == origin {
                    0
                } else {
                    let dst = next_row;
                    next_row += 1;
                    dst
                };
                ham_r.row_mut(dst).assign(&row);
                if let Some(ir) = inputs.next_if(|&ir| self.hamR.row(ir) == row) {
                    let mut target = ham.index_axis_mut(Axis(0), dst);
                    target.assign(&h0.index_axis(Axis(0), ir));
                    if subtract_bare {
                        target -= &self.ham.index_axis(Axis(0), ir);
                    }
                }
            }
            if inputs.next().is_some() {
                return Err(TbError::Other(
                    "the static Floquet support lost an input row".into(),
                ));
            }
            drop(support);
            enforce_real_space_hermiticity(&mut ham, &ham_r)?;
            return Ok((ham, ham_r));
        }
        plan.paired_fft =
            order == 2 && self.paired_order_two_fft(harmonic_cache, used_max, &rows)?;
        let grid = KspaceGrid::for_polynomial(&self.hamR, DIM, degree)?;
        let schedule =
            workspace_concurrency(&grid, slots, nsta, plan.scratch_blocks, Some(budget))?;
        let mut accumulator = self.effective_accumulator(order, harmonic_max)?;
        sweep::inverse_single(
            grid,
            harmonic_cache,
            plan,
            drive.omega0_ev,
            schedule,
            &mut accumulator,
        )?;
        self.finish_effective_correction(accumulator, &rows, h0, subtract_bare)
    }

    /// Visit prevalidated requests in input order using one driven harmonic cache.
    pub(super) fn floquet_effective_sweep_kspace(
        &self,
        drive: &FloquetDrive,
        cache: &FloquetHarmonicCache,
        has_ac: bool,
        requests: &[(usize, isize)],
        visit: impl FnMut((usize, isize), Model<SPIN, DIM, R>) -> Result<()>,
    ) -> Result<()> {
        sweep::visit_effective(self, drive, cache, has_ac, requests, visit)
    }

    fn validate_kspace_cache(&self, cache: &FloquetHarmonicCache, used_max: isize) -> Result<()> {
        let nsta = self.nsta();
        let n_r = self.hamR.nrows();
        validate_effective_cache_layout(used_max, n_r, nsta)?;
        if cache.harmonic_min > -used_max
            || cache.harmonic_max < used_max
            || cache.blocks.shape()[1..] != [n_r, nsta, nsta]
        {
            return Err(TbError::Other(
                "the Floquet harmonic cache does not cover the required harmonics and model rows"
                    .into(),
            ));
        }
        Ok(())
    }

    fn paired_order_two_fft(
        &self,
        cache: &FloquetHarmonicCache,
        h: isize,
        rows: &[usize],
    ) -> Result<bool> {
        // The position cache is paired by construction. In the scalar-link
        // cache, reversed rows on the sorted, validated support are −R.
        if R::HAS_RMATRIX {
            return Ok(true);
        }
        let mut exact = true;
        for (&ir, &jr) in rows
            .iter()
            .zip(rows.iter().rev())
            .take(rows.len().div_ceil(2))
        {
            exact &= self.floquet_hopping_pair_exact(ir, Some(jr))?;
        }
        if exact && (1..=h).any(|m| cache.harmonic_blocks(-m).iter().any(|z| !z.is_finite())) {
            return Err(TbError::Other(
                "non-finite recursive Floquet harmonic".into(),
            ));
        }
        Ok(exact)
    }

    fn sorted_effective_rows(&self) -> Vec<usize> {
        let mut rows: Vec<_> = (0..self.hamR.nrows()).collect();
        rows.sort_unstable_by(|&a, &b| self.hamR.row(a).iter().cmp(self.hamR.row(b).iter()));
        rows
    }

    fn effective_accumulator(&self, order: usize, h: isize) -> Result<blocks::DenseBlocks> {
        let (bounds, support) = blocks::effective_support(&self.hamR, DIM, h, order)?;
        blocks::DenseBlocks::new(bounds, support, self.nsta(), DIM)
    }

    fn finish_effective_correction(
        &self,
        mut accumulator: blocks::DenseBlocks,
        rows: &[usize],
        h0: ArrayView3<'_, C>,
        subtract_bare: bool,
    ) -> Result<(Array3<C>, Array2<isize>)> {
        let nsta = self.nsta();
        // H_0 is already in real space, so never take an FFT round trip for
        // the baseline. Add each aligned row to the canonical half.
        // Within a negation-closed sorted support the negative partner is at
        // the reversed index. Average both cached blocks just like order zero.
        for (&i_r, &j_r) in rows.iter().zip(rows.iter().rev()) {
            let row = self.hamR.row(i_r);
            let mut vector = [0; 3];
            for axis in 0..DIM {
                vector[axis] = row[axis];
            }
            let slot = accumulator.slot(&vector);
            if slot != blocks::NO_SLOT {
                let block = Array2::from_shape_fn((nsta, nsta), |(i, j)| {
                    let value = |r, i, j| {
                        let h = h0[[r, i, j]];
                        if subtract_bare {
                            h - self.ham[[r, i, j]]
                        } else {
                            h
                        }
                    };
                    let a = value(i_r, i, j);
                    let b = value(j_r, j, i).conj();
                    C::new(a.re.midpoint(b.re), a.im.midpoint(b.im))
                });
                accumulator.add_slot(slot, C::new(1.0, 0.0), block.view());
            }
        }
        finish_checked(accumulator)
    }
}

fn first_active_harmonic(cache: &FloquetHarmonicCache, limit: isize) -> Option<isize> {
    (1..=limit).find(|&n| {
        [n, -n].into_iter().any(|n| {
            cache
                .harmonic_blocks(n)
                .iter()
                .any(|z| *z != C::new(0.0, 0.0))
        })
    })
}

/// Sharing different orders changes the grid or the arithmetic grouping. Keep
/// individual solves for extreme scales: a larger grid can even miss a k point
/// where the original H(k)/W overflows. This is a conservative fast-path guard,
/// not an accuracy or convergence certificate and never a new input rejection.
fn prefix_roundoff_safe(cache: &FloquetHarmonicCache, h: isize, order: usize, omega: f64) -> bool {
    // Sum of block infinity norms bounds the input harmonic series at every k.
    // Include both signs, H_0 and the full position coupling; no extra matrix.
    let mut bound = 0.0;
    for m in -h..=h {
        for block in cache.harmonic_blocks(m).outer_iter() {
            let mut largest: f64 = 0.0;
            for row in block.rows() {
                let sum: f64 = row.iter().map(|z| z.re.abs() + z.im.abs()).sum();
                if !sum.is_finite() {
                    return false;
                }
                largest = largest.max(sum);
            }
            bound += largest;
        }
    }
    let w = omega.abs();
    // Leave a significand's worth of exponent headroom for FFT sums and unit
    // restoration. Avoid multiplying extreme norms just to select a fast path.
    let ordinary = f64::MIN_POSITIVE / f64::EPSILON..=f64::MAX * f64::EPSILON;
    if !ordinary.contains(&bound) || !ordinary.contains(&w) {
        return false;
    }
    let ratio_bits = bound.log2() - w.log2();
    // Each further commutator can amplify input roundoff by ~2||H||/|W|.
    // Reserve half the mantissa against that growth. Include the physical
    // energy in eV: even moderate H/W can turn noise in an exactly zero term
    // into a large absolute energy when restoring W. Screen underflow too.
    let gain = order as f64 * (1.0 + ratio_bits).max(0.0);
    bound.log2().max(0.0) + gain <= -0.5 * f64::EPSILON.log2()
        && (order as f64 + 1.0) * ratio_bits.min(0.0) >= ordinary.start().log2()
}

/// Evaluate AB + BA on the zero-aliasing quadratic grid. Both operands
/// use ham_r, with B = A† (the real-space adjoint reverses R). Returns the
/// exact doubled support, origin first, and blocks paired by adjunction.
/// Restore the original units by multiplying each block by the supplied
/// power of two **twice**, along with the derivative and frequency factors.
pub(super) fn kspace_anticommutator(
    a: ArrayView3<'_, C>,
    b: ArrayView3<'_, C>,
    ham_r: &Array2<isize>,
) -> Result<(Array3<C>, Array2<isize>, f64)> {
    let nsta = a.shape()[1];
    let shape = [ham_r.nrows(), nsta, nsta];
    if a.shape() != shape || b.shape() != shape {
        return Err(TbError::Other(
            "k-space anticommutator block shape mismatch".into(),
        ));
    }
    let largest = a
        .iter()
        .chain(b.iter())
        .map(|z| z.re.abs().max(z.im.abs()))
        .fold(0.0, f64::max);
    // Reserve headroom for the unnormalized sums, matrix contraction and
    // inverse transform before multiplying any two gradient blocks.
    let shift = (largest.log2().floor() as i32).saturating_sub(400).max(0);
    let restore = 2.0_f64.powi(shift);
    let input_factor = restore.recip();
    // Preserve the inputs and keep headroom for the quadratic products.
    // Even a lossless shift can erase a small-times-small term before its
    // units are restored. Conservatively require normal squares for every
    // nonzero component when the operands actually need a downshift.
    if shift != 0
        && a.iter().chain(b.iter()).any(|z| {
            [z.re, z.im].into_iter().any(|part| {
                let scaled = part * input_factor;
                part != 0.0 && (scaled * restore != part || !(scaled * scaled).is_normal())
            })
        })
    {
        return Err(TbError::Other(
            "the k-space anticommutator operands exceed the representable product range".into(),
        ));
    }
    let dim = ham_r.ncols();
    let grid = KspaceGrid::for_polynomial(ham_r, dim, 2)?;
    let concurrent_slabs = workspace_concurrency(&grid, 2, nsta, 0, None)?.slab_buffers();
    let (support_box, support) = blocks::quadratic_support(ham_r, dim)?;
    let mut accumulator = blocks::DenseBlocks::new(support_box, support, nsta, dim)?;
    inverse_polynomial(
        &grid,
        nsta,
        2,
        concurrent_slabs,
        &mut accumulator,
        |kz, scratch, mut assembled| {
            let (mut left, mut right) = scratch.split_at(Axis(0), 1);
            let mut left = left.index_axis_mut(Axis(0), 0);
            let mut right = right.index_axis_mut(Axis(0), 0);
            transform::forward_slice_into(a, &grid, kz, left.view_mut(), input_factor)?;
            transform::forward_slice_into(b, &grid, kz, right.view_mut(), input_factor)?;
            for ((a_k, b_k), mut target) in left
                .outer_iter()
                .zip(right.outer_iter())
                .zip(assembled.outer_iter_mut())
            {
                let one = C::new(1.0, 0.0);
                general_mat_mul(one, &a_k, &b_k, C::new(0.0, 0.0), &mut target);
                general_mat_mul(one, &b_k, &a_k, one, &mut target);
            }
            Ok(())
        },
    )?;
    let (blocks, rows) = finish_checked(accumulator)?;
    Ok((blocks, rows, restore))
}

/// Allocation-free preflight: sorting and the grid/support clone precede the
/// full static/FFT budget checks. Reserve them before constructing the cache.
/// The position remapping index and Bernoulli vector also remain live later.
pub(super) fn recursive_retained_bytes(
    cache_bytes: u128,
    input_rows: usize,
    dim: usize,
    order: usize,
    has_position: bool,
) -> Result<u128> {
    let coordinates = dim as u128 * size_of::<isize>() as u128;
    let input_metadata =
        (input_rows as u128).saturating_mul(coordinates + size_of::<usize>() as u128);
    let position_index = if has_position {
        (input_rows as u128)
            .saturating_mul(coordinates + 16 * size_of::<usize>() as u128)
            .saturating_add(1024)
    } else {
        0
    };
    let bytes = cache_bytes
        .saturating_add(input_metadata)
        .saturating_add(position_index)
        .saturating_add((order as u128 + 1) * size_of::<f64>() as u128);
    if bytes > kspace_memory_limit() {
        return Err(TbError::Other(
            "recursive Floquet input cache and indices exceed the memory budget".into(),
        ));
    }
    Ok(bytes)
}

/// Parallelize along one axis only: whole slices, or disjoint k ranges in one slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Schedule {
    Slabs(usize),
    Points(usize),
}

impl Schedule {
    fn slab_buffers(self) -> usize {
        match self {
            Self::Slabs(n) => n,
            Self::Points(_) => 1,
        }
    }
}

fn workspace_concurrency(
    grid: &KspaceGrid,
    slots: usize,
    nsta: usize,
    scratch_blocks: u128,
    sweep: Option<SweepWorkspace>,
) -> Result<Schedule> {
    let (schedule, one_slab_bytes) =
        workspace_schedule_limit(grid, slots, nsta, scratch_blocks, sweep);
    if let Some(schedule) = schedule {
        return Ok(schedule);
    }
    Err(TbError::Other(format!(
        "the k-space FFT exceeds the memory budget: needs about {:.1} GiB with one slab; reduce the support, harmonic cutoff, or order",
        one_slab_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    )))
}

#[derive(Clone, Copy)]
struct SweepWorkspace {
    requests: usize,
    cache_bytes: u128,
    has_position: bool,
}

impl SweepWorkspace {
    fn check_static_support_growth(self, rows: usize, nsta: usize, dim: usize) -> Result<()> {
        self.check_static_output(rows, nsta, dim)?;
        // The input, accumulated support, current layer, and next layer can
        // coexist. Reserve room for the tree nodes as well as their keys.
        let tree_bytes = 4 * (dim * size_of::<isize>() + 8 * size_of::<usize>()) as u128;
        if self.cache_bytes.saturating_add(rows as u128 * tree_bytes) > kspace_memory_limit() {
            return Err(TbError::Other(
                "the Floquet sweep support enumeration exceeds its memory budget".into(),
            ));
        }
        Ok(())
    }

    fn check_static_output(self, rows: usize, nsta: usize, dim: usize) -> Result<()> {
        let rows = rows as u128;
        let block = (nsta as u128).pow(2).saturating_mul(size_of::<C>() as u128);
        let ham = rows.saturating_mul(block);
        let metadata =
            rows * (dim as u128 * size_of::<isize>() as u128 + size_of::<usize>() as u128);
        // While filling the origin-first output we also hold its sorted row
        // labels. No second Hamiltonian is needed for reordering.
        let sorted_rows = rows * dim as u128 * size_of::<isize>() as u128;
        // A nonzero conjugate pair can use five temporary matrices.
        let hermiticity = block
            .saturating_mul(if rows > 1 { 5 } else { 3 })
            .saturating_add(rows * (size_of::<usize>() + size_of::<bool>()) as u128);
        let position = if self.has_position {
            ham.saturating_mul(dim as u128)
        } else {
            0
        };
        let bytes = self
            .cache_bytes
            .saturating_add(ham)
            .saturating_add(metadata)
            .saturating_add(sorted_rows.max(hermiticity).max(position));
        if bytes > kspace_memory_limit() {
            return Err(TbError::Other(format!(
                "the Floquet sweep needs about {:.1} GiB for its harmonic cache and static output; reduce the support or harmonic cutoff",
                bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            )));
        }
        Ok(())
    }
}

/// Working-set budget of the k-space FFT engine.
///
/// The old fixed 64 GiB floor silently capped concurrency at a couple of
/// slabs on a large host, leaving most cores idle. `RUSTB_KSPACE_MEMORY_GIB`
/// overrides the value; otherwise one process may use four fifths of what the
/// OS and cgroup report, shared between the ranks the launcher announces.
/// Unit tests keep the floor so schedules stay repeatable.
pub(crate) fn kspace_memory_limit() -> u128 {
    static LIMIT: OnceLock<u128> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let floor = KSPACE_MEMORY_HARD_LIMIT.min(isize::MAX as u128);
        if cfg!(test) {
            return floor;
        }
        if let Some(gib) = crate::solve_ham::positive_env("RUSTB_KSPACE_MEMORY_GIB") {
            return (gib as u128 * (1 << 30)).min(isize::MAX as u128);
        }
        let Some(ceiling) = crate::solve_ham::detected_memory_ceiling() else {
            return floor;
        };
        let ranks = crate::solve_ham::local_process_count(crate::solve_ham::positive_env).max(1);
        let share = ceiling as u128 / ranks as u128 * 4 / 5;
        share.max(floor).min(isize::MAX as u128)
    })
}

/// Pick a schedule within budget. The second value prices one slice and one
/// table, retaining this pool's independent final-axis FFT scratch estimate.
fn workspace_schedule_limit(
    grid: &KspaceGrid,
    slots: usize,
    nsta: usize,
    scratch_blocks: u128,
    sweep: Option<SweepWorkspace>,
) -> (Option<Schedule>, u128) {
    let requests = sweep.map_or(1, |batch| batch.requests as u128);
    let cache_bytes = sweep.map_or(0, |batch| batch.cache_bytes);
    let lanes = grid.points_per_slice() as u128;
    let points = grid.total_points() as u128;
    let threads = rayon::current_num_threads() as u128;
    let netlib = cfg!(any(feature = "netlib-static", feature = "netlib-system"));
    let matrix_elements = (nsta as u128).pow(2);
    let block_bytes = matrix_elements.saturating_mul(size_of::<C>() as u128);
    // One correction grid per request plus one full real-space Hamiltonian.
    // Account for the output's row labels, dense slot map, support vectors,
    // and populated FFT coordinates separately.
    let grid_metadata = (size_of::<usize>() * grid.dim()
        + size_of::<u32>()
        + 2 * size_of::<[isize; 3]>()
        + size_of::<(usize, usize, u32)>()) as u128;
    let base = cache_bytes.saturating_add(
        points.saturating_mul(
            block_bytes
                .saturating_mul(requests + 1)
                .saturating_add(grid_metadata),
        ),
    );
    let position = if sweep.is_some_and(|batch| batch.has_position) {
        // At most one emitted position matrix is live, after its inverse FFT.
        points
            .saturating_mul(block_bytes)
            .saturating_mul(grid.dim() as u128)
    } else {
        0
    };
    // Reference Netlib uses process globals. Do not overlap its matrix products
    // across slabs, although the transforms themselves can still use Rayon.
    let max_slabs = (grid.slices() as u128).min(if netlib { 1 } else { threads });
    let harmonic_slab = lanes
        .saturating_mul(slots as u128)
        .saturating_mul(block_bytes);
    let table = scratch_blocks.saturating_mul(block_bytes);
    let in_slice_axis = (0..grid.slice_axes())
        .map(|d| grid.axis_len(d))
        .max()
        .unwrap_or(1) as u128;
    // Allow for FFT plans and their private lane scratch. The last-axis
    // transform starts only after the input slab/pointwise buffers are gone.
    let fft_bytes = 8 * size_of::<C>() as u128;
    let inverse = if grid.slices() > 1 {
        let final_lanes = lanes.saturating_mul(matrix_elements);
        (threads.min(final_lanes) + 1)
            .saturating_mul(grid.slices() as u128)
            .saturating_mul(fft_bytes)
    } else {
        0
    };
    let per_slab = harmonic_slab.saturating_add(3 * in_slice_axis * fft_bytes);
    let estimate = |slabs: u128, tables: u128| {
        let queue = if tables > slabs {
            tables * recursive::TILE_BYTES
        } else {
            0
        };
        let assemble = per_slab
            .saturating_mul(slabs)
            .saturating_add(table.saturating_mul(tables))
            .saturating_add(queue);
        base.saturating_add(assemble.max(inverse).max(position))
    };
    let minimum = estimate(1, 1);
    let limit = kspace_memory_limit();
    let Some(slabs) = (1..=max_slabs).rev().find(|&n| estimate(n, n) <= limit) else {
        return (None, minimum);
    };
    let slices = grid.slices() as u128;
    // Prefer the fused slice pipeline. Switch only on an underfilled pool
    // when splitting k shortens the longest chain of point solves, even
    // accounting for the fact that the tiled driver visits slices serially.
    // No nested pool, hardware-specific crossover or change in FFT count.
    if !netlib && scratch_blocks != 0 && slabs < threads {
        let slab_chain = slices.div_ceil(slabs) * lanes;
        if let Some(n) = ((slabs + 1)..=threads.min(lanes))
            .rev()
            .find(|&n| slices * lanes.div_ceil(n) < slab_chain && estimate(1, n) <= limit)
        {
            return (Some(Schedule::Points(n as usize)), minimum);
        }
    }
    (Some(Schedule::Slabs(slabs as usize)), minimum)
}

// One line per process at the schedule actually executed, on request, so an
// idle-CPU launch can be diagnosed without a profiler.
pub(super) fn report_schedule(grid: &KspaceGrid, nsta: usize, schedule: Schedule, requests: usize) {
    use std::io::Write;
    static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
    if !ONCE.swap(false, std::sync::atomic::Ordering::Relaxed)
        || !std::env::var("RUSTB_FLOQUET_SCHEDULE").is_ok_and(|value| value != "0")
    {
        return;
    }
    let workers = match schedule {
        Schedule::Slabs(n) | Schedule::Points(n) => n,
    };
    let _ = writeln!(
        std::io::stderr().lock(),
        "floquet k-space: {schedule:?}, {workers} workers, requests={requests}, slices={}, k points/slice={}, states={nsta}, threads={}, budget={:.1} GiB",
        grid.slices(),
        grid.points_per_slice(),
        rayon::current_num_threads(),
        kspace_memory_limit() as f64 / (1024.0 * 1024.0 * 1024.0),
    );
}

/// Give each task a disjoint part of the output grid and one reusable buffer
/// for the input harmonic slab. The full harmonic volume is never stored.
fn inverse_polynomial(
    grid: &KspaceGrid,
    nsta: usize,
    scratch_slots: usize,
    concurrent_slabs: usize,
    accumulator: &mut blocks::DenseBlocks,
    assemble: impl Fn(usize, ArrayViewMut4<'_, C>, ArrayViewMut3<'_, C>) -> Result<()> + Sync,
) -> Result<()> {
    let slices = grid.slices();
    let lanes = grid.points_per_slice();
    let mut volume = Array4::<C>::zeros((slices, lanes, nsta, nsta));
    let mut rest = volume.view_mut();
    let mut tasks = Vec::with_capacity(concurrent_slabs);
    let mut first = 0;
    for task in 0..concurrent_slabs {
        let len = slices / concurrent_slabs + usize::from(task < slices % concurrent_slabs);
        let (part, remain) = rest.split_at(Axis(0), len);
        tasks.push((first, part));
        rest = remain;
        first += len;
    }
    tasks
        .into_par_iter()
        .try_for_each(|(first, mut part)| -> Result<()> {
            let mut scratch = Array4::zeros((scratch_slots, lanes, nsta, nsta));
            for (i, mut slab) in part.outer_iter_mut().enumerate() {
                assemble(first + i, scratch.view_mut(), slab.view_mut())?;
                transform::inverse_slice_inplace(slab, grid)?;
            }
            Ok(())
        })?;
    gather_correction(grid, volume.view_mut(), accumulator)
}

fn gather_correction(
    grid: &KspaceGrid,
    mut volume: ArrayViewMut4<'_, C>,
    accumulator: &mut blocks::DenseBlocks,
) -> Result<()> {
    transform::inverse_streaming_axis(volume.view_mut())?;
    let mut slots: Vec<(u32, usize, usize)> = output_slots(grid, accumulator)
        .into_iter()
        .map(|(residue, lane, slot)| (slot, residue, lane))
        .collect();
    // One writer per disjoint row range: the copy dominates once the inverse
    // is cheap, and every output row is unique.
    slots.sort_unstable_by_key(|&(slot, _, _)| slot);
    accumulator.set_slots_par(&slots, volume.view());
    Ok(())
}

fn finish_checked(accumulator: blocks::DenseBlocks) -> Result<(Array3<C>, Array2<isize>)> {
    let out = accumulator.finish()?;
    if out.0.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
        return Err(TbError::Other(
            "the k-space convolution produced non-finite blocks".into(),
        ));
    }
    Ok(out)
}

/// Map each stored output row to its folded FFT coordinate; read in grid order.
fn output_slots(grid: &KspaceGrid, accumulator: &blocks::DenseBlocks) -> Vec<(usize, usize, u32)> {
    let last = grid.dim() - 1;
    let mut slots = Vec::with_capacity(accumulator.stored_blocks());
    for (r, slot) in accumulator.populated_slots() {
        let lane = r[..last].iter().enumerate().fold(0, |lane, (axis, &r)| {
            lane * grid.axis_len(axis) + grid.folded(r, axis)
        });
        slots.push((grid.folded(r[last], last), lane, slot));
    }
    slots.sort_unstable();
    slots
}

#[cfg(test)]
#[test]
fn recursive_preflight_reserves_indices_before_allocating_the_cache() {
    let cache = 720;
    let coordinates = 2 * size_of::<isize>() as u128;
    let metadata = 3 * (coordinates + size_of::<usize>() as u128);
    let coefficients = 6 * size_of::<f64>() as u128;
    let position = 3 * (coordinates + 16 * size_of::<usize>() as u128) + 1024;
    assert_eq!(
        recursive_retained_bytes(cache, 3, 2, 5, false).unwrap(),
        cache + metadata + coefficients
    );
    assert_eq!(
        recursive_retained_bytes(cache, 3, 2, 5, true).unwrap(),
        cache + metadata + coefficients + position
    );
    let limit = KSPACE_MEMORY_HARD_LIMIT.min(isize::MAX as u128);
    let rows = (limit / size_of::<C>() as u128 - 1) as usize;
    let almost_full_cache = rows as u128 * size_of::<C>() as u128;
    assert!(almost_full_cache < limit);
    assert!(recursive_retained_bytes(almost_full_cache, rows, 1, 0, false).is_err());
    assert!(recursive_retained_bytes(almost_full_cache, rows, 1, 0, true).is_err());
    assert!(recursive_retained_bytes(0, usize::MAX, usize::MAX, 0, true).is_err());
}

#[cfg(test)]
pub(super) use recursive::checks::formal_effective;

#[cfg(test)]
#[test]
fn recursive_paired_fft_does_not_hide_a_nonfinite_negative_cache_entry() {
    let mut model =
        Model::<false, 1>::tb_model(ndarray::array![[1.0]], ndarray::array![[0.0], [0.5]], None)
            .unwrap();
    model.set_hop(1.0, 0, 1, &ndarray::array![0], None);
    let drive = FloquetDrive::with_modes(
        2.0,
        vec![LightMode::new(1, ndarray::array![C::new(0.2, 0.0)])],
    );
    let mut cache = model
        .effective_harmonics_for_window(&drive, 1, true)
        .unwrap();
    cache.blocks[[0, 0, 1, 0]].re = f64::INFINITY; // Only the skipped -1 side is corrupted.
    let plan = recursive::Plan::new(2, 1, model.nsta()).unwrap();
    let result = model.floquet_effective_blocks_kspace(&drive, &cache, true, false, plan);
    assert!(result.is_err());
}

#[cfg(test)]
#[test]
fn independent_slabs_overlap_on_the_rayon_pool() {
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;

    if cfg!(any(feature = "netlib-static", feature = "netlib-system")) {
        return;
    }
    let input = ndarray::array![[0], [-1], [1]];
    let grid = KspaceGrid::for_polynomial(&input, 1, 2).unwrap();
    let (bounds, support) = blocks::effective_support(&input, 1, 1, 1).unwrap();
    let mut accumulator = blocks::DenseBlocks::new(bounds, support, 1, 1).unwrap();
    let gate = (Mutex::new(0), Condvar::new());
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    pool.install(|| {
        let slabs = workspace_concurrency(&grid, 1, 1, 0, None).unwrap();
        assert_eq!(slabs, Schedule::Slabs(2));
        inverse_polynomial(
            &grid,
            1,
            1,
            slabs.slab_buffers(),
            &mut accumulator,
            |k, _, mut out| {
                if k == 0 || k == grid.slices().div_ceil(2) {
                    let mut count = gate.0.lock().unwrap();
                    *count += 1;
                    gate.1.notify_all();
                    let (count, _) = gate
                        .1
                        .wait_timeout_while(count, Duration::from_secs(5), |n| *n < 2)
                        .unwrap();
                    assert_eq!(*count, 2, "two slices should run concurrently");
                }
                out.fill(C::new(2.0, 0.0));
                Ok(())
            },
        )
        .unwrap();
    });
    let (out, _) = accumulator.finish().unwrap();
    assert!((out[[0, 0, 0]] - C::new(2.0, 0.0)).norm() < 1e-14);
}

#[cfg(test)]
#[test]
fn one_harmonic_slice_can_share_only_as_many_point_tables_as_fit() {
    let input = ndarray::array![[0, 0], [-2, 0], [2, 0]];
    let grid = KspaceGrid::for_polynomial(&input, 2, 4).unwrap();
    assert_eq!(grid.slices(), 1);
    let plan = recursive::Plan::new(3, 32, 800).unwrap();
    let estimate = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| workspace_schedule_limit(&grid, 65, 800, plan.scratch_blocks, None))
    };
    let (single, minimum) = estimate(1);
    assert_eq!(single, Some(Schedule::Slabs(1)));
    let (many, same_minimum) = estimate(16);
    assert_eq!(minimum, same_minimum);
    let table_bytes = plan.scratch_blocks * 800u128.pow(2) * size_of::<C>() as u128;
    let fits = (KSPACE_MEMORY_HARD_LIMIT.min(isize::MAX as u128) - minimum + table_bytes)
        / (table_bytes + recursive::TILE_BYTES);
    if cfg!(any(feature = "netlib-static", feature = "netlib-system")) {
        assert_eq!(many, single);
    } else {
        assert!(fits > 1 && fits < 16);
        assert_eq!(many, Some(Schedule::Points(fits as usize)));
    }
}

#[cfg(test)]
#[test]
fn point_schedule_reduces_tables_before_declining_the_same_input() {
    use ndarray::array;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    pool.install(|| {
        let grid = KspaceGrid::for_polynomial(&array![[0, 0], [-2, 0], [2, 0]], 2, 2).unwrap();
        let plan = recursive::Plan::new(2, 1, 3).unwrap();
        let layout = |cache_bytes| {
            workspace_schedule_limit(
                &grid,
                3,
                3,
                plan.scratch_blocks,
                Some(SweepWorkspace {
                    requests: 3,
                    cache_bytes,
                    has_position: false,
                }),
            )
        };
        let (_, one) = layout(0);
        let second_table =
            plan.scratch_blocks * 9 * size_of::<C>() as u128 + 2 * recursive::TILE_BYTES;
        let cap = KSPACE_MEMORY_HARD_LIMIT.min(isize::MAX as u128);
        let two = if cfg!(any(feature = "netlib-static", feature = "netlib-system")) {
            Schedule::Slabs(1)
        } else {
            Schedule::Points(2)
        };
        assert_eq!(layout(cap - one - second_table).0, Some(two));
        assert_eq!(
            layout(cap - one - second_table + 1).0,
            Some(Schedule::Slabs(1))
        );
        assert_eq!(layout(cap - one).0, Some(Schedule::Slabs(1)));
        assert_eq!(layout(cap - one + 1).0, None);
    });
}

#[cfg(test)]
#[test]
fn workspace_counts_output_metadata_for_small_matrices() {
    // Test the bounding grid without constructing hundreds of millions of rows.
    let input = ndarray::array![[0, 0], [5_625, 5_625], [-5_625, -5_625]];
    let grid = KspaceGrid::for_polynomial(&input, 2, 2).unwrap();
    assert!(workspace_concurrency(&grid, 3, 2, 0, None).is_err());
}

#[cfg(test)]
#[test]
fn workspace_counts_recursive_scratch_alongside_harmonics() {
    let grid = KspaceGrid::for_polynomial(&ndarray::array![[0]], 1, 3).unwrap();
    let plan = recursive::Plan::new(2, 1, 8_000).unwrap();
    let (_, base) = workspace_schedule_limit(&grid, 3, 8_000, 0, None);
    let (_, total) = workspace_schedule_limit(&grid, 3, 8_000, plan.scratch_blocks, None);
    assert_eq!(
        total - base,
        plan.scratch_blocks * 8_000u128.pow(2) * size_of::<C>() as u128
    );
}

#[cfg(test)]
#[test]
fn workspace_counts_only_live_fft_and_pointwise_workers() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    pool.install(|| {
        let grid = KspaceGrid::for_polynomial(&ndarray::array![[0], [12], [-12]], 1, 2).unwrap();
        assert!(workspace_concurrency(&grid, 2, 4_000, 0, None).is_ok());
        let grid =
            KspaceGrid::for_polynomial(&ndarray::array![[0], [2_000_000], [-2_000_000]], 1, 2)
                .unwrap();
        // One matrix element permits just one final-axis FFT lane.
        assert!(workspace_concurrency(&grid, 2, 1, 0, None).is_ok());
    });
}

#[cfg(test)]
#[test]
fn output_slots_only_visit_populated_representatives() {
    let input = ndarray::array![
        [0, 0, 0],
        [1, -10, 20],
        [-1, 10, -20],
        [0, 3, 20],
        [0, -3, -20]
    ];
    let grid = KspaceGrid::for_polynomial(&input, 3, 1).unwrap();
    let (bounds, support) = blocks::effective_support(&input, 3, 0, 0).unwrap();
    let acc = blocks::DenseBlocks::new(bounds, support, 1, 3).unwrap();
    let ny = grid.axis_len(1);
    assert_eq!(
        output_slots(&grid, &acc),
        [(0, 0, 0), (20, 3, 3), (20, 2 * ny - 10, 4)]
    );
}
