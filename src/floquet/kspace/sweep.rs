//! Ordered, memory-bounded batches of effective-model corrections.

use super::*;
use ndarray::{Array5, ArrayViewMut5};
use std::cell::RefCell;

pub(super) fn visit_effective<const SPIN: bool, const DIM: usize, R: RMatrixData>(
    model: &Model<SPIN, DIM, R>,
    drive: &FloquetDrive,
    cache: &FloquetHarmonicCache,
    has_ac: bool,
    mut requests: &[(usize, isize)],
    mut visit: impl FnMut((usize, isize), Model<SPIN, DIM, R>) -> Result<()>,
) -> Result<()> {
    if requests.is_empty() {
        return Ok(());
    }
    let nsta = model.nsta();
    let first_active = if has_ac && nsta > 1 {
        let max_h = requests
            .iter()
            .map(|&(order, h)| effective_cache_max(order, h))
            .max()
            .unwrap_or(0);
        model.validate_kspace_cache(cache, max_h)?;
        first_active_harmonic(cache, max_h)
    } else {
        None
    };
    let cache_bytes = cache.blocks.len() as u128 * size_of::<C>() as u128;
    // One correction volume reused across batches: a fresh mapping per request
    // would fault in tens of gigabytes that the next request overwrites anyway.
    let mut reuse: Option<Array5<C>> = None;
    while !requests.is_empty() {
        let mut batch_len = 1;
        let mut emitted = 0;
        if let Some(mut batch) = plan_batch(model, cache_bytes, first_active, requests) {
            batch_len = batch.keys.len();
            let shared_grid_safe = match &batch.plans {
                Plans::Prefix(plan) if batch.keys.iter().any(|&(n, _)| n != plan.key().0) => {
                    super::prefix_roundoff_safe(cache, batch.h, plan.key().0, drive.omega0_ev)
                }
                _ => true,
            };
            if shared_grid_safe {
                let rows = model.sorted_effective_rows();
                // Even a mixed-order prefix using both FFT sides must perform
                // the physical input checks of its order-two requests.
                let pairing = match batch
                    .keys
                    .iter()
                    .filter(|&&(n, _)| n == 2)
                    .map(|&(_, h)| h)
                    .max()
                {
                    Some(h) => model.paired_order_two_fft(cache, h, &rows),
                    None => Ok(false),
                };
                let inverse_start = std::time::Instant::now();
                let nsta = cache.blocks.len_of(Axis(2));
                let shape = (
                    batch.keys.len(),
                    batch.grid.slices(),
                    batch.grid.points_per_slice(),
                    nsta,
                    nsta,
                );
                let mut target = match reuse.take() {
                    Some(mut buffer)
                        if buffer.shape() == [shape.0, shape.1, shape.2, shape.3, shape.4] =>
                    {
                        buffer.fill(C::new(0.0, 0.0));
                        buffer
                    }
                    _ => Array5::zeros(shape),
                };
                let outcome = pairing.and_then(|paired| {
                    batch.inverse_into(cache, drive.omega0_ev, paired, target.view_mut())
                });
                if outcome.is_ok() {
                    if std::env::var("RUSTB_FLOQUET_STAGES").is_ok_and(|v| v != "0") {
                        eprintln!(
                            "batch keys={} inverse_wall={:.2}s",
                            batch.keys.len(),
                            inverse_start.elapsed().as_secs_f64()
                        );
                    }
                    let h0 = cache.harmonic_blocks(0);
                    let stages = std::env::var("RUSTB_FLOQUET_STAGES").is_ok_and(|v| v != "0");
                    for (&key, volume) in batch.keys.iter().zip(target.outer_iter_mut()) {
                        let t0 = std::time::Instant::now();
                        let output = (|| {
                            let mut accumulator = model.effective_accumulator(key.0, key.1)?;
                            gather_correction(&batch.grid, volume, &mut accumulator)?;
                            let gathered = t0.elapsed().as_secs_f64();
                            let (ham, ham_r) = model.finish_effective_correction(
                                accumulator,
                                &rows,
                                h0.view(),
                                false,
                            )?;
                            let finished = t0.elapsed().as_secs_f64();
                            let out = model.floquet_effective_output(ham, ham_r)?;
                            if stages {
                                eprintln!(
                                    "{key:?} gather={gathered:.2}s finish={:.2}s output={:.2}s",
                                    finished - gathered,
                                    t0.elapsed().as_secs_f64() - finished
                                );
                            }
                            Ok::<_, TbError>(out)
                        })();
                        let Ok(output) = output else { break };
                        visit(key, output)?;
                        emitted += 1;
                    }
                    reuse = Some(target);
                }
            }
        }
        // A failed shared FFT, recursion or final gather is speculative. Drop
        // the batch buffers and replay only keys not yet passed to the visitor.
        for &key in &requests[emitted..batch_len] {
            let plan = model.effective_plan(key.0, key.1)?;
            let (ham, ham_r) =
                model.floquet_effective_blocks_kspace(drive, cache, has_ac, false, plan)?;
            visit(key, model.floquet_effective_output(ham, ham_r)?)?;
        }
        requests = &requests[batch_len..];
    }
    Ok(())
}

// Reused staging for the transformed slices: every plane is overwritten, so
// only the allocation survives between requests.
thread_local! {
    static HARMONICS: RefCell<Vec<Vec<C>>> = const { RefCell::new(Vec::new()) };
}

fn take_harmonics(elements: usize) -> Vec<C> {
    let mut buffer = HARMONICS
        .with(|pool| pool.borrow_mut().pop())
        .unwrap_or_default();
    if buffer.len() < elements {
        buffer.resize(elements, C::new(0.0, 0.0));
    }
    buffer
}

fn return_harmonics(buffer: Vec<C>) {
    HARMONICS.with(|pool| {
        let mut pool = pool.borrow_mut();
        if pool.is_empty() {
            pool.push(buffer);
        }
    });
}

enum Plans {
    Prefix(recursive::Plan),
    Independent(Vec<recursive::Plan>),
}

struct Batch<'a> {
    keys: &'a [(usize, isize)],
    grid: KspaceGrid,
    plans: Plans,
    h: isize,
    schedule: Schedule,
}

pub(super) fn inverse_single(
    grid: KspaceGrid,
    cache: &FloquetHarmonicCache,
    plan: recursive::Plan,
    omega: f64,
    schedule: Schedule,
    accumulator: &mut blocks::DenseBlocks,
) -> Result<()> {
    let key = plan.key();
    let paired = plan.paired_fft;
    let mut batch = Batch {
        keys: std::slice::from_ref(&key),
        grid,
        plans: Plans::Prefix(plan),
        h: key.1,
        schedule,
    };
    let mut volume = batch.inverse(cache, omega, paired)?;
    gather_correction(&batch.grid, volume.index_axis_mut(Axis(0), 0), accumulator)
}

fn plan_batch<'a, const SPIN: bool, const DIM: usize, R: RMatrixData>(
    model: &Model<SPIN, DIM, R>,
    cache_bytes: u128,
    first_active: Option<isize>,
    requests: &'a [(usize, isize)],
) -> Option<Batch<'a>> {
    let &[first, second, ..] = requests else {
        return None;
    };
    let m = first_active?;
    let active = |(n, h)| n > 0 && h >= m;
    if !active(first) || !active(second) {
        return None;
    }
    if first.1 == second.1 {
        return prefix_batch(model, cache_bytes, requests);
    }
    // Different input windows can still share forward FFTs on equal grids.
    // Leave the *first* member of a following same-window run for its master.
    let compatible = |(i, key): (usize, (usize, isize))| {
        active(key)
            && (key.0 == 2) == (first.0 == 2)
            && !requests
                .get(i + 1)
                .is_some_and(|&next| next.1 == key.1 && active(next))
    };
    if !compatible((1, second)) {
        return None;
    }
    model.workspace_for_cache(cache_bytes, first.0).ok()?;
    let grid = KspaceGrid::for_polynomial(&model.hamR, DIM, first.0.checked_add(1)?).ok()?;
    let keys = requests
        .iter()
        .copied()
        .enumerate()
        .take_while(|&item| compatible(item))
        .map(|(_, key)| key);
    let (plans, h, schedule) = independent_plans(model, cache_bytes, &grid, keys)?;
    (plans.len() >= 2).then(|| Batch {
        keys: &requests[..plans.len()],
        grid,
        plans: Plans::Independent(plans),
        h,
        schedule,
    })
}

/// Same h: just one highest-order grid, coefficient vector and recursion table
/// per worker. Grow by doubling and bisect a failed probe; never scan a long
/// suffix again for every small batch admitted near the memory limit.
fn prefix_batch<'a, const SPIN: bool, const DIM: usize, R: RMatrixData>(
    model: &Model<SPIN, DIM, R>,
    cache_bytes: u128,
    requests: &'a [(usize, isize)],
) -> Option<Batch<'a>> {
    let h = requests[0].1;
    let mut master = None::<(KspaceGrid, recursive::Plan, SweepWorkspace)>;
    let mut admit = |order, len| {
        if !master
            .as_ref()
            .is_some_and(|(_, plan, _)| plan.key().0 == order)
        {
            // Drop the previous grid's row copy and coefficients before a probe
            // allocates new ones. Requests are borrowed, not copied or sorted.
            drop(master.take());
            let budget = model.workspace_for_cache(cache_bytes, order).ok()?;
            let plan = model.effective_plan(order, h).ok()?;
            let grid = KspaceGrid::for_polynomial(&model.hamR, DIM, order + 1).ok()?;
            master = Some((grid, plan, budget));
        }
        let (grid, plan, budget) = master.as_ref()?;
        workspace_schedule_limit(
            grid,
            (2 * h + 1) as usize,
            model.nsta(),
            plan.scratch_blocks,
            Some(SweepWorkspace {
                requests: len,
                ..*budget
            }),
        )
        .0
    };
    let (mut len, mut highest) = (0, 0);
    let (mut probe, mut upper) = (2, requests.len());
    while len < upper {
        let mut end = len;
        let mut order = highest;
        for &(n, next_h) in &requests[len..probe] {
            if n == 0 || next_h != h {
                upper = end;
                break;
            }
            end += 1;
            order = order.max(n);
        }
        if end == len {
            break;
        }
        if admit(order, end).is_some() {
            (len, highest) = (end, order);
        } else if len == 0 {
            return None; // Not even the first pair fits.
        } else {
            upper = end - 1;
        }
        probe = if upper == requests.len() {
            len.saturating_mul(2).min(upper)
        } else {
            len + (upper - len).div_ceil(2)
        };
    }
    let schedule = admit(highest, len)?;
    let (grid, plan, _) = master?;
    Some(Batch {
        keys: &requests[..len],
        grid,
        plans: Plans::Prefix(plan),
        h,
        schedule,
    })
}

/// Admit a consecutive mixed-cutoff prefix. An incompatible grid, oversized
/// workspace or invalid later plan ends the batch, not its earlier callbacks.
fn independent_plans<const SPIN: bool, const DIM: usize, R: RMatrixData>(
    model: &Model<SPIN, DIM, R>,
    cache_bytes: u128,
    grid: &KspaceGrid,
    requests: impl Iterator<Item = (usize, isize)>,
) -> Option<(Vec<recursive::Plan>, isize, Schedule)> {
    let mut plans = Vec::<recursive::Plan>::new();
    let mut cache_and_coefficients = cache_bytes;
    let (mut used_h, mut scratch, mut schedule) = (0, 0, None);
    let mut previous_order = None;
    for (order, h) in requests {
        let Some(degree) = order.checked_add(1) else {
            break;
        };
        if previous_order != Some(order)
            && !KspaceGrid::shape_for_polynomial(&model.hamR, DIM, degree)
                .is_ok_and(|shape| shape == grid.shape())
        {
            break;
        }
        let len = plans.len() + 1;
        let capacity = len.next_power_of_two();
        // The plan headers may briefly occupy both Vec allocations during
        // growth. Each admitted plan retains its own Bernoulli coefficients.
        let headers = (capacity.max(plans.capacity())
            + if capacity > plans.capacity() {
                plans.capacity()
            } else {
                0
            }) as u128
            * size_of::<recursive::Plan>() as u128;
        let Ok(mut budget) = model.workspace_for_cache(cache_and_coefficients + headers, order)
        else {
            break;
        };
        let Ok(plan) = model.effective_plan(order, h) else {
            break;
        };
        budget.requests = len;
        let next_h = used_h.max(h);
        // Keys run serially on a slab: price its largest table, not their sum.
        let next_scratch = scratch.max(plan.scratch_blocks);
        let (Some(next_schedule), _) = workspace_schedule_limit(
            grid,
            (2 * next_h + 1) as usize,
            model.nsta(),
            next_scratch,
            Some(budget),
        ) else {
            break;
        };
        plans.reserve_exact(capacity - plans.len());
        plans.push(plan);
        cache_and_coefficients += (order as u128 + 1) * size_of::<f64>() as u128;
        (used_h, scratch, schedule) = (next_h, next_scratch, Some(next_schedule));
        previous_order = Some(order);
    }
    Some((plans, used_h, schedule?))
}

impl Batch<'_> {
    fn inverse(
        &mut self,
        cache: &FloquetHarmonicCache,
        omega: f64,
        exact: bool,
    ) -> Result<Array5<C>> {
        let nsta = cache.blocks.len_of(Axis(2));
        let shape = (
            self.keys.len(),
            self.grid.slices(),
            self.grid.points_per_slice(),
            nsta,
            nsta,
        );
        let mut out = Array5::zeros(shape);
        self.inverse_into(cache, omega, exact, out.view_mut())?;
        Ok(out)
    }

    /// Same work as [`Self::inverse`] but writes into caller-owned storage, so
    /// a long sweep reuses one correction volume instead of faulting in a fresh
    /// tens-of-gigabytes mapping for every request.
    fn inverse_into(
        &mut self,
        cache: &FloquetHarmonicCache,
        omega: f64,
        exact: bool,
        mut volumes: ArrayViewMut5<'_, C>,
    ) -> Result<()> {
        let grid = &self.grid;
        let used_h = self.h;
        // Reconstructing H_-m from H_m† can break exact equalities used by
        // other orders, even for a (1, 2) prefix. Never force them onto it.
        let paired = exact && self.keys.iter().all(|&(n, _)| n == 2);
        match &mut self.plans {
            Plans::Prefix(plan) => plan.paired_fft = paired,
            Plans::Independent(plans) => {
                for plan in plans {
                    plan.paired_fft = paired;
                }
            }
        }
        let nsta = cache.blocks.len_of(Axis(2));
        let slices = grid.slices();
        let lanes = grid.points_per_slice();
        super::report_schedule(grid, nsta, self.schedule, self.keys.len());
        // Storing every transformed slice turns the whole k set into one flat
        // task list, so the pool is filled whatever the core count and however
        // few slices the grid has. Fall back to the streaming schedules when
        // that volume would not fit the working-set budget.
        let slots = (2 * used_h + 1) as usize;
        let block = (nsta * nsta) * size_of::<C>();
        let flat_bytes = (slices as u128) * (slots as u128) * (lanes as u128) * block as u128;
        if !cfg!(any(feature = "netlib-static", feature = "netlib-system"))
            && flat_bytes <= super::kspace_memory_limit()
        {
            return self.inverse_flat(
                cache,
                omega,
                paired,
                slices,
                lanes,
                slots,
                nsta,
                volumes.view_mut(),
            );
        }
        let run = |first: usize,
                   mut part: ArrayViewMut5<'_, C>,
                   tables: &mut [recursive::SlabScratch]|
         -> Result<()> {
            let mut harmonics = Array4::zeros(((2 * used_h + 1) as usize, lanes, nsta, nsta));
            for (i, mut dst) in part.axis_iter_mut(Axis(1)).enumerate() {
                transform::slice_harmonics_into(
                    cache,
                    used_h,
                    nsta,
                    grid,
                    first + i,
                    harmonics.view_mut(),
                    paired,
                )?;
                match &self.plans {
                    Plans::Prefix(plan) => {
                        plan.assemble_tiles(
                            harmonics.view(),
                            omega,
                            self.keys,
                            dst.view_mut(),
                            tables,
                        )?;
                        for slab in dst.outer_iter_mut() {
                            transform::inverse_slice_inplace(slab, grid)?;
                        }
                    }
                    Plans::Independent(plans) => {
                        // Invert each completed window immediately while its slab is hot.
                        for (plan, mut slab) in plans.iter().zip(dst.outer_iter_mut()) {
                            let key = plan.key();
                            let h = key.1;
                            let window = harmonics.slice(s![used_h - h..=used_h + h, .., .., ..]);
                            plan.assemble_tiles(
                                window,
                                omega,
                                &[key],
                                slab.view_mut().insert_axis(Axis(0)),
                                tables,
                            )?;
                            transform::inverse_slice_inplace(slab, grid)?;
                        }
                    }
                }
            }
            Ok(())
        };
        // Request-major volumes keep the final-axis inverse standard layout.
        match self.schedule {
            Schedule::Slabs(concurrent) => {
                let mut rest = volumes.view_mut();
                let mut tasks = Vec::with_capacity(concurrent);
                let mut first = 0;
                for task in 0..concurrent {
                    let len = slices / concurrent + usize::from(task < slices % concurrent);
                    let (part, remain) = rest.split_at(Axis(1), len);
                    tasks.push((first, part));
                    rest = remain;
                    first += len;
                }
                tasks
                    .into_par_iter()
                    .try_for_each(|(first, part)| run(first, part, &mut [Default::default()]))?;
            }
            Schedule::Points(count) => {
                let mut tables = Vec::with_capacity(count);
                tables.resize_with(count, recursive::SlabScratch::default);
                run(0, volumes.view_mut(), &mut tables)?;
            }
        }
        Ok(())
    }

    // Transform every slice, solve every k point, invert every slice: three
    // sequential stages, each a single parallel level. Every k point is an
    // independent task, so the schedule does not depend on the core count.
    #[allow(clippy::too_many_arguments)]
    fn inverse_flat(
        &self,
        cache: &FloquetHarmonicCache,
        omega: f64,
        paired: bool,
        slices: usize,
        lanes: usize,
        slots: usize,
        nsta: usize,
        mut volumes: ndarray::ArrayViewMut5<'_, C>,
    ) -> Result<()> {
        let grid = &self.grid;
        let used_h = self.h;
        let stages = std::env::var("RUSTB_FLOQUET_STAGES").is_ok_and(|v| v != "0");
        let start = std::time::Instant::now();
        let elements = slices * slots * lanes * nsta * nsta;
        let mut buffer = take_harmonics(elements);
        let mut harmonics = ArrayViewMut5::<C>::from_shape(
            (slices, slots, lanes, nsta, nsta),
            &mut buffer[..elements],
        )
        .map_err(|_| TbError::Other("harmonic slab shape does not fit its buffer".into()))?;
        {
            // One task per (slice, harmonic): a thin streaming axis still
            // exposes slices * slots independent transforms.
            let first_slot = if paired { used_h as usize } else { 0 };
            let mut flat = harmonics
                .view_mut()
                .into_shape_with_order((slices * slots, lanes, nsta, nsta))
                .map_err(|_| TbError::Other("harmonic slab reshape failed".into()))?;
            let planes: Vec<_> = flat
                .axis_iter_mut(Axis(0))
                .enumerate()
                .filter(|(index, _)| index % slots >= first_slot)
                .map(|(index, plane)| (index / slots, (index % slots) as isize - used_h, plane))
                .collect();
            planes
                .into_par_iter()
                .try_for_each(|(kz, harmonic, plane)| {
                    transform::slice_harmonic_into(cache, nsta, grid, kz, harmonic, plane)
                })?;
        }
        if paired {
            let slabs: Vec<_> = harmonics.axis_iter_mut(Axis(0)).collect();
            slabs.into_par_iter().try_for_each(|slab| {
                transform::pair_harmonics_into(slab, nsta, used_h as usize);
                Ok::<(), TbError>(())
            })?;
        }
        let after_transform = start.elapsed().as_secs_f64();
        let threads = rayon::current_num_threads().max(1);
        let per_slice = flat_point_parts(slices, lanes, threads);
        let mut tasks = Vec::with_capacity(slices * per_slice);
        for (kz, mut slab) in volumes.axis_iter_mut(Axis(1)).enumerate() {
            let mut first = 0;
            for part in 0..per_slice {
                let length = lanes / per_slice + usize::from(part < lanes % per_slice);
                let (dst, rest) = slab.split_at(Axis(1), length);
                tasks.push((kz, first, first + length, dst));
                slab = rest;
                first += length;
            }
        }
        tasks.into_par_iter().try_for_each_init(
            recursive::SlabScratch::default,
            |table, (kz, first, last, mut dst)| {
                let window = harmonics.index_axis(Axis(0), kz);
                match &self.plans {
                    Plans::Prefix(plan) => plan.assemble_prefix_slab(
                        window.slice(s![.., first..last, .., ..]),
                        omega,
                        self.keys,
                        dst.view_mut(),
                        table,
                    ),
                    Plans::Independent(plans) => {
                        for (index, plan) in plans.iter().enumerate() {
                            let h = plan.key().1;
                            plan.assemble_slab(
                                window.slice(s![used_h - h..=used_h + h, first..last, .., ..]),
                                omega,
                                dst.index_axis_mut(Axis(0), index),
                                table,
                            )?;
                        }
                        Ok(())
                    }
                }
            },
        )?;
        let after_solve = start.elapsed().as_secs_f64();
        {
            let mut flat = volumes
                .view_mut()
                .into_shape_with_order((self.keys.len() * slices, lanes, nsta, nsta))
                .map_err(|_| TbError::Other("correction reshape failed".into()))?;
            let planes: Vec<_> = flat.axis_iter_mut(Axis(0)).collect();
            planes
                .into_par_iter()
                .try_for_each(|plane| transform::inverse_slice_inplace(plane, grid))?;
        }
        if stages {
            eprintln!(
                "stages: transform={after_transform:.2}s solve={:.2}s inverse={:.2}s slices={slices} slots={slots} lanes={lanes}",
                after_solve - after_transform,
                start.elapsed().as_secs_f64() - after_solve
            );
        }
        drop(harmonics);
        return_harmonics(buffer);
        Ok(())
    }
}

// Leave several waves of work for stealing instead of one coarse range per
// worker (e.g. 210 ranges on 192 workers otherwise need a nearly empty second
// wave). Keep small grids coarse enough to amortize per-job scratch setup.
fn flat_point_parts(slices: usize, points: usize, threads: usize) -> usize {
    if threads <= 1 {
        return 1;
    }
    threads
        .saturating_mul(8)
        .div_ceil(slices.max(1))
        .clamp(1, (points / 8).max(1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn flat_point_parts_leave_work_to_steal_without_tiny_chunks() {
        assert_eq!(flat_point_parts(35, 5625, 192), 44);
        assert_eq!(flat_point_parts(35, 5625, 1), 1);
        for slices in [1, 9, 35, 257] {
            for points in [1, 7, 8, 9, 17, 162, 5625] {
                for threads in [1, 2, 3, 8, 64, 192, 256, usize::MAX] {
                    let parts = flat_point_parts(slices, points, threads);
                    assert!((1..=points).contains(&parts));
                    let lengths: Vec<_> = (0..parts)
                        .map(|part| points / parts + usize::from(part < points % parts))
                        .collect();
                    assert_eq!(lengths.iter().sum::<usize>(), points);
                    assert!(lengths.iter().all(|&len| len >= points.min(8)));
                    assert!(lengths[0] - lengths[parts - 1] <= 1);
                }
            }
        }
    }

    #[test]
    fn shared_fft_batch_solves_centered_windows_without_a_singleton_retry() {
        let model = Model::<false, 1>::tb_model(array![[1.]], array![[0.], [0.5]], None).unwrap();
        let mut cache = FloquetHarmonicCache {
            harmonic_min: -2,
            harmonic_max: 2,
            blocks: Array4::zeros((5, 1, 2, 2)),
            used_time_grid: false,
        };
        // H_+1 = sigma_+ and H_-1 = sigma_- define the analytic rotating
        // two-level result at h=1. The wide input has another active pair.
        for (m, amplitude) in [(1, 1.), (2, 0.75)] {
            cache.blocks[[2 + m, 0, 0, 1]] = C::new(amplitude, 0.);
            cache.blocks[[2 - m, 0, 1, 0]] = C::new(amplitude, 0.);
        }
        let keys = [(4, 2), (5, 1), (4, 2)];
        let mut batch = plan_batch(&model, 0, Some(1), &keys).unwrap();
        assert!(matches!(&batch.plans, Plans::Independent(plans) if plans.len() == keys.len()));
        let w: f64 = 8.;
        let output = batch.inverse(&cache, w, false).unwrap();
        let expected_z = -1. / w + 1. / w.powi(3) - 2. / w.powi(5);
        assert!((output[[1, 0, 0, 0, 0]] - expected_z).norm() < 1e-14);
        assert!((output[[1, 0, 0, 1, 1]] + expected_z).norm() < 1e-14);
        assert!((output[[0, 0, 0, 0, 0]] - expected_z).norm() > 1e-3);
        assert_eq!(output.index_axis(Axis(0), 0), output.index_axis(Axis(0), 2));
    }

    #[test]
    fn same_cutoff_uses_one_highest_plan_and_grid_without_a_singleton_retry() {
        let mut model =
            Model::<false, 1>::tb_model(array![[1.]], array![[0.], [0.5]], None).unwrap();
        model.set_hop(1., 0, 1, &array![1], None);
        // The first mixed-h group must not consume (3,1) even though its
        // singleton grid is identical to the preceding two keys' grids.
        let keys = [
            (3, 2),
            (3, 3),
            (3, 1),
            (1, 1),
            (5, 1),
            (2, 1),
            (4, 1),
            (5, 1),
            (0, 1),
        ];
        let first = plan_batch(&model, 0, Some(1), &keys).unwrap();
        assert_eq!(first.keys, &keys[..2]);
        assert!(matches!(first.plans, Plans::Independent(_)));
        let mut batch = plan_batch(&model, 0, Some(1), &keys[2..]).unwrap();
        assert_eq!(batch.keys, &keys[2..8]);
        assert!(matches!(&batch.plans, Plans::Prefix(p) if p.key() == (5,1)));
        let shape =
            |order: usize| KspaceGrid::shape_for_polynomial(&model.hamR, 1, order + 1).unwrap();
        assert_ne!(shape(1), shape(5));
        assert_eq!(batch.grid.shape(), shape(5));

        let mut cache = FloquetHarmonicCache {
            harmonic_min: -1,
            harmonic_max: 1,
            blocks: Array4::zeros((3, model.hamR.nrows(), 2, 2)),
            used_time_grid: false,
        };
        // A rotating on-site doublet on every point of the nontrivial grid.
        cache.blocks[[2, 0, 0, 1]] = C::ONE;
        cache.blocks[[0, 0, 1, 0]] = C::ONE;
        let w: f64 = 8.;
        assert!(super::super::prefix_roundoff_safe(&cache, 1, 5, w));
        let volumes = batch.inverse(&cache, w, true).unwrap();
        for (output, &(order, _)) in volumes.outer_iter().zip(batch.keys) {
            let mut z = -1. / w;
            if order >= 3 {
                z += 1. / w.powi(3);
            }
            if order >= 5 {
                z -= 2. / w.powi(5);
            }
            for slab in output.outer_iter() {
                assert!((slab[[0, 0, 0]] - z).norm() < 1e-14);
                assert!((slab[[0, 1, 1]] + z).norm() < 1e-14);
            }
        }
        // A mixed prefix ending at order two still uses both FFT sides;
        // exact order-two-only duplicates keep the singleton's paired policy.
        for (keys, paired) in [([(1, 1), (2, 1)], false), ([(2, 1), (2, 1)], true)] {
            let mut pair = plan_batch(&model, 0, Some(1), &keys).unwrap();
            pair.inverse(&cache, w, true).unwrap();
            assert!(matches!(&pair.plans, Plans::Prefix(p) if p.paired_fft == paired));
        }
    }

    #[test]
    fn thin_grid_batches_match_the_serial_inverse_without_replay() {
        let mut model =
            Model::<false, 3>::tb_model(Array2::eye(3), array![[0., 0., 0.], [0.5, 0., 0.]], None)
                .unwrap();
        let r = array![2, 1, 1];
        model.set_hop(1., 0, 1, &r, None);
        let plus = crate::find_R(&model.hamR, &r).unwrap();
        let minus = crate::find_R(&model.hamR, &(-&r)).unwrap();
        let mut cache = FloquetHarmonicCache {
            harmonic_min: -2,
            harmonic_max: 2,
            blocks: Array4::zeros((5, model.hamR.nrows(), 2, 2)),
            used_time_grid: false,
        };
        // H_+m is a rotating doublet with both onsite and translated terms.
        // Its first-order mass varies across k, and H_0 makes order two distinct.
        cache.blocks[[2, 0, 0, 0]] = C::from(0.5);
        cache.blocks[[2, 0, 1, 1]] = C::from(-0.5);
        for (m, g) in [(1, 0.375), (2, 0.25)] {
            cache.blocks[[2 + m, 0, 0, 1]] = C::ONE;
            cache.blocks[[2 - m, 0, 1, 0]] = C::ONE;
            cache.blocks[[2 + m, plus, 0, 1]] = C::from(g);
            cache.blocks[[2 - m, minus, 1, 0]] = C::from(g);
        }
        let pools = [1, 8].map(|n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
        });
        let netlib = cfg!(any(feature = "netlib-static", feature = "netlib-system"));
        for (keys, slices) in [
            ([(1, 2), (1, 1), (1, 2)], 5),
            ([(2, 1), (1, 1), (2, 1)], 7),
            ([(3, 2), (3, 1), (3, 2)], 9),
            ([(3, 1), (1, 1), (3, 1)], 9),
        ] {
            let [reference, tiled] = pools.each_ref().map(|pool| {
                pool.install(|| {
                    let bytes = cache.blocks.len() as u128 * size_of::<C>() as u128;
                    let mut batch = plan_batch(&model, bytes, Some(1), &keys).unwrap();
                    assert_eq!(batch.keys, &keys);
                    assert_eq!(batch.grid.slices(), slices);
                    assert!(batch.grid.points_per_slice() >= 20);
                    assert_eq!(
                        batch.schedule,
                        if netlib || pool.current_num_threads() == 1 {
                            Schedule::Slabs(1)
                        } else if slices < pool.current_num_threads() {
                            Schedule::Points(8)
                        } else {
                            Schedule::Slabs(8)
                        }
                    );
                    batch.inverse(&cache, 4., false).unwrap()
                })
            });
            assert_ne!(
                reference.index_axis(Axis(1), 0),
                reference.index_axis(Axis(1), 1)
            );
            assert_ne!(
                reference.index_axis(Axis(0), 0),
                reference.index_axis(Axis(0), 1)
            );
            assert_eq!(
                reference.index_axis(Axis(0), 0),
                reference.index_axis(Axis(0), 2)
            );
            assert_eq!(reference, tiled);
        }
    }

    #[test]
    fn prefix_budget_counts_one_master_and_each_volume_on_its_grid() {
        let mut model =
            Model::<false, 1>::tb_model(array![[1.]], array![[0.], [0.5]], None).unwrap();
        model.set_hop(1., 0, 1, &array![1], None);
        let keys = [
            (1, 1),
            (2, 1),
            (3, 1),
            (1, 1),
            (7, 1),
            (2, 1),
            (6, 1),
            (7, 1),
        ];
        let limit = KSPACE_MEMORY_HARD_LIMIT.min(isize::MAX as u128);
        for len in 2..=keys.len() {
            let order = keys[..len].iter().map(|&(n, _)| n).max().unwrap();
            let grid = KspaceGrid::for_polynomial(&model.hamR, 1, order + 1).unwrap();
            let plan = model.effective_plan(order, 1).unwrap();
            let mut budget = model.workspace_for_cache(0, order).unwrap();
            budget.requests = len;
            let (_, bytes) =
                workspace_schedule_limit(&grid, 3, 2, plan.scratch_blocks, Some(budget));
            let batch = plan_batch(&model, limit - bytes, Some(1), &keys).unwrap();
            assert_eq!(batch.keys, &keys[..len]);
            assert_eq!(batch.grid.shape(), grid.shape());
            assert!(matches!(batch.plans, Plans::Prefix(p) if p.key() == (order,1)));
            // Only one byte less headroom: price the *admitted* requests, not
            // a discarded later high-order probe or the full unbroken run.
            let shorter = plan_batch(&model, limit - bytes + 1, Some(1), &keys);
            assert_eq!(shorter.map(|b| b.keys.len()).unwrap_or(1), len - 1);
        }
    }

    #[test]
    fn batch_admission_counts_volumes_plans_and_the_largest_recursive_scratch() {
        let model = Model::<false, 1>::tb_model(array![[1.]], array![[0.], [0.5]], None).unwrap();
        let grid = KspaceGrid::for_polynomial(&model.hamR, 1, 2).unwrap();
        let (first, second) = ((1, 3), (6, 1));
        let scratch = model
            .effective_plan(second.0, second.1)
            .unwrap()
            .scratch_blocks;
        assert!(
            scratch
                > model
                    .effective_plan(first.0, first.1)
                    .unwrap()
                    .scratch_blocks
        );
        // At admission the two plans coexist (including the old one-slot
        // header allocation during growth); their scratch tables do not.
        let plan_bytes = 3 * size_of::<recursive::Plan>() + (first.0 + 1) * size_of::<f64>();
        let mut mixed = model
            .workspace_for_cache(plan_bytes as u128, second.0)
            .unwrap();
        mixed.requests = 2;
        let (_, bytes) = workspace_schedule_limit(&grid, 7, 2, scratch, Some(mixed));
        let (_, one_volume) = workspace_schedule_limit(
            &grid,
            7,
            2,
            scratch,
            Some(SweepWorkspace {
                requests: 1,
                ..mixed
            }),
        );
        assert_eq!(
            bytes - one_volume,
            (grid.total_points() * 2 * 2 * size_of::<C>()) as u128
        );
        let limit = KSPACE_MEMORY_HARD_LIMIT.min(isize::MAX as u128);
        let keys = [first, second];
        let (plans, h, schedule) =
            independent_plans(&model, limit - bytes, &grid, keys.into_iter()).unwrap();
        assert_eq!((plans.len(), h, schedule), (2, 3, Schedule::Slabs(1)));
        let (plans, _, _) =
            independent_plans(&model, limit - bytes + 1, &grid, keys.into_iter()).unwrap();
        assert_eq!(plans.len(), 1);
    }

    #[test]
    fn sweep_workspace_counts_shared_cache_and_one_emitted_position_array() {
        let input = array![[0, 0, 0], [-3, -3, -3], [3, 3, 3]];
        let grid = KspaceGrid::for_polynomial(&input, 3, 2).unwrap();
        let (nsta, requests) = (64, 2);
        let limit = KSPACE_MEMORY_HARD_LIMIT.min(isize::MAX as u128);
        let batch = SweepWorkspace {
            requests,
            cache_bytes: 0,
            has_position: false,
        };
        let scratch = recursive::Plan::new(2, 1, nsta).unwrap().scratch_blocks;
        let (_, without_position) = workspace_schedule_limit(&grid, 3, nsta, scratch, Some(batch));
        let batch = SweepWorkspace {
            has_position: true,
            ..batch
        };
        let (_, with_position) = workspace_schedule_limit(&grid, 3, nsta, scratch, Some(batch));
        let position_bytes =
            grid.total_points() as u128 * 3 * (nsta as u128).pow(2) * size_of::<C>() as u128;
        assert!(with_position > without_position);
        // Assembly scratch is not live during position materialization.
        assert!(with_position - without_position < position_bytes);

        let batch = SweepWorkspace {
            cache_bytes: limit - with_position,
            ..batch
        };
        assert!(
            workspace_schedule_limit(&grid, 3, nsta, scratch, Some(batch))
                .0
                .is_some()
        );
        let batch = SweepWorkspace {
            cache_bytes: batch.cache_bytes + 1,
            ..batch
        };
        assert_eq!(
            workspace_schedule_limit(&grid, 3, nsta, scratch, Some(batch)).0,
            None
        );
        assert!(
            workspace_schedule_limit(
                &grid,
                3,
                nsta,
                scratch,
                Some(SweepWorkspace {
                    has_position: false,
                    ..batch
                })
            )
            .0
            .is_some()
        );
    }

    #[test]
    fn sweep_workspace_caps_active_and_static_singletons() {
        let limit = KSPACE_MEMORY_HARD_LIMIT.min(isize::MAX as u128);
        let grid = KspaceGrid::for_polynomial(&array![[0, 0]], 2, 2).unwrap();
        let single = SweepWorkspace {
            requests: 1,
            cache_bytes: limit,
            has_position: true,
        };
        let scratch = recursive::Plan::new(4, 1, 2).unwrap().scratch_blocks;
        assert!(
            workspace_schedule_limit(&grid, 3, 2, scratch, None)
                .0
                .is_some()
        );
        assert_eq!(
            workspace_schedule_limit(&grid, 3, 2, scratch, Some(single)).0,
            None
        );

        let (rows, nsta) = (8, 5);
        let output_row_bytes =
            (1 + 2) * 5 * 5 * size_of::<C>() + 2 * size_of::<isize>() + size_of::<usize>();
        let single = SweepWorkspace {
            cache_bytes: limit - (rows * output_row_bytes) as u128,
            ..single
        };
        assert!(single.check_static_output(rows, nsta, 2).is_ok());
        assert!(single.check_static_output(rows + 1, nsta, 2).is_err());

        // Input cache, output, and five co-live matrices for an offsite pair.
        let wide_no_position = SweepWorkspace {
            cache_bytes: 3 * 20_000_u128.pow(2) * size_of::<C>() as u128,
            has_position: false,
            ..single
        };
        assert!(wide_no_position.check_static_output(3, 20_000, 1).is_err());
    }
}
