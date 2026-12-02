//! Ordered, memory-bounded batches of effective-model corrections.

use super::*;
use ndarray::Array5;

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
    while let Some(&(order, _)) = requests.first() {
        // Keep order-two FFTs separate: only they may construct negative
        // harmonics and symmetrize H_0 instead of transforming both sides.
        let compatible = |&(next, h): &(usize, isize)| {
            next > 0 && (next == 2) == (order == 2) && first_active.is_some_and(|m| m <= h)
        };
        let mut batch_len = 1;
        // If speculative planning fails, let the single-key solver perform
        // its checks in their usual order. Budget indices before copying them.
        if requests.len() >= 2
            && requests[..2].iter().all(compatible)
            && model.workspace_for_cache(cache_bytes, order).is_ok()
            && let Ok(grid) = KspaceGrid::for_polynomial(&model.hamR, DIM, order + 1)
        {
            let (mut plans, used_h, slabs) = batch_plans(
                model,
                cache_bytes,
                &grid,
                requests.iter().copied().take_while(compatible),
            );
            if plans.len() >= 2 {
                batch_len = plans.len();
                let rows = model.sorted_effective_rows();
                let pairing = if order == 2 {
                    model.paired_order_two_fft(cache, used_h, &rows)
                } else {
                    Ok(false)
                };
                // A later key may fail its pairing check or recursion. Drop
                // the batch and replay these requests singly in that case:
                // earlier callbacks (including their errors) take precedence.
                if let Ok(mut volumes) = pairing.and_then(|paired| {
                    for plan in &mut plans {
                        plan.paired_fft = paired;
                    }
                    inverse_sweep(&grid, cache, used_h, &plans, drive.omega0_ev, slabs)
                }) {
                    let h0 = cache.harmonic_blocks(0);
                    for (&key, volume) in requests[..batch_len].iter().zip(volumes.outer_iter_mut())
                    {
                        let mut accumulator = model.effective_accumulator(key.0, key.1)?;
                        gather_correction(&grid, volume, &mut accumulator)?;
                        let (ham, ham_r) = model.finish_effective_correction(
                            accumulator,
                            &rows,
                            h0.view(),
                            false,
                        )?;
                        visit(key, model.floquet_effective_output(ham, ham_r)?)?;
                    }
                    requests = &requests[batch_len..];
                    continue;
                }
            }
        }
        for &key in &requests[..batch_len] {
            let plan = model.effective_plan(key.0, key.1)?;
            let (ham, ham_r) =
                model.floquet_effective_blocks_kspace(drive, cache, has_ac, false, plan)?;
            visit(key, model.floquet_effective_output(ham, ham_r)?)?;
        }
        requests = &requests[batch_len..];
    }
    Ok(())
}

/// Admit a consecutive prefix. An incompatible grid, oversized workspace or
/// invalid later plan ends this batch, not the callbacks for its prefix.
fn batch_plans<const SPIN: bool, const DIM: usize, R: RMatrixData>(
    model: &Model<SPIN, DIM, R>,
    cache_bytes: u128,
    grid: &KspaceGrid,
    requests: impl Iterator<Item = (usize, isize)>,
) -> (Vec<recursive::Plan>, isize, usize) {
    let mut plans = Vec::<recursive::Plan>::new();
    let mut cache_and_coefficients = cache_bytes;
    let (mut used_h, mut scratch, mut slabs) = (0, 0, 0);
    let mut previous_order = None;
    for (order, h) in requests {
        if previous_order != Some(order)
            && !KspaceGrid::shape_for_polynomial(&model.hamR, DIM, order + 1)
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
        let (next_slabs, _) = workspace_slab_limit(
            grid,
            (2 * next_h + 1) as usize,
            model.nsta(),
            next_scratch,
            Some(budget),
        );
        if next_slabs == 0 {
            break;
        }
        plans.reserve_exact(capacity - plans.len());
        plans.push(plan);
        cache_and_coefficients += (order as u128 + 1) * size_of::<f64>() as u128;
        (used_h, scratch, slabs) = (next_h, next_scratch, next_slabs);
        previous_order = Some(order);
    }
    (plans, used_h, slabs)
}

fn inverse_sweep(
    grid: &KspaceGrid,
    cache: &FloquetHarmonicCache,
    used_h: isize,
    plans: &[recursive::Plan],
    omega: f64,
    concurrent: usize,
) -> Result<Array5<C>> {
    let nsta = cache.blocks.len_of(Axis(2));
    let slices = grid.slices();
    let lanes = grid.points_per_slice();
    // Request-major volumes keep the final-axis inverse standard layout.
    // Split the slab axis to give each task disjoint writes into every volume.
    let mut volumes = Array5::zeros((plans.len(), slices, lanes, nsta, nsta));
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
        .try_for_each(|(first, mut part)| -> Result<()> {
            let mut harmonics = Array4::zeros(((2 * used_h + 1) as usize, lanes, nsta, nsta));
            let mut scratch = recursive::SlabScratch::default();
            for (i, mut dst) in part.axis_iter_mut(Axis(1)).enumerate() {
                transform::slice_harmonics_into(
                    cache,
                    used_h,
                    nsta,
                    grid,
                    first + i,
                    harmonics.view_mut(),
                    plans[0].paired_fft,
                )?;
                for (plan, mut slab) in plans.iter().zip(dst.outer_iter_mut()) {
                    let h = plan.key().1;
                    let window = harmonics.slice(s![used_h - h..=used_h + h, .., .., ..]);
                    plan.assemble_slab(window, omega, slab.view_mut(), &mut scratch)?;
                    transform::inverse_slice_inplace(slab, grid)?;
                }
            }
            Ok(())
        })?;
    Ok(volumes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn shared_fft_batch_solves_centered_windows_without_a_singleton_retry() {
        let grid = KspaceGrid::for_polynomial(&array![[0]], 1, 6).unwrap();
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
        let plans = [(4, 2), (5, 1), (4, 2)].map(|(n, h)| recursive::Plan::new(n, h, 2).unwrap());
        let w: f64 = 8.;
        let output = inverse_sweep(&grid, &cache, 2, &plans, w, 1).unwrap();
        let expected_z = -1. / w + 1. / w.powi(3) - 2. / w.powi(5);
        assert!((output[[1, 0, 0, 0, 0]] - expected_z).norm() < 1e-14);
        assert!((output[[1, 0, 0, 1, 1]] + expected_z).norm() < 1e-14);
        assert!((output[[0, 0, 0, 0, 0]] - expected_z).norm() > 1e-3);
        assert_eq!(output.index_axis(Axis(0), 0), output.index_axis(Axis(0), 2));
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
        let (_, bytes) = workspace_slab_limit(&grid, 7, 2, scratch, Some(mixed));
        let (_, one_volume) = workspace_slab_limit(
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
        let (plans, h, slabs) = batch_plans(&model, limit - bytes, &grid, keys.into_iter());
        assert_eq!((plans.len(), h, slabs), (2, 3, 1));
        let (plans, _, _) = batch_plans(&model, limit - bytes + 1, &grid, keys.into_iter());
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
        let (_, without_position) = workspace_slab_limit(&grid, 3, nsta, scratch, Some(batch));
        let batch = SweepWorkspace {
            has_position: true,
            ..batch
        };
        let (_, with_position) = workspace_slab_limit(&grid, 3, nsta, scratch, Some(batch));
        let position_bytes =
            grid.total_points() as u128 * 3 * (nsta as u128).pow(2) * size_of::<C>() as u128;
        assert!(with_position > without_position);
        // Assembly scratch is not live during position materialization.
        assert!(with_position - without_position < position_bytes);

        let batch = SweepWorkspace {
            cache_bytes: limit - with_position,
            ..batch
        };
        assert!(workspace_slab_limit(&grid, 3, nsta, scratch, Some(batch)).0 > 0);
        let batch = SweepWorkspace {
            cache_bytes: batch.cache_bytes + 1,
            ..batch
        };
        assert_eq!(
            workspace_slab_limit(&grid, 3, nsta, scratch, Some(batch)).0,
            0
        );
        assert!(
            workspace_slab_limit(
                &grid,
                3,
                nsta,
                scratch,
                Some(SweepWorkspace {
                    has_position: false,
                    ..batch
                })
            )
            .0 > 0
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
        assert!(workspace_slab_limit(&grid, 3, 2, scratch, None).0 > 0);
        assert_eq!(
            workspace_slab_limit(&grid, 3, 2, scratch, Some(single)).0,
            0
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
