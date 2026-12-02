//! References and state-lifetime checks for the recursive fast paths.

use super::*;
use ndarray::Array4;

fn dense_series(h: usize, d: usize, seed: usize) -> Series {
    let mut series = Series::new(h, d);
    for ((slot, i, j), z) in series.data.indexed_iter_mut() {
        *z = C::new(
            ((7 * slot + 3 * i + 11 * j + seed) % 23) as f64 / 32.0 - 0.25,
            ((5 * slot + 13 * i + 2 * j + 3 * seed) % 19) as f64 / 64.0 - 0.125,
        );
    }
    series.refresh();
    series
}

fn impose_parity(series: &mut Series, sign: f64) {
    let (slots, d, _) = series.data.dim();
    let h = slots / 2;
    for m in 1..=h {
        for i in 0..d {
            for j in 0..d {
                series.data[[h - m, i, j]] = series.data[[h + m, j, i]].conj() * sign;
            }
        }
    }
    for i in 0..d {
        let diagonal = series.data[[h, i, i]];
        series.data[[h, i, i]] = if sign == 1.0 {
            C::new(diagonal.re, 0.0)
        } else {
            C::new(0.0, diagonal.im)
        };
        for j in i + 1..d {
            series.data[[h, j, i]] = series.data[[h, i, j]].conj() * sign;
        }
    }
    series.refresh();
}

// Deliberately evaluate every ordered pair using ordinary matrix products:
// no activity cache, zero-block skips, unordered folding or adjoint reuse.
fn reference_commutator(left: ArrayView3<'_, C>, right: ArrayView3<'_, C>) -> Array3<C> {
    let d = left.shape()[1];
    let mut out = Array3::zeros((left.shape()[0] + right.shape()[0] - 1, d, d));
    for (i, a) in left.outer_iter().enumerate() {
        for (j, b) in right.outer_iter().enumerate() {
            let commutator = a.dot(&b) - b.dot(&a);
            out.index_axis_mut(Axis(0), i + j)
                .scaled_add(C::new(1.0, 0.0), &commutator);
        }
    }
    out
}

fn assert_close(actual: ArrayView3<'_, C>, expected: ArrayView3<'_, C>) {
    assert_eq!(actual.dim(), expected.dim());
    for (index, &a) in actual.indexed_iter() {
        let b = expected[index];
        let error = (a - b).norm();
        assert!(
            error.is_finite() && error <= 2e-13 * (1.0 + b.norm()),
            "{index:?}: {a} != {b}, error {error:e}"
        );
    }
}

#[test]
fn generic_and_paired_convolutions_match_ordered_matrix_products() {
    let d = 3;
    for ha in 0..=2 {
        for hb in 0..=2 {
            for paired in [false, true] {
                let mut left = dense_series(ha, d, 2);
                let mut right = dense_series(hb, d, 7);
                if paired {
                    // The production contract is anti-Hermitian S on the left,
                    // Hermitian V/E/T on the right, including their zero modes.
                    impose_parity(&mut left, -1.0);
                    impose_parity(&mut right, 1.0);
                }
                for sparse in [false, true] {
                    if sparse {
                        left.data.index_axis_mut(Axis(0), ha).fill(C::new(0.0, 0.0));
                        left.refresh();
                    }
                    let reference = reference_commutator(left.data.view(), right.data.view());
                    for weight in [1.0, -0.375] {
                        // Nonzero initial contents also test the additive contract.
                        let base = C::new(0.25, 0.0);
                        let expected = reference.mapv(|z| z * weight + base);
                        let mut full = Array3::from_elem(expected.dim(), base);
                        let mut mean = Array3::from_elem((1, d, d), base);
                        let mut products = [Array2::zeros((d, d)), Array2::zeros((d, d))];
                        add_commutator(
                            &left,
                            &right,
                            full.view_mut(),
                            weight,
                            paired,
                            &mut products,
                        );
                        add_commutator(
                            &left,
                            &right,
                            mean.view_mut(),
                            weight,
                            paired,
                            &mut products,
                        );
                        assert_close(full.view(), expected.view());
                        assert_close(
                            mean.view(),
                            expected.slice_axis(Axis(0), Slice::from(ha + hb..=ha + hb)),
                        );
                        if paired {
                            assert!(exact_hermitian_series(full.view()));
                            assert!(exact_hermitian_series(mean.view()));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn first_commutator_unordered_fold_matches_full_ordered_reference() {
    let d = 3;
    for h in 0..=3 {
        for paired in [false, true] {
            let mut input = dense_series(h, d, 5);
            if paired {
                impose_parity(&mut input, 1.0);
            }
            // This kernel takes V, not H: its zero harmonic must vanish.
            input.data.index_axis_mut(Axis(0), h).fill(C::new(0.0, 0.0));
            input.refresh();
            let mut s1 = input.data.clone();
            for (slot, mut matrix) in s1.outer_iter_mut().enumerate() {
                let m = slot as isize - h as isize;
                if m != 0 {
                    matrix.mapv_inplace(|z| -z / m as f64);
                }
            }
            let reference = reference_commutator(s1.view(), input.data.view());
            for scale in [0.5, -0.625] {
                let expected = reference.mapv(|z| z * scale);
                let mut full = Array3::zeros(expected.dim());
                let mut mean = Array3::zeros((1, d, d));
                let mut products = [Array2::zeros((d, d)), Array2::zeros((d, d))];
                add_first_commutator(&input, full.view_mut(), scale, paired, &mut products);
                add_first_commutator(&input, mean.view_mut(), scale, paired, &mut products);
                assert_close(full.view(), expected.view());
                assert_close(
                    mean.view(),
                    expected.slice_axis(Axis(0), Slice::from(2 * h..=2 * h)),
                );
                if paired {
                    assert!(exact_hermitian_series(full.view()));
                    assert!(exact_hermitian_series(mean.view()));
                }
            }
        }
    }
}

#[test]
fn exact_adjoint_gate_rejects_one_ulp_and_nonhermitian_static_block() {
    let mut input = dense_series(2, 3, 3);
    impose_parity(&mut input, 1.0);
    assert!(exact_hermitian_series(input.data.view()));
    let original = input.data[[1, 0, 1]];
    input.data[[1, 0, 1]].re = original.re.next_up();
    assert!(!exact_hermitian_series(input.data.view()));
    input.data[[1, 0, 1]] = original;
    assert!(exact_hermitian_series(input.data.view()));
    input.data[[2, 0, 0]].im = 0.125;
    assert!(!exact_hermitian_series(input.data.view()));
}

#[test]
fn normalization_can_hide_raw_adjoint_mismatch() {
    // Adjacent raw inputs can normalize to the same f64. Exact reuse must be
    // decided on the raw harmonics, not accidentally certified by this rounding.
    let mut input = dense_series(2, 3, 3);
    impose_parity(&mut input, 1.0);
    let value: f64 = 0.10000000000000003;
    input.data[[3, 1, 0]].re = value;
    input.data[[1, 0, 1]].re = value.next_up();
    let normalized = input.data.mapv(|z| C::new(z.re / 3.0, z.im / 3.0));
    assert_eq!(value / 3.0, value.next_up() / 3.0);
    assert!(!exact_hermitian_series(input.data.view()));
    assert!(exact_hermitian_series(normalized.view()));
}

fn assert_cached_activity(series: &Series) {
    assert_eq!(series.nonzero.len(), series.data.shape()[0]);
    for (&cached, block) in series.nonzero.iter().zip(series.data.outer_iter()) {
        let expected = block.iter().any(|z| z.re != 0.0 || z.im != 0.0);
        assert_eq!(cached, expected);
    }
}

#[test]
fn refreshing_activity_clears_stale_blocks_without_validating_components() {
    let mut series = Series::new(1, 2);
    assert_eq!(series.nonzero, [false, false, false]);
    series.data[[0, 0, 0]] = C::new(3.0, -0.125);
    series.data[[2, 1, 0]] = C::new(0.0, 0.5);
    series.refresh();
    assert_eq!(series.nonzero, [true, false, true]);
    series.data.fill(C::new(0.0, -0.0));
    series.data[[1, 0, 1]] = C::new(-0.0625, 0.25);
    series.refresh();
    assert_eq!(series.nonzero, [false, true, false]);
    for active in [
        f64::from_bits(1),
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        for z in [C::new(active, 0.0), C::new(0.0, active)] {
            series.data.fill(C::new(0.0, 0.0));
            series.refresh();
            // Activity is not a finite/range validator: all these entries are
            // nonzero, even when their components are subnormal or nonfinite.
            series.data[[2, 1, 1]] = z;
            series.refresh();
            assert_eq!(series.nonzero, [false, false, true]);
            assert_cached_activity(&series);
        }
    }
    series.data.fill(C::new(0.0, 0.0));
    series.refresh();
    assert_eq!(series.nonzero, [false, false, false]);
}

#[test]
fn dense_sparse_dense_points_reuse_scratch_in_serial_and_rayon_pools() {
    let pools: Vec<_> = [1, 4]
        .into_iter()
        .map(|threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
        })
        .collect();
    let d = 3;
    // Within one slab the same scratch sees dense -> sparse -> dense, even
    // when the caller is running in a multi-thread pool.
    let points = 33;
    for h in 0..=2 {
        let mut input = Array4::zeros((2 * h + 1, points, d, d));
        for point in 0..points {
            let mut data = dense_series(h, d, point + 1);
            impose_parity(&mut data, 1.0);
            if point % 3 == 1 {
                data.data.fill(C::new(0.0, 0.0));
                data.data[[h, 0, 0]] = C::new(0.25, 0.0);
                data.data[[h, 1, 1]] = C::new(-0.375, 0.0);
            } else if point % 3 == 2 {
                // Exercise switching the adjoint fast path off and on as well.
                data.data[[0, 0, 1]] += C::new(0.03125, -0.046875);
                assert!(!exact_hermitian_series(data.data.view()));
            }
            input.index_axis_mut(Axis(1), point).assign(&data.data);
        }
        for order in 0..=6 {
            let plan = Plan::new(order, h as isize, d).unwrap();
            let omega = 4.25;
            let mut expected = Array3::zeros((points, d, d));
            for (point, mut target) in expected.outer_iter_mut().enumerate() {
                Scratch::new(&plan, d)
                    .solve(&plan, input.index_axis(Axis(1), point), omega, &mut target)
                    .unwrap();
            }
            let mut scratch = Scratch::new(&plan, d);
            let mut reused = Array2::zeros((d, d));
            for point in 0..points {
                reused.fill(C::new(f64::NAN, f64::NAN));
                scratch
                    .solve(
                        &plan,
                        input.index_axis(Axis(1), point),
                        omega,
                        &mut reused.view_mut(),
                    )
                    .unwrap();
                assert_eq!(
                    reused.view(),
                    expected.index_axis(Axis(0), point),
                    "order {order}, h={h}, point={point}"
                );
                for series in std::iter::once(&scratch.input)
                    .chain(&scratch.generators)
                    .chain(&scratch.effective)
                    .chain(scratch.nested.iter().flatten().filter_map(Option::as_ref))
                {
                    assert_cached_activity(series);
                }
                if point % 3 == 1 || order == 0 || h == 0 {
                    assert!(reused.iter().all(|&z| z == C::new(0.0, 0.0)));
                }
            }
            for pool in &pools {
                let mut actual = Array3::from_elem((points, d, d), C::new(f64::NAN, f64::NAN));
                pool.install(|| plan.assemble(input.view(), omega, actual.view_mut()))
                    .unwrap();
                assert_eq!(
                    actual,
                    expected,
                    "order {order}, h={h}, threads={}",
                    pool.current_num_threads()
                );
            }
        }
    }
}

// MKL_NUM_THREADS=1 cargo test --release --features intel-mkl-system --lib \
//     recursive_per_k_timing -- --ignored --nocapture
// Override RUSTB_RECURSIVE_{ORDER,D,H,SAMPLES}; ORDER=6 defaults to D=20.
#[cfg(all(
    not(debug_assertions),
    any(feature = "intel-mkl-system", feature = "intel-mkl-static")
))]
#[test]
#[ignore = "manual per-k timing; pin MKL_NUM_THREADS=1"]
fn recursive_per_k_timing() {
    use std::{hint::black_box, time::Instant};

    let setting = |key: &str, default: usize| {
        std::env::var_os(format!("RUSTB_RECURSIVE_{key}")).map_or(default, |s| {
            s.to_str().unwrap().parse::<usize>().expect(key)
        })
    };
    let order = setting("ORDER", 3);
    let d = setting("D", if order == 6 { 20 } else { 80 });
    let h = setting("H", 2);
    let samples = setting("SAMPLES", 7);
    assert!(order > 0 && d > 0 && h > 0 && samples > 0);
    let plan = Plan::new(order, h.try_into().unwrap(), d).unwrap();
    let mut input = dense_series(h, d, 3);
    impose_parity(&mut input, 1.0);
    let mut scratch = Scratch::new(&plan, d);
    let mut out = Array2::zeros((d, d));
    for mode in ["exact", "generic"] {
        if mode == "generic" {
            // One ULP disables adjoint reuse without changing the workload shape.
            let x = &mut input.data[[0, 0, 0]].re;
            *x = x.next_up();
        }
        assert_eq!(exact_hermitian_series(input.data.view()), mode == "exact");
        let mut timings = Vec::with_capacity(samples);
        let mut checksum = 0.0;
        for rep in 0..=samples {
            let start = Instant::now();
            scratch
                .solve(
                    &plan,
                    black_box(input.data.view()),
                    4.25,
                    &mut out.view_mut(),
                )
                .unwrap();
            let ms = start.elapsed().as_secs_f64() * 1e3;
            checksum = black_box(&out).iter().map(|z| z.norm_sqr()).sum::<f64>();
            assert!(checksum.is_finite());
            if rep == 0 {
                eprintln!("{mode} warm-up: {ms:.3} ms (excluded)");
            } else {
                timings.push(ms);
            }
        }
        timings.sort_unstable_by(f64::total_cmp);
        let median = (timings[(samples - 1) / 2] + timings[samples / 2]) / 2.0;
        eprintln!(
            "{mode} order={order} d={d} h={h} samples={samples} median={median:.3} ms/k checksum={checksum:.16e}"
        );
    }
}

#[test]
fn scratch_payload_and_metadata_fit_budget_without_dead_terminal_tables() {
    let small_cases =
        (0..=10).flat_map(|order| (0..=3).flat_map(move |h| [1, 2, 5].map(|d| (order, h, d))));
    // Make activity storage and matrix payload separately dominate header slack.
    for (order, h, d) in small_cases.chain([(6, 257, 1), (2, 1, 64)]) {
        let plan = Plan::new(order, h as isize, d).unwrap();
        let scratch = Scratch::new(&plan, d);
        assert_eq!(scratch.generators.len(), order);
        assert_eq!(scratch.effective.len(), order.max(1));
        assert_eq!(scratch.nested.len(), order.saturating_sub(1));
        assert_eq!(scratch.mean.dim(), (1, d, d));
        // Every table keeps only the harmonics that can still reach P_0.
        let final_degree = order + 1;
        let window = |degree: usize| h * degree.min(final_degree.saturating_sub(degree));
        // Orders 0 and 1 never enter the phi loop, so work stays minimal.
        let work_blocks = if order <= 1 {
            1
        } else {
            2 * h * order.div_ceil(2) + 1
        };
        assert_eq!(scratch.work.dim(), (work_blocks, d, d));
        for (a, series) in scratch.generators.iter().enumerate() {
            assert_eq!(series.data.dim(), (2 * window(a + 1) + 1, d, d));
        }
        for series in &scratch.effective {
            assert_eq!(series.data.dim(), (1, d, d));
        }
        // Count actual vector capacities and Array/Series headers, not
        // the planner's closed-form estimate. Scratch owns input inline.
        let mut bytes = size_of::<Scratch>()
            + scratch.generators.capacity() * size_of::<Series>()
            + scratch.effective.capacity() * size_of::<Series>()
            + scratch.nested.capacity() * size_of::<Vec<Option<Series>>>();
        for (index, row) in scratch.nested.iter().enumerate() {
            let n = index + 1;
            assert!(n < order, "final T[:,N] must not be allocated");
            assert_eq!(row.len(), n);
            bytes += row.capacity() * size_of::<Option<Series>>();
            for (index, entry) in row.iter().enumerate() {
                let r = index + 1;
                assert_eq!(entry.is_some(), n + 1 < order || r % 2 == 1);
                if let Some(series) = entry {
                    assert_eq!(series.data.dim(), (2 * window(n + 1) + 1, d, d));
                }
            }
        }
        for series in std::iter::once(&scratch.input)
            .chain(&scratch.generators)
            .chain(&scratch.effective)
            .chain(scratch.nested.iter().flatten().filter_map(Option::as_ref))
        {
            bytes +=
                series.data.len() * size_of::<C>() + series.nonzero.capacity() * size_of::<bool>();
        }
        bytes += (scratch.mean.len()
            + scratch.work.len()
            + scratch
                .products
                .iter()
                .map(|matrix| matrix.len())
                .sum::<usize>())
            * size_of::<C>();
        let budget = plan.scratch_blocks * (d * d * size_of::<C>()) as u128;
        assert!(
            bytes as u128 <= budget,
            "order={order}, h={h}, d={d}: {bytes} > {budget}"
        );
    }
}
