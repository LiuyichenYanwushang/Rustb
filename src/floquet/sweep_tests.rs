use crate::{
    Floquet, FloquetDrive, FloquetEffectiveOptions, FloquetTruncation, Gauge, HasRMatrix,
    LightMode, Model, NoRMatrix, RMatrixData, TbError, find_R,
};
use ndarray::{Array2, ArrayView2, Axis, array, s};
use num_complex::Complex64 as C;
use rayon::ThreadPoolBuilder;

const REQUESTS: &[(usize, isize)] = &[
    (1, 4),
    (2, 2),
    (2, 1),
    (2, 4),
    (4, 1),
    (2, 1),
    (4, 1),
    (3, 1),
    (0, 9),
    (3, 0),
    (3, 2),
    (4, 3),
    (3, 2),
    (5, 0),
    (0, isize::MAX), // The time average must not inflate the shared window.
];

fn model<R: RMatrixData>() -> Model<false, 2, R> {
    let mut model = Model::new(
        array![[1.0, 0.0], [0.0, 1.0]],
        array![[0.0, 0.0], [0.23, 0.31]],
        None,
    )
    .unwrap();
    model.set_onsite(&array![0.33, -0.27], None).unwrap();
    model
        .set_hop(C::new(0.61, 0.17), 0, 1, &array![0, 0], None)
        .unwrap();
    model
        .set_hop(C::new(-0.7, 0.21), 0, 1, &array![1, 0], None)
        .unwrap();
    model
        .set_hop(C::new(0.46, -0.13), 0, 1, &array![0, 1], None)
        .unwrap();
    model
}

fn drive() -> FloquetDrive {
    FloquetDrive::with_modes(
        4.7,
        vec![
            LightMode::new(1, array![C::new(0.82, 0.13), C::new(0.19, 0.92)]),
            LightMode::new(2, array![C::new(0.25, -0.35), C::new(-0.44, 0.15)]),
        ],
    )
}

fn assert_mixed_window_changes<R: RMatrixData>(model: &Model<false, 2, R>, drive: &FloquetDrive) {
    // The m′=−m=±1 terms involve H_{±2} and must be absent at h=1.
    // Use the public Sambe blocks to show their inclusion would be detectable.
    let sambe = model
        .driven(drive)
        .sambe(&FloquetTruncation::new(1))
        .unwrap();
    let h = sambe.gen_ham(&array![0.17, -0.23], Gauge::Lattice);
    let block = |n: usize, m: usize| h.slice(s![2 * n..2 * (n + 1), 2 * m..2 * (m + 1)]);
    let comm = |a: ArrayView2<'_, C>, b: ArrayView2<'_, C>| a.dot(&b) - b.dot(&a);
    let mixed = comm(block(1, 0), comm(block(0, 2), block(1, 0)).view())
        + comm(block(0, 1), comm(block(2, 0), block(0, 1)).view());
    assert!(mixed.iter().any(|z| z.norm() > 1e-3));
}

fn assert_matches_standalone<const DIM: usize, R: RMatrixData + Send>(
    model: &Model<false, DIM, R>,
    drive: &FloquetDrive,
    requests: &[(usize, isize)],
) {
    let pools = [1, 4].map(|n| ThreadPoolBuilder::new().num_threads(n).build().unwrap());
    let references = pools[0].install(|| {
        requests
            .iter()
            .map(|&(order, h)| {
                let options = FloquetEffectiveOptions::new()
                    .with_order(order)
                    .with_harmonic_max(h);
                model.driven(drive).effective(Some(&options)).unwrap()
            })
            .collect::<Vec<_>>()
    });

    for pool in pools {
        pool.install(|| {
            let mut seen = Vec::new();
            model
                .driven(drive)
                .sweep(requests, |key, actual| {
                    assert_eq!(key, requests[seen.len()]);
                    let expected = &references[seen.len()];
                    assert_eq!(actual.hamR, expected.hamR, "support for {key:?}");
                    assert!(actual.hamR.row(0).iter().all(|&r| r == 0));
                    assert_eq!(actual.ham.dim(), expected.ham.dim());
                    for (idx, &want) in expected.ham.indexed_iter() {
                        let got = actual.ham[idx];
                        assert!(
                            (got - want).norm() < 2e-11,
                            "{key:?} {idx:?}: {got} != {want}"
                        );
                    }
                    if R::HAS_RMATRIX {
                        for (row, r) in actual.hamR.rows().into_iter().enumerate() {
                            let position = actual.rmatrix.as_array4().index_axis(Axis(0), row);
                            if let Some(input) = find_R(&model.hamR, &r) {
                                assert_eq!(
                                    position,
                                    model.rmatrix.as_array4().index_axis(Axis(0), input)
                                );
                            } else {
                                assert!(position.iter().all(|&z| z == C::ZERO));
                            }
                        }
                    }
                    seen.push(key);
                    Ok(())
                })
                .unwrap();
            assert_eq!(seen.as_slice(), requests);
        });
    }
}

#[test]
fn sweep_matches_standalone_without_position() {
    let model = model::<NoRMatrix>();
    let drive = drive();
    assert_mixed_window_changes(&model, &drive);
    assert_matches_standalone(&model, &drive, REQUESTS);
}

#[test]
fn thin_xy_slab_single_and_sweep_match_across_thread_counts() {
    let mut model = Model::<false, 3>::new(
        Array2::eye(3),
        array![[0.0, 0.0, 0.0], [0.23, 0.31, 0.17]],
        None,
    )
    .unwrap();
    model.set_onsite(&array![0.33, -0.27], None).unwrap();
    model.set_hop(0.37, 0, 1, &array![0, 0, 0], None).unwrap();
    model
        .set_hop(C::new(-0.64, 0.18), 0, 1, &array![1, 0, 0], None)
        .unwrap();
    model
        .set_hop(C::new(0.43, 0.28), 1, 0, &array![0, 1, 0], None)
        .unwrap();
    model
        .set_hop(C::new(-0.12, 0.09), 1, 1, &array![2, 1, 0], None)
        .unwrap();
    let drive =
        FloquetDrive::with_modes(4.7, vec![LightMode::new(1, array![C::ONE, C::I, C::ONE])]);

    // Unequal x/y extents and R_z = 0: the highest order has 18 × 9 × 1 points.
    // One mixed-order prefix, two independent order-two plans, then a singleton.
    let requests = [(1, 1), (3, 1), (2, 1), (3, 1), (2, 2), (2, 1), (3, 2)];
    assert_matches_standalone(&model, &drive, &requests);

    let options = FloquetEffectiveOptions::new()
        .with_order(3)
        .with_harmonic_max(2);
    let [serial, parallel] = [1, 4].map(|n| {
        let pool = ThreadPoolBuilder::new().num_threads(n).build().unwrap();
        pool.install(|| model.driven(&drive).effective(Some(&options)))
            .unwrap()
    });
    assert_eq!(parallel.hamR, serial.hamR);
    assert!(
        (&parallel.ham - &serial.ham)
            .iter()
            .all(|z| z.norm() < 2e-11)
    );
    super::kspace_tests::assert_matches_oracle("thin xy slab", &model, &parallel, &drive, 3, 2);
}

#[test]
fn sweep_matches_standalone_with_position_only_rows() {
    let mut model = model::<HasRMatrix>();
    model.set_hop(0.0, 0, 1, &array![1, 1], None).unwrap();
    let plus = find_R(&model.hamR, &array![1, 1]).unwrap();
    let minus = find_R(&model.hamR, &array![-1, -1]).unwrap();
    let position = C::new(0.19, -0.08);
    model.rmatrix[[plus, 0, 0, 1]] = position;
    model.rmatrix[[minus, 0, 1, 0]] = position.conj();
    assert!(
        model
            .ham
            .index_axis(Axis(0), plus)
            .iter()
            .all(|&z| z == C::ZERO)
    );
    let drive = drive();
    assert_mixed_window_changes(&model, &drive);
    assert_matches_standalone(&model, &drive, REQUESTS);
}

#[test]
fn sweep_batches_wide_and_narrow_windows_with_high_position_harmonic() {
    let mut model = Model::<false, 3, HasRMatrix>::new(
        Array2::eye(3),
        array![[0.0, 0.0, 0.0], [0.23, 0.0, 0.31]],
        None,
    )
    .unwrap();
    model.set_onsite(&array![0.33, -0.27], None).unwrap();
    model
        .set_hop(C::new(0.41, -0.03), 0, 1, &array![0, 0, 0], None)
        .unwrap();
    model
        .set_hop(C::new(-0.5, 0.22), 0, 1, &array![0, 0, 1], None)
        .unwrap();
    model.set_hop(0.0, 0, 1, &array![1, 0, 1], None).unwrap();
    for sign in [1, -1] {
        let row = find_R(&model.hamR, &array![sign, 0, sign]).unwrap();
        let i = usize::from(sign < 0);
        model.rmatrix[[row, 2, i, 1 - i]] = C::new(0.13, sign as f64 * 0.17);
    }
    let drive = FloquetDrive::with_modes(
        4.7,
        vec![
            LightMode::new(2, array![C::new(0.82, 0.13), C::ZERO, C::new(0.19, 0.92)]),
            LightMode::new(6, array![C::ZERO, C::ZERO, C::new(0.22, 0.33)]),
        ],
    );
    // The position-only row has an appreciable H_6: the h=6 run uses it,
    // but the narrower recursions sharing the same FFT must not read it.
    let sambe = model
        .driven(&drive)
        .sambe(&FloquetTruncation::new(3))
        .unwrap();
    let row = find_R(&sambe.hamR, &array![1, 0, 1]).unwrap();
    assert!(sambe.ham[[row, 0, 13]].norm() > 0.1);
    assert_matches_standalone(&model, &drive, &[(3, 6), (3, 2), (3, 4), (3, 2)]);
}

#[test]
fn sweep_keeps_forbidden_low_harmonics_exactly_zero() {
    let mut model = Model::<false, 1>::new(array![[2.0]], array![[0.0], [0.5]], None).unwrap();
    model.set_onsite(&array![1.0, -1.0], None).unwrap();
    model.set_hop(1.0, 0, 1, &array![0], None).unwrap();
    let drive = FloquetDrive::with_modes(
        1e-40,
        vec![
            LightMode::new(4, array![C::new(1000.0, 0.0)]),
            LightMode::new(8, array![C::new(1000.0, 0.0)]),
        ],
    );
    let options = FloquetEffectiveOptions::new()
        .with_order(2)
        .with_harmonic_max(1);
    let standalone = model.driven(&drive).effective(Some(&options)).unwrap();

    // The link is periodic in one quarter of the drive period. The wide
    // request forces temporal sampling, but leakage into H_{±1} must not be
    // multiplied by W^-2 for the narrow request.
    let mut checked = false;
    model
        .driven(&drive)
        .sweep(&[(2, 1), (1, 2048)], |key, actual| {
            if key == (2, 1) {
                assert_eq!(actual.hamR, standalone.hamR);
                for i in 0..2 {
                    assert_eq!(actual.ham[[0, i, i]], model.ham[[0, i, i]]);
                    assert_eq!(actual.ham[[0, i, i]], standalone.ham[[0, i, i]]);
                    assert!(
                        (actual.ham[[0, i, 1 - i]] - standalone.ham[[0, i, 1 - i]]).norm() < 2e-11
                    );
                }
                checked = true;
            }
            Ok(())
        })
        .unwrap();
    assert!(checked);
}

#[test]
fn mixed_orders_keep_the_commuting_cosine_drive_zero() {
    let mut model =
        Model::<false, 2, HasRMatrix>::new(Array2::eye(2), Array2::zeros((2, 2)), None).unwrap();
    model.set_hop(0.0, 0, 1, &array![0, 1], None).unwrap();
    for (ry, dipole) in [(0, C::new(0.375, -0.5)), (1, C::new(0.5625, 0.125))] {
        let r = find_R(&model.hamR, &array![0, ry]).unwrap();
        let s = find_R(&model.hamR, &array![0, -ry]).unwrap();
        model.rmatrix[[r, 0, 0, 1]] = dipole;
        model.rmatrix[[s, 0, 1, 0]] = dipole.conj();
    }
    // Every link is transverse: H(k,t) = 2 X_x(k) cos(theta), so H_{±1}
    // are identical, their commutator is zero, and there is no time average.
    // Replacing one transformed side by the other's adjoint can turn spatial
    // roundoff into O(eps/W) or larger terms in the mixed-order prefixes.
    let small = 2.0_f64.powi(-80);
    for (w, amplitude, requests) in [
        (small, 2.0 / small, &[(2, 1), (3, 1), (1, 1)][..]),
        (1.0, 2.0, &[(1, 1), (2, 1)][..]),
        // Now H/W is modest, but restoring units magnifies a spurious mass.
        (2.0_f64.powi(60), 2.0, &[(1, 1), (2, 1)][..]),
    ] {
        let drive = FloquetDrive::with_modes(
            w,
            vec![LightMode::new(1, array![C::I * amplitude, C::ZERO])],
        );
        let mut seen = Vec::new();
        model
            .driven(&drive)
            .sweep(requests, |key, out| {
                // Standalone order two may use the one-sided FFT; other orders
                // must not lose their exact same-sign temporal harmonic identity.
                if key.0 != 2 {
                    assert!(
                        out.ham.iter().all(|&z| z == C::ZERO),
                        "spurious correction at {key:?}, W={w}"
                    );
                } else {
                    let options = FloquetEffectiveOptions::new()
                        .with_order(2)
                        .with_harmonic_max(1);
                    let reference = model.driven(&drive).effective(Some(&options))?;
                    assert_eq!(out.hamR, reference.hamR);
                    assert!(
                        out.ham
                            .iter()
                            .zip(&reference.ham)
                            .all(|(&x, &y)| (x - y).norm() < 1e-12)
                    );
                }
                seen.push(key);
                Ok(())
            })
            .unwrap();
        assert_eq!(seen, requests);
    }
}

#[test]
fn promoted_grid_must_not_hide_a_shorter_orders_normalization_error() {
    let mut model = Model::<false, 2>::new(
        Array2::eye(2),
        array![[0.0, 0.0], [0.0, 0.0], [0.25, 0.0]],
        None,
    )
    .unwrap();
    let w = 0.5;
    // Orbital 0 is undriven, with H_0(k)/W = 1.002 MAX cos(2π(k_y−1/5)).
    // The five-point order-one grid hits the crest. The nine-point order-three
    // grid misses both extrema (max magnitude < 0.993 MAX). Orbitals 1 and 2
    // ensure the recurrence is active without coupling to the spectator.
    let t = C::from_polar(0.501 * (w * f64::MAX), -std::f64::consts::TAU / 5.0);
    model.set_hop(t, 0, 0, &array![0, 1], None).unwrap();
    model.set_hop(0.125, 1, 2, &array![0, 0], None).unwrap();
    let drive = FloquetDrive::with_modes(w, vec![LightMode::new(1, array![C::ONE, C::ZERO])]);
    let solve = |n| {
        model.driven(&drive).effective(Some(
            &FloquetEffectiveOptions::new()
                .with_order(n)
                .with_harmonic_max(1),
        ))
    };
    let err = solve(1).unwrap_err().to_string();
    assert!(err.contains("normalization"), "{err}");
    solve(3).unwrap();
    let swept = model
        .driven(&drive)
        .sweep(&[(1, 1), (3, 1)], |key, _| {
            panic!("emitted {key:?} past an unrepresentable H/W")
        })
        .unwrap_err();
    assert_eq!(swept.to_string(), err);
}

#[test]
fn sweep_replays_the_completed_prefix_before_a_later_recursion_overflows() {
    // With onsite support all orders use a single point. First- and second-
    // order corrections fit in f64, while the fourth-order term does not.
    let mut model = Model::<false, 1>::new(array![[1.]], array![[0.], [0.5]], None).unwrap();
    model.set_onsite(&array![1.0, -1.0], None).unwrap();
    model.set_hop(1.0, 0, 1, &array![0], None).unwrap();
    let drive = FloquetDrive::with_modes(1e-110, vec![LightMode::new(1, array![C::ONE])]);
    let solve = |(order, h)| {
        model.driven(&drive).effective(Some(
            &FloquetEffectiveOptions::new()
                .with_order(order)
                .with_harmonic_max(h),
        ))
    };
    for requests in [
        // Distinct cutoffs: the shared forward-FFT batch fails speculatively.
        [(1, 2), (1, 1), (4, 2), (1, 1)],
        // Fixed cutoff: the guard must decline the mixed-order recurrence.
        [(1, 2), (2, 2), (4, 2), (1, 2)],
    ] {
        assert!(solve(requests[0]).is_ok() && solve(requests[1]).is_ok());
        let numerical_error = solve(requests[2]).unwrap_err().to_string();
        for stop_in_callback in [false, true] {
            let mut seen = Vec::new();
            let err = model
                .driven(&drive)
                .sweep(&requests, |key, _| {
                    seen.push(key);
                    if stop_in_callback && seen.len() == 2 {
                        Err(TbError::Other("prefix callback".into()))
                    } else {
                        Ok(())
                    }
                })
                .unwrap_err();
            assert_eq!(seen, &requests[..2]);
            if stop_in_callback {
                assert!(matches!(err, TbError::Other(s) if s == "prefix callback"));
            } else {
                assert_eq!(err.to_string(), numerical_error);
            }
        }
    }
}

#[test]
fn sweep_order_two_does_not_hide_a_nonfinite_skipped_cache_harmonic() {
    let model = model::<NoRMatrix>();
    let drive = drive();
    let mut cache = model
        .effective_harmonics_for_window(&drive, 2, true)
        .unwrap();
    // Only H_-2 is invalid. A paired transform would overwrite it with H_2†;
    // the check must stop the h=2 request, but not the preceding h=1 requests.
    cache.blocks[[0, 0, 1, 0]].re = f64::INFINITY;
    let requests = [(2, 1), (2, 1), (2, 2), (2, 1)];
    let mut seen = Vec::new();
    let result = model.floquet_effective_sweep_kspace(&drive, &cache, true, &requests, |key, _| {
        seen.push(key);
        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(seen, &requests[..2]);
}

#[test]
fn sweep_stops_on_callback_error() {
    let mut seen = Vec::new();
    let message = "stop from sweep callback";
    let result = model::<NoRMatrix>()
        .driven(&drive())
        .sweep(REQUESTS, |key, _| {
            seen.push(key);
            if seen.len() == 2 {
                Err(TbError::Other(message.into()))
            } else {
                Ok(())
            }
        });
    assert!(matches!(result, Err(TbError::Other(s)) if s == message));
    assert_eq!(seen.as_slice(), &REQUESTS[..2]);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn sweep_rejects_oversized_shared_cache_before_callbacks() {
    let model = Model::<false, 1>::new(array![[1.0]], array![[0.0]], None).unwrap();
    let drive = FloquetDrive::with_modes(1.0, vec![LightMode::new(1, array![C::ONE])]);
    // Even an all-zero Hamiltonian needs this dense cache shape. It fits
    // address arithmetic but exceeds the sweep memory budget.
    let err = model
        .driven(&drive)
        .sweep(&[(0, 0), (1, 10_000_000_000)], |_, _| {
            panic!("callback ran despite an oversized shared cache")
        })
        .expect_err("accepted an oversized shared harmonic cache");
    assert!(err.to_string().contains("sweep memory budget"), "{err}");
}

#[test]
fn sweep_rejects_large_static_sumset_before_building_it() {
    let mut model = Model::<false, 3>::new(Array2::eye(3), array![[0., 0., 0.]], None).unwrap();
    let mut rows = vec![0_isize; 3];
    for axis in 0..3 {
        for r in -1024..=1024 {
            if r != 0 {
                rows.extend(std::array::from_fn::<_, 3, _>(|i| {
                    if i == axis { r } else { 0 }
                }));
            }
        }
    }
    model.ham = ndarray::Array3::zeros((rows.len() / 3, 1, 1));
    model.hamR = Array2::from_shape_vec((rows.len() / 3, 3), rows).unwrap();
    let err = model
        .driven(&FloquetDrive::new(1.))
        .sweep(&[(3, 1)], |_, _| {
            panic!("oversized static sweep called the visitor")
        })
        .unwrap_err();
    assert!(err.to_string().contains("static output"), "{err}");
}

#[test]
fn sweep_validates_requests_before_callbacks_and_skips_empty() {
    let model = model::<NoRMatrix>();
    let drive = drive();
    for invalid in [(0, -1), (usize::MAX, 0), (3, isize::MAX), (1, isize::MAX)] {
        let result = model.driven(&drive).sweep(&[(0, 0), invalid], |key, _| {
            panic!("callback ran for {key:?} despite invalid request {invalid:?}")
        });
        assert!(result.is_err(), "accepted {invalid:?}");
    }

    model
        .driven(&FloquetDrive::new(0.0))
        .sweep(&[], |_, _| panic!("empty sweep called the callback"))
        .unwrap();
}
