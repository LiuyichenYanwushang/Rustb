//! Public recursive-model checks. The direct-k comparison bypasses the spatial
//! FFT and samples the physical time dependence independently of the link cache.
//! The kernel's separate BCH/Sambe tests check the recurrence itself.

use super::{FloquetDrive, FloquetEffectiveOptions, LightMode};
use crate::{
    Atom, AtomType, Gauge, HasRMatrix, Model, NoRMatrix, OrbProj, OrbitalId, RMatrixData,
    SpinDirection, find_R,
};
use ndarray::{Array1, Array2, Array3, Axis, array};
use num_complex::Complex64 as C;
use std::collections::BTreeSet;
use std::f64::consts::TAU;

fn fixture<R: RMatrixData>() -> Model<true, 2, R> {
    let centers = array![[0.11, 0.19], [0.43, 0.07]];
    let mut atom = Atom::with_orbitals(centers.row(0).to_owned(), AtomType::C, [OrbitalId::new(0)]);
    atom.set_magnetic_moment([0.2, -0.3, 0.4]).unwrap();
    let mut model = Model::<true, 2, R>::tb_model_with_state_centres(
        array![[1.1, 0.23], [-0.17, 0.94]],
        centers,
        Some(vec![atom]),
    )
    .unwrap();
    model.orb_projection = vec![OrbProj::pz];
    model.set_onsite(&array![0.17], None);
    model.add_onsite(&array![0.31], SpinDirection::Z);
    model.add_onsite(&array![0.14], SpinDirection::X);
    model.add_onsite(&array![-0.09], SpinDirection::Y);
    for (r, pauli, z) in [
        ([1, 0], None, C::new(0.23, -0.08)),
        ([1, 0], Some(SpinDirection::X), C::new(0.51, 0.19)),
        ([1, 0], Some(SpinDirection::Z), C::new(-0.21, 0.13)),
        ([0, 1], Some(SpinDirection::Y), C::new(0.39, -0.17)),
        ([0, 1], Some(SpinDirection::Z), C::new(0.28, 0.11)),
    ] {
        model.add_hop(z, 0, 0, &array![r[0], r[1]], pauli);
    }
    model
}

fn drive() -> FloquetDrive {
    FloquetDrive::with_modes(
        4.7,
        vec![
            LightMode::new(0, array![C::new(0.12, 3.0), C::new(-0.08, -2.0)]),
            LightMode::new(1, array![C::new(0.87, 0.21), C::new(-0.36, 0.62)]),
            LightMode::new(-2, array![C::new(-0.23, 0.17), C::new(0.19, -0.11)]),
        ],
    )
}

fn options(order: usize, h: isize) -> FloquetEffectiveOptions {
    FloquetEffectiveOptions::new()
        .with_order(order)
        .with_harmonic_max(h)
}

// Literal quadrature of exp(-i a.d) [H + W da/dtheta.(X-X_d)] in lattice
// gauge. No coefficient/cache/FFT helper participates in this input oracle.
fn time_harmonics<const SPIN: bool, const DIM: usize, R: RMatrixData>(
    model: &Model<SPIN, DIM, R>,
    drive: &FloquetDrive,
    k: &Array1<f64>,
    h: isize,
) -> Array3<C> {
    let n = model.nsta();
    let centers = model.orb.dot(&model.lat);
    let mut out = Array3::zeros(((2 * h + 1) as usize, n, n));
    let steps = 512;
    for sample in 0..steps {
        let theta = TAU * sample as f64 / steps as f64;
        let mut field = [0.0; DIM];
        let mut derivative = [0.0; DIM];
        for mode in &drive.modes {
            let l = mode.harmonic as f64;
            let phase = C::from_polar(1.0, -l * theta);
            for axis in 0..DIM {
                let z = mode.a_complex[axis] * phase;
                field[axis] += z.re;
                derivative[axis] += l * z.im;
            }
        }
        let mut instant = Array2::zeros((n, n));
        for (r, translation) in model.hamR.rows().into_iter().enumerate() {
            let origin = translation.iter().all(|&x| x == 0);
            let bloch = TAU
                * k.iter()
                    .zip(translation)
                    .map(|(k, r)| k * *r as f64)
                    .sum::<f64>();
            for i in 0..n {
                for j in 0..n {
                    let mut angle = bloch;
                    let mut value = model.ham[[r, i, j]];
                    for axis in 0..DIM {
                        let cell: f64 = (0..DIM)
                            .map(|d| translation[d] as f64 * model.lat[[d, axis]])
                            .sum();
                        angle -= field[axis] * (cell + centers[[j, axis]] - centers[[i, axis]]);
                        if R::HAS_RMATRIX {
                            let mut position = model.rmatrix.as_array4()[[r, axis, i, j]];
                            if origin && i == j {
                                position -= centers[[i, axis]];
                            }
                            value += drive.omega0_ev * derivative[axis] * position;
                        }
                    }
                    instant[[i, j]] += C::from_polar(1.0, angle) * value;
                }
            }
        }
        for (m, mut harmonic) in (-h..=h).zip(out.outer_iter_mut()) {
            harmonic.scaled_add(
                C::from_polar(1.0 / steps as f64, m as f64 * theta),
                &instant,
            );
        }
    }
    out
}

fn distance(a: &Array2<C>, b: &Array2<C>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    a.iter()
        .zip(b)
        .map(|(a, b)| (*a - *b).norm())
        .fold(0.0, f64::max)
}

// Exact metadata, support, real-space Hermiticity, and bare position remapping.
fn assert_structure<const SPIN: bool, const DIM: usize, R: RMatrixData>(
    input: &Model<SPIN, DIM, R>,
    out: &Model<SPIN, DIM, R>,
    degree: usize,
) {
    out.validate().unwrap();
    assert_eq!((out.norb(), out.nsta()), (input.norb(), input.nsta()));
    assert_eq!(out.lat, input.lat);
    assert_eq!(out.orb, input.orb);
    assert_eq!(out.orb_projection, input.orb_projection);
    assert_eq!(out.atoms.len(), input.atoms.len());
    for (a, b) in out.atoms.iter().zip(&input.atoms) {
        assert_eq!(a.position_ref(), b.position_ref());
        assert_eq!(a.atom_type(), b.atom_type());
        assert_eq!(a.orbitals(), b.orbitals());
        assert_eq!(a.magnetic_moment(), b.magnetic_moment());
    }
    let input_rows: BTreeSet<Vec<isize>> =
        input.hamR.rows().into_iter().map(|r| r.to_vec()).collect();
    let mut support = input_rows.clone();
    let mut layer = input_rows.clone();
    for _ in 1..degree {
        layer = layer
            .iter()
            .flat_map(|a| {
                input_rows
                    .iter()
                    .map(move |b| a.iter().zip(b).map(|(a, b)| a + b).collect())
            })
            .collect();
        support.extend(layer.iter().cloned());
    }
    let zero = vec![0; DIM];
    let expected: Vec<_> = std::iter::once(zero.clone())
        .chain(support.into_iter().filter(|r| *r != zero))
        .collect();
    assert_eq!(
        out.hamR
            .rows()
            .into_iter()
            .map(|r| r.to_vec())
            .collect::<Vec<_>>(),
        expected
    );
    for (r, row) in out.hamR.rows().into_iter().enumerate() {
        let partner = find_R(&out.hamR, &row.mapv(|x| -x)).unwrap();
        for i in 0..out.nsta() {
            for j in 0..out.nsta() {
                assert_eq!(out.ham[[r, i, j]], out.ham[[partner, j, i]].conj());
            }
        }
        if R::HAS_RMATRIX {
            let source = find_R(&input.hamR, &row);
            for ((axis, i, j), &value) in out
                .rmatrix
                .as_array4()
                .index_axis(Axis(0), r)
                .indexed_iter()
            {
                assert_eq!(
                    value,
                    source.map_or(C::ZERO, |s| input.rmatrix.as_array4()[[s, axis, i, j]])
                );
            }
        }
    }
}

fn assert_zero_padded<const SPIN: bool, const DIM: usize, R: RMatrixData>(
    baseline: &Model<SPIN, DIM, R>,
    out: &Model<SPIN, DIM, R>,
) {
    for (r, row) in out.hamR.rows().into_iter().enumerate() {
        let source = find_R(&baseline.hamR, &row);
        for ((i, j), &value) in out.ham.index_axis(Axis(0), r).indexed_iter() {
            assert_eq!(value, source.map_or(C::ZERO, |s| baseline.ham[[s, i, j]]));
        }
    }
}

#[test]
fn recursive_degree_five_and_six_fft_matches_arbitrary_k_hamiltonians() {
    let model = fixture::<NoRMatrix>();
    let drive = drive();
    let mut previous = model
        .floquet_effective_recursive_model(&drive, Some(&options(3, 2)))
        .unwrap();
    for order in [4, 5] {
        let out = model
            .floquet_effective_recursive_model(&drive, Some(&options(order, 2)))
            .unwrap();
        assert_structure(&model, &out, order + 1);
        let edge = out
            .hamR
            .rows()
            .into_iter()
            .enumerate()
            .filter(|(_, r)| r.iter().map(|x| x.unsigned_abs()).sum::<usize>() == order + 1)
            .flat_map(|(r, _)| {
                out.ham
                    .index_axis(Axis(0), r)
                    .iter()
                    .copied()
                    .collect::<Vec<_>>()
            })
            .map(|z| z.norm())
            .fold(0.0, f64::max);
        assert!(
            edge > 1e-10,
            "degree {} must have nonzero outer support, got {edge}",
            order + 1
        );
        for k in [
            array![0.173, -0.291],
            array![-0.317, 0.223],
            array![0.411, 0.137],
        ] {
            let harmonics = time_harmonics(&model, &drive, &k, 2);
            let expected = harmonics.index_axis(Axis(0), 2).to_owned()
                + super::kspace::recursive_correction_onek(
                    harmonics.view(),
                    order,
                    2,
                    drive.omega0_ev,
                )
                .unwrap();
            let actual = out.gen_ham(&k, Gauge::Lattice);
            assert!(
                distance(&actual, &expected) < 3e-11,
                "order {order}, k={k:?}"
            );
            assert!(
                distance(&actual, &previous.gen_ham(&k, Gauge::Lattice)) > 1e-9,
                "order {order} must not silently fall back to a lower order"
            );
        }
        previous = out;
    }
}

#[test]
fn recursive_full_position_coupling_retains_unequal_spin_centres_and_bare_position() {
    let mut model = fixture::<HasRMatrix>();
    model.rmatrix[[0, 0, 0, 1]] = C::new(0.18, -0.07);
    model.rmatrix[[0, 0, 1, 0]] = C::new(0.18, 0.07);
    model.rmatrix[[0, 1, 1, 1]] += 0.09;
    // Include a position-only row: it must participate in the harmonic cache
    // and spatial support even though its undriven Hamiltonian is zero.
    model.set_hop(0.0, 0, 0, &array![1, 1], None);
    let r = find_R(&model.hamR, &array![1, 1]).unwrap();
    let s = find_R(&model.hamR, &array![-1, -1]).unwrap();
    model.rmatrix[[r, 1, 0, 1]] = C::new(0.13, 0.04);
    model.rmatrix[[s, 1, 1, 0]] = C::new(0.13, -0.04);
    let drive = drive();
    let out = model
        .floquet_effective_recursive_model(&drive, Some(&options(5, 2)))
        .unwrap();
    assert_structure(&model, &out, 6);
    for k in [array![0.173, -0.291], array![-0.317, 0.223]] {
        let harmonics = time_harmonics(&model, &drive, &k, 2);
        let expected = harmonics.index_axis(Axis(0), 2).to_owned()
            + super::kspace::recursive_correction_onek(harmonics.view(), 5, 2, drive.omega0_ev)
                .unwrap();
        assert!(distance(&out.gen_ham(&k, Gauge::Lattice), &expected) < 3e-11);
    }
}

#[test]
fn recursive_static_cancelled_zero_cutoff_and_scalar_limits() {
    let model = fixture::<NoRMatrix>();
    let a = array![C::new(0.3, 0.2), C::new(-0.1, 0.4)];
    // These exact-zero paths need not form an unrepresentable inverse power.
    for drive in [
        FloquetDrive::new(1e-250),
        FloquetDrive::with_modes(
            1e-250,
            vec![LightMode::new(1, a.clone()), LightMode::new(1, -a)],
        ),
        FloquetDrive::with_modes(
            1e-250,
            vec![LightMode::new(
                0,
                array![C::new(0.21, 9.0), C::new(-0.17, -7.0)],
            )],
        ),
    ] {
        let baseline = model
            .floquet_effective_model(&drive, Some(&options(0, 0)))
            .unwrap();
        let out = model
            .floquet_effective_recursive_model(&drive, Some(&options(5, 2)))
            .unwrap();
        assert_structure(&model, &out, 6);
        assert_zero_padded(&baseline, &out);
    }
    let mut drive = drive();
    drive.omega0_ev = 1e-250;
    let average = model
        .floquet_effective_model(&drive, Some(&options(0, 0)))
        .unwrap();
    for (order, h) in [(0, 2), (12, 0)] {
        let out = model
            .floquet_effective_recursive_model(&drive, Some(&options(order, h)))
            .unwrap();
        assert_eq!(out.hamR, average.hamR);
        assert_eq!(out.ham, average.ham);
    }
    let mut scalar =
        Model::<false, 2>::tb_model(array![[1.0, 0.0], [0.0, 1.0]], array![[0.31, 0.17]], None)
            .unwrap();
    scalar.set_onsite(&array![0.23], None);
    scalar.set_hop(C::new(0.6, 0.2), 0, 0, &array![1, 0], None);
    let average = scalar
        .floquet_effective_model(&drive, Some(&options(0, 0)))
        .unwrap();
    let out = scalar
        .floquet_effective_recursive_model(&drive, Some(&options(5, 2)))
        .unwrap();
    assert_structure(&scalar, &out, 6);
    assert_zero_padded(&average, &out);
}

#[test]
fn recursive_and_optimized_paths_share_the_input_cutoff() {
    let model = fixture::<NoRMatrix>();
    let drive = drive();
    let implicit = model
        .floquet_effective_recursive_model(&drive, None)
        .unwrap();
    let explicit = model
        .floquet_effective_recursive_model(&drive, Some(&options(1, 2)))
        .unwrap();
    assert_eq!(implicit.hamR, explicit.hamR);
    assert_eq!(implicit.ham, explicit.ham);
    // Both entry points define harmonic_max as an input cutoff, so the two
    // independent implementations must agree at every order and cutoff instead
    // of only after h converges.
    for order in 0..=3 {
        for h in [1_isize, 2, 3] {
            let optimized = model
                .floquet_effective_model(&drive, Some(&options(order, h)))
                .unwrap();
            let recursive = model
                .floquet_effective_recursive_model(&drive, Some(&options(order, h)))
                .unwrap();
            assert_eq!(optimized.hamR, recursive.hamR, "order {order} h {h}");
            // Per-block scale: a global maximum would hide a relative error on
            // a small block of a model whose largest block is orders larger.
            for index in 0..optimized.ham.len_of(Axis(0)) {
                let a = optimized.ham.index_axis(Axis(0), index);
                let b = recursive.ham.index_axis(Axis(0), index);
                let scale = a
                    .iter()
                    .chain(b.iter())
                    .map(|z| z.norm())
                    .fold(0.0_f64, f64::max);
                let worst = a
                    .iter()
                    .zip(b.iter())
                    .map(|(x, y)| (*x - *y).norm())
                    .fold(0.0_f64, f64::max);
                assert!(
                    worst <= 3e-12 * scale.max(f64::MIN_POSITIVE),
                    "order {order} h {h} block {index}: {worst:e} (scale {scale:e})"
                );
            }
        }
    }
    assert!(
        model
            .floquet_effective_model(&drive, Some(&options(4, 2)))
            .is_err()
    );
}

#[test]
fn recursive_rejects_invalid_and_impossible_requests_without_large_allocations() {
    let model = fixture::<NoRMatrix>();
    let drive = drive();
    for opts in [
        options(usize::MAX, 1),
        options(5, isize::MAX),
        options(5, isize::MIN),
        options(5, -1),
        options(100_000, 2),
        options(1_000, 0),
    ] {
        assert!(
            model
                .floquet_effective_recursive_model(&drive, Some(&opts))
                .is_err(),
            "{opts:?}"
        );
    }
    for bad in [
        FloquetDrive::new(0.0),
        FloquetDrive::new(f64::NAN),
        FloquetDrive::new(f64::INFINITY),
        FloquetDrive::with_modes(4.7, vec![LightMode::new(1, array![C::new(0.1, 0.0)])]),
        FloquetDrive::with_modes(
            4.7,
            vec![LightMode::new(1, array![C::new(f64::NAN, 0.0), C::ZERO])],
        ),
    ] {
        assert!(
            model
                .floquet_effective_recursive_model(&bad, Some(&options(5, 2)))
                .is_err()
        );
    }
    let mut unrepresentable = drive.clone();
    unrepresentable.omega0_ev = f64::from_bits(1);
    assert!(
        model
            .floquet_effective_recursive_model(&unrepresentable, Some(&options(5, 2)))
            .is_err()
    );
    // Five input blocks, but a 2D FFT bounding grid far beyond 64 GiB.
    // Scale the field inversely so coefficient resolution is not the failure.
    let mut wide = model;
    wide.hamR.mapv_inplace(|r| r * 100_000);
    let mut weak = drive;
    for mode in &mut weak.modes {
        mode.a_complex.mapv_inplace(|z| z / 100_000.0);
    }
    let error = wide
        .floquet_effective_recursive_model(&weak, Some(&options(5, 2)))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("memory") || error.contains("FFT"),
        "unexpected rejection: {error}"
    );
}

/// Run with OPENBLAS_NUM_THREADS=1 cargo test --release --features openblas-system
/// recursive_effective_cost_probe -- --ignored --nocapture --test-threads=1.
#[test]
#[ignore = "manual cost probe; no performance assertion or speedup claim"]
fn recursive_effective_cost_probe() {
    use std::{hint::black_box, time::Instant};
    let model = fixture::<NoRMatrix>();
    let drive = drive();
    rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap().install(|| {
        println!("2 states, {} input rows, one Rayon thread; pin BLAS to one thread", model.hamR.nrows());
        println!("old order3 h=2 reads input ±6 with generator windows ±2/±4; recursive h=2 reads input ±2 (not identical truncations)");
        for (recursive, order) in [(false, 3), (true, 3), (true, 4), (true, 5)] {
            let solve = || if recursive {
                model.floquet_effective_recursive_model(&drive, Some(&options(order, 2)))
            } else {
                model.floquet_effective_model(&drive, Some(&options(order, 2)))
            }.unwrap();
            let warm = solve();
            let rows = warm.hamR.nrows();
            black_box(warm);
            let mut times = Vec::new();
            for _ in 0..3 {
                let start = Instant::now();
                black_box(solve());
                times.push(start.elapsed());
            }
            times.sort();
            println!("{} order={order} h=2 output_rows={rows} median_ms={:.3}",
                if recursive { "recursive" } else { "optimized" }, times[1].as_secs_f64() * 1e3);
        }
    });
}
