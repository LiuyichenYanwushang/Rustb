//! Public effective-model checks against literal low-order matrices and a
//! formal exponential expansion of independently sampled time harmonics.

use super::{Floquet, FloquetDrive, FloquetEffectiveOptions, LightMode};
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
    let mut model = Model::<true, 2, R>::from_state_centres(
        array![[1.1, 0.23], [-0.17, 0.94]],
        centers,
        Some(vec![atom]),
    )
    .unwrap();
    model.orb_projection = vec![OrbProj::pz];
    model.set_onsite(&array![0.17], None).unwrap();
    model.add_onsite(&array![0.31], SpinDirection::Z).unwrap();
    model.add_onsite(&array![0.14], SpinDirection::X).unwrap();
    model.add_onsite(&array![-0.09], SpinDirection::Y).unwrap();
    for (r, pauli, z) in [
        ([1, 0], None, C::new(0.23, -0.08)),
        ([1, 0], Some(SpinDirection::X), C::new(0.51, 0.19)),
        ([1, 0], Some(SpinDirection::Z), C::new(-0.21, 0.13)),
        ([0, 1], Some(SpinDirection::Y), C::new(0.39, -0.17)),
        ([0, 1], Some(SpinDirection::Z), C::new(0.28, 0.11)),
    ] {
        model.add_hop(z, 0, 0, &array![r[0], r[1]], pauli).unwrap();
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

fn formal_model(harmonics: &Array3<C>, order: usize, omega: f64) -> Array2<C> {
    let coefficients = super::kspace::formal_effective(harmonics, order);
    let mut sum = coefficients[0].clone();
    for (n, coefficient) in coefficients.iter().enumerate().skip(1) {
        sum.scaled_add(C::from(omega.powi(-(n as i32))), coefficient);
    }
    sum
}

fn distance(a: &Array2<C>, b: &Array2<C>) -> f64 {
    assert_eq!(a.dim(), b.dim());
    a.iter()
        .zip(b)
        .map(|(a, b)| {
            let delta = (*a - *b).norm();
            assert!(delta.is_finite(), "nonfinite matrix entries: {a} vs {b}");
            delta
        })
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
        .driven(&drive)
        .effective(Some(&options(3, 2)))
        .unwrap();
    for order in [4, 5] {
        let out = model
            .driven(&drive)
            .effective(Some(&options(order, 2)))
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
            let expected = formal_model(&harmonics, order, drive.omega0_ev);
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
    model.set_hop(0.0, 0, 0, &array![1, 1], None).unwrap();
    let r = find_R(&model.hamR, &array![1, 1]).unwrap();
    let s = find_R(&model.hamR, &array![-1, -1]).unwrap();
    model.rmatrix[[r, 1, 0, 1]] = C::new(0.13, 0.04);
    model.rmatrix[[s, 1, 1, 0]] = C::new(0.13, -0.04);
    let drive = drive();
    let samples = [array![0.173, -0.291], array![-0.317, 0.223]].map(|k| {
        let harmonics = time_harmonics(&model, &drive, &k, 2);
        (k, harmonics)
    });
    for order in [2, 5] {
        let out = model
            .driven(&drive)
            .effective(Some(&options(order, 2)))
            .unwrap();
        assert_structure(&model, &out, order + 1);
        for (k, harmonics) in &samples {
            let expected = formal_model(harmonics, order, drive.omega0_ev);
            assert!(
                distance(&out.gen_ham(k, Gauge::Lattice), &expected) < 3e-11,
                "order {order}, k={k:?}"
            );
        }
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
            .driven(&drive)
            .effective(Some(&options(0, 0)))
            .unwrap();
        let out = model
            .driven(&drive)
            .effective(Some(&options(5, 2)))
            .unwrap();
        assert_structure(&model, &out, 6);
        assert_zero_padded(&baseline, &out);
    }
    let mut drive = drive();
    drive.omega0_ev = 1e-250;
    let average = model
        .driven(&drive)
        .effective(Some(&options(0, 0)))
        .unwrap();
    for (order, h) in [(0, 2), (12, 0)] {
        let out = model
            .driven(&drive)
            .effective(Some(&options(order, h)))
            .unwrap();
        assert_eq!(out.hamR, average.hamR);
        assert_eq!(out.ham, average.ham);
    }
    let mut scalar =
        Model::<false, 2>::new(array![[1.0, 0.0], [0.0, 1.0]], array![[0.31, 0.17]], None).unwrap();
    scalar.set_onsite(&array![0.23], None).unwrap();
    scalar
        .set_hop(C::new(0.6, 0.2), 0, 0, &array![1, 0], None)
        .unwrap();
    let average = scalar
        .driven(&drive)
        .effective(Some(&options(0, 0)))
        .unwrap();
    let out = scalar
        .driven(&drive)
        .effective(Some(&options(5, 2)))
        .unwrap();
    assert_structure(&scalar, &out, 6);
    assert_zero_padded(&average, &out);
}

#[test]
fn static_output_adds_a_zero_origin_without_shifting_the_hoppings() {
    let mut model = Model::<false, 1>::new(array![[1.0]], array![[0.0], [0.25]], None).unwrap();
    model
        .set_hop(C::new(0.4, -0.7), 0, 1, &array![1], None)
        .unwrap();
    let plus = find_R(&model.hamR, &array![1]).unwrap();
    let minus = find_R(&model.hamR, &array![-1]).unwrap();
    model.ham = model.ham.select(Axis(0), &[plus, minus]);
    model.hamR = array![[1], [-1]];
    let out = model
        .driven(&FloquetDrive::new(2.0))
        .effective(None)
        .unwrap();
    assert_eq!(out.hamR, array![[0], [-2], [-1], [1], [2]]);
    for (i, row) in out.hamR.outer_iter().enumerate() {
        let block = out.ham.index_axis(Axis(0), i);
        if let Some(source) = find_R(&model.hamR, &row.to_owned()) {
            assert_eq!(block, model.ham.index_axis(Axis(0), source));
        } else {
            assert!(block.iter().all(|&z| z == C::ZERO));
        }
    }
    let mean = model
        .driven(&FloquetDrive::new(2.0))
        .effective(Some(&options(0, 2)))
        .unwrap();
    assert_eq!(mean.hamR, array![[0], [-1], [1]]);
    assert_eq!(
        mean.ham.index_axis(Axis(0), 1),
        model.ham.index_axis(Axis(0), 1)
    );
    assert_eq!(
        mean.ham.index_axis(Axis(0), 2),
        model.ham.index_axis(Axis(0), 0)
    );
}

#[test]
fn recursive_order_two_scalar_ignores_overflow_in_unused_ac_harmonics() {
    let mut model = Model::<false, 1>::new(array![[1.0]], array![[0.0]], None).unwrap();
    model
        .set_hop(C::new(f64::MAX, f64::MAX), 0, 0, &array![1], None)
        .unwrap();
    // a(t) = π/4 + 1.9 sin(t) − 0.9 sin(2t). On the +1 link,
    // (1+i) C_1 ≈ 1.04813 overflows when scaled by MAX, but (1+i) C_0 ≈ 0.32940.
    let drive = FloquetDrive::with_modes(
        1.0,
        vec![
            LightMode::new(0, array![C::new(std::f64::consts::FRAC_PI_4, 0.0)]),
            LightMode::new(1, array![C::new(0.0, 1.9)]),
            LightMode::new(2, array![C::new(0.0, -0.9)]),
        ],
    );
    let cache = model
        .effective_harmonics_for_window(&drive, 1, true)
        .unwrap();
    let reverse = find_R(&model.hamR, &array![-1]).unwrap();
    assert!(!cache.harmonic_blocks(-1)[[reverse, 0, 0]].is_finite());
    let average = model
        .driven(&drive)
        .effective(Some(&options(0, 0)))
        .unwrap();
    let out = model
        .driven(&drive)
        .effective(Some(&options(2, 1)))
        .unwrap();
    assert_structure(&model, &out, 3);
    assert_zero_padded(&average, &out);
}

#[test]
fn fourth_order_mode_resolved_sums_independent_one_mode_expansions() {
    let model = fixture::<NoRMatrix>();
    let drive = drive();
    let k = array![0.19, -0.27];
    let bare = model.gen_ham(&k, Gauge::Lattice);
    let mut expected = bare.clone();
    let mut fourth = Array2::<C>::zeros(bare.dim());
    for mode in &drive.modes {
        let single = FloquetDrive::with_modes(drive.omega0_ev, vec![mode.clone()]);
        let input = time_harmonics(&model, &single, &k, 2);
        let coefficients = super::kspace::formal_effective(&input, 4);
        expected -= &bare;
        for (n, coefficient) in coefficients.iter().enumerate() {
            expected.scaled_add(C::from(drive.omega0_ev.powi(-(n as i32))), coefficient);
        }
        fourth.scaled_add(C::from(drive.omega0_ev.powi(-4)), &coefficients[4]);
    }
    assert!(
        fourth.iter().any(|z| z.norm() > 1e-7),
        "fixture must distinguish orders three and four"
    );
    let resolved = model
        .driven(&drive)
        .mode_resolved(Some(&options(4, 2)))
        .unwrap();
    assert_structure(&model, &resolved, 5);
    let error = distance(&resolved.gen_ham(&k, Gauge::Lattice), &expected);
    assert!(error < 2e-10, "fourth-order mode sum: {error:e}");
}

#[test]
fn fft_matches_literal_input_cutoffs() {
    let model = fixture::<NoRMatrix>();
    let drive = drive();
    // A (2N+3)² periodic lattice cannot wrap any degree-(N+1) path onto
    // another output displacement. At supercell Γ an individual matrix entry
    // of the literal formula therefore gives a primitive hopping directly:
    // no inverse transform or cancellation against the bare H_0 is needed.
    for order in 0..=3 {
        let side = (2 * order + 3) as isize;
        let cell = model
            .make_supercell(&array![[side as f64, 0.0], [0.0, side as f64]])
            .unwrap();
        let copies = (side * side) as usize;
        let index = |r: [isize; 2]| {
            (0..copies)
                .find(|&i| {
                    (0..2).all(|a| {
                        (cell.orb[[i, a]] * side as f64 - model.orb[[0, a]]).round() as isize
                            == r[a].rem_euclid(side)
                    })
                })
                .unwrap()
        };
        let origin = index([0, 0]);
        for h in [1, 2, 3] {
            let output = model
                .driven(&drive)
                .effective(Some(&options(order, h)))
                .unwrap();
            assert_structure(&model, &output, order + 1);
            let window = if order == 0 { 0 } else { h };
            let cache = cell
                .effective_harmonics_for_window(&drive, window, true)
                .unwrap();
            let literal = cell
                .floquet_effective_ham_onek_lattice(
                    &array![0.0, 0.0],
                    &drive,
                    order,
                    h,
                    true,
                    &cache,
                )
                .unwrap();
            for (r, block) in output.hamR.outer_iter().zip(output.ham.outer_iter()) {
                let j = index([r[0], r[1]]);
                let expected = Array2::from_shape_fn((2, 2), |(a, b)| {
                    literal[[a * copies + origin, b * copies + j]]
                });
                let scale = expected.iter().map(|z| z.norm()).fold(0.0, f64::max);
                let error = distance(&block.to_owned(), &expected);
                assert!(
                    error <= 3e-12 * scale.max(f64::MIN_POSITIVE),
                    "order {order} h {h} R={r}: {error:e}, scale {scale:e}"
                );
            }
        }
    }
}

#[test]
fn recursive_order_two_rejects_unpaired_bare_hopping_without_position_matrix() {
    let mut model = fixture::<NoRMatrix>();
    let row = find_R(&model.hamR, &array![1, 0]).unwrap();
    model.ham[[row, 0, 1]].re += 1.0; // Leave the conjugate at -R unchanged.
    assert!(matches!(
        model.driven(&drive()).effective(Some(&options(2, 2))),
        Err(crate::TbError::InvalidModelInvariant {
            invariant: "hermitian_hamiltonian",
            ..
        })
    ));
}

#[test]
fn recursive_order_two_keeps_an_inexact_bare_adjoint_pair() {
    let mut model = Model::<false, 1>::new(array![[1.0]], array![[0.0], [0.5]], None).unwrap();
    model.set_hop(1.0, 0, 1, &array![0], None).unwrap();
    model.ham[[0, 1, 0]].re -= 5e-13; // Inside the physical-input tolerance, but not exact.
    let drive = FloquetDrive::with_modes(1e-8, vec![LightMode::new(1, array![C::from(2.0)])]);
    let out = model
        .driven(&drive)
        .effective(Some(&options(2, 1)))
        .unwrap();

    // The cosine is even: H_-1 = H_1, so their commutator vanishes. The mean
    // and all cubic products are off-diagonal. Forcing H_-1 = H_1† instead
    // gives diagonal magnitude J_1(1)^2 * (1 - (1 - 5e-13)^2) / W ≈ 1.9e-5.
    for i in 0..2 {
        let diagonal = out.ham[[0, i, i]];
        assert!(diagonal.norm() < 1e-7, "spurious diagonal {diagonal}");
    }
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
            model.driven(&drive).effective(Some(&opts)).is_err(),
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
        assert!(model.driven(&bad).effective(Some(&options(5, 2))).is_err());
    }
    let mut unrepresentable = drive.clone();
    unrepresentable.omega0_ev = f64::from_bits(1);
    assert!(
        model
            .driven(&unrepresentable)
            .effective(Some(&options(5, 2)))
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
        .driven(&weak)
        .effective(Some(&options(5, 2)))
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
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            println!(
                "2 states, {} input rows, one Rayon thread; pin BLAS to one thread",
                model.hamR.nrows()
            );
            for order in [3, 4, 5] {
                let solve = || {
                    model
                        .driven(&drive)
                        .effective(Some(&options(order, 2)))
                        .unwrap()
                };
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
                println!(
                    "order={order} h=2 output_rows={rows} median_ms={:.3}",
                    times[1].as_secs_f64() * 1e3
                );
            }
        });
}
