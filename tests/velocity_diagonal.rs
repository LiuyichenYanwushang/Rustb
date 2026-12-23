//! Black-box regression tests for `Model::velocity_diagonal`.
//!
//! `at(&k)` returns `(nsta)` energies and `(DIM, nsta)` Cartesian `dE_n/dk`
//! (no `ħ`); `on(&points)` prepends `nk`. References: central differences of
//! `Solve::energies`, and the diagonal of full `velocity` after `C* v C^T`.
//!
//! Run: `cargo test --release --features openblas-system --test velocity_diagonal`
//! Timing: `cargo test --release --features openblas-system --test velocity_diagonal -- --ignored --nocapture`

use Rustb::prelude::*;
use ndarray::{Array1, Array2, Array3, Array4, ArrayView2, Axis, array, s};
use num_complex::Complex64;
use std::f64::consts::TAU;
use std::hint::black_box;
use std::time::Instant;

fn base_model<R: RMatrixData>() -> Model<false, 2, R> {
    let mut model = Model::<false, 2, R>::new(
        array![[1.35, 0.42], [-0.28, 1.16]],
        array![[0.13, 0.27], [0.58, 0.71]],
        None,
    )
    .unwrap();
    model.set_onsite(&array![0.31, -0.47], None).unwrap();
    let mut add = |i: usize, j: usize, r: [isize; 2], t: Complex64| {
        model.add_hop(t, i, j, &array![r[0], r[1]], None).unwrap();
    };
    add(0, 1, [0, 0], Complex64::new(-0.62, 0.37));
    add(0, 1, [1, -1], Complex64::new(0.28, -0.54));
    add(0, 1, [-1, 0], Complex64::new(0.41, 0.19));
    add(0, 0, [1, 0], Complex64::new(0.17, 0.23));
    add(1, 1, [0, 1], Complex64::new(-0.11, 0.31));
    model.validate().unwrap();
    model
}

fn has_rmatrix() -> Model<false, 2, HasRMatrix> {
    let mut model: Model<false, 2, HasRMatrix> = base_model();
    model.rmatrix = HasRMatrix(Array4::from_shape_fn(
        (model.hamR.nrows(), 2, 2, 2),
        |(ir, d, i, j)| {
            Complex64::new(
                0.03 * (2 + ir + 2 * d + i + j) as f64,
                0.04 * (i as f64 - j as f64),
            )
        },
    ));
    model.validate().unwrap();
    model
}

fn timing_model() -> Model<false, 2> {
    let norb = 12;
    let mut model = Model::<false, 2>::new(
        array![[1.31, 0.37], [-0.24, 1.12]],
        Array2::from_shape_fn((norb, 2), |(i, d)| {
            let x = i as f64 * 0.83 / norb as f64 + 0.07;
            let y = ((i * 7 + 3) % norb) as f64 * 0.71 / norb as f64 + 0.11;
            if d == 0 { x } else { y }
        }),
        None,
    )
    .unwrap();
    let onsite = Array1::from_shape_fn(norb, |i| 2.0 * i as f64 - 11.0);
    model.set_onsite(&onsite, None).unwrap();
    for i in 0..norb {
        let phase = (i * 17 + 5) as f64;
        let t = Complex64::new(0.07 * phase.sin(), 0.06 * phase.cos());
        model
            .add_hop(t, i, (i + 1) % norb, &array![1, 0], None)
            .unwrap();
    }
    model.validate().unwrap();
    model
}

fn finite_difference<const SPIN: bool, const DIM: usize, R: RMatrixData>(
    model: &Model<SPIN, DIM, R>,
    points: ArrayView2<'_, f64>,
) -> Array3<f64> {
    let step = 1e-5;
    let mut out = Array3::zeros((points.nrows(), DIM, model.nsta()));
    for (ik, k) in points.outer_iter().enumerate() {
        for d in 0..DIM {
            // Cartesian axis d maps to fractional shift `lat.column(d)/(2 pi)`.
            let shift = model.lat.column(d).to_owned() * (step / TAU);
            let plus = model.energies(at(&(&k + &shift))).unwrap();
            let minus = model.energies(at(&(&k - &shift))).unwrap();
            for band in 0..model.nsta() {
                out[[ik, d, band]] = (plus[band] - minus[band]) / (2.0 * step);
            }
        }
    }
    out
}

/// Reference: one `eigenpairs` solve and one full `velocity` call, then
/// `C* v C^T`; only its diagonal is retained in the returned `Array3`.
fn full_diagonal<const SPIN: bool, const DIM: usize, R: RMatrixData>(
    model: &Model<SPIN, DIM, R>,
    points: ArrayView2<'_, f64>,
) -> (Array2<f64>, Array3<f64>) {
    let (energies, vectors) = model.eigenpairs(on(&points)).unwrap().into_parts();
    let (velocity, _) = model.velocity(on(&points), Gauge::Atom).unwrap();
    let (nk, nsta) = energies.dim();
    let mut diagonal = Array3::zeros((nk, DIM, nsta));
    for ik in 0..nk {
        let kets = vectors.index_axis(Axis(0), ik);
        for band in 0..nsta {
            let ket = kets.row(band);
            for d in 0..DIM {
                let mut z = Complex64::new(0.0, 0.0);
                for a in 0..nsta {
                    for b in 0..nsta {
                        z += ket[a].conj() * velocity[[ik, d, a, b]] * ket[b];
                    }
                }
                assert!(z.im.abs() < 1e-7, "non-real velocity diagonal: {}", z.im);
                diagonal[[ik, d, band]] = z.re;
            }
        }
    }
    (energies, diagonal)
}

fn assert_velocity_close(actual: &Array3<f64>, expected: &Array3<f64>, tol: f64, what: &str) {
    assert_eq!(actual.dim(), expected.dim(), "{what}: shape");
    let max = actual
        .iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max <= tol, "{what}: max |diff| = {max:.3e} > {tol:.1e}");
}

fn check_model<const SPIN: bool, const DIM: usize, R: RMatrixData>(
    model: &Model<SPIN, DIM, R>,
    points: ArrayView2<'_, f64>,
) -> (Array2<f64>, Array3<f64>) {
    let (nk, nsta) = (points.nrows(), model.nsta());
    let (energies, velocities) = model.velocity_diagonal(on(&points)).unwrap();
    assert_eq!(energies.dim(), (nk, nsta));
    assert_eq!(velocities.dim(), (nk, DIM, nsta));
    let (energies_ref, full) = full_diagonal(model, points);
    for ik in 0..nk {
        for band in 0..nsta {
            assert!((energies[[ik, band]] - energies_ref[[ik, band]]).abs() < 1e-11);
            assert!(band == 0 || energies[[ik, band - 1]] <= energies[[ik, band]]);
        }
    }
    assert_velocity_close(
        &velocities,
        &finite_difference(model, points),
        1e-8,
        "finite difference",
    );
    assert_velocity_close(&velocities, &full, 1e-8, "full operator diagonal");
    let (e, v) = model.velocity_diagonal(at(&points.row(0))).unwrap();
    assert_eq!((e.len(), v.dim()), (nsta, (DIM, nsta)));
    assert!(
        e.iter()
            .zip(energies.row(0))
            .all(|(&a, &b)| (a - b).abs() < 1e-11)
    );
    for d in 0..DIM {
        assert!((0..nsta).all(|b| (v[[d, b]] - velocities[[0, d, b]]).abs() < 1e-11));
    }
    (energies, velocities)
}

#[test]
fn complex_oblique_lattice_and_parallel_order_match_references() {
    let model = base_model::<NoRMatrix>();
    let anchors = [[0.12, 0.31], [-0.23, 0.17], [0.41, -0.14]];
    let raw = Array2::from_shape_fn((15, 2), |(i, d)| {
        anchors[i % 3][d] + 0.011 * ((i / 3) as f64 - 2.0) * if d == 0 { 1.0 } else { -1.0 }
    });
    let points = raw.slice(s![..;-2, ..]);
    let (energies, velocities) = check_model(&model, points);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let (parallel_e, parallel_v) = pool
        .install(|| model.velocity_diagonal(on(&points).parallel()))
        .unwrap();
    assert_eq!(parallel_e.dim(), energies.dim());
    assert_eq!(parallel_v.dim(), velocities.dim());
    assert!(
        parallel_e
            .iter()
            .zip(energies.iter())
            .all(|(a, b)| (a - b).abs() < 1e-11)
    );
    assert_velocity_close(&parallel_v, &velocities, 1e-11, "parallel velocity order");
}

#[test]
fn has_rmatrix_matches_independent_references() {
    let model = has_rmatrix();
    assert!(model.has_rmatrix());
    let points = array![[0.12, 0.31], [-0.23, 0.17], [0.41, -0.14]];
    check_model(&model, points.view());
}

#[test]
fn empty_and_invalid_queries_are_rejected() {
    let model = base_model::<NoRMatrix>();
    let (dim, nsta) = (model.dim_r(), model.nsta());
    let empty = Array2::<f64>::zeros((0, dim));
    for (e, v) in [
        model.velocity_diagonal(on(&empty)).unwrap(),
        model.velocity_diagonal(on(&empty).parallel()).unwrap(),
    ] {
        assert_eq!(e.dim(), (0, nsta));
        assert_eq!(v.dim(), (0, dim, nsta));
    }
    assert!(matches!(
        model.velocity_diagonal(at(&array![0.0, 0.0, 0.0])),
        Err(TbError::DimensionMismatch { .. })
    ));
    let wrong = Array2::<f64>::zeros((0, dim + 1));
    let mut bad_ham = model.clone();
    bad_ham.ham = Array3::zeros((model.hamR.nrows(), nsta + 1, nsta + 1));
    let mut bad_rmatrix = has_rmatrix();
    let (rows, d, n, _) = bad_rmatrix.rmatrix.dim();
    bad_rmatrix.rmatrix = HasRMatrix(Array4::zeros((rows, d, n, n + 1)));
    for result in [
        model.velocity_diagonal(on(&wrong)).map(|_| ()),
        model
            .velocity_diagonal(at(&array![f64::NAN, 0.0]))
            .map(|_| ()),
        model
            .velocity_diagonal(on(&array![[0.0, 0.0], [0.0, f64::INFINITY]]))
            .map(|_| ()),
        bad_ham.velocity_diagonal(at(&array![0.0, 0.0])).map(|_| ()),
        bad_rmatrix
            .velocity_diagonal(at(&array![0.0, 0.0]))
            .map(|_| ()),
    ] {
        assert!(result.is_err());
    }
}

fn timed<T>(run: impl FnOnce() -> T) -> std::time::Duration {
    let start = Instant::now();
    let result = run();
    let elapsed = start.elapsed();
    black_box(&result);
    elapsed
}
/// Timing: `velocity_diagonal` vs the full-velocity workflow. Both perform one
/// batched Hermitian eigensolve on the same points: one `velocity_diagonal` call,
/// or one `eigenpairs` solve plus one `velocity` call whose `C* v C^T` keeps
/// only the diagonal. Run in release mode with `--ignored --nocapture` and
/// `OPENBLAS_NUM_THREADS=1` (or the chosen backend's pinned thread count).
#[test]
#[ignore = "timing benchmark; run in release mode with --ignored --nocapture"]
fn timing_velocity_diagonal_vs_full_velocity_diagonal() {
    const NK: usize = 1024;
    const REPETITIONS: usize = 5;
    let model = timing_model();
    let points = Array2::from_shape_fn((NK, 2), |(i, d)| {
        (((i * 47 + d * 29 + 13) % 509) as f64) / 509.0 - 0.5
    });
    let (nsta, dim) = (model.nsta(), model.dim_r());
    let (energies_diag, velocities_diag) = model.velocity_diagonal(on(&points)).unwrap();
    let (energies_ref, velocities_ref) = full_diagonal(&model, points.view());
    assert_eq!(velocities_diag.dim(), velocities_ref.dim());
    assert!(
        energies_diag
            .iter()
            .zip(energies_ref.iter())
            .all(|(a, b)| (a - b).abs() < 1e-10)
    );
    assert_velocity_close(&velocities_diag, &velocities_ref, 1e-6, "timing precheck");
    let diagonal_run = || timed(|| model.velocity_diagonal(on(&points)).unwrap());
    let full_run = || timed(|| full_diagonal(&model, points.view()));
    let _ = black_box(diagonal_run());
    let _ = black_box(full_run());
    let mut diagonal_times = Vec::with_capacity(REPETITIONS);
    let mut full_times = Vec::with_capacity(REPETITIONS);
    for repetition in 0..REPETITIONS {
        if repetition % 2 == 0 {
            diagonal_times.push(diagonal_run());
            full_times.push(full_run());
        } else {
            full_times.push(full_run());
            diagonal_times.push(diagonal_run());
        }
    }
    diagonal_times.sort_unstable();
    full_times.sort_unstable();
    let diagonal_median = diagonal_times[REPETITIONS / 2];
    let full_median = full_times[REPETITIONS / 2];
    // Shared outputs: energies + band-diagonal velocities. The reference adds
    // the full complex velocity tensor and eigenpairs kets; temporary H and
    // eigensolver workspace are excluded.
    let output_bytes = NK * (nsta + dim * nsta) * size_of::<f64>();
    let reference_extra_bytes = NK * (dim * nsta * nsta + nsta * nsta) * size_of::<Complex64>();
    let mib = |bytes: usize| bytes as f64 / (1024.0 * 1024.0);
    println!("nk={NK}, nsta={nsta}, dim={dim}, repetitions={REPETITIONS}");
    println!("  diagonal runs: {diagonal_times:?}\n  full-velocity runs: {full_times:?}");
    println!(
        "  medians: diagonal {diagonal_median:?}, full {full_median:?}, ratio {:.3}",
        diagonal_median.as_secs_f64() / full_median.as_secs_f64()
    );
    println!(
        "  retained arrays (temporary H/workspaces excluded): diagonal ~{:.2} MiB; reference adds full velocity + kets ~{:.2} MiB ({:.2} MiB total)",
        mib(output_bytes),
        mib(reference_extra_bytes),
        mib(output_bytes + reference_extra_bytes)
    );
}
