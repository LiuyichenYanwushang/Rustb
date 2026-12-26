//! Black-box regression tests for band derivatives and operator expectations.
//!
//! Models use the periodic representations `sin q` (first derivative) and
//! `1 - cos q` (second derivative) along a Cartesian direction on oblique or
//! unit Cartesian lattices. `q σz + λ q² σx` exercises eigenvector rotation; `q σz + δ σx`
//! keeps a small avoided gap. Analytic expectations are checked against
//! independent finite differences, complex unitary conjugation and parallel
//! batch ordering.
//!
//! Run: `cargo test --release --features openblas-system --test band_derivatives`

use Rustb::prelude::*;
use ndarray::{Array1, Array2, Array3, Array4, Axis, array};
use num_complex::Complex64;
use std::f64::consts::TAU;

const ANALYTIC_TOL: f64 = 2e-9;
const FINITE_DIFFERENCE_TOL: f64 = 2e-5;
const FINITE_DIFFERENCE_STEP: f64 = 1e-4;

fn oblique_lattice() -> Array2<f64> {
    array![[1.0, 0.0], [0.31, 1.17]]
}

fn zero_centres() -> Array2<f64> {
    Array2::zeros((2, 2))
}

/// A fixed Hermitian operator with real and imaginary off-diagonal entries.
/// In the real `(σx, σz)` eigenbasis below its expectation is
/// `0.1 ± (0.7 n_x + 0.3 n_z)`.
fn two_level_operator() -> Array2<Complex64> {
    array![
        [Complex64::new(0.40, 0.0), Complex64::new(0.70, -0.30)],
        [Complex64::new(0.70, 0.30), Complex64::new(-0.20, 0.0)],
    ]
}

fn sigma_x_operator() -> Array2<Complex64> {
    array![
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
    ]
}

fn sigma_z_operator() -> Array2<Complex64> {
    array![
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(-1.0, 0.0)],
    ]
}

/// `H(q) = amplitude * sin(q) σx`.
fn q_sigma_x_model_with_amplitude(amplitude: f64) -> Model<false, 2> {
    let mut model = Model::<false, 2>::new(oblique_lattice(), zero_centres(), None).unwrap();
    model
        .add_hop(
            Complex64::new(0.0, -0.5 * amplitude),
            0,
            1,
            &array![1, 0],
            None,
        )
        .unwrap();
    model
        .add_hop(
            Complex64::new(0.0, 0.5 * amplitude),
            0,
            1,
            &array![-1, 0],
            None,
        )
        .unwrap();
    model.validate().unwrap();
    model
}

/// `H(q) = sin(q) σx`.
fn q_sigma_x_model() -> Model<false, 2> {
    q_sigma_x_model_with_amplitude(1.0)
}

/// `H(q) = amplitude * (1 - cos(q)) σz`.
fn q_squared_sigma_z_model_with_amplitude(amplitude: f64) -> Model<false, 2> {
    let mut model = Model::<false, 2>::new(oblique_lattice(), zero_centres(), None).unwrap();
    model
        .set_onsite(&array![amplitude, -amplitude], None)
        .unwrap();
    model
        .add_hop(
            Complex64::new(-0.5 * amplitude, 0.0),
            0,
            0,
            &array![1, 0],
            None,
        )
        .unwrap();
    model
        .add_hop(
            Complex64::new(0.5 * amplitude, 0.0),
            1,
            1,
            &array![1, 0],
            None,
        )
        .unwrap();
    model.validate().unwrap();
    model
}

/// `H(q) = (1 - cos(q)) σz`.
fn q_squared_sigma_z_model() -> Model<false, 2> {
    q_squared_sigma_z_model_with_amplitude(1.0)
}

/// `H(q) = sin(q) σz + λ (1 - cos(q)) σx`.
fn q_sigma_z_plus_lambda_q2_sigma_x_model(lambda: f64) -> Model<false, 2> {
    let mut model = Model::<false, 2>::new(oblique_lattice(), zero_centres(), None).unwrap();
    // Diagonal bond terms produce sin(q) σz.
    model
        .add_hop(Complex64::new(0.0, -0.5), 0, 0, &array![1, 0], None)
        .unwrap();
    model
        .add_hop(Complex64::new(0.0, 0.5), 1, 1, &array![1, 0], None)
        .unwrap();
    // On-site λ σx plus two bond terms -λ cos(q) σx.
    model
        .add_hop(Complex64::new(lambda, 0.0), 0, 1, &array![0, 0], None)
        .unwrap();
    model
        .add_hop(
            Complex64::new(-0.5 * lambda, 0.0),
            0,
            1,
            &array![1, 0],
            None,
        )
        .unwrap();
    model
        .add_hop(
            Complex64::new(-0.5 * lambda, 0.0),
            0,
            1,
            &array![-1, 0],
            None,
        )
        .unwrap();
    model.validate().unwrap();
    model
}

/// `H(q) = sin(q) σz + δ σx` with a constant small avoided gap `2δ`.
fn avoided_crossing_model(delta: f64) -> Model<false, 2> {
    let mut model = Model::<false, 2>::new(oblique_lattice(), zero_centres(), None).unwrap();
    model
        .add_hop(Complex64::new(0.0, -0.5), 0, 0, &array![1, 0], None)
        .unwrap();
    model
        .add_hop(Complex64::new(0.0, 0.5), 1, 1, &array![1, 0], None)
        .unwrap();
    model
        .add_hop(Complex64::new(delta, 0.0), 0, 1, &array![0, 0], None)
        .unwrap();
    model.validate().unwrap();
    model
}

/// `H(q) = ε I`, degenerate at every k-point.
fn scalar_model(epsilon: f64) -> Model<false, 2> {
    let mut model = Model::<false, 2>::new(oblique_lattice(), zero_centres(), None).unwrap();
    model.set_onsite(&array![epsilon, epsilon], None).unwrap();
    model.validate().unwrap();
    model
}

/// A genuinely two-dimensional complex model on an oblique lattice, with
/// both orbitals at the same centre so Lattice- and Atom-gauge eigenvectors
/// coincide for the independent `eigenpairs` reference.
fn oblique_complex_model_with<R: RMatrixData>() -> Model<false, 2, R> {
    let mut model =
        Model::<false, 2, R>::new(array![[1.27, 0.21], [-0.33, 1.09]], zero_centres(), None)
            .unwrap();
    model.set_onsite(&array![0.72, -0.68], None).unwrap();
    model
        .add_hop(Complex64::new(0.43, -0.29), 0, 1, &array![0, 0], None)
        .unwrap();
    model
        .add_hop(Complex64::new(-0.35, 0.18), 0, 1, &array![1, 0], None)
        .unwrap();
    model
        .add_hop(Complex64::new(0.26, 0.31), 0, 1, &array![0, 1], None)
        .unwrap();
    model
        .add_hop(Complex64::new(-0.18, -0.24), 0, 1, &array![1, -1], None)
        .unwrap();
    model
        .add_hop(Complex64::new(0.14, -0.09), 0, 0, &array![1, 0], None)
        .unwrap();
    model
        .add_hop(Complex64::new(-0.11, 0.16), 1, 1, &array![0, 1], None)
        .unwrap();
    model.validate().unwrap();
    model
}

fn oblique_complex_model() -> Model<false, 2> {
    oblique_complex_model_with::<NoRMatrix>()
}

fn oblique_complex_has_rmatrix_model() -> Model<false, 2, HasRMatrix> {
    let mut model = oblique_complex_model_with::<HasRMatrix>();
    model.rmatrix = HasRMatrix(Array4::from_shape_fn(
        (model.hamR.nrows(), 2, model.nsta(), model.nsta()),
        |(ir, axis, i, j)| {
            Complex64::new(
                0.03 * (2 + ir + 2 * axis + i + j) as f64,
                0.04 * (i as f64 - j as f64),
            )
        },
    ));
    model.validate().unwrap();
    model
}

type FourByFour = [[f64; 4]; 4];

const FOUR_STATE_H0_PHYS: FourByFour = [
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 2.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 4.0],
];

const FOUR_STATE_H0_ROT: FourByFour = [
    [1.0, -1.0, 0.0, 0.0],
    [-1.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 2.0, -2.0],
    [0.0, 0.0, -2.0, 2.0],
];

const FOUR_STATE_V_PHYS: FourByFour = [
    [0.0, 0.0, 0.0, 1.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0, 1.0],
    [1.0, 0.0, 1.0, 0.0],
];

const FOUR_STATE_V_ROT: FourByFour = [
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, -1.0],
    [1.0, 0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0, -1.0],
];

/// Build the four-state probe `H(k) = H0 + V sin(2πk) + W (1 - cos(2πk))`.
fn four_state_model(h0: &FourByFour, v: &FourByFour, w: &FourByFour) -> Model<true, 1> {
    let mut model = Model::<true, 1>::new(array![[1.0]], array![[0.0], [0.0]], None).unwrap();
    for i in 0..4 {
        for j in i..4 {
            model
                .add_element(
                    Complex64::new(h0[i][j] + w[i][j], 0.0),
                    i,
                    j,
                    &array![0isize],
                )
                .unwrap();
        }
    }
    for i in 0..4 {
        for j in 0..4 {
            model
                .add_element(
                    Complex64::new(-0.5 * w[i][j], -0.5 * v[i][j]),
                    i,
                    j,
                    &array![1isize],
                )
                .unwrap();
        }
    }
    model.validate().unwrap();
    model
}

fn four_state_models(v_scale: f64, w_phys: &FourByFour, w_rot: &FourByFour) -> [Model<true, 1>; 2] {
    let v_phys = FOUR_STATE_V_PHYS.map(|row| row.map(|value| value * v_scale));
    let v_rot = FOUR_STATE_V_ROT.map(|row| row.map(|value| value * v_scale));
    [
        four_state_model(&FOUR_STATE_H0_PHYS, &v_phys, w_phys),
        four_state_model(&FOUR_STATE_H0_ROT, &v_rot, w_rot),
    ]
}

/// Same block rotation on states (0, 1) and (2, 3), so it commutes with S_z.
fn four_state_block_rotation(theta: f64) -> FourByFour {
    let mut u = [[0.0_f64; 4]; 4];
    let (s, c) = theta.sin_cos();
    u[0][0] = c;
    u[0][1] = s;
    u[1][0] = -s;
    u[1][1] = c;
    u[2][2] = c;
    u[2][3] = s;
    u[3][2] = -s;
    u[3][3] = c;
    u
}

fn four_state_transform(u: &FourByFour, matrix: &FourByFour) -> FourByFour {
    let mut out = [[0.0_f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            for k in 0..4 {
                for l in 0..4 {
                    out[i][j] += u[i][k] * matrix[k][l] * u[j][l];
                }
            }
        }
    }
    out
}

/// `S_z/ħ = σ_z/2` in the spin-major state order.
fn four_state_spin_z_operator() -> Array2<Complex64> {
    Array2::from_shape_fn((4, 4), |(i, j)| {
        if i == j {
            Complex64::new(if i < 2 { 0.5 } else { -0.5 }, 0.0)
        } else {
            Complex64::new(0.0, 0.0)
        }
    })
}

fn gamma_cubic_parameters() -> Parameters<1> {
    Parameters {
        conditions: Conditions::fixed(300.0, 0.0, 0.0),
        kmesh: [1],
        integration: Integration::Direct,
    }
}

fn f64_values<'a>(values: impl Iterator<Item = &'a f64>) -> Vec<f64> {
    values.copied().collect()
}

fn assert_close(actual: &[f64], expected: &[f64], tol: f64, what: &str) {
    assert_eq!(actual.len(), expected.len(), "{what}: length mismatch");
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let bound = tol * (1.0 + actual.abs().max(expected.abs()));
        assert!(
            (actual - expected).abs() <= bound,
            "{what}[{index}]: actual {actual:.12e}, expected {expected:.12e}, diff {:.3e} > {bound:.3e}",
            (actual - expected).abs()
        );
    }
}

fn k_of_q(q: f64) -> Array1<f64> {
    array![q / TAU, 0.0]
}

#[derive(Clone, Copy)]
struct TwoLevel {
    energies: [f64; 2],
    velocity: [f64; 2],
    curvature: [f64; 2],
    expectation: [f64; 2],
    expectation_gradient: [f64; 2],
}

/// Analytic derivatives of the eigenvalues and of `two_level_operator()`
/// for `H = a σz + b σx` at fixed `k`, differentiated with respect to `q`.
fn two_level(a: f64, b: f64, da: f64, db: f64, dda: f64, ddb: f64) -> TwoLevel {
    let r = (a * a + b * b).sqrt();
    let r_first = (a * da + b * db) / r;
    let r_second =
        (da * da + a * dda + db * db + b * ddb) / r - (a * da + b * db).powi(2) / (r * r * r);
    let n_z = a / r;
    let n_x = b / r;
    let n_z_first = (da * b * b - a * b * db) / (r * r * r);
    let n_x_first = (db * a * a - b * a * da) / (r * r * r);
    let (o0, ox, oz) = (0.1, 0.7, 0.3);
    let value = ox * n_x + oz * n_z;
    let value_first = ox * n_x_first + oz * n_z_first;
    TwoLevel {
        energies: [-r, r],
        velocity: [-r_first, r_first],
        curvature: [-r_second, r_second],
        expectation: [o0 - value, o0 + value],
        expectation_gradient: [-value_first, value_first],
    }
}

fn check_two_level(model: &Model<false, 2>, q: f64, direction: [f64; 2], expected: &TwoLevel) {
    let k = k_of_q(q);
    let operator = two_level_operator();
    let result = model
        .band_derivatives_projected(at(&k.view()), direction, &operator)
        .unwrap();
    for field in [
        &result.energies,
        &result.velocity,
        &result.curvature,
        &result.expectation,
        &result.expectation_gradient,
    ] {
        assert_eq!(field.ndim(), 1);
        assert_eq!(field.shape(), &[2usize][..]);
    }
    let scale = direction[0];
    let scale2 = scale * scale;
    let energies = expected.energies;
    let velocity = [scale * expected.velocity[0], scale * expected.velocity[1]];
    let curvature = [
        scale2 * expected.curvature[0],
        scale2 * expected.curvature[1],
    ];
    let expectation = expected.expectation;
    let expectation_gradient = [
        scale * expected.expectation_gradient[0],
        scale * expected.expectation_gradient[1],
    ];
    assert_close(
        &f64_values(result.energies.iter()),
        &energies,
        ANALYTIC_TOL,
        "energies",
    );
    assert_close(
        &f64_values(result.velocity.iter()),
        &velocity,
        ANALYTIC_TOL,
        "velocity",
    );
    assert_close(
        &f64_values(result.curvature.iter()),
        &curvature,
        ANALYTIC_TOL,
        "curvature",
    );
    assert_close(
        &f64_values(result.expectation.iter()),
        &expectation,
        ANALYTIC_TOL,
        "expectation",
    );
    assert_close(
        &f64_values(result.expectation_gradient.iter()),
        &expectation_gradient,
        ANALYTIC_TOL,
        "expectation_gradient",
    );
    let solved_energies = f64_values(model.energies(at(&k.view())).unwrap().iter());
    assert_close(
        &f64_values(result.energies.iter()),
        &solved_energies,
        1e-11,
        "energies vs Solve",
    );
}

fn check_expected_fields(result: &BandDerivatives<Array1<f64>>, expected: &TwoLevel, label: &str) {
    for field in [
        &result.energies,
        &result.velocity,
        &result.curvature,
        &result.expectation,
        &result.expectation_gradient,
    ] {
        assert_eq!(field.ndim(), 1, "{label}: field ndim");
        assert_eq!(field.shape(), &[2usize][..], "{label}: field shape");
    }
    assert_close(
        &f64_values(result.energies.iter()),
        &expected.energies,
        ANALYTIC_TOL,
        &format!("{label} energies"),
    );
    assert_close(
        &f64_values(result.velocity.iter()),
        &expected.velocity,
        ANALYTIC_TOL,
        &format!("{label} velocity"),
    );
    assert_close(
        &f64_values(result.curvature.iter()),
        &expected.curvature,
        ANALYTIC_TOL,
        &format!("{label} curvature"),
    );
    assert_close(
        &f64_values(result.expectation.iter()),
        &expected.expectation,
        ANALYTIC_TOL,
        &format!("{label} expectation"),
    );
    assert_close(
        &f64_values(result.expectation_gradient.iter()),
        &expected.expectation_gradient,
        ANALYTIC_TOL,
        &format!("{label} expectation gradient"),
    );
}

fn fractional_shift(lat: &Array2<f64>, direction: [f64; 2], step: f64) -> Array1<f64> {
    Array1::from_shape_fn(2, |j| {
        (direction[0] * lat[[j, 0]] + direction[1] * lat[[j, 1]]) * step / TAU
    })
}

fn finite_difference_bands(
    model: &Model<false, 2>,
    k: &Array1<f64>,
    direction: [f64; 2],
    step: f64,
) -> (Array1<f64>, Array1<f64>, Array1<f64>) {
    let shift = fractional_shift(&model.lat, direction, step);
    let kp = k + &shift;
    let km = k - &shift;
    let e0 = model.energies(at(&k.view())).unwrap();
    let ep = model.energies(at(&kp.view())).unwrap();
    let em = model.energies(at(&km.view())).unwrap();
    let n = model.nsta();
    let mut velocity = Array1::zeros(n);
    let mut curvature = Array1::zeros(n);
    for band in 0..n {
        velocity[band] = (ep[band] - em[band]) / (2.0 * step);
        curvature[band] = (ep[band] - 2.0 * e0[band] + em[band]) / (step * step);
    }
    (e0, velocity, curvature)
}

fn expectation_reference(
    model: &Model<false, 2>,
    k: &Array1<f64>,
    operator: &Array2<Complex64>,
) -> Array1<f64> {
    let (_, kets) = model.eigenpairs(at(&k.view())).unwrap().into_parts();
    let n = model.nsta();
    let mut out = Array1::zeros(n);
    for band in 0..n {
        let ket = kets.row(band);
        let mut value = Complex64::new(0.0, 0.0);
        for i in 0..n {
            for j in 0..n {
                value += ket[i].conj() * operator[[i, j]] * ket[j];
            }
        }
        assert!(
            value.im.abs() < 1e-8,
            "reference expectation is not real: {value}"
        );
        out[band] = value.re;
    }
    out
}

fn expectation_gradient_reference(
    model: &Model<false, 2>,
    k: &Array1<f64>,
    operator: &Array2<Complex64>,
    direction: [f64; 2],
    step: f64,
) -> Array1<f64> {
    let shift = fractional_shift(&model.lat, direction, step);
    let kp = k + &shift;
    let km = k - &shift;
    let ep = expectation_reference(model, &kp, operator);
    let em = expectation_reference(model, &km, operator);
    let mut out = Array1::zeros(model.nsta());
    for band in 0..out.len() {
        out[band] = (ep[band] - em[band]) / (2.0 * step);
    }
    out
}

fn complex_rotation() -> Array2<Complex64> {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    array![
        [Complex64::new(s, 0.0), Complex64::new(0.0, s)],
        [Complex64::new(0.0, s), Complex64::new(s, 0.0)],
    ]
}

fn conjugated_model(model: &Model<false, 2>, unitary: &Array2<Complex64>) -> Model<false, 2> {
    let dagger = unitary.t().mapv(|value| value.conj());
    let mut transformed = model.clone();
    for r_index in 0..model.ham.len_of(Axis(0)) {
        let block = model.ham.index_axis(Axis(0), r_index).to_owned();
        let rotated = unitary.dot(&block).dot(&dagger);
        for i in 0..2 {
            for j in 0..2 {
                transformed.ham[[r_index, i, j]] = rotated[[i, j]];
            }
        }
    }
    transformed.validate().unwrap();
    transformed
}

#[test]
fn periodic_two_level_models_match_analytic_derivatives() {
    let directions = [[1.0, 0.0], [2.4, 0.0], [0.0, 1.0], [1.6, -0.9]];
    let q_sigma_x = q_sigma_x_model();
    let q_squared_sigma_z = q_squared_sigma_z_model();
    let lambda = 0.6;
    let rotating = q_sigma_z_plus_lambda_q2_sigma_x_model(lambda);
    for &q in &[0.35_f64, 1.2, 2.3] {
        let expected = two_level(0.0, q.sin(), 0.0, q.cos(), 0.0, -q.sin());
        for direction in directions {
            check_two_level(&q_sigma_x, q, direction, &expected);
        }
        let expected = two_level(1.0 - q.cos(), 0.0, q.sin(), 0.0, q.cos(), 0.0);
        for direction in directions {
            check_two_level(&q_squared_sigma_z, q, direction, &expected);
        }
        let expected = two_level(
            q.sin(),
            lambda * (1.0 - q.cos()),
            q.cos(),
            lambda * q.sin(),
            -q.sin(),
            lambda * q.cos(),
        );
        for direction in directions {
            check_two_level(&rotating, q, direction, &expected);
        }
    }
    for delta in [0.05, 1e-3] {
        let avoided = avoided_crossing_model(delta);
        for &q in &[0.0_f64, 0.7, 2.1] {
            let expected = two_level(q.sin(), delta, q.cos(), 0.0, -q.sin(), 0.0);
            for direction in directions {
                check_two_level(&avoided, q, direction, &expected);
            }
        }
    }
}

#[test]
fn q_zero_degenerate_blocks_resolve_slopes_curvatures_and_rotation() {
    let k0 = array![0.0, 0.0];
    let sigma_x = sigma_x_operator();
    let sigma_z = sigma_z_operator();

    // q σx: H(0)=0 but V=σx, so the two states have distinct slopes ±1.
    let q_sigma_x = q_sigma_x_model();
    let result = q_sigma_x
        .band_derivatives_projected(at(&k0.view()), [1.0, 0.0], &sigma_x)
        .unwrap();
    check_expected_fields(
        &result,
        &TwoLevel {
            energies: [0.0, 0.0],
            velocity: [-1.0, 1.0],
            curvature: [0.0, 0.0],
            expectation: [-1.0, 1.0],
            expectation_gradient: [0.0, 0.0],
        },
        "q σx at q=0",
    );
    assert!(matches!(
        q_sigma_x.band_hessian(at(&k0.view())),
        Err(TbError::AmbiguousBandBasis { .. })
    ));
    assert!(matches!(
        q_sigma_x.expectation_gradient(at(&k0.view()), &sigma_x),
        Err(TbError::AmbiguousBandBasis { .. })
    ));

    // q² σz: V=0 and W=σz, so curvature is resolved by diagonalizing B.
    let q_squared_sigma_z = q_squared_sigma_z_model();
    let result = q_squared_sigma_z
        .band_derivatives_projected(at(&k0.view()), [1.0, 0.0], &sigma_z)
        .unwrap();
    check_expected_fields(
        &result,
        &TwoLevel {
            energies: [0.0, 0.0],
            velocity: [0.0, 0.0],
            curvature: [-1.0, 1.0],
            expectation: [-1.0, 1.0],
            expectation_gradient: [0.0, 0.0],
        },
        "q² σz with σz at q=0",
    );

    // q σz + λ q² σx: V=σz and W=λ σx. With σx the off-diagonal block
    // rotation contributes ±λ/(2·scale) in q; direction [2,0] gives ±λ.
    let lambda = 0.5;
    let rotating = q_sigma_z_plus_lambda_q2_sigma_x_model(lambda);
    let result = rotating
        .band_derivatives_projected(at(&k0.view()), [2.0, 0.0], &sigma_x)
        .unwrap();
    check_expected_fields(
        &result,
        &TwoLevel {
            energies: [0.0, 0.0],
            velocity: [-2.0, 2.0],
            curvature: [0.0, 0.0],
            expectation: [0.0, 0.0],
            expectation_gradient: [-lambda, lambda],
        },
        "q σz + λ q² σx with σx at q=0, direction scale 2",
    );
}

#[test]
fn q_squared_sigma_z_coupled_operator_reports_third_order_diagnostic() {
    let k0 = array![0.0, 0.0];
    let model = q_squared_sigma_z_model();
    let sigma_x = sigma_x_operator();
    let error = model
        .band_derivatives_projected(at(&k0.view()), [1.0, 0.0], &sigma_x)
        .unwrap_err();
    match error {
        TbError::ThirdOrderEffectiveTermRequired { context, message } => {
            assert_eq!(context, "band_derivatives_projected");
            assert!(!message.is_empty(), "diagnostic message must not be empty");
        }
        other => panic!("expected ThirdOrderEffectiveTermRequired, got {other:?}"),
    }
    // The same degenerate point is rejected by the isolated-band APIs.
    assert!(matches!(
        model.band_hessian(at(&k0.view())),
        Err(TbError::AmbiguousBandBasis { .. })
    ));
    let sigma_z = sigma_z_operator();
    assert!(matches!(
        model.expectation_gradient(at(&k0.view()), &sigma_z),
        Err(TbError::AmbiguousBandBasis { .. })
    ));
    // An operator diagonal in the curvature basis avoids the missing term.
    let ok = model
        .band_derivatives_projected(at(&k0.view()), [1.0, 0.0], &sigma_z)
        .unwrap();
    assert_close(
        &f64_values(ok.curvature.iter()),
        &[-1.0, 1.0],
        ANALYTIC_TOL,
        "q² σz curvature with σz at q=0",
    );
}

#[test]
fn scalar_hamiltonian_reports_ambiguity() {
    let model = scalar_model(0.37);
    let operator = two_level_operator();
    let k = array![0.13, 0.27];
    for direction in [[1.0, 0.0], [0.0, 1.0], [0.6, -0.8]] {
        assert!(
            matches!(
                model.band_derivatives_projected(at(&k.view()), direction, &operator),
                Err(TbError::AmbiguousBandBasis { .. })
            ),
            "degenerate scalar Hamiltonian must report ambiguous bands for {direction:?}"
        );
    }
    let points = array![[0.0, 0.0], [0.13, 0.27]];
    assert!(matches!(
        model.band_derivatives_projected(on(&points), [1.0, 0.0], &operator),
        Err(TbError::AmbiguousBandBasis { .. })
    ));
    assert!(matches!(
        model.band_derivatives_projected(on(&points).parallel(), [1.0, 0.0], &operator),
        Err(TbError::AmbiguousBandBasis { .. })
    ));
    assert!(matches!(
        model.band_hessian(at(&k.view())),
        Err(TbError::AmbiguousBandBasis { .. })
    ));
    assert!(matches!(
        model.expectation_gradient(at(&k.view()), &operator),
        Err(TbError::AmbiguousBandBasis { .. })
    ));
}

#[test]
fn oblique_complex_model_matches_independent_finite_differences() {
    let model = oblique_complex_model();
    let operator = two_level_operator();
    let points = array![[0.13, 0.27], [-0.21, 0.19], [0.37, -0.11], [0.44, 0.31],];
    for k in points.rows() {
        let k = k.to_owned();
        let gaps = model.energies(at(&k.view())).unwrap();
        assert!(
            gaps[1] - gaps[0] > 1e-2,
            "test point {k:?} is too close to degeneracy: {gaps:?}"
        );
        for direction in [[1.0, 0.0], [0.3, -0.8], [1.7, 1.1]] {
            let result = model
                .band_derivatives_projected(at(&k.view()), direction, &operator)
                .unwrap();
            let (e_ref, v_ref, c_ref) =
                finite_difference_bands(&model, &k, direction, FINITE_DIFFERENCE_STEP);
            let exp_ref = expectation_reference(&model, &k, &operator);
            let grad_ref = expectation_gradient_reference(
                &model,
                &k,
                &operator,
                direction,
                FINITE_DIFFERENCE_STEP,
            );
            assert_eq!(result.energies.ndim(), 1);
            assert_eq!(result.energies.shape(), &[2usize][..]);
            assert_close(
                &f64_values(result.energies.iter()),
                &f64_values(e_ref.iter()),
                1e-10,
                "energies vs Solve",
            );
            assert_close(
                &f64_values(result.velocity.iter()),
                &f64_values(v_ref.iter()),
                FINITE_DIFFERENCE_TOL,
                "velocity vs finite difference",
            );
            assert_close(
                &f64_values(result.curvature.iter()),
                &f64_values(c_ref.iter()),
                FINITE_DIFFERENCE_TOL,
                "curvature vs finite difference",
            );
            assert_close(
                &f64_values(result.expectation.iter()),
                &f64_values(exp_ref.iter()),
                1e-9,
                "expectation vs eigenpairs",
            );
            assert_close(
                &f64_values(result.expectation_gradient.iter()),
                &f64_values(grad_ref.iter()),
                FINITE_DIFFERENCE_TOL,
                "expectation gradient vs finite difference",
            );
        }
    }
}

#[test]
fn nondegenerate_general_tensors_contract_to_projected_derivatives() {
    let model = oblique_complex_model();
    let operator = two_level_operator();
    let nsta = model.nsta();
    let dim = model.dim_r();
    let points = array![[0.13, 0.27], [-0.21, 0.19], [0.37, -0.11]];
    let directions = [[1.0, 0.0], [0.0, 1.0], [0.7, -1.3], [2.0, 0.5]];
    for k in points.rows() {
        let k = k.to_owned();
        let hessian = model.band_hessian(at(&k.view())).unwrap();
        let gradient = model
            .expectation_gradient(at(&k.view()), &operator)
            .unwrap();
        let (energies, velocity) = model.velocity_diagonal(at(&k.view())).unwrap();
        assert_eq!(hessian.dim(), (dim, dim, nsta));
        assert_eq!(gradient.dim(), (dim, nsta));
        assert_eq!(velocity.dim(), (dim, nsta));
        assert_eq!(energies.len(), nsta);
        for alpha in 0..dim {
            for beta in 0..dim {
                for band in 0..nsta {
                    assert!(
                        (hessian[[alpha, beta, band]] - hessian[[beta, alpha, band]]).abs() < 1e-10,
                        "Hessian asymmetry at {alpha},{beta},{band}"
                    );
                }
            }
        }
        for direction in directions {
            let projected = model
                .band_derivatives_projected(at(&k.view()), direction, &operator)
                .unwrap();
            let mut velocity_projected = vec![0.0; nsta];
            let mut curvature_projected = vec![0.0; nsta];
            let mut gradient_projected = vec![0.0; nsta];
            for band in 0..nsta {
                for alpha in 0..dim {
                    velocity_projected[band] += direction[alpha] * velocity[[alpha, band]];
                    gradient_projected[band] += direction[alpha] * gradient[[alpha, band]];
                    for beta in 0..dim {
                        curvature_projected[band] +=
                            direction[alpha] * direction[beta] * hessian[[alpha, beta, band]];
                    }
                }
            }
            assert_close(
                &f64_values(projected.energies.iter()),
                &f64_values(energies.iter()),
                1e-10,
                "projected energies vs velocity_diagonal",
            );
            assert_close(
                &f64_values(projected.velocity.iter()),
                &velocity_projected,
                ANALYTIC_TOL,
                "velocity contraction",
            );
            assert_close(
                &f64_values(projected.curvature.iter()),
                &curvature_projected,
                ANALYTIC_TOL,
                "curvature contraction",
            );
            assert_close(
                &f64_values(projected.expectation_gradient.iter()),
                &gradient_projected,
                ANALYTIC_TOL,
                "expectation gradient contraction",
            );
        }
    }
}

#[test]
fn complex_unitary_conjugation_preserves_derivatives() {
    let model = oblique_complex_model();
    let unitary = complex_rotation();
    let dagger = unitary.t().mapv(|value| value.conj());
    let rotated = conjugated_model(&model, &unitary);
    let operator = two_level_operator();
    let rotated_operator = unitary.dot(&operator).dot(&dagger);
    let points = array![[0.13, 0.27], [-0.21, 0.19], [0.37, -0.11]];
    for k in points.rows() {
        let k = k.to_owned();
        for direction in [[1.0, 0.0], [0.3, -0.8], [1.7, 1.1]] {
            let original = model
                .band_derivatives_projected(at(&k.view()), direction, &operator)
                .unwrap();
            let transformed = rotated
                .band_derivatives_projected(at(&k.view()), direction, &rotated_operator)
                .unwrap();
            assert_close(
                &f64_values(original.energies.iter()),
                &f64_values(transformed.energies.iter()),
                ANALYTIC_TOL,
                "conjugated energies",
            );
            assert_close(
                &f64_values(original.velocity.iter()),
                &f64_values(transformed.velocity.iter()),
                ANALYTIC_TOL,
                "conjugated velocity",
            );
            assert_close(
                &f64_values(original.curvature.iter()),
                &f64_values(transformed.curvature.iter()),
                ANALYTIC_TOL,
                "conjugated curvature",
            );
            assert_close(
                &f64_values(original.expectation.iter()),
                &f64_values(transformed.expectation.iter()),
                ANALYTIC_TOL,
                "conjugated expectation",
            );
            assert_close(
                &f64_values(original.expectation_gradient.iter()),
                &f64_values(transformed.expectation_gradient.iter()),
                ANALYTIC_TOL,
                "conjugated expectation gradient",
            );
        }
    }
}

#[test]
fn invalid_inputs_return_structured_errors() {
    let model = oblique_complex_model();
    let k = array![0.13, 0.27];
    let operator = two_level_operator();

    let mut non_hermitian = operator.clone();
    non_hermitian[[0, 1]] += Complex64::new(0.1, 0.0);
    for result in [
        model
            .band_derivatives_projected(at(&k.view()), [1.0, 0.0], &non_hermitian)
            .map(|_| ()),
        model
            .expectation_gradient(at(&k.view()), &non_hermitian)
            .map(|_| ()),
    ] {
        assert!(matches!(
            result,
            Err(TbError::InvalidBandDerivativeParameter {
                parameter: "operator",
                ..
            })
        ));
    }

    let wrong_shape = Array2::<Complex64>::zeros((1, 1));
    assert!(matches!(
        model.band_derivatives_projected(at(&k.view()), [1.0, 0.0], &wrong_shape),
        Err(TbError::InvalidArrayShape { .. })
    ));
    assert!(matches!(
        model.band_derivatives_projected(at(&k.view()), [f64::NAN, 0.0], &operator),
        Err(TbError::InvalidBandDerivativeParameter {
            parameter: "direction",
            ..
        })
    ));

    let bad_k = array![f64::INFINITY, 0.0];
    assert!(
        model
            .band_derivatives_projected(at(&bad_k.view()), [1.0, 0.0], &operator)
            .is_err()
    );
    assert!(model.band_hessian(at(&bad_k.view())).is_err());
    assert!(
        model
            .expectation_gradient(at(&bad_k.view()), &operator)
            .is_err()
    );

    let mut broken = model.clone();
    broken.ham = Array3::zeros((model.hamR.nrows(), model.nsta() + 1, model.nsta() + 1));
    assert!(
        broken
            .band_derivatives_projected(at(&k.view()), [1.0, 0.0], &operator)
            .is_err()
    );
    assert!(broken.band_hessian(at(&k.view())).is_err());
    assert!(
        broken
            .expectation_gradient(at(&k.view()), &operator)
            .is_err()
    );
}

#[test]
fn parallel_batch_preserves_point_order() {
    let model = oblique_complex_model();
    let operator = two_level_operator();
    let direction = [0.7, -1.3];
    let points = array![
        [0.13, 0.27],
        [-0.21, 0.19],
        [0.37, -0.11],
        [0.04, 0.06],
        [0.44, 0.31],
        [-0.15, -0.23],
    ];
    let nk = points.nrows();
    let nsta = model.nsta();
    for k in points.rows() {
        let gaps = model.energies(at(&k)).unwrap();
        assert!(
            gaps[1] - gaps[0] > 1e-2,
            "parallel test point {k:?} is too close to degeneracy: {gaps:?}"
        );
    }
    let serial = model
        .band_derivatives_projected(on(&points), direction, &operator)
        .unwrap();
    for field in [
        &serial.energies,
        &serial.velocity,
        &serial.curvature,
        &serial.expectation,
        &serial.expectation_gradient,
    ] {
        assert_eq!(field.ndim(), 2);
        assert_eq!(field.shape(), &[nk, nsta][..]);
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let parallel = pool
        .install(|| model.band_derivatives_projected(on(&points).parallel(), direction, &operator))
        .unwrap();
    let names = [
        "energies",
        "velocity",
        "curvature",
        "expectation",
        "expectation_gradient",
    ];
    let serial_values = [
        f64_values(serial.energies.iter()),
        f64_values(serial.velocity.iter()),
        f64_values(serial.curvature.iter()),
        f64_values(serial.expectation.iter()),
        f64_values(serial.expectation_gradient.iter()),
    ];
    let parallel_values = [
        f64_values(parallel.energies.iter()),
        f64_values(parallel.velocity.iter()),
        f64_values(parallel.curvature.iter()),
        f64_values(parallel.expectation.iter()),
        f64_values(parallel.expectation_gradient.iter()),
    ];
    let mut single_values: [Vec<f64>; 5] = std::array::from_fn(|_| Vec::with_capacity(nk * nsta));
    for ik in 0..nk {
        let single = model
            .band_derivatives_projected(at(&points.row(ik)), direction, &operator)
            .unwrap();
        single_values[0].extend(single.energies.iter().copied());
        single_values[1].extend(single.velocity.iter().copied());
        single_values[2].extend(single.curvature.iter().copied());
        single_values[3].extend(single.expectation.iter().copied());
        single_values[4].extend(single.expectation_gradient.iter().copied());
    }
    for index in 0..names.len() {
        assert_close(
            &serial_values[index],
            &parallel_values[index],
            1e-11,
            &format!("parallel {}", names[index]),
        );
        assert_close(
            &serial_values[index],
            &single_values[index],
            1e-10,
            &format!("batch vs single {}", names[index]),
        );
    }
    let dim = model.dim_r();
    let serial_hessian = model.band_hessian(on(&points)).unwrap();
    let parallel_hessian = pool
        .install(|| model.band_hessian(on(&points).parallel()))
        .unwrap();
    assert_eq!(serial_hessian.dim(), (nk, dim, dim, nsta));
    assert_eq!(parallel_hessian.dim(), (nk, dim, dim, nsta));
    assert_close(
        &f64_values(serial_hessian.iter()),
        &f64_values(parallel_hessian.iter()),
        1e-11,
        "parallel band_hessian",
    );
    let serial_gradient = model.expectation_gradient(on(&points), &operator).unwrap();
    let parallel_gradient = pool
        .install(|| model.expectation_gradient(on(&points).parallel(), &operator))
        .unwrap();
    assert_eq!(serial_gradient.dim(), (nk, dim, nsta));
    assert_eq!(parallel_gradient.dim(), (nk, dim, nsta));
    assert_close(
        &f64_values(serial_gradient.iter()),
        &f64_values(parallel_gradient.iter()),
        1e-11,
        "parallel expectation_gradient",
    );
    for ik in 0..nk {
        let single_hessian = model.band_hessian(at(&points.row(ik))).unwrap();
        assert_close(
            &f64_values(single_hessian.iter()),
            &f64_values(serial_hessian.index_axis(Axis(0), ik).iter()),
            1e-10,
            "band_hessian batch vs single",
        );
        let single_gradient = model
            .expectation_gradient(at(&points.row(ik)), &operator)
            .unwrap();
        assert_close(
            &f64_values(single_gradient.iter()),
            &f64_values(serial_gradient.index_axis(Axis(0), ik).iter()),
            1e-10,
            "expectation_gradient batch vs single",
        );
    }
}

#[test]
fn has_rmatrix_does_not_perturb_lattice_gauge_derivatives() {
    let plain = oblique_complex_model();
    let positioned = oblique_complex_has_rmatrix_model();
    assert!(positioned.has_rmatrix());
    let operator = two_level_operator();
    let points = array![[0.13, 0.27], [-0.21, 0.19], [0.37, -0.11]];
    for k in points.rows() {
        let k = k.to_owned();
        for direction in [[1.0, 0.0], [0.3, -0.8], [1.7, 1.1]] {
            let plain_result = plain
                .band_derivatives_projected(at(&k.view()), direction, &operator)
                .unwrap();
            let positioned_result = positioned
                .band_derivatives_projected(at(&k.view()), direction, &operator)
                .unwrap();
            for (name, plain_field, positioned_field) in [
                (
                    "energies",
                    &plain_result.energies,
                    &positioned_result.energies,
                ),
                (
                    "velocity",
                    &plain_result.velocity,
                    &positioned_result.velocity,
                ),
                (
                    "curvature",
                    &plain_result.curvature,
                    &positioned_result.curvature,
                ),
                (
                    "expectation",
                    &plain_result.expectation,
                    &positioned_result.expectation,
                ),
                (
                    "expectation_gradient",
                    &plain_result.expectation_gradient,
                    &positioned_result.expectation_gradient,
                ),
            ] {
                assert_close(
                    &f64_values(plain_field.iter()),
                    &f64_values(positioned_field.iter()),
                    1e-12,
                    name,
                );
            }
        }
        assert_close(
            &f64_values(plain.band_hessian(at(&k.view())).unwrap().iter()),
            &f64_values(positioned.band_hessian(at(&k.view())).unwrap().iter()),
            1e-12,
            "HasRMatrix band_hessian",
        );
        assert_close(
            &f64_values(
                plain
                    .expectation_gradient(at(&k.view()), &operator)
                    .unwrap()
                    .iter(),
            ),
            &f64_values(
                positioned
                    .expectation_gradient(at(&k.view()), &operator)
                    .unwrap()
                    .iter(),
            ),
            1e-12,
            "HasRMatrix expectation_gradient",
        );
    }
}

#[test]
fn four_state_basis_change_preserves_derivatives_and_cubic_gamma() {
    let w_phys: FourByFour = [
        [3.5, 0.0, 0.5, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.5, 0.0, 6.5, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ];
    let w_rot: FourByFour = [
        [1.75, 1.75, 0.25, 0.25],
        [1.75, 1.75, 0.25, 0.25],
        [0.25, 0.25, 3.25, 3.25],
        [0.25, 0.25, 3.25, 3.25],
    ];
    let models = four_state_models(1.0, &w_phys, &w_rot);
    let spin_z = four_state_spin_z_operator();
    let params = gamma_cubic_parameters();
    let gamma = array![0.0];
    for (label, model) in ["physical", "Hadamard-rotated"].into_iter().zip(models) {
        let result = model
            .band_derivatives_projected(at(&gamma.view()), [1.0], &spin_z)
            .unwrap();
        assert_close(
            &f64_values(result.energies.iter()),
            &[0.0, 0.0, 2.0, 4.0],
            ANALYTIC_TOL,
            &format!("{label} energies"),
        );
        assert_close(
            &f64_values(result.velocity.iter()),
            &[0.0; 4],
            ANALYTIC_TOL,
            &format!("{label} velocity"),
        );
        assert_close(
            &f64_values(result.curvature.iter()),
            &[3.0, 5.0, 1.0, 1.0],
            ANALYTIC_TOL,
            &format!("{label} curvature"),
        );
        assert_close(
            &f64_values(result.expectation.iter()),
            &[0.5, -0.5, 0.5, -0.5],
            ANALYTIC_TOL,
            &format!("{label} spin expectation"),
        );
        assert_close(
            &f64_values(result.expectation_gradient.iter()),
            &[0.0; 4],
            ANALYTIC_TOL,
            &format!("{label} spin expectation gradient"),
        );
        let cubic = model
            .edelstein_cubic(&params, [1.0], SpinDirection::Z, None)
            .unwrap();
        assert_close(
            &f64_values(cubic.response.iter()),
            &[0.0],
            ANALYTIC_TOL,
            &format!("{label} cubic Edelstein at Gamma"),
        );
    }
}

#[test]
fn resolvable_tiny_slope_and_curvature_splittings_are_not_erased() {
    const TINY: f64 = 1e-8;
    let k0 = array![0.0, 0.0];
    let sigma_x = sigma_x_operator();
    let sigma_z = sigma_z_operator();

    let tiny_slope = q_sigma_x_model_with_amplitude(TINY);
    let slope = tiny_slope
        .band_derivatives_projected(at(&k0.view()), [1.0, 0.0], &sigma_x)
        .unwrap();
    let velocity = f64_values(slope.velocity.iter());
    assert!(
        (velocity[0] + TINY).abs() <= 1e-4 * TINY && (velocity[1] - TINY).abs() <= 1e-4 * TINY,
        "tiny slope splitting must be resolved, got {velocity:?}"
    );
    assert!(
        slope
            .curvature
            .iter()
            .all(|value| value.abs() <= 1e-4 * TINY),
        "slope-split model curvature should vanish, got {:?}",
        slope.curvature
    );

    let tiny_curvature = q_squared_sigma_z_model_with_amplitude(TINY);
    let curvature_result = tiny_curvature
        .band_derivatives_projected(at(&k0.view()), [1.0, 0.0], &sigma_z)
        .unwrap();
    let curvature = f64_values(curvature_result.curvature.iter());
    assert!(
        (curvature[0] + TINY).abs() <= 1e-4 * TINY && (curvature[1] - TINY).abs() <= 1e-4 * TINY,
        "tiny curvature splitting must be resolved, got {curvature:?}"
    );
    assert!(
        curvature_result
            .velocity
            .iter()
            .all(|value| value.abs() <= 1e-4 * TINY),
        "equal-slope model velocity should vanish, got {:?}",
        curvature_result.velocity
    );

    // A huge, decoupled remote block must not inflate the error scale used
    // inside the degenerate P doublet and merge these smaller splittings.
    const REMOTE_SCALE: f64 = 1e6;
    const TINY_SPLIT: f64 = 1e-9;
    let gamma = array![0.0];
    let identity = Array2::<Complex64>::eye(4);
    let zero: FourByFour = [[0.0; 4]; 4];

    let mut v_slope = [[0.0; 4]; 4];
    v_slope[0][2] = TINY_SPLIT;
    v_slope[2][0] = TINY_SPLIT;
    v_slope[1][1] = REMOTE_SCALE;
    v_slope[3][3] = REMOTE_SCALE;
    let remote_slope = four_state_model(&FOUR_STATE_H0_PHYS, &v_slope, &zero);
    let slope_result = remote_slope
        .band_derivatives_projected(at(&gamma.view()), [1.0], &identity)
        .unwrap();
    let remote_velocity = f64_values(slope_result.velocity.iter());
    assert!(
        (remote_velocity[0] + TINY_SPLIT).abs() <= 1e-4 * TINY_SPLIT
            && (remote_velocity[1] - TINY_SPLIT).abs() <= 1e-4 * TINY_SPLIT,
        "remote block must not erase tiny P slope splitting, got {remote_velocity:?}"
    );

    let mut w_curvature = [[0.0; 4]; 4];
    w_curvature[0][2] = TINY_SPLIT;
    w_curvature[2][0] = TINY_SPLIT;
    w_curvature[1][1] = REMOTE_SCALE;
    w_curvature[3][3] = REMOTE_SCALE;
    let remote_curvature = four_state_model(&FOUR_STATE_H0_PHYS, &zero, &w_curvature);
    let curvature_result = remote_curvature
        .band_derivatives_projected(at(&gamma.view()), [1.0], &identity)
        .unwrap();
    let remote_curvature_values = f64_values(curvature_result.curvature.iter());
    assert!(
        (remote_curvature_values[0] + TINY_SPLIT).abs() <= 1e-4 * TINY_SPLIT
            && (remote_curvature_values[1] - TINY_SPLIT).abs() <= 1e-4 * TINY_SPLIT,
        "remote block must not erase tiny P curvature splitting, got {remote_curvature_values:?}"
    );

    // Strong P-Q coupling must not inflate the P rounding scale and merge the
    // tiny P-P splitting. With V_PQ = 1e6 and V_PP = 1e-9 σx, PVP has slopes
    // ±1e-9; W_PQ = 1e6 with V = 0 leaves the real P curvature PWP = ±1e-9.
    let mut v_coupled = [[0.0; 4]; 4];
    v_coupled[0][1] = REMOTE_SCALE;
    v_coupled[1][0] = REMOTE_SCALE;
    v_coupled[2][3] = REMOTE_SCALE;
    v_coupled[3][2] = REMOTE_SCALE;
    v_coupled[0][2] = TINY_SPLIT;
    v_coupled[2][0] = TINY_SPLIT;
    let coupled_slope_model = four_state_model(&FOUR_STATE_H0_PHYS, &v_coupled, &zero);
    let coupled_slope = coupled_slope_model
        .band_derivatives_projected(at(&gamma.view()), [1.0], &identity)
        .unwrap();
    let coupled_velocity = f64_values(coupled_slope.velocity.iter());
    assert!(
        (coupled_velocity[0] + TINY_SPLIT).abs() <= 1e-4 * TINY_SPLIT
            && (coupled_velocity[1] - TINY_SPLIT).abs() <= 1e-4 * TINY_SPLIT,
        "strong P-Q coupling must not erase tiny P slope splitting, got {coupled_velocity:?}"
    );

    let mut w_coupled = [[0.0; 4]; 4];
    w_coupled[0][1] = REMOTE_SCALE;
    w_coupled[1][0] = REMOTE_SCALE;
    w_coupled[2][3] = REMOTE_SCALE;
    w_coupled[3][2] = REMOTE_SCALE;
    w_coupled[0][2] = TINY_SPLIT;
    w_coupled[2][0] = TINY_SPLIT;
    let coupled_curvature_model = four_state_model(&FOUR_STATE_H0_PHYS, &zero, &w_coupled);
    let coupled_curvature = coupled_curvature_model
        .band_derivatives_projected(at(&gamma.view()), [1.0], &identity)
        .unwrap();
    let coupled_curvature_values = f64_values(coupled_curvature.curvature.iter());
    assert!(
        (coupled_curvature_values[0] + TINY_SPLIT).abs() <= 1e-4 * TINY_SPLIT
            && (coupled_curvature_values[1] - TINY_SPLIT).abs() <= 1e-4 * TINY_SPLIT,
        "strong P-Q coupling must not erase tiny P curvature splitting, got {coupled_curvature_values:?}"
    );
    assert!(
        coupled_curvature
            .velocity
            .iter()
            .all(|value| value.abs() <= 1e-4 * TINY_SPLIT),
        "V = 0 strong P-Q curvature model velocity should vanish, got {:?}",
        coupled_curvature.velocity
    );
}

#[test]
fn rotated_strong_pq_slope_split_is_not_silently_merged() {
    const TINY_SPLIT: f64 = 1e-9;
    const STRONG: f64 = 1e6;
    let zero = [[0.0_f64; 4]; 4];
    let mut v = zero;
    v[0][1] = STRONG;
    v[1][0] = STRONG;
    v[2][3] = STRONG;
    v[3][2] = STRONG;
    v[0][2] = TINY_SPLIT;
    v[2][0] = TINY_SPLIT;
    let gamma = array![0.0];
    let spin_z = four_state_spin_z_operator();
    let params = gamma_cubic_parameters();
    for theta in [0.01_f64, 0.9272952180016122] {
        let u = four_state_block_rotation(theta);
        let model = four_state_model(
            &four_state_transform(&u, &FOUR_STATE_H0_PHYS),
            &four_state_transform(&u, &v),
            &zero,
        );
        let derivative_error = model
            .band_derivatives_projected(at(&gamma.view()), [1.0], &spin_z)
            .unwrap_err();
        assert!(
            matches!(
                derivative_error,
                TbError::AmbiguousBandBasis {
                    context: "band_derivatives_projected",
                    ..
                }
            ),
            "theta={theta}: rotated strong-PQ slope split must be reported as numerically undecidable, got {derivative_error:?}"
        );
        let cubic_error = model
            .edelstein_cubic(&params, [1.0], SpinDirection::Z, None)
            .unwrap_err();
        assert!(
            matches!(
                cubic_error,
                TbError::AmbiguousBandBasis {
                    context: "cubic_terms_at",
                    ..
                }
            ),
            "theta={theta}: cubic kernel must share the slope-ambiguity error, got {cubic_error:?}"
        );
    }
}

#[test]
fn cancelled_curvature_reports_per_band_ambiguity_and_zero_cubic_gamma() {
    const COUPLING: f64 = 1024.0;
    let squared = COUPLING * COUPLING;
    // V = COUPLING * V_phys and W_PP = -2 P V R V P, so B_PP cancels to
    // zero against a pre-cancellation magnitude of order COUPLING^2.
    let w_phys: FourByFour = [
        [0.5 * squared, 0.0, 0.5 * squared, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.5 * squared, 0.0, 1.5 * squared, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ];
    let w_rot: FourByFour = [
        [
            0.25 * squared,
            0.25 * squared,
            0.25 * squared,
            0.25 * squared,
        ],
        [
            0.25 * squared,
            0.25 * squared,
            0.25 * squared,
            0.25 * squared,
        ],
        [
            0.25 * squared,
            0.25 * squared,
            0.75 * squared,
            0.75 * squared,
        ],
        [
            0.25 * squared,
            0.25 * squared,
            0.75 * squared,
            0.75 * squared,
        ],
    ];
    let models = four_state_models(COUPLING, &w_phys, &w_rot);
    let spin_z = four_state_spin_z_operator();
    let params = gamma_cubic_parameters();
    let gamma = array![0.0];
    for (label, model) in ["physical", "Hadamard-rotated"].into_iter().zip(models) {
        let energies = model.energies(at(&gamma.view())).unwrap();
        assert_close(
            &f64_values(energies.iter()),
            &[0.0, 0.0, 2.0, 4.0],
            ANALYTIC_TOL,
            &format!("{label} cancellation energies"),
        );
        let error = model
            .band_derivatives_projected(at(&gamma.view()), [1.0], &spin_z)
            .unwrap_err();
        assert!(
            matches!(
                error,
                TbError::AmbiguousBandBasis {
                    context: "band_derivatives_projected",
                    ..
                }
            ),
            "{label}: cancelled curvature must leave per-band labels ambiguous, got {error:?}"
        );
        let cubic = model
            .edelstein_cubic(&params, [1.0], SpinDirection::Z, None)
            .unwrap();
        assert_close(
            &f64_values(cubic.response.iter()),
            &[0.0],
            ANALYTIC_TOL,
            &format!("{label} cancelled-curvature cubic response"),
        );
    }
}

/// `H(q) = diag(0, delta, F, 2F) + sin(q) sigma_x` on states 0 and 1: a tiny
/// resolved gap between bands 0 and 1 with a decoupled far block of scale `F`.
fn four_state_small_gap_model(delta: f64, far_scale: f64) -> Model<false, 2> {
    let mut model = Model::<false, 2>::new(oblique_lattice(), Array2::zeros((4, 2)), None).unwrap();
    model
        .set_onsite(&array![0.0, delta, far_scale, 2.0 * far_scale], None)
        .unwrap();
    model
        .add_hop(Complex64::new(0.0, -0.5), 0, 1, &array![1, 0], None)
        .unwrap();
    model
        .add_hop(Complex64::new(0.0, 0.5), 0, 1, &array![-1, 0], None)
        .unwrap();
    model.validate().unwrap();
    model
}

fn four_state_hadamard() -> FourByFour {
    let h = 0.5;
    [[h, h, h, h], [h, -h, h, -h], [h, h, -h, -h], [h, -h, -h, h]]
}

#[test]
fn fourier_cancellation_preserves_crossings_away_from_gamma() {
    for (kx, rx, hopping) in [
        (0.5, 1, Complex64::new(0.0, -0.5)),
        (0.5, 11, Complex64::new(0.0, -0.5)),
        (2.0 / 3.0, 6, Complex64::new(0.0, -0.5)),
        (-1.0 / 3.0, 6, Complex64::new(0.0, -0.5)),
        (1.0 + 2.0 / 3.0, 6, Complex64::new(0.0, -0.5)),
        (1.0 - 1.0 / 3.0, 12, Complex64::new(0.0, -0.5)),
        (0.8, 5, Complex64::new(0.0, -0.5)),
        (-0.2, 5, Complex64::new(0.0, -0.5)),
        (0.125, 1, Complex64::new(0.5, 0.5)),
    ] {
        for n in [2, 3] {
            let mut model =
                Model::<false, 2>::new(Array2::eye(2), Array2::zeros((n, 2)), None).unwrap();
            if n == 3 {
                model.set_onsite(&array![0.0, 0.0, 1.0], None).unwrap();
            }
            model.add_hop(hopping, 0, 0, &array![rx, 0], None).unwrap();
            model.add_hop(-hopping, 1, 1, &array![rx, 0], None).unwrap();
            for sign in [-1, 1] {
                model
                    .add_hop(
                        Complex64::new(0.0, -0.5 * sign as f64),
                        0,
                        1,
                        &array![0, sign],
                        None,
                    )
                    .unwrap();
            }
            let k = array![kx, 0.0];
            let op = Array2::eye(n);
            let result = model
                .band_derivatives_projected(at(&k.view()), [0.0, 1.0], &op)
                .unwrap();
            assert_close(
                &f64_values(result.velocity.iter()),
                &[-1.0, 1.0, 0.0][..n],
                1e-12,
                "crossing slopes",
            );
            assert!(result.curvature.iter().all(|c| c.abs() < 1e-12));
            assert!(matches!(
                model.band_hessian(at(&k.view())),
                Err(TbError::AmbiguousBandBasis { .. })
            ));
            assert!(matches!(
                model.expectation_gradient(at(&k.view()), &op),
                Err(TbError::AmbiguousBandBasis { .. })
            ));

            let nearby = array![kx + 1e-12, 0.0];
            let isolated = model.band_hessian(at(&nearby.view())).unwrap();
            assert!(isolated[[1, 1, 0]] < -1e10 && isolated[[1, 1, 1]] > 1e10);
            if kx == 0.125 {
                let k = array![0.125000063, 0.0];
                let hessian = model.band_hessian(at(&k.view())).unwrap();
                let q = std::f64::consts::TAU * k[0];
                assert!((hessian[[0, 0, 0]] - (q.sin() - q.cos())).abs() < 1e-12);
                let mut split = model.clone();
                split.ham[[0, 0, 0]].re = 1e-13;
                for x in [kx, kx + 1024.0] {
                    let point = array![x, 0.0];
                    let hessian = split.band_hessian(at(&point.view())).unwrap();
                    assert!(hessian[[1, 1, 0]] < -1e13 && hessian[[1, 1, 1]] > 1e13);
                }
            }

            model.ham[[0, 0, 0]].im += 1e-5;
            assert!(matches!(
                model.band_hessian(at(&k.view())),
                Err(TbError::InvalidBandDerivativeParameter {
                    parameter: "hamiltonian",
                    ..
                })
            ));
        }
    }
}

#[test]
fn cosine_crossing_at_one_third_has_equivalent_slopes() {
    let mut model = Model::<false, 2>::new(Array2::eye(2), Array2::zeros((3, 2)), None).unwrap();
    model.set_onsite(&array![1.0, -1.0, 1.0], None).unwrap();
    model.add_hop(1.0, 0, 0, &array![11, 0], None).unwrap();
    model.add_hop(-1.0, 1, 1, &array![11, 0], None).unwrap();
    for r in [-1, 1] {
        model
            .add_hop(
                Complex64::new(0.0, -0.5 * r as f64),
                0,
                1,
                &array![0, r],
                None,
            )
            .unwrap();
    }
    for x in [2.0 / 3.0, -1.0 / 3.0] {
        let k = array![x, 0.0];
        let result = model
            .band_derivatives_projected(at(&k.view()), [0.0, 1.0], &Array2::eye(3))
            .unwrap();
        assert_close(
            &f64_values(result.velocity.iter()),
            &[-1.0, 1.0, 0.0],
            1e-12,
            "cosine crossing",
        );
        assert!(matches!(
            model.band_hessian(at(&k.view())),
            Err(TbError::AmbiguousBandBasis { .. })
        ));
    }
}

#[test]
fn long_harmonic_retains_resolved_minimum_gap() {
    let delta = 2.0_f64.powi(-44);
    let mut model = Model::<false, 2>::new(Array2::eye(2), Array2::zeros((3, 2)), None).unwrap();
    model
        .set_onsite(&array![1.0 + delta, -1.0 - delta, 1.0], None)
        .unwrap();
    for (i, t) in [(0, -0.5), (1, 0.5)] {
        model.add_hop(t, i, i, &array![64, 0], None).unwrap();
    }
    for r in [-1, 1] {
        model
            .add_hop(
                Complex64::new(0.0, -0.5 * r as f64),
                0,
                1,
                &array![0, r],
                None,
            )
            .unwrap();
    }
    for x in [0.0, 0.125, 0.25, 0.5] {
        let k = array![x, 0.0];
        let result = model
            .band_derivatives_projected(at(&k.view()), [0.0, 1.0], &Array2::eye(3))
            .unwrap();
        assert_close(
            &f64_values(result.curvature.iter()),
            &[-1.0 / delta, 1.0 / delta, 0.0],
            1e-12,
            "long harmonic gap",
        );
        assert_eq!(
            model.band_hessian(at(&k.view())).unwrap()[[1, 1, 0]],
            -1.0 / delta
        );
    }
}

#[test]
fn zone_boundary_quadratic_contact_resolves_curvature_not_spurious_slopes() {
    let mut model = Model::<false, 1>::new(Array2::eye(1), Array2::zeros((2, 1)), None).unwrap();
    model.set_onsite(&array![1.0, -1.0], None).unwrap();
    model.add_hop(1.0, 0, 1, &array![0], None).unwrap();
    model.add_hop(0.5, 0, 0, &array![1], None).unwrap();
    model.add_hop(-0.5, 1, 1, &array![1], None).unwrap();
    for r in [-2, 2] {
        model.add_hop(-0.5, 0, 1, &array![r], None).unwrap();
    }
    let k = array![0.5];
    let result = model
        .band_derivatives_projected(at(&k.view()), [1.0], &Array2::eye(2))
        .unwrap();
    let curvature = 17.0_f64.sqrt();
    assert_close(
        &f64_values(result.curvature.iter()),
        &[-curvature, curvature],
        1e-12,
        "quadratic contact",
    );
    let sigma_x = array![[0.0, 1.0], [1.0, 0.0]].mapv(Complex64::from);
    assert!(matches!(
        model.band_derivatives_projected(at(&k.view()), [1.0], &sigma_x),
        Err(TbError::ThirdOrderEffectiveTermRequired { .. })
    ));
}

#[test]
fn long_bond_phase_preserves_equivalent_crossings() {
    for (r, x, y) in [
        (10, 0.44, 0.19),
        (11, 0.74, 0.24),
        (11, -0.26, 0.24),
        (4, 1.0 / 3.0, -2.0 / 3.0),
        (4, 1.0 / 3.0, 1.0 / 3.0),
    ] {
        let mut model =
            Model::<false, 3>::new(Array2::eye(3), Array2::zeros((3, 3)), None).unwrap();
        model.set_onsite(&array![0.0, 0.0, 1.0], None).unwrap();
        for (i, sign) in [(0, -0.5), (1, 0.5)] {
            model
                .add_hop(Complex64::new(0.0, sign), i, i, &array![r, -r, 0], None)
                .unwrap();
        }
        for z in [-1, 1] {
            model
                .add_hop(
                    Complex64::new(0.0, -0.5 * z as f64),
                    0,
                    1,
                    &array![0, 0, z],
                    None,
                )
                .unwrap();
        }
        let k = array![x, y, 0.0];
        let result = model
            .band_derivatives_projected(at(&k.view()), [0.0, 0.0, 1.0], &Array2::eye(3))
            .unwrap();
        assert_close(
            &f64_values(result.velocity.iter()),
            &[-1.0, 1.0, 0.0],
            1e-12,
            "long bond slopes",
        );
        assert!(result.curvature.iter().all(|c| c.abs() < 1e-12));
        assert!(matches!(
            model.band_hessian(at(&k.view())),
            Err(TbError::AmbiguousBandBasis { .. })
        ));
    }
}

#[test]
fn off_diagonal_cancellation_keeps_hermitian_derivatives() {
    let mut model = Model::<false, 2>::new(Array2::eye(2), Array2::zeros((3, 2)), None).unwrap();
    model.set_onsite(&array![0.0, 0.0, 1.0], None).unwrap();
    for (i, j) in [(0, 1), (1, 0)] {
        model
            .add_hop(Complex64::new(0.5, 0.5), i, j, &array![1, 0], None)
            .unwrap();
    }
    for (i, sign) in [(0, -0.5), (1, 0.5)] {
        model
            .add_hop(Complex64::new(0.0, sign), i, i, &array![0, 1], None)
            .unwrap();
    }
    let k = array![0.125, 0.0];
    let result = model
        .band_derivatives_projected(at(&k.view()), [1.0, 0.0], &Array2::eye(3))
        .unwrap();
    let slope = std::f64::consts::SQRT_2;
    assert_close(
        &f64_values(result.velocity.iter()),
        &[-slope, slope, 0.0],
        1e-12,
        "rotated crossing slopes",
    );
    assert!(result.curvature.iter().all(|c| c.abs() < 1e-12));
    model.set_onsite(&array![0.0, 0.0, 0.0], None).unwrap();
    let result = model
        .band_derivatives_projected(at(&k.view()), [0.0, 1.0], &Array2::eye(3))
        .unwrap();
    assert_close(
        &f64_values(result.velocity.iter()),
        &[-1.0, 0.0, 1.0],
        1e-12,
        "threefold crossing slopes",
    );
    model.ham[[0, 0, 1]].re += 1e-5;
    assert!(matches!(
        model.band_hessian(at(&k.view())),
        Err(TbError::InvalidBandDerivativeParameter {
            parameter: "hamiltonian",
            ..
        })
    ));
}

#[test]
fn small_resolvable_gap_is_not_merged_by_far_bands() {
    const DELTA: f64 = 1.0e-13;
    let k = array![0.0, 0.0];
    let operator = Array2::<Complex64>::eye(4);
    let expected_curvature = [-2.0 / DELTA, 2.0 / DELTA, 0.0, 0.0];
    for far_scale in [1.0_f64, 1.0e6, 67_108_864.0] {
        let model = four_state_small_gap_model(DELTA, far_scale);
        let result = model
            .band_derivatives_projected(at(&k.view()), [1.0, 0.0], &operator)
            .unwrap();
        let energies = f64_values(result.energies.iter());
        let gap = energies[1] - energies[0];
        assert!(
            (gap - DELTA).abs() <= 1e-8 * DELTA,
            "far_scale={far_scale:e}: resolved gap {gap:e} must match analytic {DELTA:e}, energies {energies:?}"
        );
        assert_close(
            &energies,
            &[0.0, DELTA, far_scale, 2.0 * far_scale],
            1e-12,
            &format!("far_scale={far_scale:e} energies"),
        );
        assert_close(
            &f64_values(result.velocity.iter()),
            &[0.0; 4],
            1e-12,
            &format!("far_scale={far_scale:e} velocity"),
        );
        assert_close(
            &f64_values(result.curvature.iter()),
            &expected_curvature,
            1e-10,
            &format!("far_scale={far_scale:e} curvature"),
        );
        // The isolated-band tensors share the local energy grouping and must
        // accept the same resolved gap.
        let hessian = model.band_hessian(at(&k.view())).unwrap();
        for band in 0..4 {
            let bound = 1e-10 * (1.0 + expected_curvature[band].abs());
            assert!(
                (hessian[[0, 0, band]] - expected_curvature[band]).abs() <= bound,
                "far_scale={far_scale:e}: hessian[{band}]={} expected {}",
                hessian[[0, 0, band]],
                expected_curvature[band]
            );
        }
        let gradient = model
            .expectation_gradient(at(&k.view()), &operator)
            .unwrap();
        assert_close(
            &f64_values(gradient.iter()),
            &[0.0; 8],
            1e-12,
            &format!("far_scale={far_scale:e} expectation gradient"),
        );
    }
}

#[test]
fn true_degeneracy_with_far_bands_survives_basis_rotation() {
    let gamma = array![0.0];
    let identity = Array2::<Complex64>::eye(4);
    let zero = [[0.0_f64; 4]; 4];
    let hadamard = four_state_hadamard();
    for far_scale in [1.0_f64, 1.0e6, 67_108_864.0] {
        let h0 = [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, far_scale, 0.0],
            [0.0, 0.0, 0.0, 2.0 * far_scale],
        ];
        let v = [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ];
        let rotated_h0 = four_state_transform(&hadamard, &h0);
        let rotated_v = four_state_transform(&hadamard, &v);
        for (label, (model_h0, model_v)) in [
            ("physical", (&h0, &v)),
            ("hadamard", (&rotated_h0, &rotated_v)),
        ] {
            let model = four_state_model(model_h0, model_v, &zero);
            let result = model
                .band_derivatives_projected(at(&gamma.view()), [1.0], &identity)
                .unwrap();
            let energies = f64_values(result.energies.iter());
            let spectral_scale = 2.0 * far_scale;
            let energy_bound = 64.0 * f64::EPSILON * spectral_scale;
            let low_gap = (energies[1] - energies[0]).abs();
            assert!(
                low_gap <= energy_bound,
                "{label} far_scale={far_scale:e}: two low bands must share energy, gap {low_gap:e} > bound {energy_bound:e}, energies {energies:?}"
            );
            for (band, &energy) in energies[..2].iter().enumerate() {
                assert!(
                    energy.abs() <= energy_bound,
                    "{label} far_scale={far_scale:e}: degenerate band {band} energy {energy:e} exceeds bound {energy_bound:e}"
                );
            }
            for (offset, (&actual, expected)) in energies[2..]
                .iter()
                .zip([far_scale, 2.0 * far_scale])
                .enumerate()
            {
                let bound = 64.0 * f64::EPSILON * spectral_scale.max(expected.abs());
                assert!(
                    (actual - expected).abs() <= bound,
                    "{label} far_scale={far_scale:e}: far band {offset} energy {actual:e} does not match {expected:e} within {bound:e}"
                );
            }
            assert_close(
                &f64_values(result.velocity.iter()),
                &[-1.0, 1.0, 0.0, 0.0],
                1e-12,
                &format!("{label} far_scale={far_scale:e} velocity"),
            );
            assert_close(
                &f64_values(result.curvature.iter()),
                &[0.0; 4],
                1e-12,
                &format!("{label} far_scale={far_scale:e} curvature"),
            );
            assert!(matches!(
                model.band_hessian(at(&gamma.view())),
                Err(TbError::AmbiguousBandBasis { .. })
            ));
            assert!(matches!(
                model.expectation_gradient(at(&gamma.view()), &identity),
                Err(TbError::AmbiguousBandBasis { .. })
            ));
        }
    }
}

#[test]
fn nonzero_energy_offset_keeps_resolvable_small_diagonal_split() {
    let lower = 1.0_f64;
    let upper = lower + 8.0e-14_f64;
    let split = upper - lower;
    assert!(
        split > 64.0 * f64::EPSILON * 4.0 * 1.2,
        "test split {split:e} must stay above the old global tolerance"
    );
    let mut model = Model::<false, 2>::new(oblique_lattice(), Array2::zeros((4, 2)), None).unwrap();
    model
        .set_onsite(&array![lower, upper, 1.1, 1.2], None)
        .unwrap();
    model.validate().unwrap();
    let k = array![0.0, 0.0];
    let operator = Array2::<Complex64>::eye(4);
    let result = model
        .band_derivatives_projected(at(&k.view()), [1.0, 0.0], &operator)
        .unwrap();
    let energies = f64_values(result.energies.iter());
    let offset_tolerance = 16.0 * f64::EPSILON * 4.0 * 1.2;
    for (band, (&actual, expected)) in energies.iter().zip([lower, upper, 1.1, 1.2]).enumerate() {
        assert!(
            (actual - expected).abs() <= offset_tolerance,
            "nonzero-offset diagonal energies[{band}] = {actual}, expected {expected}, tolerance {offset_tolerance:e}"
        );
    }
    assert!(
        (energies[1] - energies[0] - split).abs() <= offset_tolerance,
        "diagonal split {split:e} must stay resolved, got energies {energies:?}"
    );
    assert_close(
        &f64_values(result.velocity.iter()),
        &[0.0; 4],
        1e-12,
        "nonzero-offset velocity",
    );
    assert_close(
        &f64_values(result.curvature.iter()),
        &[0.0; 4],
        1e-12,
        "nonzero-offset curvature",
    );
    let hessian = model.band_hessian(at(&k.view())).unwrap();
    for band in 0..4 {
        assert!(
            hessian[[0, 0, band]].abs() <= 1e-12,
            "nonzero-offset hessian[{band}]={}",
            hessian[[0, 0, band]]
        );
    }
    let gradient = model
        .expectation_gradient(at(&k.view()), &operator)
        .unwrap();
    assert_close(
        &f64_values(gradient.iter()),
        &[0.0; 8],
        1e-12,
        "nonzero-offset expectation gradient",
    );
}

/// `H(q) = (F * ones(2,2)) ⊕ diag(1e-8, 2e-8) + sin(q) sigma_x` on the last
/// two states, on a unit Cartesian lattice. The rank-one far block has a zero
/// eigenvalue whose eigenvector has support only on the far-scale entries,
/// while the last two states carry a resolved 1e-8 gap with analytic
/// curvatures ±2e8.
fn four_state_rank_one_far_block_model(far_scale: f64) -> Model<false, 2> {
    let mut model =
        Model::<false, 2>::new(array![[1.0, 0.0], [0.0, 1.0]], Array2::zeros((4, 2)), None)
            .unwrap();
    model
        .set_onsite(&array![far_scale, far_scale, 1.0e-8, 2.0e-8], None)
        .unwrap();
    model
        .add_hop(Complex64::new(far_scale, 0.0), 0, 1, &array![0, 0], None)
        .unwrap();
    model
        .add_hop(Complex64::new(0.0, -0.5), 2, 3, &array![1, 0], None)
        .unwrap();
    model
        .add_hop(Complex64::new(0.0, 0.5), 2, 3, &array![-1, 0], None)
        .unwrap();
    model.validate().unwrap();
    model
}

#[test]
fn four_state_rank_one_far_block_keeps_analytical_low_pair_curvature() {
    const DELTA: f64 = 1.0e-8;
    let k = array![0.0, 0.0];
    let operator = Array2::<Complex64>::eye(4);
    let expected_curvatures = [0.0, -2.0 / DELTA, 2.0 / DELTA, 0.0];
    for far_scale in [1.0e6, 67_108_864.0] {
        let model = four_state_rank_one_far_block_model(far_scale);
        let expected_energies = [0.0, DELTA, 2.0 * DELTA, 2.0 * far_scale];
        let result = model
            .band_derivatives_projected(at(&k.view()), [1.0, 0.0], &operator)
            .unwrap();
        let energies = f64_values(result.energies.iter());
        let velocities = f64_values(result.velocity.iter());
        let curvatures = f64_values(result.curvature.iter());
        assert_eq!(energies.len(), 4, "far_scale={far_scale:e} energies");
        assert_eq!(velocities.len(), 4, "far_scale={far_scale:e} velocities");
        assert_eq!(curvatures.len(), 4, "far_scale={far_scale:e} curvatures");
        for (band, (&actual, expected)) in energies.iter().zip(expected_energies).enumerate() {
            let tol = 1.0e-10 * (1.0 + expected.abs());
            assert!(
                (actual - expected).abs() <= tol,
                "far_scale={far_scale:e} projected energies[{band}] = {actual:e}, expected {expected:e}, tolerance {tol:e}, all {energies:?}"
            );
        }
        assert_close(
            &velocities,
            &[0.0; 4],
            1e-10,
            &format!(
                "far_scale={far_scale:e} rank-one far block projected velocity {velocities:?}"
            ),
        );
        for (band, (&actual, expected)) in curvatures.iter().zip(expected_curvatures).enumerate() {
            let tol = if expected == 0.0 {
                1.0e-2
            } else {
                1.0e-6 * expected.abs()
            };
            assert!(
                (actual - expected).abs() <= tol,
                "far_scale={far_scale:e} projected curvatures[{band}] = {actual:e}, expected {expected:e}, tolerance {tol:e}, all {curvatures:?}"
            );
        }

        let hessian = model.band_hessian(at(&k.view())).unwrap();
        let hessian_values = (0..4).map(|band| hessian[[0, 0, band]]).collect::<Vec<_>>();
        assert_eq!(hessian_values.len(), 4, "far_scale={far_scale:e} hessian");
        for (band, (&actual, expected)) in
            hessian_values.iter().zip(expected_curvatures).enumerate()
        {
            let tol = if expected == 0.0 {
                1.0e-2
            } else {
                1.0e-6 * expected.abs()
            };
            assert!(
                (actual - expected).abs() <= tol,
                "far_scale={far_scale:e} hessian[{band}] = {actual:e}, expected {expected:e}, tolerance {tol:e}, all {hessian_values:?}"
            );
        }
    }
}
