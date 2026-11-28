//! Independent finite-input checks; no Bernoulli recurrence in the oracle.

use super::*;
use crate::ndarray_lapack::eigvalsh_v;
use ndarray::{Array4, ArrayView2, array};
use ndarray_linalg::UPLO;

/// Dense noncommuting blocks for one input cutoff: `H_0` is Hermitian and
/// `H_-m = H_m^dagger`, so the parity gate and the adjoint reuse are exercised.
fn fixture_at(h: usize) -> Array3<C> {
    let c = C::new;
    // Three noncommuting complex matrices, with both positive harmonics dense.
    // Negative harmonics are adjoints, not complex conjugates alone.
    let positive = [
        array![
            [c(0.40, 0.0), c(0.17, 0.09), c(-0.11, 0.03)],
            [c(0.17, -0.09), c(-0.20, 0.0), c(0.13, -0.08)],
            [c(-0.11, -0.03), c(0.13, 0.08), c(0.07, 0.0)]
        ],
        array![
            [c(0.06, 0.03), c(0.34, -0.12), c(-0.16, 0.09)],
            [c(0.08, 0.20), c(-0.04, 0.06), c(0.19, 0.11)],
            [c(0.14, -0.07), c(-0.12, 0.18), c(0.02, -0.09)]
        ],
        array![
            [c(-0.03, 0.05), c(0.12, 0.14), c(0.09, -0.08)],
            [c(-0.17, 0.06), c(0.07, -0.02), c(0.11, 0.04)],
            [c(0.05, 0.13), c(-0.09, -0.10), c(-0.02, 0.03)]
        ],
    ];
    let mut harmonics = Array3::zeros((2 * h + 1, 3, 3));
    harmonics.index_axis_mut(Axis(0), h).assign(&positive[0]);
    for m in 1..=h {
        let block = &positive[m % positive.len()];
        harmonics.index_axis_mut(Axis(0), h + m).assign(block);
        harmonics
            .index_axis_mut(Axis(0), h - m)
            .assign(&block.t().mapv(|z| z.conj()));
    }
    harmonics
}

fn fixture() -> Array3<C> {
    fixture_at(2)
}

fn matrix_error(actual: ArrayView2<'_, C>, expected: ArrayView2<'_, C>) -> f64 {
    assert_eq!(actual.dim(), expected.dim());
    actual
        .iter()
        .zip(expected)
        .map(|(a, b)| {
            let error = (*a - *b).norm();
            assert!(error.is_finite(), "nonfinite matrix comparison: {a} vs {b}");
            error
        })
        .fold(0.0, f64::max)
}

fn correction(harmonics: &Array3<C>, order: usize, omega: f64) -> Array2<C> {
    let (slots, d, _) = harmonics.dim();
    let mut out = Array3::zeros((1, d, d));
    Plan::new(order, (slots / 2) as isize, d)
        .unwrap()
        .assemble(harmonics.view().insert_axis(Axis(1)), omega, out.view_mut())
        .unwrap();
    out.index_axis_move(Axis(0), 0)
}

// A formal polynomial in lambda, whose degree-k coefficient has the entire
// Fourier window [-kh, kh]. Only lambda degree is truncated, never harmonics.
fn zero_polynomial(degree: usize, h: usize, d: usize) -> Vec<Array3<C>> {
    (0..=degree)
        .map(|k| Array3::zeros((2 * k * h + 1, d, d)))
        .collect()
}

fn polynomial_product(
    left: &[Array3<C>],
    right: &[Array3<C>],
    degree: usize,
    h: usize,
) -> Vec<Array3<C>> {
    let mut out = zero_polynomial(degree, h, left[0].shape()[1]);
    let zero = C::new(0.0, 0.0);
    let one = C::new(1.0, 0.0);
    for p in 0..=degree.min(left.len() - 1) {
        for q in 0..=(degree - p).min(right.len() - 1) {
            for (m, a) in left[p].outer_iter().enumerate() {
                if a.iter().all(|&z| z == zero) {
                    continue;
                }
                for (n, b) in right[q].outer_iter().enumerate() {
                    if b.iter().all(|&z| z == zero) {
                        continue;
                    }
                    // Centered indices add because radii are ph, qh, (p+q)h.
                    let mut target = out[p + q].index_axis_mut(Axis(0), m + n);
                    general_mat_mul(one, &a, &b, one, &mut target);
                }
            }
        }
    }
    out
}

/// Coefficient of lambda^degree in
/// exp(S) (lambda H) exp(-S) + i (d_theta exp(S)) exp(-S).
///
/// Expand both exponentials as ordinary powers S^r/r!, using only matrix
/// products. In particular, neither Bernoulli numbers nor the production
/// nested-commutator/inverse-derivative routines participate in this oracle.
fn transformed_coefficient(
    generators: &[Array3<C>],
    harmonics: &Array3<C>,
    degree: usize,
) -> Array3<C> {
    let (slots, d, _) = harmonics.dim();
    let h = slots / 2;
    let mut positive = zero_polynomial(degree, h, d);
    let mut negative = zero_polynomial(degree, h, d);
    let mut power = zero_polynomial(degree, h, d);
    for i in 0..d {
        power[0][[0, i, i]] = C::new(1.0, 0.0);
    }
    let mut inverse_factorial = 1.0;
    for r in 0..=degree {
        let coefficient = C::new(inverse_factorial, 0.0);
        for k in 0..=degree {
            positive[k].scaled_add(coefficient, &power[k]);
            negative[k].scaled_add(
                if r % 2 == 0 {
                    coefficient
                } else {
                    -coefficient
                },
                &power[k],
            );
        }
        if r < degree {
            power = polynomial_product(&power, generators, degree, h);
            inverse_factorial /= (r + 1) as f64;
        }
    }
    let mut input = zero_polynomial(degree, h, d);
    input[1].assign(harmonics);
    let left = polynomial_product(&positive, &input, degree, h);
    let mut transformed = polynomial_product(&left, &negative, degree, h);
    // i*d_theta exp(-im theta) = m*exp(-im theta), with a positive sign.
    let mut derivative = positive;
    for (k, coefficient) in derivative.iter_mut().enumerate() {
        for (slot, mut block) in coefficient.outer_iter_mut().enumerate() {
            let m = slot as isize - (k * h) as isize;
            block.mapv_inplace(|z| z * m as f64);
        }
    }
    let derivative_term = polynomial_product(&derivative, &negative, degree, h);
    transformed[degree] += &derivative_term[degree];
    transformed.pop().unwrap()
}

fn formal_effective(harmonics: &Array3<C>, order: usize) -> Vec<Array2<C>> {
    let (slots, d, _) = harmonics.dim();
    let h = slots / 2;
    let mut generators = zero_polynomial(order + 1, h, d);
    let mut effective = Vec::with_capacity(order + 1);
    for degree in 1..=order + 1 {
        // S_degree is still zero. Its only contribution at this degree is
        // i*d_theta S_degree: choose it to cancel every nonconstant harmonic.
        let residual = transformed_coefficient(&generators, harmonics, degree);
        effective.push(residual.index_axis(Axis(0), degree * h).to_owned());
        if degree <= order {
            for (slot, mut block) in generators[degree].outer_iter_mut().enumerate() {
                let m = slot as isize - (degree * h) as isize;
                if m != 0 {
                    block.assign(&residual.index_axis(Axis(0), slot));
                    block.mapv_inplace(|z| -z / m as f64);
                }
            }
        }
    }
    effective
}

fn check_coefficients_through_six(harmonics: &Array3<C>) -> Vec<Array2<C>> {
    let expected = formal_effective(harmonics, 6);
    let plan = Plan::new(6, (harmonics.dim().0 / 2) as isize, 3).unwrap();
    let mut scratch = Scratch::new(&plan, 3);
    let mut out = Array2::zeros((3, 3));
    let omega: f64 = 3.25;
    scratch
        .solve(&plan, harmonics.view(), omega, &mut out.view_mut())
        .unwrap();
    for (n, reference) in expected.iter().enumerate() {
        // Scratch E_n is homogeneous of degree n+1 in H/W. Compare the
        // entire unscaled coefficient, not a tiny cumulative remainder.
        let coefficient = if n < scratch.effective.len() {
            scratch.effective[n].data.index_axis(Axis(0), 0)
        } else {
            scratch.mean.index_axis(Axis(0), 0)
        };
        let actual = coefficient.mapv(|z| z * omega.powi(n as i32 + 1));
        let error = matrix_error(actual.view(), reference.view());
        assert!(
            reference.iter().map(|z| z.norm()).fold(0.0, f64::max) > 1e-3,
            "fixture lost its nonzero order-{n} coefficient"
        );
        assert!(error < 2e-12, "order {n}: full coefficient error {error:e}");
    }
    for order in 1..=6 {
        let terminal_plan = Plan::new(order, (harmonics.dim().0 / 2) as isize, 3).unwrap();
        let mut terminal = Scratch::new(&terminal_plan, 3);
        terminal
            .solve(&terminal_plan, harmonics.view(), omega, &mut out.view_mut())
            .unwrap();
        // Each requested N takes the mean-only terminal path, unlike E_n<N
        // cached above. Check its full coefficient before any W^-N suppression.
        let coefficient = terminal
            .mean
            .index_axis(Axis(0), 0)
            .mapv(|z| z * omega.powi(order as i32 + 1));
        let error = matrix_error(coefficient.view(), expected[order].view());
        assert!(
            error < 2e-12,
            "order {order}: terminal coefficient error {error:e}"
        );
        let mut sum = Array2::zeros((3, 3));
        for (n, coefficient) in expected.iter().enumerate().take(order + 1).skip(1) {
            sum.scaled_add(C::new(omega.powi(-(n as i32)), 0.0), coefficient);
        }
        let actual = correction(harmonics, order, omega);
        let error = matrix_error(actual.view(), sum.view());
        assert!(
            error < 2e-13,
            "order {order}: assembled correction error {error:e}"
        );
    }

    expected
}

#[test]
fn hermitian_coefficients_through_six_match_formal_exponentials() {
    let harmonics = fixture();
    assert!(exact_hermitian_series(harmonics.view()));
    let expected = check_coefficients_through_six(&harmonics);
    // Guard the fixture itself: order six must genuinely require B_6/6!,
    // rather than accidentally passing a recurrence truncated after B_4.
    let mut out = Array2::zeros((3, 3));
    let mut without_b6 = Plan::new(6, 2, 3).unwrap();
    without_b6.coefficients[6] = 0.0;
    let mut perturbed = Scratch::new(&without_b6, 3);
    perturbed
        .solve(&without_b6, harmonics.view(), 1.0, &mut out.view_mut())
        .unwrap();
    let omission = matrix_error(perturbed.mean.index_axis(Axis(0), 0), expected[6].view());
    assert!(
        omission > 1e-6,
        "fixture is insensitive to B_6: {omission:e}"
    );
}

#[test]
fn coefficients_through_six_match_formal_exponentials_at_several_cutoffs() {
    // The terminal mean-only window is exactly tight, so the pruned tables must
    // also reproduce the formal series at cutoffs other than the 5-slot fixture.
    for h in [1_usize, 2, 3] {
        let harmonics = fixture_at(h);
        assert!(exact_hermitian_series(harmonics.view()), "h = {h}");
        check_coefficients_through_six(&harmonics);
    }
}

#[test]
fn nonhermitian_coefficients_through_six_match_formal_exponentials() {
    // Break the negative-harmonic adjoint relation and the static block
    // separately, then together. All must use the unprojected generic path.
    for (negative, static_block) in [(true, false), (false, true), (true, true)] {
        let mut harmonics = fixture();
        if negative {
            harmonics[[0, 0, 1]] += C::new(0.041, -0.027);
        }
        if static_block {
            harmonics[[2, 1, 2]] += C::new(-0.033, 0.052);
            harmonics[[2, 0, 0]] += C::new(0.0, 0.019);
        }
        assert!(!exact_hermitian_series(harmonics.view()));
        check_coefficients_through_six(&harmonics);
    }
}

#[test]
fn finite_input_orders_one_to_three_match_specialized_kernel() {
    let harmonics = fixture();
    let h = 2;
    for order in 1..=3 {
        // The optimized assembly needs exactly the +-h input slice, which is
        // what the recurrence reads as well.
        for omega in [3.25, -5.0] {
            let actual = correction(&harmonics, order, omega);
            for reuse_adjoint in [false, true] {
                let mut expected = Array3::zeros((1, 3, 3));
                super::super::vanvleck::assemble_pointwise(
                    harmonics.view().insert_axis(Axis(1)),
                    h as isize,
                    order,
                    true,
                    reuse_adjoint,
                    omega,
                    expected.view_mut(),
                )
                .unwrap();
                let error = matrix_error(actual.view(), expected.index_axis(Axis(0), 0));
                assert!(
                    error < 2e-13,
                    "order {order}, W={omega}, adjoint={reuse_adjoint}: {error:e}"
                );
            }
        }
    }
}

fn central_sambe_spectrum(harmonics: &Array3<C>, omega: f64, cutoff: usize) -> Vec<f64> {
    let (slots, d, _) = harmonics.dim();
    let h = (slots / 2) as isize;
    let sectors = 2 * cutoff + 1;
    let mut sambe = Array2::zeros((sectors * d, sectors * d));
    for n in 0..sectors {
        for m in 0..sectors {
            // Basis exp(+in theta): H_(m-n) + n W, not H_(n-m).
            let q = m as isize - n as isize;
            if q.abs() <= h {
                for i in 0..d {
                    for j in 0..d {
                        sambe[[n * d + i, m * d + j]] = harmonics[[(q + h) as usize, i, j]];
                    }
                }
            }
        }
        for i in 0..d {
            sambe[[n * d + i, n * d + i]] +=
                C::new((n as isize - cutoff as isize) as f64 * omega, 0.0);
        }
    }
    let spectrum = eigvalsh_v(&sambe, UPLO::Lower).unwrap();
    let central: Vec<_> = spectrum
        .iter()
        .copied()
        .filter(|energy| energy.abs() < omega / 2.0)
        .collect();
    assert_eq!(central.len(), d, "central Sambe branches at W={omega}");
    central
}

#[test]
fn fourth_and_fifth_orders_have_independent_sambe_error_scaling() {
    let harmonics = fixture();
    let mut errors = [Vec::new(), Vec::new()];
    // Fixed H_m: these are literal inverse-frequency errors. The largest W
    // still leaves the fifth-order residual around 1.8e-9, above eigensolver
    // roundoff; both sector cutoffs give already-converged Sambe branches.
    for omega in [4.0, 8.0, 16.0] {
        let exact = central_sambe_spectrum(&harmonics, omega, 10);
        let smaller = central_sambe_spectrum(&harmonics, omega, 8);
        let cutoff_error = exact
            .iter()
            .zip(&smaller)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            cutoff_error < 5e-12,
            "Sambe cutoff did not converge: {cutoff_error:e}"
        );
        for (index, order) in [4, 5].into_iter().enumerate() {
            let effective = correction(&harmonics, order, omega) + harmonics.index_axis(Axis(0), 2);
            let approximate = eigvalsh_v(&effective, UPLO::Lower).unwrap();
            let error = approximate
                .iter()
                .zip(&exact)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(
                error > 1e-10 && error > 1000.0 * cutoff_error,
                "order {order}, W={omega}: error {error:e} is at the Sambe noise floor"
            );
            errors[index].push(error);
        }
        let fourth = *errors[0].last().unwrap();
        let fifth = *errors[1].last().unwrap();
        assert!(
            fifth < 0.3 * fourth,
            "W={omega}: fifth-order error {fifth:e} did not improve on {fourth:e}"
        );
    }
    for (index, order) in [4, 5].into_iter().enumerate() {
        let expected_ratio = 2.0_f64.powi(order + 1);
        for pair in errors[index].windows(2) {
            let ratio = pair[0] / pair[1];
            assert!(
                (0.85..1.2).contains(&(ratio / expected_ratio)),
                "order {order}: errors {pair:?}, ratio {ratio}; expected near {expected_ratio}"
            );
        }
    }
}
