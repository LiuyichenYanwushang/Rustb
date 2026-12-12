//! Black-box Keldysh–LKAG checks at fixed linewidth and finite quadrature.

use Rustb::keldysh::*;
use Rustb::prelude::*;
use ndarray::{Array1, Array2, Array3, array, linalg::kron};
use ndarray_linalg::Inverse;
use num_complex::Complex64 as C;
use std::f64::consts::{PI, TAU};

const DELTA: [f64; 2] = [1.4, -0.9];
const HOP: f64 = 0.45;
const GAMMA: f64 = 0.36;
const W: f64 = 1.25;
const MU: f64 = -0.13;
const WIDTH: f64 = 0.17;
const FERMI: KeldyshBath<'static> = KeldyshBath::Fermi {
    gamma_ev: GAMMA,
    mu_ev: MU,
    occupation: Occupation::FermiSmearing { width: WIDTH },
};
const BOND: ExchangeBond<1> = ExchangeBond { i: 0, j: 1, r: [0] };

fn fermi(e: f64) -> f64 {
    1.0 / (1.0 + ((e - MU) / WIDTH).exp())
}

fn dimer(r: isize) -> Result<CollinearModel<1>> {
    let channel = |s: f64| -> Result<_> {
        let mut h = Model::<false, 1>::new(array![[2.0]], array![[0.0], [0.5]], None)?;
        h.set_onsite(&array![s * DELTA[0] / 2.0, s * DELTA[1] / 2.0], None)?;
        h.set_hop(HOP, 0, 1, &array![r], None)?;
        Ok(h)
    };
    CollinearModel::new(channel(1.0)?, channel(-1.0)?)
}

// Product D_up D_down of the two retarded inverse-propagator determinants.
fn det_product(e: f64) -> C {
    let z = C::new(e, GAMMA / 2.0);
    let det = |s: f64| (z - s * DELTA[0] / 2.0) * (z - s * DELTA[1] / 2.0) - HOP * HOP;
    det(1.0) * det(-1.0)
}

#[track_caller]
fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-11, "{actual} != {expected}");
}

#[test]
fn equilibrium_matches_retarded_lkag_on_the_translated_dimer() -> Result<()> {
    // Only (0,0) -> (1,+1) is connected. Three k points distinguish ±1.
    let solver = dimer(1)?.keldysh(&KMesh::new([3])?)?;
    let bonds = [1, -1].map(|r| ExchangeBond { r: [r], ..BOND });
    let edges = array![
        -3.0, -1.47, -1.08, -0.91, -0.72, -0.4, -0.06, 0.17, 0.44, 0.7, 1.02, 1.32, 2.3
    ];
    let j = solver.exchange(&bonds, &edges, &FERMI)?;

    // G^R_01,s = t/D_s on the connected bond. No lesser propagator and no
    // alignment correction: the signed splittings give the rotation curvature.
    let mut integral = 0.0;
    for bin in edges.windows(2) {
        let e = (bin[0] + bin[1]) / 2.0;
        integral += (bin[1] - bin[0]) * fermi(e) * (HOP * HOP / det_product(e)).im;
    }
    let expected = DELTA[0] * DELTA[1] * integral / (4.0 * PI);
    assert!(expected > 0.01);
    for tensor in [&j[0].forward, &j[0].reverse] {
        close(tensor[[0, 0]], expected);
        close(tensor[[1, 1]], expected);
        close(tensor[[0, 1]], 0.0);
    }
    close(j[1].forward[[0, 0]], 0.0);
    close(j[1].reverse[[0, 0]], 0.0);
    Ok(())
}

#[test]
fn zero_drive_unfolds_to_five_static_windows() -> Result<()> {
    let model = dimer(0)?;
    let mesh = KMesh::new([1])?;
    let drive = FloquetDrive::with_modes(W, vec![LightMode::new(1, array![C::ZERO])]);
    let driven = model
        .driven(&drive)
        .keldysh(&mesh, &FloquetTruncation::new(2))?;
    let bath = KeldyshBath::Nonthermal {
        gamma_ev: GAMMA,
        filling: &|e| 0.78 / (1.0 + ((e + 0.68) / 0.28).powi(2)),
    };
    // Identical bin widths: E - nW tiles the static window exactly once.
    let zone = EnergyGrid::new(-W / 2.0, W / 2.0, 17)?;
    let wide = EnergyGrid::new(-2.5 * W, 2.5 * W, 81)?;
    let unfolded = model.keldysh(&mesh)?.exchange(&[BOND], &wide, &bath)?;
    let folded = driven.exchange(&[BOND], &zone, &bath)?;
    assert!(unfolded[0].forward[[0, 0]].abs() > 0.01);
    for (index, &expected) in unfolded[0].forward.indexed_iter() {
        close(folded[0].forward[index], expected);
    }
    assert!(driven.exchange(&[BOND], &wide, &bath).is_err());
    Ok(())
}

#[test]
fn driven_green_and_exchange_match_negative_exponent_photon_trace() -> Result<()> {
    let model = dimer(0)?.to_spinful()?;
    let a = C::new(0.6, 0.8);
    let drive = FloquetDrive::with_modes(W, vec![LightMode::new(1, array![a])]);
    let solver = model
        .driven(&drive)
        .keldysh(&KMesh::new([1])?, &FloquetTruncation::new(1))?;

    // Reference basis (m, spin, site), exp(-imθ), m = -1,0,1. Equal spin
    // centres make each frozen vertex diagonal in the photon index.
    let pauli = [
        array![[C::ZERO, C::ONE], [C::ONE, C::ZERO]],
        array![[C::ZERO, -C::I], [C::I, C::ZERO]],
        array![[C::ONE, C::ZERO], [C::ZERO, -C::ONE]],
    ];
    let vertices = [0, 1].map(|site| {
        let mut local = Array2::<C>::zeros((2, 2));
        local[[site, site]] = C::from(DELTA[site] / 2.0);
        pauli
            .each_ref()
            .map(|s| kron(&Array2::eye(3), &kron(s, &local)))
    });
    let mut h = &vertices[0][2] + &vertices[1][2];
    for p in 0..3 {
        let m = p as f64 - 1.0;
        for i in 4 * p..4 * p + 4 {
            h[[i, i]] -= m * W;
        }
        for q in 0..3 {
            // Project t exp[-i a(θ)d] directly, d = 0.5 × 2 = 1.
            let hop: C = (0..32)
                .map(|k| {
                    let theta = TAU * k as f64 / 32.0;
                    let phase =
                        (p as f64 - q as f64) * theta - a.re * theta.cos() - a.im * theta.sin();
                    C::from_polar(HOP / 32.0, phase)
                })
                .sum();
            for spin in 0..2 {
                let (i, j) = (4 * p + 2 * spin, 4 * q + 2 * spin + 1);
                h[[i, j]] = hop;
                h[[j, i]] = hop.conj();
            }
        }
    }

    let edges = array![-W / 2.0, -0.32, 0.07, 0.26, W / 2.0];
    let mut expected = Array3::<f64>::zeros((2, 3, 3));
    for bin in edges.windows(2) {
        let e = (bin[0] + bin[1]) / 2.0;
        let sigma = Array2::from_diag(&Array1::from_shape_fn(12, |i| {
            let m = (i / 4) as f64 - 1.0;
            C::I * GAMMA * fermi(e + m * W)
        }));
        let gr = (Array2::<C>::eye(12) * C::new(e, GAMMA / 2.0) - &h).inv()?;
        let ga = gr.t().mapv(|z| z.conj());
        let gl = gr.dot(&sigma).dot(&ga);

        // Rustb's (spin, n, site) with n = -m, on both matrix axes.
        let index = |i: usize| 6 * (i / 2 % 2) + 2 * (2 - i / 4) + i % 2;
        let g = solver.green(0, e, &FERMI)?;
        for (actual, reference) in [(&g.retarded, &gr), (&g.lesser, &gl)] {
            assert_eq!(actual.dim(), reference.dim());
            for ((i, j), &value) in reference.indexed_iter() {
                let error = (actual[[index(i), index(j)]] - value).norm();
                assert!(error < 1e-11, "E={e}, ({i},{j}): error {error}");
            }
        }

        // Both Langreth terms, full 12-state trace, no photon average.
        for ((site, x, y), j) in expected.indexed_iter_mut() {
            let source = &vertices[1 - site][y];
            let response = gr.dot(source).dot(&gl) + gl.dot(source).dot(&ga);
            let trace = vertices[site][x].dot(&response).diag().sum();
            *j += (bin[1] - bin[0]) / TAU * (0.5 * C::I * trace).re;
        }
    }
    let j = solver.exchange(&[BOND], &edges, &FERMI)?;
    let actual = [&j[0].forward, &j[0].reverse];
    for ((site, x, y), &value) in expected.indexed_iter() {
        close(actual[site][[x, y]], value);
    }
    Ok(())
}

#[test]
fn driven_half_filled_dimer_can_reverse_the_time_average_prediction() -> Result<()> {
    // t,Γ ≪ min_m |Δ + mW|. Test a weak-coupling limit, not an exact
    // identity for finite baths. There are no charge resonances here.
    let (t, delta, w, a) = (0.02, 2.0, 3.0, 1.5);
    let mut model = Model::<true, 1>::new(array![[2.]], array![[0.], [0.5]], None)?;
    model.set_onsite(&array![delta / 2., delta / 2.], SpinDirection::Z)?;
    model.set_hop(t, 0, 1, &array![0], None)?;
    let drive = FloquetDrive::with_modes(w, vec![LightMode::new(1, array![C::from(a)])]);
    let solver = model
        .driven(&drive)
        .keldysh(&KMesh::new([1])?, &FloquetTruncation::new(3))?;
    let bath = KeldyshBath::Fermi {
        gamma_ev: 0.003,
        mu_ev: 0.,
        occupation: Occupation::ZeroTemperature,
    };
    // Resolve both narrow doublets around ±Δ/2 with 0.5 meV bins.
    let edges = Array1::from_iter(
        (-3000_i32..=3000)
            .filter(|k| k % 20 == 0 || (k.abs() - 2000).abs() <= 100)
            .map(|k| k as f64 / 2000.),
    );
    let response = solver.exchange(&[BOND], &edges, &bath)?[0].forward[[0, 0]];
    // |t_m|² from an independent time quadrature, not the Bessel backend.
    let term = |m: i32| {
        let tm: C = (0..64)
            .map(|k| {
                let theta = TAU * k as f64 / 64.;
                C::from_polar(t / 64., m as f64 * theta - a * theta.cos())
            })
            .sum();
        -tm.norm_sqr() / (2. * (delta + m as f64 * w))
    };
    let perturbative: f64 = (-3..=3).map(term).sum();
    assert!(term(0) < 0. && response > 0.);
    assert!(
        (response / perturbative - 1.).abs() < 0.01,
        "{response} vs {perturbative}"
    );
    Ok(())
}

#[test]
fn biased_site_fillings_give_the_signed_nonreciprocal_response() -> Result<()> {
    let solver = dimer(0)?.to_spinful()?.keldysh(&KMesh::new([1])?)?;
    let (fa, fb) = (0.8, 0.15);
    let bath = KeldyshBath::Matrix {
        gamma_ev: GAMMA,
        filling: &|_| Ok(Array2::from_diag(&array![fa, fb, fa, fb].mapv(C::from))),
    };
    let e = 0.37;
    let de = 0.16;
    let edges = array![e - de / 2.0, e + de / 2.0];
    let j = solver.exchange(&[BOND], &edges, &bath)?;
    // G^<_01,s - G^<_10,s = -Γ² t (fa-fb) / |D_s|². The two spin orders
    // contribute Im(D_up + D_down) = 2 Γ E to the directional difference.
    let difference = de / TAU * GAMMA.powi(3) * e * HOP.powi(2) * DELTA[0] * DELTA[1] * (fa - fb)
        / (2.0 * det_product(e).norm_sqr());
    close(j[0].forward[[0, 0]] - j[0].reverse[[0, 0]], difference);
    close(j[0].nonreciprocal()[[0, 0]], difference / 2.0);
    Ok(())
}

#[test]
fn spin_mixing_rectangular_bond_matches_a_finite_difference_of_force() -> Result<()> {
    // The first site owns [2,0], NOT the first two orbitals. Spin-orbit
    // hopping is fixed, not part of either rotating field.
    let atoms = vec![
        Atom::with_orbitals(array![0.], AtomType::H, [2, 0].map(OrbitalId::new)),
        Atom::with_orbitals(array![0.5], AtomType::H, [OrbitalId::new(1)]),
    ];
    let mut h = Model::<true, 1>::new(array![[1.]], array![[0.], [0.5], [0.]], Some(atoms))?;
    h.set_onsite(&array![0.4, -0.3, 0.7], SpinDirection::Z)?;
    h.set_hop(0.35, 0, 1, &array![0], None)?;
    h.set_hop(C::new(0.2, 0.1), 2, 1, &array![0], None)?;
    h.add_hop(C::I * 0.16, 2, 1, &array![0], SpinDirection::X)?;
    h.add_hop(C::I * 0.09, 0, 1, &array![0], SpinDirection::Z)?;
    let mut solver = h.keldysh(&KMesh::new([1])?)?;
    let edges = array![-1.1, -0.71, -0.44, -0.2, 0.09, 0.4];
    assert!(solver.exchange(&[BOND], &edges, &FERMI).is_err());
    let vi = SpinVertex::splitting(&Array2::from_diag(&array![1.4, 0.8].mapv(C::from)))?;
    let vj = SpinVertex::splitting(&array![[C::from(-0.6)]])?;
    assert!(solver.set_vertex(0, vj.clone()).is_err());
    solver.set_vertex(0, vi)?;
    solver.set_vertex(1, vj)?;
    let result = &solver.exchange(&[BOND], &edges, &FERMI)?[0];

    // Rotate the second field towards +y in its local coordinates. Compute
    // F_i^x = -Tr[V_i^x ρ] from occupied scattering states, not the bubble.
    let force = |angle: f64| -> Result<f64> {
        let mut rotated = h.clone();
        rotated.set_onsite_one(-0.3 * angle.cos(), 1, SpinDirection::Z)?;
        rotated.add_hop(-0.3 * angle.sin(), 1, 1, &array![0], SpinDirection::Y)?;
        let ham = rotated.hamiltonian(at(&array![0.]), Gauge::Lattice)?;
        let mut total = 0.;
        for bin in edges.windows(2) {
            let e = (bin[0] + bin[1]) / 2.;
            let r = (Array2::<C>::eye(6) * C::new(e, GAMMA / 2.) - &ham).inv()?;
            let mut sx = 0.;
            for state in r.columns() {
                sx += 0.8 * (state[0].conj() * state[3]).re + 1.4 * (state[2].conj() * state[5]).re;
            }
            total -= (bin[1] - bin[0]) / TAU * GAMMA * fermi(e) * sx;
        }
        Ok(total)
    };
    let step = 1e-5;
    let jxy = (force(step)? - force(-step)?) / (4. * step);
    assert!(jxy.abs() > 1e-5);
    assert!((result.forward[[0, 1]] - jxy).abs() < 1e-9);
    assert!(result.nonreciprocal().iter().all(|x| x.abs() < 1e-12));
    assert!((result.reciprocal()[[0, 1]] - jxy).abs() < 1e-9);
    Ok(())
}

#[test]
fn validated_hoppings_can_cancel_at_gamma_or_in_the_splitting() -> Result<()> {
    // Complex-conjugate pairs cancel exactly in mathematics, but not
    // necessarily when accumulated in translation order at Γ.
    let channel = |sign: f64| -> Result<_> {
        let mut h = Model::<false, 1>::new(array![[1.]], array![[0.]], None)?;
        h.set_onsite_one(sign, 0, None)?;
        h.set_hop(C::new(-0.25, 0.1) * sign, 0, 0, &array![1], None)?;
        h.set_hop(C::new(-0.25, 0.2) * sign, 0, 0, &array![2], None)?;
        Ok(h)
    };
    let mesh = KMesh::new([1])?;
    let pair = CollinearModel::new(channel(1.)?, channel(-1.)?)?;
    let g = pair.keldysh(&mesh)?.green(0, 0., &FERMI)?;
    close(g.retarded[[0, 0]].im, -2. / GAMMA);
    let mut h = pair.to_spinful()?;
    h.ham[[0, 0, 0]] = C::new(-1., 1e-15);
    let solver = h.keldysh(&mesh)?;
    assert_eq!(solver.vertex(0)?.components()[0][[0, 1]], C::ZERO);
    Ok(())
}

#[test]
fn sambe_vertices_use_the_same_coherent_drive_as_the_electrons() -> Result<()> {
    let mut model = Model::<true, 1>::from_state_centres(array![[2.]], array![[0.], [0.5]], None)?;
    model.set_onsite_one(1., 0, SpinDirection::Z)?;
    let big = 2.0_f64.powi(54);
    let mode = |a: f64| LightMode::new(1, array![C::from(a)]);
    let drive = FloquetDrive::with_modes(W, vec![mode(big), mode(1.), mode(-big)]);
    let mesh = KMesh::new([1])?;
    let solver = model
        .driven(&drive)
        .keldysh(&mesh, &FloquetTruncation::new(1))?;
    let x = &solver.vertex(0)?.components()[0];
    close(x[[0, 3]].re, 0.7651976865579666); // J0(1)
    close(x[[0, 4]].im, -0.4400505857449335); // -J1(1)
    // 46342² exceeds the signed length in the dense LU wrapper. Reject
    // before constructing this otherwise addressable Sambe matrix.
    assert!(
        model
            .driven(&drive)
            .keldysh(&mesh, &FloquetTruncation::new(11585))
            .is_err()
    );
    Ok(())
}

#[test]
fn reject_invalid_cross_responses_before_sampling() -> Result<()> {
    let mut model = dimer(0)?.to_spinful()?;
    let mesh = KMesh::new([2])?;
    let solver = model.keldysh(&mesh)?;
    let bath = KeldyshBath::Nonthermal {
        gamma_ev: GAMMA,
        filling: &|_| panic!("invalid query reached bath"),
    };
    let edges = array![-1., 1.];
    for bond in [
        ExchangeBond { i: 1, ..BOND },
        ExchangeBond { j: 2, ..BOND },
        ExchangeBond { r: [1], ..BOND },
        ExchangeBond {
            r: [isize::MIN],
            ..BOND
        },
    ] {
        assert!(solver.exchange(&[bond], &edges, &bath).is_err());
    }
    for bad in [
        array![],
        array![1.],
        array![0., 0.],
        array![1., 0.],
        array![0., f64::NAN],
        array![-f64::MAX, f64::MAX],
    ] {
        assert!(solver.exchange(&[BOND], &bad, &bath).is_err());
    }
    assert!(solver.green(2, 0., &bath).is_err());
    assert!(solver.green(0, f64::INFINITY, &bath).is_err());
    // Endpoint tolerance must never admit a sampled E outside the zone.
    let driven = model
        .driven(&FloquetDrive::new(2.))
        .keldysh(&mesh, &FloquetTruncation::new(0))?;
    let overshoot = array![-1., 1., 1. + 2. * f64::EPSILON];
    assert!(driven.exchange(&[BOND], &overshoot, &bath).is_err());
    assert!(driven.green(0, 1., &bath).is_err());
    // Single-point zone membership must not round W/2. An integration
    // window, unlike a single sample, needs representable endpoints.
    let u = f64::from_bits(1);
    for w in [3. * u, 5. * u] {
        let tiny = model
            .driven(&FloquetDrive::new(w))
            .keldysh(&mesh, &FloquetTruncation::new(0))?;
        for e in [-2. * u, 2. * u] {
            assert_eq!(tiny.green(0, e, &FERMI).is_ok(), w == 5. * u);
        }
        assert!(
            tiny.exchange(&[BOND], &array![-2. * u, 2. * u], &bath)
                .is_err()
        );
    }
    // Unpaired real-space errors that cancel at Γ must not pass.
    model.set_hop(C::I, 0, 0, &array![1], None)?;
    model.ham[[1, 0, 0]] += C::ONE;
    model.ham[[2, 0, 0]] -= C::ONE;
    assert!(model.keldysh(&KMesh::new([1])?).is_err());
    Ok(())
}
