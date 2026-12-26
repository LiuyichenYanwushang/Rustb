#![cfg(feature = "cryspglib")]

use Rustb::{
    Atom, AtomType, AtomicOrbitalBasis, BasisActionContext, BasisRepresentationError,
    BasisSymmetryRepresentation, CenterResolvedBasis, HamiltonianSymmetrizationParameters,
    HasRMatrix, LocalizedBasisAction, Model, NoRMatrix, OrbProj, OrbitalId, RMatrixData,
    SpinDirection, SpinTolerances, TbError, detect_coplanar_spin_group,
    validate_coplanar_spin_group,
};
use cryspglib::Crystal;
use ndarray::{Array2, array};
use num_complex::Complex64;
use std::collections::BTreeMap;

fn lattice() -> [[f64; 3]; 3] {
    [[1.0, 0.0, 0.0], [0.17, 1.37, 0.0], [0.23, 0.31, 1.91]]
}

fn positions() -> Vec<[f64; 3]> {
    vec![
        [0.0, 0.0, 0.0],
        [1.0 / 3.0, 0.0, 0.0],
        [2.0 / 3.0, 0.0, 0.0],
    ]
}

fn moments() -> Vec<[f64; 3]> {
    [
        0.0,
        2.0 * std::f64::consts::PI / 3.0,
        4.0 * std::f64::consts::PI / 3.0,
    ]
    .into_iter()
    .map(|angle| [angle.cos(), angle.sin(), 0.0])
    .collect()
}

fn crystal() -> Crystal {
    let lattice = lattice();
    let cry_lattice =
        std::array::from_fn(|cartesian| std::array::from_fn(|vector| lattice[vector][cartesian]));
    Crystal::new(cry_lattice, positions(), vec![26; 3]).unwrap()
}

fn spinful_model_with<R: RMatrixData>(moment_override: Option<Vec<[f64; 3]>>) -> Model<true, 3, R> {
    let positions = positions();
    let moments = moment_override.unwrap_or_else(moments);
    let atoms = (0..3)
        .map(|index| {
            let mut atom = Atom::with_orbitals(
                ndarray::arr1(&positions[index]),
                AtomType::Fe,
                [OrbitalId::new(index)],
            );
            atom.set_magnetic_moment(moments[index]).unwrap();
            atom
        })
        .collect::<Vec<_>>();
    let lattice = lattice();
    let lat = Array2::from_shape_fn((3, 3), |(row, column)| lattice[row][column]);
    let orb = ndarray::arr2(&positions);
    let mut model = Model::<true, 3, R>::new(lat, orb, Some(atoms)).unwrap();
    model
        .set_hop(Complex64::new(0.3, 0.0), 0, 0, &array![0_isize, 0, 0], None)
        .unwrap();
    model
        .set_hop(0.2, 0, 0, &array![0_isize, 0, 0], Some(SpinDirection::Z))
        .unwrap();
    model
        .set_hop(-0.1, 1, 1, &array![0_isize, 0, 0], None)
        .unwrap();
    model
        .set_hop(0.25, 1, 1, &array![0_isize, 0, 0], Some(SpinDirection::X))
        .unwrap();
    model
        .set_hop(Complex64::new(0.4, 0.1), 0, 1, &array![0_isize, 0, 0], None)
        .unwrap();
    model
        .set_hop(0.15, 0, 1, &array![0_isize, 0, 0], Some(SpinDirection::Y))
        .unwrap();
    model
        .set_hop(
            Complex64::new(0.35, -0.2),
            1,
            2,
            &array![0_isize, 0, 0],
            None,
        )
        .unwrap();
    model
        .set_hop(0.12, 1, 2, &array![0_isize, 0, 0], Some(SpinDirection::X))
        .unwrap();
    model
        .set_hop(
            Complex64::new(0.28, 0.07),
            2,
            0,
            &array![-1_isize, 0, 0],
            None,
        )
        .unwrap();
    model
        .set_hop(0.18, 2, 0, &array![-1_isize, 0, 0], Some(SpinDirection::Z))
        .unwrap();
    model
}

fn spinful_model(moment_override: Option<Vec<[f64; 3]>>) -> Model<true, 3, NoRMatrix> {
    spinful_model_with::<NoRMatrix>(moment_override)
}

fn spinful_position_model() -> Model<true, 3, HasRMatrix> {
    let positions = positions();
    let moments = moments();
    let atoms = (0..3)
        .map(|index| {
            let mut atom = Atom::with_orbitals(
                ndarray::arr1(&positions[index]),
                AtomType::Fe,
                [OrbitalId::new(2 * index), OrbitalId::new(2 * index + 1)],
            );
            atom.set_magnetic_moment(moments[index]).unwrap();
            atom
        })
        .collect::<Vec<_>>();
    let lattice = lattice();
    let lat = Array2::from_shape_fn((3, 3), |(row, column)| lattice[row][column]);
    let mut orbitals = Array2::zeros((6, 3));
    for (atom, position) in positions.iter().enumerate() {
        for local in 0..2 {
            for axis in 0..3 {
                orbitals[[2 * atom + local, axis]] = position[axis];
            }
        }
    }
    let mut model = Model::<true, 3, HasRMatrix>::new(lat, orbitals, Some(atoms)).unwrap();
    model
        .set_projection(&[
            OrbProj::s,
            OrbProj::px,
            OrbProj::s,
            OrbProj::px,
            OrbProj::s,
            OrbProj::px,
        ])
        .unwrap();
    model
        .set_hop(Complex64::new(0.3, 0.0), 0, 0, &array![0_isize, 0, 0], None)
        .unwrap();
    model
        .set_hop(0.2, 0, 0, &array![0_isize, 0, 0], Some(SpinDirection::Z))
        .unwrap();
    model
        .set_hop(-0.1, 2, 2, &array![0_isize, 0, 0], None)
        .unwrap();
    model
        .set_hop(0.25, 2, 2, &array![0_isize, 0, 0], Some(SpinDirection::X))
        .unwrap();
    model
        .set_hop(Complex64::new(0.4, 0.1), 0, 2, &array![0_isize, 0, 0], None)
        .unwrap();
    model
        .set_hop(0.15, 0, 2, &array![0_isize, 0, 0], Some(SpinDirection::Y))
        .unwrap();
    model
        .set_hop(
            Complex64::new(0.35, -0.2),
            2,
            4,
            &array![0_isize, 0, 0],
            None,
        )
        .unwrap();
    model
        .set_hop(0.12, 2, 4, &array![0_isize, 0, 0], Some(SpinDirection::X))
        .unwrap();
    model
        .set_hop(
            Complex64::new(0.28, 0.07),
            4,
            0,
            &array![-1_isize, 0, 0],
            None,
        )
        .unwrap();
    model
        .set_hop(0.18, 4, 0, &array![-1_isize, 0, 0], Some(SpinDirection::Z))
        .unwrap();
    let norb = model.norb();
    let rows = model.hamR.nrows();
    let origin = (0..rows)
        .find(|&row| (0..3).all(|axis| model.hamR[[row, axis]] == 0))
        .expect("the spinful fixture stores the R=0 block");
    let forward = (0..rows)
        .find(|&row| (0..3).all(|axis| model.hamR[[row, axis]] == [1_isize, 0, 0][axis]))
        .expect("the spinful fixture stores the +e1 block");
    let backward = (0..rows)
        .find(|&row| (0..3).all(|axis| model.hamR[[row, axis]] == [-1_isize, 0, 0][axis]))
        .expect("the spinful fixture stores the -e1 block");

    // Invariant onsite s-p dipole blocks keep the projected position matrix
    // nontrivial because s and px have opposite inversion parity.
    let dipole = [0.012, 0.007, -0.004];
    for spin in 0..2 {
        for atom in 0..3 {
            let s_state = spin * norb + 2 * atom;
            let p_state = s_state + 1;
            for (axis, value) in dipole.into_iter().enumerate() {
                let value = Complex64::new(value, 0.0);
                model.rmatrix[[origin, axis, s_state, p_state]] += value;
                model.rmatrix[[origin, axis, p_state, s_state]] += value;
            }
        }
    }
    // Non-symmetric s-s perturbations exercise the projection average.
    for spin in 0..2 {
        let first = spin * norb;
        let second = first + 2;
        model.rmatrix[[origin, 0, first, second]] += Complex64::new(0.0021, 0.0013);
        model.rmatrix[[origin, 0, second, first]] += Complex64::new(0.0021, -0.0013);
        model.rmatrix[[origin, 1, first, second]] += Complex64::new(0.0007, -0.0019);
        model.rmatrix[[origin, 1, second, first]] += Complex64::new(0.0007, 0.0019);
    }
    for axis in 0..3 {
        let value = Complex64::new(0.0011 * (axis as f64 + 1.0), 0.0003);
        for spin in 0..2 {
            let first = spin * norb;
            let second = first + 2;
            model.rmatrix[[forward, axis, second, first]] += value;
            model.rmatrix[[backward, axis, first, second]] += value.conj();
        }
    }
    model.validate().unwrap();
    model
}

fn block_index<R: RMatrixData>(model: &Model<true, 3, R>) -> BTreeMap<[isize; 3], usize> {
    (0..model.hamR.nrows())
        .map(|row| {
            (
                [
                    model.hamR[[row, 0]],
                    model.hamR[[row, 1]],
                    model.hamR[[row, 2]],
                ],
                row,
            )
        })
        .collect()
}

fn assert_same_hamiltonian<R: RMatrixData>(
    left: &Model<true, 3, R>,
    right: &Model<true, 3, R>,
    tolerance: f64,
) {
    assert_eq!(left.nsta(), right.nsta());
    let left_index = block_index(left);
    let right_index = block_index(right);
    let mut max_residual = 0.0_f64;
    for key in left_index.keys().chain(right_index.keys()) {
        let left_block = left_index.get(key).map(|&row| row);
        let right_block = right_index.get(key).map(|&row| row);
        for bra in 0..left.ham.shape()[1] {
            for ket in 0..left.ham.shape()[2] {
                let a = left_block
                    .map(|row| left.ham[[row, bra, ket]])
                    .unwrap_or_default();
                let b = right_block
                    .map(|row| right.ham[[row, bra, ket]])
                    .unwrap_or_default();
                max_residual = max_residual.max((a - b).norm());
            }
        }
    }
    assert!(
        max_residual < tolerance,
        "Hamiltonian difference {max_residual:e}"
    );
}

fn assert_same_position_matrix(
    left: &Model<true, 3, HasRMatrix>,
    right: &Model<true, 3, HasRMatrix>,
    tolerance: f64,
) {
    assert_eq!(left.nsta(), right.nsta());
    let left_index = block_index(left);
    let right_index = block_index(right);
    let mut max_residual = 0.0_f64;
    for key in left_index.keys().chain(right_index.keys()) {
        let left_block = left_index.get(key).map(|&row| row);
        let right_block = right_index.get(key).map(|&row| row);
        for axis in 0..3 {
            for bra in 0..left.nsta() {
                for ket in 0..left.nsta() {
                    let a = left_block
                        .map(|row| left.rmatrix[[row, axis, bra, ket]])
                        .unwrap_or_default();
                    let b = right_block
                        .map(|row| right.rmatrix[[row, axis, bra, ket]])
                        .unwrap_or_default();
                    max_residual = max_residual.max((a - b).norm());
                }
            }
        }
    }
    assert!(
        max_residual < tolerance,
        "position matrix difference {max_residual:e}"
    );
}

fn assert_centres_match_position(model: &Model<true, 3, HasRMatrix>, tolerance: f64) {
    let origin = (0..model.hamR.nrows())
        .find(|&row| (0..3).all(|axis| model.hamR[[row, axis]] == 0))
        .expect("the projected model stores the R=0 block");
    let cartesian = model.orb.dot(&model.lat);
    for state in 0..model.nsta() {
        for axis in 0..3 {
            let onsite = model.rmatrix[[origin, axis, state, state]];
            assert!(
                (onsite - Complex64::new(cartesian[[state, axis]], 0.0)).norm() < tolerance,
                "state {state} Cartesian component {axis} disagrees with the onsite position diagonal"
            );
        }
    }
}

fn off_diagonal_position_norm(model: &Model<true, 3, HasRMatrix>) -> f64 {
    let mut maximum = 0.0_f64;
    for row in 0..model.hamR.nrows() {
        let lattice_vector = [
            model.hamR[[row, 0]],
            model.hamR[[row, 1]],
            model.hamR[[row, 2]],
        ];
        for axis in 0..3 {
            for bra in 0..model.nsta() {
                for ket in 0..model.nsta() {
                    if bra != ket || lattice_vector != [0, 0, 0] {
                        maximum = maximum.max(model.rmatrix[[row, axis, bra, ket]].norm());
                    }
                }
            }
        }
    }
    maximum
}

fn assert_same_centres(
    left: &Model<true, 3, HasRMatrix>,
    right: &Model<true, 3, HasRMatrix>,
    tolerance: f64,
) {
    assert_eq!(left.orb.dim(), right.orb.dim());
    for state in 0..left.nsta() {
        for axis in 0..3 {
            assert!(
                (left.orb[[state, axis]] - right.orb[[state, axis]]).abs() < tolerance,
                "centre difference at state {state}, axis {axis}"
            );
        }
    }
}

struct DelegatingBasis;

impl BasisSymmetryRepresentation<true, NoRMatrix> for DelegatingBasis {
    fn resolve(
        &self,
        context: BasisActionContext<'_, true, NoRMatrix>,
    ) -> std::result::Result<LocalizedBasisAction, BasisRepresentationError> {
        BasisSymmetryRepresentation::resolve(&AtomicOrbitalBasis, context)
    }
}

#[test]
fn coplanar_spin_group_projection_symmetrizes_spinful_model() {
    let model = spinful_model(None);
    let group = model
        .coplanar_spin_group_from_atoms(SpinTolerances::default())
        .unwrap();
    assert_eq!(group.operations().len() % 2, 0);
    assert!(
        group
            .operations()
            .iter()
            .any(|operation| operation.kind.is_unitary()
                && operation.rotation == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
                && (operation.translation[0] - 1.0 / 3.0).abs() < 1e-9)
    );
    let before = model.clone();
    let parameters = HamiltonianSymmetrizationParameters::default();
    let projected = model
        .symmetrize_hamiltonian(&group, &AtomicOrbitalBasis, &parameters)
        .unwrap();
    assert_eq!(model.hamR, before.hamR);
    assert_eq!(model.ham, before.ham);
    assert_eq!(model.orb, before.orb);
    let change = projected
        .ham
        .iter()
        .zip(before.ham.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(
        change > 1e-6,
        "projection must change a symmetry-breaking Hamiltonian"
    );
    {
        let row = (0..projected.hamR.nrows())
            .find(|&row| (0..3).all(|axis| projected.hamR[[row, axis]] == 0))
            .unwrap();
        let moments = moments();
        let mut coefficients = Vec::new();
        for atom in 0..3 {
            let up = atom;
            let down = atom + projected.norb();
            let huu = projected.ham[[row, up, up]];
            let hdd = projected.ham[[row, down, down]];
            let hud = projected.ham[[row, up, down]];
            let hdu = projected.ham[[row, down, up]];
            let hz = (huu - hdd) * 0.5;
            let hx = (hud + hdu) * 0.5;
            let hy = (hdu - hud) / Complex64::new(0.0, 2.0);
            assert!(hx.im.abs() < 1e-10 && hy.im.abs() < 1e-10 && hz.im.abs() < 1e-10);
            let spin = [hx.re, hy.re, hz.re];
            let moment = moments[atom];
            assert!((spin[0] * moment[1] - spin[1] * moment[0]).abs() < 1e-10);
            assert!((spin[0] * moment[2] - spin[2] * moment[0]).abs() < 1e-10);
            assert!((spin[1] * moment[2] - spin[2] * moment[1]).abs() < 1e-10);
            coefficients.push(spin[0] * moment[0] + spin[1] * moment[1] + spin[2] * moment[2]);
        }
        assert!(coefficients[0].abs() > 1e-6);
        for coefficient in &coefficients[1..] {
            assert!((coefficient - coefficients[0]).abs() < 1e-9);
        }
    }
    let again = projected
        .symmetrize_hamiltonian(&group, &AtomicOrbitalBasis, &parameters)
        .unwrap();
    assert_same_hamiltonian(&projected, &again, 1e-9);
    let custom = projected
        .symmetrize_hamiltonian(&group, &DelegatingBasis, &parameters)
        .unwrap();
    assert_same_hamiltonian(&projected, &custom, 1e-9);
    let centered = model
        .symmetrize_hamiltonian(&group, &CenterResolvedBasis::new(), &parameters)
        .unwrap();
    assert_same_hamiltonian(&projected, &centered, 1e-9);
    assert_eq!(projected.nsta(), 6);
    assert_eq!(projected.norb(), 3);
}

#[test]
fn coplanar_projection_rejects_non_coplanar_moments() {
    let crystal = crystal();
    let group =
        detect_coplanar_spin_group(&crystal, &moments(), SpinTolerances::default()).unwrap();
    let model = spinful_model(Some(vec![
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]));
    let error = model
        .symmetrize_hamiltonian(
            &group,
            &AtomicOrbitalBasis,
            &HamiltonianSymmetrizationParameters::default(),
        )
        .unwrap_err();
    assert!(matches!(
        error,
        TbError::TargetMagneticGroupIncompatible { .. }
    ));
}

#[test]
fn zero_translation_coplanar_spin_point_group_projects_through_same_entry() {
    let crystal = crystal();
    let tolerances = SpinTolerances::default();
    let group = detect_coplanar_spin_group(&crystal, &moments(), tolerances).unwrap();
    let point_operations = group
        .operations()
        .iter()
        .filter(|operation| {
            operation
                .translation
                .iter()
                .all(|value| value.abs() < 1e-12)
        })
        .copied()
        .collect::<Vec<_>>();
    assert_eq!(point_operations.len(), 4);
    let point_group =
        validate_coplanar_spin_group(&crystal, &moments(), &point_operations, tolerances).unwrap();
    let model = spinful_model(None);
    let before = model.clone();
    let projected = model
        .symmetrize_hamiltonian(
            &point_group,
            &AtomicOrbitalBasis,
            &HamiltonianSymmetrizationParameters::default(),
        )
        .unwrap();
    assert_eq!(model.ham, before.ham);
    assert_eq!(model.hamR, before.hamR);
    let change = projected
        .ham
        .iter()
        .zip(before.ham.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(change > 1e-6);
}

#[test]
fn closed_unitary_coplanar_subgroup_projects_through_same_entry() {
    let crystal = crystal();
    let tolerances = SpinTolerances::default();
    let group = detect_coplanar_spin_group(&crystal, &moments(), tolerances).unwrap();
    let unitary_operations = group
        .operations()
        .iter()
        .filter(|operation| operation.kind.is_unitary())
        .copied()
        .collect::<Vec<_>>();
    let unitary_group =
        validate_coplanar_spin_group(&crystal, &moments(), &unitary_operations, tolerances)
            .unwrap();
    assert_eq!(unitary_group.len(), unitary_operations.len());
    let model = spinful_model(None);
    let projected = model
        .symmetrize_hamiltonian(
            &unitary_group,
            &AtomicOrbitalBasis,
            &HamiltonianSymmetrizationParameters::default(),
        )
        .unwrap();
    assert_eq!(projected.nsta(), 6);
}

#[test]
fn coplanar_spin_space_group_target_projects_and_exposes_decomposition() {
    let model = spinful_model(None);
    let ssg = model
        .coplanar_spin_space_group_from_atoms(SpinTolerances::default())
        .unwrap();
    assert!(!ssg.spatial_space_group().is_empty());
    assert!(!ssg.spin_point_group().is_empty());
    assert_eq!(ssg.len(), ssg.finite_group().len());
    assert_eq!(ssg.spatial_projection().len(), ssg.len());
    assert_eq!(ssg.spin_projection().len(), ssg.len());
    let parameters = HamiltonianSymmetrizationParameters::default();
    let projected_ssg = model
        .symmetrize_hamiltonian(&ssg, &AtomicOrbitalBasis, &parameters)
        .unwrap();
    let projected_group = model
        .symmetrize_hamiltonian(ssg.finite_group(), &AtomicOrbitalBasis, &parameters)
        .unwrap();
    assert_same_hamiltonian(&projected_ssg, &projected_group, 1e-9);
    let from_moments = model
        .coplanar_spin_space_group(&moments(), SpinTolerances::default())
        .unwrap();
    assert_eq!(from_moments.len(), ssg.len());
}

#[test]
fn coplanar_projection_accepts_negative_canonical_plane_basis() {
    let moments = vec![[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]];
    let model = spinful_model(Some(moments));
    let group = model
        .coplanar_spin_group_from_atoms(SpinTolerances::default())
        .unwrap();
    let basis = group.order().plane_basis();
    assert!(basis[0][0] < -0.999 && basis[1][1] < -0.999);
    let projected = model
        .symmetrize_hamiltonian(
            &group,
            &AtomicOrbitalBasis,
            &HamiltonianSymmetrizationParameters::default(),
        )
        .unwrap();
    assert_eq!(projected.nsta(), 6);
}

#[test]
fn coplanar_projection_is_independent_of_integer_translation_representatives() {
    let crystal = crystal();
    let tolerances = SpinTolerances::default();
    let detected = detect_coplanar_spin_group(&crystal, &moments(), tolerances).unwrap();
    let operations = detected.operations().to_vec();
    let baseline =
        validate_coplanar_spin_group(&crystal, &moments(), &operations, tolerances).unwrap();
    let parameters = HamiltonianSymmetrizationParameters::default();
    let model = spinful_model(None);
    let zero = model
        .symmetrize_hamiltonian(&baseline, &AtomicOrbitalBasis, &parameters)
        .unwrap();

    for shift in [
        [1_isize, 0, 0],
        [-1, 0, 0],
        [0, 2, 0],
        [0, -1, 0],
        [1, -1, 2],
    ] {
        let shifted_operations = operations
            .iter()
            .map(|operation| {
                let mut operation = *operation;
                operation.translation =
                    std::array::from_fn(|axis| operation.translation[axis] + shift[axis] as f64);
                operation
            })
            .collect::<Vec<_>>();
        let shifted =
            validate_coplanar_spin_group(&crystal, &moments(), &shifted_operations, tolerances)
                .unwrap();
        assert_eq!(shifted.len(), baseline.len());
        for (shifted_operation, baseline_operation) in
            shifted.operations().iter().zip(baseline.operations())
        {
            assert_eq!(
                shifted_operation.kind.is_unitary(),
                baseline_operation.kind.is_unitary()
            );
            for axis in 0..3 {
                let offset = shifted_operation.translation[axis]
                    - baseline_operation.translation[axis]
                    - shift[axis] as f64;
                assert!(
                    offset.abs() < 1e-12,
                    "certificate translation order/offset drift {offset:e}"
                );
            }
        }
        let projected = model
            .symmetrize_hamiltonian(&shifted, &AtomicOrbitalBasis, &parameters)
            .unwrap();
        assert_eq!(projected.hamR, zero.hamR);
        assert_same_hamiltonian(&zero, &projected, 1e-9);
        assert_eq!(projected.orb, zero.orb);
    }

    let identity = operations
        .iter()
        .position(|operation| {
            operation.rotation == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
                && operation.kind.is_unitary()
                && operation
                    .translation
                    .iter()
                    .all(|value| value.abs() < 1e-12)
        })
        .expect("the coplanar group contains the zero-translation identity");
    for delta in [1.0_f64, -1.0] {
        let mut shifted_operations = operations.clone();
        shifted_operations[identity].translation[0] += delta;
        let shifted =
            validate_coplanar_spin_group(&crystal, &moments(), &shifted_operations, tolerances)
                .unwrap();
        let projected = model
            .symmetrize_hamiltonian(&shifted, &AtomicOrbitalBasis, &parameters)
            .unwrap();
        assert_eq!(projected.hamR, zero.hamR);
        assert_same_hamiltonian(&zero, &projected, 1e-9);
    }
}

#[test]
fn coplanar_position_projection_is_representative_independent_and_idempotent() {
    let crystal = crystal();
    let tolerances = SpinTolerances::default();
    let detected = detect_coplanar_spin_group(&crystal, &moments(), tolerances).unwrap();
    let operations = detected.operations().to_vec();
    let model = spinful_position_model();
    assert!(
        off_diagonal_position_norm(&model) > 1e-3,
        "the fixture must carry nontrivial off-diagonal position blocks"
    );

    let before = model.clone();
    let parameters = HamiltonianSymmetrizationParameters::default();
    let baseline = model
        .symmetrize_hamiltonian(&detected, &CenterResolvedBasis::new(), &parameters)
        .unwrap();
    assert_eq!(model.ham, before.ham);
    assert_eq!(model.hamR, before.hamR);
    assert_eq!(model.rmatrix.as_array4(), before.rmatrix.as_array4());
    baseline.validate().unwrap();
    assert_centres_match_position(&baseline, 1e-9);
    assert!(
        off_diagonal_position_norm(&baseline) > 1e-3,
        "projection must retain nonzero off-diagonal position elements"
    );

    for shift in [
        [1_isize, 0, 0],
        [-1, 0, 0],
        [0, 1, 0],
        [0, -1, 0],
        [2, 1, -1],
        [-2, -1, 1],
    ] {
        let shifted_operations = operations
            .iter()
            .map(|operation| {
                let mut operation = *operation;
                operation.translation =
                    std::array::from_fn(|axis| operation.translation[axis] + shift[axis] as f64);
                operation
            })
            .collect::<Vec<_>>();
        let shifted =
            validate_coplanar_spin_group(&crystal, &moments(), &shifted_operations, tolerances)
                .unwrap();
        let projected = model
            .symmetrize_hamiltonian(&shifted, &CenterResolvedBasis::new(), &parameters)
            .unwrap();
        assert_eq!(projected.hamR, baseline.hamR);
        assert_eq!(
            projected.rmatrix.as_array4().dim(),
            baseline.rmatrix.as_array4().dim()
        );
        assert_same_hamiltonian(&baseline, &projected, 1e-9);
        assert_same_position_matrix(&baseline, &projected, 1e-9);
        assert_same_centres(&baseline, &projected, 1e-9);
        assert_centres_match_position(&projected, 1e-9);
    }

    // Repeated projection may append all-zero R blocks to the support, so the
    // complete H and position matrices are compared over the union of R
    // vectors, treating a missing block as zero; centres stay strictly equal.
    let again = baseline
        .symmetrize_hamiltonian(&detected, &CenterResolvedBasis::new(), &parameters)
        .unwrap();
    assert_same_hamiltonian(&baseline, &again, 1e-9);
    assert_same_position_matrix(&baseline, &again, 1e-9);
    assert_same_centres(&baseline, &again, 1e-9);
    assert_centres_match_position(&again, 1e-9);
    assert!(
        off_diagonal_position_norm(&again) > 1e-3,
        "repeated projection must retain nonzero off-diagonal position elements"
    );
}
