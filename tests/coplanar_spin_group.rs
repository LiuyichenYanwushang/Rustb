#![cfg(feature = "cryspglib")]

use Rustb::{
    Atom, AtomType, AtomicOrbitalBasis, BasisActionContext, BasisRepresentationError,
    BasisSymmetryRepresentation, CenterResolvedBasis, HamiltonianSymmetrizationParameters,
    LocalizedBasisAction, Model, NoRMatrix, OrbitalId, SpinDirection, SpinTolerances, TbError,
    detect_coplanar_spin_group, validate_coplanar_spin_group,
};
use cryspglib::Crystal;
use ndarray::{Array2, array};
use num_complex::Complex64;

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

fn spinful_model(moment_override: Option<Vec<[f64; 3]>>) -> Model<true, 3, NoRMatrix> {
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
    let mut model = Model::<true, 3>::new(lat, orb, Some(atoms)).unwrap();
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

fn assert_same_hamiltonian(left: &Model<true, 3>, right: &Model<true, 3>, tolerance: f64) {
    use std::collections::BTreeMap;
    let index = |model: &Model<true, 3>| {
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
            .collect::<BTreeMap<_, _>>()
    };
    let left_index = index(left);
    let right_index = index(right);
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
