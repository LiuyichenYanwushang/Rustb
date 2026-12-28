//! Numerical magnetic little-group labels for tight-binding bands.
//!
//! This module plays the same role for a Rustb [`Model`] that programs such as
//! `irvsp` play for first-principles wavefunctions: it restricts localized-basis
//! symmetry actions to degenerate Bloch eigenspaces, computes their characters,
//! and compares those characters with cryspglib's magnetic corepresentation
//! tables.
//!
//! A missing localized-basis representation is a hard error.  In particular,
//! incomplete orbital shells, ambiguous local frames, and general Wannier
//! gauges are never guessed.  A Hamiltonian that breaks the requested magnetic
//! group is different: the numerical calculation still runs, but every label
//! is withheld when exact real-space covariance fails. A subspace with
//! excessive leakage, non-integer corep multiplicities, or a poor character
//! reconstruction is likewise labelled `???`. Raw complex characters remain
//! available in both cases. This makes the same API useful before and after
//! [`Model::symmetrize_hamiltonian`].
//!
//! High-symmetry k points are independent and are evaluated with Rayon.  The
//! indexed parallel collection preserves the canonical database order in the
//! returned report.  Users should normally set the selected BLAS backend to one
//! thread when using this outer parallelism.

//!
//! # Examples
//!
//! ```no_run
//! use ndarray::{array, Array2};
//! use Rustb::*;
//!
//! # fn main() -> Result<()> {
//! let atoms = vec![Atom::with_orbitals(
//!     array![0.0, 0.0, 0.0],
//!     AtomType::Si,
//!     [OrbitalId::new(0)],
//! )];
//! let model = Model::<false, 3>::new(
//!     Array2::eye(3),
//!     array![[0.0, 0.0, 0.0]],
//!     Some(atoms),
//! )?;
//!
//! // Detect the Atom-defined group and label every high-symmetry k-point.
//! let report = model.calculate_irrep(None)?;
//! println!("{report}");
//!
//! // Optionally test an explicitly supplied target group.
//! let target =
//!     model.magnetic_crystal_symmetry_from_atoms(&SymmetryParameters::default())?;
//! let for_target = model.calculate_irrep_for_group(
//!     &target,
//!     Some(&IrrepCalculationOptions::default()),
//! )?;
//! println!("{for_target}");
//! # Ok(())
//! # }
//! ```

use crate::crystal_symmetry::{
    CrystalSymmetryOperation, MagneticCrystalSymmetry, corep_summary, cry_lattice,
};
use crate::error::{Result, TbError};
use crate::hamiltonian_symmetry::{
    BasisActionContext, BasisSymmetryRepresentation, HamiltonianSymmetrizationParameters,
    LocalizedBasisAction, hamiltonian_residual, validate_action, validate_action_geometry,
    validate_hamiltonian, validate_projective_corepresentation, validate_tolerances,
};
use crate::ndarray_lapack::eigh_full;
use crate::{AtomicOrbitalBasis, Gauge, Model, RMatrixData};
use cryspglib::characters::bloch::WaveVector;
use cryspglib::exact::Phase;
use cryspglib::irrep::magnetic_summary::{MagneticCharacter, MagneticKPointSummary};
use cryspglib::irrep::wigner::SettingTransform;
use ndarray::{Array1, Array2, s};
use ndarray_linalg::{LeastSquaresSvd, UPLO};
use num_complex::Complex64;
use rayon::prelude::*;
use std::fmt::{Display, Formatter, Write};

/// Numerical controls for [`Model::calculate_irrep`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IrrepCalculationOptions {
    /// Structural, localized-representation, and operation tolerances.
    pub symmetry: HamiltonianSymmetrizationParameters,
    /// Absolute energy tolerance used to form degenerate band clusters.
    pub degeneracy_absolute: f64,
    /// Relative energy tolerance, scaled by the shift-invariant spectral
    /// width at each k point, used to form degenerate band clusters.
    pub degeneracy_relative: f64,
    /// Maximum normalized leakage of a transformed band subspace.
    pub subspace_tolerance: f64,
    /// Maximum relative residual of the fitted band-character vector.
    ///
    /// This controls only the numerical band-character fitting residual.
    pub character_tolerance: f64,
    /// Tolerance for a fitted corep multiplicity to be a non-negative integer.
    pub integer_tolerance: f64,
    /// Include database representatives of high-symmetry lines and planes.
    /// The default reports isolated high-symmetry points only.
    pub include_k_manifolds: bool,
}

impl Default for IrrepCalculationOptions {
    fn default() -> Self {
        Self {
            symmetry: HamiltonianSymmetrizationParameters::default(),
            degeneracy_absolute: 1e-7,
            degeneracy_relative: 1e-9,
            subspace_tolerance: 1e-6,
            character_tolerance: 1e-5,
            integer_tolerance: 1e-5,
            include_k_manifolds: false,
        }
    }
}

/// One numerical unitary character, or one anti-unitary sewing diagnostic.
#[derive(Debug, Clone, PartialEq)]
pub struct IrrepCharacter {
    /// Character-table column in cryspglib's magnetic little-group order.
    pub column: usize,
    pub rotation: [[i32; 3]; 3],
    pub translation: [f64; 3],
    pub time_reversal: bool,
    /// `None` for anti-unitary operations, whose ordinary trace is not a
    /// basis-invariant character.
    pub value: Option<Complex64>,
    /// Frobenius leakage after projection back into the band cluster.
    pub subspace_leakage: f64,
    /// Residual of unitarity of the projected sewing matrix.
    pub projected_unitarity_residual: f64,
}

/// Raw least-squares multiplicity of one formal magnetic corepresentation.
#[derive(Debug, Clone, PartialEq)]
pub struct IrrepMultiplicity {
    pub label: String,
    pub value: Complex64,
    /// Populated only when `value` is within the requested integer tolerance.
    pub rounded: Option<usize>,
}

/// Irrep/corep diagnosis for one consecutive degenerate band cluster.
#[derive(Debug, Clone, PartialEq)]
pub struct IrrepBandReport {
    /// One-based first band index, inclusive.
    pub band_start: usize,
    /// One-based last band index, inclusive.
    pub band_end: usize,
    pub energies: Vec<f64>,
    /// A Miller-Love/corep sum, or exactly `"???"` when identification fails.
    pub label: String,
    pub multiplicities: Vec<IrrepMultiplicity>,
    pub characters: Vec<IrrepCharacter>,
    pub character_fit_residual: f64,
    pub decomposition_rank: usize,
    pub max_subspace_leakage: f64,
    pub max_projected_unitarity_residual: f64,
    /// Human-readable reasons for an unresolved `???` label.
    pub diagnostics: Vec<String>,
}

impl IrrepBandReport {
    pub fn is_identified(&self) -> bool {
        self.label != "???"
    }
}

/// All band clusters at one canonical high-symmetry k point.
#[derive(Debug, Clone, PartialEq)]
pub struct IrrepKPointReport {
    pub label: String,
    pub canonical_coordinate: [f64; 3],
    pub model_coordinate: [f64; 3],
    pub is_point: bool,
    pub bands: Vec<IrrepBandReport>,
}

/// Exact real-space covariance diagnostic for one target magnetic operation.
#[derive(Debug, Clone, PartialEq)]
pub struct IrrepHamiltonianOperationDiagnostic {
    pub operation_index: usize,
    pub rotation: [[i32; 3]; 3],
    pub translation: [f64; 3],
    pub time_reversal: bool,
    pub max_absolute_residual: f64,
    pub max_relative_residual: f64,
    pub relative_frobenius_residual: f64,
    pub acceptance_threshold: f64,
    pub preserved: bool,
}

/// Structured and printable result of [`Model::calculate_irrep`].
#[derive(Debug, Clone, PartialEq)]
pub struct IrrepCalculationReport {
    pub uni_number: usize,
    pub bns_number: String,
    pub spinful: bool,
    /// Whether every requested magnetic operation preserves the complete
    /// real-space Hamiltonian, not merely the sampled high-symmetry subspaces.
    pub target_hamiltonian_compatible: bool,
    pub hamiltonian_operation_diagnostics: Vec<IrrepHamiltonianOperationDiagnostic>,
    pub high_symmetry_kpoints: Vec<IrrepKPointReport>,
}

impl IrrepCalculationReport {
    /// Produce a compact, irvsp-like plain-text table.
    pub fn format_irvsp(&self) -> String {
        self.to_string()
    }
}

impl Display for IrrepCalculationReport {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        writeln!(
            formatter,
            "Magnetic band irreps: UNI {}  BNS {}  {}",
            self.uni_number,
            self.bns_number,
            if self.spinful { "spinful" } else { "spinless" }
        )?;
        let max_hamiltonian_residual = self
            .hamiltonian_operation_diagnostics
            .iter()
            .map(|diagnostic| diagnostic.max_absolute_residual)
            .fold(0.0_f64, f64::max);
        let broken_operations = self
            .hamiltonian_operation_diagnostics
            .iter()
            .filter(|diagnostic| !diagnostic.preserved)
            .count();
        writeln!(
            formatter,
            "Target-H covariance: {}  broken operations: {}  max residual: {:.3e}",
            if self.target_hamiltonian_compatible {
                "compatible"
            } else {
                "BROKEN"
            },
            broken_operations,
            max_hamiltonian_residual,
        )?;
        writeln!(
            formatter,
            "band       energy range                 dim  irrep/corep  leakage      char.residual"
        )?;
        for point in &self.high_symmetry_kpoints {
            writeln!(
                formatter,
                "\nk-point {}  canonical=({:.8},{:.8},{:.8})  model=({:.8},{:.8},{:.8}){}",
                point.label,
                point.canonical_coordinate[0],
                point.canonical_coordinate[1],
                point.canonical_coordinate[2],
                point.model_coordinate[0],
                point.model_coordinate[1],
                point.model_coordinate[2],
                if point.is_point { "" } else { "  [manifold]" },
            )?;
            for band in &point.bands {
                let first = *band.energies.first().unwrap_or(&f64::NAN);
                let last = *band.energies.last().unwrap_or(&f64::NAN);
                writeln!(
                    formatter,
                    "{:>4}-{: <4} [{:>12.6},{:>12.6}] {:>4}  {:<12} {:>10.3e}  {:>10.3e}",
                    band.band_start,
                    band.band_end,
                    first,
                    last,
                    band.band_end - band.band_start + 1,
                    band.label,
                    band.max_subspace_leakage,
                    band.character_fit_residual,
                )?;
                for character in &band.characters {
                    write!(
                        formatter,
                        "             chi[{:>3}] {} = ",
                        character.column,
                        if character.time_reversal { "A" } else { "U" },
                    )?;
                    if let Some(value) = character.value {
                        write!(formatter, "{:+.8}{:+.8}i", value.re, value.im)?;
                    } else {
                        write!(formatter, "N/A (antiunitary)")?;
                    }
                    writeln!(
                        formatter,
                        "  leak={:.3e} unit={:.3e} R={:?} t=({:.8},{:.8},{:.8})",
                        character.subspace_leakage,
                        character.projected_unitarity_residual,
                        character.rotation,
                        character.translation[0],
                        character.translation[1],
                        character.translation[2],
                    )?;
                }
                if !band.is_identified() {
                    let mut detail = String::new();
                    for (index, multiplicity) in band.multiplicities.iter().enumerate() {
                        if index != 0 {
                            detail.push_str(", ");
                        }
                        write!(
                            detail,
                            "{}={:.6}{:+.6}i",
                            multiplicity.label, multiplicity.value.re, multiplicity.value.im
                        )?;
                    }
                    if !detail.is_empty() {
                        writeln!(formatter, "             raw multiplicities: {detail}")?;
                    }
                    for diagnostic in &band.diagnostics {
                        writeln!(formatter, "             ! {diagnostic}")?;
                    }
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
struct PreparedOperation {
    operation: CrystalSymmetryOperation,
    action: LocalizedBasisAction,
    data_rotation: [[i32; 3]; 3],
    data_translation_modulo: [f64; 3],
    data_translation_unreduced: [f64; 3],
}

#[derive(Clone)]
struct PointOperation {
    prepared_index: usize,
    character_column: usize,
    setting_phase: Option<Phase>,
}

#[derive(Clone)]
struct PreparedKPoint {
    summary: MagneticKPointSummary,
    canonical_coordinate: [f64; 3],
    model_coordinate: [f64; 3],
    is_point: bool,
    operations: Vec<PointOperation>,
    formal_coreps: Vec<FormalCorep>,
}

#[derive(Clone)]
struct FormalCorep {
    label: String,
    dimension: usize,
    characters: Vec<Option<Complex64>>,
}

impl<const SPIN: bool, R: RMatrixData> Model<SPIN, 3, R> {
    /// Detect the Atom-defined magnetic group and calculate its band irreps.
    ///
    /// The band-irrep API currently supports only atom-centred orbital
    /// metadata through [`AtomicOrbitalBasis`]. It reads each atom's owned
    /// [`crate::OrbProj`] entries automatically; callers do not provide a
    /// second basis description. Local orbital frames, repeated radial
    /// channels, and general Wannier gauges are rejected rather than guessed.
    ///
    /// The same `Model` may be passed before or after
    /// [`Model::symmetrize_hamiltonian`]: a broken Hamiltonian yields raw
    /// characters and `???`, while a valid symmetrized Hamiltonian yields
    /// integer multiplicities and database labels. Pass `None` to use
    /// [`IrrepCalculationOptions::default`], or `Some(&options)` to override
    /// numerical controls and external fields.
    ///
    /// # Examples
    ///
    /// ## Graphene: labels and characters of the two `p_z` bands
    ///
    /// Graphene is embedded in a three-dimensional hexagonal cell because the
    /// magnetic-irrep database is three-dimensional. The atom-to-orbital IDs
    /// and `p_z` projections are part of the model, so no separate basis
    /// argument is needed.
    ///
    /// ```
    /// use ndarray::array;
    /// use num_complex::Complex64;
    /// use Rustb::{Atom, AtomType, Model, OrbProj, OrbitalId, Result};
    ///
    /// # fn main() -> Result<()> {
    /// let lattice = array![
    ///     [3.0_f64.sqrt(), -1.0, 0.0],
    ///     [3.0_f64.sqrt(),  1.0, 0.0],
    ///     [0.0,               0.0, 20.0],
    /// ];
    /// let positions = array![[0.0, 0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0, 0.0]];
    /// let atoms = vec![
    ///     Atom::with_orbitals(positions.row(0).to_owned(), AtomType::C, [OrbitalId::new(0)]),
    ///     Atom::with_orbitals(positions.row(1).to_owned(), AtomType::C, [OrbitalId::new(1)]),
    /// ];
    /// let mut model = Model::<false, 3>::new(lattice, positions, Some(atoms))?;
    /// model.set_projection(&[OrbProj::pz, OrbProj::pz])?;
    ///
    /// let hopping = Complex64::new(-2.7, 0.0);
    /// for cell in [array![0, 0, 0], array![-1, 0, 0], array![0, -1, 0]] {
    ///     model.add_hop(hopping, 0, 1, &cell, None)?;
    /// }
    ///
    /// let report = model.calculate_irrep(None)?;
    /// for point in &report.high_symmetry_kpoints {
    ///     for band in &point.bands {
    ///         println!("{}  E={:?}  {}", point.label, band.energies, band.label);
    ///         for character in &band.characters {
    ///             if let Some(value) = character.value {
    ///                 println!("  chi[{}] = {value}", character.column);
    ///             }
    ///         }
    ///     }
    /// }
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// ## Body-centred cubic lattice: a single `s` band
    ///
    /// This uses the conventional cubic Hall setting, with the corner and
    /// body-centre sites explicitly represented. The eight listed hoppings
    /// connect their nearest-neighbour images.
    ///
    /// ```
    /// use ndarray::array;
    /// use num_complex::Complex64;
    /// use Rustb::{Atom, AtomType, Model, OrbitalId, Result};
    ///
    /// # fn main() -> Result<()> {
    /// let lattice = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    /// let positions = array![[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]];
    /// let atoms = vec![
    ///     Atom::with_orbitals(positions.row(0).to_owned(), AtomType::Fe, [OrbitalId::new(0)]),
    ///     Atom::with_orbitals(positions.row(1).to_owned(), AtomType::Fe, [OrbitalId::new(1)]),
    /// ];
    /// let mut model = Model::<false, 3>::new(lattice, positions, Some(atoms))?;
    /// let hopping = Complex64::new(-1.0, 0.0);
    /// for cell in [
    ///     array![ 0,  0,  0],
    ///     array![-1,  0,  0],
    ///     array![ 0, -1,  0],
    ///     array![-1, -1,  0],
    ///     array![ 0,  0, -1],
    ///     array![-1,  0, -1],
    ///     array![ 0, -1, -1],
    ///     array![-1, -1, -1],
    /// ] {
    ///     model.add_hop(hopping, 0, 1, &cell, None)?;
    /// }
    ///
    /// let report = model.calculate_irrep(None)?;
    /// for point in &report.high_symmetry_kpoints {
    ///     for band in &point.bands {
    ///         let unitary_characters = band
    ///             .characters
    ///             .iter()
    ///             .filter_map(|character| character.value)
    ///             .collect::<Vec<_>>();
    ///         println!("{}: {}  chi={unitary_characters:?}", point.label, band.label);
    ///     }
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn calculate_irrep(
        &self,
        options: Option<&IrrepCalculationOptions>,
    ) -> Result<IrrepCalculationReport> {
        let options = options.copied().unwrap_or_default();
        validate_options(&options)?;
        let target_group =
            self.magnetic_crystal_symmetry_from_atoms(&options.symmetry.structural_parameters)?;
        self.calculate_irrep_for_group_with_representation(
            &target_group,
            &AtomicOrbitalBasis,
            Some(&options),
        )
    }

    /// Calculate magnetic little-group characters and corep labels at all
    /// canonical high-symmetry k points for an explicitly supplied target.
    ///
    /// Basis interpretation is fixed to [`AtomicOrbitalBasis`]. With `None`,
    /// the field context already stored in `target_group` is retained and the
    /// remaining numerical controls use their defaults. With `Some`, the
    /// requested fields are reapplied to the full target operation set before
    /// validation.
    pub fn calculate_irrep_for_group(
        &self,
        target_group: &MagneticCrystalSymmetry,
        options: Option<&IrrepCalculationOptions>,
    ) -> Result<IrrepCalculationReport> {
        self.calculate_irrep_for_group_with_representation(
            target_group,
            &AtomicOrbitalBasis,
            options,
        )
    }

    #[cfg(test)]
    fn calculate_irrep_with_representation<P>(
        &self,
        representation: &P,
        options: Option<&IrrepCalculationOptions>,
    ) -> Result<IrrepCalculationReport>
    where
        P: BasisSymmetryRepresentation<SPIN, R> + Sync,
    {
        let options = options.copied().unwrap_or_default();
        validate_options(&options)?;
        let target_group =
            self.magnetic_crystal_symmetry_from_atoms(&options.symmetry.structural_parameters)?;
        self.calculate_irrep_for_group_with_representation(
            &target_group,
            representation,
            Some(&options),
        )
    }

    /// Internal implementation seam used to validate the automatic provider
    /// against deliberately invalid representations in unit tests.
    ///
    /// Every target operation is resolved before any eigenproblem is solved.
    /// Independent operation actions and k points are evaluated in parallel;
    /// both results and the first reported error retain database order.
    /// Failure here (for example, an orbital set not closed under a rotation)
    /// returns [`TbError::IrrepBasisRepresentation`] immediately. In contrast,
    /// the Hamiltonian itself need not preserve the target: broken band
    /// subspaces remain in the report with raw characters and the label `???`.
    ///
    /// Independent k points are diagonalized in parallel with Rayon.  Result
    /// ordering remains deterministic.  To avoid nested oversubscription, use
    /// a single-threaded BLAS backend or set its thread count to one.
    fn calculate_irrep_for_group_with_representation<P>(
        &self,
        target_group: &MagneticCrystalSymmetry,
        representation: &P,
        options: Option<&IrrepCalculationOptions>,
    ) -> Result<IrrepCalculationReport>
    where
        P: BasisSymmetryRepresentation<SPIN, R> + Sync,
    {
        let supplied_options = options.is_some();
        let options = options.copied().unwrap_or_default();
        validate_options(&options)?;
        self.validate()?;

        let target_operations = if supplied_options {
            let external_fields = options.symmetry.structural_parameters.external_fields;
            cryspglib::SymmetryOps {
                operations: target_group
                    .operations
                    .iter()
                    .map(|operation| cryspglib::SymmetryOp {
                        rotation: operation.rotation,
                        translation: operation.translation,
                        time_reversal: operation.time_reversal,
                    })
                    .collect(),
            }
            .preserving_fields(
                &cry_lattice(self),
                cryspglib::ExternalFields {
                    electric: external_fields.electric,
                    magnetic: external_fields.magnetic,
                },
                options.symmetry.structural_parameters.field_tolerance,
            )?
            .iter()
            .map(|operation| CrystalSymmetryOperation {
                rotation: operation.rotation,
                translation: operation.translation,
                time_reversal: operation.time_reversal,
            })
            .collect::<Vec<_>>()
        } else {
            target_group.field_preserving_operations.clone()
        };
        if target_operations.is_empty() {
            return Err(TbError::IrrepCalculation {
                message: "the target magnetic group has no field-preserving operations".to_string(),
            });
        }
        let cry_operations = cryspglib::SymmetryOps {
            operations: target_operations
                .iter()
                .map(|operation| cryspglib::SymmetryOp {
                    rotation: operation.rotation,
                    translation: operation.translation,
                    time_reversal: operation.time_reversal,
                })
                .collect(),
        };
        let validated = cryspglib::ValidatedMagneticOperationSet::try_from_symmetry_ops(
            &cry_operations,
            options.symmetry.tolerances.operation,
        )
        .map_err(|error| TbError::IrrepCalculation {
            message: format!("target operations are not a closed magnetic group: {error}"),
        })?;
        let identification = validated
            .identify(
                &cry_lattice(self),
                Some(target_group.hall_number),
                options.symmetry.structural_parameters.symprec,
            )
            .map_err(|error| TbError::IrrepCalculation {
                message: format!("target magnetic-group identification failed: {error}"),
            })?;
        let uni = identification.uni_number;
        let summary = corep_summary(uni)?;

        let input_to_standard = SettingTransform {
            basis: identification.transformation_matrix,
            origin: identification.origin_shift,
        };
        let subgroup = cryspglib::irrep::corep::identify_unitary_subgroup_with_hall(uni)
            .ok_or_else(|| TbError::MagneticIrrepAnalysis {
                uni,
                message: "the unitary subgroup could not be identified".to_string(),
            })?;
        let input_to_data = subgroup
            .msg_to_data
            .as_ref()
            .map_or(input_to_standard.clone(), |msg_to_data| {
                input_to_standard.then(msg_to_data)
            });

        // Resolve every operation before any eigenproblem. A partially
        // representable orbital basis must fail as a whole rather than
        // producing a mixture of valid and guessed k-point labels. Indexed
        // parallel collection preserves canonical operation/error order.
        let position_tolerance = options
            .symmetry
            .tolerances
            .position
            .unwrap_or(options.symmetry.structural_parameters.symprec);
        let prepared_operations = validated
            .operations()
            .operations
            .par_iter()
            .enumerate()
            .map(|(operation_index, operation)| {
                let operation = CrystalSymmetryOperation {
                    rotation: operation.rotation,
                    translation: operation.translation,
                    time_reversal: operation.time_reversal,
                };
                let action = representation
                    .resolve(BasisActionContext {
                        model: self,
                        operation: &operation,
                        spin_action: None,
                        position_tolerance,
                        representation_tolerance: options.symmetry.tolerances.representation,
                    })
                    .and_then(|action| {
                        let action = validate_action(
                            action,
                            self.nsta(),
                            options.symmetry.tolerances.representation,
                        )?;
                        validate_action_geometry(
                            self,
                            &operation,
                            &action,
                            position_tolerance,
                            options.symmetry.tolerances.representation,
                        )?;
                        Ok(action)
                    })
                    .map_err(|error| TbError::IrrepBasisRepresentation {
                        operation_index,
                        reason: error.to_string(),
                    })?;
                let (data_rotation, data_translation_unreduced) = input_to_data
                    .transform_seitz_unreduced(&operation.rotation, &operation.translation)
                    .ok_or_else(|| TbError::IrrepCalculation {
                        message: format!(
                            "operation {operation_index} cannot be transformed to the irrep data-Hall frame"
                        ),
                    })?;
                Ok(PreparedOperation {
                    operation,
                    action,
                    data_rotation,
                    data_translation_modulo: data_translation_unreduced.map(|x| x.rem_euclid(1.)),
                    data_translation_unreduced,
                })
            })
            .collect::<Vec<Result<_>>>()
            .into_iter()
            .collect::<Result<Vec<_>>>()?;

        let operation_tolerance = options.symmetry.tolerances.operation;
        for left in 0..prepared_operations.len() {
            for right in (left + 1)..prepared_operations.len() {
                let left_operation = &prepared_operations[left];
                let right_operation = &prepared_operations[right];
                if left_operation.data_rotation == right_operation.data_rotation
                    && left_operation.operation.time_reversal
                        == right_operation.operation.time_reversal
                    && translations_equivalent(
                        left_operation.data_translation_modulo,
                        right_operation.data_translation_modulo,
                        operation_tolerance,
                    )
                {
                    return Err(TbError::IrrepCalculation {
                        message: format!(
                            "target operations {left} and {right} collapse onto the same data-Hall Seitz representative; folded/nonprimitive cells must be unfolded before band-irrep analysis"
                        ),
                    });
                }
            }
        }

        let operations_and_actions = prepared_operations
            .iter()
            .map(|prepared| (prepared.operation, prepared.action.clone()))
            .collect::<Vec<_>>();
        validate_projective_corepresentation(
            self,
            &operations_and_actions,
            options.symmetry.tolerances.operation,
            options.symmetry.tolerances.representation,
        )
        .map_err(|error| TbError::IrrepBasisCorepresentation {
            reason: error.to_string(),
        })?;

        // A little-group eigenspace check alone cannot certify H: for a
        // one-dimensional basis the full band subspace is invariant under any
        // scalar sewing matrix, even when anisotropic hopping breaks the
        // requested crystal rotation. Certify every target operation on the
        // complete real-space Hamiltonian before starting any eigensolver.
        let support = validate_hamiltonian(self, options.symmetry.tolerances.hermiticity)?;
        let hamiltonian_operation_diagnostics = prepared_operations
            .par_iter()
            .enumerate()
            .map(|(operation_index, prepared)| {
                let residual = hamiltonian_residual(
                    &support,
                    &prepared.operation,
                    &prepared.action,
                    options.symmetry.tolerances,
                )
                .map_err(|error| TbError::IrrepCalculation {
                    message: format!(
                        "target operation {operation_index} Hamiltonian covariance failed: {error}"
                    ),
                })?;
                Ok(IrrepHamiltonianOperationDiagnostic {
                    operation_index,
                    rotation: prepared.operation.rotation,
                    translation: prepared.operation.translation,
                    time_reversal: prepared.operation.time_reversal,
                    max_absolute_residual: residual.max_absolute,
                    max_relative_residual: residual.max_relative,
                    relative_frobenius_residual: residual.relative_frobenius,
                    acceptance_threshold: residual.acceptance_threshold,
                    preserved: residual.max_absolute <= residual.acceptance_threshold,
                })
            })
            .collect::<Vec<Result<_>>>()
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        let target_hamiltonian_compatible = hamiltonian_operation_diagnostics
            .iter()
            .all(|diagnostic| diagnostic.preserved);
        let target_hamiltonian_diagnostic = (!target_hamiltonian_compatible).then(|| {
            let broken_count = hamiltonian_operation_diagnostics
                .iter()
                .filter(|diagnostic| !diagnostic.preserved)
                .count();
            let max_residual = hamiltonian_operation_diagnostics
                .iter()
                .map(|diagnostic| diagnostic.max_absolute_residual)
                .fold(0.0_f64, f64::max);
            format!(
                "the real-space Hamiltonian breaks {broken_count} target magnetic operations (maximum covariance residual {max_residual:e})"
            )
        });

        let mut points = Vec::new();
        for point in summary.kpoints {
            let is_point = point_is_isolated(summary.unitary_sg, &point);
            if !is_point && !options.include_k_manifolds {
                continue;
            }
            let (kx, ky, kz, denominator) = point.coords;
            if denominator == 0 {
                return Err(TbError::MagneticIrrepAnalysis {
                    uni,
                    message: format!("k point {} has a zero denominator", point.label),
                });
            }
            let denominator = f64::from(denominator);
            let canonical_coordinate = [
                f64::from(kx) / denominator,
                f64::from(ky) / denominator,
                f64::from(kz) / denominator,
            ];
            let model_coordinate =
                row_vector_times_matrix(canonical_coordinate, &input_to_data.basis);
            let operations =
                map_point_operations(&point, &prepared_operations, operation_tolerance)?;
            let formal_coreps = prepare_formal_coreps::<SPIN>(summary.unitary_sg, &point)?;
            points.push(PreparedKPoint {
                summary: point,
                canonical_coordinate,
                model_coordinate,
                is_point,
                operations,
                formal_coreps,
            });
        }

        let point_results = points
            .par_iter()
            .map(|point| {
                calculate_kpoint(
                    self,
                    point,
                    &prepared_operations,
                    target_hamiltonian_diagnostic.as_deref(),
                    &options,
                )
            })
            .collect::<Vec<_>>()
            .into_iter()
            .collect::<Result<Vec<_>>>()?;

        Ok(IrrepCalculationReport {
            uni_number: uni,
            bns_number: identification.bns_number,
            spinful: SPIN,
            target_hamiltonian_compatible,
            hamiltonian_operation_diagnostics,
            high_symmetry_kpoints: point_results,
        })
    }
}

fn validate_options(options: &IrrepCalculationOptions) -> Result<()> {
    options.symmetry.structural_parameters.validate()?;
    validate_tolerances(options.symmetry.tolerances)?;
    for (name, value) in [
        ("degeneracy_absolute", options.degeneracy_absolute),
        ("degeneracy_relative", options.degeneracy_relative),
        ("subspace_tolerance", options.subspace_tolerance),
        ("character_tolerance", options.character_tolerance),
        ("integer_tolerance", options.integer_tolerance),
    ] {
        if !value.is_finite() || value <= 0.0 {
            return Err(TbError::IrrepCalculation {
                message: format!("{name} must be finite and positive"),
            });
        }
    }
    Ok(())
}

fn row_vector_times_matrix(vector: [f64; 3], matrix: &[[f64; 3]; 3]) -> [f64; 3] {
    std::array::from_fn(|column| (0..3).map(|row| vector[row] * matrix[row][column]).sum())
}

fn translations_equivalent(left: [f64; 3], right: [f64; 3], tolerance: f64) -> bool {
    left.into_iter().zip(right).all(|(left, right)| {
        let difference = left - right;
        (difference - difference.round()).abs() <= tolerance
    })
}

fn map_point_operations(
    point: &MagneticKPointSummary,
    prepared: &[PreparedOperation],
    tolerance: f64,
) -> Result<Vec<PointOperation>> {
    let (x, y, z, denominator) = point.coords;
    let k =
        WaveVector::new([x, y, z].map(i128::from), i128::from(denominator)).map_err(|error| {
            TbError::IrrepCalculation {
                message: format!("k point {}: {error}", point.label),
            }
        })?;
    point
        .operations
        .iter()
        .map(|operation| {
            let matches = prepared
                .iter()
                .enumerate()
                .filter(|(_, candidate)| {
                    candidate.data_rotation == operation.rotation
                        && candidate.operation.time_reversal == operation.time_reversal
                        && translations_equivalent(
                            candidate.data_translation_modulo,
                            operation.translation,
                            tolerance,
                        )
                })
                .collect::<Vec<_>>();
            if matches.len() != 1 {
                return Err(TbError::IrrepCalculation {
                    message: format!(
                        "k point {} operation column {} maps to {} target operations instead of exactly one",
                        point.label,
                        operation.column,
                        matches.len()
                    ),
                });
            }
            let (prepared_index, candidate) = matches[0];
            let shift = std::array::from_fn(|axis| {
                candidate.data_translation_unreduced[axis] - operation.translation[axis]
            });
            if shift
                .iter()
                .any(|value| !value.is_finite() || value.abs() >= (1_u64 << 53) as f64 || (*value - value.round()).abs() > tolerance)
            {
                return Err(TbError::IrrepCalculation {
                    message: format!(
                        "k point {} operation column {} has an unresolved integer setting translation shift {shift:?}",
                        point.label, operation.column
                    ),
                });
            }
            // Rustb sewing carries −k·N, so return to the database representative with +k·N.
            let setting_phase = if operation.time_reversal {
                None
            } else {
                Some(k.translation_phase(shift.map(|v| v.round() as i64)).map_err(|error| {
                    TbError::IrrepCalculation {
                        message: format!("k point {} column {}: {error}", point.label, operation.column),
                    }
                })?)
            };
            Ok(PointOperation {
                prepared_index,
                character_column: operation.column,
                setting_phase,
            })
        })
        .collect()
}

fn point_is_isolated(unitary_sg: u8, point: &MagneticKPointSummary) -> bool {
    let (kx, ky, kz, kd) = point.coords;
    cryspglib::irrep::query::irreps_of(unitary_sg)
        .iter()
        .any(|irrep| {
            irrep.kx == kx && irrep.ky == ky && irrep.kz == kz && irrep.kd == kd && irrep.is_point()
        })
}

fn prepare_formal_coreps<const SPIN: bool>(
    unitary_sg: u8,
    point: &MagneticKPointSummary,
) -> Result<Vec<FormalCorep>> {
    point
        .rows()
        .filter(|entry| {
            let sources = &entry.corep().source_irreps;
            !sources.is_empty() && sources.iter().all(|source| source.spinor == SPIN)
        })
        .map(|entry| {
            let row = entry.index();
            let corep = entry.corep();
            let invalid_row = |detail: String| TbError::IrrepCalculation {
                message: format!(
                    "SG {unitary_sg} k-point {} corep {}: strict summary {detail}",
                    point.label, corep.label
                ),
            };
            if corep.dim == 0 {
                return Err(invalid_row(format!(
                    "contains a zero-dimensional corepresentation (row {row})"
                )));
            }
            // Keep a slot for every original column. Antiunitary sewing is
            // checked separately, never fitted as a trace (even for a defined zero).
            let characters = entry
                .cells()
                .map_err(|error| invalid_row(error.to_string()))?
                .map(|cell| match cell.character() {
                    MagneticCharacter::Unitary(value) => Some(value),
                    MagneticCharacter::Antiunitary(_) | MagneticCharacter::AntiunitaryPending => {
                        None
                    }
                })
                .collect();
            Ok(FormalCorep {
                label: corep.label.clone(),
                dimension: corep.dim,
                characters,
            })
        })
        .collect()
}

fn calculate_kpoint<const SPIN: bool, R: RMatrixData>(
    model: &Model<SPIN, 3, R>,
    point: &PreparedKPoint,
    prepared_operations: &[PreparedOperation],
    target_hamiltonian_diagnostic: Option<&str>,
    options: &IrrepCalculationOptions,
) -> Result<IrrepKPointReport> {
    let k = Array1::from_vec(point.model_coordinate.to_vec());
    let hamiltonian = model.gen_ham(&k, Gauge::Lattice);
    let (energies, eigenvectors) = eigh_full(&hamiltonian, UPLO::Lower)?;
    let groups = degeneracy_groups(
        energies.as_slice().expect("eigenvalues are contiguous"),
        options.degeneracy_absolute,
        options.degeneracy_relative,
    );
    let mut bands = Vec::with_capacity(groups.len());
    for (start, end) in groups {
        let vectors = eigenvectors.slice(s![start..end, ..]).t().to_owned();
        let dimension = end - start;
        let mut characters = Vec::with_capacity(point.operations.len());
        for (summary_operation, mapped) in point.summary.operations.iter().zip(&point.operations) {
            debug_assert_eq!(summary_operation.column, mapped.character_column);
            let prepared = &prepared_operations[mapped.prepared_index];
            let image_k = image_momentum(
                point.model_coordinate,
                &prepared.operation.rotation,
                prepared.operation.time_reversal,
            )?;
            let action = prepared
                .action
                .lattice_gauge_matrix(image_k)
                .map_err(|error| TbError::IrrepCalculation {
                    message: format!(
                        "k point {} operation column {} sewing matrix failed: {error}",
                        point.summary.label, summary_operation.column
                    ),
                })?;
            let source_vectors = if prepared.operation.time_reversal {
                vectors.mapv(|value| value.conj())
            } else {
                vectors.clone()
            };
            let transformed = action.dot(&source_vectors);
            let projected = vectors.t().mapv(|value| value.conj()).dot(&transformed);
            let reconstructed = vectors.dot(&projected);
            let leakage =
                frobenius_norm_difference(&transformed, &reconstructed) / (dimension as f64).sqrt();
            let gram = projected.t().mapv(|value| value.conj()).dot(&projected);
            let unitarity = identity_residual(&gram) / (dimension as f64).sqrt();
            let value = mapped.setting_phase.map(|phase| {
                let trace = (0..dimension)
                    .map(|index| projected[[index, index]])
                    .sum::<Complex64>();
                phase.to_complex() * trace
            });
            characters.push(IrrepCharacter {
                column: summary_operation.column,
                rotation: summary_operation.rotation,
                translation: summary_operation.translation,
                time_reversal: summary_operation.time_reversal,
                value,
                subspace_leakage: leakage,
                projected_unitarity_residual: unitarity,
            });
        }

        let max_subspace_leakage = characters
            .iter()
            .map(|character| character.subspace_leakage)
            .fold(0.0_f64, f64::max);
        let max_projected_unitarity_residual = characters
            .iter()
            .map(|character| character.projected_unitarity_residual)
            .fold(0.0_f64, f64::max);
        let fit = fit_corepresentations(&point.formal_coreps, &characters, dimension, options)?;
        let mut diagnostics = fit.diagnostics;
        if let Some(diagnostic) = target_hamiltonian_diagnostic {
            diagnostics.push(diagnostic.to_string());
        }
        if max_subspace_leakage > options.subspace_tolerance {
            diagnostics.push(format!(
                "symmetry-transformed eigenspace leakage {max_subspace_leakage:e} exceeds {:e}",
                options.subspace_tolerance
            ));
        }
        if max_projected_unitarity_residual > options.subspace_tolerance {
            diagnostics.push(format!(
                "projected sewing unitarity residual {max_projected_unitarity_residual:e} exceeds {:e}",
                options.subspace_tolerance
            ));
        }
        let label = if diagnostics.is_empty() {
            fit.label
        } else {
            "???".to_string()
        };
        bands.push(IrrepBandReport {
            band_start: start + 1,
            band_end: end,
            energies: energies.slice(s![start..end]).to_vec(),
            label,
            multiplicities: fit.multiplicities,
            characters,
            character_fit_residual: fit.residual,
            decomposition_rank: fit.rank,
            max_subspace_leakage,
            max_projected_unitarity_residual,
            diagnostics,
        });
    }
    Ok(IrrepKPointReport {
        label: point.summary.label.clone(),
        canonical_coordinate: point.canonical_coordinate,
        model_coordinate: point.model_coordinate,
        is_point: point.is_point,
        bands,
    })
}

fn degeneracy_groups(energies: &[f64], absolute: f64, relative: f64) -> Vec<(usize, usize)> {
    if energies.is_empty() {
        return Vec::new();
    }
    let spectral_width = (energies[energies.len() - 1] - energies[0]).abs();
    let mut groups = Vec::new();
    let mut start = 0;
    for boundary in 1..energies.len() {
        if (energies[boundary] - energies[boundary - 1]).abs()
            > absolute + relative * spectral_width
        {
            groups.push((start, boundary));
            start = boundary;
        }
    }
    groups.push((start, energies.len()));
    groups
}

fn inverse_three(matrix: &[[i32; 3]; 3]) -> Result<[[f64; 3]; 3]> {
    let m = matrix.map(|row| row.map(f64::from));
    let determinant = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if !determinant.is_finite() || determinant.abs() < 1e-14 {
        return Err(TbError::IrrepCalculation {
            message: "a target symmetry operation has a singular rotation".to_string(),
        });
    }
    Ok([
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / determinant,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / determinant,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / determinant,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / determinant,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / determinant,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / determinant,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / determinant,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / determinant,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / determinant,
        ],
    ])
}

fn image_momentum(
    momentum: [f64; 3],
    rotation: &[[i32; 3]; 3],
    time_reversal: bool,
) -> Result<[f64; 3]> {
    let inverse = inverse_three(rotation)?;
    let sign = if time_reversal { -1.0 } else { 1.0 };
    Ok(std::array::from_fn(|row| {
        sign * (0..3)
            .map(|column| inverse[column][row] * momentum[column])
            .sum::<f64>()
    }))
}

fn frobenius_norm_difference(left: &Array2<Complex64>, right: &Array2<Complex64>) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| (*left - *right).norm_sqr())
        .sum::<f64>()
        .sqrt()
}

fn identity_residual(matrix: &Array2<Complex64>) -> f64 {
    matrix
        .indexed_iter()
        .map(|((row, column), value)| {
            let expected = if row == column {
                Complex64::new(1.0, 0.0)
            } else {
                Complex64::new(0.0, 0.0)
            };
            (*value - expected).norm_sqr()
        })
        .sum::<f64>()
        .sqrt()
}

struct CorepFit {
    label: String,
    multiplicities: Vec<IrrepMultiplicity>,
    residual: f64,
    rank: usize,
    diagnostics: Vec<String>,
}

fn fit_corepresentations(
    coreps: &[FormalCorep],
    numerical_characters: &[IrrepCharacter],
    band_dimension: usize,
    options: &IrrepCalculationOptions,
) -> Result<CorepFit> {
    let unitary_columns = numerical_characters
        .iter()
        .filter(|character| !character.time_reversal)
        .collect::<Vec<_>>();
    let mut diagnostics = Vec::new();
    if coreps.is_empty() {
        diagnostics
            .push("the database has no matching corepresentations at this k point".to_string());
        return Ok(CorepFit {
            label: "???".to_string(),
            multiplicities: Vec::new(),
            residual: f64::INFINITY,
            rank: 0,
            diagnostics,
        });
    }
    if unitary_columns.is_empty() {
        diagnostics.push("the magnetic little group has no unitary character columns".to_string());
        return Ok(CorepFit {
            label: "???".to_string(),
            multiplicities: Vec::new(),
            residual: f64::INFINITY,
            rank: 0,
            diagnostics,
        });
    }

    let mut character_matrix = Array2::<Complex64>::zeros((unitary_columns.len(), coreps.len()));
    let mut numerical = Array1::<Complex64>::zeros(unitary_columns.len());
    for (row, numerical_character) in unitary_columns.iter().enumerate() {
        numerical[row] = numerical_character
            .value
            .expect("unitary character has a trace");
        for (column, corep) in coreps.iter().enumerate() {
            let formal = corep
                .characters
                .get(numerical_character.column)
                .copied()
                .flatten()
                .ok_or_else(|| TbError::IrrepCalculation {
                    message: format!(
                        "formal corep {} has no character column {}",
                        corep.label, numerical_character.column
                    ),
                })?;
            character_matrix[[row, column]] = formal;
        }
    }
    let least_squares = character_matrix.least_squares(&numerical)?;
    let rank = usize::try_from(least_squares.rank).unwrap_or(0);
    let multiplicities = coreps
        .iter()
        .zip(least_squares.solution.iter())
        .map(|(corep, value)| {
            let nearest = value.re.round();
            let rounded = (value.im.abs() <= options.integer_tolerance
                && value.re >= -options.integer_tolerance
                && (value.re - nearest).abs() <= options.integer_tolerance)
                .then(|| nearest.max(0.0) as usize);
            IrrepMultiplicity {
                label: corep.label.clone(),
                value: *value,
                rounded,
            }
        })
        .collect::<Vec<_>>();
    if rank != coreps.len() {
        diagnostics.push(format!(
            "formal unitary character matrix has rank {rank}, smaller than {} candidate coreps",
            coreps.len()
        ));
    }
    if multiplicities
        .iter()
        .any(|multiplicity| multiplicity.rounded.is_none())
    {
        diagnostics.push(
            "one or more fitted corep multiplicities are not non-negative integers".to_string(),
        );
    }
    let rounded = Array1::from_iter(
        multiplicities
            .iter()
            .map(|multiplicity| Complex64::new(multiplicity.rounded.unwrap_or(0) as f64, 0.0)),
    );
    let reconstructed = character_matrix.dot(&rounded);
    let residual = reconstructed
        .iter()
        .zip(&numerical)
        .map(|(reconstructed, numerical)| (*reconstructed - *numerical).norm_sqr())
        .sum::<f64>()
        .sqrt()
        / frobenius_vector_norm(&numerical).max(1.0);
    if residual > options.character_tolerance {
        diagnostics.push(format!(
            "relative character reconstruction residual {residual:e} exceeds {:e}",
            options.character_tolerance
        ));
    }
    let reconstructed_dimension = coreps
        .iter()
        .zip(&multiplicities)
        .map(|(corep, multiplicity)| corep.dimension * multiplicity.rounded.unwrap_or(0))
        .sum::<usize>();
    if reconstructed_dimension != band_dimension {
        diagnostics.push(format!(
            "integer corep sum has dimension {reconstructed_dimension}, but the band cluster has dimension {band_dimension}"
        ));
    }
    let labels = coreps
        .iter()
        .zip(&multiplicities)
        .filter_map(|(corep, multiplicity)| {
            let count = multiplicity.rounded?;
            match count {
                0 => None,
                1 => Some(corep.label.clone()),
                _ => Some(format!("{count}*{}", corep.label)),
            }
        })
        .collect::<Vec<_>>();
    if labels.is_empty() {
        diagnostics.push("no nonzero corep multiplicity was identified".to_string());
    }
    Ok(CorepFit {
        label: labels.join(" + "),
        multiplicities,
        residual,
        rank,
        diagnostics,
    })
}

fn frobenius_vector_norm(vector: &Array1<Complex64>) -> f64 {
    vector.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Atom, AtomType, AtomicOrbitalBasis, CellShiftAction, NoRMatrix, OrbProj, OrbitalId,
        ScalarSiteBasis, at,
    };
    use cryspglib::irrep::corep::CorepType;
    use cryspglib::irrep::magnetic_summary::magnetic_irrep_summary_by_uni;
    use ndarray::{Array2, array};

    fn orbital_cubic<const SPIN: bool>(projections: &[OrbProj]) -> Model<SPIN, 3, NoRMatrix> {
        let orbital_ids = (0..projections.len())
            .map(OrbitalId::new)
            .collect::<Vec<_>>();
        let mut model = Model::new(
            Array2::eye(3),
            Array2::zeros((projections.len(), 3)),
            Some(vec![Atom::with_orbitals(
                array![0.0, 0.0, 0.0],
                AtomType::Si,
                orbital_ids,
            )]),
        )
        .unwrap();
        model.orb_projection = projections.to_vec();
        model
    }

    fn permuted_orthorhombic_scalar_model() -> Model<false, 3, NoRMatrix> {
        Model::new(
            array![[3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]],
            array![[0.0, 0.0, 0.0]],
            Some(vec![Atom::with_orbitals(
                array![0.0, 0.0, 0.0],
                AtomType::H,
                [OrbitalId::new(0)],
            )]),
        )
        .unwrap()
    }

    fn shifted_cubic_scalar_model() -> Model<false, 3, NoRMatrix> {
        let position = array![0.173, 0.271, 0.337];
        Model::new(
            Array2::eye(3),
            position.clone().insert_axis(ndarray::Axis(0)),
            Some(vec![Atom::with_orbitals(
                position,
                AtomType::H,
                [OrbitalId::new(0)],
            )]),
        )
        .unwrap()
    }

    fn binary_hexagonal_scalar_model<const SPIN: bool>() -> Model<SPIN, 3, NoRMatrix> {
        let mut model = Model::new(
            array![
                [1.0, 0.0, 0.0],
                [-0.5, 3.0_f64.sqrt() / 2.0, 0.0],
                [0.0, 0.0, 5.0]
            ],
            array![[0.0, 0.0, 0.0], [1.0 / 3.0, 2.0 / 3.0, 0.0]],
            Some(vec![
                Atom::with_orbitals(array![0.0, 0.0, 0.0], AtomType::B, [OrbitalId::new(0)]),
                Atom::with_orbitals(
                    array![1.0 / 3.0, 2.0 / 3.0, 0.0],
                    AtomType::N,
                    [OrbitalId::new(1)],
                ),
            ]),
        )
        .unwrap();
        model.set_onsite(&array![-1.0, 1.0], None).unwrap();
        model
    }

    struct InvalidIdentityCorepresentation;

    impl BasisSymmetryRepresentation<true, NoRMatrix> for InvalidIdentityCorepresentation {
        fn resolve(
            &self,
            context: BasisActionContext<'_, true, NoRMatrix>,
        ) -> std::result::Result<LocalizedBasisAction, crate::BasisRepresentationError> {
            let mut matrix = Array2::eye(context.model.nsta());
            matrix[[1, 1]] = Complex64::new(-1.0, 0.0);
            Ok(LocalizedBasisAction {
                sectors: vec![CellShiftAction {
                    shift: [0, 0, 0],
                    matrix,
                }],
            })
        }
    }

    struct WrongSpinfulFactorSystem;

    impl BasisSymmetryRepresentation<true, NoRMatrix> for WrongSpinfulFactorSystem {
        fn resolve(
            &self,
            context: BasisActionContext<'_, true, NoRMatrix>,
        ) -> std::result::Result<LocalizedBasisAction, crate::BasisRepresentationError> {
            Ok(LocalizedBasisAction {
                sectors: vec![CellShiftAction {
                    shift: [0, 0, 0],
                    matrix: Array2::eye(context.model.nsta()),
                }],
            })
        }
    }

    #[test]
    fn incomplete_orbital_shell_is_rejected_before_band_labelling() {
        let model = orbital_cubic::<false>(&[OrbProj::px, OrbProj::py]);
        let error = model.calculate_irrep(None).unwrap_err();
        assert!(matches!(error, TbError::IrrepBasisRepresentation { .. }));
    }

    #[test]
    fn inconsistent_local_actions_are_rejected_before_band_labelling() {
        let model = orbital_cubic::<true>(&[OrbProj::s]);
        let error = model
            .calculate_irrep_with_representation(&InvalidIdentityCorepresentation, None)
            .unwrap_err();
        assert!(matches!(error, TbError::IrrepBasisCorepresentation { .. }));
    }

    #[test]
    fn spinful_time_reversal_with_positive_square_is_rejected() {
        let model: Model<true, 3, NoRMatrix> = Model::new(
            array![[1.0, 0.1, 0.2], [0.2, 1.3, 0.1], [0.1, 0.3, 1.7]],
            array![[0.0, 0.0, 0.0]],
            Some(vec![Atom::with_orbitals(
                array![0.0, 0.0, 0.0],
                AtomType::H,
                [OrbitalId::new(0)],
            )]),
        )
        .unwrap();
        let error = model
            .calculate_irrep_with_representation(&WrongSpinfulFactorSystem, None)
            .unwrap_err();
        assert!(matches!(error, TbError::IrrepBasisCorepresentation { .. }));
        assert!(error.to_string().contains("factor-system phase"));
    }

    #[test]
    fn anisotropic_scalar_hopping_invalidates_all_target_labels() {
        let mut model = orbital_cubic::<false>(&[OrbProj::s]);
        model
            .set_hop(1.0, 0, 0, &array![1_isize, 0, 0], None)
            .unwrap();
        model
            .set_hop(2.0, 0, 0, &array![0_isize, 1, 0], None)
            .unwrap();
        model
            .set_hop(3.0, 0, 0, &array![0_isize, 0, 1], None)
            .unwrap();
        model.set_onsite(&array![1e12], None).unwrap();

        let report = model.calculate_irrep(None).unwrap();
        assert!(!report.target_hamiltonian_compatible);
        assert!(
            report
                .hamiltonian_operation_diagnostics
                .iter()
                .any(|diagnostic| !diagnostic.preserved)
        );
        assert!(
            report
                .high_symmetry_kpoints
                .iter()
                .flat_map(|point| &point.bands)
                .all(|band| band.label == "???"),
            "{report}"
        );
        assert!(
            report
                .high_symmetry_kpoints
                .iter()
                .flat_map(|point| &point.bands)
                .all(|band| band.max_subspace_leakage < 1e-12),
            "this regression must exercise the failure of a local leakage-only check"
        );
    }

    #[test]
    fn degeneracy_grouping_is_invariant_under_energy_origin_shifts() {
        let original = degeneracy_groups(&[0.0, 1.0, 2.0], 1e-7, 1e-9);
        let shifted = degeneracy_groups(&[1e12, 1e12 + 1.0, 1e12 + 2.0], 1e-7, 1e-9);
        assert_eq!(original, vec![(0, 1), (1, 2), (2, 3)]);
        assert_eq!(shifted, original);
    }

    #[test]
    fn nested_symmetry_tolerances_are_validated() {
        let model = orbital_cubic::<false>(&[OrbProj::s]);
        let mut options = IrrepCalculationOptions::default();
        options.symmetry.tolerances.hermiticity = f64::NAN;
        let error = model.calculate_irrep(Some(&options)).unwrap_err();
        assert!(matches!(
            error,
            TbError::InvalidHamiltonianSymmetryInput { .. }
        ));
    }

    #[test]
    fn point_operation_mapping_honors_strict_translation_tolerance() {
        let point = &p1_gamma_with_antiunitary_first(2);
        let mut prepared: Vec<_> = point
            .operations
            .iter()
            .map(|operation| PreparedOperation {
                operation: CrystalSymmetryOperation {
                    rotation: operation.rotation,
                    translation: operation.translation,
                    time_reversal: operation.time_reversal,
                },
                action: LocalizedBasisAction { sectors: vec![] }, // mapping uses only Seitz data
                data_rotation: operation.rotation,
                data_translation_modulo: operation.translation,
                data_translation_unreduced: operation.translation,
            })
            .collect();
        let mapped = map_point_operations(point, &prepared, 1e-12).unwrap();
        assert_eq!(mapped[0].setting_phase, None);
        assert_eq!(mapped[1].setting_phase, Some(Phase::ONE));
        prepared[1].data_translation_modulo[0] += 5e-9;
        prepared[1].data_translation_unreduced[0] += 5e-9;
        assert!(map_point_operations(point, &prepared, 1e-8).is_ok());
        assert!(map_point_operations(point, &prepared, 1e-12).is_err());
        prepared[1].data_translation_modulo = point.operations[1].translation;
        let mut third = magnetic_irrep_summary_by_uni(1).unwrap().kpoints.remove(0);
        third.coords = (1, 0, 0, 3);
        for shift in [1_i64, -1, (1 << 50) + 1, -(1 << 50) - 1] {
            prepared[1].data_translation_unreduced[0] = shift as f64;
            let mapped = map_point_operations(&third, &prepared, 1e-12).unwrap();
            assert_eq!(mapped[0].prepared_index, 1);
            assert_eq!(
                mapped[0].setting_phase,
                Some(Phase::from_turns(i128::from(shift % 3), 3).unwrap())
            );
        }
        prepared[1].data_translation_unreduced[0] = (1_u64 << 53) as f64;
        assert!(map_point_operations(&third, &prepared, 1e-12).is_err());
    }

    #[test]
    fn broken_cubic_hamiltonian_reports_unknown_then_projection_restores_labels() {
        let mut model = orbital_cubic::<false>(&[OrbProj::px, OrbProj::py, OrbProj::pz]);
        model.set_onsite(&array![0.0, 1.0, 2.0], None).unwrap();
        let target = model
            .magnetic_crystal_symmetry_from_atoms(
                &crate::crystal_symmetry::SymmetryParameters::default(),
            )
            .unwrap();

        let broken = model.calculate_irrep(None).unwrap();
        let gamma = broken
            .high_symmetry_kpoints
            .iter()
            .find(|point| point.label == "GM")
            .unwrap();
        assert!(gamma.bands.iter().any(|band| band.label == "???"));
        let broken_text = broken.format_irvsp();
        assert!(broken_text.contains("???"));
        assert!(broken_text.contains("Target-H covariance: BROKEN"));
        assert!(broken_text.contains("chi["));
        assert!(broken_text.contains("N/A (antiunitary)"));

        let symmetrized = model
            .symmetrize_hamiltonian(
                &target,
                &AtomicOrbitalBasis,
                &HamiltonianSymmetrizationParameters::default(),
            )
            .unwrap();
        let restored = symmetrized
            .calculate_irrep_for_group(&target, None)
            .unwrap();
        let gamma = restored
            .high_symmetry_kpoints
            .iter()
            .find(|point| point.label == "GM")
            .unwrap();
        assert!(gamma.bands.iter().all(IrrepBandReport::is_identified));
    }

    #[test]
    fn spinful_grey_group_uses_spinor_corepresentations() {
        let model = orbital_cubic::<true>(&[OrbProj::s]);
        let report = model.calculate_irrep(None).unwrap();
        let gamma = report
            .high_symmetry_kpoints
            .iter()
            .find(|point| point.label == "GM")
            .unwrap();
        assert_eq!(gamma.bands.len(), 1);
        assert_eq!(gamma.bands[0].band_end - gamma.bands[0].band_start + 1, 2);
        assert!(gamma.bands[0].is_identified(), "{report}");
        assert!(
            report
                .high_symmetry_kpoints
                .iter()
                .flat_map(|point| &point.bands)
                .all(IrrepBandReport::is_identified),
            "{report}"
        );
        assert!(
            gamma.bands[0]
                .characters
                .iter()
                .filter(|character| character.time_reversal)
                .all(|character| character.value.is_none())
        );
    }

    #[test]
    fn transformed_setting_and_parallel_collection_are_deterministic() {
        let model = permuted_orthorhombic_scalar_model();
        let serial_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let parallel_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let first = serial_pool
            .install(|| model.calculate_irrep_with_representation(&ScalarSiteBasis, None))
            .unwrap();
        let second = parallel_pool
            .install(|| model.calculate_irrep_with_representation(&ScalarSiteBasis, None))
            .unwrap();
        assert_eq!(first, second);
        assert!(first.high_symmetry_kpoints.len() > 1);
        assert!(
            first
                .high_symmetry_kpoints
                .iter()
                .flat_map(|point| &point.bands)
                .all(IrrepBandReport::is_identified),
            "{first}"
        );
    }

    #[test]
    fn magnetic_field_reidentifies_the_effective_target_group() {
        let model = orbital_cubic::<false>(&[OrbProj::s]);
        let full = model
            .magnetic_crystal_symmetry_from_atoms(
                &crate::crystal_symmetry::SymmetryParameters::default(),
            )
            .unwrap();
        let mut options = IrrepCalculationOptions::default();
        options
            .symmetry
            .structural_parameters
            .external_fields
            .magnetic = Some([0.0, 0.0, 1.0]);
        let report = model.calculate_irrep(Some(&options)).unwrap();
        assert_ne!(report.uni_number, full.uni_number);
        assert!(
            report
                .high_symmetry_kpoints
                .iter()
                .flat_map(|point| &point.bands)
                .all(IrrepBandReport::is_identified),
            "{report}"
        );

        let explicit = model
            .calculate_irrep_for_group(&full, Some(&options))
            .unwrap();
        assert_eq!(explicit.uni_number, report.uni_number);
        assert_eq!(explicit.bns_number, report.bns_number);
        assert_eq!(explicit.high_symmetry_kpoints, report.high_symmetry_kpoints);
    }

    #[test]
    fn explicit_target_none_preserves_its_precomputed_field_subset() {
        let model = orbital_cubic::<false>(&[OrbProj::s]);
        let mut parameters = crate::crystal_symmetry::SymmetryParameters::default();
        parameters.external_fields.magnetic = Some([1e-6, 0.0, 0.0]);
        parameters.field_tolerance = 1e-3;
        let target = model
            .magnetic_crystal_symmetry_from_atoms(&parameters)
            .unwrap();
        assert_eq!(
            target.field_preserving_operations.len(),
            target.operations.len()
        );

        let report = model.calculate_irrep_for_group(&target, None).unwrap();
        assert_eq!(report.uni_number, target.uni_number);
        assert_eq!(
            report.hamiltonian_operation_diagnostics.len(),
            target.field_preserving_operations.len()
        );
    }

    #[test]
    fn nonzero_origin_shift_preserves_database_character_phases() {
        let model = shifted_cubic_scalar_model();
        let report = model
            .calculate_irrep_with_representation(&ScalarSiteBasis, None)
            .unwrap();
        assert!(
            report
                .high_symmetry_kpoints
                .iter()
                .flat_map(|point| &point.bands)
                .all(IrrepBandReport::is_identified),
            "{report}"
        );
    }

    #[test]
    fn complex_little_group_characters_are_identified() {
        let model = binary_hexagonal_scalar_model::<false>();
        let report = model
            .calculate_irrep_with_representation(&ScalarSiteBasis, None)
            .unwrap();
        assert_eq!(report.uni_number, 1440);
        assert!(
            report
                .high_symmetry_kpoints
                .iter()
                .flat_map(|point| &point.bands)
                .all(IrrepBandReport::is_identified),
            "{report}"
        );
        assert!(
            report
                .high_symmetry_kpoints
                .iter()
                .flat_map(|point| &point.bands)
                .flat_map(|band| &band.characters)
                .filter_map(|character| character.value)
                .any(|value| value.im.abs() > 0.5),
            "the scalar regression must exercise a genuinely complex character"
        );
    }

    #[test]
    fn complex_spinor_little_group_characters_are_identified() {
        let model = binary_hexagonal_scalar_model::<true>();
        let report = model
            .calculate_irrep_with_representation(&ScalarSiteBasis, None)
            .unwrap();
        assert_eq!(report.uni_number, 1440);
        assert!(
            report
                .high_symmetry_kpoints
                .iter()
                .flat_map(|point| &point.bands)
                .all(IrrepBandReport::is_identified),
            "{report}"
        );
        assert!(
            report
                .high_symmetry_kpoints
                .iter()
                .flat_map(|point| &point.bands)
                .flat_map(|band| &band.characters)
                .filter_map(|character| character.value)
                .any(|value| value.im.abs() > 0.5),
            "the spinor regression must exercise a genuinely complex character"
        );
    }

    #[test]
    fn complex_zeeman_eigenstates_have_energy_resolved_rotation_characters() {
        // A monoclinic cell fixes the unique twofold axis to y. For a single
        // s orbital, H = delta sigma_y and U(C2y) = -i sigma_y, hence the
        // E = -delta/+delta bands have characters +i/-i respectively.
        // Conjugating the ket coefficients exchanges these two characters.
        let mut model = Model::<true, 3>::new(
            array![[1.0, 0.0, 0.0], [0.0, 1.3, 0.0], [0.2, 0.0, 1.7]],
            array![[0.0, 0.0, 0.0]],
            Some(vec![Atom::with_orbitals(
                array![0.0, 0.0, 0.0],
                AtomType::Fe,
                [OrbitalId::new(0)],
            )]),
        )
        .unwrap();
        model.atoms[0].set_magnetic_moment([0.0, 1.0, 0.0]).unwrap();
        model
            .set_onsite(&array![0.4], Some(crate::SpinDirection::Y))
            .unwrap();
        let h = model
            .hamiltonian(at(&array![0.0, 0.0, 0.0]), Gauge::Lattice)
            .unwrap();
        assert_eq!(h[[0, 1]], Complex64::new(0.0, -0.4));
        assert_eq!(h[[1, 0]], Complex64::new(0.0, 0.4));

        let report = model.calculate_irrep(None).unwrap();
        assert!(report.target_hamiltonian_compatible, "{report}");
        let gamma = report
            .high_symmetry_kpoints
            .iter()
            .find(|point| point.label == "GM")
            .unwrap();
        assert_eq!(gamma.bands.len(), 2);
        for (band, sign) in gamma.bands.iter().zip([-1.0, 1.0]) {
            assert_eq!(band.energies.len(), 1);
            assert!((band.energies[0] - sign * 0.4).abs() < 1e-12);
            let character = band
                .characters
                .iter()
                .find(|character| {
                    !character.time_reversal
                        && character.rotation == [[-1, 0, 0], [0, 1, 0], [0, 0, -1]]
                })
                .expect("the monoclinic Gamma little group contains C2y");
            assert!(
                (character.value.unwrap() - Complex64::new(0.0, -sign)).norm() < 1e-12,
                "E = {:?} has the wrong C2y character: {:?}",
                band.energies,
                character.value
            );
            assert!(band.is_identified(), "{report}");
        }
    }

    #[test]
    fn type_i_compound_summary_retains_r1r2_selected_arm_corep() {
        let summary = magnetic_irrep_summary_by_uni(667)
            .expect("UNI 667 strict summary must remain available");
        let point = summary
            .kpoints
            .iter()
            .find(|point| point.label == "R")
            .expect("SG 76 has an R point");
        let corep = point
            .coreps
            .iter()
            .find(|corep| {
                let labels = corep
                    .source_irreps
                    .iter()
                    .map(|source| source.ml)
                    .collect::<Vec<_>>();
                labels.contains(&"R1") && labels.contains(&"R2")
            })
            .expect("R1R2 selected-arm compound corep must not be dropped");
        assert_eq!(corep.dim, 2);
        let formal = prepare_formal_coreps::<false>(summary.unitary_sg, point).unwrap();
        assert!(
            formal
                .iter()
                .any(|candidate| candidate.label == corep.label)
        );
    }

    #[test]
    fn strict_summary_directly_supplies_complex_type_c_operation_columns() {
        let summary = magnetic_irrep_summary_by_uni(54)
            .expect("UNI 54 strict magnetic summary must remain available");
        let point = summary
            .kpoints
            .iter()
            .find(|point| point.label == "Y")
            .expect("UNI 54 has a Y point");
        let formal = prepare_formal_coreps::<true>(summary.unitary_sg, point)
            .expect("strict summary columns must be directly consumable");
        let type_c = point
            .rows()
            .filter(|entry| entry.wigner_type() == Some(CorepType::C))
            .map(|entry| entry.corep())
            .filter(|corep| corep.source_irreps.iter().all(|source| source.spinor))
            .collect::<Vec<_>>();
        assert!(
            !type_c.is_empty(),
            "UNI 54 Y must expose a complete spinor Type-C row"
        );
        for corep in type_c {
            let direct = formal
                .iter()
                .find(|candidate| candidate.label == corep.label)
                .expect("every strict Type-C row must reach the fitter");
            assert_eq!(direct.dimension, corep.dim);
            assert_eq!(direct.characters.len(), point.operations.len());
            assert!(
                direct
                    .characters
                    .iter()
                    .flatten()
                    .any(|character| character.im.abs() > 1.0),
                "the regression must exercise a genuinely complex Type-C character"
            );
            for (column, operation) in point.operations.iter().enumerate() {
                let character = direct.characters[column];
                assert_eq!(character.is_none(), operation.time_reversal);
                if !operation.time_reversal {
                    assert_eq!(character, corep.characters[column]);
                }
            }
        }
    }

    #[test]
    fn fourfold_screw_spinors_fit_as_one_distinct_pair() {
        for (uni, pair, screw_trace) in [
            (767, [2, 4], 2.),
            (775, [2, 4], 2.),
            (799, [3, 5], -2.),
            (807, [3, 5], -2.),
        ] {
            let summary = corep_summary(uni).unwrap();
            for k in ["Z", "T"] {
                let point = summary.kpoints.iter().find(|p| p.label == k).unwrap();
                let formal = prepare_formal_coreps::<true>(summary.unitary_sg, point).unwrap();
                assert_eq!(formal.len(), 3);
                let expected = pair.map(|n| format!("{k}{n}"));
                let row = point
                    .rows()
                    .find(|r| {
                        r.wigner_type() == Some(CorepType::C)
                            && r.corep()
                                .source_irreps
                                .iter()
                                .map(|s| s.ml)
                                .eq(expected.iter().map(String::as_str))
                    })
                    .unwrap();
                // The transverse C₂ traces cancel; the two axial eigenvalues coincide.
                let characters = point
                    .operations
                    .iter()
                    .map(|op| IrrepCharacter {
                        column: op.column,
                        rotation: op.rotation,
                        translation: op.translation,
                        time_reversal: op.time_reversal,
                        value: (!op.time_reversal).then(|| {
                            Complex64::from(match (op.rotation[2][2], op.rotation[0][0]) {
                                (-1, _) => 0.,
                                (1, 1) => 2.,
                                (1, -1) => screw_trace,
                                _ => panic!("unexpected SG 20 rotation"),
                            })
                        }),
                        subspace_leakage: 0.,
                        projected_unitarity_residual: 0.,
                    })
                    .collect::<Vec<_>>();
                let fit = fit_corepresentations(
                    &formal,
                    &characters,
                    2,
                    &IrrepCalculationOptions::default(),
                )
                .unwrap();
                assert!(
                    fit.diagnostics.is_empty(),
                    "UNI {uni} {k}: {:?}",
                    fit.diagnostics
                );
                assert_eq!(fit.label, row.corep().label);
            }
        }
    }

    fn p1_gamma_with_antiunitary_first(uni: usize) -> MagneticKPointSummary {
        use cryspglib::irrep::magnetic_summary::magnetic_irrep_summary_from_ops;

        let mut ops = cryspglib::SymmetryOps::from_magnetic_database(uni).unwrap();
        ops.operations.sort_by_key(|op| !op.time_reversal);
        magnetic_irrep_summary_from_ops(uni, &ops)
            .unwrap()
            .kpoints
            .into_iter()
            .find(|point| point.label == "GM")
            .unwrap()
    }

    #[test]
    fn strict_summary_keeps_defined_and_pending_antiunitary_slots() {
        for (uni, spinor, antiunitary) in [
            (
                2,
                false,
                MagneticCharacter::Antiunitary(Complex64::new(1.0, 0.0)),
            ),
            (
                2,
                true,
                MagneticCharacter::Antiunitary(Complex64::new(0.0, 0.0)),
            ),
            (3, false, MagneticCharacter::AntiunitaryPending),
        ] {
            let point = p1_gamma_with_antiunitary_first(uni);
            let row = point
                .coreps
                .iter()
                .position(|corep| corep.source_irreps[0].spinor == spinor)
                .unwrap();
            let source = &point.coreps[row];
            let mut cells = point.character_cells(row).unwrap();
            assert_eq!(cells.next().unwrap().character(), antiunitary);
            assert!(matches!(
                cells.next().unwrap().character(),
                MagneticCharacter::Unitary(_)
            ));
            let formal = if spinor {
                prepare_formal_coreps::<true>(1, &point)
            } else {
                prepare_formal_coreps::<false>(1, &point)
            }
            .unwrap();
            assert_eq!(formal.len(), 1);
            assert_eq!(formal[0].label, source.label);
            assert_eq!(formal[0].dimension, source.dim);
            assert_eq!(
                formal[0].characters,
                [None, Some(source.characters[1].unwrap())]
            );
        }
    }

    #[test]
    fn strict_summary_checks_only_selected_rows_and_reports_original_indices() {
        let mut point = p1_gamma_with_antiunitary_first(2);
        let spinor = point
            .coreps
            .iter()
            .find(|corep| corep.source_irreps[0].spinor)
            .unwrap()
            .clone();
        // Malformed rows with no source, the opposite spin, or mixed sources
        // must not be validated or renumber the selected row.
        let mut scalar = spinor.clone();
        scalar.source_irreps[0].spinor = false;
        scalar.characters.clear();
        let mut empty = scalar.clone();
        empty.source_irreps.clear();
        let mut mixed = spinor.clone();
        mixed.source_irreps.push(scalar.source_irreps[0].clone());
        mixed.dim = 0;
        point.coreps = vec![empty, scalar, mixed, spinor];
        let formal = prepare_formal_coreps::<true>(1, &point).unwrap();
        assert_eq!(formal.len(), 1);
        assert_eq!(formal[0].label, point.coreps[3].label);

        let error = |point: &MagneticKPointSummary| {
            let Err(TbError::IrrepCalculation { message }) =
                prepare_formal_coreps::<true>(1, point)
            else {
                panic!("expected a formal corep error");
            };
            assert!(message.contains(&format!("SG 1 k-point GM corep {}", point.coreps[3].label)));
            assert!(message.contains("row 3"), "{message}");
            message
        };
        let mut bad = point.clone();
        bad.coreps[3].dim = 0;
        bad.coreps[3].characters.clear();
        assert!(error(&bad).contains("zero-dimensional"));
        bad.coreps[3].dim = point.coreps[3].dim;
        assert!(error(&bad).contains("0 characters"));

        let mut bad = point.clone();
        bad.coreps[3].characters[1] = None;
        assert!(error(&bad).contains("column 1"));
        bad.coreps[3].characters[0] = Some(Complex64::new(0.0, f64::NAN));
        assert!(error(&bad).contains("column 0"));
        let mut bad = point.clone();
        bad.operations[1].magnetic_operation_index = point.operations[0].magnetic_operation_index;
        assert!(error(&bad).contains("column 1"));
        let mut bad = point.clone();
        bad.coreps[3].timerev[0] = false;
        assert!(error(&bad).contains("column 0"));

        point.operations.clear();
        point.little_group_order = 0;
        point.unitary_order = 0;
        point.antiunitary_order = 0;
        point.coreps[3].characters.clear();
        point.coreps[3].timerev.clear();
        let formal = prepare_formal_coreps::<true>(1, &point).unwrap();
        assert_eq!(formal.len(), 1);
        assert!(formal[0].characters.is_empty());
    }

    #[test]
    fn strict_summary_directly_supplies_compound_complex_type_c_row() {
        let summary = magnetic_irrep_summary_by_uni(340)
            .expect("UNI 340 strict summary must retain compound provenance");
        let point = summary
            .kpoints
            .iter()
            .find(|point| point.label == "W")
            .expect("UNI 340 must expose its W point");
        let formal = prepare_formal_coreps::<false>(summary.unitary_sg, point)
            .expect("compound strict rows must be directly consumable");
        let corep = formal
            .iter()
            .find(|corep| corep.label.contains("W1") && corep.label.contains("W2"))
            .expect("missing W1/W2 compound branch");
        assert_eq!(corep.dimension, 2);
        assert_eq!(corep.characters.len(), point.operations.len());
        assert!(
            corep
                .characters
                .iter()
                .flatten()
                .any(|character| character.im.abs() > 1.0)
        );
        for (character, operation) in corep.characters.iter().zip(&point.operations) {
            assert_eq!(character.is_none(), operation.time_reversal);
        }
    }

    #[test]
    #[ignore = "exhaustive strict complex-summary acceptance census"]
    fn exhaustive_strict_complex_summary_acceptance_census() {
        let mut summaries = 0usize;
        let mut points = 0usize;
        let mut formal_coreps = 0usize;
        for uni in 1..=1651 {
            let summary = magnetic_irrep_summary_by_uni(uni)
                .unwrap_or_else(|error| panic!("UNI {uni} strict summary failed: {error:?}"));
            summaries += 1;
            for point in &summary.kpoints {
                points += 1;
                for spinor in [false, true] {
                    let result = if spinor {
                        prepare_formal_coreps::<true>(summary.unitary_sg, point)
                    } else {
                        prepare_formal_coreps::<false>(summary.unitary_sg, point)
                    };
                    let coreps = result.unwrap_or_else(|error| {
                        panic!(
                            "UNI {uni} SG {} k-point {} SPIN={spinor} typed mapping failed: {error:?}",
                            summary.unitary_sg, point.label
                        )
                    });
                    // Check each fitted row against the original strict table,
                    // not just the number of coreps accepted in each spin sector.
                    let mut fitted = coreps.iter();
                    for (row, entry) in point.rows().enumerate() {
                        let source = &point.coreps[row];
                        let first = source.source_irreps.first().unwrap_or_else(|| {
                            panic!("UNI {uni} k-point {} row {row} has no source", point.label)
                        });
                        if first.spinor != spinor {
                            continue;
                        }
                        assert!(
                            source
                                .source_irreps
                                .iter()
                                .all(|irrep| irrep.spinor == spinor)
                        );
                        let formal = fitted.next().expect("missing formal corep");
                        assert_eq!(formal.label, source.label);
                        assert_eq!(formal.dimension, source.dim);
                        if let Some(kind) = entry.wigner_type() {
                            let expected = match kind {
                                CorepType::A => 1.0,
                                CorepType::B => 4.0,
                                CorepType::C => 2.0,
                            };
                            let norm = formal
                                .characters
                                .iter()
                                .flatten()
                                .map(|z| z.norm_sqr())
                                .sum::<f64>()
                                / point.unitary_order as f64;
                            assert!(
                                (norm - expected).abs() < 1e-8,
                                "UNI {uni} {} {} {kind:?}: restriction norm {norm}, expected {expected}",
                                point.label,
                                formal.label
                            );
                        }
                        let cells = point.character_cells(row).unwrap();
                        assert_eq!(formal.characters.len(), cells.len());
                        for (column, cell) in cells.enumerate() {
                            let expected = if cell.operation().time_reversal {
                                None
                            } else {
                                Some(source.characters[column].expect("missing unitary character"))
                            };
                            assert_eq!(
                                formal.characters[column], expected,
                                "UNI {uni} k-point {} row {row} column {column}",
                                point.label
                            );
                        }
                    }
                    assert!(fitted.next().is_none(), "unexpected extra formal corep");
                    formal_coreps += coreps.len();
                }
            }
        }
        println!(
            "strict complex summary acceptance census: summaries={summaries}, points={points}, coreps={formal_coreps}"
        );
        assert_eq!(summaries, 1651);
        assert_eq!(points, 10390);
        assert_eq!(formal_coreps, 52_785);
    }

    #[test]
    #[ignore = "exhaustive strict-summary complex/pending column census"]
    fn exhaustive_strict_summary_column_semantics_census() {
        let mut points = 0usize;
        let mut complex_unitary = 0usize;
        let mut pending_antiunitary = 0usize;
        let mut defined_antiunitary = 0usize;

        for uni in 1..=1651 {
            let summary = magnetic_irrep_summary_by_uni(uni)
                .unwrap_or_else(|error| panic!("UNI {uni} strict summary failed: {error:?}"));
            for point in &summary.kpoints {
                points += 1;
                for (row, corep) in point.coreps.iter().enumerate() {
                    assert_eq!(corep.characters.len(), point.operations.len());
                    assert_eq!(corep.timerev.len(), point.operations.len());
                    let cells = point.character_cells(row).unwrap_or_else(|error| {
                        panic!(
                            "UNI {uni} k-point {} corep {}: {error}",
                            point.label, corep.label
                        )
                    });
                    assert_eq!(cells.len(), point.operations.len());
                    for (column, cell) in cells.enumerate() {
                        let operation = &point.operations[column];
                        assert!(std::ptr::eq(cell.operation(), operation));
                        assert_eq!(operation.column, column);
                        assert_eq!(corep.timerev[column], operation.time_reversal);
                        let expected = match (corep.characters[column], operation.time_reversal) {
                            (Some(value), false) => {
                                assert!(value.re.is_finite() && value.im.is_finite());
                                complex_unitary += usize::from(value.im != 0.0);
                                MagneticCharacter::Unitary(value)
                            }
                            (Some(value), true) => {
                                assert!(value.re.is_finite() && value.im.is_finite());
                                defined_antiunitary += 1;
                                MagneticCharacter::Antiunitary(value)
                            }
                            (None, true) => {
                                pending_antiunitary += 1;
                                MagneticCharacter::AntiunitaryPending
                            }
                            (None, false) => panic!(
                                "UNI {uni} k-point {} corep {} has an undefined unitary column",
                                point.label, corep.label
                            ),
                        };
                        assert_eq!(
                            cell.character(),
                            expected,
                            "UNI {uni} k-point {} row {row} column {column}",
                            point.label
                        );
                    }
                }
            }
        }
        println!(
            "strict summary column census: points={points} complex_unitary={complex_unitary} pending_antiunitary={pending_antiunitary} defined_antiunitary={defined_antiunitary}"
        );
        assert_eq!(points, 10390);
        assert!(complex_unitary > 0);
        assert!(pending_antiunitary > 0);
        assert!(defined_antiunitary > 0);
    }

    #[test]
    fn sg199_compound_source_is_no_longer_an_upstream_blocker() {
        let summary = magnetic_irrep_summary_by_uni(1515)
            .expect("UNI 1515 strict summary must retain classified compound branches");
        let source_labels = summary
            .kpoints
            .iter()
            .flat_map(|point| &point.coreps)
            .flat_map(|corep| &corep.source_irreps)
            .map(|source| source.ml)
            .collect::<Vec<_>>();
        assert!(source_labels.contains(&"GM2"));
        assert!(source_labels.contains(&"GM3"));
    }

    #[test]
    fn sg220_strict_summary_is_directly_consumable() {
        let summary = magnetic_irrep_summary_by_uni(1592)
            .expect("UNI 1592 strict summary must contain every formal row");
        let mut formal = 0usize;
        for point in &summary.kpoints {
            formal += prepare_formal_coreps::<false>(summary.unitary_sg, point)
                .expect("scalar strict rows must be consumable")
                .len();
            formal += prepare_formal_coreps::<true>(summary.unitary_sg, point)
                .expect("spin strict rows must be consumable")
                .len();
        }
        assert!(formal > 0);
    }
}
