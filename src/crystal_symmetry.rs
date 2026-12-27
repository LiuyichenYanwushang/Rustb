//! Optional crystallographic-symmetry services backed by `cryspglib`.
//!
//! Enable the Cargo feature `cryspglib` to make this module available. The
//! adapter analyzes atomic sites, not Wannier/orbital centers. Structure
//! symmetry and tight-binding Hamiltonian symmetry are deliberately separate:
//! the results here do not assert that `H(k)` transforms under every detected
//! operation.
//!
//! # Examples
//!
//! ```no_run
//! use ndarray::{array, Array2};
//! use Rustb::{Atom, AtomType, ExternalFields, Model, OrbitalId, Result, SymmetryParameters};
//!
//! # fn main() -> Result<()> {
//! let atoms = vec![Atom::with_orbitals(
//!     array![0.0, 0.0, 0.0],
//!     AtomType::Si,
//!     [OrbitalId::new(0)],
//! )];
//! let mut model = Model::<false, 3>::new(
//!     Array2::eye(3),
//!     array![[0.0, 0.0, 0.0]],
//!     Some(atoms),
//! )?;
//!
//! // Structural group, high-symmetry points and character tables.
//! let symmetry = model.crystal_symmetry(&SymmetryParameters::default())?;
//! let points = symmetry.high_symmetry_kpoints()?;
//! let table = symmetry.structured_character_table_at("GM")?;
//! let group_ops = symmetry.data_hall_operations()?;
//! assert!(!points.is_empty() && !table.columns().is_empty() && !group_ops.is_empty());
//! for row in table.rows() {
//!     for (operation, character) in row.entries() {
//!         // None denotes a missing entry, not a zero character.
//!         println!("{operation:?}: {character:?}");
//!     }
//! }
//!
//! // Uniform E/B fields already encoded in H are per-analysis context.
//! let fields = SymmetryParameters {
//!     external_fields: ExternalFields {
//!         electric: None,
//!         magnetic: Some([0.0, 0.0, 1.0]),
//!     },
//!     ..Default::default()
//! };
//! let effective = model.crystal_symmetry(&fields)?;
//! assert!(
//!     effective.field_preserving_operations.len() <= effective.operations.len()
//! );
//!
//! // Optional Atom moments drive magnetic-group detection and mesh reduction.
//! model.atoms[0].set_magnetic_moment([0.0, 0.0, 1.0])?;
//! let magnetic =
//!     model.magnetic_crystal_symmetry_from_atoms(&SymmetryParameters::default())?;
//! let mesh = model.magnetic_irreducible_kmesh_from_atoms(
//!     [8, 8, 8],
//!     &SymmetryParameters::default(),
//! )?;
//! assert!((mesh.weights.sum() - 1.0).abs() < 1e-12);
//! assert_eq!(
//!     magnetic.operations.len(),
//!     magnetic.field_preserving_operations.len()
//! );
//! # Ok(())
//! # }
//! ```

use crate::error::{Result, TbError};

use crate::model::{Model, RMatrixData};
use cryspglib::coordinates::{DataHall, InputCell, KPoint, StandardCell, Transform};
use cryspglib::irrep::LabelConvention;
use cryspglib::irrep::magnetic_summary::{
    MagneticCharacterTableColumns, format_magnetic_character_table_with_columns,
    magnetic_irrep_summary_by_uni,
};
use cryspglib::irrep::query::{CharacterTable, character_table};
use cryspglib::irrep::setting::{DataHallError, DataHallSetting};
use cryspglib::irrep::types::KVector;
use cryspglib::spin_group::{
    CoplanarSpinGroup, CoplanarSpinSpaceGroup, SpinTolerances, detect_coplanar_spin_group,
    detect_coplanar_spin_space_group,
};
use ndarray::{Array1, Array2};
use ndarray_linalg::Determinant;
use std::collections::BTreeMap;

/// Numerical parameters for crystallographic symmetry analysis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SymmetryParameters {
    /// Cartesian position tolerance.
    pub symprec: f64,
    /// Angular tolerance in radians. A negative value requests automatic
    /// tolerance selection in cryspglib.
    pub angle_tolerance: f64,
    /// Optional uniform external fields used to determine the surviving
    /// symmetry-operation subset.
    pub external_fields: ExternalFields,
    /// Relative/absolute comparison tolerance for transformed field vectors.
    pub field_tolerance: f64,
}

impl Default for SymmetryParameters {
    fn default() -> Self {
        Self {
            symprec: 1e-5,
            angle_tolerance: -1.0,
            external_fields: ExternalFields::default(),
            field_tolerance: 1e-10,
        }
    }
}

impl SymmetryParameters {
    pub(crate) fn validate(&self) -> Result<()> {
        if !self.symprec.is_finite() || self.symprec <= 0.0 {
            return Err(TbError::InvalidCrystalSymmetryInput {
                parameter: "symprec",
                message: "must be finite and positive".to_string(),
            });
        }
        if !self.angle_tolerance.is_finite() {
            return Err(TbError::InvalidCrystalSymmetryInput {
                parameter: "angle_tolerance",
                message: "must be finite".to_string(),
            });
        }
        if !self.field_tolerance.is_finite() || self.field_tolerance <= 0.0 {
            return Err(TbError::InvalidCrystalSymmetryInput {
                parameter: "field_tolerance",
                message: "must be finite and positive".to_string(),
            });
        }
        for (name, field) in [
            ("electric_field", self.external_fields.electric),
            ("magnetic_field", self.external_fields.magnetic),
        ] {
            if field.is_some_and(|vector| vector.iter().any(|value| !value.is_finite())) {
                return Err(TbError::InvalidCrystalSymmetryInput {
                    parameter: name,
                    message: "all Cartesian components must be finite".to_string(),
                });
            }
        }
        Ok(())
    }
}

/// Optional uniform Cartesian fields present during symmetry analysis.
///
/// An electric field is a time-even polar vector. A magnetic field is a
/// time-odd axial vector. `None` means that field is absent.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ExternalFields {
    pub electric: Option<[f64; 3]>,
    pub magnetic: Option<[f64; 3]>,
}

/// One crystallographic Seitz operation `{R|t}`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrystalSymmetryOperation {
    /// Integer fractional-coordinate rotation.
    pub rotation: [[i32; 3]; 3],
    /// Fractional translation in the basis specified by the returning API.
    pub translation: [f64; 3],
    /// Whether the operation is anti-unitary.
    pub time_reversal: bool,
}

/// Rustb-owned result of non-magnetic crystallographic analysis.
///
/// Obtain this from [`Model::crystal_symmetry`]. Database queries use the
/// detected setting, frame and field reduction, not caller-supplied metadata.
/// Re-analyze the model rather than editing the result to change the setting.
#[derive(Debug, Clone)]
pub struct CrystalSymmetryDataset {
    pub spacegroup_number: usize,
    pub hall_number: usize,
    pub international_symbol: String,
    pub hall_symbol: String,
    pub choice: String,
    pub pointgroup_symbol: String,
    /// Coordinate transform `x_standard = P x_input + p`.
    pub transformation_matrix: Array2<f64>,
    pub origin_shift: [f64; 3],
    /// Structural operations expressed in the original model's fractional
    /// basis.
    pub operations: Vec<CrystalSymmetryOperation>,
    /// Operations from `operations` that also preserve the selected external
    /// electric and magnetic fields.
    pub field_preserving_operations: Vec<CrystalSymmetryOperation>,
    pub external_fields: ExternalFields,
    pub wyckoff_letters: Vec<char>,
    pub site_symmetry_symbols: Vec<String>,
    pub equivalent_atoms: Vec<usize>,
    pub crystallographic_orbits: Vec<usize>,
    /// Input-cell atom index mapped to its primitive-cell representative, or
    /// `None` when no primitive atom corresponds to that input atom.
    pub mapping_to_primitive: Vec<Option<usize>>,
    /// Standard lattice in Rustb's row-vector convention.
    pub standard_lattice: Array2<f64>,
    pub standard_positions: Array2<f64>,
    pub standard_types: Vec<i32>,
    /// Primitive lattice in Rustb's row-vector convention.
    pub primitive_lattice: Array2<f64>,
    database: DatabaseContext,
}

// Capture only the inputs to database queries, not another copy of the operations.
// A setting mismatch must not prevent structural analysis or field reduction.
#[derive(Debug, Clone)]
struct DatabaseContext {
    setting: std::result::Result<DataHallSetting, DataHallError>,
    transformation_matrix: [[f64; 3]; 3],
    origin_shift: [f64; 3],
    external_fields: ExternalFields,
    structural_operations: usize,
    reduced_to: Option<usize>,
}

/// A high-symmetry reciprocal-space record.
///
/// A database coordinate cannot be passed off as a model coordinate:
///
/// ```compile_fail,E0308
/// fn wrong(mut point: Rustb::HighSymmetryKPoint) {
///     point.model_coordinate = point.canonical_coordinate;
/// }
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct HighSymmetryKPoint {
    pub label: String,
    /// Coordinate in cryspglib's irrep data-Hall reciprocal basis.
    pub canonical_coordinate: KPoint<DataHall>,
    /// Coordinate transformed to the original Rustb reciprocal basis.
    pub model_coordinate: KPoint<InputCell>,
    /// `false` identifies a line/plane representative rather than an isolated
    /// high-symmetry point.
    pub is_point: bool,
}

impl CrystalSymmetryDataset {
    fn checked_data_hall(&self) -> Result<DataHallSetting> {
        let source = &self.database;
        if let Some(effective_operations) = source.reduced_to {
            return Err(TbError::FieldReducedSymmetryData {
                structural_operations: source.structural_operations,
                effective_operations,
            });
        }
        let setting = source.setting.map_err(|error| match error {
            DataHallError::Mismatch {
                detected, required, ..
            } => TbError::UnsupportedHighSymmetrySetting {
                detected_hall: detected.get(),
                data_hall: required.get(),
            },
            DataHallError::Missing { .. } => TbError::InvalidCrystalSymmetryInput {
                parameter: "spacegroup_number",
                message: error.to_string(),
            },
            DataHallError::InvalidIdentifier(_) => TbError::InvalidCrystalSymmetryInput {
                parameter: "crystal_symmetry_dataset",
                message: error.to_string(),
            },
        })?;
        if self.spacegroup_number != setting.group().get() {
            return Err(TbError::InvalidCrystalSymmetryInput {
                parameter: "spacegroup_number",
                message: format!("the detected space group was {}", setting.group()),
            });
        }
        if self.hall_number != setting.hall().get() {
            return Err(TbError::UnsupportedHighSymmetrySetting {
                detected_hall: self.hall_number,
                data_hall: setting.hall().get(),
            });
        }
        if self.external_fields != source.external_fields
            || self.operations.len() != source.structural_operations
            || self.field_preserving_operations != self.operations
            || self.origin_shift != source.origin_shift
            || self.transformation_matrix.dim() != (3, 3)
            || !self
                .transformation_matrix
                .iter()
                .eq(source.transformation_matrix.iter().flatten())
        {
            return Err(TbError::InvalidCrystalSymmetryInput {
                parameter: "crystal_symmetry_dataset",
                message:
                    "inconsistent operations, fields or coordinate transform; re-analyze the model"
                        .to_string(),
            });
        }
        Ok(setting)
    }

    /// Return high-symmetry records in both canonical and original model bases.
    ///
    /// cryspglib's irrep tables use one fixed data-Hall setting per space
    /// group. Until a unique general setting transform is available, a
    /// different detected Hall setting is rejected instead of returning
    /// silently incorrect coordinates.
    /// For `x_standard = P x_input + p`, the reciprocal pullback is
    /// `k_input = P^T k_standard`; no origin shift or wrapping is applied.
    pub fn high_symmetry_kpoints(&self) -> Result<Vec<HighSymmetryKPoint>> {
        let setting = self.checked_data_hall()?;
        let transform = Transform::<InputCell, StandardCell>::try_new(
            self.database.transformation_matrix,
            self.database.origin_shift,
        )
        .map_err(|error| TbError::InvalidCrystalSymmetryInput {
            parameter: "transformation_matrix",
            message: error.to_string(),
        })?;
        setting
            .kpoints(LabelConvention::Cdml)
            .iter()
            .map(|point| {
                let (kx, ky, kz, denominator) = point.coords;
                if denominator <= 0 {
                    return Err(TbError::InvalidCrystalSymmetryInput {
                        parameter: "high_symmetry_coordinate",
                        message: format!(
                            "k-point {} has a non-positive denominator",
                            point.labels.cdml
                        ),
                    });
                }
                let coordinate_error = |error: cryspglib::coordinates::FrameError| {
                    TbError::InvalidCrystalSymmetryInput {
                        parameter: "high_symmetry_coordinate",
                        message: format!("k-point {}: {error}", point.labels.cdml),
                    }
                };
                let canonical = KPoint::<DataHall>::try_new(
                    [kx, ky, kz].map(|v| f64::from(v) / f64::from(denominator)),
                )
                .map_err(coordinate_error)?;
                let model = transform
                    .pullback_k(setting.to_standard_k(canonical))
                    .map_err(coordinate_error)?;
                let record =
                    point
                        .records()
                        .next()
                        .ok_or_else(|| TbError::InvalidCrystalSymmetryInput {
                            parameter: "high_symmetry_coordinate",
                            message: format!("k-point {} has no irrep records", point.labels.cdml),
                        })?;
                Ok(HighSymmetryKPoint {
                    label: point.labels.cdml.to_string(),
                    canonical_coordinate: canonical,
                    model_coordinate: model,
                    is_point: record.is_point(),
                })
            })
            .collect()
    }

    /// Return the operation-aligned character table at a unique CDML label.
    ///
    /// The table owns its ordered data-Hall Seitz columns. Each row's
    /// `entries()` pairs those operations with optional characters; a missing
    /// value is not zero. The columns are not the full space group returned
    /// by [`Self::data_hall_operations`] or model-basis [`Self::operations`].
    pub fn structured_character_table_at(&self, label: &str) -> Result<CharacterTable> {
        let setting = self.checked_data_hall()?;
        let sg = setting.group();
        let mut matches = setting
            .kpoints(LabelConvention::Cdml)
            .iter()
            .filter(|point| point.labels.cdml == label);
        let point = matches
            .next()
            .ok_or_else(|| TbError::InvalidCrystalSymmetryInput {
                parameter: "kpoint_label",
                message: format!("space group {sg} has no label {label}"),
            })?;
        if matches.next().is_some() {
            return Err(TbError::InvalidCrystalSymmetryInput {
                parameter: "kpoint_label",
                message: format!("label {label} is not unique; select by coordinates"),
            });
        }
        let (kx, ky, kz, kd) = point.coords;
        character_table(sg, KVector::new([kx, ky, kz], kd)).map_err(|error| {
            TbError::InvalidCrystalSymmetryInput {
                parameter: "character_table",
                message: error.to_string(),
            }
        })
    }

    /// Render [`Self::structured_character_table_at`] as a text table.
    pub fn character_table_at(&self, label: &str) -> Result<String> {
        Ok(self.structured_character_table_at(label)?.to_string())
    }

    /// Full space-group operations in the verified irrep data-Hall setting.
    ///
    /// These are not the k-dependent columns of [`Self::structured_character_table_at`]:
    /// ordering, count and translation representatives may differ. Do not zip
    /// them with the table or with [`Self::operations`] in the model basis.
    pub fn data_hall_operations(&self) -> Result<Vec<CrystalSymmetryOperation>> {
        Ok(self
            .checked_data_hall()?
            .operations()?
            .iter()
            .copied()
            .map(convert_operation)
            .collect())
    }
}

/// Rustb-owned magnetic-space-group analysis.
#[derive(Debug, Clone)]
pub struct MagneticCrystalSymmetry {
    /// Number of the nonmagnetic structural parent detected before applying
    /// site moments. This is not necessarily the family-space-group number of
    /// the identified MSG; for example a Type-IV magnetic subgroup can have a
    /// lower family space group.
    pub spacegroup_number: usize,
    pub international_symbol: String,
    /// Hall setting of the nonmagnetic structural parent, retained as
    /// coordinate-setting provenance.
    pub hall_number: usize,
    pub hall_symbol: String,
    pub uni_number: usize,
    pub magnetic_type: MagneticGroupType,
    pub bns_number: String,
    pub og_number: String,
    pub operations: Vec<CrystalSymmetryOperation>,
    pub field_preserving_operations: Vec<CrystalSymmetryOperation>,
    pub external_fields: ExternalFields,
}

/// Magnetic-space-group type without exposing cryspglib's pre-1.0 enum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MagneticGroupType {
    NonMagnetic,
    Ordinary,
    Grey,
    BlackWhite,
    AntiTranslation,
}

/// Column grouping for magnetic character tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MagneticTableColumns {
    Operations,
    ConjugacyClasses,
}

impl MagneticCrystalSymmetry {
    fn ensure_database_symmetry_is_effective(&self) -> Result<()> {
        if self.field_preserving_operations.len() != self.operations.len() {
            return Err(TbError::FieldReducedSymmetryData {
                structural_operations: self.operations.len(),
                effective_operations: self.field_preserving_operations.len(),
            });
        }
        Ok(())
    }

    /// Canonical fixed-k magnetic corep labels and coordinates.
    ///
    /// The returned coordinates are in the **canonical database frame**
    /// (cryspglib's fixed data-Hall setting), not in the original model's
    /// reciprocal basis.  The structural
    /// [`CrystalSymmetryDataset::high_symmetry_kpoints`] additionally returns
    /// model-basis coordinates; this magnetic API does not yet, so transform
    /// the coordinates explicitly when the model setting differs from the
    /// database setting.
    pub fn high_symmetry_kpoints(&self) -> Result<Vec<(String, [f64; 3])>> {
        self.ensure_database_symmetry_is_effective()?;
        let summary = self.corep_summary()?;
        summary
            .kpoints
            .iter()
            .map(|point| {
                let (kx, ky, kz, kd) = point.coords;
                let d = kd as f64;
                if d == 0.0 {
                    return Err(TbError::MagneticIrrepAnalysis {
                        uni: self.uni_number,
                        message: format!(
                            "k point '{}' has a zero coordinate denominator in the database",
                            point.label
                        ),
                    });
                }
                Ok((
                    point.label.clone(),
                    [kx as f64 / d, ky as f64 / d, kz as f64 / d],
                ))
            })
            .collect()
    }

    /// Formal magnetic character table at a selected fixed-k label.
    pub fn character_table_at(&self, label: &str, columns: MagneticTableColumns) -> Result<String> {
        self.ensure_database_symmetry_is_effective()?;
        let summary = self.corep_summary()?;
        let mut matches = summary.kpoints.iter().filter(|point| point.label == label);
        let point = matches
            .next()
            .ok_or_else(|| TbError::InvalidCrystalSymmetryInput {
                parameter: "magnetic_kpoint_label",
                message: format!("UNI {} has no label {label}", self.uni_number),
            })?;
        if matches.next().is_some() {
            return Err(TbError::InvalidCrystalSymmetryInput {
                parameter: "magnetic_kpoint_label",
                message: format!("label {label} is not unique"),
            });
        }
        let columns = match columns {
            MagneticTableColumns::Operations => MagneticCharacterTableColumns::Operations,
            MagneticTableColumns::ConjugacyClasses => {
                MagneticCharacterTableColumns::ConjugacyClasses
            }
        };
        Ok(format_magnetic_character_table_with_columns(point, columns))
    }

    fn corep_summary(&self) -> Result<cryspglib::irrep::magnetic_summary::MagneticIrrepSummary> {
        if self.uni_number == 0 {
            return Err(TbError::MagneticIrrepAnalysis {
                uni: 0,
                message: "the detected structure is non-magnetic".to_string(),
            });
        }
        magnetic_irrep_summary_by_uni(self.uni_number).map_err(|error| {
            TbError::MagneticIrrepAnalysis {
                uni: self.uni_number,
                message: format!("{error:?}"),
            }
        })
    }
}

/// Symmetry-reduced reciprocal mesh with explicit multiplicities and weights.
#[derive(Debug, Clone)]
pub struct IrreducibleKMesh {
    /// Irreducible fractional reciprocal coordinates in `[0, 1)`.
    pub kpoints: Array2<f64>,
    /// Number of full-grid points represented by each row of `kpoints`.
    pub multiplicities: Array1<usize>,
    /// Multiplicities normalized by the full grid size.
    pub weights: Array1<f64>,
    /// cryspglib full-grid index to compact irreducible row.
    pub full_to_irreducible: Array1<usize>,
    /// Rustb [`crate::gen_kmesh`] row index to the compact irreducible row.
    ///
    /// This is the `gen_kmesh`-ordered counterpart of
    /// [`Self::full_to_irreducible`]: the two arrays hold the same values but
    /// under different full-grid row orderings (Rustb's `x`-major order versus
    /// cryspglib's `z`-major order). The mesh is always Gamma-centered,
    /// matching [`crate::gen_kmesh`], so this field and [`Self::kpoints`]
    /// always describe the same mesh.
    pub rustb_full_to_irreducible: Array1<usize>,
    /// cryspglib full-grid addresses. Their linear order is not Rustb's
    /// `gen_kmesh` order.
    pub full_grid_addresses: Array2<i32>,
}

/// Structure-level symmetry services for a three-dimensional Rustb model.
impl<const SPIN: bool, R: RMatrixData> Model<SPIN, 3, R> {
    /// Detect structural symmetry from the atomic sites and report which
    /// operations preserve the specified external fields.
    pub fn crystal_symmetry(
        &self,
        parameters: &SymmetryParameters,
    ) -> Result<CrystalSymmetryDataset> {
        parameters.validate()?;
        let crystal = model_crystal(self, None)?;
        let dataset = crystal
            .analyze()
            .symprec(parameters.symprec)
            .angle_tolerance(parameters.angle_tolerance)
            .dataset()?;
        // Filter the very same detected operations, without a second analysis.
        let effective_operations = dataset.symmetry_ops().preserving_fields(
            &crystal.lattice(),
            cryspglib_fields(parameters.external_fields),
            parameters.field_tolerance,
        )?;
        convert_dataset(dataset, effective_operations, parameters.external_fields)
    }

    /// Detect a coplanar spin group from the Cartesian moments stored on [`crate::Atom`].
    ///
    /// The moments must span a common plane. Use
    /// [`detect_coplanar_spin_group`] directly when a different moment array or
    /// a prebuilt `cryspglib::Crystal` is desired. This is the spin-group
    /// counterpart of [`Self::magnetic_crystal_symmetry_from_atoms`].
    pub fn coplanar_spin_group_from_atoms(
        &self,
        tolerances: SpinTolerances,
    ) -> Result<CoplanarSpinGroup> {
        let moments = atom_magnetic_moments(self)?;
        self.coplanar_spin_group(&moments, tolerances)
    }

    /// Detect a coplanar spin group from a temporary per-call moment override.
    pub fn coplanar_spin_group(
        &self,
        moments: &[[f64; 3]],
        tolerances: SpinTolerances,
    ) -> Result<CoplanarSpinGroup> {
        if moments.len() != self.natom() {
            return Err(TbError::InvalidCrystalSymmetryInput {
                parameter: "moments",
                message: format!("expected {}, found {}", self.natom(), moments.len()),
            });
        }
        if !moments.iter().flatten().all(|value| value.is_finite()) {
            return Err(TbError::InvalidCrystalSymmetryInput {
                parameter: "moments",
                message: "all moment components must be finite".to_string(),
            });
        }
        let crystal = model_crystal(self, Some(moments))?;
        Ok(detect_coplanar_spin_group(&crystal, moments, tolerances)?)
    }

    /// Detect a coplanar spin-space group from the Cartesian moments stored on
    /// [`crate::Atom`].
    ///
    /// The result carries the full finite group as well as its spatial
    /// space-group projection, finite spin point group, and pairing maps. Its
    /// [`finite_group`](cryspglib::spin_group::CoplanarSpinSpaceGroup::finite_group)
    /// (or the whole value) can be passed to
    /// [`Self::symmetrize_hamiltonian`] for forced projection.
    pub fn coplanar_spin_space_group_from_atoms(
        &self,
        tolerances: SpinTolerances,
    ) -> Result<CoplanarSpinSpaceGroup> {
        let moments = atom_magnetic_moments(self)?;
        self.coplanar_spin_space_group(&moments, tolerances)
    }

    /// Detect a coplanar spin-space group from a temporary per-call moment
    /// override.
    pub fn coplanar_spin_space_group(
        &self,
        moments: &[[f64; 3]],
        tolerances: SpinTolerances,
    ) -> Result<CoplanarSpinSpaceGroup> {
        if moments.len() != self.natom() {
            return Err(TbError::InvalidCrystalSymmetryInput {
                parameter: "moments",
                message: format!("expected {}, found {}", self.natom(), moments.len()),
            });
        }
        if !moments.iter().flatten().all(|value| value.is_finite()) {
            return Err(TbError::InvalidCrystalSymmetryInput {
                parameter: "moments",
                message: "all moment components must be finite".to_string(),
            });
        }
        let crystal = model_crystal(self, Some(moments))?;
        Ok(detect_coplanar_spin_space_group(
            &crystal, moments, tolerances,
        )?)
    }

    /// Detect magnetic symmetry from the optional moments stored on [`crate::Atom`].
    ///
    /// An Atom with `magnetic_moment() == None` contributes an explicit zero
    /// vector to the magnetic-structure analysis. Thus a default structure is
    /// nonmagnetic and yields its grey magnetic group, while callers can add
    /// magnetic sites through [`crate::Atom::set_magnetic_moment`].
    pub fn magnetic_crystal_symmetry_from_atoms(
        &self,
        parameters: &SymmetryParameters,
    ) -> Result<MagneticCrystalSymmetry> {
        let moments = atom_magnetic_moments(self)?;
        self.magnetic_crystal_symmetry(&moments, parameters)
    }

    /// Detect magnetic symmetry from a temporary per-call moment override.
    pub fn magnetic_crystal_symmetry(
        &self,
        moments: &[[f64; 3]],
        parameters: &SymmetryParameters,
    ) -> Result<MagneticCrystalSymmetry> {
        parameters.validate()?;
        if moments.len() != self.natom() {
            return Err(TbError::InvalidCrystalSymmetryInput {
                parameter: "moments",
                message: format!("expected {}, found {}", self.natom(), moments.len()),
            });
        }
        if !moments.iter().flatten().all(|value| value.is_finite()) {
            return Err(TbError::InvalidCrystalSymmetryInput {
                parameter: "moments",
                message: "all moment components must be finite".to_string(),
            });
        }
        let crystal = model_crystal(self, Some(moments))?;
        let analysis = crystal
            .analyze()
            .symprec(parameters.symprec)
            .angle_tolerance(parameters.angle_tolerance);
        let result = analysis.magnetic_dataset()?;
        let operations = cryspglib::SymmetryOps::from_parallel(
            &result.rotations,
            &result.translations,
            &result.time_reversals,
        )?;
        let lattice = crystal.lattice();
        let effective_operations = operations.preserving_fields(
            &lattice,
            cryspglib_fields(parameters.external_fields),
            parameters.field_tolerance,
        )?;
        convert_magnetic(result, effective_operations, parameters.external_fields)
    }

    /// Reduce a structural/non-magnetic mesh.
    ///
    /// The mesh is always Gamma-centered, matching [`crate::gen_kmesh`]; use
    /// `cryspglib::stabilized_reciprocal_mesh` directly for a shifted
    /// (Monkhorst-Pack) mesh. `time_reversal=true` is an explicit assertion
    /// about the Hamiltonian; for magnetic order use
    /// [`Self::magnetic_irreducible_kmesh`] with site moments.
    pub fn irreducible_kmesh(
        &self,
        mesh: [i32; 3],
        time_reversal: bool,
        parameters: &SymmetryParameters,
    ) -> Result<IrreducibleKMesh> {
        parameters.validate()?;
        let crystal = model_crystal(self, None)?;
        let analysis = crystal
            .analyze()
            .symprec(parameters.symprec)
            .angle_tolerance(parameters.angle_tolerance)
            .external_fields(cryspglib_fields(parameters.external_fields))
            .field_tolerance(parameters.field_tolerance);
        let structural_operations = analysis.symmetry()?;
        let candidates = if time_reversal {
            structural_operations.grey_extension()?
        } else {
            structural_operations
        };
        let lattice = crystal.lattice();
        let effective_operations = candidates.preserving_fields(
            &lattice,
            cryspglib_fields(parameters.external_fields),
            parameters.field_tolerance,
        )?;
        let rotations = effective_operations
            .iter()
            .map(|operation| {
                if operation.time_reversal {
                    operation.rotation.map(|row| row.map(|value| -value))
                } else {
                    operation.rotation
                }
            })
            .collect::<Vec<_>>();
        let stabilized =
            cryspglib::stabilized_reciprocal_mesh(mesh, [0, 0, 0], false, &rotations, &[])?;
        let raw = cryspglib::IrMesh {
            grid_addresses: stabilized.grid_addresses,
            mapping_table: stabilized.mapping_table,
            num_ir: stabilized.num_ir,
        };
        convert_mesh(raw, mesh)
    }

    /// Mesh reduced by the magnetic operations detected from explicit site
    /// moments, including anti-unitary operations and external-field context.
    ///
    /// The mesh is always Gamma-centered, matching [`crate::gen_kmesh`].
    pub fn magnetic_irreducible_kmesh(
        &self,
        moments: &[[f64; 3]],
        mesh: [i32; 3],
        parameters: &SymmetryParameters,
    ) -> Result<IrreducibleKMesh> {
        parameters.validate()?;
        if moments.len() != self.natom() {
            return Err(TbError::InvalidCrystalSymmetryInput {
                parameter: "moments",
                message: format!("expected {}, found {}", self.natom(), moments.len()),
            });
        }
        if !moments.iter().flatten().all(|value| value.is_finite()) {
            return Err(TbError::InvalidCrystalSymmetryInput {
                parameter: "moments",
                message: "all moment components must be finite".to_string(),
            });
        }
        let crystal = model_crystal(self, Some(moments))?;
        let result = crystal
            .analyze()
            .symprec(parameters.symprec)
            .angle_tolerance(parameters.angle_tolerance)
            .magnetic_dataset()?;
        let operations = cryspglib::SymmetryOps::from_parallel(
            &result.rotations,
            &result.translations,
            &result.time_reversals,
        )?;
        let lattice = crystal.lattice();
        let operations = operations.preserving_fields(
            &lattice,
            cryspglib_fields(parameters.external_fields),
            parameters.field_tolerance,
        )?;
        let reciprocal_actions = operations
            .iter()
            .map(|operation| {
                if operation.time_reversal {
                    operation.rotation.map(|row| row.map(|value| -value))
                } else {
                    operation.rotation
                }
            })
            .collect::<Vec<_>>();
        let stabilized = cryspglib::stabilized_reciprocal_mesh(
            mesh,
            [0, 0, 0],
            false,
            &reciprocal_actions,
            &[],
        )?;
        convert_mesh(
            cryspglib::IrMesh {
                grid_addresses: stabilized.grid_addresses,
                mapping_table: stabilized.mapping_table,
                num_ir: stabilized.num_ir,
            },
            mesh,
        )
    }

    /// Reduce a mesh by magnetic moments stored directly on the Atoms.
    ///
    /// The mesh is always Gamma-centered, matching [`crate::gen_kmesh`].
    pub fn magnetic_irreducible_kmesh_from_atoms(
        &self,
        mesh: [i32; 3],
        parameters: &SymmetryParameters,
    ) -> Result<IrreducibleKMesh> {
        let moments = atom_magnetic_moments(self)?;
        self.magnetic_irreducible_kmesh(&moments, mesh, parameters)
    }
}

pub(crate) fn atom_magnetic_moments<const SPIN: bool, R: RMatrixData>(
    model: &Model<SPIN, 3, R>,
) -> Result<Vec<[f64; 3]>> {
    model.validate()?;
    if model.atoms.is_empty() {
        return Err(TbError::MissingAtomicStructure);
    }
    Ok(model
        .atoms
        .iter()
        .map(|atom| atom.magnetic_moment().unwrap_or([0.0; 3]))
        .collect())
}

pub(crate) fn model_crystal<const SPIN: bool, R: RMatrixData>(
    model: &Model<SPIN, 3, R>,
    moments: Option<&[[f64; 3]]>,
) -> Result<cryspglib::Crystal> {
    model.validate()?;
    if model.atoms.is_empty() {
        return Err(TbError::MissingAtomicStructure);
    }
    let determinant = model.lat.det()?;
    if !determinant.is_finite() || determinant.abs() <= 1e-14 {
        return Err(TbError::InvalidCrystalSymmetryInput {
            parameter: "lattice",
            message: "lattice must be finite and non-singular".to_string(),
        });
    }

    let lattice = cry_lattice(model);
    let positions = model
        .atoms
        .iter()
        .map(|atom| {
            let position = atom.position_ref();
            [position[0], position[1], position[2]]
        })
        .collect::<Vec<_>>();
    let types = model
        .atoms
        .iter()
        .map(|atom| atom.atom_type().atomic_number())
        .collect::<Vec<_>>();
    let mut crystal = cryspglib::Crystal::new(lattice, positions, types)?;
    if let Some(moments) = moments {
        crystal = crystal.with_magnetic(moments.to_vec())?;
    }
    Ok(crystal)
}

fn convert_dataset(
    dataset: cryspglib::SpaceGroup,
    effective_operations: cryspglib::SymmetryOps,
    external_fields: ExternalFields,
) -> Result<CrystalSymmetryDataset> {
    let operations: Vec<CrystalSymmetryOperation> = dataset
        .rotations
        .iter()
        .copied()
        .zip(dataset.translations.iter().copied())
        .map(|(rotation, translation)| CrystalSymmetryOperation {
            rotation,
            translation,
            time_reversal: false,
        })
        .collect();
    let field_preserving_operations: Vec<_> = effective_operations
        .iter()
        .copied()
        .map(convert_operation)
        .collect();
    let database = DatabaseContext {
        setting: dataset.data_hall_setting(),
        transformation_matrix: dataset.transformation_matrix,
        origin_shift: dataset.origin_shift,
        external_fields,
        structural_operations: operations.len(),
        reduced_to: (field_preserving_operations != operations)
            .then_some(field_preserving_operations.len()),
    };
    Ok(CrystalSymmetryDataset {
        database,
        spacegroup_number: dataset.spacegroup_number,
        hall_number: dataset.hall_number,
        international_symbol: dataset.international_symbol,
        hall_symbol: dataset.hall_symbol,
        choice: dataset.choice,
        pointgroup_symbol: dataset.pointgroup_symbol,
        transformation_matrix: matrix3(dataset.transformation_matrix),
        origin_shift: dataset.origin_shift,
        operations,
        field_preserving_operations,
        external_fields,
        wyckoff_letters: dataset
            .wyckoffs
            .iter()
            .map(|value| value.as_char())
            .collect(),
        site_symmetry_symbols: dataset.site_symmetry_symbols,
        equivalent_atoms: dataset.equivalent_atoms,
        crystallographic_orbits: dataset.crystallographic_orbits,
        mapping_to_primitive: dataset.mapping_to_primitive,
        standard_lattice: lattice_from_cry(dataset.std_lattice),
        standard_positions: positions_array(&dataset.std_positions),
        standard_types: dataset.std_types,
        primitive_lattice: lattice_from_cry(dataset.primitive_lattice),
    })
}

fn convert_magnetic(
    result: cryspglib::MagneticSymmetry,
    effective_operations: cryspglib::SymmetryOps,
    external_fields: ExternalFields,
) -> Result<MagneticCrystalSymmetry> {
    let magnetic_type = convert_magnetic_type(result.magnetic_type);
    let operations: Vec<CrystalSymmetryOperation> = result
        .rotations
        .iter()
        .copied()
        .zip(result.translations.iter().copied())
        .zip(result.time_reversals.iter().copied())
        .map(
            |((rotation, translation), time_reversal)| CrystalSymmetryOperation {
                rotation,
                translation,
                time_reversal,
            },
        )
        .collect();
    let field_preserving_operations = effective_operations
        .iter()
        .copied()
        .map(convert_operation)
        .collect();
    Ok(MagneticCrystalSymmetry {
        spacegroup_number: result.spacegroup_number,
        international_symbol: result.international_short,
        hall_number: result.hall_number,
        hall_symbol: result.hall_symbol,
        uni_number: result.uni_number,
        magnetic_type,
        bns_number: result.bns_number,
        og_number: result.og_number,
        operations,
        field_preserving_operations,
        external_fields,
    })
}

fn convert_operation(operation: cryspglib::SymmetryOp) -> CrystalSymmetryOperation {
    CrystalSymmetryOperation {
        rotation: operation.rotation,
        translation: operation.translation,
        time_reversal: operation.time_reversal,
    }
}

pub(crate) fn convert_magnetic_type(value: cryspglib::MagneticType) -> MagneticGroupType {
    match value {
        cryspglib::MagneticType::NonMagnetic => MagneticGroupType::NonMagnetic,
        cryspglib::MagneticType::Ordinary => MagneticGroupType::Ordinary,
        cryspglib::MagneticType::Grey => MagneticGroupType::Grey,
        cryspglib::MagneticType::BlackWhite => MagneticGroupType::BlackWhite,
        cryspglib::MagneticType::AntiTranslation => MagneticGroupType::AntiTranslation,
    }
}

/// Rustb stores lattice vectors as rows; cryspglib uses `lattice[cart][vec]`.
pub(crate) fn cry_lattice<const SPIN: bool, R: RMatrixData>(
    model: &Model<SPIN, 3, R>,
) -> [[f64; 3]; 3] {
    std::array::from_fn(|cartesian| std::array::from_fn(|vector| model.lat[[vector, cartesian]]))
}

fn cryspglib_fields(fields: ExternalFields) -> cryspglib::ExternalFields {
    cryspglib::ExternalFields {
        electric: fields.electric,
        magnetic: fields.magnetic,
    }
}

/// Build the `gen_kmesh`-ordered full-grid → irreducible-row mapping.
///
/// cryspglib stores grid addresses in a Gamma-centered reduced frame and
/// orders them by `z * nx * ny + y * nx + x`, whereas `gen_kmesh` orders rows
/// by `x * ny * nz + y * nz + z`. This helper reorders the already-compacted
/// `full_to_irreducible` array onto `gen_kmesh` row indices, verifying that
/// the address reconstruction is a bijection.
fn build_rustb_full_to_irreducible(
    grid_addresses: &[[i32; 3]],
    full_to_irreducible: &Array1<usize>,
    mesh: [i32; 3],
) -> Result<Array1<usize>> {
    if mesh.iter().any(|&value| value <= 0) {
        return Err(TbError::InvalidCrystalSymmetryInput {
            parameter: "mesh",
            message: "all mesh dimensions must be positive".to_string(),
        });
    }
    if full_to_irreducible.len() != grid_addresses.len() {
        return Err(TbError::InvalidModelInvariant {
            invariant: "cryspglib_mesh_mapping",
            message: format!(
                "full-to-irreducible length {} does not match grid address count {}",
                full_to_irreducible.len(),
                grid_addresses.len()
            ),
        });
    }
    let mut rustb_full_to_irreducible = Array1::zeros(grid_addresses.len());
    let mut written = vec![false; grid_addresses.len()];
    for (row, address) in grid_addresses.iter().enumerate() {
        let x = address[0].rem_euclid(mesh[0]) as usize;
        let y = address[1].rem_euclid(mesh[1]) as usize;
        let z = address[2].rem_euclid(mesh[2]) as usize;
        let rustb_row = x * mesh[1] as usize * mesh[2] as usize + y * mesh[2] as usize + z;
        if written[rustb_row] {
            return Err(TbError::InvalidModelInvariant {
                invariant: "cryspglib_grid_address_bijection",
                message: format!(
                    "gen_kmesh row {rustb_row} is produced by more than one grid address"
                ),
            });
        }
        written[rustb_row] = true;
        rustb_full_to_irreducible[rustb_row] = full_to_irreducible[row];
    }
    if let Some(unwritten) = written.iter().position(|&was_written| !was_written) {
        return Err(TbError::InvalidModelInvariant {
            invariant: "cryspglib_grid_address_bijection",
            message: format!("gen_kmesh row {unwritten} is not produced by any grid address"),
        });
    }
    Ok(rustb_full_to_irreducible)
}

fn convert_mesh(raw: cryspglib::IrMesh, mesh: [i32; 3]) -> Result<IrreducibleKMesh> {
    if mesh.iter().any(|&value| value <= 0) {
        return Err(TbError::InvalidCrystalSymmetryInput {
            parameter: "mesh",
            message: "all mesh dimensions must be positive".to_string(),
        });
    }
    let mut representative_to_compact = BTreeMap::new();
    for &representative in &raw.mapping_table {
        if representative >= raw.grid_addresses.len() {
            return Err(TbError::InvalidModelInvariant {
                invariant: "cryspglib_mesh_mapping",
                message: format!("representative {representative} is out of range"),
            });
        }
        let next = representative_to_compact.len();
        representative_to_compact
            .entry(representative)
            .or_insert(next);
    }
    if representative_to_compact.len() != raw.num_ir {
        return Err(TbError::InvalidModelInvariant {
            invariant: "cryspglib_irreducible_count",
            message: format!(
                "reported {}, derived {}",
                raw.num_ir,
                representative_to_compact.len()
            ),
        });
    }
    let mut kpoints = Array2::zeros((raw.num_ir, 3));
    for (&representative, &compact) in &representative_to_compact {
        let address = raw.grid_addresses[representative];
        for d in 0..3 {
            let coordinate = address[d] as f64 / mesh[d] as f64;
            kpoints[[compact, d]] = coordinate.rem_euclid(1.0);
        }
    }
    let mut multiplicities = Array1::zeros(raw.num_ir);
    let mut full_to_irreducible = Array1::zeros(raw.mapping_table.len());
    for (full, &representative) in raw.mapping_table.iter().enumerate() {
        let compact = representative_to_compact[&representative];
        full_to_irreducible[full] = compact;
        multiplicities[compact] += 1;
    }
    let full_size = raw.mapping_table.len() as f64;
    let weights = multiplicities.mapv(|count| count as f64 / full_size);
    let mut full_grid_addresses = Array2::zeros((raw.grid_addresses.len(), 3));
    for (row, address) in raw.grid_addresses.iter().enumerate() {
        for d in 0..3 {
            full_grid_addresses[[row, d]] = address[d];
        }
    }
    let rustb_full_to_irreducible =
        build_rustb_full_to_irreducible(&raw.grid_addresses, &full_to_irreducible, mesh)?;
    Ok(IrreducibleKMesh {
        kpoints,
        multiplicities,
        weights,
        full_to_irreducible,
        rustb_full_to_irreducible,
        full_grid_addresses,
    })
}

pub(crate) fn matrix3(matrix: [[f64; 3]; 3]) -> Array2<f64> {
    Array2::from_shape_fn((3, 3), |(i, j)| matrix[i][j])
}

fn lattice_from_cry(lattice: [[f64; 3]; 3]) -> Array2<f64> {
    Array2::from_shape_fn((3, 3), |(i, j)| lattice[j][i])
}

fn positions_array(positions: &[[f64; 3]]) -> Array2<f64> {
    Array2::from_shape_fn((positions.len(), 3), |(i, j)| positions[i][j])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Atom, AtomType, OrbitalId};
    use ndarray::array;
    use ndarray_linalg::Inverse;

    fn simple_cubic() -> Model<false, 3> {
        simple_cubic_at([0.0; 3])
    }

    fn simple_cubic_at(position: [f64; 3]) -> Model<false, 3> {
        // Symmetry acts on the atom; orbital centres may be displaced and are
        // only a soft validate() warning now.
        Model::new(
            Array2::eye(3),
            array![[0.0, 0.0, 0.0]],
            Some(vec![Atom::with_orbitals(
                Array1::from_vec(position.to_vec()),
                AtomType::Si,
                [OrbitalId::new(0)],
            )]),
        )
        .unwrap()
    }

    // Routing fixture, not a structure-detection test. Supply the selected Hall
    // metadata and its actual operations at the private adapter boundary. The
    // cubic template supplies only the identity frame and unused site data.
    fn hall_fixture(number: u16) -> CrystalSymmetryDataset {
        let hall = cryspglib::HallNumber::new(number).unwrap();
        let group = cryspglib::SpaceGroupType::from_hall_number(hall).unwrap();
        let operations = cryspglib::SymmetryOps::from_hall_number(hall).unwrap();
        let (rotations, translations) = operations
            .iter()
            .map(|op| (op.rotation, op.translation))
            .unzip();
        let template = model_crystal(&simple_cubic(), None).unwrap();
        let dataset = cryspglib::SpaceGroup {
            spacegroup_number: group.number,
            hall_number: hall.get(),
            international_symbol: group.international_short,
            hall_symbol: group.hall_symbol,
            choice: group.choice,
            pointgroup_symbol: group.pointgroup_international,
            n_operations: operations.len(),
            rotations,
            translations,
            ..template.analyze().dataset().unwrap()
        };
        convert_dataset(dataset, operations, ExternalFields::default()).unwrap()
    }

    fn database_queries(dataset: &CrystalSymmetryDataset) -> [Result<()>; 4] {
        [
            dataset.high_symmetry_kpoints().map(|_| ()),
            dataset.structured_character_table_at("GM").map(|_| ()),
            dataset.character_table_at("GM").map(|_| ()),
            dataset.data_hall_operations().map(|_| ()),
        ]
    }

    #[test]
    fn adapter_transposes_skew_row_lattice_and_uses_atoms() {
        let mut model = simple_cubic();
        model.lat = array![[2.0, 0.1, 0.2], [0.3, 3.0, 0.4], [0.5, 0.6, 4.0]];
        let crystal = model_crystal(&model, None).unwrap();
        assert_eq!(crystal.lattice()[0], [2.0, 0.3, 0.5]);
        assert_eq!(crystal.lattice()[1], [0.1, 3.0, 0.6]);
        assert_eq!(crystal.lattice()[2], [0.2, 0.4, 4.0]);
        assert_eq!(crystal.positions(), &[[0.0, 0.0, 0.0]]);
        assert_eq!(crystal.types(), &[14]);
    }

    #[test]
    fn simple_cubic_dataset_and_character_table() {
        let dataset = simple_cubic()
            .crystal_symmetry(&SymmetryParameters::default())
            .unwrap();
        assert_eq!(dataset.spacegroup_number, 221);
        assert_eq!(dataset.hall_number, 517);
        assert_eq!(dataset.operations.len(), 48);
        assert_eq!(dataset.wyckoff_letters, vec!['a']);
        assert_eq!(dataset.equivalent_atoms, vec![0]);
        assert_eq!(dataset.crystallographic_orbits, vec![0]);
        assert_eq!(dataset.mapping_to_primitive, vec![Some(0)]);
        let points = dataset.high_symmetry_kpoints().unwrap();
        assert!(points.iter().any(|point| point.label == "GM"));
        let structured = dataset.structured_character_table_at("GM").unwrap();
        assert!(!structured.columns().is_empty());
        assert!(structured.rows().next().is_some());
        let table = dataset.character_table_at("GM").unwrap();
        assert_eq!(table, structured.to_string());
        assert!(table.contains("| CDML | BC |"));
        assert!(table.contains("| 1 |"));
        assert_eq!(dataset.data_hall_operations().unwrap().len(), 48);
        for result in [
            dataset.structured_character_table_at("missing").map(|_| ()),
            dataset.character_table_at("missing").map(|_| ()),
        ] {
            assert!(matches!(
                result,
                Err(TbError::InvalidCrystalSymmetryInput {
                    parameter: "kpoint_label",
                    ..
                })
            ));
        }
    }

    #[test]
    fn structured_table_preserves_missing_spinor_entries_and_centering_phase() {
        let dataset = hall_fixture(9); // SG 5, C2
        let table = dataset.structured_character_table_at("V").unwrap();
        assert_eq!(table.space_group().get(), 5);
        assert_eq!(table.k_vector(), KVector::new([1, 1, 0], 2));
        assert_eq!(table.columns().len(), 4);
        for row in table.rows() {
            assert!(row.entries().map(|(op, _)| op).eq(table.columns()));
        }
        let scalar = table.rows().find(|row| row.irrep().ml == "V1").unwrap();
        assert!(scalar.entries().all(|(_, value)| value.is_some()));
        let spinor = table.rows().find(|row| row.irrep().ml == "V2").unwrap();
        assert!(spinor.irrep().as_single_valued().is_none());
        assert_eq!(
            spinor
                .entries()
                .filter(|(_, value)| value.is_none())
                .count(),
            2
        );
        let table = dataset.structured_character_table_at("Y").unwrap();
        let y1 = table.rows().find(|row| row.irrep().ml == "Y1").unwrap();
        let (_, phase) = y1
            .entries()
            .find(|(operation, _)| {
                operation.rotation == [1, 0, 0, 0, 1, 0, 0, 0, 1]
                    && operation.translation == [0.5, 0.5, 0.0]
            })
            .unwrap();
        let phase = phase.unwrap();
        assert!((phase.re + 1.0).abs() < 1e-12 && phase.im.abs() < 1e-12);
    }

    #[test]
    fn invalid_spacegroup_numbers_are_rejected_by_database_apis() {
        let mut dataset = simple_cubic()
            .crystal_symmetry(&SymmetryParameters::default())
            .unwrap();

        for spacegroup_number in [0, 231, 255, 256, usize::MAX] {
            dataset.spacegroup_number = spacegroup_number;
            for result in database_queries(&dataset) {
                assert!(
                    matches!(
                        result,
                        Err(TbError::InvalidCrystalSymmetryInput {
                            parameter: "spacegroup_number",
                            ..
                        })
                    ),
                    "spacegroup_number={spacegroup_number}: {result:?}"
                );
            }
        }
    }

    #[test]
    fn database_operations_use_the_verified_irrep_setting() {
        // Isolate routing, not structure detection: SG 48 has two origin choices.
        let dataset = hall_fixture(229);
        let operations = dataset.data_hall_operations().unwrap();
        assert_eq!(operations.len(), 8);
        let expected: Vec<_> = cryspglib::SymmetryOps::from_database(229)
            .unwrap()
            .iter()
            .copied()
            .map(convert_operation)
            .collect();
        assert_eq!(operations, expected);
        let points = dataset.high_symmetry_kpoints().unwrap();
        assert!(points.iter().any(|p| p.label == "GM"));
        assert!(
            points
                .iter()
                .any(|p| p.canonical_coordinate.components() != [0.0; 3])
        );
        let table = dataset.character_table_at("GM").unwrap();
        assert_eq!(
            table,
            dataset
                .structured_character_table_at("GM")
                .unwrap()
                .to_string()
        );
        assert!(table.starts_with("// SG 48 k-point ("));
        assert!(table.contains("| CDML | BC |"));
        let inversion = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]];
        let op = operations
            .iter()
            .find(|op| op.rotation == inversion)
            .unwrap();
        assert_eq!(op.translation, [0.0; 3]); // At Hall 228 this is [0.5; 3].

        let mut other = hall_fixture(228);
        for reported_hall in [228, 229] {
            // Relabeling the result cannot authorize an originally mismatched setting.
            other.hall_number = reported_hall;
            for result in database_queries(&other) {
                assert!(matches!(
                    result,
                    Err(TbError::UnsupportedHighSymmetrySetting {
                        detected_hall: 228,
                        data_hall: 229
                    })
                ));
            }
        }
    }

    #[test]
    fn public_metadata_cannot_retarget_database_queries() {
        let original = simple_cubic()
            .crystal_symmetry(&SymmetryParameters::default())
            .unwrap();
        let mut group = original.clone();
        group.spacegroup_number = 48;
        group.hall_number = 229; // A valid pair, but not the detected pair.
        let mut matrix = original.clone();
        matrix.transformation_matrix = Array2::eye(2);
        let mut shear = original.clone();
        shear.transformation_matrix[[0, 1]] += 1.0;
        let mut shift = original.clone();
        shift.origin_shift[0] = 0.25;
        let mut operations = original.clone();
        operations.field_preserving_operations[0].time_reversal = true;
        let mut fields = original;
        fields.external_fields.electric = Some([1.0, 0.0, 0.0]);
        for altered in [group, matrix, shear, shift, operations, fields] {
            for result in database_queries(&altered) {
                assert!(matches!(
                    result,
                    Err(TbError::InvalidCrystalSymmetryInput { .. })
                ));
            }
        }
    }

    #[test]
    fn origin_shift_does_not_offset_reciprocal_coordinates() {
        let dataset = simple_cubic_at([0.125, 0.25, 0.375])
            .crystal_symmetry(&SymmetryParameters::default())
            .unwrap();
        assert!(dataset.origin_shift.iter().any(|v| v.abs() > 1e-12));
        let gamma = dataset
            .high_symmetry_kpoints()
            .unwrap()
            .into_iter()
            .find(|point| point.label == "GM")
            .unwrap();
        assert_eq!(gamma.model_coordinate.components(), [0.0; 3]);
    }

    #[test]
    fn database_operations_remain_in_the_canonical_basis() {
        let mut model = simple_cubic();
        model.lat = array![[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]];
        let dataset = model
            .crystal_symmetry(&SymmetryParameters::default())
            .unwrap();
        let canonical = dataset.data_hall_operations().unwrap();

        assert_eq!(dataset.hall_number, 517);
        assert_eq!(canonical.len(), dataset.operations.len());
        assert_ne!(canonical, dataset.operations);
        assert!(dataset.character_table_at("GM").unwrap().contains("| 1 |"));

        let points = dataset.high_symmetry_kpoints().unwrap();
        assert!(
            points
                .iter()
                .any(|p| p.model_coordinate.components() != p.canonical_coordinate.components())
        );
        for point in &points {
            let canonical: KPoint<DataHall> = point.canonical_coordinate;
            let model: KPoint<InputCell> = point.model_coordinate;
            for (j, &actual) in model.as_array().iter().enumerate() {
                let expected: f64 = (0..3)
                    .map(|i| canonical.as_array()[i] * dataset.transformation_matrix[[i, j]])
                    .sum();
                assert!((actual - expected).abs() < 1e-12);
            }
        }
        let point = points
            .into_iter()
            .find(|point| {
                point.is_point
                    && point
                        .canonical_coordinate
                        .as_array()
                        .iter()
                        .any(|component| component.abs() > 1e-12)
            })
            .unwrap();
        let input_reciprocal = model.rec_lat().unwrap();
        let standard_reciprocal =
            std::f64::consts::TAU * dataset.standard_lattice.t().to_owned().inv().unwrap();
        let canonical_cartesian = Array1::from_vec(point.canonical_coordinate.as_array().to_vec())
            .dot(&standard_reciprocal);
        let model_cartesian =
            Array1::from_vec(point.model_coordinate.as_array().to_vec()).dot(&input_reciprocal);
        assert!(
            canonical_cartesian
                .iter()
                .zip(&model_cartesian)
                .all(|(canonical, model)| (canonical - model).abs() < 1e-10)
        );
    }

    #[test]
    fn irreducible_mesh_has_normalized_weights() {
        let reduced = simple_cubic()
            .irreducible_kmesh([2, 3, 4], true, &SymmetryParameters::default())
            .unwrap();
        assert_eq!(reduced.multiplicities.sum(), 24);
        assert!((reduced.weights.sum() - 1.0).abs() < 1e-12);
        assert_eq!(reduced.full_to_irreducible.len(), 24);
        assert_eq!(reduced.rustb_full_to_irreducible.len(), 24);

        // rustb_full_to_irreducible is the gen_kmesh-ordered view of the same
        // reduction: it must be a permutation of full_to_irreducible, its
        // targets must be in range, and its distinct values must cover the
        // full irreducible set 0..kpoints.nrows()-1.
        let mut rustb_sorted: Vec<usize> = reduced.rustb_full_to_irreducible.to_vec();
        rustb_sorted.sort_unstable();
        let mut full_sorted: Vec<usize> = reduced.full_to_irreducible.to_vec();
        full_sorted.sort_unstable();
        assert_eq!(rustb_sorted, full_sorted);
        assert!(
            reduced
                .rustb_full_to_irreducible
                .iter()
                .all(|&index| index < reduced.kpoints.nrows())
        );
        let mut covered: Vec<usize> = reduced.rustb_full_to_irreducible.to_vec();
        covered.sort_unstable();
        covered.dedup();
        assert_eq!(covered, (0..reduced.kpoints.nrows()).collect::<Vec<_>>());
    }

    #[test]
    fn optional_fields_change_effective_operations_not_structural_group() {
        let electric = simple_cubic()
            .crystal_symmetry(&SymmetryParameters {
                external_fields: ExternalFields {
                    electric: Some([0.0, 0.0, 1.0]),
                    magnetic: None,
                },
                ..SymmetryParameters::default()
            })
            .unwrap();
        let magnetic = simple_cubic()
            .crystal_symmetry(&SymmetryParameters {
                external_fields: ExternalFields {
                    electric: None,
                    magnetic: Some([0.0, 0.0, 1.0]),
                },
                ..SymmetryParameters::default()
            })
            .unwrap();
        let inversion = [[-1, 0, 0], [0, -1, 0], [0, 0, -1]];
        assert_eq!(electric.spacegroup_number, 221);
        assert_eq!(electric.operations.len(), 48);
        assert!(electric.field_preserving_operations.len() < electric.operations.len());
        assert!(
            !electric
                .field_preserving_operations
                .iter()
                .any(|operation| operation.rotation == inversion)
        );
        let reduced_count = electric.field_preserving_operations.len();
        for result in database_queries(&electric) {
            assert!(matches!(
                result,
                Err(TbError::FieldReducedSymmetryData { .. })
            ));
        }
        let mut invalid = electric;
        invalid.external_fields = ExternalFields::default();
        invalid
            .field_preserving_operations
            .clone_from(&invalid.operations);
        for result in database_queries(&invalid) {
            assert!(matches!(result, Err(TbError::FieldReducedSymmetryData {
                structural_operations: 48, effective_operations
            }) if effective_operations == reduced_count));
        }
        invalid.spacegroup_number = usize::MAX;
        assert!(matches!(
            invalid.character_table_at("missing"),
            Err(TbError::FieldReducedSymmetryData { .. })
        ));
        assert!(
            magnetic
                .field_preserving_operations
                .iter()
                .any(|operation| operation.rotation == inversion)
        );
    }

    #[test]
    fn optional_atom_moment_drives_magnetic_group_analysis_directly() {
        let mut model = simple_cubic();
        assert_eq!(model.atoms[0].magnetic_moment(), None);

        let nonmagnetic = model
            .magnetic_crystal_symmetry_from_atoms(&SymmetryParameters::default())
            .unwrap();
        assert_eq!(nonmagnetic.magnetic_type, MagneticGroupType::Grey);

        model.atoms[0].set_magnetic_moment([0.0, 0.0, 1.0]).unwrap();
        let magnetic = model
            .magnetic_crystal_symmetry_from_atoms(&SymmetryParameters::default())
            .unwrap();
        assert_eq!(magnetic.magnetic_type, MagneticGroupType::BlackWhite);
        assert!(magnetic.operations.len() < nonmagnetic.operations.len());
        let stored_mesh = model
            .magnetic_irreducible_kmesh_from_atoms([4, 4, 4], &SymmetryParameters::default())
            .unwrap();
        let explicit_mesh = model
            .magnetic_irreducible_kmesh(
                &[[0.0, 0.0, 1.0]],
                [4, 4, 4],
                &SymmetryParameters::default(),
            )
            .unwrap();
        assert_eq!(
            stored_mesh.full_to_irreducible,
            explicit_mesh.full_to_irreducible
        );
        assert_eq!(stored_mesh.multiplicities, explicit_mesh.multiplicities);

        model.atoms[0].clear_magnetic_moment();
        assert_eq!(model.atoms[0].magnetic_moment(), None);
    }

    #[test]
    fn external_fields_reduce_the_irreducible_mesh_with_effective_operations() {
        let structural = simple_cubic()
            .irreducible_kmesh([4, 4, 4], true, &SymmetryParameters::default())
            .unwrap();
        let electric = simple_cubic()
            .irreducible_kmesh(
                [4, 4, 4],
                true,
                &SymmetryParameters {
                    external_fields: ExternalFields {
                        electric: Some([0.0, 0.0, 1.0]),
                        magnetic: None,
                    },
                    ..SymmetryParameters::default()
                },
            )
            .unwrap();
        let magnetic_without_time_reversal = simple_cubic()
            .irreducible_kmesh(
                [4, 4, 4],
                true,
                &SymmetryParameters {
                    external_fields: ExternalFields {
                        electric: None,
                        magnetic: Some([0.0, 0.0, 1.0]),
                    },
                    ..SymmetryParameters::default()
                },
            )
            .unwrap();

        assert!(electric.kpoints.nrows() >= structural.kpoints.nrows());
        assert!(magnetic_without_time_reversal.kpoints.nrows() >= structural.kpoints.nrows());
        assert!((electric.weights.sum() - 1.0).abs() < 1e-12);
        assert!((magnetic_without_time_reversal.weights.sum() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn magnetic_analysis_keeps_uni_context_and_formats_coreps() {
        let magnetic = simple_cubic()
            .magnetic_crystal_symmetry(&[[0.0, 0.0, 1.0]], &SymmetryParameters::default())
            .unwrap();
        assert!(magnetic.uni_number > 0);
        assert!(!magnetic.bns_number.is_empty());
        assert_eq!(
            magnetic.operations.len(),
            magnetic.field_preserving_operations.len()
        );
        let points = magnetic.high_symmetry_kpoints().unwrap();
        let label = &points.first().unwrap().0;
        let table = magnetic
            .character_table_at(label, MagneticTableColumns::Operations)
            .unwrap();
        assert!(table.contains("operation"));
        assert!(
            table.contains("N/A") && table.contains('i'),
            "the strict table must preserve pending and genuinely complex columns: {table}"
        );
        assert!(!table.contains("Unresolved source corepresentations"));
    }

    #[test]
    fn magnetic_mesh_uses_detected_antiunitary_group_not_pure_time_reversal() {
        let nonmagnetic = simple_cubic()
            .irreducible_kmesh([4, 4, 4], true, &SymmetryParameters::default())
            .unwrap();
        let magnetic = simple_cubic()
            .magnetic_irreducible_kmesh(
                &[[0.0, 0.0, 1.0]],
                [4, 4, 4],
                &SymmetryParameters::default(),
            )
            .unwrap();

        assert!(magnetic.kpoints.nrows() > nonmagnetic.kpoints.nrows());
        assert_eq!(magnetic.multiplicities.sum(), 64);
        assert!((magnetic.weights.sum() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn non_data_hall_setting_is_rejected_for_canonical_kpoints() {
        let mut dataset = simple_cubic()
            .crystal_symmetry(&SymmetryParameters::default())
            .unwrap();
        for hall_number in [0, 1, 531, usize::MAX] {
            dataset.hall_number = hall_number;
            for result in database_queries(&dataset) {
                assert!(matches!(
                    result,
                    Err(TbError::UnsupportedHighSymmetrySetting { detected_hall, data_hall: 517 })
                        if detected_hall == hall_number
                ));
            }
        }
    }

    #[test]
    fn missing_atoms_and_bad_moments_are_errors() {
        let orbital_only =
            Model::<false, 3>::new(Array2::eye(3), array![[0.0, 0.0, 0.0]], Some(Vec::new()))
                .unwrap();
        assert!(matches!(
            orbital_only.crystal_symmetry(&SymmetryParameters::default()),
            Err(TbError::MissingAtomicStructure)
        ));
        assert!(matches!(
            simple_cubic().magnetic_crystal_symmetry(&[], &SymmetryParameters::default()),
            Err(TbError::InvalidCrystalSymmetryInput {
                parameter: "moments",
                ..
            })
        ));
    }
}
