#![allow(non_snake_case)]
#![deny(unsafe_code)]

//! # Rustb -- Tight-Binding Model Library
//!
//! A Rust library for tight-binding model calculations in condensed matter physics.
//! It supports model construction from both explicit hopping parameters and
//! Slater-Koster integrals, band structure solving, topological analysis,
//! linear/nonlinear transport properties, Floquet driven systems, and optional
//! crystallographic and magnetic-symmetry analysis.
//!
//! ## API map
//!
//! Click an API name to jump to its documentation. Branches can be collapsed
//! or reopened by clicking their headings.
//!
//! <details open>
//! <summary>Electronic tight-binding models</summary>
//!
//! - [`Model<SPIN, DIM, R>`](Model): spin, real-space dimension, and
//!   [`NoRMatrix`] or [`HasRMatrix`] position-matrix storage.
//!   - **Build and edit:** [`new`](Model::new), [`Atom`], [`OrbProj`];
//!     in-place edits include [`set_hop`](Model::set_hop), [`add_hop`](Model::add_hop),
//!     [`set_onsite`](Model::set_onsite), [`remove_atom`](Model::remove_atom),
//!     and [`reorder_atom`](Model::reorder_atom).
//!   - **Structure transforms:** [`make_supercell`](Model::make_supercell),
//!     [`shift_to_atom`](Model::shift_to_atom)
//!     return new models. The alignment method moves only atom-owned orbital
//!     coordinates and leaves the real-space Hamiltonian and position matrix unchanged.
//!   - **Wannier90 and structure I/O:** [`from_hr`](Model::from_hr) (3D),
//!     [`output_hr`](Model::output_hr), [`output_r`](Model::output_r) (requires
//!     [`HasRMatrix`]), [`output_win`](Model::output_win),
//!     [`output_xyz`](Model::output_xyz), [`output_poscar`](Model::output_poscar).
//!   - **Sampling and bands:** [`KMesh`], [`KPlane`], [`Kpath::kpath`] → [`KPath`],
//!     [`at`] and [`on`] → [`Solve::energies`] or [`Solve::eigenpairs`].
//!     [`Model::hamiltonian`], [`Model::velocity`], [`Model::velocity_diagonal`] and [`Model::velocity_projected`]
//!     take the same point or batch queries. [`Model::band_derivatives_projected`],
//!     [`Model::band_hessian`] and [`Model::expectation_gradient`] provide
//!     Lattice-gauge band derivatives and constant-operator expectation gradients.
//!     Use [`EnergyGrid`] for [`Model::dos`],
//!     [`SurfGreen::spectrum`] and unfolding; plot computed bands with [`plot::bands`].
//!   - **Geometry and topology:** [`berry_curvature_at`](Model::berry_curvature_at),
//!     [`quantum_geometry_at`](Model::quantum_geometry_at),
//!     [`berry_loop`](Model::berry_loop), [`wannier_centre`](Model::wannier_centre),
//!     [`Model::orbital_angular`] (local operator), [`Model::orbital_angular_momentum`]
//!     (Bloch bands), [`Model::spin`] and [`Model::spin_expectation`] (spinful only).
//!   - **Boundaries, Fermi surfaces, and unfolding:** [`cut_piece`](CutModel::cut_piece),
//!     [`cut_dot`](CutModel::cut_dot), [`SurfGreen`] (semi-infinite surface spectra),
//!     [`show_fermi_surface`](Model::show_fermi_surface), [`unfold`](Model::unfold).
//!   - **Brillouin-zone responses:** [`Model::response`] borrows [`Parameters`].
//!     - Linear: [`Response::hall`], [`Response::quantum_geometry`].
//!     - Optical: [`Response::optical`], [`Response::optical_tensor`].
//!     - Nonlinear: [`Response::extrinsic_hall`], [`Response::intrinsic_hall`].
//!   - **Fields and effective models:**
//!     - Static magnetic field: [`add_magnetic_field`](Model::add_magnetic_field).
//!     - Hubbard: [`HubbardModel`] → [`solve_hartree_fock`](HubbardModel::solve_hartree_fock).
//!     - Floquet: [`Floquet::driven`] borrows a [`FloquetDrive`] and returns a [`Driven`]
//!       context for Sambe, effective, mode-resolved, finite-q or sweep calculations.
//! - [`CollinearModel<DIM, R>`](CollinearModel): [`Solve`] returns [`Channels`] with named
//!   `up` and `down` fields. For other independent calculations use [`CollinearModel::try_map_channels`].
//!   [`to_spinful`](CollinearModel::to_spinful) borrows the pair and returns a
//!   spin-major, block-diagonal `Model<true, DIM, R>`, retaining independent centres
//!   and full position blocks when present. No SOC or spin-flips are added.
//!
//! </details>
//!
//! <details open>
//! <summary>Exchange and magnons</summary>
//!
//! - **Nonequilibrium exchange:** [`Model::keldysh`] or `model.driven(&drive).keldysh(...)`
//!   → [`Keldysh::exchange`] for directed, static or period-averaged cross responses;
//!   [`keldysh::time_kernel`] for externally supplied two-time propagators.
//! - [`Magnon<DIM>`](Magnon), a separate spin model mirroring [`Model`]:
//!   - **Build and edit:** [`Magnon::empty`], [`Magnon::new`],
//!     [`set_exchange`](Magnon::set_exchange), [`add_exchange`](Magnon::add_exchange),
//!     [`add_iso_exchange`](Magnon::add_iso_exchange), [`add_dmi`](Magnon::add_dmi),
//!     [`set_onsite`](Magnon::set_onsite), [`del_exchange`](Magnon::del_exchange),
//!     optional [`with_spiral`](Magnon::with_spiral) ([`SpiralOrder`]).
//!   - **Structure transforms:** [`make_supercell`](Magnon::make_supercell),
//!     [`cut_piece`](CutModel::cut_piece), [`cut_dot`](CutModel::cut_dot).
//!   - **Extract and store exchange:** [`Magnon::from_model`],
//!     [`from_hr`](Magnon::from_hr), [`read`](Magnon::read),
//!     [`output_hr`](Magnon::output_hr), [`output_poscar`](Magnon::output_poscar),
//!     [`plot::bands`].
//!   - **Spin waves:** [`gen_jq`](Magnon::gen_jq), [`gen_bdg`](Magnon::gen_bdg),
//!     [`Solve`] (positive Colpa branch, Nambu kets), [`Magnon::dos`].
//!   - **Driven magnons:** [`Driven::superexchange`], [`Driven::sambe`] → [`MagnonSambe`],
//!     [`MagnonSambe::new_aharonov_casher`].
//!
//! </details>
//!

#![cfg_attr(
    feature = "cryspglib",
    doc = r"
<details open>
<summary>Crystal and Hamiltonian symmetry (cryspglib, 3D)</summary>

- **Crystal and magnetic groups:** [`crystal_symmetry`](Model::crystal_symmetry),
  [`magnetic_crystal_symmetry`](Model::magnetic_crystal_symmetry),
  [`irreducible_kmesh`](Model::irreducible_kmesh),
  [`high_symmetry_kpoints`](CrystalSymmetryDataset::high_symmetry_kpoints),
  [`character_table_at`](CrystalSymmetryDataset::character_table_at).
- **Check or project a Hamiltonian:** [`check_hamiltonian_symmetry`](Model::check_hamiltonian_symmetry)
  returns a report; [`symmetrize_hamiltonian`](Model::symmetrize_hamiltonian) returns a new model.
- **Projections from shared references** (spinless models; inputs unchanged):
  - Centres, returning `Result<Self>`: [`symmetrize_centres`](Model::symmetrize_centres),
    [`symmetrize_model_and_centres`](Model::symmetrize_model_and_centres).
  - A collinear pair, returning `Result<CollinearModel<3, R>>`:
    [`symmetrize`](CollinearModel::symmetrize) projects the full `CollinearSpinGroup`;
    [`symmetrize_unitary`](CollinearModel::symmetrize_unitary) accepts the same
    group, basis and parameter references but uses only unitary operations.
    Channel preservation/exchange is independent of antiunitarity.
- **Coplanar spin groups:** the same [`symmetrize_hamiltonian`](Model::symmetrize_hamiltonian)
  entry accepts a validated `CoplanarSpinGroup` or `CoplanarSpinSpaceGroup` on a
  spinful Model, including the detected full group with its spin-only
  anti-unitary partners or a closed unitary/mixed subgroup such as a
  zero-translation spin point group. `CoplanarSpinSpaceGroup` also exposes the
  spatial space-group projection and finite spin point group.
- **Band representations:** [`calculate_irrep`](Model::calculate_irrep),
  [`calculate_irrep_for_group`](Model::calculate_irrep_for_group).

</details>
"
)]
#![cfg_attr(
    not(feature = "cryspglib"),
    doc = "
Enable the `cryspglib` feature to include the crystal and Hamiltonian symmetry branch.
"
)]

//!
//! ## Mathematical foundation
//!
//! The tight-binding Hamiltonian in second-quantized form:
//!
//! ```math
//! H = \sum_{i,j} t_{ij} c_i^\dagger c_j + \sum_i \epsilon_i c_i^\dagger c_i
//! ```
//!
//! where t_{ij} are hopping parameters and epsilon_i are on-site energies.
//!
//! In [`Gauge::Lattice`], with fractional reciprocal coordinates and cell indices:
//!
//! ```math
//! H_{mn}(\mathbf{k}) = \sum_{\mathbf{R}} H_{mn}(\mathbf{R})\, e^{2\pi i \mathbf{k} \cdot \mathbf{R}}
//! ```
//!
//! `H[R,m,n] = ⟨m,0|H|n,R⟩`. In [`Gauge::Atom`], replace `R` in the phase
//! by `R + τ_n − τ_m`, using the centre of each basis state separately.
//!
//! For a nondegenerate band, with diagonal position and no broadening, the
//! charge Berry curvature uses Cartesian derivatives in the Atom gauge:
//!
//! ```math
//! \Omega_n(\mathbf{k}) = -2\,\operatorname{Im}\sum_{m\neq n}
//! \frac{\bra{n}\partial_{k_x} H\ket{m}\bra{m}\partial_{k_y} H\ket{n}}
//!      {(E_n - E_m)^2}
//! ```
//!
//! For charge currents [`Response::hall`] returns the occupation-weighted integral
//! over fractional momenta divided by the signed lattice determinant. For a
//! right-handed lattice the physical anomalous Hall conductivity is that
//! integral times `−e²/ℏ` (convert lattice length units as needed).
//!
//! ## Quick start
//!
//! The example below builds a nearest-neighbor graphene model, computes the band
//! structure and density of states, constructs a zigzag nanoribbon, and plots the
//! edge states.
//!
//! ```no_run
//! # use Rustb::error::Result;
//! # fn main() -> Result<()> {
//! use ndarray::prelude::*;
//! use num_complex::Complex;
//! use Rustb::{prelude::*, write_txt};
//!
//! // --- Build the graphene tight-binding model ---
//! let t1 = Complex::new(1.0, 0.0);     // nearest-neighbor hopping
//! let t2 = Complex::new(0.1, 0.0);     // next-nearest-neighbor hopping
//! let delta = 0.5;                     // staggered on-site potential
//!
//! // Honeycomb lattice vectors
//! let lat = arr2(&[[3.0_f64.sqrt(), -1.0], [3.0_f64.sqrt(), 1.0]]);
//! // Two sublattice sites in fractional coordinates
//! let orb = arr2(&[[0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0]]);
//!
//! let mut model = Model::<false, 2>::new(lat, orb, None)?;
//! model.set_onsite(&arr1(&[delta, -delta]), None)?;
//!
//! // Nearest-neighbor hoppings (A <-> B)
//! model.add_hop(t1, 0, 1, &array![0, 0], None)?;
//! model.add_hop(t1, 0, 1, &array![-1, 0], None)?;
//! model.add_hop(t1, 0, 1, &array![0, -1], None)?;
//!
//! // Next-nearest-neighbor hoppings (A-A and B-B)
//! for &(i, j) in &[(0, 0), (1, 1)] {
//!     for r in &[array![1, 0], array![0, 1], array![1, -1]] {
//!         model.add_hop(t2, i, j, r, None)?;
//!     }
//! }
//!
//! // --- Band structure along high-symmetry path G -> K -> M -> G ---
//! let nk = 1001;
//! let path = arr2(&[[0.0, 0.0], [2.0 / 3.0, 1.0 / 3.0], [0.5, 0.5], [0.0, 0.0]]);
//! let label = vec!["G", "K", "M", "G"];
//! let path = model.kpath(&path, nk)?;
//! let bands = model.energies(on(&path).parallel())?;
//! plot::bands(&path, &bands, &label, "graphene")?;
//!
//! // --- Zigzag nanoribbon and edge states ---
//! let U = arr2(&[[1.0, 1.0], [-1.0, 1.0]]);
//! let super_model = model.make_supercell(&U)?;
//! let zig_model = super_model.cut_piece(100, 0)?;
//! let path_edge = arr2(&[[0.0, 0.0], [0.0, 0.5], [0.0, 1.0]]);
//! let label_edge = vec!["G", "M", "G"];
//! let path_edge = zig_model.kpath(&path_edge, 501)?;
//! let edge_bands = zig_model.energies(on(&path_edge).parallel())?;
//! plot::bands(&path_edge, &edge_bands, &label_edge, "graphene_zig")?;
//!
//! // --- Density of states ---
//! let kmesh = KMesh::new([101, 101])?;
//! let axis = EnergyGrid::new(-3., 3., 1000)?;
//! let (energies, dos) = model.dos(&kmesh, &axis, 1e-2)?;
//! // Write DOS data to a text file
//! let dos_data = ndarray::stack![Axis(0), energies, dos];
//! write_txt(&dos_data, "dos.dat")?;
//! # Ok(())
//! # }
//! ```

pub mod atom_struct;
#[cfg(feature = "cryspglib")]
pub mod crystal_symmetry;
pub mod cut;
pub mod derivatives;
pub mod edelstein;
mod eigenpairs;
pub mod error;
pub mod fermi_surface;
pub mod floquet;
/// Test-only time-grid reference the Floquet coefficient tests cross-check against.
#[cfg(test)]
pub(crate) mod floquet_test;
pub mod generics;
pub mod geometry;
#[cfg(feature = "cryspglib")]
pub mod hamiltonian_symmetry;
#[path = "Hubbard.rs"]
pub mod hubbard;
pub mod io;
#[cfg(feature = "cryspglib")]
pub mod irrep_analysis;
pub mod keldysh;
pub mod kpath;
pub mod kplane;
pub mod kpoints;
pub mod magnetic_field;
pub mod magnon;
pub mod math;
pub mod model;
// The only module allowed to call raw BLAS/LAPACK routines.
#[allow(unsafe_code)]
pub mod ndarray_lapack;
pub mod orbital_angular;
pub mod output;
pub mod phy_const;
pub mod plot;
pub mod quantum_geometry;
pub mod query;
pub mod response;
pub mod solve_ham;
pub mod surfgreen;
pub mod thermodynamics;
pub mod unfold;
pub mod velocity;
pub mod wannier90;
pub use crate::atom_struct::{Atom, AtomId, AtomType, OrbProj, OrbitalId};
#[cfg(feature = "cryspglib")]
pub use crate::crystal_symmetry::{
    CrystalSymmetryDataset, CrystalSymmetryOperation, ExternalFields, HighSymmetryKPoint,
    IrreducibleKMesh, MagneticCrystalSymmetry, MagneticGroupType, MagneticTableColumns,
    SymmetryParameters,
};
pub use crate::cut::*;
pub use crate::derivatives::*;
pub use crate::edelstein::*;
pub use crate::eigenpairs::Eigenpairs;
pub use crate::error::{Result, TbError};
pub use crate::fermi_surface::*;
pub use crate::floquet::*;
#[cfg(feature = "cryspglib")]
pub use crate::hamiltonian_symmetry::{
    AtomicOrbitalBasis, BasisActionContext, BasisRepresentationError, BasisSymmetryRepresentation,
    CellShiftAction, CenterResolvedBasis, FinalMagneticGroup, HamiltonianCompatibility,
    HamiltonianResidual, HamiltonianResidualWitness, HamiltonianSymmetrizationParameters,
    HamiltonianSymmetrizationTarget, HamiltonianSymmetryCandidates,
    HamiltonianSymmetryCompleteness, HamiltonianSymmetryReport, HamiltonianSymmetryRequest,
    HamiltonianSymmetryTolerances, IdentifiedMagneticSubgroup, LocalizedBasisAction,
    OperationHamiltonianCheck, OperationHamiltonianStatus, ScalarSiteBasis,
};
pub use crate::hubbard::*;
pub use crate::io::*;
#[cfg(feature = "cryspglib")]
pub use crate::irrep_analysis::{
    IrrepBandReport, IrrepCalculationOptions, IrrepCalculationReport, IrrepCharacter,
    IrrepHamiltonianOperationDiagnostic, IrrepKPointReport, IrrepMultiplicity,
};
pub use crate::keldysh::{
    BondExchange, ExchangeBond, Keldysh, KeldyshBath, KeldyshGreen, SpinVertex,
};
pub use crate::kpath::*;
pub use crate::kplane::*;
pub use crate::kpoints::*;
pub use crate::magnon::{
    ExchangeParams, Magnon, MagnonContour, MagnonSambe, SpiralOrder, ToMagnon,
};
pub use crate::math::*;
pub use crate::model::*;
pub use crate::output::*;
pub use crate::quantum_geometry::*;
pub use crate::query::{Batch, EnergyWindow, Point, at, on};
pub use crate::response::*;
pub use crate::solve_ham::Solve;

/// Common model, sampling, solver and observable interfaces. Bring traits such
/// as [`Solve`] and [`Kpath`] into scope with `use Rustb::prelude::*;`.
pub mod prelude {
    pub use crate::{
        Atom, AtomId, AtomType, BandDerivatives, Batch, BondExchange, Channels, CollinearModel,
        Conditions, CubicEdelsteinResult, CubicRefinement, CutModel, Driven, Eigenpairs,
        EnergyGrid, EnergyWindow, ExchangeBond, ExchangeParams, FieldSymmetry, Floquet,
        FloquetDrive, FloquetEffectiveOptions, FloquetTruncation, Gauge, HasRMatrix, HubbardModel,
        Integration, KMesh, KPath, KPlane, Keldysh, KeldyshBath, KeldyshGreen, Kpath, LightMode,
        Magnon, MagnonSambe, Model, NoRMatrix, Occupation, OrbProj, OrbitalId, Parameters, Point,
        RMatrixData, Response, Result, Sampling, Solve, SpinDirection, SpinVertex, SurfGreen,
        SurfaceSpectrum, TbError, ToMagnon, at, on, plot,
    };
    #[cfg(feature = "cryspglib")]
    pub use crate::{AtomicOrbitalBasis, BasisSymmetryRepresentation, SymmetryParameters};
}
pub use crate::surfgreen::*;
pub use crate::thermodynamics::*;
#[cfg(feature = "cryspglib")]
pub use cryspglib::spin_group::{
    CollinearAction, CollinearMoments, CollinearSpinGroup, CoplanarAction, CoplanarOrder,
    CoplanarSpatialOperation, CoplanarSpatialSpaceGroup, CoplanarSpinGroup, CoplanarSpinPointGroup,
    CoplanarSpinPointOperation, CoplanarSpinSpaceGroup, CoplanarSpinSpaceGroupError,
    SpinTolerances, coplanar_spin_space_group, detect_collinear_spin_group,
    detect_coplanar_spin_group, detect_coplanar_spin_space_group, validate_collinear_spin_group,
    validate_coplanar_spin_group, validate_coplanar_spin_space_group,
};

// --- BLAS/LAPACK 后端（互斥，只能开一个） ---
//
// `ndarray-linalg` 默认不链接任何后端，而且多个后端同时启用时会在
// `intel-mkl-src`/`openblas-src`/`netlib-src` 或本 crate 的
// `ndarray_lapack` 中产生重复符号/重复 extern crate。这里在 const
// 求值阶段强制“有且仅有一个后端”。
const _: () = {
    let backends = cfg!(feature = "intel-mkl-static") as usize
        + cfg!(feature = "intel-mkl-system") as usize
        + cfg!(feature = "openblas-static") as usize
        + cfg!(feature = "openblas-system") as usize
        + cfg!(feature = "netlib-static") as usize
        + cfg!(feature = "netlib-system") as usize;
    assert!(
        backends <= 1,
        "Rustb: enable exactly one BLAS/LAPACK backend feature (intel-mkl-static, intel-mkl-system, openblas-static, openblas-system, netlib-static, netlib-system); they are mutually exclusive"
    );
    assert!(
        backends >= 1,
        "Rustb: no BLAS/LAPACK backend selected. Enable one backend feature (e.g. --features openblas-system or --features intel-mkl-system)"
    );
};

// --- 可选高性能分配器（互斥，只能开一个 feature） ---
#[cfg(all(feature = "mimalloc", feature = "jemalloc"))]
compile_error!("mimalloc and jemalloc are mutually exclusive — enable only one.");

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(all(feature = "jemalloc", not(feature = "mimalloc")))]
#[global_allocator]
static GLOBAL: jemallocator::Jemalloc = jemallocator::Jemalloc;

#[cfg(test)]
mod tests;
