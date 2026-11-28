# Repository Guidelines

Project-wide instructions for coding agents working in Rustb. This file covers
the development workflow, architecture, and physics conventions. Read the
sections relevant to a change in full, even if the initial context contains
only an excerpt of this file.

## Code review before commit (mandatory)

Before committing any code change or new code, run an adversarial review loop and do not commit until it converges:

1. Spawn a review agent (subagent) to review the diff. The reviewer must raise concrete, detailed questions and challenges — physics/sign/convention correctness, thread-safety, determinism, edge cases, test adequacy — not merely approve.
2. The main agent examines each challenge and either ACCEPTS it (fix the issue) or REBUTS it (with explicit reasoning why it is not a problem).
3. After applying accepted fixes, re-run the review loop (a fresh review agent on the updated changes).
4. Repeat until every challenge is resolved and both sides are convinced. Only then commit or otherwise finalize the change.

---

## Project Overview

Rustb is a Rust library for tight-binding model calculations in condensed matter physics. It computes band structures, density of states, transport properties (Hall conductivity, nonlinear responses), topological invariants (Chern numbers, Wilson loops), and surface states using Green's functions.

- **MSRV**: 1.90.0 (edition 2024)
- **Repo**: https://github.com/LiuyichenYanwushang/Rustb
- **Error handling**: Uses `thiserror` for `TbError` enum.
- **Docs**: `docs-header.html` loads KaTeX to render LaTeX in rustdoc and supplies custom CSS. Rustdoc has no math-markdown extension, so formula sources in doc comments and `include_str!` markdown must be pre-escaped for the CommonMark pass; the convention is documented at the top of the `docs-header.html` script block.
- **Version**: 0.7.3. crates.io publishes 0.7.0 and 0.7.1 (2026-08-15 UTC); 0.7.2 and 0.7.3 are not on the registry.
- **SKILLS.md**: Practical usage guide with code examples for the entire crate. When adding or changing any public API, update that file as well.

> **Note**: README.md and SKILLS.md both use the current const-generic API.

## Project Structure & Module Organization

Core source lives in `src/`; [lib.rs](<src/lib.rs>) re-exports the public API and
contains integration-style tests. [model.rs](<src/model.rs>) defines
`Model<SPIN, DIM, R>`, with implementations under [model/](<src/model/>):
[build.rs](<src/model/build.rs>) handles construction and hopping setup,
[edit.rs](<src/model/edit.rs>) handles structural edits, and
[supercell.rs](<src/model/supercell.rs>) handles supercells.
[physics.rs](<src/model/physics.rs>) contains Bloch Hamiltonian and DOS methods.
Response calculations live in [response/](<src/response/>) and
[quantum_geometry.rs](<src/quantum_geometry.rs>); [surfgreen.rs](<src/surfgreen.rs>) implements surface Green
functions, and `wannier90.rs` handles Wannier90 input. Examples are declared in
`Cargo.toml` and stored under `examples/<name>/main.rs`. Test outputs are under
`tests/`; benchmarks are in `benches/`; rustdoc assets are in `docs/` and
`docs-header.html`.

## Coding Style & Naming Conventions

Use `cargo fmt` before committing and keep code idiomatic Rust with four-space
indentation. Follow the current const-generic API documented below:
`Model::<false, 2>`, `Model<SPIN, DIM, HasRMatrix>`, and trait implementations of
the form `impl<const SPIN: bool, const DIM: usize, R: RMatrixData>`.
Prefer `TbError`/`Result` over panics in library code. Keep module names
lowercase except for existing compatibility files such as `SKmodel.rs`.

### 如无必要，勿增实体

Prefer direct implementations and modest duplication when they make the code
clearer. Do not add a trait, helper, wrapper, configuration type, or dependency
merely to remove a few repeated lines or accommodate hypothetical future uses.
Every new abstraction must solve a concrete problem in the current task and
justify its additional API and maintenance cost. In particular, explicit
`Model<true, ..>` and `Model<false, ..>` implementations are acceptable; do not
introduce a type-dispatch hierarchy solely to avoid writing both. This principle
does not justify dropping necessary validation, error handling, or regression
tests.

## Testing Guidelines

Place focused unit tests near the implementation in `#[cfg(test)] mod tests`,
using names like `test_gen_kmesh` or `test_build_model_with_f_orbital`. Use
`cargo test --release --features openblas-system -- --nocapture` when
inspecting numerical or plotting output. If a change affects BLAS/LAPACK
behavior, also run `cargo testall` (alias passes `intel-mkl-system`) when an
Intel MKL system backend is available.

## Commit & Pull Request Guidelines

Use Conventional Commit prefixes such as `fix:`, `feat:`, `refactor:`, `bench:`,
and `docs:`. Keep commit subjects imperative and scoped to one change. Pull
requests should describe the physics/API behavior changed, list commands run,
note selected backend features, and include plots or regenerated artifacts
when output files under `tests/` or `examples/` are intentionally updated.
Avoid broad rewrites of generated test outputs unless the requested change
requires refreshing them.

## 0.7.x Refactor Summary

The 0.7 line, first published as 0.7.0, follows the crates.io 0.6.7 release
and deliberately breaks the previous response API. The central design rule is that
physics workflows end in an ordinary
`Model<SPIN, DIM, R>` whenever that is physically meaningful. Solver-specific
wrappers hold input data and iteration policy; they do not create parallel
model hierarchies with duplicated band, geometry, or response methods.

### Hubbard unrestricted Hartree-Fock

- `HubbardModel<DIM, R>` wraps a spinful `Model<true, DIM, R>` plus one on-site
  `U_i` per physical orbital. It is an input/solver type, not a replacement for
  `Model`.
- `solve_hartree_fock(&MeanFieldParams<DIM>)` is the only mean-field solve
  entry point. It performs non-collinear unrestricted Hartree-Fock using the
  complete local `2 x 2` spin-density matrix. Both diagonal Hartree terms and
  off-diagonal Fock spin-flip terms are updated self-consistently.
- `MeanFieldConstraint::FixedChemicalPotential` keeps the supplied chemical
  potential fixed during iteration. `FixedInitialFilling` first computes the
  bare-model filling at `reference_mu`, on the requested k-mesh and with the
  requested occupation, then solves for a chemical potential that preserves
  that filling at every iteration. This is the preferred mode when the
  mean-field bands move, especially for metals.
- `MeanFieldParams` owns the numerical policy: `[usize; DIM]` k-mesh,
  thermodynamic constraint, `Occupation`, iteration limit, density tolerance,
  linear mixing, and the initial collinear or non-collinear magnetic seed.
- The converged chemical potential is subtracted from the final Hamiltonian,
  so `solve_hartree_fock` returns a normal `Model<true, DIM, R>` whose Fermi
  level is at zero. Magnetization is already encoded in its spin-dependent
  one-particle Hamiltonian and can be measured with ordinary `Model` spin
  expectation APIs such as `spin_moment`.
- Failure to converge is reported as `TbError::MeanFieldNotConverged`; invalid
  thermodynamic, mesh, interaction, or iteration parameters return structured
  errors rather than panicking.

### Shared thermodynamics and metallic calculations

- All occupation-dependent workflows use the same `Occupation` enum:
  `ZeroTemperature`, `FermiDirac { temperature_kelvin }`, or
  `FermiSmearing { width }`. Temperatures are kelvin; Hamiltonian energies and
  smearing widths are electronvolts.
- Exact zero-temperature occupations are step functions. A direct k-sum of a
  Fermi-surface derivative cannot represent the resulting Dirac delta and
  therefore requires finite `FermiDirac`/`FermiSmearing`; an energy-cut method
  should be used when the exact zero-temperature Fermi surface is required.
- For metallic Hubbard calculations, use a converged k-mesh and small finite
  smearing (or physical temperature), normally together with
  `FixedInitialFilling`. The target electron count is computed once from the
  bare model instead of being guessed independently.

### Magnon exchange extraction

- Prefer `Magnon::from_model(&source, &params) -> Result<Magnon<DIM>>` for
  `Model<true, DIM, R>` or `CollinearModel<DIM, R>`, borrowing either source.
  Public `ToMagnon<const DIM: usize>` exposes
  `to_magnon(&self, &ExchangeParams) -> Result<Magnon<DIM>>` and owns the sole
  numerical implementation per source. The constructor binds `ToMagnon<DIM>`;
  it and the retained inherent `to_magnon` methods forward to that trait method.
  Neither constructor calls nor concrete method syntax need a trait import;
  `ToMagnon` remains public for generic bounds and UFCS. For separate channels,
  construct `CollinearModel::new(up, down)?`, then call
  `Magnon::from_model(&pair, &params)?`. Migration removes
  `Magnon::from_collinear` without a compatibility alias.
- Inputs must share one energy reference with the common Fermi level at zero;
  do not independently shift the two channels. Although the pair constructor
  allows independent supports, magnon extraction requires identical ordered
  `hamR` arrays and rejects differences. Extraction retains up-channel geometry,
  common atoms and the `atom_of_site` mapping. The exchange algorithms and
  differing-centre warning are unchanged.

### Unified response APIs

- Every Brillouin-zone response takes one shared `Parameters<DIM>` structure
  and returns one named `*Result` structure. `Parameters` holds exactly the
  three fields those methods genuinely share: `conditions` (`t_kelvin`,
  `mu_ev`, `omega_ev`, each `Sampling::Fixed` or `Sampling::Values`), `kmesh`
  and `integration`. Nothing is defaulted.
- Choices a single method reads are parameters of that method, never fields of
  the shared structure: `directions` (`[[f64; DIM]; 2]`, or
  `[[f64; DIM]; 3]` in `(current, field_1, field_2)` order), `eta_ev: f64`,
  `spin: Option<SpinDirection>` and `field_symmetry`. A caller therefore never
  states a value the method ignores, and a request the method cannot honor
  (a spin current for a charge-only response) is a compile error rather than a
  runtime rejection. `eta_ev` is required wherever a denominator is broadened
  and absent from `intrinsic_nonlinear_hall`, which broadens none.
- `Parameters::rank2`/`rank3`, `ResponseOptions`, and the empty-`direction`
  sentinel for the full optical tensor do not exist. A full Cartesian optical
  tensor is requested through `optical_conductivity_tensor`, which shares its
  diagonalization and band tracking with the component entry point.
- At most one axis may be `Sampling::Values`; it is evaluated from one shared
  k-mesh preparation, so eigenstates, velocity kernels and band tracking are
  computed once regardless of the sample count. Sampling several axes is
  rejected before any k-mesh work. A Cartesian product of axes would need a new
  entry point returning a multi-dimensional result.
  Weighting and integration costs still grow with the number of samples;
  temperature scans repeat cuts/convolutions or quadrature on shared vertices.
- Results carry `axis: ResponseAxis` rather than a copied chemical-potential
  grid. The occupation-weighted per-k helpers
  (`occupied_berry_curvature_at`/`_on`) require every axis `Fixed` and reject a
  sampled axis instead of ignoring it; the band-resolved per-k methods take no
  thermodynamic state at all, so nothing can be sampled into them. `eta_ev` is
  an explicit argument of every entry point that broadens a denominator, and is
  absent from `intrinsic_nonlinear_hall`, which broadens none.
- DC responses require `omega_ev: Sampling::Fixed(0.0)`. Optical conductivity,
  quantum geometry and intrinsic nonlinear Hall have no `spin` argument, so a
  spin-current request for them is a compile error rather than a runtime
  rejection; `hall_conductivity`, `extrinsic_nonlinear_hall` and the Berry
  helpers take `spin: Option<SpinDirection>` and a spinless model returns
  `TbError::SpinNotAllowed`. Direct nonlinear Hall requires a finite
  Fermi-window peak `0.25 / (k_B T)` at every sample, rejecting zero widths or
  overflowing peaks before k-mesh preparation. Subnormal widths with finite
  peaks remain valid.
- The supported entry points are `hall_conductivity`, `quantum_geometry`,
  `optical_conductivity`, `optical_conductivity_tensor`,
  `extrinsic_nonlinear_hall`, and `intrinsic_nonlinear_hall`. Algorithm choice
  belongs in the shared `Integration` enum (`Direct`/`Simplex`/`EnergyCut`)
  instead of being encoded in alternate method names.
- Direction arrays replace the old `DirectionPair`/`NonlinearHallDirections`/
  `OpticalDirections`: rank-2 responses take two rows, rank-3 responses take
  three in `(current, field_1, field_2)` order. The row count is part of the
  parameter type, so a wrong rank no longer compiles. `spin` replaces
  `CurrentOperator`, `conditions.t_kelvin` replaces `Occupation` at the
  response boundary, and `FieldSymmetry` (an explicit argument of
  `extrinsic_nonlinear_hall`) selects ordered or symmetrized nonlinear field
  indices.
- Direct, simplex, and energy-cut paths share the same gauge-invariant response
  kernels and Cartesian reciprocal-space normalization. `optical_conductivity`
  returns one projected component from a 2-row direction array;
  `optical_conductivity_tensor` returns the full ordered `DIM x DIM` Cartesian
  tensor from the same shared preparation.
- Raw `VertexKernel`, band tracking, simplex construction, quadrature, and
  energy-cut helpers are crate-private numerical machinery. Do not expose them
  as compatibility APIs; extend the parameter/result layer instead.

### Breaking migration rules

- Legacy method families such as `Hall_conductivity*`, the old optical and
  nonlinear conductivity variants, tuple return values, and
  `solve_mean_field` were removed rather than deprecated. Update callers to
  the parameterized lowercase entry points and `solve_hartree_fock`.
- New public physics configuration should normally be a parameter structure
  with validation near the API boundary. Avoid long positional argument lists,
  bool switches, and duplicated direct/simplex method names.
- README.md, SKILLS.md, rustdoc examples, executable examples, tests, and
  benchmarks are part of the API migration. Any future public signature or
  convention change must update all of them in the same commit.

### Other 0.7 work in this development batch

- Floquet support now covers Peierls-Sambe models, quasienergy folding, and a
  validated van Vleck effective-model path that also returns an ordinary
  `Model`.
- Magnon models optionally carry the crystal: `Magnon::atoms` plus an
  injective `atom_of_site` mapping, filled by the exchange extraction and the
  TB2J reader, round-tripped by metadata format version 2. It is recorded so
  that symmetry, supercell and atom-resolved analysis can use it; the
  spin-wave solver itself reads only positions, spins and reference axes.
- Optional allocator features, stricter validation/error variants, response
  integration diagnostics, and benchmark baselines were updated alongside the
  public API consolidation.

## Common Commands

### Building
```bash
cargo build --features openblas-system
cargo build --features intel-mkl-static   # Intel MKL
cargo build --features openblas-static    # OpenBLAS
cargo build --release --features openblas-system
```

### Testing
```bash
cargo test --release --features openblas-system                # always use --release for numerics
cargo test --release --features intel-mkl-system              # with MKL
cargo test --release --features openblas-system graphene       # single test
cargo test --release --features openblas-system -- --nocapture
```

Simplex-quadrature tests involve heavy floating-point loops (band tracking,
K-quadrature, energy-cut).  Debug builds are 10-50x slower and can cause
timeouts.  Always test with `--release`.

Tests generate PDF plots via gnuplot (`pdfcairo` terminal).

### Development
```bash
cargo fmt
cargo clippy --features openblas-system
cargo bench --features openblas-system               # criterion benchmarks
cargo bench --features intel-mkl-system             # criterion benchmarks
cargo mydoc                                          # cargo doc --open --no-deps --features openblas-system
cargo testall                                        # cargo test --release --features intel-mkl-system
cargo runexample <name>                              # cargo run --features intel-mkl-system --example <name>
```

Custom aliases (`mydoc`, `testall`, `runexample`) are defined in `.cargo/config.toml`.
`mydoc` hardcodes `openblas-system`; `testall` and `runexample` hardcode
`intel-mkl-system`. Cargo merges extra `--features` instead of replacing
alias-injected ones, so do not combine an alias with another backend feature.
To use a different backend, invoke `cargo doc`/`cargo test`/`cargo run`
directly with `--features <backend>` (or edit the alias).

## BLAS/LAPACK Backend

Rustb has no default BLAS/LAPACK backend; every build, test, and doc command
must select exactly one backend feature. The previous `openblas-system`
default was removed after 0.7.1, so code upgrading from 0.7.1 must add a
backend feature explicitly.

| Feature | Backend |
|---------|---------|
| `intel-mkl-static` | Intel MKL (best x86_64 perf) |
| `openblas-static` | OpenBLAS |
| `netlib-static` | Reference netlib |
| `intel-mkl-system` | System-installed MKL |
| `openblas-system` | System-installed OpenBLAS |
| `netlib-system` | System Netlib |

---

## Core Architecture

### `Model<SPIN, DIM, R>` — central data structure

Three compile-time generics replace what were historically runtime fields:

```rust
pub struct Model<
    const SPIN: bool = false,
    const DIM: usize = 3,
    R: RMatrixData = NoRMatrix,
> {
    pub lat: Array2<f64>,     // real-space lattice vectors (rows)
    pub orb: Array2<f64>,     // fractional centres (rows): nsta rows, spin-major when spinful
    pub rmatrix: R,           // NoRMatrix = ZST, HasRMatrix = Array4 newtype
    // ...
}
```

- `DIM` defaults to 3. `dim_r()` returns `DIM`.
- `R` defaults to `NoRMatrix` (zero-sized). `HasRMatrix(Array4)` stores position matrix elements.
- Hot-path `match DIM { 1 => ..., 2 => ..., 3 => ... }` is compile-time eliminated.
- Hot-path `if <R as RMatrixData>::HAS_RMATRIX { ... }` is compile-time eliminated.
- `SurfGreen` is non-generic and stores `spin: bool` and `dim_r: usize` (converted from const generics); its `orb` keeps all `nsta` state centres.

### Other key types

- **`CollinearModel<DIM, R>`** (crate root): `new(up, down)` owns and validates
  two `Model<false, DIM, R>` values with exactly equal `lat` and ordered `Atom`
  metadata, including IDs and optional moments. Orbital counts and ordered
  `orb_projection` (orbital types and order) must also be exactly equal. It stores
  two owned models; common metadata is an equality invariant, not physically
  deduplicated storage. Only orbital centres may differ among basis metadata;
  `ham`, `hamR`, and `rmatrix` remain independent.
  `up()`/`down()` borrow channels; `lat()`/`atoms()` borrow common values from up;
  `into_channels()` returns the owned `(up_model, down_model)` tuple. Model-style
  getters are `dim_r`, `has_rmatrix`, `natom`, `norb`, `nsta`, `atom_list`,
  `atom_position`, and `rec_lat`. Preserve the shared single-channel spinless
  count: `pair.nsta() == pair.norb() == pair.up().norb() == pair.down().norb()`,
  never summed or doubled. Atom queries use common metadata; reciprocal vectors are rows
  satisfying `B Aᵀ = 2π I`. The existing `Kpath` trait is implemented on the pair:
  import `Rustb::Kpath`, as for `Model`; use the common lattice and shared
  validation/sampler, with path distances omitting `2π`. Keep orbital/Hamiltonian
  queries explicit on `up()`/`down()`; do not forward mutations or add `Deref`,
  wrappers, or a parallel query trait. All eight `Solve` counterparts are
  inherent methods with the same arguments:
  `solve_band_onek`, `solve_band_range_onek`, `solve_band_all`, and
  `solve_band_all_parallel` return `Result<(E_up, E_down)>`; `solve_onek`,
  `solve_range_onek`, `solve_all`, and `solve_all_parallel` return
  `Result<((E_up, C_up), (E_down, C_down))>`, always in up/down order.
  Preserve single-channel shapes and each channel's Atom-gauge row-ket
  convention, independently sorted at each k-point, without alignment, tracking,
  or mixing. Parallel methods parallelize k-points, not the two channels.
  `to_spinful(&self) -> Result<Model<true, DIM, R>>` is a one-way storage
  conversion, leaving the pair unchanged. It preserves each spin's centres in
  `[up; down]` state order and common atoms, `OrbitalId`s and projections once;
  `norb` is unchanged and `nsta` doubles. Union the independent supports with
  `R = 0` first and all other vectors lexicographically ordered, zero-fill
  missing channel blocks and sum duplicate translations. Embed `H` and every
  full `HasRMatrix` position block diagonally in spin; `NoRMatrix` stays
  storage-free. Do not invent SOC/spin-flips or add a reverse conversion API.
  `make_supercell(&Array2<f64>)` expands both channels with one integer matrix
  and revalidates the shared structural invariant; channel-local hopping and
  spin-centre data expand independently. `floquet_effective_recursive_model`
  mirrors the optimized `floquet_effective_model` entry for the experimental
  Bernoulli recursion, applying it per channel.
- **`Gauge`**: `Atom` (orbital positions in phase) or `Lattice` (only R vectors).
- **`RMatrixData`**: Trait — `HasRMatrix` (Deref to Array4) or `NoRMatrix` (ZST, literally no field).
- **`SpinDirection`**: `X/Y/Z` Pauli matrices; `Option<SpinDirection>::None`
  selects the spin-independent identity term.
- **`Dimension`**: Enum `one=1/two=2/three=3` for serde compat, NOT stored in Model.

### Trait hierarchy

```
Velocity  (src/velocity.rs)          → v_α(k) operator
  ├─ BerryCurvature (src/response/traits.rs) → AHC, spin Hall, nonlinear Hall
  │    ├─ intrinsic NLH (src/response/nonlinear)
  │    └─ extrinsic NLH (src/response/nonlinear)
  └─ QuantumGeometry (src/quantum_geometry.rs) → QGT, quantum metric

Floquet (src/floquet.rs)             → Sambe Hamiltonian, quasienergies, van Vleck effective model

FermiSurface / FermiSurfacePlane (src/fermi_surface.rs)
Berry (src/geometry.rs)              → Wilson loops, Berry phase, Wannier centres
CutModel (src/cut.rs)                → slab/ribbon (cut_piece), dot (cut_dot)
MagneticField (src/magnetic_field.rs)
Unfold (src/unfold.rs)
CrystalSymmetry (src/crystal_symmetry.rs, feature `cryspglib`)
  → Atom-based SG/MSG, effective symmetry under optional E/B fields,
    character tables, high-symmetry k points, irreducible meshes
Model::check_hamiltonian_symmetry (src/hamiltonian_symmetry.rs, feature `cryspglib`)
  → exact real-space operation residuals, validated localized sewing actions,
    and setting-aware residual UNI/BNS magnetic-group identification
Model::symmetrize_hamiltonian (src/hamiltonian_symmetry.rs, feature `cryspglib`)
  → validated magnetic Reynolds projection returning a new Model
```

All trait impls: `impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Trait for Model<SPIN, DIM, R>`.

### Key source files

| File | Purpose |
|------|---------|
| [model.rs](<src/model.rs>) | `Model<SPIN, DIM, R>` struct and public facade |
| [model/types.rs](<src/model/types.rs>) | `Gauge`, `Dimension`, `SpinDirection` |
| [model/access.rs](<src/model/access.rs>) | `AtomView`, `OrbitalRef`, typed atom/orbital access |
| [model/rmatrix.rs](<src/model/rmatrix.rs>) | `RMatrixData`, `HasRMatrix`/`NoRMatrix` |
| [model/validate.rs](<src/model/validate.rs>) | `Model::validate()` and structural invariants |
| [model/wire.rs](<src/model/wire.rs>) | Private serde wire format and validated deserialization |
| [model/build.rs](<src/model/build.rs>) | Model construction: `tb_model()`, hopping and on-site setup |
| [model/edit.rs](<src/model/edit.rs>) | Typed orbital/atom edits, removal and reordering |
| [model/supercell.rs](<src/model/supercell.rs>) | `make_supercell()`, integer-lattice and gauge-normalization helpers |
| [model/operators.rs](<src/model/operators.rs>) | Model-basis spin and local orbital-angular-momentum operators |
| [model/physics.rs](<src/model/physics.rs>) | Bloch Hamiltonians (`gen_ham()`, `gen_ham_batch()`) and `dos()` |
| `velocity.rs` | `Velocity` trait — `gen_v()` with rmatrix commutator; `gen_v_projected()` fuses direction-weight projection |
| `response/` | Public parameter/result APIs plus private direct-sum and simplex machinery |
| `response/primitives.rs` | Internal `compute_velocity_kernel` band-basis velocity elements |
| `response/types.rs` | Internal `VertexKernel`, `TrackedSimplex`, `SimplexDiagnostics` |
| `response/quadrature.rs` | 2D/3D symmetric quadrature rules, barycentric interpolation |
| `response/tracking.rs` | Band tracking (overlap → greedy assign → permute) + simplex builders |
| `response/kernel.rs` | Berry/QGT, optical, dipole kernel evaluators at quadrature points |
| `response/energy_cut.rs` | 2D/3D energy-cut (AHC, dipole, intrinsic), hybrid + K-quadrature |
| `response/linear.rs` | Berry curvature + quantum metric simplex integration |
| `response/nonlinear.rs` | Berry dipole + intrinsic/extrinsic NLH |
| `response/optical.rs` | Optical conductivity simplex integration |
| `quantum_geometry.rs` | `QuantumGeometry` trait — QGT, quantum metric |
| `geometry.rs` | `Berry` trait — Berry phase, Wilson loops, Wannier centres |
| `surfgreen.rs` | Surface Green's function (Sancho-Rubio iterative method) |
| `wannier90.rs` | Wannier90 I/O; the requested `R` type controls whether `_r.dat` is loaded |
| `cut.rs` | `CutModel` trait — slab (`cut_piece`), dot/edge (`cut_dot`) |
| `fermi_surface.rs` | `FermiSurface`/`FermiSurfacePlane` traits; BXSF export; `write_spin_frmsf` for altermagnets |
| [floquet.rs](<src/floquet.rs>) | Floquet public types, trait and model-construction facade |
| [floquet/coefficients.rs](<src/floquet/coefficients.rs>) | Private Peierls coefficients, matching link validation and harmonic cache |
| [floquet/position.rs](<src/floquet/position.rs>) | Uniform full projected-position harmonics and bare output embedding |
| [floquet/kspace/](<src/floquet/kspace/>) | Production zero-aliasing spatial FFT convolution |
| [floquet/real_space.rs](<src/floquet/real_space.rs>) | Real-space support utilities and focused test references |
| [floquet/tests.rs](<src/floquet/tests.rs>) | Floquet unit tests and independent numerical checks |
| `ndarray_lapack.rs` | LAPACK bindings + safe `zaxpy()` BLAS wrapper |
| `lib.rs` | Crate root, re-exports, integration tests |
| `solve_ham.rs` | Parallel diagonalization (`solve_all_parallel`, `solve_range_onek`) |
| `kpoints.rs`/`kpath.rs`/`kplane.rs` | k-mesh/k-path/k-plane generation |
| `output.rs` | gnuplot plotting |
| [model/utils.rs](<src/model/utils.rs>) | Public `find_R()` lattice-vector lookup, `remove_row()` and `remove_col()` |
| `math.rs` | `comm()`, `anti_comm()`, `gauss()` smearing |
| `atom_struct.rs` | `Atom` and `OrbProj` types |
| `crystal_symmetry.rs` | Optional `cryspglib` adapter; structure and field-effective symmetry |
| `hamiltonian_symmetry.rs` | Exact Hamiltonian covariance, residual MSG identification, and forced Hamiltonian symmetrization |
| `irrep_analysis.rs` | Parallel high-symmetry-k band characters and magnetic corep identification |
| `error.rs` | `TbError` enum, `Result` alias |
| `generics.rs` | Numeric abstractions, `SpinDirection::from_index` |
| `phy_const.rs` | Physical constants: `e`, `ħ`, `μ_B`, `Φ₀`, quantum of conductance |
| `io.rs` | Text-file output helpers |

Canonical public modules are `Rustb::model::physics` and `Rustb::model::utils`.
Doc-hidden `model_physics`/`model_utils` aliases remain under both
`Rustb::model` and the crate root. Root `find_R`/`remove_row`/`remove_col` imports
and all inherent `Model` calls are unchanged.

### Conventions

- **k-points**: Fractional reciprocal coordinates; phase = `exp(2πi k·R)`.
- **k-paths**: Model, surface, and unfolding callers share validation and
  node-preserving interpolation in `kpath.rs`. Distances omit `2π`. Unfolding
  uses the primitive lattice `U⁻¹ · lat` before mapping samples by `k · Uᵀ`;
  do not substitute the supercell metric or duplicate the sampler.
- **Orbital positions**: Fractional coords, one row per basis state in `orb`.
  A spinless model has `norb` rows; a spinful model has `2 * norb` rows ordered
  as all spin-up states then all spin-down states, and the two blocks have
  independent centres. `norb()` counts the paired orbital labels shared by
  atoms and `orb_projection`; `nsta()` counts states. Never index a centre with
  `state % norb`. `Model::tb_model` takes the common `norb` centres and copies
  them; `Model::tb_model_with_state_centres` takes every state row.
- **Lattice vectors**: Stored as rows of `Model::lat`; Cartesian row
  coordinates are `fractional.dot(lat)`.
  Reciprocal vectors via `Model::rec_lat()` (rows = reciprocal vectors,
  formula `B = 2π·(Aᵀ)⁻¹`).
- **Eigenbasis transformation**: internal full-spectrum calculations use
  `ndarray_lapack::eigh_full`, which packs any logical layout into column-major
  storage and returns ket coefficients in rows: `C[band, basis]`. Public `Solve`
  methods use the same convention: `H C^T = C^T diag(E)` and `C* O C^T` for
  operators. Energies ascend independently at each input k-point; no band
  tracking or phase alignment is performed by `Solve`. Raw ndarray-linalg
  C-layout complex eigenvectors have different transpose/conjugation behavior;
  retain independent test oracles and rerun complex residual/layout checks when
  upgrading that dependency. `ndarray_linalg::conjugate` is conjugate transpose.
- **Solver errors**: every `Solve` method returns `Result`. Propagate with `?`
  in fallible callers; never turn an eigensolver error into a panic inside
  `Solve`. Validate model and k-points once per batch before scheduling work.
  Energy-window bounds are `(low, high]`, with absolute tolerance in
  model energy units; nonpositive tolerance selects LAPACK's default.
- **Wilson-loop errors and units**: all five `Berry` methods return `Result`
  and take occupied-band indices as `&[usize]`. Propagate solver, SVD and
  determinant errors; validate indices, closed finite loops and grid arithmetic.
  Keep the two algorithms distinct: SVD-unitarized eigenphases versus the raw
  determinant phase. Results use `-arg(W)` in radians. Batch/Wannier arrays are
  `(n_occ, n_loop)` with sorted columns, without phase-branch tracking;
  plaquette flux is `(nk1, nk2, n_occ)`. Endpoint sewing uses the row-ket
  convention and repeats orbital phases in spin-major order.
- **Hermitian conjugates**: Auto-generated by `set_hop`/`add_hop`.
- **Public API**: `lib.rs` re-exports the high-level model, trait, parameter,
  and result types. Raw response kernels, band tracking, and simplex types are
  crate-private implementation details.

### Nonlinear Hall index conventions

- `extrinsic_nonlinear_hall` and `intrinsic_nonlinear_hall` both read
  `direction` rows as `(current, field_1, field_2)` — current-first.
- With `FieldSymmetry::Symmetrized`, extrinsic calculations compute
  `0.5 * (S_ab;c + S_ac;b)`. Select `FieldSymmetry::Ordered` for the
  unsymmetrized kernel; the choice must be explicit.
- The intrinsic response is current-first: `(current, field_1, field_2)` maps
  to `sigma_int^{field_1 field_2; current}`.
- The charge intrinsic implementation uses
  `G^{ij}=Re sum_m v^i_nm v^j_mn/(E_n-E_m)^3`.  Literature formulas
  that define `G=2 Re sum ...` differ by an overall factor of 2.

### Response API conventions

- Brillouin-zone response methods take one shared `Parameters<DIM>` structure
  and return one named `*Result` structure. Directions are fixed-size arrays
  (`[[f64; DIM]; 2]` or `[[f64; DIM]; 3]`), so their rank and dimension are
  compile-time constraints; component finiteness and a zero-row rejection are
  still validated at runtime with structured errors.
- Band-resolved per-k methods take no thermodynamic state at all
  (`berry_curvature_at`, `quantum_geometry_at`, `quantum_geometry_on`); only
  the occupation-weighted helpers take a fixed DC `Conditions`
  (`occupied_berry_curvature_at`/`_on`), and none of them takes a k-mesh or an
  integration algorithm.
- `conditions.t_kelvin` (a `Sampling` axis in kelvin; `Fixed(0.0)` is zero
  temperature) replaces `Occupation` at the response boundary. The `Occupation` enum itself remains
  for the Hubbard mean-field solver and spin-moment observables.
- The nonlinear Hall entry points reject the whole call when any sample reaches
  0 K with `Integration::Direct`, before any k-mesh work; the algorithm is
  never switched at an individual sample.
- Direct and simplex/energy-cut algorithms are selected by the shared
  `Integration` enum rather than separate method names.
- `compute_velocity_kernel`, `VertexKernel`, raw energy-cut integrators, and
  band-tracking helpers are intentionally not public compatibility surfaces.

---

## Simplex Quadrature (`src/response/`)

Replaces the old Blochl tetrahedron method. Instead of interpolating the final
integrand `Ω_n(k)` at simplex vertices and applying analytic δ-function weights:

1. **Interpolates gauge-invariant primitives** `K_nm = v^a_nm·v^b_mn` and band
   energies `E_n` linearly inside each simplex.
2. **Evaluates the kernel at quadrature points**: `Ω_n(q) = −2 Im Σ_m K_nm(q)/(d²(q)+η²)`.
3. **Weights by quadrature**: `∫_simplex f(k)dk ≈ V_simplex · Σ_q w_q f(q)`.

This preserves the singular `1/(E_n−E_m)²` structure near small gaps.

### Module structure

```
src/response/
├── types.rs        — internal VertexKernel, TrackedSimplex, diagnostics
├── quadrature.rs   — 2D/3D symmetric quadrature rules, barycentric interp
├── tracking.rs     — band tracking (overlap → greedy → permute) + simplex builders
├── kernel.rs       — Berry/QGT, optical, dipole kernel evaluators
├── energy_cut.rs   — 2D/3D energy-cut (AHC, dipole, intrinsic), hybrid + K-quadrature
├── primitives.rs   — internal velocity-kernel construction
├── linear.rs       — Berry curvature + quantum metric + AHC
├── nonlinear.rs    — Berry dipole + intrinsic/extrinsic NLH
└── optical.rs      — Optical conductivity
```

### Energy-cut design

**AHC** (volume integral `∫ Θ(μ−E) Ω dk`):

| Occupancy | Method | Cost |
|-----------|--------|------|
| Fully occupied | Vertex-average Ω (preserves gap quantization) | O(1) |
| Fully empty | Skip | O(1) |
| Partially occupied | K-quadrature on clipped polygon | O(N_quad) |

3D uses a sorted-μ sweep: binary search finds empty/partial/full μ ranges.

**Nonlinear** (Fermi-surface integral `∫ δ(μ−E) A dk`):

| Dim | Intersection | Quadrature |
|-----|-------------|------------|
| 2D | E=μ line ∩ triangle → segment | 2-pt Gauss K-quad along line |
| 3D | E=μ plane ∩ tetrahedron → polygon | polygon triangulation + 3-pt K-quad |

Nonlinear energy-cut has no full/empty fast path (integrand ∝ δ(E−μ) is zero
away from the Fermi surface).

| Method | Amplitude A_n |
|--------|----------------|
| Dipole (extrinsic) | `v^c_n · Ω^{ab}_n` |
| Intrinsic | `2v^c_n G^{ab}_n − ½(v^a_n G^{bc}_n + v^b_n G^{ac}_n)` |

**3D diagonal averaging** (`build_tetrahedra_3d_diagavg`): generates 10 tets per
cell by averaging the two possible 5-tet cube decompositions with opposite body
diagonals. Restores k→−k cancellation for P-odd quantities.

### Known limitations

- **Intrinsic NLH 3D convergence** — nk=12 gives 4.2% error vs nk=14 reference
  (surface K-quad ∝ h², slower than 2D line integral ∝ h)
- **Dipole energy-cut is 2D only** — 3D tetrahedron surface cut not yet implemented
- **No band tracking in intrinsic NLH** direct-sum path (not ported to simplex)

---

## Fermi Surface Export

Three output paths in `fermi_surface.rs`:

1. **`show_fermi_surface`** — gnuplot (2D/3D). Slow for 3D.
2. **`write_bxsf`** — BXSF ASCII for XCrySDen/FermiSurfer. `Model<SPIN, 3, R>` only.
3. **`write_spin_frmsf`** — FRMSF for spin-split Fermi surfaces (altermagnets).

### Critical conventions (hard-won — changing any breaks symmetry)

**`Model::rec_lat()`** returns reciprocal lattice vectors as **rows**:
`B = 2π · (Aᵀ)⁻¹`. BXSF/FRMSF header writes three lines: `b[i,0], b[i,1], b[i,2]`.

**`gen_kmesh` row ordering**: ik1 (dim 0) outermost, ik3 (dim 2) innermost.
Row index: `ik1*ny*nz + ik2*nz + ik3`. Fractional coords `k = (ik1/nx, ik2/ny, ik3/nz)`.

**FRMSF/BXSF write order matches gen_kmesh** — `eval` rows are already in the
correct order. Do NOT introduce an index formula like `ik1 + ik2*nx + ik3*nx*ny`
— it will scramble E(k) and destroy crystal symmetries (C3z, etc.).

**`e_fermi` must be subtracted** from band energies. FermiSurfer assumes `E_F = 0`.

**`write_spin_frmsf` checks** — validates up/dn models have same band count and
lattice (element-wise diff < 1e-10).

---

## Electronic Floquet: Sambe and van Vleck

### Real-space convention

Hopping blocks: `t_{ij}(R) = ⟨i,0|H|j,R⟩`, with integer lattice vector `hamR[R]`
and matrix block `ham[R,i,j]`.  Real-space link for Peierls phase:

```math
d_{ijR} = (R + τ_j − τ_i) · L
```

where `orb` stores the fractional centre of each basis state and `lat` is the
real-space lattice matrix used with row-vector fractional coordinates
(`cart = frac · lat`). `state_index` indexes `orb` directly in both spin blocks;
only shared orbital metadata such as `orb_projection` and atom ownership uses
`state_index % norb`.

### Light-field convention

Rescaled vector potential `a(t) = (e/ħ)A(t)` in inverse length
units matching `lat` (typically 1/Å). Complex Fourier components stored as
`a_complex`, real drive:

```math
a(t) = Re Σ_α a_α e^{−i l_α Ω₀ t}
```

`l_α` is an integer harmonic. Supports arbitrary linear, circular, elliptical,
and mixed-frequency commensurate polarization.

### Coherent and mode-resolved incoherent drives

`floquet_effective_model` always treats every entry in `FloquetDrive::modes`
as one **coherent** classical field: the complex mode amplitudes are summed
before the Peierls exponential and Fourier decomposition.  Modes at the same
temporal harmonic therefore interfere, and the generalized-Bessel expansion
also retains nonlinear mixed-frequency paths.  In general,

```math
H_{\rm eff}[a_1+a_2]\ne H_{\rm eff}[a_1]+H_{\rm eff}[a_2].
```

`floquet_effective_mode_resolved_model` is the unique mutually-incoherent
mode-combination helper.  It computes one complete effective model
`H_eff^(alpha)` for each nonzero mode in isolation, unions those supports, and
adds every induced correction around one common static Hamiltonian:

```math
H_{\rm inc}=H_0+\sum_\alpha
\left(H_{\rm eff}[a_\alpha]-H_0\right).
```

Each mode's `a_complex` already specifies its amplitude and intensity, so the
API has no additional weights or combination enum.  Exact-zero modes are
skipped and an empty/all-zero drive returns `H_0` exactly.  Modes are never put
into one Peierls exponential, so coherent cross-mode interference and
mixed-mode virtual paths are absent.  This mode-diagonal construction agrees
with random-relative-phase averaging at leading weak-field `O(A^2)`.  It is
not an exact all-orders phase average: at higher field order, phase averaging
can retain cross-intensity terms such as `A_alpha^2 A_beta^2`, which this
helper intentionally omits.  Probabilistic experimental mixtures or duty
cycles should be combined by the caller as observables/configurations, rather
than interpreted as extra optical amplitudes here.

### Coherent linear-`q` effective model

`Model::floquet_effective_q_model` implements the same-size, primitive-cell
long-wavelength correction for **one common coherent Cartesian wavevector**
`q`.  Its field convention is

```math
a(r,t)=\operatorname{Re}\sum_{n>0}a_n e^{+iq\cdot r-in\Omega_0t}.
```

Modes with the same temporal harmonic are summed coherently before the
correction is evaluated.  The method first computes the existing `q = 0`
baseline—unexpanded in field amplitude and van Vleck through the
requested inverse-frequency order 0–3—and, when `order >= 1`, adds

```math
\delta_qH_{\rm eff}
=+\sum_{1\le n\le n_{\rm max}}\frac{q_a a_{ni}a^*_{nj}}{8nW}
\,D_a\{D_iH_0,D_jH_0\},
\qquad W=\hbar\Omega_0.
```

Here every `D_a` is an ordinary derivative with respect to the physical
Cartesian electron wavevector in the fixed Wannier/atomic gauge.  It is
computed analytically from real-space hopping, not with a finite-difference
mesh and not by differentiating band eigenvectors:

```math
H_{0,ij}(k)=\sum_Rt_{ij}(R)e^{ik\cdot d_{ijR}},\qquad
D_aH_{0,ij}(k)=i\sum_Rd_{ijR,a}t_{ij}(R)e^{ik\cdot d_{ijR}}.
```

The implementation therefore builds
`G_n(R) = i (a_n · d_{ijR}) t(R)`, evaluates the anticommutator
`J_n = {G_n,G_n†}` by zero-aliasing FFT convolution, and applies the final
directional derivative by replacing
each output block with `i (q · d_out) J_n(R)`.  The full Cartesian bond
`d = (R + tau_j - tau_i) · lat` includes the orbital embedding and uses each
state's own centre `orb[j]`, so spinful models retain independent up/down
Wannier centres.

The added term is controlled only through `O(A^2 q/W)` and `O(W^-1)` and
requires both `|a_n · d| << 1` and `|q · d| << 1` on relevant bonds. Orders 2
and 3 retain the `q = 0` baseline through `O(W^-2)` and `O(W^-3)`, respectively,
but do not change the linear-`q` term. Here `n_max` is the effective
`harmonic_max`; higher harmonics are omitted from the correction,
and active nonpositive harmonics are rejected when nonzero `q` and
`order >= 1` request it.  With `order = 0` no linear-`q` term is added, while
`q = 0` returns the ordinary baseline exactly without imposing that positive-
harmonic restriction.  No optical supercell or photon bands are introduced.
Nonzero `q` with `HasRMatrix` is unsupported, even at order zero.
Coherent beams with distinct wavevectors cannot be represented by this
one-model interface; use separate calls or a future graded/supercell solver
instead.

### Exact uniform time dependence in the diagonal-position gauge

For a uniform drive, let `U = exp(-i a(t)·X_d)`, with `X_d` diagonal at the
localized orbital centres including cell translations. Transform the
projected length-gauge Hamiltonian as `U† H_L U - i hbar U† dU/dt`, where
`H_L = H + hbar da/dt · X`. The resulting real-space block is

```math
H_{ij}(R,t) = e^{-i a(t)\cdot d_{ijR}}
\left[H_{ij}(R)+\hbar\dot a(t)\cdot(X-X_d)_{ij}(R)\right].
```

Here `X` is the full projected position for `HasRMatrix`; retaining the
remainder `X - X_d` includes all intra-cell and nonlocal blocks. For
`NoRMatrix` the remainder is absent. There is no field polynomial in either
uniform-drive path and no assumption that different components of `X`
commute. The bare position operator is remapped to the output support, with
new rows zero-filled; in Sambe it is copied on each photon diagonal only.
The result does not include a micromotion dressing of this observable.

The existing link sampler evaluates the Fourier coefficients `C_n(d)` of
the exponential by generalized Bessel expansion or a self-sized link DFT
fallback. If `a(t) = sum_l b_l exp(-ilΩ₀t)` with `b_-l = b_l*`, then
`hbar da/dt` has Fourier coefficients `-ilW b_l` and the position term
uses the shifted coefficients `C_(n-l)(d)`. Coherent AC carriers are summed
after projection onto the link; a static mode contributes only its real DC
phase and has no derivative. A link is rejected if neither the Bessel
sampler nor the bounded fallback can resolve the required harmonics.

### Finite Sambe Hamiltonian

With `H(t) = sum_q H^(q) exp(-iqΩ₀t)` and basis `exp(+inΩ₀t)`, the
projection of `H(t) - i hbar ∂t` has blocks

```math
[H_F(k)]_{in,jm} = H^{(m-n)}_{ij}(k) + nW\delta_{nm}\delta_{ij},
\qquad W=\hbar\Omega_0.
```

`FloquetTruncation::new(N)` keeps only `-N <= n,m <= N`, so differences
need `H^(q)` through `q = ±2N`. This is not an inverse-frequency expansion;
converge the sector cutoff independently. Quasienergies in eV can be folded
to `[-W/2, W/2)` with `fold_quasienergy`.

### van Vleck and spatial convolution

The optimized coherent and mode-resolved effective models keep the same basis
size and separately truncate van Vleck at order 0–3 in `1/W`. Their time
average is `H^(0)`. First order is `[H^(-n), H^(n)]/(nW)` summed over
`1 <= n <= harmonic_max`. Second order adds
`[H^(-m), [H^(0), H^(m)]]/(2m²W²)` and
`[H^(-m'), [H^(m'-m), H^(m)]]/(3mm'W²)`. Every effective-model path defines
`h = harmonic_max` as an **input** cutoff: keep `H_m` for `|m| <= h`, set the
rest to zero, and never clip generated harmonics back to `±h`. The outer
indices satisfy `|m|, |m'| <= h` (with `m' != m` in the mixed family) and each
mixed term additionally needs `|m'-m| <= h`, so no term reads an input
harmonic outside the window and the harmonic cache spans `±h` only. The cutoff
does not alter `H^(0)`.

`FloquetEffectiveOptions::with_order(3)` adds `K_3/W^3`, the full cubic
coefficient in the zero-average van Vleck gauge with the following harmonic
windows. Set `h = harmonic_max` and `V = H(t) - H^(0)`:

```math
A_m = \frac{H^{(m)}}{m}\quad (0<|m|\le h),
\qquad C=[V,A],
\qquad B_m=\frac{[H^{(0)}+V/2,A]_m}{m}\quad (0<|m|\le 2h).
```

Outside their stated windows, the generator coefficients are zero
(including `A_0 = B_0 = 0`). With `C_0` the zeroth Fourier component of `C`
and `⟨·⟩` the period average,

```math
K_3=\left\langle
\frac{[C,B]}{12}
+\left[[H^{(0)}/2+V/3,B]+\frac{[C,A]}{24}+\frac{[C_0,A]}{12},A\right]
\right\rangle.
```

`C` and `B` are generated tables reaching `±2h`, and every contraction that
forms them reads only input harmonics inside `±h`. The windows therefore give
the complete cubic coefficient of that bandlimited `H(t)`; increase `h` to
converge the input truncation itself.

The sole production convolution uses a zero-aliasing spatial FFT for all
van Vleck terms and the linear-`q` anticommutator; there is no pairwise
convolution fallback. The origin-first output support can reach double sums
at order 1, triple sums at order 2, and fourfold Minkowski sums at order 3
because the `W^-3` coefficient is degree four in the input Hamiltonian
blocks. The time-grid fallback is only for the link Fourier coefficients,
not the spatial FFT.

For `Model::floquet_effective_sweep`, prepare harmonics through the largest
`h` among the requested `(order, h)` pairs, with `h = harmonic_max`.
If the widest window uses the temporal DFT fallback, recompute narrow
windows with their individual coefficient policy to avoid amplifying DFT
roundoff. Group consecutive requests with the same FFT grid to share forward
harmonic slices in memory-bounded batches. Within a batch, reuse low-order
contractions and evaluate the cubic coefficient per distinct cubic cutoff.
This uniform-drive sweep leaves the finite-`q` API and Sambe cutoff unchanged.

For `CollinearModel`, apply `floquet_effective_model` independently to both
channels. In the paired sweep, batch at most two requests and keep the FFT
budget and all reuse channel-local; lend a complete pair per request in input
order. Batch preparation failures may suppress callbacks. If a later up solve
fails after completing a prefix, pair that prefix with down and visit it before
returning the saved up error; a down-channel or callback error while pairing
takes precedence and stops further callbacks. The caller supplies its own
k-point chunk; retained models and callback work are outside the FFT budget.

**Forward-time migration:** the old `H^(n-m)+nW` assembly described the
time-reversed protocol. Recompute helicity-sensitive results; do not simply
negate all quasienergies. The two `W^-2` families have no overall sign flip.
The linear-q sign follows the midpoint expansion of the `H_n: k→k+q`
and `H_-n: k→k-q` paths.

### Experimental recursive finite-order van Vleck

`Model::floquet_effective_recursive_model(&drive, Option<&FloquetEffectiveOptions>)`
is a separate inherent method returning the same `Model<SPIN, DIM, R>` type
and basis size for one coherent uniform drive. It reuses `options.order = N`
without a fixed formula-order cap; finite orders remain subject to index,
memory and `f64` guards. The optimized model, linear-`q`, mode-resolved and
sweep APIs retain their unchanged order-0–3 contract.

Here `harmonic_max = h` is an **input Hamiltonian** cutoff: keep `H_m` for
`|m| <= h` and set all others to zero, without clipping generated generator
or full commutator harmonics back to `±h`. The optimized path uses the same
definition, so for `N <= 3` the two independent implementations agree at equal
`(N, h)` up to roundoff. Converge `h` separately from `N`; neither is a Sambe
sector cutoff.

Normalize the input as `H/W` and solve for a zero-mean anti-Hermitian `S`.
With `E = H_eff/W`, `theta = Ω₀t` and `ad_S(X) = [S,X]`, the formal recurrence is

```math
E-i\partial_\theta S
=H/W+\frac{[S,H/W+E]}{2}
+\sum_{j\ge1}c_{2j}\operatorname{ad}_S^{2j}(H/W-E),
\qquad c_{2j}=\frac{B_{2j}}{(2j)!}.
```

For `exp(-im theta)`, the inverse of `-i ∂_theta` multiplies nonzero harmonics
by `-1/m`; the zero harmonic of each generator is set to zero. Generate every
required even Bernoulli coefficient with `c_2 = 1/12` and
`c_(2j) = -sum_(k=1)^(j-1) c_(2k) c_(2j-2k) / (2j+1)` for `j >= 2`, including
`B_6/6!` and higher as required, not a fixed order-formula table. Cache the
nested-order commutator coefficients `T[r,n]` rather than enumerate ordered
compositions. Only `P_0 Phi_N` (the final-order zero harmonic of the recurrence
right-hand side) is needed: do not cache final-order `T[:,N]`, and keep
penultimate `T[r,N-1]` with even `r` transient. Convert each nonterminal `Phi_n`
to `S_(n+1)` in place. Retain the full generated harmonic ranges of every
required dependency; this pruning does not change the input-cutoff semantics.
Reuse one scratch table per worker thread across points and assembly calls,
rebuilt only when `(order, harmonic_max, nsta)` changes, and cache only whether
each operand block has a nonzero component using an early-exit scan. Deferred cleanup: move table
ownership to the caller with `Plan::assemble(..., &mut Scratch)` to drop the
thread-local cache; the parallel chunk path still needs one table per worker,
and the slice loop plus tests would have to pass it explicitly.
Retain exact zero-block and commutation equality shortcuts as algebraic/performance
optimizations, not arithmetic-safety checks. The first commutator combines
unordered harmonic pairs by antisymmetry before matrix multiplication. Enable
adjoint reuse only for exact raw-input parity (`H_-m = H_m†`), never a
tolerance-based input projection; preserve the general-complex fallback. Spatial
FFT roundoff can prevent that exact parity and hence reuse.
Harmonic convolutions remain full linear convolutions with no time FFT in the
recursion (the link coefficient DFT fallback is separate). Cost grows with both
order and harmonic support; do not claim order-independent `O(M²)`, a speedup
over optimized order three, or convergence of the finite series.

Reuse the zero-aliasing spatial FFT through polynomial degree `N + 1` for
`h > 0`, preserving all corresponding Minkowski support layers. Retain input
metadata, independent spin-state centres and the full bare position embedding;
new position rows are zero, not micromotion dressed. If the input `H_m` depends
on `W`, as with full position coupling, formal inverse-frequency order is not
automatically a literal asymptotic error estimate at fixed drive.

The conservative 64 GiB working-set preflight includes retained harmonic caches,
FFT buffers, recursion tables/scratch, activity/table metadata and output, not all
coefficient-generation temporaries or caller allocations. Account for the full
generated-harmonic dependencies. Retain shape/index and frequency validation,
finite `H/W` normalization, representable Bernoulli-coefficient preflight and
final finite-correction checks. Do not perform per-component scaling,
minimum-product or per-coefficient finite/minimum guards inside the recurrence.
Ordinary IEEE subnormal values and underflow are allowed; detection of intermediate
underflow/overflow loss or cancellation is not guaranteed. A finite result is not
an accuracy certificate: rescale extreme inputs and check cutoff/order convergence
independently. These optimizations change no public API and require no new dependencies.

### Graphene circular-light benchmarks (tests in [floquet/tests.rs](<src/floquet/tests.rs>))

`floquet::tests::graphene_*` pins the implementation against the analytic
derivation (arXiv:1511.00755 conventions). Drive `a = α(1, i)` for
right-handed CPL reproduces `a(t)·e_l = α sin(ωt − 2πl/3)`; the single-mode
closed form gives `C_n(e_l) = J_n(α)e^{i2πnl/3}`.

- **A**: `H_n(k)` equals the literature `H_n(−k)` elementwise (1e-12);
  the literature phase uses Cartesian `k`, converted as `k_cart·e_l =
  2π·k_frac·R_int` (the non-orthonormal `lat` must not be dropped).
- **B**: order-0 effective model = `J·J_0(α)` renormalized literature `H_0`.
- **C**: Sambe quasienergy gap at `K = (1/3, 1/3)` converges to
  `Δ_exact = √((ħω)²+4g²) − ħω` (`g = (3/2)|J|α`), measured as the outermost
  folded branch — the minimal folded spacing is wrong (near-zero states from
  higher photon sectors). At K the `n ≡ 0 (mod 3)` harmonics vanish and
  `n ≡ 1 (mod 3)` survive with amplitude `3jJ_n(α)` (nilpotent).
- **D**: order-1 `d_z(k) = 2K_eff Σ_j sin(2πk·b_j)` with
  `K_eff = +(2J²/W) Σ J_n²(α)/n·sin(2πn/3)` in the forward-time convention;
  `n = 3m` terms vanish exactly. This signed mass is opposite to the old
  reversed-protocol expectation; the harmonic k mirror in **A** alone does
  not establish its physical sign.

Second-order van Vleck is enabled by `FloquetEffectiveOptions::with_order(2)`
and cross-validated against both the legacy k-space path and the finite Sambe
quasienergy spectrum (the residual changes from `O(Ω⁻²)` to `O(Ω⁻³)`).

### Key API types

| Type | Purpose |
|------|---------|
| `LightMode` | One harmonic component: `LightMode::new(harmonic, a_complex)` |
| `FloquetDrive` | `omega0_ev` + `Vec<LightMode>`; builder: `new()`, `with_modes()`, `add_mode()` |
| `FloquetTruncation` | Finite Sambe only: `new(n_max)`, `n_sector()` = `2n_max+1` (fallible); no user sampling count |
| `IncidentBasis` | Transverse polarization basis from incident direction |
| `FloquetEffectiveOptions` | van Vleck controls: `with_order(n)` (optimized APIs: `0..=3`; recursive method: finite orders subject to guards) and `with_harmonic_max(h)` (input cutoff for every effective-model path); defaults are `order = 1`, `harmonic_max = 2` (`with_target_hamR(rs)` is crate-internal, legacy path only) |
| `Floquet` trait | `floquet_model` only: build a real-space Sambe `Model`; use ordinary `Model` Hamiltonian/band solvers and `fold_quasienergy` afterwards |
| `Model::floquet_effective_model` | Inherent method returning same-size effective Model through order 3 |
| `Model::floquet_effective_recursive_model` | Experimental coherent finite-order Bernoulli recursion returning the same `Model<SPIN, DIM, R>` type; input cutoff only, full generated harmonics |
| `Model::floquet_effective_sweep` | One coherent uniform drive, explicit `(order, harmonic_max)` pairs; the callback borrows each full `Model` |
| `Model::floquet_effective_q_model` | Same-size coherent weak-field correction through `O(A^2 q/W)` for one common Cartesian `q` |
| `Model::floquet_effective_mode_resolved_model` | `H_0 + sum_alpha (H_eff[a_alpha] - H_0)` for mutually incoherent modes; no weights |

The sweep calls back in input order, including unsorted or duplicate pairs.
An empty request list is a no-op. A callback error is propagated and no
further callbacks run.

### Model layout and reference tests

`floquet_model` encodes photon sectors as additional orbitals in
`(photon, orbital)` order (spinless) or `(spin, photon, orbital)` order
(spinful). It replicates atom metadata and orbital projections in sector
order. Effective models preserve the input metadata and choose their own
support. The legacy test-only DFT reference covers orders 0–2 and accepts
explicit `n_time` and `target_hamR` for cross-checks; the latter must be
unique and closed under `R -> -R`. Neither option is public. The test-only
direct k-space oracle (`floquet_effective_ham_onek_lattice`) covers orders
0–3 and rejects higher orders instead of returning a lower-order expansion;
the streaming FFT tests compare every optimized order through it.

**FFT workspace and threading:** OpenBLAS and MKL evaluate disjoint k slices
in the same Rayon pool. The 64 GiB FFT working-set cap limits how many slices
can be in flight. Keep harmonic buffers slice-local; for a single request,
write the assembled correction into one full-grid buffer. Use a batched
inverse FFT along the final axis, then gather the real-space support once.
Pin BLAS to one thread
(`OPENBLAS_NUM_THREADS=1` or `MKL_NUM_THREADS=1`) to avoid oversubscription.
With reference Netlib, evaluate one slice at a time and keep pointwise matrix
products serial to avoid concurrent CBLAS calls; the final-axis FFT can still
run in parallel. The static effective-model path and Sambe construction are
unchanged. Support invariants (unique, negation-closed) are validated; builders
preserve the required Hermiticity `H(R) = H(-R)†`.

---

## Performance Notes

**Numerical safety boundary**: crate-owned `unsafe` is restricted to
`ndarray_lapack.rs`. Use `ndarray::linalg::general_mat_mul` for matrix products;
the enabled `ndarray/blas` feature uses the selected BLAS backend for supported
layouts and sizes. Keep raw BLAS/LAPACK calls behind the existing safe bindings.

**`zaxpy`** (`src/ndarray_lapack.rs`): safe BLAS `y += alpha * x` for `Complex<f64>` slices.
Preferred over `Zip`/elementwise for direction-weight accumulation. Only call when
source and destination are standard contiguous slices.

**Allocation reduction**: avoid `Array1::from_vec(...)` and `.to_owned()` inside hot loops;
prefer preallocated buffers. For rayon folds over `mu` values, mutate a local
`Array1<f64>` accumulator directly.

**Autovec/SIMD**: simple contiguous slice loops autovectorize better than `ndarray`
indexed/transposed views. Use `RUSTFLAGS="-C target-cpu=native"` for AVX2/AVX512.

**Energy-cut hotspots** (in priority order):

1. `eval_*_at_lam` functions allocate `Vec<f64>` and `Vec<Complex<f64>>` per call.
   Pre-allocating thread-local buffers (or stack arrays for nsta ≤ 32) would
   eliminate allocation overhead entirely.
2. The zero-clone `TrackedSimplex` refactor already removed the old
   `accumulate_tetrahedron_*_kquad` matrix clones; remaining cost is the
   per-call scratch `Vec` allocation in `eval_*_at_lam` and the
   materialized interpolated matrices in the simplex quadrature helpers.
3. Nonlinear 3D lacks a sorted-μ sweep — loops over all μ per (tet, band).
   Same binary-search + range-add optimization as AHC 3D applies.
4. `energy_gradient_3d` recomputes the same gradient for every band at every μ
   within the same tetrahedron. Computing once per (tet, μ) would cut 3D
   intrinsic cost roughly in half.

---

## Refactoring Guidelines

- **No batch sed/Python**: modify files one at a time with proper tooling.
- **Parallel agents for multi-file changes**: core file first manually, then launch
  3-4 agents in parallel for distinct groups of files.
- **Commit after each successful `cargo check`**: prevents data loss from
  `git checkout` discarding uncommitted work.
- **Constructing models**: `Model::<false, 2>::tb_model(lat, orb, None)?` for spinless 2D;
  `Model::<true, 2>::tb_model(lat, orb, None)?` for spinful 2D with common centres;
  `Model::<true, 2>::tb_model_with_state_centres(lat, centers, None)?` for the full
  `2 * norb` spin-major centre table. Reconstruct from an existing `model.orb`
  with the state-centre constructor, never `tb_model`, which would copy again.
  `Model::<false, 3, HasRMatrix>::from_hr(path, seed, 0.0)?` for 3D with position matrix.
- **Atom/orbital ownership**: `Model` owns the dense orbital arrays. `Atom`
  stores explicit typed `OrbitalId` handles, not a count or pointer. `None` in
  `tb_model(..., None)` is a genuine orbital-only model; it does not fabricate
  H atoms. Crystal symmetry always requires explicit `Atom` metadata.
- **Optional Atom magnetism**: every Atom stores `Option<[f64; 3]>` in Cartesian
  coordinates. Constructors default to `None`; use `set_magnetic_moment` and
  `clear_magnetic_moment`. `magnetic_crystal_symmetry_from_atoms` and the
  matching irreducible-mesh method consume this metadata directly, mapping
  `None` to a zero moment for cryspglib. Explicit `&moments` methods remain
  per-call overrides. Supercells, cuts, serde, and Model validation preserve or
  validate the optional moment.
- **External fields in symmetry analysis**: uniform electric/magnetic fields
  already encoded in the Hamiltonian are supplied as optional Cartesian vectors
  in `SymmetryParameters::external_fields`. They are per-analysis context, not
  `Model` fields. Rustb passes them explicitly into cryspglib. Return both the
  structural operation group and the operation subset that preserves E
  (time-even polar) and B (time-odd axial), including surviving combined
  anti-unitary operations. Effective meshes use this subset; structural
  high-symmetry tables error when the field has reduced the group. Magnetic
  mesh reduction requires explicit moments via `magnetic_irreducible_kmesh`;
  `irreducible_kmesh(..., time_reversal=true, ...)` is a caller assertion about
  the Hamiltonian. Character-table operation headers are canonical database
  operations, while detected structural operations remain in model basis.
- **Hamiltonian symmetry is Atom-based and explicit**: call
  `Model::check_hamiltonian_symmetry(provider, request)`. It always obtains
  structural candidates from Atom positions; an orbital-only model is
  rejected. The default checks the structural grey extension after optional
  E/B filtering. Use `AtomicOrbitalBasis` for strict automatic actions of
  Atom-owned, globally aligned Wannier90 `s/p/d/f` and hybrid projections; it
  supports spinless/spinful and unitary/antiunitary operations, and rejects
  projection subsets not closed under a target operation, duplicate radial
  channels, non-atom-centred functions, and other non-closed subspaces.
  `ScalarSiteBasis` remains the one-`s`-orbital
  special case. General Wannier gauges and local frames must implement
  `BasisSymmetryRepresentation`; missing metadata is `Unresolved`, never
  `Broken`. Every automatic basis describes one cell sector per paired orbital
  slot and rejects a slot whose up/down centres differ by a nonzero lattice
  vector (`Unsupported`, not a silent mis-shift). `CenterResolvedBasis`
  accepts independent spin centres that share one cell representative; the
  atom-centred providers reject any non-integer per-state displacement first.
- **Exact real-space convention**: for
  `g|b,R> = sum_(s,a) D_s[a,b]|a,W R+s>`, evaluate
  `K_g(R) = sum_(s,t) D_s^dag H(W R+t-s) D_t`. A unitary operation requires
  `H(R)=K_g(R)`; an anti-unitary operation requires `H(R)=K_g(R)*`. Compare the
  union of stored `hamR` and every inverse-transformed support point, treating
  absent blocks as zero. Never replace this proof by sparse k sampling.
- **Residual magnetic-group identification**: survivors must pass cryspglib's
  identity/duplicate/inverse/closure validator. Derive the final group's family
  Hall from its own spatial projection, then identify UNI/BNS. The original
  structural Hall is provenance only and is not a valid family-Hall hint after
  symmetry reduction. A nonclosed threshold result or unresolved action is
  explicitly `FinalMagneticGroup::Inconclusive`; never repair or guess it.
- **Forced symmetrization is strict and non-mutating**: call
  `Model::symmetrize_hamiltonian(target, provider, parameters)`. Validate the
  target group, then recompute its compatibility with the current lattice,
  Atom positions/types, optional Atom moments, and E/B context before invoking
  the provider or averaging H. Any target mismatch is
  `TargetMagneticGroupIncompatible`; never silently use a smaller group. The
  localized actions must form a projective magnetic corepresentation. Average
  the complete symmetry-generated support, restore Hermiticity, and keep
  `R=0` at row zero. For `HasRMatrix`, project `rmatrix` as a vector operator
  and derive the final centres from its onsite diagonal. Postcheck covariance
  and return a new model. `symmetrize_centres` and
  `symmetrize_model_and_centres` borrow their input and return `Result<Self>`.
  For `CollinearModel<3, R>`, construct `CollinearModel::new(up, down)?`, then
  call `pair.symmetrize(&group, &basis, &params)` for the full certified
  `CollinearSpinGroup`, or `pair.symmetrize_unitary(&group, &basis, &params)`
  for only its unitary operations. Both take the same argument types, borrow
  `&self` and return `Result<Self>`. Channel action (`Preserve`/`Swap`) is
  independent of antiunitarity; a unitary Swap must not conjugate the orbital
  Hamiltonian. `Model::symmetrize_pair`,
  `Model::symmetrize_pair_with_unitary_collinear_spin_group` and the long
  `CollinearModel::symmetrize_pair_with_collinear_spin_group` are removed
  without aliases. The legacy magnetic-group pair convention was misleading;
  no-SOC does not mathematically forbid magnetic subgroups. The constructor
  already enforces exact common metadata, equal basis sizes and ordered orbital
  projections; swaps additionally require corresponding Wannier gauges and
  centre differences below half a cell in each fractional component.
  These projections leave inputs unchanged and do not return reports; use
  `check_hamiltonian_symmetry` for separate diagnostics.
- **Band coreps diagnose rather than hide broken symmetry**: call
  `Model::calculate_irrep(options)` to detect the Atom-defined/field-effective
  magnetic group, or `calculate_irrep_for_group(target, options)` for an
  explicit target. These band-label entry points always use the atom-centred
  orbital IDs and `Model::orb_projection`; they do not accept a custom basis
  provider. Resolve and validate every localized target action before launching
  any eigensolver; an incomplete orbital shell or ambiguous Wannier gauge is a
  hard `IrrepBasisRepresentation` error; actions that do not compose with the
  canonical factor system for `SPIN` (linear spinless, spin-half double group
  and T-squared-minus-one spinful) are also a hard pre-solve error. Check
  exact real-space covariance under every target operation before any
  eigensolver, using a scale with the scalar onsite energy removed so the
  decision is invariant under `H -> H + C I`. If any operation breaks H,
  retain residuals and raw characters but mark every target label `???`, even
  when a sampled eigenspace happens to close. Once preflight is complete,
  resolve target actions, validate generator-by-operation composition, check
  real-space covariance, and process independent high-symmetry k points in
  parallel while preserving canonical order and deterministic first errors.
  Group consecutive degenerate
  bands with an energy-origin-invariant threshold, compute unitary sewing
  characters and antiunitary closure residuals, and fit formal corep
  multiplicities. Only integer multiplicities, small reconstruction residual,
  and a closed projected subspace may receive a database label. Print every raw
  complex unitary character; mark antiunitary entries `N/A`. A nonprimitive
  cell whose translations alias in the database frame requires unfolding and
  must error rather than receive primitive-cell labels. Keep BLAS
  single-threaded under this outer Rayon parallelism.
- **Current integration status (2026-08-26)**: milestones A–E, Hamiltonian
  certification/MSG identification F1, forced symmetrization F2, and parallel
  high-symmetry band-corep analysis are implemented, together with strict
  automatic global-frame atomic-orbital actions through `f` and all Wannier90
  hybrid families. The focused
  Hamiltonian suite covers pure/hybrid orbital actions, spinless/spinful
  antiunitary operations, cell representatives, and full cubic
  corepresentations. Strict release clippy and full-suite counts must be
  refreshed whenever this section is used as release evidence.
- **Still deferred**: explicit radial-channel metadata, automatic local-frame
  or SOC-entangled Wannier representations, gauge-covariant Peierls
  transformations, supercell band-irrep unfolding, and wiring weighted meshes
  into response solvers remain follow-up work.

### Current cryspglib corep boundary used by Rustb (2026-08-30)

- Rustb consumes the strict
  `cryspglib::irrep::magnetic_summary::magnetic_irrep_summary_by_uni` surface.
  Each operation-aligned character is `Option<Complex64>`: `Some(z)` is a
  computed value, including a defined zero, while `None` is reserved for a
  genuinely pending Type-A antiunitary column.  Never convert this distinction
  back into placeholder `f64` zeros.
- Ordinary, spinor, and compound coreps are already merged by cryspglib with
  explicit source provenance and authoritative dimensions.  Rustb must not
  reconstruct source tables, parse compound Miller--Love labels, pair raw
  character arrays with Hall operations, or run a second recovery pass.
- The former scientific blockers are implemented: compound constituent
  orbits, general Type-C partner transport, lattice/centering Bloch phases,
  and general crystallographic SU(2) frame transport.  Type-C evaluates
  `chi(a0^-1 h a0)^*` with exact Seitz reduction, the residual lattice phase,
  and the double-group central sign.  The relevant cryspglib commits are
  `efc7e24`, `9e956c4`, `0851ca9`, `1de71e1`, and `83ca8e8`; Rustb consumes the
  plural compound surface from `da4df70`.
- The release-only `exhaustive_strict_complex_summary_acceptance_census` is a
  hard regression gate.  Its 2026-08-30 result is `summaries=1651`,
  `points=10390`, and `coreps=52793`.  A future strict-summary failure is a
  correctness regression and must not be hidden as `???` or routed through a
  consumer-side fallback.
- The corresponding Rustb release library gate is `262 passed / 2 ignored`;
  the two ignored full-library censuses pass explicitly.  Release doc-tests are
  `24 passed / 2 ignored`, and the `intel-mkl-system,cryspglib` all-target check
  succeeds.
- Type-A antiunitary characters may be
  `TypeAAntiunitaryPending`.  Rustb fits the available unitary characters and
  prints antiunitary entries as `N/A`; it must not present the placeholder
  zeros as computed antiunitary characters.  This does not prevent irrep/corep
  labels because antiunitary traces are basis/gauge dependent and the Wigner
  type plus unitary character row supplies the formal fitting data.
- cryspglib currently supplies fixed-k magnetic-little-group coreps, not
  full-k-star corepresentations.  Rustb's present high-symmetry band labeling
  uses the fixed-k data; any future star/unfolding API must treat this as an
  explicit missing capability.
- The old real-valued cryspglib corep APIs remain only as deprecated
  compatibility surfaces.  New Rustb code must use the strict complex summary;
  reintroducing the legacy `Vec<f64>` path would again erase genuine imaginary
  characters and conflate a pending antiunitary value with a physical zero.
