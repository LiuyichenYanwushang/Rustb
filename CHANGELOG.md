# Changelog

## 0.8.2 — Unreleased

### Cubic Edelstein response

- Added the `derivatives` and `edelstein` modules.
  `Model::band_derivatives_projected` evaluates a Cartesian direction
  against a fixed Hermitian operator in the Lattice gauge, returning
  energies, velocities, curvatures, expectations and expectation gradients
  without normalizing the direction.
- `Model<true, ..>::edelstein_cubic` computes the cubic Edelstein response
  for `Parameters<DIM>`, a direction, an explicit `SpinDirection` and an
  optional `CubicRefinement`: `None` keeps the uniform mesh (`Direct`), while
  `Some` refines adaptively. `Occupation::second_derivative` supplies the
  Fermi-window second derivative.

## 0.8.0 — Unreleased

### Native scientific plots

- Replaced gnuplot with Plotters, svg2pdf and resvg, including the examples,
  surface spectra and Fermi surfaces. Existing PDF and data paths are preserved.
  The optional `print.py` is not executed. PDF and PNG use bundled DejaVu Serif.
- `plot::Axes` saves bands, spin channels, lines or points to PDF, SVG or PNG;
  `plot::wannier_centres` draws Wilson phases. Heatmaps use an embedded color
  image with vector ticks in SVG and PDF.

### Nonequilibrium exchange

- `Model<true, ..>` and `CollinearModel` now support `keldysh(&mesh)` and
  `driven(&drive).keldysh(&mesh, &trunc)`. Compute directed electronic
  exchange in the stationary or period-averaged state with thermal,
  nonthermal or matrix reservoir fillings and optional local spinor vertices.
  The full Sambe calculation uses `E - nW` and one quasienergy zone.
- `keldysh::time_kernel` and `exchange_moments` use externally supplied
  propagators for the causal response, symmetrized noise and memory moments.
  These APIs do not change `Magnon::from_model` or assume reciprocity.

### Migration from 0.7

This is a breaking API change, not a compatibility layer. Start with
`use Rustb::prelude::*;` and select exactly one BLAS/LAPACK backend.
The model's const parameters, physical units and spin-major basis are unchanged.

| Previous call | 0.8 call |
| --- | --- |
| `Model::tb_model(lat, orb, atoms)` | `Model::new(lat, orb, atoms)?` |
| `Model::tb_model_with_state_centres(...)` | `Model::from_state_centres(...)?` |
| `m.k_path(&nodes, nk)` | `let path = m.kpath(&nodes, nk)?;` then `path.points`, `path.distance`, `path.nodes` |
| `m.solve_band_onek(&k)` / `m.solve_onek(&k)` | `m.energies(at(&k))?` / `m.eigenpairs(at(&k))?` |
| `m.solve_band_range_onek(&k, (lo, hi), tol)` | `m.energies(at(&k).window(lo, hi, tol))?` (also `eigenpairs`) |
| `m.solve_all(&ks)` / `m.solve_band_all_parallel(&ks)` | `m.eigenpairs(on(&ks))?` / `m.energies(on(&ks).parallel())?` |
| `m.gen_ham(&k, gauge)` / `m.gen_v_batch(&ks, gauge)` | `m.hamiltonian(at(&k), gauge)?` / `m.velocity(on(&ks), gauge)?` |
| `m.gen_v_projected(...)` | `m.velocity_projected(at(&k), gauge, &directions)?` |
| `m.build_spin_matrix(dir)` / `m.orb_angular()` | `m.spin(dir)?` (spinful only) / `m.orbital_angular()?` (local) |
| `m.spin_expectation_onek(&k)` / `m.orbital_angular_momentum_onek(&k)` | `m.spin_expectation(at(&k))?` / `m.orbital_angular_momentum(at(&k))?` |
| `m.dos(&shape, lo, hi, n, sigma)` | `m.dos(&KMesh::new(shape)?, &EnergyGrid::new(lo, hi, n)?, sigma)?` with `shape: [usize; DIM]` |
| `m.show_band(&nodes, &labels, nk, dir)` | `let bands = m.energies(on(&path).parallel())?; plot::bands(&path, &bands, &labels, dir)?;` |
| `m.hall_conductivity(&params, dirs, eta, spin)` | `m.response(&params).hall(dirs, eta, spin)?` |
| `m.floquet_model(&drive, &trunc)` | `m.driven(&drive).sambe(&trunc)?` |
| `m.floquet_effective_model(&drive, Some(&opts))` | `m.driven(&drive).effective(&opts)?` |
| `magnon.floquet_superexchange(&drive, u, h)` | `magnon.driven(&drive).superexchange(u, h)?` |
| `SurfGreen::from_Model(...)` / `surface.gen_ham_onek(&k)` | `SurfGreen::from_model(...)?` / `surface.principal_layer(&k)?` |

- `Solve<Q>` is shared by electrons, magnons and collinear pairs. `Eigenpairs`
  has `energies` and `vectors` fields, with one ket per row. For electrons,
  `states.transform(&op)?` computes `conj(C) O Cᵀ`; `expectation` returns just
  its diagonal. These operations are unavailable for bosonic Nambu states.
  A window is `(lo, hi]`, single-point only. Batches are serial unless the
  query requests parallelism, and retain input order. With reference Netlib,
  batch linear algebra remains serial even if `.parallel()` is requested.
- Collinear solves and `into_channels()` return `Channels { up, down }`.
  Window lengths may differ. Use `try_map_channels` for independent fallible
  computations; paired sweeps, symmetry and exchange keep their own contracts.
- Electronic hopping, on-site and projection edits return `Result<()>`;
  propagate errors with `?`. `set_projection` takes a slice of `norb()` labels.
  Use `shift_to_atom` and `remove_atom` instead of their redundant aliases;
  `remove_atoms_only` keeps the orbitals.
- The borrowed response also offers `quantum_geometry`, `optical`,
  `optical_tensor`, `intrinsic_hall` and `extrinsic_hall`. `Parameters` retains
  its fixed-size k-mesh shape, integration choice and thermodynamic axes.
  The borrowed drive exposes `sweep`, `mode_resolved` and `effective_q` only
  on supported models. Neither context caches a solve across calls.
- Use `surface.spectrum_at(&k, e)`, `spectrum_on(&k, &energies)` or
  `spectrum(&path, &grid)` and read `SurfaceSpectrum { left, right, bulk }`.
  Use `KMesh` and `KPlane` for Fermi-surface plots. `draw_heatmap` is fallible;
  POSCAR export is now `output_poscar`.
- Wannier90 I/O, geometry, magnetic fields, unfolding, Fermi surfaces,
  velocity and optional crystal symmetry are inherent methods, not import-only
  traits. Use `model::physics` and `model::utils` rather than the old hidden
  module aliases. Prefer `Magnon::from_model`; method syntax for `to_magnon`
  now requires `ToMagnon` (included in the prelude).

## 0.7.3 — Historical development notes (unreleased)

The following notes describe the pre-0.8 API. For current names see above.

### Breaking changes

- `Model::orb` now holds one fractional centre per basis state: `norb` rows for
  a spinless model and `2 * norb` spin-major rows for a spinful one. Previously
  a spinful model stored only the `norb` spin-up centres and reused them for the
  down block, which silently discarded asymmetric centres. `norb()` and
  `nsta()` keep their meanings, and `tb_model(lat, orb, atom)` still accepts the
  common `norb` centres and copies them into both blocks. Use
  `Model::tb_model_with_state_centres` to supply distinct up and down centres;
  `Wannier90::from_hr` now imports every `_centres.xyz` centre instead of
  truncating the second half, and `SurfGreen::orb` likewise stores `nsta`
  centres. Deserializing a model written before this change reports that
  compact spinor centre tables are unsupported instead of failing a generic
  shape check.
- `cut_dot` rejects an explicit `dir` for a 2D model instead of silently
  ignoring it; 3D models keep the documented `[0, 1]` default.
- Prefer the borrowing destination-owned constructor
  `Magnon::from_model(&source, &params) -> Result<Magnon<DIM>>` for both
  `Model<true, DIM, R>` and `CollinearModel<DIM, R>`; construct the latter with
  `CollinearModel::new(up, down)?`. Public `ToMagnon<const DIM: usize>` exposes
  `to_magnon(&self, &ExchangeParams) -> Result<Magnon<DIM>>` and owns the sole
  numerical implementation per source. `Magnon::from_model` binds
  `ToMagnon<DIM>` and forwards to it; the existing inherent `to_magnon` methods
  remain as thin forwarding wrappers. Neither constructor calls nor concrete
  method syntax require a trait import; the trait supports generic code/UFCS.
  `Magnon::from_collinear` is removed without a compatibility alias.
  The source remains borrowed. Channels must share one energy reference with
  the common Fermi level at zero, not be shifted independently. The pair
  constructor permits independent supports, but magnon extraction still
  requires identical ordered `hamR` arrays and rejects differences. Exchange
  algorithms, up-channel geometry, common atoms, `atom_of_site` mapping and
  the differing-centre warning are unchanged.
- `Magnon` optionally stores the crystal it belongs to: `atoms` plus the
  injective `atom_of_site` mapping, validated against the site positions modulo
  a lattice vector. `with_atoms` attaches them; `Magnon::from_model` and the
  TB2J reader fill them automatically. The magnon metadata format version 2
  round-trips them while version 1 files still read without atoms.
  Code that builds `Magnon` with a struct literal must add the two fields; the
  constructors and `with_atoms` avoid that. The TB2J reader keeps an unknown
  species label metadata-free instead of rejecting the exchange file, and
  version 1 metadata that carries atoms is reported.
- Automatic localized-basis providers (`ScalarSiteBasis`,
  `AtomicOrbitalBasis`, `CenterResolvedBasis`) describe one cell sector per
  paired orbital slot and reject a slot whose up and down centres differ by a
  nonzero lattice vector, instead of analysing a mis-shifted action. Use one
  shared cell representative per slot for symmetry and irrep workflows.

- Remove `Model::from_hr_with_rmatrix`. Import the `Wannier90` trait and use
  `Model::<SPIN, 3, HasRMatrix>::from_hr` to load `_r.dat`.
- On both `Model` and `CollinearModel`, replace the experimental
  `floquet_effective_recursive_model` with `floquet_effective_model`; there is
  no alias. The finite-order Bernoulli recurrence is now the only production
  van Vleck solver, including at orders one through three.
- `FloquetTruncation::new(n_max, n_time)` is now `FloquetTruncation::new(n_max)`.
  The finite Sambe basis contains only photon sectors `-n_max..=n_max`,
  with Hamiltonian harmonics through `±2*n_max`. Link-phase Fourier
  coefficients use the existing Bessel sampler or a self-sized link DFT
  fallback; there is no caller-supplied time grid.
- `Model::validate` no longer rejects an orbital or Wannier centre that is
  farther than `ORBITAL_ATOM_POSITION_TOLERANCE` from its parent atom.  It
  emits a one-time process-global warning instead; atom-centred symmetry and
  irrep representations continue to enforce their own strict centring check.
- `Model::symmetrize_centres` and `Model::symmetrize_model_and_centres` now
  borrow `&self` and return `Result<Self>`. Keep the returned models; inputs
  stay unchanged on success or error. These projections no longer return reports
  or warn about centre displacement. Use `Model::check_hamiltonian_symmetry`
  for separate diagnostics.
- Replace the paired symmetry APIs with `CollinearModel<3, R>::symmetrize`
  (full `CollinearSpinGroup`) and `symmetrize_unitary` (only unitary operations).
  Construct `CollinearModel::new(up, down)?`, then call either method with
  `(&group, &basis, &params)`; both borrow `&self` and return `Result<Self>`.
  Remove `Model::symmetrize_pair`,
  `Model::symmetrize_pair_with_unitary_collinear_spin_group` and the long
  `symmetrize_pair_with_collinear_spin_group` name on both model types, without
  aliases. The legacy magnetic-group helper's channel/antiunitarity convention
  was misleading; its removal does not mean no-SOC forbids magnetic subgroups.
- `Model::shift_to_atom` and its alias `Model::move_to_atom` now borrow `&self`
  and return `Result<Self>` rather than editing in place. Keep the returned
  model (e.g. `let aligned = model.shift_to_atom()?;`). Only the coordinates
  of atom-owned orbitals change; the real-space Hamiltonian and position
  matrix are unchanged. Explicit edits (`set_*`, `add_hop`, `remove_*`,
  `reorder_atom`) still mutate in place.

### Breaking Changes (Magnon API Unification)

- Align `Magnon<DIM>` with the electronic `Model` API:
  - Replace `MagnonReference` (and the pure-gauge `quantization_axis`) with an
    optional `pub spiral: Option<SpiralOrder<DIM>>` field (default `None`),
    configured via `Magnon::with_spiral(&q, rotation_axis)` / `without_spiral()`.
    `Magnon::new(lat, orb, spin, axis, ham, hamR)` and `Magnon::from_hr(...)`
    no longer take a `reference` argument.
  - Implement the shared `Solve` trait directly on `Magnon<DIM>` (returning
    `(nspin,)` / `(nspin, 2*nspin)` Nambu eigenvectors for `solve_onek`, and
    `(nq, nspin)` / `(nq, nspin, 2*nspin)` for `solve_all*`), removing
    `MagnonSolve`, `MagnonModes`, and `gen_bdg_modes*`. `Solve` gains required
    `nband()` and defaulted `basis_dim()`; `Magnon` returns `nspin` and
    `2*nspin`, while `Model` keeps `nsta` for both. Generic code should size
    band and basis axes from these methods instead of assuming `nsta`.
  - A zero propagation vector passed to `Magnon::with_spiral` now clears
    `spiral` (`None`), matching `Magnon::read`; range-method `tolerance` and the
    fixed-z local-frame gauge are documented per model.
  - Implement the shared `Floquet` trait directly on `Magnon<DIM>`
    (`type FloquetModel = MagnonSambe<DIM>`), removing `MagnonFloquet`.
  - Rename `Magnon::magnon_dos` to `Magnon::dos` and `Magnon::write_hr` to
    `Magnon::output_hr`.
- Add electronic-style builders, editors, plotting, and structural transforms
  for `Magnon<DIM>`:
  - `Magnon::empty(lat, orb, spin, axis)` plus incremental exchange/anisotropy
    editors (`set_exchange`, `add_exchange`, `set_iso_exchange`,
    `add_iso_exchange`, `add_dmi`, `set_onsite`, `add_onsite`,
    `add_onsite_diag`, `del_exchange`).
  - `Magnon::make_supercell(&U)`, `CutModel for Magnon<DIM>` (`cut_piece`,
    `cut_dot`), `Magnon::show_band`, `Magnon::output_POSCAR`,
    `Magnon::atom_position`, `Kpath for MagnonSambe`, and
    `MagnonSambe::quasienergy_bands_parallel`.
- Fix positive-frequency Colpa eigenvector reconstruction on positive
  semidefinite BdG matrices (`phi = g K w / sqrt(omega)`), preserving required
  null-space components when Goldstone zero modes coexist with finite modes.

### New APIs

- Magnon eigenstates are now exposed through the shared `Solve` trait on
  `Magnon<DIM>` (`solve_onek`, `solve_range_onek`, `solve_all`,
  `solve_all_parallel`), returning the ascending positive frequencies and
  paraunitarily normalized eigenvectors of `gH` in the Nambu basis
  `(a, a^dagger)`, shape `(n, 2n)`. Phase is fixed by the largest-modulus
  component. Zero-frequency modes are returned as unit null vectors of the BdG
  matrix, since a gapless mode cannot be paraunitarily normalized.
- Add `CenterResolvedBasis`, a `BasisSymmetryRepresentation` that maps
  displaced Wannier centres through parent-atom images and can optionally
  refine atom-local frames from the onsite Hamiltonian. Add
  `Model::symmetrize_centres` and `Model::symmetrize_model_and_centres`.
- Add `CollinearModel::symmetrize` and `CollinearModel::symmetrize_unitary` for
  cryspglib-certified collinear spin groups. Both accept the complete
  `CollinearSpinGroup`; the first projects its unitary and g A0 antiunitary
  halves, while the second filters to `kind.is_unitary()` internally. Channel
  permutation (`Preserve`/`Swap`) is independent of antiunitarity, so a
  unitary Swap exchanges channels without conjugating the orbital Hamiltonian.
- Add the one-way `CollinearModel::to_spinful(&self) -> Result<Model<true, DIM, R>>`
  storage conversion. Preserve independent up/down centres in spin-major order,
  common atoms/`OrbitalId`s/projections once, and full `H`/position matrices as
  spin-diagonal blocks. Union supports with `R = 0` first then lexicographic
  order, zero-fill missing blocks and sum duplicate translations. The input is
  unchanged; no SOC/spin-flips or reverse conversion API are introduced.
- Full Hamiltonian and pair symmetrization, including both collinear-spin
  variants, project `HasRMatrix` position matrices as affine vector operators,
  with Cartesian rotation, operation translation, explicit cell shifts, and
  antiunitary conjugation. Hermiticity is restored, and newly generated support
  receives projected position blocks. Final centres come from the real onsite
  `r` diagonal in the same cell representative (no wrapping), and each spin-major
  state adopts its own diagonal, so the two blocks may differ. Rustb re-resolves actions on
  the final models and checks covariance of both `H` and `r`. Failure leaves the
  inputs unchanged. Position covariance and centre consistency use the position
  tolerance (or `symprec`) in Å. `NoRMatrix` skips the position-matrix checks.
- Standalone `Model::symmetrize_centres` changes only the returned model's
  centres, not `H` or `r`. The caller-supplied tolerance in Å must be finite
  and nonnegative. With `HasRMatrix`, it rejects a mismatch with the unchanged
  onsite `r` diagonal in the same cell representative beyond that tolerance.
  `NoRMatrix` skips the diagonal check.
- `BasisSymmetryRepresentation` gains
  `validates_orbital_centres()`; the default remains strict, and
  centre-resolved providers opt out of the per-matrix-element centring gate
  while retaining parent-atom and cell-shift validation.
- Electronic effective models accept finite van Vleck orders subject to index,
  memory and `f64` guards, not a fixed formula table. `harmonic_max = h`
  truncates the input `H_m` to `±h`, not the harmonics generated in the
  recurrence. This applies to coherent and mode-resolved models, sweeps and the
  uniform baseline of the finite-`q` API. At `order >= 1` the added linear-`q`
  term is still only `O(A² q/W)`; order zero adds no such term. The Sambe
  photon-sector cutoff is independent.
  The recurrence generates normalized Bernoulli coefficients as needed and
  resolves spatial products of degree `order + 1` for `h > 0`. The 64 GiB
  working-set budget covers retained caches, FFT/recursion scratch and output,
  not all coefficient-generation temporaries or caller allocations. The bare
  position embedding is preserved, not micromotion dressed. Convergence is not
  guaranteed; if `H_m` depends on `W`, formal order need not predict the error.
- Add `Model::floquet_effective_sweep` to compare electronic van Vleck
  `(order, harmonic_max)` pairs for one coherent uniform drive. A fallible
  callback borrows each full effective `Model` in input order, including
  duplicates; an empty list is a no-op, and the first callback error stops
  the sweep. Prepare input harmonics through the largest required cutoff
  where the coefficient sampler permits sharing. Consecutive positive orders
  at fixed cutoff can extract partial sums from one highest-order recurrence;
  other compatible requests can share forward FFT slices. Each output retains
  its own hopping support.
- Size the k-space Floquet working set from the memory the OS and cgroup
  report (override with `RUSTB_KSPACE_MEMORY_GIB`) instead of a fixed 64 GiB
  floor, which capped concurrency at a couple of slabs on large hosts.
  `RUSTB_FLOQUET_SCHEDULE=1` prints the chosen schedule once per process.
- Parallelize independent Floquet k points when the last spatial axis exposes
  too few slices for MKL/OpenBLAS workers. Reuse a single transformed slice
  and a budgeted scratch table per k range; keep Netlib matrix products serial.
- Export `CollinearModel<DIM, R>` at the crate root. Its owned constructor
  validates two `Model<false, DIM, R>` channels and requires exactly matching
  lattices and ordered atom lists, including orbital IDs and optional moments,
  as well as equal orbital counts and exactly equal ordered `orb_projection`
  (orbital types and order). Orbital centres and matrix data remain independent;
  equal common metadata is not physically deduplicated. All eight `Solve`
  counterparts are inherent with the same arguments: `solve_band_onek`,
  `solve_band_range_onek`, `solve_band_all`, and `solve_band_all_parallel` return
  `Result<(E_up, E_down)>`; `solve_onek`, `solve_range_onek`, `solve_all`, and
  `solve_all_parallel` return `Result<((E_up, C_up), (E_down, C_down))>`, always
  in up/down order. `into_channels()` returns `(up_model, down_model)`.
  Each channel retains the single-model shapes and Atom-gauge row-ket
  convention, without energy alignment, band/phase tracking, or spin mixing.
  The paired `floquet_effective_model` and `floquet_effective_sweep` apply the
  same uniform drive to both channels. Sweeps batch up to two requests and
  apply the FFT budget per channel without cross-channel reuse. Batch
  preparation failures may suppress callbacks; a completed up-channel prefix
  is paired before returning a later up solver error, unless down or the
  callback fails first.
- Add Model-style `CollinearModel` getters `dim_r`, `has_rmatrix`, `natom`,
  `norb`, `nsta`, `atom_list`, `atom_position`, and `rec_lat`, and implement the
  existing `Kpath` trait (import `Rustb::Kpath`, as for `Model`).
  The shared single-channel count follows the spinless convention:
  `nsta() == norb() == up().norb() == down().norb()`, never summed or doubled.
  Common geometry and k-path validation/units are unchanged;
  orbital/Hamiltonian queries remain channel-explicit, with no forwarded mutations.

- Add `CollinearModel::make_supercell`, which expands both spin channels with
  the same integer matrix and revalidates the shared structural invariant.

### Safety and numerical fixes

- The Colpa factorization treats eigenvalues of the BdG matrix within the
  relative roundoff floor (`8 * 2n * EPSILON * max|lambda|`) as numerically
  null before building `K dagger g K`, and reports mode frequencies at that
  floor as exact zero. A roundoff-level eigenvalue in a Goldstone reference can
  no longer split a zero mode into `+/- sqrt(eps * gap)` noise. A physical gap
  is lost only when its underlying `H` eigenvalue is itself at the floor; the
  bound on the affected frequency is `sqrt(8 * 2n * EPSILON) * max|lambda|`
  (about `1e-7` for a small matrix, growing as `sqrt(2n)`), i.e. the
  double-precision limit of this factorization.
- `Wannier90::from_hr` now assigns orbital owners and characters in the
  order of the delivered projection block (which matches Wannier90's state order
  when the `.win` file matches the run) instead of the previous atom-major order.
  Orbital labels within a block follow the built-in
  angular-function order (`p`: pz, px, py; `d`: dz2, dxz, dyz, dx2-y2, dxy; and
  likewise for `f` and hybrids). When `_centres.xyz` stores one atom-centred
  contiguous block per atom, whole blocks are matched to the nearest atom
  instead, which handles a delivered `.win` whose block order differs from the
  atom list. Bond-centred hybrids and ambiguous centre blocks fall back to the
  projection-block order with a warning instead of failing the import. The
  `orb` centres themselves are read unchanged from `_centres.xyz`.
- `HamiltonianSymmetryTolerances::default().operation` is now `1e-5`
  (fractional translation) instead of `1e-8`. It has the same numerical default
  value as the structural-detection precision (`symprec = 1e-5`) and the
  cryspglib spin-group position default, but these are independent settings: a
  caller-supplied `symprec` does not change `operation`, which must be raised
  explicitly when detecting at coarser precision. Operation sets whose closure
  residual is within this tolerance are no longer rejected by
  projective-corepresentation or pair-closure checks with "has no target
  operation". The other tolerances (`absolute`, `relative`, `position`,
  `hermiticity`, `representation`, `membership`) are unchanged.
- `Model::output_win` now derives its `begin projections` block from the
  model Atom ownership, `orb_projection`, and orbital order instead of writing
  an empty block. It also writes `num_wann = nsta` and an explicit `spinors`
  flag derived from the model spin type. Pure and individual hybrid projections
  are emitted in model order; equivalent species are grouped only when their
  projection lists match.
- `Model::output_hr` writes Wannier90 `5I5,2F12.6` records and unit
  degeneracies. `HasRMatrix` models can write Cartesian Å position matrices
  with `output_r` (`5I5,6F12.6`, no degeneracy table). Both write stored
  translation blocks in ascending lexicographic `(Rx, Ry, Rz)` order (`Rz`
  varies fastest), with identical block order for the same model. This changes
  only the file block order, not 1-based matrix indexing or the physics.
  Neither writer modifies the model or synthesizes missing conjugate blocks.
  Matrix import also accepts adjacent fixed-width fields.

- Adapt the high-symmetry k-point and character-table adapters to
  cryspglib's separated CDML/BC labels; Rustb's public `HighSymmetryKPoint`
  and character-table API keep the CDML labels they exposed before.

- Replace the Floquet and batched Fourier raw GEMM calls with ndarray's
  `general_mat_mul`, with `ndarray/blas` enabled for the selected backend.
  Restrict crate-owned `unsafe` to the existing `ndarray_lapack` module.
- Use the diagonal-position gauge for uniform electronic Floquet driving.
  `HasRMatrix` uses all projected-position blocks in
  `exp(-i a·d) * [H + hbar da/dt · (X - X_d)]` with no field polynomial;
  `NoRMatrix` retains the exact Peierls phase alone. Output position blocks
  remain bare (photon-diagonal in Sambe). Nonzero `q` with `HasRMatrix`
  is unsupported.
- Use zero-aliasing spatial FFTs for electronic effective-model convolutions,
  including the linear-`q` anticommutator. Even at cubic and higher orders,
  `harmonic_max` bounds the input, not the generated harmonics. Recheck the
  cutoff when migrating results from builds that read through `order * harmonic_max`.
- On OpenBLAS and MKL, assign disjoint ranges of k slices to workers within
  the FFT working-set cap. Run in-slice FFTs and pointwise recurrences
  serially, then invert the last physical axis across independent columns in
  parallel. Pin BLAS to one thread with Rayon. Netlib keeps matrix products
  serial for safety; the last-axis FFT can still run in parallel.

- Use ordinary `f64` accumulation for mode-resolved Floquet models. Remove
  the custom exact accumulator, per-mode block storage, and its extreme-range
  tests; mode reordering may now change floating-point rounding.
- Simplify Wannier90 import into parsing, orbital matching, support adjustment,
  and assembly; validate declared records, indices, weights, sizes, and energy
  shifts before constructing a model. Match position-matrix weights by R and
  symmetrize every conjugate block, including the sole/final origin block;
  retain the energy offset when wsvec introduces a synthetic origin.
- Surface Hamiltonian, spectrum, and plot APIs return `Result`. Remove the old
  `spin` argument from path/plot methods and always use logarithmic path colors.
  Preserve single-k `(right, left, bulk)` and path `(left, right, bulk)` order.
  Reject invalid log data, center constant data, and correct nonsquare arc grids.
- Replace `HopUse` with `Into<Complex64>`, `ToFloat`/`UseFloat` with
  `num_traits::Float` for grids, and duplicated model deserialization visitors
  with one derived wire format that rejects unknown and duplicate fields.
- Centralize full-spectrum diagonalization into one layout-independent row-ket
  boundary. Migrate response, Hubbard, geometry, angular momentum, and irrep
  consumers to `C* O C^T`; fix irrep projection of conjugated complex eigenstates.
- Group nonlinear vertex primitives and release separately held tracking states
  before integration. Optical components share energies, velocities, and one
  tracking pass without allocating a placeholder component kernel.

- Model, surface, and unfolding k-paths share validation and node-preserving
  sampling. Surface and unfolding paths now round and reserve segment intervals
  like `Model::k_path`, so their interior sample locations can change. Invalid
  paths return errors; unfolding retains the primitive-cell reciprocal metric
  and k-path distances retain the convention without `2*pi`.
- Direct nonlinear Hall rejects zero thermal widths and overflowing peak
  derivatives `0.25 / (k_B T)`, including inside scans, before preparing the
  k-mesh. Subnormal widths with finite peak derivatives remain valid.
- Correct the interband optical Kubo kernel: retain both longitudinal absorption
  and the antisymmetric Hall response, with `e²/hbar` omitted. Unbroadened poles
  return errors instead of silently vanishing; Drude terms remain excluded.
- Hopping setters/adders identify onsite terms by `R=0` and orbital indices,
  independent of support row order. All effective Floquet paths place the origin
  first, validate results, and remain safe to edit with `add_onsite`.
- Floquet time-grid estimates no longer apply the Bessel precision margin as a
  minimum bandwidth. Saturated adaptive estimates use an amplitude-dependent
  analytic bound; an arbitrary fixed grid cap is not treated as sufficient.
- Low-level LAPACK eigensolvers return `Result`, reject non-square inputs and
  overflowing dimensions, support empty matrices, and pack logical matrices
  in column-major order. Both eigenvector APIs return row kets; the range
  solver no longer applies an extra conjugation.
- Replace the unfinished Bloch orbital-angular-momentum implementation with
  the complex band-space operator of Busch, Mertig and Göbel (2023), Eq. (3).
  The API takes only `kvec`, using eV and angstroms; the result is `L/hbar`
  with shape `(3, nsta, nsta)`. Invalid operators and degenerate bands return errors.
  This is distinct from atomic orbital matrices and bulk magnetization.
- Use inversion-paired tetrahedralizations throughout 3D response integration.
  Average both triangulations of partially occupied cut prisms to remove
  sensitivity to nearly equal vertex-energy ordering.
- Bound finite-temperature Hall energy-cut convolution by 72 quadrature
  samples per requested chemical potential, eliminating the `1/T`-sized table
  and its endpoint extrapolation.
- Use the same inclusive `1e-10` eV intrinsic interband-gap cutoff in direct
  and energy-cut kernels. Reject unsupported intrinsic spin-current requests.
- Model validation rejects nonfinite operators and lattices without a finite
  inverse. Response and DOS entry points check model data before calculation;
  DOS rejects nonfinite energy bounds. Irrep Seitz matching honors operation
  tolerances below `1e-8` instead of silently relaxing them.
- Full optical tensors share one eigendecomposition and tracking pass per
  mesh; simplex frequency scans reuse interpolated energies and kernels.
  Both extrinsic field orderings share the same band basis and tracking.
  Direct extrinsic integration retains only scalar band kernels after each k.
- Fix one-dimensional k meshes, validate mesh/plane allocation arithmetic,
  reject empty/invalid sampling, and retain every k-path node without NaNs.
  K-path distances retain the existing convention without `2*pi`.
- Correct `phy_0` to the documented superconducting flux quantum `h/(2e)`.
- Floquet sector enumeration returns `Result`; Sambe constructors check array
  dimensions, finite arithmetic and conservative per-link sampling requirements.
  Explicitly sufficient large grids remain allowed; DC modes contribute no
  time bandwidth. Returned real-space models place the origin block first.
  Quasienergy folding avoids overflow when both energy and frequency are finite.

### API changes

- **Breaking:** all five `Berry` Wilson-loop methods return `Result` and take
  band selections as `&[usize]`. Empty, duplicate or out-of-range selections,
  malformed/nonfinite/unclosed loops, invalid grid counts and overflowing array
  sizes return errors. Solver and linear algebra errors propagate through the
  parallel loop/flux/Wannier APIs. Detected singular SVD overlaps and zero or
  nonfinite raw determinants (including underflow) return errors instead of
  undefined phases. No spectral-gap tolerance is added.
  Shared preparation preserves endpoint sewing and the two Wilson algorithms;
  Wannier sampling reuses the batch phase evaluator. Documentation now matches
  the existing radians convention and `(n_occ, n_loop)` batch/Wannier axes;
  numerical signs, units and axis order have not changed.
- **Breaking:** all eight `Solve` methods return `Result`; callers must handle
  errors or propagate with `?`. Invalid models, wrong-dimensional/nonfinite
  k-points, nonfinite generated Hamiltonians, and eigensolver failures return
  errors. Serial and parallel batches validate the model once, including empty
  batches. Numerical gauges, ordering, and row-ket output conventions are
  unchanged. The two energy-window methods consistently document `(low, high]`
  and absolute tolerance in model energy units. Callers propagate solver errors,
  including the `Berry` methods migrated above.
- `Model<true, DIM, R>::build_spin_matrix(SpinDirection)` returns
  `Array2<Complex<f64>>` directly: `S_a / ℏ = σ_a ⊗ I_norb / 2` in
  spin-major order, for either position-matrix storage type. The spin-current
  operator is `{S_a / ℏ, v} / 2`.
- Hall and extrinsic nonlinear Hall use separate inherent implementations for
  `Model<false, DIM, R>` and `Model<true, DIM, R>`. Callers generic over
  `const SPIN: bool` must specialize or supply their own trait bound for
  dispatch. Generic Berry callers need the bound
  `Model<SPIN, DIM, R>: BerryCurvature<DIM>`.
- Response input is explicit now. `Parameters<DIM>` holds exactly the three
  fields every Brillouin-zone response shares: `conditions` (`t_kelvin`,
  `mu_ev`, `omega_ev`, each `Sampling::Fixed(value)` or
  `Sampling::Values(series)`), `kmesh` and `integration`. At most one axis may
  be `Values`; that axis is evaluated from one shared k-mesh preparation, so
  eigenstates, velocity kernels and band tracking are computed once instead of
  once per sample. Sampling several axes is rejected before any k-mesh work.
- `Parameters` no longer carries per-method choices. `direction`, `spin`,
  `field_symmetry` and `eta_ev` moved into the entry-point signatures, so a
  caller never states a value the method ignores. `ResponseOptions`,
  `Parameters::rank2`/`rank3`, and the empty-`direction` sentinel for the full
  optical tensor are removed; a full Cartesian optical tensor is requested
  through the new `optical_conductivity_tensor`, which shares one
  diagonalization and band-tracking pass with the component entry point.
- Directions are now fixed-size arrays: `[[f64; DIM]; 2]` for rank-two
  responses and `[[f64; DIM]; 3]` in `(current, field_1, field_2)` order for
  rank-three responses. Rank and dimension are compile-time constraints, so a
  wrong number of direction rows no longer compiles; component finiteness and
  the zero-row rejection are still runtime errors. `eta_ev` is a plain `f64`
  and is absent from `intrinsic_nonlinear_hall`, which broadens no denominator.
  `Integration` and `FieldSymmetry` still implement no `Default`.
- `hall_conductivity` and `extrinsic_nonlinear_hall` take `spin:
  Option<SpinDirection>` directly and keep the previous rejection behaviour: a
  spinless model returns `TbError::SpinNotAllowed` for `spin: Some(_)`.
- Band-resolved per-k methods take no thermodynamic state at all:
  `quantum_geometry_at` and `quantum_geometry_on` now take only the
  k-point(s), the directions and `eta_ev`; `berry_curvature_at` additionally
  takes `spin: Option<SpinDirection>`. The
  occupation-weighted helpers `occupied_berry_curvature_at`/`_on` take one
  fixed DC `&Conditions` and still reject a sampled axis or nonzero frequency.
  None of these methods takes a k-mesh or an integration algorithm any more.
- `OpticalConductivityResult` no longer carries a `<DIM>` generic, since its
  fields never used it. `NonlinearHallResult` gains `single()`, matching
  `HallConductivityResult::single()`: it returns the scalar of a `Fixed`
  calculation and `None` for any sampled axis, including a one-element series.
- The four Brillouin-zone DC entry points and
  `occupied_berry_curvature_at`/`_on` require
  `omega_ev: Sampling::Fixed(0.0)`; nonzero fixed frequencies and sampled
  frequencies return structured errors. Optical response accepts both.
- Optical and quantum-geometry methods, like intrinsic nonlinear Hall, no
  longer accept a spin request at all: their signatures carry no `spin`
  argument, so the old runtime rejection became a compile error. Hall,
  extrinsic nonlinear Hall and the Berry helpers keep
  `spin: Option<SpinDirection>`, and a spinless model still returns
  `TbError::SpinNotAllowed`.
- Response validation parameters are renamed: `T` becomes `t_kelvin` and `mu`
  becomes `mu_ev`. `eta_ev` is a required `f64` argument wherever a denominator
  is broadened, so there is no "missing `eta_ev`" state; a negative or
  non-finite value is reported as
  `InvalidResponseParameter { parameter: "eta_ev" }`.
- Results carry `axis: ResponseAxis` (`Fixed`, or `Temperature` /
  `ChemicalPotential` / `Frequency` with the sampled values) instead of a
  copied `chemical_potentials` / `frequencies` grid; `single()` returns a
  scalar only for `Fixed`. `optical_conductivity` may sample `t_kelvin` or
  `mu_ev` as well as `omega_ev`.
- Validation is centralised in `Conditions::resolve`, so for a call that is
  invalid in two ways at once the reported parameter can differ from before:
  a negative `t_kelvin` sample combined with two sampled axes now reports
  `t_kelvin` rather than the second sampled axis. The error variant, the
  rejection itself, and the guarantee that it happens before any k-mesh work
  are unchanged.
- The occupation-weighted per-k helpers (`occupied_berry_curvature_at`,
  `occupied_berry_curvature_on`) take one fixed DC `Conditions`, require every
  axis `Fixed`, and reject a sampled axis instead of silently ignoring it. The
  band-resolved per-k methods (`berry_curvature_at`, `quantum_geometry_at`,
  `quantum_geometry_on`) take no thermodynamic state and no k-mesh at all, so
  they can no longer validate fields they never read.
- The nonlinear Hall entry points reject the whole call when any sample reaches
  zero temperature with `Integration::Direct`, before any k-mesh work, instead
  of switching algorithm at an individual sample.
- `FloquetEffectiveOptions.harmonic_max` is `isize`; negative cutoffs are rejected.
  `floquet_effective_q_model` takes `(drive, options, wavevector_cartesian)` and
  no longer takes a Sambe truncation.
- Atomic `Model::orb_angular()` returns `(3, nsta, nsta)`, replacing
  `(dim_r, norb, norb)`, with spin-major duplication of the orbital blocks.
- Add `gen_ham_batch`, `gen_v_batch`, `gen_v_projected_batch`, and parallel/batched
  band solvers. Stored position matrices must span every `hamR` row, consistent
  with `Model::validate`; omitted blocks must be explicitly zero-padded.
- Band and eigenvector solvers, serial and parallel, size their Fourier batch
  buffers from a per-process allowance `U = available memory / local process
  count`, resolved once with no fixed divisor, 128 MiB floor or 1 GiB cap.
  Each worker gets `U / N`, where `N` is the configured Rayon pool size,
  fixed throughout the call even when fewer jobs remain. Serial solvers use
  one share, including inside an outer parallel loop.
  Detection targets Linux using host `MemAvailable` and cgroup v1/v2 remaining
  allowances (`limit - usage`) along the process hierarchy. Unavailable or
  unknown memory data retain a total 128 MiB fallback. Launcher counts use
  the largest positive Slurm/Open MPI/MVAPICH2/Intel MPI value, defaulting to
  one without an MPI dependency. `RUSTB_FOURIER_MEMORY_MIB` overrides total
  `U`; pin it and the Rayon pool size for repeatable batching. This is a soft
  Fourier buffer target: one oversized k-point is still attempted, reducing
  concurrency when possible, while LAPACK buffers and returned arrays are
  additional. Public solver signatures are unchanged.

### Performance

- Prune recursive Floquet work to the final-order zero harmonic, omit unused
  commutator caches and reuse generator/scratch buffers. Cache block activity
  with an early-exit nonzero scan, combine unordered first-commutator pairs,
  and reuse adjoints for certified or exactly paired harmonics, with a
  general-complex fallback. At order two, exactly paired physical hoppings
  permit transforming only nonnegative harmonics and completing the adjoints
  at the same k point. The 64 GiB preflight includes table metadata.
- Remove recursive Floquet per-component scaling, minimum-product and
  per-coefficient finite/minimum guards. Retain shape/index/64 GiB preflight,
  frequency, finite `H/W` normalization, Bernoulli-coefficient range and final
  finite-correction checks. Use one common power-of-two scale per k point and
  restore each correction according to its polynomial degree. Subnormal values
  and underflow remain possible; intermediate loss and cancellation need not
  be detected. Finite output does not certify accuracy: rescale extreme
  inputs and check cutoff/order convergence independently.
- Reuse local recurrence scratch across points in each worker's slice range.
  Release it at the end of that work rather than retaining a thread-local cache.

### Build and repository changes

- Replace the sibling `cryspglib` path with a fixed public 0.2.1 Git commit.
  Publishing still requires releasing cryspglib 0.2.1 to crates.io first and
  switching this dependency to its registry version.
- Add CI for OpenBLAS/Netlib, optional symmetry, Rust 1.90, formatting, rustdoc,
  and clippy correctness/unused-Result checks. Run both exhaustive symmetry
  censuses on tags, scheduled runs and manual workflow runs.
- Remove workspace-dependent rustdoc configuration and fix broken links.
  Include example/benchmark source and both declared license texts in packages.
- Move example and test output into `target/`, remove tracked band-data
  products, and stop ignoring Rust source under `tests/`. Handle previously
  discarded example plotting errors.
- Cover the cubic van Vleck order in the test-only direct k-space oracle
  (it previously returned the second-order expansion for `order = 3` and now
  rejects unsupported orders), and exercise order 3 through the streaming FFT,
  support, and forward-propagation tests. Correct the module documentation
  that stated the cubic term as `W^-1`.

This repair batch does not migrate every infallible library API to `Result`,
privatize `Model` fields, add Floquet q-scan caches, split large modules,
or clear all existing clippy style/complexity warnings. Those are separate
API, performance and maintenance changes. Git history has not been rewritten.

Known test coverage gap: native LAPACK `info != 0` failure paths do not yet
have a backend-independent regression test.
