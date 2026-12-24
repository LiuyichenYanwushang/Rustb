# Rustb

Rustb is a Rust library for tight-binding calculations. Build a model from
hoppings or Wannier90 files, then use it to compute bands, density of states,
Berry phases, transport, surface spectra and driven systems. Spinful and
collinear models also support exchange extraction for spin-wave calculations.

**This checkout targets 0.8.2 (unreleased).** The examples use the new API,
not the version on crates.io. See the [cookbook](SKILLS.md) for more examples
and the [changelog](CHANGELOG.md) for breaking changes.

## Installation

Use Rust 1.90 or newer (edition 2024). In your application's `Cargo.toml`,
point `path` at this checkout and enable **exactly one** BLAS/LAPACK backend.
For a machine with OpenBLAS installed:

```toml
[dependencies]
Rustb = { path = "../Rustb", features = ["openblas-system"] }
ndarray = "0.17"
num-complex = "0.4" # used by the Floquet example
```

Choose `openblas-system`, `intel-mkl-system` or `netlib-system` for an installed
library, or `openblas-static`, `intel-mkl-static` or `netlib-static` for static
linking. There is no default backend; `--all-features` selects incompatible
backends. Add `cryspglib` for crystal and magnetic symmetry. The optional
allocators `mimalloc` and `jemalloc` are mutually exclusive.

## Quick start: graphene

Put this in `src/main.rs` and run `cargo run --release`. The two spinless
π bands should meet at zero energy at K. The last call plots in-process with
Rust crates. No plotting program, display server or system font is required.

```rust
use Rustb::prelude::*;
use ndarray::array;

fn main() -> Result<()> {
    // Lattice rows in Å; fractional centres of the two carbon pz orbitals.
    let x = 1.23 * 3.0_f64.sqrt();
    let lat = array![[x, -1.23], [x, 1.23]];
    let orb = array![[0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0]];
    let mut model = Model::<false, 2>::new(lat, orb, None)?;
    model.set_projection(&[OrbProj::pz, OrbProj::pz])?;
    for r in [array![0, 0], array![-1, 0], array![0, -1]] {
        model.add_hop(-2.7, 0, 1, &r, None)?; // also adds the conjugate at -r
    }

    let nodes = array![[0.0, 0.0], [2.0 / 3.0, 1.0 / 3.0], [0.5, 0.5], [0.0, 0.0]];
    let labels = ["Γ", "K", "M", "Γ"];
    let path = model.kpath(&nodes, 301)?;
    let bands = model.energies(on(&path).parallel())?;
    let k = nodes.row(1);
    let dirac = model.energies(at(&k))?;
    assert!(dirac.iter().all(|e| e.abs() < 1e-10));

    let mesh = KMesh::new([90, 90])?;
    let energy = EnergyGrid::new(-9.0, 9.0, 801)?;
    let (grid, dos) = model.dos(&mesh, &energy, 0.08)?;
    println!("K: {dirac:?} eV; DOS at {:.2} eV: {:.4}", grid[400], dos[400]);
    plot::bands(&path, &bands, &labels, "graphene")?;
    Ok(())
}
```

`plot::bands` plots the supplied columns without solving again. It writes
`BAND.dat`, `KLABELS`, `print.py` and a vector `plot.pdf` in the output directory.
`print.py` is an optional alternative, not part of rendering. For just an image,
use `plot::Axes::default().bands(&path, &bands, &labels, "bands.svg")?`.
The file extension selects SVG, PNG or PDF. The same axes support `spin_bands`,
`line` and `points`; `plot::wannier_centres` draws Wilson phases. PDF and PNG
use the bundled [DejaVu Serif font](src/plot/FONT-LICENSE).
The DOS is a k-point average of normalized Gaussians; `0.08` is the standard
deviation in eV. Integrating over a sufficiently wide, well-resolved grid
counts the bands, with no implicit spin factor.

The Rust snippets below can each go before `Ok(())` in this example.
`Rustb::prelude::*` brings the common types and the `Solve`, `Kpath`, `Floquet`,
`CutModel`, `ToMagnon` and `RMatrixData` traits into scope. Most other operations
are inherent methods. `Rustb::Result<T>` uses `TbError`; propagate errors with
`?`, including on hopping, on-site and projection edits.

## Models, coordinates and operators

`Model<SPIN, DIM, R>` defaults to a spinless 3D model with `NoRMatrix`.
`lat` stores real-space vectors as rows (`cart = frac · lat`); `rec_lat()?`
returns reciprocal rows satisfying `B Aᵀ = 2π I`. For fractional k, a hopping
`⟨i,0|H|j,R⟩` has phase `exp(2πi k·R)` in `Gauge::Lattice`. `Gauge::Atom`
replaces `R` with `R + τ_j − τ_i`, using each state's own fractional centre.

- `set_hop` replaces the selected entries; `add_hop` accumulates them. Both
  maintain Hermitian conjugates. `None` is spin independent; `SpinDirection::X`,
  `Y` and `Z` select Pauli matrices, not half-Pauli spin operators.
- `Model::<true, 2>::new(lat, orb, atoms)?` copies `norb()` common centres
  into two spin blocks. Use `from_state_centres` for an existing `nsta()`-row
  table, all up then all down. Orbital IDs, projections and hopping indices
  still refer to the `norb()` paired labels, not doubled state indices.
- `None` for atoms creates an orbital-only model. `Atom::with_orbitals` links
  fractional positions and species to `OrbitalId`s; magnetic moments are
  Cartesian. `shift_to_atom()?` returns a new model with owned centres moved to
  their atoms, leaving hopping and position matrices unchanged. `remove_atom`
  removes owned orbitals too; `remove_atoms_only` keeps the basis.

### Sampling and solving

`at` borrows one ndarray vector or view. `on` borrows a matrix of points,
including a `KMesh`, `KPlane` or `KPath`. A batch runs sequentially unless
`.parallel()` is requested. With reference Netlib, even a parallel query runs
its linear algebra serially. Results preserve point order; bands are sorted by
energy at each point, without phase alignment or tracking across crossings.

| Query for `energies` or `eigenpairs` | Energy shape | Row-ket shape |
| --- | --- | --- |
| `at(&k)` | `(nband,)` | `(nband, basis_dim)` |
| `at(&k).window(low, high, tol)` | `(selected,)` | `(selected, basis_dim)` |
| `on(&path).parallel()` | `(nk, nband)` | `(nk, nband, basis_dim)` |

Windows select **(low, high]** at one point. For electrons, `tol` is an
absolute tolerance in energy units; finite nonpositive values select LAPACK's
default. Magnon windows filter the full nonnegative spectrum.
`Eigenpairs` exposes `.energies`, `.vectors` and `.into_parts()`. Electronic
kets are rows in the Atom gauge: `H Cᵀ = Cᵀ diag(E)`. For an operator in that
same basis, `transform` computes `conj(C) O Cᵀ`; `expectation` gives its diagonal.

```rust
let q = array![0.25, 0.10]; // away from the Dirac degeneracy
let states = model.eigenpairs(at(&q))?;
let h = model.hamiltonian(at(&q), Gauge::Atom)?;
let h_band = states.transform(&h)?;
let dirs = array![[1.0, 0.0]];
let (vx, _) = model.velocity_projected(at(&q), Gauge::Atom, &dirs)?;
let diagonal = states.expectation(&vx.index_axis(ndarray::Axis(0), 0))?;
assert_eq!(h_band.nrows(), diagonal.len());
```

`hamiltonian`, `velocity` and `velocity_projected` accept points or batches,
not windows. Both velocity methods return `(v, H)`. The Cartesian operators
have units of energy × length (ℏ times physical velocity); `HasRMatrix` includes
the position-matrix commutator. Projection rows are unnormalized Cartesian
weights. `orbital_angular_momentum(at(&q))?` gives the Bloch band-space `L/ℏ`
from velocities and rejects band gaps ≤ `1e-10` eV. `orbital_angular()?`
instead gives projected atomic `L/ℏ` in the model basis, requiring every orbital
to have an atom owner. Neither is a bulk orbital magnetization.

`velocity_diagonal(query)` returns `(energies, velocities)` with no `Gauge`
argument: energies `(nsta,)` and Cartesian `∂E_n/∂k` `(DIM, nsta)`, with a
leading `nk` for a batch. Like `velocity`, it uses energy × length and does not
divide by `ℏ`. Output order is preserved; `.parallel()` splits k-points into
contiguous ranges. Only the output arrays grow with `nk`: each contiguous range
reuses one fixed single-k scratch workspace and does not retain per-point
Hamiltonian, eigenvector or velocity matrices. Peak memory is the output plus
workspaces for at most `min(threads, nk)` concurrent ranges, each holding
`(DIM+2)*nr + nsta + (DIM+3)*nsta^2` complex entries; on reference Netlib
builds (`netlib-static`/`netlib-system`) linear algebra stays serial within a
query. Pin BLAS threads to one (`OPENBLAS_NUM_THREADS=1` or
`MKL_NUM_THREADS=1`) when parallelizing across k-points to avoid
oversubscription. At a degeneracy individual band velocities
depend on the eigenspace basis returned by the solver; only the multiplet trace
is invariant. `optical`/`optical_tensor` omit Drude terms; build them from
`velocity_diagonal` and `Occupation::minus_derivative` (see SKILLS.md; summing
diagonal products needs nondegenerate bands or a scalar velocity block in each
degenerate multiplet, otherwise use subspace projection with `velocity`).

`band_derivatives_projected(query, direction, &operator)` returns a
`BandDerivatives` with `energies`, `velocity`, `curvature`,
`expectation` and `expectation_gradient` for one unnormalized Cartesian
`direction` and a constant Hermitian operator in the model basis. Every
field is `(nsta,)` at one point and `(nk, nsta)` for a batch. The
Hamiltonian derivatives are ordinary fixed-Lattice-gauge Bloch derivatives
(not the position-commutator `velocity`), in energy × length units with
`ℏ = 1`. `band_hessian` returns the full `(DIM, DIM, nsta)` Cartesian
Hessian (with a leading `nk` for a batch), and `expectation_gradient`
returns `(DIM, nsta)` (or `(nk, DIM, nsta)`) for isolated bands. At a
numerically degenerate multiplet the directional kernel diagonalizes first
the slope block `A = PVP` and then the curvature block
`B = PWP + 2PVRVP` inside equal-slope subblocks. Same-slope/same-curvature
multiplets return `TbError::AmbiguousBandBasis`; equal-slope curvature
blocks coupled by the operator return
`TbError::ThirdOrderEffectiveTermRequired` instead of an incomplete
gradient. `band_hessian` and `expectation_gradient` reject any
numerically degenerate multiplet. Degeneracy uses rounding and eigenpair
residuals, not a thermal width; near-degeneracies above that tolerance are
not merged and denominators are never clamped.

```rust
let operator = ndarray::Array2::<num_complex::Complex64>::eye(model.nsta());
let direction = [1.0, 0.0];
let point = model.band_derivatives_projected(at(&q), direction, &operator)?;
let points = array![[0.2, 0.1], [0.4, 0.3]]; // away from band degeneracies
let derivatives = model.band_derivatives_projected(
    on(&points).parallel(), direction, &operator,
)?;
assert_eq!(derivatives.velocity.dim(), (2, model.nsta()));
let hessian = model.band_hessian(at(&q))?; // (DIM, DIM, nsta)
let gradient = model.expectation_gradient(at(&q), &operator)?; // (DIM, nsta)
```

- `kpath(&nodes, nk)?` retains every node; request at least as many samples as
  nodes. `KPath.points` are fractional, while `.distance` and `.nodes` are
  cumulative sample and node distances **without** the `2π` factor.
- `KMesh::new([nx, ny])?` samples `[0, 1)` with the last index fastest.
  `KPlane::new(origin, v1, v2, [n1, n2])?` takes three `[f64; DIM]` arrays;
  the first span varies fastest. Both expose `shape()` and `points()`.
  `EnergyGrid::new(min, max, count)?` provides uniform samples via `values()`.

### Collinear channels and spin

```rust
let mut up = model.clone();
let mut down = model.clone();
up.set_onsite(&array![-0.2, -0.2], None)?;
down.set_onsite(&array![0.2, 0.2], None)?;
let pair = CollinearModel::new(up, down)?;
let split = pair.eigenpairs(on(&path).parallel())?;
assert_eq!(split.up.energies.dim(), split.down.energies.dim());

let spinful = pair.to_spinful()?;
let sz = spinful.spin(SpinDirection::Z)?;
let spin = spinful.spin_expectation(at(&k))?;
assert_eq!(spin.dim(), (sz.nrows(), 3));
```

`CollinearModel` owns two spinless models with identical lattices, ordered
atom metadata, orbital counts and projections. Centres, hopping supports and
position matrices can differ. Use a common energy reference. `nsta()`, `nband()`
and `basis_dim()` count **one channel**. Solves, `try_map_channels` and the
consuming `into_channels()` return `Channels { up, down }`; window sizes can
differ. Borrow the models with `up()` and `down()`.

`to_spinful()` embeds both channels block diagonally on the union of their
supports. It neither adds spin flips nor aligns Wannier gauges. Transverse spin
assumes corresponding orbitals. Only spinful models offer `spin(axis)?`
(`S/ℏ = σ/2`) and `spin_expectation(at(&k))?` (columns x, y, z). Inside a
degenerate subspace individual band expectations depend on the chosen basis.

## Geometry and response

A staggered potential opens a gap without breaking time reversal. Opposite
valleys can have nonzero Berry curvature even though their charge Hall
contributions cancel. Scan the chemical potential in a single call:

```rust
let mut gapped = model.clone();
gapped.set_onsite(&array![0.2, -0.2], None)?;
let xy = [[1.0, 0.0], [0.0, 1.0]];
let valley = gapped.berry_curvature_at(&k, xy, 1e-3, None)?;
let params = Parameters {
    conditions: Conditions {
        t_kelvin: Sampling::Fixed(30.0),
        mu_ev: Sampling::Values(array![-0.3, 0.0, 0.3]),
        omega_ev: Sampling::Fixed(0.0),
    },
    kmesh: [60, 60],
    integration: Integration::Direct,
};
let response = gapped.response(&params);
let hall = response.hall(xy, 1e-3, None)?;
assert_eq!(hall.conductivity.len(), 3);
println!("K curvature: {:?}", valley.berry_curvature);
```

`Response<'a, SPIN, DIM, R>` borrows the model and `Parameters<DIM>`. Set
`kmesh` to counts, not a `KMesh`. At most one axis may use `Sampling::Values`;
`Conditions::fixed(t_kelvin, mu_ev, omega_ev)` fixes all three. Each method
shares k-point preparation across its samples, not across separate calls.
Results identify the sampled `axis`. Only optics permits nonzero or sampled
photon energy; DC requires `omega_ev: Sampling::Fixed(0.0)`.

| Method on `response` | Observable | Alternative to `Integration::Direct` |
| --- | --- | --- |
| `hall(dirs, eta, spin)` | Anomalous or spin Hall | `EnergyCut` (2D/3D) |
| `quantum_geometry(dirs, eta)` | Occupied metric and Berry curvature | `Simplex` (2D/3D) |
| `optical(dirs, eta)` | One interband component | `Simplex` (2D/3D) |
| `optical_tensor(eta)` | All ordered Cartesian components | `Simplex` (2D/3D) |
| `extrinsic_hall(dirs, eta, spin, symmetry)` | Berry-curvature dipole | `EnergyCut` (2D only) |
| `intrinsic_hall(dirs)` | Charge nonlinear Hall, no broadening | `EnergyCut` (2D/3D) |

Directions are two Cartesian rows or, for nonlinear Hall, three in
`(current, field_1, field_2)` order. `FieldSymmetry::Ordered` keeps this order;
`Symmetrized` averages the two field permutations. `None` requests charge;
`Some(SpinDirection::Z)` requests a spin current on a spinful model. Optical
conductivity excludes the Drude term and omits `e²/ℏ`; rows are components,
columns are samples. Broadening `eta`, chemical potential and photon energy
are in eV, temperature in kelvin.

Direct nonlinear Hall samples `−df/dE` and requires a positive temperature
with a finite Fermi-window peak at **every** sample. For zero temperature use
`EnergyCut` where supported; chemical-potential scans must be ascending.
Simplex methods interpolate energies and gauge-invariant velocity products
before evaluating denominators, rather than interpolating the final response.

For band-resolved data use `model.quantum_geometry_at(&k, xy, eta)?` or
`model.quantum_geometry_on(mesh.points(), xy, eta)?` without occupations.
`occupied_berry_curvature_at` and `occupied_berry_curvature_on` require fixed
DC conditions. Wilson loops need an isolated subspace and a loop closed modulo
a reciprocal vector. `model.berry_loop(&loop_k, &[0])?` uses SVD-unitarized
links; `berry_loop_det` takes the raw determinant phase. Both report `−arg(W)`
in radians. Batch and `wannier_centre` arrays are `(n_occ, n_loop)` with
independently sorted columns; divide by `2π` for centres in lattice units.

`Model<true, DIM, R>::edelstein_cubic(&params, direction, spin, refinement)`
computes the DC cubic Edelstein response
`(1/|det(lat)|) ∫ d^d k Σ_g [(s' v²)_g f''(E_g) - (s' b)_g (-∂f/∂E_g)]`:
`s'` is the directional derivative of the spin expectation
`⟨S_a/ħ⟩ = ⟨σ_a/2⟩`, `v` and `b` are the first and second directional
band derivatives, and `f''` is `Occupation::second_derivative`. The
`direction` is an unnormalized Cartesian weight (scaling it by `w` scales
the response by `w³`), the gauge is fixed Lattice, all bands are summed
without a window or truncation, and no charge, `e`, `ħ` or relaxation-time
prefactor is inserted. Only `Integration::Direct`, fixed DC
`omega_ev = 0`, and finite positive temperature at every sample are
accepted; zero temperature is rejected because `second_derivative` is a
derivative of a Dirac delta. At most one sampled axis is allowed and shares
one k-point spectrum. Uniform integration streams fixed contiguous k tiles
with only per-sample accumulators (no per-k band rows); adaptive refinement
retains its frontier and final leaf cells. Tiles and adaptive cells are
evaluated in parallel except on reference Netlib builds, where linear algebra
stays serial; pin BLAS threads to one when using parallel workers.

`refinement = None` uses the uniform `gen_kmesh` average. With
`Some(CubicRefinement)`, base cells are subdivided hierarchically when the
volume-weighted parent-child response difference exceeds `tolerance` or the
nearest distinct-energy gap is below `near_gap_ev`; `max_depth` must not
exceed 52, the deepest child-centre offset
`1/(kmesh[axis] * 2^(max_depth+1))` must exceed `f64::EPSILON / 4` on every
axis (otherwise deeper refinement is rejected before integration so child
centres cannot fold into their parents or a periodic equivalent),
`tolerance` must be finite and positive, and `near_gap_ev`
finite and nonnegative. These indicators are heuristic, not a rigorous error
bound; `diagnostics` reports leaf counts, the deepest retained level,
depth-limited and near-gap leaves, the largest observed parent-child
difference and `unconverged`. A same-slope group whose curvature blocks are
coupled by the spin operator returns
`TbError::ThirdOrderEffectiveTermRequired`. There is no band truncation or
large-band specialisation.

```rust
let mut spin_model = Model::<true, 1>::new(array![[1.0]], array![[0.0]], None)?;
spin_model.set_onsite(&array![1.0], Some(SpinDirection::Z))?;
spin_model.add_hop(0.5, 0, 0, &array![1], Some(SpinDirection::X))?;
let cubic_params = Parameters {
    conditions: Conditions::fixed(300.0, 0.0, 0.0),
    kmesh: [8],
    integration: Integration::Direct,
};
let uniform = spin_model.edelstein_cubic(&cubic_params, [1.0], SpinDirection::Z, None)?;
let adapted = spin_model.edelstein_cubic(
    &cubic_params,
    [1.0],
    SpinDirection::Z,
    Some(CubicRefinement::new(2, 1e-6, 0.0)),
)?;
assert_eq!(uniform.response.len(), 1);
assert!(adapted.diagnostics.is_some());
```

## Boundaries, unfolding and Fermi surfaces

`cut_piece(layers, dir)?` opens one lattice direction for a finite slab or
ribbon; `cut_dot` selects a triangle, square, hexagon or octagon. For a
semi-infinite system, use a positive retarded broadening and surface momenta
with `DIM − 1` components. `None` chooses the principal-layer thickness from
the hopping range.

```rust
let surface = SurfGreen::from_model(&model, 1, 0.05, None)?;
let kp = array![0.25];
let edge = surface.kpath(&array![[0.0], [0.5]], 51)?;
let point = surface.spectrum_at(&kp, 0.0)?;
let curve = surface.spectrum_on(&kp, &energy)?;
let map = surface.spectrum(&edge, &energy)?;
assert!(point.left.is_finite());
assert_eq!(map.bulk.dim(), (edge.points.nrows(), curve.right.len()));
```

All three return `SurfaceSpectrum` with `left`, `right` and `bulk` densities
`−Im Tr(G)/π` per principal layer. The path arrays are `(nk, n_energy)`.
`surface.principal_layer(&kp)?` returns the intra- and inter-layer blocks
`(H0, H01)`. Use `surface.show_surf_state("edge", &edge, &["Γ", "X"], &energy)?`
with one label per surface node. For a 3D bulk, `surface.show_arc_state(name, &mesh, ef)?`
takes a `KMesh<2>` (at least two samples on each axis) and one energy.
The decimation keeps the ten-step cap; finite spectra do not certify convergence
when the broadening is small.

```rust
let u = array![[2.0, 0.0], [0.0, 1.0]];
let supercell = model.make_supercell(&u)?;
let weight = supercell.unfold(&u, &path, &energy, 0.03, 1e-6)?;
assert_eq!(weight.dim(), (energy.values().len(), path.points.nrows()));
```

Use an integer `U` with `det(U) > 1`, as for an enlarged supercell.
For `A_super = U A_primitive`, unfolding samples the **primitive** reciprocal
metric before folding `k → k Uᵀ`. Build the plotting path on the primitive
model. Unlike a surface map, the unfolded weight is indexed by energy first.
`model.add_magnetic_field(2, [4, 4], 1)?` creates a 2D magnetic supercell
threaded by one flux quantum `h/e`, i.e. `1/16` per primitive cell.

`model.show_fermi_surface(&mesh, ef, name)?` takes a `KMesh<DIM>` in 2D/3D;
`model.show_fermi_surface_plane(&plane, ef, name)?` takes a `KPlane<3>` for a
3D slice. The native 3D surface plot projects independent triangles. Dense
surfaces use a raster layer with vector axes; the full triangle table is
always written. Use BXSF or FRMSF for interactive viewing and large meshes.
The 3D exporters still take counts: `model.write_bxsf(&[40, 40, 40], ef, name)?`
records `ef` in the header, while `Rustb::write_spin_frmsf(&up, &down, &[40, 40, 40], ef, name)?`
subtracts the common Fermi energy and labels the channels +1 and −1.

## Floquet drives

`model.driven(&drive)` returns a `Driven<'a, M>` borrowing both inputs. For
electrons, `W = ℏΩ` is the photon energy in eV. A `LightMode` specifies an
integer harmonic and a complex Cartesian amplitude of `a = eA/ℏ` in inverse
length units, with `a(t) = Re Σₙ aₙ exp(−inΩt)`.

```rust
use num_complex::Complex64 as C;

let mode = LightMode::new(1, array![C::new(0.12, 0.0), C::new(0.0, 0.12)]);
let drive = FloquetDrive::with_modes(20.0, vec![mode]);
let driven = model.driven(&drive);
let sambe = driven.sambe(&FloquetTruncation::new(2))?;
let folded = sambe.energies(at(&k))?.mapv(|e| Rustb::fold_quasienergy(e, drive.omega0_ev));
assert_eq!(folded.len(), 5 * model.nsta());

let opts = FloquetEffectiveOptions::new().with_order(2).with_harmonic_max(4);
let effective = driven.effective(&opts)?;
assert_eq!(effective.nsta(), model.nsta());
driven.sweep(&[(1, 4), (2, 4)], |(order, h), eff| {
    println!("order {order}, h = {h}: {:?}", eff.energies(at(&k))?);
    Ok(())
})?;
```

- **Sambe** adds photon sectors `−N…N` in `(spin, photon, orbital)` order.
  For harmonics `H⁽ⁿ⁾ exp(−inΩt)` the blocks are `H⁽ᵐ⁻ⁿ⁾ + nW δₙₘ I`, requiring
  harmonics up to `±2N`. Folding maps energies to `[−W/2, W/2)` without
  discarding replicas.
- **Uniform van Vleck** keeps the basis size. Order zero is the driven mean;
  first order adds `[H⁽⁻ⁿ⁾, H⁽ⁿ⁾]/(nW)` summed over positive `n`. Recompute
  helicity-sensitive results from older time-reversed conventions rather than
  negating energies.
  `effective(None)` defaults to order 1 and `harmonic_max = 2`. This cutoff
  limits input harmonics, not generated commutators. Converge the input cutoff,
  inverse-frequency order and Sambe cutoff independently. A finite expansion
  need not converge near resonance. `sweep` lends one effective model per
  `(order, harmonic_max)` in input order; adjacent equal cutoffs can share work.
  A collinear pair supports `effective` and `sweep` independently per channel.
- **Coupling** on a bond `d = (R + τ_j − τ_i) · lat` is
  `exp(−i a(t)·d) [H + ℏ da/dt · (X − X_d)]`. Only `HasRMatrix` retains the
  projected position beyond the diagonal centres `X_d`. Neither uniform method
  expands in field amplitude. Returned position blocks are bare, not dressed by
  micromotion; an effective spectrum alone does not determine Floquet transport.
- **Multiple modes** interfere coherently by default. `driven.mode_resolved(&opts)?`
  adds each mode's correction to one common static Hamiltonian; it omits mixed
  paths and is not an exact all-orders phase average. `driven.effective_q(&opts, &q)?`
  uses one common Cartesian wavevector with spatial phase `exp(+i q·r)`. For
  `NoRMatrix` and order ≥ 1 it adds only the `O(a² q/W)` correction: use
  positive harmonics with small `a·d` and `q·d`. Higher orders extend the
  uniform baseline only. Nonzero `q` is unsupported with `HasRMatrix`.

## Interactions and spin waves

`HubbardModel` performs unrestricted Hartree–Fock on the full local 2×2 spin
density matrix. The result is an ordinary spinful model with the converged
chemical potential shifted to zero. `FixedInitialFilling` preserves the bare
filling at the reference chemical potential; `FixedChemicalPotential` lets
the filling vary. For metals, converge the mesh and use a small finite width
in eV or `Occupation::FermiDirac { temperature_kelvin }`.

```rust
use Rustb::{MeanFieldConstraint, MeanFieldParams};

let mut chain = Model::<true, 1>::new(array![[1.0]], array![[0.0]], None)?;
chain.add_hop(-1.0, 0, 0, &array![1], None)?;
let solver = HubbardModel::with_uniform_u(chain, 1.0)?;
let params = MeanFieldParams::new(
    [80],
    MeanFieldConstraint::FixedInitialFilling { reference_mu: 0.0 },
    Occupation::FermiSmearing { width: 0.05 },
);
let hf = solver.solve_hartree_fock(&params)?;
let moment = hf.spin_moment(&params.k_mesh, 0.0, params.occupation)?;
println!("Spin per cell in units of ℏ: {moment:?}");
```

`Magnon::from_model(&source, &exchange_params)?` extracts isotropic exchange
from a collinear spinful model or a `CollinearModel`. For a 2D source start
with `ExchangeParams::new(&array![9, 9])` and check mesh convergence. Method
syntax `source.to_magnon(&exchange_params)?` requires `ToMagnon`. Use matching
Wannier gauges and one common `E_F = 0`. Pair extraction additionally requires
identical ordered `hamR` arrays; it uses the up-channel geometry and retains
atoms and the site-to-atom mapping. Exchanges use the TB2J ordered-pair,
unit-vector convention: positive `J` favours ferromagnetic alignment.

`magnon.energies(at(&q))?`, `magnon.eigenpairs(on(&path))?` and
`magnon.dos(&mesh, &energy, sigma)?` use the nonnegative spin-wave branch.
For `n` spins, `nband() = n` and `basis_dim() = 2n`. Positive-frequency Nambu
kets use the metric `diag(I, −I)`, not the electronic inner product. The
`Eigenpairs<_, _, true>` result therefore has no electronic `transform` or
`expectation` method. Goldstone zero modes are Euclidean-normalized null vectors.

For magnons, `.driven(&drive).sambe(&trunc)?` gives a bosonic propagator solver;
`.effective(None)?` supports only the time average. For transverse coupling
in a spin-conserving collinear magnet, `MagnonSambe::new_aharonov_casher`
uses a three-component electric field scaled by `g μ_B/(ℏ c²)`, not `eA/ℏ`.

`magnon.driven(&drive).superexchange(u_ev, harmonic_max)?` treats the **entire**
intersite isotropic `tr(J)/3` as half-filled, single-orbital superexchange.
It leaves DMI, traceless anisotropy and onsite terms undressed. Avoid charge
resonances `U ≈ mW`, converge the harmonic cutoff and check reference-state stability.
See the [superexchange derivation](src/magnon/driven_theory.md).

### Nonequilibrium Keldysh–LKAG exchange

Use `model.keldysh(&mesh)?` for stationary electrons or
`model.driven(&drive).keldysh(&mesh, &trunc)?` for a periodic steady state.
Both accept a spinful model or a collinear pair. The [dimer example](examples/keldysh.rs)
compares a Fermi bath, two biased sites and a light drive:

```sh
OPENBLAS_NUM_THREADS=1 cargo run --release --features openblas-system --example keldysh
```

`solver.exchange(&bonds, &edges, &bath)?` returns the two directed 3×3
responses per bond in eV. For a collinear +z reference, compare `forward[[0,0]]`
with `reverse[[0,0]]`. A nonzero `nonreciprocal()` cannot be represented by a
conservative pair Hamiltonian. This is a frozen single-particle calculation:
`gamma_ev` is a physical bath linewidth, not a numerical contour shift. The
driven calculation solves the full truncated Sambe problem, sampling each
photon sector at `E - nW`. Supply bin edges spanning exactly one zone from
`-W/2` to `W/2`. See [conventions, convergence and two-time kernels](SKILLS.md#nonequilibrium-keldyshlkag-exchange).

## Wannier90 and optional symmetry

`Model::<false, 3, HasRMatrix>::from_hr("data/", "seed", ef)?` reads
`seed_hr.dat`, `seed.win` and `seed_r.dat` and shifts energies by `−ef`.
`NoRMatrix` skips `_r.dat`; otherwise its translation set must match `_hr.dat`.
`_centres.xyz` and `_wsvec.dat` are optional. Keep the original `.win` projection
order: ambiguous or bond-centred blocks may fall back to that order. Match the
spin convention to the run. Use a trailing separator on directory prefixes.

`output_hr`, `output_win`, `output_xyz`, `output_poscar` and, for `HasRMatrix`,
`output_r` are model methods. Create the output directory first. The two
matrix writers use the same lexicographic translation order, 1-based indices
and six decimals, not full precision.
`Rustb::write_txt` and `Rustb::write_txt_1` write 2D and 1D arrays.

With `cryspglib`, a 3D model with explicit atoms can query `crystal_symmetry`,
magnetic groups, character tables and irreducible meshes. Supply fields already
in the Hamiltonian via `SymmetryParameters::external_fields`; requesting time
reversal for mesh reduction is an assertion, not a test. Structural symmetry
only supplies candidates. `check_hamiltonian_symmetry` checks the complete
real-space support; a missing basis action is unresolved, not broken.
`symmetrize_hamiltonian` projects onto a validated target and returns a new
model. For spinless models, `symmetrize_centres` changes centres alone;
`symmetrize_model_and_centres` also projects the operators. On collinear pairs,
`symmetrize` uses the full certified spin group and `symmetrize_unitary` uses
its unitary subset. A channel swap need not be antiunitary. For coplanar
non-collinear moments on a spinful model, obtain the target with
`model.coplanar_spin_group_from_atoms(SpinTolerances::default())` or
`model.coplanar_spin_space_group_from_atoms(SpinTolerances::default())` (or the
free detect functions) and pass it to the same
`symmetrize_hamiltonian(&target, &AtomicOrbitalBasis, &params)` entry; a
`CoplanarSpinSpaceGroup` projects over its `finite_group()` and also exposes the
spatial space group, finite spin point group, and projection/pairing maps. The
independent `O(2)` spin action reaches the ordinary
`BasisSymmetryRepresentation` provider through `BasisActionContext::spin_action`;
`AtomicOrbitalBasis`, `ScalarSiteBasis` and `CenterResolvedBasis` honor it
automatically. Closed unitary or mixed subgroups, including zero-translation spin point groups,
use the same entry and are revalidated with the tolerance stored in the target
certificate. `calculate_irrep`
reports complex unitary characters and marks unresolved band labels `???`.

## Documentation and development

From the Rustb checkout, choose the same backend for each command:

```sh
cargo run --release --features openblas-system --example graphene
cargo check --all-targets --features openblas-system
cargo test --release --features openblas-system
RUSTDOCFLAGS="--html-in-header docs-header.html" cargo doc --no-deps --features openblas-system
```

The [examples](examples/) and [cookbook](SKILLS.md) cover more workflows.
Use release mode for numerical tests. When Rayon parallelizes over k-points,
set `OPENBLAS_NUM_THREADS=1` or `MKL_NUM_THREADS=1` to avoid oversubscription.
Set `RUSTB_FOURIER_MEMORY_MIB` before the first solve to override the total
Fourier buffer target per process. This is not a hard memory limit.

## License

Licensed under either Apache-2.0 or MIT, at your option.
