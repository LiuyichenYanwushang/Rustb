# Rustb 0.8.2 — Practical API Guide

Start with a model, choose the points to sample, then ask for energies or
states. For example, a chain with nearest-neighbour hopping `-1` eV has
`E(k) = -2 cos(2πk)`:

```rust
use ndarray::array;
use Rustb::prelude::*;

fn main() -> Rustb::Result<()> {
    let mut chain = Model::<false, 1>::new(array![[1.0]], array![[0.0]], None)?;
    chain.set_hop(-1.0, 0, 0, &array![1], None)?;
    let path = chain.kpath(&array![[0.0], [0.5]], 101)?;
    let bands = chain.energies(on(&path).parallel())?;
    assert_eq!(bands.dim(), (101, 1));
    assert!((bands[[0, 0]] + 2.0).abs() < 1e-12);
    let states = chain.eigenpairs(at(&path.points.row(100)))?;
    assert!((states.energies[0] - 2.0).abs() < 1e-12);
    Ok(())
}
```

Use Rust 1.90 or newer and select [one BLAS/LAPACK backend](#blaslapack-backends).
The remaining snippets are separate examples inside functions returning
`Rustb::Result<()>`. They assume a model of the indicated dimension (usually
2D), these imports, and any extra imports shown in that section:

```rust
use ndarray::{arr1, arr2, array, Array1, Array2};
use num_complex::Complex;
use Rustb::prelude::*;
```

The prelude brings `Solve`, `Kpath`, `CutModel`, `Floquet`, `RMatrixData` and
`ToMagnon` into scope. For Brillouin-zone integrals use `model.response(&params)`;
for a periodic drive use `model.driven(&drive)`. Both borrow their inputs.
Use `Rustb::model::physics` for the Bloch Hamiltonian and DOS documentation,
`Rustb::model::utils` for lattice-vector and array helpers (`find_R`,
`remove_row`, `remove_col` are also at the crate root), `geometry` for Wilson
loops and `response` for Berry-curvature responses. See rustdoc for complete
mathematical definitions and error semantics.

`Model::validate()` checks array shapes, finite Hamiltonian/position data,
an invertible lattice, and atom/orbital references. Deserialization and
high-level response/DOS entry points run these checks. It does not certify
Hermiticity or every real-space support convention; directly editing public
model fields still requires the caller to preserve those invariants.

## 1. Model construction

### Model type parameters

| Parameter | Meaning |
|---|---|
| `SPIN: bool` | `false` for spinless; `true` for a spin-up/spin-down basis |
| `DIM: usize` | Real-space dimension, normally 1, 2, or 3 |
| `R: RMatrixData` | `NoRMatrix` by default; `HasRMatrix` stores position matrix elements |

For concrete `HasRMatrix`, `use Rustb::RMatrixData;` (or the prelude) keeps
`.select(axis, indices)` wrapper-preserving; without the trait in scope, deref
calls ndarray's `select`, returning `Array4<Complex<f64>>`. For generic
`R: RMatrixData`, selection returns `R`: Rustb's `HasRMatrix` wraps the selected
`Array4`, while `NoRMatrix` has no storage and returns itself. The shared method
name is intentional.

```rust
let lat = arr2(&[[1.0, 0.0], [0.0, 1.0]]);
let orb = arr2(&[[0.0, 0.0], [0.5, 0.5]]);

let spinless = Model::<false, 2>::new(lat.clone(), orb.clone(), None)?;
let spinful = Model::<true, 2>::new(lat.clone(), orb, None)?;
let centres = array![[0.0, 0.0], [0.5, 0.5],  // up
                     [0.0, 0.1], [0.5, 0.4]]; // down
let split = Model::<true, 2>::from_state_centres(lat, centres, None)?;
assert_eq!((split.norb(), split.nsta()), (2, 4));
```

`lat` is a square `DIM × DIM` matrix whose rows are real-space lattice
vectors. `Model::new` takes `norb` fractional centres and copies them into
both spin blocks when spinful. `Model::from_state_centres` takes all `nsta`
rows, allowing up and down Wannier centres to differ. Use it when rebuilding
from `model.orb`: that array already has one row per state (`2 * norb` in
spin-major order when spinful). `norb()` counts the paired orbital labels
used by atoms and `orb_projection`. `None` means no atom metadata. Symmetry and irrep
bases additionally require both spin blocks of a paired slot to share one
integer cell representative; a nonzero lattice-vector offset between them is
rejected instead of analysed.

### Collinear spin channels

Import `Rustb::CollinearModel` for uncoupled up and down channels.
`CollinearModel::new(up, down)?` consumes two `Model<false, DIM, R>` values
and validates each. The lattice entries and full `Atom` lists must match
exactly, in order: species, fractional positions, orbital IDs and optional
magnetic moments (`None` is not `Some([0.0; 3])`). No tolerance, coordinate
wrapping or reordering is applied. Both channels must have the same orbital
count and exactly equal ordered `orb_projection` (orbital types and order).
Orbital centres may differ; `ham`, `hamR`, and `rmatrix` remain independent. The pair
stores two owned models: common metadata is an equality invariant, not
physically deduplicated storage. Use a common energy reference: there is no
automatic alignment, band/phase tracking, or spin mixing. For coupled
channels, use `Model<true, DIM, R>` instead.

`up()` and `down()` borrow the channel models. To edit them, consume the pair
with `let Channels { up, down } = pair.into_channels();` and reconstruct it
after editing. `lat()` and `atoms()` borrow the
common values from up. Model-style getters `dim_r()`, `has_rmatrix()` and
`natom()` describe the shared dimension, position-matrix availability and atom count.
`atom_list()` returns per-atom orbital counts; `atom_position()` returns common
fractional atom positions with shape `(natom, DIM)`. `rec_lat()?` returns
reciprocal vectors as rows, satisfying `B Aᵀ = 2π I`, just as for `Model`.

The shared single-channel count follows the spinless convention:
`pair.nsta() == pair.norb() == pair.up().norb() == pair.down().norb()`, never
the sum of the channels or twice the shared count. Channel-specific
orbital/Hamiltonian queries stay on `up()`/`down()`; no `Deref` or mutating API
is forwarded. `nband()` and `basis_dim()` also refer to one channel.

`Kpath::kpath` uses the common lattice and the same node-preserving sampler as
`Model`. Input k-points are fractional reciprocal coordinates; distances omit
`2π`. `Solve` wraps each channel's usual result in `Channels<T>`:

```rust
// Given `pair: CollinearModel<2>`.
assert_eq!(pair.nsta(), pair.norb());
assert_eq!(pair.norb(), pair.up().norb());
let nodes = array![[0.0, 0.0], [0.5, 0.0]];
let path = pair.kpath(&nodes, 101)?;
let Channels { up, down } = pair.energies(on(&path).parallel())?;
assert_eq!(up.dim(), (101, pair.nband()));
assert_eq!(down.dim(), up.dim());

let k = array![0.25, 0.0];
let states = pair.eigenpairs(at(&k).window(-0.5, 0.5, 0.0))?;
assert_eq!(states.up.vectors.nrows(), states.up.energies.len());
assert_eq!(states.down.vectors.ncols(), pair.basis_dim());

// For another independent calculation, borrow up first, then down.
let h = pair.try_map_channels(|m| m.hamiltonian(at(&k), Gauge::Atom))?;
assert_eq!(h.up.dim(), h.down.dim());
```

`try_map_channels` stops on the first error. For operations coupling the two
channels, use the dedicated pair methods instead.

Each spectrum is sorted independently at each k-point. Batch rows follow
input k-point order, with one column per band in that channel. Eigenvectors
are row kets in each channel's own `Gauge::Atom`: `C[band, basis]` for one k
and `C[ik, band, basis]` for batches, satisfying `H C^T = C^T diag(E)`.
Windowed methods use the same `(low, high]` and absolute energy tolerance in
both channels; nonpositive tolerance selects LAPACK's default. Selection
counts can differ, including zero; each selected eigenvector array has shape
`(nselected_channel, nband_channel)`. Parallel methods run the channels
sequentially and parallelize k-points within each channel. See
[eigenvector conventions](<SKILLS.md#eigenvalue-ordering-and-eigenvector-axes>).

### Embed a collinear pair in a spinful model

`CollinearModel::to_spinful(&self) -> Result<Model<true, DIM, R>>` is a
one-way, borrowing storage conversion:

```rust
let spinful = pair.to_spinful()?;
assert_eq!(spinful.norb(), pair.norb());
assert_eq!(spinful.nsta(), 2 * pair.nsta());
// `pair` is unchanged and can still be solved channel by channel.
```

The result orders states as `[all up; all down]`, preserving each channel's
centres independently. Its support is `S_up ∪ S_down ∪ {0}`, with `R = 0`
first and all remaining vectors in lexicographic order; if absent from both
channels, the origin is added as a zero block. Missing channel blocks are
zero-filled; duplicate translations within a channel are summed.
`H` and, for `HasRMatrix`, every full position-matrix block (including nonlocal
and off-diagonal orbital entries) are embedded block diagonally in spin.
`NoRMatrix` remains storage-free. Common atoms, `OrbitalId`s and projections
are kept once, so the physical orbital count is unchanged. No SOC, spin-flip
terms, energy alignment or symmetry projection is introduced. This embedding
does not align independent Wannier gauges or infer cross-channel spatial
overlaps. Interpreting the canonical transverse spin operators assumes a
corresponding common orbital gauge, not merely matching orbital labels;
unequal spin centres remain supported. No reverse conversion API is provided.


### Expand a collinear pair

`CollinearModel::make_supercell(&u)` expands both channels with one integer
matrix and revalidates the shared lattice/atom/orbital invariant. Each channel
folds its own centres and position blocks, then `CollinearModel::new` rejects a
structural disagreement instead of mixing the two.

### Hoppings and onsite terms

```rust
let mut model = Model::<false, 2>::new(
    arr2(&[[1.0, 0.0], [0.0, 1.0]]),
    arr2(&[[0.0, 0.0]]),
    None,
)?;

model.set_hop(-1.0, 0, 0, &array![1, 0], None)?;
model.add_hop(-0.5, 0, 0, &array![0, 1], None)?;
model.set_onsite(&arr1(&[0.2]), None)?;
```

`set_hop` replaces the selected entries of `⟨i,0|H|j,R⟩`, `add_hop` accumulates
and `del_hop` zeros them. Each maintains the Hermitian conjugate at `-R`;
do not add it twice. Use orbital indices in `0..norb()` and `DIM` integer
translations. `set_onsite` and `add_onsite` take one real amplitude per orbital;
`set_onsite_one` sets a single orbital. These edits return `Result<()>`.
Invalid indices, nonfinite amplitudes, complex diagonal onsite terms and spin
decoration on a spinless model are errors, not partial edits. To overwrite
one **state** pair instead, `model.add_element(z, i, j, &r)?` uses indices in
`0..nsta()` and sets the conjugate too. Despite its name, it does not accumulate.

For a spinful model, `None` means a spin-independent identity term. Use
`SpinDirection::X`, `SpinDirection::Y`, or `SpinDirection::Z` for a Pauli
component. To superpose terms that address the same entries, use `add_hop`:

```rust
let mut spinful = Model::<true, 2>::new(
    arr2(&[[1.0, 0.0], [0.0, 1.0]]),
    arr2(&[[0.0, 0.0]]),
    None,
)?;
spinful.set_hop(-1.0, 0, 0, &array![1, 0], None)?;
spinful.add_hop(0.1, 0, 0, &array![1, 0], SpinDirection::Z)?;
```

### Spin operators

Spinful models provide the dimensionless operator `S_a / ℏ` directly:

```rust
let sx = spinful.spin(SpinDirection::X)?;
let sy = spinful.spin(SpinDirection::Y)?;
let sz = spinful.spin(SpinDirection::Z)?;
assert_eq!(sz.dim(), (spinful.nsta(), spinful.nsta()));
let k = array![0.0, 0.0];
let spin_by_band = spinful.spin_expectation(at(&k))?; // (nsta, 3): x, y, z
```

`spin` takes a `SpinDirection`, not an `Option`, and returns
`Result<Array2<Complex<f64>>>`. The matrix is `σ_a ⊗ I_norb / 2` in the basis
`(all ↑ orbitals, all ↓ orbitals)`: `Sy` has `-i/2` in its upper-right
orbital diagonal and `+i/2` in the lower-left. This method is available only
on `Model<true, DIM, R>`, for either position-matrix storage type, without
requiring atoms or projections. A spin current additionally combines this
operator with velocity as `{S_a / ℏ, v} / 2`.

### Orbital projections

`orbital_angular` requires orbital projections and an explicit owning atom for
every orbital:

```rust
let mut model = Model::<false, 2>::new(
    arr2(&[[1.0, 0.0], [0.0, 1.0]]),
    arr2(&[[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]),
    Some(vec![Atom::with_orbitals(
        array![0.0, 0.0],
        AtomType::C,
        [OrbitalId::new(0), OrbitalId::new(1), OrbitalId::new(2)],
    )]),
)?;
model.set_projection(&[OrbProj::px, OrbProj::py, OrbProj::pz])?; // one per orbital
let angular_momentum = model.orbital_angular()?;
assert_eq!(angular_momentum.dim(), (3, model.nsta(), model.nsta()));
let states = model.eigenpairs(at(&array![0.0, 0.0]))?;
let lz_band = states.transform(&angular_momentum.index_axis(ndarray::Axis(0), 2))?;
```

The result contains `(Lx, Ly, Lz) / ℏ` in the model basis, even for a 1D or
2D crystal. A spinful model uses `diag(L_a, L_a)` in the basis
`(all ↑ orbitals, all ↓ orbitals)`; it does not include spin angular momentum.
With the row kets `C[band, basis]` in `states.vectors`, `states.transform(&L_a)?`
computes `C.mapv(|z| z.conj()).dot(&L_a).dot(&C.t())` in the band basis.

This is a local atomic approximation derived from the angular projections;
inter-atom blocks are zero. The projection metadata does not distinguish
radial shells or local coordinate frames. Use an orthonormal angular basis
consistent with the model. A truncated shell returns `P L_a P / ℏ`, which
need not obey the full angular-momentum commutators. This operator is not
the Bloch-state orbital magnetic moment or bulk orbital magnetization.

### Wannier90 import

`Model::from_hr` reads three-dimensional Wannier90 data. The model type
selects whether to load `_r.dat`; no I/O trait import is needed:

```rust
let model = Model::<false, 3>::from_hr("path/to/files/", "wannier90", 0.0)?;
let model_with_r = Model::<false, 3, HasRMatrix>::from_hr(
    "path/to/files/", "wannier90", 0.0,
)?;
```

The `HasRMatrix` form includes position-matrix contributions in velocity
operators. `_r.dat` and `_hr.dat` must declare the same set of translations;
block order can differ. The importer rejects truncation, invalid indices, zero
weights, and overflowing sizes. `zero_energy` must be finite. Element labels are matched
case-insensitively, so the species token of a `.win` projection line, the
`atoms_cart`/`atoms_frac` labels and the extra-atom labels of `_centres.xyz`
may be spelled `v`/`V` or `cl`/`Cl`; the orbital token after `:` remains
case-sensitive. Orbital labels follow the Wannier90 built-in angular-function
order (`p`: pz, px, py; `d`: dz2, dxz, dyz, dx2-y2, dxy). The base order is the
delivered projection block (each projection line over its matching atoms in atom
order; this matches Wannier90's state order when the `.win` file matches the
run). When `_centres.xyz` stores one atom-centred contiguous block per atom,
whole blocks are matched to the nearest atom, so a block order differing from the
atom list is handled; bond-centred hybrids and ambiguous blocks fall back to the
delivered projection order with a warning, and the labels can then be wrong if
that `.win` file was reordered relative to the run. Optional wsvec files and coordinate unit conversion retain
their existing behavior.

When exported from the same model, `_hr.dat` and `_r.dat` have identical
translation block order: ascending lexicographic `(Rx, Ry, Rz)`, with `Rz`
varying fastest. Only the file block order changes; 1-based matrix indexing
and the physics are unchanged. Neither writer modifies the model or
synthesizes missing conjugate blocks:

```rust
model_with_r.output_hr("out/", "wannier90")?; // 5I5,2F12.6; unit weights
model_with_r.output_r("out/", "wannier90")?;  // 5I5,6F12.6; Cartesian Å, no weights
model_with_r.output_poscar("out/")?;           // crystal structure, requires atoms
```

The files round to six decimal places. Use the in-memory model or a full-precision
serialization for smaller symmetry residuals. Non-finite and over-width fields
are rejected before the destination file is opened.

### Aligning orbital positions with their atoms

`shift_to_atom` borrows `&self` and returns `Result<Self>`. Keep the returned
model rather than expecting an in-place edit:

```rust
let aligned = model_with_r.shift_to_atom()?;
assert_eq!(aligned.ham, model_with_r.ham);
```

Only the fractional coordinates of atom-owned orbitals change, to those of
their parent atoms. The real-space Hamiltonian and position matrix are unchanged;
this is not a gauge transformation. Explicit edits (`set_*`, `add_hop`,
`remove_*`, `reorder_atom`) act in place. `remove_atom(&indices)?` removes
the atoms and their owned orbitals; `remove_atoms_only(&indices)?` detaches
the metadata but keeps the orbitals.

### Numeric bounds and serialized models

Hopping amplitudes use `Into<Complex64>`; `f64` and `Complex64` are accepted.
The raw array helpers `Rustb::gen_kmesh` and `Rustb::gen_krange` accept
`num_traits::Float`, including `f32`/`f64`. Text output uses standard
formatting bounds.

Model deserialization keeps the existing fields and legacy atom representation.
Unknown or duplicate fields are rejected, as are mismatched spin/dimension,
missing required fields and invalid model data. `HasRMatrix` requires `rmatrix`;
`NoRMatrix` still accepts a supplied matrix and discards it after parsing.


### Model inspection

```rust
let dimension = model.dim_r();
let orbitals = model.norb();
let states = model.nsta();
let atoms = model.natom();
let reciprocal_lattice = model.rec_lat()?;

let lattice = &model.lat;
// One row per state: `nsta` rows, spin-major when spinful.
let positions = &model.orb;
let hopping_vectors = &model.hamR;
let hopping_blocks = &model.ham;
```

## 2. k-points, bands, and density of states

`Solve<Q>` has two methods: `energies(query)?` for energies alone and
`eigenpairs(query)?` for energies **and** eigenvectors. Choose `Q` by how you
want to sample. The query borrows the coordinates, including strided ndarray
views; no copy of the point array is needed.

| Query | Type | Selection and scheduling |
|---|---|---|
| `at(&k)` | `Point<'_>` | All bands at one point |
| `at(&k).window(low, high, tol)` | `Point<'_, EnergyWindow>` | Only `(low, high]` at that point |
| `on(&points)` | `Batch<'_>` | All bands, sequential, one row per point |
| `on(&points).parallel()` | `Batch<'_>` | Same output order, request parallelism over points |

Reference Netlib uses shared CBLAS state. With `netlib-static` or
`netlib-system`, batch queries keep linear algebra serial even when
`.parallel()` is requested. With a thread-safe backend, keep BLAS at one
thread when distributing k-points over Rayon.

A window can select a different number of bands at each point, so it is not a
batch option. `Model`, `CollinearModel` and `Magnon` support all four forms.
Use `nband()` and `basis_dim()` on the concrete model for the full band and
ket axes; these counts differ for magnons.

### Uniform mesh and plane

```rust
let mesh = KMesh::<2>::new([51, 51])?;
assert_eq!(mesh.shape(), &[51, 51]);
assert_eq!(mesh.points().dim(), (51 * 51, 2));
let bands = model.energies(on(&mesh).parallel())?;

let plane = KPlane::new([0.0, 0.0], [0.5, 0.0], [0.0, 0.5], [21, 31])?;
let patch = model.energies(on(&plane))?;
assert_eq!(patch.dim(), (21 * 31, model.nband()));
```

`KMesh<DIM>` samples `[0, 1)` along each fractional reciprocal axis with the
**last** axis fastest. `KPlane<DIM>` samples `origin + i v1/n1 + j v2/n2`
with both upper edges excluded and the **first** direction fastest (row
`i + j*n1`). Both expose `.shape()` for the counts and `.points()` for the
`(npoints, DIM)` matrix. Both reject zero or overflowing sizes. For raw
arrays see `Rustb::gen_kmesh`, `Rustb::gen_kplane` and `Rustb::gen_krange`.

### High-symmetry path

```rust
let nodes = arr2(&[
    [0.0, 0.0],
    [2.0 / 3.0, 1.0 / 3.0],
    [0.5, 0.5],
    [0.0, 0.0],
]);
let labels = ["Γ", "K", "M", "Γ"];
let path = model.kpath(&nodes, 501)?;
let bands = model.energies(on(&path).parallel())?;
plot::bands(&path, &bands, &labels, "band_output")?;
```

`Kpath` is the trait; `KPath` is the result. `path.points` holds the sampled
fractional coordinates, `path.distance` the cumulative distances, and
`path.nodes` the distances at the requested nodes, **not** row indices.
`kpath` on a model, pair, magnon or surface requires at least two finite nodes,
distinct consecutive nodes and at least as many samples as nodes. It retains
every node, even next to a very short segment. Distances use the object's
reciprocal metric **without** `2π`; malformed or singular lattices are errors.

`plot::bands` takes a finite `(nk, nband)` array with at least one column.
It plots it as supplied without diagonalizing, shifting or sorting. Give one
nonempty label per node (`&[&str]`); avoid control characters, double quotes,
backslashes and backticks. The output directory receives `BAND.dat`, `KLABELS`,
`print.py` and `plot.pdf`. Rustb writes the data and optional Matplotlib script
first and never runs the script. All plotting works without external programs.

To save just a figure, supply a filename in an existing directory. `.svg` and
`.png` select those formats; otherwise the output is PDF. PDF and PNG use
bundled DejaVu Serif; SVG viewers may substitute fonts. Use plain Unicode within
the font's repertoire, not TeX. For CJK labels or scatter plots approaching
one million points (the converter's SVG node limit), write standalone SVG.
The default band label is `E (eV)`.

```rust
let zoom = plot::Axes { y_range: Some((-1., 1.)), ..Default::default() };
zoom.bands(&path, &bands, &labels, "zoom.svg")?;
// For a collinear pair on one path (up red, down blue):
zoom.spin_bands(&path, &up, &down, &labels, "spins.pdf")?;
let axes = plot::Axes { x_label: "E (eV)", y_label: "DOS", ..Default::default() };
axes.line(&x, &y, "dos.png")?;   // paired &[f64]; NaNs break the curve
axes.points(&x, &y, "samples.pdf")?;
plot::wannier_centres(&wcc, "wcc.pdf")?; // (n_occ, n_loop), radians
```

`Axes` also accepts `x_range`, `title`, `square` and `x_ticks`/`y_ticks`
(position/label pairs). Wannier plots use transverse path fraction `t` from
0 to 1 along `k_start + t * dir_1`, with vertical phases modulo `2π`.
`draw_heatmap` treats index 0 as x and index 1 as y,
masks NaNs and embeds the color layer as an image under vector axes in
PDF/SVG. Use these formats to inspect fine peaks: the PNG data rectangle
is 1920 × 1920 pixels and may miss features narrower than a pixel.

### One k-point and Bloch Hamiltonian

```rust
let k = arr1(&[0.25, 0.0]);
let h_atom = model.hamiltonian(at(&k), Gauge::Atom)?;
let h_lattice = model.hamiltonian(at(&k), Gauge::Lattice)?;
let band = model.energies(at(&k))?;
let subset = model.eigenpairs(at(&k).window(-1.0, 1.0, 0.0))?;
```

In the Atom gauge the hopping `t_ij(R)` carries phase
`exp[2πi k·(R + τ_j − τ_i)]`, using each state's own fractional centre.
The Lattice gauge omits both centres. Hamiltonians use full-basis queries
only, not energy windows. For several points, share the Fourier work:

```rust
let points = arr2(&[[0.25, 0.0], [0.3, 0.1]]);
let hams = model.hamiltonian(on(&points), Gauge::Atom)?;
assert_eq!(hams.dim(), (2, model.nsta(), model.nsta()));
```

The sequential batch uses GEMM to reuse contiguous hopping data across points;
`.parallel()` splits it into ordered ranges. Both gauges support non-contiguous
input views. Use bounded subsets if the complete H(k) array would be too large.

Both serial and parallel band/eigenvector solvers use this shared batch
constructor. Parallel jobs receive contiguous k-point ranges and process them
in batches sized from a total per-process Fourier buffer allowance `U`:

```
U = detected available memory / local process count
per-worker share = U / N
```

`N` is the current Rayon pool size for both serial and parallel solvers. A
serial solver uses one share, including inside an outer parallel loop; it
does not claim the whole process allowance. The share is fixed for the entire
call, including when there are fewer k-points than workers or only tail jobs
remain; idle workers' shares are never redistributed. For example, total
allowances of 256 GiB and 1.5 TiB with 64 workers give 4 GiB and 24 GiB per
worker, respectively. These are illustrative inputs, not measured machine RAM.

Memory detection targets Linux, taking the minimum of host `MemAvailable`
and each finite cgroup v1/v2 limit minus its current usage, including the
process's named cgroup, its ancestors and any exposed controller-root limit. A fully
readable unlimited hierarchy uses host availability; a physical controller
root need not expose a limit. An unreadable named ancestor or missing usage
for a finite limit makes detection unknown. Unavailable memory data or unknown
hierarchies use a total allowance of 128 MiB. The local process count is the
largest positive count reported by `SLURM_NTASKS_PER_NODE`,
`OMPI_COMM_WORLD_LOCAL_SIZE`, `MV2_COMM_WORLD_LOCAL_SIZE` or `MPI_LOCALNRANKS`,
defaulting to one; no MPI dependency is required.

`U` is resolved once per process, with no 128 MiB floor or 1 GiB cap. Set
`RUSTB_FOURIER_MEMORY_MIB` before the first solve to override the **total** `U`
with a positive integer number of MiB; the override is not divided by the
local process count. Zero, malformed and overflowing values use detection.
Both paths retain at least one byte and cap at the target's `isize::MAX`.
Pin this variable and the Rayon pool size (normally `RAYON_NUM_THREADS`) for
repeatable batching across runs: the machine snapshot can vary, and one-point
`zaxpy` versus multi-point `zgemm` sums can differ in their last bits. Set the
override when launcher counts or container memory limits are hidden.

The share sizes Bloch phase and Hamiltonian buffers, with no fixed point cap.
Every batch permits at least one k-point: a large Hamiltonian is not rejected
solely because it exceeds the share or even total `U`. Concurrency is reduced
when needed to keep such points within `U` where possible. This is a soft
Fourier buffer scheduling target, not a hard per-thread or process memory cap.
LAPACK buffers, orbital phases and returned arrays are additional; the
`nk * nsta^2` eigenvector output of `eigenpairs(on(&points).parallel())` can
dominate memory. Use `energies` if you do not need eigenvectors.

Batching is internal to the existing solver methods and requires no options.
Rayon chooses which workers run the jobs; they are not pinned to CPU cores.
Configure BLAS threading separately (for example `MKL_NUM_THREADS=1` with outer
Rayon parallelism).

### Eigenvalue ordering and eigenvector axes

For electronic models, both `Solve` methods propagate invalid-model, k-point,
generated-Hamiltonian and eigensolver errors. A batch validates the model once,
even when it contains zero k-points. Successful results contain only finite
energies and eigenvector components: finite matrix entries alone do not prevent
spectral overflow. Windowed solves check only the returned bands, so an omitted
overflowing band does not invalidate a finite subset. Hermiticity remains the
caller's responsibility. Wilson-loop methods also propagate solver errors.

Pass `at(&k).window(low, high, tolerance)` to either method to select energies
in `(low, high]`. Bounds and absolute convergence tolerance use the model's
energy units; nonpositive tolerances select LAPACK's default. Nonfinite or
unordered bounds and nonfinite tolerances return errors. No selected bands
produces empty energies and, when requested, a `(0, nsta)` eigenvector matrix.

`model.eigenpairs(at(&k))?` returns `Eigenpairs` with `.energies` of shape
`(nsta,)` and `.vectors` of shape `(nsta, nsta)`. Energies ascend, including all
spin states in one ordering. Row `vectors.row(n)` contains the **ket
coefficients** belonging to `energies[n]`; it is not a bra.

For `on(&points)` with or without `.parallel()`, these shapes become
`(nk, nsta)` and `(nk, nsta, nsta)`, indexed by `[ik, n]` and `[ik, n, basis]`.
The k axis preserves input order; each k-point is sorted independently by energy.
The basis axis follows the model: spin-up orbitals, then spin-down orbitals for
spinful models. This does not imply spin ordering of the bands. Neither query
tracks band character or aligns eigenvector phases between k-points.

All electronic eigenvectors use the Atom gauge. Let `C` be the returned
matrix at one k-point, and `*` mean elementwise conjugation:

```text
H C^T = C^T diag(E)
C* C^T = I
O_band = C* O C^T
```

For example, with `op` in the same Atom gauge and basis:

```rust
let states = model.eigenpairs(at(&k))?;
let op_band = states.transform(&op)?;      // all matrix elements
let diagonal = states.expectation(&op)?; // only <n|O|n>
let (energies, evec) = states.into_parts(); // move both arrays, no copy
let ket = evec.row(0); // H.dot(&ket) ≈ energies[0] * ket
```

These electronic `Eigenpairs` methods also work for selected bands and for
batches, where one common finite `(basis_dim, basis_dim)` operator acts at
every point. `transform` adds a leading point axis to the band-by-band matrix
for a batch. `expectation` has the same shape as `.energies` and keeps complex
values, since the operator need not be Hermitian. For a k-dependent operator,
project it separately at each k. Magnon kets require the bosonic metric and
do not expose these two electronic projections.

All internal full-spectrum calculations use one solver boundary that packs
logical matrices in Fortran layout and returns row kets, including strided
views. This avoids the raw `ndarray-linalg 0.18.1` C-layout complex transpose
behavior. `ndarray_linalg::conjugate()` means conjugate transpose, while
`mapv(|z| z.conj())` only conjugates; use the row-ket formula above.

Eigenvectors have arbitrary overall phases; a degenerate subspace admits
arbitrary orthonormal rotations. Compare residuals, overlaps or subspace
projectors instead of requiring elementwise equality across calls or backends.
The `Solve::eigenpairs` rustdoc includes a complex-H example checking these
conventions.

The low-level `ndarray_lapack::{eigh_x, eigh_r, eigvalsh_x, eigvalsh_r,
eigvalsh_v}` functions return `Result`. They require square matrices, accept
C/F/strided views, and honor the requested triangle of the logical input.
`eigh_x` and `eigh_r` return row kets directly; do not conjugate their result.

### Bloch orbital angular momentum

`Model::orbital_angular_momentum` computes the band-space Bloch operator
`L / hbar`, including complex off-diagonal elements, using Busch, Mertig and
Göbel (2023), Eq. (3). This differs from the atomic-orbital matrices returned
by `Model::orbital_angular()` and from bulk orbital magnetization.

```rust
// Energies in eV; lat and rmatrix in angstroms, as for velocities.
let k = array![0.2, 0.1];
let angular = model.orbital_angular_momentum(at(&k))?;
// shape: (3, nsta, nsta), axes Lx / Ly / Lz, ascending-energy band basis.
let lz_band0 = angular[[2, 0, 0]].re;
```

This isolated-band formula rejects gaps <= `1e-10` eV, non-Hermitian
operators, and invalid inputs. Band matrix elements transform covariantly
under band rephasing. In 2D only Lz is nonzero.

### Density of states

```rust
let mesh = KMesh::new([101, 101])?;
let energy = EnergyGrid::new(-4.0, 4.0, 801)?;
let (axis, dos) = model.dos(&mesh, &energy, 0.02)?;
assert_eq!(&axis, energy.values());
assert_eq!(dos.len(), 801);
```

`EnergyGrid::new(min, max, count)?` samples an inclusive, finite range with
`min <= max` and `count >= 1`. A single sample is `min`. Reuse the grid for
spectra, or borrow the raw array via `.values()`. DOS additionally requires
`min < max` and a finite positive Gaussian width `sigma` in energy units
with a finite peak. Both electronic and magnon DOS request a parallel mesh
solve and average `exp(-(E-E_nk)²/(2σ²))/(√(2π) σ)` over points, summing
over bands. A sufficiently wide, fine energy grid integrates to `nband()`.

## 3. Hubbard mean field

`HubbardModel` requires a spinful bare model. Supply either one interaction per
orbital or a uniform value:

```rust
let mut bare = Model::<true, 1>::new(
    array![[1.0]],
    array![[0.0]],
    None,
)?;
bare.add_hop(-1.0, 0, 0, &array![1], None)?;

let hubbard = HubbardModel::with_uniform_u(bare, 2.0)?;
```

Choose whether self-consistency keeps the chemical potential fixed or keeps
the initial electron filling:

```rust
use Rustb::{InitialMagnetization, MeanFieldConstraint, MeanFieldParams};

let constraint = MeanFieldConstraint::FixedInitialFilling {
    reference_mu: 0.0,
};
let occupation = Occupation::FermiSmearing { width: 0.01 };
let mut params = MeanFieldParams::new([200], constraint, occupation);
params.max_iterations = 500;
params.density_tolerance = 1e-10;
params.mixing = 0.2;
params.initial_magnetization = InitialMagnetization::UniformVector {
    moment_per_orbital: [1e-3, 0.0, 0.0],
};

let model = hubbard.solve_hartree_fock(&params)?;
```

For `MeanFieldConstraint::FixedChemicalPotential` the chemical potential
stays fixed. For `FixedInitialFilling`, Rustb first evaluates the bare-model filling at
`reference_mu` using direct Fermi occupations on the requested k-mesh. It then
solves for a new chemical potential at every iteration. The returned value is
an ordinary `Model<true, DIM, R>` with the converged chemical potential shifted
to zero. The unrestricted Hartree-Fock iteration uses a complete local `2 × 2`
spin-density matrix, so non-collinear `Sx`/`Sy` order generates the corresponding
complex Fock spin-flip terms.

Spin observables are available directly from any spinful model:

```rust
let k = array![0.25];
let spin_by_band = model.spin_expectation(at(&k))?;
let local_spin = model.local_spin_moment(&[200], 0.0, occupation)?;
let total_spin = model.spin_moment(&[200], 0.0, occupation)?;
let filling = model.electron_filling(&[200], 0.0, occupation)?;
```

`spin_expectation` takes a full-spectrum point query and returns `(nsta, 3)`;
`local_spin_moment` has shape `(norb, 3)`. Spin values are in units of `hbar`.
Inside a degenerate subspace the trace, not the individual band values, is
invariant. For custom non-collinear seeds, use
`InitialMagnetization::CustomVectors(Array2<f64>)`, whose rows contain
`[p_x, p_y, p_z] = 2<S>/hbar`.

## 4. Velocity, response, and quantum geometry

Call `let response = model.response(&params);` to borrow a model and
`Parameters<DIM>` as `Response<'a, SPIN, DIM, R>`. Creating the handle does
not start a calculation. Each method validates its own requirements and
returns a named result. Reusing the handle reuses the inputs, **not** a cache
of eigenvectors between calls. The three fields are `conditions`, `kmesh`
and `integration`:

| Field | Meaning |
|-------|---------|
| `conditions.t_kelvin` | Temperature in kelvin; `Sampling::Fixed(0.0)` is the exact zero-temperature step function |
| `conditions.mu_ev` | Chemical potential in eV |
| `conditions.omega_ev` | Photon or perturbation energy in eV; DC requires `Sampling::Fixed(0.0)` |
| `kmesh` | Uniform k-mesh `[usize; DIM]` |
| `integration` | `Integration::Direct` / `Simplex` / `EnergyCut` |

Everything a single method chooses is an argument of that method, never a field
of the shared structure. Nothing is defaulted: `Integration` and
`FieldSymmetry` implement no `Default`. Use finite, nonnegative `eta_ev` in
eV wherever a denominator is broadened.

| Method on `response` | Integration | Directions |
|---|---|---|
| `hall(dirs, eta_ev, spin)` | Direct / EnergyCut | rank 2 |
| `quantum_geometry(dirs, eta_ev)` | Direct / Simplex | rank 2 |
| `optical(dirs, eta_ev)` | Direct / Simplex | rank 2 |
| `optical_tensor(eta_ev)` | Direct / Simplex | all ordered Cartesian pairs |
| `intrinsic_hall(dirs)` | Direct / EnergyCut | rank 3 |
| `extrinsic_hall(dirs, eta_ev, spin, field_symmetry)` | Direct / EnergyCut | rank 3 |

Directions are `[[f64; DIM]; 2]` or `[[f64; DIM]; 3]`, with finite, nonzero
rows. `spin: Option<SpinDirection>` selects a charge current (`None`) or a spin
current (`Some(axis)`). A spinless model rejects `Some` with
`TbError::SpinNotAllowed`, including for per-k Berry curvature. The other
methods are charge-only: passing a spin argument is a **compile error**.
`Parameters.kmesh` holds counts, not a `KMesh` object; use `*mesh.shape()`
if you already have a matching one.

Each axis is either `Sampling::Fixed(value)` or `Sampling::Values(series)`.
**At most one axis may be `Values`**: that axis is evaluated from one shared
k-mesh preparation, so eigenstates, velocity kernels and band tracking are
computed once however many samples you ask for. Sampling two axes at once is
rejected before any k-mesh work. Temperature scans repeat energy cuts,
convolutions or optical simplex quadrature on the shared vertex data.
Quantum geometry also shares the geometry at each integration point across
temperatures or chemical potentials; occupation weights are sample-specific.

```rust
let mu = Array1::linspace(-1.0, 1.0, 101);

// fixed T and omega, sweeping mu
let hall = Parameters {
    conditions: Conditions {
        t_kelvin: Sampling::Fixed(30.0),
        mu_ev: Sampling::Values(mu),
        omega_ev: Sampling::Fixed(0.0),
    },
    kmesh: [51, 51],
    integration: Integration::Direct,
};

// Directions, broadening and spin current are method arguments.
let response = model.response(&hall);
let xy = [[1.0, 0.0], [0.0, 1.0]];
let hall_result = response.hall(xy, 1e-3, None)?;
let geometry = response.quantum_geometry(xy, 1e-3)?;
```

`Conditions::fixed(t_kelvin, mu_ev, omega_ev)` pins all three axes at once.
Results carry `axis: Rustb::ResponseAxis` — `Fixed`, or `Temperature` /
`ChemicalPotential` / `Frequency` with the sampled values. On Hall and nonlinear
Hall results, `single()` returns a scalar only for `Fixed`.

### Velocity operators

```rust
let k = arr1(&[0.2, 0.3]);
let (velocity, h_k) = model.velocity(at(&k), Gauge::Atom)?;
let directions = arr2(&[[1.0, 0.0], [0.0, 1.0]]);
let (projected_velocity, h_k) =
    model.velocity_projected(at(&k), Gauge::Atom, &directions)?;

let mesh = KMesh::new([21, 21])?;
let (velocities, hams) = model.velocity(on(&mesh), Gauge::Atom)?;
let (projected, hams) =
    model.velocity_projected(on(&mesh).parallel(), Gauge::Atom, &directions)?;
```

Both return `(operators, H)` and require a full-basis query. At one point,
`velocity` gives `(DIM, nsta, nsta)` and `velocity_projected` gives
`(directions.nrows(), nsta, nsta)`. Here the projection rows form an ndarray
with `DIM` columns, not a fixed-rank response argument. They are literal
Cartesian weights, not normalized by Rustb. A batch prepends `nk` to both
shapes, including H, which becomes `(nk, nsta, nsta)`.

H and the requested derivatives share phases and hopping reads, combining
sums in one GEMM per contiguous batch. Sequential `on` creates no Rayon jobs;
`.parallel()` partitions the points without changing output order. Workspace
and output grow with the point count. Both gauges retain position-matrix
commutators. Diagonalization, when requested by a solver, acts on each H(k)
separately; no block-diagonal matrix mixing different k-points is built.

For band energies together with their diagonal band velocities, call
`velocity_diagonal`; it takes a point or batch query and no `Gauge` argument:

```rust
let (energies, velocities) = model.velocity_diagonal(at(&k))?;
assert_eq!(energies.dim(), model.nsta());
assert_eq!(velocities.dim(), (model.dim_r(), model.nsta()));

let mesh = KMesh::new([21, 21])?;
let (band_e, band_v) = model.velocity_diagonal(on(&mesh).parallel())?;
assert_eq!(band_e.dim(), (21 * 21, model.nsta()));
assert_eq!(band_v.dim(), (21 * 21, model.dim_r(), model.nsta()));
```

`velocities[:, n]` (in a batch the last axis indexes bands) is the Cartesian
`∂E_n/∂k` of ascending-energy band `n`, equal to the diagonal of the full
band-basis `velocity` operator in the same eigenbasis (the diagonal
Hellmann–Feynman relation for an isolated band). The values are
gauge-invariant; the implementation works in the Atom gauge and accumulates
hopping-phase derivatives directly, without forming the centre or `HasRMatrix`
position commutators because they have zero diagonal in any eigenbasis of
`H(k)`. It uses the same convention as `velocity`: energy × length, **not
divided by `ħ`**. With energies in eV and `lat` in Å the array is in eV·Å; the
physical velocity is `v / ħ` after unit conversion
(1 eV·Å / ħ ≈ 1.519×10^5 m/s). For an oblique lattice with rows `A = lat`, the
fractional-to-Cartesian derivative is
`v_cart,α = (1/2π) Σ_β (∂E/∂k_frac,β) A_{βα}`; the returned array is already
Cartesian, with no axis-dependent `2π/a` shortcut. Outputs preserve input point
order; `.parallel()` splits points into contiguous ranges across Rayon
workers. Only the output arrays grow with `nk`: each contiguous range reuses
one fixed single-k scratch workspace instead of retaining per-point
Hamiltonian, eigenvector or velocity matrices. Peak memory is the output plus
workspaces for at most `min(threads, nk)` concurrent ranges, each holding
`(DIM+2)*nr + nsta + (DIM+3)*nsta^2` complex entries. On reference Netlib
builds (`netlib-static`/`netlib-system`) batch linear algebra stays serial
within a query. Pin BLAS threads to one (`OPENBLAS_NUM_THREADS=1` or
`MKL_NUM_THREADS=1`) when parallelizing across k-points to avoid
oversubscription. Chunk large queries when you want to bound output memory.

At a degeneracy the eigensolver returns an arbitrary orthonormal basis of the
multiplet, so individual velocities depend on that returned basis; their sum
over the multiplet (the subspace trace) is basis-independent. Do not rely on
band ordering inside the multiplet, and use the full `velocity` operator with
subspace projectors for off-diagonal elements or subspace-resolved quantities.
No band tracking is performed across k-points, so the same band index at
neighboring points need not follow one continuously across a crossing.

### Band derivatives and operator expectations

`Model::band_derivatives_projected(query, direction, &operator)` accepts a
point or batch query and returns `BandDerivatives` with `energies`,
`velocity`, `curvature`, `expectation` and `expectation_gradient`.
Every field is `(nsta,)` for `at` or `(nk, nsta)` for `on`, preserving
input point order with `.parallel()`. `direction` is an unnormalized
Cartesian weight vector; all derivatives are ordinary fixed-Lattice-gauge
Bloch derivatives (not the position-commutator `velocity`) in energy ×
length with `ℏ = 1`. `operator` is a constant Hermitian matrix in the model
basis.

```rust
let operator = ndarray::Array2::<num_complex::Complex64>::eye(model.nsta());
let direction = [1.0, 0.0];
let point = model.band_derivatives_projected(at(&k), direction, &operator)?;
assert_eq!(point.expectation_gradient.len(), model.nsta());
let points = array![[0.13, 0.27], [-0.21, 0.19]]; // away from degeneracies
let batch = model
    .band_derivatives_projected(on(&points).parallel(), direction, &operator)?;
assert_eq!(batch.velocity.dim(), (2, model.nsta()));

// Full isolated-band Cartesian tensors:
let hessian = model.band_hessian(at(&k))?; // (DIM, DIM, nsta)
let gradient = model.expectation_gradient(at(&k), &operator)?; // (DIM, nsta)
let batch_hessian = model.band_hessian(on(&points))?; // (nk, DIM, DIM, nsta)
let batch_gradient = model.expectation_gradient(on(&points), &operator)?; // (nk, DIM, nsta)
```

At a numerically degenerate Hamiltonian multiplet the directional kernel
diagonalizes the first-order slope block `A = P V P`, then the curvature
block `B = P W P + 2 P V R V P` inside equal-slope subblocks. A
same-slope/same-curvature multiplet has no unique per-band labels and returns
`TbError::AmbiguousBandBasis`. If equal-slope states split in curvature and
the operator couples those curvature blocks, the first-order expectation
gradient needs a third-order effective term; the call returns
`TbError::ThirdOrderEffectiveTermRequired` instead of an incomplete value.
`band_hessian` and `expectation_gradient` reject any numerically
degenerate multiplet. Degeneracy is decided by floating-point precision and
eigenpair residuals, not by a thermal width; near-degeneracies above that
tolerance are left untouched and denominators are never clamped.

### Cubic Edelstein response

For a spinful model, `edelstein_cubic(&params, direction, spin, refinement)`
computes the DC cubic response
`C = (1/|det(lat)|) ∫ d^d k Σ_g [(s' v²)_g f''(E_g; μ, T) - (s' b)_g (-∂f/∂E_g)]`,
where `s'` is the derivative of `⟨S_a/ħ⟩ = ⟨σ_a/2⟩`, `v` and `b` are
the first and second directional band derivatives and `f''` is
`Occupation::second_derivative`. `direction` is an unnormalized Cartesian
weight vector, so scaling it by `w` scales the response by `w³`; the
calculation is in the fixed Lattice gauge. All bands are summed, without a
window or truncation, and the result omits charge, `e`, `ħ` and
relaxation-time prefactors. The response is normalized by `1/|det(lat)|`.

```rust
let mut spin_model = Model::<true, 1>::new(array![[1.0]], array![[0.0]], None)?;
spin_model.set_onsite(&array![1.0], Some(SpinDirection::Z))?;
spin_model.add_hop(0.5, 0, 0, &array![1], Some(SpinDirection::X))?;
let params = Parameters {
    conditions: Conditions::fixed(300.0, 0.0, 0.0),
    kmesh: [8],
    integration: Integration::Direct,
};
let uniform = spin_model.edelstein_cubic(&params, [1.0], SpinDirection::Z, None)?;
let refined = spin_model.edelstein_cubic(
    &params,
    [1.0],
    SpinDirection::Z,
    Some(CubicRefinement::new(2, 1e-6, 0.0)),
)?;
assert!(uniform.single().is_some());
assert!(refined.diagnostics.is_some());
```

Only `Integration::Direct` and fixed DC `omega_ev = 0` are accepted, and at
most one `Parameters` axis may be sampled; all samples share one k-point
spectrum. Every sample must have finite positive temperature with a finite
Fermi-window peak. The exact zero-temperature second derivative is a Dirac
delta and is rejected before k-mesh work. With `refinement = None` the
response is the uniform `gen_kmesh` average. `Some(CubicRefinement)`
subdivides base cells hierarchically until neither the volume-weighted
parent-child response difference exceeds `tolerance` nor the nearest
distinct-energy gap is below `near_gap_ev`, or until `max_depth` (at most
52) is reached. The requested depth must also keep the deepest child-centre
offset `1/(kmesh[axis] * 2^(max_depth+1))` above `f64::EPSILON / 4` on every
axis; deeper refinement is rejected before integration (and any runtime child
centre folding into its parent or a periodic equivalent is an error) so deep
offsets cannot collapse onto the parent centre. These are heuristic
indicators, not a rigorous error bound:
`diagnostics` reports the deepest level, leaf and refined counts,
depth-limited and near-gap leaves, the largest observed parent-child
difference and `unconverged`. Uniform integration streams fixed contiguous k
tiles with only per-sample accumulators (no per-k band rows); adaptive
refinement retains its frontier and final leaf cells. Tiles and adaptive
cells are evaluated in parallel except on reference Netlib builds, where
linear algebra stays serial; pin BLAS threads to one when using parallel
workers. Equal-slope curvature blocks coupled by the
spin operator return `TbError::ThirdOrderEffectiveTermRequired`. There is no
band truncation or large-band specialisation.

### Temperature and occupation

The temperature axis selects the electronic occupation: `0.0` is the exact
zero-temperature step function, a positive value is a Fermi-Dirac
distribution at that temperature.

```rust
let zero_temperature = Sampling::Fixed(0.0);
let physical_temperature = Sampling::Fixed(30.0);
let temperature_series = Sampling::Values(Array1::linspace(0.0, 300.0, 31));
```

Direct Fermi-surface calculations containing `-df/dE` require a positive
thermal energy `k_B T` with a finite peak derivative `0.25 / (k_B T)`. Zero
widths or overflowing peaks reject the whole `Direct` call, including when
they occur inside a `Values` series. Subnormal widths with finite peaks remain
valid.
Energy-cut algorithms represent the exact zero-temperature delta function.

`Occupation::second_derivative(energy, mu)?` returns the second energy
derivative `d²f/dE²` used by the cubic Edelstein kernel. It is negative
below `mu`, positive above, zero at `energy == mu`, and evaluates the
exponentially small thermal tails with `t = exp(-|x|)` to avoid a
`1 - f` cancellation. Like `minus_derivative`, it rejects the exact
zero-temperature step function because the derivative is a Dirac delta; use
an energy-cut method or a finite smearing/temperature.

```rust
let occupation = Occupation::FermiSmearing { width: 0.1 };
assert!(occupation.second_derivative(0.1, 0.0)? > 0.0);
assert!(occupation.second_derivative(-0.1, 0.0)? < 0.0);
assert_eq!(occupation.second_derivative(0.0, 0.0)?, 0.0);
assert!(Occupation::ZeroTemperature.second_derivative(0.0, 0.0).is_err());
```

### Berry curvature

```rust
let k = arr1(&[0.2, 0.3]);
let directions = [[1.0, 0.0], [0.0, 1.0]];

// Band-resolved: no temperature, chemical potential, k-mesh or integration.
let bands = model.berry_curvature_at(&k, directions, 1e-3, None)?;

// Occupation-weighted: one fixed DC Conditions, still no k-mesh.
let conditions = Conditions::fixed(300.0, 0.0, 0.0);
let occupied = model.occupied_berry_curvature_at(&k, &conditions, directions, 1e-3, None)?;
let mesh = KMesh::new([21, 21])?;
let map = model.occupied_berry_curvature_on(
    mesh.points(), &conditions, directions, 1e-3, None,
)?;
```

These inherent per-k methods take ndarray references directly, not `at` or
`on` queries. `bands.berry_curvature` and `bands.energies` contain one value per band. The
occupied variants sum with the occupation selected by the fixed temperature and
chemical potential. For a spin Hall kernel pass the last argument as
`Some(SpinDirection::Z)`. These per-k-point methods evaluate one DC state, so
every axis of the `Conditions` must be `Fixed` and `omega_ev` must be zero. A
sampled axis or a nonzero frequency returns `InvalidResponseParameter`. The
band-resolved form takes no `Conditions` at all, so it cannot be given a swept
one.

### Hall conductivity

```rust
let mu = Array1::linspace(-2.0, 2.0, 101);
let params = Parameters {
    conditions: Conditions {
        t_kelvin: Sampling::Fixed(30.0),
        mu_ev: Sampling::Values(mu),
        omega_ev: Sampling::Fixed(0.0),
    },
    kmesh: [51, 51],
    integration: Integration::EnergyCut,
};

let directions = [[1.0, 0.0], [0.0, 1.0]];
let result = model.response(&params).hall(directions, 1e-3, None)?;
let sigma_vs_mu = result.conductivity; // one entry per sampled mu

// Given a spinful 2D model, request the z spin current explicitly.
let spin_hall = spinful.response(&params).hall(directions, 1e-3, Some(SpinDirection::Z))?;
```

`result.axis` is `ResponseAxis::ChemicalPotential(mu)`. `hall` returns the
occupation-weighted curvature integral divided by **signed** `det(lat)`,
without the charge Hall prefactor `-e²/ℏ`. `Integration::Direct` performs a
uniform k-point sum, `EnergyCut` a band-tracked cut in 2D or 3D. Both prepare
the k-mesh once per call and weight every sample. `EnergyCut` requires the
sampled chemical potentials to ascend. Finite-temperature energy-cut convolution
samples only the requested Fermi windows, so its sample count does not grow as
`1/T`. To scan temperature instead move `Values` to `t_kelvin` and fix `mu_ev`.

### Nonlinear Hall response

All public rank-three directions are current-first — the three rows are
`(current, field_1, field_2)`:

```rust
let mu = Array1::linspace(-1.0, 1.0, 101);
let conditions = Conditions {
    t_kelvin: Sampling::Fixed(30.0),
    mu_ev: Sampling::Values(mu),
    omega_ev: Sampling::Fixed(0.0),
};
let directions = [
    [1.0, 0.0], // current
    [0.0, 1.0], // field 1
    [1.0, 0.0], // field 2
];

let params = Parameters {
    conditions,
    kmesh: [51, 51],
    integration: Integration::Direct,
};
let intrinsic_result = model.response(&params).intrinsic_hall(directions)?;

let cut = Parameters { integration: Integration::EnergyCut, ..params };
let extrinsic_result = model.response(&cut).extrinsic_hall(
    directions, 1e-3, None, FieldSymmetry::Ordered,
)?;
```

For `(a,b,c) = (current, field_1, field_2)`, `FieldSymmetry::Ordered` uses
`Ω^{ab} v^c`; `FieldSymmetry::Symmetrized` averages it with `Ω^{ac} v^b`.
The two field orderings within a call share one eigendecomposition per point
and, for energy cuts, one band-tracking pass. Extrinsic energy cuts require
2D. `intrinsic_hall` is charge-only and has neither `eta_ev` nor
`field_symmetry`. Its current-first indices correspond to `σ_int^{bc;a}`,
with `G^{ij} = Re Σ_m v^i_nm v^j_mn/(E_n-E_m)^3` (no factor of two).
Both direct and energy-cut intrinsic kernels omit gaps `<= 1e-10` eV.
Both nonlinear entry points require
`omega_ev: Sampling::Fixed(0.0)`. `NonlinearHallResult::single()` mirrors
`HallConductivityResult::single()`.

Both nonlinear entry points require a normal, finite, nonzero lattice determinant
and check **every** final conductivity sample. Nonfinite output rejects the
whole call with `InvalidResponseParameter`; no partially valid scan is returned.
Extrinsic squared gaps and broadening must remain representable (with rounding
headroom for energy-cut interpolation). These are ordinary `f64` range checks,
not arbitrary-precision evaluation: a finite exact answer can still be rejected
when the required intermediate representation is unsupported.

Direct integration samples `-df/dE` on k-points, so **every** sample must have
a finite peak derivative `0.25 / (k_B T)`. Zero widths or overflowing peaks
reject the whole call before any k-mesh work. Use
`Integration::EnergyCut` for the exact zero-temperature Fermi surface.

### Quantum geometry

```rust
let mu = Array1::linspace(-1.0, 1.0, 101);
let params = Parameters {
    conditions: Conditions {
        t_kelvin: Sampling::Fixed(0.0),
        mu_ev: Sampling::Values(mu),
        omega_ev: Sampling::Fixed(0.0),
    },
    kmesh: [51, 51],
    integration: Integration::Simplex,
};

let directions = [[1.0, 0.0], [0.0, 1.0]];
let result = model.response(&params).quantum_geometry(directions, 1e-3)?;
let metric = result.metric; // one entry per sample
let berry_curvature = result.berry_curvature;

// Band-resolved data, with no occupation weighting or integration.
let local = model.quantum_geometry_at(&array![0.2, 0.3], directions, 1e-3)?;
let mesh = KMesh::new([21, 21])?;
let map = model.quantum_geometry_on(mesh.points(), directions, 1e-3)?;
```

The inherent `quantum_geometry_at` and `quantum_geometry_on` methods take
only a k-point (or list), the two directions and `eta_ev` — no `Conditions`
or grid configuration. The at/on/Direct kernel divides
velocities by a scaled gap/broadening norm before multiplying, so uniformly tiny
or large energy scales do not themselves destroy the metric. Singular unbroadened
gaps, lost scaled-velocity components and unrepresentable geometry return
errors instead of successful NaN/Inf or an uncertifiable zero. Simplex
interpolates pair gaps directly, rather than subtracting separately rounded
absolute energies.
Simplex retains unscaled interpolated primitives and rejects overflowing,
underflowed or nonzero-subnormal velocity products, whose relative information
cannot survive interpolation. Denominators need rounding headroom above the
numerical cutoff and below f64::MAX; use Direct for extreme-scale geometry.

### Optical conductivity

Returns the retarded **interband** Kubo conductivity with `e²/hbar` omitted,
normalized by `|det(lat)|`; it excludes Drude terms and exactly degenerate
pairs. Frequencies and broadening are in eV. Use positive `eta` at resonances;
an unbroadened pole returns an error. For `det(lat) > 0`, its insulating DC
antisymmetric part is minus the occupied Berry-curvature integral returned by
`Response::hall`, which retains a signed-determinant convention.

Full Cartesian tensors share one eigendecomposition and one band-tracking
pass across components, retaining the Cartesian band velocities. Simplex
frequency scans interpolate energies and kernels once per quadrature point
and reuse them across the full frequency list.

```rust
let params = Parameters {
    conditions: Conditions {
        t_kelvin: Sampling::Fixed(30.0),
        mu_ev: Sampling::Fixed(0.0),
        omega_ev: Sampling::Values(Array1::linspace(0.0, 4.0, 401)),
    },
    kmesh: [51, 51],
    integration: Integration::Simplex,
};

let response = model.response(&params);
// One projected component.
let result = response.optical([[1.0, 0.0], [0.0, 1.0]], 1e-2)?;
let sigma = result.conductivity; // (1, 401)

// Or request the full ordered Cartesian tensor in a single calculation.
let tensor = response.optical_tensor(1e-2)?;
assert_eq!(tensor.conductivity.dim(), (4, 401)); // 2D: xx, xy, yx, yy
```

Only the two optical methods may sample `omega_ev` — the four
DC entry points require `Sampling::Fixed(0.0)`. Optical response is
charge-only, so there is no `spin` argument to misstate. It may equally
sample `t_kelvin` or `mu_ev`, in which case the frequency stays fixed and the
columns follow that axis. The full-tensor entry point returns every ordered
Cartesian component `(0,0), (0,1), ..., (DIM-1,DIM-1)` as the rows of
`conductivity`, sharing one diagonalization and band-tracking pass; no empty
or sentinel direction matrix is involved.

### Intraband (Drude) terms

Both optical entry points are **interband** only: Drude terms and exactly
degenerate pairs are excluded. Build the intraband term from
`velocity_diagonal` and the positive Fermi window `-∂f/∂E` from
`Occupation::minus_derivative`. The diagonal-product formula below is valid
for nondegenerate bands, or for a degenerate multiplet whose projected
velocity operator is proportional to the identity inside the multiplet (for
example spin-degenerate bands with spin-independent velocity). For a generic
degenerate multiplet, `Σ_n v_nn^α v_nn^β` is not basis-invariant: use the full
`velocity` operator and form `Tr(P v^α P v^β)` with the subspace projector
`P`. In the valid cases, with a uniform mesh of `nk` points, the same
`1/|det(lat)|` fractional-k normalization as optical, and `e²/ħ` omitted:

```text
D^{αβ}   = (1/|det(lat)|) * (1/nk) * Σ_{k,n} (-∂f_k/∂E_nk) v_nk^α v_nk^β
σ̃_intra^{αβ}(ω) = i D^{αβ} / (ω + i η)
```

Use a finite temperature or smearing width: the exact zero-temperature
derivative is a Dirac delta and `minus_derivative` returns an error instead of
a scalar. `ω` and `η` use the same energy unit as the bands. Because
`velocity_diagonal` returns `∂E/∂k` in eV·Å (ℏ absorbed), convert velocities
to physical units before quoting a Drude weight in SI. A 2D example for the
nondegenerate / scalar-multiplet case above:

```rust
// Generic degenerate multiplets need Tr(P v^α P v^β) from the full `velocity`.
let mesh = KMesh::new([31, 31])?;
let (energies, velocities) = model.velocity_diagonal(on(&mesh).parallel())?;
let occupation = Occupation::FermiDirac { temperature_kelvin: 300.0 };
let mu = 0.0;
let det = model.lat[[0, 0]] * model.lat[[1, 1]]
    - model.lat[[0, 1]] * model.lat[[1, 0]];
let nk = mesh.points().nrows();
let mut drude = Array2::<f64>::zeros((2, 2));
for ik in 0..nk {
    for n in 0..model.nsta() {
        let weight = occupation.minus_derivative(energies[[ik, n]], mu)?;
        for a in 0..2 {
            for b in 0..2 {
                drude[[a, b]] +=
                    weight * velocities[[ik, a, n]] * velocities[[ik, b, n]];
            }
        }
    }
}
drude /= det.abs() * nk as f64;
// Add i * drude / (omega + i * eta) to the interband optical result.
```

## 5. Wilson loops and topology

Closed loops must end at a point differing from the first point by an integer
reciprocal lattice vector within `1e-9` per coordinate. All five loop and flux methods on `Model`
return `Result` and accept `&[usize]` for the band selection: array slices and
borrowed `Vec`s both work. Select at least one distinct, in-range band; loops
need at least two finite k-points of the model's dimension. The selected band
subspace must be isolated, with sufficiently fine sampling; no gap is certified.

```rust
let occupied = [0usize];
let loop_k = arr2(&[
    [0.0, 0.0],
    [0.25, 0.0],
    [0.5, 0.0],
    [0.75, 0.0],
    [1.0, 0.0],
]);

let phases = model.berry_loop(&loop_k, &occupied)?;
let total_phase = model.berry_loop_det(&loop_k, &occupied)?;

let centres = model.wannier_centre(
    &occupied,
    &arr1(&[0.0, 0.0]),
    &arr1(&[1.0, 0.0]),
    &arr1(&[0.0, 1.0]),
    101,
    101,
)?;
```

`berry_loop` uses SVD-unitarized links and returns unsorted eigenphases;
`berry_loop_det` returns the phase of the raw determinant product. Both use
`-arg(W)` in **radians**. Detected singular overlaps, zero/nonfinite determinants
(including underflow), and solver/SVD failures return errors.

`berry_phase(&occupied, &loops)?` takes `(n_loop, n_k, DIM)` coordinates and
returns `(n_occ, n_loop)`, sorting each column independently without tracking
phase branches. An empty outer batch returns `(n_occ, 0)` after validation.
`wannier_centre` has the same axis order, `(n_occ, nk1)`, and units; divide by
`2*pi` for centres in lattice units. It includes endpoints along both directions,
requires `nk1, nk2 >= 2`, and `dir_2` must close modulo a reciprocal vector.

`berry_flux` takes the same origin and two directions plus `nk1, nk2 >= 1`.
Its shape is `(nk1, nk2, n_occ)` in radians, with plaquette orientation
start → +dir_1 → +dir_1+dir_2 → +dir_2 → start. All generated grids reject
overflowing allocation sizes and propagate individual loop errors.

## 6. Supercells, cuts, and surfaces

### Supercells and finite structures

```rust
let transform = arr2(&[[2.0, 0.0], [0.0, 3.0]]);
let supercell = model.make_supercell(&transform)?;

// Twenty layers along lattice direction 1.
let ribbon = model.cut_piece(20, 1)?;

// Hexagonal finite region; supported shape codes are 3, 4, 6, and 8.
let dot = model.cut_dot(10, 6, None)?;
```

For a 3D `cut_dot`, pass the two in-plane directions through
`Some(vec![dir_1, dir_2])`.

### Surface Green function

```rust
// A 2D bulk model has a one-dimensional boundary.
let surface = SurfGreen::from_model(
    &model,
    0,       // open lattice direction
    1e-3,    // positive imaginary broadening
    None,    // use the full hopping range for the principal layer
)?;
let k = array![0.25];
let (h0, h01) = surface.principal_layer(&k)?;
let point = surface.spectrum_at(&k, 0.0)?;
let energy = EnergyGrid::new(-2.0, 2.0, 401)?;
let curves = surface.spectrum_on(&k, &energy)?;
let path = surface.kpath(&array![[0.0], [0.5], [1.0]], 101)?;
let map = surface.spectrum(&path, &energy)?;
assert_eq!(curves.left.len(), 401);
assert_eq!(map.right.dim(), (101, 401));
```

Use `DIM - 1` fractional coordinates parallel to the surface. A cap `Some(np)`
smaller than the hopping range along the open direction is an approximation.
All three spectra return `SurfaceSpectrum<T>`: `.left`, `.right` and `.bulk`
are densities `-Im Tr(G)/π` per principal layer. Each field is a scalar for
`spectrum_at`, an energy vector for `spectrum_on`, or an `(nk, nenergy)`
array for `spectrum`. `spectrum_on` also accepts a nonempty finite `Array1`
of energies in any order; `spectrum` can take an already sampled `Array2` of
momenta. Decimation runs at most ten steps, with residual-coupling threshold
`1e-8` for one scalar energy and `1e-6` for the grid methods. A finite value
does not guarantee convergence, especially for small broadening.

```rust
let labels = ["Γ", "X", "Γ"];
surface.show_surf_state("surface", &path, &labels, &energy)?;

// A constant-energy arc requires a 2D surface of a 3D bulk model.
let surface_2d = SurfGreen::from_model(&model_3d, 2, 1e-3, None)?;
let mesh = KMesh::new([101, 101])?;
surface_2d.show_arc_state("arc", &mesh, 0.0)?;
```

Path plots require distinct energy endpoints and finite positive densities.
The plot and its data files use separate log scales from `-10` to `10` for
left, right and bulk (constant positive data maps to zero). Use `spectrum`
for unscaled densities. Arc data stores unscaled densities and Cartesian
reciprocal coordinates including `2π`; the image axes are fractional.
File and plotting failures propagate as errors.

## 7. Floquet driven systems

Use `Floquet::driven` (in the prelude) on an electronic model or a magnon.
`model.driven(&drive)` returns `Driven<'a, M>` borrowing both inputs. The
operations available depend on `M`. The following example uses a 2D electronic
model with `NoRMatrix`. The [collinear](#collinear-floquet-sweep) and
[magnon](#floquetsambe-driving-of-a-magnon-model) cases are described below.

`LightMode::a_complex` is the rescaled vector potential `eA/hbar`, in inverse
lattice-length units. The drive is `a(t) = Re sum_l a_l exp(-ilΩt)`, and
`H(t) = sum_l H^(l) exp(-ilΩt)`. The positive-time basis `exp(+inΩt)` gives
Sambe blocks `H^(m-n) + nW δ_nm`, where `W = omega0_ev = hbar*Ω`. The first
van Vleck correction is `sum_(n>0) [H^(-n), H^(n)]/(nW)` (negative harmonic first).

```rust
use Rustb::fold_quasienergy;

let drive = FloquetDrive::with_modes(
    0.8,
    vec![LightMode::new(
        1,
        arr1(&[
            Complex::new(0.12, 0.0),
            Complex::new(0.0, 0.12),
        ]),
    )],
);
let truncation = FloquetTruncation::new(1);
let k = arr1(&[0.2, 0.1]);

let driven = model.driven(&drive);
let sambe_model = driven.sambe(&truncation)?;
// sambe_model.ham and sambe_model.hamR are the real-space Hamiltonian.
let h_floquet = sambe_model.hamiltonian(at(&k), Gauge::Lattice)?;
let mut quasienergy = sambe_model.energies(at(&k))?.to_vec();
for e in &mut quasienergy {
    *e = fold_quasienergy(*e, drive.omega0_ev);
}
quasienergy.sort_by(f64::total_cmp);

let effective = driven.effective(None)?; // electronic defaults
let options = FloquetEffectiveOptions::new()
    .with_order(1)
    .with_harmonic_max(2);
let effective_incoherent = driven.mode_resolved(&options)?;

// Keep van Vleck terms through O(W^-3), without truncating in field amplitude.
let third_order_options = FloquetEffectiveOptions::new().with_order(3);
let effective_third_order = driven.effective(&third_order_options)?;

// Nonzero q requires NoRMatrix. Add the weak-field O(a^2 q/W) correction
// to the third-order uniform baseline for one common Cartesian wavevector.
let q_cartesian = arr1(&[2.0e-3, 0.0]);
let effective_linear_q = driven.effective_q(&third_order_options, &q_cartesian)?;
```

| Electronic method on `driven` | Basis size | Intended regime |
|---|---:|---|
| `sambe(&truncation)` | `nsta * (2*n_max + 1)` | Real-space Sambe model with a photon cutoff |
| `effective(&options)` | `nsta` | Coherent off-resonant, high-frequency expansion through the requested finite order |
| `sweep(&requests, visit)` | `nsta` | Compare finite van Vleck orders and input harmonic cutoffs for one coherent uniform drive |
| `mode_resolved(&options)` | `nsta` | Mode-diagonal mutually incoherent correction sum |
| `effective_q(&options, &q)` | `nsta` | One coherent common `q`, through `O(a² q/W)`; nonzero `q` requires `NoRMatrix` |

All these methods produce ordinary real-space `Model<SPIN, DIM, R>` values
with the input `R` type; the sweep lends each model to a callback instead of
returning it. An options argument accepts `&options`, `Some(&options)` or
`None`. Build the Sambe model once and reuse `hamiltonian`, `energies` or
`eigenpairs` across a k-path. `fold_quasienergy` maps unfolded energies to
`[-W/2, W/2)`; sort afterwards if ascending quasienergies are required.

For a spatially uniform field, the diagonal-position gauge gives the exact
time dependence within the model:

```text
H_ij(R,t) = exp(-i a(t)·d_ijR) [H_ij(R) + hbar da(t)/dt · (X - X_d)_ij(R)]
```

Here `d_ijR = (R + tau_j - tau_i) · lat`; `X_d` is diagonal in the localized
orbital basis, at the centres set by `orb` and the cell translations.
`HasRMatrix` supplies the full projected-position remainder `X - X_d`,
including its nonlocal blocks. For `NoRMatrix` the remainder is absent.
The same link-phase Fourier sampler uses generalized-Bessel coefficients
where resolvable and a self-sized per-link time-grid DFT otherwise. The
position term shifts the sampled phase harmonics by the Fourier labels of
`da/dt`. Neither uniform-drive path expands in field amplitude.

The returned `HasRMatrix` carries the bare projected position embedding,
remapped by lattice translation with new rows zero-filled. Sambe places a
copy on each photon diagonal: the basis order is `(photon, orbital)` for
spinless models and `(spin, photon, orbital)` for spinful models. The
embedding is not a micromotion-dressed observable; applying ordinary
response methods to the result does not establish physical Floquet transport.

`FloquetTruncation::new(N)` controls only the Sambe photon sectors
`-N..=N`; inspect them with `truncation.n_sector()?` and `truncation.sectors()?`.
Their differences require Hamiltonian harmonics through `±2N`; converge `N`
for the quasienergies of interest. Sambe construction checks allocation
arithmetic and rejects a link when the bounded time-grid fallback cannot
resolve its harmonics without aliasing. For electronic effective
models, `FloquetEffectiveOptions` defaults to `order = 1`, `harmonic_max = 2`.
Order 0 keeps the driven time average. Order `n` adds all terms through
`W^-n` in the zero-average van Vleck expansion. `h = harmonic_max` cuts off
the **input**: `H_m` is kept for `|m| <= h` and zero otherwise. Generated
harmonics needed by the expansion are not clipped back to `±h`. Increase
`h` to check the input truncation; it does not change the formal time average.
Results at fixed `h` change with respect to releases whose `harmonic_max` also
widened the input reads, so re-converge `h` instead of rescaling it.

To test convergence for one coherent uniform drive, pass explicit `(order, h)`
pairs to `sweep`, where `h` is `harmonic_max`. The request type is
`(usize, isize)`:

```rust
let mut bands_by_request = Vec::new();
model.driven(&drive).sweep(
    &[(1, 4), (2, 2), (2, 4), (3, 4)],
    |(order, h), eff| {
        bands_by_request.push(((order, h), eff.energies(at(&k))?));
        Ok(())
    },
)?;
```

The callback receives a borrowed full `Model` for every pair in input order,
even if pairs are unsorted or repeated. An empty list is a no-op; a callback
error is returned and no later callbacks run. For a time-dependent drive,
the sweep normally prepares the input harmonics once through the largest
required cutoff (`±4` here; order zero needs only the mean). Put positive orders
at the same `h` next to each other to share one recurrence up to their maximum
order, including skipped, descending or repeated orders. Each prefix has its
own output support. Distinct cutoffs change the input Hamiltonian: the same
input preparation and compatible forward FFTs can serve both, but the
recurrence coefficients cannot. Sharing is subject to numerical and memory
guards; if a link needs a time-grid fallback, each window keeps its own sampling.

No user k-mesh or target hopping range is needed. For `h > 0` the spatial
FFT resolves degree `order + 1` without aliasing: e.g. at second order an
output translation can be a sum of three input translations.

With OpenBLAS or MKL, Rayon workers normally take disjoint ranges of k slices.
On a thin grid they can instead solve consecutive k-point ranges within one
transformed slice, with a budgeted recursion table per range. The two levels
are not nested; in-slice FFTs stay serial. The inverse FFT along the last
physical axis can run in parallel across independent columns. Pin BLAS to
one thread (`OPENBLAS_NUM_THREADS=1` or `MKL_NUM_THREADS=1`) to avoid
oversubscription. Netlib evaluates one slice at a time for serial matrix
products; the final inverse still permits column parallelism.

`driven.effective` treats all modes as one coherent drive; amplitudes at the
same harmonic interfere. For mutually incoherent modes, `driven.mode_resolved`
computes `H0 + sum_alpha (H_eff[a_alpha] - H0)`. It evaluates each nonzero mode
on its own and unions the hopping supports. There are no extra weights: each
`LightMode` amplitude fixes its intensity. This agrees with random-phase averaging
at `O(a²)`; it is not an exact all-orders phase average because higher-order
cross-intensity terms are omitted. Changing the mode order can change
floating-point rounding.

For either `R` type, `driven.effective_q` with `q = 0` is identical to
`driven.effective`. Nonzero `q` is an error for `HasRMatrix`. For
`NoRMatrix`, the linear-`q` correction uses ordinary Cartesian momentum
derivatives, not numerical differences: for a bond
`d = (R + tau_j - tau_i) * lat`, `∂_a H_0` is represented by `i*d_a*t(R)`.
It builds `G_n = a_n·∂ H_0`, forms `{G_n, G_n†}` by zero-aliasing FFT convolution,
and adds `+sum_(n>0) (q·∂){G_n, G_n†}/(8nW)` by multiplying the output
blocks by `i*q·d_out`. Same-harmonic amplitudes are summed coherently. Both
`|a_n·d| << 1` and `|q·d| << 1` are required; distinct coherent wavevectors
need a graded or commensurate-supercell treatment. `order = 0` adds no
linear-`q` term; higher orders include the same `O(a² q/W)` correction.
For this nonzero-`q` correction, the sum runs through `harmonic_max` and
active nonpositive harmonics are rejected.

For three-dimensional illumination, `IncidentBasis::from_direction` constructs
two transverse polarization vectors from a propagation direction.

### Higher orders and numerical limits

Use `effective` for orders above three as well. Coherent models, each
mode-resolved contribution, uniform baselines for finite `q` and sweep requests
all use the Bernoulli recurrence for nontrivial corrections.

```rust
let options = FloquetEffectiveOptions::new().with_order(5).with_harmonic_max(3);
let fifth_order = model.driven(&drive).effective(&options)?;
let fifth_order_bands = fifth_order.energies(at(&k))?;
```

The kernel checks that `H/W` is finite. At each k point it can rescale all
harmonics by one power of two `g`, chosen from `W` and the largest component
of `H/W`. The order-`n` correction has degree `n + 1`, so multiplying its mean
by `W/g^(n+1)` restores energy units. This is not per-component scaling.
Bernoulli coefficients are generated as needed. Temporal harmonic convolutions
are direct, distinct from both the link Bessel/DFT sampler and the spatial FFT. Cost grows
with order and harmonic support. Increasing the order does not guarantee
convergence. A 64 GiB working-set budget includes retained input caches, FFT buffers,
recursion tables/scratch and output; it is not a process-memory cap and excludes
some coefficient-generation temporaries and caller allocations. Shape/index,
frequency, finite `H/W` normalization, Bernoulli-coefficient range and final
finite-correction checks remain. Ordinary recurrence arithmetic permits subnormal
values and underflow, without guaranteeing detection of intermediate
underflow/overflow loss or cancellation. A finite result is not an accuracy
certificate: rescale extreme inputs and check cutoff/order convergence
independently. Metadata, independent state centres and the full bare position
embedding are retained, with new position rows zero-filled,
not micromotion dressed. If `H_m` itself depends on `W` (as with full position
coupling), formal inverse-frequency order is not automatically a literal
asymptotic error estimate at fixed drive.

### Collinear Floquet sweep

`CollinearModel::driven` is inherent. Its `effective` and `sweep` methods
apply the same uniform drive separately to each channel, preserving basis
metadata and position-matrix type. `pair.driven(&drive).effective(&options)?`
returns a validated pair; pass `None` for electronic defaults.
As on `Model`, the requested finite order applies to the uniform expansion
and `harmonic_max` cuts off input harmonics only.
`sweep` lends an effective `CollinearModel` to the callback
for each `(order, harmonic_max)` in input order, including duplicates. An empty
list is a no-op. It processes consecutive batches of up to two requests,
retaining the up-channel outputs while solving down. Invalid request parameters
and oversized harmonic-cache layouts fail before callbacks; batch preparation
can also fail before any callback for that batch. If up completes a prefix
before a later solver error, that prefix is still paired with down and visited
before the saved up error is returned. A down-channel or callback error while
pairing the prefix takes precedence and stops further callbacks. Harmonic
preparation and FFT reuse are channel-local; the FFT working-set budget is per
channel, not a combined limit on retained models or callback work. The caller
supplies any k-points to diagonalize.

```rust
// Given `pair: CollinearModel<2>` and a 2D `drive: FloquetDrive`.
let k_chunk = arr2(&[[0.0, 0.0], [0.25, 0.0]]); // caller-owned fractional k-points
pair.driven(&drive).sweep(&[(1, 4), (2, 4)], |(order, h), eff| {
    let Channels { up, down } = eff.energies(on(&k_chunk).parallel())?;
    println!("order={order}, h={h}: up={up:?}, down={down:?}");
    Ok(())
})?;
```

## 8. Fermi-surface output

`show_fermi_surface` uses a `KMesh<DIM>` for a 2D or 3D model. For a slice
of a 3D model specify its origin and spans in fractional reciprocal coordinates:

```rust
let ef = 0.0;
let mesh = KMesh::new([101, 101])?;
model.show_fermi_surface(&mesh, ef, "fermi_surface")?;

let plane = KPlane::<3>::new(
    [0.0, 0.0, 0.25], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [101, 121],
)?;
model_3d.show_fermi_surface_plane(&plane, ef, "fermi_slice")?;
```

For large 3D meshes prefer XCrySDen or FermiSurfer data over rendering a
3D plot (a static projection of independent triangles). The writers take **mesh counts** (`&[usize; 3]`) and a filename
prefix. Given a validated `CollinearModel<3>` named `pair`:

```rust
use Rustb::write_spin_frmsf;

let counts = [50, 50, 50];
model_3d.write_bxsf(&counts, 0.0, "fermi_surface")?;
write_spin_frmsf(pair.up(), pair.down(), &counts, 0.0, "spin_split")?;
```

The reciprocal vectors are rows; the last mesh index varies fastest. BXSF
stores raw band energies with `E_F` in the header. FRMSF stores `E - E_F`,
all up bands before down bands, so use one energy reference for both channels.

## 9. Magnetic fields and unfolding

### Uniform magnetic field

```rust
// For a 2D model, mag_dir must be 2 (out of plane).
let magnetic = model.add_magnetic_field(
    2,
    [10, 10],
    1, // total integer flux quanta through the magnetic supercell
)?;
```

For a 3D model, `mag_dir` selects the lattice direction parallel to the field.
An `[m, n]` expansion and `N` total flux quanta give `N/(mn)` quanta per
primitive plaquette. The single-electron flux quantum here is `h/e`, not the
superconducting `Rustb::phy_const::phy_0 = h/(2e)` in webers.

### Band unfolding

```rust
let transform = arr2(&[[2.0, 0.0], [0.0, 2.0]]);
let supercell = model.make_supercell(&transform)?;
let nodes = arr2(&[[0.0, 0.0], [0.5, 0.0], [0.0, 0.0]]);
let path = model.kpath(&nodes, 401)?; // primitive model
let energy = EnergyGrid::new(-3.0, 3.0, 601)?;
let spectral_weight = supercell.unfold(&transform, &path, &energy, 1e-2, 1e-5)?;
assert_eq!(spectral_weight.dim(), (601, 401)); // (energy, point)
```

Use primitive-cell fractional reciprocal coordinates and supply the supercell
matrix `U` (integer entries and determinant greater than one), broadening
`eta` and determinant tolerance `precision`. `unfold` resamples the
nodes with the path's point count in the **primitive** metric from
`U⁻¹ · supercell.lat`, then maps each sample by `k · Uᵀ`. Building `path` on
the primitive model gives the matching `path.distance` for plotting. As in
`kpath`, `nk` must be at least the number of nodes.

## 10. Magnon models and exchange I/O

A `Magnon<DIM>` stores TB2J-style real-space exchange tensors: `ham` has shape
`(nR, 3n, 3n)`, the Cartesian components of magnetic site `i` occupy
`3i .. 3i + 3`, and row 0 of `hamR` is `R = 0` (single-ion anisotropy lives in
its diagonal `3x3` blocks). `J` is TB2J's unit-vector coefficient (`|S| = 1`,
ordered-pair double counting, eV); `spin` holds the spin quantum numbers
`S_i = |m_i| / 2` in units of `hbar`, and `axis` the reference moment
directions.

```rust
let lat = array![[3.0]];
let orb = array![[0.0]];
let spin = array![1.5];
let axis = array![[0.0, 0.0, 1.0]];

// Empty exchange model plus incremental bond and single-ion edits.
let mut magnon = Magnon::<1>::empty(lat, orb, spin, axis)?;
magnon.add_iso_exchange(0.02, 0, 0, &array![1])?;
magnon.add_onsite_diag(0, [0.0, 0.0, 0.001])?;
magnon.validate()?;
assert_eq!((magnon.nspin(), magnon.nsta(), magnon.nR()), (1, 3, 3));

// hr round trip: <prefix>_magnon_hr.dat + <prefix>_magnon_meta.toml
magnon.output_hr("magnon_out", "chain")?;
let restored = Magnon::<1>::read("magnon_out", "chain")?;
assert_eq!(restored.ham, magnon.ham);
```

Incremental bond/anisotropy editors automatically maintain `hamR` and the
reciprocal transpose invariant `J_ji(-R) = J_ij(R)^T`:
`set_exchange`, `add_exchange`, `set_iso_exchange`, `add_iso_exchange`,
`add_dmi`, `set_onsite`, `add_onsite`, `add_onsite_diag`, and `del_exchange`.
`Magnon::new(lat, orb, spin, axis, ham, hamR)` remains available for assembling
from pre-built arrays.

The `_hr` file is a `nsta nR` header followed by `Rx Ry Rz a b J` lines
(1-based indices, real `J`, eV, every entry exactly once). The metadata sidecar
stores the lattice, site positions, spins, reference axes, optional single-Q
spiral `(q, rotation_axis)`, and the `eV` / `hbar` / `unit-vector` conventions.
Format version 2 additionally stores the optional atom table and the
site-to-atom mapping; version 1 files still read with no atom metadata.

A magnon model can keep the crystal it belongs to, build supercells, cut
slabs/dots, and plot bands just like `Model`:

```rust
let with_crystal = magnon
    .clone()
    .with_atoms(vec![Atom::new(array![0.0], AtomType::Fe)], vec![0])?;
assert_eq!(with_crystal.natom(), 1);
assert!(with_crystal.has_atoms());

let sc = with_crystal.make_supercell(&array![[3.0]])?;
let slab = with_crystal.cut_piece(5, 0)?;
with_crystal.output_poscar("magnon_out")?;
let path = with_crystal.kpath(&array![[0.0], [0.5], [0.0]], 101)?;
let bands = with_crystal.energies(on(&path).parallel())?;
let labels = ["Γ", "X", "Γ"];
plot::bands(&path, &bands, &labels, "magnon_band")?;
```

`Magnon::from_model(&source, &params)` extraction and the TB2J reader fill
`atoms` and `atom_of_site` automatically from their atom tables, so
symmetry, supercells, `output_poscar`, and atom-resolved analysis can relate a
magnetic site back to its crystal site. A TB2J label that is not a known element
keeps the exchange model readable but leaves the atom metadata empty.
`with_atoms` validates that the mapping is injective, in range, and that every
site centre equals its atom position modulo a lattice vector.

`Magnon::from_hr(dir, prefix, lat, orb, spin, axis)` reads the matrix alone when
the geometry is already known. For an incommensurate (or primitive-cell)
single-Q spiral order, chain `.with_spiral(&q, rotation_axis)?` (`SpiralOrder`).
A zero propagation vector clears the spiral, as does `.without_spiral()`.
`spiral = None` means that all order is within the cell, not necessarily that
all axes are collinear. Commensurate `make_supercell` rotates each copy's
moment axis and simplifies `spiral` to `None` once `U * q` is integer.

`validate()` enforces the invariants the solver and writer rely on: shapes,
finite data, positive spins, unit reference axes, unique translations with
`R = 0` first, the presence of every `-R`, and
`J_ij^ab(R) = J_ji^ba(-R)`. Direct field edits require re-validating.

Spin-wave frequencies follow TB2J: the stored landscape `J` is converted to the
operator exchange `J / (S_i S_j)` before linear spin-wave theory, so a
ferromagnetic chain disperses as `omega(q) = (2 / S) [J(0) - J(q)]`.
`Magnon<DIM>` implements `Solve<Q>` with the same queries as `Model`:

```rust
let q = array![0.25];
let mesh = KMesh::new([16])?;
let omega = magnon.energies(at(&q))?;          // (nspin,), ascending, eV
let bands = magnon.energies(on(&mesh).parallel())?;
let modes = magnon.eigenpairs(at(&q))?;
let all = magnon.eigenpairs(on(&mesh).parallel())?;
assert_eq!(modes.vectors.dim(), (magnon.nband(), magnon.basis_dim()));
assert_eq!(all.energies.dim(), (16, magnon.nspin()));
assert_eq!(all.vectors.dim(), (16, magnon.nspin(), 2 * magnon.nspin()));
let low = magnon.eigenpairs(at(&q).window(0.0, 0.05, 0.0))?;
let h = magnon.gen_bdg(&q)?;                  // 2n × 2n Hermitian BdG matrix
let jq = magnon.gen_jq(&q)?;                  // 3n × 3n J(q), eV
let energy = EnergyGrid::new(0.0, 0.2, 401)?;
let (omega_grid, dos) = magnon.dos(&mesh, &energy, 0.002)?;
```

For `n = nspin()`, `nband() = n`, `basis_dim() = 2n` and `nsta() = 3n`.
`gen_bdg` assembles H; it does not diagonalize it. `eigenpairs` returns
`Eigenpairs<_, _, true>` with ascending nonnegative frequencies and row kets
of shape `(n, 2n)` at one point. Row `m` is `phi_m = (u_m, v_m)` in Nambu
order `(a_0..a_{n-1}, a_0^dagger..a_{n-1}^dagger)`. It obeys
`gH phi_m = omega_m phi_m` with `g = diag(I_n, -I_n)`. Positive modes satisfy
`phi_m^dagger g phi_m = 1`, and `b_m = phi_m^dagger g psi` is the mode
operator. Zero-frequency Goldstone modes are returned as unit-Euclidean null
vectors of H. Do not apply the electronic inner product to these Nambu kets.

A batch prepends the point count, even for an empty batch. A point window
filters the complete branch to `(low, high]` and keeps the same rows in both
arrays (zero hits give `(0, 2n)` kets). The tolerance must be finite but does
not change this filtering. `Kpath` preserves the same nodes as for electrons.

The solver uses Colpa's method through a Hermitian eigenfactorization (not a
Cholesky factor), so positive-semidefinite
Goldstone references do not require a positive-definite matrix. Directions of
the BdG spectrum below the relative roundoff floor `8·2n·EPSILON·max|lambda|`
are treated as numerically null before the Colpa factorization, and mode
frequencies at that floor are reported as exact zero. A roundoff-level `H`
eigenvalue therefore cannot split a Goldstone pair into `±sqrt(eps * gap)`
noise. A physical gap is lost only when its underlying `H` eigenvalue is at the
floor; the bound on the affected frequency is `sqrt(8·2n·EPSILON)` times the
largest BdG eigenvalue (about `1e-7` for a small matrix, growing as `sqrt(2n)`).
That is the double-precision limit of this factorization, not a physical
statement. A reference whose BdG matrix is indefinite beyond
tolerance returns
`InvalidMagnonInvariant { invariant: "positive_semidefinite_bdg", .. }` instead
of a complex frequency.

### TB2J-style exchange extraction from electronic models

`Magnon::from_model(&source, &params)` is the unified shared-reference
constructor for electronic exchange extraction. It accepts a
`Model<true, DIM, R>` (splitting its collinear spin-major blocks) or a
`CollinearModel<DIM, R>` (using the pair's two spinless channels). It borrows
the source unchanged and returns `Result<Magnon<DIM>>` in the same conventions
as the hr files. No trait import is required for this constructor.

For method syntax (`model.to_magnon(&params)?` or `pair.to_magnon(&params)?`)
import **`Rustb::ToMagnon`** or the prelude. `ToMagnon<DIM>` also serves as a
generic bound. The constructor delegates to the same trait implementation of
the LKAG / TB2J algorithm (magnetic force theorem, local rigid spin rotation,
complex-energy Green's functions).

Shift the input model to `E_F = 0` before extraction. For unshifted Wannier90
files, pass the original Fermi energy as `Model::from_hr`'s third argument
(`zero_energy`, the energy subtracted on import). Use the same shift for both
spin channels, or `0.0` for files already shifted to `E_F = 0`.

These schematic calls assume prepared 2D sources: `model_spinful` is a
collinear `Model<true, 2, R>`, and `model_up` / `model_dn` are compatible
`Model<false, 2, R>` channels.

```rust
// 5x5 k-mesh (forced odd), 65 nodes with the default CFR contour.
let kmesh = array![5usize, 5];
let params = ExchangeParams::new(&kmesh).with_nz(65);

// One spinful model: [all up orbitals, all down orbitals].
let magnon = Magnon::from_model(&model_spinful, &params)?;

// Or own two spinless models in a validated pair.
let pair = CollinearModel::new(model_up, model_dn)?;
let magnon = Magnon::from_model(&pair, &params)?;
// Equivalently, with ToMagnon in scope: pair.to_magnon(&params)?
```

The pair constructor requires exactly equal lattices, ordered `Atom` metadata
(including orbital IDs and optional moments), orbital counts and ordered
`orb_projection`. Although a pair allows independent translation supports,
exchange extraction through either entry style additionally requires identical
ordered `hamR`; it neither aligns nor zero-fills differing supports. Independent
Wannier centres are accepted; the existing mismatch warning is retained and the
up channel supplies the geometry. Corresponding Wannier gauges remain the
caller's responsibility. The result preserves the common atoms and the
`atom_of_site` mapping.

Magnetic sites come from the `Atom` metadata: an atom is magnetic when it
carries a magnetic moment, and its orbitals are the ones it owns
(`Atom::with_orbitals`); `with_magnetic_atoms` selects them explicitly and a
model without atoms falls back to one site per orbital.

Moments do not have to be supplied: Wannier90 files store none, so when neither
`with_spin`/`with_axis` nor the atoms provide them, the extraction derives the
site magnetization `m_i = Tr(rho_up - rho_dn)` from the two channels (TB2J's
`spinat`), with `S_i = |m_i| / 2` in units of `hbar` and the axis along `+z` or
`-z`. A direction supplied by the caller is cross-checked against that
magnetization: a global spin flip is a symmetry and passes, a per-site
contradiction raises `moment_direction_consistent` because it would silently
flip the sign of `J`.

The energy integral uses TB2J's **continued-fraction representation** by
default (`MagnonContour::Cfr { temperature_kelvin: 600.0 }`). CFR uses nodes
on the imaginary axis and does not use the energy window. To use a window set
by `with_energy_window`, select the upper-half-plane semicircle with
`ExchangeParams::with_semicircle_contour()`. Choose a window that covers the
occupied spectrum and avoids band energies at both endpoints. The Simpson
quadrature can converge slowly in metals when the arc ends at `E_F = 0`.

The extraction returns only isotropic exchange: `J_ij(R)` multiplies the
`3 × 3` identity. The sign is normalized by `sign(axis_i · axis_j)` so that
`J > 0` is ferromagnetic. Anisotropic exchange and Dzyaloshinskii–Moriya terms
would require spinor extraction; spin-off-diagonal blocks in a spinful input
model are rejected.

### Nonequilibrium Keldysh–LKAG exchange

Use this path for the response of **frozen** local fields, not to solve a
self-consistent magnetic or electronic transient. The steady solver inverts
`Gᴿ = [(E + iΓ/2) I − H]⁻¹`, `Gᴬ = Gᴿ†` and uses the lesser Green function
`G^< = iΓ Gᴿ F Gᴬ`. Energies are in eV, ℏ = 1.
The positive **full** linewidth `Γ` specifies a spatially uniform wide-band
coupling. It affects the state. No implicit shift of the chemical potential,
vertex corrections or fixed-density adjustment is made.

```rust
use Rustb::prelude::*;
use ndarray::array;
use num_complex::Complex64 as C;

let mut model = Model::<true, 1>::new(array![[2.]], array![[0.], [0.5]], None)?;
model.set_onsite(&array![0.8, 0.8], SpinDirection::Z)?;
model.set_hop(-0.2, 0, 1, &array![0], None)?;
let mesh = KMesh::new([1])?; // isolated dimer
let bonds = [ExchangeBond { i: 0, j: 1, r: [0] }];
let bath = KeldyshBath::Fermi {
    gamma_ev: 0.06, mu_ev: 0., occupation: Occupation::ZeroTemperature,
};
let solver = model.keldysh(&mesh)?;
let edges = EnergyGrid::new(-6., 6., 4801)?;
let j = solver.exchange(&bonds, &edges, &bath)?;
println!("Jxx in eV = {}", j[0].forward[[0,0]]);

let drive = FloquetDrive::with_modes(2.5, vec![LightMode::new(1, array![C::from(0.9)])]);
let driven = model.driven(&drive).keldysh(&mesh, &FloquetTruncation::new(4))?;
let zone = EnergyGrid::new(-1.25, 1.25, 1001)?;
let average = driven.exchange(&bonds, &zone, &bath)?;
let g = driven.green(0, 0.1, &bath)?; // mesh row, quasienergy, reservoir
```

- **Sites and bonds.** Use zero-based atom indices (in each atom's declared
  orbital order), or one site per orbital without atoms. A pair of collinear
  channels is combined with `to_spinful()`; use matching Wannier gauges and
  a common energy reference. `forward` receives at `(i,0)` from `(j,R)`;
  `reverse` receives at `(j,0)` from `(i,−R)`. A self-pair at `R=0` is excluded.
  Each propagator is transformed separately with `exp(−2πik·R)/Nk` in lattice
  gauge, **before** the bubble. Use `2|R_d| < N_d` and converge the k mesh:
  being inside that box does not exclude finite-mesh image contributions.
- **Reservoir.** `KeldyshBath::Nonthermal { gamma_ev, filling: &f }` takes a
  scalar `Fn(f64) -> f64` (for instance a two-step distribution). A common
  static scalar occupation still gives `G^< = f (Gᴬ − Gᴿ)` and the reciprocal
  retarded LKAG formula. For bias or coherences, `KeldyshBath::Matrix` takes
  `Fn(f64) -> Result<Array2<C>>` returning a Hermitian `0 ≤ F ≤ I` in the
  physical spin-major basis. This specifies injection, not the equal-time
  density matrix. The [working example](examples/keldysh.rs) uses different
  chemical potentials on two sites. Callbacks must be `Sync` and pure.
- **Floquet.** Use the driven constructor, **not** `effective` or a static
  solve of a Sambe model with a single Fermi function. Rustb orders indices
  as `(spin, n, orbital)`, `n = -N..N`; `H_F[n,m] = H^(m−n) + nW δ_nm`.
  A stationary reservoir is diagonal in the photon indices with `F(E−nW)`
  (the opposite index convention uses `F(E+mW)`). The full photon trace
  retains coherences, with no division by `2N+1`. At zero drive it tiles
  `[-(N+1/2)W, (N+1/2)W]`, not the entire real axis at finite `N`.
- **Integration.** Supply increasing `Array1<f64>` bin edges; the midpoint
  rule includes `dE/(2π)`. Resolve narrow resonances and distribution steps,
  enlarge the static window to include occupied tails and test the photon
  cutoff separately. Near resonance, a linewidth close to machine precision
  relative to the electronic energy scale can make the inverse inaccurate
  even if every result is finite. Cache cost is one dense Hamiltonian per k;
  the solver shares the inversion across bonds and parallelizes energy ranges
  except on reference Netlib. Use one BLAS thread per worker. Changing the
  worker count can affect the last digits of the quadrature sum.
- **Vertices and normalization.** For spin-conserving bare models the default
  is `V_i^a = σ_a ⊗ (H↑_ii − H↓_ii)/2` from `R=0`. In the driven problem each
  element is Peierls-dressed using its own two centres. The position coupling
  is held fixed. Use `solver.set_vertex(site, vertex)?` for spin mixing, or
  to exclude lattice-fixed contributions even when they conserve spin.
  `SpinVertex::rotations(&local)?` forms `i[local,σ_a]/2`; `splitting` takes
  an orbital splitting; `new` accepts all three Hermitian derivative matrices.
  Supply vertices in the working basis: for periodic problems use `sambe` on
  a bare vertex with local Cartesian centres, or give explicit photon blocks.
  For a collinear z reference use the transverse xx or yy response, not a
  trace over three axes. The signed splitting gives a rotation curvature;
  divide by `sign(axis_i · axis_j)` for the corresponding unit-vector `J`.
  With ordered pairs the torque coefficient is `2J`. A single reference does
  not determine a unique unrestricted spin Hamiltonian.
- **Directionality.** `reciprocal()` and `nonreciprocal()` compute half the
  sum and difference with `reverse.t()`. Spin-space antisymmetry (DMI) can
  be reciprocal. Do not send a nonreciprocal tensor to a Hermitian `Magnon`.
- **Other propagators.** `Rustb::keldysh::exchange_integrand` takes a possibly
  rectangular `KeldyshGreen` block for a custom stationary self-energy.
  `time_kernel(t-t_prime, &vi, &vj, &greater, &lesser)` takes both **forward**
  blocks at `(t,t′)`, with `G^> = −i⟨c c†⟩`, `G^< = i⟨c† c⟩`. It returns the
  causal kernel and connected symmetrized force noise, not a stochastic field
  normalized by moments. `exchange_moments(&delays, &samples)` integrates a
  finite delay window starting at zero. The slow expansion uses `M₀, −M₁,
  M₂/2`; raw moments are not Gilbert or inertia constants by themselves.

### Reading a TB2J `exchange.out` file

`Magnon::<3>::from_tb2j_exchange_out(path)` reads the text file written by
TB2J's `wann2J.py` and builds the same real-space exchange model as the in-crate
extraction, without re-running the Green's-function calculation:

```rust
let magnon = Magnon::<3>::from_tb2j_exchange_out("TB2J_results/exchange.out")?;
```

Only the **collinear** layout is accepted. Magnetic sites come from the optional
orbital-decomposition table, or otherwise from the `Exchange:` block. In both
cases their order follows the `Atoms:` table;
positions are converted from the file's Cartesian angstrom coordinates,
`spin[i] = |w_magmom| / 2`, the axes are `+z`/`-z` according to the sign of
`w_magmom`, and every `J_iso` (meV) becomes a diagonal `3 × 3` block in eV on
the unique integer `R` list with `R = 0` first. The reference structure is the
collinear one (`Q = 0`). Newer TB2J files also print a "Combined J tensor" per
pair; it is accepted only when it equals the diagonal `J_iso I` block.

Vector moments, any represented nonzero DMI or anisotropy, a single-ion
anisotropy table, or a missing reciprocal entry are rejected with a structured
error (`tb2j_noncollinear_unsupported`, `tb2j_single_ion_anisotropy_unsupported`,
or `tb2j_reciprocal_entry`) rather than silently dropping terms. Malformed or
nonfinite numbers, duplicate atom labels or summaries, and incomplete tensor
blocks are parse errors. Only redundant scalar/diagonal comparisons allow
printed rounding tolerance; every exchange entry must have its reverse. The
file's redundant pair vector and distance columns are checked against the cell
and atom positions, so a misparsed `R` or site order fails instead of
producing a shifted model.

### Floquet superexchange

Start with an undriven `Magnon<DIM>` (for example, one read from exchange files
or extracted with TB2J). `magnon.driven(&drive).superexchange(u_ev, harmonic_max)?`
returns a new `Magnon<DIM>` on the same lattice and exchange support, retaining
its spin lengths and reference directions. The `FloquetDrive` is spatially
uniform; its commensurate modes are summed coherently before the Peierls
exponential. `u_ev` is a single positive interaction energy in eV, not a
quantity inferred from the input exchange tensors.

Each non-onsite bond is dressed independently in parallel. For its Cartesian
bond vector `d = (R + tau_j - tau_i) · lat`, let `C_m(d)` be the `m`th Fourier
coefficient of `exp[-i a(t) · d]` and `W = drive.omega0_ev = hbar*Omega`. The
second-order Aharonov–Bohm exchange correction is

```text
J_iso   = trace(J) / 3
F_N     = 1 + sum_{m=1..N} (|C_m(d)|² + |C_-m(d)|²) (mW)² / (U² - (mW)²)
J_light = J + (F_N - 1) J_iso I
```

`N = harmonic_max` is a nonnegative `isize`. Only the correction is truncated:
Parseval's identity retains the static `1`. Pairing both signs of `m` gives
identical factors for forward and reverse bonds even when `|C_m| ≠ |C_-m|`.
The method leaves the Dzyaloshinskii–Moriya and traceless symmetric parts
unchanged, as well as the entire onsite block (`i = j`, `R = 0`). It cannot
produce helicity-odd chirality or higher-order multispin terms.

The caller must justify treating every isotropic exchange component being
dressed as half-filled, single-orbital superexchange in the off-resonant
strong-coupling regime. This is a dressing of supplied exchange, not a way to
extract hopping, infer `U`, or identify and dress just one channel of a mixed
exchange. Increase `harmonic_max` and compare the exchange tensors and the
observables of interest until they converge. Rejection near a retained pole
is a numerical guard, not a verification of the material's charge gap or
absence of resonances. The method does not compute a quantum state or
establish stability of the retained magnetic reference.

```rust
let dark = Magnon::<2>::read("exchange", "insulator")?;
let drive = FloquetDrive::with_modes(7.0, vec![
    LightMode::new(1, array![Complex::new(0.08, 0.0), Complex::new(0.0, 0.04)]),
]);
let driven = dark.driven(&drive);
let dressed = driven.superexchange(4.0, 8)?;
// Compare the tensors and bands at a larger harmonic cutoff.
let higher_cutoff = driven.superexchange(4.0, 12)?;
let q = array![0.25, 0.0];
let bands = dressed.energies(at(&q))?;
let bands_check = higher_cutoff.energies(at(&q))?;
```

See the [theory](<src/magnon/driven_theory.md>) for the bond factor and its scope.

### Driven exchange and odd-parity magnons

These are independent, lattice-specific tools, not wrappers around
`Driven::superexchange`. The honeycomb closed form is specific to
circularly driven monolayers. The AA-bilayer helper supplies static couplings
and analytic LSWT; it does not generate driven interlayer or ring couplings.

`magnon::floquet::DrivenExchange::honeycomb` implements the Aharonov--Bohm
mechanism of the paper *Odd-Parity Magnons*: a half-filled Hubbard model on the
honeycomb lattice under circularly polarized light is reduced to an effective
spin Hamiltonian `J1`, `J2`, `chi` by a Floquet--Sambe strong-coupling expansion.
The microscopic single-orbital half-filled model has `S = 1/2`. The `S = 1.5`
examples below are phenomenological uses of the resulting spin-polynomial
coefficients, not a microscopic derivation for larger moments. Their easy-axis
anisotropy is an external spin-model input, not generated by the SU(2)-invariant
Hubbard reduction (`(S_z)^2` is constant for spin half).

```rust
use Rustb::magnon::floquet::{DrivenExchange, DrivenHubbardParams};

let params = DrivenHubbardParams {
    hopping_ev: 0.1,
    interaction_ev: 1.0,
    photon_ev: 2.5,   // off-resonant: U, 2U and the photon ladder must not mix
    lambda: 0.4,      // e E a / (hbar Omega)
    helicity: 1.0,    // xi = +-1
    harmonic_max: 12, // Floquet cutoff
};
let exchange = DrivenExchange::honeycomb(&params)?;
let (omega_up, omega_down) = exchange.honeycomb_dispersion(1.5, -0.01, &[1.0 / 3.0, 2.0 / 3.0])?;
```

`J1` and `J2` are even in the helicity while `chi` is odd, so reversing the
light handedness reverses the splitting. The dispersion is the paper's
`sqrt((A_k +- D_k)^2 - |B_k|^2)` with `D_k = 2 chi S^2 sum_nu sin(k.b_nu)`; the
two branches are degenerate without the drive, split with opposite signs at
`K = (1/3, 2/3)` and `K' = (2/3, 1/3)`, and satisfy `omega_up(k) =
omega_down(-k)` (odd parity, `f`-wave near Gamma).

`honeycomb_functions` and `honeycomb_dispersion` return `Result`; propagate
with `?`. They reject non-positive/non-finite spin and non-finite physical
inputs. A genuinely unstable branch returns a structured error rather than
`NaN`; only roundoff at a zero mode is tolerated. `DrivenHubbardParams::lambda`
is a non-negative amplitude (use `helicity` for handedness); a negative value
or non-finite helicity is rejected before Bessel evaluation.

### Worked example: the odd-parity dispersion

`examples/magnon_odd_parity` prints the Gamma-K-M-Gamma dispersion of Eq. (6)
beside the real-space solver, the valley splitting at `K`/`K'`, and the f-wave
pattern on a fixed Cartesian `|k|` circle. Circle points use `k_frac = k_cart B^-1`
with the model's own reciprocal lattice; path distances use the shared `Kpath`
metric (without `2*pi`). Sign counting skips zero samples using a relative
threshold and a floating-point subtraction-noise floor. Nonzero chirality must
produce a peak well above that floor before the six-sign-change assertion;
this guard is not an arbitrary-precision error certificate. Zero chirality
requires zero splitting, not six sign changes. Example unit tests check the
Cartesian roundtrip, sample count and cyclic zero handling.

Its final high-frequency propagator check is a separate phenomenological
exchange-bond drive test, not an additional AB correction or a second material
illumination step. It asserts that test's numerical residual:

```text
cargo run --release --features openblas-system --example magnon_odd_parity -- [lambda] [spin] [K_ev] [helicity]
```

Expected output with the defaults: solver-vs-analytic residual `1e-16`,
`Delta(K) = +3.6e-5`, `Delta(K') = -3.6e-5`, six f-wave sign changes, and
`2e-11` for the Sambe-to-effective residual.

### From the driven-exchange coefficients to a `Magnon`

`DrivenExchange::honeycomb_magnon(spin, anisotropy_ev)` builds a `Magnon` whose
spin-wave solver reproduces `DrivenExchange::honeycomb_dispersion` (the paper's
Eq. 6), which is the consistency check between the analytic coefficients and the
generic real-space tensor solver. The landscape mapping is

```text
J_land   = -(S^2 / 2) J_paper      (J1 and J2)
SIA_zz   = -K S^2                  (R = 0, i = i block)
dmi_land = chi S^3 / 2             (next-nearest-neighbour DMI)
```

The `S^2/2` carries both the spin-operator normalisation and the factor `2` of
TB2J's `C` term; using `J_land = -S^2 J_paper` doubles every frequency. The
anisotropy enters only through the longitudinal `C` term, so it keeps a single
`S^2`. The chirality needs `S^3/2` because the solver's `A1[0,0] - A1[1,1]` is
`(8/S) sum d sin(k.b)`, and our next-nearest list is `{b1, -b2, b3}`, so the
paper's `sum_nu sin(k.b_nu)` needs alternating signs `(+1, -1, +1)`. With this
mapping the solver reproduces Eq. (6) to `1e-9` eV. The reference is the Neel
state, so `K` must be non-positive and `j1 > 0` (antiferromagnetic).

```rust
// Use the DrivenExchange computed above.
let magnon = exchange.honeycomb_magnon(1.5, -0.01)?;
let bands = magnon.energies(at(&array![1.0 / 3.0, 2.0 / 3.0]))?;
```

### AA-stacked bilayer

`magnon::floquet::BilayerExchange::static_limit` gives the bilayer couplings of
the paper's Supplemental Material: the intralayer `j1`, `j2` and `chirality`
plus the vertical pair exchange `jperp`, the cross-layer `jcross` and the three
four-spin coefficients `k1`, `k2`, `k3` on a vertical rectangle.

```rust
use Rustb::magnon::floquet::{BilayerExchange, BilayerParams};

let bilayer = BilayerExchange::static_limit(&BilayerParams {
    hopping_ev: 0.1,
    interlayer_hopping_ev: 0.05,
    interaction_ev: 1.0,
})?;
// t_perp -> 0 reduces to the monolayer: J1 = 4t^2/U - 16t^4/U^3, k1 = k2 = k3 = 0.
```

`BilayerSpinWave::dispersion(q)` diagonalizes the paper's four-band A-type
antiferromagnet: two spin sectors, each a `4 x 4` Bogoliubov–de Gennes problem
transcribed from the Supplemental Material's explicit blocks (`epsilon_A`,
`epsilon_B`, the nearest-neighbour hopping, the interlayer pairing `C(k)` and
the chirality `+-2 chi S1 S2 s_k`). `sector_bands(q)` keeps the spin labels
apart; the sectors are exactly degenerate for equal moments, and a nonzero
`chi` splits them at each valley while swapping them between `K` and `K'`, so
`omega_up(K) = omega_down(K')` (odd parity). This analytic model requires the
exact crossed assignment `spins = [S1, S2, S2, S1]`; four independently chosen
moments are rejected, but either ordering of `S1` and `S2` is allowed. Exchange
coefficients and requested momenta must be finite.

The requested quadratic block must be positive semidefinite within the stated
numerical tolerance. The solver validates Hermiticity and normalizes by the
actual energy scale before reusing the Colpa frequency path. A bilayer-only
preflight rejects negative directions beyond `8*d*EPSILON*max(|lambda(H)|)`
(`d=4` per sector), rather than inheriting a loose absolute energy floor. It
does not accept negative-energy modes merely because their metric norm is
positive. PSD zero
modes are supported, without claiming normalizable Jordan-zero-mode vectors.
Checking one momentum does not certify stability over the entire Brillouin zone.
Net ferromagnetic intralayer coupling is the usual A-type condition; the bare
`J1 - J_D` alone does not include the ring/cross-coupling corrections.

### Floquet–Sambe driving of a magnon model

On `magnon.driven(&drive)`, `sambe` and `effective` apply a
**phenomenological exchange-bond drive** `exp[-i a(t) · d]`. This is an
alternative to the Aharonov–Bohm `superexchange` operation above, not a
required second step. Do not use both to model the same optical process.
`sambe` returns the propagator-based `MagnonSambe` solver, not an electronic
Hamiltonian. Its quasienergies are already folded into `[-W/2, W/2)`, with
`W = drive.omega0_ev`. `effective` returns an ordinary time-averaged `Magnon`.

```rust
// Given a 2D magnon with cell-periodic order.
let drive = FloquetDrive::with_modes(0.05, vec![
    LightMode::new(1, array![Complex::new(0.0, 0.02), Complex::new(0.02, 0.0)]),
]);
let driven = magnon.driven(&drive);
let sambe = driven.sambe(&FloquetTruncation::new(2))?;
let quasi = sambe.quasienergies_at(&array![0.25, 0.0])?; // nspin values
let mesh = KMesh::new([11, 11])?;
let bands = sambe.quasienergy_bands_parallel(mesh.points())?;
let averaged = driven.effective(None)?; // magnon default: order 0
```

The quasienergies come from the **one-period propagator** of the bosonic
Bogoliubov–de Gennes dynamics `i dPsi/dt = g H(t) Psi`, keeping only
eigenvectors with positive metric norm. That avoids two traps: an ordinary
Hermitian diagonalization returns particle *and* hole continua, and at a
degenerate Goldstone mode the metric-weighted matrix `g H` is defective, so
decomposing `g S` splits the photon replicas of a zero mode spuriously. The
time dependence is applied to the *real-space* exchange tensors, where
`J_ji(-R, t) = conj(J_ij(R, t))` holds by construction, and the BdG matrix is
built once per time step; building a single Fourier harmonic would not be
Hermitian.

For stable modes with distinguishable positive norm, the undriven result
agrees numerically with the static bands after folding and re-sorting.
A degenerate quasienergy can make the norm selection ambiguous, in which
case the solver may return an error. The leading high-frequency model is
the period average; it requires a real-representable exchange tensor.
Higher van Vleck orders mix particle and hole components, so
`driven.effective` rejects them with `magnon_effective_order`. Use `None` or
explicit `FloquetEffectiveOptions::new().with_order(0)`. The drive
must satisfy the same amplitude/length checks as the electronic path, and the
current implementation requires `spiral = None` (or `q = 0`)
because the harmonics do not carry the single-Q rotation.

### Aharonov–Casher drive for collinear magnets

`MagnonSambe::new_aharonov_casher(&magnon, &electric, spin_axis, &truncation)`
adds a different drive: the directed transverse `S_i^- S_j^+` term acquires
`exp[-i (electric(t) × spin_axis) · d_ij]`. Longitudinal and onsite terms are
not driven. The input must conserve spin around a common unit `spin_axis`,
with the cell-periodic reference moments parallel or antiparallel to that axis.
The three components of each `electric` mode are Cartesian and multiplied by
`g μ_B/(ℏ c²)` already, in inverse ångström, even for lower-dimensional models.
This is neither an electron vector potential nor a second dressing of AB exchange.

Use `.with_time_steps(steps)?` to converge the midpoint integration separately
from the harmonic cutoff. `ac_spin_quasienergies_at(&q)` returns the folded
energies in the `(-1, +1)` spin sectors; sorting within a sector does not track
bands or unwrap the Floquet zone. Check the undriven reference for stability
before interpreting driven dispersions. Unstable and unresolved propagator
modes are reported as errors rather than treated as real bands.

## 11. Conventions and build notes

- k-points are fractional reciprocal coordinates.
- The cell-translation phase is `exp(2*pi*i*k·R)`.
- Orbital positions are fractional coordinates stored by rows.
- Real-space lattice vectors are rows of `Model::lat`; fractional row
  coordinates convert as `fractional.dot(lat)`.
- `Gauge::Lattice` uses only `R` in the Fourier phase.
- `Gauge::Atom` includes orbital-position phases.
- A spinful basis is ordered as spin-up orbitals followed by spin-down orbitals.
- Use `None` for a spin-independent hopping or a charge-current response.
  The `spin` operator itself is available only on `Model<true, DIM, R>` and
  requires `SpinDirection::X`, `Y` or `Z`.

### Optional cryspglib symmetry

Enable `cryspglib` together with exactly one BLAS backend. Symmetry analysis is
defined only for 3D models with explicit atoms. Orbital-only models created by
`Model::new(lat, orb, None)` are valid TB models but deliberately return
`MissingAtomicStructure` here. The crystal queries are inherent methods;
`BasisSymmetryRepresentation` is for custom localized basis actions.

```rust
use Rustb::ExternalFields;

let atoms = vec![Atom::with_orbitals(
    array![0.0, 0.0, 0.0],
    AtomType::Si,
    [OrbitalId::new(0)],
)];
let mut model = Model::<false, 3>::new(
    Array2::eye(3),
    array![[0.0, 0.0, 0.0]],
    Some(atoms),
)?;

// Atom moments are optional and default to None.
model.atoms[0].set_magnetic_moment([0.0, 0.0, 1.0])?;
let magnetic = model
    .magnetic_crystal_symmetry_from_atoms(&SymmetryParameters::default())?;
model.atoms[0].clear_magnetic_moment();

let structural = model.crystal_symmetry(&SymmetryParameters::default())?;
let kpoints = structural.high_symmetry_kpoints()?;
for point in &kpoints {
    let k_model = point.model_coordinate.components(); // [f64; 3] for model APIs
    let k_data = point.canonical_coordinate.as_array(); // borrowed data-Hall components
    println!("{}: model={k_model:?}, data={k_data:?}", point.label);
}
let table = structural.structured_character_table_at("GM")?;
for row in table.rows() {
    for (operation, character) in row.entries() {
        println!("{} {operation:?}: {character:?}", row.irrep().ml);
    }
}
let rendered = table.to_string(); // or structural.character_table_at("GM")? for text only
let database_group = structural.data_hall_operations()?;

let field_parameters = SymmetryParameters {
    external_fields: ExternalFields {
        electric: Some([0.0, 0.0, 1.0]),
        magnetic: None,
    },
    ..Default::default()
};
let effective = model.crystal_symmetry(&field_parameters)?;
assert!(effective.field_preserving_operations.len() <= effective.operations.len());
```

`operations` describes the atomic lattice. `field_preserving_operations`
describes the effective subset when a Hamiltonian already contains the
explicitly supplied uniform E/B fields. The fields are inputs to this analysis,
not persistent `Model` data. E is treated as a time-even polar vector; B as a
time-odd axial vector. The context is passed into cryspglib. If a field reduces
the group, structural high-symmetry tables return `FieldReducedSymmetryData`;
irreducible meshes instead use the surviving unitary/anti-unitary operations.
Magnetic order is separate. Every Atom has an optional finite Cartesian moment;
`None` is the nonmagnetic default, `set_magnetic_moment` attaches one, and
`clear_magnetic_moment` removes it. Use
`magnetic_crystal_symmetry_from_atoms` and
`magnetic_irreducible_kmesh_from_atoms` for stored moments, or the explicit
`&moments` variants for a per-call override.

For structural high-symmetry points, `canonical_coordinate` is a
`KPoint<DataHall>` and `model_coordinate` is a `KPoint<InputCell>`
(`cryspglib::coordinates`). The detected Hall number must match the irrep
setting, including its origin choice. For `x_standard = P x_input + p`,
the model coordinate is `Pᵀ k_standard`, with no shift or folding. Use
`.components()` or `.as_array()` only at a raw-coordinate boundary. Obtain
the dataset from `model.crystal_symmetry(...)`; editing its public fields
cannot change the detected setting or undo field reduction.

`structured_character_table_at(label)` takes a unique CDML label. Each
`row.entries()` pairs `table.columns()` in order with optional characters;
`None` means the row lacks that operation, not that the character is zero.
`character_table_at(label)` renders the same table. `data_hall_operations()`
returns the full group in the verified data-Hall basis, **not** the ordered
columns at a specific k point. Do not zip the character rows with either
the full group or the model-basis `operations`.

For mappings onto `KMesh` order, use
`IrreducibleKMesh::rustb_full_to_irreducible`. The mesh methods are always
Gamma-centered, matching `KMesh`; use `cryspglib::stabilized_reciprocal_mesh`
directly for a shifted (Monkhorst-Pack) mesh.

To determine whether the actual TB Hamiltonian preserves those structural
candidates, call the separate exact real-space checker:

```rust
use Rustb::HamiltonianSymmetryRequest;

let report = model.check_hamiltonian_symmetry(
    &AtomicOrbitalBasis,
    &HamiltonianSymmetryRequest::default(),
)?;
```

The default candidate set is the structural grey extension `G + G1'`, filtered
by `SymmetryParameters::external_fields` before checking. Each operation is
reported as `Preserved`, `Broken`, or `Unresolved`; use
`report.is_fully_compatible()` for the safe `Option<bool>` summary and inspect
`report.final_group` for an identified residual UNI/BNS group or a structured
inconclusive reason.

`AtomicOrbitalBasis` is the strict automatic choice for Atom-owned, globally
aligned Wannier90 `s/p/d/f`, `sp`, `sp2`, `sp3`, `sp3d`, and `sp3d2`
projections. It verifies atom centres, orthonormality, closure, integer cell
shifts, and the orbital/spin magnetic corepresentation. It rejects repeated
radial channels, projection subsets not closed under a target operation, local
frames, and general Wannier gauges; use a custom
`BasisSymmetryRepresentation` for those. `ScalarSiteBasis` remains valid only
for exactly one atom-centred `s` orbital per Atom. The checker
validates each Laurent action, checks the complete finite `hamR` support,
verifies survivor closure, and lets cryspglib derive the effective family Hall.
Do not replace an `Unresolved`/`Inconclusive` outcome by calling operation-only
magnetic classification or by assuming the structural Hall is the reduced
group's family Hall.

Forced symmetrization is a separate opt-in constructor:

```rust
use Rustb::HamiltonianSymmetrizationParameters;

let target = model
    .magnetic_crystal_symmetry_from_atoms(&SymmetryParameters::default())?;
let symmetrized = model.symmetrize_hamiltonian(
    &target,
    &AtomicOrbitalBasis,
    &HamiltonianSymmetrizationParameters::default(),
)?;
```

It returns a new Model and leaves `model` unchanged. Before calling the basis
provider or averaging H, Rustb requires every normalized target operation to
be compatible with the current lattice, Atom positions/species, optional Atom
moments, and explicit E/B context. Failure is
`TbError::TargetMagneticGroupIncompatible`, never a best-effort projection onto
a smaller group.

The projection validates one projective magnetic corepresentation, averages
the complete real-space support (including nonsymmorphic shifts and
antiunitary conjugation), adds missing `hamR` partners, enforces Hermiticity,
and postchecks every covariance equation. For `HasRMatrix`, `rmatrix` is
projected as an affine vector operator: the explicit cell offset contributes
through the sector overlap, antiunitary operations conjugate the transformed
block, and the operation translation is subtracted from the onsite diagonal
before applying the inverse Cartesian rotation. Hermiticity is restored.
Newly generated support receives the projected position block rather than an
unconditional zero.

For `HasRMatrix`, `symmetrize_hamiltonian`, `symmetrize_model_and_centres`,
and both collinear pair entry points require a stored onsite (`R = 0`) position
block in each input. They set the final centres from the real onsite diagonal
of the projected `r`, keeping its cell representative without wrapping. Pair
projection assumes the two Wannier bases already use a common gauge; covariance
checks do not align phases, local frames, or cell representatives between inputs.
For groups with channel swaps, each fractional component of the difference
between corresponding centres must be smaller than half a cell in magnitude.
The centre fit searches the rounded fractional image and its 26 neighbours;
reduce highly skew lattice bases first if that stencil misses nearby images.
Every spin-major state centre in a spinful model is checked against its own
onsite diagonal, so the two blocks may differ. Rustb re-resolves the localized actions on the final model or pair
and checks real-space covariance of both `H` and `r` for every target
operation. If action resolution, centre consistency, or covariance fails, the
call returns an error. The input models are unchanged on success and error.
Position covariance and centre consistency use `parameters.tolerances.position`
(or `parameters.structural_parameters.symprec` if unset), in Cartesian Å.
`NoRMatrix` models skip the position-matrix checks. Operation equality during closure and projective-corepresentation checks uses
`parameters.tolerances.operation` (fractional translation; default `1e-5`, the
same numerical value as the default detection precision but an independent
setting, so raising `symprec` does not raise `operation`). It is an algebraic
 equality
tolerance only: Hamiltonian covariance still uses the `absolute`/`relative` and
`hermiticity` tolerances, position-matrix covariance uses `position`, and
localized-action matrix equality uses `representation`.

Rayon parallelizes the independent projection tasks: one task per real-space
`R` block for the Reynolds average, the position-matrix projection and the
paired-Hermiticity restoration; one task per target operation for basis-action
resolution, projective-corepresentation checks, post-projection covariance, and
the iterative centre and joint projections; one task per operation pair for
pair action resolution; and one task per `R` block for the Hamiltonian
validation clones, per-key Hermiticity checks and scale partials. Duplicate
detection, support construction and every ordered reduction stay serial. Each
block still accumulates symmetry operations in the original order, and parallel
results are collected in task order before any reduction, so the returned
matrices, the error variant and order, and the max-element acceptance scale are
independent of the Rayon worker count; the reported `relative_frobenius`
diagnostic can differ in the last few ulps. `symmetrize_centres` now requires a
`Sync` basis provider like `symmetrize_hamiltonian`, the pair methods and the
already-`Sync` `symmetrize_model_and_centres`; the built-in providers satisfy
this. Set `RAYON_NUM_THREADS` to control the outer pool and keep BLAS at one
thread (e.g. `MKL_NUM_THREADS=1` or `OPENBLAS_NUM_THREADS=1`) to avoid
oversubscription. Kernels that call BLAS through `symmetry_ordered_map` fall
back to serial with the Netlib features because reference Netlib CBLAS is not
reentrant; the BLAS-free elementwise maps (support hermitization, block copies,
scale partials) remain parallel, so use `RAYON_NUM_THREADS=1` with reference
Netlib when those BLAS-touching kernels must stay serial too. OpenBLAS must
support concurrent calls: if it was built with `USE_THREAD=0`, it needs
`USE_LOCKING=1`
([OpenBLAS FAQ](https://github.com/OpenMathLib/OpenBLAS/blob/v0.3.32/docs/faq.md#multi-threaded)).
For an unlocked build, use `RAYON_NUM_THREADS=1`; setting only
`OPENBLAS_NUM_THREADS=1` does not make the library reentrant.

For a spinless 3D Wannier model whose centres are displaced from their parent
atoms, use `CenterResolvedBasis` instead of `AtomicOrbitalBasis`. Both
`symmetrize_model_and_centres` and `symmetrize_centres` borrow `&self` and
return `Result<Self>` rather than editing in place.
The joint method first projects the centres, then resolves the actions on
those centres before projecting the Hamiltonian and any position matrix:

~~~rust
use Rustb::{CenterResolvedBasis, HamiltonianSymmetrizationParameters, SymmetryParameters};

let target = model.magnetic_crystal_symmetry_from_atoms(&SymmetryParameters::default())?;
let basis = CenterResolvedBasis::new();
let model_sym = model.symmetrize_model_and_centres(
    &target,
    &basis,
    &HamiltonianSymmetrizationParameters::default(),
)?;
~~~

Use `model_sym` for calculations on the projected model. The projections do
not return reports; use `check_hamiltonian_symmetry` for separate Hamiltonian
diagnostics.

The provider maps parent atoms and their cell images, selects the source
orbital from the resolved localized action (largest coefficient in the target
row), falling back to an OrbProj label match and then to transformed-centre
distance, and optionally fits the local frame against the onsite Hamiltonian.
When the onsite block is degenerate or the two onsite spectra do not match, it
keeps the global cubic angular rotation; that gauge remains undetermined by H
alone.

For a centre-only projection, use `symmetrize_centres` instead:

~~~rust
let centred = model.symmetrize_centres(&target, &basis, 0.05)?;
~~~

This changes only the returned model's orbital centres, not `H` or `r`. The
supplied `tolerance` in Å must be finite and nonnegative. For `HasRMatrix`,
the proposed centres must match the unchanged onsite `r` diagonal in the
same cell representative within that tolerance; a missing onsite block or a
mismatch is an error. `NoRMatrix` skips the diagonal check.

For collinear spin channels, start with spinless 3D models `up` and `dn` and
construct `CollinearModel::new(up, dn)?`. The constructor enforces exact common
lattice and ordered `Atom` metadata, equal basis sizes and ordered orbital
projections; the channels also share the position-matrix storage type. Channel
swaps additionally require corresponding Wannier gauges and centre differences
below half a cell in each fractional component.

`detect_collinear_spin_group` returns the complete certified `CollinearSpinGroup`:
its unitary half and the `g A0` antiunitary partners are both present. On
`CollinearModel<3, R>`, call `symmetrize(&group, &basis, &params)` to project
the full group, or `symmetrize_unitary(&group, &basis, &params)` to use only
its unitary operations. Both take the same argument types, borrow `&self` and
return `Result<Self>`, leaving the input unchanged on success or error. Use the
returned pair for subsequent calculations.

In the no-SOC limit, channel exchange and antiunitarity are independent.
Determine a spin group from the crystal and moments rather than inferring
channel swaps from the antiunitary part of a magnetic group.

~~~rust
use Rustb::{
    CenterResolvedBasis, CollinearMoments, HamiltonianSymmetrizationParameters,
    SpinTolerances, detect_collinear_spin_group,
};

let group = detect_collinear_spin_group(
    &crystal,
    CollinearMoments::Vectors(&moments),
    SpinTolerances::default(),
)?;

let pair = CollinearModel::new(up, dn)?;
let basis = CenterResolvedBasis::new();
let params = HamiltonianSymmetrizationParameters::default();
let symmetric = pair.symmetrize(&group, &basis, &params)?;

let kpoints = array![[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]];
let bands = symmetric.energies(on(&kpoints).parallel())?;
let gamma = symmetric.eigenpairs(at(&array![0.0, 0.0, 0.0]))?;
assert_eq!(bands.up.ncols(), gamma.up.energies.len());
let (dn_energies, dn_kets) = gamma.down.into_parts();

// The original pair is still available; impose only the unitary half on it.
let unitary_only = pair.symmetrize_unitary(&group, &basis, &params)?;
let up_unitary = unitary_only.up();
let dn_unitary = unitary_only.down();
~~~

`Preserve`/`Swap` selects the source spin channel independently of the
unitary/antiunitary flag: a unitary Swap exchanges the channels without
conjugating the orbital Hamiltonian. The full-group average uses `2|G|`
operations; the unitary-subgroup average uses `|G|`.

For coplanar non-collinear magnetism, use a spinful 3D model and attach the
Cartesian magnetic moments to its `Atom`s. The group is obtained from the model
exactly like a magnetic group, then passed to the same
`symmetrize_hamiltonian(&target, &basis, &params)` entry with the same
`AtomicOrbitalBasis` / `BasisSymmetryRepresentation` provider and
`HamiltonianSymmetrizationParameters`. The detected `CoplanarSpinGroup` contains
the full unitary group and its spin-only antiunitary partners, whose `O(2)` spin
actions are independent of the spatial rotations; a target may also be a closed
unitary subgroup or another closed subgroup such as a zero-translation spin
point group. The target is revalidated using its stored `SpinTolerances` and
canonical plane basis, so re-detect it on the current atom order after
reordering:

~~~rust
use Rustb::{
    AtomicOrbitalBasis, HamiltonianSymmetrizationParameters, SpinTolerances,
};

let group = model.coplanar_spin_group_from_atoms(SpinTolerances::default())?;
let params = HamiltonianSymmetrizationParameters::default();
let symmetric = model.symmetrize_hamiltonian(
    &group,
    &AtomicOrbitalBasis,
    &params,
)?;
~~~

For the full coplanar spin-space-group decomposition (spatial space group,
finite spin point group, and their projections/pairing), use
`coplanar_spin_space_group_from_atoms` and pass the resulting
`CoplanarSpinSpaceGroup` directly to the same projection entry; it projects
over its `finite_group()` while exposing `spatial_space_group()`,
`spin_point_group()`, `spatial_projection()`, `spin_projection()`, and
`spin_only_kernel()`:

~~~rust
let ssg = model.coplanar_spin_space_group_from_atoms(SpinTolerances::default())?;
let symmetric = model.symmetrize_hamiltonian(
    &ssg,
    &AtomicOrbitalBasis,
    &HamiltonianSymmetrizationParameters::default(),
)?;
~~~

`model.coplanar_spin_group_from_atoms` and
`model.coplanar_spin_space_group_from_atoms` are the counterparts of
`magnetic_crystal_symmetry_from_atoms`; `detect_coplanar_spin_group`,
`detect_coplanar_spin_space_group`, and `coplanar_spin_space_group` remain
available when a prebuilt `cryspglib::Crystal` or an explicit moment array is
desired. For coplanar operations, the same `BasisSymmetryRepresentation`
provider receives `BasisActionContext::spin_action = Some(matrix)`; this 2×2
spin-1/2 matrix is independent of the spatial rotation and includes `i sigma_y`
for antiunitary operations. `AtomicOrbitalBasis`, `ScalarSiteBasis` and
`CenterResolvedBasis` honor that override automatically; a custom Wannier gauge implements
`BasisSymmetryRepresentation` and uses the supplied `spin_action` when present.
Zero-translation operations in the same group act as a coplanar spin point
group. A target is rejected with `TbError::TargetMagneticGroupIncompatible`
when its operations, moments, or spin actions are incompatible with the current
model; the input is never changed.

Band labels use the model's atom-centred orbital metadata directly:

```rust
use Rustb::IrrepCalculationOptions;

let report = model.calculate_irrep(None)?;
println!("{report}");

// Or test an explicitly supplied target group:
let target_report = model.calculate_irrep_for_group(
    &target,
    Some(&IrrepCalculationOptions::default()),
)?;
```

This band-irrep entry point is intentionally fixed to the automatic atomic
orbital representation. It does not accept a custom basis provider.

All target operations and their `SPIN`-appropriate factor system are resolved
before diagonalization; the spinful path explicitly enforces the canonical
double-group signs and $\mathcal T^2=-1$. An incomplete/non-closed orbital
basis or inconsistent custom representation is therefore an error. The full
real-space Hamiltonian is then certified against every target operation with
an energy-origin-invariant residual scale: if it is broken, the calculation
retains covariance
residuals and raw complex characters but all target labels become `???`.
High-symmetry k points run in parallel and are collected in canonical order;
use a one-thread BLAS configuration to avoid nested oversubscription. The
printed table contains every unitary complex character. Antiunitary operations
contribute sewing/closure diagnostics and are printed as `N/A`, not as an
ordinary trace character. Folded nonprimitive models require unfolding before
primitive-cell database labels can be assigned.

### BLAS/LAPACK backends

No backend is enabled by default; every build, test, and doc command must
select exactly one backend feature.

`ndarray/blas` is enabled for matrix products, using that same backend for
supported layouts and sizes. Small or incompatible layouts use ndarray's
fallback; no additional backend choice is required.

| Feature | Backend |
|---|---|
| `intel-mkl-static` | Statically linked Intel MKL |
| `intel-mkl-system` | System Intel MKL |
| `openblas-static` | Statically linked OpenBLAS |
| `openblas-system` | System OpenBLAS |
| `netlib-static` | Statically linked reference Netlib |
| `netlib-system` | System Netlib |

### Optional allocators

`mimalloc` and `jemalloc` are optional, default-off, and mutually exclusive:

```bash
cargo build --release --features intel-mkl-system,mimalloc
```

### Validation commands

Run from the repository root. Substitute the installed backend as needed;
the rustdoc header enables KaTeX for mathematical formulas.

```bash
cargo fmt --check
cargo check --all-targets --features openblas-system
cargo test --release --features openblas-system
cargo clippy --all-targets --features openblas-system
RUSTDOCFLAGS="--html-in-header docs-header.html" cargo doc --no-deps --features openblas-system
```

Use release mode for numerical tests. To include the optional symmetry APIs,
use `--features openblas-system,cryspglib`. Plotting works headlessly.
Look in `target/test-output/` for test artifacts and
`target/example-output/` for generated example files.
