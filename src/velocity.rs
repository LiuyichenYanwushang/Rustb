//! Velocity operator $\mathbf{v}(\mathbf{k}) = \nabla\_{\mathbf{k}} H(\mathbf{k})$ for tight-binding models.
//!
//! [`Model::velocity`] and [`Model::velocity_projected`] return Bloch-basis operators,
//! computing matrix elements $\bra{m\mathbf{k}} \partial\_\alpha H\_{\mathbf{k}} \ket{n\mathbf{k}}$
//! at a given k-point. Essential for Berry curvature, optical conductivity,
//! and other transport calculations. [`Model::velocity_diagonal`] instead returns
//! the band energies and their diagonal Cartesian velocities $\partial E\_n/\partial k\_\alpha$
//! from one eigensolve, without forming the full operators or position commutator.
//!
//! # Physical background
//!
//! ## Bloch basis and velocity operator
//!
//! The Bloch eigenstates satisfy
//! $H \ket{\psi\_{n\mathbf{k}}} = \varepsilon\_{n\mathbf{k}} \ket{\psi\_{n\mathbf{k}}}$.
//! Define the periodic part $\ket{u\_{n\mathbf{k}}} = e^{-i\mathbf{k}\cdot\mathbf{r}} \ket{\psi\_{n\mathbf{k}}}$,
//! which obeys $H\_{\mathbf{k}} \ket{u\_{n\mathbf{k}}} = \varepsilon\_{n\mathbf{k}} \ket{u\_{n\mathbf{k}}}$
//! with $H\_{\mathbf{k}} = e^{-i\mathbf{k}\cdot\mathbf{r}} H e^{+i\mathbf{k}\cdot\mathbf{r}}$.
//! The periodic functions are orthonormal within the unit cell $\Omega$:
//! $\braket{u\_{m\mathbf{k}}}{u\_{n\mathbf{k}}} = \int\_\Omega d\mathbf{r}\\, u\_{n\mathbf{k}}^*(\mathbf{r}) u\_{m\mathbf{k}}(\mathbf{r}) = \delta\_{mn}$.
//!
//! From the Heisenberg equation, $\mathbf{v} = \dot{\mathbf{r}} = \frac{i}{\hbar}[H, \mathbf{r}]$.
//! Transforming to the Bloch basis:
//!
//! ```math
//! \mathbf{v}_{\mathbf{k}} \equiv e^{-i\mathbf{k}\cdot\mathbf{r}} \mathbf{v} e^{+i\mathbf{k}\cdot\mathbf{r}}
//! = \frac{1}{\hbar} \nabla_{\mathbf{k}} H_{\mathbf{k}} .
//! ```
//!
//! The velocity operator matrix in the band eigenbasis is therefore
//!
//! ```math
//! \bra{\psi_{m\mathbf{k}}} \mathbf{v} \ket{\psi_{n\mathbf{k}}}
//! = \frac{1}{\hbar} \bra{u_{m\mathbf{k}}} \nabla_{\mathbf{k}} H_{\mathbf{k}} \ket{u_{n\mathbf{k}}} .
//! ```
//!
//! **Note**: In the code, $\hbar$ is absorbed into the unit system (effectively $\hbar = 1$),
//! so [`Model::velocity`] returns $\nabla\_{\mathbf{k}} H\_{\mathbf{k}}$ rather than $\frac{1}{\hbar}\nabla\_{\mathbf{k}} H\_{\mathbf{k}}$.
//! Physical constants are applied at the level of transport coefficients (e.g. the $e^2/\hbar$ prefactor
//! in the Hall conductivity).
//!
//! ## Wannier basis and gauges
//!
//! The tight-binding model is built from Wannier functions $\ket{\alpha\mathbf{R}}$,
//! where $\alpha$ labels orbitals and $\mathbf{R}$ labels unit cells.
//! Two common Fourier conventions (gauges) are used:
//!
//! **Lattice gauge** (Wannier90 default):
//! ```math
//! \ket{\psi^W_{\alpha\mathbf{k}}} = \frac{1}{\sqrt{N}} \sum_{\mathbf{R}} e^{i\mathbf{k}\cdot\mathbf{R}} \ket{\alpha\mathbf{R}},
//! \qquad
//! \ket{e^W_{\alpha\mathbf{k}}} = e^{-i\mathbf{k}\cdot\hat{\mathbf{r}}} \ket{\psi^W_{\alpha\mathbf{k}}} .
//! ```
//!
//! **Atom gauge** (includes orbital positions $\boldsymbol{\tau}\_\alpha$):
//! ```math
//! \ket{\alpha\mathbf{k}} = \frac{1}{\sqrt{N}} \sum_{\mathbf{R}} e^{i\mathbf{k}\cdot(\mathbf{R} + \boldsymbol{\tau}_\alpha)} \ket{\alpha\mathbf{R}},
//! \qquad
//! \ket{e_{\alpha\mathbf{k}}} = e^{-i\mathbf{k}\cdot\hat{\mathbf{r}}} \ket{\alpha\mathbf{k}} .
//! ```
//!
//! Only the lattice-gauge basis is periodic under reciprocal lattice translations.
//! The atom-gauge basis acquires a centre-dependent phase:
//!
//! ```math
//! \ket{\alpha,\mathbf{k}+\mathbf{G}} = e^{i\mathbf{G}\cdot\boldsymbol{\tau}_\alpha}\ket{\alpha,\mathbf{k}},
//! \qquad \ket{\alpha,\mathbf{k}} = e^{i\mathbf{k}\cdot\boldsymbol{\tau}_\alpha} \ket{\psi^W_{\alpha\mathbf{k}}}.
//! ```
//!
//! ### Lattice gauge velocity formula
//!
//! In the Lattice gauge, the Hamiltonian and its derivative are:
//!
//! ```math
//! \begin{aligned}
//! H^W_{\alpha\beta}(\mathbf{k}) &\equiv \bra{\psi^W_{\alpha\mathbf{k}}} H \ket{\psi^W_{\beta\mathbf{k}}}
//! = \sum_{\mathbf{R}} \bra{\alpha\mathbf{0}} H \ket{\beta\mathbf{R}} \, e^{i\mathbf{k}\cdot\mathbf{R}}, \\[6pt]
//! \nabla_{\mathbf{k}} H^W_{\alpha\beta}(\mathbf{k}) &= i \sum_{\mathbf{R}} \mathbf{R} \, \bra{\alpha\mathbf{0}} H \ket{\beta\mathbf{R}} \, e^{i\mathbf{k}\cdot\mathbf{R}} .
//! \end{aligned}
//! ```
//!
//! The Berry connection (position matrix) in the Lattice gauge is directly available from Wannier90
//! (`seedname_r.dat`):
//!
//! ```math
//! A^W_{\alpha\beta}(\mathbf{k}) \equiv i \bra{e^W_{\alpha\mathbf{k}}} \nabla_{\mathbf{k}} \ket{e^W_{\beta\mathbf{k}}}
//! = \sum_{\mathbf{R}} \bra{\alpha\mathbf{0}} \hat{\mathbf{r}} \ket{\beta\mathbf{R}} \, e^{i\mathbf{k}\cdot\mathbf{R}} .
//! ```
//!
//! Using
//!
//! ```math
//! \nabla_{\mathbf{k}} H^W
//! = \bra{e^W} \nabla_{\mathbf{k}} H_{\mathbf{k}} \ket{e^W}
//! + \bra{\nabla_{\mathbf{k}} e^W} H_{\mathbf{k}} \ket{e^W}
//! + \bra{e^W} H_{\mathbf{k}} \ket{\nabla_{\mathbf{k}} e^W}
//! ```
//!
//! and inserting $\mathbb{1} = \sum\_\gamma \ketbra{e^W\_{\gamma\mathbf{k}}}$, one obtains:
//!
//! ```math
//! \bra{e^W_{\alpha\mathbf{k}}} \nabla_{\mathbf{k}} H_{\mathbf{k}} \ket{e^W_{\beta\mathbf{k}}}
//! = \nabla_{\mathbf{k}} H^W_{\alpha\beta}(\mathbf{k}) + i\bigl[ H^W(\mathbf{k}), A^W(\mathbf{k}) \bigr]_{\alpha\beta} .
//! ```
//!
//! Transforming to the band eigenbasis $\ket{u\_{n\mathbf{k}}} = \sum\_\alpha \ket{e^W\_{\alpha\mathbf{k}}} C\_{\alpha n}(\mathbf{k})$
//! yields the lattice-gauge velocity:
//!
//! ```math
//! {\color{red}\boxed{\color{black}
//! \bra{u_{m\mathbf{k}}} \nabla_{\mathbf{k}} H_{\mathbf{k}} \ket{u_{n\mathbf{k}}}
//! = \bra{u_{m\mathbf{k}}} \Bigl( \nabla_{\mathbf{k}} H^W(\mathbf{k}) + i\bigl[ H^W(\mathbf{k}), A^W(\mathbf{k}) \bigr] \Bigr) \ket{u_{n\mathbf{k}}} }} .
//! ```
//!
//! ### Atom gauge velocity formula
//!
//! In the Atom gauge, the Hamiltonian includes $\boldsymbol{\tau}$ phases:
//!
//! ```math
//! \bar{H}_{\alpha\beta}(\mathbf{k}) \equiv \bra{\alpha\mathbf{k}} H \ket{\beta\mathbf{k}}
//! = \sum_{\mathbf{R}} \bra{\alpha\mathbf{0}} H \ket{\beta\mathbf{R}} \, e^{i\mathbf{k}\cdot(\mathbf{R} - \boldsymbol{\tau}_\alpha + \boldsymbol{\tau}_\beta)} .
//! ```
//!
//! Its derivative splits into an $\mathbf{R}$-term and a $\boldsymbol{\tau}$-term:
//!
//! ```math
//! \nabla_{\mathbf{k}} \bar{H}_{\alpha\beta}(\mathbf{k})
//! = i \sum_{\mathbf{R}} \bigl(\mathbf{R} - \boldsymbol{\tau}_\alpha + \boldsymbol{\tau}_\beta\bigr)
//!   \bra{\alpha\mathbf{0}} H \ket{\beta\mathbf{R}} \, e^{i\mathbf{k}\cdot(\mathbf{R} - \boldsymbol{\tau}_\alpha + \boldsymbol{\tau}_\beta)} .
//! ```
//!
//! The Berry connection in the Atom gauge is
//!
//! ```math
//! \bar{\mathbf{r}}_{\alpha\beta}(\mathbf{k}) \equiv i \bra{e_{\alpha\mathbf{k}}} \nabla_{\mathbf{k}} \ket{e_{\beta\mathbf{k}}}
//! = \sum_{\mathbf{R}} \bra{\alpha\mathbf{0}} \hat{\mathbf{r}} \ket{\beta\mathbf{R}} \, e^{i\mathbf{k}\cdot(\mathbf{R} - \boldsymbol{\tau}_\alpha + \boldsymbol{\tau}_\beta)}
//!   - \boldsymbol{\tau}_\alpha \delta_{\alpha\beta} .
//! ```
//!
//! Following the same derivation as for the Lattice gauge,
//! $\bra{e\_{\alpha\mathbf{k}}} \nabla\_{\mathbf{k}} H\_{\mathbf{k}} \ket{e\_{\beta\mathbf{k}}}
//! = \nabla\_{\mathbf{k}} \bar{H}\_{\alpha\beta}(\mathbf{k}) + i\bigl[ \bar{H}(\mathbf{k}), \bar{\mathbf{r}} \bigr]\_{\alpha\beta}$.
//!
//! The diagonal subtraction in the atom-gauge connection contributes
//! $-i(\tau\_n - \tau\_m) \bar{H}\_{mn}$ through the commutator. This cancels
//! the centre term in the derivative if the full transformed position is used.
//! Rustb instead keeps the explicit centre term and uses only the off-diagonal
//! part of the transformed position in the atom-gauge commutator. This matches
//! the full formula when its position diagonal equals the centres; any further
//! k-dependent diagonal contributions are omitted in this gauge.
//!
//! The net Atom-gauge velocity, in component form (direction $\alpha$, Cartesian coordinates), is:
//!
//! ```math
//! {\color{red}\boxed{\color{black}
//! \begin{aligned}
//! \bra{m\mathbf{k}} \partial_\alpha H_{\mathbf{k}} \ket{n\mathbf{k}}
//! &= \sum_{\mathbf{R}} i R_\alpha^{\rm (cart)} H_{mn}(\mathbf{R})\, e^{2\pi i\,\mathbf{k}\cdot(\mathbf{R} - \boldsymbol{\tau}_m + \boldsymbol{\tau}_n)} \\[4pt]
//! &+ i\bigl(\tau_{n\alpha}^{\rm (cart)} - \tau_{m\alpha}^{\rm (cart)}\bigr)\, H_{mn}(\mathbf{k}) \\[4pt]
//! &- \bigl[ H(\mathbf{k}), \mathcal{A}_{\mathbf{k},\alpha} \bigr]_{mn}
//! \end{aligned}}}
//! ```
//!
//! where the Berry connection matrix is:
//!
//! ```math
//! \mathcal{A}_{\mathbf{k},\alpha,mn} = -i \sum_{\mathbf{R}} r_{mn,\alpha}(\mathbf{R})\, e^{2\pi i\,\mathbf{k}\cdot(\mathbf{R} - \boldsymbol{\tau}_m + \boldsymbol{\tau}_n)}
//! + i \tau_{n\alpha} \delta_{mn} .
//! ```
//!
//! The position matrix elements $\mathbf{r}\_{mn}(\mathbf{R})$ are provided by Wannier90
//! (setting `write_rmn = true`). Their availability is checked at compile time via
//! `<R as RMatrixData>::HAS_RMATRIX`. For [`crate::NoRMatrix`] (the default), the commutator
//! term $[H(\mathbf{k}), \mathcal{A}\_{\mathbf{k},\alpha}]$ is omitted.
//!
//! # Implementation notes
//!
//! The code first constructs $H(\mathbf{k}) = \sum\_{\mathbf{R}} H(\mathbf{R}) e^{2\pi i \mathbf{k}\cdot\mathbf{R}}$
//! (Lattice gauge). For [`Gauge::Atom`], it then:
//!
//! 1. Adds the $\boldsymbol{\tau}$-difference term $i(\tau\_{n\alpha} - \tau\_{m\alpha}) H\_{mn}(\mathbf{k})$
//!    to the $\mathbf{R}$-term in the Lattice gauge.
//! 2. Applies $e^{2\pi i\mathbf{k}\cdot(\boldsymbol{\tau}\_n - \boldsymbol{\tau}\_m)}$
//!    to each velocity element and then to the Hamiltonian.
//! 3. For a stored position matrix, transforms $A^W$ to the Atom gauge,
//!    zeros its diagonal as described above, and adds $+i[H(\mathbf{k}), A]$.
//!
//! For [`Gauge::Lattice`], the $\boldsymbol{\tau}$-dependent steps are skipped
//! and the full $A^W$ is retained when available.
//!
//! # Conventions
//!
//! - **k**: fractional reciprocal coordinates; the phase factor is $e^{2\pi i\\,\mathbf{k}\cdot\mathbf{R}}$
//! - **R**: integer lattice vectors from `hamR`
//! - $R\_\alpha^{\rm (cart)}$, $\tau\_{n\alpha}^{\rm (cart)}$: Cartesian coordinates (in Å),
//!   obtained by multiplying fractional vectors with the lattice matrix `lat`
//! - For a Hermitian Hamiltonian and position operator, the returned velocity
//!   is **Hermitian**: $v\_\alpha^\dagger = v\_\alpha$.

//!
//! # Examples
//!
//! ```rust
//! use ndarray::{arr1, arr2, array};
//! use Rustb::*;
//!
//! # fn main() -> Result<()> {
//! let lat = arr2(&[[1.0, 0.0], [0.0, 1.0]]);
//! let orb = arr2(&[[0.0, 0.0], [0.5, 0.5]]);
//! let mut model = Model::<false, 2>::new(lat, orb, None)?;
//! model.add_hop(-1.0, 0, 1, &array![0, 0], None)?;
//! model.set_onsite(&arr1(&[0.2, -0.2]), None)?;
//! let k = arr1(&[0.2, 0.3]);
//!
//! // Shape (DIM, nsta, nsta); each block is Hermitian in the Atom gauge.
//! let (velocity, h_k) = model.velocity(at(&k), Gauge::Atom)?;
//! assert_eq!(velocity.dim(), (2, model.nsta(), model.nsta()));
//! for block in velocity.outer_iter() {
//!     let adjoint = block.t().mapv(|z| z.conj());
//!     let residual = &block - &adjoint;
//!     assert!(residual.iter().all(|z| z.norm() < 1e-12));
//! }
//!
//! // One operator per projection row, without materializing all directions.
//! let directions = arr2(&[[1.0, 0.0], [0.0, 1.0]]);
//! let (projected, _) = model.velocity_projected(at(&k), Gauge::Atom, &directions)?;
//! assert_eq!(projected.dim(), (2, model.nsta(), model.nsta()));
//!
//! // A serial batch shares Fourier preparation; use on(&mesh).parallel() for parallel chunks.
//! let mesh = KMesh::new([5, 5])?;
//! let (batch_v, batch_h) = model.velocity(on(&mesh), Gauge::Lattice)?;
//! assert_eq!(batch_v.dim(), (25, 2, model.nsta(), model.nsta()));
//! assert_eq!(batch_h.dim(), (25, model.nsta(), model.nsta()));
//! # Ok(())
//! # }
//! ```

use crate::Gauge;
use crate::Model;
use crate::RMatrixData;
use crate::comm;
use crate::error::{Result, TbError, check_array_size};
use crate::math::all_finite;
use crate::model::physics::{BlochQuery, apply_atom_gauge, fourier_sum, fourier_sum_into};
use crate::ndarray_lapack::eigh_packed_rows;
use crate::solve_ham::check_finite_hamiltonian;
use ndarray::prelude::*;
use ndarray::*;
use ndarray_linalg::UPLO;
use num_complex::Complex;
use rayon::prelude::*;

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Model<SPIN, DIM, R> {
    /// Compute the full Cartesian velocity operator in the Bloch basis, in
    /// units with ℏ = 1. The position-matrix commutator is included when
    /// `R::HAS_RMATRIX` is true. See [`crate::velocity`] for gauge conventions.
    ///
    /// Returns `(v, H)` at fractional reciprocal coordinates. At a single
    /// point ([`crate::at`]) these have shapes `(DIM, nsta, nsta)` and
    /// `(nsta, nsta)`. For [`crate::on`], both gain a leading `nk` axis.
    /// By default all points and derivatives share one hopping Fourier sum;
    /// [`crate::Batch::parallel`] splits this into ordered ranges of points.
    /// Invalid models, incorrectly sized or nonfinite k-points, and nonfinite
    /// output matrix elements are errors.
    pub fn velocity<Q: BlochQuery<Self>>(
        &self,
        query: Q,
        gauge: Gauge,
    ) -> Result<(Q::Velocity, Q::Hamiltonian)> {
        self.velocity_projected(query, gauge, &Array2::eye(DIM))
    }

    /// Compute band energies and their Cartesian diagonal velocities in one
    /// eigensolve, in units with ℏ = 1.
    ///
    /// Returns `(energies, velocities)` at fractional reciprocal coordinates.
    /// For [`crate::at`] these have shapes `(nsta,)` and `(DIM, nsta)`; for
    /// [`crate::on`] both gain a leading `nk` axis. Energies ascend independently
    /// at each point and match the band ordering of
    /// [`Solve::eigenpairs`](crate::Solve::eigenpairs). The returned array is
    /// Cartesian $\partial E\_n/\partial k$ in energy × length (eV·Å when `lat` is
    /// in Å), not divided by `ħ`. There is no `Gauge` argument: the values are
    /// gauge-invariant, and the implementation works in the Atom gauge used by
    /// [`Solve::eigenpairs`](crate::Solve::eigenpairs).
    ///
    /// For a nondegenerate band, Hellmann–Feynman gives
    ///
    /// ```math
    /// v\_{\alpha,n}(\mathbf{k})
    /// = \bra{u\_{n\mathbf{k}}}\partial\_{k\_\alpha} H\_{\mathbf{k}}\ket{u\_{n\mathbf{k}}}
    /// = \frac{\partial E\_n}{\partial k\_\alpha}.
    /// ```
    ///
    /// In the Atom gauge the full velocity operator splits into the derivative
    /// of the hopping phases plus commutator terms from the embedding centres
    /// and, for [`crate::HasRMatrix`] models, the projected position operator.
    /// Both commutators have zero diagonal in any eigenbasis of `H(k)`, so
    /// neither the centre term nor the position-matrix commutator is formed.
    /// The derivative is accumulated directly from the real-space hopping blocks
    /// with Cartesian bond vectors `R · lat`, including oblique lattices. For
    /// `HasRMatrix` this is exactly the diagonal of [`Self::velocity`] in the
    /// band basis; the omitted commutator contributes no diagonal.
    ///
    /// # Degeneracies
    ///
    /// At a degenerate eigenvalue the eigensolver returns an arbitrary
    /// orthonormal basis of the eigenspace. Individual velocities within that
    /// multiplet therefore depend on this returned basis; their sum over the
    /// multiplet (the subspace trace) is basis-independent. No band tracking is
    /// performed across k-points. Use the full [`Self::velocity`] operator for
    /// off-diagonal matrix elements or subspace-resolved quantities.
    ///
    /// # Batches and memory
    ///
    /// Each k-point is diagonalized once. Batches stream one k-point at a time
    /// in a reusable workspace owned by each contiguous k-point chunk, so
    /// unlike the operator-returning queries they do not retain an
    /// `(nk, nsta, nsta)` Hamiltonian, eigenvector or velocity array. Peak
    /// memory is the output arrays plus workspaces for at most
    /// `min(threads, nk)` concurrent chunks (exactly one chunk on reference
    /// Netlib builds, where batch linear algebra stays serial); each workspace
    /// holds `(DIM+2)*nr + nsta + (DIM+3)*nsta^2` complex entries. Pin BLAS
    /// threads to one (`OPENBLAS_NUM_THREADS=1` or `MKL_NUM_THREADS=1`) when
    /// running parallel chunks to avoid oversubscription.
    /// [`crate::Batch::parallel`] splits the points into contiguous ranges
    /// without changing input order.
    ///
    /// # Errors
    ///
    /// Invalid models, incorrectly sized or nonfinite k-points, nonfinite
    /// Hamiltonian or derivative elements, and failed eigensolves are errors.
    /// Electronic Hamiltonians must be Hermitian; the eigensolver reads one
    /// triangle.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use ndarray::{arr1, arr2, array};
    /// use Rustb::*;
    ///
    /// # fn main() -> Result<()> {
    /// let lat = arr2(&[[1.0, 0.0], [0.0, 1.0]]);
    /// let orb = arr2(&[[0.0, 0.0], [0.5, 0.5]]);
    /// let mut model = Model::<false, 2>::new(lat, orb, None)?;
    /// model.set_onsite(&arr1(&[0.2, -0.2]), None)?;
    /// model.add_hop(-1.0, 0, 1, &array![0, 0], None)?;
    /// let k = arr1(&[0.2, 0.3]);
    ///
    /// let (energies, velocities) = model.velocity_diagonal(at(&k))?;
    /// assert_eq!(energies.len(), model.nsta());
    /// assert_eq!(velocities.dim(), (model.dim_r(), model.nsta()));
    ///
    /// let mesh = KMesh::new([5, 5])?;
    /// let (bands, band_velocities) = model.velocity_diagonal(on(&mesh).parallel())?;
    /// assert_eq!(bands.dim(), (25, model.nsta()));
    /// assert_eq!(band_velocities.dim(), (25, model.dim_r(), model.nsta()));
    /// # Ok(())
    /// # }
    /// ```
    pub fn velocity_diagonal<Q: BlochQuery<Self>>(
        &self,
        query: Q,
    ) -> Result<(Q::Energies, Q::DiagonalVelocity)> {
        query.eval_velocity_diagonal(self)
    }

    /// Like [`Self::velocity`], but return one linear combination of the
    /// Cartesian components for each row of `directions`, a finite
    /// `(n_proj, DIM)` matrix. Weights are **not** normalized. The projection
    /// replaces the `DIM` axis by `n_proj`; zero rows are permitted and an
    /// empty projection still returns the Hamiltonian. Projection is fused
    /// into the derivative sum without materializing the full velocity.
    pub fn velocity_projected<Q: BlochQuery<Self>>(
        &self,
        query: Q,
        gauge: Gauge,
        directions: &ArrayRef2<f64>,
    ) -> Result<(Q::Velocity, Q::Hamiltonian)> {
        query.eval_velocity(self, gauge, directions)
    }

    #[inline(always)]
    pub(crate) fn gen_v<S: Data<Elem = f64>>(
        &self,
        kvec: &ArrayBase<S, Ix1>,
        gauge: Gauge,
    ) -> (Array3<Complex<f64>>, Array2<Complex<f64>>) {
        let (velocity, hams) = self.gen_v_batch(&kvec.view().insert_axis(Axis(0)), gauge);
        (
            velocity.index_axis_move(Axis(0), 0),
            hams.index_axis_move(Axis(0), 0),
        )
    }
}

/// Add `i (tau_j - tau_i) H_ij` using the lattice-gauge Hamiltonian, then
/// transform the projected velocity block to the atom gauge in the same pass.
///
/// `tau[s]` is the projected position `w . tau_s` of Bloch state `s` along
/// this direction, using its own centre even when spin is present. Walking
/// contiguous rows keeps the per-element loop free of 2-D indexing.
///
/// # Panics
/// Panics when the block shapes disagree, or when `ham` or velocity rows are not
/// contiguous slices. `gen_v_projected_batch` builds both with a unit last-axis
/// stride.
fn apply_projected_atom_gauge(
    mut velocity: ArrayViewMut2<'_, Complex<f64>>,
    ham: ArrayView2<'_, Complex<f64>>,
    tau: &[f64],
    phases: &[Complex<f64>],
) {
    assert_eq!(velocity.dim(), (phases.len(), phases.len()));
    assert_eq!(
        velocity.dim(),
        ham.dim(),
        "velocity and Hamiltonian blocks must have the same shape"
    );
    assert_eq!(
        tau.len(),
        velocity.nrows(),
        "projected position count must match the state count"
    );
    // Row slicing requires a unit last-axis stride, which the C-order Bloch
    // buffers built by `gen_v_projected_batch` provide.
    for (i, mut row) in velocity.outer_iter_mut().enumerate() {
        let tau_i = tau[i];
        let left = phases[i].conj();
        let ham_view = ham.row(i);
        let ham_row = ham_view
            .as_slice()
            .expect("Bloch Hamiltonian rows are contiguous");
        let velocity_row = row
            .as_slice_mut()
            .expect("projected velocity rows are contiguous");
        for (((value, &ham_ij), &tau_j), &right) in
            velocity_row.iter_mut().zip(ham_row).zip(tau).zip(phases)
        {
            *value += Complex::new(0.0, tau_j - tau_i) * ham_ij;
            *value *= left * right;
        }
    }
}

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Model<SPIN, DIM, R> {
    /// Projected velocity operator: computes direction-weighted velocity matrices
    /// directly without materializing the per-direction `(DIM, nsta, nsta)` array.
    ///
    /// For each row `w = directions.row(p)`, computes:
    ///
    /// ```text
    /// v_proj[p] = Σ_d w[d] · v_raw[d]
    /// ```
    ///
    /// where `v_raw[d]` is the velocity operator for Cartesian direction d.
    ///
    /// This fuses the direction summation into the R-term and τ-term of `gen_v`,
    /// avoiding the intermediate `(DIM, nsta, nsta)` allocation and the secondary
    /// projection pass. The R-term scalar becomes `i·(w·R)` instead of `i·R_d`,
    /// and the τ-term uses `i·(w·τ_n − w·τ_m)` instead of per-direction differences.
    ///
    /// # Arguments
    /// * `kvec` — k-point in fractional coordinates (length = `dim_r()`).
    /// * `gauge` — [`Gauge::Atom`] or [`Gauge::Lattice`].
    /// * `directions` — shape `(n_proj, dim_r)`. Each row is a direction weight vector.
    ///
    /// # Returns
    /// `(v_proj, hamk)` where `v_proj` has shape `(n_proj, nsta, nsta)` and
    /// `hamk` is the Bloch Hamiltonian `H(k)`.
    #[allow(non_snake_case)]
    pub(crate) fn gen_v_projected<S: Data<Elem = f64>>(
        &self,
        kvec: &ArrayBase<S, Ix1>,
        gauge: Gauge,
        directions: &ArrayRef2<f64>,
    ) -> (Array3<Complex<f64>>, Array2<Complex<f64>>) {
        let (velocity, hams) =
            self.gen_v_projected_batch(&kvec.view().insert_axis(Axis(0)), gauge, directions);
        (
            velocity.index_axis_move(Axis(0), 0),
            hams.index_axis_move(Axis(0), 0),
        )
    }

    /// Construct Cartesian velocities and Hamiltonians for `(nk, DIM)` k-points.
    ///
    /// Returns arrays shaped `(nk, DIM, nsta, nsta)` and `(nk, nsta, nsta)`.
    /// H and all derivative sums share one GEMM. No Rayon tasks are created;
    /// callers control batch size and the selected BLAS backend's threads.
    /// The gauge and position-matrix corrections agree with [`Self::velocity`].
    pub(crate) fn gen_v_batch<S: Data<Elem = f64>>(
        &self,
        points: &ArrayBase<S, Ix2>,
        gauge: Gauge,
    ) -> (Array4<Complex<f64>>, Array3<Complex<f64>>) {
        self.gen_v_projected_batch(points, gauge, &Array2::eye(DIM))
    }

    /// Batch counterpart of [`Self::gen_v_projected`].
    ///
    /// `points` has shape `(nk, DIM)` and `directions` is `(n_proj, DIM)`.
    /// Returns `(nk, n_proj, nsta, nsta)` velocities and `(nk, nsta, nsta)`
    /// Hamiltonians in input order. Workspace grows with the supplied batch;
    /// pass bounded subsets when processing large k-meshes.
    ///
    /// # Panics
    /// Panics for incompatible dimensions. A stored position matrix must have
    /// one block per `hamR` row, as required by [`Model::validate`]; pad absent
    /// position blocks with zeros.
    pub(crate) fn gen_v_projected_batch<S: Data<Elem = f64>>(
        &self,
        points: &ArrayBase<S, Ix2>,
        gauge: Gauge,
        directions: &ArrayRef2<f64>,
    ) -> (Array4<Complex<f64>>, Array3<Complex<f64>>) {
        assert_eq!(
            directions.ncols(),
            DIM,
            "direction dimension must match the model"
        );
        let phases = self.bloch_phases(points);
        let nk = points.nrows();
        let nr = self.hamR.nrows();
        let nsta = self.nsta();
        let nproj = directions.nrows();
        if R::HAS_RMATRIX {
            assert_eq!(self.rmatrix.as_array4().dim(), (nr, DIM, nsta, nsta));
        }
        let lattice_directions = self.lat.dot(&directions.t());
        let r_projected = Array2::from_shape_fn((nr, nproj), |(ir, p)| {
            (0..DIM)
                .map(|d| self.hamR[[ir, d]] as f64 * lattice_directions[[d, p]])
                .sum::<f64>()
        });
        // Each k-point contributes one H row and nproj derivative rows.
        // Even the single-k velocity API can reuse hopping across directions.
        let rows = nk.checked_mul(nproj.checked_add(1).unwrap()).unwrap();
        let coefficients = Array2::from_shape_fn((rows, nr), |(row, ir)| {
            let ik = row / (nproj + 1);
            let channel = row % (nproj + 1);
            if channel == 0 {
                phases[[ik, ir]]
            } else {
                phases[[ik, ir]] * Complex::new(0.0, r_projected[[ir, channel - 1]])
            }
        });
        let summed = fourier_sum(&coefficients.view(), &self.ham)
            .into_shape_with_order((nk, nproj + 1, nsta, nsta))
            .unwrap();
        let mut hams = summed.index_axis(Axis(1), 0).to_owned();
        // Keep velocity blocks in the GEMM allocation. Only H needs copying;
        // each k-point's velocity block remains contiguous. Both buffers must keep
        // a unit last-axis stride: `apply_projected_atom_gauge` slices their rows.
        let mut velocities = summed.slice_move(s![.., 1.., .., ..]);
        drop(coefficients);

        // Position and hopping blocks share the same translation support.
        let connections = if R::HAS_RMATRIX && nproj > 0 {
            let position = self.rmatrix.as_array4();
            Some(
                fourier_sum(&phases.view(), position)
                    .into_shape_with_order((nk, DIM, nsta, nsta))
                    .unwrap(),
            )
        } else {
            None
        };
        // Project each state's own centre; keep each direction row contiguous.
        let mut atom_gauge = if matches!(gauge, Gauge::Atom) && nk != 0 {
            let tau = self.orb.dot(&lattice_directions);
            let projected = Array2::from_shape_fn((nproj, nsta), |(p, state)| tau[[state, p]]);
            drop(tau);
            Some((projected, vec![Complex::default(); nsta]))
        } else {
            None
        };
        for ik in 0..nk {
            let mut ham = hams.index_axis_mut(Axis(0), ik);
            let mut velocity = velocities.index_axis_mut(Axis(0), ik);
            if let Some((tau, orbital_phases)) = &mut atom_gauge {
                self.fill_orbital_phases(&points.row(ik), orbital_phases);
                // All projections need the lattice-gauge H before it is transformed.
                for (p, component) in velocity.outer_iter_mut().enumerate() {
                    let displacement_row = tau.row(p);
                    let displacements = displacement_row
                        .as_slice()
                        .expect("projected displacements are contiguous");
                    apply_projected_atom_gauge(
                        component,
                        ham.view(),
                        displacements,
                        orbital_phases,
                    );
                }
                apply_atom_gauge(ham.view_mut(), orbital_phases);
            }
            if let Some(connections) = &connections {
                let connection = connections.index_axis(Axis(0), ik);
                for (p, mut component) in velocity.outer_iter_mut().enumerate() {
                    let mut projected = Array2::<Complex<f64>>::zeros((nsta, nsta));
                    for (d, &weight) in directions.row(p).iter().enumerate() {
                        if weight != 0.0 {
                            projected.scaled_add(
                                Complex::new(weight, 0.0),
                                &connection.index_axis(Axis(0), d),
                            );
                        }
                    }
                    if let Some((_, orbital_phases)) = &atom_gauge {
                        apply_atom_gauge(projected.view_mut(), orbital_phases);
                        // Preserve the existing atom-gauge position convention.
                        projected.diag_mut().fill(Complex::new(0.0, 0.0));
                    }
                    component.scaled_add(Complex::i(), &comm(&ham, &projected));
                }
            }
        }
        (velocities, hams)
    }
}

/// Per-worker scratch for streaming diagonal velocities. No array here grows
/// with the number of k-points in the query.
struct DiagonalVelocityWorkspace {
    phases: Vec<Complex<f64>>,
    orbital_phases: Vec<Complex<f64>>,
    coefficients: Array2<Complex<f64>>,
    blocks: Array2<Complex<f64>>,
    state: Array2<Complex<f64>>,
    scratch: Array2<Complex<f64>>,
}

impl DiagonalVelocityWorkspace {
    fn new(nsta: usize, nr: usize, dim: usize) -> Self {
        Self {
            phases: vec![Complex::new(0.0, 0.0); nr],
            orbital_phases: vec![Complex::new(0.0, 0.0); nsta],
            coefficients: Array2::zeros((dim + 1, nr)),
            blocks: Array2::zeros((dim + 1, nsta * nsta)),
            state: Array2::zeros((nsta, nsta)),
            scratch: Array2::zeros((nsta, nsta)),
        }
    }
}

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Model<SPIN, DIM, R> {
    /// Streaming batch kernel for [`Self::velocity_diagonal`]. Only the output
    /// arrays and one reusable workspace per contiguous k-point range are kept;
    /// per-point Hamiltonian, derivative and eigenvector matrices are not
    /// retained across points.
    pub(crate) fn velocity_diagonal_batch(
        &self,
        points: ArrayView2<'_, f64>,
        parallel: bool,
    ) -> Result<(Array2<f64>, Array3<f64>)> {
        let nk = points.nrows();
        let nsta = self.nsta();
        let nr = self.hamR.nrows();
        // Check every output and workspace allocation before traversing a
        // possibly broadcast input view or allocating anything.
        check_array_size::<f64>(&[nk, nsta])?;
        check_array_size::<f64>(&[nk, DIM, nsta])?;
        check_array_size::<Complex<f64>>(&[DIM + 1, nr])?;
        check_array_size::<Complex<f64>>(&[DIM + 1, nsta, nsta])?;
        self.validate_solver_input(points)?;
        let mut energies = Array2::zeros((nk, nsta));
        let mut velocities = Array3::zeros((nk, DIM, nsta));
        if nk == 0 {
            return Ok((energies, velocities));
        }
        // Cartesian components R_cart = R_frac * lat for every hopping block.
        let r_cart = Array2::from_shape_fn((nr, DIM), |(ir, direction)| {
            (0..DIM)
                .map(|axis| self.hamR[[ir, axis]] as f64 * self.lat[[axis, direction]])
                .sum::<f64>()
        });
        let threads = if parallel {
            rayon::current_num_threads().max(1)
        } else {
            1
        };
        let job_size = nk.div_ceil(threads);
        let solve = |(points, mut energy_out, mut velocity_out): (
            ArrayView2<'_, f64>,
            ArrayViewMut2<'_, f64>,
            ArrayViewMut3<'_, f64>,
        )|
         -> Result<()> {
            let mut workspace = DiagonalVelocityWorkspace::new(nsta, nr, DIM);
            for (ik, k) in points.outer_iter().enumerate() {
                self.diagonal_velocity_one(
                    &k,
                    &r_cart,
                    &mut workspace,
                    energy_out.row_mut(ik),
                    velocity_out.index_axis_mut(Axis(0), ik),
                )?;
            }
            Ok(())
        };
        if parallel {
            if let Some(err) = points
                .axis_chunks_iter(Axis(0), job_size)
                .into_par_iter()
                .zip(
                    energies
                        .axis_chunks_iter_mut(Axis(0), job_size)
                        .into_par_iter(),
                )
                .zip(
                    velocities
                        .axis_chunks_iter_mut(Axis(0), job_size)
                        .into_par_iter(),
                )
                .find_map_first(|((points, energies), velocities)| {
                    solve((points, energies, velocities)).err()
                })
            {
                return Err(err);
            }
        } else {
            points
                .axis_chunks_iter(Axis(0), job_size)
                .zip(energies.axis_chunks_iter_mut(Axis(0), job_size))
                .zip(velocities.axis_chunks_iter_mut(Axis(0), job_size))
                .try_for_each(|((points, energies), velocities)| {
                    solve((points, energies, velocities))
                })?;
        }
        Ok((energies, velocities))
    }

    /// One diagonalization and diagonal velocity evaluation. The Atom-gauge
    /// Hamiltonian and the hopping-phase derivative are formed together from a
    /// single Fourier sum. The embedding and position commutators have zero
    /// eigenbasis diagonal and are never constructed.
    fn diagonal_velocity_one<S: Data<Elem = f64>>(
        &self,
        k: &ArrayBase<S, Ix1>,
        r_cart: &Array2<f64>,
        workspace: &mut DiagonalVelocityWorkspace,
        mut energy_out: ArrayViewMut1<'_, f64>,
        mut velocity_out: ArrayViewMut2<'_, f64>,
    ) -> Result<()> {
        let nsta = self.nsta();
        let nr = self.hamR.nrows();
        debug_assert_eq!(energy_out.len(), nsta);
        debug_assert_eq!(velocity_out.dim(), (DIM, nsta));
        for (ir, phase) in workspace.phases.iter_mut().enumerate() {
            let dot = (0..DIM)
                .map(|axis| self.hamR[[ir, axis]] as f64 * k[axis])
                .sum::<f64>();
            *phase = Complex::new(0.0, 2.0 * std::f64::consts::PI * dot).exp();
        }
        self.fill_orbital_phases(k, &mut workspace.orbital_phases);
        for ir in 0..nr {
            let phase = workspace.phases[ir];
            workspace.coefficients[[0, ir]] = phase;
            let derivative_phase = Complex::new(0.0, 1.0) * phase;
            for direction in 0..DIM {
                workspace.coefficients[[direction + 1, ir]] =
                    derivative_phase * r_cart[[ir, direction]];
            }
        }
        fourier_sum_into(
            &workspace.coefficients.view(),
            &self.ham,
            &mut workspace.blocks,
        );
        for mut row in workspace.blocks.outer_iter_mut() {
            let matrix = row
                .view_mut()
                .into_shape_with_order((nsta, nsta))
                .expect("Fourier block shape");
            apply_atom_gauge(matrix, &workspace.orbital_phases);
        }
        let h_matrix = workspace
            .blocks
            .index_axis(Axis(0), 0)
            .into_shape_with_order((nsta, nsta))
            .expect("Hamiltonian block shape");
        check_finite_hamiltonian(&h_matrix)?;
        if !all_finite(&workspace.blocks.slice(s![1.., ..])) {
            return Err(TbError::Other(
                "velocity contains nonfinite matrix elements".into(),
            ));
        }
        // LAPACK writes rows of kets into the row-major ket workspace; it
        // expects the logical H transposed in C order (see `eigh_full`).
        for (i, mut row) in workspace.state.outer_iter_mut().enumerate() {
            for (j, value) in row.iter_mut().enumerate() {
                *value = workspace.blocks[[0, j * nsta + i]];
            }
        }
        let energies = eigh_packed_rows(workspace.state.view_mut(), UPLO::Lower)?;
        energy_out.assign(&energies);
        let one = Complex::new(1.0, 0.0);
        let zero = Complex::new(0.0, 0.0);
        for direction in 0..DIM {
            let derivative = workspace
                .blocks
                .index_axis(Axis(0), direction + 1)
                .into_shape_with_order((nsta, nsta))
                .expect("derivative block shape");
            ndarray::linalg::general_mat_mul(
                one,
                &derivative,
                &workspace.state.t(),
                zero,
                &mut workspace.scratch,
            );
            for band in 0..nsta {
                let ket = workspace.state.row(band);
                let mut value = Complex::new(0.0, 0.0);
                for (a, &coefficient) in ket.iter().enumerate() {
                    value += coefficient.conj() * workspace.scratch[[a, band]];
                }
                if !value.re.is_finite() || !value.im.is_finite() {
                    return Err(TbError::Other(
                        "velocity contains nonfinite matrix elements".into(),
                    ));
                }
                velocity_out[[direction, band]] = value.re;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{at, on};

    /// Keep the original two passes independent of the fused row loop.
    fn reference_projected_atom_gauge(
        velocity: &mut Array3<Complex<f64>>,
        ham: &Array2<Complex<f64>>,
        tau: &Array2<f64>,
        phases: &[Complex<f64>],
    ) {
        for (p, mut component) in velocity.outer_iter_mut().enumerate() {
            for ((i, j), value) in component.indexed_iter_mut() {
                let displacement = tau[[j, p]] - tau[[i, p]];
                *value += Complex::new(0.0, displacement) * ham[[i, j]];
            }
            for ((i, j), value) in component.indexed_iter_mut() {
                *value *= phases[i].conj() * phases[j];
            }
        }
    }

    fn check_tau_term(nsta: usize, nproj: usize) {
        let sample = |i: usize, j: usize, p: usize| {
            Complex::new(
                (0.37 * (i * 7 + j * 13 + p * 3) as f64).sin(),
                (0.53 * (i * 5 + j * 11 + p * 19) as f64).cos(),
            )
        };
        let ham = Array2::from_shape_fn((nsta, nsta), |(i, j)| sample(i, j, 0));
        let tau = Array2::from_shape_fn((nsta, nproj), |(state, p)| {
            0.31 * state as f64 - 0.17 * p as f64
        });
        let tau_states = Array2::from_shape_fn((nproj, nsta), |(p, state)| tau[[state, p]]);
        let phases: Vec<_> = (0..nsta)
            .map(|state| Complex::from_polar(1.0, 0.43 * state as f64))
            .collect();

        let mut expected =
            Array3::from_shape_fn((nproj, nsta, nsta), |(p, i, j)| sample(i, j, p + 1));
        let mut actual = expected.clone();
        reference_projected_atom_gauge(&mut expected, &ham, &tau, &phases);
        for (p, component) in actual.outer_iter_mut().enumerate() {
            let displacement_row = tau_states.row(p);
            apply_projected_atom_gauge(
                component,
                ham.view(),
                displacement_row
                    .as_slice()
                    .expect("projected displacements are contiguous"),
                &phases,
            );
        }
        assert_eq!(actual, expected, "nsta={nsta} nproj={nproj}");
    }

    #[test]
    fn projected_atom_gauge_preserves_signed_zero_cross_terms() {
        // Dropping either 0 * H.re or 0 * H.im changes a sign bit here.
        for (h, v_re, expected) in [
            ((1.0, 1.0), -0.0, (0.0_f64, 0.0_f64)),
            ((-1.0, 1.0), -0.0, (-0.0, 0.0)),
            ((-1.0, -1.0), -1.0, (-1.0, -0.0)),
        ] {
            let ham = array![[Complex::new(h.0, h.1)]];
            let mut v = array![[Complex::new(v_re, -0.0)]];
            apply_projected_atom_gauge(v.view_mut(), ham.view(), &[0.0], &[Complex::new(1.0, 0.0)]);
            assert_eq!(v[[0, 0]].re.to_bits(), expected.0.to_bits());
            assert_eq!(v[[0, 0]].im.to_bits(), expected.1.to_bits());
        }
    }

    /// A projection with zero directions must still return the atom-gauge
    /// Hamiltonian and must not disturb it; this is the only public path with
    /// `nproj == 0`.
    #[test]
    fn zero_direction_projection_keeps_atom_gauge_hamiltonian() {
        let lat = arr2(&[[1.0, 0.0], [0.5, 3.0_f64.sqrt() / 2.0]]);
        let orb = arr2(&[[1.0 / 3.0, 1.0 / 3.0], [2.0 / 3.0, 2.0 / 3.0]]);
        let mut model = Model::<false, 2>::new(lat, orb, None).unwrap();
        for r in arr2(&[[0, 0], [-1, 0], [0, -1]]).axis_iter(Axis(0)) {
            model
                .add_hop(Complex::new(-1.0, 0.0), 0, 1, &r.to_owned(), None)
                .unwrap();
        }
        let points = arr2(&[[0.21, 0.13], [0.37, -0.19]]);
        let empty = Array2::<f64>::zeros((0, 2));
        let (velocity, ham) = model
            .velocity_projected(on(&points), Gauge::Atom, &empty)
            .unwrap();
        assert_eq!(velocity.dim(), (2, 0, 2, 2));
        assert!(velocity.into_raw_vec_and_offset().0.is_empty());
        for ik in 0..2 {
            assert_eq!(
                ham.index_axis(Axis(0), ik),
                model.hamiltonian(at(&points.row(ik)), Gauge::Atom).unwrap(),
                "k point {ik}"
            );
        }
    }

    #[test]
    fn unequal_spin_centres_match_analytic_velocity_and_cartesian_finite_difference() {
        fn check<R: RMatrixData>() {
            let lat = array![[1.3, 0.4], [-0.2, 1.7]];
            let mut model = Model::<true, 2, R>::from_state_centres(
                lat.clone(),
                array![[0.13, 0.21], [0.60, -0.14]],
                None,
            )
            .unwrap();
            model
                .set_onsite(&array![0.4], crate::SpinDirection::Z)
                .unwrap();
            model
                .add_onsite(&array![0.6], crate::SpinDirection::X)
                .unwrap();
            let hopping = Complex::new(-0.3, 0.4);
            model
                .add_hop(hopping, 0, 0, &array![1, -1], crate::SpinDirection::X)
                .unwrap();
            model.validate().unwrap();
            let points = array![[0.17, -0.23], [-0.29, 0.31]];
            let directions = array![[0.3, -0.8], [-0.5, 0.2]];
            let (batch, _) = model.velocity(on(&points).parallel(), Gauge::Atom).unwrap();
            let (projected, _) = model
                .velocity_projected(on(&points), Gauge::Atom, &directions)
                .unwrap();
            let (empty, empty_ham) = model
                .velocity_projected(on(&points).parallel(), Gauge::Atom, &Array2::zeros((0, 2)))
                .unwrap();
            assert_eq!(empty.dim(), (2, 0, 2, 2));
            for (ik, k) in points.outer_iter().enumerate() {
                let translated =
                    hopping * Complex::from_polar(1.0, std::f64::consts::TAU * (k[0] - k[1]));
                let amplitude = 0.6 + 2.0 * translated.re;
                let embedding =
                    Complex::from_polar(1.0, std::f64::consts::TAU * (0.47 * k[0] - 0.35 * k[1]));
                let (velocity, ham) = model.velocity(at(&k), Gauge::Atom).unwrap();
                let (lattice_velocity, _) = model.velocity(at(&k), Gauge::Lattice).unwrap();
                let (single_projected, _) = model
                    .velocity_projected(at(&k), Gauge::Atom, &directions)
                    .unwrap();
                assert!((ham[[0, 1]] - amplitude * embedding).norm() < 1e-12);
                assert!((empty_ham[[ik, 0, 1]] - amplitude * embedding).norm() < 1e-12);
                let mut expected = Array3::<Complex<f64>>::zeros((2, 2, 2));
                for d in 0..2 {
                    let r_cart = lat[[0, d]] - lat[[1, d]];
                    let delta_cart = 0.47 * lat[[0, d]] - 0.35 * lat[[1, d]];
                    let derivative = -2.0 * translated.im * r_cart;
                    let off_diagonal = Complex::new(derivative, delta_cart * amplitude) * embedding;
                    expected[[d, 0, 1]] = off_diagonal;
                    expected[[d, 1, 0]] = off_diagonal.conj();
                    // With diagonal rmatrix, lattice-gauge velocity includes
                    // i[H, tau]; NoRMatrix keeps the ordinary lattice derivative.
                    let lattice_expected = Complex::new(
                        derivative,
                        if R::HAS_RMATRIX {
                            delta_cart * amplitude
                        } else {
                            0.0
                        },
                    );
                    assert!((lattice_velocity[[d, 0, 1]] - lattice_expected).norm() < 1e-12);
                    let step = 1e-6;
                    // k_frac = k_cart * lat^T / (2 pi), including a skew lattice.
                    let shift = lat.column(d).to_owned() * (step / std::f64::consts::TAU);
                    let plus = model.hamiltonian(at(&(&k + &shift)), Gauge::Atom).unwrap();
                    let minus = model.hamiltonian(at(&(&k - &shift)), Gauge::Atom).unwrap();
                    let finite_difference = (plus - minus) / (2.0 * step);
                    for ((i, j), &value) in finite_difference.indexed_iter() {
                        assert!((value - expected[[d, i, j]]).norm() < 1e-9);
                    }
                }
                for actual in [velocity.view(), batch.index_axis(Axis(0), ik)] {
                    assert!(
                        actual
                            .iter()
                            .zip(&expected)
                            .all(|(a, b)| (a - b).norm() < 1e-12)
                    );
                }
                for p in 0..2 {
                    for i in 0..2 {
                        for j in 0..2 {
                            let value = directions[[p, 0]] * expected[[0, i, j]]
                                + directions[[p, 1]] * expected[[1, i, j]];
                            assert!((projected[[ik, p, i, j]] - value).norm() < 1e-12);
                            assert!((single_projected[[p, i, j]] - value).norm() < 1e-12);
                        }
                    }
                }
            }
        }
        check::<crate::NoRMatrix>();
        check::<crate::HasRMatrix>();
    }

    #[test]
    fn parallel_strided_query_preserves_projection_rows_and_point_order() {
        let mut model = Model::<false, 2, crate::HasRMatrix>::new(
            array![[1.4, 0.3], [0.0, 2.0]],
            array![[0.0, 0.4], [0.5, 0.2]],
            None,
        )
        .unwrap();
        model
            .add_hop(Complex::new(0.25, -0.7), 0, 1, &array![1, -1], None)
            .unwrap();
        let points = Array2::from_shape_fn((11, 4), |(i, j)| ((1 + j * i) as f64) * 0.047);
        let points = points.slice(s![..;-1, ..;2]);
        let weights = array![[1., 2., 0.], [-3., 0.5, 0.]];
        let directions = weights.t();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        for gauge in [Gauge::Atom, Gauge::Lattice] {
            let (v, h) = pool
                .install(|| model.velocity_projected(on(&points).parallel(), gauge, &directions))
                .unwrap();
            assert_eq!(v.dim(), (11, 3, 2, 2));
            for (i, k) in points.outer_iter().enumerate() {
                let (single, ham) = model
                    .velocity_projected(at(&k), gauge, &directions)
                    .unwrap();
                assert!(
                    (&single - &v.index_axis(Axis(0), i))
                        .iter()
                        .all(|z| z.norm() < 1e-12)
                );
                assert!(
                    (&ham - &h.index_axis(Axis(0), i))
                        .iter()
                        .all(|z| z.norm() < 1e-12)
                );
            }
        }
    }

    #[test]
    fn tau_term_matches_elementwise_reference() {
        check_tau_term(1, 1);
        check_tau_term(5, 2);
        check_tau_term(6, 3);
        check_tau_term(8, 2);
        check_tau_term(6, 0); // empty projection is a no-op
    }

    fn diagonal_spinless_oblique_model() -> Model<false, 2> {
        let lat = array![[1.35, 0.42], [-0.28, 1.16]];
        let orb = array![[0.13, 0.27], [0.58, 0.71]];
        let mut model = Model::<false, 2>::new(lat, orb, None).unwrap();
        model.set_onsite(&array![0.31, -0.47], None).unwrap();
        model
            .add_hop(Complex::new(-0.62, 0.37), 0, 1, &array![0, 0], None)
            .unwrap();
        model
            .add_hop(Complex::new(0.28, -0.54), 0, 1, &array![1, -1], None)
            .unwrap();
        model
            .add_hop(Complex::new(0.41, 0.19), 0, 1, &array![-1, 0], None)
            .unwrap();
        model
            .add_hop(Complex::new(0.17, 0.23), 0, 0, &array![1, 0], None)
            .unwrap();
        model
            .add_hop(Complex::new(-0.11, 0.31), 1, 1, &array![0, 1], None)
            .unwrap();
        model.validate().unwrap();
        model
    }

    fn diagonal_spinful_has_rmatrix_model() -> Model<true, 2, crate::HasRMatrix> {
        let lat = array![[1.28, 0.33], [-0.21, 1.09]];
        let centres = array![[0.11, 0.23], [0.57, -0.14], [0.08, 0.31], [0.61, 0.76],];
        let mut model =
            Model::<true, 2, crate::HasRMatrix>::from_state_centres(lat, centres, None).unwrap();
        model.set_onsite(&array![0.25, -0.40], None).unwrap();
        model
            .add_onsite(&array![0.30, 0.10], crate::SpinDirection::Z)
            .unwrap();
        model
            .add_onsite(&array![0.20, -0.15], crate::SpinDirection::X)
            .unwrap();
        model
            .add_hop(Complex::new(-0.50, 0.30), 0, 1, &array![0, 0], None)
            .unwrap();
        model
            .add_hop(
                Complex::new(0.22, -0.41),
                0,
                1,
                &array![1, 0],
                crate::SpinDirection::X,
            )
            .unwrap();
        model
            .add_hop(
                Complex::new(0.17, 0.29),
                0,
                1,
                &array![0, 1],
                crate::SpinDirection::Y,
            )
            .unwrap();
        model
            .add_hop(
                Complex::new(0.31, 0.12),
                0,
                0,
                &array![1, -1],
                crate::SpinDirection::Z,
            )
            .unwrap();
        let nr = model.hamR.nrows();
        model.rmatrix = crate::HasRMatrix(Array4::from_shape_fn((nr, 2, 4, 4), |(ir, d, i, j)| {
            Complex::new(
                0.05 * (1 + ir + d + i + j) as f64,
                0.02 * (j as f64 - i as f64),
            )
        }));
        model.validate().unwrap();
        model
    }

    fn diagonal_spinless_oblique_model_3d() -> Model<false, 3> {
        let lat = array![[1.30, 0.20, 0.10], [-0.15, 1.10, 0.25], [0.10, -0.20, 1.40]];
        let orb = array![[0.10, 0.20, 0.30], [0.50, 0.60, 0.70], [0.80, 0.15, 0.45]];
        let mut model = Model::<false, 3>::new(lat, orb, None).unwrap();
        model.set_onsite(&array![0.33, -0.27, 0.51], None).unwrap();
        let hoppings = [
            (0, 1, [0, 0, 0], Complex::new(-0.61, 0.28)),
            (0, 1, [1, 0, 0], Complex::new(0.24, -0.52)),
            (1, 2, [0, 1, 0], Complex::new(0.36, 0.43)),
            (0, 2, [0, 0, 1], Complex::new(-0.19, 0.37)),
            (1, 2, [-1, 1, 0], Complex::new(0.31, -0.16)),
            (2, 2, [1, 0, 0], Complex::new(0.15, 0.22)),
        ];
        for (i, j, r, t) in hoppings {
            model
                .add_hop(t, i, j, &array![r[0], r[1], r[2]], None)
                .unwrap();
        }
        model.validate().unwrap();
        model
    }

    fn check_diagonal_velocity<const SPIN: bool, const DIM: usize, R: RMatrixData>(
        model: &Model<SPIN, DIM, R>,
        points: &Array2<f64>,
    ) {
        use crate::Solve;
        use ndarray::s;
        use std::f64::consts::TAU;

        let nsta = model.nsta();
        let nk = points.nrows();
        let (batch_e, batch_v) = model.velocity_diagonal(on(points)).unwrap();
        assert_eq!(batch_e.dim(), (nk, nsta));
        assert_eq!(batch_v.dim(), (nk, DIM, nsta));
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let (par_e, par_v) = pool
            .install(|| model.velocity_diagonal(on(points).parallel()))
            .unwrap();
        assert_eq!(par_e.dim(), batch_e.dim());
        assert_eq!(par_v.dim(), batch_v.dim());
        assert!(
            par_e
                .iter()
                .zip(batch_e.iter())
                .all(|(a, b)| (a - b).abs() < 1e-13)
        );
        assert!(
            par_v
                .iter()
                .zip(batch_v.iter())
                .all(|(a, b)| (a - b).abs() < 1e-13)
        );
        let mut storage = Array2::<f64>::zeros((2 * nk, 2 * DIM));
        for ik in 0..nk {
            for axis in 0..DIM {
                storage[[2 * ik, 2 * axis]] = points[[ik, axis]];
            }
        }
        let strided = storage.slice(s![..;2, ..;2]);
        let (str_e, str_v) = model.velocity_diagonal(on(&strided)).unwrap();
        assert!(
            str_e
                .iter()
                .zip(batch_e.iter())
                .all(|(a, b)| (a - b).abs() < 1e-13)
        );
        assert!(
            str_v
                .iter()
                .zip(batch_v.iter())
                .all(|(a, b)| (a - b).abs() < 1e-13)
        );

        let step = 1e-6;
        for (ik, k) in points.outer_iter().enumerate() {
            let (energies, velocities) = model.velocity_diagonal(at(&k)).unwrap();
            assert_eq!(energies.dim(), nsta);
            assert_eq!(velocities.dim(), (DIM, nsta));
            assert!(
                energies
                    .iter()
                    .zip(batch_e.row(ik).iter())
                    .all(|(a, b)| (a - b).abs() < 1e-13)
            );
            assert!(
                velocities
                    .iter()
                    .zip(batch_v.index_axis(Axis(0), ik).iter())
                    .all(|(a, b)| (a - b).abs() < 1e-13)
            );

            let states = model.eigenpairs(at(&k)).unwrap();
            assert!(
                states
                    .energies
                    .iter()
                    .zip(energies.iter())
                    .all(|(a, b)| (a - b).abs() < 1e-11)
            );
            let (full_velocity, _) = model.velocity(at(&k), Gauge::Atom).unwrap();
            for band in 0..nsta {
                for direction in 0..DIM {
                    let mut value = Complex::new(0.0, 0.0);
                    for a in 0..nsta {
                        let ka = states.vectors[[band, a]].conj();
                        for b in 0..nsta {
                            value +=
                                ka * full_velocity[[direction, a, b]] * states.vectors[[band, b]];
                        }
                    }
                    assert!(
                        value.im.abs() < 1e-8,
                        "nonreal full-velocity diagonal at point {ik}, direction {direction}, band {band}: {}",
                        value.im
                    );
                    assert!(
                        (value.re - velocities[[direction, band]]).abs() < 1e-8,
                        "full-velocity mismatch at point {ik}, direction {direction}, band {band}: {} vs {}",
                        value.re,
                        velocities[[direction, band]]
                    );
                }
            }

            let mut plus = Array2::zeros((DIM, DIM));
            let mut minus = Array2::zeros((DIM, DIM));
            for direction in 0..DIM {
                let shift = model.lat.column(direction).to_owned() * (step / TAU);
                plus.row_mut(direction).assign(&(&k + &shift));
                minus.row_mut(direction).assign(&(&k - &shift));
            }
            let e_plus = model.energies(on(&plus)).unwrap();
            let e_minus = model.energies(on(&minus)).unwrap();
            for direction in 0..DIM {
                for band in 0..nsta {
                    let finite_difference =
                        (e_plus[[direction, band]] - e_minus[[direction, band]]) / (2.0 * step);
                    assert!(
                        (finite_difference - velocities[[direction, band]]).abs() < 2e-6,
                        "finite-difference mismatch at point {ik}, direction {direction}, band {band}: {} vs {}",
                        finite_difference,
                        velocities[[direction, band]]
                    );
                }
            }
        }

        let empty = Array2::<f64>::zeros((0, DIM));
        let (empty_e, empty_v) = model.velocity_diagonal(on(&empty).parallel()).unwrap();
        assert_eq!(empty_e.dim(), (0, nsta));
        assert_eq!(empty_v.dim(), (0, DIM, nsta));
    }

    #[test]
    fn velocity_diagonal_matches_full_operator_and_cartesian_finite_difference() {
        let points = array![[0.12, 0.31], [-0.23, 0.17], [0.41, -0.14]];
        check_diagonal_velocity(&diagonal_spinless_oblique_model(), &points);
        check_diagonal_velocity(&diagonal_spinful_has_rmatrix_model(), &points);
        let points_3d = array![
            [0.13, -0.21, 0.34],
            [-0.27, 0.19, 0.08],
            [0.41, 0.37, -0.29]
        ];
        check_diagonal_velocity(&diagonal_spinless_oblique_model_3d(), &points_3d);
    }

    #[test]
    fn velocity_diagonal_degenerate_subspace_trace_is_basis_independent() {
        use crate::Solve;
        use std::f64::consts::TAU;

        let mut model = Model::<false, 1>::new(array![[1.0]], array![[0.0], [0.0]], None).unwrap();
        // H_aa(k) = -2a sin(2 pi k), degenerate at k = 0 with a = 1, 2.
        model
            .add_hop(Complex::new(0.0, 1.0), 0, 0, &array![1], None)
            .unwrap();
        model
            .add_hop(Complex::new(0.0, 2.0), 1, 1, &array![1], None)
            .unwrap();
        model.validate().unwrap();
        let (energies, velocities) = model.velocity_diagonal(at(&array![0.0])).unwrap();
        assert_eq!(energies.len(), 2);
        assert!(energies.iter().all(|e| e.abs() < 1e-14));
        // d/dk_cart = (1/2pi) d/dk_frac, so each diagonal slope is -2a.
        let sum: f64 = velocities.iter().sum();
        assert!((sum + 6.0).abs() < 1e-10, "degenerate trace sum = {sum}");
        let (batch_e, batch_v) = model
            .velocity_diagonal(on(&array![[0.0]]).parallel())
            .unwrap();
        assert!(batch_e.iter().all(|e| e.abs() < 1e-14));
        assert!(
            (batch_v.iter().sum::<f64>() + 6.0).abs() < 1e-10,
            "batch degenerate trace sum"
        );
        let step = 1e-6;
        let shift = step / TAU;
        let e_plus = model.energies(on(&array![[shift]])).unwrap();
        let e_minus = model.energies(on(&array![[-shift]])).unwrap();
        let finite_difference = (e_plus.row(0).sum() - e_minus.row(0).sum()) / (2.0 * step);
        assert!(
            (finite_difference + 6.0).abs() < 1e-6,
            "degenerate trace finite difference = {finite_difference}"
        );
    }

    #[test]
    fn velocity_diagonal_validates_inputs_and_propagates_nonfinite_results() {
        let model = Model::<false, 1>::new(array![[1.0]], array![[0.0]], None).unwrap();
        assert!(matches!(
            model.velocity_diagonal(at(&array![])),
            Err(TbError::DimensionMismatch {
                expected: 1,
                found: 0,
                ..
            })
        ));
        assert!(matches!(
            model.velocity_diagonal(at(&array![0.0, 0.0])),
            Err(TbError::DimensionMismatch {
                expected: 1,
                found: 2,
                ..
            })
        ));
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                model.velocity_diagonal(at(&array![value])),
                Err(TbError::Other(message)) if message.contains("k-points must be finite")
            ));
            assert!(matches!(
                model.velocity_diagonal(on(&array![[value]])),
                Err(TbError::Other(message)) if message.contains("k-points must be finite")
            ));
        }
        let wrong = Array2::<f64>::zeros((0, 2));
        assert!(matches!(
            model.velocity_diagonal(on(&wrong).parallel()),
            Err(TbError::DimensionMismatch {
                expected: 1,
                found: 2,
                ..
            })
        ));
        let mut bad_model = Model::<false, 1>::new(array![[1.0]], array![[0.0]], None).unwrap();
        bad_model.ham = Array3::zeros((2, 1, 1));
        assert!(matches!(
            bad_model.velocity_diagonal(at(&array![0.0])),
            Err(TbError::InvalidModelInvariant {
                invariant: "hamiltonian_shape",
                ..
            })
        ));

        let mut overflowing_h = Model::<false, 1>::new(array![[1.0]], array![[0.0]], None).unwrap();
        overflowing_h
            .add_hop(f64::MAX, 0, 0, &array![1], None)
            .unwrap();
        assert!(matches!(
            overflowing_h.velocity_diagonal(at(&array![0.0])),
            Err(TbError::Other(message)) if message.contains("H(k) contains nonfinite")
        ));
        assert!(matches!(
            overflowing_h.velocity_diagonal(on(&array![[0.0], [0.25]]).parallel()),
            Err(TbError::Other(message)) if message.contains("H(k) contains nonfinite")
        ));

        let mut overflowing_v =
            Model::<false, 1>::new(array![[1e308]], array![[0.0]], None).unwrap();
        overflowing_v
            .add_hop(1e300, 0, 0, &array![1], None)
            .unwrap();
        overflowing_v.validate().unwrap();
        assert!(matches!(
            overflowing_v.velocity_diagonal(at(&array![0.0])),
            Err(TbError::Other(message)) if message.contains("velocity contains nonfinite")
        ));
        assert!(matches!(
            overflowing_v.velocity_diagonal(on(&array![[0.0], [0.125]]).parallel()),
            Err(TbError::Other(message)) if message.contains("velocity contains nonfinite")
        ));

        // Reject an unrepresentable output shape before traversing a broadcast.
        let origin = array![[0.0]];
        let huge = origin.broadcast((isize::MAX as usize / 4, 1)).unwrap();
        assert!(overflowing_v.velocity_diagonal(on(&huge)).is_err());
    }
}
