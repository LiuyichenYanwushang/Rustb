//! Velocity operator $\mathbf{v}(\mathbf{k}) = \nabla\_{\mathbf{k}} H(\mathbf{k})$ for tight-binding models.
//!
//! [`Model::velocity`] and [`Model::velocity_projected`] return Bloch-basis operators,
//! computing matrix elements $\bra{m\mathbf{k}} \partial\_\alpha H\_{\mathbf{k}} \ket{n\mathbf{k}}$
//! at a given k-point. Essential for Berry curvature, optical conductivity,
//! and other transport calculations.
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
use crate::error::Result;
use crate::model::physics::{BlochQuery, apply_atom_gauge, fourier_sum};
use ndarray::prelude::*;
use ndarray::*;
use num_complex::Complex;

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
}
