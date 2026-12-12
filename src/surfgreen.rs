//! Surface Green functions for semi-infinite tight-binding systems.
//!
//! This module implements the iterative principal-layer decimation method of
//! López Sancho, López Sancho, and Rubio. It computes the Green functions of the
//! two possible terminations of a periodic bulk, together with the bulk Green
//! function, without constructing a thick finite slab.
//!
//! # Principal-layer Hamiltonian
//!
//! At fixed surface-parallel momentum $\mathbf{k}_\parallel$, a sufficiently
//! large principal layer makes the Hamiltonian block tridiagonal along the
//! surface-normal direction:
//!
//! ```math
//! \mathcal{H}(\mathbf{k}_\parallel)=
//! \begin{pmatrix}
//! H_0 & \alpha_0 & 0 & \cdots \\
//! \beta_0 & H_0 & \alpha_0 & \ddots \\
//! 0 & \beta_0 & H_0 & \ddots \\
//! \vdots & \ddots & \ddots & \ddots
//! \end{pmatrix},
//! \qquad
//! \beta_0=\alpha_0^\dagger.
//! ```
//!
//! [`SurfGreen::from_model`] obtains such a layer by enlarging the unit cell
//! along the requested surface normal to cover the model's normal hopping
//! range. [`SurfGreen::principal_layer`] then Fourier transforms the remaining
//! in-plane translations:
//!
//! ```math
//! H_0(\mathbf{k}_\parallel)
//! =\sum_{\mathbf{R}_\parallel}
//! H_0(\mathbf{R}_\parallel)
//! e^{2\pi i\mathbf{k}_\parallel\cdot\mathbf{R}_\parallel},
//! \qquad
//! \alpha_0(\mathbf{k}_\parallel)
//! =\sum_{\mathbf{R}_\parallel}
//! H_{01}(\mathbf{R}_\parallel)
//! e^{2\pi i\mathbf{k}_\parallel\cdot\mathbf{R}_\parallel}.
//! ```
//!
//! Both blocks are returned in the atom-position gauge. Every basis state uses
//! its own stored centre $\boldsymbol{\tau}_m$, so the gauge transformation is
//!
//! ```math
//! H_{mn}\longmapsto
//! e^{-2\pi i\boldsymbol{\tau}_m\cdot\mathbf{k}_\parallel}
//! H_{mn}
//! e^{ 2\pi i\boldsymbol{\tau}_n\cdot\mathbf{k}_\parallel}.
//! ```
//!
//! # López-Sancho decimation
//!
//! Define the retarded energy $z=E+i\eta$ with $\eta>0$, and initialize
//!
//! ```math
//! \epsilon_0=\epsilon_0^L=\epsilon_0^R=H_0,
//! \qquad
//! \alpha_0=H_{01},
//! \qquad
//! \beta_0=H_{01}^\dagger.
//! ```
//!
//! One decimation step first forms
//!
//! ```math
//! g_n=(zI-\epsilon_n)^{-1},
//! ```
//!
//! and then updates the effective bulk layer, the two surface layers, and the
//! residual inter-layer couplings:
//!
//! ```math
//! \begin{aligned}
//! \epsilon_{n+1}
//! &=\epsilon_n
//!   +\alpha_n g_n\beta_n
//!   +\beta_n g_n\alpha_n,\\
//! \epsilon_{n+1}^{L}
//! &=\epsilon_n^{L}+\alpha_n g_n\beta_n,\\
//! \epsilon_{n+1}^{R}
//! &=\epsilon_n^{R}+\beta_n g_n\alpha_n,\\
//! \alpha_{n+1}&=\alpha_n g_n\alpha_n,\\
//! \beta_{n+1}&=\beta_n g_n\beta_n.
//! \end{aligned}
//! ```
//!
//! Each iteration doubles the number of original layers represented by one
//! effective layer. Once the residual couplings have decayed, the required
//! Green functions are
//!
//! ```math
//! G_L^s=(zI-\epsilon_\infty^L)^{-1},
//! \qquad
//! G_R^s=(zI-\epsilon_\infty^R)^{-1},
//! \qquad
//! G_B=(zI-\epsilon_\infty)^{-1}.
//! ```
//!
//! Equivalently, the left surface Green function obeys the nonlinear Dyson
//! equation
//!
//! ```math
//! G_L^s=\left[zI-H_0-H_{01}G_L^sH_{01}^\dagger\right]^{-1},
//! ```
//!
//! with the coupling order reversed for the right termination.
//!
//! # Returned spectral densities
//!
//! The public evaluation routines return the trace spectral density of a whole
//! principal layer, rather than the Green matrices themselves:
//!
//! ```math
//! \rho_X(E,\mathbf{k}_\parallel)
//! =-\frac{1}{\pi}\operatorname{Im}\operatorname{Tr}G_X,
//! \qquad X\in\{L,R,B\}.
//! ```
//!
//! A positive [`SurfGreen::eta`] gives retarded broadening. The scalar-energy
//! routine uses at most 10 decimation steps and stops when
//! $\sum_{ij}|(\alpha_n)_{ij}|<10^{-8}$; the vector-energy routine uses the
//! same limit with a threshold of $10^{-6}$.
//!
//! **A successful result does not certify convergence.** The 10-step cap
//! applies to all surface spectra and plots. If the residual remains above
//! threshold, the routines use the last iterate without a convergence error.
//!
//! # References
//!
//! - M. P. López Sancho, J. M. López Sancho, and J. Rubio,
//!   “Quick iterative scheme for the calculation of transfer matrices:
//!   application to Mo (100),” *Journal of Physics F: Metal Physics* **14**,
//!   1205–1215 (1984),
//!   [doi:10.1088/0305-4608/14/5/016](https://doi.org/10.1088/0305-4608/14/5/016).
//! - M. P. López Sancho, J. M. López Sancho, and J. Rubio,
//!   “Highly convergent schemes for the calculation of bulk and surface Green
//!   functions,” *Journal of Physics F: Metal Physics* **15**, 851–858 (1985),
//!   [doi:10.1088/0305-4608/15/4/009](https://doi.org/10.1088/0305-4608/15/4/009).

//!
//! # Examples
//!
//! ```no_run
//! use ndarray::{arr1, arr2, array};
//! use Rustb::*;
//!
//! # fn main() -> Result<()> {
//! let lat = arr2(&[[1.0, 0.0], [0.0, 1.0]]);
//! let orb = arr2(&[[0.0, 0.0], [0.5, 0.5]]);
//! let mut model = Model::<false, 2>::new(lat, orb, None)?;
//! model.add_hop(-1.0, 0, 1, &array![0, 0], None)?;
//!
//! // dir is the open surface-normal direction; eta is the retarded
//! // broadening; None leaves the principal-layer range automatic.
//! let surface = SurfGreen::from_model(&model, 0, 1e-3, None)?;
//!
//! // The surface k-vector has length DIM - 1.
//! let k_parallel = arr1(&[0.25]);
//! let point = surface.spectrum_at(&k_parallel, 0.0)?;
//! assert!(point.right.is_finite() && point.left.is_finite() && point.bulk.is_finite());
//!
//! let energy = EnergyGrid::new(-2.0, 2.0, 41)?;
//! let row = surface.spectrum_on(&k_parallel, &energy)?;
//! assert_eq!(row.right.len(), 41);
//!
//! // Each path spectrum has shape (nk, n_energy).
//! let path = surface.kpath(&arr2(&[[0.0], [0.5], [0.0]]), 101)?;
//! let spectrum = surface.spectrum(&path, &energy)?;
//! assert_eq!(spectrum.left.dim(), (101, 41));
//!
//! // Plotting writes data and PDFs below the directory named by the first
//! // argument. The arc-state helper needs a 3D model (surface dim_r == 2), so
//! // this 2D model uses the path plot.
//! surface.show_surf_state("surf_state", &path, &["Γ", "M", "Γ"], &energy)?;
//! # Ok(())
//! # }
//! ```

use crate::Model;
use crate::RMatrixData;
use crate::error::{Result, TbError};
use crate::kpath::{KPath, Kpath, interpolate_k_path};
use crate::kpoints::{EnergyGrid, KMesh};
pub use crate::model::utils::{remove_col, remove_row};
use crate::plot::{render, validate_labels};
use crate::query::PARALLEL_LINALG;
use gnuplot::Major;
use gnuplot::{Auto, AutoOption::Fix, AxesCommon, Custom, Figure, Font};
use ndarray::prelude::*;
use ndarray::*;
use ndarray_linalg::conjugate;
use ndarray_linalg::*;
use num_complex::Complex;
use rayon::prelude::*;
use std::f64::consts::PI;
use std::fs::{File, create_dir_all};
use std::io::{BufWriter, Write};
use std::process::Command;

/// Principal-layer trace spectral densities for both terminations and the bulk.
/// `T` is `f64` at a point, `Array1<f64>` for an energy sweep and
/// `Array2<f64>` (momentum, energy) for a path.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfaceSpectrum<T> {
    /// Termination with self-energy `H01 G H01†`.
    pub left: T,
    /// Opposite termination with self-energy `H01† G H01`.
    pub right: T,
    /// Principal layer embedded between both neighbors.
    pub bulk: T,
}

/// Basic building block for surface Green's function calculations.
#[derive(Clone, Debug)]
pub struct SurfGreen {
    /// - The real space dimension of the model.
    pub dim_r: usize,
    /// - The number of orbitals in the model.
    pub norb: usize,
    /// - The number of states in the model. If spin is enabled, nsta=norb$\times$2
    pub nsta: usize,
    /// - The number of atoms in the model. The atom and atom_list at the back are used to store the positions of the atoms, and the number of orbitals corresponding to each atom.
    pub natom: usize,
    /// - Whether this surface Green's function was built from a spinful model.
    ///   Derived from `Model<SPIN>` via [`from_model`](SurfGreen::from_model).
    pub spin: bool,
    /// - The lattice vector of the model, a dim_r$\times$dim_r matrix, the axis0 direction stores a 1$\times$dim_r lattice vector.
    pub lat: Array2<f64>,
    /// - The fractional centres of the surface states, one row per state in
    ///   spin-major `nsta` order. Unlike the paired orbital metadata, this keeps
    ///   the two spin blocks' independent Wannier centres.
    pub orb: Array2<f64>,
    /// - The position of the atoms in the model, also in fractional coordinates.
    pub atom: Array2<f64>,
    /// - The number of orbitals in the atoms, in the same order as the atom positions.
    pub atom_list: Vec<usize>,
    /// Positive retarded broadening in the same energy units as the Hamiltonian.
    pub eta: f64,
    /// Intra-layer Hamiltonian blocks, shape `(n_bulk_R, nsta, nsta)`.
    pub ham_bulk: Array3<Complex<f64>>,
    /// In-plane translations for the intra-layer blocks.
    pub ham_bulkR: Array2<isize>,
    /// Hopping to the next principal layer, shape `(n_hop_R, nsta, nsta)`.
    pub ham_hop: Array3<Complex<f64>>,
    /// In-plane translations for the inter-layer blocks.
    pub ham_hopR: Array2<isize>,
}

impl Kpath for SurfGreen {
    fn kpath(&self, path: &Array2<f64>, nk: usize) -> Result<KPath> {
        interpolate_k_path(&self.lat, self.dim_r, path, nk)
    }
}

impl SurfGreen {
    /// Construct a `SurfGreen` from a [`Model`].
    ///
    /// This method is generic over the const parameter `SPIN`, which
    /// determines whether spin is enabled. The `SurfGreen::spin` field is
    /// set from this const generic (`spin = SPIN`). `orb` keeps one centre per
    /// state, so the phases are built directly without duplicating a block.
    ///
    /// `dir` specifies the surface normal direction.
    ///
    /// `eta` is the small imaginary part for the Green's function.
    ///
    /// With `Np = None`, the principal-layer thickness is the largest absolute
    /// hopping range along `dir`. `Some(np)` caps that thickness at `np`; use a
    /// cap smaller than the true hopping range only when that approximation is
    /// intentional.
    ///
    /// For directions not aligned with a lattice vector, use [`Model::make_supercell`] first.
    pub fn from_model<const SPIN: bool, const DIM: usize, R: RMatrixData>(
        model: &Model<SPIN, DIM, R>,
        dir: usize,
        eta: f64,
        Np: Option<usize>,
    ) -> Result<SurfGreen> {
        if dir >= model.dim_r() {
            return Err(TbError::InvalidDirection {
                index: dir,
                dim: model.dim_r(),
            });
        }
        model.validate()?;
        if !eta.is_finite() || eta <= 0.0 {
            return Err(surface_error("eta", "must be finite and positive"));
        }
        if Np == Some(0) {
            return Err(surface_error("Np", "must be positive"));
        }
        let mut R_max: usize = 1;
        for R0 in model.hamR.rows() {
            if R_max < R0[[dir]].unsigned_abs() {
                R_max = R0[[dir]].unsigned_abs();
            }
        }
        let R_max = match Np {
            Some(np) => {
                if R_max > np {
                    np
                } else {
                    R_max
                }
            }
            None => R_max,
        };

        let mut U = Array2::<f64>::eye(model.dim_r());
        U[[dir, dir]] = R_max as f64;
        let model = model.make_supercell(&U)?;
        let mut ham0 = Array3::<Complex<f64>>::zeros((0, model.nsta(), model.nsta()));
        let mut hamR0 = Array2::<isize>::zeros((0, model.dim_r()));
        let mut hamR = Array3::<Complex<f64>>::zeros((0, model.nsta(), model.nsta()));
        let mut hamRR = Array2::<isize>::zeros((0, model.dim_r()));
        let use_hamR = model.hamR.rows();
        let use_ham = model.ham.outer_iter();
        // No clone needed: push/push_row copy from the view directly
        for (ham, R) in use_ham.zip(use_hamR) {
            if R[[dir]] == 0 {
                ham0.push(Axis(0), ham)?;
                hamR0.push_row(R)?;
            } else if R[[dir]] > 0 {
                hamR.push(Axis(0), ham)?;
                hamRR.push_row(R)?;
            }
        }
        let new_lat = remove_row(model.lat.clone(), dir);
        let new_lat = remove_col(new_lat.clone(), dir);
        let new_orb = remove_col(model.orb.clone(), dir);
        let new_atom = remove_col(model.atom_position(), dir);
        let new_hamR0 = remove_col(hamR0, dir);
        let new_hamRR = remove_col(hamRR, dir);
        let green: SurfGreen = SurfGreen {
            dim_r: model.dim_r() - 1,
            norb: model.norb(),
            nsta: model.nsta(),
            natom: model.natom(),
            spin: SPIN,
            lat: new_lat,
            orb: new_orb,
            atom: new_atom,
            atom_list: model.atom_list(),
            ham_bulk: ham0,
            ham_bulkR: new_hamR0,
            ham_hop: hamR,
            ham_hopR: new_hamRR,
            eta,
        };
        Ok(green)
    }

    /// Construct the principal-layer blocks at one surface momentum.
    ///
    /// The returned pair is `(H_0(k_parallel), H_01(k_parallel))`, in the
    /// atom-position gauge described in the [module-level documentation](self).
    /// Both matrices have shape `nsta × nsta`.
    ///
    /// Returns an error for malformed surface storage or nonfinite/wrong-length momentum.
    #[inline(always)]
    pub fn principal_layer<S: Data<Elem = f64>>(
        &self,
        kvec: &ArrayBase<S, Ix1>,
    ) -> Result<(Array2<Complex<f64>>, Array2<Complex<f64>>)> {
        self.validate()?;
        if kvec.len() != self.dim_r {
            return Err(TbError::KVectorLengthMismatch {
                expected: self.dim_r,
                actual: kvec.len(),
            });
        }
        if kvec.iter().any(|x| !x.is_finite()) {
            return Err(surface_error("kvec", "components must be finite"));
        }
        // State gauge phases: exp(i 2π τ·k), one centre per stored state.
        let orb_phase: Array1<Complex<f64>> = self
            .orb
            .dot(kvec)
            .mapv(|p| Complex::new(0.0, 2.0 * PI * p).exp());
        // R-space phases for ham_bulk and ham_hop
        let U0 = (self.ham_bulkR.map(|x| *x as f64))
            .dot(kvec)
            .map(|x| Complex::<f64>::new(0.0, *x * 2.0 * PI).exp());
        let UR = (self.ham_hopR.map(|x| *x as f64))
            .dot(kvec)
            .map(|x| Complex::<f64>::new(0.0, *x * 2.0 * PI).exp());
        // Build H(k) with scaled_add: zero-allocation per R
        let mut ham0k = Array2::<Complex<f64>>::zeros((self.nsta, self.nsta));
        Zip::from(self.ham_bulk.outer_iter())
            .and(&U0)
            .for_each(|ham, &u| ham0k.scaled_add(u, &ham));
        let mut hamRk = Array2::<Complex<f64>>::zeros((self.nsta, self.nsta));
        Zip::from(self.ham_hop.outer_iter())
            .and(&UR)
            .for_each(|ham, &u| hamRk.scaled_add(u, &ham));
        // Gauge transform: H'[m,n] = conj(φ[m]) * H[m,n] * φ[n]
        // In-place O(nsta²) replaces two O(nsta³) matrix multiplies with diagonal U.
        for ham in [&mut ham0k, &mut hamRk] {
            for m in 0..self.nsta {
                let mut row = ham.slice_mut(s![m, ..]);
                let conj_pm = orb_phase[m].conj();
                Zip::from(&mut row)
                    .and(&orb_phase)
                    .for_each(|h, &pn| *h *= conj_pm * pn);
            }
        }
        if ham0k
            .iter()
            .chain(hamRk.iter())
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(surface_error(
                "Hamiltonian",
                "Fourier transform must be finite",
            ));
        }
        Ok((ham0k, hamRk))
    }
    fn validate(&self) -> Result<()> {
        if !self.eta.is_finite() || self.eta <= 0.0 {
            return Err(surface_error("eta", "must be finite and positive"));
        }
        if self.norb == 0
            || self.norb.checked_mul(if self.spin { 2 } else { 1 }) != Some(self.nsta)
            || self.orb.dim() != (self.nsta, self.dim_r)
            || self.lat.dim() != (self.dim_r, self.dim_r)
            || self.ham_bulk.dim() != (self.ham_bulkR.nrows(), self.nsta, self.nsta)
            || self.ham_hop.dim() != (self.ham_hopR.nrows(), self.nsta, self.nsta)
            || self.ham_bulkR.ncols() != self.dim_r
            || self.ham_hopR.ncols() != self.dim_r
        {
            return Err(surface_error(
                "storage",
                "inconsistent surface model dimensions",
            ));
        }
        if self
            .orb
            .iter()
            .chain(self.lat.iter())
            .any(|x| !x.is_finite())
            || self
                .ham_bulk
                .iter()
                .chain(self.ham_hop.iter())
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(surface_error(
                "storage",
                "surface model data must be finite",
            ));
        }
        Ok(())
    }

    /// Evaluate spectral densities at one momentum and one energy.
    ///
    /// Each density is $-\operatorname{Im}\operatorname{Tr}(G)/\pi$ for one
    /// principal layer. Uses at most 10 decimation steps and a residual-coupling
    /// threshold of `1e-8`. **The last iterate is returned even if the threshold
    /// was not reached.** Invalid input and matrix inversion errors propagate.
    pub fn spectrum_at<S: Data<Elem = f64>>(
        &self,
        kvec: &ArrayBase<S, Ix1>,
        energy: f64,
    ) -> Result<SurfaceSpectrum<f64>> {
        if !energy.is_finite() {
            return Err(surface_error("energy", "must be finite"));
        }
        let (ham, hop) = self.principal_layer(kvec)?;
        decimate(&ham, &hop, energy, self.eta, 1e-8)
    }

    /// Evaluate one momentum on an [`EnergyGrid`] or any nonempty finite array
    /// of energies. Results follow the supplied order, including repeated values.
    /// Uses at most 10 decimation steps per energy and a residual-coupling
    /// threshold of `1e-6`, even for a one-element array. **The last iterate
    /// is returned even if the threshold was not reached.**
    pub fn spectrum_on<S: Data<Elem = f64>>(
        &self,
        kvec: &ArrayBase<S, Ix1>,
        energy: &Array1<f64>,
    ) -> Result<SurfaceSpectrum<Array1<f64>>> {
        if energy.is_empty() || energy.iter().any(|e| !e.is_finite()) {
            return Err(surface_error("energy", "grid must be nonempty and finite"));
        }
        let (ham, hop) = self.principal_layer(kvec)?;
        let mut left = Array1::zeros(energy.len());
        let mut right = Array1::zeros(energy.len());
        let mut bulk = Array1::zeros(energy.len());
        for (i, &e) in energy.iter().enumerate() {
            let point = decimate(&ham, &hop, e, self.eta, 1e-6)?;
            left[i] = point.left;
            right[i] = point.right;
            bulk[i] = point.bulk;
        }
        Ok(SurfaceSpectrum { left, right, bulk })
    }

    /// Evaluate a sampled [`KPath`] or any matrix of surface momenta.
    ///
    /// Each density has shape `(kvec.nrows(), energy.len())`. Rows use the
    /// same `1e-6` threshold and 10-step cap as [`Self::spectrum_on`], without
    /// a convergence guarantee. Netlib evaluates momenta serially.
    pub fn spectrum(
        &self,
        kvec: &Array2<f64>,
        energy: &EnergyGrid,
    ) -> Result<SurfaceSpectrum<Array2<f64>>> {
        let n_energy = energy.len();
        self.validate()?;
        if kvec.nrows() == 0 || kvec.ncols() != self.dim_r || kvec.iter().any(|x| !x.is_finite()) {
            return Err(surface_error(
                "kvec",
                "path must be nonempty, finite and have dim_r columns",
            ));
        }
        kvec.nrows()
            .checked_mul(n_energy)
            .and_then(|n| n.checked_mul(size_of::<f64>()))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| surface_error("grid", "array size overflows"))?;
        let results = surface_rows(kvec, |k| self.spectrum_on(&k, energy));
        let mut left = Array2::zeros((kvec.nrows(), n_energy));
        let mut right = left.clone();
        let mut bulk = left.clone();
        for (i, result) in results.into_iter().enumerate() {
            let row = result?;
            left.row_mut(i).assign(&row.left);
            right.row_mut(i).assign(&row.right);
            bulk.row_mut(i).assign(&row.bulk);
        }
        Ok(SurfaceSpectrum { left, right, bulk })
    }

    /// Write `arc.dat` and left/right/bulk PDFs for a two-dimensional surface.
    ///
    /// The data file uses Cartesian reciprocal coordinates (including `2π`);
    /// image axes use fractional pixel centers from `0` through `(n-1)/n`.
    /// Both axes require at least two samples. Spectral densities are unscaled
    /// and use [`Self::spectrum_at`]'s 10-step cap (no convergence guarantee).
    /// Invalid input, file errors and gnuplot failures are returned to the caller.
    pub fn show_arc_state(&self, name: &str, mesh: &KMesh<2>, energy: f64) -> Result<()> {
        self.validate()?;
        if name.is_empty() {
            return Err(surface_error("name", "an output directory is required"));
        }
        if self.dim_r != 2 {
            return Err(TbError::InvalidDimension {
                dim: self.dim_r,
                supported: vec![2],
            });
        }
        if !energy.is_finite() {
            return Err(surface_error("energy", "must be finite"));
        }
        let kmesh = mesh.shape();
        if kmesh.iter().any(|&n| n < 2) {
            return Err(surface_error(
                "mesh",
                "an arc image needs at least two samples per axis",
            ));
        }
        let kvec = mesh.points();
        let reciprocal = 2.0 * PI * self.lat.inv()?.reversed_axes();
        let kvec_real = kvec.dot(&reciprocal);
        if kvec_real.iter().any(|x| !x.is_finite()) {
            return Err(surface_error(
                "coordinates",
                "reciprocal coordinates must be finite",
            ));
        }
        let results = surface_rows(kvec, |k| self.spectrum_at(&k, energy));
        let mut left = Array2::zeros((kmesh[0], kmesh[1]));
        let mut right = left.clone();
        let mut bulk = left.clone();
        for (i, result) in results.into_iter().enumerate() {
            let point = result?;
            let index = [i / kmesh[1], i % kmesh[1]];
            left[index] = point.left;
            right[index] = point.right;
            bulk[index] = point.bulk;
        }
        create_dir_all(name)?;
        let mut writer = BufWriter::new(File::create(format!("{name}/arc.dat"))?);
        writeln!(writer, "# nk1, nk2, N_L, N_R, N_B")?;
        for (i, k) in kvec_real.rows().into_iter().enumerate() {
            let index = [i / kmesh[1], i % kmesh[1]];
            writeln!(
                writer,
                "{}    {}    {}    {}    {}",
                k[0], k[1], left[index], right[index], bulk[index]
            )?;
        }
        writer.flush()?;
        for (suffix, data) in [("l", &left), ("r", &right), ("b", &bulk)] {
            let mut figure = arc_figure(data, mesh);
            figure.set_terminal("pdfcairo", &format!("surf_state_{suffix}.pdf"));
            render(&figure, Command::new("gnuplot").current_dir(name))?;
        }
        Ok(())
    }

    /// Write path spectra (`dos.surf_l`, `dos.surf_r`, `dos.surf_bulk`) and PDFs.
    ///
    /// Each positive density is log-normalized independently to `[-10, 10]`;
    /// constant positive data maps to zero. Data files contain this same color
    /// scale. Each segment uses its actual path distances (without `2π`),
    /// even when sample spacing changes at a node. All three data files are
    /// written before rendering. The spectra use [`Self::spectrum`]'s 10-step
    /// cap without a convergence guarantee. Invalid input, nonpositive densities,
    /// file and gnuplot errors propagate.
    pub fn show_surf_state(
        &self,
        name: &str,
        path: &KPath,
        label: &[&str],
        energy: &EnergyGrid,
    ) -> Result<()> {
        validate_labels(path, label)?;
        if name.is_empty() {
            return Err(surface_error("name", "an output directory is required"));
        }
        if path.distance.windows(2).into_iter().any(|d| d[0] >= d[1]) {
            return Err(surface_error(
                "path",
                "a heatmap needs increasing path distances",
            ));
        }
        if energy.len() < 2 || energy.windows(2).into_iter().any(|e| e[0] >= e[1]) {
            return Err(surface_error(
                "energy",
                "a heatmap needs at least two increasing energies",
            ));
        }
        let SurfaceSpectrum { left, right, bulk } = self.spectrum(path, energy)?;
        // Validate all three datasets before creating any output.
        let surfaces = [
            ("l", "l", log_normalize(&left)?),
            ("r", "r", log_normalize(&right)?),
            ("bulk", "b", log_normalize(&bulk)?),
        ];
        create_dir_all(name)?;
        for (data_suffix, _, data) in &surfaces {
            let mut writer =
                BufWriter::new(File::create(format!("{name}/dos.surf_{data_suffix}"))?);
            for (i, &distance) in path.distance.iter().enumerate() {
                for (j, &e) in energy.iter().enumerate() {
                    writeln!(writer, "{distance}    {e}    {}", data[[i, j]])?;
                }
                writeln!(writer)?;
            }
            writer.flush()?;
        }
        for (_, pdf_suffix, data) in surfaces {
            let mut figure = path_figure(&data, path, label, energy);
            figure.set_terminal("pdfcairo", &format!("surf_state_{pdf_suffix}.pdf"));
            render(&figure, Command::new("gnuplot").current_dir(name))?;
        }
        Ok(())
    }
}

// Netlib must not run the inversions concurrently. In either case collect
// rows in input order so the first reported error is schedule-independent.
fn surface_rows<'a, T: Send>(
    points: &'a Array2<f64>,
    evaluate: impl Fn(ArrayView1<'a, f64>) -> T + Send + Sync,
) -> Vec<T> {
    let rows = points.axis_iter(Axis(0));
    if PARALLEL_LINALG {
        rows.into_par_iter().map(evaluate).collect()
    } else {
        rows.map(evaluate).collect()
    }
}

fn surface_error(parameter: &'static str, message: &str) -> TbError {
    TbError::InvalidSurfaceParameter {
        parameter,
        message: message.into(),
    }
}

// The scalar and vector APIs intentionally retain their distinct stopping thresholds.
fn decimate(
    ham: &Array2<Complex<f64>>,
    hop: &Array2<Complex<f64>>,
    energy: f64,
    eta: f64,
    tolerance: f64,
) -> Result<SurfaceSpectrum<f64>> {
    let epsilon = Complex::new(energy, eta) * Array2::<Complex<f64>>::eye(ham.nrows());
    let mut bulk = ham.clone();
    let mut left = ham.clone();
    let mut right = ham.clone();
    let mut alpha = hop.clone();
    let mut beta = conjugate(hop);
    for _ in 0..10 {
        let g = (&epsilon - &bulk).inv()?;
        let ag = alpha.dot(&g);
        let bg = beta.dot(&g);
        let agb = ag.dot(&beta);
        let bga = bg.dot(&alpha);
        bulk += &agb;
        bulk += &bga;
        left += &agb;
        right += &bga;
        alpha = ag.dot(&alpha);
        beta = bg.dot(&beta);
        if alpha.iter().map(|z| z.norm()).sum::<f64>() < tolerance {
            break;
        }
    }
    let density = |block: Array2<Complex<f64>>| -> Result<f64> {
        let rho = -(&epsilon - block).inv()?.into_diag().sum().im / PI;
        if !rho.is_finite() {
            return Err(surface_error(
                "density",
                "decimation produced a nonfinite spectral density",
            ));
        }
        Ok(rho)
    };
    Ok(SurfaceSpectrum {
        right: density(right)?,
        left: density(left)?,
        bulk: density(bulk)?,
    })
}

fn log_normalize(data: &Array2<f64>) -> Result<Array2<f64>> {
    if data.is_empty() || data.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return Err(surface_error(
            "density",
            "log normalization requires finite positive densities",
        ));
    }
    let mut logarithms = data.mapv(f64::ln);
    let min = logarithms.iter().copied().fold(f64::INFINITY, f64::min);
    let max = logarithms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if min == max {
        logarithms.fill(0.0);
    } else {
        logarithms.mapv_inplace(|x| (x - min) / (max - min) * 20.0 - 10.0);
    }
    Ok(logarithms)
}

fn surface_axes(figure: &mut Figure) -> &mut gnuplot::Axes2D {
    let axes = figure.axes2d();
    axes.set_palette(Custom(&[
        (-1.0, 0.0, 0.0, 0.0),
        (-0.9, 65.0 / 255.0, 9.0 / 255.0, 103.0 / 255.0),
        (0.0, 147.0 / 255.0, 37.0 / 255.0, 103.0 / 255.0),
        (0.2, 220.0 / 255.0, 80.0 / 255.0, 57.0 / 255.0),
        (1.0, 252.0 / 255.0, 254.0 / 255.0, 164.0 / 255.0),
    ]));
    axes.set_aspect_ratio(Fix(1.0));
    axes.set_y_ticks(Some((Auto, 0)), &[], &[Font("Times New Roman", 24.0)]);
    axes
}

fn arc_figure(data: &Array2<f64>, mesh: &KMesh<2>) -> Figure {
    let mut figure = Figure::new();
    let axes = surface_axes(&mut figure);
    // gnuplot takes first/last pixel centers, not the edges of the cell.
    let last = mesh.row(mesh.nrows() - 1);
    axes.set_x_range(Fix(0.0), Fix(last[0]));
    axes.set_y_range(Fix(0.0), Fix(last[1]));
    axes.set_x_ticks(Some((Auto, 0)), &[], &[Font("Times New Roman", 24.0)]);
    // Model grids are (x, y), whereas gnuplot consumes rows of fixed y.
    axes.image(
        data.t().iter(),
        data.ncols(),
        data.nrows(),
        Some((0.0, 0.0, last[0], last[1])),
        &[],
    );
    figure
}

fn path_figure(data: &Array2<f64>, path: &KPath, labels: &[&str], energy: &EnergyGrid) -> Figure {
    let mut figure = Figure::new();
    let axes = surface_axes(&mut figure);
    let min = energy[0];
    let max = energy[energy.len() - 1];
    let x = &path.distance;
    axes.set_x_range(Fix(x[0]), Fix(x[x.len() - 1]));
    axes.set_y_range(Fix(min), Fix(max));
    axes.set_x_ticks_custom(
        path.nodes
            .iter()
            .zip(labels)
            .map(|(&x, &label)| Major(x, Fix(label))),
        &[],
        &[Font("Times New Roman", 24.0)],
    );
    axes.set_cb_range(Fix(-10.0), Fix(10.0));
    axes.set_cb_ticks_custom(
        [
            Major(-10.0, Fix("low")),
            Major(0.0, Fix("0")),
            Major(10.0, Fix("high")),
        ],
        &[],
        &[Font("Times New Roman", 24.0)],
    );
    // Each interval gets two half-width pixels, one for each endpoint.
    // This clips every segment to its nodes, so a wide pixel cannot paint
    // over a short leg or the next segment even on a very uneven path.
    for segment in path.node_indices.windows(2) {
        let (i, j) = (segment[0], segment[1]);
        let count = 2 * (j - i);
        let inset = (x[j] - x[i]) / (2.0 * count as f64);
        let pixels = data
            .columns()
            .into_iter()
            .flat_map(|column| (0..count).map(move |p| column[i + p.div_ceil(2)]));
        axes.image(
            pixels,
            data.ncols(),
            count,
            Some((x[i] + inset, min, x[j] - inset, max)),
            &[],
        );
    }
    figure
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plotting_drains_large_diagnostics_while_writing_large_images() {
        let figure = arc_figure(&Array2::ones((200, 200)), &KMesh::new([200, 200]).unwrap());
        let error = render(
            &figure,
            Command::new("sh").args(["-c", "head -c 131072 /dev/zero >&2; cat >/dev/null; exit 1"]),
        )
        .unwrap_err();
        assert!(matches!(error, TbError::Other(message) if message.contains("gnuplot exited")));
    }

    fn asymmetric_surface() -> SurfGreen {
        let mut model =
            Model::<false, 2>::new(Array2::eye(2), array![[0.0, 0.0], [0.0, 0.0]], None).unwrap();
        model.set_hop(0.4, 0, 0, &array![0, 0], None).unwrap();
        model.set_hop(-0.7, 1, 1, &array![0, 0], None).unwrap();
        model
            .set_hop(Complex::new(0.6, 0.2), 0, 1, &array![1, 0], None)
            .unwrap();
        SurfGreen::from_model(&model, 0, 0.05, None).unwrap()
    }

    #[test]
    fn point_grid_and_path_preserve_surface_order() {
        let surface = asymmetric_surface();
        let energies = EnergyGrid::new(-0.5, 0.5, 3).unwrap();
        let k = array![0.27];
        let row = surface.spectrum_on(&k, &energies).unwrap();
        let path = surface.kpath(&array![[0.27], [0.61]], 2).unwrap();
        let map = surface.spectrum(&path, &energies).unwrap();
        assert_eq!(map.left.dim(), (2, 3));
        assert!((row.right[1] - row.left[1]).abs() > 0.01);
        for (i, &energy) in energies.iter().enumerate() {
            // This model consists of independent inter-layer dimers. The left
            // edge leaves orbital 1 dangling, and the right leaves orbital 0.
            // This is an analytic oracle independent of the decimation loop.
            let z = Complex::new(energy, surface.eta);
            let determinant = (z - 0.4) * (z + 0.7) - 0.4;
            let expected_left = -((z + 0.7) / determinant + 1.0 / (z + 0.7)).im / PI;
            let expected_right = -(1.0 / (z - 0.4) + (z - 0.4) / determinant).im / PI;
            let expected_bulk = -((2.0 * z + 0.3) / determinant).im / PI;
            let point = surface.spectrum_at(&k, energy).unwrap();
            for (actual, expected) in [
                (point.right, expected_right),
                (point.left, expected_left),
                (point.bulk, expected_bulk),
                (row.right[i], expected_right),
                (row.left[i], expected_left),
                (row.bulk[i], expected_bulk),
                (map.right[[0, i]], expected_right),
                (map.left[[0, i]], expected_left),
                (map.bulk[[0, i]], expected_bulk),
            ] {
                assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
            }
        }
        assert_eq!(map.left.row(0), map.left.row(1));
        assert_eq!(map.right.row(0), map.right.row(1));
        let repeated = surface.spectrum_on(&k, &array![0.5, -0.5, 0.5]).unwrap();
        assert_eq!(repeated.left, array![row.left[2], row.left[0], row.left[2]]);
    }

    #[test]
    fn scalar_and_vector_keep_distinct_decimation_thresholds() {
        let mut model = Model::<false, 2>::new(Array2::eye(2), array![[0.0, 0.0]], None).unwrap();
        let t = 5e-5;
        let eta = 0.01;
        model.set_hop(t, 0, 0, &array![1, 0], None).unwrap();
        let surface = SurfGreen::from_model(&model, 0, eta, None).unwrap();
        let energy = EnergyGrid::new(0.0, 0.0, 1).unwrap();
        let point = surface.spectrum_at(&array![0.0], 0.0).unwrap();
        let row = surface.spectrum_on(&array![0.0], &energy).unwrap();
        let map = surface.spectrum(&array![[0.0]], &energy).unwrap();
        // At z=iη, the first residual coupling -iδ is between the two
        // thresholds. Only the scalar call includes the second correction.
        let delta = t * t / eta;
        let second = delta * delta / (eta + 2.0 * delta);
        assert!((row.left[0] - 1.0 / (PI * (eta + delta))).abs() < 1e-12);
        assert!((point.left - 1.0 / (PI * (eta + delta - second))).abs() < 1e-12);
        assert_eq!(row.left[0], map.left[[0, 0]]);
    }

    #[test]
    fn surface_inputs_and_inversion_failures_are_errors() {
        let mut surface = asymmetric_surface();
        assert!(surface.principal_layer(&array![0.0, 0.0]).is_err());
        assert!(surface.principal_layer(&array![f64::NAN]).is_err());
        assert!(surface.spectrum_at(&array![0.0], f64::INFINITY).is_err());
        assert!(surface.spectrum_on(&array![0.0], &array![]).is_err());
        assert!(
            surface
                .spectrum_on(&array![0.0], &array![f64::NAN])
                .is_err()
        );
        for (min, max, count) in [
            (1.0, 0.0, 2),
            (0.0, 1.0, 0),
            (0.0, f64::INFINITY, 2),
            (0.0, 1.0, usize::MAX),
        ] {
            assert!(EnergyGrid::new(min, max, count).is_err());
        }
        let grid = EnergyGrid::new(0.0, 0.0, 1).unwrap();
        for invalid in [
            Array2::zeros((0, 1)),
            array![[0.0, 0.0]],
            array![[0.0], [f64::NAN]],
        ] {
            assert!(surface.spectrum(&invalid, &grid).is_err());
        }
        surface.eta = 0.0;
        assert!(surface.spectrum_at(&array![0.0], 0.0).is_err());
        surface.eta = 0.05;
        surface.ham_bulk.fill(Complex::new(0.0, 0.0));
        surface.ham_bulk[[0, 0, 0]] = Complex::new(0.0, surface.eta);
        surface.ham_hop.fill(Complex::new(0.0, 0.0));
        assert!(matches!(
            surface.spectrum_at(&array![0.0], 0.0),
            Err(TbError::Linalg(_))
        ));
        assert!(matches!(
            surface.spectrum_on(&array![0.0], &array![0.0]),
            Err(TbError::Linalg(_))
        ));
        assert!(matches!(
            surface.spectrum(&array![[0.0]], &grid),
            Err(TbError::Linalg(_))
        ));
        surface.orb = Array2::zeros((1, 1));
        assert!(surface.principal_layer(&array![0.0]).is_err());
    }

    #[test]
    fn isolated_layers_and_constructor_validation() {
        let model = Model::<false, 2>::new(Array2::eye(2), array![[0.0, 0.0]], None).unwrap();
        let surface = SurfGreen::from_model(&model, 0, 0.2, None).unwrap();
        let SurfaceSpectrum { left, right, bulk } = surface.spectrum_at(&array![0.0], 0.0).unwrap();
        assert!((bulk - 1.0 / (PI * 0.2)).abs() < 1e-12);
        assert_eq!(right, left);
        assert_eq!(left, bulk);
        for eta in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            assert!(SurfGreen::from_model(&model, 0, eta, None).is_err());
        }
        assert!(SurfGreen::from_model(&model, 0, 0.2, Some(0)).is_err());
    }

    #[test]
    fn log_normalization_rejects_invalid_data_and_centers_constants() {
        assert_eq!(
            log_normalize(&array![[2.0, 2.0]]).unwrap(),
            array![[0.0, 0.0]]
        );
        assert_eq!(
            log_normalize(&array![[1.0, 10.0, 100.0]]).unwrap(),
            array![[-10.0, 0.0, 10.0]]
        );
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(log_normalize(&array![[value]]).is_err());
        }
        assert!(log_normalize(&Array2::zeros((0, 0))).is_err());
        assert!(
            log_normalize(&array![[f64::from_bits(1), f64::MAX]])
                .unwrap()
                .iter()
                .all(|x| x.is_finite())
        );
    }

    #[test]
    fn nonsquare_arc_preserves_x_y_order_and_fractional_pixel_centers() {
        let data = array![[11.0, 12.0, 13.0], [21.0, 22.0, 23.0]];
        let figure = arc_figure(&data, &KMesh::new([2, 3]).unwrap());
        let mut script = Vec::new();
        figure.echo(&mut script);
        let text = String::from_utf8_lossy(&script);
        assert!(text.contains("array=(2,3)"));
        assert!(text.contains("set xrange [0.000000000000e0:5.000000000000e-1]"));
        assert!(text.contains("set yrange [0.000000000000e0:6.666666666667e-1]"));
        assert!(text.contains("dx=5.000000000000e-1 dy=3.333333333333e-1"));
        let expected: Vec<u8> = [11.0_f64, 21.0, 12.0, 22.0, 13.0, 23.0]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect();
        assert!(
            script
                .windows(expected.len())
                .any(|bytes| bytes == expected)
        );
    }

    #[test]
    fn path_images_and_ticks_follow_nonuniform_node_distances() {
        let path = asymmetric_surface()
            .kpath(&array![[0.0], [0.0625], [0.8125]], 5)
            .unwrap();
        let energy = EnergyGrid::new(-1.0, 1.0, 2).unwrap();
        let data = array![[1., 2.], [3., 4.], [5., 6.], [7., 8.], [9., 10.]];
        let figure = path_figure(&data, &path, &["G", "X", "M"], &energy);
        let mut script = Vec::new();
        figure.echo(&mut script);
        let text = String::from_utf8_lossy(&script);
        assert_eq!(text.matches(" with image").count(), 2);
        assert!(text.contains("\"X\" 6.250000000000e-2 0"));
        assert!(text.contains("set cbrange [-1.000000000000e1:1.000000000000e1]"));
        // G–X spans one interval of width 1/16 and X–M three of width 1/4.
        assert!(text.contains("origin=(1.562500000000e-2,-1.000000000000e0) dx=3.125000000000e-2"));
        assert!(text.contains("origin=(1.250000000000e-1,-1.000000000000e0) dx=1.250000000000e-1"));
        // Interior columns appear twice and the node is shared by both legs.
        let expected: Vec<u8> = [
            1.0_f64, 3., 2., 4., 3., 5., 5., 7., 7., 9., 4., 6., 6., 8., 8., 10.,
        ]
        .into_iter()
        .flat_map(f64::to_le_bytes)
        .collect();
        assert!(script.windows(expected.len()).any(|b| b == expected));
    }

    #[test]
    fn path_image_pixels_do_not_extend_across_short_legs() {
        let path = asymmetric_surface()
            .kpath(&array![[0.], [0.5], [0.5625], [0.9375]], 4)
            .unwrap();
        let energy = EnergyGrid::new(-1., 1., 2).unwrap();
        let figure = path_figure(
            &Array2::zeros((4, 2)),
            &path,
            &["A", "B", "C", "D"],
            &energy,
        );
        let mut script = Vec::new();
        figure.echo(&mut script);
        let text = String::from_utf8_lossy(&script);
        assert_eq!(text.matches("array=(2,2)").count(), 3);
        // Each image spans exactly [origin - dx/2, origin + 3dx/2].
        assert!(text.contains("origin=(1.250000000000e-1,-1.000000000000e0) dx=2.500000000000e-1"));
        assert!(text.contains("origin=(5.156250000000e-1,-1.000000000000e0) dx=3.125000000000e-2"));
        assert!(text.contains("origin=(6.562500000000e-1,-1.000000000000e0) dx=1.875000000000e-1"));
    }

    #[test]
    fn plotting_validates_before_files_and_propagates_io_errors() {
        let surface = asymmetric_surface();
        let path =
            std::env::temp_dir().join(format!("rustb-surface-errors-{}", std::process::id()));
        let name = path.to_str().unwrap();
        let kpath = surface.kpath(&array![[0.0], [1.0]], 4).unwrap();
        let energy = EnergyGrid::new(-1.0, 1.0, 2).unwrap();
        assert!(
            surface
                .show_surf_state(name, &kpath, &["G"], &energy)
                .is_err()
        );
        let fixed = EnergyGrid::new(0.0, 0.0, 2).unwrap();
        assert!(
            surface
                .show_surf_state(name, &kpath, &["G", "G"], &fixed)
                .is_err()
        );
        let mut malformed = kpath.clone();
        malformed.distance = array![];
        assert!(
            surface
                .show_surf_state(name, &malformed, &["G", "G"], &energy)
                .is_err()
        );
        let mut invalid_density = surface.clone();
        invalid_density.ham_hop.fill(Complex::new(0.0, 0.0));
        invalid_density.ham_bulk.fill(Complex::new(0.0, 0.0));
        for band in 0..invalid_density.nsta {
            invalid_density.ham_bulk[[0, band, band]] =
                Complex::new(0.0, 2.0 * invalid_density.eta);
        }
        assert!(
            invalid_density
                .show_surf_state(name, &kpath, &["G", "G"], &energy)
                .is_err()
        );
        assert!(!path.exists());
        File::create(&path).unwrap();
        assert!(matches!(
            surface.show_surf_state(name, &kpath, &["G", "G"], &energy),
            Err(TbError::Io(_))
        ));
        let surface2d = surface_for_k_path();
        for shape in [[1, 2], [3, 1]] {
            assert!(matches!(
                surface2d.show_arc_state(name, &KMesh::new(shape).unwrap(), 0.0),
                Err(TbError::InvalidSurfaceParameter {
                    parameter: "mesh",
                    ..
                })
            ));
        }
        let mesh = KMesh::new([2, 3]).unwrap();
        assert!(matches!(
            surface2d.show_arc_state(name, &mesh, 0.0),
            Err(TbError::Io(_))
        ));
        assert!(matches!(
            surface.show_arc_state(name, &mesh, 0.0),
            Err(TbError::InvalidDimension { .. })
        ));
        assert!(KMesh::new([2, 0]).is_err());
        std::fs::remove_file(&path).unwrap();
        // Block the third data file. Both prior tables must be complete
        // before any attempt to launch gnuplot, with round-trip precision.
        create_dir_all(path.join("dos.surf_bulk")).unwrap();
        let energy = EnergyGrid::new(-1.0e-8, 1.0, 3).unwrap();
        assert!(matches!(
            surface.show_surf_state(name, &kpath, &["G", "G"], &energy),
            Err(TbError::Io(_))
        ));
        assert!(!path.join("surf_state_l.pdf").exists());
        let spectrum = surface.spectrum(&kpath, &energy).unwrap();
        for (suffix, data) in [("l", spectrum.left), ("r", spectrum.right)] {
            let table = std::fs::read_to_string(path.join(format!("dos.surf_{suffix}"))).unwrap();
            let mut fields = table.split_whitespace().map(|s| s.parse::<f64>().unwrap());
            for ((i, j), &value) in log_normalize(&data).unwrap().indexed_iter() {
                assert_eq!(fields.next(), Some(kpath.distance[i]));
                assert_eq!(fields.next(), Some(energy[j]));
                assert_eq!(fields.next(), Some(value));
            }
            assert_eq!(fields.next(), None);
        }
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn plotting_reports_spawn_and_exit_errors() {
        let figure = arc_figure(
            &array![[1.0, 2.0], [3.0, 4.0]],
            &KMesh::new([2, 2]).unwrap(),
        );
        assert!(matches!(
            render(&figure, &mut Command::new("/missing/rustb-gnuplot")),
            Err(TbError::Io(_))
        ));
        let error = render(
            &figure,
            Command::new("sh")
                .arg("-c")
                .arg("cat >/dev/null; echo deliberate-plot-error >&2; exit 7"),
        )
        .unwrap_err();
        assert!(error.to_string().contains("deliberate-plot-error"));
    }

    fn surface_for_k_path() -> SurfGreen {
        let mut model = Model::<false, 3>::new(
            array![[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 2.0]],
            array![[0.0, 0.0, 0.0]],
            None,
        )
        .unwrap();
        model.set_hop(1.0, 0, 0, &array![0, 0, 1], None).unwrap();
        SurfGreen::from_model(&model, 2, 1e-3, None).unwrap()
    }

    #[test]
    fn k_path_retains_short_first_and_last_segments() {
        let surface = surface_for_k_path();
        let path = array![
            [0.25, 0.25],
            [0.250000001, 0.250000001],
            [1.0, 1.0],
            [1.000000001, 1.000000001]
        ];
        for nk in [4, 11] {
            let KPath {
                points,
                distance: distances,
                nodes,
                ..
            } = surface.kpath(&path, nk).unwrap();
            assert_eq!(points.dim(), (nk, 2));
            assert!(points.iter().chain(distances.iter()).all(|x| x.is_finite()));
            assert!(distances.windows(2).into_iter().all(|w| w[1] > w[0]));
            assert_eq!(points.row(0), path.row(0));
            assert_eq!(points.row(nk - 1), path.row(3));
            for (i, node) in path.rows().into_iter().enumerate() {
                let index = points.rows().into_iter().position(|p| p == node).unwrap();
                assert_eq!(distances[index], nodes[i]);
                // Along (t, t), this surface's reciprocal metric gives |dt|.
                assert!((nodes[i] - (node[0] - 0.25)).abs() < 1e-14);
            }
            if nk == 4 {
                assert_eq!(points, path);
            }
        }
    }

    #[test]
    fn k_path_uses_reduced_lattice_metric_and_rounded_node_allocation() {
        let surface = surface_for_k_path();
        assert_eq!(surface.lat, array![[1.0, 0.0], [1.0, 1.0]]);
        // (lat * lat^T)^-1 = [[2, -1], [-1, 1]], without a 2*pi factor.
        // The two segment lengths are 1 and 2. Five intervals put the middle
        // node at round(5/3) = 2, then split the second segment in thirds.
        let path = array![[0.0, 0.0], [1.0, 1.0], [1.0, 3.0]];
        let KPath {
            points,
            distance: distances,
            nodes,
            ..
        } = surface.kpath(&path, 6).unwrap();
        let expected_points = array![
            [0.0, 0.0],
            [0.5, 0.5],
            [1.0, 1.0],
            [1.0, 5.0 / 3.0],
            [1.0, 7.0 / 3.0],
            [1.0, 3.0]
        ];
        let expected_distances = array![0.0, 0.5, 1.0, 5.0 / 3.0, 7.0 / 3.0, 3.0];
        assert_eq!(points.dim(), expected_points.dim());
        assert_eq!(distances.len(), expected_distances.len());
        assert_eq!(nodes.len(), 3);
        for (actual, expected) in points.iter().zip(expected_points.iter()) {
            assert!((actual - expected).abs() < 1e-14);
        }
        for (actual, expected) in distances.iter().zip(expected_distances.iter()) {
            assert!((actual - expected).abs() < 1e-14);
        }
        for (actual, expected) in nodes.iter().zip([0.0, 1.0, 3.0]) {
            assert!((actual - expected).abs() < 1e-14);
        }
    }

    #[test]
    fn k_path_rejects_empty_single_repeated_and_nonfinite_nodes() {
        let surface = surface_for_k_path();
        for path in [
            Array2::zeros((0, 2)),
            array![[0.0, 0.0]],
            array![[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]],
            array![[0.0, 0.0], [f64::NAN, 1.0]],
            array![[0.0, 0.0], [1.0, f64::INFINITY]],
            array![[0.0, 0.0], [f64::NEG_INFINITY, 1.0]],
        ] {
            assert!(surface.kpath(&path, 5).is_err(), "path: {path:?}");
        }
    }

    #[test]
    fn k_path_rejects_undersampling() {
        let surface = surface_for_k_path();
        let path = array![[0.0, 0.0], [1.0, 1.0], [1.0, 3.0]];
        for nk in [0, 1, 2] {
            assert!(surface.kpath(&path, nk).is_err(), "nk: {nk}");
        }
    }

    #[test]
    fn k_path_rejects_singular_mutated_lattice() {
        let mut surface = surface_for_k_path();
        surface.lat = array![[1.0, 1.0], [2.0, 2.0]];
        assert!(matches!(
            surface.kpath(&array![[0.0, 0.0], [1.0, 1.0]], 3),
            Err(TbError::Linalg(_))
        ));
    }

    #[test]
    fn k_path_rejects_nonfinite_and_malformed_mutated_lattice() {
        let mut surface = surface_for_k_path();
        let path = array![[0.0, 0.0], [1.0, 1.0]];
        for lat in [
            array![[f64::NAN, 0.0], [0.0, 1.0]],
            array![[1.0, 0.0], [0.0, f64::INFINITY]],
            array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            Array2::eye(3),
        ] {
            surface.lat = lat;
            assert!(surface.kpath(&path, 3).is_err(), "lat: {:?}", surface.lat);
        }
    }
}
