//! Real-space electronic Floquet utilities.
//!
//! A commensurate uniform drive dresses hopping blocks stored in [`Model::ham`]
//! and [`Model::hamR`]. Models without a position matrix use Peierls phases;
//! models with one retain the full projected position operator to all field orders.
//!
//! # Fourier and forward-time convention
//!
//! With `H^(q) = <exp(+iq Omega t) H(t)>`, the inverse is
//! `H(t) = sum_q H^(q) exp(-iq Omega t)`. In the periodic basis
//! `exp(+in Omega t)`, `H(t) - i hbar d/dt` has blocks `H^(m-n) + n W`.
//! Earlier code combined `H^(n-m)` with `+n W` and therefore described `H(-t)`.
//! The Sambe assembly and first-order van Vleck/linear-q terms are migrated
//! together; Peierls phases and Fourier coefficients are unchanged.
//! A forward-time propagator regression, not a spatial k mirror or an unsigned
//! gap comparison, fixes this physical time direction.
//!
//! # Physical scope
//!
//! This module couples a periodic tight-binding model to a classical, spatially
//! uniform light field. The drive must be commensurate with one base frequency
//! `omega0_ev`; arbitrary mixtures of integer harmonics are supported.
//!
//! For a uniform field, let $X_d$ be diagonal in the localized orbital centres,
//! including lattice translations. Transform the projected length-gauge
//! Hamiltonian $H_L=H+\hbar\dot a\cdot X$ with $U=\exp(i a\cdot X_d)$.
//! The derivative term cancels the diagonal field coupling, leaving the exact
//! link Hamiltonian $e^{-i a\cdot d}(H+\hbar\dot a\cdot(X-X_d))$ in the
//! Wannier subspace. This retains every input position block with no field
//! Taylor expansion and no commutativity assumption on $X$. For
//! [`crate::NoRMatrix`] the remainder vanishes, giving plain Peierls coupling.
//! Finite Sambe truncates only the photon sector; the separate van Vleck solver
//! truncates in inverse frequency and in its outer harmonic window.
//! Nonzero `q` with [`crate::HasRMatrix`] is not implemented.
//!
//! Output models carry undressed input position blocks, with zero blocks on
//! generated rows. Sambe replicates the input operator on the photon diagonal.
//!
//! # Real-space hopping convention
//!
//! Rustb stores hopping blocks as
//!
//! ```math
//! t_{ij}(\mathbf R) = \langle i,\mathbf 0|\hat H|j,\mathbf R\rangle .
//! ```
//!
//! where `hamR[a]` is the integer lattice vector `R` and `ham[a,i,j]` is the
//! corresponding matrix element.  The real-space link vector used by the Peierls
//! phase is
//!
//! ```math
//! \mathbf d_{ij\mathbf R} =
//! \bigl(\mathbf R+\boldsymbol\tau_j-\boldsymbol\tau_i\bigr)L .
//! ```
//!
//! Here `orb` stores one fractional centre `tau` per basis state, and `lat` is
//! the real-space lattice matrix used with row-vector fractional coordinates:
//! `cart = frac.dot(lat)`. Spinful centres are spin-major and may differ between
//! paired up/down states; every link, including spin flips, uses its own endpoints.
//!
//! # Light-field convention
//!
//! The drive is represented by
//!
//! ```math
//! \mathbf a(t) = \frac{e}{\hbar}\mathbf A(t),
//! ```
//!
//! so `LightMode::a_complex` has units of inverse length, matching the length
//! unit of `lat`.  For one mode with harmonic `l`, the stored complex amplitude
//! means
//!
//! ```math
//! \mathbf a_l(t) =
//! \operatorname{Re}\left[
//! \mathbf a_l e^{-i l\Omega_0 t}
//! \right].
//! ```
//!
//! Multiple [`LightMode`] values are added before exponentiating:
//!
//! ```math
//! \mathbf a(t) =
//! \operatorname{Re}\sum_\alpha
//! \mathbf a_\alpha e^{-i l_\alpha\Omega_0 t}.
//! ```
//!
//! This representation covers linear, circular, elliptical, and mixed-harmonic
//! polarization without hard-coded special cases.
//!
//! # Peierls phase and Fourier blocks
//!
//! Every hopping is dressed as
//!
//! ```math
//! t_{ij}(\mathbf R,t) =
//! t_{ij}(\mathbf R)
//! \exp\left[-i\,\mathbf a(t)\cdot\mathbf d_{ij\mathbf R}\right].
//! ```
//!
//! The Fourier coefficient of the Peierls phase is
//!
//! ```math
//! C_n(\mathbf d) =
//! \frac{1}{T}\int_0^T dt\,
//! e^{in\Omega_0 t}
//! \exp\left[-i\,\mathbf a(t)\cdot\mathbf d\right].
//! ```
//!
//! Both Floquet paths evaluate `C_n` with the same backend: the generalized
//! Bessel expansion per link, which is exact, needs no sampling count, and
//! handles arbitrary complex polarization and arbitrary commensurate harmonic
//! mixing.  Three shapes cover a general drive: one nonzero temporal harmonic
//! collapses to a single Bessel term per requested order; two carriers enumerate
//! the resonance sum directly, because the constraint `l₁m₁ + l₂m₂ = −n` leaves
//! one free index; and three or more fold one-mode convolutions.  Links beyond
//! the backend's exact range fall back to a per-link time-grid DFT.  The uniform-time-grid
//! reference the tests cross-validate against lives in the test-only
//! `crate::floquet_test` module, so no entry point depends on it.
//!
//! # Cost of one link
//!
//! With `R_α = |a_α·d|`, `N_mode` the number of drive modes, `K` the requested
//! harmonic range, `L_α` the temporal harmonic of mode `α`, and `M_α` the
//! adaptive order cutoff of mode `α` — at least `⌈R_α⌉ + cutoff_margin`, raised
//! until the two-sided Bessel tail `2·Σ_{m>M_α}|J_m|` fits a `1e-12/N_mode`
//! share, so `M_α ≈ R_α`:
//!
//! | Drive shape | Cost | Amplitude cap |
//! |---|---|---|
//! | one nonzero harmonic | `O(R + K)`: one ladder, then table lookups | `MAX_BESSEL_ARG_CLOSED_FORM` |
//! | two carriers | `O(K·(2·min(M₁,M₂)+1))`, no working window | `MAX_BESSEL_ARG_CLOSED_FORM`, and `MAX_BESSEL_ENUM_WORK` iterations |
//! | three or more carriers | `O(Σ_α(2M_α+1)·W)` with window `W = K + 2·Σ_α|L_α|M_α` | `MAX_BESSEL_ARG` per operand, `MAX_BESSEL_WINDOW` window |
//! | beyond a cap | per-link time-grid DFT, `O(N·(N_carrier + K))` — it projects the AC field onto the link, folds DC into one phase, and evaluates one complex exponential per coherent carrier (a distinct `|L|` with nonzero projected amplitude) and sample | `N ≤ FALLBACK_GRID_MAX`, else the call is refused |
//!
//! Every `M_α` sweep comes from one backward recurrence whose length is
//! `max(⌈R⌉, requested) + O(√R)`; the ladder evaluates no order in isolation,
//! so the whole `J_0..J_M` range and every truncation tail cost one sweep and
//! one suffix sum.
//!
//! Because the closed form is linear in `R` instead of in `R·K`, it reaches two
//! orders of magnitude further than the convolution.  Measured per link with the
//! photon cutoff `n_max = 2`, the removed single-k Sambe path took R = 128 → 15 µs,
//! R = 4000 → 72 µs and R = 16000 → 286 µs, against 2121 µs and 8357 µs for the
//! same links through the old Cartesian fallback grid. Those fallback timings
//! are historical, not a benchmark of the current projected-carrier sampler. Two
//! carriers cost 9-15 µs per link at R ≤ 400, where the fold they replace costs
//! ~0.9 ms; three or more carriers still fold, which is the remaining slow path.
//!
//! The reciprocal-space Fourier block is
//!
//! ```math
//! H^{(n)}_{ij}(\mathbf k) =
//! \sum_{\mathbf R}
//! t_{ij}(\mathbf R)\,
//! C_n(\mathbf d_{ij\mathbf R})\,
//! e^{i2\pi\mathbf k\cdot\mathbf R}.
//! ```
//!
//! `Gauge::Lattice` returns this block directly.  `Gauge::Atom` applies the
//! same orbital-position phase convention as [`Model::gen_ham`].
//!
//! # Sambe Hamiltonian
//!
//! With photon sectors `n,m` in `[-n_max, n_max]`, the Floquet-Sambe
//! Hamiltonian is
//!
//! ```math
//! \left[H_F(\mathbf k)\right]_{i n,j m} =
//! H^{(m-n)}_{ij}(\mathbf k)
//! +
//! nW\,\delta_{nm}\delta_{ij},\qquad W=\hbar\Omega_0.
//! ```
//!
//! The photon energy `W` is stored as `FloquetDrive::omega0_ev` in eV, so
//! the returned Floquet eigenvalues are also in eV.
//!
//! Build the real-space Sambe model with [`Floquet::floquet_model`], then use
//! [`crate::Solve::solve_band_onek`] or the ordinary batch solvers for unfolded
//! eigenvalues. Apply [`fold_quasienergy`] to fold them into the first Floquet zone
//! by
//!
//! ```math
//! \varepsilon_F =
//! \left(\varepsilon+\frac{W}{2}\right)\bmod W
//! -
//! \frac{W}{2}.
//! ```
//! The implementation compares distances after taking a signed remainder,
//! avoiding overflow in the equivalent expression `epsilon + W/2`.
//!
//! # Van Vleck effective model (high-frequency expansion)
//!
//! When the photon energy `W = hbar Omega_0` is large compared to the bandwidth, the photon-dressed bands
//! are well separated and the physics can be captured by a **same-size** static
//! model obtained through the van Vleck expansion:
//!
//! Writing $W=\hbar\Omega_0=$ `FloquetDrive::omega0_ev`, the expansion is
//!
//! ```math
//! H_{\mathrm{eff}}(\mathbf k) =
//! H^{(0)}(\mathbf k)
//! +
//! \sum_{n=1}^{n_{\max}}
//! \frac{[H^{(-n)}(\mathbf k), H^{(n)}(\mathbf k)]}{nW}
//! +
//! H_{\mathrm{eff}}^{(2)}(\mathbf k)
//! +O(W^{-3}).
//! ```
//!
//! This is the `order = 2` expansion. With `order = 3` the model also
//! retains the cubic van Vleck term, which is of order $W^{-3}$. See
//! [`Model::floquet_effective_model`] for the harmonic windows.
//!
//! The Fourier blocks `H^{(n)}(k)` follow the coupling selected by the input
//! model's position data type. Each commutator term
//! `[H^(-n), H^(n)]` captures a virtual photon-exchange process where the
//! system absorbs a photon of energy `n W` and immediately re-emits it,
//! staying in the same photon sector but acquiring an effective hopping
//! correction of order `1/W`.
//!
//! [`Model::floquet_effective_model`] uses a zero-aliasing spatial FFT to
//! assemble the full requested van Vleck polynomial from the driven Fourier
//! blocks, and returns its real-space model. The separate Sambe construction
//! uses the same blocks without an inverse-frequency expansion.
//!
//! # API overview
//!
//! Use [`Floquet::floquet_model`] when you want a reusable static tight-binding
//! model for band plotting, cuts, or other existing `Model` workflows. Construct
//! it once in real space, then use ordinary `Model` Hamiltonian and band solvers.
//!
//! | Type / method | Meaning |
//! |---------------|---------|
//! | [`LightMode`] | One harmonic component `(harmonic, a_complex)` |
//! | [`FloquetDrive`] | Base photon energy plus all light modes |
//! | [`FloquetTruncation`] | Photon cutoff `n_max` |
//! | [`IncidentBasis`] | 3D transverse basis from an incident direction |
//! | [`FloquetEffectiveOptions`] | Effective-model expansion order and harmonic cutoff |
//! | [`Floquet::floquet_model`] | Build an enlarged static Sambe tight-binding model |
//! | [`Model::floquet_effective_model`] | Build a same-size high-frequency effective model |
//! | [`Model::gen_ham`] / [`crate::Solve`] | Use the constructed model's ordinary Hamiltonian and band solvers |
//! | [`fold_quasienergy`] | Fold solved energies into the first Floquet zone |
//!
//! # Example
//!
//! The example below builds a simple cubic one-orbital model, constructs a
//! circularly polarized drive incident along `+z`, and computes quasienergies at
//! one `k` point.
//!
//! ```no_run
//! use Rustb::*;
//! use ndarray::{arr1, array};
//! use num_complex::Complex;
//!
//! fn main() -> Result<()> {
//!     let lat = array![
//!         [1.0, 0.0, 0.0],
//!         [0.0, 1.0, 0.0],
//!         [0.0, 0.0, 1.0],
//!     ];
//!     let orb = array![[0.0, 0.0, 0.0]];
//!     let mut model = Model::<false, 3>::tb_model(lat, orb, None)?;
//!     model.set_hop(-1.0, 0, 0, &arr1(&[1isize, 0, 0]), None);
//!     model.set_hop(-1.0, 0, 0, &arr1(&[0isize, 1, 0]), None);
//!     model.set_hop(-1.0, 0, 0, &arr1(&[0isize, 0, 1]), None);
//!
//!     let incident = IncidentBasis::from_direction(&arr1(&[0.0, 0.0, 1.0]))?;
//!     let circular = incident.polarization([
//!         Complex::new(1.0 / 2.0_f64.sqrt(), 0.0),
//!         Complex::new(0.0, 1.0 / 2.0_f64.sqrt()),
//!     ]);
//!
//!     let drive = FloquetDrive::with_modes(
//!         0.8,
//!         vec![LightMode::new(1, circular.mapv(|z| 0.15 * z))],
//!     );
//!     let trunc = FloquetTruncation::new(1);
//!     let k = arr1(&[0.25, 0.0, 0.0]);
//!
//!     let floquet_model = model.floquet_model(&drive, &trunc)?;
//!     let unfolded = floquet_model.solve_band_onek(&k)?;
//!     let mut quasienergies = unfolded.mapv(|energy| fold_quasienergy(energy, drive.omega0_ev));
//!     quasienergies.as_slice_mut().unwrap().sort_by(f64::total_cmp);
//!     println!("unfolded Sambe bands = {unfolded:?}");
//!     println!("folded quasienergies = {quasienergies:?}");
//!     Ok(())
//! }
//! ```
//!
//! See also `examples/floquet_chain/main.rs`.

//!
//! # API guide
//!
//! | Entry point | Returned basis | Intended regime |
//! |---|---|---|
//! | [`Floquet::floquet_model`] | `nsta * (2*n_max + 1)` | Sambe problem for the selected coupling, truncated in photon sectors |
//! | [`Model::floquet_effective_model`] | `nsta` | Coherent, off-resonant van Vleck expansion |
//! | [`Model::floquet_effective_mode_resolved_model`] | `nsta` | Mutually incoherent mode-diagonal correction sum |
//! | [`Model::floquet_effective_q_model`] | `nsta` | One coherent long-wavelength correction through `O(A^2 q/W)` |
//!
//! `LightMode::a_complex` is the complex amplitude of `eA/hbar` in inverse
//! lattice-length units; its integer harmonic is measured relative to
//! `FloquetDrive::omega0_ev`. The three effective-model methods take only
//! [`FloquetEffectiveOptions`] (`order` in 0..=3, `harmonic_max`) and no photon
//! truncation; [`FloquetTruncation`] controls the Sambe sector count only.
//! Every entry point returns an ordinary real-space model, so the usual
//! Hamiltonian and band solvers apply. Eigenvalues are unfolded and
//! gauge-independent; apply [`fold_quasienergy`] and re-sort when folded
//! quasienergies are required.
//!
//! # Examples
//!
//! ```no_run
//! use ndarray::{arr1, arr2, array};
//! use num_complex::Complex;
//! use Rustb::*;
//!
//! # fn main() -> Result<()> {
//! let lat = arr2(&[[3.0_f64.sqrt(), -1.0], [3.0_f64.sqrt(), 1.0]]);
//! let orb = arr2(&[[0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0]]);
//! let mut model = Model::<false, 2>::tb_model(lat, orb, None)?;
//! for r in [[0, 0], [-1, 0], [0, -1]] {
//!     model.add_hop(-2.7, 0, 1, &array![r[0], r[1]], None);
//! }
//!
//! // A two-component (circularly polarized) single-harmonic drive.
//! let drive = FloquetDrive::with_modes(
//!     0.8,
//!     vec![LightMode::new(
//!         1,
//!         arr1(&[Complex::new(0.1, 0.0), Complex::new(0.0, 0.1)]),
//!     )],
//! );
//!
//! // Full Sambe model, then ordinary solvers plus folding.
//! let sambe = model.floquet_model(&drive, &FloquetTruncation::new(1))?;
//! assert_eq!(sambe.nsta(), model.nsta() * 3);
//! let k = arr1(&[0.2, 0.1]);
//! let unfolded = sambe.solve_band_onek(&k)?;
//! let mut folded: Vec<f64> = unfolded
//!     .iter()
//!     .map(|&e| fold_quasienergy(e, drive.omega0_ev))
//!     .collect();
//! folded.sort_by(f64::total_cmp);
//!
//! // Same-size effective models: order 1 by default, order 3 on request.
//! let first_order = model.floquet_effective_model(&drive, None)?;
//! let third_order = model.floquet_effective_model(
//!     &drive,
//!     Some(&FloquetEffectiveOptions::new().with_order(3)),
//! )?;
//! assert_eq!(first_order.nsta(), model.nsta());
//! assert_eq!(third_order.nsta(), model.nsta());
//!
//! // Incoherent modes: one correction per mode around the static H0.
//! let incoherent = model.floquet_effective_mode_resolved_model(&drive, None)?;
//! assert_eq!(incoherent.nsta(), model.nsta());
//!
//! // Coherent long-wavelength correction for one Cartesian q.
//! let q = arr1(&[2.0e-3, 0.0]);
//! let linear_q = model.floquet_effective_q_model(&drive, None, &q)?;
//! assert_eq!(linear_q.nsta(), model.nsta());
//! # Ok(())
//! # }
//! ```

mod coefficients;
mod kspace;
#[cfg(test)]
mod kspace_perf_tests;
#[cfg(test)]
mod kspace_tests;
mod position;
#[cfg(test)]
mod position_tests;
mod real_space;
#[cfg(test)]
mod sweep_tests;
#[cfg(test)]
mod time_direction_tests;

use coefficients::*;

pub(crate) use coefficients::bessel_peierls_coeffs;
pub(crate) use coefficients::{FloquetHarmonicCache, bessel_j};
use real_space::*;

#[cfg(test)]
use crate::Gauge;
use crate::error::{Result, TbError};
#[cfg(test)]
use crate::model::NoRMatrix;
#[cfg(test)]
use crate::model::utils::find_R;
#[cfg(test)]
use crate::ndarray_lapack::eigvalsh_v;
use crate::{Model, OrbitalId, RMatrixData};
use ndarray::parallel::prelude::IntoParallelIterator;
use ndarray::prelude::*;
#[cfg(test)]
use ndarray::*;
#[cfg(test)]
use ndarray_linalg::UPLO;
use num_complex::Complex;
#[cfg(test)]
use rayon::iter::IntoParallelRefIterator;
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
#[cfg(test)]
use std::f64::consts::TAU;

/// One commensurate Fourier component of the vector potential.
///
/// `a_complex` stores the complex amplitude of
/// `a(t) = Re[a_complex * exp(-i * harmonic * Omega0 * t)]`, where
/// `Omega0 = W/hbar` is the base angular frequency and
/// `a = e A / hbar` has units of inverse length matching `Model::lat`.
///
/// In formulas,
///
/// $$ \mathbf a_l(t) =
/// \operatorname{Re}\left[
/// \mathbf a_l e^{-il\Omega_0 t}
/// \right]. $$
///
/// `harmonic = l` may be any integer.  Use `l = 1` for the fundamental,
/// `l = 2` for the second harmonic, etc.
#[derive(Clone, Debug)]
pub struct LightMode {
    /// Integer harmonic `l` measured in units of `FloquetDrive::omega0_ev`.
    pub harmonic: isize,
    /// Complex amplitude `a_l = e A_l / hbar` in inverse-length units.
    pub a_complex: Array1<Complex<f64>>,
}

impl LightMode {
    pub fn new(harmonic: isize, a_complex: Array1<Complex<f64>>) -> Self {
        Self {
            harmonic,
            a_complex,
        }
    }
}

/// Commensurate light drive with base photon energy `omega0_ev`.
///
/// The full field is the sum of all modes:
///
/// $$ \mathbf a(t) =
/// \operatorname{Re}\sum_\alpha
/// \mathbf a_\alpha e^{-il_\alpha\Omega_0 t}. $$
///
/// `omega0_ev` is the photon energy $W=\hbar\Omega_0$ in eV. Each
/// `LightMode::harmonic` multiplies the base angular frequency $\Omega_0$.
#[derive(Clone, Debug)]
pub struct FloquetDrive {
    /// Base photon energy $W=\hbar\Omega_0$ in eV.
    pub omega0_ev: f64,
    /// Harmonic components of the drive.
    pub modes: Vec<LightMode>,
}

impl FloquetDrive {
    /// Construct a drive with no light modes.
    ///
    /// This is useful for checking static photon replicas:
    /// `E_n(k) + m omega0_ev`.
    pub fn new(omega0_ev: f64) -> Self {
        Self {
            omega0_ev,
            modes: Vec::new(),
        }
    }

    /// Construct a drive from an explicit mode list.
    pub fn with_modes(omega0_ev: f64, modes: Vec<LightMode>) -> Self {
        Self { omega0_ev, modes }
    }

    /// Append one harmonic component to the drive.
    pub fn add_mode(&mut self, mode: LightMode) {
        self.modes.push(mode);
    }
}

/// Photon-sector and time-grid truncation for a commensurate drive.
///
/// The Sambe sector index is truncated to
///
/// $$
/// n \in [-N,N],
/// $$
///
/// where `N = n_max`, so the Hamiltonian dimension is
///
/// $$
/// N_{\mathrm{Sambe}} = N_{\mathrm{state}}(2N+1).
/// $$
///
/// Neither the Peierls nor the position-matrix path takes a sampling count:
/// this truncation carries only the photon cutoff. In the `NoRMatrix` path
/// the Peierls coefficients `C_n(d)` are evaluated with the Bessel backend.
///
/// Links beyond the Bessel backend's exact range fall back to a per-link
/// time-grid DFT whose resolution is sized from the link's own spectral
/// bandwidth and the requested harmonic range, clamped to `2^20` points with a
/// warn-once message; a drive whose link needs more than that is rejected up
/// front instead of being silently aliased.  The exact range is the closed
/// form's `MAX_BESSEL_ARG_CLOSED_FORM` when the drive's nonzero projections
/// collapse to one coherent harmonic or to two carriers, and the convolution's
/// smaller `MAX_BESSEL_ARG` otherwise.
///
/// The van Vleck effective-model path uses [`FloquetEffectiveOptions`]
/// instead of this truncation.
#[derive(Clone, Copy, Debug)]
pub struct FloquetTruncation {
    /// Photon cutoff `N`.
    pub n_max: isize,
}

impl FloquetTruncation {
    pub fn new(n_max: isize) -> Self {
        Self { n_max }
    }

    #[inline]
    /// Number of photon sectors; rejects negative or overflowing cutoffs.
    pub fn n_sector(&self) -> Result<usize> {
        self.n_max
            .checked_mul(2)
            .and_then(|n| n.checked_add(1))
            .filter(|&n| self.n_max >= 0 && n > 0)
            .map(|n| n as usize)
            .ok_or_else(|| {
                TbError::Other("Floquet photon-sector count is negative or overflows".into())
            })
    }

    #[inline]
    /// Inclusive photon sectors after validating the cutoff.
    pub fn sectors(&self) -> Result<std::ops::RangeInclusive<isize>> {
        self.n_sector()?;
        Ok(-self.n_max..=self.n_max)
    }
}

/// Transverse polarization basis for a 3D incident direction.
///
/// Given a propagation direction `k_hat`, this type constructs two orthonormal
/// transverse vectors `e1` and `e2`.  A Jones vector `(c1,c2)` then defines
///
/// $$
/// \boldsymbol\epsilon = c_1\mathbf e_1+c_2\mathbf e_2.
/// $$
///
/// Examples:
///
/// - linear polarization along `e1`: `(1,0)`; - circular polarization: `(1,i)/sqrt(2)`;
/// - elliptical polarization: arbitrary complex `(c1,c2)`.
#[derive(Clone, Debug)]
pub struct IncidentBasis {
    /// Normalized incident-light direction.
    pub k_hat: Array1<f64>,
    /// First transverse unit vector.
    pub e1: Array1<f64>,
    /// Second transverse unit vector.
    pub e2: Array1<f64>,
}

impl IncidentBasis {
    /// Build a right-handed transverse basis from an incident wave-vector
    /// direction in Cartesian coordinates.
    pub fn from_direction(k_hat_cart: &Array1<f64>) -> Result<Self> {
        if k_hat_cart.len() != 3 {
            return Err(TbError::DimensionMismatch {
                context: "IncidentBasis::from_direction".to_string(),
                expected: 3,
                found: k_hat_cart.len(),
            });
        }
        let k_hat = normalize3(k_hat_cart)?;
        let reference = if k_hat[2].abs() < 0.9 {
            arr1(&[0.0, 0.0, 1.0])
        } else {
            arr1(&[1.0, 0.0, 0.0])
        };
        let e1 = normalize3(&cross3(&reference, &k_hat))?;
        let e2 = normalize3(&cross3(&k_hat, &e1))?;
        Ok(Self { k_hat, e1, e2 })
    }

    /// Return `jones[0] * e1 + jones[1] * e2`.
    pub fn polarization(&self, jones: [Complex<f64>; 2]) -> Array1<Complex<f64>> {
        let mut out = Array1::<Complex<f64>>::zeros(3);
        for i in 0..3 {
            out[i] = jones[0] * self.e1[i] + jones[1] * self.e2[i];
        }
        out
    }
}

/// Optional controls for building a same-size high-frequency Floquet
/// effective model, shared by [`Model::floquet_effective_model`]
/// and the crate-internal legacy Peierls reference.
///
/// `order` and `harmonic_max` control the high-frequency expansion on both paths.
/// `target_hamR` (crate-internal) applies only to the legacy path, whose
/// inverse Fourier transform
///
/// $$ t_{\mathrm{eff}}(\mathbf R) =
/// \frac{1}{N_k}\sum_{\mathbf k}
/// H_{\mathrm{eff}}(\mathbf k)
/// e^{-i2\pi\mathbf k\cdot\mathbf R} $$
///
/// projects `H_eff(k)` onto the given hopping vectors.  If it is `None`,
/// the original model's `hamR` is used, keeping the returned model on the
/// same real-space hopping range as the input model; provide a larger
/// `target_hamR` when the commutator terms are expected to generate
/// longer-range effective hoppings.  Every vector must occur exactly once,
/// and the set must be closed under `R -> -R`, so the inverse-transformed
/// model can satisfy `H(-R) = H(R)^\dagger`.  The real-space path
/// determines its own support automatically and rejects a supplied
/// `target_hamR`.
#[derive(Clone, Debug)]
pub struct FloquetEffectiveOptions {
    /// van Vleck order: `0` is the time average. The optimized entry points
    /// support `0..=3`; [`Model::floquet_effective_recursive_model`] also accepts
    /// higher finite orders subject to its memory and arithmetic limits.
    pub order: usize,
    /// **Input** harmonic cutoff. Defaults to `2`, independently of any Sambe
    /// photon cutoff.
    ///
    /// Every effective-model entry point keeps `H_m` for `|m| <= harmonic_max`
    /// and sets the rest to zero, so at a finite cutoff the result is the exact
    /// van Vleck series of that bandlimited `H(t)`. Generated harmonics are
    /// never clipped back: at order 3 the generator windows still reach
    /// `harmonic_max` for `A` and twice it for the generated `B`/`C` tables.
    /// The mixed difference `m'-m` is bounded by the same cutoff.
    ///
    /// The cutoff does not affect the time average. The optimized order-0–3 and
    /// recursive paths share this definition, so at equal `(order,
    /// harmonic_max)` and `order <= 3` they agree up to round-off. Converge
    /// `harmonic_max` for the input truncation itself.
    pub harmonic_max: isize,
    /// Optional target real-space hopping vectors for the legacy path's
    /// inverse Fourier transform.  Rejected by the real-space path.
    pub(crate) target_hamR: Option<Array2<isize>>,
}

impl Default for FloquetEffectiveOptions {
    fn default() -> Self {
        Self {
            order: 1,
            harmonic_max: 2,
            target_hamR: None,
        }
    }
}

impl FloquetEffectiveOptions {
    /// Construct first-order options using `harmonic_max = 2`.
    /// The real-space effective model determines its hopping support automatically.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the van Vleck order. Optimized entry points support `0..=3`;
    /// [`Model::floquet_effective_recursive_model`] also supports higher finite orders.
    pub fn with_order(mut self, order: usize) -> Self {
        self.order = order;
        self
    }

    /// Set the signed-harmonic cutoff used in the van Vleck sums.
    pub fn with_harmonic_max(mut self, harmonic_max: isize) -> Self {
        self.harmonic_max = harmonic_max;
        self
    }

    /// Set the real-space hopping vectors used by the legacy path's
    /// inverse Fourier transform.  Rejected by the real-space path.
    #[cfg(test)]
    pub(crate) fn with_target_hamR(mut self, target_hamR: Array2<isize>) -> Self {
        self.target_hamR = Some(target_hamR);
        self
    }
}

fn coherent_positive_harmonic_amplitudes<const DIM: usize>(
    drive: &FloquetDrive,
    harmonic_max: isize,
) -> Result<std::collections::BTreeMap<isize, Array1<Complex<f64>>>> {
    let mut amplitudes = std::collections::BTreeMap::<isize, Array1<Complex<f64>>>::new();
    for (mode_index, mode) in drive.modes.iter().enumerate() {
        let active = mode
            .a_complex
            .iter()
            .any(|value| value.re != 0.0 || value.im != 0.0);
        if !active {
            continue;
        }
        if mode.harmonic <= 0 {
            return Err(TbError::Other(format!(
                "floquet_effective_q_model requires positive temporal harmonics for nonzero q; \
                 drive.modes[{mode_index}].harmonic = {}",
                mode.harmonic
            )));
        }
        if mode.harmonic > harmonic_max {
            continue;
        }
        let total = amplitudes
            .entry(mode.harmonic)
            .or_insert_with(|| Array1::<Complex<f64>>::zeros(DIM));
        *total += &mode.a_complex;
        if total
            .iter()
            .any(|value| !value.re.is_finite() || !value.im.is_finite())
        {
            return Err(TbError::Other(format!(
                "floquet_effective_q_model coherent amplitude sum overflowed at harmonic {}",
                mode.harmonic
            )));
        }
    }
    amplitudes.retain(|_, amplitude| {
        debug_assert_eq!(amplitude.len(), DIM);
        amplitude
            .iter()
            .any(|value| value.re != 0.0 || value.im != 0.0)
    });
    Ok(amplitudes)
}

/// Cartesian Peierls link `(R + tau_j - tau_i) · lat`.
pub(crate) fn link_displacement_cartesian(
    lat: &Array2<f64>,
    i: ArrayView1<'_, f64>,
    j: ArrayView1<'_, f64>,
    cell: ArrayView1<'_, isize>,
) -> Array1<f64> {
    let mut frac = Array1::<f64>::zeros(cell.len());
    for a in 0..cell.len() {
        if i[a].abs().max(j[a].abs()) < (1_i128 << 126) as f64 {
            // Cancel integer cell representatives before adding fractional
            // positions; (R + j) - i can erase a short bond at large R.
            let cells = cell[a] as i128 + j[a].trunc() as i128 - i[a].trunc() as i128;
            let j_frac = j[a].fract();
            let i_frac = i[a].fract();
            let difference = j_frac - i_frac;
            if cells != 0 && (-2..=2).contains(&cells) {
                // TwoSum residual: retain the part of the fractional
                // difference that rounds away before a boundary cancellation.
                let recovered = difference - j_frac;
                let error = (j_frac - (difference - recovered)) - (i_frac + recovered);
                frac[a] = (cells as f64 + difference) + error;
            } else {
                frac[a] = cells as f64 + difference;
            }
        } else {
            frac[a] = (j[a] - i[a]) + cell[a] as f64;
        }
    }
    frac.dot(lat)
}

#[inline]
fn q_linear_frequency_scale(harmonic: isize, photon_energy_ev: f64) -> f64 {
    photon_energy_ev.recip() / (8.0 * (harmonic as f64))
}

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Model<SPIN, DIM, R> {
    /// Exercise the cache's validation in focused backend tests.
    #[cfg(test)]
    fn validated_harmonic_cache(
        &self,
        drive: &FloquetDrive,
        harmonic_max: isize,
        max_bytes: usize,
    ) -> Result<FloquetHarmonicCache> {
        self.validate()?;
        validate_floquet_drive::<DIM>(drive)?;
        if harmonic_max < 0 {
            return Err(TbError::Other(format!(
                "Floquet harmonic_max must be non-negative, got {harmonic_max}"
            )));
        }
        let harmonic_min = harmonic_max
            .checked_neg()
            .ok_or_else(|| TbError::Other("Floquet harmonic range overflows".into()))?;
        let cache_bytes =
            validate_effective_cache_layout(harmonic_max, self.hamR.nrows(), self.nsta())?;
        if cache_bytes > max_bytes {
            return Err(TbError::Other(format!(
                "Floquet harmonic cache requires {cache_bytes} bytes, budget is {max_bytes}"
            )));
        }
        validate_link_resolvability(self, drive, harmonic_min, harmonic_max)?;
        Ok(self.floquet_harmonic_cache(
            drive,
            harmonic_min,
            harmonic_max,
            &PeierlsFourierMethod::Bessel {
                cutoff_margin: BESSEL_CUTOFF_MARGIN,
            },
        ))
    }

    /// Build the coherent finite-wavevector effective model through first
    /// order in one common Cartesian light wavevector.
    ///
    /// All entries of `drive.modes` describe one coherent field.  Complex
    /// amplitudes with the same positive temporal harmonic are summed before
    /// the finite-`q` correction is evaluated.  `wavevector_cartesian` is the
    /// physical wavevector shared by those modes, in inverse-length units
    /// reciprocal to [`Model::lat`].
    /// The spatial convention is
    ///
    /// ```math
    /// a(r,t)=\operatorname{Re}\sum_n a_n
    /// e^{+i q\cdot r-in\Omega_0t}.
    /// ```
    ///
    /// The returned model starts from the ordinary `q = 0` result of
    /// [`Model::floquet_effective_model`] (including its requested Bessel and
    /// van Vleck orders) and adds the weak-field correction
    ///
    /// ```math
    /// \delta_q H_{\rm eff}
    /// =+\sum_{n>0}\frac{q_a a_{ni}a^*_{nj}}{8nW}
    /// \partial_{k_a}\{H_i,H_j\},
    /// \qquad H_i=\partial_{k_i}H_0,
    /// ```
    ///
    /// with `W = drive.omega0_ev`. The positive sign and factor `1/8`
    /// follow from `[H^(-n), H^(n)]/(n W)`: the two closed momentum paths
    /// sample `k+q/2` and `k-q/2`, respectively, for the declared
    /// `exp(+i q·r-in Omega t)` field.  Cartesian derivatives are evaluated
    /// analytically in the fixed Wannier/atomic basis from the full bond
    /// displacement; no finite difference of band eigenvectors is used.
    ///
    /// This is a controlled `O(A^2 q / W)` spatial-dispersion correction, not
    /// an exact finite-wavevector Sambe solver.  The `q = 0` baseline may be
    /// retained through `O(W^-3)`, but the added `q` term itself is only
    /// `O(W^-1)`.  The added term requires both `|a_n·d| << 1` and
    /// `|q·d| << 1` on relevant bonds; the all-orders `q = 0` baseline does not
    /// remove that weak-field requirement from the derivative itself.
    /// It keeps the primitive-cell state count and introduces no photon-sector
    /// or optical-supercell bands.
    ///
    /// A single ordinary periodic model cannot retain interference between
    /// coherent beams with distinct wavevectors.  Such beams therefore need
    /// separate calls (or a future graded/supercell API); this method models
    /// one common propagation wavevector through the retained `O(A^2 q / W)` term.
    /// Nonzero `q` is only supported for models without a position matrix;
    /// exactly zero `q` uses the uniform path for either model type.
    pub fn floquet_effective_q_model(
        &self,
        drive: &FloquetDrive,
        options: Option<&FloquetEffectiveOptions>,
        wavevector_cartesian: &Array1<f64>,
    ) -> Result<Model<SPIN, DIM, R>> {
        self.floquet_effective_q_linear_model(drive, wavevector_cartesian, options)
    }

    fn floquet_effective_q_linear_model(
        &self,
        drive: &FloquetDrive,
        wavevector_cartesian: &Array1<f64>,
        options: Option<&FloquetEffectiveOptions>,
    ) -> Result<Model<SPIN, DIM, R>> {
        if wavevector_cartesian.len() != DIM {
            return Err(TbError::DimensionMismatch {
                context: "floquet_effective_q_model wavevector_cartesian".to_string(),
                expected: DIM,
                found: wavevector_cartesian.len(),
            });
        }
        if wavevector_cartesian.iter().any(|value| !value.is_finite()) {
            return Err(TbError::Other(
                "floquet_effective_q_model wavevector_cartesian contains non-finite values"
                    .to_string(),
            ));
        }

        if wavevector_cartesian.iter().all(|value| *value == 0.0) {
            return self.floquet_effective_model(drive, options);
        }
        if R::HAS_RMATRIX {
            return Err(TbError::Other(
                "floquet_effective_q_model does not support nonzero q with HasRMatrix".into(),
            ));
        }
        let mut effective = self.floquet_effective_model(drive, options)?;

        let default_options;
        let options = match options {
            Some(options) => options,
            None => {
                default_options = FloquetEffectiveOptions::default();
                &default_options
            }
        };
        if options.order == 0 {
            return Ok(effective);
        }
        let harmonic_max = effective_harmonic_max(options)?;
        let amplitudes = coherent_positive_harmonic_amplitudes::<DIM>(drive, harmonic_max)?;
        if amplitudes.is_empty() {
            return Ok(effective);
        }

        let nsta = self.nsta();
        let mut correction = RealSpaceBlockMap::new();
        for (harmonic, amplitude) in amplitudes {
            let conjugate = amplitude.mapv(|value| value.conj());
            let gradient = self.cartesian_gradient_contraction_blocks(&amplitude)?;
            let gradient_conjugate = self.cartesian_gradient_contraction_blocks(&conjugate)?;
            let (mut jordan_blocks, jordan_r, restore) = kspace::kspace_anticommutator(
                gradient.view(),
                gradient_conjugate.view(),
                &self.hamR,
            )?;

            for (i_r, r_vec) in jordan_r.outer_iter().enumerate() {
                let mut block = jordan_blocks.index_axis_mut(Axis(0), i_r);
                for i in 0..nsta {
                    for j in 0..nsta {
                        let d_cart = self.link_displacement_cartesian(i, j, &r_vec);
                        let q_dot_d = wavevector_cartesian.dot(&d_cart);
                        if !q_dot_d.is_finite() {
                            return Err(TbError::Other(format!(
                                "floquet_effective_q_model q·d overflowed for harmonic {harmonic}, \
                                 support row {i_r}, state pair ({i}, {j})"
                            )));
                        }
                        if restore == 1.0 {
                            block[[i, j]] *= Complex::new(0.0, q_dot_d);
                        } else {
                            // Keep the two FFT rescaling factors together with
                            // the derivative and frequency denominator; either
                            // the raw product or its ratio can exceed f64.
                            let z = block[[i, j]];
                            let rescale = |value: f64| {
                                let factors = [value, q_dot_d, restore, restore];
                                if factors.contains(&0.0) {
                                    return 0.0;
                                }
                                let split = |x: f64| {
                                    let bits = x.to_bits();
                                    let exponent = ((bits >> 52) & 0x7ff) as i32;
                                    let (bits, exponent) = if exponent == 0 {
                                        let bits = (x * 2.0_f64.powi(54)).to_bits();
                                        (bits, ((bits >> 52) & 0x7ff) as i32 - 54)
                                    } else {
                                        (bits, exponent)
                                    };
                                    (
                                        f64::from_bits(
                                            (bits & 0x800f_ffff_ffff_ffff) | (1023_u64 << 52),
                                        ),
                                        exponent - 1023,
                                    )
                                };
                                let (w, w_exp) = split(drive.omega0_ev);
                                let (mantissa, exponent) = factors.into_iter().map(split).fold(
                                    (1.0 / (w * (8.0 * harmonic as f64)), -w_exp),
                                    |(m, e), (f, f_exp)| (m * f, e + f_exp),
                                );
                                // Normalize before applying powers of two so
                                // a large exponent can retain a small mantissa.
                                let (m, adjust) = split(mantissa);
                                let exponent = exponent + adjust;
                                if exponent > 1023 {
                                    return m * f64::INFINITY;
                                }
                                if exponent < -1075 {
                                    return m * 0.0;
                                }
                                if exponent < -1022 {
                                    return (m * 2.0_f64.powi(exponent + 1022)) * f64::MIN_POSITIVE;
                                }
                                m * 2.0_f64.powi(exponent)
                            };
                            block[[i, j]] = Complex::new(-rescale(z.im), rescale(z.re));
                        }
                        if !block[[i, j]].re.is_finite() || !block[[i, j]].im.is_finite() {
                            return Err(TbError::Other(format!(
                                "floquet_effective_q_model finite-q correction overflowed for \
                                 harmonic {harmonic}, support row {i_r}, state pair ({i}, {j})"
                            )));
                        }
                    }
                }
            }

            let scale = if restore == 1.0 {
                q_linear_frequency_scale(harmonic, drive.omega0_ev)
            } else {
                1.0
            };
            accumulate_scaled_real_space_blocks(&mut correction, &jordan_blocks, &jordan_r, scale)?;
        }

        let mut combined = RealSpaceBlockMap::new();
        for (i_r, row) in effective.hamR.outer_iter().enumerate() {
            combined.insert(
                row.to_vec(),
                effective.ham.index_axis(Axis(0), i_r).to_owned(),
            );
        }
        for (row, block) in correction {
            combined
                .entry(row)
                .and_modify(|target| *target += &block)
                .or_insert(block);
        }

        let mut ham_r = Array2::<isize>::zeros((combined.len(), DIM));
        let mut ham = Array3::<Complex<f64>>::zeros((combined.len(), nsta, nsta));
        for (i_r, (row, block)) in combined.into_iter().enumerate() {
            for axis in 0..DIM {
                ham_r[[i_r, axis]] = row[axis];
            }
            ham.index_axis_mut(Axis(0), i_r).assign(&block);
        }
        place_origin_first(&mut ham, &mut ham_r)?;
        enforce_real_space_hermiticity(&mut ham, &ham_r)?;
        if ham
            .iter()
            .any(|value| !value.re.is_finite() || !value.im.is_finite())
        {
            return Err(TbError::Other(
                "floquet_effective_q_model produced non-finite hopping values".to_string(),
            ));
        }
        effective.ham = ham;
        effective.hamR = ham_r;
        effective.validate()?;
        Ok(effective)
    }

    /// Build the mode-diagonal effective model of mutually incoherent modes.
    ///
    /// Every nonzero [`LightMode`] is evaluated in its own one-mode
    /// [`FloquetDrive`], and the induced corrections are added around one
    /// common static Hamiltonian:
    ///
    /// ```math
    /// H_{\rm inc}=H_0+\sum_\alpha
    /// \left(H_{\rm eff}[a_\alpha]-H_0\right).
    /// ```
    ///
    /// The amplitude of each mode already specifies its physical intensity,
    /// so this API has no additional statistical weights.  Cross-mode
    /// coherent interference and mixed-mode virtual paths are intentionally
    /// absent.  This agrees with random-relative-phase averaging at leading
    /// `O(A^2)`, but is not an exact all-orders phase average: cross-intensity
    /// terms such as `A_alpha^2 A_beta^2` are omitted.
    ///
    /// Exact-zero modes are skipped.  Real-space supports from all one-mode
    /// results are unioned, and the returned model has the same state count
    /// and metadata as the input model. The sum uses ordinary `f64` arithmetic;
    /// changing mode order can change floating-point rounding. An unrepresentable
    /// intermediate correction is rejected even when an exact-arithmetic final
    /// sum could be finite; no arbitrary-precision accumulator is used.
    pub fn floquet_effective_mode_resolved_model(
        &self,
        drive: &FloquetDrive,
        options: Option<&FloquetEffectiveOptions>,
    ) -> Result<Model<SPIN, DIM, R>> {
        let default_options;
        let options = match options {
            Some(options) => options,
            None => {
                default_options = FloquetEffectiveOptions::default();
                &default_options
            }
        };
        validate_floquet_drive::<DIM>(drive)?;
        if options.order > 3 {
            return Err(TbError::Other(format!(
                "FloquetEffectiveOptions.order must be 0, 1, 2, or 3, got {}",
                options.order
            )));
        }
        if let Some(target) = &options.target_hamR {
            return Err(TbError::Other(format!(
                "FloquetEffectiveOptions.target_hamR is not supported by the \
                 real-space path: the effective support is determined \
                 automatically (got {} target vectors)",
                target.nrows()
            )));
        }
        effective_harmonic_max(options)?;
        if R::HAS_RMATRIX {
            self.validate()?;
            self.validate_floquet_position()?;
        }
        let nsta = self.nsta();
        let active_modes = drive
            .modes
            .iter()
            .filter(|mode| {
                mode.a_complex
                    .iter()
                    .any(|value| value.re != 0.0 || value.im != 0.0)
            })
            .collect::<Vec<_>>();
        if active_modes.is_empty() {
            self.validate()?;
            let mut ham = self.ham.clone();
            let mut ham_r = self.hamR.clone();
            place_origin_first(&mut ham, &mut ham_r)?;
            return self.floquet_effective_output(ham, ham_r);
        }
        if active_modes.len() == 1 {
            let single_drive =
                FloquetDrive::with_modes(drive.omega0_ev, vec![active_modes[0].clone()]);
            return self.floquet_effective_model(&single_drive, Some(options));
        }

        // Accumulate the induced differences around H0. Multiplying H0 by
        // (1 - N) first can overflow even when every correction is exactly zero.
        let mut blocks = RealSpaceBlockMap::new();
        for (i_r, row) in self.hamR.outer_iter().enumerate() {
            blocks.insert(row.to_vec(), self.ham.index_axis(Axis(0), i_r).to_owned());
        }

        let mut corrections = RealSpaceBlockMap::new();
        for mode_def in active_modes {
            let single_drive = FloquetDrive::with_modes(drive.omega0_ev, vec![mode_def.clone()]);
            let (cache, harmonic_max, has_ac) = self.effective_harmonics(&single_drive, options)?;
            let (delta, delta_r) = self.floquet_effective_delta_kspace(
                &single_drive,
                &cache,
                options.order,
                harmonic_max,
                has_ac,
            )?;
            accumulate_scaled_real_space_blocks(&mut corrections, &delta, &delta_r, 1.0)?;
        }

        for (row, correction) in corrections {
            *blocks
                .entry(row)
                .or_insert_with(|| Array2::zeros((nsta, nsta))) += &correction;
        }
        let mut ham_r = Array2::zeros((blocks.len(), DIM));
        let mut ham = Array3::zeros((blocks.len(), nsta, nsta));
        for (i_r, (row, block)) in blocks.into_iter().enumerate() {
            for axis in 0..DIM {
                ham_r[[i_r, axis]] = row[axis];
            }
            if block
                .iter()
                .any(|value| !value.re.is_finite() || !value.im.is_finite())
            {
                return Err(TbError::Other(format!(
                    "floquet_effective_mode_resolved_model produced non-finite hopping values at support row {i_r}"
                )));
            }
            ham.index_axis_mut(Axis(0), i_r).assign(&block);
        }
        place_origin_first(&mut ham, &mut ham_r)?;
        enforce_real_space_hermiticity(&mut ham, &ham_r)?;
        self.floquet_effective_output(ham, ham_r)
    }
}

/// Electronic Floquet–Sambe construction for tight-binding models.
///
/// The only construction entry point returns a real-space model. The removed
/// single-k shortcuts are deliberately not compatibility APIs; use the returned
/// model's ordinary Hamiltonian and band solvers instead.
///
/// ```compile_fail,E0599
/// use Rustb::{Floquet, FloquetDrive, FloquetTruncation, Gauge, Model};
/// fn removed(model: &Model<false, 1>, drive: &FloquetDrive, trunc: &FloquetTruncation) {
///     model.floquet_ham_onek(&ndarray::array![0.0], drive, trunc, Gauge::Lattice);
/// }
/// ```
///
/// ```compile_fail,E0599
/// use Rustb::{Floquet, FloquetDrive, FloquetTruncation, Gauge, Model};
/// fn removed(model: &Model<false, 1>, drive: &FloquetDrive, trunc: &FloquetTruncation) {
///     model.floquet_band_onek(&ndarray::array![0.0], drive, trunc, Gauge::Lattice);
/// }
/// ```
///
/// ```compile_fail,E0599
/// use Rustb::{Floquet, FloquetDrive, FloquetTruncation, Gauge, Model};
/// fn removed(model: &Model<false, 1>, drive: &FloquetDrive, trunc: &FloquetTruncation) {
///     model.floquet_quasienergy_onek(&ndarray::array![0.0], drive, trunc, Gauge::Lattice);
/// }
/// ```
pub trait Floquet {
    /// Static model type produced by [`Floquet::floquet_model`].
    type FloquetModel;

    /// Build an enlarged static tight-binding model in Sambe space.
    ///
    /// The returned model has the same spatial lattice as the original,
    /// but its internal basis is enlarged from
    /// `N_state` to
    ///
    /// ```math
    /// N_{\mathrm{state}}(2N+1),
    /// ```
    ///
    /// where `N = trunc.n_max`.  Photon sectors run from `-N` to `N`.
    /// Spinless models are ordered as `(photon sector, orbital)`.  Spinful
    /// models preserve the usual Rustb spin layout and are ordered as
    /// `(spin, photon sector, orbital)`. Each state retains its own centre in
    /// every sector, while Atom ownership and projections label paired orbitals.
    ///
    /// For Peierls coupling the real-space matrix elements are
    ///
    /// ```math
    /// \langle i,n;\mathbf 0|H_F|j,m;\mathbf R\rangle =
    /// t_{ij}(\mathbf R) C_{m-n}(\mathbf d_{ij\mathbf R})
    /// +
    /// nW\delta_{nm}\delta_{ij}\delta_{\mathbf R,0},\qquad W=\hbar\Omega_0.
    /// ```
    ///
    /// With `HasRMatrix`, replace `t C_{m-n}` by the full projected-position
    /// Fourier block, without any expansion in field amplitude. The hopping
    /// support includes all stored position rows; the bare position blocks are
    /// replicated on the photon diagonal. Both `SPIN` and the position data type are
    /// preserved. Photon sectors are encoded as additional orbitals; if the input model is
    /// spinful, physical spin remains the `Model<true, DIM, _>` spin degree of
    /// freedom rather than being flattened away.
    ///
    /// This model is stored in real space as `ham` and `hamR`. Construct it
    /// once, then use ordinary [`Model::gen_ham`], [`crate::Solve`] and other
    /// model workflows. `Gauge::Atom` applies the atomic gauge phase to the
    /// enlarged orbital positions. Single-k and eigenvector solvers use that
    /// gauge; energy-only batch solvers use the lattice gauge. Their unfolded
    /// eigenvalues are gauge-independent and can be folded with
    /// [`fold_quasienergy`]; they must
    /// be sorted again if ascending quasienergies are desired.
    fn floquet_model(
        &self,
        drive: &FloquetDrive,
        trunc: &FloquetTruncation,
    ) -> Result<Self::FloquetModel>;
}

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Floquet for Model<SPIN, DIM, R> {
    type FloquetModel = Model<SPIN, DIM, R>;

    fn floquet_model(
        &self,
        drive: &FloquetDrive,
        trunc: &FloquetTruncation,
    ) -> Result<Self::FloquetModel> {
        validate_floquet_drive::<DIM>(drive)?;
        validate_floquet_truncation(trunc)?;
        validate_sambe_allocation(self, drive, trunc)?;

        let nsta = self.nsta();
        let norb = self.norb();
        let sectors: Vec<isize> = trunc.sectors()?.collect();
        let n_sector = sectors.len();
        let total = nsta * n_sector;
        let basis_indices = floquet_basis_indices::<SPIN>(nsta, norb, n_sector);
        let harmonic_min = -2 * trunc.n_max;
        let harmonic_max = 2 * trunc.n_max;
        let mut ham_r = self.hamR.clone();
        let harmonic_cache = if R::HAS_RMATRIX {
            self.position_harmonic_cache(drive, harmonic_max)?
        } else {
            // Scalar links past the Bessel backend's range use a per-link grid.
            self.floquet_harmonic_cache(
                drive,
                harmonic_min,
                harmonic_max,
                &PeierlsFourierMethod::Bessel {
                    cutoff_margin: BESSEL_CUTOFF_MARGIN,
                },
            )
        };

        let mut orb = Array2::<f64>::zeros((total, DIM));
        for sector in &basis_indices {
            for (state, &out_state) in sector.iter().enumerate() {
                orb.row_mut(out_state).assign(&self.orb.row(state));
            }
        }

        let mut ham = Array3::<Complex<f64>>::zeros((ham_r.nrows(), total, total));
        ham.axis_iter_mut(Axis(0))
            .into_par_iter()
            .enumerate()
            .for_each(|(i_r, mut out)| {
                for i in 0..nsta {
                    for j in 0..nsta {
                        // Exact zero, not `norm_sqr`: a hopping of 1e-200 squares
                        // to zero and must still enter the Sambe matrix.
                        if harmonic_cache
                            .blocks
                            .slice(s![.., i_r, i, j])
                            .iter()
                            .all(|x| x.re == 0.0 && x.im == 0.0)
                        {
                            continue;
                        }

                        for (in_sec, &n) in sectors.iter().enumerate() {
                            let row = basis_indices[in_sec][i];
                            for (im_sec, &m) in sectors.iter().enumerate() {
                                let hopping = harmonic_cache.blocks
                                    [[harmonic_cache.harmonic_index(m - n), i_r, i, j]];
                                if hopping.re == 0.0 && hopping.im == 0.0 {
                                    continue;
                                }
                                let col = basis_indices[im_sec][j];
                                out[[row, col]] += hopping;
                            }
                        }
                    }
                }
            });

        place_origin_first(&mut ham, &mut ham_r)?;
        let onsite_index = 0;

        for (in_sec, &n) in sectors.iter().enumerate() {
            let photon_shift = n as f64 * drive.omega0_ev;
            for i in 0..nsta {
                let idx = basis_indices[in_sec][i];
                ham[[onsite_index, idx, idx]] += Complex::new(photon_shift, 0.0);
            }
        }

        let atoms = (0..n_sector)
            .flat_map(|sector| {
                self.atoms.iter().cloned().map(move |mut atom| {
                    atom.set_orbitals(
                        atom.orbitals()
                            .iter()
                            .map(|id| OrbitalId::new(sector * norb + id.index()))
                            .collect(),
                    );
                    atom
                })
            })
            .collect();
        if R::HAS_RMATRIX {
            enforce_real_space_hermiticity(&mut ham, &ham_r)?;
        }
        let rmatrix = self.floquet_output_position(&ham_r, total, Some(&basis_indices))?;
        let model = Model {
            lat: self.lat.clone(),
            orb,
            atoms,
            ham,
            hamR: ham_r,
            orb_projection: (0..n_sector)
                .flat_map(|_| (0..norb).map(|i| self.orb_projection[i]))
                .collect(),
            rmatrix,
        };
        if R::HAS_RMATRIX {
            model.validate()?;
        }

        if model
            .ham
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(TbError::Other(
                "Sambe matrix arithmetic produced non-finite entries".into(),
            ));
        }
        Ok(model)
    }
}

#[cfg(test)]
impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Model<SPIN, DIM, R> {
    // Independent test oracle: assemble Fourier blocks in k-space instead of
    // Fourier-transforming the enlarged real-space model. Not a public API.
    fn reference_sambe_ham_onek<S: Data<Elem = f64>>(
        &self,
        kvec: &ArrayBase<S, Ix1>,
        drive: &FloquetDrive,
        trunc: &FloquetTruncation,
        gauge: Gauge,
    ) -> Result<Array2<Complex<f64>>> {
        validate_floquet_input(self, kvec, drive, trunc)?;
        validate_sambe_allocation(self, drive, trunc)?;

        let nsta = self.nsta();
        let norb = self.norb();
        let n_sector = trunc.n_sector()?;
        let total = nsta * n_sector;
        let mut hamf = Array2::<Complex<f64>>::zeros((total, total));
        let basis_indices = floquet_basis_indices::<SPIN>(nsta, norb, n_sector);

        let harmonic_min = -2 * trunc.n_max;
        let harmonic_max = 2 * trunc.n_max;
        let harmonic_cache = self.floquet_harmonic_cache(
            drive,
            harmonic_min,
            harmonic_max,
            &PeierlsFourierMethod::Bessel {
                cutoff_margin: BESSEL_CUTOFF_MARGIN,
            },
        );
        let harmonics: Vec<Array2<Complex<f64>>> = (harmonic_min..=harmonic_max)
            .map(|n| self.floquet_cached_harmonic_onek(kvec, n, gauge, &harmonic_cache))
            .collect();

        for (in_sec, n) in trunc.sectors()?.enumerate() {
            for (im_sec, m) in trunc.sectors()?.enumerate() {
                let harmonic = m - n;
                let block = &harmonics[(harmonic - harmonic_min) as usize];
                for i in 0..nsta {
                    for j in 0..nsta {
                        let row = basis_indices[in_sec][i];
                        let col = basis_indices[im_sec][j];
                        hamf[[row, col]] = block[[i, j]];
                    }
                }
            }
            let photon_shift = n as f64 * drive.omega0_ev;
            for i in 0..nsta {
                let idx = basis_indices[in_sec][i];
                hamf[[idx, idx]] += photon_shift;
            }
        }

        if hamf.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()) {
            return Err(TbError::Other(
                "Sambe matrix arithmetic produced non-finite entries".into(),
            ));
        }
        Ok(hamf)
    }
}

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Model<SPIN, DIM, R> {
    /// Legacy k-space reference path for the high-frequency Floquet
    /// effective model — crate-internal, retained for cross-validation
    /// tests and for custom `target_hamR`.  The public entry point is
    /// [`Model::floquet_effective_model`] (real-space Bessel backend),
    /// which needs neither `k_mesh` nor `target_hamR`.
    ///
    /// With the Fourier convention used in this module,
    ///
    /// $$
    /// H(t)=\sum_n H^{(n)}e^{-in\Omega t},
    /// $$
    ///
    /// the implemented van Vleck expansion through second order is
    ///
    /// $$ H_{\mathrm{eff}}(\mathbf k) =
    /// H^{(0)}(\mathbf k)
    /// +
    /// \sum_{n=1}^{n_{\max}}
    /// \frac{[H^{(-n)}(\mathbf k),H^{(n)}(\mathbf k)]}{nW}
    /// +H_{\mathrm{eff}}^{(2)}(\mathbf k)
    /// +O(W^{-3}), $$
    ///
    /// where, writing `W = omega0_ev`,
    ///
    /// ```math
    /// H_{\rm eff}^{(2)}=
    /// \sum_{m\ne0}\frac{[H_{-m},[H_0,H_m]]}{2m^2W^2}
    /// +\sum_{\substack{m\ne0,m'\ne0\\m'\ne m}}
    /// \frac{[H_{-m'},[H_{m'-m},H_m]]}{3mm'W^2}.
    /// ```
    ///
    /// `order = 0` keeps only `H^(0)`, `order = 1` adds the `1/W`
    /// commutator, and `order = 2` also adds both nested-commutator families
    /// above.  Pass `None` for `options` to use first order,
    /// `harmonic_max = 2`, and the input model's original `hamR`.
    ///
    /// The inverse Fourier transform is controlled by `k_mesh`:
    ///
    /// $$ t_{\mathrm{eff}}(\mathbf R) =
    /// \frac{1}{N_k}\sum_{\mathbf k}
    /// H_{\mathrm{eff}}(\mathbf k)
    /// e^{-i2\pi\mathbf k\cdot\mathbf R}. $$
    ///
    /// The returned model has the same number of states as the input model.
    /// It is an approximation to the off-resonant Floquet problem, not the full
    /// enlarged Sambe model returned by [`Floquet::floquet_model`].
    #[cfg(test)]
    pub(crate) fn floquet_effective_model_legacy(
        &self,
        drive: &FloquetDrive,
        n_time: usize,
        k_mesh: [usize; DIM],
        options: Option<&FloquetEffectiveOptions>,
    ) -> Result<Model<SPIN, DIM, NoRMatrix>> {
        let default_options;
        let options = match options {
            Some(options) => options,
            None => {
                default_options = FloquetEffectiveOptions::default();
                &default_options
            }
        };

        validate_floquet_drive::<DIM>(drive)?;
        validate_floquet_time_samples(n_time)?;
        validate_effective_options::<DIM>(&k_mesh, options)?;

        let nsta = self.nsta();
        let target_ham_r = options
            .target_hamR
            .clone()
            .unwrap_or_else(|| self.hamR.clone());
        validate_target_hamr::<DIM>(&target_ham_r)?;

        let harmonic_max = effective_harmonic_max(options)?;
        let has_time_dependence = drive_has_ac_components(drive);
        let static_drive;
        let cache_drive = if has_time_dependence {
            drive
        } else {
            static_drive = static_component_drive(drive);
            &static_drive
        };
        let cache_max = if has_time_dependence {
            effective_cache_max(options.order, harmonic_max)
        } else {
            0
        };
        validate_effective_cache_layout(cache_max, self.hamR.nrows(), nsta)?;
        let harmonic_cache = self.floquet_harmonic_cache(
            cache_drive,
            -cache_max,
            cache_max,
            &PeierlsFourierMethod::TimeGrid { n_time },
        );
        let kpoints = floquet_uniform_kmesh(&k_mesh);
        let norm = 1.0 / (kpoints.len() as f64);
        let ham = kpoints
            .par_iter()
            .try_fold(
                || Array3::<Complex<f64>>::zeros((target_ham_r.nrows(), nsta, nsta)),
                |mut partial, kvec| -> Result<Array3<Complex<f64>>> {
                    let h_eff = self.floquet_effective_ham_onek_lattice(
                        kvec,
                        drive,
                        options.order,
                        harmonic_max,
                        has_time_dependence,
                        &harmonic_cache,
                    )?;
                    for (i_r, r_vec) in target_ham_r.outer_iter().enumerate() {
                        let phase = inverse_bloch_phase::<DIM, _>(&r_vec, kvec) * norm;
                        let mut block = partial.index_axis_mut(Axis(0), i_r);
                        crate::ndarray_lapack::zaxpy(
                            phase,
                            h_eff.as_slice().unwrap(),
                            block.as_slice_mut().unwrap(),
                        );
                    }
                    Ok(partial)
                },
            )
            .try_reduce(
                || Array3::<Complex<f64>>::zeros((target_ham_r.nrows(), nsta, nsta)),
                |mut left, right| -> Result<Array3<Complex<f64>>> {
                    left.zip_mut_with(&right, |a, b| *a += *b);
                    Ok(left)
                },
            )?;

        let mut ham = ham;

        enforce_real_space_hermiticity(&mut ham, &target_ham_r)?;

        let mut model = Model::<SPIN, DIM, NoRMatrix>::tb_model_with_state_centres(
            self.lat.clone(),
            self.orb.clone(),
            Some(self.atoms.clone()),
        )?;
        model.ham = ham;
        model.hamR = target_ham_r;
        model.orb_projection = self.orb_projection.clone();

        Ok(model)
    }

    /// van Vleck effective model through order three in inverse frequency.
    /// No photon cutoff, time-sampling count, or k-mesh is required.
    ///
    /// Both position data types use their full time-dependent coupling.
    /// The driven Fourier blocks are combined on a zero-aliasing FFT grid.
    /// Through order two the expansion is:
    ///
    /// ```math
    /// T_{\mathrm{eff}}(R)
    /// =
    /// T_0(R)
    /// +
    /// \sum_{n=1}^{n_{\max}} \frac{[T_{-n},T_n](R)}{n\,W}
    /// +T_{\mathrm{eff}}^{(2)}(R),\qquad W=\hbar\Omega_0,
    /// ```
    ///
    /// The static block `T_0` is the driven time average.
    /// The second-order term is
    ///
    /// ```math
    /// T_{\rm eff}^{(2)}=
    /// \sum_{m\ne0}\frac{[T_{-m},[T_0,T_m]]}{2m^2W^2}
    /// +\sum_{\substack{m\ne0,m'\ne0\\m'\ne m}}
    /// \frac{[T_{-m'},[T_{m'-m},T_m]]}{3mm'W^2}.
    /// ```
    ///
    /// `options.order = 0` returns the time average. Let `h = harmonic_max`
    /// (default 2), an **input** cutoff: `H_m` is kept for `|m| <= h` and zero
    /// otherwise. At order 2 the outer indices and the mixed difference `m'-m`
    /// are all bounded by `h`. Order 3 adds the cubic van Vleck expression with
    /// generator windows `±h` for `A` and `±2h` for the generated `B`/`C`
    /// tables; those are generated, not read, so the result is the complete
    /// cubic coefficient of the bandlimited input. Converge `h` for the input
    /// truncation itself. The spatial support can reach fourfold sums.
    /// The origin-first output support is determined automatically. The input
    /// Atom/orbital labels, every state centre (including unequal spin partners),
    /// and the bare position matrix are retained; position blocks on generated
    /// rows are zero, not micromotion dressed.
    ///
    /// This is an off-resonant approximation, not the enlarged Sambe model
    /// returned by [`Floquet::floquet_model`]. The FFT assumes Hermitian
    /// input hopping blocks as produced by the model builders.
    ///
    /// OpenBLAS and MKL builds can process multiple FFT slices concurrently
    /// within the memory budget. Only the correction is stored on the full
    /// grid; each active slice has separate harmonic scratch. Set BLAS
    /// threads to one when using multiple Rayon threads.
    ///
    /// # Errors
    /// Returns an error for invalid input, unsupported frequency scales or
    /// harmonic ranges, unresolved coefficients, an unrepresentable support,
    /// or a k-space working set beyond the hard memory limit.
    pub fn floquet_effective_model(
        &self,
        drive: &FloquetDrive,
        options: Option<&FloquetEffectiveOptions>,
    ) -> Result<Model<SPIN, DIM, R>> {
        let defaults = FloquetEffectiveOptions::default();
        let options = options.unwrap_or(&defaults);
        let (harmonic_cache, harmonic_max, has_time_dependence) =
            self.effective_harmonics(drive, options)?;
        self.floquet_effective_model_kspace(
            drive,
            &harmonic_cache,
            options.order,
            harmonic_max,
            has_time_dependence,
        )
    }

    /// Experimental finite-order van Vleck model using Bernoulli recursion.
    ///
    /// Unlike [`Self::floquet_effective_model`], this accepts finite orders above
    /// three. `harmonic_max = h` is the same **input** harmonic cutoff as in the
    /// optimized path: the driven coefficients with `|m| <= h` are retained and
    /// all others are zero, while harmonics generated inside the recurrence are
    /// kept in full, never clipped back to `h`. For `order <= 3` the two
    /// independent implementations therefore agree at the same `(order, h)` up
    /// to round-off. Converge `h` independently of `order`; neither is a Sambe
    /// sector cutoff.
    ///
    /// The zero-average anti-Hermitian generator is solved order by order with
    /// normalized Bernoulli coefficients. Reused commutator tables avoid an
    /// explicit enumeration of nested harmonic sums. Only the finite requested
    /// order is evaluated: this does not sum an infinite series or guarantee
    /// convergence as the order increases. The existing optimized method is
    /// normally preferable through order three.
    ///
    /// The spatial FFT resolves every Minkowski layer through `order + 1` when
    /// `h > 0`. Metadata, state centres, and the bare position operator are
    /// preserved just as in [`Self::floquet_effective_model`]; no observable
    /// micromotion dressing is returned. With full position coupling the input
    /// coefficients themselves depend on `W`, so formal inverse-frequency
    /// order is not automatically an asymptotic error estimate at fixed drive.
    ///
    /// # Example
    /// ```no_run
    /// # use Rustb::*;
    /// # fn high_order(model: &Model<false, 2>, drive: &FloquetDrive) -> Result<()> {
    /// let options = FloquetEffectiveOptions::new().with_order(5).with_harmonic_max(3);
    /// let effective = model.floquet_effective_recursive_model(drive, Some(&options))?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    /// Rejects invalid input, unrepresentable index ranges or Bernoulli
    /// coefficients, non-finite `H/W` normalization or final corrections, and
    /// working sets beyond the 64 GiB budget. There is no fixed formula-order
    /// cap; available memory and `f64` arithmetic still limit attainable orders.
    /// This budget covers retained harmonic/FFT/recursion buffers, not all
    /// coefficient-generation temporaries or the caller's allocations.
    /// Ordinary recurrence arithmetic permits subnormal values and underflow;
    /// detection of intermediate underflow/overflow loss or cancellation is not
    /// guaranteed. A finite result is not an accuracy certificate: rescale
    /// extreme inputs and check cutoff/order convergence independently.
    pub fn floquet_effective_recursive_model(
        &self,
        drive: &FloquetDrive,
        options: Option<&FloquetEffectiveOptions>,
    ) -> Result<Model<SPIN, DIM, R>> {
        let defaults = FloquetEffectiveOptions::default();
        self.floquet_effective_recursive_kspace(drive, options.unwrap_or(&defaults))
    }

    /// Scan pairs of van Vleck `(order, harmonic_max)` for the same uniform drive.
    ///
    /// The callback receives a complete real-space model for each pair, in
    /// input order. Pairs may repeat or decrease in either parameter. There
    /// is no requirement to retain earlier models, and the callback can
    /// stop the sweep by returning an error. An empty sweep is a no-op.
    ///
    /// Harmonic coefficients are prepared once through the largest required
    /// window. Compatible FFT grids share forward transforms and low-order
    /// commutators where the working-set budget permits. Otherwise the pairs
    /// run on their own grids using the shared harmonic cache. The estimates
    /// cover the retained cache, FFT buffers, and one current output; they
    /// are not a cap on process RSS or temporary coefficient-generation work.
    /// When harmonic preparation falls back to a time grid, separate windows
    /// keep their own sampling to avoid amplifying a change in numerical error.
    /// Results have the same truncation as [`Self::floquet_effective_model`], up to numerical
    /// roundoff, and are not a change to the Sambe photon cutoff.
    ///
    /// # Example
    /// ```no_run
    /// # use Rustb::*;
    /// # fn scan(model: &Model<false, 2>, drive: &FloquetDrive) -> Result<()> {
    /// model.floquet_effective_sweep(drive, &[(1, 4), (2, 2), (2, 4), (3, 4)], |(order, h), eff| {
    ///     println!("order={order}, harmonic_max={h}, rows={}", eff.hamR.nrows());
    ///     Ok(())
    /// })?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    /// Invalid pairs or failures preparing the shared harmonic window are
    /// reported before any callback. Model, numerical, memory-budget, and
    /// callback errors stop the sweep.
    pub fn floquet_effective_sweep(
        &self,
        drive: &FloquetDrive,
        requests: &[(usize, isize)],
        mut visit: impl FnMut((usize, isize), &Model<SPIN, DIM, R>) -> Result<()>,
    ) -> Result<()> {
        self.floquet_effective_sweep_owned(drive, requests, |key, output| visit(key, &output))
    }

    pub(crate) fn floquet_effective_sweep_owned(
        &self,
        drive: &FloquetDrive,
        requests: &[(usize, isize)],
        mut visit: impl FnMut((usize, isize), Model<SPIN, DIM, R>) -> Result<()>,
    ) -> Result<()> {
        if requests.is_empty() {
            return Ok(());
        }
        let has_ac = drive_has_ac_components(drive);
        let cache_max = self.effective_sweep_cache_max(requests, has_ac)?;
        let mut cache = self.effective_harmonics_for_window(drive, cache_max, has_ac)?;
        if !has_ac || !cache.used_time_grid {
            return self.floquet_effective_sweep_kspace(drive, &cache, has_ac, requests, visit);
        }
        // Changing the requested window can switch a link between Bessel
        // enumeration and a DFT. The latter's absolute roundoff can be
        // amplified by inverse powers of W even in an allowed harmonic.
        let mut remaining = requests;
        while let Some(&(order, h)) = remaining.first() {
            let window = effective_cache_max(order, h);
            let len = remaining
                .iter()
                .take_while(|&&(order, h)| effective_cache_max(order, h) == window)
                .count();
            if cache.harmonic_max != window {
                drop(cache);
                cache = self.effective_harmonics_for_window(drive, window, has_ac)?;
            }
            self.floquet_effective_sweep_kspace(
                drive,
                &cache,
                has_ac,
                &remaining[..len],
                &mut visit,
            )?;
            remaining = &remaining[len..];
        }
        Ok(())
    }

    /// Validate the request windows and the largest cache layout without building the cache.
    pub(crate) fn effective_sweep_cache_max(
        &self,
        requests: &[(usize, isize)],
        has_ac: bool,
    ) -> Result<isize> {
        let cache_max = requests.iter().try_fold(0, |largest, &(order, h)| {
            validate_effective_window(order, h)?;
            let span = if has_ac {
                effective_cache_max(order, h)
            } else {
                0
            };
            Ok::<_, TbError>(largest.max(span))
        })?;
        let cache_bytes =
            validate_effective_cache_layout(cache_max, self.hamR.nrows(), self.nsta())?;
        if cache_bytes as u128 > kspace::KSPACE_MEMORY_HARD_LIMIT {
            return Err(TbError::Other(format!(
                "the shared Floquet sweep harmonic cache needs {:.1} GiB, exceeding the sweep memory budget",
                cache_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            )));
        }
        Ok(cache_max)
    }

    fn effective_harmonics(
        &self,
        drive: &FloquetDrive,
        options: &FloquetEffectiveOptions,
    ) -> Result<(FloquetHarmonicCache, isize, bool)> {
        let order = options.order;
        let h = options.harmonic_max;
        validate_effective_window(order, h)?;
        if let Some(target) = &options.target_hamR {
            return Err(TbError::Other(format!(
                "FloquetEffectiveOptions.target_hamR is not supported by the production path: the effective support is determined automatically (got {} target vectors)",
                target.nrows()
            )));
        }
        let has_ac = drive_has_ac_components(drive);
        let cache_max = if has_ac {
            effective_cache_max(order, h)
        } else {
            0
        };
        let cache = self.effective_harmonics_for_window(drive, cache_max, has_ac)?;
        Ok((cache, h, has_ac))
    }

    fn effective_harmonics_for_window(
        &self,
        drive: &FloquetDrive,
        cache_max: isize,
        has_ac: bool,
    ) -> Result<FloquetHarmonicCache> {
        self.validate()?;
        validate_floquet_drive::<DIM>(drive)?;
        if R::HAS_RMATRIX {
            self.validate_floquet_position()?;
        }
        validate_effective_support::<DIM>(&self.hamR)?;
        let static_drive;
        let cache_drive = if has_ac {
            drive
        } else {
            static_drive = static_component_drive(drive);
            &static_drive
        };
        validate_effective_cache_layout(cache_max, self.hamR.nrows(), self.nsta())?;
        if R::HAS_RMATRIX {
            self.position_harmonic_cache(cache_drive, cache_max)
        } else {
            validate_link_resolvability(self, cache_drive, -cache_max, cache_max)?;
            Ok(self.floquet_harmonic_cache(
                cache_drive,
                -cache_max,
                cache_max,
                &PeierlsFourierMethod::Bessel {
                    cutoff_margin: BESSEL_CUTOFF_MARGIN,
                },
            ))
        }
    }

    fn floquet_effective_output(
        &self,
        ham: Array3<Complex<f64>>,
        ham_r: Array2<isize>,
    ) -> Result<Model<SPIN, DIM, R>> {
        let rmatrix = self.floquet_output_position(&ham_r, self.nsta(), None)?;
        let model = Model {
            lat: self.lat.clone(),
            orb: self.orb.clone(),
            atoms: self.atoms.clone(),
            orb_projection: self.orb_projection.clone(),
            ham,
            hamR: ham_r,
            rmatrix,
        };
        model.validate()?;
        Ok(model)
    }

    /// Direct k-space assembly of the effective Hamiltonian at one k point.
    ///
    /// This is the independent reference for the streaming FFT engine: it
    /// evaluates the literal Fourier blocks and their commutators instead of
    /// convolving real-space blocks. Orders 0 through 3 are supported; the
    /// cubic branch transcribes the generator windows and time averages of
    /// [`Model::floquet_effective_model`] directly, so it also cross-checks
    /// the production assembly's index rearrangement.
    ///
    /// `harmonic_max` must be non-negative, and `harmonic_cache` must cover
    /// `±cache_max`, where `cache_max` is
    /// `effective_cache_max(order, harmonic_max)` for a time-dependent drive
    /// and `0` otherwise, so the span is the input cutoff `harmonic_max`. Both
    /// conditions are rejected with [`TbError::Other`] instead of an
    /// out-of-range read.
    #[cfg(test)]
    fn floquet_effective_ham_onek_lattice<S: Data<Elem = f64>>(
        &self,
        kvec: &ArrayBase<S, Ix1>,
        drive: &FloquetDrive,
        order: usize,
        harmonic_max: isize,
        has_time_dependence: bool,
        harmonic_cache: &FloquetHarmonicCache,
    ) -> Result<Array2<Complex<f64>>> {
        if order > 3 {
            return Err(TbError::Other(format!(
                "the k-space effective oracle supports orders 0 through 3, got {order}"
            )));
        }
        check_effective_harmonic_max(harmonic_max)?;
        let cache_max = if has_time_dependence {
            effective_cache_max(order, harmonic_max)
        } else {
            0
        };
        if harmonic_cache.harmonic_min > -cache_max || harmonic_cache.harmonic_max < cache_max {
            return Err(TbError::Other(format!(
                "the k-space effective oracle needs harmonics through {cache_max}, but the \
                 cache covers [{}, {}]",
                harmonic_cache.harmonic_min, harmonic_cache.harmonic_max
            )));
        }
        let harmonics: Vec<Array2<Complex<f64>>> = (-cache_max..=cache_max)
            .map(|harmonic| {
                self.floquet_cached_harmonic_onek(kvec, harmonic, Gauge::Lattice, harmonic_cache)
            })
            .collect();
        let nsta = self.nsta();
        let harmonic =
            |index: isize| -> &Array2<Complex<f64>> { &harmonics[(index + cache_max) as usize] };
        let mut h_eff = harmonic(0).clone();

        let inverse_omega = drive.omega0_ev.recip();
        if order >= 1 && has_time_dependence {
            for n in 1..=harmonic_max {
                let comm = matrix_commutator(harmonic(-n), harmonic(n));
                accumulate_scaled_matrix(&mut h_eff, &comm, inverse_omega / (n as f64))?;
            }
        }

        if order >= 2 && has_time_dependence {
            let inverse_omega_squared = inverse_omega * inverse_omega;
            let signed_harmonics = (-harmonic_max..=harmonic_max)
                .filter(|index| *index != 0)
                .collect::<Vec<_>>();
            for &m in &signed_harmonics {
                let inner = matrix_commutator(harmonic(0), harmonic(m));
                let outer = matrix_commutator(harmonic(-m), &inner);
                accumulate_scaled_matrix(
                    &mut h_eff,
                    &outer,
                    inverse_omega_squared / (2.0 * (m as f64).powi(2)),
                )?;
            }
            for &m in &signed_harmonics {
                for &m_prime in &signed_harmonics {
                    // H_(m'-m) is outside the input cutoff: the term is zero.
                    if m_prime == m || (m_prime - m).abs() > harmonic_max {
                        continue;
                    }
                    let inner = matrix_commutator(harmonic(m_prime - m), harmonic(m));
                    let outer = matrix_commutator(harmonic(-m_prime), &inner);
                    accumulate_scaled_matrix(
                        &mut h_eff,
                        &outer,
                        inverse_omega_squared / (3.0 * (m as f64) * (m_prime as f64)),
                    )?;
                }
            }
        }

        if order >= 3 && has_time_dependence {
            // Independent transcription of the cubic zero-mean-generator
            // coefficient, written in the time-average form
            //   <[X, A]> = sum_q [X_{-q}, A_q]
            // instead of the production assembly's q -> -q rearrangement.
            // With V = H(t) - H_0:
            //   A_m = H_m / m                        (0 < |m| <= h)
            //   C   = [V, A]
            //   B_m = [H_0 + V/2, A]_m / m           (0 < |m| <= 2h)
            //   K3  = <[C, B]/12 + [[H_0/2 + V/3, B] + [C, A]/24
            //                       + [C_0, A]/12, A]>
            let h = harmonic_max;
            let zero = Array2::<Complex<f64>>::zeros((nsta, nsta));
            let slot = |value: isize| (value + 2 * h) as usize;
            let mut c = vec![zero.clone(); (4 * h + 1) as usize];
            for q in -2 * h..=2 * h {
                let mut sum = zero.clone();
                for m in (-h..=h).filter(|m| *m != 0 && *m != q && (q - m).abs() <= h) {
                    let inner = matrix_commutator(harmonic(q - m), harmonic(m));
                    accumulate_scaled_matrix(&mut sum, &inner, 1.0 / m as f64)?;
                }
                c[slot(q)] = sum;
            }
            let mut b = vec![zero.clone(); (4 * h + 1) as usize];
            for q in (-2 * h..=2 * h).filter(|q| *q != 0) {
                let mut sum = c[slot(q)].clone();
                sum.mapv_inplace(|value| value * (0.5 / q as f64));
                if q.abs() <= h {
                    let inner = matrix_commutator(harmonic(0), harmonic(q));
                    accumulate_scaled_matrix(&mut sum, &inner, 1.0 / ((q * q) as f64))?;
                }
                b[slot(q)] = sum;
            }
            let mut k3 = zero.clone();
            for q in (-2 * h..=2 * h).filter(|q| *q != 0) {
                let inner = matrix_commutator(&c[slot(-q)], &b[slot(q)]);
                accumulate_scaled_matrix(&mut k3, &inner, 1.0 / 12.0)?;
            }
            let mut x = vec![zero.clone(); (2 * h + 1) as usize];
            for q in (-h..=h).filter(|q| *q != 0) {
                let mut sum = matrix_commutator(harmonic(0), &b[slot(q)]);
                sum.mapv_inplace(|value| value * 0.5);
                for m in (-2 * h..=2 * h).filter(|m| *m != 0 && *m != q && (q - m).abs() <= h) {
                    let inner = matrix_commutator(harmonic(q - m), &b[slot(m)]);
                    accumulate_scaled_matrix(&mut sum, &inner, 1.0 / 3.0)?;
                }
                for m in (-h..=h).filter(|m| *m != 0) {
                    let inner = matrix_commutator(&c[slot(q - m)], harmonic(m));
                    accumulate_scaled_matrix(&mut sum, &inner, 1.0 / (24.0 * m as f64))?;
                }
                let inner = matrix_commutator(&c[slot(0)], harmonic(q));
                accumulate_scaled_matrix(&mut sum, &inner, 1.0 / (12.0 * q as f64))?;
                x[(q + h) as usize] = sum;
            }
            for q in (-h..=h).filter(|q| *q != 0) {
                let inner = matrix_commutator(&x[(-q + h) as usize], harmonic(q));
                accumulate_scaled_matrix(&mut k3, &inner, 1.0 / q as f64)?;
            }
            accumulate_scaled_matrix(
                &mut h_eff,
                &k3,
                inverse_omega * inverse_omega * inverse_omega,
            )?;
        }

        Ok(h_eff)
    }

    /// Build the `n`-th Fourier block `H^(n)(k)` from the precomputed cache.
    ///
    /// For each R-vector, multiplies the cached block `t * C_n(d)` by the Bloch
    /// phase `exp(2πi k·R)` via `zaxpy`.  The [`Gauge`] selects between the
    /// lattice gauge (raw Fourier sum) and the atom gauge (with orbital-position
    /// phases applied).
    #[cfg(test)]
    fn floquet_cached_harmonic_onek<S: Data<Elem = f64>>(
        &self,
        kvec: &ArrayBase<S, Ix1>,
        n: isize,
        gauge: Gauge,
        harmonic_cache: &FloquetHarmonicCache,
    ) -> Array2<Complex<f64>> {
        let nsta = self.nsta();
        let mut ham_n = Array2::<Complex<f64>>::zeros((nsta, nsta));
        let i_n = harmonic_cache.harmonic_index(n);
        let ham_n_slice = ham_n.as_slice_mut().unwrap();

        for i_r in 0..self.hamR.nrows() {
            let r_vec = self.hamR.row(i_r);
            let bloch = bloch_phase::<DIM, S>(&r_vec, kvec);
            let block = harmonic_cache.blocks.slice(s![i_n, i_r, .., ..]);
            crate::ndarray_lapack::zaxpy(bloch, block.as_slice().unwrap(), ham_n_slice);
        }

        match gauge {
            Gauge::Lattice => ham_n,
            Gauge::Atom => self.apply_atom_gauge(kvec, ham_n),
        }
    }

    fn link_displacement_cartesian(
        &self,
        i_state: usize,
        j_state: usize,
        r_vec: &ArrayView1<'_, isize>,
    ) -> Array1<f64> {
        link_displacement_cartesian(
            &self.lat,
            self.orb.row(i_state),
            self.orb.row(j_state),
            *r_vec,
        )
    }

    /// Real-space blocks of `a_i partial_{k_i} H_0` in the fixed Wannier
    /// (atomic) gauge, with Cartesian momentum derivatives.
    fn cartesian_gradient_contraction_blocks(
        &self,
        amplitude: &Array1<Complex<f64>>,
    ) -> Result<Array3<Complex<f64>>> {
        debug_assert_eq!(amplitude.len(), DIM);
        let nsta = self.nsta();
        let mut blocks = Array3::<Complex<f64>>::zeros(self.ham.raw_dim());
        for i_r in 0..self.hamR.nrows() {
            let r_vec = self.hamR.row(i_r);
            for i in 0..nsta {
                for j in 0..nsta {
                    let hopping = self.ham[[i_r, i, j]];
                    if hopping.re == 0.0 && hopping.im == 0.0 {
                        continue;
                    }
                    let d_cart = self.link_displacement_cartesian(i, j, &r_vec);
                    let projection = amplitude
                        .iter()
                        .zip(d_cart.iter())
                        .fold(Complex::new(0.0, 0.0), |sum, (a, d)| sum + *a * *d);
                    let value = Complex::new(0.0, 1.0) * projection * hopping;
                    if !value.re.is_finite() || !value.im.is_finite() {
                        return Err(TbError::Other(format!(
                            "floquet_effective_q_model Cartesian gradient overflowed at hopping \
                             row {i_r}, state pair ({i}, {j})"
                        )));
                    }
                    blocks[[i_r, i, j]] = value;
                }
            }
        }
        Ok(blocks)
    }

    #[cfg(test)]
    fn apply_atom_gauge<S: Data<Elem = f64>>(
        &self,
        kvec: &ArrayBase<S, Ix1>,
        mut ham: Array2<Complex<f64>>,
    ) -> Array2<Complex<f64>> {
        let nsta = self.nsta();
        let phase = self
            .orb
            .dot(kvec)
            .mapv(|tau_dot_k| Complex::new(0.0, TAU * tau_dot_k).exp());

        for i in 0..nsta {
            let left = phase[i].conj();
            for j in 0..nsta {
                ham[[i, j]] *= left * phase[j];
            }
        }
        ham
    }
}

#[inline]
fn floquet_basis_indices<const SPIN: bool>(
    nsta: usize,
    norb: usize,
    n_sector: usize,
) -> Vec<Vec<usize>> {
    (0..n_sector)
        .map(|sector_index| {
            (0..nsta)
                .map(|state_index| {
                    floquet_basis_index::<SPIN>(sector_index, state_index, nsta, norb, n_sector)
                })
                .collect()
        })
        .collect()
}

#[inline]
fn floquet_basis_index<const SPIN: bool>(
    sector_index: usize,
    state_index: usize,
    nsta: usize,
    norb: usize,
    n_sector: usize,
) -> usize {
    if SPIN {
        let spin = state_index / norb;
        let orbital = state_index % norb;
        spin * n_sector * norb + sector_index * norb + orbital
    } else {
        sector_index * nsta + state_index
    }
}

#[inline]
/// Fold a finite energy into `[-omega0_ev/2, omega0_ev/2)`.
/// The frequency must be finite and positive, as validated by Floquet APIs.
pub fn fold_quasienergy(energy: f64, omega0_ev: f64) -> f64 {
    // A signed remainder preserves tiny negative energies even when omega is
    // huge. Compare the two distances instead of halving omega: the latter
    // can underflow or round the half-zone incorrectly for subnormal inputs.
    let reduced = energy % omega0_ev;
    if reduced >= 0.0 && reduced >= omega0_ev - reduced {
        reduced - omega0_ev
    } else if reduced < 0.0 && -reduced > omega0_ev + reduced {
        reduced + omega0_ev
    } else {
        reduced
    }
}

#[cfg(test)]
fn validate_floquet_input<
    const DIM: usize,
    S: Data<Elem = f64>,
    R: RMatrixData,
    const SPIN: bool,
>(
    model: &Model<SPIN, DIM, R>,
    kvec: &ArrayBase<S, Ix1>,
    drive: &FloquetDrive,
    trunc: &FloquetTruncation,
) -> Result<()> {
    if kvec.len() != DIM {
        return Err(TbError::KVectorLengthMismatch {
            expected: DIM,
            actual: kvec.len(),
        });
    }
    if kvec.iter().any(|x| !x.is_finite()) {
        return Err(TbError::Other(
            "Floquet k coordinates must be finite".into(),
        ));
    }
    if model.lat.nrows() != DIM || model.lat.ncols() != DIM {
        return Err(TbError::InvalidArrayShape {
            expected: vec![DIM, DIM],
            found: vec![model.lat.nrows(), model.lat.ncols()],
        });
    }
    validate_floquet_drive::<DIM>(drive)?;
    validate_floquet_truncation(trunc)
}

pub(crate) fn validate_floquet_drive<const DIM: usize>(drive: &FloquetDrive) -> Result<()> {
    if !drive.omega0_ev.is_finite() || drive.omega0_ev <= 0.0 {
        return Err(TbError::InvalidEnergyRange {
            min: 0.0,
            max: drive.omega0_ev,
        });
    }
    for (im, mode) in drive.modes.iter().enumerate() {
        if mode.a_complex.len() != DIM {
            return Err(TbError::DimensionMismatch {
                context: format!("FloquetDrive.modes[{im}].a_complex"),
                expected: DIM,
                found: mode.a_complex.len(),
            });
        }
        if mode
            .a_complex
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err(TbError::Other(format!(
                "FloquetDrive.modes[{im}].a_complex contains non-finite values"
            )));
        }
    }
    Ok(())
}

fn validate_floquet_truncation(trunc: &FloquetTruncation) -> Result<()> {
    if trunc.n_max < 0 {
        return Err(TbError::Other(format!(
            "FloquetTruncation.n_max must be non-negative, got {}",
            trunc.n_max
        )));
    }
    trunc.n_sector()?;
    trunc
        .n_max
        .checked_mul(4)
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| TbError::Other("Floquet harmonic range overflows".into()))?;
    Ok(())
}

// Check every Sambe array extent before allocating, and check that each link
// is either exactly representable by the Bessel ladder or resolvable by the
// per-link time grid it falls back to.  The Sambe path takes no time-grid
// parameter any more, so there is nothing to compare a sampling count against;
// what remains is the "never return silently aliased coefficients" guarantee.
fn validate_sambe_allocation<const SPIN: bool, const DIM: usize, R: RMatrixData>(
    model: &Model<SPIN, DIM, R>,
    drive: &FloquetDrive,
    trunc: &FloquetTruncation,
) -> Result<()> {
    model.validate()?;
    let n_sector = trunc.n_sector()?;
    let total = model
        .nsta()
        .checked_mul(n_sector)
        .ok_or_else(|| TbError::Other("Floquet matrix dimension overflows".into()))?;
    let harmonic_count = (4 * trunc.n_max + 1) as usize; // checked by truncation validation
    validate_sambe_layout::<DIM, R>(model.hamR.nrows(), total, model.nsta(), harmonic_count)?;
    if R::HAS_RMATRIX {
        model.validate_floquet_position()
    } else {
        validate_link_resolvability(model, drive, -2 * trunc.n_max, 2 * trunc.n_max)
    }
}

fn validate_sambe_layout<const DIM: usize, R: RMatrixData>(
    n_r: usize,
    total: usize,
    nsta: usize,
    harmonic_count: usize,
) -> Result<()> {
    let n_r = n_r
        .checked_add(1)
        .ok_or_else(|| TbError::Other("Floquet translation count overflows".into()))?;
    for shape in [
        vec![n_r, total, total],
        vec![harmonic_count, n_r, nsta, nsta],
        vec![total, DIM],
        vec![if R::HAS_RMATRIX { n_r } else { 0 }, DIM, total, total],
    ] {
        shape
            .into_iter()
            .try_fold(size_of::<Complex<f64>>(), |bytes, n| bytes.checked_mul(n))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| {
                TbError::Other("Floquet array size exceeds the addressable range".into())
            })?;
    }
    Ok(())
}

fn validate_floquet_time_samples(n_time: usize) -> Result<()> {
    if n_time == 0 {
        return Err(TbError::Other(
            "Floquet n_time must be positive".to_string(),
        ));
    }
    Ok(())
}

fn validate_effective_window(order: usize, h: isize) -> Result<()> {
    if order > 3 {
        return Err(TbError::Other(format!(
            "FloquetEffectiveOptions.order must be 0, 1, 2, or 3, got {order}"
        )));
    }
    check_effective_harmonic_max(h)
}

fn effective_harmonic_max(options: &FloquetEffectiveOptions) -> Result<isize> {
    check_effective_harmonic_max(options.harmonic_max)?;
    Ok(options.harmonic_max)
}

fn check_effective_harmonic_max(harmonic_max: isize) -> Result<()> {
    if harmonic_max < 0 {
        return Err(TbError::Other(format!(
            "FloquetEffectiveOptions.harmonic_max must be non-negative, got {harmonic_max}"
        )));
    }
    Ok(())
}

/// Harmonic cache span the optimized and recursive paths read.
///
/// `harmonic_max` is the input cutoff for both, and the recursion has no fixed
/// formula-order cap, so the span never depends on the order above zero.
fn effective_cache_max(order: usize, harmonic_max: isize) -> isize {
    if order == 0 { 0 } else { harmonic_max }
}

fn validate_effective_cache_layout(cache_max: isize, n_r: usize, nsta: usize) -> Result<usize> {
    let harmonic_count = cache_max
        .checked_mul(2)
        .and_then(|value| value.checked_add(1))
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| {
            TbError::Other("the effective harmonic range is too large to index safely".to_string())
        })?;
    let elements = harmonic_count
        .checked_mul(n_r)
        .and_then(|value| value.checked_mul(nsta))
        .and_then(|value| value.checked_mul(nsta))
        .ok_or_else(|| {
            TbError::Other(
                "the effective harmonic cache shape exceeds addressable memory".to_string(),
            )
        })?;
    let bytes = elements
        .checked_mul(std::mem::size_of::<Complex<f64>>())
        .ok_or_else(|| {
            TbError::Other(
                "the effective harmonic cache byte size exceeds addressable memory".to_string(),
            )
        })?;
    if bytes > isize::MAX as usize {
        return Err(TbError::Other(
            "the effective harmonic cache byte size exceeds isize::MAX".to_string(),
        ));
    }
    Ok(bytes)
}

pub(crate) fn drive_has_ac_components(drive: &FloquetDrive) -> bool {
    // Cartesian cancellation cannot certify link-local cancellation: a rounded
    // zero could erase an ordinary physical phase. Let the scalar backend sum
    // all nonzero AC modes after projection instead.
    drive
        .modes
        .iter()
        .any(|mode| mode.harmonic != 0 && mode.a_complex.iter().any(|a| a.re != 0.0 || a.im != 0.0))
}

fn static_component_drive(drive: &FloquetDrive) -> FloquetDrive {
    // Keep DC projections mode-local: Cartesian summation can discard a
    // small physical phase before a large cancelling vector is projected.
    let modes = drive
        .modes
        .iter()
        .filter(|mode| mode.harmonic == 0)
        .map(|mode| LightMode::new(0, mode.a_complex.mapv(|a| Complex::new(a.re, 0.0))))
        .collect();
    FloquetDrive::with_modes(drive.omega0_ev, modes)
}

#[cfg(test)]
fn validate_effective_options<const DIM: usize>(
    k_mesh: &[usize; DIM],
    options: &FloquetEffectiveOptions,
) -> Result<()> {
    if options.order > 2 {
        return Err(TbError::Other(format!(
            "Legacy Floquet reference supports only orders 0, 1, and 2, got {}",
            options.order
        )));
    }
    for (axis, &n) in k_mesh.iter().enumerate() {
        if n == 0 {
            return Err(TbError::Other(format!(
                "FloquetEffectiveOptions.k_mesh[{axis}] must be positive"
            )));
        }
    }
    effective_harmonic_max(options)?;
    if let Some(target_ham_r) = &options.target_hamR {
        validate_target_hamr::<DIM>(target_ham_r)?;
    }
    Ok(())
}

/// Require unique translations that are closed under negation.
///
/// The effective-model paths accumulate blocks in a map keyed by translation
/// and later enforce Hermiticity by pairing every `R` with `-R`; a duplicate or
/// unpaired vector would make either path ambiguous.
fn validate_effective_support<const DIM: usize>(support: &Array2<isize>) -> Result<()> {
    let mut seen = std::collections::BTreeSet::<Vec<isize>>::new();
    for row in support.outer_iter() {
        let vector = row.to_vec();
        if !seen.insert(vector.clone()) {
            return Err(TbError::Other(format!(
                "the effective model needs unique hopping translations, but R={vector:?} appears more than once"
            )));
        }
    }
    for vector in &seen {
        let negated = vector
            .iter()
            .map(|value| {
                value.checked_neg().ok_or_else(|| {
                    TbError::Other(format!(
                        "the effective model cannot negate the translation R={vector:?}"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if !seen.contains(&negated) {
            return Err(TbError::MissingHermitianConjugateHopping {
                r: Array1::from(vector.clone()),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
fn validate_target_hamr<const DIM: usize>(target_ham_r: &Array2<isize>) -> Result<()> {
    if target_ham_r.ncols() != DIM {
        return Err(TbError::InvalidArrayShape {
            expected: vec![target_ham_r.nrows(), DIM],
            found: vec![target_ham_r.nrows(), target_ham_r.ncols()],
        });
    }
    if target_ham_r.nrows() == 0 {
        return Err(TbError::Other(
            "target_hamR must contain at least one R vector".to_string(),
        ));
    }
    for i_r in 0..target_ham_r.nrows() {
        let r = target_ham_r.row(i_r).to_owned();
        if (0..i_r).any(|j_r| {
            target_ham_r
                .row(j_r)
                .iter()
                .zip(r.iter())
                .all(|(left, right)| left == right)
        }) {
            return Err(TbError::Other(format!(
                "target_hamR contains the duplicate vector R={:?}",
                r.to_vec()
            )));
        }
        let neg_r = r.mapv(|x| -x);
        if find_R(target_ham_r, &neg_r).is_none() {
            return Err(TbError::MissingHermitianConjugateHopping { r });
        }
    }
    Ok(())
}

#[cfg(test)]
#[inline]
fn matrix_commutator(a: &Array2<Complex<f64>>, b: &Array2<Complex<f64>>) -> Array2<Complex<f64>> {
    a.dot(b) - b.dot(a)
}

#[cfg(test)]
fn accumulate_scaled_matrix(
    target: &mut Array2<Complex<f64>>,
    source: &Array2<Complex<f64>>,
    scale: f64,
) -> Result<()> {
    if source
        .iter()
        .all(|value| value.re == 0.0 && value.im == 0.0)
    {
        return Ok(());
    }
    if !scale.is_finite() {
        return Err(TbError::Other(
            "a van Vleck frequency scaling factor is non-finite; increase omega0_ev or lower the requested order"
                .to_string(),
        ));
    }
    target.scaled_add(Complex::new(scale, 0.0), source);
    Ok(())
}

#[cfg(test)]
fn bloch_phase<const DIM: usize, S: Data<Elem = f64>>(
    r_vec: &ArrayView1<'_, isize>,
    kvec: &ArrayBase<S, Ix1>,
) -> Complex<f64> {
    let mut r_dot_k = 0.0;
    for a in 0..DIM {
        r_dot_k += r_vec[a] as f64 * kvec[a];
    }
    Complex::new(0.0, TAU * r_dot_k).exp()
}

#[cfg(test)]
fn inverse_bloch_phase<const DIM: usize, S: Data<Elem = f64>>(
    r_vec: &ArrayView1<'_, isize>,
    kvec: &ArrayBase<S, Ix1>,
) -> Complex<f64> {
    bloch_phase::<DIM, S>(r_vec, kvec).conj()
}

#[cfg(test)]
fn floquet_uniform_kmesh<const DIM: usize>(mesh: &[usize; DIM]) -> Vec<Array1<f64>> {
    let n_total = mesh.iter().product();
    let mut points = Vec::with_capacity(n_total);
    for mut linear in 0..n_total {
        let mut k = Array1::<f64>::zeros(DIM);
        for a in (0..DIM).rev() {
            let n = mesh[a];
            let i = linear % n;
            linear /= n;
            k[a] = (i as f64) / (n as f64);
        }
        points.push(k);
    }
    points
}

/// Normalize a 3D vector to unit length.
///
/// Scale-free by construction: the largest component is divided out before the
/// squares are summed, so a direction given in units that overflow (`1e200`) or
/// underflow (`1e-200`) squares normalizes like any other ray.  Only an exactly
/// zero vector and a non-finite component are errors.
fn normalize3(v: &Array1<f64>) -> Result<Array1<f64>> {
    if v.iter().any(|x| !x.is_finite()) {
        return Err(TbError::Other(
            "Cannot normalize a non-finite 3D vector".to_string(),
        ));
    }
    // Scale by the largest component before squaring: a finite component can
    // still overflow (1e200^2 = inf) or underflow (1e-200^2 = 0) on its own,
    // and either would silently yield a zero or NaN direction.
    let scale = v.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
    if scale == 0.0 {
        return Err(TbError::Other(
            "Cannot normalize a zero-length 3D vector".to_string(),
        ));
    }
    let scaled = v.mapv(|x| x / scale);
    let norm = (scaled[0] * scaled[0] + scaled[1] * scaled[1] + scaled[2] * scaled[2]).sqrt();
    Ok(scaled.mapv(|x| x / norm))
}

fn cross3(a: &Array1<f64>, b: &Array1<f64>) -> Array1<f64> {
    arr1(&[
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ])
}

#[cfg(test)]
mod recursive_tests;
#[cfg(test)]
mod tests;
