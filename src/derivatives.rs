//! Directional and general band derivatives in the fixed Lattice gauge.
//!
//! The directional family computes the ordinary Bloch-Hamiltonian derivatives
//! along Cartesian directions, with unnormalised Cartesian weights and `ℏ = 1`.
//! They are intentionally **not** the position-commutator velocity of
//! [`crate::velocity`].
//!
//! With fractional reciprocal coordinates and rows of `lat` as lattice vectors,
//! the fixed Lattice-gauge Hamiltonian and its first and second directional
//! derivatives along a Cartesian vector `w` are
//!
//! ```math
//! H(k)=\sum_R H(R)e^{2\pi i k\cdot R},\qquad
//! V=\partial_\lambda H=i\sum_R (R\cdot\mathrm{lat}\cdot w)H(R)e^{2\pi i k\cdot R},
//! ```
//! ```math
//! W=\partial_\lambda^2 H=-\sum_R (R\cdot\mathrm{lat}\cdot w)^2 H(R)e^{2\pi i k\cdot R}.
//! ```
//!
//! One Hermitian eigendecomposition of `H(k)` is shared by all quantities at a
//! point. For a numerically degenerate H multiplet `P` with energy `E0`, and a
//! constant Hermitian operator `O` in the same basis, the block kernel uses
//!
//! ```math
//! A=PVP,\qquad B=PWP+2PVRVP,\qquad D=P(ORV+VRO)P,\qquad R=Q/(E-H),
//! ```
//! where `Q = 1 - P` and `R` has entries `1/(E0-E_q)` outside the multiplet and
//! zero inside it. Diagonalising `A` gives first-order slopes `v_i`; within each
//! equal-slope subblock `B` is diagonalised for curvatures `b_i`. The expectation
//! derivative is
//!
//! ```math
//! s'_i=D_{ii}+\operatorname{Re}\sum_{j:\,v_j\ne v_i}
//! \frac{O_{ij}B_{ji}}{v_i-v_j}.
//! ```
//!
//! Degeneracy is decided by floating-point precision, the eigenpair residual,
//! projection-rounding scale and Hamiltonian subspace mixing, not by a thermal
//! width. Pairwise energy tolerances use the smaller of the local Hamiltonian
//! and eigenenergy scales, the measured eigenpair residuals and a separate
//! allowance for Fourier cancellation on the eigenvectors' orbital support.
//! Exactly equal energies are never split. Projection rounding uses the row-ket
//! orbital support of the `P` eigenvectors contracted with the original `V`/`W`
//! magnitudes (`|C_P| |O| |C_P|^T`), so exact zero support on `Q` excludes
//! `P`-`Q` and `Q`-`Q` blocks from the rounding estimate. Residual/gap subspace
//! leakage separately uses a `P`-`Q`-inclusive coupling scale. For curvature
//! blocks the pre-cancellation magnitude of `PWP` and the virtual-transition sum
//! is retained so a cancelled small curvature is not split by projection noise.
//! These tolerances are heuristic floating-point error estimates, not rigorous
//! perturbation bounds: strong multi-term cancellation or leakage from an
//! unrelated block can still exceed them.
//!
//! Slope splittings are classified in three ways. A splitting within the
//! typical rounding scale (support contraction plus projected-block residual)
//! is trusted equal and diagonalised together. A splitting beyond that scale
//! but still inside the conservative error estimate (which also includes the
//! residual/gap leakage term) is numerically undecidable: the per-band APIs and
//! `cubic_terms_at` return a structured
//! [`crate::TbError::AmbiguousBandBasis`] error instead of merging the slopes or
//! resolving them through curvature or tiny denominators. Splittings beyond the
//! conservative estimate are distinguishable and are left untouched, and
//! denominators are never clamped. If an
//! equal-slope subblock still has equal curvature in more than one state, the
//! individual band labels are ambiguous: the per-band APIs return a structured
//! [`crate::TbError::AmbiguousBandBasis`] error, while `cubic_terms_at` takes the
//! trace over each same-slope/same-curvature group. If equal-slope states split
//! in curvature and the operator couples those curvature blocks, resolving their
//! first-order expectation gradient needs a third-order effective term; this
//! draft reports a structured [`crate::TbError::ThirdOrderEffectiveTermRequired`]
//! error instead of silently returning an incomplete derivative.
//!
//! [`Model::band_hessian`] and [`Model::expectation_gradient`] are the general
//! Cartesian counterparts for isolated nondegenerate bands; they reject any
//! numerically degenerate multiplet. Batches preserve input point order and
//! `.parallel()` parallelises over k-points except on reference Netlib builds
//! (`netlib-static` or `netlib-system`), where linear algebra stays serial
//! because CBLAS shares process-global state. Pin BLAS threads to one
//! (`OPENBLAS_NUM_THREADS=1` or `MKL_NUM_THREADS=1`) when running parallel
//! batches to avoid oversubscription.

use crate::error::{Result, TbError, check_array_size};
use crate::model::physics::{BlochQuery, fourier_sum};
use crate::ndarray_lapack::eigh_full;
use crate::{Model, RMatrixData};
use ndarray::prelude::*;
use ndarray_linalg::UPLO;
use num_complex::Complex64;
use rayon::prelude::*;
use std::f64::consts::TAU;

/// Directional band derivatives and one constant-operator expectation.
///
/// For [`crate::at`] every field is an `Array1<f64>` of length `nsta`; for
/// [`crate::on`] every field is an `Array2<f64>` of shape `(nk, nsta)`. The
/// fields share one spectral decomposition at each point.
#[derive(Clone, Debug, PartialEq)]
pub struct BandDerivatives<A> {
    /// Band energies in ascending order (`(nsta,)` or `(nk, nsta)`).
    pub energies: A,
    /// Cartesian directional first derivative `∂E_n/∂λ`.
    pub velocity: A,
    /// Cartesian directional second derivative `∂²E_n/∂λ²`.
    pub curvature: A,
    /// Real expectation value `⟨n|O|n⟩`.
    pub expectation: A,
    /// Directional derivative `∂⟨n|O|n⟩/∂λ` of the expectation value.
    pub expectation_gradient: A,
}

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Model<SPIN, DIM, R> {
    /// Compute directional band derivatives and one operator expectation.
    ///
    /// The Hamiltonian and all derivatives are evaluated in the fixed
    /// Lattice gauge. `direction` is an unnormalised Cartesian weight vector:
    /// `velocity` is `∂E_n/∂k` dotted with `direction`, and `curvature` is the
    /// corresponding second directional derivative. Their units are energy × length
    /// and energy × length², respectively, with `ℏ = 1`. Both are ordinary derivatives of
    /// `H(k)`, not the position-commutator velocity of [`crate::velocity`].
    /// `operator` is a constant Hermitian matrix in the same basis.
    ///
    /// For [`crate::at`] the five fields of [`BandDerivatives`] are `Array1<f64>`
    /// of length `nsta`; for [`crate::on`] they are `Array2<f64>` of shape
    /// `(nk, nsta)`. Each k-point uses one Hermitian eigendecomposition. In a
    /// numerically degenerate multiplet the first-order block `A = PVP` is
    /// diagonalised first, then `B = PWP + 2PVRVP` inside equal-slope subblocks;
    /// the returned order within the multiplet is ascending velocity, then
    /// ascending curvature.
    ///
    /// # Degeneracies and errors
    ///
    /// Degeneracy is detected from floating-point accuracy and eigenpair
    /// residuals, without a thermal width or denominator clamping. Energy
    /// grouping accounts for cancellation in the Fourier sum separately from
    /// eigensolver rounding, so a decoupled far band does not set the local
    /// tolerance for a small gap. A same-slope/same-curvature residual multiplet
    /// has no unique per-band labels and returns [`TbError::AmbiguousBandBasis`].
    /// Equal-slope states
    /// whose splitting lies between the typical rounding scale and the
    /// conservative error estimate are numerically undecidable and also return
    /// [`TbError::AmbiguousBandBasis`]; the cubic kernel shares this
    /// classification. Equal-slope states
    /// split by different curvatures need a third-order effective term for the
    /// first-order expectation gradient when the operator couples those
    /// curvature blocks; in that case they return
    /// [`TbError::ThirdOrderEffectiveTermRequired`]. Invalid models,
    /// nonfinite k-points or directions, malformed/nonfinite/non-Hermitian
    /// operators, nonfinite Hamiltonian or derivative matrices, and eigensolver
    /// failures are errors.
    ///
    /// # Example
    ///
    /// ```rust
    /// use ndarray::{Array2, array};
    /// use Rustb::*;
    ///
    /// # fn main() -> Result<()> {
    /// let mut model = Model::<false, 1>::new(array![[1.0]], array![[0.0]], None)?;
    /// model.add_hop(-1.0, 0, 0, &array![1], None)?;
    /// let op = Array2::<num_complex::Complex64>::eye(model.nsta());
    /// let at_k = model.band_derivatives_projected(at(&array![0.25]), [1.0], &op)?;
    /// assert_eq!(at_k.energies.len(), model.nsta());
    /// assert_eq!(at_k.velocity.len(), model.nsta());
    /// let mesh = KMesh::new([5])?;
    /// let bands = model.band_derivatives_projected(on(&mesh).parallel(), [1.0], &op)?;
    /// assert_eq!(bands.velocity.dim(), (5, model.nsta()));
    /// # Ok(())
    /// # }
    /// ```
    pub fn band_derivatives_projected<Q: BlochQuery<Self>>(
        &self,
        query: Q,
        direction: [f64; DIM],
        operator: &Array2<Complex64>,
    ) -> Result<Q::BandDerivatives> {
        query.eval_band_derivatives_projected(self, &direction, operator)
    }

    /// Compute the full Cartesian Hessian of every isolated band energy.
    ///
    /// For [`crate::at`] returns an `Array3<f64>` of shape `(DIM, DIM, nsta)`,
    /// and for [`crate::on`] an `Array4<f64>` of shape `(nk, DIM, DIM, nsta)`.
    /// Entry `[α, β, n]` is `∂²E_n/∂k_α∂k_β` in the fixed Lattice gauge, with
    /// ordinary Bloch-Hamiltonian derivatives (no position commutator) and
    /// unnormalised Cartesian axes. It is symmetric in `α, β` up to rounding.
    ///
    /// This general API is only for isolated nondegenerate bands. If any pair of
    /// eigenvalues is numerically degenerate by the residual-based tolerance, it
    /// returns [`TbError::AmbiguousBandBasis`]; use
    /// [`Self::band_derivatives_projected`] for block-resolved degenerate
    /// derivatives. Nonfinite matrices, invalid k-points and eigensolver failures
    /// are errors.
    pub fn band_hessian<Q: BlochQuery<Self>>(&self, query: Q) -> Result<Q::BandHessian> {
        query.eval_band_hessian(self)
    }

    /// Compute the full Cartesian gradient of `⟨n|O|n⟩` for isolated bands.
    ///
    /// For [`crate::at`] returns an `Array2<f64>` of shape `(DIM, nsta)`, and for
    /// [`crate::on`] an `Array3<f64>` of shape `(nk, DIM, nsta)`. Entry
    /// `[α, n]` is `∂⟨n|O|n⟩/∂k_α` in the fixed Lattice gauge, using the ordinary
    /// Hamiltonian derivative (not the position-commutator velocity). `operator`
    /// is a constant Hermitian matrix in the same basis.
    ///
    /// This general API is only for isolated nondegenerate bands. Any numerically
    /// degenerate pair returns [`TbError::AmbiguousBandBasis`]; malformed,
    /// nonfinite or non-Hermitian operators, nonfinite matrices and eigensolver
    /// failures are errors.
    pub fn expectation_gradient<Q: BlochQuery<Self>>(
        &self,
        query: Q,
        operator: &Array2<Complex64>,
    ) -> Result<Q::ExpectationGradient> {
        query.eval_expectation_gradient(self, operator)
    }

    /// Per-point directional kernel used by the public batched APIs. Inputs are
    /// validated once by the caller.
    pub(crate) fn band_derivatives_projected_batch(
        &self,
        points: ArrayView2<'_, f64>,
        direction: &[f64],
        operator: &Array2<Complex64>,
        parallel: bool,
    ) -> Result<BandDerivatives<Array2<f64>>> {
        let nk = points.nrows();
        let nsta = self.nsta();
        let nr = self.hamR.nrows();
        check_array_size::<f64>(&[nk, nsta])?;
        check_array_size::<Complex64>(&[3, nr])?;
        check_array_size::<Complex64>(&[3, nsta, nsta])?;
        self.validate_solver_input(points)?;
        validate_direction::<DIM>(direction)?;
        validate_operator(operator, nsta)?;
        let mut out = BandDerivatives {
            energies: Array2::zeros((nk, nsta)),
            velocity: Array2::zeros((nk, nsta)),
            curvature: Array2::zeros((nk, nsta)),
            expectation: Array2::zeros((nk, nsta)),
            expectation_gradient: Array2::zeros((nk, nsta)),
        };
        if nk == 0 {
            return Ok(out);
        }
        let input = self.derivative_input();
        if parallel {
            let locals: Vec<Result<PointDerivatives>> = (0..nk)
                .into_par_iter()
                .map(|ik| {
                    self.band_derivatives_projected_point(
                        points.row(ik),
                        &input,
                        direction,
                        operator,
                    )
                })
                .collect();
            for (ik, local) in locals.into_iter().enumerate() {
                let local = local?;
                write_point_derivatives(&mut out, ik, &local);
            }
        } else {
            for ik in 0..nk {
                let local = self.band_derivatives_projected_point(
                    points.row(ik),
                    &input,
                    direction,
                    operator,
                )?;
                write_point_derivatives(&mut out, ik, &local);
            }
        }
        Ok(out)
    }

    /// Per-point full Hessian kernel; isolated nondegenerate bands only.
    pub(crate) fn band_hessian_batch(
        &self,
        points: ArrayView2<'_, f64>,
        parallel: bool,
    ) -> Result<Array4<f64>> {
        let nk = points.nrows();
        let nsta = self.nsta();
        let rows = 1 + DIM + DIM * DIM;
        check_array_size::<f64>(&[nk, DIM, DIM, nsta])?;
        check_array_size::<Complex64>(&[rows, self.hamR.nrows()])?;
        check_array_size::<Complex64>(&[rows, nsta, nsta])?;
        self.validate_solver_input(points)?;
        let mut out = Array4::zeros((nk, DIM, DIM, nsta));
        if nk == 0 {
            return Ok(out);
        }
        let input = self.derivative_input();
        if parallel {
            let locals: Vec<Result<Array3<f64>>> = (0..nk)
                .into_par_iter()
                .map(|ik| self.band_hessian_point(points.row(ik), &input))
                .collect();
            for (ik, local) in locals.into_iter().enumerate() {
                let local = local?;
                out.index_axis_mut(Axis(0), ik).assign(&local);
            }
        } else {
            for ik in 0..nk {
                let local = self.band_hessian_point(points.row(ik), &input)?;
                out.index_axis_mut(Axis(0), ik).assign(&local);
            }
        }
        Ok(out)
    }

    /// Per-point expectation-gradient kernel; isolated nondegenerate bands only.
    pub(crate) fn expectation_gradient_batch(
        &self,
        points: ArrayView2<'_, f64>,
        operator: &Array2<Complex64>,
        parallel: bool,
    ) -> Result<Array3<f64>> {
        let nk = points.nrows();
        let nsta = self.nsta();
        let rows = 1 + DIM;
        check_array_size::<f64>(&[nk, DIM, nsta])?;
        check_array_size::<Complex64>(&[rows, self.hamR.nrows()])?;
        check_array_size::<Complex64>(&[rows, nsta, nsta])?;
        self.validate_solver_input(points)?;
        validate_operator(operator, nsta)?;
        let mut out = Array3::zeros((nk, DIM, nsta));
        if nk == 0 {
            return Ok(out);
        }
        let input = self.derivative_input();
        if parallel {
            let locals: Vec<Result<Array2<f64>>> = (0..nk)
                .into_par_iter()
                .map(|ik| self.expectation_gradient_point(points.row(ik), &input, operator))
                .collect();
            for (ik, local) in locals.into_iter().enumerate() {
                let local = local?;
                out.index_axis_mut(Axis(0), ik).assign(&local);
            }
        } else {
            for ik in 0..nk {
                let local = self.expectation_gradient_point(points.row(ik), &input, operator)?;
                out.index_axis_mut(Axis(0), ik).assign(&local);
            }
        }
        Ok(out)
    }

    /// Internal cubic-response kernel for edelstein integration.
    ///
    /// Returns one row per final same-slope/same-curvature group (or isolated
    /// band): `[E, Σ s'_i v_i², Σ s'_i b_i, nearest other-energy gap]`. The last
    /// entry is `+inf` when no other energy exists. The caller validates the
    /// model and inputs; this routine still validates the direction/operator,
    /// checks finite and Hermitian matrices, and propagates eigensolver and
    /// numerical errors. A same-slope/different-curvature group whose curvature
    /// blocks are coupled by the operator returns
    /// [`TbError::ThirdOrderEffectiveTermRequired`]. A slope splitting between
    /// the typical rounding scale and the conservative error estimate is
    /// numerically undecidable and returns [`TbError::AmbiguousBandBasis`],
    /// matching the per-band kernel.
    pub(crate) fn cubic_terms_at(
        &self,
        k: ndarray::ArrayView1<'_, f64>,
        direction: [f64; DIM],
        operator: &ndarray::Array2<num_complex::Complex64>,
    ) -> crate::Result<Vec<[f64; 4]>> {
        if k.len() != DIM {
            return Err(TbError::DimensionMismatch {
                context: "cubic_terms_at k-point".into(),
                expected: DIM,
                found: k.len(),
            });
        }
        if k.iter().any(|value| !value.is_finite()) {
            return Err(TbError::InvalidBandDerivativeParameter {
                parameter: "k",
                message: "k-point coordinates must be finite".into(),
            });
        }
        validate_direction::<DIM>(&direction)?;
        validate_operator(operator, self.nsta())?;
        let input = self.derivative_input();
        let (h, v, w) = self.directional_matrices_at(k, &input, &direction);
        validate_directional_matrices(&h, &v, &w, operator, self.nsta())?;
        let analysis = analyze_blocks(&h, &input.hopping_magnitudes, &v, &w, operator)?;
        if let Some(message) = analysis.undecidable_slopes {
            return Err(TbError::AmbiguousBandBasis {
                context: "cubic_terms_at",
                message,
            });
        }
        if let Some(message) = analysis.same_v_different_b {
            return Err(TbError::ThirdOrderEffectiveTermRequired {
                context: "cubic_terms_at",
                message,
            });
        }
        Ok(analysis.cubic_rows)
    }

    fn derivative_input(&self) -> DerivativeInput {
        let nr = self.hamR.nrows();
        let r_cart = Array2::from_shape_fn((nr, DIM), |(ir, axis)| {
            (0..DIM)
                .map(|component| self.hamR[[ir, component]] as f64 * self.lat[[component, axis]])
                .sum::<f64>()
        });
        let hopping_magnitudes = self
            .ham
            .fold_axis(Axis(0), 0.0, |sum, value| sum + value.norm());
        DerivativeInput {
            r_cart,
            hopping_magnitudes,
        }
    }

    fn derivative_phase(&self, ir: usize, k: ArrayView1<'_, f64>) -> Complex64 {
        // Remove whole periods before rounding the product for long, nearly cancelling bonds.
        let cycles = (0..DIM)
            .map(|axis| {
                let r = self.hamR[[ir, axis]] as f64;
                let q = k[axis] - k[axis].round();
                r.mul_add(q, -(r * q).round())
            })
            .sum::<f64>();
        // Exact quarter turns keep sin(π) noise from splitting a quadratic contact.
        let turns = (4.0 * cycles).round();
        let (sin, cos) = (TAU * (cycles - 0.25 * turns)).sin_cos();
        match (turns as i32).rem_euclid(4) {
            0 => Complex64::new(cos, sin),
            1 => Complex64::new(-sin, cos),
            2 => Complex64::new(-cos, -sin),
            _ => Complex64::new(sin, -cos),
        }
    }

    fn directional_matrices_at(
        &self,
        k: ArrayView1<'_, f64>,
        input: &DerivativeInput,
        direction: &[f64],
    ) -> (Array2<Complex64>, Array2<Complex64>, Array2<Complex64>) {
        let nr = self.hamR.nrows();
        let mut coefficients = Array2::<Complex64>::zeros((3, nr));
        for ir in 0..nr {
            let phase = self.derivative_phase(ir, k);
            let rw = (0..DIM)
                .map(|axis| input.r_cart[[ir, axis]] * direction[axis])
                .sum::<f64>();
            coefficients[[0, ir]] = phase;
            coefficients[[1, ir]] = phase * Complex64::new(0.0, rw);
            coefficients[[2, ir]] = phase * Complex64::new(-rw * rw, 0.0);
        }
        let mut matrices = fourier_matrices(&coefficients, &self.ham).into_iter();
        (
            matrices.next().expect("Hamiltonian Fourier block"),
            matrices.next().expect("first derivative Fourier block"),
            matrices.next().expect("second derivative Fourier block"),
        )
    }

    fn full_derivative_matrices_at(
        &self,
        k: ArrayView1<'_, f64>,
        input: &DerivativeInput,
        include_hessian: bool,
    ) -> (
        Array2<Complex64>,
        Vec<Array2<Complex64>>,
        Vec<Array2<Complex64>>,
    ) {
        let nr = self.hamR.nrows();
        let second_count = if include_hessian { DIM * DIM } else { 0 };
        let rows = 1 + DIM + second_count;
        let mut coefficients = Array2::<Complex64>::zeros((rows, nr));
        for ir in 0..nr {
            let phase = self.derivative_phase(ir, k);
            coefficients[[0, ir]] = phase;
            for alpha in 0..DIM {
                coefficients[[1 + alpha, ir]] =
                    phase * Complex64::new(0.0, input.r_cart[[ir, alpha]]);
            }
            if include_hessian {
                for alpha in 0..DIM {
                    for beta in 0..DIM {
                        let row = 1 + DIM + alpha * DIM + beta;
                        let product = input.r_cart[[ir, alpha]] * input.r_cart[[ir, beta]];
                        coefficients[[row, ir]] = phase * Complex64::new(-product, 0.0);
                    }
                }
            }
        }
        let mut matrices = fourier_matrices(&coefficients, &self.ham).into_iter();
        let h = matrices.next().expect("Hamiltonian Fourier block");
        let mut v_axes = Vec::with_capacity(DIM);
        for _ in 0..DIM {
            v_axes.push(matrices.next().expect("first derivative Fourier block"));
        }
        let mut w_axes = Vec::with_capacity(second_count);
        for _ in 0..second_count {
            w_axes.push(matrices.next().expect("second derivative Fourier block"));
        }
        (h, v_axes, w_axes)
    }

    fn band_derivatives_projected_point(
        &self,
        k: ArrayView1<'_, f64>,
        input: &DerivativeInput,
        direction: &[f64],
        operator: &Array2<Complex64>,
    ) -> Result<PointDerivatives> {
        let (h, v, w) = self.directional_matrices_at(k, input, direction);
        validate_directional_matrices(&h, &v, &w, operator, self.nsta())?;
        let analysis = analyze_blocks(&h, &input.hopping_magnitudes, &v, &w, operator)?;
        if let Some(message) = analysis.undecidable_slopes {
            return Err(TbError::AmbiguousBandBasis {
                context: "band_derivatives_projected",
                message,
            });
        }
        if let Some(message) = analysis.residual_ambiguities.into_iter().next() {
            return Err(TbError::AmbiguousBandBasis {
                context: "band_derivatives_projected",
                message,
            });
        }
        if let Some(message) = analysis.same_v_different_b {
            return Err(TbError::ThirdOrderEffectiveTermRequired {
                context: "band_derivatives_projected",
                message,
            });
        }
        Ok(analysis.per_band)
    }

    fn band_hessian_point(
        &self,
        k: ArrayView1<'_, f64>,
        input: &DerivativeInput,
    ) -> Result<Array3<f64>> {
        let nsta = self.nsta();
        let (h, v_axes, w_axes) = self.full_derivative_matrices_at(k, input, true);
        validate_full_matrices(&h, &v_axes, &w_axes, nsta)?;
        let (energies, vectors) =
            isolated_eigensystem(&h, &input.hopping_magnitudes, "band_hessian")?;
        let v_band: Vec<Array2<Complex64>> = v_axes
            .iter()
            .map(|v| transform_basis(&vectors, v))
            .collect();
        let w_band: Vec<Array2<Complex64>> = w_axes
            .iter()
            .map(|w| transform_basis(&vectors, w))
            .collect();
        let mut hessian = Array3::<f64>::zeros((DIM, DIM, nsta));
        for alpha in 0..DIM {
            for beta in 0..DIM {
                let w_block = &w_band[alpha * DIM + beta];
                let va = &v_band[alpha];
                let vb = &v_band[beta];
                for band in 0..nsta {
                    let mut value = w_block[[band, band]];
                    for other in 0..nsta {
                        if other == band {
                            continue;
                        }
                        let denominator = energies[band] - energies[other];
                        if denominator == 0.0 || !denominator.is_finite() {
                            return Err(TbError::AmbiguousBandBasis {
                                context: "band_hessian",
                                message:
                                    "isolated-band Hessian produced a zero or nonfinite energy gap"
                                        .into(),
                            });
                        }
                        value += Complex64::new(2.0, 0.0) * va[[band, other]] * vb[[other, band]]
                            / Complex64::new(denominator, 0.0);
                    }
                    if !value.re.is_finite() || !value.im.is_finite() {
                        return Err(TbError::InvalidBandDerivativeParameter {
                            parameter: "band_hessian",
                            message: format!("nonfinite Hessian value for band {band}"),
                        });
                    }
                    hessian[[alpha, beta, band]] = value.re;
                }
            }
        }
        Ok(hessian)
    }

    fn expectation_gradient_point(
        &self,
        k: ArrayView1<'_, f64>,
        input: &DerivativeInput,
        operator: &Array2<Complex64>,
    ) -> Result<Array2<f64>> {
        let nsta = self.nsta();
        let (h, v_axes, _) = self.full_derivative_matrices_at(k, input, false);
        validate_first_matrices(&h, &v_axes, operator, nsta)?;
        let (energies, vectors) =
            isolated_eigensystem(&h, &input.hopping_magnitudes, "expectation_gradient")?;
        let o_band = transform_basis(&vectors, operator);
        if !matrix_is_finite(&o_band) {
            return Err(TbError::InvalidBandDerivativeParameter {
                parameter: "operator",
                message: "band-basis expectation operator contains nonfinite values".into(),
            });
        }
        let v_band: Vec<Array2<Complex64>> = v_axes
            .iter()
            .map(|v| transform_basis(&vectors, v))
            .collect();
        let mut gradient = Array2::<f64>::zeros((DIM, nsta));
        for alpha in 0..DIM {
            let va = &v_band[alpha];
            for band in 0..nsta {
                let mut value = Complex64::new(0.0, 0.0);
                for other in 0..nsta {
                    if other == band {
                        continue;
                    }
                    let denominator = energies[band] - energies[other];
                    if denominator == 0.0 || !denominator.is_finite() {
                        return Err(TbError::AmbiguousBandBasis {
                            context: "expectation_gradient",
                            message: "isolated-band expectation gradient produced a zero or nonfinite energy gap"
                                .into(),
                        });
                    }
                    value += Complex64::new(2.0, 0.0) * o_band[[band, other]] * va[[other, band]]
                        / Complex64::new(denominator, 0.0);
                }
                if !value.re.is_finite() || !value.im.is_finite() {
                    return Err(TbError::InvalidBandDerivativeParameter {
                        parameter: "expectation_gradient",
                        message: format!("nonfinite expectation gradient for band {band}"),
                    });
                }
                gradient[[alpha, band]] = value.re;
            }
        }
        Ok(gradient)
    }
}

struct DerivativeInput {
    r_cart: Array2<f64>,
    hopping_magnitudes: Array2<f64>,
}

struct PointDerivatives {
    energies: Array1<f64>,
    velocity: Array1<f64>,
    curvature: Array1<f64>,
    expectation: Array1<f64>,
    expectation_gradient: Array1<f64>,
}

struct BlockAnalysis {
    per_band: PointDerivatives,
    residual_ambiguities: Vec<String>,
    undecidable_slopes: Option<String>,
    same_v_different_b: Option<String>,
    cubic_rows: Vec<[f64; 4]>,
}

fn write_point_derivatives(
    out: &mut BandDerivatives<Array2<f64>>,
    ik: usize,
    source: &PointDerivatives,
) {
    out.energies.row_mut(ik).assign(&source.energies);
    out.velocity.row_mut(ik).assign(&source.velocity);
    out.curvature.row_mut(ik).assign(&source.curvature);
    out.expectation.row_mut(ik).assign(&source.expectation);
    out.expectation_gradient
        .row_mut(ik)
        .assign(&source.expectation_gradient);
}

fn validate_direction<const DIM: usize>(direction: &[f64]) -> Result<()> {
    if direction.len() != DIM {
        return Err(TbError::DimensionMismatch {
            context: "band derivative direction".into(),
            expected: DIM,
            found: direction.len(),
        });
    }
    if direction.iter().any(|value| !value.is_finite()) {
        return Err(TbError::InvalidBandDerivativeParameter {
            parameter: "direction",
            message: "direction components must be finite".into(),
        });
    }
    Ok(())
}

fn validate_operator(operator: &Array2<Complex64>, nsta: usize) -> Result<()> {
    if operator.dim() != (nsta, nsta) {
        return Err(TbError::InvalidArrayShape {
            expected: vec![nsta, nsta],
            found: operator.shape().to_vec(),
        });
    }
    check_hermitian_matrix(operator, "operator")
}

fn hermitian_tolerance(matrix: &Array2<Complex64>) -> f64 {
    1e-10 * matrix.iter().map(|z| z.norm()).fold(0.0_f64, f64::max)
}

fn check_hermitian_matrix(matrix: &Array2<Complex64>, parameter: &'static str) -> Result<()> {
    let n = matrix.nrows();
    if matrix.ncols() != n {
        return Err(TbError::InvalidBandDerivativeParameter {
            parameter,
            message: format!("expected a square matrix, found {} x {}", n, matrix.ncols()),
        });
    }
    if !matrix_is_finite(matrix) {
        return Err(TbError::InvalidBandDerivativeParameter {
            parameter,
            message: "matrix elements must be finite".into(),
        });
    }
    let tolerance = hermitian_tolerance(matrix);
    for i in 0..n {
        for j in i..n {
            if (matrix[[i, j]] - matrix[[j, i]].conj()).norm() > tolerance {
                return Err(TbError::InvalidBandDerivativeParameter {
                    parameter,
                    message: format!(
                        "matrix must be Hermitian; entry ({i}, {j}) violates conjugate symmetry"
                    ),
                });
            }
        }
    }
    Ok(())
}

fn check_derivative_block(
    matrix: &Array2<Complex64>,
    parameter: &'static str,
    nsta: usize,
) -> Result<()> {
    if matrix.dim() != (nsta, nsta) {
        return Err(TbError::InvalidBandDerivativeParameter {
            parameter,
            message: format!("expected shape ({nsta}, {nsta}), found {:?}", matrix.dim()),
        });
    }
    check_hermitian_matrix(matrix, parameter)
}

fn validate_directional_matrices(
    h: &Array2<Complex64>,
    v: &Array2<Complex64>,
    w: &Array2<Complex64>,
    operator: &Array2<Complex64>,
    nsta: usize,
) -> Result<()> {
    check_derivative_block(h, "hamiltonian", nsta)?;
    check_derivative_block(v, "first_derivative", nsta)?;
    check_derivative_block(w, "second_derivative", nsta)?;
    validate_operator(operator, nsta)
}

fn validate_full_matrices(
    h: &Array2<Complex64>,
    v_axes: &[Array2<Complex64>],
    w_axes: &[Array2<Complex64>],
    nsta: usize,
) -> Result<()> {
    check_derivative_block(h, "hamiltonian", nsta)?;
    for matrix in v_axes {
        check_derivative_block(matrix, "first_derivative", nsta)?;
    }
    for matrix in w_axes {
        check_derivative_block(matrix, "second_derivative", nsta)?;
    }
    Ok(())
}

fn validate_first_matrices(
    h: &Array2<Complex64>,
    v_axes: &[Array2<Complex64>],
    operator: &Array2<Complex64>,
    nsta: usize,
) -> Result<()> {
    check_derivative_block(h, "hamiltonian", nsta)?;
    for matrix in v_axes {
        check_derivative_block(matrix, "first_derivative", nsta)?;
    }
    validate_operator(operator, nsta)
}

fn matrix_is_finite(matrix: &Array2<Complex64>) -> bool {
    matrix.iter().all(|z| z.re.is_finite() && z.im.is_finite())
}

struct EigenSystem {
    energies: Array1<f64>,
    vectors: Array2<Complex64>,
    scale: f64,
    residuals: Array1<f64>,
    residual: f64,
}

fn eigen_residuals(
    matrix: &Array2<Complex64>,
    energies: &Array1<f64>,
    vectors: &Array2<Complex64>,
) -> Array1<f64> {
    let n = matrix.nrows();
    let mut residuals = Array1::<f64>::zeros(n);
    for band in 0..n {
        let mut residual = 0.0_f64;
        for alpha in 0..n {
            let mut value = Complex64::new(0.0, 0.0);
            for beta in 0..n {
                value += matrix[[alpha, beta]] * vectors[[band, beta]];
            }
            value -= vectors[[band, alpha]] * energies[band];
            residual = residual.max(value.norm());
        }
        residuals[band] = residual;
    }
    residuals
}

fn hermitian_eigensystem(matrix: &Array2<Complex64>) -> Result<EigenSystem> {
    if !matrix_is_finite(matrix) {
        return Err(TbError::InvalidBandDerivativeParameter {
            parameter: "derivative",
            message: "eigenproblem matrix contains nonfinite entries".into(),
        });
    }
    let (energies, vectors) = eigh_full(matrix, UPLO::Lower)?;
    let scale = matrix.iter().map(|z| z.norm()).fold(0.0_f64, f64::max);
    let residuals = eigen_residuals(matrix, &energies, &vectors);
    let residual = residuals.iter().copied().fold(0.0_f64, f64::max);
    if energies.iter().any(|value| !value.is_finite())
        || vectors
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        || residuals.iter().any(|value| !value.is_finite())
        || !residual.is_finite()
    {
        return Err(TbError::Other(
            "band derivative eigensolver produced nonfinite data".into(),
        ));
    }
    Ok(EigenSystem {
        energies,
        vectors,
        scale,
        residuals,
        residual,
    })
}

fn transform_basis(unitary: &Array2<Complex64>, matrix: &Array2<Complex64>) -> Array2<Complex64> {
    let bra = unitary.mapv(|z| z.conj());
    let ket = unitary.t();
    bra.dot(&matrix.dot(&ket))
}

fn numerical_tolerance(scale: f64, size: usize, residual: f64) -> f64 {
    const EPS_FACTOR: f64 = 64.0;
    const RESIDUAL_FACTOR: f64 = 8.0;
    EPS_FACTOR * f64::EPSILON * (size.max(1) as f64) * scale.abs() + RESIDUAL_FACTOR * residual
}

fn energy_tolerance<'a>(
    h: &Array2<Complex64>,
    hopping_magnitudes: &Array2<f64>,
    eigen: &'a EigenSystem,
) -> Result<impl Fn(usize, usize) -> f64 + 'a> {
    let nsta = h.nrows();
    let support = eigen.vectors.mapv(|value| value.norm());
    let h_magnitude = h.mapv(|value| value.norm());
    let contract = |matrix: &Array2<f64>| {
        let weighted = support.dot(matrix);
        Array1::from_shape_fn(nsta, |band| weighted.row(band).dot(&support.row(band)))
    };
    let scales = contract(&h_magnitude);
    // Even an exact eigenpair of H(k) cannot detect rounding in a cancelled Fourier sum.
    let cancellation = (hopping_magnitudes - &h_magnitude).mapv_into(|x| x.max(0.0));
    let fourier = contract(&cancellation).mapv_into(|scale| numerical_tolerance(scale, 1, 0.0));
    if scales.iter().chain(&fourier).any(|x| !x.is_finite()) {
        return Err(TbError::InvalidBandDerivativeParameter {
            parameter: "derivative",
            message: "nonfinite local energy rounding scale for band derivatives".into(),
        });
    }
    let global = numerical_tolerance(eigen.scale, nsta, eigen.residual);
    Ok(move |i, j| {
        let support_scale = scales[i].max(scales[j]);
        let energy_scale = eigen.energies[i].abs().max(eigen.energies[j].abs());
        let residual = eigen.residuals[i].max(eigen.residuals[j]);
        let solver = numerical_tolerance(support_scale.min(energy_scale), nsta, residual);
        solver.min(global).max(fourier[i].max(fourier[j]))
    })
}

/// Local band-basis magnitude including `P`-`Q` couplings.
///
/// Used only for the dimensionless residual/gap subspace-leakage term, where
/// `P`-`Q` coupling can mix into `P`; it is never used as the projection-rounding
/// scale, so exact zero `Q`-support cannot inflate the rounding tolerance.
fn local_projection_scale(matrix: &Array2<Complex64>, start: usize, end: usize) -> f64 {
    let nsta = matrix.nrows();
    let mut scale = 0.0_f64;
    for band in start..end {
        for other in 0..nsta {
            scale = scale.max(matrix[[band, other]].norm());
            scale = scale.max(matrix[[other, band]].norm());
        }
    }
    scale
}

/// Magnitude of the original-operator terms actually entering a `P`-`P`
/// contraction via row-ket orbital support.
///
/// `support[i, j]` is `|C[start + i, j]|` for the row kets `C`. The result is
/// the maximum entry of `support * |O| * support^T` (two ordinary matrix
/// products, never a fourth-order loop). When the `P` eigenvectors have exact
/// zero support on `Q`, `P`-`Q` and `Q`-`Q` operator blocks contribute exactly
/// zero. This is a conservative absolute-contraction bound and is used only
/// for projection rounding, not for residual/gap leakage.
fn supported_projection_scale(support: &Array2<f64>, operator_magnitude: &Array2<f64>) -> f64 {
    let weighted = support.dot(operator_magnitude);
    let contracted = weighted.dot(&support.t());
    let mut scale = 0.0_f64;
    for &value in contracted.iter() {
        if !value.is_finite() {
            return f64::NAN;
        }
        if value > scale {
            scale = value;
        }
    }
    scale
}

/// Heuristic same-dimension error tolerance for a projected multiplet block.
///
/// `rounding_scale` and `leakage_scale` have the physical units of the projected
/// entries (velocity for `A`, curvature for `B`). `rounding_scale` comes from
/// the original-operator support contraction; `leakage_scale` includes `P`-`Q`
/// coupling and is multiplied only by the dimensionless `subspace_mixing`
/// (Hamiltonian eigenpair residual divided by the outside energy gap).
/// `residual` is the Hermitian eigensolver residual of the projected block in
/// the same units. The result combines rounding, block residual and leakage.
///
/// This is an error *estimate*, not a rigorous perturbation bound. It uses the
/// supplied absolute-value support contraction rather than a global operator
/// norm, so multi-term cancellation or eigenvector leakage from an unrelated
/// block can still exceed the estimate. The rounding factor is tighter than the
/// energy-group tolerance because the support contraction already sums absolute
/// contraction terms; this avoids blindly merging splittings under strong
/// cancellation. This conservative estimate is the upper end of the
/// undecidable-slope interval; [`projected_trusted_tolerance`] is its tighter
/// typical-rounding lower end.
fn projected_error_tolerance(
    rounding_scale: f64,
    leakage_scale: f64,
    size: usize,
    residual: f64,
    subspace_mixing: f64,
) -> f64 {
    const ROUNDING_EPS_FACTOR: f64 = 2.0;
    const RESIDUAL_FACTOR: f64 = 8.0;
    ROUNDING_EPS_FACTOR * f64::EPSILON * (size.max(1) as f64) * rounding_scale.abs()
        + RESIDUAL_FACTOR * residual.abs()
        + RESIDUAL_FACTOR * subspace_mixing.abs() * leakage_scale.abs()
}

/// Typical (non-conservative) rounding tolerance for projected multiplet values.
///
/// This combines one rounding accumulation over the support-contracted operator
/// scale with the projected-block eigensolver residual. It omits the
/// residual/gap leakage term and the extra conservative rounding factor used by
/// [`projected_error_tolerance`]. Values within this scale are trusted equal;
/// splittings above it but within the conservative estimate are numerically
/// undecidable.
fn projected_trusted_tolerance(rounding_scale: f64, size: usize, residual: f64) -> f64 {
    const TYPICAL_ROUNDING_EPS_FACTOR: f64 = 1.0;
    const RESIDUAL_FACTOR: f64 = 8.0;
    TYPICAL_ROUNDING_EPS_FACTOR * f64::EPSILON * (size.max(1) as f64) * rounding_scale.abs()
        + RESIDUAL_FACTOR * residual.abs()
}

fn group_sorted_values_by<F>(values: &Array1<f64>, tolerance: F) -> Vec<(usize, usize)>
where
    F: Fn(usize, usize) -> f64,
{
    let mut groups = Vec::new();
    if values.is_empty() {
        return groups;
    }
    let mut start = 0usize;
    let mut boundary = 0usize;
    while boundary < values.len() {
        // Exact equal values form one atomic contiguous segment. Merge a new
        // segment only when every existing group member is compatible with
        // every member of the new segment; pairwise tolerance need not be
        // uniform, so checking only the group's anchor is insufficient.
        let mut run_end = boundary + 1;
        while run_end < values.len() && values[run_end] == values[boundary] {
            run_end += 1;
        }
        if boundary > 0 {
            let compatible = (start..boundary).all(|existing| {
                (boundary..run_end).all(|candidate| {
                    (values[candidate] - values[existing]).abs() <= tolerance(existing, candidate)
                })
            });
            if !compatible {
                groups.push((start, boundary));
                start = boundary;
            }
        }
        boundary = run_end;
    }
    groups.push((start, values.len()));
    groups
}

fn group_sorted_values(values: &Array1<f64>, tolerance: f64) -> Vec<(usize, usize)> {
    group_sorted_values_by(values, |_, _| tolerance)
}

fn fourier_matrices(
    coefficients: &Array2<Complex64>,
    ham: &Array3<Complex64>,
) -> Vec<Array2<Complex64>> {
    let nsta = ham.len_of(Axis(1));
    fourier_sum(&coefficients.view(), ham)
        .outer_iter()
        .zip(coefficients.outer_iter())
        .map(|(row, weights)| {
            let mut matrix =
                Array2::from_shape_vec((nsta, nsta), row.to_vec()).expect("Fourier block shape");
            let tolerance = hermitian_tolerance(&matrix);
            let recompute = |i: usize, j: usize| {
                weights
                    .iter()
                    .enumerate()
                    .map(|(r, &w)| w * ham[[r, i, j]])
                    .sum::<Complex64>()
            };
            for i in 0..nsta {
                for j in i..nsta {
                    // Recheck fused-product roundoff without imposing Hermiticity on the input.
                    if (matrix[[i, j]] - matrix[[j, i]].conj()).norm() > tolerance {
                        matrix[[i, j]] = recompute(i, j);
                        if i != j {
                            matrix[[j, i]] = recompute(j, i);
                        }
                    }
                }
            }
            matrix
        })
        .collect()
}

fn isolated_eigensystem(
    h: &Array2<Complex64>,
    hopping_magnitudes: &Array2<f64>,
    context: &'static str,
) -> Result<(Array1<f64>, Array2<Complex64>)> {
    let eigen = hermitian_eigensystem(h)?;
    let tolerance = energy_tolerance(h, hopping_magnitudes, &eigen)?;
    for start in 0..eigen.energies.len().saturating_sub(1) {
        let first = eigen.energies[start];
        let second = eigen.energies[start + 1];
        let gap = second - first;
        let tolerance = tolerance(start, start + 1);
        if gap.is_finite() && gap > tolerance {
            continue;
        }
        return Err(TbError::AmbiguousBandBasis {
            context,
            message: format!(
                "bands at energies {:.6e} and {:.6e} are numerically degenerate or have a nonfinite gap (gap {:.3e}, tolerance {:.3e}); this API requires isolated nondegenerate bands; use band_derivatives_projected for block-resolved degenerate derivatives",
                first, second, gap, tolerance
            ),
        });
    }
    drop(tolerance);
    Ok((eigen.energies, eigen.vectors))
}

fn analyze_blocks(
    h: &Array2<Complex64>,
    hopping_magnitudes: &Array2<f64>,
    v: &Array2<Complex64>,
    w: &Array2<Complex64>,
    operator: &Array2<Complex64>,
) -> Result<BlockAnalysis> {
    let nsta = h.nrows();
    let eigen = hermitian_eigensystem(h)?;
    let energy_groups = group_sorted_values_by(
        &eigen.energies,
        energy_tolerance(h, hopping_magnitudes, &eigen)?,
    );
    let EigenSystem {
        energies,
        vectors,
        residual,
        ..
    } = eigen;
    let has_multiplet = energy_groups.iter().any(|&(start, end)| end - start > 1);
    let v_magnitude = has_multiplet.then(|| v.mapv(|value| value.norm()));
    let w_magnitude = has_multiplet.then(|| w.mapv(|value| value.norm()));
    let v_band = transform_basis(&vectors, v);
    let w_band = transform_basis(&vectors, w);
    let o_band = transform_basis(&vectors, operator);
    if !matrix_is_finite(&v_band) || !matrix_is_finite(&w_band) || !matrix_is_finite(&o_band) {
        return Err(TbError::InvalidBandDerivativeParameter {
            parameter: "derivative",
            message: "band-basis transformation produced nonfinite matrices".into(),
        });
    }
    let mut out_energies = Array1::<f64>::zeros(nsta);
    let mut out_velocity = Array1::<f64>::zeros(nsta);
    let mut out_curvature = Array1::<f64>::zeros(nsta);
    let mut out_expectation = Array1::<f64>::zeros(nsta);
    let mut out_expectation_gradient = Array1::<f64>::zeros(nsta);
    let mut residual_ambiguities = Vec::new();
    let mut undecidable_slopes: Option<String> = None;
    let mut same_v_different_b: Option<String> = None;
    let mut cubic_rows = Vec::new();
    for (start, end) in energy_groups {
        let m = end - start;
        let e0 = energies[start];
        let mut gap = f64::INFINITY;
        for q in 0..nsta {
            if q < start || q >= end {
                gap = gap.min((e0 - energies[q]).abs());
            }
        }
        let subspace_mixing = if gap.is_finite() { residual / gap } else { 0.0 };
        if !subspace_mixing.is_finite() {
            return Err(TbError::InvalidBandDerivativeParameter {
                parameter: "derivative",
                message: "nonfinite subspace error estimate for projected band derivatives".into(),
            });
        }
        // Single-state groups have no slope or curvature partition to make, so
        // skip the support contraction and error-scale scans entirely.
        let (v_rounding_scale, w_rounding_scale, v_leakage_scale, w_leakage_scale) = if m > 1 {
            let support =
                Array2::from_shape_fn((m, nsta), |(i, basis)| vectors[[start + i, basis]].norm());
            let v_mag = v_magnitude.as_ref().expect("multiplet velocity magnitude");
            let w_mag = w_magnitude.as_ref().expect("multiplet curvature magnitude");
            (
                supported_projection_scale(&support, v_mag),
                supported_projection_scale(&support, w_mag),
                local_projection_scale(&v_band, start, end),
                local_projection_scale(&w_band, start, end),
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };
        if !v_rounding_scale.is_finite()
            || !w_rounding_scale.is_finite()
            || !v_leakage_scale.is_finite()
            || !w_leakage_scale.is_finite()
        {
            return Err(TbError::InvalidBandDerivativeParameter {
                parameter: "derivative",
                message: "nonfinite projected error scale for band derivatives".into(),
            });
        }
        let a = v_band.slice(s![start..end, start..end]).to_owned();
        let w_p = w_band.slice(s![start..end, start..end]).to_owned();
        let o_p = o_band.slice(s![start..end, start..end]).to_owned();
        let mut b_p = w_p;
        let mut d_p = Array2::<Complex64>::zeros((m, m));
        let mut curvature_pre_scale = 0.0_f64;
        for i in 0..m {
            let gi = start + i;
            for j in 0..m {
                let gj = start + j;
                let mut b_value = b_p[[i, j]];
                let mut b_cancellation = if m > 1 { b_value.norm() } else { 0.0 };
                let mut d_value = Complex64::new(0.0, 0.0);
                for q in 0..nsta {
                    if q >= start && q < end {
                        continue;
                    }
                    let denominator = e0 - energies[q];
                    if denominator == 0.0 || !denominator.is_finite() {
                        return Err(TbError::AmbiguousBandBasis {
                            context: "band_derivatives_projected",
                            message: "degenerate subspace grouping left a zero or nonfinite energy denominator"
                                .into(),
                        });
                    }
                    let inv = 1.0 / denominator;
                    let r = Complex64::new(inv, 0.0);
                    let v_iq = v_band[[gi, q]];
                    let v_qj = v_band[[q, gj]];
                    let virtual_term = Complex64::new(2.0, 0.0) * v_iq * v_qj * r;
                    b_value += virtual_term;
                    if m > 1 {
                        b_cancellation += virtual_term.norm();
                    }
                    let o_iq = o_band[[gi, q]];
                    let o_qj = o_band[[q, gj]];
                    d_value += (o_iq * v_qj + v_iq * o_qj) * r;
                }
                b_p[[i, j]] = b_value;
                if m > 1 {
                    if !b_cancellation.is_finite() {
                        return Err(TbError::InvalidBandDerivativeParameter {
                            parameter: "derivative",
                            message: "nonfinite curvature pre-cancellation error scale".into(),
                        });
                    }
                    curvature_pre_scale = curvature_pre_scale.max(b_cancellation);
                }
                d_p[[i, j]] = d_value;
            }
        }
        let curvature_rounding_scale = if m > 1 {
            curvature_pre_scale.max(w_rounding_scale)
        } else {
            0.0
        };
        let curvature_leakage_scale = if m > 1 {
            curvature_rounding_scale.max(w_leakage_scale)
        } else {
            0.0
        };
        if !matrix_is_finite(&a)
            || !matrix_is_finite(&b_p)
            || !matrix_is_finite(&d_p)
            || !matrix_is_finite(&o_p)
        {
            return Err(TbError::InvalidBandDerivativeParameter {
                parameter: "derivative",
                message: "effective block matrices contain nonfinite entries".into(),
            });
        }
        let EigenSystem {
            energies: slopes,
            vectors: u_a,
            scale: a_scale,
            residual: a_residual,
            ..
        } = hermitian_eigensystem(&a)?;
        let (trusted_slope_tol, a_tol) = if m > 1 {
            let slope_rounding_scale = v_rounding_scale.max(a_scale);
            let slope_leakage_scale = slope_rounding_scale.max(v_leakage_scale);
            let trusted = projected_trusted_tolerance(slope_rounding_scale, nsta, a_residual);
            let conservative = projected_error_tolerance(
                slope_rounding_scale,
                slope_leakage_scale,
                nsta,
                a_residual,
                subspace_mixing,
            );
            if !trusted.is_finite() || !conservative.is_finite() {
                return Err(TbError::InvalidBandDerivativeParameter {
                    parameter: "derivative",
                    message: "nonfinite slope error tolerance for projected band derivatives"
                        .into(),
                });
            }
            (trusted, conservative)
        } else {
            (0.0, 0.0)
        };
        let mut slope_groups = Vec::new();
        for (gs, ge) in group_sorted_values(&slopes, a_tol) {
            let span = slopes[ge - 1] - slopes[gs];
            if span > trusted_slope_tol {
                undecidable_slopes = Some(format!(
                    "multiplet at E={e0:e} has a slope split of {span:.6e} between {:.6e} and {:.6e}, beyond the trusted rounding tolerance {trusted_slope_tol:.3e} but within the conservative error estimate {a_tol:.3e}; the slope partition is numerically undecidable",
                    slopes[gs],
                    slopes[ge - 1]
                ));
                break;
            }
            slope_groups.push((gs, ge));
        }
        if undecidable_slopes.is_some() {
            break;
        }
        let b_a = transform_basis(&u_a, &b_p);
        let o_a = transform_basis(&u_a, &o_p);
        let d_a = transform_basis(&u_a, &d_p);
        if !matrix_is_finite(&b_a) || !matrix_is_finite(&o_a) || !matrix_is_finite(&d_a) {
            return Err(TbError::InvalidBandDerivativeParameter {
                parameter: "derivative",
                message: "A-eigenbasis block transformation produced nonfinite matrices".into(),
            });
        }
        let mut r_b = Array2::<Complex64>::zeros((m, m));
        let mut slope_group_of = vec![0usize; m];
        let mut same_vb_groups: Vec<(usize, usize)> = Vec::new();
        let mut b_group_id_of = vec![0usize; m];
        let mut next_b_group_id = 0usize;
        let mut slope_block_ranges: Vec<(usize, usize, usize)> = Vec::new();
        for (slope_index, (gs, ge)) in slope_groups.iter().copied().enumerate() {
            let s = ge - gs;
            for local in gs..ge {
                slope_group_of[local] = slope_index;
            }
            let b_sub = b_a.slice(s![gs..ge, gs..ge]).to_owned();
            let EigenSystem {
                energies: b_values,
                vectors: r_g,
                scale: b_scale,
                residual: b_residual,
                ..
            } = hermitian_eigensystem(&b_sub)?;
            let b_tol = if s > 1 {
                let curvature_scale = curvature_rounding_scale.max(b_scale);
                let leakage_scale = curvature_leakage_scale.max(b_scale);
                let tolerance = projected_error_tolerance(
                    curvature_scale,
                    leakage_scale,
                    nsta,
                    b_residual,
                    subspace_mixing,
                );
                if !tolerance.is_finite() {
                    return Err(TbError::InvalidBandDerivativeParameter {
                        parameter: "derivative",
                        message:
                            "nonfinite curvature error tolerance for projected band derivatives"
                                .into(),
                    });
                }
                tolerance
            } else {
                0.0
            };
            let b_groups = group_sorted_values(&b_values, b_tol);
            for (bs, be) in &b_groups {
                if *be - *bs > 1 {
                    residual_ambiguities.push(format!(
                        "multiplet at E={e0:e} has {} states with equal slope {:.6e} and equal curvature {:.6e}; individual band labels are not fixed by the A/B block kernel",
                        *be - *bs,
                        slopes[gs],
                        b_values[*bs]
                    ));
                }
                same_vb_groups.push((gs + *bs, gs + *be));
                for local in (gs + *bs)..(gs + *be) {
                    b_group_id_of[local] = next_b_group_id;
                }
                next_b_group_id += 1;
            }
            slope_block_ranges.push((gs, ge, b_groups.len()));
            for i in 0..s {
                for j in 0..s {
                    r_b[[gs + i, gs + j]] = r_g[[i, j]];
                }
            }
        }
        let b_f = transform_basis(&r_b, &b_a);
        let o_f = transform_basis(&r_b, &o_a);
        let d_f = transform_basis(&r_b, &d_a);
        if !matrix_is_finite(&b_f) || !matrix_is_finite(&o_f) || !matrix_is_finite(&d_f) {
            return Err(TbError::InvalidBandDerivativeParameter {
                parameter: "derivative",
                message: "curvature-eigenbasis block transformation produced nonfinite matrices"
                    .into(),
            });
        }
        // Equal-slope states split by different curvatures are resolved by B,
        // but a third-order effective term mixes them at first order in the
        // perturbation parameter. That addition is needed for the expectation
        // gradient only when O couples distinct curvature blocks.
        let o_scale = o_f.iter().map(|z| z.norm()).fold(0.0_f64, f64::max);
        let o_tolerance = 64.0 * f64::EPSILON * (m.max(1) as f64) * o_scale;
        for (gs, ge, b_group_count) in &slope_block_ranges {
            if *b_group_count <= 1 || *ge - *gs <= 1 {
                continue;
            }
            let mut coupled = false;
            'blocks: for i in *gs..*ge {
                for j in *gs..*ge {
                    if b_group_id_of[i] == b_group_id_of[j] {
                        continue;
                    }
                    if o_f[[i, j]].norm() > o_tolerance {
                        coupled = true;
                        break 'blocks;
                    }
                }
            }
            if coupled && same_v_different_b.is_none() {
                same_v_different_b = Some(format!(
                    "multiplet at E={e0:e} has {} states with equal first-order slope {:.6e} but {} distinct curvature blocks coupled by the operator; a third-order effective term is required for the first-order expectation gradient",
                    *ge - *gs,
                    slopes[*gs],
                    b_group_count
                ));
            }
        }
        let mut velocity_local = Array1::<f64>::zeros(m);
        let mut curvature_local = Array1::<f64>::zeros(m);
        let mut expectation_local = Array1::<f64>::zeros(m);
        let mut expectation_gradient_local = Array1::<f64>::zeros(m);
        for i in 0..m {
            let mut velocity = 0.0_f64;
            for a in 0..m {
                velocity += r_b[[i, a]].norm_sqr() * slopes[a];
            }
            velocity_local[i] = velocity;
        }
        for i in 0..m {
            let curvature = b_f[[i, i]];
            let expectation = o_f[[i, i]];
            let mut gradient = d_f[[i, i]];
            for j in 0..m {
                if slope_group_of[j] == slope_group_of[i] {
                    continue;
                }
                let denominator = velocity_local[i] - velocity_local[j];
                if denominator == 0.0 || !denominator.is_finite() {
                    return Err(TbError::AmbiguousBandBasis {
                        context: "band_derivatives_projected",
                        message:
                            "distinct slope blocks produced a zero or nonfinite slope difference"
                                .into(),
                    });
                }
                gradient += o_f[[i, j]] * b_f[[j, i]] / Complex64::new(denominator, 0.0);
            }
            if !velocity_local[i].is_finite()
                || !curvature.re.is_finite()
                || !curvature.im.is_finite()
                || !expectation.re.is_finite()
                || !expectation.im.is_finite()
                || !gradient.re.is_finite()
                || !gradient.im.is_finite()
            {
                return Err(TbError::InvalidBandDerivativeParameter {
                    parameter: "derivative",
                    message: format!("nonfinite derivative value at energy {e0:e}, local band {i}"),
                });
            }
            curvature_local[i] = curvature.re;
            expectation_local[i] = expectation.re;
            expectation_gradient_local[i] = gradient.re;
        }
        for i in 0..m {
            let band = start + i;
            out_energies[band] = e0;
            out_velocity[band] = velocity_local[i];
            out_curvature[band] = curvature_local[i];
            out_expectation[band] = expectation_local[i];
            out_expectation_gradient[band] = expectation_gradient_local[i];
        }
        for (lo, hi) in same_vb_groups {
            let mut coeff_v2 = 0.0_f64;
            let mut coeff_b = 0.0_f64;
            for i in lo..hi {
                let s = expectation_gradient_local[i];
                let vel = velocity_local[i];
                let curv = curvature_local[i];
                coeff_v2 += s * vel * vel;
                coeff_b += s * curv;
            }
            if !coeff_v2.is_finite() || !coeff_b.is_finite() {
                return Err(TbError::InvalidBandDerivativeParameter {
                    parameter: "derivative",
                    message: format!("nonfinite cubic coefficient at energy {e0:e}"),
                });
            }
            cubic_rows.push([e0, coeff_v2, coeff_b, gap]);
        }
    }
    Ok(BlockAnalysis {
        per_band: PointDerivatives {
            energies: out_energies,
            velocity: out_velocity,
            curvature: out_curvature,
            expectation: out_expectation,
            expectation_gradient: out_expectation_gradient,
        },
        residual_ambiguities,
        undecidable_slopes,
        same_v_different_b,
        cubic_rows,
    })
}

#[cfg(test)]
mod tests {
    use super::{group_sorted_values, group_sorted_values_by};
    use ndarray::array;

    #[test]
    fn value_grouping_does_not_chain_adjacent_gaps_across_tolerance() {
        let values = array![0.0, 0.9, 1.8, 4.0];
        assert_eq!(
            group_sorted_values(&values, 1.0),
            vec![(0, 2), (2, 3), (3, 4)]
        );
    }

    #[test]
    fn value_grouping_keeps_deeply_offset_values_out_of_a_chain() {
        let offset = 1.0e9;
        let tolerance = 1.0e-3;
        let values = array![offset, offset + 0.8 * tolerance, offset + 1.6 * tolerance,];
        assert_eq!(
            group_sorted_values(&values, tolerance),
            vec![(0, 2), (2, 3)]
        );
    }

    #[test]
    fn value_grouping_checks_every_pair_under_nonuniform_tolerance() {
        let values = array![0.0, 1.0, 2.0];
        let tolerance = |first: usize, second: usize| {
            if first == 1 && second == 2 { 0.0 } else { 3.0 }
        };
        assert_eq!(
            group_sorted_values_by(&values, tolerance),
            vec![(0, 2), (2, 3)]
        );
    }

    #[test]
    fn value_grouping_keeps_equal_run_whole_when_only_one_member_conflicts() {
        let values = array![0.0, 1.0, 1.0];
        let tolerance = |first: usize, second: usize| {
            if first == 0 && second == 2 { 0.0 } else { 3.0 }
        };
        assert_eq!(
            group_sorted_values_by(&values, tolerance),
            vec![(0, 1), (1, 3)]
        );
    }
}
