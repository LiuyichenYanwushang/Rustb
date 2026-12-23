//! Physics calculation methods for tight-binding models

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
//! model.set_onsite(&arr1(&[0.3, -0.3]), None)?;
//!
//! // H(k) in both gauges, and a batch sharing one Fourier preparation.
//! let k = arr1(&[0.3, 0.15]);
//! let h_atom = model.hamiltonian(at(&k), Gauge::Atom)?;
//! let h_lattice = model.hamiltonian(at(&k), Gauge::Lattice)?;
//! assert_eq!(h_atom.dim(), h_lattice.dim());
//!
//! let mesh = KMesh::new([11, 11])?;
//! let hams = model.hamiltonian(on(&mesh), Gauge::Atom)?;
//! assert_eq!(hams.dim(), (121, model.nsta(), model.nsta()));
//!
//! // Gaussian-broadened DOS on the same mesh.
//! let (energy, dos) = model.dos(&mesh, &EnergyGrid::new(-3.0, 3.0, 101)?, 0.05)?;
//! assert_eq!(energy.len(), 101);
//! assert_eq!(dos.len(), 101);
//! assert!(dos.iter().all(|&d| d.is_finite() && d >= 0.0));
//! # Ok(())
//! # }
//! ```
use crate::derivatives::BandDerivatives as BandDerivativeValues;
use crate::error::{Result, TbError, check_array_size};
use crate::math::all_finite;
use crate::solve_ham::{Solve, check_finite_hamiltonian};
use crate::{Batch, EnergyGrid, Gauge, KMesh, Model, Point, RMatrixData, on};
use ndarray::prelude::*;
use ndarray::*;
use num_complex::Complex;
use rayon::prelude::*;
use std::f64::consts::PI;

mod sealed {
    pub trait Sealed {}
    impl Sealed for crate::Point<'_> {}
    impl Sealed for crate::Batch<'_> {}
}

/// Query-dependent output ranks for [`Model::hamiltonian`], [`Model::velocity`],
/// [`Model::velocity_projected`], [`Model::velocity_diagonal`],
/// [`Model::band_derivatives_projected`], [`Model::band_hessian`] and
/// [`Model::expectation_gradient`]. Use [`crate::at`] for a single point or
/// [`crate::on`] for a batch; concrete calls need no trait import. An energy
/// selection applies to eigenvalues, not to operators in the model basis.
/// This trait is sealed: only these two query types select operator ranks.
///
/// ```compile_fail
/// use Rustb::{at, Model, Gauge};
/// fn invalid(model: &Model<false, 1>) {
///     let _ = model.hamiltonian(at(&ndarray::array![0.0]).window(-1., 1., 0.), Gauge::Atom);
/// }
/// ```
pub trait BlochQuery<M>: sealed::Sealed {
    /// `(nsta, nsta)` for a point, `(nk, nsta, nsta)` for a batch.
    type Hamiltonian;
    /// `(n_proj, nsta, nsta)` for a point, with a leading `nk` axis for a batch.
    type Velocity;
    /// `(nsta,)` for a point, `(nk, nsta)` for a batch.
    type Energies;
    /// `(DIM, nsta)` for a point, with a leading `nk` axis for a batch.
    type DiagonalVelocity;
    /// `BandDerivatives<Array1<f64>>` for a point, `BandDerivatives<Array2<f64>>`
    /// for a batch.
    type BandDerivatives;
    /// `(DIM, DIM, nsta)` for a point, `(nk, DIM, DIM, nsta)` for a batch.
    type BandHessian;
    /// `(DIM, nsta)` for a point, `(nk, DIM, nsta)` for a batch.
    type ExpectationGradient;

    #[doc(hidden)]
    fn eval_hamiltonian(self, model: &M, gauge: Gauge) -> Result<Self::Hamiltonian>;
    #[doc(hidden)]
    fn eval_velocity(
        self,
        model: &M,
        gauge: Gauge,
        directions: &ArrayRef2<f64>,
    ) -> Result<(Self::Velocity, Self::Hamiltonian)>;
    #[doc(hidden)]
    fn eval_velocity_diagonal(self, model: &M) -> Result<(Self::Energies, Self::DiagonalVelocity)>;
    #[doc(hidden)]
    fn eval_band_derivatives_projected(
        self,
        model: &M,
        direction: &[f64],
        operator: &Array2<Complex<f64>>,
    ) -> Result<Self::BandDerivatives>;
    #[doc(hidden)]
    fn eval_band_hessian(self, model: &M) -> Result<Self::BandHessian>;
    #[doc(hidden)]
    fn eval_expectation_gradient(
        self,
        model: &M,
        operator: &Array2<Complex<f64>>,
    ) -> Result<Self::ExpectationGradient>;
}

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> BlochQuery<Model<SPIN, DIM, R>>
    for Point<'_>
{
    type Hamiltonian = Array2<Complex<f64>>;
    type Velocity = Array3<Complex<f64>>;
    type Energies = Array1<f64>;
    type DiagonalVelocity = Array2<f64>;
    type BandDerivatives = BandDerivativeValues<Array1<f64>>;
    type BandHessian = Array3<f64>;
    type ExpectationGradient = Array2<f64>;

    fn eval_hamiltonian(
        self,
        model: &Model<SPIN, DIM, R>,
        gauge: Gauge,
    ) -> Result<Self::Hamiltonian> {
        let h = model.hamiltonian(on(&self.k.insert_axis(Axis(0))), gauge)?;
        Ok(h.index_axis_move(Axis(0), 0))
    }

    fn eval_velocity(
        self,
        model: &Model<SPIN, DIM, R>,
        gauge: Gauge,
        directions: &ArrayRef2<f64>,
    ) -> Result<(Self::Velocity, Self::Hamiltonian)> {
        let (v, h) =
            model.velocity_projected(on(&self.k.insert_axis(Axis(0))), gauge, directions)?;
        Ok((v.index_axis_move(Axis(0), 0), h.index_axis_move(Axis(0), 0)))
    }

    fn eval_velocity_diagonal(
        self,
        model: &Model<SPIN, DIM, R>,
    ) -> Result<(Self::Energies, Self::DiagonalVelocity)> {
        let (energies, velocities) = model.velocity_diagonal(on(&self.k.insert_axis(Axis(0))))?;
        Ok((
            energies.index_axis_move(Axis(0), 0),
            velocities.index_axis_move(Axis(0), 0),
        ))
    }

    fn eval_band_derivatives_projected(
        self,
        model: &Model<SPIN, DIM, R>,
        direction: &[f64],
        operator: &Array2<Complex<f64>>,
    ) -> Result<Self::BandDerivatives> {
        let result = model.band_derivatives_projected_batch(
            self.k.insert_axis(Axis(0)),
            direction,
            operator,
            false,
        )?;
        let BandDerivativeValues {
            energies,
            velocity,
            curvature,
            expectation,
            expectation_gradient,
        } = result;
        Ok(BandDerivativeValues {
            energies: energies.index_axis_move(Axis(0), 0),
            velocity: velocity.index_axis_move(Axis(0), 0),
            curvature: curvature.index_axis_move(Axis(0), 0),
            expectation: expectation.index_axis_move(Axis(0), 0),
            expectation_gradient: expectation_gradient.index_axis_move(Axis(0), 0),
        })
    }

    fn eval_band_hessian(self, model: &Model<SPIN, DIM, R>) -> Result<Self::BandHessian> {
        let hessian = model.band_hessian_batch(self.k.insert_axis(Axis(0)), false)?;
        Ok(hessian.index_axis_move(Axis(0), 0))
    }

    fn eval_expectation_gradient(
        self,
        model: &Model<SPIN, DIM, R>,
        operator: &Array2<Complex<f64>>,
    ) -> Result<Self::ExpectationGradient> {
        let gradient =
            model.expectation_gradient_batch(self.k.insert_axis(Axis(0)), operator, false)?;
        Ok(gradient.index_axis_move(Axis(0), 0))
    }
}

// Do not initialize Rayon for serial queries. Parallel queries still share the
// Fourier preparation over each contiguous range of k-points.
fn parallel_chunk(batch: &Batch<'_>) -> Option<usize> {
    let nk = batch.points.nrows();
    if batch.parallel_linalg() && nk > 1 {
        let chunk = nk.div_ceil(rayon::current_num_threads());
        (chunk < nk).then_some(chunk)
    } else {
        None
    }
}

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> BlochQuery<Model<SPIN, DIM, R>>
    for Batch<'_>
{
    type Hamiltonian = Array3<Complex<f64>>;
    type Velocity = Array4<Complex<f64>>;
    type Energies = Array2<f64>;
    type DiagonalVelocity = Array3<f64>;
    type BandDerivatives = BandDerivativeValues<Array2<f64>>;
    type BandHessian = Array4<f64>;
    type ExpectationGradient = Array3<f64>;

    fn eval_hamiltonian(
        self,
        model: &Model<SPIN, DIM, R>,
        gauge: Gauge,
    ) -> Result<Self::Hamiltonian> {
        model.validate_bloch_input(self.points, 0)?;
        let h = if let Some(chunk) = parallel_chunk(&self) {
            let mut out = Array3::zeros((self.points.nrows(), model.nsta(), model.nsta()));
            self.points
                .axis_chunks_iter(Axis(0), chunk)
                .into_par_iter()
                .zip(out.axis_chunks_iter_mut(Axis(0), chunk).into_par_iter())
                .for_each(|(points, mut ham)| ham.assign(&model.gen_ham_batch(&points, gauge)));
            out
        } else {
            model.gen_ham_batch(&self.points, gauge)
        };
        for ham in h.outer_iter() {
            check_finite_hamiltonian(&ham)?;
        }
        Ok(h)
    }

    fn eval_velocity(
        self,
        model: &Model<SPIN, DIM, R>,
        gauge: Gauge,
        directions: &ArrayRef2<f64>,
    ) -> Result<(Self::Velocity, Self::Hamiltonian)> {
        if directions.ncols() != DIM {
            return Err(TbError::DimensionMismatch {
                context: "velocity projection dimension".into(),
                expected: DIM,
                found: directions.ncols(),
            });
        }
        let nproj = directions.nrows();
        check_array_size::<f64>(&[nproj, DIM])?;
        if nproj == 0 {
            // Return H directly; an empty velocity slice would retain its GEMM buffer.
            let h = self.eval_hamiltonian(model, gauge)?;
            let (nk, n, _) = h.dim();
            return Ok((Array4::zeros((nk, 0, n, n)), h));
        }
        model.validate_bloch_input(self.points, nproj)?;
        if directions.iter().any(|x| !x.is_finite()) {
            return Err(TbError::Other(
                "velocity projection weights must be finite".into(),
            ));
        }
        let (v, h) = if let Some(chunk) = parallel_chunk(&self) {
            let nk = self.points.nrows();
            let n = model.nsta();
            let mut v = Array4::zeros((nk, nproj, n, n));
            let mut h = Array3::zeros((nk, n, n));
            self.points
                .axis_chunks_iter(Axis(0), chunk)
                .into_par_iter()
                .zip(v.axis_chunks_iter_mut(Axis(0), chunk).into_par_iter())
                .zip(h.axis_chunks_iter_mut(Axis(0), chunk).into_par_iter())
                .for_each(|((points, mut velocity), mut ham)| {
                    let (vc, hc) = model.gen_v_projected_batch(&points, gauge, directions);
                    velocity.assign(&vc);
                    ham.assign(&hc);
                });
            (v, h)
        } else {
            model.gen_v_projected_batch(&self.points, gauge, directions)
        };
        for ham in h.outer_iter() {
            check_finite_hamiltonian(&ham)?;
        }
        // The GEMM buffer has an H matrix between contiguous velocity blocks.
        if v.outer_iter().any(|block| !all_finite(&block)) {
            return Err(TbError::Other(
                "velocity contains nonfinite matrix elements".into(),
            ));
        }
        Ok((v, h))
    }

    fn eval_velocity_diagonal(
        self,
        model: &Model<SPIN, DIM, R>,
    ) -> Result<(Self::Energies, Self::DiagonalVelocity)> {
        model.velocity_diagonal_batch(self.points, self.parallel_linalg())
    }

    fn eval_band_derivatives_projected(
        self,
        model: &Model<SPIN, DIM, R>,
        direction: &[f64],
        operator: &Array2<Complex<f64>>,
    ) -> Result<Self::BandDerivatives> {
        let parallel = self.parallel_linalg();
        model.band_derivatives_projected_batch(self.points, direction, operator, parallel)
    }

    fn eval_band_hessian(self, model: &Model<SPIN, DIM, R>) -> Result<Self::BandHessian> {
        let parallel = self.parallel_linalg();
        model.band_hessian_batch(self.points, parallel)
    }

    fn eval_expectation_gradient(
        self,
        model: &Model<SPIN, DIM, R>,
        operator: &Array2<Complex<f64>>,
    ) -> Result<Self::ExpectationGradient> {
        let parallel = self.parallel_linalg();
        model.expectation_gradient_batch(self.points, operator, parallel)
    }
}

/// Gauge a freshly assembled Bloch or projected position block in place.
pub(crate) fn apply_atom_gauge(
    mut matrix: ArrayViewMut2<'_, Complex<f64>>,
    phases: &[Complex<f64>],
) {
    assert_eq!(matrix.dim(), (phases.len(), phases.len()));
    for (mut row, phase) in matrix.outer_iter_mut().zip(phases) {
        let left = phase.conj();
        let row = row.as_slice_mut().expect("contiguous Bloch row");
        for (value, &right) in row.iter_mut().zip(phases) {
            *value *= left * right;
        }
    }
}

/// Sum R blocks for several coefficient rows without copying the block array.
/// Used for H, its Cartesian derivatives, and the position matrix Fourier sum.
pub(crate) fn fourier_sum<S, D>(
    coefficients: &ArrayView2<'_, Complex<f64>>,
    blocks: &ArrayBase<S, D>,
) -> Array2<Complex<f64>>
where
    S: Data<Elem = Complex<f64>>,
    D: Dimension + RemoveAxis,
{
    let nr = blocks.len_of(Axis(0));
    assert_eq!(
        coefficients.ncols(),
        nr,
        "Fourier coefficient/support mismatch"
    );
    let width = blocks.shape()[1..]
        .iter()
        .try_fold(1usize, |size, &axis| size.checked_mul(axis))
        .expect("Fourier block size overflow");
    let mut result = Array2::zeros((coefficients.nrows(), width));
    fourier_sum_into(coefficients, blocks, &mut result);
    result
}

/// Sum R blocks for several coefficient rows into a preallocated workspace.
/// `out` must have shape `(coefficients.nrows(), block_width)`; its previous
/// contents are overwritten.
pub(crate) fn fourier_sum_into<S, D>(
    coefficients: &ArrayView2<'_, Complex<f64>>,
    blocks: &ArrayBase<S, D>,
    out: &mut Array2<Complex<f64>>,
) where
    S: Data<Elem = Complex<f64>>,
    D: Dimension + RemoveAxis,
{
    let nr = blocks.len_of(Axis(0));
    assert_eq!(
        coefficients.ncols(),
        nr,
        "Fourier coefficient/support mismatch"
    );
    let width = blocks.shape()[1..]
        .iter()
        .try_fold(1usize, |size, &axis| size.checked_mul(axis))
        .expect("Fourier block size overflow");
    assert_eq!(
        out.dim(),
        (coefficients.nrows(), width),
        "Fourier output workspace shape mismatch"
    );
    if out.is_empty() {
        return;
    }
    if nr == 0 {
        out.fill(Complex::new(0.0, 0.0));
        return;
    }
    if coefficients.nrows() > 1
        && let Some(data) = blocks.as_slice()
    {
        let flat_blocks = ArrayView2::from_shape((nr, width), data).unwrap();
        ndarray::linalg::general_mat_mul(
            Complex::new(1.0, 0.0),
            coefficients,
            &flat_blocks,
            Complex::new(0.0, 0.0),
            out,
        );
    } else {
        // Preserve the cheap single-row AXPY path and support strided blocks
        // without materializing a potentially very large contiguous copy.
        out.fill(Complex::new(0.0, 0.0));
        for (weights, mut row) in coefficients.outer_iter().zip(out.outer_iter_mut()) {
            for (&weight, block) in weights.iter().zip(blocks.axis_iter(Axis(0))) {
                if let Some(data) = block.as_slice()
                    && i32::try_from(width).is_ok()
                {
                    crate::ndarray_lapack::zaxpy(weight, data, row.as_slice_mut().unwrap());
                } else {
                    for (value, &element) in row.iter_mut().zip(block.iter()) {
                        *value += weight * element;
                    }
                }
            }
        }
    }
}

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Model<SPIN, DIM, R> {
    /// Fourier transform the real-space Hamiltonian at fractional reciprocal coordinates.
    /// [`crate::at`] returns an `(nsta, nsta)` matrix and [`crate::on`] returns
    /// `(nk, nsta, nsta)` in input order. A serial batch shares a single GEMM
    /// for contiguous hopping blocks. [`Batch::parallel`] splits the batch into
    /// independent ranges of points without changing their order.
    ///
    /// With each basis state's own fractional centre in [`Gauge::Atom`],
    ///
    /// ```math
    /// H_{mn}(k)=\sum_R \langle m,0|\hat H|n,R\rangle
    ///             e^{2\pi i k\cdot(R-\tau_m+\tau_n)}.
    /// ```
    ///
    /// [`Gauge::Lattice`] omits the centres, giving a reciprocal-periodic matrix.
    /// Returns an error for invalid models, incorrectly sized or nonfinite
    /// points, or nonfinite transformed entries.
    pub fn hamiltonian<Q: BlochQuery<Self>>(
        &self,
        query: Q,
        gauge: Gauge,
    ) -> Result<Q::Hamiltonian> {
        query.eval_hamiltonian(self, gauge)
    }

    fn validate_bloch_input(&self, points: ArrayView2<'_, f64>, nproj: usize) -> Result<()> {
        let nk = points.nrows();
        let n = self.nsta();
        // One H row plus one derivative row per projected direction. Bound
        // the GEMM coefficients, outputs and position workspace before allocation.
        check_array_size::<Complex<f64>>(&[nk, nproj + 1, self.hamR.nrows()])?;
        check_array_size::<Complex<f64>>(&[nk, nproj + 1, n, n])?;
        if R::HAS_RMATRIX && nproj > 0 {
            check_array_size::<Complex<f64>>(&[nk, DIM, n, n])?;
        }
        self.validate_solver_input(points)
    }

    #[inline(always)]
    pub(crate) fn gen_ham<S: Data<Elem = f64>>(
        &self,
        kvec: &ArrayBase<S, Ix1>,
        gauge: Gauge,
    ) -> Array2<Complex<f64>> {
        self.gen_ham_batch(&kvec.view().insert_axis(Axis(0)), gauge)
            .index_axis_move(Axis(0), 0)
    }

    /// Construct H(k) for a batch of fractional k-points, shape `(nk, DIM)`.
    ///
    /// Returns `(nk, nsta, nsta)` in input order. A single GEMM reuses the
    /// hopping array across the supplied points when its storage is contiguous.
    /// This method does not create Rayon jobs. Callers choose the batch size
    /// and BLAS thread policy; the returned matrices occupy `nk * nsta²`
    /// complex numbers. Both lattice and atom gauges match [`Self::gen_ham`].
    pub(crate) fn gen_ham_batch<S: Data<Elem = f64>>(
        &self,
        points: &ArrayBase<S, Ix2>,
        gauge: Gauge,
    ) -> Array3<Complex<f64>> {
        let nsta = self.nsta();
        let mut hams = fourier_sum(&self.bloch_phases(points).view(), &self.ham)
            .into_shape_with_order((points.nrows(), nsta, nsta))
            .unwrap();
        if matches!(gauge, Gauge::Atom) && points.nrows() != 0 {
            let mut orbital_phases = vec![Complex::default(); nsta];
            for (k, ham) in points.outer_iter().zip(hams.outer_iter_mut()) {
                self.fill_orbital_phases(&k, &mut orbital_phases);
                apply_atom_gauge(ham, &orbital_phases);
            }
        }
        hams
    }

    pub(crate) fn bloch_phases<S: Data<Elem = f64>>(
        &self,
        points: &ArrayBase<S, Ix2>,
    ) -> Array2<Complex<f64>> {
        assert_eq!(
            points.ncols(),
            DIM,
            "k-point dimension must match the model"
        );
        assert_eq!(
            self.hamR.ncols(),
            DIM,
            "hopping translation dimension must match the model"
        );
        assert_eq!(
            self.ham.dim(),
            (self.hamR.nrows(), self.nsta(), self.nsta()),
            "hopping shape must match the model"
        );
        Array2::from_shape_fn((points.nrows(), self.hamR.nrows()), |(ik, ir)| {
            let dot = (0..DIM)
                .map(|axis| self.hamR[[ir, axis]] as f64 * points[[ik, axis]])
                .sum::<f64>();
            Complex::new(0.0, 2.0 * PI * dot).exp()
        })
    }

    pub(crate) fn fill_orbital_phases<S: Data<Elem = f64>>(
        &self,
        k: &ArrayBase<S, Ix1>,
        phases: &mut [Complex<f64>],
    ) {
        assert_eq!(phases.len(), self.nsta());
        for (state, phase) in phases.iter_mut().enumerate() {
            let dot = (0..DIM)
                .map(|axis| self.orb[[state, axis]] * k[axis])
                .sum::<f64>();
            *phase = Complex::new(0.0, 2.0 * PI * dot).exp();
        }
    }

    /// Computes the density of states $\rho(E)$ using Gaussian smearing.
    ///
    /// The DOS is defined as:
    ///
    /// $$\rho(E) = \frac{1}{N_k} \sum_{n,\mathbf{k}} \delta(E - E_{n\mathbf{k}})$$
    ///
    /// The delta function is approximated by a Gaussian of width $\sigma$:
    ///
    /// ```math
    /// \delta(x) \approx \frac{1}{\sqrt{2\pi}\,\sigma}\, e^{-x^2 / (2\sigma^2)}
    /// ```
    ///
    /// Diagonalizes `mesh` in parallel and returns `(energies, dos)` on `energy`.
    /// The energy range must have positive span and `sigma` must be finite
    /// and positive, in the same energy units as the Hamiltonian.
    pub fn dos(
        &self,
        mesh: &KMesh<DIM>,
        energy: &EnergyGrid,
        sigma: f64,
    ) -> Result<(Array1<f64>, Array1<f64>)> {
        validate_dos(energy, sigma)?;
        density_of_states(&self.energies(on(mesh).parallel())?, energy, sigma)
    }
}

// Shared by electronic and magnon DOS. Check before diagonalizing the mesh.
pub(crate) fn validate_dos(energy: &EnergyGrid, sigma: f64) -> Result<()> {
    energy.validate_dos()?;
    if !sigma.is_finite() || sigma <= 0.0 || !((2.0 * PI).sqrt().recip() / sigma).is_finite() {
        return Err(TbError::InvalidDosParameter {
            parameter: "sigma",
            message: "Gaussian width and peak must be finite and positive".into(),
        });
    }
    Ok(())
}

pub(crate) fn density_of_states(
    bands: &Array2<f64>,
    energy: &EnergyGrid,
    sigma: f64,
) -> Result<(Array1<f64>, Array1<f64>)> {
    let grid = energy.values();
    let mut dos = Array1::<f64>::zeros(grid.len());
    let peak = (2.0 * PI).sqrt().recip() / sigma;
    // exp(-39²/2) < 2^-1075: the unscaled term rounds to zero even with
    // subnormals. Disjoint energy tiles preserve the logical band order
    // at each bin while allowing a narrow peak to skip whole tiles.
    const ZERO_TAIL: f64 = 39.0;
    let chunk = grid
        .len()
        .div_ceil(4 * rayon::current_num_threads())
        .min(1024);
    // Very short tiles spend more time finding the interval and writing
    // adjacent bins than they save. Accumulate such bins in registers.
    // Use that same scalar fallback if a subtraction could overflow:
    // switching to e/σ − centre/σ need not preserve monotonic rounding.
    let largest = bands.iter().fold(0.0_f64, |a, x| a.max(x.abs()));
    let bound = largest + grid[0].abs().max(grid[grid.len() - 1].abs());
    if chunk < 16 || !bound.is_finite() {
        Zip::from(&mut dos).and(grid).par_for_each(|density, &e| {
            let mut sum = 0.0;
            if (e.abs() + largest) / sigma < ZERO_TAIL {
                for &centre in bands {
                    let delta = (e - centre) / sigma;
                    sum += (-0.5 * delta * delta).exp();
                }
            } else {
                for &centre in bands {
                    let difference = e - centre;
                    let delta = if difference.is_finite() {
                        difference / sigma
                    } else {
                        e / sigma - centre / sigma
                    };
                    if delta.abs() >= ZERO_TAIL {
                        continue; // Keep NaNs for the final check.
                    }
                    sum += (-0.5 * delta * delta).exp();
                }
            }
            *density = sum / bands.nrows() as f64 * peak;
        });
    } else {
        dos.as_slice_mut()
            .unwrap()
            .par_chunks_mut(chunk)
            .zip(grid.as_slice().unwrap().par_chunks(chunk))
            .for_each(|(values, samples)| {
                let first = samples[0];
                let last = samples[samples.len() - 1];
                for &centre in bands {
                    // Nondecreasing even on repeated grid values. Compare
                    // rounded deltas directly, never centre ± 39σ. If a band
                    // is NaN both bounds are false and it reaches the sum.
                    let lo = (first - centre) / sigma;
                    let hi = (last - centre) / sigma;
                    if lo >= ZERO_TAIL || hi <= -ZERO_TAIL {
                        continue;
                    }
                    let start = if lo <= -ZERO_TAIL {
                        samples.partition_point(|&e| (e - centre) / sigma <= -ZERO_TAIL)
                    } else {
                        0
                    };
                    let end = if hi >= ZERO_TAIL {
                        samples.partition_point(|&e| (e - centre) / sigma < ZERO_TAIL)
                    } else {
                        samples.len()
                    };
                    for (sum, &e) in values[start..end].iter_mut().zip(&samples[start..end]) {
                        let delta = (e - centre) / sigma;
                        *sum += (-0.5 * delta * delta).exp();
                    }
                }
                for sum in values {
                    *sum = *sum / bands.nrows() as f64 * peak;
                }
            });
    }
    if dos.iter().any(|x| !x.is_finite()) {
        return Err(TbError::Other("DOS contains nonfinite values".into()));
    }
    Ok((grid.clone(), dos))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::at;

    #[test]
    fn bloch_parallelism_respects_the_backend() {
        let points = Array2::zeros((8, 1));
        assert_eq!(parallel_chunk(&on(&points)), None);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let chunk = pool.install(|| parallel_chunk(&on(&points).parallel()));
        if cfg!(any(feature = "netlib-static", feature = "netlib-system")) {
            assert_eq!(chunk, None);
        } else {
            assert_eq!(chunk, Some(4));
        }
    }

    #[test]
    fn unequal_state_centres_match_analytic_bloch_phases_and_sewing() {
        fn check<const SPIN: bool>() {
            let mut model = Model::<SPIN, 2>::from_state_centres(
                array![[1.3, 0.4], [-0.2, 1.7]],
                array![[0.13, 0.21], [0.60, -0.14]],
                None,
            )
            .unwrap();
            let hopping = Complex::new(0.7, -0.3);
            model.hamR = array![[0, 0], [1, -1], [-1, 1]];
            model.ham = Array3::zeros((3, 2, 2));
            model.ham[[0, 0, 0]] = Complex::new(-0.4, 0.0);
            model.ham[[0, 1, 1]] = Complex::new(0.4, 0.0);
            model.ham[[1, 0, 1]] = hopping;
            model.ham[[2, 1, 0]] = hopping.conj();
            model.validate().unwrap();

            let points = array![[0.17, -0.23], [-0.29, 0.31], [1.17, -1.23]];
            for gauge in [Gauge::Atom, Gauge::Lattice] {
                let batch = model.hamiltonian(on(&points), gauge).unwrap();
                let parallel = model.hamiltonian(on(&points).parallel(), gauge).unwrap();
                for (ik, k) in points.outer_iter().enumerate() {
                    // R + tau_down - tau_up = (1.47, -1.35).
                    let dot = if matches!(gauge, Gauge::Atom) {
                        1.47 * k[0] - 1.35 * k[1]
                    } else {
                        k[0] - k[1]
                    };
                    let off_diagonal = hopping * Complex::from_polar(1.0, 2.0 * PI * dot);
                    let expected = array![
                        [Complex::new(-0.4, 0.0), off_diagonal],
                        [off_diagonal.conj(), Complex::new(0.4, 0.0)],
                    ];
                    let single = model.hamiltonian(at(&k), gauge).unwrap();
                    for actual in [
                        batch.index_axis(Axis(0), ik),
                        parallel.index_axis(Axis(0), ik),
                        single.view(),
                    ] {
                        assert!(
                            actual
                                .iter()
                                .zip(&expected)
                                .all(|(a, b)| (a - b).norm() < 1e-12)
                        );
                    }
                }
                // G = (1, -1): H(k+G) = D(G)^dagger H(k) D(G).
                let sewing = if matches!(gauge, Gauge::Atom) {
                    Complex::from_polar(1.0, 2.0 * PI * 0.82)
                } else {
                    Complex::new(1.0, 0.0)
                };
                assert!((batch[[2, 0, 1]] - batch[[0, 0, 1]] * sewing).norm() < 1e-12);
            }
        }
        check::<true>();
        check::<false>();
    }

    #[test]
    fn dos_uses_typed_grid_and_normalizes_by_k_count() {
        let model = Model::<true, 1>::new(array![[1.]], array![[0.]], None).unwrap();
        let mesh = KMesh::new([5]).unwrap();
        let energy = EnergyGrid::new(-1., 1., 3).unwrap();
        let (grid, dos) = model.dos(&mesh, &energy, 0.25).unwrap();
        assert_eq!(&grid, energy.values());
        for (&e, &density) in grid.iter().zip(&dos) {
            let expected = 8.0 * (-8.0 * e * e).exp() / (2.0 * PI).sqrt();
            assert!((density - expected).abs() < 1e-12);
        }
        for sigma in [0.0, f64::NAN, f64::INFINITY, f64::from_bits(1)] {
            assert!(matches!(
                model.dos(&mesh, &energy, sigma),
                Err(TbError::InvalidDosParameter { .. })
            ));
        }
        let huge = EnergyGrid::new(1e308, 1.1e308, 2).unwrap();
        let (_, tail) = density_of_states(&array![[-1e308]], &huge, 1e308).unwrap();
        assert!((tail[0] * 1e308 - (-2.0f64).exp() / (2.0 * PI).sqrt()).abs() < 1e-14);
        let same = EnergyGrid::new(0., 0., 1).unwrap();
        assert!(matches!(
            model.dos(&mesh, &same, 0.25),
            Err(TbError::InvalidEnergyRange { .. })
        ));
    }

    #[test]
    fn dos_matches_untruncated_scalar_sum_bit_for_bit() {
        fn check(bands: &Array2<f64>, grid: &EnergyGrid, sigma: f64) {
            validate_dos(grid, sigma).unwrap();
            let (_, dos) = density_of_states(bands, grid, sigma).unwrap();
            let peak = (2.0 * PI).sqrt().recip() / sigma;
            for (&e, &density) in grid.iter().zip(&dos) {
                let mut sum = 0.0;
                for &centre in bands {
                    let difference = e - centre;
                    let delta = if difference.is_finite() {
                        difference / sigma
                    } else {
                        e / sigma - centre / sigma
                    };
                    sum += (-0.5 * delta * delta).exp();
                }
                let expected = sum / bands.nrows() as f64 * peak;
                assert_eq!(
                    density.to_bits(),
                    expected.to_bits(),
                    "e={e}, sigma={sigma}"
                );
            }
        }

        // At e=0 and sigma=0.01 the two small terms round away only when
        // accumulated separately after the unit term.
        let bands = array![[0.0, 0.086, 0.086], [-1.0, 0.75, 1.5]];
        let grid = EnergyGrid::new(-2.0, 2.0, 129).unwrap();
        for sigma in [f64::MIN_POSITIVE / 8.0, 0.01, 0.06, 2.0, f64::MAX] {
            check(&bands, &grid, sigma);
            check(&bands.clone().slice_move(s![.., ..;-1]), &grid, sigma);
        }

        // Three subnormal terms at ±38.6 widths survive normalization together.
        let tails = EnergyGrid::new(-39.0, 39.0, 781).unwrap();
        check(&Array2::zeros((1, 3)), &tails, 1.0);
        let huge = EnergyGrid::new(1e308, 1.2e308, 3).unwrap();
        check(&array![[-f64::MAX, -1e308]], &huge, f64::MAX);
        // Both sides of the subtraction-overflow boundary in the same grid.
        let mixed = EnergyGrid::new(1e307, 1.7e308, 513).unwrap();
        check(&array![[-1e308, 1e308]], &mixed, 1e308);

        // Here centre ± 39σ both round to centre; every copy of the
        // repeated centre must still receive the full peak.
        let centre = 2.0_f64.powi(53);
        let repeated = EnergyGrid::new(centre - 8., centre + 8., 4097).unwrap();
        check(&array![[centre, centre + 2.]], &repeated, 0.01);

        // The same bins take different paths in single- and multi-worker pools.
        let strided = bands.slice_move(s![.., ..;-1]);
        for workers in [1, 4] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| {
                    check(&strided, &grid, 0.01);
                    check(&strided, &grid, 1.0);
                    assert!(density_of_states(&array![[f64::NAN]], &grid, 0.01).is_err());
                });
        }
    }

    #[test]
    fn dos_rejects_nan_and_overflow_after_normalization() {
        let grid = EnergyGrid::new(0.0, 1.0, 2).unwrap();
        let sigma = f64::MIN_POSITIVE / 8.0;
        validate_dos(&grid, sigma).unwrap(); // One peak fits, but two do not.
        for bands in [array![[f64::NAN]], array![[0.0, 0.0]]] {
            assert!(matches!(
                density_of_states(&bands, &grid, sigma),
                Err(TbError::Other(_))
            ));
        }
    }

    #[test]
    fn bloch_queries_check_inputs_and_nonfinite_fourier_results() {
        let mut model = Model::<false, 1>::new(array![[1.]], array![[0.]], None).unwrap();
        let gauge = Gauge::Atom;
        assert!(model.hamiltonian(at(&array![0., 0.]), gauge).is_err());
        assert!(
            model
                .velocity(on(&array![[0.], [f64::NAN]]).parallel(), gauge)
                .is_err()
        );
        let point = array![0.];
        assert!(
            model
                .velocity_projected(at(&point), gauge, &array![[f64::INFINITY]])
                .is_err()
        );
        assert!(
            model
                .velocity_projected(at(&point), gauge, &array![[0., 1.]])
                .is_err()
        );
        let empty = Array2::zeros((0, 1));
        let (v, h) = model.velocity(on(&empty).parallel(), gauge).unwrap();
        assert_eq!(v.dim(), (0, 1, 1, 1));
        assert_eq!(h.dim(), (0, 1, 1));
        let wrong = Array2::zeros((0, 2));
        assert!(model.hamiltonian(on(&wrong), gauge).is_err());
        model.add_hop(f64::MAX, 0, 0, &array![1], None).unwrap();
        assert!(model.hamiltonian(at(&point), gauge).is_err());
        assert!(model.velocity(at(&point), gauge).is_err());
        model.hamR = Array2::zeros((2, 1));
        assert!(model.velocity(on(&empty), gauge).is_err());
    }

    #[test]
    fn velocity_checks_later_blocks_even_when_all_hamiltonians_are_finite() {
        let mut model = Model::<false, 1>::new(array![[1.]], array![[0.]], None).unwrap();
        model.add_hop(1., 0, 0, &array![1], None).unwrap();
        // H = 2 cos(2πk); only the second projected derivative overflows.
        let points = array![[0.], [0.25]];
        let weights = array![[1e308]];
        model
            .velocity_projected(at(&points.row(0)), Gauge::Lattice, &weights)
            .unwrap();
        for batch in [on(&points), on(&points).parallel()] {
            assert!(matches!(
                model.velocity_projected(batch, Gauge::Lattice, &weights),
                Err(TbError::Other(s)) if s == "velocity contains nonfinite matrix elements"
            ));
        }
    }

    #[test]
    fn fourier_sum_matches_scalar_sum_across_layouts() {
        let coefficients = Array2::from_shape_fn((4, 9), |(row, ir)| {
            Complex::new(0.3 * (row + ir + 1) as f64, 0.2 * row as f64 - ir as f64)
        });
        let coefficients_f = Array2::from_shape_fn((4, 9).f(), |index| coefficients[index]);
        let coefficients_strided =
            Array2::from_shape_fn((8, 18), |(row, ir)| coefficients[[row / 2, ir / 2]]);
        let blocks = Array3::from_shape_fn((9, 2, 5), |(ir, i, j)| {
            Complex::new(
                0.7 * (ir + 2 * i + j) as f64,
                0.4 * (ir + i) as f64 - j as f64,
            )
        });

        for coefficients in [
            coefficients.view(),
            coefficients_f.view(),
            coefficients_strided.slice(s![..;2, ..;2]),
            coefficients.slice(s![..;-1, ..;-1]),
            coefficients.slice(s![..1, ..]),
            coefficients.slice(s![..0, ..]),
        ] {
            for blocks in [
                blocks.view(),
                blocks.slice(s![..;-1, .., ..]),
                blocks.slice(s![.., .., ..;-1]),
                blocks.slice(s![.., .., ..;2]),
            ] {
                let (_, ni, nj) = blocks.dim();
                let expected =
                    Array2::from_shape_fn((coefficients.nrows(), ni * nj), |(row, col)| {
                        (0..coefficients.ncols())
                            .map(|ir| coefficients[[row, ir]] * blocks[[ir, col / nj, col % nj]])
                            .sum::<Complex<f64>>()
                    });
                let actual = fourier_sum(&coefficients, &blocks);
                assert_eq!(actual.dim(), expected.dim());
                for (index, &value) in expected.indexed_iter() {
                    assert!((actual[index] - value).norm() < 1e-12, "at {index:?}");
                }
            }
        }
    }
}
