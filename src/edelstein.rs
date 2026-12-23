//! Cubic Edelstein response in the fixed Lattice gauge.
//!
//! # Formula
//!
//! The DC constant-relaxation-time cubic Edelstein band kernel is evaluated
//! from the directional band derivatives of
//! [`Model::band_derivatives_projected`](crate::Model::band_derivatives_projected)
//! and the constant spin operator `O = S_a / ħ = σ_a / 2`. For a Cartesian
//! direction `w`, an explicit spin axis `a` and an electronic occupation
//! `f(E; μ, T)`, the response is
//!
//! ```math
//! C = \frac{1}{|\det \mathrm{lat}|}
//!     \int_{[0,1)^d} d^d k \sum_g
//!     \left[
//!       (s' v^2)_g f''(E_g; \mu, T)
//!       - (s' b)_g \left(-\frac{\partial f}{\partial E_g}\right)
//!     \right].
//! ```
//!
//! Here `s' = ∂⟨S_a/ħ⟩/∂λ`, `v = ∂E/∂λ` and `b = ∂²E/∂λ²` are the
//! Lattice-gauge directional derivatives along `w`, `f'' = ∂²f/∂E²` is
//! [`Occupation::second_derivative`], and `-∂f/∂E` is
//! [`Occupation::minus_derivative`]. Each sum over `g` runs over
//! the same-slope/same-curvature groups returned by `cubic_terms_at`; persistent
//! degeneracies contribute their basis-invariant trace. All bands are summed,
//! without an energy window or band truncation. No charge, spin, `ℏ`, `e` or
//! relaxation-time prefactor is inserted.
//!
//! The direction is an unnormalised Cartesian weight vector, exactly as in the
//! derivative API: multiplying it by `w` multiplies the response by `w^3`.
//! The denominator is `|\det \mathrm{lat}|`, not the signed determinant.
//!
//! # Conventions
//!
//! * The spin operator is constructed once per call in the model basis with
//!   `S_a/ħ = σ_a ⊗ I / 2` in spin-major order. It is a constant Hermitian
//!   operator, shared by every k-point and every sample.
//! * All Hamiltonian derivatives use the fixed Lattice gauge (only hopping
//!   translations `R \cdot \mathrm{lat}` enter). The position-commutator
//!   velocity of [`crate::velocity`] is not used. In particular, unequal
//!   orbital centres of the two spin states do not add `X/Y` gauge terms to
//!   the fixed operator expectation or its derivative.
//! * The calculation is DC: `conditions.omega_ev` must be
//!   `Sampling::Fixed(0.0)`. `Parameters` validation, including the
//!   at-most-one-sampled-axis rule, is reused; `Integration::Direct` is the
//!   only accepted algorithm.
//! * Every sample must have finite positive temperature with a finite
//!   Fermi-window peak. The exact zero-temperature derivative is a Dirac
//!   delta and is rejected before k-mesh work, together with nonfinite or
//!   negative temperatures.
//! * One k-point spectrum (`cubic_terms_at`) is computed once and shared by
//!   every sample of the sampled axis. Uniform integration streams fixed
//!   contiguous k tiles and retains only per-sample partial sums, never band
//!   rows for the whole mesh. Tiles and adaptive frontier cells are evaluated
//!   in parallel except on reference Netlib builds (`netlib-static` or
//!   `netlib-system`), where linear algebra stays serial because CBLAS shares
//!   process-global state (`query::PARALLEL_LINALG`). Pin BLAS threads to one
//!   (`OPENBLAS_NUM_THREADS=1` or `MKL_NUM_THREADS=1`) when running parallel
//!   workers to avoid oversubscription. Adaptive refinement retains the
//!   current frontier and final leaf cells, so its working memory grows with
//!   the number of refined and leaf cells.
//!
//! # Adaptive cell refinement
//!
//! With `refinement = None` the response is the uniform average over the
//! `gen_kmesh` points, divided by `|\det \mathrm{lat}|`. With
//! `Some(CubicRefinement)` the same uniform mesh initialises a hierarchical
//! partition of cells: each base point is the centre of a cell of volume
//! fraction `1/n_k`, and a subdivided cell is replaced by its `2^DIM`
//! children, each with twice the resolution and half the width per axis.
//! Final leaves are weighted by their fractional Brillouin-zone cell volume.
//!
//! A cell is subdivided when either (i) the volume-weighted difference,
//! in returned response units (after dividing by `|\det \mathrm{lat}|`),
//! between the parent-centre response and the mean of its children exceeds
//! `tolerance` for at least one sample, or (ii) the nearest distinct-energy
//! gap of the parent or any child is below `near_gap_ev`. These are
//! heuristic refinement indicators: the reported parent-child difference is
//! **not** a rigorous error bound, and clearing the triggers does not certify a
//! quantitative integration-error bound. Refinement stops at `max_depth`;
//! [`CubicRefinementDiagnostics`] reports the deepest retained level, leaf
//! counts, the largest observed parent-child difference and leaves that were
//! not tested further at the depth limit. Child-centre offsets must remain
//! representable for the requested mesh: the deepest offset
//! `1 / (kmesh[axis] * 2^(max_depth + 1))` must exceed
//! `f64::EPSILON / 4` on every axis, otherwise the policy is rejected before
//! integration and any runtime child centre that folds into its parent (or a
//! periodic equivalent) is reported as an error rather than evaluated.
//!
//! # Errors
//!
//! Invalid response parameters (`Parameters`, `direction`, `spin`-model
//! mismatch is a compile-time restriction to `Model<true, ..>`,
//! `CubicRefinement` values), invalid models, nonfinite inputs or results,
//! unsupported `Integration` variants, zero temperature, and eigensolver or
//! derivative-kernel failures are returned as [`crate::TbError`] values. A
//! numerically degenerate group whose equal-slope states split in curvature
//! and are coupled by the spin operator propagates
//! [`crate::TbError::ThirdOrderEffectiveTermRequired`] from the kernel.
//!
//! # Examples
//!
//! ```rust
//! use ndarray::array;
//! use Rustb::*;
//!
//! # fn main() -> Result<()> {
//! let mut model = Model::<true, 1>::new(array![[1.0]], array![[0.0]], None)?;
//! model.set_onsite(&array![1.0], Some(SpinDirection::Z))?;
//! model.add_hop(0.5, 0, 0, &array![1], Some(SpinDirection::X))?;
//!
//! let params: Parameters<1> = Parameters {
//!     conditions: Conditions::fixed(300.0, 0.0, 0.0),
//!     kmesh: [8],
//!     integration: Integration::Direct,
//! };
//! let uniform = model.edelstein_cubic(&params, [1.0], SpinDirection::Z, None)?;
//! assert_eq!(uniform.response.len(), 1);
//! assert!(uniform.response[0].is_finite());
//!
//! let refine = CubicRefinement::new(2, 1e-6, 0.0);
//! let adapted = model.edelstein_cubic(&params, [1.0], SpinDirection::Z, Some(refine))?;
//! assert!(adapted.diagnostics.is_some());
//! # Ok(())
//! # }
//! ```

use ndarray::ArrayView1;
use ndarray::prelude::*;
use ndarray_linalg::Determinant;
use num_complex::Complex64;
use rayon::prelude::*;

use crate::error::{Result, TbError};
use crate::response::config::{mesh_array, occupation_for, validate_direction_values};
use crate::response::{Integration, Parameters, ResponseAxis};
use crate::thermodynamics::Occupation;
use crate::{Model, RMatrixData, SpinDirection};

/// Global maximum hierarchical refinement depth; the mesh-dependent precision
/// guard in [`validate_refinement`] is stricter for meshes with more than one
/// point per axis.
const MAX_REFINEMENT_DEPTH: usize = 52;

/// Conservative lower bound on a child-centre offset that can still resolve
/// distinct fractional coordinates in `[0, 1)`. The worst spacing of `f64`
/// values in that interval is `2^-53` (just below 1), so half that spacing is
/// `f64::EPSILON / 4`. Offsets at or below this bound can round a child centre
/// back onto its parent; deeper requested refinement is rejected.
const MIN_CHILD_CENTER_OFFSET: f64 = f64::EPSILON / 4.0;

/// Policy for adaptive hierarchical cell refinement of the cubic Edelstein
/// integral.
///
/// The policy is read only when passed as `Some(CubicRefinement)` to
/// [`Model::edelstein_cubic`]. All fields are required and are validated at
/// that boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CubicRefinement {
    /// Maximum number of hierarchical bisections below a base cell. Zero
    /// keeps the base centres without testing further subdivisions. Values
    /// above 52 are rejected, and the requested depth must also keep the
    /// deepest child-centre offset `1 / (kmesh[axis] * 2^(max_depth + 1))`
    /// above `f64::EPSILON / 4` on every axis; deeper refinement for a given
    /// mesh is rejected so child centres cannot fold into their parents.
    pub max_depth: usize,
    /// Heuristic parent-child refinement tolerance. A cell is subdivided when
    /// the volume-weighted absolute difference between its centre response and
    /// the mean of its children exceeds this value for any sample. Units are
    /// those of the returned response; the value must be finite and strictly
    /// positive. This trigger is not a rigorous error bound.
    pub tolerance: f64,
    /// Near-gap trigger in eV. A cell is subdivided when the nearest
    /// distinct-energy gap at its centre or at any child centre is strictly
    /// below this value. Must be finite and non-negative; zero disables the
    /// near-gap trigger.
    pub near_gap_ev: f64,
}

impl CubicRefinement {
    /// Construct an explicit refinement policy.
    ///
    /// The values are checked by [`Model::edelstein_cubic`]; this
    /// constructor does not silently clamp or default them.
    pub fn new(max_depth: usize, tolerance: f64, near_gap_ev: f64) -> Self {
        Self {
            max_depth,
            tolerance,
            near_gap_ev,
        }
    }
}

/// Heuristic diagnostics of an adaptive cell refinement.
///
/// These counters describe the refinement decisions and where the depth limit
/// stopped further testing. They do not constitute a rigorous integration
/// error bound, and `unconverged == false` only means that every retained
/// leaf cleared the heuristic triggers before reaching the depth limit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CubicRefinementDiagnostics {
    /// Deepest subdivision level among the retained final leaves. Base cells
    /// are level zero.
    pub max_depth_reached: usize,
    /// Total number of cells that were subdivided across all levels.
    pub refined_cells: usize,
    /// Number of leaf cells in the final weighted partition.
    pub leaf_cells: usize,
    /// Number of retained leaves that sit at `max_depth` and were therefore
    /// not tested for further subdivision. Nonzero counts include the base
    /// cells when `max_depth == 0`.
    pub depth_limited_cells: usize,
    /// Number of retained leaves whose nearest distinct-energy gap at the leaf
    /// centre is below `near_gap_ev`. Such leaves can only survive at the
    /// depth limit because the near-gap trigger subdivides them otherwise.
    pub near_gap_leaf_cells: usize,
    /// Largest volume-weighted absolute parent-child response difference
    /// observed over all tested cells and samples. This is a heuristic
    /// indicator, not a strict error estimate.
    pub max_parent_child_difference: f64,
    /// `true` when at least one leaf was not tested further because
    /// `max_depth` was reached. A `false` value still does not claim a
    /// rigorous integration-error bound.
    pub unconverged: bool,
}

/// Cubic Edelstein response on the sampled axis, or at the fixed conditions.
#[derive(Clone, Debug, PartialEq)]
pub struct CubicEdelsteinResult {
    /// The axis the result is indexed by; [`ResponseAxis::Fixed`] for a
    /// single evaluation at the fixed conditions.
    pub axis: ResponseAxis,
    /// Cubic Edelstein response at every sample of that axis.
    pub response: Array1<f64>,
    /// Adaptive-refinement diagnostics for `Some(CubicRefinement)`, or
    /// `None` for the uniform `Direct` mesh.
    pub diagnostics: Option<CubicRefinementDiagnostics>,
}

impl CubicEdelsteinResult {
    /// The scalar value of a single-point calculation.
    ///
    /// `None` for a sampled axis, including a sampled series with one value:
    /// only [`ResponseAxis::Fixed`] is a single point.
    pub fn single(&self) -> Option<f64> {
        self.response
            .first()
            .copied()
            .filter(|_| self.axis.is_fixed())
    }
}

/// One thermodynamic sample shared by every k-point in a request.
#[derive(Clone, Copy)]
struct SampleState {
    occupation: Occupation,
    mu: f64,
}

/// Response-kernel value at one k-point for all samples.
struct PointValues {
    values: Vec<f64>,
    min_gap: f64,
}

impl<const DIM: usize, R: RMatrixData> Model<true, DIM, R> {
    /// Compute the DC cubic Edelstein response for one Cartesian direction and
    /// one explicit spin axis.
    ///
    /// The returned [`CubicEdelsteinResult`] carries one response value per
    /// sample of the sampled `Parameters` axis (or one value for fixed
    /// conditions). See the module documentation for the kernel, the Lattice
    /// gauge and spin conventions, and the adaptive cell policy.
    ///
    /// `params.integration` must be [`Integration::Direct`]. With
    /// `refinement = None` the uniform mesh average is evaluated by streaming
    /// fixed contiguous k tiles across parallel workers (serial on reference
    /// Netlib builds); each k-point eigendecomposition and spin-operator
    /// expectation spectrum is computed once and shared by all samples. With
    /// `Some(CubicRefinement)` the same base cells are refined hierarchically
    /// with fractional cell-volume weights. No band truncation or large-band
    /// specialisation is performed.
    ///
    /// `direction` is an unnormalised Cartesian weight vector; zero or
    /// nonfinite directions are rejected. The operator is
    /// `S_a/ħ = σ_a/2` in the model basis; a spinless model cannot call this
    /// method.
    ///
    /// # Errors
    ///
    /// Returns [`crate::TbError::InvalidResponseParameter`] for invalid
    /// conditions, direction, integration choice or refinement policy;
    /// [`crate::TbError::InvalidThermodynamicParameter`] for zero or
    /// otherwise invalid thermal widths; and propagates model validation,
    /// eigensolver, derivative-kernel and nonfinite-result errors.
    pub fn edelstein_cubic(
        &self,
        params: &Parameters<DIM>,
        direction: [f64; DIM],
        spin: SpinDirection,
        refinement: Option<CubicRefinement>,
    ) -> Result<CubicEdelsteinResult> {
        let resolved = params.validate_grid_response()?;
        resolved.require_dc()?;
        if params.integration != Integration::Direct {
            return Err(TbError::InvalidResponseParameter {
                parameter: "integration",
                message: "edelstein_cubic supports Integration::Direct only; use refinement = None for the uniform mesh or Some(CubicRefinement) for adaptive cells".into(),
            });
        }
        validate_direction_values(&[direction])?;
        if let Some(policy) = refinement {
            validate_refinement(&policy, &params.kmesh)?;
        }
        self.validate()?;
        resolved.require_positive_temperature()?;

        let samples: Vec<SampleState> = (0..resolved.len())
            .map(|index| {
                let (t_kelvin, mu, _) = resolved.point(index);
                SampleState {
                    occupation: occupation_for(t_kelvin),
                    mu,
                }
            })
            .collect();
        let operator = self.build_spin_matrix(spin);
        let determinant = self.lat.det()?;
        if !determinant.is_normal() {
            return Err(TbError::InvalidResponseParameter {
                parameter: "lat",
                message:
                    "cubic Edelstein normalization requires a finite, nonzero normal lattice volume"
                        .into(),
            });
        }
        let determinant_abs = determinant.abs();

        let (values, diagnostics) = match refinement {
            None => (
                integrate_uniform(
                    self,
                    params,
                    direction,
                    &operator,
                    &samples,
                    determinant_abs,
                )?,
                None,
            ),
            Some(policy) => {
                let (values, diagnostics) = integrate_adaptive(
                    self,
                    params,
                    direction,
                    &operator,
                    &samples,
                    determinant_abs,
                    policy,
                )?;
                (values, Some(diagnostics))
            }
        };
        if let Some(index) = values.iter().position(|value| !value.is_finite()) {
            return Err(TbError::InvalidResponseParameter {
                parameter: "edelstein_cubic",
                message: format!(
                    "cubic Edelstein response sample {index} is nonfinite; check band, temperature and lattice scales"
                ),
            });
        }
        Ok(CubicEdelsteinResult {
            axis: resolved.axis,
            response: Array1::from_vec(values),
            diagnostics,
        })
    }
}

fn validate_refinement<const DIM: usize>(
    policy: &CubicRefinement,
    kmesh: &[usize; DIM],
) -> Result<()> {
    if policy.max_depth > MAX_REFINEMENT_DEPTH {
        return Err(TbError::InvalidResponseParameter {
            parameter: "refinement.max_depth",
            message: format!(
                "must not exceed {MAX_REFINEMENT_DEPTH} so child-centre offsets remain distinguishable in f64"
            ),
        });
    }
    if policy.max_depth > 0 {
        let depth_scale = 2.0_f64.powi((policy.max_depth + 1) as i32);
        for (axis, &points) in kmesh.iter().enumerate() {
            let base_width = 1.0 / points as f64;
            let deepest_offset = base_width / depth_scale;
            if !deepest_offset.is_finite() || deepest_offset <= MIN_CHILD_CENTER_OFFSET {
                return Err(TbError::InvalidResponseParameter {
                    parameter: "refinement.max_depth",
                    message: format!(
                        "at depth {} axis {axis} with kmesh {points} has child-centre offset {deepest_offset:.3e}, which must exceed the conservative f64 resolution limit {MIN_CHILD_CENTER_OFFSET:.3e}; reduce max_depth so child centres cannot fold into their parents",
                        policy.max_depth
                    ),
                });
            }
        }
    }
    if !policy.tolerance.is_finite() || policy.tolerance <= 0.0 {
        return Err(TbError::InvalidResponseParameter {
            parameter: "refinement.tolerance",
            message: "must be finite and strictly positive".into(),
        });
    }
    if !policy.near_gap_ev.is_finite() || policy.near_gap_ev < 0.0 {
        return Err(TbError::InvalidResponseParameter {
            parameter: "refinement.near_gap_ev",
            message: "must be finite and non-negative".into(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{CubicRefinement, SampleState, evaluate_point};
    use crate::response::{Conditions, Integration, Parameters, ResponseAxis, Sampling};
    use crate::thermodynamics::{BOLTZMANN_CONSTANT_EV_PER_K, Occupation};
    use crate::{Model, RMatrixData, SpinDirection, TbError};
    use ndarray::{Array1, Array2, Array4, array};
    use num_complex::Complex64;
    use std::f64::consts::TAU;

    const MODEL_M0: f64 = 1.0;
    const MODEL_M1: f64 = 0.7;
    const MODEL_DELTA: f64 = 1.0;
    const MODEL_LAMBDA: f64 = 0.6;
    const MODEL_AY: f64 = 0.4;
    const BASE_LATTICE: f64 = 1.3;
    const BASE_TEMPERATURE: f64 = 1000.0;
    const BASE_MU: f64 = 1.0;
    const BASE_DIRECTION: [f64; 1] = [1.0];

    /// `H(q) = h_x(q) σ_x + h_y(q) σ_y + h_z(q) σ_z` with
    /// `h_x = Δ cos q`, `h_y = a_y cos q + λ sin q`,
    /// `h_z = m0 + m1 sin q`.
    fn build_model<const ORBITALS: usize>(lattice: f64) -> Model<true, 1> {
        let mut model =
            Model::<true, 1>::new(array![[lattice]], Array2::zeros((ORBITALS, 1)), None).unwrap();
        let onsite: Array1<f64> = Array1::from_elem(ORBITALS, MODEL_M0);
        model.set_onsite(&onsite, Some(SpinDirection::Z)).unwrap();
        let hopping_x = Complex64::new(0.5 * MODEL_DELTA, 0.0);
        let hopping_y = Complex64::new(0.5 * MODEL_AY, -0.5 * MODEL_LAMBDA);
        let hopping_z = Complex64::new(0.0, -0.5 * MODEL_M1);
        let r = array![1isize];
        for orbital in 0..ORBITALS {
            model
                .add_hop(hopping_x, orbital, orbital, &r, Some(SpinDirection::X))
                .unwrap();
            model
                .add_hop(hopping_y, orbital, orbital, &r, Some(SpinDirection::Y))
                .unwrap();
            model
                .add_hop(hopping_z, orbital, orbital, &r, Some(SpinDirection::Z))
                .unwrap();
        }
        model.validate().unwrap();
        model
    }

    /// Independent two-band analytic kernel for the spin-z operator along
    /// Cartesian direction `w`, with `q = 2π k_frac`.
    fn analytic_kernel(
        q: f64,
        lattice: f64,
        direction_weight: f64,
        mu: f64,
        temperature: f64,
    ) -> f64 {
        let hx = MODEL_DELTA * q.cos();
        let hy = MODEL_AY * q.cos() + MODEL_LAMBDA * q.sin();
        let hz = MODEL_M0 + MODEL_M1 * q.sin();
        let hx_prime = -MODEL_DELTA * q.sin();
        let hy_prime = -MODEL_AY * q.sin() + MODEL_LAMBDA * q.cos();
        let hz_prime = MODEL_M1 * q.cos();
        let hx_second = -MODEL_DELTA * q.cos();
        let hy_second = -MODEL_AY * q.cos() - MODEL_LAMBDA * q.sin();
        let hz_second = -MODEL_M1 * q.sin();
        let radius = (hx * hx + hy * hy + hz * hz).sqrt();
        let a = hx * hx_prime + hy * hy_prime + hz * hz_prime;
        let b = hx_prime * hx_prime
            + hx * hx_second
            + hy_prime * hy_prime
            + hy * hy_second
            + hz_prime * hz_prime
            + hz * hz_second;
        let radius_prime = a / radius;
        let radius_second = b / radius - a * a / (radius * radius * radius);
        let spin_gradient_base = (hz_prime * radius - hz * radius_prime) / (2.0 * radius * radius);
        let length = lattice * direction_weight;
        let width = BOLTZMANN_CONSTANT_EV_PER_K * temperature;
        let mut total = 0.0;
        for sign in [-1.0_f64, 1.0_f64] {
            let energy = sign * radius;
            let velocity = length * sign * radius_prime;
            let curvature = length * length * sign * radius_second;
            let spin_gradient = length * sign * spin_gradient_base;
            let x = (energy - mu) / width;
            let occupation = 1.0 / (1.0 + x.exp());
            let window = occupation * (1.0 - occupation);
            let minus_derivative = window / width;
            let second_derivative = window * (1.0 - 2.0 * occupation) / (width * width);
            total += spin_gradient * velocity * velocity * second_derivative
                - spin_gradient * curvature * minus_derivative;
        }
        total
    }

    fn analytic_uniform(
        nk: usize,
        lattice: f64,
        direction_weight: f64,
        mu: f64,
        temperature: f64,
    ) -> f64 {
        let total: f64 = (0..nk)
            .map(|index| {
                let q = TAU * index as f64 / nk as f64;
                analytic_kernel(q, lattice, direction_weight, mu, temperature)
            })
            .sum();
        total / (nk as f64 * lattice.abs())
    }

    fn fixed_params(kmesh: [usize; 1], temperature: f64, mu: f64) -> Parameters<1> {
        Parameters {
            conditions: Conditions::fixed(temperature, mu, 0.0),
            kmesh,
            integration: Integration::Direct,
        }
    }

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        let scale = expected.abs().max(1.0);
        assert!(
            (actual - expected).abs() <= tolerance * scale,
            "actual {actual:.16e}, expected {expected:.16e}, tolerance {tolerance:.3e}"
        );
    }

    #[test]
    fn nonzero_reference_matches_lattice_gauge_kernel_and_direction_scaling() {
        let model = build_model::<1>(BASE_LATTICE);
        let params = fixed_params([8], BASE_TEMPERATURE, BASE_MU);
        let result = model
            .edelstein_cubic(&params, BASE_DIRECTION, SpinDirection::Z, None)
            .unwrap();
        let expected = analytic_uniform(8, BASE_LATTICE, 1.0, BASE_MU, BASE_TEMPERATURE);
        assert!(
            expected.abs() > 1e-2,
            "the non-zero reference must not be a symmetry zero, got {expected:.6e}"
        );
        assert_close(result.response[0], expected, 1e-9);
        assert_eq!(result.axis, ResponseAxis::Fixed);
        assert!(result.diagnostics.is_none());
        assert_eq!(result.single(), Some(result.response[0]));

        // The direction is an unnormalised Cartesian weight; s' v^2 and s' b
        // are each cubic in the direction scaling.
        let scaled = model
            .edelstein_cubic(&params, [2.0], SpinDirection::Z, None)
            .unwrap();
        let expected_scaled = analytic_uniform(8, BASE_LATTICE, 2.0, BASE_MU, BASE_TEMPERATURE);
        assert_close(scaled.response[0], expected_scaled, 1e-9);
        assert_close(scaled.response[0], 8.0 * result.response[0], 1e-10);
    }

    #[test]
    fn determinant_is_absolute_and_normalization_tracks_lattice_volume() {
        let params = fixed_params([8], BASE_TEMPERATURE, BASE_MU);
        let base = build_model::<1>(BASE_LATTICE);
        let positive = base
            .edelstein_cubic(&params, BASE_DIRECTION, SpinDirection::Z, None)
            .unwrap()
            .response[0];

        // Orientation reversal changes the derivative factors but not the
        // positive integration measure |det lat|, so the response flips sign.
        let flipped = build_model::<1>(-BASE_LATTICE);
        let negative = flipped
            .edelstein_cubic(&params, BASE_DIRECTION, SpinDirection::Z, None)
            .unwrap()
            .response[0];
        let expected_negative = analytic_uniform(8, -BASE_LATTICE, 1.0, BASE_MU, BASE_TEMPERATURE);
        assert_close(negative, expected_negative, 1e-9);
        assert_close(negative, -positive, 1e-10);

        // Scaling the lattice at fixed fractional dispersion scales the kernel
        // by s^3 and the |det lat| normalization by s, giving s^2.
        let doubled_lattice = 2.0 * BASE_LATTICE;
        let scaled = build_model::<1>(doubled_lattice)
            .edelstein_cubic(&params, BASE_DIRECTION, SpinDirection::Z, None)
            .unwrap()
            .response[0];
        let expected_scaled = analytic_uniform(8, doubled_lattice, 1.0, BASE_MU, BASE_TEMPERATURE);
        assert_close(scaled, expected_scaled, 1e-9);
        assert_close(scaled, 4.0 * positive, 1e-9);
    }

    #[test]
    fn persistent_degeneracy_contributes_basis_invariant_trace() {
        let params = fixed_params([8], BASE_TEMPERATURE, BASE_MU);
        let single = build_model::<1>(BASE_LATTICE);
        let pair = build_model::<2>(BASE_LATTICE);
        let operator = pair.spin(SpinDirection::Z).unwrap();
        let k = array![0.173];
        let rows = pair
            .cubic_terms_at(k.view(), BASE_DIRECTION, &operator)
            .unwrap();
        assert_eq!(
            rows.len(),
            2,
            "two identical orbitals must form two persistent two-fold degenerate groups: {rows:?}"
        );

        let single_response = single
            .edelstein_cubic(&params, BASE_DIRECTION, SpinDirection::Z, None)
            .unwrap()
            .response[0];
        let pair_response = pair
            .edelstein_cubic(&params, BASE_DIRECTION, SpinDirection::Z, None)
            .unwrap()
            .response[0];
        let expected = analytic_uniform(8, BASE_LATTICE, 1.0, BASE_MU, BASE_TEMPERATURE);
        assert_close(single_response, expected, 1e-9);
        assert_close(pair_response, 2.0 * expected, 1e-9);
    }

    #[test]
    fn unequal_spin_centres_do_not_change_lattice_gauge_response() {
        let params = fixed_params([8], BASE_TEMPERATURE, BASE_MU);
        let model = build_model::<1>(BASE_LATTICE);
        let mut shifted = model.clone();
        shifted.orb = array![[0.0], [0.37]];
        shifted.validate().unwrap();
        for spin in [SpinDirection::X, SpinDirection::Y, SpinDirection::Z] {
            let equal = model
                .edelstein_cubic(&params, BASE_DIRECTION, spin, None)
                .unwrap()
                .response[0];
            let unequal = shifted
                .edelstein_cubic(&params, BASE_DIRECTION, spin, None)
                .unwrap()
                .response[0];
            assert!(equal.is_finite() && unequal.is_finite());
            assert_close(unequal, equal, 1e-12);
        }
    }

    #[test]
    fn parallel_streaming_is_deterministic_across_worker_counts() {
        let model = build_model::<1>(BASE_LATTICE);
        let params = fixed_params([23], BASE_TEMPERATURE, BASE_MU);
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| {
                model
                    .edelstein_cubic(&params, BASE_DIRECTION, SpinDirection::Z, None)
                    .unwrap()
                    .response[0]
            });
        let two = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap()
            .install(|| {
                model
                    .edelstein_cubic(&params, BASE_DIRECTION, SpinDirection::Z, None)
                    .unwrap()
                    .response[0]
            });
        let four = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| {
                model
                    .edelstein_cubic(&params, BASE_DIRECTION, SpinDirection::Z, None)
                    .unwrap()
                    .response[0]
            });
        assert_close(one, two, 1e-13);
        assert_close(one, four, 1e-13);
    }

    #[test]
    fn sampled_axes_share_the_spectrum_and_match_fixed_evaluations() {
        let model = build_model::<1>(BASE_LATTICE);
        let kmesh = [6];
        let mus = [0.6_f64, 0.9, 1.2];
        let fixed_mu: Vec<f64> = mus
            .iter()
            .map(|&mu| {
                model
                    .edelstein_cubic(
                        &fixed_params(kmesh, BASE_TEMPERATURE, mu),
                        BASE_DIRECTION,
                        SpinDirection::Z,
                        None,
                    )
                    .unwrap()
                    .response[0]
            })
            .collect();
        let mu_params: Parameters<1> = Parameters {
            conditions: Conditions {
                t_kelvin: Sampling::Fixed(BASE_TEMPERATURE),
                mu_ev: Sampling::Values(Array1::from_vec(mus.to_vec())),
                omega_ev: Sampling::Fixed(0.0),
            },
            kmesh,
            integration: Integration::Direct,
        };
        let mu_scan = model
            .edelstein_cubic(&mu_params, BASE_DIRECTION, SpinDirection::Z, None)
            .unwrap();
        assert!(mu_scan.single().is_none());
        match &mu_scan.axis {
            ResponseAxis::ChemicalPotential(values) => {
                assert_eq!(values.as_slice().unwrap(), &mus[..]);
            }
            other => panic!("expected a chemical-potential axis, got {other:?}"),
        }
        for (&actual, &expected) in mu_scan.response.iter().zip(&fixed_mu) {
            assert_close(actual, expected, 1e-12);
        }

        let temps = [300.0_f64, 600.0, 1000.0];
        let fixed_temperature: Vec<f64> = temps
            .iter()
            .map(|&temperature| {
                model
                    .edelstein_cubic(
                        &fixed_params(kmesh, temperature, BASE_MU),
                        BASE_DIRECTION,
                        SpinDirection::Z,
                        None,
                    )
                    .unwrap()
                    .response[0]
            })
            .collect();
        let temperature_params: Parameters<1> = Parameters {
            conditions: Conditions {
                t_kelvin: Sampling::Values(Array1::from_vec(temps.to_vec())),
                mu_ev: Sampling::Fixed(BASE_MU),
                omega_ev: Sampling::Fixed(0.0),
            },
            kmesh,
            integration: Integration::Direct,
        };
        let temperature_scan = model
            .edelstein_cubic(&temperature_params, BASE_DIRECTION, SpinDirection::Z, None)
            .unwrap();
        match &temperature_scan.axis {
            ResponseAxis::Temperature(values) => {
                assert_eq!(values.as_slice().unwrap(), &temps[..]);
            }
            other => panic!("expected a temperature axis, got {other:?}"),
        }
        for (&actual, &expected) in temperature_scan.response.iter().zip(&fixed_temperature) {
            assert_close(actual, expected, 1e-12);
        }
    }

    #[test]
    fn adaptive_refinement_improves_accuracy_and_reports_depth_limits() {
        let model = build_model::<1>(BASE_LATTICE);
        let params = fixed_params([4], BASE_TEMPERATURE, BASE_MU);
        let dense = analytic_uniform(8192, BASE_LATTICE, 1.0, BASE_MU, BASE_TEMPERATURE);
        let uniform = model
            .edelstein_cubic(&params, BASE_DIRECTION, SpinDirection::Z, None)
            .unwrap()
            .response[0];
        let uniform_error = (uniform - dense).abs();
        assert!(uniform_error > 1e-2);

        let policy = CubicRefinement::new(5, 1e-3, 0.0);
        let adapted = model
            .edelstein_cubic(&params, BASE_DIRECTION, SpinDirection::Z, Some(policy))
            .unwrap();
        let adaptive_error = (adapted.response[0] - dense).abs();
        assert!(
            adaptive_error < uniform_error / 20.0,
            "adaptive error {adaptive_error:.6e} should be much smaller than uniform error {uniform_error:.6e}"
        );
        let diagnostics = adapted.diagnostics.unwrap();
        assert!(diagnostics.refined_cells >= 10);
        assert_eq!(diagnostics.leaf_cells, 4 + diagnostics.refined_cells);
        assert!(diagnostics.max_depth_reached >= 3);
        assert_eq!(diagnostics.depth_limited_cells, 0);
        assert_eq!(diagnostics.near_gap_leaf_cells, 0);
        assert!(!diagnostics.unconverged);
        assert!(diagnostics.max_parent_child_difference > 0.0);

        // A large near-gap threshold forces one refinement level everywhere;
        // with max_depth = 1 every child leaf is depth-limited and reported.
        let near_gap_policy = CubicRefinement::new(1, 1e9, 10.0);
        let near_gap = model
            .edelstein_cubic(
                &params,
                BASE_DIRECTION,
                SpinDirection::Z,
                Some(near_gap_policy),
            )
            .unwrap();
        let near_gap_diagnostics = near_gap.diagnostics.unwrap();
        assert_eq!(near_gap_diagnostics.refined_cells, 4);
        assert_eq!(near_gap_diagnostics.leaf_cells, 8);
        assert_eq!(near_gap_diagnostics.max_depth_reached, 1);
        assert_eq!(near_gap_diagnostics.depth_limited_cells, 8);
        assert_eq!(near_gap_diagnostics.near_gap_leaf_cells, 8);
        assert!(near_gap_diagnostics.unconverged);

        // A loose tolerance with the near-gap trigger disabled accepts every
        // base cell; the diagnostic must not report unconverged leaves.
        let loose = model
            .edelstein_cubic(
                &params,
                BASE_DIRECTION,
                SpinDirection::Z,
                Some(CubicRefinement::new(2, 1e9, 0.0)),
            )
            .unwrap();
        assert_close(loose.response[0], uniform, 1e-12);
        let loose_diagnostics = loose.diagnostics.unwrap();
        assert_eq!(loose_diagnostics.refined_cells, 0);
        assert_eq!(loose_diagnostics.leaf_cells, 4);
        assert_eq!(loose_diagnostics.max_depth_reached, 0);
        assert_eq!(loose_diagnostics.depth_limited_cells, 0);
        assert_eq!(loose_diagnostics.near_gap_leaf_cells, 0);
        assert!(!loose_diagnostics.unconverged);
    }

    #[test]
    fn nonunit_determinant_uses_response_units_for_threshold_and_diagnostics() {
        let samples = [SampleState {
            occupation: Occupation::FermiDirac {
                temperature_kelvin: BASE_TEMPERATURE,
            },
            mu: BASE_MU,
        }];
        for lattice in [0.6_f64, 2.4] {
            let determinant_abs = lattice.abs();
            assert!((determinant_abs - 1.0).abs() > 0.2);
            let model = build_model::<1>(lattice);
            let operator = model.spin(SpinDirection::Z).unwrap();
            let parent = evaluate_point(
                &model,
                array![0.0].view(),
                BASE_DIRECTION,
                &operator,
                &samples,
            )
            .unwrap();
            let lower = evaluate_point(
                &model,
                array![0.25].view(),
                BASE_DIRECTION,
                &operator,
                &samples,
            )
            .unwrap();
            let upper = evaluate_point(
                &model,
                array![0.75].view(),
                BASE_DIRECTION,
                &operator,
                &samples,
            )
            .unwrap();
            let child_mean = 0.5 * (lower.values[0] + upper.values[0]);
            let expected = (child_mean - parent.values[0]).abs() / determinant_abs;
            assert!(
                expected > 1e-8,
                "lattice {lattice}: degenerate reference difference {expected:.6e}"
            );

            let params = fixed_params([1], BASE_TEMPERATURE, BASE_MU);
            let accept = model
                .edelstein_cubic(
                    &params,
                    BASE_DIRECTION,
                    SpinDirection::Z,
                    Some(CubicRefinement::new(1, 1.01 * expected, 0.0)),
                )
                .unwrap();
            let accept_diagnostics = accept.diagnostics.unwrap();
            assert_eq!(accept_diagnostics.refined_cells, 0);
            assert_eq!(accept_diagnostics.leaf_cells, 1);
            assert_close(
                accept_diagnostics.max_parent_child_difference,
                expected,
                1e-12,
            );

            let refine = model
                .edelstein_cubic(
                    &params,
                    BASE_DIRECTION,
                    SpinDirection::Z,
                    Some(CubicRefinement::new(1, 0.99 * expected, 0.0)),
                )
                .unwrap();
            let refine_diagnostics = refine.diagnostics.unwrap();
            assert_eq!(refine_diagnostics.refined_cells, 1);
            assert_eq!(refine_diagnostics.leaf_cells, 2);
            assert_close(
                refine_diagnostics.max_parent_child_difference,
                expected,
                1e-12,
            );
        }
    }

    #[test]
    fn adaptive_refinement_rejects_mesh_dependent_child_center_folding() {
        let model = build_model::<1>(BASE_LATTICE);
        let folded_params = fixed_params([2], BASE_TEMPERATURE, BASE_MU);
        let error = model
            .edelstein_cubic(
                &folded_params,
                BASE_DIRECTION,
                SpinDirection::Z,
                Some(CubicRefinement::new(52, 1e9, 0.0)),
            )
            .unwrap_err();
        assert!(matches!(
            error,
            TbError::InvalidResponseParameter {
                parameter: "refinement.max_depth",
                ..
            }
        ));

        // One level less keeps the kmesh-2 child offset representable.
        let accepted = model
            .edelstein_cubic(
                &folded_params,
                BASE_DIRECTION,
                SpinDirection::Z,
                Some(CubicRefinement::new(51, 1e9, 0.0)),
            )
            .unwrap();
        assert_eq!(accepted.diagnostics.unwrap().refined_cells, 0);

        // A single-point mesh retains the full global depth 52.
        let single_params = fixed_params([1], BASE_TEMPERATURE, BASE_MU);
        let single = model
            .edelstein_cubic(
                &single_params,
                BASE_DIRECTION,
                SpinDirection::Z,
                Some(CubicRefinement::new(52, 1e9, 0.0)),
            )
            .unwrap();
        assert_eq!(single.diagnostics.unwrap().refined_cells, 0);

        // A three-point mesh halves the usable depth relative to one point.
        let three_params = fixed_params([3], BASE_TEMPERATURE, BASE_MU);
        assert!(
            model
                .edelstein_cubic(
                    &three_params,
                    BASE_DIRECTION,
                    SpinDirection::Z,
                    Some(CubicRefinement::new(52, 1e9, 0.0)),
                )
                .is_err()
        );
        assert!(
            model
                .edelstein_cubic(
                    &three_params,
                    BASE_DIRECTION,
                    SpinDirection::Z,
                    Some(CubicRefinement::new(51, 1e9, 0.0)),
                )
                .is_ok()
        );

        assert!(super::child_folded_into_parent(0.75, 0.75));
        assert!(super::child_folded_into_parent(0.0, 1.0));
        assert!(!super::child_folded_into_parent(
            0.75,
            0.75 + 2.0_f64.powi(-53)
        ));
    }

    fn build_model_2d<R: RMatrixData>(lattice: [[f64; 2]; 2]) -> Model<true, 2, R> {
        let mut model = Model::<true, 2, R>::new(
            array![
                [lattice[0][0], lattice[0][1]],
                [lattice[1][0], lattice[1][1]]
            ],
            Array2::zeros((1, 2)),
            None,
        )
        .unwrap();
        model
            .set_onsite(&array![MODEL_M0], Some(SpinDirection::Z))
            .unwrap();
        let hopping_x = Complex64::new(0.5 * MODEL_DELTA, 0.0);
        let hopping_y = Complex64::new(0.5 * MODEL_AY, -0.5 * MODEL_LAMBDA);
        let hopping_z = Complex64::new(0.0, -0.5 * MODEL_M1);
        let r = array![1isize, 0isize];
        model
            .add_hop(hopping_x, 0, 0, &r, Some(SpinDirection::X))
            .unwrap();
        model
            .add_hop(hopping_y, 0, 0, &r, Some(SpinDirection::Y))
            .unwrap();
        model
            .add_hop(hopping_z, 0, 0, &r, Some(SpinDirection::Z))
            .unwrap();
        model.validate().unwrap();
        model
    }

    #[test]
    fn two_dimensional_oblique_has_rmatrix_matches_lattice_gauge_kernel() {
        let lattice: [[f64; 2]; 2] = [[1.3, 0.4], [0.2, 1.1]];
        let determinant = lattice[0][0] * lattice[1][1] - lattice[0][1] * lattice[1][0];
        assert!((determinant - 1.0).abs() > 0.2);
        let plain = build_model_2d::<crate::NoRMatrix>(lattice);
        let mut positioned = build_model_2d::<crate::HasRMatrix>(lattice);
        positioned.rmatrix = crate::HasRMatrix(Array4::from_shape_fn(
            (
                positioned.hamR.nrows(),
                2,
                positioned.nsta(),
                positioned.nsta(),
            ),
            |(ir, axis, i, j)| {
                Complex64::new(
                    0.03 * (2 + ir + 2 * axis + i + j) as f64,
                    0.04 * (i as f64 - j as f64),
                )
            },
        ));
        positioned.validate().unwrap();
        let params = Parameters {
            conditions: Conditions::fixed(BASE_TEMPERATURE, BASE_MU, 0.0),
            kmesh: [7, 1],
            integration: Integration::Direct,
        };
        for direction in [[1.0, 0.0], [0.3, -0.7], [1.0, 1.0]] {
            let length = direction[0] * lattice[0][0] + direction[1] * lattice[0][1];
            let total: f64 = (0..7)
                .map(|index| {
                    let q = TAU * index as f64 / 7.0;
                    analytic_kernel(q, length, 1.0, BASE_MU, BASE_TEMPERATURE)
                })
                .sum();
            let expected = total / (7.0 * determinant.abs());
            let plain_result = plain
                .edelstein_cubic(&params, direction, SpinDirection::Z, None)
                .unwrap()
                .response[0];
            let positioned_result = positioned
                .edelstein_cubic(&params, direction, SpinDirection::Z, None)
                .unwrap()
                .response[0];
            assert_close(plain_result, expected, 1e-9);
            assert_close(positioned_result, expected, 1e-9);
            assert_close(positioned_result, plain_result, 1e-12);
        }
        let adapted = plain
            .edelstein_cubic(
                &params,
                [1.0, 0.0],
                SpinDirection::Z,
                Some(CubicRefinement::new(1, 1e9, 0.0)),
            )
            .unwrap();
        assert_eq!(adapted.diagnostics.unwrap().refined_cells, 0);
    }

    #[test]
    fn invalid_parameters_directions_and_refinement_are_rejected() {
        let model = build_model::<1>(BASE_LATTICE);
        let params = fixed_params([4], BASE_TEMPERATURE, BASE_MU);

        let zero_temperature = Parameters {
            conditions: Conditions::fixed(0.0, BASE_MU, 0.0),
            ..params.clone()
        };
        assert!(
            model
                .edelstein_cubic(&zero_temperature, BASE_DIRECTION, SpinDirection::Z, None)
                .is_err()
        );
        let negative_temperature = Parameters {
            conditions: Conditions::fixed(-1.0, BASE_MU, 0.0),
            ..params.clone()
        };
        assert!(
            model
                .edelstein_cubic(
                    &negative_temperature,
                    BASE_DIRECTION,
                    SpinDirection::Z,
                    None
                )
                .is_err()
        );
        let nonfinite_mu = Parameters {
            conditions: Conditions::fixed(BASE_TEMPERATURE, f64::NAN, 0.0),
            ..params.clone()
        };
        assert!(
            model
                .edelstein_cubic(&nonfinite_mu, BASE_DIRECTION, SpinDirection::Z, None)
                .is_err()
        );

        let nonzero_omega = Parameters {
            conditions: Conditions::fixed(BASE_TEMPERATURE, BASE_MU, 0.1),
            ..params.clone()
        };
        assert!(
            model
                .edelstein_cubic(&nonzero_omega, BASE_DIRECTION, SpinDirection::Z, None)
                .is_err()
        );
        let frequency_scan = Parameters {
            conditions: Conditions {
                t_kelvin: Sampling::Fixed(BASE_TEMPERATURE),
                mu_ev: Sampling::Fixed(BASE_MU),
                omega_ev: Sampling::Values(Array1::from_vec(vec![0.0_f64, 0.1])),
            },
            ..params.clone()
        };
        assert!(
            model
                .edelstein_cubic(&frequency_scan, BASE_DIRECTION, SpinDirection::Z, None)
                .is_err()
        );
        let two_axes = Parameters {
            conditions: Conditions {
                t_kelvin: Sampling::Values(Array1::from_vec(vec![300.0_f64, 600.0])),
                mu_ev: Sampling::Values(Array1::from_vec(vec![0.5_f64, 1.0])),
                omega_ev: Sampling::Fixed(0.0),
            },
            ..params.clone()
        };
        assert!(
            model
                .edelstein_cubic(&two_axes, BASE_DIRECTION, SpinDirection::Z, None)
                .is_err()
        );
        for integration in [Integration::Simplex, Integration::EnergyCut] {
            let unsupported = Parameters {
                integration,
                ..params.clone()
            };
            assert!(
                model
                    .edelstein_cubic(&unsupported, BASE_DIRECTION, SpinDirection::Z, None)
                    .is_err()
            );
        }
        let zero_mesh = Parameters {
            kmesh: [0],
            ..params.clone()
        };
        assert!(
            model
                .edelstein_cubic(&zero_mesh, BASE_DIRECTION, SpinDirection::Z, None)
                .is_err()
        );

        for direction in [[0.0], [f64::NAN], [f64::INFINITY]] {
            assert!(
                model
                    .edelstein_cubic(&params, direction, SpinDirection::Z, None)
                    .is_err()
            );
        }
        for policy in [
            CubicRefinement::new(1, 0.0, 0.0),
            CubicRefinement::new(1, -1.0, 0.0),
            CubicRefinement::new(1, f64::NAN, 0.0),
            CubicRefinement::new(1, 1.0, -0.1),
            CubicRefinement::new(1, 1.0, f64::INFINITY),
            CubicRefinement::new(53, 1.0, 0.0),
        ] {
            assert!(
                model
                    .edelstein_cubic(&params, BASE_DIRECTION, SpinDirection::Z, Some(policy))
                    .is_err()
            );
        }

        let mut broken = model.clone();
        broken.orb[[0, 0]] = f64::NAN;
        assert!(
            broken
                .edelstein_cubic(&params, BASE_DIRECTION, SpinDirection::Z, None)
                .is_err()
        );
    }
}

/// Evaluate the cubic band kernel and all occupation derivatives at one
/// k-point from one shared spectrum.
fn evaluate_point<const DIM: usize, R: RMatrixData>(
    model: &Model<true, DIM, R>,
    k: ArrayView1<'_, f64>,
    direction: [f64; DIM],
    operator: &Array2<Complex64>,
    samples: &[SampleState],
) -> Result<PointValues> {
    let rows = model.cubic_terms_at(k, direction, operator)?;
    let mut values = vec![0.0_f64; samples.len()];
    let mut min_gap = f64::INFINITY;
    for [energy, coeff_v2, coeff_b, gap] in rows {
        min_gap = min_gap.min(gap);
        for (value, sample) in values.iter_mut().zip(samples) {
            let second = sample.occupation.second_derivative(energy, sample.mu)?;
            let minus_first = sample.occupation.minus_derivative(energy, sample.mu)?;
            *value += coeff_v2 * second - coeff_b * minus_first;
        }
    }
    if let Some(index) = values.iter().position(|value| !value.is_finite()) {
        return Err(TbError::InvalidResponseParameter {
            parameter: "edelstein_cubic",
            message: format!(
                "nonfinite cubic Edelstein kernel at k-point {:?} for sample {index}",
                k.to_vec()
            ),
        });
    }
    Ok(PointValues { values, min_gap })
}

fn integrate_uniform<const DIM: usize, R: RMatrixData>(
    model: &Model<true, DIM, R>,
    params: &Parameters<DIM>,
    direction: [f64; DIM],
    operator: &Array2<Complex64>,
    samples: &[SampleState],
    determinant_abs: f64,
) -> Result<Vec<f64>> {
    let k_points = crate::kpoints::gen_kmesh::<f64>(&mesh_array(&params.kmesh))?;
    let nk = k_points.nrows();
    let sample_count = samples.len();
    let mut totals = vec![0.0_f64; sample_count];
    if nk == 0 || sample_count == 0 {
        return Ok(totals);
    }
    // Stream contiguous k tiles. Each tile keeps only its per-sample
    // accumulator, so no per-k band rows are retained. Fixed tile boundaries
    // keep the summation order independent of the number of Rayon workers.
    // Reference Netlib shares CBLAS state, so it evaluates the tiles serially.
    const KERNEL_TILE_TARGET: usize = 64;
    let tile_len = nk.div_ceil(KERNEL_TILE_TARGET).max(1);
    let evaluate_tile = |tile: ndarray::ArrayView2<'_, f64>| -> Result<Vec<f64>> {
        let mut local = vec![0.0_f64; sample_count];
        for k in tile.outer_iter() {
            let point = evaluate_point(model, k, direction, operator, samples)?;
            for (sum, value) in local.iter_mut().zip(point.values) {
                *sum += value;
            }
        }
        Ok(local)
    };
    let tiles = k_points.axis_chunks_iter(Axis(0), tile_len);
    let partials: Vec<Result<Vec<f64>>> = if crate::query::PARALLEL_LINALG {
        tiles.into_par_iter().map(evaluate_tile).collect()
    } else {
        tiles.map(evaluate_tile).collect()
    };
    for partial in partials {
        let partial = partial?;
        for (total, value) in totals.iter_mut().zip(partial) {
            *total += value;
        }
    }
    let scale = 1.0 / (nk as f64 * determinant_abs);
    for total in &mut totals {
        *total *= scale;
    }
    Ok(totals)
}

struct Cell<const DIM: usize> {
    center: [f64; DIM],
    width: [f64; DIM],
    volume_fraction: f64,
    depth: usize,
    values: Vec<f64>,
    min_gap: f64,
}

fn wrap_fraction(value: f64) -> f64 {
    value.rem_euclid(1.0)
}

/// A child centre that equals its parent, or its periodic equivalent, carries
/// no directional information and cannot be used for refinement.
fn child_folded_into_parent(parent: f64, child: f64) -> bool {
    let delta = (child - parent).abs();
    let wrapped = delta.min(1.0 - delta);
    !(wrapped > 0.0) || !wrapped.is_finite()
}

fn integrate_adaptive<const DIM: usize, R: RMatrixData>(
    model: &Model<true, DIM, R>,
    params: &Parameters<DIM>,
    direction: [f64; DIM],
    operator: &Array2<Complex64>,
    samples: &[SampleState],
    determinant_abs: f64,
    policy: CubicRefinement,
) -> Result<(Vec<f64>, CubicRefinementDiagnostics)> {
    let k_points = crate::kpoints::gen_kmesh::<f64>(&mesh_array(&params.kmesh))?;
    let initial_count = k_points.nrows();
    let sample_count = samples.len();
    if initial_count == 0 || sample_count == 0 {
        return Ok((
            vec![0.0_f64; sample_count],
            CubicRefinementDiagnostics {
                max_depth_reached: 0,
                refined_cells: 0,
                leaf_cells: 0,
                depth_limited_cells: 0,
                near_gap_leaf_cells: 0,
                max_parent_child_difference: 0.0,
                unconverged: false,
            },
        ));
    }
    let mut base_width = [0.0_f64; DIM];
    for (axis, width) in base_width.iter_mut().enumerate() {
        *width = 1.0 / params.kmesh[axis] as f64;
    }
    let base_volume = 1.0 / initial_count as f64;
    let mut frontier: Vec<Cell<DIM>> = (0..initial_count)
        .map(|index| {
            let center: [f64; DIM] = std::array::from_fn(|axis| k_points[[index, axis]]);
            Cell {
                center,
                width: base_width,
                volume_fraction: base_volume,
                depth: 0,
                values: Vec::new(),
                min_gap: f64::INFINITY,
            }
        })
        .collect();
    evaluate_cells(model, &mut frontier, direction, operator, samples)?;

    let child_count = 1usize << DIM;
    let mut final_cells: Vec<Cell<DIM>> = Vec::new();
    let mut refined_cells = 0usize;
    let mut depth_limited_cells = 0usize;
    let mut max_parent_child_difference = 0.0_f64;
    loop {
        if frontier.is_empty() {
            break;
        }
        let mut active: Vec<Cell<DIM>> = Vec::new();
        for cell in frontier.drain(..) {
            if cell.depth >= policy.max_depth {
                depth_limited_cells += 1;
                final_cells.push(cell);
            } else {
                active.push(cell);
            }
        }
        if active.is_empty() {
            break;
        }
        let refine_parent = |parent: &Cell<DIM>| -> Result<Vec<Cell<DIM>>> {
            let mut children = Vec::with_capacity(child_count);
            let mut child_width = [0.0_f64; DIM];
            let mut offset = [0.0_f64; DIM];
            for axis in 0..DIM {
                child_width[axis] = parent.width[axis] * 0.5;
                offset[axis] = parent.width[axis] * 0.25;
            }
            let child_volume = parent.volume_fraction / child_count as f64;
            for mask in 0..child_count {
                let mut center = [0.0_f64; DIM];
                for axis in 0..DIM {
                    let sign = if (mask >> axis) & 1 == 1 { 1.0 } else { -1.0 };
                    let child = wrap_fraction(parent.center[axis] + sign * offset[axis]);
                    if child_folded_into_parent(parent.center[axis], child) {
                        return Err(TbError::InvalidResponseParameter {
                            parameter: "refinement.max_depth",
                            message: format!(
                                "adaptive refinement at depth {} folds a child cell centre into its parent on axis {axis} (parent {:.17e}, child {:.17e}); reduce max_depth for this mesh",
                                parent.depth + 1,
                                parent.center[axis],
                                child
                            ),
                        });
                    }
                    center[axis] = child;
                }
                let point = evaluate_point(
                    model,
                    ArrayView1::from(&center[..]),
                    direction,
                    operator,
                    samples,
                )?;
                children.push(Cell {
                    center,
                    width: child_width,
                    volume_fraction: child_volume,
                    depth: parent.depth + 1,
                    values: point.values,
                    min_gap: point.min_gap,
                });
            }
            Ok(children)
        };
        let evaluated: Vec<Result<Vec<Cell<DIM>>>> = if crate::query::PARALLEL_LINALG {
            active.par_iter().map(refine_parent).collect()
        } else {
            active.iter().map(refine_parent).collect()
        };
        let mut next_frontier: Vec<Cell<DIM>> = Vec::new();
        for (parent, children) in active.into_iter().zip(evaluated) {
            let children = children?;
            let mut child_average = vec![0.0_f64; sample_count];
            let mut child_near_gap = false;
            for child in &children {
                for (average, value) in child_average.iter_mut().zip(&child.values) {
                    *average += *value;
                }
                if child.min_gap < policy.near_gap_ev {
                    child_near_gap = true;
                }
            }
            let inverse_children = 1.0 / children.len() as f64;
            for average in &mut child_average {
                *average *= inverse_children;
            }
            let mut max_difference = 0.0_f64;
            for (child_value, parent_value) in child_average.iter().zip(&parent.values) {
                max_difference = max_difference.max((child_value - parent_value).abs());
            }
            let weighted_difference = max_difference * parent.volume_fraction / determinant_abs;
            max_parent_child_difference = max_parent_child_difference.max(weighted_difference);
            let parent_near_gap = parent.min_gap < policy.near_gap_ev;
            if weighted_difference > policy.tolerance || parent_near_gap || child_near_gap {
                refined_cells += 1;
                next_frontier.extend(children);
            } else {
                final_cells.push(parent);
            }
        }
        frontier = next_frontier;
    }

    let leaf_cells = final_cells.len();
    let max_depth_reached = final_cells.iter().map(|cell| cell.depth).max().unwrap_or(0);
    let near_gap_leaf_cells = final_cells
        .iter()
        .filter(|cell| cell.min_gap < policy.near_gap_ev)
        .count();
    let mut totals = vec![0.0_f64; sample_count];
    for cell in &final_cells {
        for (total, value) in totals.iter_mut().zip(&cell.values) {
            *total += cell.volume_fraction * *value;
        }
    }
    let scale = 1.0 / determinant_abs;
    for total in &mut totals {
        *total *= scale;
    }
    Ok((
        totals,
        CubicRefinementDiagnostics {
            max_depth_reached,
            refined_cells,
            leaf_cells,
            depth_limited_cells,
            near_gap_leaf_cells,
            max_parent_child_difference,
            unconverged: depth_limited_cells > 0,
        },
    ))
}

fn evaluate_cells<const DIM: usize, R: RMatrixData>(
    model: &Model<true, DIM, R>,
    cells: &mut [Cell<DIM>],
    direction: [f64; DIM],
    operator: &Array2<Complex64>,
    samples: &[SampleState],
) -> Result<()> {
    let evaluate_cell = |cell: &Cell<DIM>| {
        evaluate_point(
            model,
            ArrayView1::from(&cell.center[..]),
            direction,
            operator,
            samples,
        )
    };
    let results: Vec<Result<PointValues>> = if crate::query::PARALLEL_LINALG {
        cells.par_iter().map(evaluate_cell).collect()
    } else {
        cells.iter().map(evaluate_cell).collect()
    };
    for (cell, result) in cells.iter_mut().zip(results) {
        let point = result?;
        cell.values = point.values;
        cell.min_gap = point.min_gap;
    }
    Ok(())
}
