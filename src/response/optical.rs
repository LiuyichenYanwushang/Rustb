//! Optical conductivity from gauge-invariant velocity kernels.
//!
//! The direct and simplex algorithms evaluate the same kernel,
//!
//! ```math
//! \widetilde\sigma^{ab}(\omega) = \frac1V\sum_{n\ne m}\int_{[0,1)^{DIM}}
//! \frac{-i(f_n-f_m)v^a_{nm}v^b_{mn}}
//! {(E_n-E_m)(E_n-E_m+\omega+i\eta)}\,d k_{\rm frac},
//! ```
//!
//! with `V = |det(lat)|` and `v = dH/dk_cart`. The physical factor `e²/hbar`
//! is omitted. This is the interband part of the
//! [Kubo conductivity](https://wannier90.readthedocs.io/en/latest/user_guide/postw90/berry/#berry-taskkubo-optical-conductivity-and-joint-density-of-states);
//! intraband Drude terms and exactly degenerate pairs are excluded. In the
//! insulating, zero-broadening DC limit, for `det(lat) > 0`, its antisymmetric
//! part is minus the occupied Berry-curvature integral returned by
//! [`Response::hall`] (which retains a signed-determinant convention).
//!
//! The algorithms share one [`Parameters`] input and one named
//! [`OpticalConductivityResult`] output. [`Response::optical`]
//! computes one projected component; [`Response::optical_tensor`]
//! computes the full Cartesian tensor. Both entry points share the same
//! preparation and integration implementation.
//!
//! # Examples
//!
//! ```no_run
//! use ndarray::{arr1, arr2, array, Array1};
//! use Rustb::*;
//!
//! # fn main() -> Result<()> {
//! let lat = arr2(&[[3.0_f64.sqrt(), -1.0], [3.0_f64.sqrt(), 1.0]]);
//! let orb = arr2(&[[0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0]]);
//! let mut model = Model::<false, 2>::new(lat, orb, None)?;
//! for r in [[0, 0], [-1, 0], [0, -1]] {
//!     model.add_hop(-2.7, 0, 1, &array![r[0], r[1]], None)?;
//! }
//! model.set_onsite(&arr1(&[0.2, -0.2]), None)?;
//!
//! // Optical response is the only entry point that may sample omega.
//! let params: Parameters<2> = Parameters {
//!     conditions: Conditions {
//!         t_kelvin: Sampling::Fixed(300.0),
//!         mu_ev: Sampling::Fixed(0.0),
//!         omega_ev: Sampling::Values(Array1::linspace(0.0, 3.0, 9)),
//!     },
//!     kmesh: [21, 21],
//!     integration: Integration::Simplex,
//! };
//!
//! // One projected component; rows are components, columns are samples.
//! let component = model.response(&params).optical([[1.0, 0.0], [0.0, 1.0]], 1e-2)?;
//! assert_eq!(component.conductivity.ncols(), 9);
//! assert!(component.component(0).is_some());
//!
//! // Full ordered Cartesian tensor from one shared preparation.
//! let tensor = model.response(&params).optical_tensor(1e-2)?;
//! assert_eq!(tensor.conductivity.nrows(), 4); // (0,0), (0,1), (1,0), (1,1)
//! assert_eq!(tensor.conductivity.ncols(), 9);
//! # Ok(())
//! # }
//! ```

use crate::ndarray_lapack::eigh_full;
use ndarray::prelude::*;
use ndarray_linalg::{Determinant, UPLO};
use num_complex::Complex;

use rayon::prelude::*;

use crate::error::{Result, TbError};
use crate::{Gauge, Model, RMatrixData};

use super::config::{
    Integration, IntegrationDiagnostics, Parameters, ResponseAxis, direction_matrix, mesh_array,
    occupation_for, validate_broadening, validate_direction_values,
};
use super::kernel::{OpticalQuadratureBuffers, optical_spectrum, quadrature_optical_simplex};
use super::primitives::{band_velocities, checked_velocity_product_into};
use super::tracking::{build_tetrahedra_3d_diagavg, build_triangles_2d};
use super::types::{SIMPLEX_GAP_TOL, VertexKernel};
use super::{Response, global_band_track, permute_vertex};

/// Optical conductivity for one or more tensor components.
#[derive(Clone, Debug, PartialEq)]
pub struct OpticalConductivityResult {
    /// The axis the columns of `conductivity` are indexed by;
    /// [`ResponseAxis::Fixed`] for a single evaluation at the fixed conditions.
    pub axis: ResponseAxis,
    /// Direction matrix (shape `(2, DIM)`) corresponding to every row of
    /// `conductivity`.
    pub directions: Vec<Array2<f64>>,
    /// Complex conductivity with shape `(number_of_components, samples)`.
    pub conductivity: Array2<Complex<f64>>,
    /// Present only for simplex integration.
    pub diagnostics: Option<IntegrationDiagnostics>,
}

impl OpticalConductivityResult {
    /// View one component by row index.
    pub fn component(&self, index: usize) -> Option<ArrayView1<'_, Complex<f64>>> {
        (index < self.conductivity.nrows()).then(|| self.conductivity.row(index))
    }
}

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Response<'_, SPIN, DIM, R> {
    /// Compute one projected component of the optical conductivity.
    ///
    /// Use [`Self::optical_tensor`] for the full Cartesian tensor.
    ///
    /// `directions[0]` and `directions[1]` are the two tensor indices and
    /// `eta_ev` broadens the denominators; the response is charge-only. The
    /// columns of `conductivity` follow the sampled axis. `params` carries the
    /// thermodynamic `conditions` (at most one axis sampled, which may be
    /// `omega_ev`), the `kmesh` and `integration`.
    /// Eigenstates, velocity kernels and band tracking are prepared once and
    /// reused by every sample.
    ///
    /// Returns the interband conductivity with `e²/hbar` omitted; no Drude
    /// term is included. Positive `eta_ev` resolves optical resonances. A pole
    /// at `eta_ev = 0`, or nonfinite numerical output, returns an error.
    pub fn optical(
        &self,
        directions: [[f64; DIM]; 2],
        eta_ev: f64,
    ) -> Result<OpticalConductivityResult> {
        validate_direction_values(&directions)?;
        self.model
            .optical_conductivity_impl(self.params, &[directions], eta_ev)
    }

    /// Compute the full ordered Cartesian optical tensor `sigma^{ab}`.
    ///
    /// Rows of the returned `conductivity` follow row-major order
    /// `(0,0), (0,1), ..., (DIM-1,DIM-1)`, exactly as
    /// [`Self::optical`] would produce them one component at a time, but all
    /// components share one diagonalization and band-tracking pass. The same
    /// conditions and broadening contract apply.
    pub fn optical_tensor(&self, eta_ev: f64) -> Result<OpticalConductivityResult> {
        let mut pairs = Vec::with_capacity(DIM * DIM);
        for first in 0..DIM {
            for second in 0..DIM {
                let mut directions = [[0.0; DIM]; 2];
                directions[0][first] = 1.0;
                directions[1][second] = 1.0;
                // The generated axis rows are validated like any other request
                // rather than assumed good.
                validate_direction_values(&directions)?;
                pairs.push(directions);
            }
        }
        self.model
            .optical_conductivity_impl(self.params, &pairs, eta_ev)
    }
}

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Model<SPIN, DIM, R> {
    /// Shared validation, preparation and integration of the optical response.
    fn optical_conductivity_impl(
        &self,
        params: &Parameters<DIM>,
        requested: &[[[f64; DIM]; 2]],
        eta_ev: f64,
    ) -> Result<OpticalConductivityResult> {
        self.validate()?;
        let resolved = params.validate_grid_response()?;
        match params.integration {
            Integration::Direct | Integration::Simplex => {}
            Integration::EnergyCut => {
                return Err(TbError::InvalidResponseParameter {
                    parameter: "integration",
                    message: "optical and optical_tensor support Integration::Direct or Simplex, not EnergyCut".into(),
                });
            }
        }
        if params.integration == Integration::Simplex && DIM == 1 {
            return Err(TbError::InvalidDimension {
                dim: DIM,
                supported: vec![2, 3],
            });
        }
        let direction_pairs: Vec<Array2<f64>> = requested.iter().map(direction_matrix).collect();
        validate_broadening(eta_ev)?;
        let eta = eta_ev;
        let samples = resolved.len();
        // Only one axis can vary. A frequency sweep needs just one Fermi state;
        // every temperature or chemical-potential sweep has a single frequency.
        let fixed_omega = resolved.point(0).2;
        let (frequencies, state_count) = match &resolved.axis {
            ResponseAxis::Frequency(values) => (values.as_slice().unwrap(), 1),
            _ => (std::slice::from_ref(&fixed_omega), samples),
        };
        let states = (0..state_count)
            .map(|index| {
                let (temperature, mu, _) = resolved.point(index);
                Ok((mu, occupation_for(temperature).energy_width()?))
            })
            .collect::<Result<Vec<_>>>()?;
        let k_mesh = mesh_array(&params.kmesh);
        let k_points = crate::kpoints::gen_kmesh::<f64>(&k_mesh)?;
        let determinant = self.lat.det()?.abs();
        let mut conductivity = Array2::<Complex<f64>>::zeros((direction_pairs.len(), samples));
        let mut unsafe_simplex_count = 0usize;
        let full_tensor = direction_pairs.len() > 1;
        let track = params.integration == Integration::Simplex;
        let nk = k_points.nrows();
        let mut vertices: Vec<VertexKernel>;
        let mut velocities = Vec::new();
        if full_tensor {
            #[cfg(test)]
            let prepare_guard = crate::response::config::profile::prepare();
            let directions = Array2::<f64>::eye(DIM);
            let data: Vec<Result<_>> = k_points
                .outer_iter()
                .into_par_iter()
                .map(|k| {
                    let (projected, ham) = self.gen_v_projected(&k, Gauge::Atom, &directions);
                    #[cfg(test)]
                    super::config::counters::count_eigen_decomposition();
                    let (band, evec) = eigh_full(&ham, UPLO::Lower)?;
                    let velocity = band_velocities(projected, ham, &evec, None);
                    Ok((band, evec, velocity))
                })
                .collect();
            let mut bands = Vec::with_capacity(nk);
            let mut eigenvectors = Vec::with_capacity(nk);
            velocities.reserve(nk);
            for row in data {
                let (band, evec, velocity) = row?;
                bands.push(band);
                eigenvectors.push(evec);
                velocities.push(velocity);
            }
            #[cfg(test)]
            drop(prepare_guard);
            #[cfg(test)]
            let track_guard = crate::response::config::profile::track();
            if track && nk > 1 {
                let mut scratch = Array2::zeros((self.nsta(), self.nsta()));
                global_band_track(&mut eigenvectors, &params.kmesh, |index, p| {
                    if p.iter().copied().eq(0..p.len()) {
                        return;
                    }
                    bands[index] = bands[index].select(Axis(0), p);
                    for mut v in velocities[index].outer_iter_mut() {
                        scratch.assign(&v);
                        for (i, mut row) in v.outer_iter_mut().enumerate() {
                            let src = scratch.row(p[i]);
                            for (dst, &j) in row.iter_mut().zip(p) {
                                *dst = src[j];
                            }
                        }
                    }
                });
            }
            #[cfg(test)]
            drop(track_guard);
            // Tracking is finished: the ket buffers are the right shape for
            // K_ab. Every component below overwrites them before integration.
            vertices = bands
                .into_iter()
                .zip(eigenvectors)
                .map(|(band, k_ab)| VertexKernel {
                    band,
                    k_ab,
                    nonlinear: None,
                })
                .collect();
        } else {
            #[cfg(test)]
            let prepare_guard = crate::response::config::profile::prepare();
            // A single component retains just its kernel, not both dense
            // velocity matrices over the whole mesh.
            let direction_a = direction_pairs[0].row(0).to_owned();
            let direction_b = direction_pairs[0].row(1).to_owned();
            let data: Vec<Result<_>> = k_points
                .outer_iter()
                .into_par_iter()
                .map(|k| {
                    let (vertex, evec) = self.compute_velocity_kernel(
                        &k,
                        &direction_a,
                        &direction_b,
                        None,
                        Gauge::Atom,
                        None,
                    )?;
                    Ok((vertex, track.then_some(evec)))
                })
                .collect();
            vertices = Vec::with_capacity(nk);
            let mut eigenvectors = Vec::with_capacity(if track { nk } else { 0 });
            for row in data {
                let (vertex, evec) = row?;
                vertices.push(vertex);
                eigenvectors.extend(evec);
            }
            #[cfg(test)]
            drop(prepare_guard);
            #[cfg(test)]
            let track_guard = crate::response::config::profile::track();
            if track {
                global_band_track(&mut eigenvectors, &params.kmesh, |index, permutation| {
                    vertices[index] = permute_vertex(&vertices[index], permutation);
                });
            }
            #[cfg(test)]
            drop(track_guard);
        }

        #[cfg(test)]
        let integrate_guard = crate::response::config::profile::integrate();
        for component in 0..direction_pairs.len() {
            if full_tensor {
                let (a, b) = (component / DIM, component % DIM);
                for (vertex, velocity) in vertices.iter_mut().zip(&velocities) {
                    checked_velocity_product_into(
                        velocity.index_axis(Axis(0), a),
                        velocity.index_axis(Axis(0), b),
                        &mut vertex.k_ab,
                    )?;
                }
            }

            let mut row = conductivity.row_mut(component);
            let output = row.as_slice_mut().unwrap();
            match params.integration {
                Integration::Direct => {
                    integrate_direct(&vertices, frequencies, eta, &states, determinant, output);
                }
                Integration::Simplex => {
                    // Share interpolation within a sweep, without a partial
                    // spectrum per spatial chunk spanning an unbounded μ/T grid.
                    const BLOCK: usize = 32;
                    for (points, out) in states
                        .chunks(BLOCK)
                        .zip(output.chunks_mut(BLOCK.max(frequencies.len())))
                    {
                        let (values, unsafe_count) =
                            integrate_simplex(&vertices, &k_mesh, frequencies, eta, points);
                        unsafe_simplex_count = unsafe_simplex_count.max(unsafe_count);
                        for (value, sum) in out.iter_mut().zip(values) {
                            *value = sum / determinant;
                        }
                    }
                }
                Integration::EnergyCut => unreachable!("rejected during validation"),
            }
        }
        #[cfg(test)]
        drop(integrate_guard);

        if conductivity
            .iter()
            .any(|value| !value.re.is_finite() || !value.im.is_finite())
        {
            return Err(TbError::Other(
                "optical conductivity is nonfinite; use positive eta at resonances and check the model's energy scales".into(),
            ));
        }
        Ok(OpticalConductivityResult {
            axis: resolved.axis,
            directions: direction_pairs,
            conductivity,
            diagnostics: (params.integration == Integration::Simplex).then_some(
                IntegrationDiagnostics {
                    unsafe_simplex_count,
                },
            ),
        })
    }
}

fn integrate_direct(
    vertices: &[VertexKernel],
    frequencies: &[f64],
    eta: f64,
    states: &[(f64, f64)],
    determinant: f64,
    output: &mut [Complex<f64>],
) {
    // Split only the sampled axis. Each block adds complete per-k spectra in
    // mesh order, regardless of the pool size.
    const MAX_BLOCK: usize = 16;
    let min_block = if frequencies.len() >= 4 { 2 } else { 1 };
    let block = (output.len() / rayon::current_num_threads()).clamp(min_block, MAX_BLOCK);
    let nsta = vertices[0].band.len();
    output
        .par_chunks_mut(block)
        .enumerate()
        .for_each(|(index, out)| {
            let start = index * block;
            let range = start..start + out.len();
            let (frequencies, states) = if frequencies.len() > 1 {
                (&frequencies[range], states)
            } else {
                (frequencies, &states[range])
            };
            let mut occupations = vec![0.0; nsta * states.len()];
            let zero = Complex::new(0.0, 0.0);
            let mut sums = [zero; MAX_BLOCK];
            let spectrum = &mut [zero; MAX_BLOCK][..out.len()];
            for vertex in vertices {
                optical_spectrum(
                    vertex.band.as_slice().unwrap(),
                    &vertex.k_ab,
                    frequencies,
                    eta,
                    states,
                    &mut occupations,
                    spectrum,
                );
                for (sum, &value) in sums.iter_mut().zip(spectrum.iter()) {
                    *sum += value;
                }
            }
            for (value, sum) in out.iter_mut().zip(sums) {
                *value = sum / vertices.len() as f64 / determinant;
            }
        });
}

fn integrate_simplex(
    vertices: &[VertexKernel],
    k_mesh: &Array1<usize>,
    frequencies: &[f64],
    broadening: f64,
    states: &[(f64, f64)],
) -> (Array1<Complex<f64>>, usize) {
    // Fixed spatial chunks preserve summation order across Rayon thread counts.
    // Interpolate one quadrature point at a time, then apply every sample.
    let cell_count: usize = k_mesh.iter().product();
    let chunk_count = cell_count.div_ceil(256);
    let samples = frequencies.len() * states.len();
    let mut result = Array1::zeros(samples);
    let mut unsafe_count = 0;
    // Retain at most 32 partial spectra, independent of mesh size.
    for first_chunk in (0..chunk_count).step_by(32) {
        let chunks: Vec<_> = (first_chunk..chunk_count.min(first_chunk + 32))
            .into_par_iter()
            .map(|chunk| {
                let mut total = Array1::<Complex<f64>>::zeros(samples);
                let mut quadrature_buffers = OpticalQuadratureBuffers::new(
                    vertices.first().map_or(0, |vertex| vertex.band.len()),
                    states.len(),
                    frequencies.len(),
                );
                let mut unsafe_simplex_count = 0usize;
                for cell in (chunk * 256)..cell_count.min((chunk + 1).saturating_mul(256)) {
                    match k_mesh.len() {
                        2 => {
                            let (nx, ny) = (k_mesh[0], k_mesh[1]);
                            let (ix, iy) = (cell / ny, cell % ny);
                            for simplex in &build_triangles_2d(
                                ix,
                                iy,
                                nx,
                                ny,
                                1.0 / nx as f64,
                                1.0 / ny as f64,
                                vertices,
                            ) {
                                unsafe_simplex_count +=
                                    usize::from(simplex.diag.min_gap < SIMPLEX_GAP_TOL);
                                quadrature_optical_simplex(
                                    simplex,
                                    frequencies,
                                    broadening,
                                    states,
                                    &mut total,
                                    &mut quadrature_buffers,
                                );
                            }
                        }
                        3 => {
                            let (nx, ny, nz) = (k_mesh[0], k_mesh[1], k_mesh[2]);
                            let (ix, iy, iz) = (cell / (ny * nz), (cell / nz) % ny, cell % nz);
                            for simplex in &build_tetrahedra_3d_diagavg(
                                ix,
                                iy,
                                iz,
                                nx,
                                ny,
                                nz,
                                1.0 / nx as f64,
                                1.0 / ny as f64,
                                1.0 / nz as f64,
                                vertices,
                            ) {
                                unsafe_simplex_count +=
                                    usize::from(simplex.diag.min_gap < SIMPLEX_GAP_TOL);
                                quadrature_optical_simplex(
                                    simplex,
                                    frequencies,
                                    broadening,
                                    states,
                                    &mut total,
                                    &mut quadrature_buffers,
                                );
                            }
                        }
                        _ => unreachable!("validated before simplex integration"),
                    }
                }
                (total, unsafe_simplex_count)
            })
            .collect();
        for (values, extra) in chunks {
            result += &values;
            unsafe_count += extra;
        }
    }
    (result, unsafe_count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::response::config::{Conditions, Sampling};
    use ndarray::array;

    /// Rows of a direction matrix as the fixed-size array the entry points take.
    fn direction_rows<const DIM: usize>(directions: &Array2<f64>) -> [[f64; DIM]; 2] {
        std::array::from_fn(|row| std::array::from_fn(|axis| directions[[row, axis]]))
    }

    #[test]
    fn tensor_and_component_reject_the_same_underflowed_raw_product() {
        let mut model = Model::<false, 2>::new(
            array![[2e-165, 0.0], [0.0, 1.0]],
            array![[0.0, 0.0], [0.5, 0.0]],
            None,
        )
        .unwrap();
        model.set_hop(1.0, 0, 1, &array![0, 0], None).unwrap();
        // d² underflows, but d² / det = 5e-166 and the true conductivity
        // are normal, nonzero values. Neither entry point may invent zero.
        let z = Complex::new(1.0, 0.1);
        let expected: Complex<f64> = Complex::new(0.0, -5e-166) * z / (4.0 - z * z);
        assert!(expected.re.is_normal() && expected.im.is_normal());
        for integration in [Integration::Direct, Integration::Simplex] {
            let params = Parameters {
                conditions: Conditions::fixed(0.0, 0.0, 1.0),
                kmesh: [1, 1],
                integration,
            };
            assert!(matches!(
                model
                    .response(&params)
                    .optical([[1.0, 0.0], [1.0, 0.0]], 0.1),
                Err(TbError::InvalidResponseParameter {
                    parameter: "velocity_kernel",
                    ..
                })
            ));
            assert!(matches!(
                model.response(&params).optical_tensor(0.1),
                Err(TbError::InvalidResponseParameter {
                    parameter: "velocity_kernel",
                    ..
                })
            ));
        }
    }

    #[test]
    fn optical_dimer_matches_analytic_absorption() {
        // Independent dimers: E=+-1, |v_x,-+|^2=1/4 at every k, no Drude term.
        let mut model =
            Model::<false, 2>::new(Array2::eye(2), array![[0.0, 0.0], [0.5, 0.0]], None).unwrap();
        model.set_hop(1.0, 0, 1, &array![0, 0], None).unwrap();
        let omegas = array![0.0, 0.3, -0.3, 2.0];
        let eta = 0.2;
        let mut params = Parameters::<2> {
            conditions: Conditions {
                t_kelvin: Sampling::Fixed(0.0),
                mu_ev: Sampling::Fixed(0.0),
                omega_ev: Sampling::Values(omegas.clone()),
            },
            kmesh: [3, 4],
            integration: Integration::Direct,
        };
        for handedness in [1.0, -1.0] {
            model.lat[[0, 0]] = handedness;
            for integration in [Integration::Direct, Integration::Simplex] {
                params.integration = integration;
                let result = model.response(&params).optical_tensor(eta).unwrap();
                for (index, &omega) in omegas.iter().enumerate() {
                    let z = Complex::new(omega, eta);
                    let expected = Complex::new(0.0, -0.25) * z / (4.0 - z * z);
                    assert!(expected.re > 0.0);
                    assert!((result.conductivity[[0, index]] - expected).norm() < 1e-12);
                    for component in 1..4 {
                        assert!(result.conductivity[[component, index]].norm() < 1e-12);
                    }
                }
                assert!(
                    (result.conductivity[[0, 1]].conj() - result.conductivity[[0, 2]]).norm()
                        < 1e-12
                );
            }
        }
    }

    #[test]
    fn optical_gamma_tensor_keeps_longitudinal_and_hall_parts() {
        // H(q) = sin(q_x) sigma_x + sin(q_y) sigma_y + sigma_z.
        // At Gamma: gap=2, Kxx=Kyy=1, Kxy=-i for the occupied lower band.
        let mut model =
            Model::<false, 2>::new(Array2::eye(2), array![[0.0, 0.0], [0.0, 0.0]], None).unwrap();
        model.set_onsite(&array![1.0, -1.0], None).unwrap();
        model
            .set_hop(Complex::new(0.0, -0.5), 0, 1, &array![1, 0], None)
            .unwrap();
        model
            .set_hop(Complex::new(0.0, 0.5), 0, 1, &array![-1, 0], None)
            .unwrap();
        model.set_hop(-0.5, 0, 1, &array![0, 1], None).unwrap();
        model.set_hop(0.5, 0, 1, &array![0, -1], None).unwrap();
        let omegas = array![0.0, 0.3, -0.3, 2.0];
        let eta = 0.2;
        let params = Parameters::<2> {
            conditions: Conditions {
                t_kelvin: Sampling::Fixed(0.0),
                mu_ev: Sampling::Fixed(0.0),
                omega_ev: Sampling::Values(omegas.clone()),
            },
            kmesh: [1, 1],
            integration: Integration::Direct,
        };
        let result = model.response(&params).optical_tensor(eta).unwrap();
        for (index, &omega) in omegas.iter().enumerate() {
            let z = Complex::new(omega, eta);
            let diagonal = Complex::new(0.0, -1.0) * z / (4.0 - z * z);
            let hall = -2.0 / (4.0 - z * z);
            for (component, expected) in [diagonal, hall, -hall, diagonal].into_iter().enumerate() {
                assert!((result.conductivity[[component, index]] - expected).norm() < 1e-12);
            }
        }
    }

    #[test]
    fn optical_unbroadened_poles_return_errors() {
        let mut model =
            Model::<false, 2>::new(Array2::eye(2), array![[0.0, 0.0], [0.5, 0.0]], None).unwrap();
        model.set_hop(1.0, 0, 1, &array![0, 0], None).unwrap();
        let mut params = Parameters::<2> {
            conditions: Conditions {
                t_kelvin: Sampling::Fixed(0.0),
                mu_ev: Sampling::Fixed(0.0),
                omega_ev: Sampling::Values(array![0.3]),
            },
            kmesh: [1, 1],
            integration: Integration::Direct,
        };
        let directions = [[1.0, 0.0], [1.0, 0.0]];
        for integration in [Integration::Direct, Integration::Simplex] {
            params.integration = integration;
            params.conditions = Conditions::fixed(0.0, 0.0, 0.0);
            params.conditions.omega_ev = Sampling::Values(array![0.3]);
            let regular = model.response(&params).optical(directions, 0.0).unwrap();
            let expected = Complex::new(0.0, -0.25 * 0.3 / (4.0 - 0.3 * 0.3));
            assert!((regular.conductivity[[0, 0]] - expected).norm() < 1e-12);
            params.conditions.omega_ev = Sampling::Values(array![2.0]);
            assert!(model.response(&params).optical(directions, 0.0).is_err());
            params.conditions.omega_ev = Sampling::Values(array![0.3, 0.0, -0.3, 2.0]);
            assert!(model.response(&params).optical(directions, 0.0).is_err());

            // The transition is blocked at the first two chemical potentials.
            // Only a later active sample sees the pole; zero Kyy stays valid.
            params.conditions.omega_ev = Sampling::Fixed(2.0);
            params.conditions.mu_ev = Sampling::Values(array![2.0, -2.0]);
            let blocked = model.response(&params).optical_tensor(0.0).unwrap();
            assert!(
                blocked
                    .conductivity
                    .iter()
                    .all(|&z| z == Complex::default())
            );
            params.conditions.mu_ev = Sampling::Values(array![2.0, -2.0, 0.0]);
            assert!(model.response(&params).optical_tensor(0.0).is_err());
            let yy = model.response(&params).optical([[0., 1.]; 2], 0.0).unwrap();
            assert!(yy.conductivity.iter().all(|&z| z == Complex::default()));
        }
    }

    #[test]
    fn chemical_potential_scan_includes_the_last_periodic_cell() {
        // At kx=0: E± = c ± 1, Kxx = 1, c_j = cos((2j+1)π/N)/2.
        // Only the final cell straddles two maxima of c. At μ* all other
        // cells have at least 1/6 weight on a lower vertex and are blocked.
        const N: usize = 257;
        let phase = std::f64::consts::PI / N as f64;
        let mut model =
            Model::<false, 2>::new(Array2::eye(2), Array2::zeros((2, 2)), None).unwrap();
        model.set_onsite(&array![1., -1.], None).unwrap();
        for sign in [-1, 1] {
            model
                .set_hop(
                    Complex::new(0., -0.5 * sign as f64),
                    0,
                    1,
                    &array![sign, 0],
                    None,
                )
                .unwrap();
        }
        for orbital in 0..2 {
            model
                .set_hop(
                    Complex::from_polar(0.25, phase),
                    orbital,
                    orbital,
                    &array![0, 1],
                    None,
                )
                .unwrap();
        }
        let high = phase.cos() / 2.;
        let mu = 1. + high - (high - (3. * phase).cos() / 2.) / 12.;
        let levels = Array1::from_shape_fn(35, |i| [mu, 0., 2.][i % 3]).slice_move(s![..;-1]);
        let z = Complex::new(0.3, 0.2);
        let full = Complex::new(0., -1.) * z / (4. - z * z);
        for (integration, active) in [(Integration::Direct, 2.), (Integration::Simplex, 1.)] {
            let mut conditions = Conditions::fixed(0., 0., z.re);
            conditions.mu_ev = Sampling::Values(levels.clone());
            let params = Parameters {
                conditions,
                kmesh: [1, N],
                integration,
            };
            let result = model
                .response(&params)
                .optical([[1., 0.]; 2], z.im)
                .unwrap();
            assert_eq!(result.axis.sampled_values(), Some(&levels));
            assert_eq!(result.conductivity.dim(), (1, levels.len()));
            for (&value, &level) in result.conductivity.iter().zip(&levels) {
                let weight = if level == mu {
                    active / N as f64
                } else if level == 0. {
                    1.
                } else {
                    0.
                };
                assert!((value - full * weight).norm() < 1e-12);
            }
        }
    }

    #[test]
    fn temperature_scan_keeps_equal_occupations_in_the_midpoint_window() {
        // All positive-T occupations round to 1/2, but the interband term
        // tends to i/(2 k_B T z). At T=0 both levels are occupied instead.
        let mut model =
            Model::<false, 3>::new(Array2::eye(3), Array2::zeros((2, 3)), None).unwrap();
        model.set_onsite(&array![5e-19, -5e-19], None).unwrap();
        for sign in [-1, 1] {
            model
                .set_hop(
                    Complex::new(0., -0.5 * sign as f64),
                    0,
                    1,
                    &array![sign, 0, 0],
                    None,
                )
                .unwrap();
        }
        let z = Complex::new(0.3, 0.2);
        let temperatures = Array1::from_shape_fn(35, |i| [0., 1000., 2000., 500.][i % 4]);
        for integration in [Integration::Direct, Integration::Simplex] {
            let mut conditions = Conditions::fixed(0., 2e-18, z.re);
            conditions.t_kelvin = Sampling::Values(temperatures.clone());
            let params = Parameters {
                conditions,
                kmesh: [1; 3],
                integration,
            };
            let result = model.response(&params).optical_tensor(z.im).unwrap();
            assert_eq!(
                result.diagnostics.map(|d| d.unsafe_simplex_count),
                (integration == Integration::Simplex).then_some(10)
            );
            assert_eq!(result.conductivity.dim(), (9, temperatures.len()));
            for (&value, &t) in result.conductivity.row(0).iter().zip(&temperatures) {
                let expected = if t == 0. {
                    Complex::default()
                } else {
                    Complex::new(0., 0.5 / (crate::BOLTZMANN_CONSTANT_EV_PER_K * t)) / z
                };
                assert!((value - expected).norm() < 1e-12);
            }
        }
    }

    #[test]
    fn optical_kernel_resolves_thermal_near_degeneracy() {
        let k = array![
            [Complex::new(0.0, 0.0), Complex::new(1.0, 0.0)],
            [Complex::new(1.0, 0.0), Complex::new(0.0, 0.0)]
        ];
        let gap = 1e-18;
        let z = Complex::new(0.3, 0.2);
        // tanh(gap/4)/gap -> 1/4, so the pair tends to i/(2z). At
        // exactly zero gap even the finite-T derivative must be omitted.
        let mut totals = [Complex::default(); 2];
        for (energies, expected) in [
            ([-gap / 2.0, gap / 2.0], Complex::new(0.0, 0.5) / z),
            ([0.0, 0.0], Complex::default()),
        ] {
            optical_spectrum(
                &energies,
                &k,
                &[z.re],
                z.im,
                &[(0., 1.), (1., 0.)],
                &mut [0.; 4],
                &mut totals,
            );
            assert!((totals[0] - expected).norm() < 1e-12);
            assert_eq!(totals[1], Complex::default());
        }
        assert_eq!(totals[0], Complex::default());
    }

    fn qwz_model(mass: f64) -> Model<false, 2> {
        let mut model = Model::<false, 2>::new(
            array![[1.0, 0.0], [0.0, 1.0]],
            array![[0.0, 0.0], [0.0, 0.0]],
            None,
        )
        .unwrap();
        model.add_onsite(&array![mass, -mass], None).unwrap();
        model
            .add_hop(Complex::new(0.0, -0.5), 0, 1, &array![1, 0], None)
            .unwrap();
        model
            .add_hop(Complex::new(0.0, 0.5), 0, 1, &array![-1, 0], None)
            .unwrap();
        model.add_hop(-0.5, 0, 1, &array![0, 1], None).unwrap();
        model.add_hop(0.5, 0, 1, &array![0, -1], None).unwrap();
        for displacement in [array![1, 0], array![-1, 0], array![0, 1], array![0, -1]] {
            model.add_hop(0.5, 0, 0, &displacement, None).unwrap();
            model.add_hop(-0.5, 1, 1, &displacement, None).unwrap();
        }
        model
    }

    #[test]
    fn direct_frequency_blocks_match_fixed_tensor_calls() {
        // The small gap at (0, 1/2) exercises the thermal midpoint derivative.
        let mut model = qwz_model(1e-10);
        model.lat[[0, 0]] = 1.3; // Exercise both normalization divisions.
        // Seventeen samples leave a partial block in both pools.
        let frequencies = array![
            0.3, -0.7, 1.1, 0.0, 0.3, 2.0, -0.1, 1.2, 1.3, -0.3, 0.7, 0.4, 0.5, -0.9, -0.7, 0.1,
            0.3
        ]
        .slice_move(s![..;-1]);
        assert!(frequencies.as_slice().is_none());
        let mut params = Parameters {
            conditions: Conditions::fixed(350.0, 0.01, 0.0),
            kmesh: [3, 4],
            integration: Integration::Direct,
        };
        let mut expected = Array2::zeros((4, frequencies.len()));
        for (index, &omega) in frequencies.iter().enumerate() {
            params.conditions.omega_ev = Sampling::Fixed(omega);
            let fixed = model.response(&params).optical_tensor(0.13).unwrap();
            expected
                .column_mut(index)
                .assign(&fixed.conductivity.column(0));
        }
        params.conditions.omega_ev = Sampling::Values(frequencies);
        for threads in [1, 3] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let scan = pool.install(|| model.response(&params).optical_tensor(0.13).unwrap());
            assert_eq!(
                scan.axis.sampled_values(),
                params.conditions.omega_ev.values()
            );
            assert_eq!(scan.conductivity, expected);
        }
    }

    #[test]
    fn cartesian_request_has_dim_squared_components() {
        let model =
            Model::<false, 2>::new(array![[1.0, 0.0], [0.0, 1.0]], array![[0.0, 0.0]], None)
                .unwrap();
        // The full ordered Cartesian tensor is requested through its own entry
        // point; the empty-direction sentinel no longer exists.
        let params = Parameters::<2> {
            conditions: Conditions {
                t_kelvin: Sampling::Fixed(0.0),
                mu_ev: Sampling::Fixed(0.0),
                omega_ev: Sampling::Values(array![0.1, 0.2]),
            },
            kmesh: [2, 2],
            integration: Integration::Direct,
        };
        let result = model.response(&params).optical_tensor(1e-3).unwrap();
        assert_eq!(result.conductivity.dim(), (4, 2));
        assert_eq!(result.directions.len(), 4);
    }

    fn assert_tensor_components<const SPIN: bool, const DIM: usize, R: RMatrixData>(
        model: &Model<SPIN, DIM, R>,
    ) {
        let omegas = array![-0.7, 0.0, 0.2, 0.8];
        let mut params = Parameters::<DIM> {
            conditions: Conditions {
                t_kelvin: Sampling::Fixed(300.0),
                mu_ev: Sampling::Fixed(0.3),
                omega_ev: Sampling::Values(omegas.clone()),
            },
            kmesh: [5; DIM],
            integration: Integration::Direct,
        };
        for integration in [Integration::Direct, Integration::Simplex] {
            params.integration = integration;
            let tensor = model.response(&params).optical_tensor(0.13).unwrap();
            assert!(tensor.conductivity.iter().any(|z| z.norm() > 1e-8));
            for (component, directions) in tensor.directions.iter().enumerate() {
                let projected = model
                    .response(&params)
                    .optical(direction_rows::<DIM>(directions), 0.13)
                    .unwrap();
                assert_eq!(tensor.diagnostics, projected.diagnostics);
                for (&full, &single) in tensor
                    .conductivity
                    .row(component)
                    .iter()
                    .zip(&projected.conductivity)
                {
                    assert!((full - single).norm() < 2e-11 * single.norm().max(1.0));
                }
            }
            // Arbitrary direction projection is bilinear in the two vectors.
            let arbitrary: [[f64; DIM]; 2] = std::array::from_fn(|row| {
                std::array::from_fn(|axis| (axis + 1) as f64 * if row == 0 { 0.3 } else { -0.2 })
            });
            let projected = model.response(&params).optical(arbitrary, 0.13).unwrap();
            for frequency in 0..omegas.len() {
                let mut expected = Complex::new(0.0, 0.0);
                for a in 0..DIM {
                    for b in 0..DIM {
                        expected += arbitrary[0][a]
                            * arbitrary[1][b]
                            * tensor.conductivity[[a * DIM + b, frequency]];
                    }
                }
                assert!(
                    (projected.conductivity[[0, frequency]] - expected).norm()
                        < 2e-11 * expected.norm().max(1.0)
                );
                let mut single_frequency = params.clone();
                single_frequency.conditions.omega_ev = Sampling::Values(array![omegas[frequency]]);
                let single = model
                    .response(&single_frequency)
                    .optical(arbitrary, 0.13)
                    .unwrap();
                assert!(
                    (single.conductivity[[0, 0]] - projected.conductivity[[0, frequency]]).norm()
                        < 1e-12
                );
            }
        }
    }

    #[test]
    fn tensor_reuses_bands_without_changing_components_or_frequency_scans() {
        assert_tensor_components(&qwz_model(-0.7));
        let mut spinful = Model::<true, 3, crate::HasRMatrix>::new(
            array![[1.0, 0.2, 0.1], [0.0, 1.3, 0.2], [0.1, 0.0, 0.9]],
            array![[0.1, 0.2, 0.3]],
            None,
        )
        .unwrap();
        spinful
            .set_onsite(&array![0.8], Some(crate::SpinDirection::Z))
            .unwrap();
        for (axis, spin) in [
            crate::SpinDirection::X,
            crate::SpinDirection::Y,
            crate::SpinDirection::Z,
        ]
        .into_iter()
        .enumerate()
        {
            let mut displacement = Array1::zeros(3);
            displacement[axis] = 1;
            spinful
                .set_hop(
                    Complex::new(0.2, 0.1 * (axis + 1) as f64),
                    0,
                    0,
                    &displacement,
                    Some(spin),
                )
                .unwrap();
        }
        assert_tensor_components(&spinful);
    }

    #[test]
    fn simplex_tensor_tracks_a_three_band_cycle_like_the_component() {
        // H_AA = -2 cos(qx), H_AB = sin(qy). On this mesh H is diagonal,
        // but v_y connects A and B. ABC becomes BCA at qx=π: the gather
        // must take [2, 0, 1], not its inverse, on both velocity axes.
        let mut model =
            Model::<false, 2>::new(Array2::eye(2), Array2::zeros((3, 2)), None).unwrap();
        model.set_onsite(&array![0., -1., 1.], None).unwrap();
        model.set_hop(-1., 0, 0, &array![1, 0], None).unwrap();
        for y in [-1, 1] {
            model
                .set_hop(Complex::new(0., -0.5 * y as f64), 0, 1, &array![0, y], None)
                .unwrap();
        }
        let params = Parameters {
            conditions: Conditions::fixed(300., 0., 1.3),
            kmesh: [2, 1],
            integration: Integration::Simplex,
        };
        let single = model
            .response(&params)
            .optical([[0., 1.]; 2], 0.19)
            .unwrap();
        let tensor = model.response(&params).optical_tensor(0.19).unwrap();
        let yy = single.conductivity[[0, 0]];
        assert!(yy.norm() > 1e-6);
        assert!((tensor.conductivity[[3, 0]] - yy).norm() < 1e-12);
    }

    #[test]
    fn tracking_permutes_both_velocity_band_indices() {
        let canonical = array![
            [Complex::new(1.0, 0.0), Complex::new(0.3, 0.7)],
            [Complex::new(0.3, -0.7), Complex::new(2.0, 0.0)],
        ];
        let mut velocities = vec![
            canonical.clone(),
            canonical.select(Axis(0), &[1, 0]).select(Axis(1), &[1, 0]),
        ];
        let mut vertices: Vec<_> = velocities
            .iter()
            .map(|v| VertexKernel {
                band: array![1.0, 2.0],
                k_ab: v * &v.t(),
                nonlinear: None,
            })
            .collect();
        let mut eigenvectors = vec![Array2::eye(2), Array2::eye(2).select(Axis(0), &[1, 0])];
        let mut calls = 0;
        global_band_track(&mut eigenvectors, &[2, 1], |index, permutation| {
            vertices[index] = permute_vertex(&vertices[index], permutation);
            calls += 1;
            velocities[index] = velocities[index]
                .select(Axis(0), permutation)
                .select(Axis(1), permutation);
        });
        assert_eq!(calls, 1);
        assert_eq!(vertices[1].band, array![2.0, 1.0]);
        assert_eq!(velocities[1], canonical);
        assert_eq!(vertices[1].k_ab, &canonical * &canonical.t());
    }

    #[test]
    fn simplex_spectrum_preserves_constant_integrals_across_chunk_batches() {
        let vertex = VertexKernel {
            band: array![-1.0, 1.0],
            k_ab: array![
                [Complex::new(0.0, 0.0), Complex::i()],
                [-Complex::i(), Complex::new(0.0, 0.0)]
            ],
            nonlinear: None,
        };
        let frequencies = array![0.3, 1.1];
        // f_lower=1, f_upper=0: summing both off-diagonal terms gives
        // 2 / (4 - (omega+i eta)^2), independent of the spatial mesh.
        let exact: Array1<Complex<f64>> =
            frequencies.mapv(|omega| 2.0 / (4.0 - Complex::new(omega, 0.2).powi(2)));
        for cells in [1, 256, 8193] {
            let vertices = vec![vertex.clone(); cells];
            let mut previous: Option<Array1<Complex<f64>>> = None;
            for threads in [1, 3] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let (actual, unsafe_count) = pool.install(|| {
                    integrate_simplex(
                        &vertices,
                        &array![cells, 1],
                        frequencies.as_slice().unwrap(),
                        0.2,
                        &[(0.0, 0.0)],
                    )
                });
                assert_eq!(unsafe_count, 0);
                for (&value, &expected) in actual.iter().zip(&exact) {
                    assert!((value - expected).norm() < 2e-12);
                }
                if let Some(previous) = &previous {
                    assert_eq!(&actual, previous);
                }
                previous = Some(actual);
            }
        }
    }

    #[test]
    fn direct_and_simplex_evaluate_the_same_optical_kernel() {
        let model = qwz_model(-1.0);
        let mut params = Parameters::<2> {
            conditions: Conditions {
                t_kelvin: Sampling::Fixed(0.0),
                mu_ev: Sampling::Fixed(0.0),
                omega_ev: Sampling::Values(array![0.2, 0.8]),
            },
            kmesh: [31, 31],
            integration: Integration::Direct,
        };
        let directions = [[1.0, 0.0], [1.0, 0.0]];
        let direct = model.response(&params).optical(directions, 0.1).unwrap();

        params.integration = Integration::Simplex;
        let simplex = model.response(&params).optical(directions, 0.1).unwrap();
        assert!(simplex.diagnostics.is_some());
        for (&direct_value, &simplex_value) in
            direct.conductivity.iter().zip(simplex.conductivity.iter())
        {
            let scale = direct_value.norm().max(simplex_value.norm()).max(1.0);
            assert!((direct_value - simplex_value).norm() < 5e-2 * scale);
        }
    }
}
