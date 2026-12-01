//! # Linear response: Berry curvature and quantum metric
//!
//! ## Theory
//!
//! The quantum geometric tensor is
//!
//! ```math
//! G^{ab}_n(\mathbf{k}) = \sum_{m\ne n}
//!   \frac{\langle\partial_a u_n|u_m\rangle\langle u_m|\partial_b u_n\rangle}
//!        {(E_n-E_m)^2} = g^{ab}_n - \frac{i}{2}\Omega^{ab}_n
//! ```
//!
//! In terms of velocity matrix elements $v^\alpha_{nm} = \langle u_n|\partial_\alpha H|u_m\rangle$:
//!
//! ```math
//! G^{ab}_n(\mathbf{k}) = \sum_{m\ne n} \frac{v^a_{nm} v^b_{mn}}{(E_n-E_m)^2 + \eta^2}
//! ```
//!
//! where $\eta$ is a small regularisation width.  The real and imaginary
//! parts give the quantum metric $g^{ab}_n$ and Berry curvature $\Omega^{ab}_n$:
//!
//! ```math
//! g^{ab}_n = \operatorname{Re} G^{ab}_n, \qquad
//! \Omega^{ab}_n = -2\operatorname{Im} G^{ab}_n
//! ```
//!
//! The **anomalous Hall conductivity** (AHC) at $T=0$ is
//!
//! ```math
//! \sigma^{xy}_{\text{AHC}}(\mu) = -\frac{e^2}{\hbar}\sum_n
//! \int_{\text{BZ}} \Theta(\mu-E_n)\Omega^{xy}_n(\mathbf{k})\,d\mathbf{k}
//! ```
//!
//! ## API
//!
//! | Method | Path | Formula |
//! |--------|------|---------|
//! | `BerryCurvature::berry_curvature_at` | one k-point | band-resolved $\Omega_n^{ab}$ |
//! | `Model::hall_conductivity` | direct sum or energy cut | $\sigma_{\text{AHC}}(\mu)$ |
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
//! let mut model = Model::<false, 2>::tb_model(lat, orb, None)?;
//! for r in [[0, 0], [-1, 0], [0, -1]] {
//!     model.add_hop(-2.7, 0, 1, &array![r[0], r[1]], None);
//! }
//! model.set_onsite(&arr1(&[0.2, -0.2]), None);
//!
//! // Fixed conditions: exactly one scalar, available through single().
//! let fixed: Parameters<2> = Parameters {
//!     conditions: Conditions::fixed(300.0, 0.0, 0.0),
//!     kmesh: [41, 41],
//!     integration: Integration::Direct,
//! };
//! let one = model.hall_conductivity(&fixed, [[1.0, 0.0], [0.0, 1.0]], 1e-3, None)?;
//! assert!(one.single().is_some());
//!
//! // Sweep the chemical potential. EnergyCut requires ascending samples and
//! // shares one band-tracking preparation across the whole scan.
//! let scan: Parameters<2> = Parameters {
//!     conditions: Conditions {
//!         t_kelvin: Sampling::Fixed(30.0),
//!         mu_ev: Sampling::Values(Array1::linspace(-2.0, 2.0, 11)),
//!         omega_ev: Sampling::Fixed(0.0),
//!     },
//!     kmesh: [41, 41],
//!     integration: Integration::EnergyCut,
//! };
//! let swept = model.hall_conductivity(&scan, [[1.0, 0.0], [0.0, 1.0]], 1e-3, None)?;
//! assert_eq!(swept.conductivity.len(), 11);
//!
//! // A spinless model cannot evaluate a spin current.
//! let rejected = model.hall_conductivity(
//!     &fixed,
//!     [[1.0, 0.0], [0.0, 1.0]],
//!     1e-3,
//!     Some(SpinDirection::Z),
//! );
//! assert!(matches!(rejected, Err(TbError::SpinNotAllowed(_))));
//! # Ok(())
//! # }
//! ```

use ndarray::array;

use ndarray::prelude::*;
use ndarray_linalg::*;
use num_complex::Complex;
use rayon::prelude::*;

use crate::Gauge;
use crate::Model;
use crate::RMatrixData;
use crate::SpinDirection;
use crate::error::{Result, TbError};
use crate::thermodynamics::Occupation;

use super::config::{
    Integration, Parameters, ResponseAxis, direction_matrix, mesh_array, occupation_for,
    validate_broadening, validate_direction_values, validate_sorted,
};
use super::energy_cut::{integrate_fermi_cut_2d, integrate_fermi_cut_3d};
use super::kernel::quadrature_occupied_geometry_simplex;
use super::tracking::{build_tetrahedra_3d_diagavg, build_triangles_2d, collect_tracked_vertices};
use super::types::{SIMPLEX_GAP_TOL, VertexKernel};

/// Hall conductivity on the sampled axis, or at the fixed conditions.
#[derive(Clone, Debug, PartialEq)]
pub struct HallConductivityResult {
    /// The axis the result is indexed by; [`ResponseAxis::Fixed`] for a single
    /// evaluation at the fixed conditions.
    pub axis: ResponseAxis,
    /// Hall response at every sample of that axis.
    pub conductivity: Array1<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::response::{BerryCurvature, Conditions};
    use crate::{HasRMatrix, NoRMatrix};

    #[test]
    fn direct_hall_tiles_preserve_order_and_occupations() {
        // At mu=3 and T=0 the per-k totals are [1e16, 1, 0] | [-1e16, 1].
        // The ordered sum is 1; independent block totals would give 0.
        let blocks = [
            HallBandBlock {
                energies: vec![-2.0, -1.0, 0.0, -3.0, 0.0, 1.0, -2.0, 0.0, 2.0],
                curvature: vec![1e16, 0.0, 0.0, 3.0, -2.0, 0.0, 0.0, 0.0, 0.0],
            },
            HallBandBlock {
                energies: vec![-3.0, 0.0, 2.0, -2.0, 0.0, 2.0],
                curvature: vec![-1e16, 0.0, 0.0, 0.0, -4.0, 5.0],
            },
        ];
        let mus = [0.0, 2.0, -2.0, -0.0, 3.0, 0.1, 1.0, -0.5, -1.0, 2.5, -4.0];
        for temperature in [0.0, 30.0, 300.0] {
            let occupation = occupation_for(temperature);
            let occupations = mus.map(|mu| (occupation, mu));
            let expected = mus.map(|mu| {
                blocks
                    .iter()
                    .flat_map(|block| block.energies.chunks(3).zip(block.curvature.chunks(3)))
                    .map(|(energies, curvature)| {
                        energies
                            .iter()
                            .zip(curvature)
                            .map(|(&energy, &omega)| omega * occupation.value(energy, mu).unwrap())
                            .sum::<f64>()
                    })
                    .sum::<f64>()
            });
            for threads in [1, 2] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let actual = pool.install(|| sum_direct_hall(&blocks, 3, &occupations));
                assert_eq!(actual, expected, "T = {temperature}, threads = {threads}");
            }
        }
        let one = [HallBandBlock {
            energies: vec![0.0],
            curvature: vec![6.0],
        }];
        assert_eq!(
            sum_direct_hall(&one, 1, &[(Occupation::ZeroTemperature, -0.0)]),
            [3.0]
        );
    }

    #[test]
    fn spin_hall_and_berry_match_independent_spinless_sectors() {
        fn check<R: RMatrixData>() {
            // Two QWZ sectors with separated band energies. The direct sum
            // is assembled without the spin-matrix builder under test.
            let mut up =
                Model::<false, 2, R>::tb_model(Array2::eye(2), Array2::zeros((2, 2)), None)
                    .unwrap();
            up.set_onsite(&array![-1.0, 1.0], None);
            let x = array![1, 0];
            let y = array![0, 1];
            up.add_hop(Complex::new(0.0, -0.5), 0, 1, &x, None);
            up.add_hop(Complex::new(0.0, 0.5), 0, 1, &(-&x), None);
            up.add_hop(-0.5, 0, 1, &y, None);
            up.add_hop(0.5, 0, 1, &(-&y), None);
            for r in [x, y] {
                up.add_hop(0.5, 0, 0, &r, None);
                up.add_hop(-0.5, 1, 1, &r, None);
            }
            if R::HAS_RMATRIX {
                // Nonzero Hermitian position elements exercise the velocity
                // commutator, rather than merely the HasRMatrix type tag.
                for (axis, value) in [Complex::new(0.04, 0.07), Complex::new(-0.02, 0.03)]
                    .into_iter()
                    .enumerate()
                {
                    up.rmatrix.as_array4_mut()[[0, axis, 0, 1]] = value;
                    up.rmatrix.as_array4_mut()[[0, axis, 1, 0]] = value.conj();
                }
            }
            let mut down = up.clone();
            down.ham *= Complex::new(1.6, 0.0);
            down.add_onsite(&array![0.23, 0.23], None);
            let mut spinful =
                Model::<true, 2, R>::tb_model(up.lat.clone(), up.orb.clone(), None).unwrap();
            spinful.hamR = up.hamR.clone();
            spinful.ham = Array3::zeros((up.hamR.nrows(), 4, 4));
            spinful.ham.slice_mut(s![.., ..2, ..2]).assign(&up.ham);
            spinful.ham.slice_mut(s![.., 2.., 2..]).assign(&down.ham);
            if R::HAS_RMATRIX {
                let mut position = Array4::zeros((up.hamR.nrows(), 2, 4, 4));
                position
                    .slice_mut(s![.., .., ..2, ..2])
                    .assign(up.rmatrix.as_array4());
                position
                    .slice_mut(s![.., .., 2.., 2..])
                    .assign(down.rmatrix.as_array4());
                spinful.rmatrix = R::from_array(position);
            }
            let mut params = Parameters::<2> {
                conditions: Conditions::fixed(0.0, -1.4, 0.0),
                kmesh: [11, 13],
                integration: Integration::Direct,
            };
            let directions = [[1.0, 0.0], [0.0, 1.0]];
            let eta_ev = 0.05;
            for integration in [Integration::Direct, Integration::EnergyCut] {
                params.integration = integration;
                let up_response = up
                    .hall_conductivity(&params, directions, eta_ev, None)
                    .unwrap()
                    .single()
                    .unwrap();
                let down_response = down
                    .hall_conductivity(&params, directions, eta_ev, None)
                    .unwrap()
                    .single()
                    .unwrap();
                let charge = spinful
                    .hall_conductivity(&params, directions, eta_ev, None)
                    .unwrap()
                    .single()
                    .unwrap();
                let spin = spinful
                    .hall_conductivity(&params, directions, eta_ev, Some(SpinDirection::Z))
                    .unwrap()
                    .single()
                    .unwrap();
                assert!((up_response + down_response).abs() > 1e-3);
                assert!((up_response - down_response).abs() > 1e-3);
                assert!((charge - (up_response + down_response)).abs() < 1e-10);
                assert!((spin - 0.5 * (up_response - down_response)).abs() < 1e-10);
                assert!(matches!(
                    up.hall_conductivity(&params, directions, eta_ev, Some(SpinDirection::Z)),
                    Err(TbError::SpinNotAllowed(SpinDirection::Z))
                ));
            }

            let points = array![[0.19, 0.31], [0.37, 0.23]];
            for k in points.rows() {
                let up_bands = up.berry_curvature_at(&k, directions, eta_ev, None).unwrap();
                let down_bands = down
                    .berry_curvature_at(&k, directions, eta_ev, None)
                    .unwrap();
                let charge = spinful
                    .berry_curvature_at(&k, directions, eta_ev, None)
                    .unwrap();
                let spin = spinful
                    .berry_curvature_at(&k, directions, eta_ev, Some(SpinDirection::Z))
                    .unwrap();
                let mut expected: Vec<_> = [(&up_bands, 0.5), (&down_bands, -0.5)]
                    .into_iter()
                    .flat_map(|(bands, factor)| {
                        bands
                            .energies
                            .iter()
                            .zip(&bands.berry_curvature)
                            .map(move |(&energy, &berry)| (energy, berry, factor * berry))
                    })
                    .collect();
                expected.sort_by(|a, b| a.0.total_cmp(&b.0));
                assert!(expected.windows(2).all(|pair| pair[1].0 - pair[0].0 > 0.1));
                for (band, &(energy, berry, spin_berry)) in expected.iter().enumerate() {
                    assert!((charge.energies[band] - energy).abs() < 1e-12);
                    assert!((charge.berry_curvature[band] - berry).abs() < 1e-10);
                    assert!((spin.berry_curvature[band] - spin_berry).abs() < 1e-10);
                }
                assert!(matches!(
                    up.berry_curvature_at(&k, directions, eta_ev, Some(SpinDirection::Z)),
                    Err(TbError::SpinNotAllowed(SpinDirection::Z))
                ));
            }
            let conditions = Conditions::fixed(0.0, -1.4, 0.0);
            let up_values = up
                .occupied_berry_curvature_on(&points, &conditions, directions, eta_ev, None)
                .unwrap();
            let down_values = down
                .occupied_berry_curvature_on(&points, &conditions, directions, eta_ev, None)
                .unwrap();
            let values = spinful
                .occupied_berry_curvature_on(
                    &points,
                    &conditions,
                    directions,
                    eta_ev,
                    Some(SpinDirection::Z),
                )
                .unwrap();
            assert!(
                (&values - &((&up_values - &down_values) * 0.5))
                    .iter()
                    .all(|error| error.abs() < 1e-10)
            );
        }
        check::<NoRMatrix>();
        check::<HasRMatrix>();
    }
}

impl HallConductivityResult {
    /// The scalar value of a single-point calculation.
    ///
    /// `None` for a sampled axis, including a one-element series, and for an
    /// empty result: the fields are public, so an empty `Fixed` result is
    /// constructible even though no entry point produces one.
    pub fn single(&self) -> Option<f64> {
        self.conductivity
            .first()
            .copied()
            .filter(|_| self.axis.is_fixed())
    }
}

/// Integrate occupation-weighted Berry curvature and quantum metric over the BZ.
///
/// ```text
/// total_berry(μ)  = Σ_n ∫_BZ f(E_n, μ) Ω^{ab}_n(k) dk
/// total_metric(μ) = Σ_n ∫_BZ f(E_n, μ) g^{ab}_n(k) dk
/// ```
///
/// where `Ω_n = −2 Im G_n`, `g_n = Re G_n`, and
/// `G_n = Σ_{m≠n} K^{ab}_nm / ((E_n−E_m)² + η²)`.
///
/// Inside each simplex, `K_nm` and `E_n` are linearly interpolated,
/// then the kernel is evaluated at degree‑2 symmetric quadrature points.
///
/// Values use fractional-coordinate volume. Divide by `det(lat)` for
/// Cartesian reciprocal-space volume.
pub(crate) fn integrate_occupied_geometry(
    all_pts: &[VertexKernel],
    k_mesh: &Array1<usize>,
    eta: f64,
    chemical_potentials: &Array1<f64>,
    occupation: Occupation,
) -> (Array1<f64>, Array1<f64>, usize) {
    let dim = k_mesh.len();
    let mut total_g = Array1::<f64>::zeros(chemical_potentials.len());
    let mut total_o = Array1::<f64>::zeros(chemical_potentials.len());
    let mut unsafe_count = 0usize;

    match dim {
        2 => {
            let (nx, ny) = (k_mesh[0], k_mesh[1]);
            let inv_nx = 1.0 / nx as f64;
            let inv_ny = 1.0 / ny as f64;
            for ix in 0..nx {
                for iy in 0..ny {
                    let sims = build_triangles_2d(ix, iy, nx, ny, inv_nx, inv_ny, all_pts);
                    for sim in &sims {
                        if sim.diag.min_gap < SIMPLEX_GAP_TOL {
                            unsafe_count += 1;
                        }
                        let (g, o) = quadrature_occupied_geometry_simplex(
                            sim,
                            eta,
                            chemical_potentials,
                            occupation,
                        );
                        total_g += &g;
                        total_o += &o;
                    }
                }
            }
        }
        3 => {
            let (nx, ny, nz) = (k_mesh[0], k_mesh[1], k_mesh[2]);
            let inv_nx = 1.0 / nx as f64;
            let inv_ny = 1.0 / ny as f64;
            let inv_nz = 1.0 / nz as f64;
            for ix in 0..nx {
                for iy in 0..ny {
                    for iz in 0..nz {
                        let sims = build_tetrahedra_3d_diagavg(
                            ix, iy, iz, nx, ny, nz, inv_nx, inv_ny, inv_nz, all_pts,
                        );
                        for sim in &sims {
                            if sim.diag.min_gap < SIMPLEX_GAP_TOL {
                                unsafe_count += 1;
                            }
                            let (g, o) = quadrature_occupied_geometry_simplex(
                                sim,
                                eta,
                                chemical_potentials,
                                occupation,
                            );
                            total_g += &g;
                            total_o += &o;
                        }
                    }
                }
            }
        }
        _ => unreachable!("linear::integrate: only dim=2,3 supported, got dim={dim}"),
    }

    (total_g, total_o, unsafe_count)
}

impl<const DIM: usize, R: RMatrixData> Model<true, DIM, R> {
    /// Evaluate charge or spin Hall conductivity.
    ///
    /// `directions[0]` and `directions[1]` are the two tensor indices and
    /// `eta_ev` broadens the Berry-curvature denominator; `spin` selects the
    /// spin current (`None` = charge current) and is converted into one model
    /// spin matrix shared by every k-point. `params` carries the thermodynamic
    /// `conditions` (at most one axis sampled), the `kmesh` and `integration`.
    ///
    /// `conditions.omega_ev` must be `Sampling::Fixed(0.0)` because the
    /// response is DC. The returned array has one value per sample of the
    /// sampled axis. Eigenstates, velocity kernels and band tracking are
    /// prepared once; weighting and integration still run for each sample.
    /// Temperature scans repeat the energy cuts and convolution on shared
    /// vertices. Energy-cut integration requires an ascending sampled chemical
    /// potential.
    pub fn hall_conductivity(
        &self,
        params: &Parameters<DIM>,
        directions: [[f64; DIM]; 2],
        eta_ev: f64,
        spin: Option<SpinDirection>,
    ) -> Result<HallConductivityResult> {
        self.hall_conductivity_impl(params, directions, eta_ev, spin, |direction| {
            Ok(self.build_spin_matrix(direction))
        })
    }
}

impl<const DIM: usize, R: RMatrixData> Model<false, DIM, R> {
    /// Evaluate charge Hall conductivity.
    ///
    /// Identical to the spinful entry point except that a nonempty `spin`
    /// request returns [`TbError::SpinNotAllowed`]: a model without spin has no
    /// spin current. See
    /// [`Model::<true, DIM, R>::hall_conductivity`] for the remaining argument
    /// contract.
    pub fn hall_conductivity(
        &self,
        params: &Parameters<DIM>,
        directions: [[f64; DIM]; 2],
        eta_ev: f64,
        spin: Option<SpinDirection>,
    ) -> Result<HallConductivityResult> {
        self.hall_conductivity_impl(params, directions, eta_ev, spin, |direction| {
            Err(TbError::SpinNotAllowed(direction))
        })
    }
}

struct HallBandBlock {
    energies: Vec<f64>,
    curvature: Vec<f64>,
}

fn sum_direct_hall(
    blocks: &[HallBandBlock],
    nsta: usize,
    occupations: &[(Occupation, f64)],
) -> Vec<f64> {
    // Reuse each k tile across several samples without sacrificing the
    // parallelism of short scans or building an occupation matrix.
    const MAX_SAMPLE_TILE: usize = 8;
    let sample_tile = (occupations.len() / rayon::current_num_threads()).clamp(1, MAX_SAMPLE_TILE);
    let mut sums = vec![0.0; occupations.len()];
    sums.par_chunks_mut(sample_tile)
        .zip(occupations.par_chunks(sample_tile))
        .for_each(|(sums, occupations)| {
            // Start as f64::sum does and publish only once per tile, so
            // adjacent workers do not repeatedly write the same cache line.
            let totals = &mut [-0.0; MAX_SAMPLE_TILE][..sums.len()];
            for block in blocks {
                for (sum, &(occupation, mu)) in totals.iter_mut().zip(occupations) {
                    // Keep the original band sum at each k, then accumulate
                    // k-points in mesh order, including across tile boundaries.
                    *sum = block
                        .energies
                        .chunks_exact(nsta)
                        .zip(block.curvature.chunks_exact(nsta))
                        .fold(*sum, |sum, (energies, curvature)| {
                            sum + energies
                                .iter()
                                .zip(curvature)
                                .map(|(&energy, &omega)| {
                                    omega * occupation.value_unchecked(energy, mu)
                                })
                                .sum::<f64>()
                        });
                }
            }
            sums.copy_from_slice(totals);
        });
    sums
}

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Model<SPIN, DIM, R> {
    fn hall_conductivity_impl(
        &self,
        params: &Parameters<DIM>,
        directions: [[f64; DIM]; 2],
        eta_ev: f64,
        spin: Option<SpinDirection>,
        build_spin: impl FnOnce(SpinDirection) -> Result<Array2<Complex<f64>>>,
    ) -> Result<HallConductivityResult> {
        let resolved = params.validate_grid_response()?;
        resolved.require_dc()?;
        self.validate()?;
        if !SPIN && let Some(direction) = spin {
            return Err(TbError::SpinNotAllowed(direction));
        }
        match params.integration {
            Integration::Direct | Integration::EnergyCut => {}
            Integration::Simplex => {
                return Err(TbError::InvalidResponseParameter {
                    parameter: "integration",
                    message:
                        "hall_conductivity supports Integration::Direct or EnergyCut, not Simplex"
                            .into(),
                });
            }
        }
        validate_direction_values(&directions)?;
        validate_broadening(eta_ev)?;
        let eta = eta_ev;
        if params.integration == Integration::EnergyCut {
            validate_sorted(&resolved.chemical_potentials(), "mu_ev")?;
            if DIM != 2 && DIM != 3 {
                return Err(TbError::InvalidDimension {
                    dim: DIM,
                    supported: vec![2, 3],
                });
            }
        }
        let spin = spin.map(build_spin).transpose()?;

        let k_mesh = mesh_array(&params.kmesh);
        let determinant = self.lat.det()?;
        let direction = direction_matrix(&directions);
        let direction = &direction;
        let dir_a = direction.row(0).to_owned();
        let dir_b = direction.row(1).to_owned();
        let samples = resolved.len();
        let conductivity = match params.integration {
            Integration::Direct => {
                #[cfg(test)]
                let prepare_guard = crate::response::config::profile::prepare();
                let kvec: Array2<f64> = crate::kpoints::gen_kmesh(&k_mesh)?;
                let nk = kvec.nrows();
                let nsta = self.nsta();
                // Aim for about 128 KiB of energies and curvatures per tile,
                // but keep whole k-points and enough tiles for parallel preparation.
                let k_per_block = (8192 / nsta)
                    .max(1)
                    .min((nk / rayon::current_num_threads()).max(1));
                let blocks: Vec<_> = (0..nk.div_ceil(k_per_block))
                    .into_par_iter()
                    .map(|block| {
                        let start = block * k_per_block;
                        let stop = (start + k_per_block).min(nk);
                        let len = (stop - start) * nsta;
                        let mut energies = Vec::with_capacity(len);
                        let mut curvature = Vec::with_capacity(len);
                        for ik in start..stop {
                            let bands = self.berry_curvature_at_impl(
                                &kvec.row(ik),
                                direction,
                                spin.as_ref(),
                                eta,
                            )?;
                            energies.extend(bands.energies.iter().copied());
                            curvature.extend(bands.berry_curvature.iter().copied());
                        }
                        Ok(HallBandBlock {
                            energies,
                            curvature,
                        })
                    })
                    .collect::<Result<_>>()?;
                #[cfg(test)]
                drop(prepare_guard);
                #[cfg(test)]
                let integrate_guard = crate::response::config::profile::integrate();
                let occupations: Vec<_> = (0..samples)
                    .map(|index| {
                        let (t_kelvin, mu, _) = resolved.point(index);
                        (occupation_for(t_kelvin), mu)
                    })
                    .collect();
                let mut values = sum_direct_hall(&blocks, nsta, &occupations);
                for value in &mut values {
                    *value = *value / nk as f64 / determinant;
                }
                #[cfg(test)]
                drop(integrate_guard);
                Array1::from_vec(values)
            }
            Integration::EnergyCut => {
                #[cfg(test)]
                let prepare_guard = crate::response::config::profile::prepare();
                let kvec = crate::kpoints::gen_kmesh(&k_mesh)?;
                let all_pts: Vec<Result<_>> = (0..kvec.nrows())
                    .into_par_iter()
                    .map(|ik| {
                        self.compute_velocity_kernel(
                            &kvec.row(ik).to_owned(),
                            &dir_a,
                            &dir_b,
                            None,
                            Gauge::Atom,
                            spin.as_ref(),
                        )
                    })
                    .collect();
                #[cfg(test)]
                drop(prepare_guard);
                #[cfg(test)]
                let track_guard = crate::response::config::profile::track();
                // Tracked once; every sample reuses the labelled vertices.
                let all_pts = collect_tracked_vertices(all_pts, &params.kmesh)?;
                #[cfg(test)]
                drop(track_guard);
                let integrate =
                    |chemical_potentials: &Array1<f64>, width: f64| -> Result<Array1<f64>> {
                        Ok(match DIM {
                            2 => integrate_fermi_cut_2d(
                                &all_pts,
                                &k_mesh,
                                chemical_potentials,
                                width,
                                eta,
                            ),
                            3 => integrate_fermi_cut_3d(
                                &all_pts,
                                &k_mesh,
                                chemical_potentials,
                                width,
                                eta,
                            ),
                            _ => {
                                return Err(crate::TbError::InvalidDimension {
                                    dim: DIM,
                                    supported: vec![2, 3],
                                });
                            }
                        })
                    };
                #[cfg(test)]
                let integrate_guard = crate::response::config::profile::integrate();
                let sigma = match &resolved.axis {
                    ResponseAxis::ChemicalPotential(values) => {
                        let occupation = resolved.occupation(0);
                        integrate(values, occupation.energy_width()?)?
                    }
                    // Temperature samples redo the cut and convolution, while
                    // every vertex kernel stays shared.
                    _ => {
                        let mut sigma = Array1::<f64>::zeros(samples);
                        for (index, value) in sigma.iter_mut().enumerate() {
                            let (t_kelvin, mu, _) = resolved.point(index);
                            let width = occupation_for(t_kelvin).energy_width()?;
                            *value = integrate(&array![mu], width)?[0];
                        }
                        sigma
                    }
                };
                #[cfg(test)]
                drop(integrate_guard);
                sigma / determinant
            }
            Integration::Simplex => unreachable!("rejected during validation"),
        };

        Ok(HallConductivityResult {
            axis: resolved.axis,
            conductivity,
        })
    }
}
