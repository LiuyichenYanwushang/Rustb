//! Band unfolding from a supercell onto the primitive-cell Brillouin zone.
//!
//! [`Model::unfold`] implements the projection of PRL 104, 216401 (2010):
//! the supercell spectral function is weighted by the overlap of supercell
//! eigenstates with primitive-cell Bloch states, producing the primitive-cell
//! spectral weight on a requested path.
//!
//! The transformation matrix `U` relates supercell and primitive lattice
//! vectors as `A = U a` and must have integer entries and determinant greater than
//! one. The path uses
//! fractional reciprocal coordinates of the primitive lattice
//! `U⁻¹ · self.lat`, and the sampling follows the same node-preserving rules as
//! [`crate::Kpath::kpath`] with the primitive reciprocal metric. Folded models
//! whose translations alias in the database frame must be unfolded before
//! primitive-cell symmetry labels can be assigned.
//!
//! # Examples
//!
//! ```no_run
//! use ndarray::{arr2, array};
//! use Rustb::*;
//!
//! # fn main() -> Result<()> {
//! let lat = arr2(&[[1.0, 0.0], [0.0, 1.0]]);
//! let orb = arr2(&[[0.0, 0.0], [0.5, 0.5]]);
//! let mut primitive = Model::<false, 2>::new(lat, orb, None)?;
//! primitive.add_hop(-1.0, 0, 1, &array![0, 0], None)?;
//!
//! // 2 x 2 supercell and its primitive-cell path.
//! let u = arr2(&[[2.0, 0.0], [0.0, 2.0]]);
//! let supercell = primitive.make_supercell(&u)?;
//! let nodes = arr2(&[[0.0, 0.0], [0.5, 0.0], [0.0, 0.0]]);
//! let path = primitive.kpath(&nodes, 101)?;
//! let energy = EnergyGrid::new(-3.0, 3.0, 51)?;
//!
//! // Spectral weight, shape (n_energy, nk).
//! let weight = supercell.unfold(&u, &path, &energy, 1e-2, 1e-5)?;
//! assert_eq!(weight.dim(), (51, 101));
//! # Ok(())
//! # }
//! ```

use crate::error::{Result, TbError};
use crate::kpath::{KPath, interpolate_k_path};
use crate::kpoints::EnergyGrid;
use crate::solve_ham::Solve;
use crate::{Model, OrbProj, RMatrixData, on};
use ndarray::prelude::*;
use ndarray::*;
use ndarray_linalg::*;
use num_complex::Complex;
use std::f64::consts::PI;

/// Fractional-coordinate tolerance used to identify equivalent orbital and
/// atom representatives during unfolding.
///
/// Historically `5e-2` and then `1e-3`, both of which merged genuinely
/// distinct primitive orbitals (e.g. centers at `0.3000` and `0.3004`) into
/// one representative and made unfold hard-fail with
/// `InvalidAtomConfiguration`.  Folded copies of the SAME primitive orbital
/// differ only by floating-point noise from `orb · U` (`~1e-14`), so `1e-8`
/// separates identical representatives from distinct Wannier centers.
const REPRESENTATIVE_POSITION_TOLERANCE: f64 = 1e-8;

/// Periodic distance between two fractional positions: each component is
/// wrapped onto the torus before the Euclidean norm is taken, so `5e-9` and
/// `0.999999995` are `1e-8` apart rather than `~1`.
fn periodic_distance(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    let mut sum = 0.0;
    for axis in 0..a.len() {
        let d = (a[axis] - b[axis]).abs().rem_euclid(1.0);
        let d = d.min(1.0 - d);
        sum += d * d;
    }
    sum.sqrt()
}

/// Find a complete one-to-one match from an atom's orbitals to the primitive
/// representatives using both orbital projection and periodic position.
fn match_periodic_orbitals(
    orbitals: &[usize],
    representatives: &[usize],
    folded_orbitals: &Array2<f64>,
    unit_orbitals: &Array2<f64>,
    orbital_projections: &[OrbProj],
    unit_projections: &[OrbProj],
) -> Option<Vec<usize>> {
    if orbitals.len() != representatives.len() {
        return None;
    }

    let mut options = Vec::<Vec<(usize, f64)>>::with_capacity(orbitals.len());
    for &orbital in orbitals {
        let projection = orbital_projections[orbital];
        let folded = folded_orbitals.row(orbital);
        let mut candidates = representatives
            .iter()
            .enumerate()
            .filter_map(|(candidate, &unit_orbital)| {
                if unit_projections[unit_orbital] != projection {
                    return None;
                }
                let distance = periodic_distance(folded, unit_orbitals.row(unit_orbital));
                (distance < REPRESENTATIVE_POSITION_TOLERANCE).then_some((candidate, distance))
            })
            .collect::<Vec<_>>();
        candidates.sort_by(|left, right| left.1.total_cmp(&right.1));
        if candidates.is_empty() {
            return None;
        }
        options.push(candidates);
    }

    // Match the most constrained orbital first. An augmenting-path matcher is
    // used instead of nearest-only greediness: several same-projection
    // orbitals may lie within tolerance, but the assignment must still be
    // complete and one-to-one. This stays polynomial rather than exploring
    // every permutation in an ambiguous cluster.
    let mut order = (0..orbitals.len()).collect::<Vec<_>>();
    order.sort_by_key(|&orbital| options[orbital].len());
    let mut candidate_owner = vec![None::<usize>; representatives.len()];

    fn augment(
        orbital: usize,
        options: &[Vec<(usize, f64)>],
        seen: &mut [bool],
        candidate_owner: &mut [Option<usize>],
    ) -> bool {
        for &(candidate, _) in &options[orbital] {
            if seen[candidate] {
                continue;
            }
            seen[candidate] = true;
            let can_reassign = match candidate_owner[candidate] {
                None => true,
                Some(previous) => augment(previous, options, seen, candidate_owner),
            };
            if can_reassign {
                candidate_owner[candidate] = Some(orbital);
                return true;
            }
        }
        false
    }

    for orbital in order {
        let mut seen = vec![false; representatives.len()];
        if !augment(orbital, &options, &mut seen, &mut candidate_owner) {
            return None;
        }
    }
    let mut assignment = vec![usize::MAX; orbitals.len()];
    for (candidate, orbital) in candidate_owner.into_iter().enumerate() {
        assignment[orbital?] = representatives[candidate];
    }
    assignment
        .iter()
        .all(|&index| index != usize::MAX)
        .then_some(assignment)
}

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Model<SPIN, DIM, R> {
    /// Project the supercell spectrum onto a primitive-cell path following
    /// PRL 104, 216401 (2010). The result has shape `(energy.len(), path.nrows())`.
    /// `eta` is the finite positive Lorentzian broadening and `precision` is
    /// the finite, nonnegative tolerance for rounding `det(U)` to an integer > 1.
    /// As for [`Model::make_supercell`], each entry must be within `1e-8` of an
    /// integer. Use the rounded matrix for the lattice, centres and momenta.
    /// Representative centers are matched within a fixed fractional-coordinate
    /// tolerance of `1e-8`, jointly over both centres of each spinful paired slot.
    /// Orthogonal spin channels contribute probabilities, not coherent amplitudes.
    ///
    /// `path` uses fractional reciprocal coordinates of the primitive lattice
    /// `U.inv().dot(&self.lat)`. The original nodes and sample count are
    /// resampled using [`crate::Kpath::kpath`]'s rounded, clamped allocation
    /// in this **primitive** reciprocal metric. If the path lattice maps exactly
    /// to this supercell under `U`, its original metric is used to avoid inverse
    /// roundoff at half-interval ties. An anisotropic supercell may
    /// allocate samples differently: construct `path` on the primitive model
    /// if its distances will be used for plotting.
    ///
    /// First, define the supercell Brillouin-zone Hamiltonian $H_{\\bm K}$ and its
    /// Green's function $$G(\og,\bm K)=(\og+i\eta-H_{\bm K})^{-1}$$
    ///
    /// where $H_{\bm K}$ is the supercell Hamiltonian. Its eigenvalues and
    /// eigenvectors are $\ve_{N\bm K}$ and $\bra{\psi_{N\bm K}}$.
    ///
    /// We can then write the Green's function in the eigenbasis as
    /// $$G(\og,\bm K)=\sum_{N}\f{\dyad{\psi_{N\bm K}}}{\og+i\eta-\ve_{N\bm K}}$$
    ///
    /// Using the spectral theorem, $A(\og,\bm K)=-\f{1}{\pi}\Im G(\og,\bm K)$.
    /// Taking the trace of $A$ gives the supercell spectrum.
    ///
    /// However, we want the primitive-cell spectrum, so we need the primitive-cell
    /// basis $\ket{n\bm k}$.
    ///
    /// With lattice vectors stored in rows, the real and reciprocal bases obey
    /// `A = U a` and `b = Uᵀ B`, respectively. Hence the supercell momentum for
    /// a primitive fractional row `k` is `K = k Uᵀ`, without wrapping `K`.
    /// For each primitive state `s`, sum the Atom-gauge ket coefficients over
    /// its supercell copies `J` before taking the squared magnitude. Distinct
    /// spin states contribute separate probabilities:
    ///
    /// ```math
    /// A(E,k) = \sum_{n,s}\left|\sum_{J\mapsto s} C_{nJ}(K)\right|^2
    ///          \frac{\eta}{\pi[(E-E_n(K))^2+\eta^2]}.
    /// ```
    ///
    /// The copy sum is not normalized by the supercell multiplicity. For a
    /// perfect supercell, an unfolded primitive band has weight `det(U)`.
    pub fn unfold(
        &self,
        U: &Array2<f64>,
        path: &KPath,
        energy: &EnergyGrid,
        eta: f64,
        precision: f64,
    ) -> Result<Array2<f64>> {
        self.validate()?;
        if !self.atoms.is_empty() && self.orbital_owners()?.iter().any(Option::is_none) {
            return Err(TbError::InvalidModelInvariant {
                invariant: "unfold_orbital_ownership",
                message: "band unfolding requires every orbital to belong to an atom".to_string(),
            });
        }
        if DIM == 0 {
            return Err(TbError::ZeroDimKPathError);
        }
        if U.dim() != (DIM, DIM) {
            return Err(TbError::TransformationMatrixDimMismatch {
                expected: DIM,
                actual: if U.nrows() != DIM {
                    U.nrows()
                } else {
                    U.ncols()
                },
            });
        }
        if !eta.is_finite() || eta <= 0.0 || !precision.is_finite() || precision < 0.0 {
            return Err(TbError::Other(
                "unfold requires finite eta > 0 and finite precision >= 0".into(),
            ));
        }
        if U.iter().any(|x| !x.is_finite()) {
            return Err(TbError::InvalidSupercellDet { det: f64::NAN });
        }
        let det = U.det()?;
        let cells = det.round();
        if !det.is_finite() || cells <= 1.0 || (det - cells).abs() > precision {
            return Err(TbError::InvalidSupercellDet { det });
        }
        let U = &crate::model::supercell::rounded_supercell_matrix(U)?;
        if U.det()?.round() != cells {
            return Err(TbError::InvalidSupercellMatrix);
        }
        let cell_count = cells as usize;
        if !self.norb().is_multiple_of(cell_count) || !self.natom().is_multiple_of(cell_count) {
            return Err(TbError::InvalidAtomConfiguration);
        }
        let nk = path.nrows();
        let E_n = energy.len();
        nk.checked_mul(E_n)
            .and_then(|n| n.checked_mul(self.nsta()))
            .filter(|&n| n <= isize::MAX as usize / size_of::<Complex<f64>>())
            .ok_or_else(|| TbError::Other("unfold spectral grid size overflows".into()))?;

        // Only the requested nodes, not intermediate samples in a possibly
        // different metric, determine the primitive path. Fold *after* sampling.
        // Use the same forward product as make_supercell. Round-tripping
        // U⁻¹(U a) can change the side of a half-interval tie, shifting a
        // whole segment relative to the primitive path's distance axis.
        let unfold_lat = if path.lattice.dim() == (DIM, DIM) && U.dot(&path.lattice) == self.lat {
            path.lattice.clone()
        } else {
            U.inv()?.dot(&self.lat)
        };
        let kvec = interpolate_k_path(&unfold_lat, DIM, &path.node_coordinates()?, nk)?.points;
        let fold_k = kvec.dot(&U.t());
        let (eval, evec) = self.eigenpairs(on(&fold_k).parallel())?.into_parts();
        let eval = eval.mapv(|x| Complex::new(x, 0.0));
        let li: Complex<f64> = Complex::i();
        let mut G = Array3::<Complex<f64>>::zeros((E_n, nk, self.nsta()));
        for (e, og) in energy.values().iter().enumerate() {
            for (k, vec) in eval.outer_iter().enumerate() {
                for i in 0..self.nsta() {
                    G[[e, k, i]] = 1.0 / (*og + eta * li - vec[[i]]);
                }
            }
        }
        let mut G = G.mapv(|x| -x.im() / PI);
        G.swap_axes(0, 1);
        //接下来我们计算原胞的原子位置和轨道位置
        // The geometric snap uses a fixed floating-point tolerance: `precision`
        // is the caller's determinant-matching tolerance and must not stretch
        // physical positions.
        const SNAP_TOLERANCE: f64 = 1e-10;
        let mut unit_orb_projection = Vec::<OrbProj>::new();
        let folded_centres = self.orb.dot(U).map(|x| {
            if (x.fract() - 1.0).abs() < SNAP_TOLERANCE || x.fract().abs() < SNAP_TOLERANCE {
                0.0
            } else if x.fract() < 0.0 {
                x.fract() + 1.0
            } else {
                x.fract()
            }
        });
        // Match paired slots jointly: equal up centres alone do not imply
        // equal orbitals when their down centres differ. Concatenated fractional
        // coordinates let the existing periodic matcher check both halves.
        let paired_centres = if SPIN {
            concatenate(
                Axis(1),
                &[
                    folded_centres.slice(s![..self.norb(), ..]),
                    folded_centres.slice(s![self.norb().., ..]),
                ],
            )?
        } else {
            folded_centres
        };
        let unfold_orb = &paired_centres;
        let mut unit_orb = Array2::<f64>::zeros((0, paired_centres.ncols()));
        let mut match_orb_list = Array1::<usize>::zeros(self.norb());
        if self.atoms.is_empty() {
            // Orbital-only models are first-class: derive primitive-orbital
            // representatives directly from folded Wannier centers.
            for (orbital, folded) in unfold_orb.outer_iter().enumerate() {
                let projection = self.orb_projection[orbital];
                let representative =
                    unit_orb
                        .outer_iter()
                        .enumerate()
                        .position(|(candidate_index, candidate)| {
                            unit_orb_projection[candidate_index] == projection
                                && periodic_distance(folded, candidate)
                                    < REPRESENTATIVE_POSITION_TOLERANCE
                        });
                match representative {
                    Some(representative) => match_orb_list[orbital] = representative,
                    None => {
                        unit_orb.push_row(folded)?;
                        unit_orb_projection.push(projection);
                        match_orb_list[orbital] = unit_orb.nrows() - 1;
                    }
                }
            }
            if unit_orb.nrows() != self.norb() / cell_count {
                return Err(TbError::InvalidAtomConfiguration);
            }
        } else {
            let mut unit_atom = Array2::<f64>::zeros((0, self.dim_r()));
            let atom_position = self.atom_position();
            let unfold_atom = &atom_position.dot(U).map(|x| {
                if (x.fract() - 1.0).abs() < SNAP_TOLERANCE || x.fract().abs() < SNAP_TOLERANCE {
                    0.0
                } else if x.fract() < 0.0 {
                    x.fract() + 1.0
                } else {
                    x.fract()
                }
            });
            let mut unit_atom_orbitals = Vec::<Vec<usize>>::new();
            let mut unit_atom_types = Vec::new();
            for (atom_index, folded_atom) in unfold_atom.outer_iter().enumerate() {
                let orbitals = self.atoms[atom_index]
                    .orbitals()
                    .iter()
                    .map(|orbital| orbital.index())
                    .collect::<Vec<_>>();
                let representative = unit_atom
                    .outer_iter()
                    .enumerate()
                    .filter(|(candidate_index, candidate)| {
                        periodic_distance(folded_atom, *candidate)
                            < REPRESENTATIVE_POSITION_TOLERANCE
                            && unit_atom_types[*candidate_index]
                                == self.atoms[atom_index].atom_type()
                    })
                    .find_map(|(candidate_index, _)| {
                        match_periodic_orbitals(
                            &orbitals,
                            &unit_atom_orbitals[candidate_index],
                            unfold_orb,
                            &unit_orb,
                            &self.orb_projection,
                            &unit_orb_projection,
                        )
                        .map(|mapping| (candidate_index, mapping))
                    });
                if let Some((_representative, mapping)) = representative {
                    for (&orbital, unit_orbital) in orbitals.iter().zip(mapping) {
                        match_orb_list[orbital] = unit_orbital;
                    }
                } else {
                    unit_atom.push_row(folded_atom)?;
                    unit_atom_types.push(self.atoms[atom_index].atom_type());
                    let mut representative_orbitals =
                        Vec::with_capacity(self.atoms[atom_index].norb());
                    for &orbital in self.atoms[atom_index].orbitals() {
                        unit_orb.push_row(unfold_orb.row(orbital.index()))?;
                        unit_orb_projection.push(self.orb_projection[orbital.index()]);
                        let unit_orbital = unit_orb.nrows() - 1;
                        match_orb_list[orbital.index()] = unit_orbital;
                        representative_orbitals.push(unit_orbital);
                    }
                    unit_atom_orbitals.push(representative_orbitals);
                }
            }
            if unit_atom.nrows() != self.natom() / cell_count
                || unit_orb.nrows() != self.norb() / cell_count
            {
                return Err(TbError::InvalidAtomConfiguration);
            }
        }
        // Orthogonal spin channels are distinct primitive states: sum copy
        // amplitudes within each channel, then sum their squared magnitudes.
        let primitive_norb = unit_orb.nrows();
        if SPIN {
            let down = match_orb_list.mapv(|orbital| orbital + primitive_norb);
            match_orb_list.append(Axis(0), down.view())?;
        }
        let primitive_nsta = if SPIN {
            2 * primitive_norb
        } else {
            primitive_norb
        };
        let mut weight = Array2::<Complex<f64>>::zeros((nk, self.nsta()));
        for k0 in 0..nk {
            let phase = &self.orb.dot(&fold_k.row(k0)) - &self.orb.dot(U).dot(&kvec.row(k0));
            weight
                .row_mut(k0)
                .assign(&(-2.0 * PI * phase).mapv(|x| Complex::new(0.0, x).exp()));
        }
        let mut B = Array3::<f64>::zeros((nk, E_n, primitive_nsta));
        let jobs = Zip::from(B.outer_iter_mut())
            .and(G.outer_iter())
            .and(weight.outer_iter())
            .and(evec.outer_iter());
        let project = |mut b: ArrayViewMut2<'_, f64>,
                       g: ArrayView2<'_, f64>,
                       w: ArrayView1<'_, Complex<f64>>,
                       vec: ArrayView2<'_, Complex<f64>>| {
            for (i0, mut b0) in b.axis_iter_mut(Axis(1)).enumerate() {
                let mut amplitude = Array1::<Complex<f64>>::zeros(self.nsta());
                for (state, &representative) in match_orb_list.iter().enumerate() {
                    if representative == i0 {
                        amplitude += &(w[state] * &vec.column(state));
                    }
                }
                b0.assign(&g.dot(&amplitude.mapv(|x| x.norm_sqr())));
            }
        };
        if crate::query::PARALLEL_LINALG {
            jobs.par_for_each(project);
        } else {
            jobs.for_each(project);
        }
        let A0 = B.sum_axis(Axis(2));
        if A0.iter().any(|x| !x.is_finite()) {
            return Err(TbError::Other("nonfinite unfolded spectral weight".into()));
        }
        Ok(A0.reversed_axes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Atom, AtomType, OrbitalId};
    use crate::{Kpath, draw_heatmap, plot};

    use num_complex::Complex;

    use std::time::Instant;

    #[test]
    fn spinor_unfolding_sums_orthogonal_channel_probabilities() {
        // Analytic eigenvectors of m sigma_x are (up +/- down)/sqrt(2).
        // Each branch has copy weight 2, not the old coherent-spin weights
        // 4 and 0 at k=0. A sigma_z control has identical energies and trace.
        let m = 0.37;
        let eta = 0.08;
        let energies = [-0.8, -0.4, 0.0, 0.4, 0.8];
        let samples = [0.0, 0.125, 0.25];
        let u = array![[2.0]];
        let mut reference = None;
        for spin in [crate::SpinDirection::X, crate::SpinDirection::Z] {
            let mut primitive =
                Model::<true, 1>::from_state_centres(array![[1.0]], array![[0.1], [0.7]], None)
                    .unwrap();
            primitive.set_onsite(&array![m], spin).unwrap();
            primitive.add_hop(-0.2, 0, 0, &array![1], None).unwrap();
            let supercell = primitive.make_supercell(&u).unwrap();
            let path = primitive
                .kpath(&array![[0.0], [0.25]], samples.len())
                .unwrap();
            let grid = EnergyGrid::new(-0.8, 0.8, energies.len()).unwrap();
            let spectrum = supercell.unfold(&u, &path, &grid, eta, 1e-8).unwrap();
            for (ik, &k) in samples.iter().enumerate() {
                let centre = -0.4 * (2.0 * PI * k).cos();
                for (ie, &energy) in energies.iter().enumerate() {
                    let expected = [-m, m]
                        .iter()
                        .map(|offset| {
                            2.0 * eta / (PI * ((energy - centre - offset).powi(2) + eta * eta))
                        })
                        .sum::<f64>();
                    assert!((spectrum[[ie, ik]] - expected).abs() < 1e-10 * (1.0 + expected));
                }
            }
            if let Some(previous) = reference {
                let previous: Array2<f64> = previous;
                assert!((&spectrum - &previous).iter().all(|x| x.abs() < 1e-10));
            }
            reference = Some(spectrum);
        }
    }

    #[test]
    fn unfolding_matches_both_centres_of_each_paired_slot() {
        for with_atoms in [false, true] {
            let primitive = Model::<true, 1>::from_state_centres(
                array![[1.0]],
                array![[0.1], [0.1], [0.2], [0.3]],
                with_atoms.then(|| {
                    vec![Atom::with_orbitals(
                        array![0.2],
                        AtomType::C,
                        [OrbitalId::new(0), OrbitalId::new(1)],
                    )]
                }),
            )
            .unwrap();
            let u = array![[2.0]];
            let mut supercell = primitive.make_supercell(&u).unwrap();
            let path = primitive.kpath(&array![[0.0], [0.25]], 2).unwrap();
            let energy = EnergyGrid::new(-1.0, 1.0, 2).unwrap();
            assert!(supercell.unfold(&u, &path, &energy, 0.1, 1e-8).is_ok());
            // A down-only mismatch must not be hidden by identical up rows.
            let down = supercell.norb();
            supercell.orb[[down, 0]] += 0.02;
            assert!(matches!(
                supercell.unfold(&u, &path, &energy, 0.1, 1e-8),
                Err(TbError::InvalidAtomConfiguration)
            ));
        }
    }

    #[test]
    fn unfold_uses_primitive_metric_and_preserves_short_path_nodes() {
        let mut primitive =
            Model::<false, 2>::new(array![[2.0, 0.0], [1.0, 1.0]], array![[0.0, 0.0]], None)
                .unwrap();
        primitive.set_onsite(&array![0.11], None).unwrap();
        primitive.set_hop(0.37, 0, 0, &array![1, 0], None).unwrap();
        primitive.set_hop(-0.19, 0, 0, &array![0, 1], None).unwrap();
        let u = array![[2.0, 1.0], [0.0, 1.0]];
        let supercell = primitive.make_supercell(&u).unwrap();
        let path = array![[0.1, 0.1], [0.1001, 0.1], [0.5, 0.1], [0.5, 0.4]];

        // The primitive reciprocal metric is [[1/2, -1/2], [-1/2, 1]].
        // The cumulative lengths are 0, 0.0001/sqrt(2), 0.4/sqrt(2),
        // and 0.4/sqrt(2) + 0.3. With nine samples, rounding and reserving
        // every segment gives node indices [0, 1, 4, 8]. Flooring instead
        // gives [0, 0, 3, 8]; using the supercell metric gives [0, 1, 2, 8].
        // This grid is deliberately independent of kpath/interpolate_k_path.
        let samples = [
            [0.1, 0.1],
            [0.1001, 0.1],
            [0.2334, 0.1],
            [0.3667, 0.1],
            [0.5, 0.1],
            [0.5, 0.175],
            [0.5, 0.25],
            [0.5, 0.325],
            [0.5, 0.4],
        ];
        let energies = [-0.9, -0.4, 0.1, 0.6, 1.1];
        let eta = 0.08;
        let grid = EnergyGrid::new(-0.9, 1.1, energies.len()).unwrap();
        let primitive_path = primitive.kpath(&path, samples.len()).unwrap();
        let supercell_path = supercell.kpath(&path, samples.len()).unwrap();
        assert_ne!(primitive_path.points, supercell_path.points);
        let spectrum = supercell
            .unfold(&u, &supercell_path, &grid, eta, 1e-8)
            .unwrap();
        let reference = supercell
            .unfold(&u, &primitive_path, &grid, eta, 1e-8)
            .unwrap();
        assert!((&spectrum - &reference).iter().all(|x| x.abs() < 1e-10));
        assert_eq!(spectrum.dim(), (energies.len(), samples.len()));
        for (ik, &[kx, ky]) in samples.iter().enumerate() {
            let band = 0.11 + 0.74 * (2.0 * PI * kx).cos() - 0.38 * (2.0 * PI * ky).cos();
            for (ie, &energy) in energies.iter().enumerate() {
                // The existing unfolding convention sums the amplitudes of
                // two equivalent copies without dividing their weight by two.
                let expected = 2.0 * eta / (PI * ((energy - band).powi(2) + eta * eta));
                let actual = spectrum[[ie, ik]];
                assert!(
                    (actual - expected).abs() < 1e-10 * (1.0 + expected.abs()),
                    "sample {ik}, energy {energy}: expected {expected}, got {actual}"
                );
            }
        }
    }

    #[test]
    fn unfold_matches_the_primitive_sample_at_a_half_interval_tie() -> Result<()> {
        let mut cell = Model::<false, 2>::new(Array2::eye(2) * 0.7, array![[0., 0.]], None)?;
        cell.add_hop(1., 0, 0, &array![1, 0], None)?;
        let u = array![[5., 0.], [0., 1.]];
        let supercell = cell.make_supercell(&u)?;
        let path = cell.kpath(&array![[0., 0.], [0.5, 0.], [0.5, 0.5]], 4)?;
        assert_eq!(path.points[[1, 0]], 0.25);
        // At kx=1/4 the primitive band is at zero, not -2 as it would be
        // if rounding assigned the middle node to row 1 instead of row 2.
        let eta = 0.01;
        let weight = supercell.unfold(&u, &path, &EnergyGrid::new(-2., 2., 3)?, eta, 1e-8)?;
        assert!((weight[[1, 1]] * PI * eta - 5.).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn skew_supercell_preserves_the_primitive_metric_at_a_tie() -> Result<()> {
        let mut cell =
            Model::<false, 2>::new(array![[2.05, 2.05], [-32.8, 32.8]], array![[0., 0.]], None)?;
        cell.add_hop(1., 0, 0, &array![0, 1], None)?;
        let u = array![[1., 4.], [0., 2.]];
        let supercell = cell.make_supercell(&u)?;
        let path = cell.kpath(&array![[0., 0.], [0.03125, 0.], [0.03125, 0.5]], 4)?;
        assert_eq!(path.points[[2, 1]], 0.);
        let eta = 0.01;
        let weight = supercell.unfold(&u, &path, &EnergyGrid::new(-2., 2., 3)?, eta, 1e-8)?;
        // The y-hopping peaks at +2 eV, not at the 0 eV of ky=1/4.
        assert!((weight[[2, 2]] * PI * eta - 2.).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn unfold_rejects_invalid_path_coordinates_and_sampling() {
        let primitive =
            Model::<false, 2>::new(array![[2.0, 0.0], [1.0, 1.0]], array![[0.0, 0.0]], None)
                .unwrap();
        let u = array![[2.0, 1.0], [0.0, 1.0]];
        let supercell = primitive.make_supercell(&u).unwrap();
        for columns in [0, 1, 3] {
            let result = primitive.kpath(&Array2::zeros((2, columns)), 4);
            assert!(matches!(
                result,
                Err(TbError::PathLengthMismatch { expected: 2, actual }) if actual == columns
            ));
        }
        for path in [
            Array2::zeros((0, 2)),
            array![[0.0, 0.0]],
            array![[0.0, 0.0], [0.0, 0.0], [0.5, 0.0]],
            array![[0.0, 0.0], [0.5, 0.0], [0.5, 0.0]],
            array![[0.0, 0.0], [f64::NAN, 0.0]],
            array![[0.0, 0.0], [0.5, f64::INFINITY]],
            array![[0.0, 0.0], [f64::NEG_INFINITY, 0.0]],
        ] {
            let result = primitive.kpath(&path, 4);
            assert!(
                matches!(result, Err(TbError::Other(_))),
                "expected path validation before diagonalization, got {result:?} for {path:?}"
            );
        }
        let path = array![[0.0, 0.0], [0.2, 0.0], [0.5, 0.0]];
        for nk in [0, 1, 2] {
            let result = primitive.kpath(&path, nk);
            assert!(
                matches!(result, Err(TbError::Other(_))),
                "expected sampling validation before diagonalization, got {result:?} for nk={nk}"
            );
        }
        let energy = EnergyGrid::new(-1.0, 1.0, 2).unwrap();
        let mut sampled = primitive.kpath(&path, 4).unwrap();
        sampled.points[[1, 0]] = f64::NAN;
        assert!(supercell.unfold(&u, &sampled, &energy, 0.08, 1e-8).is_err());
        sampled.points = Array2::zeros((2, 2));
        assert!(supercell.unfold(&u, &sampled, &energy, 0.08, 1e-8).is_err());
        let wrong_dim = interpolate_k_path(&array![[1.]], 1, &array![[0.], [0.5]], 3).unwrap();
        assert!(matches!(
            supercell.unfold(&u, &wrong_dim, &energy, 0.08, 1e-8),
            Err(TbError::PathLengthMismatch {
                expected: 2,
                actual: 1
            })
        ));
    }

    #[test]
    fn unfold_requires_integer_translations_even_for_integer_determinant() -> Result<()> {
        let mut cell = Model::<false, 2>::new(Array2::eye(2), array![[0., 0.]], None)?;
        cell.add_hop(1., 0, 0, &array![1, 0], None)?;
        let u = array![[1., 0.], [0., 2.]];
        let supercell = cell.make_supercell(&u)?;
        let path = cell.kpath(&array![[0., 0.], [0., 1.]], 3)?;
        let energy = EnergyGrid::new(-2., 2., 2)?;
        let spectrum = |matrix: &Array2<f64>| supercell.unfold(matrix, &path, &energy, 0.1, 1e-8);
        assert!(matches!(
            spectrum(&array![[1., 0.5], [0., 2.]]),
            Err(TbError::InvalidSupercellMatrix)
        ));
        assert_eq!(spectrum(&array![[1., 1e-10], [0., 2.]])?, spectrum(&u)?);
        Ok(())
    }

    #[test]
    fn unfold_rejects_bad_transform_broadening_and_determinant_tolerance() {
        let primitive = Model::<false, 1>::new(array![[1.]], array![[0.]], None).unwrap();
        let u = array![[2.]];
        let supercell = primitive.make_supercell(&u).unwrap();
        let path = primitive.kpath(&array![[0.], [0.5]], 3).unwrap();
        let grid = EnergyGrid::new(-1.0, 1.0, 2).unwrap();
        for matrix in [
            Array2::eye(2),
            array![[1., 2.]],
            array![[0.]],
            array![[1.]],
            array![[2.1]],
        ] {
            assert!(supercell.unfold(&matrix, &path, &grid, 0.1, 1e-8).is_err());
        }
        for eta in [0.0, -0.1, f64::NAN, f64::INFINITY] {
            assert!(supercell.unfold(&u, &path, &grid, eta, 1e-8).is_err());
        }
        for precision in [-0.1, f64::NAN, f64::INFINITY] {
            assert!(supercell.unfold(&u, &path, &grid, 0.1, precision).is_err());
        }
    }

    #[test]
    fn periodic_orbital_matcher_finds_a_complete_non_greedy_assignment() {
        // Orbital 0 can use either representative, while orbital 1 can use
        // only representative 0. The complete matcher must reserve 0 for the
        // constrained orbital instead of duplicating or dropping a match.
        let folded = array![[0.75e-8], [0.0]];
        let representatives = array![[0.0], [1.5e-8]];
        let projections = [OrbProj::s, OrbProj::s];
        let mapping = match_periodic_orbitals(
            &[0, 1],
            &[0, 1],
            &folded,
            &representatives,
            &projections,
            &projections,
        )
        .unwrap();
        assert_eq!(mapping, vec![1, 0]);
    }

    #[test]
    fn unfold_rejects_nan_determinant() {
        // Regression: a NaN determinant used to pass both arithmetic guards
        // (NaN <= 1.0 is false, (NaN - 0).abs() > prec is false), then
        // NaN.round() as usize saturated to 0 and `norb % 0` panicked.
        let model = Model::<false, 2>::new(Array2::eye(2), array![[0.0, 0.0]], None).unwrap();
        let result = model.unfold(
            &array![[f64::NAN, 0.0], [0.0, 1.0]],
            &model.kpath(&array![[0.0, 0.0], [0.5, 0.0]], 2).unwrap(),
            &EnergyGrid::new(-1.0, 1.0, 2).unwrap(),
            1e-2,
            1e-3,
        );
        assert!(matches!(result, Err(TbError::InvalidSupercellDet { .. })));
    }

    #[test]
    fn unfold_distinguishes_close_primitive_orbitals() {
        // Regression: with the historical 5e-2 representative tolerance,
        // primitive orbitals at 0.0 and 0.03 both matched the (0,0)
        // representative, unit_orb got 1 row instead of norb/cell_count = 2,
        // and unfold returned Err(InvalidAtomConfiguration) for a valid model.
        let model =
            Model::<false, 2>::new(Array2::eye(2), array![[0.0, 0.0], [0.03, 0.0]], None).unwrap();
        let supercell = model
            .make_supercell(&array![[2.0, 0.0], [0.0, 1.0]])
            .unwrap();
        let result = supercell.unfold(
            &array![[2.0, 0.0], [0.0, 1.0]],
            &model.kpath(&array![[0.0, 0.0], [0.5, 0.0]], 2).unwrap(),
            &EnergyGrid::new(-1.0, 1.0, 2).unwrap(),
            1e-2,
            1e-3,
        );
        assert!(result.is_ok(), "unfold failed: {:?}", result.err());
    }

    #[test]
    fn unfold_rejects_nondivisible_orbital_count() {
        let model = Model::<false, 2>::new(
            Array2::eye(2),
            array![[0.0, 0.0], [0.2, 0.0], [0.4, 0.0]],
            None,
        )
        .unwrap();
        let result = model.unfold(
            &array![[2.0, 0.0], [0.0, 1.0]],
            &model.kpath(&array![[0.0, 0.0], [0.5, 0.0]], 2).unwrap(),
            &EnergyGrid::new(-1.0, 1.0, 2).unwrap(),
            1e-2,
            1e-3,
        );
        assert!(matches!(result, Err(TbError::InvalidAtomConfiguration)));
    }

    #[test]
    fn unfold_matches_noncontiguous_orbitals_with_their_own_projections() {
        // Primitive representatives are created in Atom orbital-list order,
        // not global OrbitalId order. Their projection must therefore be
        // stored alongside unit_orb instead of indexing the original list by
        // the representative's local row number.
        let atoms = vec![
            Atom::with_orbitals(
                array![0.0, 0.0],
                AtomType::C,
                [OrbitalId::new(2), OrbitalId::new(0)],
            ),
            Atom::with_orbitals(
                array![0.5, 0.0],
                AtomType::C,
                [OrbitalId::new(3), OrbitalId::new(1)],
            ),
        ];
        let mut model = Model::<false, 2>::new(
            array![[2.0, 0.0], [0.0, 1.0]],
            array![[0.02, 0.0], [0.52, 0.0], [0.0, 0.0], [0.5, 0.0]],
            Some(atoms),
        )
        .unwrap();
        model.orb_projection = vec![OrbProj::py, OrbProj::py, OrbProj::px, OrbProj::px];

        let result = model.unfold(
            &array![[2.0, 0.0], [0.0, 1.0]],
            &model.kpath(&array![[0.0, 0.0], [0.5, 0.0]], 2).unwrap(),
            &EnergyGrid::new(-1.0, 1.0, 2).unwrap(),
            1e-2,
            1e-8,
        );
        assert!(result.is_ok(), "unfold failed: {:?}", result.err());
    }

    #[test]
    fn unfold_rejects_an_orbital_copy_outside_matching_tolerance() {
        // Sharing an atom type and projection is insufficient: the folded
        // orbital must also be at the same periodic position. The old nearest
        // candidate code silently accepted this 0.08 mismatch.
        let atoms = vec![
            Atom::with_orbitals(array![0.0, 0.0], AtomType::C, [OrbitalId::new(0)]),
            Atom::with_orbitals(array![0.5, 0.0], AtomType::C, [OrbitalId::new(1)]),
        ];
        let model = Model::<false, 2>::new(
            array![[2.0, 0.0], [0.0, 1.0]],
            array![[0.0, 0.0], [0.54, 0.0]],
            Some(atoms),
        )
        .unwrap();

        let result = model.unfold(
            &array![[2.0, 0.0], [0.0, 1.0]],
            &model.kpath(&array![[0.0, 0.0], [0.5, 0.0]], 2).unwrap(),
            &EnergyGrid::new(-1.0, 1.0, 2).unwrap(),
            1e-2,
            1e-8,
        );
        assert!(matches!(result, Err(TbError::InvalidAtomConfiguration)));
    }

    #[test]
    fn unfold_test() {
        use std::fs::create_dir_all;
        let li: Complex<f64> = 1.0 * Complex::i();
        let t1 = 1.0 + 0.0 * li;
        let _t2 = 0.1 + 0.0 * li;
        let _norb: usize = 2;
        let lat = arr2(&[[3.0_f64.sqrt(), -1.0], [3.0_f64.sqrt(), 1.0]]);
        let orb = arr2(&[[0., 0.], [1.0 / 3.0, 0.0], [0.0, 1.0 / 3.0]]);
        let mut model = Model::<true, 2>::new(lat, orb, None).unwrap();
        //最近邻hopping
        model.add_hop(t1, 0, 1, &array![0, 0], None).unwrap();
        model.add_hop(t1, 2, 0, &array![0, 0], None).unwrap();
        model.add_hop(t1, 1, 2, &array![0, 0], None).unwrap();
        model.add_hop(t1, 0, 2, &array![0, -1], None).unwrap();
        model.add_hop(t1, 0, 1, &array![-1, 0], None).unwrap();
        model.add_hop(t1, 2, 1, &array![-1, 1], None).unwrap();

        let nk: usize = 301;
        let path = array![[0.0, 0.0], [2.0 / 3.0, 1.0 / 3.0], [0.5, 0.], [0.0, 0.0]];
        let label = vec!["G", "K", "M", "G"];
        let primitive_path = model.kpath(&path, nk).unwrap();
        let energy = EnergyGrid::new(-3.0, 5.0, nk).unwrap();
        let U = array![[2.0, 0.0], [0.0, 2.0]];

        let start = Instant::now(); // 开始计时
        let super_model = model.make_supercell(&U).unwrap();
        let end = Instant::now(); // 结束计时
        let duration = end.duration_since(start); // 计算执行时间
        println!("make_supercell took {} seconds", duration.as_secs_f64()); // 输出执行时间
        let A = super_model
            .unfold(&U, &primitive_path, &energy, 1e-2, 1e-3)
            .unwrap();
        let name = "target/test-output/unfold_test";
        create_dir_all(name).unwrap();
        draw_heatmap(&A.reversed_axes(), &format!("{name}/unfold_band.pdf")).unwrap();
        let super_path = super_model.kpath(&path, nk).unwrap();
        let bands = super_model.energies(on(&super_path).parallel()).unwrap();
        plot::bands(&super_path, &bands, &label, name).unwrap();
    }
}
