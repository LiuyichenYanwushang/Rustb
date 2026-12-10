//! Supercell construction and slab/dot cutting for [`Magnon`].
//!
//! Mirrors [`Model::make_supercell`](crate::Model::make_supercell) and
//! [`CutModel`] on the electronic side, transforming exchange tensors,
//! site spins/axes, optional crystal atom metadata, and optional single-Q
//! spiral orders consistently.

use super::physics::rotation_about;
use super::{Magnon, SPIN_COMPONENTS, SpiralOrder};
use crate::atom_struct::Atom;
use crate::cut::{CutModel, position_is_inside_shape};
use crate::error::{Result, TbError};
use crate::model::supercell::{
    checked_integer_adjugate, checked_integer_determinant, checked_integer_row_product,
    row_coset_key, row_coset_representatives, supercell_lattice_vector,
};
use ndarray::{Array1, Array2, Array3, Axis, s};
use std::collections::HashMap;

fn rotate_vec3(axis: &[f64; 3], turns: f64, vec: [f64; 3]) -> [f64; 3] {
    let Some((rot, _)) = rotation_about(axis, turns) else {
        return vec;
    };
    let mut out = [0.0f64; 3];
    for a in 0..3 {
        out[a] = rot[a][0] * vec[0] + rot[a][1] * vec[1] + rot[a][2] * vec[2];
    }
    let norm = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2]).sqrt();
    if norm > 0.0 && norm.is_finite() {
        for x in &mut out {
            *x /= norm;
        }
    }
    out
}

fn rotate_moment_by_spiral<const DIM: usize>(
    spiral: Option<&SpiralOrder<DIM>>,
    shift: &[isize],
    moment: [f64; 3],
) -> [f64; 3] {
    let Some(spiral) = spiral else {
        return moment;
    };
    let turns: f64 = (0..DIM).map(|d| shift[d] as f64 * spiral.q[d]).sum();
    let rot_axis = [
        spiral.rotation_axis[0],
        spiral.rotation_axis[1],
        spiral.rotation_axis[2],
    ];
    rotate_vec3(&rot_axis, turns, moment)
}

fn ensure_r_pair(
    new_r: Vec<isize>,
    r_list: &mut Vec<Vec<isize>>,
    r_map: &mut HashMap<Vec<isize>, usize>,
    blocks: &mut Vec<Array2<f64>>,
    new_nsta: usize,
) -> Result<usize> {
    if let Some(&idx) = r_map.get(&new_r) {
        return Ok(idx);
    }
    let neg_r: Vec<isize> = new_r
        .iter()
        .map(|&v| v.checked_neg().ok_or(TbError::InvalidSupercellMatrix))
        .collect::<Result<Vec<_>>>()?;
    let idx = r_list.len();
    r_list.push(new_r.clone());
    r_map.insert(new_r.clone(), idx);
    blocks.push(Array2::zeros((new_nsta, new_nsta)));
    if neg_r != new_r && !r_map.contains_key(&neg_r) {
        let neg_idx = r_list.len();
        r_list.push(neg_r.clone());
        r_map.insert(neg_r, neg_idx);
        blocks.push(Array2::zeros((new_nsta, new_nsta)));
    }
    Ok(idx)
}

fn normalize_spiral_q<const DIM: usize>(
    q_raw: Array1<f64>,
    rotation_axis: Array1<f64>,
    ham_r: &Array2<isize>,
) -> Option<SpiralOrder<DIM>> {
    let mut q = Array1::<f64>::zeros(DIM);
    let mut nonzero = false;
    for d in 0..DIM {
        let frac = q_raw[d] - q_raw[d].round();
        let max_r = ham_r
            .column(d)
            .iter()
            .map(|r| r.unsigned_abs() as f64)
            .fold(1.0_f64, f64::max);
        // Only simplify a propagation component to 0 when its induced rotation
        // across the entire stored translation support is negligible.
        if frac != 0.0 && frac.abs() * max_r > 1e-12 {
            q[d] = frac;
            nonzero = true;
        }
    }
    if nonzero {
        Some(SpiralOrder { q, rotation_axis })
    } else {
        None
    }
}

fn canonicalize_positions<const DIM: usize>(
    magnon: &Magnon<DIM>,
) -> Result<(Array2<f64>, Array2<f64>, Vec<Vec<isize>>, Vec<Vec<isize>>)> {
    let mut norm_atoms = magnon.atom_position();
    let mut atom_shifts = vec![vec![0isize; DIM]; magnon.natom()];
    for atom_i in 0..magnon.natom() {
        for axis in 0..DIM {
            let shift = norm_atoms[[atom_i, axis]].floor();
            if !shift.is_finite() || shift < isize::MIN as f64 || shift > isize::MAX as f64 {
                return Err(TbError::InvalidSupercellMatrix);
            }
            atom_shifts[atom_i][axis] = shift as isize;
            norm_atoms[[atom_i, axis]] -= shift;
        }
    }
    let mut norm_orb = magnon.orb.clone();
    let mut site_shifts = vec![vec![0isize; DIM]; magnon.nspin()];
    for site in 0..magnon.nspin() {
        for axis in 0..DIM {
            let shift = if magnon.has_atoms() {
                let atom_idx = magnon.atom_of_site[site];
                (norm_orb[[site, axis]] - norm_atoms[[atom_idx, axis]]).round()
            } else {
                norm_orb[[site, axis]].floor()
            };
            if !shift.is_finite() || shift < isize::MIN as f64 || shift > isize::MAX as f64 {
                return Err(TbError::InvalidSupercellMatrix);
            }
            site_shifts[site][axis] = shift as isize;
            norm_orb[[site, axis]] -= shift;
        }
    }
    Ok((norm_atoms, norm_orb, atom_shifts, site_shifts))
}

impl<const DIM: usize> Magnon<DIM> {
    /// Build a supercell by applying an integer transformation matrix `U`,
    /// mirroring [`Model::make_supercell`](crate::Model::make_supercell).
    ///
    /// The new lattice vectors are $L' = U L$ with $\det(U) > 0$. If the model
    /// carries a single-Q [`SpiralOrder`], each supercell copy's moment axis is
    /// rotated accordingly and the propagation vector transforms as
    /// $\mathbf Q' = U\mathbf Q \pmod 1$; when the supercell is commensurate
    /// with the spiral ($\mathbf Q' \equiv \mathbf 0$), `spiral` simplifies to
    /// `None`.
    pub fn make_supercell(&self, U: &Array2<f64>) -> Result<Magnon<DIM>> {
        self.validate()?;
        if U.dim() != (DIM, DIM) {
            return Err(TbError::TransformationMatrixDimMismatch {
                expected: DIM,
                actual: U.len_of(Axis(0)),
            });
        }
        if !U.iter().all(|v| v.is_finite()) || U.iter().any(|&v| (v - v.round()).abs() > 1e-8) {
            return Err(TbError::InvalidSupercellMatrix);
        }

        let rounded_u = U.mapv(f64::round);
        let mut integer_u = vec![vec![0isize; DIM]; DIM];
        for r in 0..DIM {
            for c in 0..DIM {
                let value = rounded_u[[r, c]];
                if value < isize::MIN as f64 || value > isize::MAX as f64 {
                    return Err(TbError::InvalidSupercellMatrix);
                }
                integer_u[r][c] = value as isize;
            }
        }
        let determinant =
            checked_integer_determinant(&integer_u).ok_or(TbError::InvalidSupercellMatrix)?;
        if determinant <= 0 {
            return Err(TbError::InvalidSupercellDet {
                det: determinant as f64,
            });
        }
        let cell_count =
            usize::try_from(determinant).map_err(|_| TbError::InvalidSupercellMatrix)?;
        let new_nspin = self
            .nspin()
            .checked_mul(cell_count)
            .ok_or(TbError::InvalidSupercellMatrix)?;
        let new_nsta = new_nspin
            .checked_mul(SPIN_COMPONENTS)
            .ok_or(TbError::InvalidSupercellMatrix)?;

        let adjugate =
            checked_integer_adjugate(&integer_u).ok_or(TbError::InvalidSupercellMatrix)?;
        for r in 0..DIM {
            let product = checked_integer_row_product(&integer_u[r], &adjugate)
                .ok_or(TbError::InvalidSupercellMatrix)?;
            for c in 0..DIM {
                let expected = if r == c { determinant } else { 0 };
                if product[c] != expected {
                    return Err(TbError::InvalidSupercellMatrix);
                }
            }
        }
        let u_inverse = Array2::from_shape_fn((DIM, DIM), |(r, c)| {
            adjugate[r][c] as f64 / determinant as f64
        });
        let cosets = row_coset_representatives(&adjugate, determinant)
            .ok_or(TbError::InvalidSupercellMatrix)?;
        if cosets.len() != cell_count {
            return Err(TbError::InvalidSupercellMatrix);
        }
        let new_lat = rounded_u.dot(&self.lat);
        let (norm_atoms, norm_orb, atom_shifts, site_shifts) = canonicalize_positions(self)?;

        // Map coset key -> coset index 0..cell_count.
        let mut coset_index = HashMap::<Vec<isize>, usize>::with_capacity(cell_count);
        for (idx, rep) in cosets.iter().enumerate() {
            let key = row_coset_key(rep, &adjugate, determinant)
                .ok_or(TbError::InvalidSupercellMatrix)?;
            coset_index.insert(key, idx);
        }

        // Replicate crystal atoms if present.
        let new_natom = self
            .natom()
            .checked_mul(cell_count)
            .ok_or(TbError::InvalidSupercellMatrix)?;
        let mut new_atoms = Vec::with_capacity(new_natom);
        let mut atom_copy_index = vec![vec![0usize; cell_count]; self.natom()];
        if self.has_atoms() {
            for (atom_i, atom) in self.atoms.iter().enumerate() {
                for (c_idx, rep) in cosets.iter().enumerate() {
                    let mut shifted = Array1::<f64>::zeros(DIM);
                    for d in 0..DIM {
                        shifted[d] = norm_atoms[[atom_i, d]] + rep[d] as f64;
                    }
                    let new_pos = shifted.dot(&u_inverse);
                    let mut cloned = Atom::new(new_pos, atom.atom_type());
                    if let Some(mom) = atom.magnetic_moment() {
                        let mag = (mom[0] * mom[0] + mom[1] * mom[1] + mom[2] * mom[2]).sqrt();
                        if mag > 0.0 {
                            let mut total_atom_shift = vec![0isize; DIM];
                            for d in 0..DIM {
                                total_atom_shift[d] = rep[d]
                                    .checked_sub(atom_shifts[atom_i][d])
                                    .ok_or(TbError::InvalidSupercellMatrix)?;
                            }
                            let dir = [mom[0] / mag, mom[1] / mag, mom[2] / mag];
                            let rot_dir = rotate_moment_by_spiral(
                                self.spiral.as_ref(),
                                &total_atom_shift,
                                dir,
                            );
                            cloned.set_magnetic_moment([
                                rot_dir[0] * mag,
                                rot_dir[1] * mag,
                                rot_dir[2] * mag,
                            ])?;
                        } else {
                            cloned.set_magnetic_moment(mom)?;
                        }
                    }
                    atom_copy_index[atom_i][c_idx] = new_atoms.len();
                    new_atoms.push(cloned);
                }
            }
        }

        // Replicate magnetic sites: index = site * cell_count + c_idx.
        let mut new_orb = Array2::<f64>::zeros((new_nspin, DIM));
        let mut new_spin = Array1::<f64>::zeros(new_nspin);
        let mut new_axis = Array2::<f64>::zeros((new_nspin, SPIN_COMPONENTS));
        let mut new_atom_of_site = if self.has_atoms() {
            Vec::with_capacity(new_nspin)
        } else {
            Vec::new()
        };

        for site in 0..self.nspin() {
            let base_axis = [
                self.axis[[site, 0]],
                self.axis[[site, 1]],
                self.axis[[site, 2]],
            ];
            for (c_idx, rep) in cosets.iter().enumerate() {
                let dst = site * cell_count + c_idx;
                let mut shifted = Array1::<f64>::zeros(DIM);
                let mut total_shift = vec![0isize; DIM];
                for d in 0..DIM {
                    shifted[d] = norm_orb[[site, d]] + rep[d] as f64;
                    total_shift[d] = rep[d]
                        .checked_sub(site_shifts[site][d])
                        .ok_or(TbError::InvalidSupercellMatrix)?;
                }
                let new_pos = shifted.dot(&u_inverse);
                new_orb.row_mut(dst).assign(&new_pos);
                new_spin[dst] = self.spin[site];
                let rot_axis =
                    rotate_moment_by_spiral(self.spiral.as_ref(), &total_shift, base_axis);
                for a in 0..SPIN_COMPONENTS {
                    new_axis[[dst, a]] = rot_axis[a];
                }
                if self.has_atoms() {
                    new_atom_of_site.push(atom_copy_index[self.atom_of_site[site]][c_idx]);
                }
            }
        }

        // Map real-space exchange blocks to supercell translations.
        let mut r_list: Vec<Vec<isize>> = vec![vec![0isize; DIM]];
        let mut r_map: HashMap<Vec<isize>, usize> = HashMap::new();
        r_map.insert(vec![0isize; DIM], 0);
        let mut blocks: Vec<Array2<f64>> = vec![Array2::zeros((new_nsta, new_nsta))];

        for i_r in 0..self.nR() {
            for site_i in 0..self.nspin() {
                for site_j in 0..self.nspin() {
                    let row_i = SPIN_COMPONENTS * site_i;
                    let col_j = SPIN_COMPONENTS * site_j;
                    let mut any_nonzero = false;
                    'scan: for a in 0..SPIN_COMPONENTS {
                        for b in 0..SPIN_COMPONENTS {
                            if self.ham[[i_r, row_i + a, col_j + b]] != 0.0 {
                                any_nonzero = true;
                                break 'scan;
                            }
                        }
                    }
                    if !any_nonzero {
                        continue;
                    }
                    for (c_i, rep_i) in cosets.iter().enumerate() {
                        let mut v = vec![0isize; DIM];
                        for d in 0..DIM {
                            let step = self.hamR[[i_r, d]]
                                .checked_add(site_shifts[site_j][d])
                                .and_then(|x| x.checked_sub(site_shifts[site_i][d]))
                                .and_then(|x| x.checked_add(rep_i[d]))
                                .ok_or(TbError::InvalidSupercellMatrix)?;
                            v[d] = step;
                        }
                        let key = row_coset_key(&v, &adjugate, determinant)
                            .ok_or(TbError::InvalidSupercellMatrix)?;
                        let c_j = coset_index[&key];
                        let rep_j = &cosets[c_j];
                        let mut primitive_delta = vec![0isize; DIM];
                        for d in 0..DIM {
                            primitive_delta[d] = v[d]
                                .checked_sub(rep_j[d])
                                .ok_or(TbError::InvalidSupercellMatrix)?;
                        }
                        let new_r =
                            supercell_lattice_vector(&primitive_delta, &adjugate, determinant)?;
                        let target_r =
                            ensure_r_pair(new_r, &mut r_list, &mut r_map, &mut blocks, new_nsta)?;
                        let dst_i = SPIN_COMPONENTS * (site_i * cell_count + c_i);
                        let dst_j = SPIN_COMPONENTS * (site_j * cell_count + c_j);
                        let target = &mut blocks[target_r];
                        for a in 0..SPIN_COMPONENTS {
                            for b in 0..SPIN_COMPONENTS {
                                target[[dst_i + a, dst_j + b]] +=
                                    self.ham[[i_r, row_i + a, col_j + b]];
                            }
                        }
                    }
                }
            }
        }

        let nr = r_list.len();
        let mut new_ham_r = Array2::<isize>::zeros((nr, DIM));
        let mut new_ham = Array3::<f64>::zeros((nr, new_nsta, new_nsta));
        for (idx, r_vec) in r_list.iter().enumerate() {
            for d in 0..DIM {
                new_ham_r[[idx, d]] = r_vec[d];
            }
            new_ham.slice_mut(s![idx, .., ..]).assign(&blocks[idx]);
        }

        let new_spiral = self.spiral.as_ref().and_then(|spiral| {
            let q_new = rounded_u.dot(&spiral.q);
            normalize_spiral_q::<DIM>(q_new, spiral.rotation_axis.clone(), &new_ham_r)
        });

        let result = Magnon::<DIM> {
            lat: new_lat,
            orb: new_orb,
            spin: new_spin,
            axis: new_axis,
            ham: new_ham,
            hamR: new_ham_r,
            spiral: new_spiral,
            atoms: new_atoms,
            atom_of_site: new_atom_of_site,
        };
        result.validate()?;
        Ok(result)
    }

    fn restrict_sites(&self, selected_sites: &[usize], selected_atoms: &[usize]) -> Result<Self> {
        if selected_sites.is_empty() {
            return Err(TbError::InvalidMagnonInvariant {
                invariant: "magnetic_site_count",
                message: "cut_dot selected zero magnetic sites".into(),
            });
        }
        let n_new = selected_sites.len();
        let nsta_new = SPIN_COMPONENTS * n_new;
        let mut new_orb = Array2::<f64>::zeros((n_new, DIM));
        let mut new_spin = Array1::<f64>::zeros(n_new);
        let mut new_axis = Array2::<f64>::zeros((n_new, SPIN_COMPONENTS));
        for (dst, &src) in selected_sites.iter().enumerate() {
            new_orb.row_mut(dst).assign(&self.orb.row(src));
            new_spin[dst] = self.spin[src];
            new_axis.row_mut(dst).assign(&self.axis.row(src));
        }

        let nr = self.nR();
        let mut new_ham = Array3::<f64>::zeros((nr, nsta_new, nsta_new));
        for i_r in 0..nr {
            for (di, &si) in selected_sites.iter().enumerate() {
                for (dj, &sj) in selected_sites.iter().enumerate() {
                    for a in 0..SPIN_COMPONENTS {
                        for b in 0..SPIN_COMPONENTS {
                            new_ham[[i_r, SPIN_COMPONENTS * di + a, SPIN_COMPONENTS * dj + b]] =
                                self.ham[[i_r, SPIN_COMPONENTS * si + a, SPIN_COMPONENTS * sj + b]];
                        }
                    }
                }
            }
        }

        let (new_atoms, new_atom_of_site) = if self.has_atoms() {
            let mut old_to_new = vec![usize::MAX; self.natom()];
            let mut atoms = Vec::with_capacity(selected_atoms.len());
            for (new_idx, &old_idx) in selected_atoms.iter().enumerate() {
                old_to_new[old_idx] = new_idx;
                atoms.push(self.atoms[old_idx].clone());
            }
            let mut mapping = Vec::with_capacity(n_new);
            for &src_site in selected_sites {
                let mapped = old_to_new[self.atom_of_site[src_site]];
                if mapped == usize::MAX {
                    return Err(TbError::InvalidMagnonInvariant {
                        invariant: "atom_site_mapping",
                        message: "selected magnetic site lost its parent atom in cut_dot".into(),
                    });
                }
                mapping.push(mapped);
            }
            (atoms, mapping)
        } else {
            (Vec::new(), Vec::new())
        };

        let result = Self {
            lat: self.lat.clone(),
            orb: new_orb,
            spin: new_spin,
            axis: new_axis,
            ham: new_ham,
            hamR: self.hamR.clone(),
            spiral: self.spiral.clone(),
            atoms: new_atoms,
            atom_of_site: new_atom_of_site,
        };
        result.validate()?;
        Ok(result)
    }
}

impl<const DIM: usize> CutModel for Magnon<DIM> {
    fn cut_piece(&self, num: usize, dir: usize) -> Result<Self> {
        self.validate()?;
        if num < 1 {
            return Err(TbError::InvalidSupercellSize(num));
        }
        if dir >= DIM {
            return Err(TbError::InvalidDirection {
                index: dir,
                dim: DIM,
            });
        }

        let mut new_lat = self.lat.clone();
        for c in 0..DIM {
            new_lat[[dir, c]] *= num as f64;
        }
        let (norm_atoms, norm_orb, atom_shifts, site_shifts) = canonicalize_positions(self)?;
        let n_orig = self.nspin();
        let new_nspin = n_orig
            .checked_mul(num)
            .ok_or(TbError::InvalidSupercellMatrix)?;
        let new_nsta = new_nspin
            .checked_mul(SPIN_COMPONENTS)
            .ok_or(TbError::InvalidSupercellMatrix)?;

        let new_natom = self
            .natom()
            .checked_mul(num)
            .ok_or(TbError::InvalidSupercellMatrix)?;
        let mut new_atoms = Vec::with_capacity(new_natom);
        let mut atom_copy = vec![vec![0usize; num]; self.natom()];
        if self.has_atoms() {
            for layer in 0..num {
                let layer_i =
                    isize::try_from(layer).map_err(|_| TbError::InvalidSupercellMatrix)?;
                for (atom_i, atom) in self.atoms.iter().enumerate() {
                    let mut pos = norm_atoms.row(atom_i).to_owned();
                    pos[dir] = (pos[dir] + layer as f64) / num as f64;
                    let mut cloned = Atom::new(pos, atom.atom_type());
                    if let Some(mom) = atom.magnetic_moment() {
                        let mag = (mom[0] * mom[0] + mom[1] * mom[1] + mom[2] * mom[2]).sqrt();
                        if mag > 0.0 {
                            let mut shift = vec![0isize; DIM];
                            for d in 0..DIM {
                                let base_layer = if d == dir { layer_i } else { 0 };
                                shift[d] = base_layer
                                    .checked_sub(atom_shifts[atom_i][d])
                                    .ok_or(TbError::InvalidSupercellMatrix)?;
                            }
                            let d_vec = [mom[0] / mag, mom[1] / mag, mom[2] / mag];
                            let rot = rotate_moment_by_spiral(self.spiral.as_ref(), &shift, d_vec);
                            cloned.set_magnetic_moment([
                                rot[0] * mag,
                                rot[1] * mag,
                                rot[2] * mag,
                            ])?;
                        } else {
                            cloned.set_magnetic_moment(mom)?;
                        }
                    }
                    atom_copy[atom_i][layer] = new_atoms.len();
                    new_atoms.push(cloned);
                }
            }
        }

        let mut new_orb = Array2::<f64>::zeros((new_nspin, DIM));
        let mut new_spin = Array1::<f64>::zeros(new_nspin);
        let mut new_axis = Array2::<f64>::zeros((new_nspin, SPIN_COMPONENTS));
        let mut new_atom_of_site = if self.has_atoms() {
            Vec::with_capacity(new_nspin)
        } else {
            Vec::new()
        };

        for layer in 0..num {
            let layer_i = isize::try_from(layer).map_err(|_| TbError::InvalidSupercellMatrix)?;
            for site in 0..n_orig {
                let dst = layer * n_orig + site;
                let mut pos = norm_orb.row(site).to_owned();
                pos[dir] = (pos[dir] + layer as f64) / num as f64;
                new_orb.row_mut(dst).assign(&pos);
                new_spin[dst] = self.spin[site];
                let mut total_shift = vec![0isize; DIM];
                for d in 0..DIM {
                    let base_layer = if d == dir { layer_i } else { 0 };
                    total_shift[d] = base_layer
                        .checked_sub(site_shifts[site][d])
                        .ok_or(TbError::InvalidSupercellMatrix)?;
                }
                let base = [
                    self.axis[[site, 0]],
                    self.axis[[site, 1]],
                    self.axis[[site, 2]],
                ];
                let rot = rotate_moment_by_spiral(self.spiral.as_ref(), &total_shift, base);
                for a in 0..SPIN_COMPONENTS {
                    new_axis[[dst, a]] = rot[a];
                }
                if self.has_atoms() {
                    new_atom_of_site.push(atom_copy[self.atom_of_site[site]][layer]);
                }
            }
        }

        let mut r_list: Vec<Vec<isize>> = vec![vec![0isize; DIM]];
        let mut r_map: HashMap<Vec<isize>, usize> = HashMap::new();
        r_map.insert(vec![0isize; DIM], 0);
        let mut blocks: Vec<Array2<f64>> = vec![Array2::zeros((new_nsta, new_nsta))];

        for i_r in 0..self.nR() {
            for site_i in 0..n_orig {
                for site_j in 0..n_orig {
                    let row_i = SPIN_COMPONENTS * site_i;
                    let col_j = SPIN_COMPONENTS * site_j;
                    let mut any_nonzero = false;
                    'scan: for a in 0..SPIN_COMPONENTS {
                        for b in 0..SPIN_COMPONENTS {
                            if self.ham[[i_r, row_i + a, col_j + b]] != 0.0 {
                                any_nonzero = true;
                                break 'scan;
                            }
                        }
                    }
                    if !any_nonzero {
                        continue;
                    }
                    let delta_dir = self.hamR[[i_r, dir]]
                        .checked_add(site_shifts[site_j][dir])
                        .and_then(|x| x.checked_sub(site_shifts[site_i][dir]))
                        .ok_or(TbError::InvalidSupercellMatrix)?;
                    let mut new_r = vec![0isize; DIM];
                    for d in 0..DIM {
                        if d != dir {
                            new_r[d] = self.hamR[[i_r, d]]
                                .checked_add(site_shifts[site_j][d])
                                .and_then(|x| x.checked_sub(site_shifts[site_i][d]))
                                .ok_or(TbError::InvalidSupercellMatrix)?;
                        }
                    }
                    let num_i =
                        isize::try_from(num).map_err(|_| TbError::InvalidSupercellMatrix)?;
                    for layer_i in 0..num {
                        let layer_i_isize = isize::try_from(layer_i)
                            .map_err(|_| TbError::InvalidSupercellMatrix)?;
                        let layer_j = layer_i_isize
                            .checked_add(delta_dir)
                            .ok_or(TbError::InvalidSupercellMatrix)?;
                        if layer_j < 0 || layer_j >= num_i {
                            continue;
                        }
                        let layer_j = layer_j as usize;
                        let target_r = ensure_r_pair(
                            new_r.clone(),
                            &mut r_list,
                            &mut r_map,
                            &mut blocks,
                            new_nsta,
                        )?;
                        let dst_i = SPIN_COMPONENTS * (layer_i * n_orig + site_i);
                        let dst_j = SPIN_COMPONENTS * (layer_j * n_orig + site_j);
                        let target = &mut blocks[target_r];
                        for a in 0..SPIN_COMPONENTS {
                            for b in 0..SPIN_COMPONENTS {
                                target[[dst_i + a, dst_j + b]] +=
                                    self.ham[[i_r, row_i + a, col_j + b]];
                            }
                        }
                    }
                }
            }
        }

        let nr = r_list.len();
        let mut new_ham_r = Array2::<isize>::zeros((nr, DIM));
        let mut new_ham = Array3::<f64>::zeros((nr, new_nsta, new_nsta));
        for (idx, r_vec) in r_list.iter().enumerate() {
            for d in 0..DIM {
                new_ham_r[[idx, d]] = r_vec[d];
            }
            new_ham.slice_mut(s![idx, .., ..]).assign(&blocks[idx]);
        }

        let new_spiral = self.spiral.as_ref().and_then(|spiral| {
            let mut q = spiral.q.clone();
            q[dir] = 0.0;
            normalize_spiral_q::<DIM>(q, spiral.rotation_axis.clone(), &new_ham_r)
        });

        let result = Self {
            lat: new_lat,
            orb: new_orb,
            spin: new_spin,
            axis: new_axis,
            ham: new_ham,
            hamR: new_ham_r,
            spiral: new_spiral,
            atoms: new_atoms,
            atom_of_site: new_atom_of_site,
        };
        result.validate()?;
        Ok(result)
    }

    fn cut_dot(&self, num: usize, shape: usize, dir: Option<Vec<usize>>) -> Result<Self> {
        self.validate()?;
        if num < 1 {
            return Err(TbError::InvalidSupercellSize(num));
        }
        let directions = match DIM {
            2 => {
                if dir.is_some() {
                    return Err(TbError::Other(
                        "cut_dot uses both in-plane directions for 2D models; remove dir".into(),
                    ));
                }
                [0, 1]
            }
            3 => {
                let dir = dir.unwrap_or_else(|| vec![0, 1]);
                if dir.len() != 2 || dir[0] == dir[1] || dir[0] >= DIM || dir[1] >= DIM {
                    return Err(TbError::Other(
                        "cut_dot requires two distinct valid directions".into(),
                    ));
                }
                [dir[0], dir[1]]
            }
            _ => {
                return Err(TbError::InvalidDimension {
                    dim: DIM,
                    supported: vec![2, 3],
                });
            }
        };
        if !matches!(shape, 3 | 4 | 6 | 8) {
            return Err(TbError::InvalidShape {
                shape,
                supported: vec![3, 4, 6, 8],
            });
        }

        let cut_size = num
            .checked_add(1)
            .ok_or(TbError::InvalidSupercellSize(num))?;
        let trim_outer_square = DIM == 3;
        let slab = self
            .cut_piece(cut_size, directions[0])?
            .cut_piece(cut_size, directions[1])?;

        let mut selected_atoms = Vec::new();
        let mut selected_sites = Vec::new();
        if slab.has_atoms() {
            let mut atom_kept = vec![false; slab.natom()];
            for (idx, atom) in slab.atoms.iter().enumerate() {
                if position_is_inside_shape(
                    atom.position_ref().view(),
                    num,
                    shape,
                    directions,
                    trim_outer_square,
                )? {
                    atom_kept[idx] = true;
                    selected_atoms.push(idx);
                }
            }
            for site in 0..slab.nspin() {
                if atom_kept[slab.atom_of_site[site]] {
                    selected_sites.push(site);
                }
            }
        } else {
            for site in 0..slab.nspin() {
                if position_is_inside_shape(
                    slab.orb.row(site),
                    num,
                    shape,
                    directions,
                    trim_outer_square,
                )? {
                    selected_sites.push(site);
                }
            }
        }
        slab.restrict_sites(&selected_sites, &selected_atoms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Solve;
    use crate::atom_struct::AtomType;
    use ndarray::array;

    #[test]
    fn supercell_folds_fm_chain_spectrum_exactly() {
        let mut chain = Magnon::<1>::empty(
            array![[1.0]],
            array![[0.0]],
            array![1.5],
            array![[0.0, 0.0, 1.0]],
        )
        .unwrap()
        .with_atoms(vec![Atom::new(array![0.0], AtomType::Fe)], vec![0])
        .unwrap();
        chain.add_iso_exchange(0.01, 0, 0, &array![1]).unwrap();

        let sc = chain.make_supercell(&array![[3.0]]).unwrap();
        assert_eq!(sc.nspin(), 3);
        assert_eq!(sc.natom(), 3);
        assert_eq!(sc.lat[[0, 0]], 3.0);

        // At supercell momentum Q = 0.3, the 3 folded primitive momenta are
        // q = 0.1, 0.1 + 1/3, 0.1 + 2/3.
        let mut expected = vec![
            chain.solve_band_onek(&array![0.1]).unwrap()[0],
            chain.solve_band_onek(&array![0.1 + 1.0 / 3.0]).unwrap()[0],
            chain.solve_band_onek(&array![0.1 + 2.0 / 3.0]).unwrap()[0],
        ];
        expected.sort_by(f64::total_cmp);
        let got = sc.solve_band_onek(&array![0.3]).unwrap();
        for (a, b) in got.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-12, "got {a} vs expected {b}");
        }
    }

    #[test]
    fn commensurate_supercell_unfolds_single_q_120_spiral_to_none() {
        // Triangular lattice 120-degree antiferromagnet with Q = (1/3, 1/3).
        let mut tri = Magnon::<2>::empty(
            array![[1.0, 0.0], [0.5, 3.0_f64.sqrt() / 2.0]],
            array![[0.0, 0.0]],
            array![1.5],
            array![[0.0, 0.0, 1.0]],
        )
        .unwrap()
        .with_spiral(&array![1.0 / 3.0, 1.0 / 3.0], [1.0, 0.0, 0.0])
        .unwrap();
        for r in [[1isize, 0], [0, 1], [1, 1]] {
            tri.add_iso_exchange(-0.02, 0, 0, &array![r[0], r[1]])
                .unwrap();
        }

        // A 3x3 supercell is commensurate with Q = (1/3, 1/3), so spiral simplifies to None.
        let sc = tri.make_supercell(&array![[3.0, 0.0], [0.0, 3.0]]).unwrap();
        assert_eq!(sc.nspin(), 9);
        assert!(sc.spiral.is_none());

        // Compare Gamma-point spectrum of the 3x3 supercell against the 9 folded q-points
        // of the single-Q primitive cell.
        let mut expected = Vec::with_capacity(9);
        for a in 0..3 {
            for b in 0..3 {
                let q = array![a as f64 / 3.0, b as f64 / 3.0];
                expected.push(tri.solve_band_onek(&q).unwrap()[0]);
            }
        }
        expected.sort_by(f64::total_cmp);
        let got = sc.solve_band_onek(&array![0.0, 0.0]).unwrap();
        for (a, b) in got.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-10, "got {a} vs expected {b}");
        }
    }

    #[test]
    fn cut_piece_and_cut_dot_produce_valid_finite_magnons() {
        let mut square = Magnon::<2>::empty(
            array![[1.0, 0.0], [0.0, 1.0]],
            array![[0.0, 0.0]],
            array![1.0],
            array![[0.0, 0.0, 1.0]],
        )
        .unwrap()
        .with_atoms(vec![Atom::new(array![0.0, 0.0], AtomType::Fe)], vec![0])
        .unwrap();
        square.add_iso_exchange(0.01, 0, 0, &array![1, 0]).unwrap();
        square.add_iso_exchange(0.01, 0, 0, &array![0, 1]).unwrap();
        square.add_onsite_diag(0, [0.0, 0.0, 0.002]).unwrap();

        let ribbon = square.cut_piece(5, 1).unwrap();
        assert_eq!(ribbon.nspin(), 5);
        assert_eq!(ribbon.natom(), 5);
        assert_eq!(ribbon.lat[[1, 1]], 5.0);
        // No periodic hopping remains along the cut direction (axis 1).
        for row in ribbon.hamR.rows() {
            assert_eq!(row[1], 0);
        }
        let bands = ribbon.solve_band_onek(&array![0.25, 0.0]).unwrap();
        assert_eq!(bands.len(), 5);
        assert!(bands.iter().all(|w| w.is_finite() && *w > 0.0));

        let dot = square.cut_dot(3, 4, None).unwrap();
        assert!(dot.nspin() > 0 && dot.nspin() <= 16);
        assert_eq!(dot.natom(), dot.nspin());
        let dot_bands = dot.solve_band_onek(&array![0.0, 0.0]).unwrap();
        assert!(dot_bands.iter().all(|w| w.is_finite() && *w > 0.0));
    }

    #[test]
    fn supercell_handles_skew_matrix_incommensurate_spiral_and_noncanonical_atoms() {
        let mut atom_fe = Atom::new(array![1.25, -0.75], AtomType::Fe);
        atom_fe.set_magnetic_moment([0.0, 0.0, 3.0]).unwrap();
        let mut atom_o = Atom::new(array![0.5, 0.5], AtomType::O);
        atom_o.set_magnetic_moment([0.0, 0.0, 0.0]).unwrap();

        let mut model = Magnon::<2>::empty(
            array![[1.0, 0.0], [0.0, 1.0]],
            array![[1.25, -0.75]],
            array![1.5],
            array![[0.0, 0.0, 1.0]],
        )
        .unwrap()
        .with_atoms(vec![atom_fe, atom_o], vec![0])
        .unwrap()
        .with_spiral(&array![0.17, 0.11], [1.0, 0.0, 0.0])
        .unwrap();
        model.add_iso_exchange(0.01, 0, 0, &array![1, 0]).unwrap();
        model.add_iso_exchange(0.01, 0, 0, &array![0, 1]).unwrap();

        // Non-diagonal skew supercell U with det(U) = 2.
        let u = array![[1.0, 1.0], [-1.0, 1.0]];
        let sc = model.make_supercell(&u).unwrap();
        assert_eq!(sc.nspin(), 2);
        assert_eq!(sc.natom(), 4);
        let spiral = sc
            .spiral
            .as_ref()
            .expect("incommensurate spiral remains Some");
        // q' = U * [0.17, 0.11] = [0.28, -0.06]
        assert!((spiral.q[0] - 0.28).abs() < 1e-12);
        assert!((spiral.q[1] + 0.06).abs() < 1e-12);

        // Atom magnetic moments must stay aligned with site axes even when
        // input positions were outside [0, 1), and zero moments stay Some([0,0,0]).
        for site in 0..sc.nspin() {
            let mom = sc.atom_at_site(site).unwrap().magnetic_moment().unwrap();
            let mag = (mom[0] * mom[0] + mom[1] * mom[1] + mom[2] * mom[2]).sqrt();
            for a in 0..3 {
                assert!(
                    (mom[a] / mag - sc.axis[[site, a]]).abs() < 1e-12,
                    "site {site} axis mismatch"
                );
            }
        }
        for atom in &sc.atoms {
            if atom.atom_type() == AtomType::O {
                assert_eq!(atom.magnetic_moment(), Some([0.0, 0.0, 0.0]));
            }
        }
    }

    #[test]
    fn cut_piece_rotates_spiral_and_preserves_oblique_bonds() {
        let mut atom_fe = Atom::new(array![1.0, 0.0], AtomType::Fe);
        atom_fe.set_magnetic_moment([0.0, 0.0, 2.0]).unwrap();
        let mut tri = Magnon::<2>::empty(
            array![[1.0, 0.0], [0.5, 3.0_f64.sqrt() / 2.0]],
            array![[1.0, 0.0]],
            array![1.0],
            array![[0.0, 0.0, 1.0]],
        )
        .unwrap()
        .with_atoms(vec![atom_fe], vec![0])
        .unwrap()
        .with_spiral(&array![0.25, 0.125], [1.0, 0.0, 0.0])
        .unwrap();
        // Oblique bond with both delta_dir != 0 and in-plane new_r != 0.
        tri.add_iso_exchange(0.01, 0, 0, &array![1, 1]).unwrap();
        tri.add_iso_exchange(0.01, 0, 0, &array![1, 0]).unwrap();

        let ribbon = tri.cut_piece(4, 1).unwrap();
        ribbon.validate().unwrap();
        let spiral = ribbon
            .spiral
            .as_ref()
            .expect("in-plane q[0] remains nonzero");
        assert!((spiral.q[0] - 0.25).abs() < 1e-12);
        assert_eq!(spiral.q[1], 0.0);
        for site in 0..ribbon.nspin() {
            let mom = ribbon
                .atom_at_site(site)
                .unwrap()
                .magnetic_moment()
                .unwrap();
            let mag = (mom[0] * mom[0] + mom[1] * mom[1] + mom[2] * mom[2]).sqrt();
            for a in 0..3 {
                assert!((mom[a] / mag - ribbon.axis[[site, a]]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn cut_dot_matches_electronic_model_geometry_for_all_shapes() {
        use crate::Model;
        let lat = array![[1.0, 0.0], [0.5, 3.0_f64.sqrt() / 2.0]];
        let orb = array![[0.0, 0.0]];
        let mut e_model = Model::<false, 2>::tb_model(lat.clone(), orb.clone(), None).unwrap();
        e_model.add_hop(-1.0, 0, 0, &array![1, 0], None);
        e_model.add_hop(-1.0, 0, 0, &array![0, 1], None);

        let mut m_model =
            Magnon::<2>::empty(lat, orb, array![1.0], array![[0.0, 0.0, 1.0]]).unwrap();
        m_model.add_iso_exchange(0.01, 0, 0, &array![1, 0]).unwrap();
        m_model.add_iso_exchange(0.01, 0, 0, &array![0, 1]).unwrap();

        for shape in [3usize, 4, 6, 8] {
            let e_dot = e_model.cut_dot(3, shape, None).unwrap();
            let m_dot = m_model.cut_dot(3, shape, None).unwrap();
            assert_eq!(
                m_dot.nspin(),
                e_dot.norb(),
                "shape {shape}: site count mismatch"
            );
        }
        assert!(m_model.cut_dot(3, 4, Some(vec![0, 1])).is_err());
        assert!(m_model.cut_dot(usize::MAX, 4, None).is_err());
    }

    #[test]
    fn supercell_and_cut_piece_preserve_r_pairs_with_small_hermiticity_residual() {
        // J(+R)[0,0] = 1e-7, J(-R) = 0 passes Magnon::validate() within tolerance;
        // make_supercell(I) and cut_piece must keep both +R and -R paired.
        let mut ham = Array3::<f64>::zeros((3, 3, 3));
        ham[[1, 0, 0]] = 1e-7;
        let model = Magnon::<2>::new(
            array![[1.0, 0.0], [0.0, 1.0]],
            array![[0.0, 0.0]],
            array![1.0],
            array![[0.0, 0.0, 1.0]],
            ham,
            array![[0isize, 0], [1, 0], [-1, 0]],
        )
        .unwrap();

        let id = model
            .make_supercell(&array![[1.0, 0.0], [0.0, 1.0]])
            .unwrap();
        id.validate().unwrap();

        let slab = model.cut_piece(2, 1).unwrap();
        slab.validate().unwrap();
    }

    #[test]
    fn identity_supercell_preserves_long_wavelength_spiral_with_large_r() {
        // Q = 2^-41, R = 2^40 gives Q * R = 0.5 (half turn): must not be simplified to None.
        let r_large = 1isize << 40;
        let q_tiny = 2.0_f64.powi(-41);
        let mut model = Magnon::<1>::empty(
            array![[1.0]],
            array![[0.0]],
            array![1.0],
            array![[0.0, 0.0, 1.0]],
        )
        .unwrap()
        .with_spiral(&array![q_tiny], [0.0, 0.0, 1.0])
        .unwrap();
        model
            .add_iso_exchange(0.001, 0, 0, &array![r_large])
            .unwrap();

        let jq_before = model.gen_jq(&array![0.0]).unwrap();
        let sc = model.make_supercell(&array![[1.0]]).unwrap();
        assert!(sc.spiral.is_some());
        let jq_after = sc.gen_jq(&array![0.0]).unwrap();
        assert!((jq_before[[0, 0]].re - jq_after[[0, 0]].re).abs() < 1e-15);
    }
}
