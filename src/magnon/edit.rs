//! Incremental exchange and single-ion anisotropy editors for [`Magnon`].
//!
//! These methods mirror [`Model::set_hop`](crate::Model::set_hop),
//! [`Model::add_hop`](crate::Model::add_hop),
//! [`Model::set_onsite`](crate::Model::set_onsite) and
//! [`Model::del_hop`](crate::Model::del_hop) on the electronic side, while
//! automatically maintaining the translation table `hamR` and the exchange
//! Hermiticity invariant $J^{ab}\_{ij}(\mathbf R) = J^{ba}\_{ji}(-\mathbf R)$.

use super::{Magnon, SPIN_COMPONENTS};
use crate::error::{Result, TbError};
use ndarray::{Array2, Array3, ArrayBase, Data, Ix1};

fn invalid(invariant: &'static str, message: impl Into<String>) -> TbError {
    TbError::InvalidMagnonInvariant {
        invariant,
        message: message.into(),
    }
}

fn check_tensor_finite(tensor: &[[f64; 3]; 3]) -> Result<()> {
    if tensor.iter().flatten().any(|v| !v.is_finite()) {
        return Err(invalid(
            "finite_data",
            "exchange tensor entries must be finite",
        ));
    }
    Ok(())
}

fn check_symmetric_onsite(tensor: &[[f64; 3]; 3]) -> Result<()> {
    for a in 0..SPIN_COMPONENTS {
        for b in (a + 1)..SPIN_COMPONENTS {
            let left = tensor[a][b];
            let right = tensor[b][a];
            let scale = left.abs().max(right.abs());
            if scale > 0.0 && (left - right).abs() > 1e-12 * scale {
                return Err(invalid(
                    "onsite_symmetry",
                    format!(
                        "onsite tensor must be symmetric, found J[{a}][{b}] = {left} != J[{b}][{a}] = {right}"
                    ),
                ));
            }
        }
    }
    Ok(())
}

impl<const DIM: usize> Magnon<DIM> {
    fn check_storage_layout(&self) -> Result<()> {
        if self.hamR.ncols() != DIM {
            return Err(invalid(
                "translation_shape",
                format!("expected {DIM} columns, found {}", self.hamR.ncols()),
            ));
        }
        if self.nR() == 0 {
            return Err(invalid(
                "translation_count",
                "a magnon model needs at least the R = 0 translation",
            ));
        }
        if self.hamR.row(0).iter().any(|&x| x != 0) {
            return Err(invalid(
                "zero_translation_first",
                format!(
                    "row 0 of the translation list must be R = 0, found {:?}",
                    self.hamR.row(0).to_vec()
                ),
            ));
        }
        if self.ham.dim() != (self.nR(), self.nsta(), self.nsta()) {
            return Err(invalid(
                "exchange_shape",
                format!(
                    "expected ({}, {}, {}), found {:?}",
                    self.nR(),
                    self.nsta(),
                    self.nsta(),
                    self.ham.dim()
                ),
            ));
        }
        Ok(())
    }

    fn check_site_and_r<T: Data<Elem = isize>>(
        &self,
        i: usize,
        j: usize,
        r: &ArrayBase<T, Ix1>,
    ) -> Result<([isize; 3], [isize; 3], bool)> {
        self.check_storage_layout()?;
        let n = self.nspin();
        if i >= n || j >= n {
            return Err(invalid(
                "site_index",
                format!("site indices ({i}, {j}) must be below nspin = {n}"),
            ));
        }
        if r.len() != DIM {
            return Err(TbError::DimensionMismatch {
                context: "magnon translation vector".into(),
                expected: DIM,
                found: r.len(),
            });
        }
        let mut r_vec = [0isize; 3];
        let mut neg_vec = [0isize; 3];
        let mut is_zero = true;
        for axis in 0..DIM {
            let val = r[axis];
            if val != 0 {
                is_zero = false;
            }
            r_vec[axis] = val;
            neg_vec[axis] = val.checked_neg().ok_or_else(|| {
                invalid(
                    "translation_overflow",
                    format!("translation component {val} has no representable negation"),
                )
            })?;
        }
        Ok((r_vec, neg_vec, is_zero))
    }

    fn find_translation(&self, target: &[isize; 3]) -> Option<usize> {
        for i_r in 0..self.nR() {
            let mut matched = true;
            for axis in 0..DIM {
                if self.hamR[[i_r, axis]] != target[axis] {
                    matched = false;
                    break;
                }
            }
            if matched {
                return Some(i_r);
            }
        }
        None
    }

    fn ensure_translation_pair(
        &mut self,
        r: &[isize; 3],
        neg_r: &[isize; 3],
        is_zero: bool,
    ) -> (usize, usize) {
        if is_zero {
            return (0, 0);
        }
        let idx_r = match self.find_translation(r) {
            Some(idx) => idx,
            None => self.push_zero_translation(r),
        };
        let idx_neg = match self.find_translation(neg_r) {
            Some(idx) => idx,
            None => self.push_zero_translation(neg_r),
        };
        (idx_r, idx_neg)
    }

    fn push_zero_translation(&mut self, r: &[isize; 3]) -> usize {
        let old_nr = self.nR();
        let nsta = self.nsta();
        let mut new_ham_r = Array2::<isize>::zeros((old_nr + 1, DIM));
        new_ham_r
            .slice_mut(ndarray::s![..old_nr, ..])
            .assign(&self.hamR);
        for axis in 0..DIM {
            new_ham_r[[old_nr, axis]] = r[axis];
        }
        let mut new_ham = Array3::<f64>::zeros((old_nr + 1, nsta, nsta));
        new_ham
            .slice_mut(ndarray::s![..old_nr, .., ..])
            .assign(&self.ham);
        self.hamR = new_ham_r;
        self.ham = new_ham;
        old_nr
    }

    /// Set the `3 x 3` exchange tensor $\mathbf J\_{ij}(\mathbf R)$ and its
    /// reciprocal partner $\mathbf J\_{ji}(-\mathbf R) = \mathbf J\_{ij}(\mathbf R)^{\mathrm T}$.
    ///
    /// Missing translations `R` and `-R` are appended to `hamR` automatically.
    /// For onsite blocks (`i == j` and `R == 0`), the tensor must be symmetric.
    pub fn set_exchange<T: Data<Elem = isize>>(
        &mut self,
        j: [[f64; 3]; 3],
        i: usize,
        j_site: usize,
        r: &ArrayBase<T, Ix1>,
    ) -> Result<()> {
        check_tensor_finite(&j)?;
        let (r_vec, neg_vec, is_zero) = self.check_site_and_r(i, j_site, r)?;
        if is_zero && i == j_site {
            check_symmetric_onsite(&j)?;
            let mut next = [[0.0f64; 3]; 3];
            for a in 0..SPIN_COMPONENTS {
                next[a][a] = j[a][a];
                for b in (a + 1)..SPIN_COMPONENTS {
                    let sym = f64::midpoint(j[a][b], j[b][a]);
                    next[a][b] = sym;
                    next[b][a] = sym;
                }
            }
            check_tensor_finite(&next)?;
            let base = SPIN_COMPONENTS * i;
            for a in 0..SPIN_COMPONENTS {
                for b in 0..SPIN_COMPONENTS {
                    self.ham[[0, base + a, base + b]] = next[a][b];
                }
            }
            return Ok(());
        }
        let (idx_r, idx_neg) = self.ensure_translation_pair(&r_vec, &neg_vec, is_zero);
        let row_i = SPIN_COMPONENTS * i;
        let col_j = SPIN_COMPONENTS * j_site;
        for a in 0..SPIN_COMPONENTS {
            for b in 0..SPIN_COMPONENTS {
                let value = j[a][b];
                self.ham[[idx_r, row_i + a, col_j + b]] = value;
                self.ham[[idx_neg, col_j + b, row_i + a]] = value;
            }
        }
        Ok(())
    }

    /// Add a `3 x 3` exchange tensor contribution to $\mathbf J\_{ij}(\mathbf R)$
    /// and its transpose to $\mathbf J\_{ji}(-\mathbf R)$.
    ///
    /// Missing translations `R` and `-R` are appended to `hamR` automatically.
    /// For onsite blocks (`i == j` and `R == 0`), the tensor must be symmetric
    /// and is added once (not doubled).
    pub fn add_exchange<T: Data<Elem = isize>>(
        &mut self,
        j: [[f64; 3]; 3],
        i: usize,
        j_site: usize,
        r: &ArrayBase<T, Ix1>,
    ) -> Result<()> {
        check_tensor_finite(&j)?;
        let (r_vec, neg_vec, is_zero) = self.check_site_and_r(i, j_site, r)?;
        if is_zero && i == j_site {
            check_symmetric_onsite(&j)?;
            let base = SPIN_COMPONENTS * i;
            let mut next = [[0.0f64; 3]; 3];
            for a in 0..SPIN_COMPONENTS {
                next[a][a] = self.ham[[0, base + a, base + a]] + j[a][a];
                for b in (a + 1)..SPIN_COMPONENTS {
                    let sym = f64::midpoint(j[a][b], j[b][a]);
                    let val_ab = self.ham[[0, base + a, base + b]] + sym;
                    let val_ba = self.ham[[0, base + b, base + a]] + sym;
                    if !val_ab.is_finite() || !val_ba.is_finite() {
                        return Err(invalid(
                            "finite_data",
                            "accumulated onsite exchange tensor overflowed to non-finite value",
                        ));
                    }
                    next[a][b] = val_ab;
                    next[b][a] = val_ba;
                }
            }
            check_tensor_finite(&next)?;
            for a in 0..SPIN_COMPONENTS {
                for b in 0..SPIN_COMPONENTS {
                    self.ham[[0, base + a, base + b]] = next[a][b];
                }
            }
            return Ok(());
        }
        let row_i = SPIN_COMPONENTS * i;
        let col_j = SPIN_COMPONENTS * j_site;
        let existing_r = if is_zero {
            Some(0)
        } else {
            self.find_translation(&r_vec)
        };
        let existing_neg = if is_zero {
            Some(0)
        } else {
            self.find_translation(&neg_vec)
        };
        let mut next_fwd = [[0.0f64; 3]; 3];
        let mut next_bwd = [[0.0f64; 3]; 3];
        for a in 0..SPIN_COMPONENTS {
            for b in 0..SPIN_COMPONENTS {
                let cur_fwd = existing_r
                    .map(|idx| self.ham[[idx, row_i + a, col_j + b]])
                    .unwrap_or(0.0);
                let cur_bwd = existing_neg
                    .map(|idx| self.ham[[idx, col_j + b, row_i + a]])
                    .unwrap_or(0.0);
                next_fwd[a][b] = cur_fwd + j[a][b];
                next_bwd[a][b] = cur_bwd + j[a][b];
            }
        }
        check_tensor_finite(&next_fwd)?;
        check_tensor_finite(&next_bwd)?;
        let (idx_r, idx_neg) = self.ensure_translation_pair(&r_vec, &neg_vec, is_zero);
        for a in 0..SPIN_COMPONENTS {
            for b in 0..SPIN_COMPONENTS {
                self.ham[[idx_r, row_i + a, col_j + b]] = next_fwd[a][b];
                self.ham[[idx_neg, col_j + b, row_i + a]] = next_bwd[a][b];
            }
        }
        Ok(())
    }

    /// Set an isotropic exchange $J\_{\mathrm{iso}} \mathbb{1}\_3$ on bond `(i, j, R)`
    /// and its reciprocal partner `(j, i, -R)`.
    pub fn set_iso_exchange<T: Data<Elem = isize>>(
        &mut self,
        j_iso: f64,
        i: usize,
        j_site: usize,
        r: &ArrayBase<T, Ix1>,
    ) -> Result<()> {
        self.set_exchange(
            [[j_iso, 0.0, 0.0], [0.0, j_iso, 0.0], [0.0, 0.0, j_iso]],
            i,
            j_site,
            r,
        )
    }

    /// Add an isotropic exchange $J\_{\mathrm{iso}} \mathbb{1}\_3$ to bond `(i, j, R)`
    /// and its reciprocal partner `(j, i, -R)`.
    pub fn add_iso_exchange<T: Data<Elem = isize>>(
        &mut self,
        j_iso: f64,
        i: usize,
        j_site: usize,
        r: &ArrayBase<T, Ix1>,
    ) -> Result<()> {
        self.add_exchange(
            [[j_iso, 0.0, 0.0], [0.0, j_iso, 0.0], [0.0, 0.0, j_iso]],
            i,
            j_site,
            r,
        )
    }

    /// Add a Dzyaloshinskii–Moriya interaction vector $\mathbf D = (D\_x, D\_y, D\_z)$
    /// to bond `(i, j, R)` in the TB2J energy convention
    /// $E\_{\mathrm{DM}} = -\sum \mathbf D\_{ij}(\mathbf R)\cdot(\mathbf s\_i\times\mathbf s\_j(\mathbf R))$.
    ///
    /// This adds the antisymmetric tensor $J^{\mathrm{anti}}\_{ab} = \sum\_c \varepsilon\_{abc} D\_c$
    /// to `(i, j, R)` and its transpose $-\mathbf J^{\mathrm{anti}}$ to `(j, i, -R)`.
    /// A nonzero DMI on a self-bond (`i == j` and `R == 0`) is rejected.
    pub fn add_dmi<T: Data<Elem = isize>>(
        &mut self,
        d: [f64; 3],
        i: usize,
        j_site: usize,
        r: &ArrayBase<T, Ix1>,
    ) -> Result<()> {
        let tensor = [[0.0, d[2], -d[1]], [-d[2], 0.0, d[0]], [d[1], -d[0], 0.0]];
        self.add_exchange(tensor, i, j_site, r)
    }

    /// Set the symmetric single-ion anisotropy tensor on site `site` (`R = 0, i = j`).
    pub fn set_onsite(&mut self, site: usize, k: [[f64; 3]; 3]) -> Result<()> {
        let zero = ndarray::Array1::<isize>::zeros(DIM);
        self.set_exchange(k, site, site, &zero)
    }

    /// Add a symmetric single-ion anisotropy tensor to site `site` (`R = 0, i = j`).
    pub fn add_onsite(&mut self, site: usize, k: [[f64; 3]; 3]) -> Result<()> {
        let zero = ndarray::Array1::<isize>::zeros(DIM);
        self.add_exchange(k, site, site, &zero)
    }

    /// Add a diagonal single-ion anisotropy `[K_x, K_y, K_z]` to site `site`.
    pub fn add_onsite_diag(&mut self, site: usize, k_diag: [f64; 3]) -> Result<()> {
        self.add_onsite(
            site,
            [
                [k_diag[0], 0.0, 0.0],
                [0.0, k_diag[1], 0.0],
                [0.0, 0.0, k_diag[2]],
            ],
        )
    }

    /// Zero out the exchange tensor on bond `(i, j, R)` and its reciprocal
    /// partner `(j, i, -R)`.
    ///
    /// If `R` is not currently stored in `hamR`, the model is left unchanged.
    pub fn del_exchange<T: Data<Elem = isize>>(
        &mut self,
        i: usize,
        j_site: usize,
        r: &ArrayBase<T, Ix1>,
    ) -> Result<()> {
        let (r_vec, neg_vec, is_zero) = self.check_site_and_r(i, j_site, r)?;
        if is_zero {
            let row_i = SPIN_COMPONENTS * i;
            let col_j = SPIN_COMPONENTS * j_site;
            for a in 0..SPIN_COMPONENTS {
                for b in 0..SPIN_COMPONENTS {
                    self.ham[[0, row_i + a, col_j + b]] = 0.0;
                    self.ham[[0, col_j + b, row_i + a]] = 0.0;
                }
            }
            return Ok(());
        }
        let row_i = SPIN_COMPONENTS * i;
        let col_j = SPIN_COMPONENTS * j_site;
        if let Some(idx_r) = self.find_translation(&r_vec) {
            for a in 0..SPIN_COMPONENTS {
                for b in 0..SPIN_COMPONENTS {
                    self.ham[[idx_r, row_i + a, col_j + b]] = 0.0;
                }
            }
        }
        if let Some(idx_neg) = self.find_translation(&neg_vec) {
            for a in 0..SPIN_COMPONENTS {
                for b in 0..SPIN_COMPONENTS {
                    self.ham[[idx_neg, col_j + b, row_i + a]] = 0.0;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Solve;
    use ndarray::array;

    #[test]
    fn empty_and_incremental_edits_match_manual_chain() {
        let lat = array![[1.0]];
        let orb = array![[0.0]];
        let spin = array![1.5];
        let axis = array![[0.0, 0.0, 1.0]];

        let mut magnon = Magnon::<1>::empty(lat, orb, spin, axis).unwrap();
        assert_eq!(magnon.nR(), 1);
        magnon.add_iso_exchange(0.01, 0, 0, &array![1]).unwrap();
        assert_eq!(magnon.nR(), 3);
        magnon.validate().unwrap();

        let j_pos = magnon.jtensor(0, 0, 1).unwrap();
        let j_neg = magnon.jtensor(0, 0, 2).unwrap();
        assert_eq!(j_pos, j_neg);
        assert!((j_pos[0][0] - 0.01).abs() < 1e-15);

        // Analytic FM chain dispersion: omega(q) = 4 J (1 - cos(2 pi q)) / S
        let q = array![0.25];
        let w = magnon.solve_band_onek(&q).unwrap();
        assert!((w[0] - 4.0 * 0.01 / 1.5).abs() < 1e-12);

        // Deleting removes both R and -R entries.
        magnon.del_exchange(0, 0, &array![1]).unwrap();
        assert_eq!(magnon.solve_band_onek(&q).unwrap()[0], 0.0);
        // Deleting a non-existent R does not grow hamR.
        let old_nr = magnon.nR();
        magnon.del_exchange(0, 0, &array![5]).unwrap();
        assert_eq!(magnon.nR(), old_nr);
    }

    #[test]
    fn onsite_and_dmi_conventions_and_validation() {
        let mut magnon = Magnon::<1>::empty(
            array![[1.0]],
            array![[0.0], [0.5]],
            array![1.0, 1.0],
            array![[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        )
        .unwrap();

        // Onsite easy-axis anisotropy should be added once, not doubled.
        magnon.add_onsite_diag(0, [0.0, 0.0, 0.005]).unwrap();
        magnon.add_onsite_diag(0, [0.0, 0.0, 0.005]).unwrap();
        assert!((magnon.jtensor(0, 0, 0).unwrap()[2][2] - 0.01).abs() < 1e-15);

        // Asymmetric onsite tensor is rejected.
        assert!(
            magnon
                .set_onsite(0, [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
                .is_err()
        );

        // DMI on self-bond (i == j, R == 0) is rejected, even for tiny values.
        assert!(magnon.add_dmi([0.0, 0.0, 0.002], 0, 0, &array![0]).is_err());
        assert!(magnon.add_dmi([1e-15, 0.0, 0.0], 0, 0, &array![0]).is_err());

        // Corrupted hamR/ham layout returns structured error instead of panicking.
        let mut broken = magnon.clone();
        broken.hamR = Array2::zeros((0, 1));
        assert!(broken.add_iso_exchange(0.01, 0, 1, &array![0]).is_err());
        let mut bad_r0 = magnon.clone();
        bad_r0.hamR[[0, 0]] = 1;
        assert!(bad_r0.set_onsite(0, [[0.0; 3]; 3]).is_err());

        // Large symmetric off-diagonal onsite entries must not overflow via midpoint.
        let mut big = Magnon::<1>::empty(
            array![[1.0]],
            array![[0.0]],
            array![1.0],
            array![[0.0, 0.0, 1.0]],
        )
        .unwrap();
        let max_sym = [[0.0, f64::MAX, 0.0], [f64::MAX, 0.0, 0.0], [0.0, 0.0, 0.0]];
        big.set_onsite(0, max_sym).unwrap();
        big.validate().unwrap();
        assert_eq!(big.jtensor(0, 0, 0).unwrap()[0][1], f64::MAX);

        // Overflowing accumulation fails atomically without corrupting the model.
        let before_ham = big.ham.clone();
        assert!(big.add_onsite(0, max_sym).is_err());
        assert_eq!(big.ham, before_ham);

        big.set_iso_exchange(f64::MAX, 0, 0, &array![1]).unwrap();
        let before_ham = big.ham.clone();
        assert!(big.add_iso_exchange(f64::MAX, 0, 0, &array![1]).is_err());
        assert_eq!(big.ham, before_ham);
        big.validate().unwrap();

        // DMI on inter-site bond preserves J_{ji}(-R) = J_{ij}(R)^T = -J_{ij}(R).
        magnon
            .add_dmi([0.001, -0.002, 0.003], 0, 1, &array![1])
            .unwrap();
        magnon.validate().unwrap();
        let fwd = magnon.jtensor(0, 1, 1).unwrap();
        let bwd = magnon.jtensor(1, 0, 2).unwrap();
        assert!((fwd[0][1] - 0.003).abs() < 1e-15);
        assert!((fwd[1][0] + 0.003).abs() < 1e-15);
        assert!((fwd[0][2] - 0.002).abs() < 1e-15);
        assert!((fwd[1][2] - 0.001).abs() < 1e-15);
        for a in 0..3 {
            for b in 0..3 {
                assert!((bwd[b][a] - fwd[a][b]).abs() < 1e-15);
            }
        }
    }
}
