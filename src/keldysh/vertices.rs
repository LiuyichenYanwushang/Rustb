use super::{C, hermitian, invalid};
use crate::error::check_array_size;
use crate::floquet::validate_floquet_drive;
use crate::{FloquetDrive, FloquetTruncation, Result};
use ndarray::{Array1, Array2};

/// Three local Hermitian Hamiltonian derivatives in `(x, y, z)` order.
#[derive(Clone, Debug)]
pub struct SpinVertex {
    pub(super) components: [Array2<C>; 3],
}

impl SpinVertex {
    /// Supply derivatives in the Green function basis, including any custom
    /// Sambe harmonics already present. No further dressing is implicit.
    pub fn new(mut components: [Array2<C>; 3]) -> Result<Self> {
        let shape = components[0].dim();
        for v in &mut components {
            if v.dim() != shape {
                return Err(invalid(
                    "vertex",
                    "expected three matrices of the same size",
                ));
            }
            hermitian(v.view_mut(), "vertex")?;
        }
        Ok(Self { components })
    }

    /// Borrow the three derivatives in `(x, y, z)` order.
    pub fn components(&self) -> &[Array2<C>; 3] {
        &self.components
    }

    /// Cartesian vertices `σ_a ⊗ Δ/2` for the signed orbital splitting
    /// `Δ = H↑↑ − H↓↓`, in `(spin, orbital)` order.
    pub fn splitting(delta: &Array2<C>) -> Result<Self> {
        if delta.nrows() != delta.ncols() {
            return Err(invalid("delta", "expected a square orbital splitting"));
        }
        let n = delta.nrows();
        check_array_size::<C>(&[3, 2, n, 2, n])?;
        let [mut x, mut y, mut z] = std::array::from_fn(|_| Array2::zeros((2 * n, 2 * n)));
        for ((i, j), &d) in delta.indexed_iter() {
            let v = d * 0.5;
            x[[i, j + n]] = v;
            x[[i + n, j]] = v;
            y[[i, j + n]] = -C::I * v;
            y[[i + n, j]] = C::I * v;
            z[[i, j]] = v;
            z[[i + n, j + n]] = -v;
        }
        Self::new([x, y, z])
    }

    /// Angle derivatives `i[H_ii, σ_a]/2` of `U H_ii U†`, with
    /// `U = exp(−i θ σ_a/2)`. In `(spin, orbital)` order supply only the
    /// local term to rotate, excluding e.g. lattice-fixed SOC.
    pub fn rotations(local: &Array2<C>) -> Result<Self> {
        let mut local = local.clone();
        hermitian(local.view_mut(), "local")?;
        if !local.nrows().is_multiple_of(2) {
            return Err(invalid("local", "expected two equal spin blocks"));
        }
        check_array_size::<C>(&[3, local.nrows(), local.ncols()])?;
        let n = local.nrows() / 2;
        let flip = |i: usize| if i < n { i + n } else { i - n };
        let spin = |i: usize| if i < n { 0.5 } else { -0.5 };
        let [mut x, mut y, mut z] = std::array::from_fn(|_| Array2::zeros(local.dim()));
        // Right and left Pauli products flip a column and a row, respectively.
        for ((i, j), &h) in local.indexed_iter() {
            let right = local[[i, flip(j)]];
            let left = local[[flip(i), j]];
            x[[i, j]] = C::I * (right * 0.5 - left * 0.5);
            y[[i, j]] = -right * spin(j) - left * spin(i);
            z[[i, j]] = C::I * h * (spin(j) - spin(i));
        }
        Self::new([x, y, z])
    }

    /// Peierls-dress a bare vertex with one Cartesian centre per physical
    /// `(spin, orbital)` state. In `(spin, sector, orbital)` order, row `n`
    /// and column `m` use `C_(m−n)(r_col − r_row)` without a photon shift.
    /// Uses the coherent electronic link sampler, including its DFT fallback.
    pub fn sambe(
        &self,
        centres_cartesian: &Array2<f64>,
        drive: &FloquetDrive,
        trunc: &FloquetTruncation,
    ) -> Result<Self> {
        let nsta = self.components[0].nrows();
        if !nsta.is_multiple_of(2)
            || centres_cartesian.nrows() != nsta
            || centres_cartesian.iter().any(|x| !x.is_finite())
        {
            return Err(invalid(
                "centres_cartesian",
                "expected one finite centre per state in two equal spin blocks",
            ));
        }
        match centres_cartesian.ncols() {
            1 => validate_floquet_drive::<1>(drive)?,
            2 => validate_floquet_drive::<2>(drive)?,
            3 => validate_floquet_drive::<3>(drive)?,
            _ => return Err(invalid("centres_cartesian", "expected 1, 2 or 3 columns")),
        }
        self.sambe_links(drive, trunc, |i, j| {
            &centres_cartesian.row(j) - &centres_cartesian.row(i)
        })
    }

    // The model path computes fractional differences before multiplying
    // by the lattice, exactly as for the corresponding hopping.
    pub(super) fn sambe_links(
        &self,
        drive: &FloquetDrive,
        trunc: &FloquetTruncation,
        displacement: impl Fn(usize, usize) -> Array1<f64>,
    ) -> Result<Self> {
        let nsta = self.components[0].nrows();
        let sectors = trunc.n_sector()?;
        check_array_size::<C>(&[3, nsta, sectors, nsta, sectors])?;
        let dim = nsta * sectors;
        let norb = nsta / 2;
        let index = |i: usize, n: usize| (i / norb * sectors + n) * norb + i % norb;
        let span = 2 * trunc.n_max;
        let sample = drive.peierls_sampler(span);
        let mut components = std::array::from_fn(|_| Array2::zeros((dim, dim)));
        for i in 0..nsta {
            for j in i..nsta {
                if self
                    .components
                    .iter()
                    .all(|v| v[[i, j]] == C::ZERO && v[[j, i]] == C::ZERO)
                {
                    continue;
                }
                let coeffs = sample(&displacement(i, j))?;
                // C_(-q)(-d) = C_q(d)*. Share each link across both directions,
                // all components and the whole photon diagonal m − n = q.
                for (bare, out) in self.components.iter().zip(&mut components) {
                    if bare[[i, j]] == C::ZERO && bare[[j, i]] == C::ZERO {
                        continue;
                    }
                    for (q, &c) in (-span..=span).zip(&coeffs) {
                        if c == C::ZERO {
                            continue;
                        }
                        let forward = bare[[i, j]] * c;
                        let reverse = bare[[j, i]] * c.conj();
                        let rows = (-q).max(0) as usize..sectors;
                        let cols = q.max(0) as usize..sectors;
                        for (n, m) in rows.zip(cols) {
                            let row = index(i, n);
                            let col = index(j, m);
                            out[[row, col]] = forward;
                            out[[col, row]] = reverse;
                        }
                    }
                }
            }
        }
        Self::new(components)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::LightMode;
    use crate::floquet_test::{FloquetTimeGrid, peierls_fourier_coeffs};
    use ndarray::array;

    #[test]
    fn splitting_and_active_rotation_signs() -> Result<()> {
        let d = C::new(2., -4.);
        let vertex = SpinVertex::splitting(&array![[C::ONE, d], [d.conj(), -C::ONE]])?;
        let [x, y, z] = vertex.components();
        assert_eq!(x[[0, 3]], d * 0.5);
        assert_eq!(y[[0, 3]], -C::I * d * 0.5);
        assert_eq!(z[[2, 3]], -d * 0.5);
        let rotations = SpinVertex::rotations(&(x + y + z))?;
        assert_eq!(rotations.components(), &[z - y, x - z, y - x]);
        Ok(())
    }

    #[test]
    fn sambe_matches_time_grid_for_independent_spin_centres() -> Result<()> {
        let vertex = SpinVertex::splitting(&array![[C::ONE, C::I], [-C::I, -C::ONE]])?;
        let centres = array![[0., 0.], [0.3, 0.5], [-0.2, 0.3], [0.6, -0.7]];
        let drive = FloquetDrive::with_modes(3., vec![LightMode::new(1, array![C::ONE, C::I])]);
        let dressed = vertex.sambe(&centres, &drive, &FloquetTruncation::new(1))?;
        assert_eq!(dressed.components()[0].dim(), (12, 12));
        let grid = FloquetTimeGrid::new(&drive, 128, -2, 2);
        let indices = [[0usize, 2, 4], [1, 3, 5], [6, 8, 10], [7, 9, 11]];
        for (i, rows) in indices.iter().enumerate() {
            for (j, cols) in indices.iter().enumerate() {
                let d = &centres.row(j) - &centres.row(i);
                let c = peierls_fourier_coeffs(&d, -2, 2, &drive, &grid);
                for (n, &row) in rows.iter().enumerate() {
                    for (m, &col) in cols.iter().enumerate() {
                        for (bare, out) in vertex.components().iter().zip(dressed.components()) {
                            let expected = bare[[i, j]] * c[2 + m - n];
                            assert!((out[[row, col]] - expected).norm() < 1e-12);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_invalid_vertices_and_drives_before_dressing() -> Result<()> {
        assert!(SpinVertex::new([Array2::eye(2), Array2::eye(2), Array2::eye(4)]).is_err());
        assert!(SpinVertex::splitting(&array![[C::I]]).is_err());
        assert!(SpinVertex::rotations(&Array2::eye(3)).is_err());
        let zero = SpinVertex::splitting(&array![[C::ZERO]])?;
        let centres = array![[-f64::MAX], [f64::MAX]];
        let drive = FloquetDrive::new(1.);
        let trunc = FloquetTruncation::new(1);
        zero.sambe(&centres, &drive, &trunc)?; // Zero links need no displacement.
        let active = SpinVertex::splitting(&array![[C::ONE]])?;
        assert!(active.sambe(&centres, &drive, &trunc).is_err());
        assert!(
            zero.sambe(&array![[0.], [f64::NAN]], &drive, &trunc)
                .is_err()
        );
        let wrong_dim = FloquetDrive::with_modes(1., vec![LightMode::new(1, array![C::ONE, C::I])]);
        assert!(zero.sambe(&centres, &wrong_dim, &trunc).is_err());
        assert!(
            zero.sambe(&centres, &FloquetDrive::new(0.), &trunc)
                .is_err()
        );
        assert!(
            zero.sambe(&centres, &drive, &FloquetTruncation::new(isize::MAX / 2))
                .is_err()
        );
        Ok(())
    }
}
