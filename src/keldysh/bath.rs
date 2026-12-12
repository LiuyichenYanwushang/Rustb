use super::{C, KeldyshGreen, finite, hermitian, invalid};
use crate::{Occupation, Result, ndarray_lapack::eigvalsh_v};
use ndarray::{Array2, ArrayView2, linalg::general_mat_mul, s};
use ndarray_linalg::{InverseInto, UPLO};

/// Stationary wide-band reservoir with `Σ^R = -iΓ I/2` and `Σ^< = iΓ F`.
/// `gamma_ev` is the **full** linewidth in eV, finite and positive with a
/// representable half-width. In Sambe space the reservoir is photon diagonal:
/// sector `n` samples the physical energy `E - nW` in eV, without folding.
/// The filling is shared by all k points at that energy.
#[derive(Clone, Copy)]
pub enum KeldyshBath<'a> {
    /// Scalar equilibrium occupation at chemical potential `mu_ev` in eV.
    Fermi {
        gamma_ev: f64,
        mu_ev: f64,
        occupation: Occupation,
    },
    /// Scalar `filling(energy_ev)` in `[0, 1]` for every spin and orbital.
    Nonthermal {
        gamma_ev: f64,
        filling: &'a (dyn Fn(f64) -> f64 + Sync),
    },
    /// Hermitian `0 ≤ F ≤ I` in the physical lattice-gauge `(spin, orbital)`
    /// basis, shape `(2*norb, 2*norb)`, not the enlarged Sambe basis. Complex
    /// spin and orbital coherences are allowed. Hermitian roundoff is averaged
    /// before testing the eigenvalue bounds (absolute tolerance `1e-12`).
    /// Callback errors propagate.
    Matrix {
        gamma_ev: f64,
        filling: &'a (dyn Fn(f64) -> Result<Array2<C>> + Sync),
    },
}

pub(super) struct Injection {
    z: C,
    filling: Filling,
}

enum Filling {
    Diagonal(Vec<f64>),       // (spin, sector, orbital)
    Coherent(Vec<Array2<C>>), // one physical block per sector
}

impl KeldyshBath<'_> {
    pub(super) fn prepare(
        &self,
        energy_ev: f64,
        norb: usize,
        sectors: usize,
        photon_ev: Option<f64>,
    ) -> Result<Injection> {
        let gamma = match *self {
            Self::Fermi { gamma_ev, .. }
            | Self::Nonthermal { gamma_ev, .. }
            | Self::Matrix { gamma_ev, .. } => gamma_ev,
        };
        let z = C::new(energy_ev, gamma * 0.5);
        if !gamma.is_finite() || z.im <= 0.0 || 2.0 * z.im != gamma {
            return Err(invalid(
                "gamma_ev",
                "expected a finite positive linewidth with representable half-width",
            ));
        }
        let mut diagonal = vec![0.0; 2 * norb * sectors];
        let mut blocks = Vec::new();
        let mut coherent = false;
        for sector in 0..sectors {
            let n = sector as f64 - (sectors / 2) as f64;
            let energy = (-n).mul_add(photon_ev.unwrap_or(0.0), energy_ev);
            if !energy.is_finite() {
                return Err(invalid("energy_ev", "nonfinite reservoir energy"));
            }
            let start = |spin: usize| (spin * sectors + sector) * norb;
            let value = match *self {
                Self::Fermi {
                    mu_ev, occupation, ..
                } => occupation.value(energy, mu_ev)?,
                Self::Nonthermal { filling, .. } => filling(energy),
                Self::Matrix { filling, .. } => {
                    let mut f = filling(energy)?;
                    coherent |= check_matrix(&mut f, 2 * norb)?;
                    for (i, x) in f.diag().iter().enumerate() {
                        diagonal[start(i / norb) + i % norb] = x.re;
                    }
                    blocks.push(f);
                    continue;
                }
            };
            if !(0.0..=1.0).contains(&value) {
                return Err(invalid("filling", "expected a scalar in [0, 1]"));
            }
            for spin in 0..2 {
                diagonal[start(spin)..start(spin) + norb].fill(value);
            }
        }
        let filling = if coherent {
            Filling::Coherent(blocks)
        } else {
            Filling::Diagonal(diagonal)
        };
        Ok(Injection { z, filling })
    }
}

// Return whether F has coherences. Use the same Hermitian representative for
// the spectral check and the contraction, including roundoff at the boundary.
fn check_matrix(f: &mut Array2<C>, size: usize) -> Result<bool> {
    const BOUNDS: std::ops::RangeInclusive<f64> = -1e-12..=1.0 + 1e-12;
    if f.dim() != (size, size) {
        return Err(invalid(
            "filling",
            format!("expected a {size}×{size} physical matrix"),
        ));
    }
    hermitian(f.view_mut(), "filling")?;
    let coherent = f.indexed_iter().any(|((i, j), &z)| i != j && z != C::ZERO);
    if f.diag().iter().any(|x| !BOUNDS.contains(&x.re))
        || (coherent
            && eigvalsh_v(f, UPLO::Lower)?
                .iter()
                .any(|v| !BOUNDS.contains(v)))
    {
        return Err(invalid("filling", "matrix eigenvalues must lie in [0, 1]"));
    }
    Ok(coherent)
}

impl Injection {
    pub(super) fn green(&self, h: ArrayView2<'_, C>) -> Result<KeldyshGreen> {
        let mut kernel = h.mapv(|x| -x);
        for d in kernel.diag_mut() {
            *d += self.z;
            if !d.is_finite() {
                return Err(invalid("energy_ev", "nonfinite resolvent diagonal"));
            }
        }
        let retarded = kernel.inv_into()?;
        finite(retarded.view(), "retarded")?;
        let lesser = self.lesser(&retarded);
        finite(lesser.view(), "lesser")?;
        Ok(KeldyshGreen { retarded, lesser })
    }

    fn lesser(&self, g: &Array2<C>) -> Array2<C> {
        let mut lesser = Array2::zeros(g.dim());
        let gamma = 2.0 * self.z.im;
        // F = F†, so (Γ G^R F)† = Γ F G^A. Scale before the final product.
        let weighted_conj = match &self.filling {
            Filling::Diagonal(d) => {
                // Use the same Dyson product even for scalar f. Subtracting
                // G^R from G^A can cancel away weak damping.
                if d.iter().all(|&x| x == 0.) {
                    return lesser;
                }
                Array2::from_shape_fn(g.dim(), |(i, j)| g[[i, j]].conj() * gamma * d[j])
            }
            Filling::Coherent(blocks) => {
                // Multiply only same-sector spin blocks; never pad F with photon zeros.
                let mut gf = Array2::zeros(g.dim());
                let norb = blocks[0].nrows() / 2;
                let orbitals = |i: usize| i * norb..(i + 1) * norb;
                for (sector, f) in blocks.iter().enumerate() {
                    let cols = |spin: usize| orbitals(spin * blocks.len() + sector);
                    for i in 0..2 {
                        for j in 0..2 {
                            general_mat_mul(
                                C::ONE,
                                &g.slice(s![.., cols(i)]),
                                &f.slice(s![orbitals(i), orbitals(j)]),
                                C::ONE,
                                &mut gf.slice_mut(s![.., cols(j)]),
                            );
                        }
                    }
                }
                gf.mapv_inplace(|x| x.conj() * gamma);
                gf
            }
        };
        general_mat_mul(C::I, g, &weighted_conj.t(), C::ZERO, &mut lesser);
        lesser
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn sidebands_sample_e_minus_nw_in_both_spin_blocks() -> Result<()> {
        let bath = KeldyshBath::Fermi {
            gamma_ev: 2.0,
            mu_ev: 0.0,
            occupation: Occupation::ZeroTemperature,
        };
        let h = Array2::from_diag(&array![-2., 0., 2., -2., 0., 2.].mapv(C::from));
        let g = bath.prepare(0., 1, 3, Some(2.))?.green(h.view())?;
        // The three occupations are 0, 1/2, 1, and Γ |G^R|² = 2/5, 2, 2/5.
        for (x, expected) in g.lesser.diag().iter().zip([0., 1., 0.4, 0., 1., 0.4]) {
            assert!((*x - C::I * expected).norm() < 1e-13);
        }
        Ok(())
    }

    #[test]
    fn coherent_sideband_is_a_propagated_rank_one_projector() -> Result<()> {
        let bath = KeldyshBath::Matrix {
            gamma_ev: 2.,
            filling: &|e| {
                let mut f = Array2::zeros((4, 4));
                if e < 0. {
                    // u = (1, i) on (up orbital 0, down orbital 1); F = uu†/2.
                    f[[0, 0]] = C::from(0.5);
                    f[[3, 3]] = C::from(0.5);
                    f[[0, 3]] = -C::I * 0.5;
                    f[[3, 0]] = C::I * 0.5;
                }
                Ok(f)
            },
        };
        let mut h = Array2::zeros((12, 12));
        h[[4, 11]] = C::new(1., 1.);
        h[[11, 4]] = C::new(1., -1.);
        let g = bath.prepare(0., 2, 3, Some(2.))?.green(h.view())?;
        // Only n=+1 injects. Inverting the 2×2 block by hand gives v = G^R u.
        let mut v = [C::ZERO; 12];
        v[4] = C::new(1., -2.) / 3.;
        v[11] = C::I / 3.;
        for ((i, j), &x) in g.lesser.indexed_iter() {
            assert!((x - C::I * v[i] * v[j].conj()).norm() < 1e-13);
        }
        Ok(())
    }

    #[test]
    fn scalar_filling_retains_weak_damping() -> Result<()> {
        let t = C::new(1., 1.);
        let h = array![[C::ZERO, t], [t.conj(), C::ZERO]];
        for (gamma_ev, det_sq) in [(2., 17.), (1e-20, 4.)] {
            let bath = KeldyshBath::Nonthermal {
                gamma_ev,
                filling: &|_| 0.25,
            };
            let g = bath.prepare(2., 1, 1, None)?.green(h.view())?;
            // (G^R G^A)_01 = 4t / |(2+iΓ/2)² - 2|².
            assert!((g.lesser[[0, 1]] / gamma_ev - C::I * t / det_sq).norm() < 1e-13);
        }
        Ok(())
    }

    #[test]
    fn reject_invalid_widths_energies_and_fillings() {
        for gamma_ev in [
            0.,
            -1.,
            f64::NAN,
            f64::INFINITY,
            f64::from_bits(1),
            f64::from_bits(3),
        ] {
            let bath = KeldyshBath::Nonthermal {
                gamma_ev,
                filling: &|_| 0.5,
            };
            assert!(bath.prepare(0., 1, 1, None).is_err());
        }
        for value in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
            let bath = KeldyshBath::Nonthermal {
                gamma_ev: 1.,
                filling: &|_| value,
            };
            assert!(bath.prepare(0., 1, 1, None).is_err());
        }
        let bath = KeldyshBath::Nonthermal {
            gamma_ev: 1.,
            filling: &|_| panic!("nonfinite energy reached callback"),
        };
        assert!(bath.prepare(0., 1, 5, Some(f64::MAX)).is_err());
        let half = C::from(0.5);
        for matrix in [
            Array2::eye(3),
            array![[half, C::from(f64::NAN)], [C::ZERO, half]],
            array![[half, C::I * 0.1], [C::ZERO, half]],
            array![[C::ZERO, C::I * 0.1], [-C::I * 0.1, half]],
            array![[C::ONE, C::I * 0.1], [-C::I * 0.1, half]],
        ] {
            let bath = KeldyshBath::Matrix {
                gamma_ev: 1.,
                filling: &|_| Ok(matrix.clone()),
            };
            assert!(bath.prepare(0., 1, 1, None).is_err());
        }
    }
}
