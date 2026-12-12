//! Model construction and Hamiltonian setup.
//!
//! A hopping is stored as $\langle i,\mathbf{0} | \hat{H} | j,\mathbf{R} \rangle$.
//! Orbital positions are fractional; lattice translations are integer multiples
//! of the primitive vectors. Edits maintain the Hermitian conjugate at `-R` and
//! reject invalid inputs before writing either term.
//!
//! ```rust
//! use ndarray::{arr1, arr2, array};
//! use Rustb::*;
//!
//! # fn main() -> Result<()> {
//! let mut chain = Model::<false, 1>::new(array![[1.0]], array![[0.0]], None)?;
//! chain.set_onsite(&arr1(&[0.1]), None)?;
//! chain.set_hop(-1.0, 0, 0, &array![1], None)?;
//! chain.add_hop(-0.2, 0, 0, &array![2], None)?;
//! assert_eq!(chain.hamR.nrows(), 5); // 0, +-1, +-2
//!
//! // Spin decoration: None is the identity term, Some(axis) a Pauli term.
//! let mut spinful = Model::<true, 1>::new(array![[1.0]], array![[0.0]], None)?;
//! spinful.add_hop(0.1, 0, 0, &array![1], SpinDirection::Z)?;
//!
//! let mut doubled = chain.make_supercell(&arr2(&[[2.0]]))?;
//! assert_eq!(doubled.norb(), 2 * chain.norb());
//! doubled.remove_orb(&[1])?;
//! assert_eq!(doubled.norb(), 1);
//! # Ok(())
//! # }
//! ```

use super::{Model, RMatrixData, SpinDirection, utils::find_R};
use crate::atom_struct::{Atom, OrbProj};
use crate::error::{Result, TbError, check_array_size};
use ndarray::*;
use num_complex::Complex;
use std::iter::once;

enum Edit {
    Set(Option<SpinDirection>),
    Add(Option<SpinDirection>),
    // add_element, unlike add_hop, overwrites a single full-basis entry.
    Element,
}

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Model<SPIN, DIM, R> {
    /// Create a tight-binding model with one fractional centre per orbital.
    ///
    /// `lat` is a square `DIM × DIM` matrix of lattice vectors (rows) and
    /// `orb` has shape `(norb, DIM)`. Spinful models copy these common centres
    /// into both spin blocks, ordered as all ↑ then all ↓. Use
    /// [`Self::from_state_centres`] to supply distinct up/down centres.
    ///
    /// The Hamiltonian starts with a single zero block at `R = 0`. The default
    /// position matrix, if present, is diagonal in the Cartesian centres.
    /// `atom = None` creates an orbital-only model; Rustb does not invent
    /// atomic species or treat Wannier centres as crystallographic sites.
    ///
    /// # Errors
    /// Rejects invalid geometry, dimensions, basis sizes and atom metadata.
    ///
    /// # Examples
    ///
    /// Create a 2D graphene model:
    ///
    /// ```
    /// use ndarray::*;
    /// use Rustb::*;
    /// let lat = array![[1.0, 0.0], [-0.5, 3_f64.sqrt() / 2.0]];
    /// let orb = array![[1.0 / 3.0, 2.0 / 3.0], [2.0 / 3.0, 1.0 / 3.0]];
    /// let model = Model::<false, 2>::new(lat, orb, None)?;
    /// # Ok::<(), TbError>(())
    /// ```
    ///
    /// Create a spinful model with explicit atoms:
    ///
    /// ```
    /// use ndarray::*;
    /// use Rustb::*;
    /// let atom = Atom::with_orbitals(array![0.0, 0.0, 0.0], AtomType::H, [OrbitalId::new(0)]);
    /// let model = Model::<true>::new(Array2::eye(3), array![[0.0, 0.0, 0.0]], Some(vec![atom]))?;
    /// assert_eq!(model.nsta(), 2);
    /// # Ok::<(), TbError>(())
    /// ```
    pub fn new(lat: Array2<f64>, orb: Array2<f64>, atom: Option<Vec<Atom>>) -> Result<Self> {
        let centres = if SPIN {
            ndarray::concatenate(Axis(0), &[orb.view(), orb.view()])?
        } else {
            orb
        };
        Self::from_state_centres(lat, centres, atom)
    }

    /// Construct from one fractional centre per basis state, without copying
    /// or identifying corresponding spin centres. Spinful input has `2 * N`
    /// rows in `(up_0, ..., up_{N-1}, down_0, ..., down_{N-1})` order.
    /// Atom orbital IDs and projection labels refer to the `N` paired slots.
    /// Spinless input has `N` rows, as in [`Self::new`].
    ///
    /// The default position matrix uses each state's own Cartesian centre.
    /// Odd spinful row counts and invalid geometry are rejected.
    pub fn from_state_centres(
        lat: Array2<f64>,
        orb: Array2<f64>,
        atom: Option<Vec<Atom>>,
    ) -> Result<Self> {
        let nsta = orb.nrows();
        if SPIN && !nsta.is_multiple_of(2) {
            return Err(TbError::InvalidModelInvariant {
                invariant: "spinor_centre_count",
                message: format!("spinful centres require 2 * N rows, found {nsta}"),
            });
        }
        let norb = if SPIN { nsta / 2 } else { nsta };
        if lat.ncols() != DIM || lat.nrows() != DIM {
            return Err(TbError::LatticeDimensionError {
                expected: DIM,
                actual: if lat.ncols() != DIM {
                    lat.ncols()
                } else {
                    lat.nrows()
                },
            });
        }
        // from_orb multiplies orb by lat, so check dimensions before that dot.
        if orb.ncols() != DIM {
            return Err(TbError::InvalidModelInvariant {
                invariant: "orbital_position_shape",
                message: format!("expected {DIM} columns, found {}", orb.ncols()),
            });
        }
        check_array_size::<Complex<f64>>(&[if R::HAS_RMATRIX { DIM } else { 1 }, nsta, nsta])?;
        let model = Model {
            rmatrix: R::from_orb(&orb, &lat, norb, SPIN, DIM),
            lat,
            orb,
            orb_projection: vec![OrbProj::s; norb],
            atoms: atom.unwrap_or_default(),
            ham: Array3::zeros((1, nsta, nsta)),
            hamR: Array2::zeros((1, DIM)),
        };
        model.validate()?;
        Ok(model)
    }

    /// Set the orbital projections for every orbital in the model.
    ///
    /// Orbital projections determine the angular-momentum character of each
    /// orbital (e.g., `s`, `px`, `dxy`). They are needed for Slater-Koster
    /// interpolation, Wannier90 import, and operations that depend on orbital
    /// symmetry. Returns [`TbError::DimensionMismatch`] without changing the
    /// projections if `proj.len()` differs from `self.norb()`.
    ///
    /// ```
    /// use ndarray::*;
    /// use Rustb::*;
    /// let mut model = Model::<false>::new(
    ///     Array2::eye(3), array![[0.0, 0.0, 0.0], [0.5, 0.5, 0.0]], None,
    /// )?;
    /// model.set_projection(&[OrbProj::pz, OrbProj::pz])?;
    /// # Ok::<(), TbError>(())
    /// ```
    pub fn set_projection(&mut self, proj: &[OrbProj]) -> Result<()> {
        if proj.len() != self.norb() {
            return Err(TbError::DimensionMismatch {
                context: "orbital projections".into(),
                expected: self.norb(),
                found: proj.len(),
            });
        }
        proj.clone_into(&mut self.orb_projection);
        Ok(())
    }

    /// Set a hopping $\langle i,\mathbf{0}|\hat H|j,\mathbf R\rangle$ and its
    /// Hermitian conjugate at `-R`. A diagonal on-site amplitude (`i == j` and
    /// `R = 0`) must be real and is written only once.
    ///
    /// `ind_i` and `ind_j` are orbital indices in `0..norb()`, without spin
    /// doubling. `R` contains `DIM` integer cell translations. For spinful
    /// models `pauli` selects the entries to overwrite: `None` writes `tmp`
    /// to both spin diagonals; [`SpinDirection::Z`] writes `(tmp, -tmp)`;
    /// [`SpinDirection::X`] writes `tmp` to both spin off-diagonals;
    /// [`SpinDirection::Y`] writes `(-i tmp, i tmp)` to `(↑↓, ↓↑)`.
    /// To superpose contributions on the same entries use [`Self::add_hop`].
    ///
    /// # Errors
    /// Returns [`TbError::SpinNotAllowed`] for spin decoration on a spinless
    /// model, [`TbError::InvalidOrbitalId`] for an out-of-bounds index, and
    /// [`TbError::OnsiteHoppingMustBeReal`] for complex diagonal on-site terms.
    /// Also rejects nonfinite amplitudes, incorrect translation lengths,
    /// unrepresentable `-R`, missing conjugate blocks and inconsistent storage.
    /// An error leaves the model unchanged.
    ///
    /// ```
    /// use ndarray::array;
    /// use Rustb::*;
    /// let mut model = Model::<false, 1>::new(array![[1.0]], array![[0.0]], None)?;
    /// model.set_hop(-1.0, 0, 0, &array![1], None)?;
    /// model.set_hop(0.0, 0, 0, &array![0], None)?;
    /// # Ok::<(), TbError>(())
    /// ```
    pub fn set_hop<T: Data<Elem = isize>, U: Into<Complex<f64>>>(
        &mut self,
        tmp: U,
        ind_i: usize,
        ind_j: usize,
        r: &ArrayBase<T, Ix1>,
        pauli: impl Into<Option<SpinDirection>>,
    ) -> Result<()> {
        self.edit_hops(
            r.view(),
            once((ind_i, ind_j, tmp.into())),
            Edit::Set(pauli.into()),
        )
    }

    /// Accumulate a hopping and its conjugate without overwriting existing
    /// contributions. See [`Self::set_hop`] for the parameters and errors.
    /// An addition that would produce nonfinite entries is also rejected.
    ///
    /// ```
    /// use ndarray::array;
    /// use num_complex::Complex;
    /// use Rustb::*;
    /// let mut model = Model::<false, 1>::new(array![[1.0]], array![[0.0]], None)?;
    /// model.set_hop(-1.0, 0, 0, &array![1], None)?;
    /// model.add_hop(Complex::new(0.0, 0.1), 0, 0, &array![1], None)?;
    /// # Ok::<(), TbError>(())
    /// ```
    pub fn add_hop<T: Data<Elem = isize>, U: Into<Complex<f64>>>(
        &mut self,
        tmp: U,
        ind_i: usize,
        ind_j: usize,
        r: &ArrayBase<T, Ix1>,
        pauli: impl Into<Option<SpinDirection>>,
    ) -> Result<()> {
        self.edit_hops(
            r.view(),
            once((ind_i, ind_j, tmp.into())),
            Edit::Add(pauli.into()),
        )
    }

    /// Overwrite one full-basis matrix element and its Hermitian conjugate,
    /// bypassing Pauli decoration. Unlike [`Self::add_hop`], this does **not**
    /// accumulate. Both indices must be in `0..nsta()`; out-of-range state
    /// indices return [`TbError::DimensionMismatch`]. Other errors are as for
    /// [`Self::set_hop`].
    ///
    /// ```
    /// use ndarray::*;
    /// use num_complex::Complex;
    /// use Rustb::*;
    /// let mut model = Model::<true, 2>::new(Array2::eye(2), array![[0.0, 0.0]], None)?;
    /// // Spin-flip hopping: <up,0|H|down,R=(1,0)> = 0.5
    /// model.add_element(Complex::new(0.5, 0.0), 0, 1, &array![1, 0])?;
    /// # Ok::<(), TbError>(())
    /// ```
    pub fn add_element(
        &mut self,
        tmp: Complex<f64>,
        ind_i: usize,
        ind_j: usize,
        r: &Array1<isize>,
    ) -> Result<()> {
        self.edit_hops(r.view(), once((ind_i, ind_j, tmp)), Edit::Element)
    }

    /// Set all on-site energies. `tmp` must contain one finite real amplitude
    /// per orbital, with spin decoration as in [`Self::set_hop`]. The entire
    /// array is checked before any matrix element is modified.
    ///
    /// ```
    /// use ndarray::array;
    /// use Rustb::*;
    /// let mut model = Model::<false, 1>::new(array![[1.0]], array![[0.0], [0.5]], None)?;
    /// model.set_onsite(&array![1.0, -1.0], None)?;
    /// # Ok::<(), TbError>(())
    /// ```
    pub fn set_onsite(
        &mut self,
        tmp: &Array1<f64>,
        pauli: impl Into<Option<SpinDirection>>,
    ) -> Result<()> {
        self.edit_onsite(tmp, Edit::Set(pauli.into()))
    }

    /// Add to all on-site energies. See [`Self::set_onsite`] for the input
    /// requirements and [`Self::add_hop`] for the accumulation semantics.
    ///
    /// ```
    /// use ndarray::array;
    /// use Rustb::*;
    /// let mut model = Model::<false, 1>::new(array![[1.0]], array![[0.0]], None)?;
    /// model.set_onsite(&array![1.0], None)?;
    /// model.add_onsite(&array![0.5], None)?;
    /// assert_eq!(model.ham[[0, 0, 0]].re, 1.5);
    /// # Ok::<(), TbError>(())
    /// ```
    pub fn add_onsite(
        &mut self,
        tmp: &Array1<f64>,
        pauli: impl Into<Option<SpinDirection>>,
    ) -> Result<()> {
        self.edit_onsite(tmp, Edit::Add(pauli.into()))
    }

    /// Set the on-site energy of orbital `ind`. Equivalent to [`Self::set_hop`]
    /// with both indices `ind` and the zero translation.
    ///
    /// ```
    /// use ndarray::array;
    /// use Rustb::*;
    /// let mut model = Model::<false, 1>::new(array![[1.0]], array![[0.0], [0.5]], None)?;
    /// model.set_onsite_one(1.0, 0, None)?;
    /// model.set_onsite_one(-1.0, 1, None)?;
    /// # Ok::<(), TbError>(())
    /// ```
    pub fn set_onsite_one(
        &mut self,
        tmp: f64,
        ind: usize,
        pauli: impl Into<Option<SpinDirection>>,
    ) -> Result<()> {
        self.set_hop(tmp, ind, ind, &ArrayView1::from(&[0; DIM][..]), pauli)
    }

    /// Zero a hopping and its conjugate, including the selected spin entries.
    /// This is [`Self::set_hop`] with amplitude zero; translation rows remain.
    ///
    /// ```
    /// use ndarray::array;
    /// use Rustb::*;
    /// let mut model = Model::<false, 1>::new(array![[1.0]], array![[0.0]], None)?;
    /// model.set_hop(-1.0, 0, 0, &array![1], None)?;
    /// model.del_hop(0, 0, &array![1], None)?;
    /// # Ok::<(), TbError>(())
    /// ```
    pub fn del_hop(
        &mut self,
        ind_i: usize,
        ind_j: usize,
        r: &Array1<isize>,
        pauli: impl Into<Option<SpinDirection>>,
    ) -> Result<()> {
        self.set_hop(0.0, ind_i, ind_j, r, pauli)
    }

    fn edit_onsite(&mut self, values: &Array1<f64>, edit: Edit) -> Result<()> {
        if values.len() != self.norb() {
            return Err(TbError::DimensionMismatch {
                context: "on-site energies".into(),
                expected: self.norb(),
                found: values.len(),
            });
        }
        let hops = values
            .iter()
            .enumerate()
            .map(|(i, &value)| (i, i, Complex::from(value)));
        self.edit_hops(ArrayView1::from(&[0; DIM][..]), hops, edit)
    }

    // Each call edits one hopping or the distinct diagonal orbitals at R = 0.
    // Only check the touched entries and synchronized shapes: validate() would
    // rescan every dense matrix and invert the lattice after every edit.
    fn edit_hops(
        &mut self,
        r: ArrayView1<'_, isize>,
        hops: impl Iterator<Item = (usize, usize, Complex<f64>)> + Clone,
        edit: Edit,
    ) -> Result<()> {
        let pauli = match edit {
            Edit::Set(p) | Edit::Add(p) => p,
            Edit::Element => None,
        };
        if !SPIN && let Some(axis) = pauli {
            return Err(TbError::SpinNotAllowed(axis));
        }
        if r.len() != DIM {
            return Err(TbError::RVectorLengthError {
                expected: DIM,
                actual: r.len(),
            });
        }
        let n = self.nsta();
        let nr = self.hamR.nrows();
        if n == 0 {
            return Err(TbError::NoOrbitals);
        }
        if (SPIN && !n.is_multiple_of(2))
            || self.hamR.ncols() != DIM
            || self.ham.dim() != (nr, n, n)
            || (R::HAS_RMATRIX && self.rmatrix.as_array4().dim() != (nr, DIM, n, n))
        {
            return Err(TbError::InvalidModelInvariant {
                invariant: "hopping_storage",
                message: "state, translation, hopping and position matrix dimensions must agree"
                    .into(),
            });
        }
        let norb = self.norb();
        let zero = r.iter().all(|&v| v == 0);
        for (i, j, value) in hops.clone() {
            let index = i.max(j);
            if matches!(edit, Edit::Element) {
                if index >= n {
                    return Err(TbError::DimensionMismatch {
                        context: "state indices".into(),
                        expected: n,
                        found: index,
                    });
                }
            } else if index >= norb {
                return Err(TbError::InvalidOrbitalId { index, norb });
            }
            if zero && i == j && value.im != 0.0 {
                return Err(TbError::OnsiteHoppingMustBeReal(value));
            }
        }
        let mut negative = [0; DIM];
        for (out, &v) in negative.iter_mut().zip(&r) {
            *out = v
                .checked_neg()
                .ok_or_else(|| TbError::InvalidModelInvariant {
                    invariant: "translation_overflow",
                    message: format!("translation component {v} has no representable negation"),
                })?;
        }
        let negative = ArrayView1::from(&negative[..]);
        let forward = find_R(&self.hamR, &r);
        let reverse = if zero {
            forward
        } else {
            find_R(&self.hamR, &negative)
        };
        let (ir, inv) = match (forward, reverse) {
            (Some(a), Some(b)) => (a, b),
            (None, None) => (nr, nr + usize::from(!zero)),
            _ => {
                return Err(TbError::MissingHermitianConjugateHopping {
                    r: if forward.is_some() {
                        r.to_owned()
                    } else {
                        negative.to_owned()
                    },
                });
            }
        };

        // Expand each decorated entry and then conjugate-transpose it. On-site
        // spin blocks are self-adjoint already, including the two σ_y entries.
        let paired = SPIN && !matches!(edit, Edit::Element);
        let changes = hops.flat_map(|(i, j, t)| {
            let spin_terms = match pauli {
                None => [(i, j, t), (i + norb, j + norb, t)],
                Some(SpinDirection::Z) => [(i, j, t), (i + norb, j + norb, -t)],
                Some(SpinDirection::X) => [(i, j + norb, t), (i + norb, j, t)],
                Some(SpinDirection::Y) => {
                    let it = Complex::new(-t.im, t.re);
                    [(i, j + norb, -it), (i + norb, j, it)]
                }
            };
            let mirror = !zero || i != j;
            spin_terms
                .into_iter()
                .take(1 + usize::from(paired))
                .flat_map(move |(a, b, v)| {
                    [([ir, a, b], v), ([inv, b, a], v.conj())]
                        .into_iter()
                        .take(1 + usize::from(mirror))
                })
        });
        // Replay the small iterator rather than allocating a journal per hop.
        let add = matches!(edit, Edit::Add(_)) && ir < nr;
        for (index, value) in changes.clone() {
            let result = if add { self.ham[index] + value } else { value };
            if !result.is_finite() {
                return Err(TbError::InvalidModelInvariant {
                    invariant: "finite_hamiltonian",
                    message: format!("nonfinite matrix element at {index:?}"),
                });
            }
        }
        if ir == nr {
            // Check final shapes before the first push, including a missing
            // origin (one row, not a duplicate +/- pair).
            let count = 1 + usize::from(!zero);
            check_array_size::<Complex<f64>>(&[
                nr + count,
                if R::HAS_RMATRIX { DIM } else { 1 },
                n,
                n,
            ])?;
            let block = Array2::zeros((n, n));
            let position = R::HAS_RMATRIX.then(|| Array3::zeros((DIM, n, n)));
            for vector in [r, negative].into_iter().take(count) {
                self.ham.push(Axis(0), block.view())?;
                self.hamR.push_row(vector)?;
                if let Some(ref position) = position {
                    self.rmatrix
                        .as_array4_mut()
                        .push(Axis(0), position.view())?;
                }
            }
        }
        for (index, value) in changes {
            if add {
                self.ham[index] += value;
            } else {
                self.ham[index] = value;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HasRMatrix;

    #[test]
    fn invalid_edits_do_not_change_entries_or_support() {
        let mut model =
            Model::<false, 1, HasRMatrix>::new(array![[1.]], array![[0.], [0.5]], None).unwrap();
        model.set_onsite(&array![1., f64::MAX], None).unwrap();
        model.set_projection(&[OrbProj::px, OrbProj::py]).unwrap();
        let before = model.clone();
        assert!(matches!(
            model.set_projection(&[OrbProj::s]),
            Err(TbError::DimensionMismatch {
                expected: 2,
                found: 1,
                ..
            })
        ));
        assert_eq!(model.orb_projection, before.orb_projection);
        let z = SpinDirection::Z;
        for result in [
            model.add_hop(1., 0, 1, &array![1], z),
            model.set_hop(1., 0, 1, &array![1], z),
            model.del_hop(0, 1, &array![1], z),
            model.set_onsite_one(1., 0, z),
            model.set_onsite(&array![1., 2.], z),
            model.add_onsite(&array![1., 2.], z),
        ] {
            assert!(matches!(
                result,
                Err(TbError::SpinNotAllowed(SpinDirection::Z))
            ));
        }
        assert!(matches!(
            model.del_hop(1, 2, &array![1], None),
            Err(TbError::InvalidOrbitalId { index: 2, .. })
        ));
        assert!(matches!(
            model.set_hop(1., 0, 1, &array![1, 0], None),
            Err(TbError::RVectorLengthError { .. })
        ));
        assert!(matches!(
            model.add_hop(Complex::<f64>::i(), 0, 0, &array![0], None),
            Err(TbError::OnsiteHoppingMustBeReal(_))
        ));
        assert!(model.set_onsite_one(1., usize::MAX, None).is_err());
        assert!(model.set_onsite(&array![2.], None).is_err());
        assert!(model.set_onsite(&array![2., f64::NAN], None).is_err());
        assert!(model.add_onsite(&array![2., f64::MAX], None).is_err());
        assert!(
            model
                .add_hop(f64::INFINITY, 0, 1, &array![3], None)
                .is_err()
        );
        assert!(model.add_hop(1., 0, 1, &array![isize::MIN], None).is_err());
        assert!(
            model
                .add_element(1.0.into(), 0, 1, &array![isize::MIN])
                .is_err()
        );
        assert_eq!(model.ham, before.ham);
        assert_eq!(model.hamR, before.hamR);
        assert_eq!(model.rmatrix.0, before.rmatrix.0);
    }

    #[test]
    fn missing_partner_or_malformed_position_storage_prevents_writes() {
        let mut model =
            Model::<false, 1, HasRMatrix>::new(array![[1.]], array![[0.]], None).unwrap();
        model.set_hop(1., 0, 0, &array![2], None).unwrap();
        model.hamR[[2, 0]] = -3;
        let before = model.clone();
        for r in [2, -2, 3, -3] {
            assert!(matches!(
                model.add_hop(2., 0, 0, &array![r], None),
                Err(TbError::MissingHermitianConjugateHopping { .. })
            ));
        }
        assert_eq!(model.rmatrix.0, before.rmatrix.0);
        model.rmatrix.0 = Array4::zeros((1, 1, 1, 1));
        assert!(model.set_hop(3., 0, 0, &array![4], None).is_err());
        assert_eq!(model.ham, before.ham);
        assert_eq!(model.hamR, before.hamR);
    }

    #[test]
    fn spin_flip_hoppings_conjugate_transpose_without_doubling_onsite() {
        let mut model = Model::<true, 1>::new(array![[1.]], array![[0.], [0.5]], None).unwrap();
        let y = SpinDirection::Y;
        model.add_onsite(&array![2., -3.], y).unwrap();
        assert_eq!(model.ham[[0, 0, 2]], Complex::new(0., -2.));
        assert_eq!(model.ham[[0, 3, 1]], Complex::new(0., -3.));
        let t = Complex::new(0.75, -0.25);
        model.set_hop(t, 0, 1, &array![1], y).unwrap();
        let it = Complex::<f64>::i() * t;
        assert_eq!(model.ham[[1, 0, 3]], -it);
        assert_eq!(model.ham[[1, 2, 1]], it);
        assert_eq!(model.ham[[2, 3, 0]], -it.conj());
        assert_eq!(model.ham[[2, 1, 2]], it.conj());
        model.del_hop(0, 1, &array![1], y).unwrap();
        assert!(
            model
                .ham
                .slice(s![1.., .., ..])
                .iter()
                .all(|z| *z == Complex::default())
        );
    }
}
