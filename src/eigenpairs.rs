//! Band-basis operators for electronic eigenstates.

use crate::{Result, TbError};
use ndarray::{Array1, Array2, Array3, ArrayRef2, Axis};
use num_complex::Complex64;

/// The sorted energies and their **row kets**, with a leading point axis on batches.
///
/// For electrons, `vectors[[n, a]] = <a|n>` in the Atom gauge. It follows that
/// `H Cᵀ = Cᵀ diag(E)` and `O_band = conj(C) O Cᵀ`, where `C = vectors`.
/// Rows may be a subset of the complete basis in a windowed solve. Projection
/// rejects a mismatched shape, nonfinite operator or nonfinite result.
///
/// Magnons return `NAMBU = true`: positive-frequency rows are normalized in the
/// indefinite bosonic metric, not the electronic inner product. Consequently the
/// electronic `transform` and `expectation` methods are unavailable for these rows.
///
/// ```compile_fail
/// use Rustb::prelude::*;
/// fn wrong_metric(m: &Magnon<2>) -> Rustb::Result<()> {
///     let states = m.eigenpairs(at(&ndarray::array![0., 0.]))?;
///     states.expectation(&ndarray::Array2::eye(m.basis_dim()))?;
///     Ok(())
/// }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Eigenpairs<E, V, const NAMBU: bool = false> {
    pub energies: E,
    pub vectors: V,
}

impl<E, V, const NAMBU: bool> Eigenpairs<E, V, NAMBU> {
    /// Move the two arrays out without copying.
    pub fn into_parts(self) -> (E, V) {
        (self.energies, self.vectors)
    }
}

fn check_operator(op: &ArrayRef2<Complex64>, basis: usize) -> Result<()> {
    if op.dim() != (basis, basis) {
        return Err(TbError::InvalidArrayShape {
            expected: vec![basis, basis],
            found: op.shape().to_vec(),
        });
    }
    if !op.iter().all(|z| z.is_finite()) {
        return Err(TbError::Other("operator entries must be finite".into()));
    }
    Ok(())
}

fn check_states(energies: &[usize], vectors: &[usize]) -> Result<()> {
    if energies != &vectors[..energies.len()] {
        return Err(TbError::InvalidArrayShape {
            expected: vectors[..energies.len()].to_vec(),
            found: energies.to_vec(),
        });
    }
    if vectors[vectors.len() - 2] > vectors[vectors.len() - 1] {
        return Err(TbError::Other(
            "more electronic bands than basis states".into(),
        ));
    }
    Ok(())
}

fn finite<D: ndarray::Dimension>(
    values: ndarray::Array<Complex64, D>,
) -> Result<ndarray::Array<Complex64, D>> {
    if values.iter().any(|z| !z.is_finite()) {
        return Err(TbError::Other("nonfinite band-basis operator".into()));
    }
    Ok(values)
}

fn transform(rows: &ArrayRef2<Complex64>, op: &ArrayRef2<Complex64>) -> Result<Array2<Complex64>> {
    finite(rows.mapv(|z| z.conj()).dot(&op.dot(&rows.t())))
}

// Only contract matching rows and columns for a diagonal observable. In
// particular, do not materialize a second full band-by-band matrix here.
fn expectation(
    rows: &ArrayRef2<Complex64>,
    op: &ArrayRef2<Complex64>,
) -> Result<Array1<Complex64>> {
    let applied = op.dot(&rows.t());
    finite(Array1::from_shape_fn(rows.nrows(), |i| {
        rows.row(i)
            .iter()
            .zip(applied.column(i))
            .map(|(c, v)| c.conj() * v)
            .sum()
    }))
}

impl Eigenpairs<Array1<f64>, Array2<Complex64>> {
    /// Project any finite basis operator into the selected bands: `conj(C) O Cᵀ`.
    /// Supply the same basis order and gauge as the kets.
    pub fn transform(&self, operator: &ArrayRef2<Complex64>) -> Result<Array2<Complex64>> {
        check_states(self.energies.shape(), self.vectors.shape())?;
        check_operator(operator, self.vectors.ncols())?;
        transform(&self.vectors, operator)
    }

    /// Compute `<n|O|n>` for each selected band. Complex values are retained
    /// because a user-supplied operator need not be Hermitian.
    pub fn expectation(&self, operator: &ArrayRef2<Complex64>) -> Result<Array1<Complex64>> {
        check_states(self.energies.shape(), self.vectors.shape())?;
        check_operator(operator, self.vectors.ncols())?;
        expectation(&self.vectors, operator)
    }
}

impl Eigenpairs<Array2<f64>, Array3<Complex64>> {
    /// Project one common operator at each point, returning `(nk, nband, nband)`.
    pub fn transform(&self, operator: &ArrayRef2<Complex64>) -> Result<Array3<Complex64>> {
        let (nk, n, basis) = self.vectors.dim();
        check_states(self.energies.shape(), self.vectors.shape())?;
        check_operator(operator, basis)?;
        let mut out = Array3::zeros((nk, n, n));
        for (mut dst, rows) in out.outer_iter_mut().zip(self.vectors.outer_iter()) {
            dst.assign(&transform(&rows, operator)?);
        }
        Ok(out)
    }

    /// Compute the diagonal for one common operator, in `(point, band)` order.
    pub fn expectation(&self, operator: &ArrayRef2<Complex64>) -> Result<Array2<Complex64>> {
        check_states(self.energies.shape(), self.vectors.shape())?;
        check_operator(operator, self.vectors.len_of(Axis(2)))?;
        let mut out = Array2::zeros(self.energies.dim());
        for (mut dst, rows) in out.outer_iter_mut().zip(self.vectors.outer_iter()) {
            dst.assign(&expectation(&rows, operator)?);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Model, Solve, at, on};
    use ndarray::{array, s};
    use num_complex::Complex64 as C;

    #[test]
    fn reject_impossible_band_counts_and_overflows() -> Result<()> {
        // No allocation for the empty point axis. Squaring n would overflow.
        let n = 1usize << (usize::BITS / 2);
        let bad: Eigenpairs<_, _> = Eigenpairs {
            energies: Array2::zeros((0, n)),
            vectors: Array3::zeros((0, n, 1)),
        };
        assert!(bad.transform(&Array2::eye(1)).is_err());
        let mut m = Model::<false, 1>::new(array![[1.]], array![[0.], [0.]], None)?;
        m.set_hop(1., 0, 1, &array![0], None)?;
        let op = Array2::from_elem((2, 2), C::new(f64::MAX, 0.));
        let mut point = m.eigenpairs(at(&array![0.]))?;
        let batch = m.eigenpairs(on(&array![[0.]]))?;
        assert!(point.transform(&op).is_err());
        assert!(point.expectation(&op).is_err());
        assert!(batch.transform(&op).is_err());
        assert!(batch.expectation(&op).is_err());
        point.vectors[[0, 0]] = C::new(f64::NAN, 0.);
        assert!(point.transform(&Array2::eye(2)).is_err());
        Ok(())
    }

    #[test]
    fn complex_operator_and_strided_queries_preserve_row_kets() -> Result<()> {
        let mut m = Model::<false, 1>::new(array![[1.]], array![[0.], [0.]], None)?;
        m.set_hop(C::new(0., -1.), 0, 1, &array![0], None)?;
        let points = array![[0., 0.25, 0.5], [0., 0., 0.]];
        let strided = points.slice(s![0..1, ..;-1]).reversed_axes();
        let query = on(&strided);
        assert_eq!(query.points.as_ptr(), strided.as_ptr());
        let states = m.eigenpairs(query.parallel())?;
        let op = array![[C::ZERO, C::ONE], [C::ZERO, C::ZERO]];
        let expected = array![C::new(0., -0.5), C::new(0., 0.5)];
        let diagonal = states.expectation(&op)?;
        let full = states.transform(&op)?;
        for (i, k) in strided.outer_iter().enumerate() {
            let point = at(&k);
            assert_eq!(point.k.as_ptr(), k.as_ptr());
            let single = m.eigenpairs(point)?;
            let projected = single.transform(&op)?;
            for (j, row) in single.vectors.outer_iter().enumerate() {
                for (l, col) in single.vectors.outer_iter().enumerate() {
                    assert!((projected[[j, l]] - row[0].conj() * col[1]).norm() < 1e-12);
                }
                assert!((diagonal[[i, j]] - expected[j]).norm() < 1e-12);
                assert!((full[[i, j, j]] - expected[j]).norm() < 1e-12);
            }
            let selected = m.eigenpairs(point.window(0., 2., 0.))?;
            assert!((selected.expectation(&op)?[0] - expected[1]).norm() < 1e-12);
            let empty = m.eigenpairs(point.window(2., 3., 0.))?;
            assert_eq!(empty.transform(&op)?.dim(), (0, 0));
            assert!(empty.expectation(&op)?.is_empty());
        }
        let mut empty = m.eigenpairs(on(&Array2::zeros((0, 1))))?;
        assert_eq!(empty.transform(&op)?.dim(), (0, 2, 2));
        assert!(empty.expectation(&Array2::eye(1)).is_err());
        assert!(empty.transform(&op.slice(s![0..1, ..])).is_err());
        assert!(
            empty
                .transform(&Array2::from_elem((2, 2), C::new(f64::NAN, 0.)))
                .is_err()
        );
        empty.energies = Array2::zeros((1, 2));
        assert!(empty.expectation(&op).is_err());
        Ok(())
    }
}
