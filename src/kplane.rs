//! k-plane generation for Fermi surface calculations.
//!
//! [`KPlane`] and [`gen_kplane`] sample a uniform 2D grid defined by a
//! fractional reciprocal origin and two spanning vectors.
//!
//! # Examples
//!
//! ```rust
//! use ndarray::{array, Array2};
//! use Rustb::*;
//!
//! # fn main() -> Result<()> {
//! let origin = [0.0, 0.0, 0.0];
//! let v1 = [0.5, 0.0, 0.0];
//! let v2 = [0.0, 0.5, 0.0];
//! let plane = KPlane::new(origin, v1, v2, [11, 11])?;
//! assert_eq!(plane.dim(), (121, 3));
//!
//! let model = Model::<false, 3>::new(Array2::eye(3), array![[0.0, 0.0, 0.0]], None)?;
//! let bands = model.energies(on(&plane).parallel())?;
//! assert_eq!(bands.dim(), (121, 1));
//! # Ok(())
//! # }
//! ```

use crate::error::{Result, TbError};
use ndarray::{Array1, Array2, arr1};

/// Uniform sampling of a reciprocal-space plane in `DIM` dimensions.
/// The **first** vector varies fastest, as in [`gen_kplane`].
#[derive(Clone, Debug, PartialEq)]
pub struct KPlane<const DIM: usize> {
    shape: [usize; 2],
    points: Array2<f64>,
    // Differences of samples can lose a narrow plane's orientation when
    // the origin is large compared to its spans.
    pub(crate) spans: [[f64; DIM]; 2],
}

impl<const DIM: usize> KPlane<DIM> {
    /// Sample `origin + (i / n1) * vec1 + (j / n2) * vec2` for `shape = [n1, n2]`.
    /// Upper edges are excluded. Dimensions and counts must be positive, and
    /// coordinates must be finite.
    pub fn new(
        origin: [f64; DIM],
        vec1: [f64; DIM],
        vec2: [f64; DIM],
        shape: [usize; 2],
    ) -> Result<Self> {
        let points = gen_kplane(
            &arr1(&origin),
            &arr1(&vec1),
            &arr1(&vec2),
            shape[0],
            shape[1],
        )?;
        Ok(Self {
            shape,
            points,
            spans: [vec1, vec2],
        })
    }

    /// Point counts along the two spanning vectors.
    pub fn shape(&self) -> &[usize; 2] {
        &self.shape
    }

    /// Borrow the `(n1 * n2, DIM)` matrix, also accepted by [`crate::on`].
    pub fn points(&self) -> &Array2<f64> {
        &self.points
    }
}

impl<const DIM: usize> std::ops::Deref for KPlane<DIM> {
    type Target = Array2<f64>;

    fn deref(&self) -> &Self::Target {
        &self.points
    }
}

/// Generate k-points on a plane in reciprocal space.
///
/// Points are generated as:
///
/// ```math
/// \mathbf{k}(i,j) = \text{origin} + \frac{i}{n_1}\mathbf{v}_1 + \frac{j}{n_2}\mathbf{v}_2
/// ```
///
/// for `i = 0..n1`, `j = 0..n2`. The first direction (`vec1`) varies fastest
/// (row-major order: `index = i + j * n1`).
///
/// # Arguments
/// * `origin` - Origin of the plane (fractional reciprocal coordinates)
/// * `vec1` - First spanning vector (fractional reciprocal coordinates)
/// * `vec2` - Second spanning vector (fractional reciprocal coordinates)
/// * `n1` - Number of sample points along `vec1`
/// * `n2` - Number of sample points along `vec2`
///
/// # Returns
/// `Result<Array2<f64>>` of shape `(n1 * n2, dim)` where `dim = origin.len()`.
///
/// # Errors
/// Returns `TbError::KVectorLengthMismatch` if `origin`, `vec1`, `vec2` have
/// different lengths. Rejects empty dimensions, zero sample counts, non-finite
/// coordinates and output sizes that overflow the addressable array size.
#[inline(always)]
pub fn gen_kplane(
    origin: &Array1<f64>,
    vec1: &Array1<f64>,
    vec2: &Array1<f64>,
    n1: usize,
    n2: usize,
) -> Result<Array2<f64>> {
    let dim = origin.len();
    for vector in [vec1, vec2] {
        if vector.len() != dim {
            return Err(TbError::KVectorLengthMismatch {
                expected: dim,
                actual: vector.len(),
            });
        }
    }
    if dim == 0 || n1 == 0 || n2 == 0 {
        return Err(TbError::Other(
            "k-plane dimensions and sample counts must be positive".into(),
        ));
    }
    if origin
        .iter()
        .chain(vec1.iter())
        .chain(vec2.iter())
        .any(|x| !x.is_finite())
    {
        return Err(TbError::Other("k-plane coordinates must be finite".into()));
    }
    let nk = n1
        .checked_mul(n2)
        .filter(|&n| {
            n.checked_mul(dim)
                .and_then(|n| n.checked_mul(size_of::<f64>()))
                .is_some_and(|bytes| bytes <= isize::MAX as usize)
        })
        .ok_or_else(|| {
            TbError::Other("k-plane output size exceeds the addressable array size".into())
        })?;
    let mut kvec = Array2::<f64>::zeros((nk, dim));

    let n1_f = n1 as f64;
    let n2_f = n2 as f64;

    for j in 0..n2 {
        for i in 0..n1 {
            let idx = i + j * n1;
            let ti = i as f64 / n1_f;
            let tj = j as f64 / n2_f;
            for d in 0..dim {
                let x = origin[d] + ti * vec1[d] + tj * vec2[d];
                if !x.is_finite() {
                    return Err(TbError::Other("k-plane coordinate overflow".into()));
                }
                kvec[[idx, d]] = x;
            }
        }
    }

    Ok(kvec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn typed_plane_borrows_points_in_first_vector_fastest_order() {
        let plane = KPlane::new([1.0, 2.0], [2.0, 0.0], [0.0, -3.0], [2, 3]).unwrap();
        assert_eq!(plane.shape(), &[2, 3]);
        assert_eq!(
            plane.points(),
            &array![
                [1.0, 2.0],
                [2.0, 2.0],
                [1.0, 1.0],
                [2.0, 1.0],
                [1.0, 0.0],
                [2.0, 0.0]
            ]
        );
        assert_eq!(crate::on(&plane).points.as_ptr(), plane.points().as_ptr());
        assert!(KPlane::new([], [], [], [1, 2]).is_err());
        for shape in [[2, 0], [usize::MAX, 2]] {
            assert!(KPlane::new([0.; 2], [1., 0.], [0., 1.], shape).is_err());
        }
        for x in [f64::NAN, f64::INFINITY, f64::MAX] {
            assert!(KPlane::new([x, 0.], [x, 0.], [0., 1.], [2, 2]).is_err());
        }
    }

    #[test]
    fn test_gen_kplane_2d() {
        let origin = arr1(&[0.0, 0.0]);
        let vec1 = arr1(&[1.0, 0.0]);
        let vec2 = arr1(&[0.0, 1.0]);
        let k = gen_kplane(&origin, &vec1, &vec2, 2, 2).unwrap();
        assert_eq!(k.shape(), &[4, 2]);
        // i=0,j=0 → (0,0)
        assert!((k[[0, 0]] - 0.0).abs() < 1e-10);
        assert!((k[[0, 1]] - 0.0).abs() < 1e-10);
        // i=1,j=0 → (0.5, 0)
        assert!((k[[1, 0]] - 0.5).abs() < 1e-10);
        assert!((k[[1, 1]] - 0.0).abs() < 1e-10);
        // i=0,j=1 → (0, 0.5)
        assert!((k[[2, 0]] - 0.0).abs() < 1e-10);
        assert!((k[[2, 1]] - 0.5).abs() < 1e-10);
        // i=1,j=1 → (0.5, 0.5)
        assert!((k[[3, 0]] - 0.5).abs() < 1e-10);
        assert!((k[[3, 1]] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_gen_kplane_3d() {
        let origin = arr1(&[0.0, 0.0, 0.5]);
        let vec1 = arr1(&[1.0, 0.0, 0.0]);
        let vec2 = arr1(&[0.0, 1.0, 0.0]);
        let k = gen_kplane(&origin, &vec1, &vec2, 2, 2).unwrap();
        assert_eq!(k.shape(), &[4, 3]);
        assert!((k[[0, 2]] - 0.5).abs() < 1e-10);
        assert!((k[[3, 2]] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_gen_kplane_length_mismatch() {
        let origin = arr1(&[0.0, 0.0]);
        let vec1 = arr1(&[1.0, 0.0]);
        let vec2 = arr1(&[0.0, 1.0, 0.0]); // wrong length
        let result = gen_kplane(&origin, &vec1, &vec2, 2, 2);
        assert!(result.is_err());
        assert!(matches!(
            gen_kplane(&origin, &arr1(&[1.0]), &vec1, 2, 2),
            Err(TbError::KVectorLengthMismatch {
                expected: 2,
                actual: 1
            })
        ));
    }

    #[test]
    fn kplane_rejects_empty_nonfinite_and_overflowing_grids() {
        let zero = Array1::zeros(2);
        for (n1, n2) in [(0, 2), (2, 0), (usize::MAX, 2), (isize::MAX as usize, 1)] {
            assert!(gen_kplane(&zero, &zero, &zero, n1, n2).is_err());
        }
        assert!(
            gen_kplane(
                &Array1::zeros(0),
                &Array1::zeros(0),
                &Array1::zeros(0),
                1,
                1
            )
            .is_err()
        );
        assert!(gen_kplane(&zero, &arr1(&[f64::INFINITY, 0.0]), &zero, 2, 2).is_err());
    }
}
