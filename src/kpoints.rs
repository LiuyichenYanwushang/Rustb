//! Uniform Brillouin-zone meshes and energy grids.
//!
//! # Examples
//! ```
//! use Rustb::{KMesh, EnergyGrid, on};
//! # fn main() -> Rustb::Result<()> {
//! let mesh = KMesh::new([10, 10])?;
//! assert_eq!(mesh.shape(), &[10, 10]);
//! assert_eq!(on(&mesh).points.dim(), (100, 2));
//! let energy = EnergyGrid::new(-1.0, 1.0, 101)?;
//! assert_eq!(energy.values()[50], 0.0);
//! # Ok(()) }
//! ```
//!
//! The row order is fixed and shared by every consumer: the last axis varies
//! fastest, the first axis is outermost. Fermi-surface writers, irreducible
//! meshes and the response solvers all rely on this order.
//!
//! ```rust
//! use ndarray::{arr1, array};
//! use Rustb::*;
//!
//! # fn main() -> Result<()> {
//! let mesh = arr1(&[2usize, 2]);
//! let points = gen_kmesh::<f64>(&mesh)?;
//! assert_eq!(
//!     points,
//!     array![[0.0, 0.0], [0.0, 0.5], [0.5, 0.0], [0.5, 0.5]]
//! );
//!
//! // Cell bounds include the upper endpoint and follow the same order.
//! let cells = gen_krange::<f64>(&mesh)?;
//! assert_eq!(cells.dim(), (4, 2, 2));
//! assert_eq!(cells[[0, 0, 1]], 0.5);
//!
//! // A 3D mesh reports its size in the same convention.
//! let volume = gen_kmesh::<f64>(&arr1(&[3usize, 4, 5]))?;
//! assert_eq!(volume.dim(), (60, 3));
//! # Ok(())
//! # }
//! ```

use crate::error::{Result, TbError};
use ndarray::{Array1, Array2, Array3};
use num_traits::Float;
use std::ops::Deref;

/// A reusable uniform mesh in fractional reciprocal coordinates, including Γ.
/// The last dimension varies fastest, just as in [`gen_kmesh`].
#[derive(Clone, Debug, PartialEq)]
pub struct KMesh<const DIM: usize> {
    shape: [usize; DIM],
    points: Array2<f64>,
}

impl<const DIM: usize> KMesh<DIM> {
    /// Sample `[0, 1)` along each axis. Empty, zero or overflowing shapes are errors.
    pub fn new(shape: [usize; DIM]) -> Result<Self> {
        let points = gen_kmesh(&ndarray::arr1(&shape))?;
        Ok(Self { shape, points })
    }

    /// Number of points along each reciprocal axis, not the shape of the point array.
    pub fn shape(&self) -> &[usize; DIM] {
        &self.shape
    }

    /// Borrow the `(npoints, DIM)` matrix. [`crate::on`] also accepts `&mesh` directly.
    pub fn points(&self) -> &Array2<f64> {
        &self.points
    }
}

impl<const DIM: usize> Deref for KMesh<DIM> {
    type Target = Array2<f64>;

    fn deref(&self) -> &Self::Target {
        &self.points
    }
}

/// Uniform energy or frequency samples in the same units as the Hamiltonian.
#[derive(Clone, Debug, PartialEq)]
pub struct EnergyGrid {
    values: Array1<f64>,
    // For a single sample linspace only stores min, but DOS requires min < max.
    max: f64,
}

impl EnergyGrid {
    /// Sample the inclusive range `[min, max]` at `count` points, or just `min`
    /// if `count == 1`. Equal endpoints are valid for single-energy spectra;
    /// DOS requires a nonzero range. Bounds and span must be finite.
    pub fn new(min: f64, max: f64, count: usize) -> Result<Self> {
        if !min.is_finite() || !max.is_finite() || min > max || !(max - min).is_finite() {
            return Err(TbError::InvalidEnergyRange { min, max });
        }
        if count == 0 || count > isize::MAX as usize / size_of::<f64>() {
            return Err(TbError::InvalidDosParameter {
                parameter: "count",
                message: "energy grid size must be positive and addressable".into(),
            });
        }
        let values = Array1::linspace(min, max, count);
        if values.iter().any(|x| !x.is_finite()) {
            return Err(TbError::InvalidEnergyRange { min, max });
        }
        Ok(Self { values, max })
    }

    /// Energy samples in ascending order, without copying.
    pub fn values(&self) -> &Array1<f64> {
        &self.values
    }

    pub(crate) fn validate_dos(&self) -> Result<()> {
        let min = self.values[0];
        if min >= self.max {
            return Err(TbError::InvalidEnergyRange { min, max: self.max });
        }
        Ok(())
    }
}

impl Deref for EnergyGrid {
    type Target = Array1<f64>;

    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

fn mesh_len<T>(k_mesh: &Array1<usize>, values_per_point: usize) -> Result<usize> {
    let invalid = || TbError::InvalidKmeshDimensions(k_mesh.to_owned());
    if k_mesh.is_empty() || k_mesh.iter().any(|&n| n == 0) {
        return Err(invalid());
    }
    let points = k_mesh
        .iter()
        .try_fold(1usize, |n, &m| n.checked_mul(m))
        .ok_or_else(invalid)?;
    points
        .checked_mul(values_per_point)
        .and_then(|n| n.checked_mul(size_of::<T>().max(1)))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(invalid)?;
    Ok(points)
}

/// Generate a uniform k-point mesh in the Brillouin zone.
///
/// The k-points are distributed uniformly with coordinates in the range [0, 1)
/// in fractional reciprocal space coordinates. For a 2D system with mesh [Nx, Ny],
/// the k-points are arranged as:
/// $$
/// \mathbf{k} = \left(\frac{i}{N_x}, \frac{j}{N_y}\right) \quad \text{for } i=0,\ldots,N_x-1, j=0,\ldots,N_y-1
/// $$
///
/// # Arguments
/// * `k_mesh` - Array specifying the number of points along each reciprocal lattice direction
///
/// # Returns
/// `Result<Array2<T>>` where each row is a k-point in fractional coordinates
/// (`T: num_traits::Float`, including `f32` and `f64`).
///
/// # Errors
/// Returns `TbError` if the mesh dimensions are invalid
pub fn gen_kmesh<T>(k_mesh: &Array1<usize>) -> Result<Array2<T>>
where
    T: Float,
{
    let dim = k_mesh.len();
    let count = mesh_len::<T>(k_mesh, dim)?;
    let mut points = Array2::zeros((count, dim));
    for (index, mut point) in points.outer_iter_mut().enumerate() {
        let mut remainder = index;
        for axis in (0..dim).rev() {
            let invalid = || TbError::InvalidKmeshDimensions(k_mesh.to_owned());
            point[axis] = T::from(remainder % k_mesh[axis]).ok_or_else(invalid)?
                / T::from(k_mesh[axis]).ok_or_else(invalid)?;
            remainder /= k_mesh[axis];
        }
    }
    Ok(points)
}

/// Generate fractional-coordinate cell bounds corresponding to [`gen_kmesh`].
/// The last coordinate varies fastest; each cell includes its upper endpoint.
/// Supports one, two and three dimensions, rejecting zero or overflowing sizes.
/// The scalar type implements [`num_traits::Float`], including `f32` and `f64`.
pub fn gen_krange<T>(k_mesh: &Array1<usize>) -> Result<Array3<T>>
where
    T: Float,
{
    let dim = k_mesh.len();
    if !(1..=3).contains(&dim) {
        return Err(TbError::InvalidDimension {
            dim,
            supported: vec![1, 2, 3],
        });
    }
    let count = mesh_len::<T>(k_mesh, 2 * dim)?;
    let mut ranges = Array3::zeros((count, dim, 2));
    for (index, mut cell) in ranges.outer_iter_mut().enumerate() {
        let mut remainder = index;
        for axis in (0..dim).rev() {
            let coordinate = remainder % k_mesh[axis];
            for endpoint in 0..2 {
                let invalid = || TbError::InvalidKmeshDimensions(k_mesh.to_owned());
                cell[[axis, endpoint]] = T::from(coordinate + endpoint).ok_or_else(invalid)?
                    / T::from(k_mesh[axis]).ok_or_else(invalid)?;
            }
            remainder /= k_mesh[axis];
        }
    }
    Ok(ranges)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, array};

    #[test]
    fn typed_mesh_preserves_order_and_borrows_points() {
        let mesh = KMesh::new([2, 1, 3]).unwrap();
        assert_eq!(mesh.shape(), &[2, 1, 3]);
        assert_eq!(mesh.points(), &gen_kmesh::<f64>(&array![2, 1, 3]).unwrap());
        assert_eq!(crate::on(&mesh).points.as_ptr(), mesh.points().as_ptr());
        assert!(KMesh::new([]).is_err());
        assert!(KMesh::new([1, 0]).is_err());
        assert!(KMesh::new([usize::MAX, 2]).is_err());
    }

    #[test]
    fn energy_grid_validates_bounds_and_count_before_allocation() {
        let energy = EnergyGrid::new(-1.0, 1.0, 3).unwrap();
        assert_eq!(energy.values(), &array![-1.0, 0.0, 1.0]);
        let single = EnergyGrid::new(-0.5, 1.0, 1).unwrap();
        assert_eq!(single.values(), &array![-0.5]);
        assert!(single.validate_dos().is_ok());
        let fixed = EnergyGrid::new(0.0, 0.0, 1).unwrap();
        assert_eq!(fixed.values(), &array![0.0]);
        assert!(fixed.validate_dos().is_err());
        for (min, max) in [
            (1.0, 0.0),
            (f64::NAN, 0.0),
            (0.0, f64::INFINITY),
            (-f64::MAX, f64::MAX),
        ] {
            assert!(matches!(
                EnergyGrid::new(min, max, 2),
                Err(TbError::InvalidEnergyRange { .. })
            ));
        }
        for count in [0, usize::MAX, isize::MAX as usize / size_of::<f64>() + 1] {
            assert!(matches!(
                EnergyGrid::new(0.0, 1.0, count),
                Err(TbError::InvalidDosParameter { .. })
            ));
        }
    }

    #[test]
    fn test_gen_kmesh() {
        let kmesh: Array2<f64> = gen_kmesh(&array![2, 2]).unwrap();
        assert_eq!(
            kmesh,
            array![[0.0, 0.0], [0.0, 0.5], [0.5, 0.0], [0.5, 0.5]]
        );
        assert_eq!(
            gen_kmesh::<f64>(&array![4]).unwrap(),
            array![[0.0], [0.25], [0.5], [0.75]]
        );
        assert_eq!(gen_kmesh::<f32>(&array![1]).unwrap(), array![[0.0f32]]);
        assert_eq!(
            gen_krange::<f32>(&array![2]).unwrap(),
            array![[[0.0f32, 0.5]], [[0.5, 1.0]]]
        );
    }

    #[test]
    fn mesh_and_cell_bounds_have_the_same_order() {
        for shape in [array![3], array![2, 3], array![2, 1, 3]] {
            let mesh = gen_kmesh::<f64>(&shape).unwrap();
            let ranges = gen_krange::<f64>(&shape).unwrap();
            for point in 0..mesh.nrows() {
                for axis in 0..shape.len() {
                    assert_eq!(mesh[[point, axis]], ranges[[point, axis, 0]]);
                    assert!(
                        (ranges[[point, axis, 1]] - mesh[[point, axis]] - 1.0 / shape[axis] as f64)
                            .abs()
                            < 1e-15
                    );
                }
            }
        }
        let mesh = gen_kmesh::<f64>(&array![2, 1, 3]).unwrap();
        assert_eq!(mesh.row(3), array![0.5, 0.0, 0.0]);
        assert_eq!(mesh.row(5), array![0.5, 0.0, 2.0 / 3.0]);
    }

    #[test]
    fn meshes_reject_zero_and_overflowing_sizes() {
        for shape in [
            array![],
            array![0],
            array![2, 0],
            array![usize::MAX, 2],
            array![isize::MAX as usize],
        ] {
            assert!(gen_kmesh::<f64>(&shape).is_err());
            assert!(gen_krange::<f64>(&shape).is_err());
        }
    }
}
