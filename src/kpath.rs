//! Piecewise-linear high-symmetry paths.
//!
//! [`Kpath`] is implemented by [`crate::Model`], [`crate::CollinearModel`],
//! [`crate::Magnon`], [`crate::MagnonSambe`] and [`crate::SurfGreen`]. The
//! sampler validates the node coordinates and retains every node exactly in
//! the returned [`KPath`], including nodes that border very short segments.
//!
//! Distances omit the `2*pi` factor and use the object's reciprocal-lattice
//! metric. Invalid coordinates, fewer samples than nodes and singular lattices
//! return errors.
//!
//! # Examples
//!
//! ```rust
//! use ndarray::{arr2, array};
//! use Rustb::*;
//!
//! # fn main() -> Result<()> {
//! let model = Model::<false, 1>::new(array![[1.0]], array![[0.0]], None)?;
//! let nodes = arr2(&[[0.0], [0.5], [0.0]]);
//! let path = model.kpath(&nodes, 101)?;
//! assert_eq!(path.points.nrows(), 101);
//! assert_eq!(path.distance.len(), 101);
//! assert_eq!(path.nodes, array![0.0, 0.5, 1.0]);
//! assert_eq!(path.distance[0], 0.0);
//! assert!(path.distance.windows(2).into_iter().all(|w| w[0] <= w[1]));
//!
//! // The sampled path feeds the ordinary solvers.
//! let bands = model.energies(on(&path).parallel())?;
//! assert_eq!(bands.dim(), (101, model.nsta()));
//! # Ok(())
//! # }
//! ```

use crate::Model;
use crate::RMatrixData;
use crate::error::{Result, TbError};
use ndarray::prelude::*;
use ndarray_linalg::Inverse;

/// A sampled path and the horizontal coordinates for a band plot.
/// Pass `&path` directly to [`crate::on`] to borrow the sampled points.
#[derive(Clone, Debug, PartialEq)]
pub struct KPath {
    /// Fractional reciprocal coordinates, shape `(nk, DIM)`.
    pub points: Array2<f64>,
    /// Cumulative Cartesian reciprocal distance at each sample, omitting `2π`.
    pub distance: Array1<f64>,
    /// Distances at the requested nodes, in input order (not row indices).
    pub nodes: Array1<f64>,
    // Retain the exact node rows for resampling in the primitive metric during unfolding.
    pub(crate) node_indices: Vec<usize>,
    // Preserve the original metric through a forward supercell transformation.
    pub(crate) lattice: Array2<f64>,
}

impl std::ops::Deref for KPath {
    type Target = Array2<f64>;

    fn deref(&self) -> &Self::Target {
        &self.points
    }
}

impl KPath {
    // Public arrays may have been replaced since construction. The private
    // indices are strictly increasing, so checking the last one bounds all.
    pub(crate) fn validate(&self) -> Result<()> {
        if self.node_indices.last().copied() != self.points.nrows().checked_sub(1)
            || self.distance.len() != self.points.nrows()
            || self.nodes.len() != self.node_indices.len()
            || self.points.ncols() != self.lattice.nrows()
            || self
                .points
                .iter()
                .chain(&self.distance)
                .chain(&self.nodes)
                .any(|x| !x.is_finite())
            || self.distance[0] != 0.0
            || self.distance.windows(2).into_iter().any(|w| w[0] > w[1])
            || self
                .node_indices
                .iter()
                .zip(&self.nodes)
                .any(|(&i, &x)| self.distance[i] != x)
        {
            return Err(TbError::Other(
                "inconsistent or nonfinite sampled k-path".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn node_coordinates(&self) -> Result<Array2<f64>> {
        self.validate()?;
        Ok(self.points.select(Axis(0), &self.node_indices))
    }
}

/// Sample paths using a model's reciprocal-lattice metric.
pub trait Kpath {
    /// Include every node exactly, with distances omitting the `2π` factor.
    /// Requires at least two nodes, distinct consecutive nodes, and `nk >= path.nrows()`.
    /// Returns an error for invalid coordinates, lattice geometry, or output sizes.
    fn kpath(&self, path: &Array2<f64>, nk: usize) -> Result<KPath>;
}

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Kpath for Model<SPIN, DIM, R> {
    fn kpath(&self, path: &Array2<f64>, nk: usize) -> Result<KPath> {
        interpolate_k_path(&self.lat, DIM, path, nk)
    }
}

impl<const DIM: usize, R: RMatrixData> Kpath for crate::CollinearModel<DIM, R> {
    fn kpath(&self, path: &Array2<f64>, nk: usize) -> Result<KPath> {
        interpolate_k_path(self.lat(), DIM, path, nk)
    }
}

/// Sample a path using the supplied real-space lattice's reciprocal metric.
/// `dim` comes from the caller's model metadata, independently of array shapes.
pub(crate) fn interpolate_k_path(
    lat: &Array2<f64>,
    dim: usize,
    path: &Array2<f64>,
    nk: usize,
) -> Result<KPath> {
    if dim == 0 {
        return Err(TbError::ZeroDimKPathError);
    }
    let n_node: usize = path.len_of(Axis(0));
    if dim != path.len_of(Axis(1)) {
        return Err(TbError::PathLengthMismatch {
            expected: dim,
            actual: path.len_of(Axis(1)),
        });
    }
    if n_node < 2 || nk < n_node {
        return Err(TbError::Other(
            "kpath requires at least two nodes and at least one sample per node".into(),
        ));
    }
    if path.iter().any(|x| !x.is_finite()) {
        return Err(TbError::Other("kpath requires finite coordinates".into()));
    }
    nk.checked_mul(dim)
        .and_then(|n| n.checked_mul(size_of::<f64>()))
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| {
            TbError::Other("kpath output size exceeds the addressable array size".into())
        })?;
    if lat.dim() != (dim, dim) || lat.iter().any(|x| !x.is_finite()) {
        return Err(TbError::Other(
            "kpath requires a finite square lattice matching the model dimension".into(),
        ));
    }
    let k_metric = (lat.dot(&lat.t())).inv().map_err(TbError::Linalg)?;
    let mut k_node = Array1::<f64>::zeros(n_node);
    for n in 1..n_node {
        let dk = path.row(n).to_owned() - path.slice(s![n - 1, ..]).to_owned();
        let a = k_metric.dot(&dk);
        let dklen: f64 = dk.dot(&a).sqrt();
        if !dklen.is_finite() || dklen <= 0.0 {
            return Err(TbError::Other(
                "kpath requires distinct consecutive nodes and a finite reciprocal metric".into(),
            ));
        }
        k_node[[n]] = k_node[[n - 1]] + dklen;
    }
    if !k_node[n_node - 1].is_finite() {
        return Err(TbError::Other("kpath length is not finite".into()));
    }
    let mut node_index: Vec<usize> = vec![0];
    for n in 1..n_node - 1 {
        let frac = k_node[[n]] / k_node[[n_node - 1]];
        // Reserve an interval for each remaining segment, including short
        // segments whose proportional sample count would round to zero.
        let a = ((frac * (nk - 1) as f64).round() as usize)
            .clamp(node_index[n - 1] + 1, nk - (n_node - n));
        node_index.push(a)
    }
    node_index.push(nk - 1);
    let mut k_dist = Array1::<f64>::zeros(nk);
    let mut k_vec = Array2::<f64>::zeros((nk, dim));
    k_vec.row_mut(0).assign(&path.row(0));
    for n in 1..n_node {
        let n_i = node_index[n - 1];
        let n_f = node_index[n];
        let kd_i = k_node[[n - 1]];
        let kd_f = k_node[[n]];
        let k_i = path.row(n - 1);
        let k_f = path.row(n);
        for j in n_i + 1..n_f {
            let frac = (j - n_i) as f64 / (n_f - n_i) as f64;
            k_dist[j] = kd_i + frac * (kd_f - kd_i);
            ndarray::Zip::from(k_vec.row_mut(j))
                .and(k_i)
                .and(k_f)
                .for_each(|x, &start, &end| *x = (1.0 - frac) * start + frac * end);
        }
        k_dist[n_f] = kd_f;
        k_vec.row_mut(n_f).assign(&k_f);
    }
    Ok(KPath {
        points: k_vec,
        distance: k_dist,
        nodes: k_node,
        node_indices: node_index,
        lattice: lat.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k_path_rejects_invalid_sampling_and_coordinates() {
        let mut model = Model::<false, 1>::new(array![[1.0]], array![[0.0]], None).unwrap();
        for path in [
            Array2::zeros((0, 1)),
            array![[0.0]],
            array![[0.0], [0.0]],
            array![[0.0], [f64::NAN]],
        ] {
            assert!(model.kpath(&path, 10).is_err());
        }
        for nk in [0, 1, usize::MAX] {
            assert!(model.kpath(&array![[0.0], [1.0]], nk).is_err());
        }
        assert!(matches!(
            model.kpath(&array![[0.0, 0.0], [1.0, 0.0]], 2),
            Err(TbError::PathLengthMismatch {
                expected: 1,
                actual: 2
            })
        ));
        for lat in [
            array![[0.0]],
            array![[f64::NAN]],
            array![[f64::INFINITY]],
            Array2::zeros((1, 2)),
            Array2::eye(2),
        ] {
            model.lat = lat;
            assert!(model.kpath(&array![[0.0], [1.0]], 2).is_err());
        }
    }

    #[test]
    fn k_path_keeps_short_segments_and_reciprocal_distance_convention() {
        let model = Model::<false, 1>::new(array![[2.0]], array![[0.0]], None).unwrap();
        let path = array![[0.0], [1e-9], [1.0], [0.0]];
        for nk in [4, 11] {
            let sampled = model.kpath(&path, nk).unwrap();
            assert_eq!(sampled.node_coordinates().unwrap(), path);
            assert_eq!(crate::on(&sampled).points.as_ptr(), sampled.points.as_ptr());
            let KPath {
                points,
                distance: distances,
                nodes,
                ..
            } = sampled;
            assert_eq!(points.dim(), (nk, 1));
            assert!(points.iter().chain(distances.iter()).all(|x| x.is_finite()));
            for p in path.column(0) {
                assert!(points.column(0).iter().any(|x| x == p));
            }
            assert!(distances.windows(2).into_iter().all(|w| w[1] > w[0]));
            assert_eq!(nodes[nodes.len() - 1], 1.0);
            assert_eq!(points[[nk - 1, 0]], 0.0);
        }
    }

    #[test]
    fn k_path_matches_analytic_skew_lattice_sampling() {
        // For L = [[2, 0], [1, 3]], the fractional steps (0, 3) and
        // (4, 2) have reciprocal Cartesian lengths 1 and 2 (without 2*pi).
        // Seven intervals therefore place the middle node at round(7/3) = 2.
        let expected_points = array![
            [0.0, 0.0],
            [0.0, 1.5],
            [0.0, 3.0],
            [0.8, 3.4],
            [1.6, 3.8],
            [2.4, 4.2],
            [3.2, 4.6],
            [4.0, 5.0],
        ];
        let expected_distances = array![0.0, 0.5, 1.0, 1.4, 1.8, 2.2, 2.6, 3.0];
        for lat in [
            array![[2.0, 0.0], [1.0, 3.0]],
            Array2::from_shape_vec((2, 2).f(), vec![2.0, 1.0, 0.0, 3.0]).unwrap(),
        ] {
            let model = Model::<false, 2>::new(lat, array![[0.0, 0.0]], None).unwrap();
            for path in [
                array![[0.0, 0.0], [0.0, 3.0], [4.0, 5.0]],
                Array2::from_shape_vec((3, 2).f(), vec![0.0, 0.0, 4.0, 0.0, 3.0, 5.0]).unwrap(),
            ] {
                let KPath {
                    points,
                    distance: distances,
                    nodes,
                    ..
                } = model.kpath(&path, 8).unwrap();
                assert!((&points - &expected_points).iter().all(|x| x.abs() < 1e-14));
                assert!(
                    (&distances - &expected_distances)
                        .iter()
                        .all(|x| x.abs() < 1e-14)
                );
                assert!(
                    (&nodes - &array![0.0, 1.0, 3.0])
                        .iter()
                        .all(|x| x.abs() < 1e-14)
                );
            }
        }
    }
}
