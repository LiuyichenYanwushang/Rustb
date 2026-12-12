//! Borrowed reciprocal-space queries. No k-point data is copied, even for strided views.
//!
//! ```
//! use Rustb::prelude::*;
//! use ndarray::array;
//! # fn main() -> Rustb::Result<()> {
//! let model = Model::<false, 1>::new(array![[1.]], array![[0.]], None)?;
//! let ks = array![[0.], [0.5]];
//! let bands = model.energies(on(&ks).parallel())?;
//! let states = model.eigenpairs(at(&ks.row(0)).window(-1., 1., 0.))?;
//! assert_eq!(states.energies, bands.row(0));
//! # Ok(()) }
//! ```
//!
//! Windows may select different numbers of bands, so they are point queries only.
//! ```compile_fail
//! use Rustb::on;
//! let points = ndarray::array![[0.], [0.5]];
//! let _ = on(&points).window(-1., 1., 0.);
//! ```

use ndarray::{ArrayRef1, ArrayRef2, ArrayView1, ArrayView2};

/// One fractional reciprocal coordinate. `W` is `()` except for a windowed solve.
#[derive(Clone, Copy, Debug)]
pub struct Point<'a, W = ()> {
    pub k: ArrayView1<'a, f64>,
    pub selection: W,
}

/// Half-open `(low, high]` in model energy units. Solvers validate the bounds
/// and tolerance before solving. A nonpositive tolerance selects LAPACK's default;
/// magnons check finiteness but always filter the complete positive branch.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyWindow {
    pub low: f64,
    pub high: f64,
    pub tolerance: f64,
}

/// Borrow a single point, including an ndarray row or other strided view.
pub fn at(k: &ArrayRef1<f64>) -> Point<'_> {
    Point {
        k: k.view(),
        selection: (),
    }
}

impl<'a> Point<'a> {
    /// Select only energies in `(low, high]` and the corresponding rows of kets.
    pub fn window(self, low: f64, high: f64, tolerance: f64) -> Point<'a, EnergyWindow> {
        Point {
            k: self.k,
            selection: EnergyWindow {
                low,
                high,
                tolerance,
            },
        }
    }
}

/// Ordered points with shape `(npoints, DIM)`. Sequential by default.
#[derive(Clone, Copy, Debug)]
pub struct Batch<'a> {
    pub points: ArrayView2<'a, f64>,
    pub parallel: bool,
}

/// Borrow points from an array, [`crate::KMesh`], [`crate::KPlane`] or [`crate::KPath`].
pub fn on(points: &ArrayRef2<f64>) -> Batch<'_> {
    Batch {
        points: points.view(),
        parallel: false,
    }
}

// Reference Netlib's CBLAS shares process-global state between calls.
pub(crate) const PARALLEL_LINALG: bool =
    !cfg!(any(feature = "netlib-static", feature = "netlib-system"));

impl Batch<'_> {
    // Check at dispatch as callers may construct a Batch directly.
    pub(crate) fn parallel_linalg(&self) -> bool {
        self.parallel && PARALLEL_LINALG
    }

    /// Request parallelism across points without changing output order.
    /// On reference Netlib, linear algebra is kept serial within the batch.
    #[must_use]
    pub fn parallel(mut self) -> Self {
        self.parallel = true;
        self
    }
}
