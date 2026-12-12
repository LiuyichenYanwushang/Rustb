//! Small mathematical helpers shared by the numerical modules.
//!
//! [`comm`] and [`anti_comm`] are matrix commutators and anti-commutators for
//! any ndarray element type implementing `LinalgScalar`; [`gauss`] is the
//! normalized Gaussian kernel used for density-of-states-style broadening (the
//! `dos` implementation inlines the same kernel and does not call it).
//!
//! # Examples
//!
//! ```rust
//! use ndarray::arr2;
//! use Rustb::*;
//!
//! let a = arr2(&[[1.0, 2.0], [3.0, 4.0]]);
//! let b = arr2(&[[0.0, 1.0], [1.0, 0.0]]);
//! let commutator = comm(&a, &b);
//! let anticommutator = anti_comm(&a, &b);
//! assert_eq!(commutator + anticommutator, a.dot(&b) * 2.0);
//! assert!(gauss(0.0, 0.1) > gauss(0.1, 0.1));
//! ```

use ndarray::{Array2, ArrayBase, ArrayRef, Data, Dimension, Ix2, LinalgScalar};
use num_complex::Complex64;
use std::f64::consts::PI;

/// Check both components without a branch per element in standard layout.
/// Reduce in chunks to retain early exit on large invalid arrays.
pub(crate) fn all_finite<D: Dimension>(values: &ArrayRef<Complex64, D>) -> bool {
    if let Some(data) = values.as_slice() {
        data.chunks(512).all(|chunk| {
            chunk
                .iter()
                .fold(true, |ok, z| ok & z.re.is_finite() & z.im.is_finite())
        })
    } else {
        values.iter().all(|z| z.is_finite())
    }
}

pub fn gauss(x: f64, eta: f64) -> f64 {
    //高斯函数
    let a = x / eta;
    let g = (-a * a / 2.0).exp();
    let g = 1.0 / (2.0 * PI).sqrt() / eta * g;
    g
}

#[allow(non_snake_case)]
#[inline(always)]
pub fn comm<A, B, T>(A: &ArrayBase<A, Ix2>, B: &ArrayBase<B, Ix2>) -> Array2<T>
where
    A: Data<Elem = T>,
    B: Data<Elem = T>,
    T: LinalgScalar, // 约束条件：T 必须实现 LinalgScalar trait
{
    //! Compute the commutator $[A, B] = AB - BA$.
    A.dot(B) - B.dot(A)
}
#[allow(non_snake_case)]
#[inline(always)]
pub fn anti_comm<A, B, T>(A: &ArrayBase<A, Ix2>, B: &ArrayBase<B, Ix2>) -> Array2<T>
where
    A: Data<Elem = T>,
    B: Data<Elem = T>,
    T: LinalgScalar, // 约束条件：T 必须实现 LinalgScalar trait
{
    //! Compute the anti-commutator $\lbrace A, B\rbrace = AB + BA$.
    A.dot(B) + B.dot(A)
}

#[cfg(test)]
mod tests {
    use super::{Array2, Complex64, all_finite};
    use ndarray::s;

    #[test]
    fn test_all_finite_across_layouts() {
        let finite = Complex64::new(f64::MAX, -f64::MAX);
        let mut a = Array2::from_elem((2, 513), finite); // Two 512-element chunks and a tail.
        assert!(all_finite(&a.slice(s![..0, ..])));
        assert!(all_finite(&a));
        assert!(all_finite(&a.t()));
        assert!(all_finite(&a.slice(s![.., ..;-1])));

        for (row, col) in [(0, 0), (0, 511), (0, 512), (1, 512)] {
            for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                for z in [Complex64::new(x, 0.0), Complex64::new(0.0, x)] {
                    a[(row, col)] = z;
                    assert!(!all_finite(&a), "({row}, {col}): {z:?}");
                    assert!(!all_finite(&a.t()));
                    assert!(!all_finite(&a.slice(s![.., ..;-1])));
                    // Only even columns belong to this view.
                    assert_eq!(all_finite(&a.slice(s![.., ..;2])), col % 2 == 1);
                }
            }
            a[(row, col)] = finite;
        }
    }
}
