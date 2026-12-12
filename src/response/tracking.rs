//! Band tracking and simplex construction.

use ndarray::prelude::*;
use num_complex::Complex;

use crate::error::Result;

use super::types::{NonlinearKernel, SimplexDiagnostics, TrackedSimplex, VertexKernel};

const CUBE_TETS: [[usize; 4]; 5] = [
    [0, 1, 2, 4],
    [3, 1, 2, 7],
    [5, 1, 4, 7],
    [6, 2, 4, 7],
    [1, 2, 4, 7],
];
/// Opposite body diagonal [0,3,5,6]; used for diagonal averaging.
const CUBE_TETS_ALT: [[usize; 4]; 5] = [
    [1, 0, 3, 5],
    [2, 0, 3, 6],
    [4, 0, 5, 6],
    [7, 3, 5, 6],
    [0, 3, 5, 6],
];
const TET_VOL_FACTOR: [f64; 5] = [1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 1.0 / 3.0];

// Pack four neighbouring bands together, with separate real and imaginary
// lanes. Vectorize across bands, never across orbitals: even a rounding
// change in the dot product can decide a near-tied permutation.
const LANES: usize = 4;

fn pack_bands(other: &Array2<Complex<f64>>, packed: &mut [Complex<[f64; LANES]>]) {
    for (i, ket) in other.outer_iter().enumerate() {
        let start = i / LANES * other.ncols();
        for (dst, &value) in packed[start..].iter_mut().zip(ket) {
            dst.re[i % LANES] = value.re;
            dst.im[i % LANES] = value.im;
        }
    }
}

fn add_overlaps(
    reference: &Array2<Complex<f64>>,
    packed: &[Complex<[f64; LANES]>],
    overlap: &mut Array2<f64>,
) {
    let kets = packed.chunks_exact(reference.ncols().max(1));
    for (bra, mut row) in reference.outer_iter().zip(overlap.outer_iter_mut()) {
        for (dst, block) in row
            .as_slice_mut()
            .unwrap()
            .chunks_mut(LANES)
            .zip(kets.clone())
        {
            let mut sums = Complex::<[f64; LANES]>::default();
            for (&a, ket) in bra.iter().zip(block) {
                for lane in 0..LANES {
                    let product = a.conj() * Complex::new(ket.re[lane], ket.im[lane]);
                    sums.re[lane] += product.re;
                    sums.im[lane] += product.im;
                }
            }
            for (lane, value) in dst.iter_mut().enumerate() {
                *value += Complex::new(sums.re[lane], sums.im[lane]).norm_sqr();
            }
        }
    }
}

fn greedy_assign(
    overlap: &Array2<f64>,
    assigned: &mut [bool],
    rows: &mut [(usize, f64)],
    perm: &mut [usize],
) {
    assigned.fill(false);
    for (i, (rank, row)) in rows.iter_mut().zip(overlap.outer_iter()).enumerate() {
        *rank = (i, row.iter().copied().fold(-1.0, f64::max));
    }
    // The previous stable descending sort visited tied rows in index order.
    rows.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    for &(i, _) in rows.iter() {
        let mut best_j = 0;
        let mut best_val = -1.0;
        for (j, (&used, &value)) in assigned.iter().zip(overlap.row(i)).enumerate() {
            if !used && value > best_val {
                best_val = value;
                best_j = j;
            }
        }
        assigned[best_j] = true;
        perm[i] = best_j;
    }
}

pub(crate) fn permute_vertex(v: &VertexKernel, p: &[usize]) -> VertexKernel {
    let matrix = |m: &Array2<Complex<f64>>| {
        Array2::from_shape_fn((p.len(), p.len()), |(i, j)| m[[p[i], p[j]]])
    };
    VertexKernel {
        band: v.band.select(Axis(0), p),
        k_ab: matrix(&v.k_ab),
        nonlinear: v.nonlinear.as_ref().map(|n| NonlinearKernel {
            k_bc: matrix(&n.k_bc),
            k_ac: matrix(&n.k_ac),
            vdiag: n.vdiag.select(Axis(0), p),
            vdiag_a: n.vdiag_a.select(Axis(0), p),
            vdiag_b: n.vdiag_b.select(Axis(0), p),
        }),
    }
}

/// Collect in input order, then track vertices without retaining eigenvectors.
pub(crate) fn collect_tracked_vertices(
    rows: Vec<Result<(VertexKernel, Array2<Complex<f64>>)>>,
    k_mesh: &[usize],
) -> Result<Vec<VertexKernel>> {
    let prepared = rows.into_iter().collect::<Result<Vec<_>>>()?;
    let (mut vertices, mut eigenvectors): (Vec<_>, Vec<_>) = prepared.into_iter().unzip();
    global_band_track(&mut eigenvectors, k_mesh, |index, permutation| {
        vertices[index] = permute_vertex(&vertices[index], permutation);
    });
    drop(eigenvectors);
    Ok(vertices)
}

/// Track row-ket eigenvectors and apply each band permutation to caller data.
/// Each callback concerns a previously unvisited vertex, so `p` indexes its
/// original band order. The seed vertex keeps its original order.
pub(crate) fn global_band_track(
    eigenvectors: &mut [Array2<Complex<f64>>],
    k_mesh: &[usize],
    mut permute_data: impl FnMut(usize, &[usize]),
) {
    let nk = eigenvectors.len();
    if nk <= 1 {
        return;
    }
    #[cfg(test)]
    super::config::counters::count_band_tracking();
    let (bands, orbitals) = eigenvectors[0].dim();
    let mut packed = vec![Complex::<[f64; LANES]>::default(); bands.div_ceil(LANES) * orbitals];
    let mut overlap = Array2::zeros((bands, bands));
    let mut assigned = vec![false; bands];
    let mut rows = vec![(0, 0.0); bands];
    let mut permutation = vec![0; bands];
    let mut visited = vec![false; nk];
    let mut queue = std::collections::VecDeque::new();
    visited[0] = true;
    queue.push_back(0usize);

    while let Some(current) = queue.pop_front() {
        for nb in neighbour_indices(current, k_mesh) {
            if visited[nb] {
                continue;
            }
            // Reuse this snapshot for all visited neighbours, then to
            // permute the rows in place without clobbering later sources.
            pack_bands(&eigenvectors[nb], &mut packed);
            overlap.fill(0.0);
            let mut n_contrib = 0usize;
            for vn in neighbour_indices(nb, k_mesh) {
                if visited[vn] {
                    add_overlaps(&eigenvectors[vn], &packed, &mut overlap);
                    n_contrib += 1;
                }
            }
            // The visited parent is always one of these neighbours.
            debug_assert!(n_contrib > 0);
            overlap /= n_contrib as f64;
            greedy_assign(&overlap, &mut assigned, &mut rows, &mut permutation);
            for (i, &j) in permutation.iter().enumerate() {
                if i != j {
                    let start = j / LANES * orbitals;
                    for (value, src) in eigenvectors[nb].row_mut(i).iter_mut().zip(&packed[start..])
                    {
                        *value = Complex::new(src.re[j % LANES], src.im[j % LANES]);
                    }
                }
            }
            permute_data(nb, &permutation);
            visited[nb] = true;
            queue.push_back(nb);
        }
    }
}

fn neighbour_indices(i: usize, k_mesh: &[usize]) -> impl Iterator<Item = usize> {
    // Nonperiodic BFS: only the subsequent simplex construction wraps the mesh.
    // Preserve visit order (+x, -x, +y, -y, +z, -z; -x then +x in 1D).
    let mut neighbours = [None; 6];
    let mut stride = 1;
    for (axis, &size) in k_mesh.iter().enumerate().rev() {
        let coord = (i / stride) % size;
        if coord + 1 < size {
            neighbours[2 * axis] = Some(i + stride);
        }
        if coord > 0 {
            neighbours[2 * axis + 1] = Some(i - stride);
        }
        stride *= size;
    }
    if k_mesh.len() == 1 {
        neighbours.swap(0, 1);
    }
    neighbours.into_iter().flatten()
}

// ── Simplex builders (zero-clone, borrow from `all_pts`) ────────────────

// Tracking can permute the spectrum: adjacent gaps alone are insufficient.
// All simplices touching a corner share its minimum pair gap.
fn vertex_min_gap(v: &VertexKernel) -> f64 {
    let n = v.band.len();
    (0..n)
        .flat_map(|i| (i + 1..n).map(move |j| (v.band[i] - v.band[j]).abs()))
        .fold(f64::INFINITY, f64::min)
}

fn cell_triangles<const N: usize>(
    ix: usize,
    iy: usize,
    nx: usize,
    ny: usize,
    inv_nx: f64,
    inv_ny: f64,
    all_pts: &[VertexKernel],
    triangles: [[usize; 3]; N],
) -> [TrackedSimplex<'_, 3>; N] {
    // Wrap only the data indices. Even on a one-point periodic axis, the
    // two ends of a cell have different physical coordinates.
    let corners = [(ix, iy), (ix + 1, iy), (ix + 1, iy + 1), (ix, iy + 1)];
    let coords = corners.map(|(x, y)| [x as f64 * inv_nx, y as f64 * inv_ny, 0.]);
    let points = corners.map(|(x, y)| &all_pts[(x % nx) * ny + y % ny]);
    let gaps = points.map(vertex_min_gap);
    triangles.map(|indices| TrackedSimplex {
        vertices: indices.map(|i| points[i]),
        coords: indices.map(|i| coords[i]),
        volume: inv_nx * inv_ny / N as f64,
        diag: SimplexDiagnostics {
            min_gap: indices
                .into_iter()
                .map(|i| gaps[i])
                .fold(f64::INFINITY, f64::min),
            min_assignment_overlap: 1.0,
            tracking_conflict: false,
        },
    })
}

pub(crate) fn build_triangles_2d(
    ix: usize,
    iy: usize,
    nx: usize,
    ny: usize,
    inv_nx: f64,
    inv_ny: f64,
    all_pts: &[VertexKernel],
) -> [TrackedSimplex<'_, 3>; 2] {
    cell_triangles(
        ix,
        iy,
        nx,
        ny,
        inv_nx,
        inv_ny,
        all_pts,
        [[0, 1, 3], [2, 1, 3]],
    )
}

pub(crate) fn build_triangles_2d_diagavg<'a>(
    ix: usize,
    iy: usize,
    nx: usize,
    ny: usize,
    inv_nx: f64,
    inv_ny: f64,
    all_pts: &'a [VertexKernel],
) -> [TrackedSimplex<'a, 3>; 4] {
    // Both diagonals: (i10,i01) followed by (i00,i11).
    cell_triangles(
        ix,
        iy,
        nx,
        ny,
        inv_nx,
        inv_ny,
        all_pts,
        [[0, 1, 3], [2, 1, 3], [0, 1, 2], [0, 2, 3]],
    )
}

pub(crate) fn build_tetrahedra_3d_diagavg<'a>(
    ix: usize,
    iy: usize,
    iz: usize,
    nx: usize,
    ny: usize,
    nz: usize,
    inv_nx: f64,
    inv_ny: f64,
    inv_nz: f64,
    all_pts: &'a [VertexKernel],
) -> [TrackedSimplex<'a, 4>; 10] {
    let ixp = (ix + 1) % nx;
    let iyp = (iy + 1) % ny;
    let izp = (iz + 1) % nz;
    let idx3 = |x: usize, y: usize, z: usize| x * ny * nz + y * nz + z;
    let c = [
        idx3(ix, iy, iz),
        idx3(ixp, iy, iz),
        idx3(ix, iyp, iz),
        idx3(ixp, iyp, iz),
        idx3(ix, iy, izp),
        idx3(ixp, iy, izp),
        idx3(ix, iyp, izp),
        idx3(ixp, iyp, izp),
    ];
    let frac = |ixv: usize, iyv: usize, izv: usize| -> [f64; 3] {
        [
            ixv as f64 * inv_nx,
            iyv as f64 * inv_ny,
            izv as f64 * inv_nz,
        ]
    };
    let corners: [[f64; 3]; 8] = [
        frac(ix, iy, iz),
        frac(ix + 1, iy, iz),
        frac(ix, iy + 1, iz),
        frac(ix + 1, iy + 1, iz),
        frac(ix, iy, iz + 1),
        frac(ix + 1, iy, iz + 1),
        frac(ix, iy + 1, iz + 1),
        frac(ix + 1, iy + 1, iz + 1),
    ];
    let cube_vol = inv_nx * inv_ny * inv_nz;

    let points = c.map(|i| &all_pts[i]);
    let gaps = points.map(vertex_min_gap);
    std::array::from_fn(|i| {
        let indices = if i < 5 {
            CUBE_TETS[i]
        } else {
            CUBE_TETS_ALT[i - 5]
        };
        TrackedSimplex {
            vertices: indices.map(|j| points[j]),
            coords: indices.map(|j| corners[j]),
            volume: cube_vol * TET_VOL_FACTOR[i % 5] * 0.5,
            diag: SimplexDiagnostics {
                min_gap: indices
                    .into_iter()
                    .map(|j| gaps[j])
                    .fold(f64::INFINITY, f64::min),
                min_assignment_overlap: 1.0,
                tracking_conflict: false,
            },
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::TbError;
    use crate::response::config::counters;
    use ndarray::array;
    use rayon::prelude::*;

    fn vertex(base: f64) -> VertexKernel {
        let diagonal = |offset: f64| Array1::from_shape_fn(3, |n| base + offset + n as f64);
        let matrix = |offset: f64| {
            Array2::from_shape_fn((3, 3), |(n, m)| {
                let value = base + offset + (10 * n + m) as f64;
                Complex::new(value, -value - 0.25)
            })
        };
        VertexKernel {
            band: array![base + 7.0, base - 2.0, base + 3.0],
            k_ab: matrix(100.0),
            nonlinear: Some(NonlinearKernel {
                k_bc: matrix(200.0),
                k_ac: matrix(300.0),
                vdiag: diagonal(10.0),
                vdiag_a: diagonal(20.0),
                vdiag_b: diagonal(30.0),
            }),
        }
    }

    #[test]
    fn cell_corners_wrap_data_not_coordinates_and_share_gap_diagnostics() {
        let mut points = [vertex(0.), vertex(10.)];
        // The nearest pair is not adjacent in the tracked ordering.
        points[1].band = array![5., -3., 5.125];
        for (nx, ny) in [(1, 2), (2, 1)] {
            let dx = 1. / nx as f64;
            let dy = 1. / ny as f64;
            let single = build_triangles_2d(nx - 1, ny - 1, nx, ny, dx, dy, &points);
            let both = build_triangles_2d_diagavg(nx - 1, ny - 1, nx, ny, dx, dy, &points);
            for sim in single.iter().chain(&both) {
                let [[x0, y0, _], [x1, y1, _], [x2, y2, _]] = sim.coords;
                assert_eq!(
                    ((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)).abs(),
                    dx * dy
                );
                assert_eq!(sim.diag.min_gap, 0.125);
                for ([x, y, _], v) in sim.coords.into_iter().zip(sim.vertices) {
                    let index = (x / dx) as usize % nx * ny + (y / dy) as usize % ny;
                    assert!(std::ptr::eq(v, &points[index]));
                }
            }
        }
        let tets = build_tetrahedra_3d_diagavg(0, 0, 0, 1, 1, 2, 1., 1., 0.5, &points);
        for tet in &tets {
            assert_eq!(tet.diag.min_gap, 0.125);
        }
        assert!((tets.iter().map(|t| t.volume).sum::<f64>() - 0.5).abs() < 1e-15);
    }

    #[test]
    fn gap_diagnostics_exclude_corners_outside_the_simplex() {
        let mut points: [_; 8] = std::array::from_fn(|_| vertex(0.));
        // Only the origin has the narrow gap; all other corners have gap 4.
        points[0].band = array![5., -3., 5.125];
        let triangles = build_triangles_2d_diagavg(0, 0, 2, 2, 0.5, 0.5, &points[..4]);
        assert_eq!(triangles.map(|t| t.diag.min_gap), [0.125, 4., 0.125, 0.125]);
        let tets = build_tetrahedra_3d_diagavg(0, 0, 0, 2, 2, 2, 0.5, 0.5, 0.5, &points);
        assert_eq!(
            tets.map(|t| t.diag.min_gap),
            [0.125, 4., 4., 4., 4., 0.125, 0.125, 0.125, 4., 0.125]
        );
    }

    fn assert_vertex_permutation(
        actual: &VertexKernel,
        original: &VertexKernel,
        permutation: &[usize; 3],
    ) {
        // Compare against independent gathers, not the production helper.
        let diagonal = |values: &Array1<f64>| Array1::from_shape_fn(3, |n| values[permutation[n]]);
        let matrix = |values: &Array2<Complex<f64>>| {
            values
                .select(Axis(0), permutation)
                .select(Axis(1), permutation)
        };
        assert_eq!(actual.band, diagonal(&original.band));
        assert_eq!(actual.k_ab, matrix(&original.k_ab));
        match (&actual.nonlinear, &original.nonlinear) {
            (Some(actual), Some(original)) => {
                assert_eq!(actual.k_bc, matrix(&original.k_bc));
                assert_eq!(actual.k_ac, matrix(&original.k_ac));
                assert_eq!(actual.vdiag, diagonal(&original.vdiag));
                assert_eq!(actual.vdiag_a, diagonal(&original.vdiag_a));
                assert_eq!(actual.vdiag_b, diagonal(&original.vdiag_b));
            }
            (None, None) => {}
            _ => panic!("nonlinear payload presence changed"),
        }
    }

    #[test]
    fn packed_overlaps_preserve_scalar_order_for_strided_complex_rows() {
        for n in [1, 2, 4, 5, 6, 17, 18] {
            let a = Array2::from_shape_fn((n, n), |(i, j)| {
                let t = (i * n + j) as f64 / 13.;
                Complex::new(t.sin(), t.cos())
            });
            let b = a.clone().reversed_axes().slice_move(s![..;-1, ..]);
            let mut packed = vec![Complex::default(); n.div_ceil(LANES) * n];
            let mut actual = Array2::zeros((n, n));
            let mut expected = Array2::<f64>::zeros((n, n));
            for (reference, other) in [(&a, &b), (&b, &a), (&a, &a)] {
                pack_bands(other, &mut packed);
                add_overlaps(reference, &packed, &mut actual);
                for ((i, j), value) in expected.indexed_iter_mut() {
                    let mut sum = Complex::<f64>::default();
                    for k in 0..n {
                        sum += reference[[i, k]].conj() * other[[j, k]];
                    }
                    *value += sum.norm_sqr();
                }
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn tracking_keeps_neighbour_and_greedy_tie_order() {
        assert!(neighbour_indices(1, &[3]).eq([0, 2]));
        assert!(neighbour_indices(5, &[3, 4]).eq([9, 1, 6, 4]));
        assert!(neighbour_indices(13, &[3; 3]).eq([22, 4, 16, 10, 14, 12]));
        assert!(neighbour_indices(0, &[1, 2, 3]).eq([3, 1]));
        let mut rows = [(0, 0.); 32];
        let mut assigned = [true; 32];
        let mut perm = [usize::MAX; 32];
        // All rows compete for the leftmost free column. Odd rows win, with
        // equal scores broken by row index, even after reusing the workspace.
        let weights = Array2::from_shape_fn((32, 32), |(i, _)| if i % 2 == 1 { 0.5 } else { 0.25 });
        greedy_assign(&weights, &mut assigned, &mut rows, &mut perm);
        assert_eq!(perm, std::array::from_fn(|i| i / 2 + (1 - i % 2) * 16));
        greedy_assign(&Array2::ones((32, 32)), &mut assigned, &mut rows, &mut perm);
        assert_eq!(perm, std::array::from_fn(|i| i));
    }

    #[test]
    fn collection_tracks_all_payloads_with_three_band_cycles() {
        let mut original = [vertex(0.0), vertex(1000.0), vertex(2000.0)];
        original[2].nonlinear = None;
        // The noncanonical seed must stay unchanged; the last row also checks
        // that tracking propagates through the already-permuted middle row.
        let row_orders = [[1, 2, 0], [2, 0, 1], [0, 1, 2]];
        let rows = original
            .iter()
            .zip(row_orders)
            .map(|(vertex, order)| Ok((vertex.clone(), Array2::eye(3).select(Axis(0), &order))))
            .collect();
        let (eigen, tracking, result) = counters::measure(|| collect_tracked_vertices(rows, &[3]));
        assert_eq!((eigen, tracking), (0, 1));
        let tracked = result.unwrap();
        assert_eq!(tracked.len(), original.len());
        for (index, permutation) in [[0, 1, 2], [2, 0, 1], [1, 2, 0]].iter().enumerate() {
            assert_vertex_permutation(&tracked[index], &original[index], permutation);
        }
    }

    #[test]
    fn collection_selects_first_error_after_indexed_parallel_preparation() {
        for threads in [1, 3] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            for first_error in [0usize, 2, 4] {
                let result = pool.install(|| {
                    let rows: Vec<_> = (0..6usize)
                        .into_par_iter()
                        .map(|index| {
                            if index == first_error || index == 5 {
                                Err(TbError::Lapack {
                                    routine: "tracking_fixture",
                                    info: index as i32 + 1,
                                })
                            } else {
                                Ok((vertex(index as f64 * 1000.0), Array2::eye(3)))
                            }
                        })
                        .collect();
                    collect_tracked_vertices(rows, &[6])
                });
                assert!(
                    matches!(
                        result,
                        Err(TbError::Lapack { routine: "tracking_fixture", info })
                            if info == first_error as i32 + 1
                    ),
                    "expected row {first_error} to win in the {threads}-thread pool"
                );
            }
        }
    }

    #[test]
    fn collection_does_not_track_a_successful_prefix_before_error() {
        // Counters are thread-local: measure separately from the parallel test.
        let (eigen, tracking, result) = counters::measure(|| {
            let rows = vec![
                Ok((vertex(0.0), Array2::eye(3))),
                Ok((vertex(1000.0), Array2::eye(3))),
                Err(TbError::Lapack {
                    routine: "first_failure",
                    info: 7,
                }),
                Err(TbError::SvdComputationFailed),
            ];
            collect_tracked_vertices(rows, &[4])
        });
        assert!(matches!(
            result,
            Err(TbError::Lapack {
                routine: "first_failure",
                info: 7,
            })
        ));
        assert_eq!((eigen, tracking), (0, 0));
    }

    #[test]
    fn collection_preserves_singleton_and_accepts_empty() {
        let seed = vertex(0.0);
        let (eigen, tracking, (empty, singleton)) = counters::measure(|| {
            (
                collect_tracked_vertices(Vec::new(), &[0]).unwrap(),
                collect_tracked_vertices(
                    vec![Ok((
                        seed.clone(),
                        Array2::eye(3).select(Axis(0), &[1, 2, 0]),
                    ))],
                    &[1],
                )
                .unwrap(),
            )
        });
        assert_eq!((eigen, tracking), (0, 0));
        assert!(empty.is_empty());
        assert_eq!(singleton.len(), 1);
        assert_vertex_permutation(&singleton[0], &seed, &[0, 1, 2]);
    }
}
