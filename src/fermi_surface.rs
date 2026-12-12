//! Fermi surface visualization using marching squares (2D) and marching
//! tetrahedra (3D).
//!
//! - [`Model::show_fermi_surface`] plots the 2D contour or 3D isosurface of
//!   `E(k) = E_F` on a [`KMesh`].
//! - [`Model::show_fermi_surface_plane`] plots a 3D model on a [`KPlane`].
//! - [`Model::write_bxsf`] and [`write_spin_frmsf`] export 3D band grids.
//!
//! The underlying algorithms are classical isosurface extraction methods:
//!
//! - **2D**: [Marching squares] divides the k‑mesh into square cells. For each
//!   cell, the four corner energies are compared against E_F (above/below)
//!   to form a 4‑bit case index, which is looked up in a precomputed edge
//!   table. Linear interpolation along each active edge gives the exact
//!   contour crossing point.
//! - **3D**: [Marching tetrahedra] decomposes each cubic voxel of the k‑mesh
//!   into 5 tetrahedra, avoiding the topological ambiguities of the full
//!   marching‑cubes algorithm. Each tetrahedron has 4 vertices → 16 cases.
//!   Active cases produce 1–2 triangles, again with linear edge interpolation.
//!
//! Both methods return a set of line segments (2D) or triangles (3D) that
//! are then rendered to PDF in Rust, without an external plotting program.
//!
//! [Marching squares]: https://en.wikipedia.org/wiki/Marching_squares
//! [Marching tetrahedra]: https://en.wikipedia.org/wiki/Marching_tetrahedra
//!
//! # Examples
//!
//! ```no_run
//! use ndarray::{arr2, array, Array2};
//! use Rustb::*;
//!
//! # fn main() -> Result<()> {
//! // 2D: marching squares, written to a PDF.
//! let lat = arr2(&[[3.0_f64.sqrt(), -1.0], [3.0_f64.sqrt(), 1.0]]);
//! let orb = arr2(&[[0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0]]);
//! let mut graphene = Model::<false, 2>::new(lat, orb, None)?;
//! for r in [[0, 0], [-1, 0], [0, -1]] {
//!     graphene.add_hop(-2.7, 0, 1, &array![r[0], r[1]], None)?;
//! }
//! graphene.show_fermi_surface(&KMesh::new([101, 101])?, 0.5, "graphene_fs")?;
//!
//! // 3D: BXSF export for FermiSurfer.
//! let mut cubic = Model::<false, 3>::new(Array2::eye(3), array![[0.0, 0.0, 0.0]], None)?;
//! for r in [[1, 0, 0], [0, 1, 0], [0, 0, 1]] {
//!     cubic.add_hop(-1.0, 0, 0, &ndarray::arr1(&r), None)?;
//! }
//! cubic.write_bxsf(&[51, 51, 51], 0.0, "cubic_fs")?;
//!
//! // A 2D slice of the 3D Brillouin zone at k_z = 0.
//! let plane = KPlane::new([0.0; 3], [1., 0., 0.], [0., 1., 0.], [101, 101])?;
//! cubic.show_fermi_surface_plane(&plane, 0.0, "cubic_kz0")?;
//! # Ok(())
//! # }
//! ```

use crate::error::{Result, TbError};
use crate::plot::{
    Axes, Canvas, auto_range, create_svg, draw_axes, insert_raster, pixel, plot_error, save_svg,
};
use crate::{KMesh, KPlane, Model, RMatrixData, Solve, on};
use ndarray::prelude::*;
use plotters::prelude::*;
use plotters::style::text_anchor::{HPos, Pos, VPos};
use resvg::tiny_skia::{FillRule, Paint, PathBuilder, Pixmap, Stroke, Transform};
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

// ── Marching squares (2D) ────────────────────────────────────────────

/// Edge connection table for marching squares on a 2D grid.
///
/// Cell corners: c0=(i,j), c1=(i+1,j), c2=(i+1,j+1), c3=(i,j+1)
/// Edges: 0=c0-c1(bottom), 1=c1-c2(right), 2=c2-c3(top), 3=c3-c0(left)
/// Case = Σ bit_n << n, bit_n = energy[corner_n] >= e_fermi
///
/// Each row gives up to 4 edge-index pairs (line segments), -1 terminated.
const MS_EDGES: [[i8; 5]; 16] = [
    [-1, -1, -1, -1, -1], // case  0
    [0, 3, -1, -1, -1],   // case  1
    [0, 1, -1, -1, -1],   // case  2
    [1, 3, -1, -1, -1],   // case  3
    [1, 2, -1, -1, -1],   // case  4
    [0, 1, 2, 3, -1],     // case  5  saddle: 0-1, 2-3
    [0, 2, -1, -1, -1],   // case  6
    [2, 3, -1, -1, -1],   // case  7
    [2, 3, -1, -1, -1],   // case  8
    [0, 2, -1, -1, -1],   // case  9
    [0, 3, 1, 2, -1],     // case 10  saddle: 0-3, 1-2
    [1, 2, -1, -1, -1],   // case 11
    [1, 3, -1, -1, -1],   // case 12
    [0, 1, -1, -1, -1],   // case 13
    [0, 3, -1, -1, -1],   // case 14
    [-1, -1, -1, -1, -1], // case 15
];

/// Find E = E_F contour line segments on a 2D energy grid using marching
/// squares.
///
/// Returns a list of segments.  Each segment is a pair of k‑points (in the
/// same coordinate system as the input `kvec`).
fn marching_squares_2d(
    energy: ArrayView1<'_, f64>, // k-point order, n1 fastest
    kvec: &Array2<f64>,          // shape (n1*n2, dim)
    n1: usize,
    n2: usize,
    e_fermi: f64,
) -> Vec<(Array1<f64>, Array1<f64>)> {
    let mut segments = Vec::new();

    for j in 0..n2.saturating_sub(1) {
        for i in 0..n1.saturating_sub(1) {
            let idx00 = i + j * n1;
            let idx10 = (i + 1) + j * n1;
            let idx11 = (i + 1) + (j + 1) * n1;
            let idx01 = i + (j + 1) * n1;

            let e00 = energy[idx00];
            let e10 = energy[idx10];
            let e11 = energy[idx11];
            let e01 = energy[idx01];

            let case = ((e00 >= e_fermi) as usize)
                | (((e10 >= e_fermi) as usize) << 1)
                | (((e11 >= e_fermi) as usize) << 2)
                | (((e01 >= e_fermi) as usize) << 3);

            let edges = &MS_EDGES[case];

            // Edges: 0=bottom(c0-c1), 1=right(c1-c2), 2=top(c3-c2), 3=left(c0-c3)
            let corners = [&idx00, &idx10, &idx11, &idx01];
            let edge_pairs: [(usize, usize); 4] = [(0, 1), (1, 2), (3, 2), (0, 3)];
            let edge_vals: [(f64, f64); 4] = [(e00, e10), (e10, e11), (e01, e11), (e00, e01)];

            let mut ei = 0;
            while ei < 5 && edges[ei] != -1 {
                let e_a = edges[ei] as usize;
                let e_b = edges[ei + 1] as usize;

                let (ca, cb) = edge_pairs[e_a];
                let (va, vb) = edge_vals[e_a];
                let p_a = interpolate_edge(
                    kvec.row(*corners[ca]),
                    kvec.row(*corners[cb]),
                    va,
                    vb,
                    e_fermi,
                );
                let (ca, cb) = edge_pairs[e_b];
                let (va, vb) = edge_vals[e_b];
                let p_b = interpolate_edge(
                    kvec.row(*corners[ca]),
                    kvec.row(*corners[cb]),
                    va,
                    vb,
                    e_fermi,
                );

                segments.push((p_a, p_b));
                ei += 2;
            }
        }
    }

    segments
}

/// Linear interpolation along an edge between two k‑points.
fn interpolate_edge(
    ka: ArrayView1<f64>,
    kb: ArrayView1<f64>,
    va: f64,
    vb: f64,
    e_fermi: f64,
) -> Array1<f64> {
    let denom = vb - va;
    let t = if denom.abs() < 1e-14 {
        0.5
    } else {
        (e_fermi - va) / denom
    };
    &ka + &((&kb - &ka) * t)
}

// ── Marching tetrahedra (3D) ─────────────────────────────────────────

/// Tetrahedron edges for a 4‑vertex cell.
///
/// Vertices: v0, v1, v2, v3
/// Edges: 0=v0-v1, 1=v1-v2, 2=v2-v0, 3=v0-v3, 4=v1-v3, 5=v2-v3
const TET_EDGE_PAIRS: [(usize, usize); 6] = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)];

/// Marching-tetrahedra case table.
///
/// Each row gives up to 6 edge indices (2 triangles × 3 edges), -1 terminated.
const TET_CASES: [[i8; 7]; 16] = [
    [-1, -1, -1, -1, -1, -1, -1], // case  0
    [0, 2, 3, -1, -1, -1, -1],    // case  1
    [0, 1, 4, -1, -1, -1, -1],    // case  2
    [2, 1, 4, 2, 4, 3, -1],       // case  3
    [1, 2, 5, -1, -1, -1, -1],    // case  4
    [0, 1, 5, 0, 5, 3, -1],       // case  5
    [0, 2, 5, 0, 5, 4, -1],       // case  6
    [3, 4, 5, -1, -1, -1, -1],    // case  7
    [3, 5, 4, -1, -1, -1, -1],    // case  8
    [0, 2, 5, 0, 5, 4, -1],       // case  9
    [0, 1, 5, 0, 5, 3, -1],       // case 10
    [2, 1, 5, -1, -1, -1, -1],    // case 11
    [2, 1, 4, 2, 4, 3, -1],       // case 12
    [0, 1, 4, -1, -1, -1, -1],    // case 13
    [0, 2, 3, -1, -1, -1, -1],    // case 14
    [-1, -1, -1, -1, -1, -1, -1], // case 15
];

/// Decompose a cube into 5 tetrahedra.
///
/// Cube corner numbering (local indices):
/// 000=0, 100=1, 010=2, 110=3, 001=4, 101=5, 011=6, 111=7
const CUBE_TETS: [[usize; 4]; 5] = [
    [0, 1, 2, 4], // 000, 100, 010, 001
    [3, 1, 2, 7], // 110, 100, 010, 111
    [5, 1, 4, 7], // 101, 100, 001, 111
    [6, 2, 4, 7], // 011, 010, 001, 111
    [1, 2, 4, 7], // 100, 010, 001, 111  (central)
];

/// Indices of the 8 corners of a cube cell relative to (i, j, k):
const CUBE_CORNERS: [(usize, usize, usize); 8] = [
    (0, 0, 0), // 0: (i,   j,   k)
    (1, 0, 0), // 1: (i+1, j,   k)
    (0, 1, 0), // 2: (i,   j+1, k)
    (1, 1, 0), // 3: (i+1, j+1, k)
    (0, 0, 1), // 4: (i,   j,   k+1)
    (1, 0, 1), // 5: (i+1, j,   k+1)
    (0, 1, 1), // 6: (i,   j+1, k+1)
    (1, 1, 1), // 7: (i+1, j+1, k+1)
];

/// Find E = E_F isosurface triangles on a 3D energy grid using marching
/// tetrahedra.
///
/// Returns a list of triangles, each as a triple of k‑points.
fn marching_tetrahedra_3d(
    energy: ArrayView1<'_, f64>, // k-point order, n1 fastest
    kvec: &Array2<f64>,          // shape (n1*n2*n3, dim)
    n1: usize,
    n2: usize,
    n3: usize,
    e_fermi: f64,
) -> Vec<[Array1<f64>; 3]> {
    let mut triangles = Vec::new();

    for k in 0..n3.saturating_sub(1) {
        for j in 0..n2.saturating_sub(1) {
            for i in 0..n1.saturating_sub(1) {
                // Gather 8 corner values and flat indices
                let mut corner_val = [0.0f64; 8];
                let mut corner_idx = [0usize; 8];
                for (c, &(di, dj, dk)) in CUBE_CORNERS.iter().enumerate() {
                    let ci = i + di;
                    let cj = j + dj;
                    let ck = k + dk;
                    corner_idx[c] = ci + cj * n1 + ck * (n1 * n2);
                    corner_val[c] = energy[corner_idx[c]];
                }

                // Process each of the 5 tetrahedra
                for &[v0, v1, v2, v3] in &CUBE_TETS {
                    let ev = [
                        corner_val[v0],
                        corner_val[v1],
                        corner_val[v2],
                        corner_val[v3],
                    ];
                    let case = ((ev[0] >= e_fermi) as usize)
                        | (((ev[1] >= e_fermi) as usize) << 1)
                        | (((ev[2] >= e_fermi) as usize) << 2)
                        | (((ev[3] >= e_fermi) as usize) << 3);

                    let tet_verts = [v0, v1, v2, v3];
                    let edges = &TET_CASES[case];
                    let mut ei = 0;
                    while ei < 6 && edges[ei] != -1 {
                        let e_a = edges[ei] as usize;
                        let e_b = edges[ei + 1] as usize;
                        let e_c = edges[ei + 2] as usize;

                        let tri = [
                            tet_interp(kvec, &corner_idx, &corner_val, &tet_verts, e_a, e_fermi),
                            tet_interp(kvec, &corner_idx, &corner_val, &tet_verts, e_b, e_fermi),
                            tet_interp(kvec, &corner_idx, &corner_val, &tet_verts, e_c, e_fermi),
                        ];
                        triangles.push(tri);
                        ei += 3;
                    }
                }
            }
        }
    }

    triangles
}

/// Interpolate along a tetrahedron edge to find the E = E_F crossing point.
fn tet_interp(
    kvec: &Array2<f64>,
    corner_idx: &[usize; 8],
    corner_val: &[f64; 8],
    tet_verts: &[usize; 4],
    edge: usize,
    e_fermi: f64,
) -> Array1<f64> {
    let (a, b) = TET_EDGE_PAIRS[edge];
    let ca = corner_idx[tet_verts[a]];
    let cb = corner_idx[tet_verts[b]];
    let va = corner_val[tet_verts[a]];
    let vb = corner_val[tet_verts[b]];
    interpolate_edge(kvec.row(ca), kvec.row(cb), va, vb, e_fermi)
}

// ── Fermi surface rendering ──────────────────────────────────────────

const FIGURE_SIZE: (u32, u32) = (2650, 2400);
const K_LABELS: [&str; 3] = ["k_x", "k_y", "k_z"];
// Bound PDF complexity and stay well below the SVG parser's node limit.
const MAX_VECTOR_ELEMENTS: usize = 100_000;

fn raster_svg(
    axes: impl FnOnce(&Canvas<'_>) -> Result<()>,
    draw: impl FnOnce(&mut Pixmap) -> Result<()>,
) -> Result<String> {
    let mut image = Pixmap::new(FIGURE_SIZE.0, FIGURE_SIZE.1)
        .ok_or_else(|| plot_error("invalid Fermi plot dimensions"))?;
    draw(&mut image)?;
    let mut svg = create_svg(FIGURE_SIZE, axes)?;
    insert_raster(&mut svg, &image)?;
    Ok(svg)
}

fn render_fermi_2d(
    all_segments: &[Vec<(Array1<f64>, Array1<f64>)>],
    name: &str,
    axes: [usize; 2],
) -> Result<()> {
    let svg = contour_svg(all_segments, axes)?;
    fs::create_dir_all(name)?;
    save_svg(&svg, &Path::new(name).join("fermi_surface.pdf"))
}

fn contour_svg(
    all_segments: &[Vec<(Array1<f64>, Array1<f64>)>],
    [x, y]: [usize; 2],
) -> Result<String> {
    if all_segments.iter().all(Vec::is_empty) {
        return Err(TbError::NoBandsInEnergyRange);
    }
    let vertices = all_segments.iter().flatten().flat_map(|(a, b)| [a, b]);
    if vertices
        .clone()
        .any(|v| !v[x].is_finite() || !v[y].is_finite())
    {
        return Err(plot_error("nonfinite Fermi contour vertex"));
    }
    let xr = auto_range(vertices.clone().map(|v| v[x]))?;
    let yr = auto_range(vertices.map(|v| v[y]))?;
    let bounds = [495, 140, 2415, 2060];
    let [left, top, right, bottom] = bounds;
    let axes = Axes {
        x_label: K_LABELS[x],
        y_label: K_LABELS[y],
        ..Default::default()
    };
    let frame = |root: &Canvas<'_>| draw_axes(root, &axes, bounds, xr, yr);
    let position = |v: &Array1<f64>| (pixel(v[x], xr, left, right), pixel(v[y], yr, bottom, top));
    let colors = [
        RED,
        BLUE,
        GREEN,
        RGBColor(255, 165, 0),
        RGBColor(160, 32, 240),
        RGBColor(165, 42, 42),
        CYAN,
        MAGENTA,
    ];
    let bands = all_segments
        .iter()
        .enumerate()
        .map(|(i, segments)| (colors[i % colors.len()], segments));
    if all_segments.iter().map(Vec::len).sum::<usize>() > MAX_VECTOR_ELEMENTS {
        return raster_svg(frame, |image| {
            let mut paint = Paint::default();
            let stroke = Stroke {
                width: 9.,
                ..Default::default()
            };
            let mut builder = PathBuilder::new();
            for (RGBColor(r, g, b), segments) in bands {
                paint.set_color_rgba8(r, g, b, 255);
                // Bound stroke expansion, and start a fresh subpath for each cell.
                for chunk in segments.chunks(1024) {
                    for (a, b) in chunk {
                        let [(x0, y0), (x1, y1)] = [a, b].map(position);
                        // Butt caps would silently erase a subpixel pocket.
                        if (x0, y0) == (x1, y1) {
                            if a[x] != b[x] || a[y] != b[y] {
                                let dot = PathBuilder::from_circle(x0 as f32, y0 as f32, 4.)
                                    .ok_or_else(|| plot_error("invalid contour point"))?;
                                image.fill_path(
                                    &dot,
                                    &paint,
                                    FillRule::Winding,
                                    Transform::identity(),
                                    None,
                                );
                            }
                            continue;
                        }
                        builder.move_to(x0 as f32, y0 as f32);
                        builder.line_to(x1 as f32, y1 as f32);
                    }
                    if builder.is_empty() {
                        continue;
                    }
                    let path = builder
                        .finish()
                        .ok_or_else(|| plot_error("invalid contour path"))?;
                    image.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
                    builder = path.clear();
                }
            }
            Ok(())
        });
    }
    create_svg(FIGURE_SIZE, |root| {
        for (color, segments) in bands {
            let style = color.stroke_width(9);
            for (a, b) in segments {
                // Consecutive cells can belong to entirely separate pockets.
                let [p, q] = [a, b].map(position);
                if p != q {
                    root.draw(&PathElement::new([p, q], style))
                        .map_err(plot_error)?;
                } else if a[x] != b[x] || a[y] != b[y] {
                    root.draw(&Circle::new(p, 4, color.filled()))
                        .map_err(plot_error)?;
                }
            }
        }
        frame(root)
    })
}

fn render_fermi_3d(triangles: Vec<[Array1<f64>; 3]>, name: &str) -> Result<()> {
    if triangles
        .iter()
        .flatten()
        .any(|v| v.iter().any(|k| !k.is_finite()))
    {
        return Err(plot_error("nonfinite Fermi surface vertex"));
    }
    let dir = Path::new(name);
    fs::create_dir_all(dir)?;
    {
        // Preserve extraction order and precision in the table, not painter's order.
        let data = fs::File::create(dir.join("fermi_triangles.dat"))?;
        let mut f = BufWriter::with_capacity(1 << 20, data);
        for tri in &triangles {
            for v in tri {
                writeln!(f, "{:.8} {:.8} {:.8}", v[0], v[1], v[2])?;
            }
            writeln!(f)?;
        }
        f.flush()?;
    }
    save_svg(&surface_svg(triangles)?, &dir.join("fermi_surface.pdf"))
}

// Orthographic view of the fractional unit cube, rotated 30° and tilted 60°.
// The third camera coordinate increases towards the viewer.
fn project(x: f64, y: f64, z: f64) -> ((f64, f64), f64) {
    let c = 3_f64.sqrt() / 2.;
    let right = c * x + 0.5 * y;
    let back = c * y - 0.5 * x;
    let up = 0.5 * back + c * z;
    let screen = (350. + 1250. * right, 1800. - 1250. * up);
    (screen, 0.5 * z - c * back)
}

// Only Plotters needs integer coordinates; keep subpixel detail for dense meshes.
fn vector_point((x, y): (f64, f64)) -> (i32, i32) {
    (x.round() as i32, y.round() as i32)
}

// The original black–violet–orange–yellow palette (RGB formulae 7, 5, 15).
fn height_color(z: f64) -> RGBColor {
    let channel = |v: f64| (255. * v).round() as u8;
    RGBColor(
        channel(z.sqrt()),
        channel(z * z * z),
        channel((std::f64::consts::TAU * z).sin().max(0.)),
    )
}

fn surface_svg(triangles: Vec<[Array1<f64>; 3]>) -> Result<String> {
    // Project once and release the vertex arrays before sorting and PDF conversion.
    let mut faces: Vec<_> = triangles
        .into_iter()
        .map(|tri| {
            let mut depth = 0.;
            let mut height = 0.;
            let points = tri.map(|v| {
                let (xy, d) = project(v[0], v[1], v[2]);
                depth += d;
                height += v[2];
                xy
            });
            (depth, points, height_color(height / 3.))
        })
        .collect();
    // Stable far-to-near centroid order keeps ties in marching order.
    faces.sort_by(|a, b| a.0.total_cmp(&b.0));
    if faces.len() > MAX_VECTOR_ELEMENTS {
        return raster_svg(draw_surface_axes, |image| {
            let mut builder = PathBuilder::with_capacity(4, 3);
            let mut paint = Paint::default();
            for (_, points, RGBColor(r, g, b)) in faces {
                let [(x0, y0), (x1, y1), (x2, y2)] = points.map(|(x, y)| (x as f32, y as f32));
                if (x1 - x0) * (y2 - y0) == (x2 - x0) * (y1 - y0) {
                    continue; // Zero projected area, still included in the numeric table.
                }
                builder.move_to(x0, y0);
                builder.line_to(x1, y1);
                builder.line_to(x2, y2);
                builder.close();
                let path = builder
                    .finish()
                    .ok_or_else(|| plot_error("invalid triangle path"))?;
                paint.set_color_rgba8(r, g, b, 128);
                image.fill_path(
                    &path,
                    &paint,
                    FillRule::Winding,
                    Transform::identity(),
                    None,
                );
                builder = path.clear();
            }
            Ok(())
        });
    }
    let svg = create_svg(FIGURE_SIZE, |root| {
        for (_, points, color) in faces {
            root.draw(&Polygon::new(
                points.map(vector_point),
                color.mix(0.5).filled(),
            ))
            .map_err(plot_error)?;
        }
        draw_surface_axes(root)
    })?;
    // These polygons have no stroke. Fill alpha is equivalent, and avoids
    // svg2pdf creating a separate compressed transparency group per triangle.
    Ok(svg.replace("<polygon opacity=", "<polygon fill-opacity="))
}

fn draw_surface_axes(root: &Canvas<'_>) -> Result<()> {
    let point = |x, y, z| vector_point(project(x, y, z).0);
    let axes = [
        point(0., 0., 1.),
        point(0., 0., 0.),
        point(1., 0., 0.),
        point(1., 1., 0.),
    ];
    let ink = RGBColor(25, 34, 49);
    let style = ink.stroke_width(5);
    root.draw(&PathElement::new(axes, style))
        .map_err(plot_error)?;
    for i in 0..100 {
        let y = 1900 - 16 * i;
        let fill = height_color(i as f64 / 99.).filled();
        root.draw(&Rectangle::new([(2250, y - 16), (2340, y + 1)], fill))
            .map_err(plot_error)?;
    }
    root.draw(&Rectangle::new([(2250, 300), (2340, 1900)], style))
        .map_err(plot_error)?;
    let text = TextStyle::from(("serif", 76).into_font())
        .color(&ink)
        .pos(Pos::new(HPos::Center, VPos::Center));
    for i in 0..=4 {
        let t = i as f64 / 4.;
        let label = t.to_string();
        for ((x, y), dx, dy) in [
            (point(t, 0., 0.), -6, 16),
            (point(1., t, 0.), 15, 14),
            (point(0., 0., t), -21, 0),
            ((2340, 1900 - i * 400), 21, 0),
        ] {
            root.draw(&PathElement::new([(x, y), (x + dx, y + dy)], style))
                .map_err(plot_error)?;
            root.draw_text(&label, &text, (x + 5 * dx, y + 5 * dy))
                .map_err(plot_error)?;
        }
    }
    for (label, pos) in [
        (K_LABELS[0], (820, 2170)),
        (K_LABELS[1], (1930, 2020)),
        (K_LABELS[2], (85, 1260)),
        (K_LABELS[2], (2295, 202)),
    ] {
        root.draw_text(label, &text, pos).map_err(plot_error)?;
    }
    Ok(())
}

// ── BXSF export (FermiSurfer / XCrySDen) ─────────────────────────────

impl<const SPIN: bool, R: RMatrixData> Model<SPIN, 3, R> {
    /// Write band energies on a k‑mesh to a BXSF file.
    ///
    /// # Arguments
    /// * `k_mesh` — Number of k‑points along each reciprocal direction
    ///   `[nx, ny, nz]`.  A mesh of `[50, 50, 50]` gives 125 000 k‑points.
    /// * `e_fermi` — Fermi energy in eV.
    /// * `filename` — Output path; `.bxsf` is appended automatically if not
    ///   already present.
    ///
    /// Unlike FRMSF, BXSF stores the unshifted energies and a separate
    /// Fermi-energy header. The last mesh axis varies fastest.
    ///
    /// # Workflow
    ///
    /// ```text
    ///                  write_bxsf()          $ fermisurfer model.bxsf
    /// Model<SPIN,3,R> ────────────► .bxsf ─────────────────────────► interactive 3D view
    /// ```
    ///
    /// # Examples
    ///
    /// Write a BXSF file for a BCC model and open it in FermiSurfer:
    ///
    /// ```no_run
    /// use ndarray::prelude::*;
    /// use num_complex::Complex;
    /// use Rustb::*;
    ///
    /// let t = Complex::new(-1.0, 0.0);
    /// let lat = arr2(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    /// let orb = arr2(&[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]);
    /// let mut model = Model::<false, 3>::new(lat, orb, None)?;
    /// for &(i, j, k) in &[
    ///     (0, 0, 0), (-1, 0, 0), (0, -1, 0), (-1, -1, 0),
    ///     (0, 0, -1), (-1, 0, -1), (0, -1, -1), (-1, -1, -1),
    /// ] {
    ///     model.add_hop(t, 0, 1, &arr1(&[i, j, k]), None)?;
    /// }
    ///
    /// model.write_bxsf(&[50, 50, 50], 0.0, "bcc")?;
    /// // Produces `bcc.bxsf` — open with:  $ fermisurfer bcc.bxsf
    /// # Ok::<(), Rustb::error::TbError>(())
    /// ```
    pub fn write_bxsf(&self, k_mesh: &[usize; 3], e_fermi: f64, filename: &str) -> Result<()> {
        validate_output(e_fermi, filename)?;
        let [nx, ny, nz] = *k_mesh;
        let mesh = KMesh::new(*k_mesh)?;
        let eval = self.energies(on(&mesh).parallel())?;
        let (nk, nsta) = eval.dim();
        let b = self.rec_lat()?;
        if b.iter().chain(&eval).any(|x| !x.is_finite()) {
            return Err(TbError::Other("nonfinite BXSF grid or energies".into()));
        }

        let path = if filename.ends_with(".bxsf") {
            filename.to_owned()
        } else {
            format!("{filename}.bxsf")
        };

        let mut out = BufWriter::with_capacity(1 << 20, fs::File::create(path)?);
        writeln!(out, "BEGIN_INFO")?;
        writeln!(out, "  # BXSF exported by Rustb")?;
        writeln!(out, "  # Number of k-points: {nx}×{ny}×{nz} = {nk}")?;
        writeln!(out, "  # Number of bands: {nsta}")?;
        writeln!(out, "  Fermi Energy: {e_fermi:.12}")?;
        writeln!(out, "END_INFO")?;
        writeln!(out)?;

        writeln!(out, "BEGIN_BLOCK_BANDGRID_3D")?;
        writeln!(out, "  band_energies")?;
        writeln!(out, "  BEGIN_BANDGRID_3D_band_energies")?;
        writeln!(out, "    {nsta}")?;
        writeln!(out, "    {nx} {ny} {nz}")?;
        writeln!(out, "    0.0 0.0 0.0")?; // origin = Γ point
        for row in b.rows() {
            writeln!(out, "    {:.10} {:.10} {:.10}", row[0], row[1], row[2])?;
        }
        // KMesh rows are already in ix-slowest, iz-fastest BXSF order.
        for (ib, band) in eval.columns().into_iter().enumerate() {
            writeln!(out, "    BAND: {}", ib + 1)?;
            for line in band.axis_chunks_iter(Axis(0), nz) {
                for (iz, energy) in line.iter().enumerate() {
                    if iz > 0 && iz % 10 == 0 {
                        writeln!(out)?;
                    }
                    write!(out, " {energy:.10E}")?;
                }
                writeln!(out)?;
            }
            writeln!(out)?;
        }
        writeln!(out, "  END_BANDGRID_3D")?;
        writeln!(out, "END_BLOCK_BANDGRID_3D")?;

        out.flush()?;
        Ok(())
    }
}

// ── FRMSF spin-split export (FermiSurfer) ───────────────────────────

// Stream both FRMSF blocks in groups of ten, without copying the band tables.
fn write_frmsf_block(
    file: &mut impl Write,
    values: impl Iterator<Item = f64>,
) -> std::io::Result<()> {
    let mut column = 0;
    for value in values {
        write!(file, " {value:.10E}")?;
        column += 1;
        if column == 10 {
            writeln!(file)?;
            column = 0;
        }
    }
    if column != 0 {
        writeln!(file)?;
    }
    Ok(())
}

/// Write a spin-split Fermi surface in FRMSF format (FermiSurfer native input).
///
/// The energy block contains `E - e_fermi` (eV) with all up bands first,
/// then all down bands. Each band follows the mesh with the last axis
/// varying fastest. Both models must have the same lattice and band count.
///
/// # Motivation
///
/// In altermagnetic or spin‑split systems without SOC, spin is a good
/// quantum number and one often builds separate spin‑up and spin‑down
/// tight‑binding models.  This function merges both models into a single
/// FRMSF file and writes a **matrix‑element block** that labels each band
/// by its spin character (`+1` for up, `−1` for down).  FermiSurfer can
/// then render the Fermi surface coloured by spin label rather than by
/// energy.
///
/// # FermiSurfer settings
///
/// Open the generated `.frmsf` file, then set:
///
/// ```text
/// Color scale mode = Input (1D)
/// Min of Scale      = -1
/// Max of Scale      = +1
/// ```
///
/// This gives red = spin‑up, blue = spin‑down (or vice‑versa depending on
/// the colour map).
///
/// # Examples
///
/// ```no_run
/// use ndarray::prelude::*;
/// use num_complex::Complex;
/// use Rustb::*;
///
/// let mut up = Model::<false, 3>::new(
///     arr2(&[[1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]]),
///     arr2(&[[0.0,0.0,0.0]]),
///     None,
/// )?;
/// up.add_hop(Complex::new(-1.0, 0.0), 0, 0, &arr1(&[1,0,0]), None)?;
///
/// let mut dn = Model::<false, 3>::new(
///     arr2(&[[1.0,0.0,0.0],[0.0,1.0,0.0],[0.0,0.0,1.0]]),
///     arr2(&[[0.0,0.0,0.0]]),
///     None,
/// )?;
/// dn.add_hop(Complex::new(-1.0, 0.0), 0, 0, &arr1(&[1,0,0]), None)?;
///
/// write_spin_frmsf(&up, &dn, &[50, 50, 50], 0.0, "altermagnet")?;
/// // Open: $ fermisurfer altermagnet.frmsf
/// # Ok::<(), Rustb::error::TbError>(())
/// ```
pub fn write_spin_frmsf<const SPIN: bool, R: RMatrixData>(
    up_model: &Model<SPIN, 3, R>,
    dn_model: &Model<SPIN, 3, R>,
    k_mesh: &[usize; 3],
    e_fermi: f64,
    filename: &str,
) -> Result<()> {
    validate_output(e_fermi, filename)?;
    let [nx, ny, nz] = *k_mesh;
    let nsta = up_model.nsta();

    if dn_model.nsta() != nsta {
        return Err(TbError::Other(format!(
            "Spin models must have same band count: up={nsta}, dn={}",
            dn_model.nsta()
        )));
    }

    if up_model.lat.dim() != (3, 3) || dn_model.lat.dim() != (3, 3) {
        return Err(TbError::Other("spin models require 3x3 lattices".into()));
    }
    let lat_diff = (&up_model.lat - &dn_model.lat).mapv(|x| x.abs()).sum();
    if !lat_diff.is_finite() || lat_diff > 1e-10 {
        return Err(TbError::Other(format!(
            "up_model and dn_model must have the same lattice, diff = {lat_diff}"
        )));
    }

    let mesh = KMesh::new(*k_mesh)?;
    let eval_up = up_model.energies(on(&mesh).parallel())? - e_fermi;
    let eval_dn = dn_model.energies(on(&mesh).parallel())? - e_fermi;
    let b = up_model.rec_lat()?;
    if b.iter()
        .chain(&eval_up)
        .chain(&eval_dn)
        .any(|x| !x.is_finite())
    {
        return Err(TbError::Other(
            "nonfinite FRMSF grid or shifted energies".into(),
        ));
    }

    let path = if filename.ends_with(".frmsf") {
        filename.to_owned()
    } else {
        format!("{filename}.frmsf")
    };
    let mut f = BufWriter::with_capacity(1 << 20, fs::File::create(&path)?);

    // Header
    writeln!(f, "{nx} {ny} {nz}")?;
    writeln!(f, "1")?; // KMesh uses the unshifted i/N grid (ishift=1).
    writeln!(f, "{}", nsta * 2)?;
    for row in b.rows() {
        writeln!(f, "{:.10} {:.10} {:.10}", row[0], row[1], row[2])?;
    }

    // Iterate transposed views in logical order: band outermost, then k1, k2, k3.
    write_frmsf_block(
        &mut f,
        eval_up.t().iter().chain(eval_dn.t().iter()).copied(),
    )?;
    let up = std::iter::repeat_n(1.0, eval_up.len());
    let down = std::iter::repeat_n(-1.0, eval_dn.len());
    write_frmsf_block(&mut f, up.chain(down))?;
    f.flush()?;

    Ok(())
}

// ── Fermi-surface plots ───────────────────────────────────────────────

impl<const SPIN: bool, const DIM: usize, R: RMatrixData> Model<SPIN, DIM, R> {
    /// Show the Fermi surface at energy `e_fermi`.
    ///
    /// Uses marching squares in 2D and marching tetrahedra in 3D. The 3D
    /// renderer writes `fermi_triangles.dat` (blank-line-separated triples)
    /// in extraction order and draws translucent triangles back to front by
    /// centroid depth. The color scale shows fractional `k_z` from 0 to 1.
    /// Above 100,000 segments or triangles, only the data layer is rasterized
    /// at 2650 × 2400 pixels. Axes, labels and the color scale stay vector.
    ///
    /// # Arguments
    /// * `k_mesh` - A 2D or 3D mesh with at least two samples per axis.
    /// * `e_fermi` - Fermi energy in eV.
    /// * `name` - Output directory name (receives `fermi_surface.pdf`).
    ///
    /// # Examples
    ///
    /// ## 2D: Graphene Fermi surface away from the Dirac point
    ///
    /// When the chemical potential is tuned away from the Dirac point
    /// (E = 0), the Fermi surface evolves from isolated points to small
    /// pockets around K and K':
    ///
    /// ```no_run
    /// use ndarray::prelude::*;
    /// use num_complex::Complex;
    /// use Rustb::*;
    ///
    /// let t = Complex::new(1.0, 0.0);
    /// let lat = arr2(&[[3.0_f64.sqrt(), -1.0], [3.0_f64.sqrt(), 1.0]]);
    /// let orb = arr2(&[[0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0]]);
    /// let mut model = Model::<false, 2>::new(lat, orb, None)?;
    /// model.add_hop(t, 0, 1, &arr1(&[0, 0]), None)?;
    /// model.add_hop(t, 0, 1, &arr1(&[-1, 0]), None)?;
    /// model.add_hop(t, 0, 1, &arr1(&[0, -1]), None)?;
    ///
    /// // Fermi surface at E_F = 0.5 (pockets around K, K')
    /// model.show_fermi_surface(&KMesh::new([100, 100])?, 0.5, "graphene_fs")?;
    /// # Ok::<(), Rustb::error::TbError>(())
    /// ```
    ///
    /// ## 3D: BCC isoenergy surface
    ///
    /// Body-centered cubic with one s‑orbital per atom in the conventional
    /// cubic cell. Nearest‑neighbor hopping connects the corner and body‑center
    /// sites. The isoenergy surface at E = 0 reveals the characteristic
    /// BCC Fermi‑surface topology:
    ///
    /// ```no_run
    /// use ndarray::prelude::*;
    /// use num_complex::Complex;
    /// use Rustb::*;
    ///
    /// let t = Complex::new(-1.0, 0.0);
    /// // Conventional cubic cell, two atoms: corner and body‑center
    /// let lat = arr2(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    /// let orb = arr2(&[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]);
    /// let mut model = Model::<false, 3>::new(lat, orb, None)?;
    ///
    /// // 8 nearest‑neighbour hoppings from corner to body‑center
    /// for &(i, j, k) in &[
    ///     (0, 0, 0), (-1, 0, 0), (0, -1, 0), (-1, -1, 0),
    ///     (0, 0, -1), (-1, 0, -1), (0, -1, -1), (-1, -1, -1),
    /// ] {
    ///     model.add_hop(t, 0, 1, &arr1(&[i, j, k]), None)?;
    /// }
    ///
    /// // Isoenergy surface at E = 0 (half‑filling)
    /// model.show_fermi_surface(&KMesh::new([50, 50, 50])?, 0.0, "bcc_fs")?;
    /// # Ok::<(), Rustb::error::TbError>(())
    /// ```
    pub fn show_fermi_surface(&self, k_mesh: &KMesh<DIM>, e_fermi: f64, name: &str) -> Result<()> {
        validate_output(e_fermi, name)?;
        if !(2..=3).contains(&DIM) {
            return Err(TbError::InvalidDimension {
                dim: DIM,
                supported: vec![2, 3],
            });
        }
        let shape = k_mesh.shape();
        if shape.iter().any(|&n| n < 2) {
            return Err(TbError::InvalidKmeshDimensions(arr1(shape)));
        }
        let eval = self.energies(on(k_mesh).parallel())?;
        // The marching routines use n1 for the fastest index. Mesh points vary
        // fastest on their last axis, plane points on their first axis.
        if DIM == 2 {
            let segments: Vec<_> = eval
                .columns()
                .into_iter()
                .map(|band| marching_squares_2d(band, k_mesh.points(), shape[1], shape[0], e_fermi))
                .collect();
            return render_fermi_2d(&segments, name, [0, 1]);
        }
        let mut triangles = Vec::new();
        for band in eval.columns() {
            if band.iter().all(|&e| e > e_fermi) || band.iter().all(|&e| e < e_fermi) {
                continue;
            }
            triangles.extend(marching_tetrahedra_3d(
                band,
                k_mesh.points(),
                shape[2],
                shape[1],
                shape[0],
                e_fermi,
            ));
        }
        if triangles.is_empty() {
            return Err(TbError::NoBandsInEnergyRange);
        }
        render_fermi_3d(triangles, name)
    }
}

impl<const SPIN: bool, R: RMatrixData> Model<SPIN, 3, R> {
    /// Show the Fermi surface on a user‑specified k‑plane. As in
    /// [`Model::show_fermi_surface`], dense contours use a raster data layer
    /// beneath vector axes.
    ///
    /// The plane is defined by an origin and two spanning vectors in
    /// fractional reciprocal coordinates:
    ///
    /// ```math
    /// \mathbf{k}(i,j) = \text{origin}
    ///    + \frac{i}{n_1}\mathbf{v}_1
    ///    + \frac{j}{n_2}\mathbf{v}_2
    /// ```
    ///
    /// # Errors
    /// Requires independent spanning vectors and at least two points per axis.
    /// Plots fractional (kx, ky), using (kx, kz) or (ky, kz) for vertical planes.
    ///
    /// # Examples
    ///
    /// A 2D slice through the BCC isoenergy surface at k_z = 0:
    ///
    /// ```no_run
    /// use ndarray::prelude::*;
    /// use num_complex::Complex;
    /// use Rustb::*;
    ///
    /// // Build the BCC model (same setup as the 3D example above)
    /// # let t = Complex::new(-1.0, 0.0);
    /// # let lat = arr2(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    /// # let orb = arr2(&[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]);
    /// # let mut model = Model::<false, 3>::new(lat, orb, None)?;
    /// # for &(i, j, k) in &[
    /// #     (0, 0, 0), (-1, 0, 0), (0, -1, 0), (-1, -1, 0),
    /// #     (0, 0, -1), (-1, 0, -1), (0, -1, -1), (-1, -1, -1),
    /// # ] {
    /// #     model.add_hop(t, 0, 1, &arr1(&[i, j, k]), None)?;
    /// # }
    ///
    /// // k_z = 0 plane spanning the k_x–k_y quadrant
    /// let plane = KPlane::new([0.; 3], [1., 0., 0.], [0., 1., 0.], [100, 100])?;
    /// model.show_fermi_surface_plane(&plane, 0.0, "bcc_kz0_slice")?;
    /// # Ok::<(), Rustb::error::TbError>(())
    /// ```
    pub fn show_fermi_surface_plane(
        &self,
        plane: &KPlane<3>,
        e_fermi: f64,
        name: &str,
    ) -> Result<()> {
        validate_output(e_fermi, name)?;
        let axes = plane_axes(plane)?;
        let [n1, n2] = *plane.shape();
        let eval = self.energies(on(plane).parallel())?;
        let segments: Vec<_> = eval
            .columns()
            .into_iter()
            .map(|band| marching_squares_2d(band, plane.points(), n1, n2, e_fermi))
            .collect();
        render_fermi_2d(&segments, name, axes)
    }
}

fn validate_output(e_fermi: f64, name: &str) -> Result<()> {
    if !e_fermi.is_finite() || name.is_empty() {
        return Err(TbError::Other(
            "a finite Fermi energy and nonempty output path are required".into(),
        ));
    }
    Ok(())
}

// Preserve the (kx, ky) view unless it would collapse the plane onto a line.
fn plane_axes(plane: &KPlane<3>) -> Result<[usize; 2]> {
    let [n1, n2] = *plane.shape();
    if n1 < 2 || n2 < 2 {
        return Err(TbError::InvalidKmeshDimensions(arr1(plane.shape())));
    }
    // Rank must survive *both* in the original directions (translation
    // cancellation can create spurious area) and in the stored grid (a
    // span below the origin's resolution can disappear altogether).
    let mut spans = [
        plane.spans,
        [n1 - 1, (n2 - 1) * n1].map(|i| std::array::from_fn(|a| plane[[i, a]] - plane[[0, a]])),
    ];
    for span in spans.iter_mut().flatten() {
        let scale = span.iter().fold(0.0_f64, |max, v| max.max(v.abs()));
        if !scale.is_finite() || scale == 0.0 {
            return Err(TbError::Other("unresolved Fermi plane span".into()));
        }
        *span = span.map(|x| x / scale);
    }
    for [a, b] in [[0, 1], [0, 2], [1, 2]] {
        if spans
            .iter()
            .all(|[u, v]| (u[a] * v[b] - u[b] * v[a]).abs() > 64.0 * f64::EPSILON)
        {
            return Ok([a, b]);
        }
    }
    Err(TbError::Other(
        "a Fermi slice requires independent spanning directions".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn numbers(text: &str) -> Vec<f64> {
        text.split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect()
    }

    fn check_lattice(lines: &[&str]) {
        // B A^T = 2πI for the skew cell below. A transpose would swap two entries.
        let expected = [[PI, 0., 0.], [-PI, 2. * PI, 0.], [0., 0., PI / 2.]];
        for (line, row) in lines.iter().zip(expected) {
            let actual = numbers(line);
            assert_eq!(actual.len(), 3);
            for (b, reference) in actual.into_iter().zip(row) {
                assert!((b - reference).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn exports_preserve_grid_order_fermi_reference_and_spin_blocks() -> Result<()> {
        let lat = array![[2., 1., 0.], [0., 1., 0.], [0., 0., 4.]];
        let mut up = Model::<false, 3>::new(lat, Array2::zeros((2, 3)), None)?;
        up.set_onsite(&array![1., 9.], None)?;
        up.add_hop(0.5, 0, 0, &array![1, 0, 0], None)?;
        up.add_hop(1.0, 0, 0, &array![0, 1, 0], None)?;
        up.add_hop(2.0, 0, 0, &array![0, 0, 1], None)?;
        let mut down = up.clone();
        down.add_onsite(&array![20., 20.], None)?;
        let dir = format!("target/test-output/fermi-grid-{}", std::process::id());
        fs::create_dir_all(&dir)?;
        let base = format!("{dir}/grid");
        let mesh = [2, 3, 4];
        up.write_bxsf(&mesh, 0.25, &base)?;
        write_spin_frmsf(&up, &down, &mesh, 0.25, &format!("{base}.frmsf"))?;

        // 1 + cos(2πkx) + 2 cos(2πky) + 4 cos(2πkz), then the flat band.
        let mut expected = Vec::new();
        for x in [1., -1.] {
            for y in [2., -1., -1.] {
                for z in [4., 0., -4., 0.] {
                    expected.push(1. + x + y + z);
                }
            }
        }
        expected.extend([9.; 24]);
        let bxsf = fs::read_to_string(format!("{base}.bxsf"))?;
        let lines: Vec<_> = bxsf.lines().map(str::trim).collect();
        assert_eq!(lines[4], "Fermi Energy: 0.250000000000");
        assert_eq!(&lines[10..13], ["2", "2 3 4", "0.0 0.0 0.0"]);
        check_lattice(&lines[13..16]);
        assert_eq!(lines[16], "BAND: 1");
        assert_eq!(lines[24], "BAND: 2");
        let first = numbers(&lines[17..23].join(" "));
        let second = numbers(&lines[25..31].join(" "));
        assert_eq!((first.len(), second.len()), (24, 24));
        for (energy, &reference) in first.into_iter().chain(second).zip(&expected) {
            assert!((energy - reference).abs() < 1e-9);
        }

        let frmsf = fs::read_to_string(format!("{base}.frmsf"))?;
        let lines: Vec<_> = frmsf.lines().collect();
        assert_eq!(&lines[..3], ["2 3 4", "1", "4"]);
        check_lattice(&lines[3..6]);
        let values = numbers(&lines[6..].join(" "));
        assert_eq!(values.len(), 192);
        for (i, &reference) in expected.iter().enumerate() {
            assert!((values[i] - (reference - 0.25)).abs() < 1e-9);
            assert!((values[i + 48] - (reference + 19.75)).abs() < 1e-9);
            assert_eq!(values[i + 96], 1.);
            assert_eq!(values[i + 144], -1.);
        }
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn contours_keep_disconnected_segments_and_original_band_colors() -> Result<()> {
        // A vertical slice with a constant k_z contour, and a missing band in between.
        let point = |y| array![0., y, 0.375];
        let bands = [
            vec![(point(0.), point(0.125)), (point(0.75), point(1.))],
            vec![],
            vec![(point(0.5), point(0.625))],
        ];
        let svg = contour_svg(&bands, [1, 2])?;
        assert!(svg.contains("k_y") && svg.contains("k_z") && !svg.contains("k_x"));
        let red: Vec<_> = svg
            .lines()
            .filter(|s| s.contains("stroke=\"#FF0000\""))
            .collect();
        assert_eq!(red.len(), 2);
        assert_ne!(red[0], red[1]);
        assert!(red.iter().all(|line| line.matches(',').count() == 2));
        assert_eq!(svg.matches("stroke=\"#00FF00\"").count(), 1);
        Ok(())
    }

    #[test]
    fn surface_orders_independent_translucent_faces_by_camera_depth() -> Result<()> {
        let tri = |y, z| {
            [
                array![0., y, z],
                array![0.125, y, z],
                array![0., y + 0.125, z],
            ]
        };
        // The rear face is higher than the middle face; sorting by k_z is wrong.
        let svg = surface_svg(vec![tri(0., 0.75), tri(0.75, 0.25), tri(0., 0.)])?;
        let faces: Vec<_> = svg.lines().filter(|s| s.starts_with("<polygon ")).collect();
        assert_eq!(faces.len(), 3);
        for (face, color) in faces.iter().zip(["#8004FF", "#000000", "#DD6C00"]) {
            assert!(face.contains(color) && face.contains("fill-opacity=\"0.5\""));
            assert_eq!(face.matches(',').count(), 3);
        }
        assert!(svg.contains("k_x") && svg.contains("k_y"));
        assert_eq!(svg.matches("k_z").count(), 2); // z axis and color bar
        assert!(svg.contains("fill=\"#FFFF00\""));
        Ok(())
    }

    fn raster_layer(svg: &str) -> Pixmap {
        use base64::{Engine, engine::general_purpose::STANDARD};
        let (background, image) = svg.split_once("data:image/png;base64,").unwrap();
        let (data, axes) = image.split_once('"').unwrap();
        assert!(background.contains("<rect") && axes.contains("<text"));
        Pixmap::decode_png(&STANDARD.decode(data).unwrap()).unwrap()
    }

    #[test]
    fn dense_contours_rasterize_separate_colored_segments() -> Result<()> {
        let bands = [
            vec![(array![0., 0.], array![0., 0.]); MAX_VECTOR_ELEMENTS],
            vec![
                (array![0., 0.], array![0.25, 0.]),
                (array![0.75, 0.], array![1., 0.]),
                (array![0.5, 0.], array![0.500001, 0.]),
            ],
        ];
        assert!(contour_svg(&bands[1..], [0, 1])?.contains("<circle"));
        let image = raster_layer(&contour_svg(&bands, [0, 1])?);
        assert_eq!(image.pixel(800, 1100).unwrap().blue(), 255);
        assert_eq!(image.pixel(1260, 1100).unwrap().alpha(), 0); // gap
        assert_eq!(image.pixel(1455, 1100).unwrap().blue(), 255); // subpixel pocket
        assert_eq!(image.pixel(2110, 1100).unwrap().blue(), 255);
        Ok(())
    }

    #[test]
    fn dense_surface_blends_translucent_triangles_back_to_front() -> Result<()> {
        // Pad with zero-area faces to exercise the actual threshold. Translate
        // the two visible faces along the view direction so they project identically.
        let mut faces = vec![[0.; 3].map(|v| array![v, v, v]); MAX_VECTOR_ELEMENTS];
        let tri = |x, y, z| {
            [
                array![x, y, z],
                array![x + 0.25, y, z],
                array![x, y + 0.25, z],
            ]
        };
        faces.push(tri(3_f64.sqrt() / 8., 0.25, 0.5)); // near, red
        faces.push(tri(0., 0.625, 0.25)); // far, violet
        let svg = surface_svg(faces)?;
        assert!(!svg.contains("<polygon ") && svg.contains("k_z"));
        let image = raster_layer(&svg);
        let ((x, y), _) = project(0.05, 0.675, 0.25);
        let p = image.pixel(x as u32, y as u32).unwrap();
        assert!((190..=193).contains(&p.alpha()) && p.red() > p.blue());
        Ok(())
    }

    #[test]
    fn noncubic_mesh_and_vertical_plane_use_their_own_fast_axis() -> Result<()> {
        let mut model = Model::<false, 3>::new(Array2::eye(3), Array2::zeros((1, 3)), None)?;
        model.add_hop(1., 0, 0, &array![1, 0, 0], None)?;
        let dir = format!("target/test-output/fermi-tris-{}", std::process::id());
        model.show_fermi_surface(&KMesh::new([2, 3, 4])?, 0., &dir)?;
        assert!(fs::read(format!("{dir}/fermi_surface.pdf"))?.starts_with(b"%PDF"));
        let data = fs::read_to_string(format!("{dir}/fermi_triangles.dat"))?;
        // Six independent polygons per intersected cube, with vertices on kx = 1/4.
        let triples: Vec<_> = data.trim().split("\n\n").collect();
        assert_eq!(triples.len(), 6 * 2 * 3);
        for triple in triples {
            assert_eq!(triple.lines().count(), 3);
            let triangle = numbers(triple);
            assert_eq!(triangle.len(), 9);
            for a in triangle.chunks_exact(3) {
                assert_eq!(a[0], 0.25);
                for b in triangle.chunks_exact(3) {
                    assert!((a[1] - b[1]).abs() <= 1. / 3. + 1e-8);
                    assert!((a[2] - b[2]).abs() <= 0.25);
                }
            }
        }
        fs::remove_dir_all(dir)?;
        let plane = KPlane::new([0.; 3], [0., 0., 1.], [0., 1., 0.], [4, 3])?;
        assert_eq!(plane_axes(&plane)?, [1, 2]);
        let segments = marching_squares_2d(plane.column(2), plane.points(), 4, 3, 0.125);
        assert_eq!(segments.len(), 2);
        for (a, b) in segments {
            assert_eq!((a[2], b[2]), (0.125, 0.125));
            assert!(((a[1] - b[1]).abs() - 1. / 3.).abs() < 1e-12);
        }
        Ok(())
    }

    #[test]
    fn plane_projection_ignores_roundoff_and_relative_vector_scale() -> Result<()> {
        for s in [1., 1e-4] {
            let plane = |z| {
                KPlane::new(
                    [0.2, 0.1, 0.3],
                    [s, 2. * s, 3. * s],
                    [2. * s, 4. * s, z],
                    [3, 4],
                )
            };
            // xy is mathematically singular even though sampled differences have roundoff.
            assert_eq!(plane_axes(&plane(0.)?)?, [0, 2]);
            assert!(plane_axes(&plane(6. * s)?).is_err());
        }
        let collapsed = KPlane::new([1e20; 3], [1., 0., 0.], [0., 1., 0.], [3, 4])?;
        assert!(plane_axes(&collapsed).is_err());
        for scale in [1e-200, 1e200] {
            let plane = KPlane::new([0.; 3], [scale, 0., 0.], [0., scale, 0.], [3, 4])?;
            assert_eq!(plane_axes(&plane)?, [0, 1]);
        }
        Ok(())
    }

    #[test]
    fn invalid_fermi_inputs_fail_before_output() -> Result<()> {
        let model = Model::<false, 3>::new(Array2::eye(3), Array2::zeros((1, 3)), None)?;
        let path = format!("target/test-output/invalid-fermi-{}", std::process::id());
        for (shape, ef) in [
            ([0, 1, 1], 0.),
            ([usize::MAX, 2, 3], 0.),
            ([2; 3], f64::NAN),
        ] {
            assert!(model.write_bxsf(&shape, ef, &path).is_err());
            assert!(write_spin_frmsf(&model, &model, &shape, ef, &path).is_err());
        }
        let mut other = Model::<false, 3>::new(Array2::eye(3), Array2::zeros((2, 3)), None)?;
        assert!(write_spin_frmsf(&model, &other, &[2; 3], 0., &path).is_err());
        other = model.clone();
        other.lat[[0, 0]] += 1e-8;
        assert!(write_spin_frmsf(&model, &other, &[2; 3], 0., &path).is_err());
        other.lat = Array2::eye(2);
        assert!(write_spin_frmsf(&model, &other, &[2; 3], 0., &path).is_err());
        assert!(
            model
                .show_fermi_surface(&KMesh::new([3, 1, 2])?, 0., &path)
                .is_err()
        );
        let plane = KPlane::new([0.; 3], [1., 0., 0.], [2., 0., 0.], [3, 4])?;
        assert!(model.show_fermi_surface_plane(&plane, 0., &path).is_err());
        let plane = KPlane::new([0.; 3], [1., 0., 0.], [0., 0., 1.], [3, 4])?;
        assert!(matches!(
            model.show_fermi_surface_plane(&plane, 1., &path),
            Err(TbError::NoBandsInEnergyRange)
        ));
        assert!(matches!(
            model.show_fermi_surface(&KMesh::new([2; 3])?, 1., &path),
            Err(TbError::NoBandsInEnergyRange)
        ));
        for suffix in ["", ".bxsf", ".frmsf"] {
            assert!(!std::path::Path::new(&format!("{path}{suffix}")).exists());
        }
        Ok(())
    }
}
