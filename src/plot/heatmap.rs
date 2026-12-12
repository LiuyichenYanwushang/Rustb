//! Heatmaps keep one raster sample per input value. Axes and the colorbar are vector graphics.
use super::{Axes, Canvas, axes, create_svg, draw_axes, plot_error};
use crate::{EnergyGrid, KMesh, KPath, Result};
use base64::{Engine, engine::general_purpose::STANDARD};
use ndarray::{ArrayRef2, ArrayView2, s};
use plotters::prelude::*;
use plotters::style::text_anchor::{HPos, Pos, VPos};
use resvg::tiny_skia::Pixmap;
use std::f64::consts::PI;

const LEFT: i32 = 495;
const TOP: i32 = 160;
const SIDE: i32 = 1920;
const BOUNDS: [i32; 4] = [LEFT, TOP, LEFT + SIDE, TOP + SIDE];

#[derive(Clone, Copy)]
pub(crate) enum Heatmap<'a> {
    Values,
    Arc(&'a KMesh<2>),
    Surface(&'a KPath, &'a [&'a str], &'a EnergyGrid),
}

impl Heatmap<'_> {
    fn rgb(self, t: f64) -> [u8; 3] {
        if matches!(self, Self::Values) {
            // Classic rainbow (RGB formulae 33, 13, 10).
            let angle = PI * t;
            return [(2. * t - 0.5).abs(), angle.sin(), (angle / 2.).cos()]
                .map(|v| (v * 255.).round() as u8);
        }
        // Surface palette knots, rescaled from [-1, 1] to [0, 1].
        const STOPS: [(f64, [f64; 3]); 5] = [
            (0., [0., 0., 0.]),
            (0.05, [65., 9., 103.]),
            (0.5, [147., 37., 103.]),
            (0.6, [220., 80., 57.]),
            (1., [252., 254., 164.]),
        ];
        let i = STOPS
            .partition_point(|&(x, _)| x < t)
            .clamp(1, STOPS.len() - 1);
        let (a, left) = STOPS[i - 1];
        let (b, right) = STOPS[i];
        let f = (t - a) / (b - a);
        std::array::from_fn(|k| (left[k] + (right[k] - left[k]) * f).round() as u8)
    }
}

fn fraction(value: f64, (lo, hi): (f64, f64)) -> f64 {
    if lo == hi {
        0.5
    } else if (hi - lo).is_finite() {
        (value - lo) / (hi - lo)
    } else {
        // Opposite-sign finite extrema can have an infinite span.
        (value / 2. - lo / 2.) / (hi / 2. - lo / 2.)
    }
}

fn add_image(
    layer: &mut String,
    data: ArrayView2<'_, f64>,
    kind: Heatmap<'_>,
    range: (f64, f64),
    x: f64,
    width: f64,
) -> Result<()> {
    let nx = u32::try_from(data.nrows()).map_err(plot_error)?;
    let ny = u32::try_from(data.ncols()).map_err(plot_error)?;
    let mut image = Pixmap::new(nx, ny).ok_or_else(|| plot_error("invalid heatmap dimensions"))?;
    // Model arrays are (x, y). PNG scanlines start at the largest y.
    let pixels = image.data_mut().chunks_exact_mut(4);
    for (pixel, &v) in pixels.zip(data.slice(s![.., ..;-1]).t().iter()) {
        if !v.is_nan() {
            let [r, g, b] = kind.rgb(fraction(v, range));
            pixel.copy_from_slice(&[r, g, b, 255]);
        }
    }
    // Crop to the outer sample *centers*. Each uniform run ends exactly at
    // its shared node, so adjacent pixels meet at physical midpoints even
    // where the spacing changes. No downsampling to the page resolution.
    layer.push_str(&format!(
        r#"<svg x="{x}" y="{TOP}" width="{width}" height="{SIDE}" viewBox="0.5 0.5 {} {}" preserveAspectRatio="none" overflow="hidden"><image width="{nx}" height="{ny}" image-rendering="optimizeSpeed" style="image-rendering:pixelated" xmlns:xlink="http://www.w3.org/1999/xlink" xlink:href="data:image/png;base64,"#,
        nx - 1, ny - 1,
    ));
    STANDARD.encode_string(image.encode_png().map_err(plot_error)?, layer);
    layer.push_str("\"/></svg>\n");
    Ok(())
}

fn colorbar(root: &Canvas<'_>, kind: Heatmap<'_>, range: (f64, f64)) -> Result<()> {
    let (lo, hi) = range;
    let x = LEFT + SIDE + 110;
    let end = x + 90;
    // Overlap neighboring strips by one unit to avoid hairlines in PDF viewers.
    for i in 0..128 {
        let y = TOP + SIDE - i * (SIDE / 128);
        let [r, g, b] = kind.rgb(if lo == hi { 0.5 } else { i as f64 / 127. });
        root.draw(&Rectangle::new(
            [(x, y - SIDE / 128), (end, y + 1)],
            RGBColor(r, g, b).filled(),
        ))
        .map_err(plot_error)?;
    }
    let ink = RGBColor(25, 34, 49);
    let style = ink.stroke_width(4);
    let text = |size, align| {
        TextStyle::from(("serif", size).into_font())
            .color(&ink)
            .pos(Pos::new(align, VPos::Center))
    };
    root.draw(&Rectangle::new([(x, TOP), (end, TOP + SIDE)], style))
        .map_err(plot_error)?;
    if matches!(kind, Heatmap::Values) {
        root.draw_text("Values", &text(76, HPos::Center), ((x + end) / 2, TOP - 76))
            .map_err(plot_error)?;
    }
    let ticks = if matches!(kind, Heatmap::Surface(..)) {
        axes::ticks(range, &[(-10., "low"), (0., "0"), (10., "high")])?
    } else if lo == hi {
        vec![(lo, format!("{lo:e}").trim_end_matches("e0").to_owned())]
    } else if !(hi - lo).is_finite() {
        vec![(lo, format!("{lo:e}")), (hi, format!("{hi:e}"))]
    } else {
        axes::ticks(range, &[])?
    };
    for (v, label) in ticks {
        let y = TOP + SIDE - (fraction(v, range) * SIDE as f64).round() as i32;
        root.draw(&PathElement::new([(end, y), (end + 22, y)], style))
            .map_err(plot_error)?;
        let size = (660 / label.len()).min(76) as i32;
        root.draw_text(&label, &text(size, HPos::Left), (end + 40, y))
            .map_err(plot_error)?;
    }
    Ok(())
}

/// Callers validate grid dimensions, coordinates and samples before writing any files.
pub(crate) fn heatmap(data: &ArrayRef2<f64>, kind: Heatmap<'_>) -> Result<String> {
    let (nx, ny) = data.dim();
    let mut axes = Axes::default();
    let nodes: Vec<_>;
    let (x, y) = match kind {
        Heatmap::Values => {
            axes.title = "Heatmap";
            ((0., (nx - 1) as f64), (0., (ny - 1) as f64))
        }
        Heatmap::Arc(mesh) => {
            let last = mesh.row(mesh.nrows() - 1);
            axes.x_label = "k₁";
            axes.y_label = "k₂";
            ((0., last[0]), (0., last[1]))
        }
        Heatmap::Surface(path, labels, energy) => {
            nodes = path
                .nodes
                .iter()
                .copied()
                .zip(labels.iter().copied())
                .collect();
            axes.x_ticks = &nodes;
            axes.y_label = "E (eV)";
            ((0., path.distance[nx - 1]), (energy[0], energy[ny - 1]))
        }
    };
    let range = if matches!(kind, Heatmap::Surface(..)) {
        (-10., 10.)
    } else {
        data.iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            })
    };
    let mut layer = String::new();
    if let Heatmap::Surface(path, ..) = kind {
        // Split on changes in the actual sample spacing, allowing for roundoff
        // in the path interpolation. Each run includes both of its endpoints.
        let d = &path.distance;
        let mut start = 0;
        for end in 1..nx {
            if end + 1 < nx
                && ((d[end + 1] - d[end]) - (d[end] - d[end - 1])).abs()
                    <= 8. * f64::EPSILON * d[end + 1]
            {
                continue;
            }
            let left = LEFT as f64 + d[start] / x.1 * SIDE as f64;
            let width = (d[end] - d[start]) / x.1 * SIDE as f64;
            add_image(
                &mut layer,
                data.slice(s![start..=end, ..]),
                kind,
                range,
                left,
                width,
            )?;
            start = end;
        }
    } else {
        add_image(
            &mut layer,
            data.view(),
            kind,
            range,
            LEFT as f64,
            SIDE as f64,
        )?;
    }
    let mut svg = create_svg((3100, 2400), |root| {
        draw_axes(root, &axes, BOUNDS, x, y)?;
        colorbar(root, kind, range)
    })?;
    super::insert_layer(&mut svg, &layer)?;
    Ok(svg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{draw_heatmap, kpath::interpolate_k_path};
    use ndarray::{Array2, array};
    use resvg::{tiny_skia::Transform, usvg};

    fn render(svg: &str) -> Pixmap {
        let tree = usvg::Tree::from_str(svg, &usvg::Options::default()).unwrap();
        let mut page = Pixmap::new(3100, 2400).unwrap();
        resvg::render(&tree, Transform::identity(), &mut page.as_mut());
        page
    }

    // Pixel coordinates relative to the top-left corner of the data rectangle.
    fn rgb(page: &Pixmap, x: i32, y: i32) -> [u8; 3] {
        let p = page.pixel((x + LEFT) as u32, (y + TOP) as u32).unwrap();
        [p.red(), p.green(), p.blue()]
    }

    fn label(svg: &str, name: &str) -> (i32, i32) {
        let doc = usvg::roxmltree::Document::parse(svg).unwrap();
        let tag = doc
            .descendants()
            .find(|n| n.has_tag_name("text") && n.text().unwrap().trim() == name)
            .unwrap();
        let coord = |attr: &str| tag.attribute(attr).unwrap().parse().unwrap();
        (coord("x"), coord("y"))
    }

    #[test]
    fn png_keeps_nan_holes_and_matches_colorbar_over_extreme_ranges() -> Result<()> {
        let file = std::env::temp_dir().join(format!("rustb-heatmap-{}.png", std::process::id()));
        let data = array![[f64::MIN, f64::NAN], [0., f64::NAN], [f64::MAX, f64::NAN]];
        draw_heatmap(&data.t(), file.to_str().unwrap())?;
        let page = Pixmap::decode_png(&std::fs::read(&file)?).unwrap();
        std::fs::remove_file(file)?;
        for (y, color) in [
            (8, [255, 0, 0]),
            (SIDE / 2, [128, 255, 180]),
            (SIDE - 8, [128, 0, 255]),
        ] {
            assert_eq!(rgb(&page, SIDE / 2 - 2, y), color);
            assert_eq!(rgb(&page, SIDE / 2 + 2, y), [255; 3]);
        }
        assert_eq!(rgb(&page, SIDE + 155, 8), [255, 0, 0]);
        assert_eq!(rgb(&page, SIDE + 155, SIDE - 8), [128, 0, 255]);
        Ok(())
    }

    #[test]
    fn nonsquare_arc_preserves_xy_and_fractional_pixel_centers() -> Result<()> {
        let data = array![[0., 1., 10.], [12., 15., 20.]];
        let svg = heatmap(&data, Heatmap::Arc(&KMesh::new([2, 3])?))?;
        assert_eq!(label(&svg, "0.5").0, LEFT + SIDE);
        assert_eq!(label(&svg, "0.6").1, TOP + SIDE / 10);
        let page = render(&svg);
        // y = 0, 1/3, 2/3; boundaries are at 1/6 and 1/2.
        for (x, column) in [
            (SIDE / 2 - 2, [[0, 0, 0], [65, 9, 103], [147, 37, 103]]),
            (
                SIDE / 2 + 2,
                [[220, 80, 57], [232, 145, 97], [252, 254, 164]],
            ),
        ] {
            for (i, y) in [3 * SIDE / 4, SIDE / 4].into_iter().enumerate() {
                assert_eq!(rgb(&page, x, y + 2), column[i]);
                assert_eq!(rgb(&page, x, y - 2), column[i + 1]);
            }
        }
        Ok(())
    }

    #[test]
    fn path_images_and_ticks_follow_nonuniform_node_distances() -> Result<()> {
        let path = interpolate_k_path(&array![[1.]], 1, &array![[0.], [0.0625], [0.8125]], 5)?;
        let energy = EnergyGrid::new(-1., 1., 2)?;
        let data = array![[-10., 10.], [-9., 2.], [0., 0.], [2., -9.], [10., -10.]];
        let svg = heatmap(&data, Heatmap::Surface(&path, &["G", "X", "M"], &energy))?;
        assert_eq!(
            label(&svg, "X").0,
            LEFT + (SIDE as f64 / 13.).round() as i32
        );
        assert_eq!(label(&svg, "high").1, TOP);
        assert_eq!(label(&svg, "low").1, TOP + SIDE);
        let page = render(&svg);
        let colors = [
            [0, 0, 0],
            [65, 9, 103],
            [147, 37, 103],
            [220, 80, 57],
            [252, 254, 164],
        ];
        // Distances [0, 1, 5, 9, 13]/16: check both sides of every midpoint.
        for (i, midpoint) in [1, 6, 14, 22].into_iter().enumerate() {
            let x = SIDE * midpoint / 26;
            for (p, j) in [(x - 2, i), (x + 2, i + 1)] {
                assert_eq!(rgb(&page, p, SIDE / 2 + 2), colors[j]);
                assert_eq!(rgb(&page, p, SIDE / 2 - 2), colors[4 - j]);
            }
        }
        Ok(())
    }

    #[test]
    fn long_legs_cannot_overpaint_a_short_neighbor() -> Result<()> {
        let path = interpolate_k_path(
            &array![[1.]],
            1,
            &array![[0.], [0.5], [0.5625], [0.9375]],
            4,
        )?;
        let energy = EnergyGrid::new(-1., 1., 2)?;
        let data = array![[-9., -9.], [0., 0.], [2., 2.], [0., 0.]];
        let svg = heatmap(
            &data,
            Heatmap::Surface(&path, &["A", "B", "C", "D"], &energy),
        )?;
        let page = render(&svg);
        // The short leg spans [8, 9]/15. Its endpoint colors still use [-10, 10].
        let mid = SIDE * 17 / 30;
        for dx in [2, 60, 70] {
            assert_eq!(rgb(&page, mid - dx, 100), [147, 37, 103]);
            assert_eq!(rgb(&page, mid + dx, 100), [220, 80, 57]);
        }
        Ok(())
    }

    #[test]
    fn border_does_not_cover_the_first_or_last_sample() -> Result<()> {
        let mut data = Array2::zeros((513, 513));
        data[[0, 5]] = 1.;
        data[[512, 512]] = 1.;
        let page = render(&heatmap(&data, Heatmap::Values)?);
        assert_eq!(rgb(&page, 0, SIDE - 19), [255, 0, 0]);
        assert_eq!(rgb(&page, SIDE - 1, 0), [255, 0, 0]);
        Ok(())
    }

    #[test]
    fn a_peak_narrower_than_a_page_pixel_is_kept_in_the_embedded_raster() -> Result<()> {
        let mut data = Array2::zeros((4097, 32));
        data[[23, 5]] = 1.;
        let svg = heatmap(&data, Heatmap::Values)?;
        assert_eq!(svg.matches("<image ").count(), 1);
        let (_, payload) = svg.split_once("data:image/png;base64,").unwrap();
        let png = STANDARD.decode(payload.split_once('"').unwrap().0).unwrap();
        let image = Pixmap::decode_png(&png).unwrap();
        assert_eq!((image.width(), image.height()), (4097, 32));
        let peak = image.pixel(23, 31 - 5).unwrap();
        assert_eq!([peak.red(), peak.green(), peak.blue()], [255, 0, 0]);
        Ok(())
    }
}
