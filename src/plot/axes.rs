//! Shared tick, coordinate and clipping conventions for in-memory plots.
use super::*;

const INK: RGBColor = RGBColor(25, 34, 49);
pub(super) const BLUE: RGBColor = RGBColor(25, 79, 162);

type Limits = (f64, f64);

pub(crate) fn auto_range(values: impl Iterator<Item = f64>) -> Result<Limits> {
    let (lo, hi) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| {
        (a.min(v), b.max(v))
    });
    let margin = if lo == hi { lo.abs().max(1.) } else { hi - lo } * 0.05;
    check_range(((lo - margin).max(f64::MIN), (hi + margin).min(f64::MAX)))
}

fn check_range((a, b): Limits) -> Result<Limits> {
    if a < b && (b - a).is_finite() {
        Ok((a, b))
    } else {
        Err(plot_error(
            "need increasing finite axis limits and finite span",
        ))
    }
}

pub(crate) fn pixel(v: f64, (low, high): Limits, start: i32, end: i32) -> i32 {
    (start as f64 + (v - low) / (high - low) * (end - start) as f64).round() as i32
}

pub(super) fn ticks((a, b): Limits, custom: &[(f64, &str)]) -> Result<Vec<(f64, String)>> {
    if !custom.is_empty() {
        if custom
            .iter()
            .any(|(x, s)| !x.is_finite() || s.chars().any(invalid_char))
        {
            return Err(plot_error("invalid tick position or text"));
        }
        return Ok(custom
            .iter()
            .filter(|(x, _)| (a..=b).contains(x))
            .map(|&(x, s)| (x, s.to_owned()))
            .collect());
    }
    // Use integer multiples rather than repeatedly adding to a floating offset.
    let raw = (b - a) / 8.;
    let unit = 10_f64.powf(raw.log10().floor());
    let step = [1., 2., 5., 10.]
        .map(|s| s * unit)
        .into_iter()
        .find(|s| *s >= raw)
        .unwrap_or(b - a);
    let first = (a / step).ceil();
    let mut ticks = Vec::new();
    for i in 0..=8 {
        let v = (first + i as f64) * step;
        if !(a..=b).contains(&v) || ticks.last().is_some_and(|&(last, _)| v == last) {
            continue;
        }
        let precision = (-step.log10().floor()).clamp(0., 16.) as usize;
        let s = if v == 0. {
            "0".to_owned()
        } else if !(1e-3..1e5).contains(&v.abs()) {
            let decimals = (v.abs().log10().floor() - step.log10().floor()).clamp(0., 16.) as usize;
            format!("{v:.decimals$e}")
        } else {
            format!("{v:.precision$}")
        };
        ticks.push((v, s));
    }
    // A small splitting on top of a large offset can round two ticks
    // to identical text. The endpoints in round-tripping format are distinct.
    if ticks.len() < 2 || ticks.windows(2).any(|p| p[0].1 == p[1].1) {
        return Ok(vec![(a, format!("{a:e}")), (b, format!("{b:e}"))]);
    }
    Ok(ticks)
}

pub(crate) fn draw_axes(
    root: &Canvas<'_>,
    axes: &Axes<'_>,
    [left, top, right, bottom]: [i32; 4],
    x: Limits,
    y: Limits,
) -> Result<()> {
    let text = |size, align| {
        TextStyle::from(("serif", size).into_font())
            .color(&INK)
            .pos(Pos::new(align, VPos::Center))
    };
    let size = |label: &str, width: i32, maximum: i32| {
        (width / label.chars().count().max(1) as i32).clamp(1, maximum)
    };
    let center = |label, width| text(size(label, width, 90), HPos::Center);
    let style = INK.stroke_width(5);
    // Keep the entire 5-pixel frame and ticks outside the data rectangle:
    // a heatmap's first and last half-cells may be only one pixel wide.
    let frame = [
        (left - 3, top - 3),
        (right + 3, top - 3),
        (right + 3, bottom + 3),
        (left - 3, bottom + 3),
        (left - 3, top - 3),
    ];
    root.draw(&PathElement::new(frame, style))
        .map_err(plot_error)?;
    let mut labels: Vec<(i32, String)> = Vec::new();
    for (v, label) in ticks(x, axes.x_ticks)? {
        let p = pixel(v, x, left, right);
        root.draw(&PathElement::new(
            [(p, bottom + 3), (p, bottom + 22)],
            style,
        ))
        .map_err(plot_error)?;
        // A short k-path leg can be less than a glyph wide. Keep both true
        // tick marks and show the two labels together instead of overprinting.
        if let Some((last, name)) = labels.last_mut()
            && (p - *last).abs() < 80
        {
            name.push('|');
            name.push_str(&label);
        } else {
            labels.push((p, label));
        }
    }
    for (p, label) in labels {
        root.draw_text(
            &label,
            &text(size(&label, 400, 84), HPos::Center),
            (p, bottom + 77),
        )
        .map_err(plot_error)?;
    }
    for (v, label) in ticks(y, axes.y_ticks)? {
        let p = pixel(v, y, bottom, top);
        for (x, dx) in [(left - 3, -18), (right + 3, 18)] {
            root.draw(&PathElement::new([(x, p), (x + dx, p)], style))
                .map_err(plot_error)?;
        }
        root.draw_text(
            &label,
            &text(size(&label, 480, 80), HPos::Right),
            (left - 32, p),
        )
        .map_err(plot_error)?;
    }
    if !axes.title.is_empty() {
        root.draw_text(
            axes.title,
            &center(axes.title, right - left),
            ((left + right) / 2, top - 85),
        )
        .map_err(plot_error)?;
    }
    if !axes.x_label.is_empty() {
        root.draw_text(
            axes.x_label,
            &center(axes.x_label, right - left),
            ((left + right) / 2, bottom + 195),
        )
        .map_err(plot_error)?;
    }
    if !axes.y_label.is_empty() {
        root.draw_text(
            axes.y_label,
            &center(axes.y_label, bottom - top).transform(FontTransform::Rotate270),
            (72, (top + bottom) / 2),
        )
        .map_err(plot_error)?;
    }
    Ok(())
}

// Clip entire segments, not individual endpoints: clamping an out-of-frame
// polyline draws spurious horizontal bands at the edges of a zoomed view.
fn clip(a: [f64; 2], b: [f64; 2], ranges: [Limits; 2]) -> Option<([f64; 2], [f64; 2])> {
    let (mut p, mut q) = (a, b);
    for (i, (lo, hi)) in ranges.into_iter().enumerate() {
        for edge in [lo, hi] {
            let outside = |v| if edge == lo { v < lo } else { v > hi };
            if outside(p[i]) && outside(q[i]) {
                return None;
            }
            if outside(p[i]) || outside(q[i]) {
                // Compute the smaller weight directly; 1-t loses it for a
                // distant outlier when the intersection is near an endpoint.
                let (near, far) = if (edge - p[i]).abs() <= (edge - q[i]).abs() {
                    (p, q)
                } else {
                    (q, p)
                };
                let span = far[i] - near[i];
                let t = (edge - near[i]) / span;
                let j = 1 - i;
                let mut cross = (1. - t) * near[j] + t * far[j];
                // At high zoom, subtracting a distant endpoint can swallow
                // the edge itself. Evaluate from the intercept instead, using
                // a compensated difference of products for its numerator.
                if edge.abs() < (edge - near[i]).abs() {
                    let p = near[i] * far[j];
                    let det = near[j].mul_add(far[i], -p) - near[i].mul_add(far[j], -p);
                    let value = edge.mul_add(far[j] - near[j], det) / span;
                    if value.is_finite()
                        && span.is_finite()
                        && span.abs() >= f64::MIN_POSITIVE.sqrt()
                    {
                        cross = value;
                    }
                }
                let end = if outside(p[i]) { &mut p } else { &mut q };
                end[i] = edge;
                end[j] = cross;
            }
        }
    }
    Some((p, q))
}

struct View {
    bounds: [i32; 4],
    x: Limits,
    y: Limits,
}

impl View {
    fn position(&self, [a, b]: [f64; 2]) -> (i32, i32) {
        let [left, top, right, bottom] = self.bounds;
        (pixel(a, self.x, left, right), pixel(b, self.y, bottom, top))
    }

    fn line(
        &self,
        root: &Canvas<'_>,
        samples: impl Iterator<Item = [f64; 2]>,
        color: RGBColor,
    ) -> Result<()> {
        let mut previous = None;
        let mut points = Vec::new();
        let flush = |points: &mut Vec<_>| {
            root.draw(&PathElement::new(
                std::mem::take(points),
                color.stroke_width(9),
            ))
            .map_err(plot_error)
        };
        for next in samples {
            if next.iter().any(|v| v.is_nan()) {
                previous = None;
                if !points.is_empty() {
                    flush(&mut points)?;
                }
                continue;
            }
            if let Some(last) = previous
                && let Some((a, b)) = clip(last, next, [self.x, self.y])
            {
                let start = self.position(a);
                if points.last() != Some(&start) {
                    if !points.is_empty() {
                        flush(&mut points)?;
                    }
                    points.push(start);
                }
                points.push(self.position(b));
            }
            previous = Some(next);
        }
        if !points.is_empty() {
            flush(&mut points)?;
        }
        Ok(())
    }

    fn point(&self, root: &Canvas<'_>, p: [f64; 2], radius: i32) -> Result<()> {
        if (self.x.0..=self.x.1).contains(&p[0]) && (self.y.0..=self.y.1).contains(&p[1]) {
            root.draw(&Circle::new(self.position(p), radius, INK.filled()))
                .map_err(plot_error)?;
        }
        Ok(())
    }
}

impl Axes<'_> {
    fn figure(
        &self,
        x: Limits,
        y: Limits,
        output: &Path,
        draw: impl FnOnce(&Canvas<'_>, &View) -> Result<()>,
    ) -> Result<()> {
        let top = if self.title.is_empty() { 82 } else { 164 };
        let bottom = top + if self.square { 2300 } else { 1550 };
        let height = bottom + if self.x_label.is_empty() { 172 } else { 280 };
        let view = View {
            bounds: [490, top, 2790, bottom],
            x: check_range(self.x_range.unwrap_or(x))?,
            y: check_range(self.y_range.unwrap_or(y))?,
        };
        if [self.title, self.x_label, self.y_label]
            .iter()
            .any(|s| s.chars().any(invalid_char))
        {
            return Err(plot_error("control character in axis label"));
        }
        let svg = create_svg((3000, height as u32), |root| {
            draw(root, &view)?;
            draw_axes(root, self, view.bounds, view.x, view.y)
        })?;
        save_svg(&svg, output)
    }

    /// Join samples in input order. NaN pairs break the line; infinite values are errors.
    pub fn line(&self, x: &[f64], y: &[f64], output: impl AsRef<Path>) -> Result<()> {
        let (xr, yr) = ranges(x, y)?;
        self.figure(xr, yr, output.as_ref(), |root, view| {
            view.line(root, x.iter().zip(y).map(|(&x, &y)| [x, y]), BLUE)
        })
    }

    /// Draw paired samples without connecting them. NaN pairs are skipped.
    pub fn points(&self, x: &[f64], y: &[f64], output: impl AsRef<Path>) -> Result<()> {
        let (xr, yr) = ranges(x, y)?;
        self.figure(xr, yr, output.as_ref(), |root, view| {
            for (&x, &y) in x.iter().zip(y) {
                view.point(root, [x, y], 5)?;
            }
            Ok(())
        })
    }

    /// Plot the supplied energies to one image, without writing tables. Node
    /// labels replace `x_ticks`; `y_label` defaults to `E (eV)`.
    pub fn bands(
        &self,
        path: &KPath,
        energies: &ArrayRef2<f64>,
        labels: &[&str],
        output: impl AsRef<Path>,
    ) -> Result<()> {
        validate_labels(path, labels)?;
        validate_energies(path, energies)?;
        self.band_plot(path, &[(energies, BLUE)], labels, output.as_ref())
    }

    /// Overlay spin-up (red) and spin-down (blue) energies on the same path.
    pub fn spin_bands(
        &self,
        path: &KPath,
        up: &ArrayRef2<f64>,
        down: &ArrayRef2<f64>,
        labels: &[&str],
        output: impl AsRef<Path>,
    ) -> Result<()> {
        validate_labels(path, labels)?;
        validate_energies(path, up)?;
        validate_energies(path, down)?;
        self.band_plot(
            path,
            &[(up, RGBColor(214, 39, 40)), (down, BLUE)],
            labels,
            output.as_ref(),
        )
    }

    pub(super) fn band_plot(
        &self,
        path: &KPath,
        channels: &[(&ArrayRef2<f64>, RGBColor)],
        labels: &[&str],
        output: &Path,
    ) -> Result<()> {
        let nodes: Vec<_> = path
            .nodes
            .iter()
            .copied()
            .zip(labels.iter().copied())
            .collect();
        let y = auto_range(channels.iter().flat_map(|(e, _)| e.iter().copied()))?;
        let axes = Axes {
            x_ticks: &nodes,
            y_label: if self.y_label.is_empty() {
                "E (eV)"
            } else {
                self.y_label
            },
            ..*self
        };
        axes.figure(
            (0., path.nodes[path.nodes.len() - 1]),
            y,
            output,
            |root, view| {
                let [left, top, right, bottom] = view.bounds;
                for &(v, _) in &nodes {
                    if v > view.x.0 && v < view.x.1 {
                        let x = pixel(v, view.x, left, right);
                        root.draw(&PathElement::new(
                            [(x, top), (x, bottom)],
                            RGBColor(175, 184, 199).stroke_width(4),
                        ))
                        .map_err(plot_error)?;
                    }
                }
                if view.y.0 < 0. && view.y.1 > 0. {
                    let zero = pixel(0., view.y, bottom, top);
                    for x in (left..right).step_by(36) {
                        root.draw(&PathElement::new(
                            [(x, zero), ((x + 20).min(right), zero)],
                            RGBColor(115, 127, 144).stroke_width(4),
                        ))
                        .map_err(plot_error)?;
                    }
                }
                for &(e, color) in channels {
                    for band in e.columns() {
                        view.line(
                            root,
                            path.distance.iter().zip(band).map(|(&x, &y)| [x, y]),
                            color,
                        )?;
                    }
                }
                Ok(())
            },
        )
    }
}

fn ranges(x: &[f64], y: &[f64]) -> Result<(Limits, Limits)> {
    if x.len() != y.len() || x.iter().chain(y).any(|v| v.is_infinite()) {
        return Err(plot_error(
            "expected equally long samples without infinities",
        ));
    }
    let pairs = x
        .iter()
        .zip(y)
        .filter(|(a, b)| a.is_finite() && b.is_finite());
    Ok((
        auto_range(pairs.clone().map(|(&v, _)| v))?,
        auto_range(pairs.map(|(_, &v)| v))?,
    ))
}

/// Draw Wilson-loop phases `(n_occupied, n_loops)` in radians modulo 2π.
/// Columns are equally spaced along the transverse path, including both ends.
/// The horizontal coordinate is the fraction `t` in `k_start + t * dir_1`.
pub fn wannier_centres(phases: &ArrayRef2<f64>, output: impl AsRef<Path>) -> Result<()> {
    use std::f64::consts::{PI, TAU};
    if phases.nrows() == 0 || phases.ncols() < 2 || phases.iter().any(|x| !x.is_finite()) {
        return Err(plot_error(
            "expected finite Wilson phases from at least two loops",
        ));
    }
    let axes = Axes {
        x_label: "Path fraction",
        y_label: "WCC (rad)",
        x_ticks: &[(0., "0"), (0.5, "0.5"), (1., "1")],
        y_ticks: &[(0., "0"), (PI, "π"), (TAU, "2π")],
        ..Default::default()
    };
    axes.figure((0., 1.), (0., TAU), output.as_ref(), |root, view| {
        for ((_, i), &angle) in phases.indexed_iter() {
            let x = i as f64 / (phases.ncols() - 1) as f64;
            let y = angle.rem_euclid(TAU);
            view.point(root, [x, y], 10)?;
            if y == 0. {
                view.point(root, [x, TAU], 10)?;
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ticks_distinguish_small_splittings() -> Result<()> {
        for range in [
            (0.1, 0.10000000000000002),
            (0.01, 0.01000000000000004),
            (-1e-8, 1e-8),
        ] {
            let labels = ticks(range, &[])?;
            assert!(labels.len() >= 2);
            assert!(labels.windows(2).all(|p| p[0].1 != p[1].1));
        }
        Ok(())
    }

    #[test]
    fn short_legs_keep_both_node_labels() -> Result<()> {
        let axes = Axes {
            x_ticks: &[(0., "Γ"), (1e-9, "X"), (1., "M")],
            ..Default::default()
        };
        let svg = create_svg((3000, 1800), |root| {
            draw_axes(root, &axes, [490, 82, 2790, 1632], (0., 1.), (0., 1.))
        })?;
        assert!(svg.contains("Γ|X"));
        Ok(())
    }

    #[test]
    fn cropped_lines_keep_intersections_and_nan_breaks() -> Result<()> {
        let frame = [(0., 1.); 2];
        assert_eq!(
            clip([-1., -2.], [1., 2.], frame),
            Some(([0., 0.], [0.5, 1.]))
        );
        assert_eq!(clip([0., 2.], [1., 3.], frame), None);
        assert_eq!(
            clip([-1e18; 2], [1e18; 2], [(-1., 1.); 2]),
            Some(([-1.; 2], [1.; 2]))
        );
        for (a, b, limit) in [(-1e18, 2e18, 1.), (-1., 10., 1e-17)] {
            for (left, right) in [(a, b), (b, a)] {
                let (p, q) = clip([left; 2], [right; 2], [(-limit, limit); 2]).unwrap();
                for (position, expected) in
                    [(p, left.signum() * limit), (q, right.signum() * limit)]
                {
                    assert!(
                        position
                            .iter()
                            .all(|v| (*v - expected).abs() <= limit * 1e-14)
                    );
                }
            }
        }
        let far = [-1e18; 2];
        assert_eq!(clip(far, [1.; 2], frame), Some(([0.; 2], [1.; 2])));
        assert_eq!(clip([1.; 2], far, frame), Some(([1.; 2], [0.; 2])));
        let view = View {
            bounds: [0, 0, 100, 100],
            x: frame[0],
            y: frame[1],
        };
        let svg = create_svg((100, 100), |root| {
            view.line(
                root,
                [[0., 0.], [0.2, 0.2], [f64::NAN, 0.], [0.5, 0.5], [1., 1.]].into_iter(),
                BLUE,
            )
        })?;
        assert_eq!(svg.matches("<polyline").count(), 2);
        assert!(ranges(&[1.], &[]).is_err());
        assert!(ranges(&[1., f64::NAN], &[f64::NAN, 1.]).is_err());
        assert!(ranges(&[1.], &[f64::INFINITY]).is_err());
        Ok(())
    }
}
