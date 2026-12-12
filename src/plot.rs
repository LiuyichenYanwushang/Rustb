//! Render calculated observables without a solver, external process or display.
//! File-oriented functions accept `.pdf`, `.svg` or `.png` (default PDF).
//! PDF and PNG use the bundled DejaVu Serif font; standalone SVG viewers may
//! substitute their own serif font. Labels are plain text, not TeX. Use SVG
//! for other scripts (e.g. CJK) or scatter plots near a million points: the
//! in-process PDF/PNG converter limits the number of SVG elements.

mod axes;
mod heatmap;
use crate::{KPath, Result, TbError};
pub use axes::wannier_centres;
pub(crate) use axes::{auto_range, draw_axes, pixel};
pub(crate) use heatmap::{Heatmap, heatmap};
use ndarray::ArrayRef2;
use plotters::coord::Shift;
use plotters::prelude::*;
use plotters::style::text_anchor::{HPos, Pos, VPos};
use resvg::{tiny_skia, usvg};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

pub(crate) type Canvas<'a> = DrawingArea<SVGBackend<'a>, Shift>;

/// Optional axis limits and text for a 2D figure. Unspecified limits follow the data.
#[derive(Clone, Copy, Default)]
pub struct Axes<'a> {
    /// Use a square plotting area (independent of the ranges).
    pub square: bool,
    /// Horizontal limits, from left to right.
    pub x_range: Option<(f64, f64)>,
    /// Vertical limits, from bottom to top.
    pub y_range: Option<(f64, f64)>,
    pub x_label: &'a str,
    pub y_label: &'a str,
    pub title: &'a str,
    /// Nonempty lists replace the numeric tick labels.
    pub x_ticks: &'a [(f64, &'a str)],
    pub y_ticks: &'a [(f64, &'a str)],
}

pub(crate) fn plot_error(error: impl std::fmt::Display) -> TbError {
    TbError::Other(format!("plot rendering failed: {error}"))
}

pub(crate) fn create_svg(
    size: (u32, u32),
    draw: impl FnOnce(&Canvas<'_>) -> Result<()>,
) -> Result<String> {
    let mut svg = String::new();
    {
        let root = SVGBackend::with_string(&mut svg, size).into_drawing_area();
        root.fill(&WHITE).map_err(plot_error)?;
        draw(&root)?;
        root.present().map_err(plot_error)?;
    }
    Ok(svg)
}

// Insert below the vector axes. Plotters emits the white background as
// the first self-closing rectangle.
fn insert_layer(svg: &mut String, layer: &str) -> Result<()> {
    let background = svg
        .find("/>")
        .ok_or_else(|| plot_error("missing SVG background"))?;
    svg.insert_str(background + 2, layer);
    Ok(())
}

pub(crate) fn insert_raster(svg: &mut String, image: &tiny_skia::Pixmap) -> Result<()> {
    use base64::{Engine, engine::general_purpose::STANDARD};
    let layer = format!(
        r#"<image width="{}" height="{}" xmlns:xlink="http://www.w3.org/1999/xlink" xlink:href="data:image/png;base64,{}"/>"#,
        image.width(),
        image.height(),
        STANDARD.encode(image.encode_png().map_err(plot_error)?)
    );
    insert_layer(svg, &layer)
}

pub(crate) fn save_svg(svg: &str, output: &Path) -> Result<()> {
    let extension = output.extension().and_then(|s| s.to_str()).unwrap_or("");
    if extension.eq_ignore_ascii_case("svg") {
        return Ok(fs::write(output, svg)?);
    }
    let mut options = usvg::Options::default();
    options
        .fontdb_mut()
        .load_font_data(include_bytes!("plot/DejaVuSerif.ttf").to_vec());
    options.fontdb_mut().set_serif_family("DejaVu Serif");
    let tree = usvg::Tree::from_str(svg, &options).map_err(plot_error)?;
    check_glyphs(tree.root())?;
    let bytes = if extension.eq_ignore_ascii_case("png") {
        let size = tree.size().to_int_size();
        let mut image = tiny_skia::Pixmap::new(size.width(), size.height())
            .ok_or_else(|| plot_error("invalid image dimensions"))?;
        resvg::render(&tree, tiny_skia::Transform::identity(), &mut image.as_mut());
        image.encode_png().map_err(plot_error)?
    } else {
        svg2pdf::to_pdf(
            &tree,
            Default::default(),
            svg2pdf::PageOptions { dpi: 450. },
        )
        .map_err(plot_error)?
    };
    Ok(fs::write(output, bytes)?)
}

// A missing glyph in an axis label can change its scientific meaning. Do
// not silently substitute .notdef when an installed font cannot be used.
fn check_glyphs(group: &usvg::Group) -> Result<()> {
    for node in group.children() {
        match node {
            usvg::Node::Group(g) => check_glyphs(g)?,
            usvg::Node::Text(text) => {
                if let Some(glyph) = text
                    .layouted()
                    .iter()
                    .flat_map(|s| &s.positioned_glyphs)
                    .find(|g| g.id.0 == 0)
                {
                    return Err(plot_error(format!(
                        "unsupported DejaVu Serif glyph {:?}; use SVG or change the label",
                        glyph.text
                    )));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// Write a band plot and its data to the directory `output`.
///
/// Pass a finite `(path.points.nrows(), nbands)` array with at least one
/// column, e.g. electronic energies or positive-branch magnon frequencies.
/// Every column is plotted as supplied, without sorting or shifting it. There
/// must be one nonempty label per path node. Control characters, double quotes,
/// backslashes and backticks are not supported in node labels.
///
/// The directory receives `BAND.dat` (distance followed by the bands),
/// `KLABELS` (node distances and labels), `print.py` (a Matplotlib alternative)
/// and a vector `plot.pdf`. The numeric fields in
/// both text tables round-trip to the supplied `f64` values. Invalid path
/// metadata, labels or bands are rejected before touching the output. Writes
/// are not atomic: an I/O failure can leave partial files. If rendering fails,
/// for example because a label is missing from DejaVu Serif, the data tables
/// and script are still available.
///
/// ```no_run
/// use Rustb::prelude::*;
/// use ndarray::array;
/// # fn main() -> Rustb::Result<()> {
/// let mut model = Model::<false, 1>::new(array![[1.]], array![[0.]], None)?;
/// model.add_hop(-1., 0, 0, &array![1], None)?;
/// let path = model.kpath(&array![[0.], [0.5], [0.]], 101)?;
/// let energies = model.energies(on(&path).parallel())?;
/// plot::bands(&path, &energies, &["Γ", "X", "Γ"], "bands")?;
/// # Ok(()) }
/// ```
pub fn bands(
    path: &KPath,
    bands: &ArrayRef2<f64>,
    labels: &[&str],
    output: impl AsRef<Path>,
) -> Result<()> {
    validate_labels(path, labels)?;
    validate_energies(path, bands)?;
    let output = output.as_ref();
    if output.as_os_str().is_empty() {
        return Err(TbError::Other("a band output directory is required".into()));
    }
    fs::create_dir_all(output).map_err(|e| TbError::DirectoryCreation {
        path: output.display().to_string(),
        message: e.to_string(),
    })?;
    let mut file = BufWriter::new(File::create(output.join("BAND.dat"))?);
    for (distance, row) in path.distance.iter().zip(bands.rows()) {
        write!(file, "{distance}")?;
        for &energy in row {
            write!(file, "    {energy}")?;
        }
        writeln!(file)?;
    }
    file.flush()?;
    let mut file = File::create(output.join("KLABELS"))?;
    for (distance, label) in path.nodes.iter().zip(labels) {
        writeln!(file, "{distance}      {label}")?;
    }
    fs::write(output.join("print.py"), PRINT_BANDS)?;

    Axes::default().band_plot(
        path,
        &[(bands, axes::BLUE)],
        labels,
        &output.join("plot.pdf"),
    )
}

const PRINT_BANDS: &str = r#"import numpy as np
import matplotlib.pyplot as plt

data = np.loadtxt('BAND.dat')
k_nodes, labels = [], []
with open('KLABELS', encoding='utf-8') as file:
    for line in file:
        position, label = line.strip().split(maxsplit=1)
        k_nodes.append(float(position))
        labels.append(label)
fig, ax = plt.subplots()
ax.plot(data[:, 0], data[:, 1:], c='b')
for x in k_nodes:
    ax.axvline(x, c='k')
ax.set_xticks(k_nodes)
ax.set_xticklabels(labels)
ax.set_ylabel('Energy (eV)')
ax.set_xlim([0, k_nodes[-1]])
fig.savefig('band.pdf')
"#;

fn invalid_char(c: char) -> bool {
    c.is_control() || matches!(c, '\u{fffe}' | '\u{ffff}')
}

pub(crate) fn validate_labels(path: &KPath, labels: &[&str]) -> Result<()> {
    path.validate()?;
    if path.nodes.last().is_none_or(|&end| end <= 0.0) {
        return Err(TbError::Other(
            "a plot requires a nonzero path length".into(),
        ));
    }
    if labels.len() != path.nodes.len() {
        return Err(TbError::PathLengthMismatch {
            expected: path.nodes.len(),
            actual: labels.len(),
        });
    }
    // Keep the same label contract for the existing text and script outputs.
    if labels.iter().any(|label| {
        label.trim().is_empty()
            || label.contains(['"', '\\', '`'])
            || label.chars().any(invalid_char)
    }) {
        return Err(TbError::Other("invalid path label".into()));
    }
    Ok(())
}

fn validate_energies(path: &KPath, bands: &ArrayRef2<f64>) -> Result<()> {
    if bands.nrows() != path.points.nrows() || bands.ncols() == 0 {
        return Err(TbError::InvalidArrayShape {
            expected: vec![path.points.nrows(), bands.ncols().max(1)],
            found: bands.shape().to_vec(),
        });
    }
    if bands.iter().any(|e| !e.is_finite()) {
        return Err(TbError::Other("band energies must be finite".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Kpath, Model};
    use ndarray::{Array2, array};

    #[test]
    fn bands_preserve_supplied_columns_distances_and_labels() -> Result<()> {
        let model = Model::<false, 1>::new(array![[2.]], array![[0.]], None)?;
        let path = model.kpath(&array![[0.], [2e-9]], 3)?;
        // More columns than the model has bands, deliberately unsorted and strided.
        // Six decimal places would collapse the path and the first splitting.
        let energies = array![[1.0000001, 2., 3.], [1., -5., -6.]];
        let labels = ["Γ", "K' near"];
        let output = std::env::temp_dir().join(format!("rustb-bands-{}", std::process::id()));
        bands(&path, &energies.t(), &labels, &output)?;
        let table = fs::read_to_string(output.join("BAND.dat"))?;
        assert_eq!(table.lines().count(), 3);
        for (i, line) in table.lines().enumerate() {
            let values: Vec<f64> = line
                .split_whitespace()
                .map(|v| v.parse().unwrap())
                .collect();
            assert_eq!(
                values,
                [path.distance[i], energies[[0, i]], energies[[1, i]]]
            );
        }
        let nodes = fs::read_to_string(output.join("KLABELS"))?;
        assert_eq!(nodes.lines().count(), 2);
        for (i, line) in nodes.lines().enumerate() {
            let (distance, label) = line.split_once(' ').unwrap();
            assert_eq!(distance.parse::<f64>().unwrap(), path.nodes[i]);
            assert_eq!(label.trim_start(), labels[i]);
        }
        assert!(fs::read_to_string(output.join("print.py"))?.contains("BAND.dat"));
        assert!(fs::read(output.join("plot.pdf"))?.starts_with(b"%PDF"));
        fs::remove_dir_all(output)?;
        Ok(())
    }

    #[test]
    fn image_outputs_use_both_spins_escape_labels_and_wrap_wilson_phases() -> Result<()> {
        let model = Model::<false, 1>::new(array![[1.]], array![[0.]], None)?;
        let path = model.kpath(&array![[0.], [0.25], [1.]], 3)?;
        let dir = std::env::temp_dir().join(format!("rustb-figures-{}", std::process::id()));
        fs::create_dir_all(&dir)?;
        let axes = Axes {
            y_range: Some((-1., 1.)),
            ..Default::default()
        };
        let e = array![[-0.5], [0.], [0.5]];
        axes.spin_bands(
            &path,
            &e,
            &(-&e),
            &["Γ", "X&Y", "<K>"],
            dir.join("spin.svg"),
        )?;
        let svg = fs::read_to_string(dir.join("spin.svg"))?;
        assert!(svg.contains("X&amp;Y") && svg.contains("&lt;K&gt;"));
        assert!(svg.contains("#D62728") && svg.contains("#194FA2"));
        assert!(svg.contains("1065,857")); // 1/4 of the distance, not 1/2 of the sample count
        assert!(!dir.join("BAND.dat").exists());
        axes.bands(&path, &e, &["Γ", "X", "M"], dir.join("single.png"))?;
        assert!(fs::read(dir.join("single.png"))?.starts_with(b"\x89PNG\r\n\x1a\n"));
        wannier_centres(&array![[0., -1., 1.]], dir.join("phase.svg"))?;
        let wcc = fs::read_to_string(dir.join("phase.svg"))?;
        assert_eq!(wcc.matches("<circle").count(), 4);
        assert!(wcc.contains("Path fraction") && wcc.contains("0.5"));
        assert_eq!(wcc.matches("2π").count(), 1); // phases only, not the transverse path
        assert!(wannier_centres(&array![[0.]], dir.join("invalid.svg")).is_err());
        assert!(axes.bands(&path, &e, &["Γ", "X", "M"], &dir).is_err());
        let missing = Axes {
            title: "能量",
            ..axes
        };
        assert!(
            missing
                .line(&[0., 1.], &[0., 1.], dir.join("missing.pdf"))
                .is_err()
        );
        assert!(!dir.join("missing.pdf").exists());
        let invalid = Axes {
            title: "X\u{fffe}",
            ..axes
        };
        assert!(
            invalid
                .line(&[0., 1.], &[0., 1.], dir.join("invalid.svg"))
                .is_err()
        );
        assert!(!dir.join("invalid.svg").exists());
        fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn bands_reject_invalid_inputs_before_writing() -> Result<()> {
        let model = Model::<false, 1>::new(array![[1.]], array![[0.]], None)?;
        let mut path = model.kpath(&array![[0.], [0.5]], 2)?;
        let output =
            std::env::temp_dir().join(format!("rustb-invalid-bands-{}", std::process::id()));
        let labels = ["Γ", "X"];
        for bad in [
            Array2::zeros((2, 0)),
            Array2::zeros((1, 2)),
            array![[0.], [f64::NAN]],
        ] {
            assert!(bands(&path, &bad, &labels, &output).is_err());
        }
        let energies = array![[1.], [2.]];
        for bad in ["", "a\nb", "\"", "`", "\\", "X\u{ffff}"] {
            assert!(bands(&path, &energies, &["Γ", bad], &output).is_err());
        }
        path.nodes[1] = f64::INFINITY;
        assert!(bands(&path, &energies, &labels, &output).is_err());
        path.nodes = array![0., 0.5];
        path.distance = array![0.];
        assert!(bands(&path, &energies, &labels, &output).is_err());
        assert!(!output.exists());
        Ok(())
    }
}
