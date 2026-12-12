//! Plot calculated spectra without owning a model or invoking a solver.

use crate::{KPath, Result, TbError};
use gnuplot::{AxesCommon, Color, Figure, Fix, Font, LineStyle, Major, Solid};
use ndarray::ArrayRef2;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::{Command, Stdio};

/// Write a band plot and its data to the directory `output`.
///
/// Pass a finite `(path.points.nrows(), nbands)` array with at least one
/// column, e.g. electronic energies or positive-branch magnon frequencies.
/// Every column is plotted as supplied, without sorting or shifting it. There
/// must be one nonempty label per path node. Control characters, double quotes,
/// backslashes and backticks are not supported in gnuplot tick labels.
///
/// The directory receives `BAND.dat` (distance followed by the bands),
/// `KLABELS` (node distances and labels), `print.py` (a Matplotlib alternative)
/// and `plot.pdf` (requires gnuplot with `pdfcairo`). The numeric fields in
/// both text tables round-trip to the supplied `f64` values. Invalid path
/// metadata, labels or bands are rejected before touching the output. Writes
/// are not atomic: an I/O failure can leave partial files. If only gnuplot
/// fails, the data tables and script are still available.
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
    if bands.nrows() != path.points.nrows() || bands.ncols() == 0 {
        return Err(TbError::InvalidArrayShape {
            expected: vec![path.points.nrows(), bands.ncols().max(1)],
            found: bands.shape().to_vec(),
        });
    }
    if bands.iter().any(|e| !e.is_finite()) {
        return Err(TbError::Other("band energies must be finite".into()));
    }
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

    let mut figure = Figure::new();
    let axes = figure.axes2d();
    for column in bands.columns() {
        axes.lines(
            path.distance.iter(),
            column.iter(),
            &[Color("black"), LineStyle(Solid)],
        );
    }
    axes.set_x_range(Fix(0.0), Fix(path.nodes[path.nodes.len() - 1]));
    axes.set_x_ticks_custom(
        path.nodes
            .iter()
            .zip(labels)
            .map(|(&x, &label)| Major(x, Fix(label))),
        &[],
        &[Font("Times New Roman", 24.0)],
    );
    // Keep user-supplied directory names out of the gnuplot command stream.
    figure.set_terminal("pdfcairo", "plot.pdf");
    render(&figure, Command::new("gnuplot").current_dir(output))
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
    // gnuplot 0.0.39 interpolates custom tick labels into double quotes verbatim.
    if labels.iter().any(|label| {
        label.trim().is_empty()
            || label.contains(['"', '\\', '`'])
            || label.chars().any(char::is_control)
    }) {
        return Err(TbError::Other("invalid gnuplot path label".into()));
    }
    Ok(())
}

pub(crate) fn render(figure: &Figure, command: &mut Command) -> Result<()> {
    // Figure::show internally panics on spawn errors and discards write/status
    // failures. Echo to an infallible memory buffer and own the process instead.
    let mut script = Vec::new();
    figure.echo(&mut script);
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| std::io::Error::other("gnuplot stdin is unavailable"))?;
    // Drain diagnostics while feeding the image: either pipe can exceed the
    // OS buffer, so writing all input before reading stderr can deadlock.
    let (written, output) = std::thread::scope(|scope| {
        let writer = scope.spawn(move || stdin.write_all(&script));
        let output = child.wait_with_output();
        let written = writer
            .join()
            .unwrap_or_else(|_| Err(std::io::Error::other("gnuplot input writer panicked")));
        (written, output)
    });
    let output = output?;
    if !output.status.success() {
        return Err(TbError::Other(format!(
            "gnuplot exited with {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    written?;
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
        for bad in ["", "a\nb", "\"", "`", "\\"] {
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
