//! hr-style real-space exchange input/output and plotting for [`Magnon`].
//!
//! [`Magnon::output_hr`] writes a pair of files:
//!
//! * `<prefix>_magnon_hr.dat` — a wannier90-`_hr.dat`-style matrix element
//!   list. The first content line holds `nsta nR`; every following line is
//!   `Rx Ry Rz a b J` with 1-based matrix indices and a real `J` in eV.
//!   Lines starting with `#` and blank lines are ignored by the reader; CRLF
//!   line endings and tab separators are accepted. The file must list every
//!   `(translation, a, b)` entry exactly once, and the first listed
//!   translation must be `R = 0` (a [`Magnon::validate`] invariant).
//! * `<prefix>_magnon_meta.toml` — the geometry, spin data and reference
//!   structure needed to rebuild a [`Magnon`]: lattice, site positions, spin
//!   quantum numbers, reference axes, propagation vector, the unit / exchange
//!   conventions used by the matrix file, and, from format version 2, the
//!   optional atom table with its site-to-atom mapping. Version 1 metadata is
//!   still read and simply carries no atoms.
//!
//! Splitting the matrix from its metadata follows the Wannier90 convention
//! (`_hr.dat` plus `.win`/`_centres.xyz`): the matrix file stays a plain
//! `R`-resolved block list, while [`Magnon::read`] reconstructs the model from
//! both files. [`Magnon::from_hr`] is the metadata-free entry point for callers
//! that already know the geometry and the reference structure.
//!
//! # Conventions recorded by the metadata
//!
//! | field | value | meaning |
//! |---|---|---|
//! | `energy_unit` | `eV` | exchange tensors and frequencies |
//! | `spin_unit` | `hbar` | `spin[i]` is $S\_i=\lvert m\_i\rvert/2$ |
//! | `exchange_convention` | `unit-vector` | `J` is TB2J's landscape coefficient |
//!
//! # Examples
//!
//! ```rust
//! use ndarray::array;
//! use Rustb::magnon::Magnon;
//!
//! # fn main() -> Rustb::Result<()> {
//! let lat = array![[1.0]];
//! let orb = array![[0.0]];
//! let spin = array![1.5];
//! let axis = array![[0.0, 0.0, 1.0]];
//! let mut magnon = Magnon::<1>::empty(lat, orb, spin, axis)?;
//! magnon.add_iso_exchange(0.01, 0, 0, &array![1])?;
//!
//! let dir = std::env::temp_dir().join(format!("rustb-magnon-doc-{}", std::process::id()));
//! let dir = dir.to_string_lossy().into_owned();
//! magnon.output_hr(&dir, "model")?;
//! let restored = Magnon::<1>::read(&dir, "model")?;
//! std::fs::remove_dir_all(&dir).ok();
//! assert_eq!(restored.ham, magnon.ham);
//! # Ok(())
//! # }
//! ```

use super::{Magnon, SPIN_COMPONENTS, SpiralOrder};
use crate::atom_struct::Atom;
use crate::error::{Result, TbError};
use crate::kpath::Kpath;
use crate::solve_ham::Solve;
use ndarray::{Array1, Array2, Array3, Axis, s};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Version of the Rustb magnon hr format written by [`Magnon::output_hr`].
///
/// Version 2 adds the optional atom table and site-to-atom mapping. Version 1
/// files are still read; they simply carry no atom metadata.
pub const MAGNON_FORMAT_VERSION: u32 = 2;

/// Oldest metadata version accepted by [`Magnon::read`].
const MAGNON_MIN_FORMAT_VERSION: u32 = 1;

/// Files produced by [`Magnon::output_hr`].
#[derive(Clone, Debug)]
pub struct MagnonFiles {
    /// Path of the `_magnon_hr.dat` matrix element list.
    pub hr: PathBuf,
    /// Path of the `_magnon_meta.toml` metadata file.
    pub meta: PathBuf,
}

fn default_rotation_axis() -> Vec<f64> {
    vec![1.0, 0.0, 0.0]
}

fn default_quantization_axis() -> Vec<f64> {
    vec![0.0, 0.0, 1.0]
}

/// Metadata half of an hr pair.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct MagnonMeta {
    format_version: u32,
    dim: usize,
    nspin: usize,
    energy_unit: String,
    spin_unit: String,
    exchange_convention: String,
    lat: Vec<Vec<f64>>,
    orb: Vec<Vec<f64>>,
    spin: Vec<f64>,
    axis: Vec<Vec<f64>>,
    #[serde(default)]
    q: Option<Vec<f64>>,
    #[serde(default = "default_rotation_axis")]
    rotation_axis: Vec<f64>,
    /// Kept for compatibility with v1/v2 metadata files; ignored by the solver.
    #[serde(default = "default_quantization_axis")]
    quantization_axis: Vec<f64>,
    /// Crystal atoms, present from format version 2 when the model has them.
    #[serde(default)]
    atoms: Vec<Atom>,
    /// Atom index of each magnetic site, present from format version 2.
    #[serde(default)]
    atom_of_site: Vec<usize>,
}

impl<const DIM: usize> Magnon<DIM> {
    /// Write the hr pair for this model into `dir` with the given file prefix,
    /// mirroring [`OutPut::output_hr`](crate::OutPut::output_hr).
    ///
    /// The prefix is checked first, then the model is validated; nothing is
    /// written when either fails. Both files are written, and existing files
    /// with the same names are replaced. `prefix` is a plain file stem: empty
    /// names, `.`/`..` and names containing path separators are rejected so
    /// that the pair cannot escape `dir`.
    pub fn output_hr(&self, dir: &str, prefix: &str) -> Result<MagnonFiles> {
        check_prefix(prefix)?;
        self.validate()?;
        fs::create_dir_all(dir).map_err(|e| TbError::DirectoryCreation {
            path: dir.to_string(),
            message: e.to_string(),
        })?;
        let hr = hr_path(dir, prefix);
        let meta = meta_path(dir, prefix);
        self.write_hr_body(&hr)?;
        self.write_meta(&meta)?;
        Ok(MagnonFiles { hr, meta })
    }

    /// Read an hr pair written by [`Magnon::output_hr`].
    pub fn read(dir: &str, prefix: &str) -> Result<Self> {
        check_prefix(prefix)?;
        let meta_path = meta_path(dir, prefix);
        let text = fs::read_to_string(&meta_path).map_err(|e| TbError::FileParse {
            file: meta_path.display().to_string(),
            message: e.to_string(),
        })?;
        let meta: MagnonMeta = toml::from_str(&text).map_err(|e| TbError::FileParse {
            file: meta_path.display().to_string(),
            message: e.to_string(),
        })?;
        let file = meta_path.display().to_string();
        if !(MAGNON_MIN_FORMAT_VERSION..=MAGNON_FORMAT_VERSION).contains(&meta.format_version) {
            return Err(TbError::FileParse {
                file,
                message: format!(
                    "unsupported format_version {}, expected {MAGNON_MIN_FORMAT_VERSION}..={MAGNON_FORMAT_VERSION}",
                    meta.format_version
                ),
            });
        }
        if meta.dim != DIM {
            return Err(TbError::FileParse {
                file: file.clone(),
                message: format!("expected dim = {DIM}, found {}", meta.dim),
            });
        }
        if meta.energy_unit != "eV" {
            return Err(TbError::FileParse {
                file: file.clone(),
                message: format!(
                    "expected energy_unit = \"eV\", found \"{}\"",
                    meta.energy_unit
                ),
            });
        }
        if meta.spin_unit != "hbar" {
            return Err(TbError::FileParse {
                file: file.clone(),
                message: format!(
                    "expected spin_unit = \"hbar\", found \"{}\"",
                    meta.spin_unit
                ),
            });
        }
        if meta.exchange_convention != "unit-vector" {
            return Err(TbError::FileParse {
                file: file.clone(),
                message: format!(
                    "expected exchange_convention = \"unit-vector\", found \"{}\"",
                    meta.exchange_convention
                ),
            });
        }
        let lat = array2_from_rows(&meta.lat, DIM, &meta_path, "lat")?;
        let orb = array2_from_rows(&meta.orb, DIM, &meta_path, "orb")?;
        let axis = array2_from_rows(&meta.axis, SPIN_COMPONENTS, &meta_path, "axis")?;
        if orb.nrows() != meta.nspin {
            return Err(TbError::FileParse {
                file: file.clone(),
                message: format!(
                    "nspin = {} does not match the {} site positions",
                    meta.nspin,
                    orb.nrows()
                ),
            });
        }
        if axis.nrows() != meta.nspin {
            return Err(TbError::FileParse {
                file: file.clone(),
                message: format!(
                    "nspin = {} does not match the {} reference axes",
                    meta.nspin,
                    axis.nrows()
                ),
            });
        }
        if meta.spin.len() != meta.nspin {
            return Err(TbError::FileParse {
                file,
                message: format!(
                    "nspin = {} does not match the {} spin values",
                    meta.nspin,
                    meta.spin.len()
                ),
            });
        }
        let spin = Array1::from(meta.spin.clone());
        let mut magnon = Self::from_hr(dir, prefix, lat, orb, spin, axis)?;
        let q_vec = match meta.q {
            Some(q) => q,
            None => vec![0.0; DIM],
        };
        let spiral = SpiralOrder {
            q: Array1::from(q_vec),
            rotation_axis: Array1::from(meta.rotation_axis.clone()),
        };
        spiral.validate()?;
        if spiral.q.iter().any(|&v| v != 0.0) {
            magnon.spiral = Some(spiral);
        }
        if meta.atoms.is_empty() && meta.atom_of_site.is_empty() {
            return Ok(magnon);
        }
        if meta.format_version < 2 {
            return Err(TbError::FileParse {
                file: file.clone(),
                message: format!(
                    "format_version {} metadata must not carry atoms; they were introduced in version 2",
                    meta.format_version
                ),
            });
        }
        magnon
            .with_atoms(meta.atoms, meta.atom_of_site)
            .map_err(|error| TbError::FileParse {
                file,
                message: error.to_string(),
            })
    }

    /// Read `<prefix>_magnon_hr.dat` with caller-supplied geometry.
    ///
    /// This is the metadata-free entry point: the lattice, site positions,
    /// spin quantum numbers and reference axes are not stored in the matrix
    /// file, exactly as Wannier90 keeps its geometry outside `_hr.dat`. Chain
    /// [`Self::with_spiral`] when a single-Q spiral order is needed.
    pub fn from_hr(
        dir: &str,
        prefix: &str,
        lat: Array2<f64>,
        orb: Array2<f64>,
        spin: Array1<f64>,
        axis: Array2<f64>,
    ) -> Result<Self> {
        check_prefix(prefix)?;
        let path = hr_path(dir, prefix);
        let text = fs::read_to_string(&path).map_err(|e| TbError::FileParse {
            file: path.display().to_string(),
            message: e.to_string(),
        })?;
        let (hamR, ham) = parse_hr_body::<DIM>(&text, &path, 3 * orb.nrows())?;
        Self::new(lat, orb, spin, axis, ham, hamR)
    }

    /// Write the crystal structure to `POSCAR` inside `path`, mirroring
    /// [`OutPut::output_POSCAR`](crate::OutPut::output_POSCAR).
    ///
    /// Requires atom metadata ([`Self::has_atoms`]); returns
    /// [`TbError::MissingAtomicStructure`] otherwise.
    #[allow(non_snake_case)]
    pub fn output_POSCAR(&self, path: &str) -> Result<()> {
        self.validate()?;
        if !self.has_atoms() {
            return Err(TbError::MissingAtomicStructure);
        }
        fs::create_dir_all(path).map_err(|e| TbError::DirectoryCreation {
            path: path.to_string(),
            message: e.to_string(),
        })?;
        let poscar_path = PathBuf::from(path).join("POSCAR");
        let mut file = File::create(&poscar_path)?;
        writeln!(file, "Generate by Rustb")?;
        writeln!(file, "1.0")?;
        let lat_block = match DIM {
            3 => format!(
                "    {:>15.8}    {:>15.8}    {:>15.8}\n    {:>15.8}    {:>15.8}    {:>15.8}\n    {:>15.8}    {:>15.8}    {:>15.8}",
                self.lat[[0, 0]],
                self.lat[[0, 1]],
                self.lat[[0, 2]],
                self.lat[[1, 0]],
                self.lat[[1, 1]],
                self.lat[[1, 2]],
                self.lat[[2, 0]],
                self.lat[[2, 1]],
                self.lat[[2, 2]],
            ),
            2 => format!(
                "    {:>15.8}    {:>15.8}    {:>15.8}\n    {:>15.8}    {:>15.8}    {:>15.8}\n    {:>15.8}    {:>15.8}    {:>15.8}",
                self.lat[[0, 0]],
                self.lat[[0, 1]],
                0.0,
                self.lat[[1, 0]],
                self.lat[[1, 1]],
                0.0,
                0.0,
                0.0,
                10.0,
            ),
            1 => format!(
                "    {:>15.8}    {:>15.8}    {:>15.8}\n    {:>15.8}    {:>15.8}    {:>15.8}\n    {:>15.8}    {:>15.8}    {:>15.8}",
                self.lat[[0, 0]],
                0.0,
                0.0,
                0.0,
                10.0,
                0.0,
                0.0,
                0.0,
                10.0,
            ),
            _ => {
                return Err(TbError::InvalidDimension {
                    dim: DIM,
                    supported: vec![1, 2, 3],
                });
            }
        };
        writeln!(file, "{lat_block}")?;
        let mut atom_types = Vec::new();
        let mut atom_nums = Vec::new();
        let mut grouped_positions: Vec<Vec<Array1<f64>>> = Vec::new();
        let positions = self.atom_position();
        for (i, atom) in self.atoms.iter().enumerate() {
            if let Some(idx) = atom_types.iter().position(|t| *t == atom.atom_type()) {
                atom_nums[idx] += 1;
                grouped_positions[idx].push(positions.row(i).to_owned());
            } else {
                atom_types.push(atom.atom_type());
                atom_nums.push(1usize);
                grouped_positions.push(vec![positions.row(i).to_owned()]);
            }
        }
        let mut species_line = String::new();
        for atom_type in &atom_types {
            species_line.push_str(&format!("   {atom_type}"));
        }
        writeln!(file, "{species_line}")?;
        let mut counts_line = String::new();
        for count in &atom_nums {
            counts_line.push_str(&format!("{count:>4}"));
        }
        writeln!(file, "{counts_line}")?;
        writeln!(file, "Direct")?;
        for group in &grouped_positions {
            for pos in group {
                let (x, y, z) = match DIM {
                    3 => (pos[0], pos[1], pos[2]),
                    2 => (pos[0], pos[1], 0.0),
                    1 => (pos[0], 0.0, 0.0),
                    _ => unreachable!(),
                };
                writeln!(file, "    {:>15.8}    {:>15.8}    {:>15.8}", x, y, z)?;
            }
        }
        Ok(())
    }

    /// Compute and plot the magnon band structure along a high-symmetry path,
    /// mirroring [`OutPut::show_band`](crate::OutPut::show_band).
    ///
    /// Writes `BAND.dat`, `KLABELS`, `print.py`, and `plot.pdf` into `name`.
    #[allow(non_snake_case)]
    pub fn show_band(
        &self,
        path: &Array2<f64>,
        label: &[&str],
        nk: usize,
        name: &str,
    ) -> Result<()> {
        use gnuplot::AutoOption::*;
        use gnuplot::AxesCommon;
        use gnuplot::Tick::*;
        use gnuplot::{Color, Figure, Font, LineStyle, Solid};

        self.validate()?;
        if path.len_of(Axis(0)) != label.len() {
            return Err(TbError::PathLengthMismatch {
                expected: path.len_of(Axis(0)),
                actual: label.len(),
            });
        }
        let (k_vec, k_dist, k_node) = self.k_path(path, nk)?;
        let eval = self.solve_band_all_parallel(&k_vec)?;
        fs::create_dir_all(name).map_err(|e| TbError::DirectoryCreation {
            path: name.to_string(),
            message: e.to_string(),
        })?;
        let out_dir = PathBuf::from(name);

        let mut file = File::create(out_dir.join("BAND.dat"))?;
        for i in 0..nk {
            let mut line = format!("{:.6}", k_dist[[i]]);
            for j in 0..self.nspin() {
                if eval[[i, j]] >= 0.0 {
                    line.push_str("     ");
                } else {
                    line.push_str("    ");
                }
                line.push_str(&format!("{:.6}", eval[[i, j]]));
            }
            writeln!(file, "{line}")?;
        }

        let mut file = File::create(out_dir.join("KLABELS"))?;
        for i in 0..path.len_of(Axis(0)) {
            writeln!(file, "{:.6}      {}", k_node[[i]], label[i])?;
        }

        let mut file = File::create(out_dir.join("print.py"))?;
        writeln!(
            file,
            "import numpy as np\nimport matplotlib.pyplot as plt\ndata=np.loadtxt('BAND.dat')\nk_nodes=[]\nlabel=[]\nf=open('KLABELS')\nfor i in f.readlines():\n    k_nodes.append(float(i.split()[0]))\n    label.append(i.split()[1])\nfig,ax=plt.subplots()\nax.plot(data[:,0],data[:,1:],c='b')\nfor x in k_nodes:\n    ax.axvline(x,c='k')\nax.set_xticks(k_nodes)\nax.set_xticklabels(label)\nax.set_ylabel('Energy (eV)')\nax.set_xlim([0,k_nodes[-1]])\nfig.savefig('band.pdf')"
        )?;

        let mut fg = Figure::new();
        let x: Vec<f64> = k_dist.to_vec();
        let axes = fg.axes2d();
        for i in 0..self.nspin() {
            let y: Vec<f64> = eval.slice(s![.., i]).to_owned().to_vec();
            axes.lines(&x, &y, &[Color("black"), LineStyle(Solid)]);
        }
        let axes = axes.set_x_range(Fix(0.0), Fix(k_node[[k_node.len() - 1]]));
        let mut show_ticks = Vec::new();
        for i in 0..k_node.len() {
            show_ticks.push(Major(k_node[[i]], Fix(label[i])));
        }
        axes.set_x_ticks_custom(
            show_ticks.into_iter(),
            &[],
            &[Font("Times New Roman", 24.0)],
        );
        let pdf_path = out_dir.join("plot.pdf");
        fg.set_terminal("pdfcairo", &pdf_path.to_string_lossy());
        fg.show()
            .map_err(|e| TbError::Other(format!("gnuplot: {e}")))?;
        Ok(())
    }

    fn write_hr_body(&self, path: &Path) -> Result<()> {
        let nsta = self.nsta();
        let nR = self.nR();
        let mut text = String::with_capacity(96 + nR * nsta * nsta * 40);
        text.push_str(&format!(
            "# Rustb magnon HR v{MAGNON_FORMAT_VERSION}: J_ij(R) in eV, \
             exchange_convention=unit-vector, 3*nspin x 3*nspin blocks, 1-based indices\n"
        ));
        text.push_str(&format!("{nsta} {nR}\n"));
        for iR in 0..nR {
            let [r0, r1, r2] = translation3(self.hamR.row(iR));
            for a in 0..nsta {
                for b in 0..nsta {
                    let value = self.ham[[iR, a, b]];
                    text.push_str(&format!(
                        "{r0:4} {r1:4} {r2:4} {:4} {:4} {value:.16e}\n",
                        a + 1,
                        b + 1
                    ));
                }
            }
        }
        fs::write(path, text).map_err(|e| TbError::FileCreation {
            path: path.display().to_string(),
            message: e.to_string(),
        })
    }

    fn write_meta(&self, path: &Path) -> Result<()> {
        let (q, rotation_axis) = match &self.spiral {
            Some(spiral) => (spiral.q.to_vec(), spiral.rotation_axis.to_vec()),
            None => (vec![0.0; DIM], default_rotation_axis()),
        };
        let meta = MagnonMeta {
            format_version: MAGNON_FORMAT_VERSION,
            dim: DIM,
            nspin: self.nspin(),
            energy_unit: "eV".to_string(),
            spin_unit: "hbar".to_string(),
            exchange_convention: "unit-vector".to_string(),
            lat: rows_of(&self.lat),
            orb: rows_of(&self.orb),
            spin: self.spin.to_vec(),
            axis: rows_of(&self.axis),
            q: Some(q),
            rotation_axis,
            quantization_axis: default_quantization_axis(),
            atoms: self.atoms.clone(),
            atom_of_site: self.atom_of_site.clone(),
        };
        let text = toml::to_string(&meta).map_err(|e| TbError::FileCreation {
            path: path.display().to_string(),
            message: e.to_string(),
        })?;
        let header = "# Rustb magnon metadata (geometry, spins, reference structure)\n";
        fs::write(path, format!("{header}{text}")).map_err(|e| TbError::FileCreation {
            path: path.display().to_string(),
            message: e.to_string(),
        })
    }
}

fn check_prefix(prefix: &str) -> Result<()> {
    let invalid = prefix.is_empty()
        || prefix == "."
        || prefix == ".."
        || prefix.contains('/')
        || prefix.contains('\\');
    if invalid {
        return Err(TbError::InvalidMagnonInvariant {
            invariant: "file_prefix",
            message: format!("\"{prefix}\" must be a plain file stem without path separators"),
        });
    }
    Ok(())
}

fn hr_path(dir: &str, prefix: &str) -> PathBuf {
    PathBuf::from(dir).join(format!("{prefix}_magnon_hr.dat"))
}

fn meta_path(dir: &str, prefix: &str) -> PathBuf {
    PathBuf::from(dir).join(format!("{prefix}_magnon_meta.toml"))
}

fn rows_of(array: &Array2<f64>) -> Vec<Vec<f64>> {
    array.rows().into_iter().map(|row| row.to_vec()).collect()
}

fn translation3(row: ndarray::ArrayView1<isize>) -> [isize; 3] {
    let mut out = [0isize; 3];
    for (slot, value) in out.iter_mut().zip(row.iter()) {
        *slot = *value;
    }
    out
}

fn array2_from_rows(
    rows: &[Vec<f64>],
    ncols: usize,
    path: &Path,
    what: &str,
) -> Result<Array2<f64>> {
    let file = path.display().to_string();
    if let Some(bad) = rows.iter().position(|row| row.len() != ncols) {
        return Err(TbError::FileParse {
            file,
            message: format!(
                "{what} row {bad} has {} entries, expected {ncols}",
                rows[bad].len()
            ),
        });
    }
    let flat: Vec<f64> = rows.iter().flat_map(|row| row.iter().copied()).collect();
    Array2::from_shape_vec((rows.len(), ncols), flat).map_err(|e| TbError::FileParse {
        file,
        message: format!("cannot reshape {what}: {e}"),
    })
}

/// Parse the `_hr` body, returning `(hamR, ham)`.
///
/// The matrix dimension is cross-checked against `expected_nsta`; `DIM` sizes
/// the translation table. Every `(translation, a, b)` entry must appear
/// exactly once, and translations with nonzero out-of-plane components are
/// rejected for `DIM < 3`.
fn parse_hr_body<const DIM: usize>(
    text: &str,
    path: &Path,
    expected_nsta: usize,
) -> Result<(Array2<isize>, Array3<f64>)> {
    let file = path.display().to_string();
    let parse_error = |line: usize, message: String| TbError::FileParse {
        file: file.clone(),
        message: format!("line {line}: {message}"),
    };
    if !(1..=3).contains(&DIM) {
        return Err(TbError::InvalidDimension {
            dim: DIM,
            supported: vec![1, 2, 3],
        });
    }

    let lines: Vec<(usize, &str)> = text
        .lines()
        .enumerate()
        .filter_map(|(index, line)| {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                None
            } else {
                Some((index + 1, trimmed))
            }
        })
        .collect();

    let (header_line, header) = lines.first().ok_or_else(|| TbError::FileParse {
        file: file.clone(),
        message: "empty hr file".into(),
    })?;
    let tokens: Vec<&str> = header.split_whitespace().collect();
    if tokens.len() != 2 {
        return Err(parse_error(
            *header_line,
            format!(
                "the first content line must be 'nsta nR', found {} tokens",
                tokens.len()
            ),
        ));
    }
    let nsta: usize = tokens[0]
        .parse()
        .map_err(|_| parse_error(*header_line, format!("invalid nsta '{}'", tokens[0])))?;
    let nR: usize = tokens[1]
        .parse()
        .map_err(|_| parse_error(*header_line, format!("invalid nR '{}'", tokens[1])))?;
    if nsta != expected_nsta {
        return Err(parse_error(
            *header_line,
            format!("matrix dimension {nsta} does not match 3*nspin = {expected_nsta}"),
        ));
    }
    if nsta == 0 || nR == 0 {
        return Err(parse_error(
            *header_line,
            "nsta and nR must both be positive".into(),
        ));
    }
    let expected = nsta
        .checked_mul(nsta)
        .and_then(|blocks| blocks.checked_mul(nR))
        .filter(|&entries| entries <= isize::MAX as usize / std::mem::size_of::<f64>())
        .ok_or_else(|| {
            parse_error(
                *header_line,
                format!("nsta = {nsta} nR = {nR} is too large"),
            )
        })?;

    let data = &lines[1..];
    if data.len() != expected {
        return Err(parse_error(
            *header_line,
            format!(
                "expected {expected} matrix element lines, found {}",
                data.len()
            ),
        ));
    }

    let mut hamR = Array2::<isize>::zeros((nR, DIM));
    let mut ham = Array3::<f64>::zeros((nR, nsta, nsta));
    let mut filled = vec![false; expected];
    let mut index_of: HashMap<[isize; 3], usize> = HashMap::new();
    for (line_number, line) in data {
        let columns: Vec<&str> = line.split_whitespace().collect();
        if columns.len() != 6 {
            return Err(parse_error(
                *line_number,
                format!("expected 6 columns, found {}", columns.len()),
            ));
        }
        let mut r = [0isize; 3];
        for (slot, token) in r.iter_mut().zip(columns.iter().take(3)) {
            *slot = token
                .parse()
                .map_err(|_| parse_error(*line_number, format!("invalid translation '{token}'")))?;
        }
        for &component in r.iter().skip(DIM) {
            if component != 0 {
                return Err(parse_error(
                    *line_number,
                    format!(
                        "translation component {component} must be zero for a {DIM}-dimensional model"
                    ),
                ));
            }
        }
        let a: usize = columns[3].parse().map_err(|_| {
            parse_error(*line_number, format!("invalid row index '{}'", columns[3]))
        })?;
        let b: usize = columns[4].parse().map_err(|_| {
            parse_error(
                *line_number,
                format!("invalid column index '{}'", columns[4]),
            )
        })?;
        let value: f64 = columns[5].parse().map_err(|_| {
            parse_error(
                *line_number,
                format!("invalid matrix element '{}'", columns[5]),
            )
        })?;
        if !value.is_finite() {
            return Err(parse_error(
                *line_number,
                format!("matrix element {value} is not finite"),
            ));
        }
        if a == 0 || a > nsta || b == 0 || b > nsta {
            return Err(parse_error(
                *line_number,
                format!("matrix indices ({a}, {b}) must be within 1..={nsta}"),
            ));
        }
        let iR = match index_of.get(&r) {
            Some(&index) => index,
            None => {
                let index = index_of.len();
                if index >= nR {
                    return Err(parse_error(
                        *line_number,
                        format!("more than nR = {nR} distinct translations"),
                    ));
                }
                for axis in 0..DIM {
                    hamR[[index, axis]] = r[axis];
                }
                index_of.insert(r, index);
                index
            }
        };
        let entry = (iR * nsta + (a - 1)) * nsta + (b - 1);
        if filled[entry] {
            return Err(parse_error(
                *line_number,
                format!("duplicate entry for R = {r:?}, row {a}, column {b}"),
            ));
        }
        filled[entry] = true;
        ham[[iR, a - 1, b - 1]] = value;
    }
    // Both checks below are defensive: with exactly nsta^2*nR unique entries and
    // at most nR distinct translations, a short translation list necessarily
    // duplicates an entry (rejected above), and a complete list fills every slot.
    if index_of.len() != nR {
        return Err(parse_error(
            *header_line,
            format!(
                "found only {} distinct translations, expected nR = {nR}",
                index_of.len()
            ),
        ));
    }
    if let Some(entry) = filled.iter().position(|&value| !value) {
        let b = entry % nsta + 1;
        let a = entry / nsta % nsta + 1;
        let iR = entry / (nsta * nsta);
        return Err(parse_error(
            *header_line,
            format!("missing entry for translation slot {iR}, row {a}, column {b}"),
        ));
    }
    if hamR.row(0).iter().any(|&component| component != 0) {
        return Err(parse_error(
            *header_line,
            format!(
                "the first listed translation must be R = 0, found {:?}",
                hamR.row(0).to_vec()
            ),
        ));
    }
    Ok((hamR, ham))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::magnon::Magnon;
    use ndarray::{Array2, Array3, array};

    fn temp_dir(tag: &str) -> String {
        std::env::temp_dir()
            .join(format!("rustb-magnon-{}-{tag}", std::process::id()))
            .to_string_lossy()
            .into_owned()
    }

    /// One-site ferromagnetic chain with nearest-neighbour exchange `j`.
    fn chain(j: f64) -> Magnon<1> {
        let lat = array![[1.0]];
        let orb = array![[0.0]];
        let spin = array![1.5];
        let axis = array![[0.0, 0.0, 1.0]];
        let ham_r = array![[0isize], [1], [-1]];
        let mut ham = Array3::<f64>::zeros((3, 3, 3));
        for d in 0..3 {
            ham[[1, d, d]] = j;
            ham[[2, d, d]] = j;
        }
        Magnon::new(lat, orb, spin, axis, ham, ham_r).unwrap()
    }

    /// Nine matrix elements of the single translation `R = 0`.
    fn single_cell_body() -> String {
        let mut body = String::from("3 1\n");
        for a in 1..=3 {
            for b in 1..=3 {
                body.push_str(&format!("0 0 0 {a} {b} 0.0\n"));
            }
        }
        body
    }

    fn parse(body: &str, tag: &str) -> Result<(Array2<isize>, Array3<f64>)> {
        let dir = temp_dir(tag);
        std::fs::create_dir_all(&dir).unwrap();
        let path = hr_path(&dir, "probe");
        std::fs::write(&path, body).unwrap();
        let result = parse_hr_body::<1>(body, &path, 3);
        std::fs::remove_dir_all(&dir).ok();
        result
    }

    fn message_of(error: &TbError) -> String {
        match error {
            TbError::FileParse { message, .. } => message.clone(),
            other => panic!("unexpected error: {other}"),
        }
    }

    #[test]
    fn test_hr_round_trip() {
        use crate::atom_struct::AtomType;

        let dir = temp_dir("round-trip");
        // Atom metadata is optional but must survive the round trip.
        use crate::atom_struct::OrbitalId;

        let mut site_atom = Atom::with_orbitals(array![0.0], AtomType::Fe, [OrbitalId::new(0)]);
        site_atom.set_magnetic_moment([0.0, 0.0, 2.0]).unwrap();
        let magnon = chain(0.01)
            .with_atoms(
                vec![site_atom, Atom::new(array![0.25], AtomType::O)],
                vec![0],
            )
            .unwrap();
        let files = magnon.output_hr(&dir, "chain").unwrap();
        assert!(files.hr.exists());
        assert!(files.meta.exists());

        let restored = Magnon::<1>::read(&dir, "chain").unwrap();
        assert_eq!(restored.hamR, magnon.hamR);
        assert_eq!(restored.ham, magnon.ham);
        assert_eq!(restored.spin, magnon.spin);
        assert_eq!(restored.axis, magnon.axis);
        assert_eq!(restored.lat, magnon.lat);
        assert_eq!(restored.orb, magnon.orb);
        assert!(restored.has_atoms());
        assert_eq!(
            (restored.natom(), restored.atom_of_site.clone()),
            (2, vec![0])
        );
        assert_eq!(restored.atoms[0].atom_type(), AtomType::Fe);
        assert_eq!(restored.atoms[0].position().to_vec(), vec![0.0]);
        assert_eq!(restored.atoms[0].magnetic_moment(), Some([0.0, 0.0, 2.0]));
        // Typed orbital handles survive too, so model atoms round-trip.
        assert_eq!(restored.atoms[0].orbitals(), &[OrbitalId::new(0)]);
        // A non-site atom survives round the trip without becoming a site.
        assert_eq!(restored.atoms[1].atom_type(), AtomType::O);
        assert_eq!(restored.atoms[1].position().to_vec(), vec![0.25]);
        assert_eq!(restored.spiral, magnon.spiral);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn reads_version_1_metadata_without_atoms() {
        use crate::atom_struct::AtomType;

        let dir = temp_dir("v1-meta");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(hr_path(&dir, "v1"), single_cell_body()).unwrap();
        let meta = "format_version = 1\n\
             dim = 1\n\
             nspin = 1\n\
             energy_unit = \"eV\"\n\
             spin_unit = \"hbar\"\n\
             exchange_convention = \"unit-vector\"\n\
             lat = [[1.0]]\n\
             orb = [[0.0]]\n\
             spin = [1.5]\n\
             axis = [[0.0, 0.0, 1.0]]\n\
             q = [0.0]\n\
             rotation_axis = [1.0, 0.0, 0.0]\n\
             quantization_axis = [0.0, 0.0, 1.0]\n";
        std::fs::write(meta_path(&dir, "v1"), meta).unwrap();
        let magnon = Magnon::<1>::read(&dir, "v1").unwrap();
        assert!(!magnon.has_atoms());
        assert_eq!((magnon.natom(), magnon.atom_of_site.len()), (0, 0));
        assert!((magnon.spin[0] - 1.5).abs() < 1e-12);

        std::fs::remove_dir_all(&dir).ok();

        // Version 1 is defined without atoms; a v1 file that carries them must
        // be reported rather than silently accepted. Write a real v2 pair and
        // downgrade only its version tag.
        let dir = temp_dir("v1-atoms");
        let with_crystal = chain(0.01)
            .with_atoms(vec![Atom::new(array![0.0], AtomType::Fe)], vec![0])
            .unwrap();
        with_crystal.output_hr(&dir, "downgraded").unwrap();
        let path = meta_path(&dir, "downgraded");
        let text = std::fs::read_to_string(&path).unwrap();
        let downgraded = text.replace(
            &format!("format_version = {MAGNON_FORMAT_VERSION}"),
            "format_version = 1",
        );
        std::fs::write(&path, downgraded).unwrap();
        let error = Magnon::<1>::read(&dir, "downgraded").unwrap_err();
        assert!(
            matches!(&error, TbError::FileParse { message, .. } if message.contains("must not carry atoms")),
            "{error}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_hr_round_trip_2d_noncollinear() {
        let dir = temp_dir("round-trip-2d");
        let lat = array![[1.0, 0.0], [0.0, 1.0]];
        let orb = array![[0.0, 0.0], [0.5, 0.5]];
        let spin = array![1.5, 1.5];
        let axis = array![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]];
        let ham_r = array![[0isize, 0], [1, 0], [-1, 0], [0, 1], [0, -1]];
        // General 3x3 tensors with DMI-like antisymmetric parts.
        let j = [
            [-0.02, 0.003, -0.001],
            [-0.003, -0.02, 0.002],
            [0.001, -0.002, -0.02],
        ];
        let mut ham = Array3::<f64>::zeros((5, 6, 6));
        for i_r in 1..5 {
            for a in 0..3 {
                for b in 0..3 {
                    ham[[i_r, a, 3 + b]] = j[a][b];
                    ham[[i_r, 3 + b, a]] = j[a][b];
                }
            }
        }
        let magnon = Magnon::<2>::new(lat, orb, spin, axis, ham, ham_r)
            .unwrap()
            .with_spiral(&array![0.25, 0.0], [1.0, 0.0, 0.0])
            .unwrap();
        magnon.output_hr(&dir, "square").unwrap();
        let restored = Magnon::<2>::read(&dir, "square").unwrap();
        assert_eq!(restored.hamR, magnon.hamR);
        assert_eq!(restored.ham, magnon.ham);
        assert_eq!(restored.spiral, magnon.spiral);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_from_hr_with_explicit_metadata() {
        let dir = temp_dir("explicit-meta");
        let magnon = chain(-0.02);
        magnon.output_hr(&dir, "afm").unwrap();

        let restored = Magnon::<1>::from_hr(
            &dir,
            "afm",
            magnon.lat.clone(),
            magnon.orb.clone(),
            magnon.spin.clone(),
            magnon.axis.clone(),
        )
        .unwrap();
        assert_eq!(restored.ham, magnon.ham);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_read_rejects_wrong_dimension() {
        let dir = temp_dir("wrong-dim");
        chain(0.01).output_hr(&dir, "model").unwrap();
        let error = Magnon::<2>::read(&dir, "model").unwrap_err();
        assert!(matches!(error, TbError::FileParse { .. }));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_read_rejects_missing_meta() {
        let dir = temp_dir("missing-meta");
        let error = Magnon::<1>::read(&dir, "absent").unwrap_err();
        assert!(matches!(error, TbError::FileParse { .. }));
    }

    #[test]
    fn test_read_rejects_broken_toml() {
        let dir = temp_dir("broken-toml");
        chain(0.01).output_hr(&dir, "model").unwrap();
        std::fs::write(meta_path(&dir, "model"), "format_version = [").unwrap();
        let error = Magnon::<1>::read(&dir, "model").unwrap_err();
        assert!(matches!(error, TbError::FileParse { .. }));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_meta_rejects_wrong_conventions() {
        for (old, new) in [("eV", "meV"), ("hbar", "muB"), ("unit-vector", "operator")] {
            let dir = temp_dir(&format!("convention-{old}"));
            chain(0.01).output_hr(&dir, "model").unwrap();
            let path = meta_path(&dir, "model");
            let text = std::fs::read_to_string(&path).unwrap();
            std::fs::write(&path, text.replace(old, new)).unwrap();
            let error = Magnon::<1>::read(&dir, "model").unwrap_err();
            assert!(matches!(error, TbError::FileParse { .. }), "{old} -> {new}");
            assert!(
                message_of(&error).contains("expected"),
                "{old} -> {new}: {error}"
            );
            std::fs::remove_dir_all(&dir).ok();
        }
    }

    #[test]
    fn test_meta_rejects_wrong_format_version() {
        let dir = temp_dir("format-version");
        chain(0.01).output_hr(&dir, "model").unwrap();
        let path = meta_path(&dir, "model");
        let text = std::fs::read_to_string(&path).unwrap();
        let current = format!("format_version = {MAGNON_FORMAT_VERSION}");
        let unsupported = format!("format_version = {}", MAGNON_FORMAT_VERSION + 1);
        std::fs::write(&path, text.replace(&current, &unsupported)).unwrap();
        let error = Magnon::<1>::read(&dir, "model").unwrap_err();
        assert!(message_of(&error).contains("format_version"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_write_hr_rejects_escaping_prefix() {
        let magnon = chain(0.01);
        let dir = temp_dir("prefix");
        for prefix in ["", ".", "..", "a/b", "a\\b", "../x"] {
            assert!(matches!(
                magnon.output_hr(&dir, prefix),
                Err(TbError::InvalidMagnonInvariant { .. })
            ));
        }
    }

    #[test]
    fn test_hr_rejects_wrong_matrix_dimension() {
        let dir = temp_dir("wrong-nsta");
        chain(0.01).output_hr(&dir, "model").unwrap();
        let error = Magnon::<1>::from_hr(
            &dir,
            "model",
            array![[1.0]],
            array![[0.0], [0.5]],
            array![1.5, 1.5],
            array![[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
        )
        .unwrap_err();
        assert!(
            message_of(&error).contains("does not match 3*nspin"),
            "{error}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_hr_rejects_out_of_range_index() {
        let mut body = String::from("3 1\n");
        for a in 1..=3 {
            for b in 1..=3 {
                let column = if a == 1 && b == 2 { 4 } else { b };
                body.push_str(&format!("0 0 0 {a} {column} 0.0\n"));
            }
        }
        let error = parse(&body, "bad-index").unwrap_err();
        assert!(
            message_of(&error).contains("must be within 1..=3"),
            "{error}"
        );
    }

    #[test]
    fn test_hr_rejects_duplicate_entry() {
        let mut body = String::from("3 1\n");
        for a in 1..=3 {
            for b in 1..=3 {
                let (row, column) = if a == 1 && b == 2 { (1, 1) } else { (a, b) };
                body.push_str(&format!("0 0 0 {row} {column} 0.0\n"));
            }
        }
        let error = parse(&body, "duplicate").unwrap_err();
        assert!(message_of(&error).contains("duplicate entry"), "{error}");
    }

    #[test]
    fn test_hr_rejects_non_finite_element() {
        let mut body = String::from("3 1\n");
        for a in 1..=3 {
            for b in 1..=3 {
                let value = if a == 2 && b == 2 { "NaN" } else { "0.0" };
                body.push_str(&format!("0 0 0 {a} {b} {value}\n"));
            }
        }
        let error = parse(&body, "non-finite").unwrap_err();
        assert!(message_of(&error).contains("not finite"), "{error}");
    }

    #[test]
    fn test_hr_rejects_header_extra_tokens() {
        let body = format!("3 1 1\n{}", single_cell_body().split_once('\n').unwrap().1);
        let error = parse(&body, "header").unwrap_err();
        assert!(message_of(&error).contains("nsta nR"), "{error}");
    }

    #[test]
    fn test_hr_rejects_zero_dimension() {
        let dir = temp_dir("zero-nsta");
        std::fs::create_dir_all(&dir).unwrap();
        let path = hr_path(&dir, "probe");
        let body = "0 5\n";
        std::fs::write(&path, body).unwrap();
        let error = parse_hr_body::<1>(body, &path, 0).unwrap_err();
        assert!(
            message_of(&error).contains("must both be positive"),
            "{error}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_hr_rejects_out_of_plane_translation_for_2d() {
        let dir = temp_dir("out-of-plane");
        std::fs::create_dir_all(&dir).unwrap();
        let path = hr_path(&dir, "probe");
        let body = "3 2\n0 0 0 1 1 0\n0 0 0 1 2 0\n0 0 0 1 3 0\n\
                    0 0 0 2 1 0\n0 0 0 2 2 0\n0 0 0 2 3 0\n\
                    0 0 0 3 1 0\n0 0 0 3 2 0\n0 0 0 3 3 0\n\
                    0 0 1 1 1 0\n0 0 1 1 2 0\n0 0 1 1 3 0\n\
                    0 0 1 2 1 0\n0 0 1 2 2 0\n0 0 1 2 3 0\n\
                    0 0 1 3 1 0\n0 0 1 3 2 0\n0 0 1 3 3 0\n";
        std::fs::write(&path, body).unwrap();
        let error = parse_hr_body::<2>(body, &path, 3).unwrap_err();
        assert!(
            message_of(&error).contains("must be zero for a 2-dimensional model"),
            "{error}"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_hr_rejects_dim_greater_than_three() {
        let dir = temp_dir("dim4");
        std::fs::create_dir_all(&dir).unwrap();
        let path = hr_path(&dir, "probe");
        let body = single_cell_body();
        std::fs::write(&path, &body).unwrap();
        let error = parse_hr_body::<4>(&body, &path, 3).unwrap_err();
        assert!(matches!(error, TbError::InvalidDimension { dim: 4, .. }));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_hr_body_accepts_crlf_tabs_and_comments() {
        let mut body = String::from("# header\r\n\r\n  # indented comment\r\n3\t1\r\n");
        for a in 1..=3 {
            for b in 1..=3 {
                let value = match (a, b) {
                    (1, 3) => 0.25,
                    (a, b) if a == b => 0.5,
                    _ => 0.0,
                };
                body.push_str(&format!("0 0 0\t{a}\t{b}\t{value}\r\n"));
            }
        }
        let (ham_r, ham) = parse(&body, "crlf").unwrap();
        assert_eq!(ham_r, Array2::<isize>::zeros((1, 1)));
        assert_eq!(ham[[0, 0, 0]], 0.5);
        assert_eq!(ham[[0, 0, 2]], 0.25);
    }

    #[test]
    fn test_write_hr_rejects_invalid_model_without_touching_disk() {
        let dir = temp_dir("invalid-model");
        let magnon = Magnon::<1> {
            lat: array![[1.0]],
            orb: array![[0.0]],
            spin: array![1.5],
            axis: array![[0.0, 0.0, 1.0]],
            ham: Array3::<f64>::zeros((1, 3, 3)),
            hamR: array![[0isize], [1]],
            spiral: None,
            atoms: Vec::new(),
            atom_of_site: Vec::new(),
        };
        assert!(matches!(
            magnon.output_hr(&dir, "model"),
            Err(TbError::InvalidMagnonInvariant { .. })
        ));
        assert!(!std::path::Path::new(&dir).exists());
    }

    #[test]
    fn test_hr_rejects_more_translations_than_nr() {
        let mut body = String::from("3 1\n");
        for a in 1..=3 {
            for b in 1..=3 {
                let r = if a == 3 && b == 3 { 1 } else { 0 };
                body.push_str(&format!("{r} 0 0 {a} {b} 0.0\n"));
            }
        }
        let error = parse(&body, "more-r").unwrap_err();
        assert!(message_of(&error).contains("more than nR"), "{error}");
    }

    #[test]
    fn test_hr_rejects_oversized_header() {
        let error = parse("3 18446744073709551615\n", "huge-nr").unwrap_err();
        assert!(message_of(&error).contains("is too large"), "{error}");
    }

    #[test]
    fn test_hr_rejects_r_zero_not_first() {
        let mut body = String::from("3 3\n");
        for i_r in 0..3 {
            for a in 1..=3 {
                for b in 1..=3 {
                    let r = [1isize, 0, -1][i_r];
                    body.push_str(&format!("{r} 0 0 {a} {b} 0.0\n"));
                }
            }
        }
        let error = parse(&body, "r0-not-first").unwrap_err();
        assert!(message_of(&error).contains("must be R = 0"), "{error}");
    }

    #[test]
    fn test_hr_round_trip_3d() {
        let dir = temp_dir("round-trip-3d");
        let lat = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let orb = array![[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]];
        let spin = array![1.0, 2.0];
        let axis = array![[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]];
        let ham_r = array![[0isize, 0, 0], [1, 0, 0], [-1, 0, 0]];
        let mut ham = Array3::<f64>::zeros((3, 6, 6));
        for i_r in 1..3 {
            for a in 0..3 {
                for b in 0..3 {
                    let forward = 0.01 * ((a + 1) as f64 - (b as f64) * 0.5);
                    let backward = 0.01 * ((b + 1) as f64 - (a as f64) * 0.5);
                    ham[[i_r, a, 3 + b]] = forward;
                    ham[[i_r, 3 + a, b]] = backward;
                }
            }
        }
        let magnon = Magnon::<3>::new(lat, orb, spin, axis, ham, ham_r).unwrap();
        magnon.output_hr(&dir, "bulk").unwrap();
        let restored = Magnon::<3>::read(&dir, "bulk").unwrap();
        assert_eq!(restored.ham, magnon.ham);
        assert_eq!(restored.hamR, magnon.hamR);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_read_rejects_bad_reference_in_meta() {
        let dir = temp_dir("bad-reference");
        chain(0.01).output_hr(&dir, "model").unwrap();
        let path = meta_path(&dir, "model");
        let text = std::fs::read_to_string(&path).unwrap();
        for (old, new, needle) in [
            ("q = [0.0]", "q = []", "propagation_vector_shape"),
            ("q = [0.0]", "q = [0.0, 0.0]", "propagation_vector_shape"),
            (
                "rotation_axis = [1.0, 0.0, 0.0]",
                "rotation_axis = [4.0, 0.0, 0.0]",
                "reference_axis_norm",
            ),
        ] {
            std::fs::write(&path, text.replace(old, new)).unwrap();
            let message = Magnon::<1>::read(&dir, "model").unwrap_err().to_string();
            assert!(message.contains(needle), "{message}");
        }
        // Omitting q altogether is accepted with spiral = None, while bad rotation_axis is still rejected.
        let without_q = text.replace("q = [0.0]\n", "");
        std::fs::write(&path, &without_q).unwrap();
        let restored = Magnon::<1>::read(&dir, "model").unwrap();
        assert!(restored.spiral.is_none());
        std::fs::write(
            &path,
            without_q.replace(
                "rotation_axis = [1.0, 0.0, 0.0]",
                "rotation_axis = [0.0, 0.0, 0.0]",
            ),
        )
        .unwrap();
        assert!(Magnon::<1>::read(&dir, "model").is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_show_band_rejects_mismatched_labels_and_short_nk() {
        let magnon = chain(0.01);
        let path = array![[0.0], [0.5], [0.0]];
        assert!(matches!(
            magnon.show_band(&path, &["G", "X"], 11, "unused_dir"),
            Err(TbError::PathLengthMismatch { .. })
        ));
        assert!(
            magnon
                .show_band(&path, &["G", "X", "G"], 2, "unused_dir")
                .is_err()
        );
    }

    #[test]
    fn test_output_poscar_requires_atoms_and_writes_direct_coords() {
        use crate::atom_struct::AtomType;
        let dir = temp_dir("poscar");
        std::fs::create_dir_all(&dir).unwrap();
        let bare = chain(0.01);
        assert!(matches!(
            bare.output_POSCAR(&dir),
            Err(TbError::MissingAtomicStructure)
        ));
        let with_atoms = bare
            .with_atoms(
                vec![
                    Atom::new(array![0.0], AtomType::Fe),
                    Atom::new(array![0.5], AtomType::O),
                ],
                vec![0],
            )
            .unwrap();
        with_atoms.output_POSCAR(&dir).unwrap();
        let text = std::fs::read_to_string(PathBuf::from(&dir).join("POSCAR")).unwrap();
        assert!(text.contains("Fe"));
        assert!(text.contains("O"));
        assert!(text.contains("Direct"));
        std::fs::remove_dir_all(&dir).ok();
    }
}
