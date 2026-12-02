//! Measure effective-model assembly as cell size, van Vleck order and input
//! harmonic cutoff vary on the kagome-ligand PT antiferromagnet. Also report
//! both lowest band energies at one fractional k point for convergence checks.
//! Set `CELLS`/`ORDERS`/`HMAX` (comma-separated) to select the cases.

use Rustb::*;
use ndarray::{Array1, Array2, array};
use num_complex::Complex;
use std::time::Instant;

const T_HOP: f64 = 1.0;
const J_MAG: f64 = 1.0;
const V0: f64 = 2.0 * T_HOP;
const OMEGA: f64 = 2.0;
const ALPHA: f64 = 0.2;
const SAMPLES: usize = 5;

fn list(name: &str, default: &[usize]) -> Vec<usize> {
    match std::env::var(name) {
        Ok(text) => text
            .split(',')
            .filter_map(|part| part.trim().parse().ok())
            .collect(),
        Err(_) => default.to_vec(),
    }
}

fn lattice() -> Array2<f64> {
    array![[1.0, 0.0], [0.5, 3.0_f64.sqrt() / 2.0]]
}

fn sites() -> Array2<f64> {
    array![
        [0.0, 0.0],
        [1.0 / 3.0, 1.0 / 3.0],
        [1.0 / 6.0, 1.0 / 6.0],
        [2.0 / 3.0, 1.0 / 6.0],
        [1.0 / 6.0, 2.0 / 3.0],
    ]
}

/// One spinless channel with an A/B moment of `+moment` / `-moment`.
fn build_channel(lat: &Array2<f64>, orb: &Array2<f64>, moment: f64) -> Result<Model<false, 2>> {
    let mut model = Model::<false, 2>::tb_model(lat.clone(), orb.clone(), None)?;
    let n = orb.nrows();
    let distance = |i: usize, j: usize, r: [isize; 2]| -> f64 {
        let mut d: Array1<f64> = orb.row(j).to_owned();
        d[0] += r[0] as f64;
        d[1] += r[1] as f64;
        d -= &orb.row(i);
        let v = d.dot(lat);
        v.dot(&v).sqrt()
    };
    let nn = 1.0 / 3.0_f64.sqrt();
    let magnet_ligand = 0.5 / 3.0_f64.sqrt();
    let ligand_nnn = 0.5 * 3.0_f64.sqrt();
    for i in 0..n {
        for j in (i + 1)..n {
            for rx in -2isize..=2 {
                for ry in -2isize..=2 {
                    let d = distance(i, j, [rx, ry]);
                    let amplitude = if i < 2 && j < 2 {
                        ((d - nn).abs() < 1e-8).then_some(0.5 * T_HOP)
                    } else if (i < 2) != (j < 2) {
                        ((d - magnet_ligand).abs() < 1e-8).then_some(V0)
                    } else if (d - 0.5).abs() < 1e-8 {
                        Some(T_HOP)
                    } else if (d - ligand_nnn).abs() < 1e-8 {
                        Some(0.2 * T_HOP)
                    } else {
                        None
                    };
                    if let Some(amplitude) = amplitude {
                        model.add_hop(amplitude, i, j, &ndarray::arr1(&[rx, ry]), None);
                    }
                }
            }
        }
    }
    model.add_onsite(&array![moment, -moment, 0.0, 0.0, 0.0], None);
    Ok(model)
}

fn main() -> Result<()> {
    let cells_list = list("CELLS", &[1, 2, 3, 4]);
    let orders = list("ORDERS", &[1, 2, 3]);
    let cutoffs = list("HMAX", &[1, 2, 3]);
    let circular = array![Complex::new(ALPHA, 0.0), Complex::new(0.0, ALPHA)];
    let drive = FloquetDrive::with_modes(OMEGA, vec![LightMode::new(1, circular)]);

    let k = array![0.137, 0.283];
    println!("# k = {k:?} (supercell fractional coordinates)");
    println!("cells nsta/ch h order median_ms up_E0_eV down_E0_eV");
    for cells in cells_list {
        let u = array![[cells as f64, 0.0], [0.0, cells as f64]];
        let pair = CollinearModel::new(
            build_channel(&lattice(), &sites(), 0.5 * J_MAG)?,
            build_channel(&lattice(), &sites(), -0.5 * J_MAG)?,
        )?
        .make_supercell(&u)?;
        for &h in &cutoffs {
            for &order in &orders {
                let options = FloquetEffectiveOptions::new()
                    .with_order(order)
                    .with_harmonic_max(h as isize);
                let assemble = || pair.floquet_effective_model(&drive, Some(&options));
                // Use the warm-up model for the spectral probe, outside the timer.
                let (up, down) = assemble()?.solve_band_onek(&k)?;
                let mut times = [0.0; SAMPLES];
                for t in &mut times {
                    let start = Instant::now();
                    drop(std::hint::black_box(assemble()?));
                    *t = start.elapsed().as_secs_f64() * 1e3;
                }
                times.sort_by(f64::total_cmp);
                println!(
                    "{cells:>4} {:>7} {h:>2} {order:>5} {:>9.3} {:.12} {:.12}",
                    pair.nsta(),
                    times[SAMPLES / 2],
                    up[0],
                    down[0],
                );
            }
        }
    }
    Ok(())
}
