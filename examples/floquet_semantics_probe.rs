//! Timing probe: matched `(order, harmonic_max)` comparison of the optimized
//! and recursive effective-model paths on the kagome-ligand PT antiferromagnet.
//!
//! Both paths define `harmonic_max` as an input cutoff, so for orders 0..=3 the
//! two independent implementations must agree up to roundoff and the timing
//! ratio is a like-for-like comparison. Set `CELLS`/`ORDERS`/`HMAX` (comma
//! separated) to trim the sweep.

use Rustb::*;
use ndarray::{Array1, Array2, Axis, array};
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

fn max_channel_difference(a: &Model<false, 2>, b: &Model<false, 2>) -> f64 {
    let mut worst = 0.0_f64;
    for i in 0..a.hamR.nrows() {
        let row = a.hamR.row(i);
        let Some(j) = b.hamR.rows().into_iter().position(|x| x == row) else {
            continue;
        };
        for (x, y) in a
            .ham
            .index_axis(Axis(0), i)
            .iter()
            .zip(b.ham.index_axis(Axis(0), j).iter())
        {
            worst = worst.max((*x - *y).norm());
        }
    }
    worst
}

fn main() -> Result<()> {
    let cells_list = list("CELLS", &[1, 2, 3, 4]);
    let orders = list("ORDERS", &[1, 2, 3]);
    let cutoffs = list("HMAX", &[1, 2, 3]);
    let circular = array![Complex::new(ALPHA, 0.0), Complex::new(0.0, ALPHA)];
    let drive = FloquetDrive::with_modes(OMEGA, vec![LightMode::new(1, circular)]);

    println!("cells nsta h order t_opt_ms t_rec_ms opt/rec support max_diff");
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
                // Warm both paths once so the first allocation is not timed.
                // The optimized path rejects orders above three on purpose; the
                // probe then reports only the recursive timing.
                let mut opt = (order <= 3)
                    .then(|| pair.floquet_effective_model(&drive, Some(&options)))
                    .transpose()?;
                let mut rec = pair.floquet_effective_recursive_model(&drive, Some(&options))?;
                let mut t_opt = Vec::with_capacity(SAMPLES);
                let mut t_rec = Vec::with_capacity(SAMPLES);
                for _ in 0..SAMPLES {
                    if let Some(current) = opt.as_mut() {
                        let start = Instant::now();
                        *current = pair.floquet_effective_model(&drive, Some(&options))?;
                        t_opt.push(start.elapsed().as_secs_f64() * 1e3);
                    }
                    let start = Instant::now();
                    rec = pair.floquet_effective_recursive_model(&drive, Some(&options))?;
                    t_rec.push(start.elapsed().as_secs_f64() * 1e3);
                }
                t_rec.sort_by(f64::total_cmp);
                let median_rec = t_rec[SAMPLES / 2];
                let (median_opt, ratio, support, difference) = match opt {
                    Some(opt) => {
                        t_opt.sort_by(f64::total_cmp);
                        let median_opt = t_opt[SAMPLES / 2];
                        (
                            median_opt,
                            median_opt / median_rec,
                            (opt.up().hamR == rec.up().hamR).to_string(),
                            max_channel_difference(opt.up(), rec.up())
                                .max(max_channel_difference(opt.down(), rec.down())),
                        )
                    }
                    None => (f64::NAN, f64::NAN, "n/a".to_string(), f64::NAN),
                };
                println!(
                    "{cells:>4} {:>4} {h:>2} {order:>5} {median_opt:>9.3} {median_rec:>8.3} \
                     {ratio:>8.2} {support:>7} {difference:.2e}",
                    pair.nsta(),
                );
            }
        }
    }
    Ok(())
}
