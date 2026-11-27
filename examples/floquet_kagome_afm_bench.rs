//! Probe: graphene + kagome-ligand PT antiferromagnet under a uniform
//! z-propagating drive, expressed as a `CollinearModel` because the model has
//! no SOC and the two spin channels are independent.
//!
//! Sites per cell: two magnetic honeycomb sites (A, B) and three nonmagnetic
//! kagome ligands (k1, k2, k3). Hoppings: magnetic-magnetic 0.5t, magnetic-
//! ligand 2t, ligand nearest-neighbour t, ligand next-nearest 0.2t. The up
//! channel carries +J/2 on A and -J/2 on B; the down channel carries the
//! opposite, so the static band is a PT antiferromagnet.

use Rustb::*;
use ndarray::{Array1, Array2, Axis, array};
use num_complex::Complex;
use std::time::Instant;

const T_HOP: f64 = 1.0;
const J_MAG: f64 = 1.0;
const V0: f64 = 2.0 * T_HOP;
const HMAX: isize = 2;
const OMEGA: f64 = 2.0;
const ALPHA: f64 = 0.2;
const SAMPLES: usize = 7;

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

fn options(order: usize) -> FloquetEffectiveOptions {
    FloquetEffectiveOptions::new()
        .with_order(order)
        .with_harmonic_max(HMAX)
}

fn assemble(
    pair: &CollinearModel<2>,
    drive: &FloquetDrive,
    order: usize,
    recursive: bool,
) -> Result<CollinearModel<2>> {
    if recursive {
        pair.floquet_effective_recursive_model(drive, Some(&options(order)))
    } else {
        pair.floquet_effective_model(drive, Some(&options(order)))
    }
}

/// Alternate the two implementations so slow drift affects both equally.
fn time_pair(
    pair: &CollinearModel<2>,
    drive: &FloquetDrive,
    order: usize,
) -> Result<(f64, f64, f64, f64, CollinearModel<2>, CollinearModel<2>)> {
    let mut spec = assemble(pair, drive, order, false)?;
    let mut rec = assemble(pair, drive, order, true)?;
    let mut spec_times = Vec::with_capacity(SAMPLES);
    let mut rec_times = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        spec = assemble(pair, drive, order, false)?;
        spec_times.push(start.elapsed().as_secs_f64() * 1e3);
        let start = Instant::now();
        rec = assemble(pair, drive, order, true)?;
        rec_times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    spec_times.sort_by(f64::total_cmp);
    rec_times.sort_by(f64::total_cmp);
    Ok((
        spec_times[SAMPLES / 2],
        rec_times[SAMPLES / 2],
        spec_times[0] / spec_times[SAMPLES / 2],
        rec_times[0] / rec_times[SAMPLES / 2],
        spec,
        rec,
    ))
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

fn max_entry_difference(a: &CollinearModel<2>, b: &CollinearModel<2>) -> f64 {
    max_channel_difference(a.up(), b.up()).max(max_channel_difference(a.down(), b.down()))
}

fn main() -> Result<()> {
    let circular = array![Complex::new(ALPHA, 0.0), Complex::new(0.0, ALPHA)];
    let drive = FloquetDrive::with_modes(OMEGA, vec![LightMode::new(1, circular)]);

    println!(
        "cells nsta/ch order  spec_med  rec_med  spec/rec  spec_min/med  rec_min/med  max_diff"
    );
    for cells in [1usize, 2, 3, 4] {
        let u = array![[cells as f64, 0.0], [0.0, cells as f64]];
        let pair = CollinearModel::new(
            build_channel(&lattice(), &sites(), 0.5 * J_MAG)?,
            build_channel(&lattice(), &sites(), -0.5 * J_MAG)?,
        )?
        .make_supercell(&u)?;
        for order in [1usize, 2, 3] {
            let (t_spec, t_rec, spec_spread, rec_spread, m_spec, m_rec) =
                time_pair(&pair, &drive, order)?;
            let diff = max_entry_difference(&m_spec, &m_rec);
            println!(
                "{cells:>4}x{cells} {:>7} {order:>5} {t_spec:>9.3} {t_rec:>8.3} {:>9.3} {spec_spread:>12.3} {rec_spread:>12.3}  {diff:.3e}",
                pair.nsta(),
                t_spec / t_rec
            );
        }
    }
    Ok(())
}
