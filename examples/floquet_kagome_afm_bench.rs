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
use ndarray::{Array1, Array2, array};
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

fn main() -> Result<()> {
    let circular = array![Complex::new(ALPHA, 0.0), Complex::new(0.0, ALPHA)];
    let drive = FloquetDrive::with_modes(OMEGA, vec![LightMode::new(1, circular)]);

    println!("cells nsta/ch order h median_ms min_ms");
    for cells in [1usize, 2, 3, 4] {
        let u = array![[cells as f64, 0.0], [0.0, cells as f64]];
        let pair = CollinearModel::new(
            build_channel(&lattice(), &sites(), 0.5 * J_MAG)?,
            build_channel(&lattice(), &sites(), -0.5 * J_MAG)?,
        )?
        .make_supercell(&u)?;
        for order in [1usize, 2, 3] {
            let options = FloquetEffectiveOptions::new()
                .with_order(order)
                .with_harmonic_max(HMAX);
            let assemble = || pair.floquet_effective_model(&drive, Some(&options));
            drop(assemble()?); // warm up before timing construction and destruction
            let mut times = [0.0; SAMPLES];
            for t in &mut times {
                let start = Instant::now();
                drop(std::hint::black_box(assemble()?));
                *t = start.elapsed().as_secs_f64() * 1e3;
            }
            times.sort_by(f64::total_cmp);
            println!(
                "{cells:>4}x{cells} {:>7} {order:>5} {HMAX} {:>9.3} {:>8.3}",
                pair.nsta(),
                times[SAMPLES / 2],
                times[0]
            );
        }
    }
    Ok(())
}
