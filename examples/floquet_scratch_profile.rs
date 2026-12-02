//! Profile one Floquet effective model on the graphene+kagome PT antiferromagnet.
//! Set CELLS, ORDER, HMAX and COUNT; MODE=diff compares order two at h=2 and HMAX.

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
    let order: usize = std::env::var("ORDER")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let cells: usize = std::env::var("CELLS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let hmax: isize = std::env::var("HMAX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(HMAX);
    let count: usize = std::env::var("COUNT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);

    let circular = array![Complex::new(ALPHA, 0.0), Complex::new(0.0, ALPHA)];
    let drive = FloquetDrive::with_modes(OMEGA, vec![LightMode::new(1, circular)]);
    let options = FloquetEffectiveOptions::new()
        .with_order(order)
        .with_harmonic_max(hmax);

    let u = array![[cells as f64, 0.0], [0.0, cells as f64]];
    let pair = CollinearModel::new(
        build_channel(&lattice(), &sites(), 0.5 * J_MAG)?,
        build_channel(&lattice(), &sites(), -0.5 * J_MAG)?,
    )?
    .make_supercell(&u)?;

    if std::env::var("MODE").as_deref() == Ok("diff") {
        let run = |h: isize| -> Result<CollinearModel<2>> {
            pair.floquet_effective_model(
                &drive,
                Some(
                    &FloquetEffectiveOptions::new()
                        .with_order(2)
                        .with_harmonic_max(h),
                ),
            )
        };
        let low = run(2)?;
        let high = run(hmax)?;
        assert_eq!(low.up().hamR, high.up().hamR);
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for (a, b) in low.up().ham.iter().zip(high.up().ham.iter()) {
            worst = worst.max((*a - *b).norm());
            scale = scale.max(a.norm());
        }
        eprintln!(
            "DIFF h=2 vs h={hmax}: max|dH|={worst:.3e} reference|H|={scale:.3e} ratio={:.3e}",
            worst / scale
        );
        return Ok(());
    }

    let assemble = || pair.floquet_effective_model(&drive, Some(&options));
    let _ = assemble()?;
    let mut sink = 0.0;
    let start = Instant::now();
    for _ in 0..count {
        let result = assemble()?;
        sink += result.up().ham[[0, 0, 0]].re;
    }
    let elapsed = start.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "order={order} h={hmax} nsta={} cells={cells} count={count} total={elapsed:.3} ms per={:.3} ms sink={sink:.6}",
        pair.up().nsta(),
        elapsed / count as f64,
    );
    Ok(())
}
