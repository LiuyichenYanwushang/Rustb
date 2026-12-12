//! Frozen collinear dimer: equilibrium, two local reservoirs, periodic drive.
//! Run with `cargo run --release --example keldysh --features openblas-system`.

use Rustb::prelude::*;
use ndarray::{Array2, array};
use num_complex::Complex64 as C;

fn report(label: &str, j: &BondExchange<1>) {
    println!(
        "{label:>14}: J01 = {:+9.4}, J10 = {:+9.4}, (J01 - J10)/2 = {:+9.4} meV",
        1000.0 * j.forward[[0, 0]],
        1000.0 * j.reverse[[0, 0]],
        1000.0 * j.nonreciprocal()[[0, 0]]
    );
}

fn main() -> Result<()> {
    // One orbital per site, no inter-cell hopping. Both fields point along +z.
    let mut model = Model::<true, 1>::new(array![[2.0]], array![[0.0], [0.5]], None)?;
    model.set_onsite(&array![0.8, 0.8], SpinDirection::Z)?;
    model.set_hop(-0.2, 0, 1, &array![0], None)?;
    let mesh = KMesh::new([1])?;
    let bonds = [ExchangeBond { i: 0, j: 1, r: [0] }];
    let gamma_ev = 0.06; // Σ^R = −iΓ/2, not −iΓ.
    let occupation = Occupation::FermiDirac {
        temperature_kelvin: 300.0,
    };
    let equilibrium = KeldyshBath::Fermi {
        gamma_ev,
        mu_ev: 0.0,
        occupation,
    };
    let solver = model.keldysh(&mesh)?;
    let edges = EnergyGrid::new(-6.0, 6.0, 4801)?;
    report(
        "equilibrium",
        &solver.exchange(&bonds, &edges, &equilibrium)?[0],
    );

    // Different reservoir chemical potentials; basis [↑0, ↑1, ↓0, ↓1].
    let bias = KeldyshBath::Matrix {
        gamma_ev,
        filling: &|e| {
            let left = C::from(occupation.value(e, 0.9)?);
            let right = C::from(occupation.value(e, 0.0)?);
            Ok(Array2::from_diag(&array![left, right, left, right]))
        },
    };
    report("biased", &solver.exchange(&bonds, &edges, &bias)?[0]);

    // One Floquet zone, not the entire static integration window. Compare
    // two cutoffs at the same physical Γ; also converge the grid in practice.
    let w = 2.5;
    let drive = FloquetDrive::with_modes(w, vec![LightMode::new(1, array![C::from(0.9)])]);
    let zone = EnergyGrid::new(-0.5 * w, 0.5 * w, 1001)?;
    for cutoff in [2, 4] {
        let driven = model
            .driven(&drive)
            .keldysh(&mesh, &FloquetTruncation::new(cutoff))?;
        let result = driven.exchange(&bonds, &zone, &equilibrium)?;
        report(&format!("Floquet N={cutoff}"), &result[0]);
    }
    Ok(())
}
