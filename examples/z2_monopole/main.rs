use Rustb::*;
use ndarray::*;
use num_complex::Complex;
fn main() -> Result<()> {
    let li: Complex<f64> = 1.0 * Complex::i();
    let t1 = 1.0 + 0.0 * li;
    let th1 = 0.2 + 0.0 * li;
    let th2 = 0.4 + 0.0 * li;
    let delta = 0.5 + 0.0 * li;
    let lat = arr2(&[
        [3.0_f64.sqrt(), -1.0, 0.0],
        [3.0_f64.sqrt(), 1.0, 0.0],
        [0.0, 0.0, 2.0],
    ]);
    let orb = arr2(&[
        [1.0 / 3.0, 0.0, 0.],
        [2.0 / 3.0, 0.0, 0.],
        [0.0, 1.0 / 3.0, 0.],
        [0.0, 2.0 / 3.0, 0.],
        [2.0 / 3.0, 1.0 / 3.0, 0.],
        [1.0 / 3.0, 2.0 / 3.0, 0.],
    ]);
    let mut model = Model::<true>::new(lat, orb, None)?;
    //onsite hopping
    model.add_hop(
        delta * 3.0_f64.sqrt(),
        0,
        0,
        &array![0, 0, 0],
        SpinDirection::X,
    )?;
    model.add_hop(-delta, 0, 0, &array![0, 0, 0], SpinDirection::Y)?;
    model.add_hop(
        -delta * 3.0_f64.sqrt(),
        3,
        3,
        &array![0, 0, 0],
        SpinDirection::X,
    )?;
    model.add_hop(-delta, 3, 3, &array![0, 0, 0], SpinDirection::Y)?;
    model.add_hop(delta, 4, 4, &array![0, 0, 0], SpinDirection::Y)?;

    /*
    model.add_hop(-delta*3.0_f64.sqrt(),1,1,&array![0,0,0],SpinDirection::X)?;
    model.add_hop(delta,1,1,&array![0,0,0],SpinDirection::Y)?;
    model.add_hop(delta*3.0_f64.sqrt(),2,2,&array![0,0,0],SpinDirection::X)?;
    model.add_hop(delta,2,2,&array![0,0,0],SpinDirection::Y)?;
    model.add_hop(-delta,5,5,&array![0,0,0],SpinDirection::Y)?;
    */

    model.add_hop(t1, 0, 1, &array![0, 0, 0], None)?;
    model.add_hop(t1, 0, 2, &array![0, 0, 0], None)?;
    model.add_hop(t1, 0, 5, &array![0, -1, 0], None)?;
    model.add_hop(t1, 1, 4, &array![0, 0, 0], None)?;
    model.add_hop(t1, 1, 3, &array![1, -1, 0], None)?;
    model.add_hop(t1, 2, 3, &array![0, 0, 0], None)?;
    model.add_hop(t1, 2, 4, &array![-1, 0, 0], None)?;
    model.add_hop(t1, 3, 5, &array![0, 0, 0], None)?;
    model.add_hop(t1, 4, 5, &array![0, 0, 0], None)?;

    //    model.add_hop(t1,2,3,&array![0,0,0],None)?;
    //    model.add_hop(t1,2,3,&array![-1,0,0],None)?;
    //    model.add_hop(t1,2,3,&array![0,-1,0],None)?;
    //    model.add_hop(th1,0,2,&array![0,0,0],None)?;
    //    model.add_hop(th2,1,3,&array![0,0,0],None)?;
    //    model.add_hop(th2,0,2,&array![0,0,-1],None)?;
    //    model.add_hop(th1,1,3,&array![0,0,-1],None)?;
    let nk: usize = 1001;
    //let path=[[0.0,0.0,0.0],[2.0/3.0,1.0/3.0,0.0],[0.5,0.5,0.0],[0.0,0.0,0.0],[0.0,0.0,0.5],[2.0/3.0,1.0/3.0,0.5],[2.0/3.0,1.0/3.0,0.0]];
    //let label=vec!["G","K","M","G","H","K0","K"];
    let path = [
        [0.0, 0.0, 0.0],
        [2.0 / 3.0, 1.0 / 3.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.0, 0.0],
    ];
    let label = vec!["G", "K", "M", "G"];
    let path = model.kpath(&arr2(&path), nk)?;
    let states = model.eigenpairs(on(&path).parallel())?;
    plot::bands(
        &path,
        &states.energies,
        &label,
        "target/example-output/z2_monopole/result/",
    )?;
    println!(
        "ham0={}",
        model.hamiltonian(at(&array![0.0, 0.0, 0.0]), Gauge::Atom)?
    );
    Ok(())
}
