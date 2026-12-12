use Rustb::*;
use ndarray::*;
use num_complex::Complex;
use std::f64::consts::PI;
fn main() -> Result<()> {
    let li: Complex<f64> = 1.0 * Complex::i();
    let t1 = 1.0 + 0.0 * li;
    let lm_so = 0.2 + 0.0 * li;
    let delta = 0.0;
    let delta1 = 0.9 + 0.0 * li;
    let delta2 = 0.22 + 0.0 * li;
    let norb: usize = 2;
    let a0 = 3.0_f64.sqrt();
    let lat = arr2(&[[1.0, 0.0], [0.5, 3.0_f64.sqrt() / 2.0]]) * a0;
    let orb = arr2(&[[0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0]]);
    let model = gen_model(&lat, &orb, t1, lm_so, delta1, delta2, delta)?;

    let nk: usize = 1001;
    let path = array![
        [0.0, 0.0],
        [2.0 / 3.0, 1.0 / 3.0],
        [0.5, 0.5],
        [1.0 / 3.0, 2.0 / 3.0],
        [0.0, 0.0],
        [1.0 / 2.0, 1.0 / 2.0]
    ];
    let label = vec!["G", "K", "M", "K'", "G", "M"];
    let path = model.kpath(&path, nk)?;
    let bands = model.energies(on(&path).parallel())?;
    plot::bands(
        &path,
        &bands,
        &label,
        "target/example-output/alterhexagonal",
    )?;

    let edge_model = model.cut_piece(100, 0)?;
    let path = array![[0.0, 0.0], [0.0, 1.0 / 2.0], [0.0, 1.0]];
    let label = vec!["G", "M", "G"];
    let path = edge_model.kpath(&path, nk)?;
    let bands = edge_model.energies(on(&path).parallel())?;
    plot::bands(
        &path,
        &bands,
        &label,
        "target/example-output/alterhexagonal/edge_band",
    )?;

    //画一下贝利曲率的分布
    let dir_1 = arr1(&[1.0, 0.0]);
    let dir_2 = arr1(&[0.0, 1.0]);
    let dir_3 = arr1(&[0.0, 1.0]);
    //画一下贝利曲率的分布
    let nk: usize = 1000;
    let kmesh = KMesh::new([nk, nk])?;
    let E_min = -3.2;
    let E_max = 3.6;
    let E_n = 500;
    let energy = EnergyGrid::new(E_min, E_max, E_n)?;

    let nx: usize = 50;
    let ny: usize = 50;
    let delta1 = Array1::<f64>::linspace(0.0, 1.0, nx);
    let delta2 = Array1::<f64>::linspace(0.0, 1.0, ny);
    let mut use_conductivity = Array2::<f64>::zeros((nx, ny));
    for (i, d1) in delta1.iter().enumerate() {
        for (j, d2) in delta2.iter().enumerate() {
            let lat = arr2(&[[1.0, 0.0], [0.5, 3.0_f64.sqrt() / 2.0]]) * a0;
            let orb = arr2(&[[0.0, 0.0], [1.0 / 3.0, 1.0 / 3.0]]);
            let d1 = d1 + 0.0 * li;
            let d2 = d2 + 0.0 * li;
            let model = gen_model(&lat, &orb, t1, lm_so, d1, d2, delta)?;
            let (E, dos) = model.dos(&kmesh, &energy, 1e-3)?;
            let mut a = 0.0;
            let mut mu = 0.0;
            let dE = E[1] - E[0];
            for (i, d) in dos.iter().enumerate() {
                a += d * dE;
                if ((a - 2.0).abs() < 1e-2 && d < &1e-5) || a > 2.0 {
                    mu = E[[i]];
                    break;
                }
            }
            //println!("{}",mu);
            //plot!(E,dos,"target/example-output/alterhexagonal/dos.pdf");

            let hall_params = Parameters {
                conditions: Conditions::fixed(0.0, mu, 0.0),
                kmesh: *kmesh.shape(),
                integration: Integration::Direct,
            };
            let conductivity = model
                .response(&hall_params)
                .hall([[1.0, 0.0], [0.0, 1.0]], 1e-3, None)?
                .single()
                .unwrap();
            /*
            println!("{},{}",mu,conductivity/(2.0*PI));
            if (conductivity/2.0/PI-1.0).abs()<1e-2{
                use_conductivity[[i,j]]=1.0;
            }else{
                use_conductivity[[i,j]]=0.0;
            }
            */
            use_conductivity[[i, j]] = conductivity / 2.0 / PI;
        }
    }
    draw_heatmap(
        &use_conductivity,
        "target/example-output/alterhexagonal/heat_map1.pdf",
    )
}

fn gen_model(
    lat: &Array2<f64>,
    orb: &Array2<f64>,
    t1: Complex<f64>,
    lm_so: Complex<f64>,
    delta1: Complex<f64>,
    delta2: Complex<f64>,
    delta: f64,
) -> Result<Model<true, 2>> {
    let li: Complex<f64> = 1.0 * Complex::i();
    let mut model = Model::<true, 2>::new(lat.clone(), orb.clone(), None)?;
    model.set_onsite(&arr1(&[delta, delta]), SpinDirection::Z)?;
    //最近邻hopping
    model.add_hop(t1, 0, 1, &array![0, 0], None)?;
    model.add_hop(t1, 0, 1, &array![-1, 0], None)?;
    model.add_hop(t1, 0, 1, &array![0, -1], None)?;
    //Rashba
    let d1 = model.orb.row(1).to_owned() - model.orb.row(0).to_owned();
    let d1 = d1.dot(&model.lat);
    model.add_hop(-lm_so * li * d1[[0]], 0, 1, &array![0, 0], SpinDirection::Y)?;
    model.add_hop(lm_so * li * d1[[1]], 0, 1, &array![0, 0], SpinDirection::X)?;
    let d2 = model.orb.row(1).to_owned() - model.orb.row(0).to_owned() + &array![-1.0, 0.0];
    let d2 = d2.dot(&model.lat);
    model.add_hop(
        -lm_so * li * d2[[0]],
        0,
        1,
        &array![-1, 0],
        SpinDirection::Y,
    )?;
    model.add_hop(lm_so * li * d2[[1]], 0, 1, &array![-1, 0], SpinDirection::X)?;
    let d3 = model.orb.row(1).to_owned() - model.orb.row(0).to_owned() + &array![0.0, -1.0];
    let d3 = d3.dot(&model.lat);
    model.add_hop(
        -lm_so * li * d3[[0]],
        0,
        1,
        &array![0, -1],
        SpinDirection::Y,
    )?;
    model.add_hop(lm_so * li * d3[[1]], 0, 1, &array![0, -1], SpinDirection::X)?;
    //最后加上altermagnetism 项

    let theta = 0.0 * PI;
    let phi = 0. * 2.0 * PI;
    //最近邻项
    //z方向
    model.add_hop(
        theta.cos() * delta1 / 2.0,
        0,
        1,
        &array![0, 0],
        SpinDirection::Z,
    )?;
    model.add_hop(
        theta.cos() * delta1 / 2.0,
        0,
        1,
        &array![-1, 0],
        SpinDirection::Z,
    )?;
    model.add_hop(
        -theta.cos() * delta1,
        0,
        1,
        &array![0, -1],
        SpinDirection::Z,
    )?;

    //x方向
    model.add_hop(
        theta.sin() * phi.cos() * delta1 / 2.0,
        0,
        1,
        &array![0, 0],
        SpinDirection::X,
    )?;
    model.add_hop(
        theta.sin() * phi.cos() * delta1 / 2.0,
        0,
        1,
        &array![-1, 0],
        SpinDirection::X,
    )?;
    model.add_hop(
        -theta.sin() * phi.cos() * delta1,
        0,
        1,
        &array![0, -1],
        SpinDirection::X,
    )?;
    //y 方向
    model.add_hop(
        theta.sin() * phi.sin() * delta1 / 2.0,
        0,
        1,
        &array![0, 0],
        SpinDirection::Y,
    )?;
    model.add_hop(
        theta.sin() * phi.sin() * delta1 / 2.0,
        0,
        1,
        &array![-1, 0],
        SpinDirection::Y,
    )?;
    model.add_hop(
        -theta.sin() * phi.sin() * delta1,
        0,
        1,
        &array![0, -1],
        SpinDirection::Y,
    )?;
    //次近邻项
    //z方向
    model.add_hop(theta.cos() * delta2, 0, 0, &array![1, 0], SpinDirection::Z)?;
    model.add_hop(theta.cos() * delta2, 1, 1, &array![1, 0], SpinDirection::Z)?;
    model.add_hop(
        -0.5 * theta.cos() * delta2,
        0,
        0,
        &array![0, 1],
        SpinDirection::Z,
    )?;
    model.add_hop(
        -0.5 * theta.cos() * delta2,
        1,
        1,
        &array![0, 1],
        SpinDirection::Z,
    )?;
    model.add_hop(
        -0.5 * theta.cos() * delta2,
        0,
        0,
        &array![-1, 1],
        SpinDirection::Z,
    )?;
    model.add_hop(
        -0.5 * theta.cos() * delta2,
        1,
        1,
        &array![-1, 1],
        SpinDirection::Z,
    )?;

    //x方向
    model.add_hop(
        theta.sin() * phi.cos() * delta2,
        0,
        0,
        &array![1, 0],
        SpinDirection::X,
    )?;
    model.add_hop(
        theta.sin() * phi.cos() * delta2,
        1,
        1,
        &array![1, 0],
        SpinDirection::X,
    )?;
    model.add_hop(
        -0.5 * theta.sin() * phi.cos() * delta2,
        0,
        0,
        &array![0, 1],
        SpinDirection::X,
    )?;
    model.add_hop(
        -0.5 * theta.sin() * phi.cos() * delta2,
        1,
        1,
        &array![0, 1],
        SpinDirection::X,
    )?;
    model.add_hop(
        -0.5 * theta.sin() * phi.cos() * delta2,
        0,
        0,
        &array![-1, 1],
        SpinDirection::X,
    )?;
    model.add_hop(
        -0.5 * theta.sin() * phi.cos() * delta2,
        1,
        1,
        &array![-1, 1],
        SpinDirection::X,
    )?;

    //y 方向

    model.add_hop(
        theta.sin() * phi.sin() * delta2,
        0,
        0,
        &array![1, 0],
        SpinDirection::Y,
    )?;
    model.add_hop(
        theta.sin() * phi.sin() * delta2,
        1,
        1,
        &array![1, 0],
        SpinDirection::Y,
    )?;
    model.add_hop(
        -0.5 * theta.sin() * phi.sin() * delta2,
        0,
        0,
        &array![0, 1],
        SpinDirection::Y,
    )?;
    model.add_hop(
        -0.5 * theta.sin() * phi.sin() * delta2,
        1,
        1,
        &array![0, 1],
        SpinDirection::Y,
    )?;
    model.add_hop(
        -0.5 * theta.sin() * phi.sin() * delta2,
        0,
        0,
        &array![-1, 1],
        SpinDirection::Y,
    )?;
    model.add_hop(
        -0.5 * theta.sin() * phi.sin() * delta2,
        1,
        1,
        &array![-1, 1],
        SpinDirection::Y,
    )?;
    Ok(model)
}
