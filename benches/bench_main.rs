//! Performance benchmarks for Rustb hot-path functions.
//!
//! Keep the historical Criterion IDs for baseline comparisons.
//! Run with: cargo bench --features intel-mkl-system
//! Filter:    cargo bench --features intel-mkl-system -- gen_ham
//! Batched bands: RAYON_NUM_THREADS=8 MKL_NUM_THREADS=1 cargo bench
//!                --features intel-mkl-system -- solve_band_all_parallel

use criterion::{BenchmarkId, Criterion, black_box, criterion_group, criterion_main};
use ndarray::*;

use Rustb::*;
use num_complex::Complex;

#[path = "fixtures/floquet.rs"]
mod floquet_fixture;

// ── Model builders (not timed) ──────────────────────────────────────────────

/// 2-orbital graphene-like model (small baseline)
fn build_small() -> Model<false, 2> {
    let lat = arr2(&[[1.0, 0.0], [0.5, 3.0_f64.sqrt() / 2.0]]);
    let orb = arr2(&[[1.0 / 3.0, 1.0 / 3.0], [2.0 / 3.0, 2.0 / 3.0]]);
    let mut m = Model::<false, 2>::new(lat, orb, None).unwrap();
    m.set_onsite(&arr1(&[-0.7, 0.7]), None).unwrap();
    let r0: Array2<isize> = arr2(&[[0, 0], [-1, 0], [0, -1]]);
    for r in r0.axis_iter(Axis(0)) {
        m.add_hop(Complex::new(-1.0, 0.0), 0, 1, &r.to_owned(), None)
            .unwrap();
    }
    m
}

/// 3×3 supercell of small model (18 orbitals, medium)
fn build_medium() -> Model<false, 2> {
    let li: Complex<f64> = Complex::i();
    let t = Complex::new(2.0, 0.0);
    let t2 = Complex::new(-1.0, 0.0);
    let delta = 0.7;
    let lat = arr2(&[[1.0, 0.0], [0.5, 3.0_f64.sqrt() / 2.0]]);
    let orb = arr2(&[[1.0 / 3.0, 1.0 / 3.0], [2.0 / 3.0, 2.0 / 3.0]]);
    let mut m = Model::<false, 2>::new(lat, orb, None).unwrap();
    m.set_onsite(&arr1(&[-delta, delta]), None).unwrap();
    let r0: Array2<isize> = arr2(&[[0, 0], [-1, 0], [0, -1]]);
    for r in r0.axis_iter(Axis(0)) {
        m.add_hop(t, 0, 1, &r.to_owned(), None).unwrap();
    }
    let r0: Array2<isize> = arr2(&[[1, 0], [-1, 1], [0, -1]]);
    for r in r0.axis_iter(Axis(0)) {
        m.add_hop(t2 * li, 0, 0, &r.to_owned(), None).unwrap();
    }
    let r0: Array2<isize> = arr2(&[[-1, 0], [1, -1], [0, 1]]);
    for r in r0.axis_iter(Axis(0)) {
        m.add_hop(t2 * li, 1, 1, &r.to_owned(), None).unwrap();
    }
    #[allow(non_snake_case)]
    let U = array![[3.0, 0.0], [0.0, 3.0]];
    m.make_supercell(&U).unwrap()
}

/// 2-orbital spinful model (4 states, spin-orbit coupling)
fn build_small_spinful() -> Model<true, 2> {
    let li: Complex<f64> = Complex::i();
    let t = -1.0;
    let soc = 0.06 * t;
    let lat = arr2(&[[1.0, 0.0], [0.5, 3.0_f64.sqrt() / 2.0]]);
    let orb = arr2(&[[1.0 / 3.0, 1.0 / 3.0], [2.0 / 3.0, 2.0 / 3.0]]);
    let mut m = Model::<true, 2>::new(lat, orb, None).unwrap();
    m.set_onsite(&arr1(&[0.0, 0.0]), None).unwrap();
    let r0: Array2<isize> = arr2(&[[0, 0], [-1, 0], [0, -1]]);
    for r in r0.axis_iter(Axis(0)) {
        m.set_hop(t, 0, 1, &r.to_owned(), None).unwrap();
    }
    let r0: Array2<isize> = arr2(&[[1, 0], [-1, 1], [0, -1]]);
    for r in r0.axis_iter(Axis(0)) {
        m.set_hop(soc * li, 0, 0, &r.to_owned(), SpinDirection::Z)
            .unwrap();
    }
    let r0: Array2<isize> = arr2(&[[-1, 0], [1, -1], [0, 1]]);
    for r in r0.axis_iter(Axis(0)) {
        m.set_hop(soc * li, 1, 1, &r.to_owned(), SpinDirection::Z)
            .unwrap();
    }
    m
}

/// N×N supercell: replicates the 2-orbital graphene model to get nsta = 2*N².
fn build_large(n: usize) -> Model<false, 2> {
    let lat = arr2(&[[1.0, 0.0], [0.5, 3.0_f64.sqrt() / 2.0]]);
    let orb = arr2(&[[1.0 / 3.0, 1.0 / 3.0], [2.0 / 3.0, 2.0 / 3.0]]);
    let mut m = Model::<false, 2>::new(lat, orb, None).unwrap();
    m.set_onsite(&arr1(&[-0.7, 0.7]), None).unwrap();
    let r0: Array2<isize> = arr2(&[[0, 0], [-1, 0], [0, -1]]);
    for r in r0.axis_iter(Axis(0)) {
        m.add_hop(Complex::new(-1.0, 0.0), 0, 1, &r.to_owned(), None)
            .unwrap();
    }
    let sc = arr2(&[[n as f64, 0.0], [0.0, n as f64]]);
    m.make_supercell(&sc).unwrap()
}

// Same gapped, genuinely 3D fixture as the intrinsic sign/convergence regressions.
fn build_intrinsic_3d() -> Model<false, 3> {
    let m = 2.6;
    let lambda = 1.0;
    let lat = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let orb = array![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
    let mut model = Model::<false, 3>::new(lat, orb, None).unwrap();
    model.add_onsite(&array![m, -m], None).unwrap();

    // R = (1,0,0): 0.1 σ₀ − i/2 σ_x + 0.5 σ_z
    let i2 = Complex::new(0.0, -0.5);
    model.add_hop(0.1, 0, 0, &array![1, 0, 0], None).unwrap();
    model.add_hop(0.1, 1, 1, &array![1, 0, 0], None).unwrap();
    model.add_hop(i2, 0, 1, &array![1, 0, 0], None).unwrap();
    model.add_hop(i2, 1, 0, &array![1, 0, 0], None).unwrap();
    model.add_hop(0.5, 0, 0, &array![1, 0, 0], None).unwrap();
    model.add_hop(-0.5, 1, 1, &array![1, 0, 0], None).unwrap();

    // R = (0,1,0): 0.04 σ₀ − 0.15i σ_x − 0.5i σ_y + 0.325 σ_z
    model.add_hop(0.04, 0, 0, &array![0, 1, 0], None).unwrap();
    model.add_hop(0.04, 1, 1, &array![0, 1, 0], None).unwrap();
    model
        .add_hop(Complex::new(0.0, -0.15), 0, 1, &array![0, 1, 0], None)
        .unwrap();
    model
        .add_hop(Complex::new(0.0, -0.15), 1, 0, &array![0, 1, 0], None)
        .unwrap();
    // −0.5i σ_y → H[0,1]=−0.5, H[1,0]=0.5
    model.add_hop(-0.5, 0, 1, &array![0, 1, 0], None).unwrap();
    model.add_hop(0.5, 1, 0, &array![0, 1, 0], None).unwrap();
    model.add_hop(0.325, 0, 0, &array![0, 1, 0], None).unwrap();
    model.add_hop(-0.325, 1, 1, &array![0, 1, 0], None).unwrap();

    // R = (0,0,1): 0.03 σ₀ + (0.05λ − 0.10i)σ_x − 0.125i σ_y + 0.225 σ_z
    model.add_hop(0.03, 0, 0, &array![0, 0, 1], None).unwrap();
    model.add_hop(0.03, 1, 1, &array![0, 0, 1], None).unwrap();
    model
        .add_hop(
            Complex::new(0.05 * lambda, -0.10),
            0,
            1,
            &array![0, 0, 1],
            None,
        )
        .unwrap();
    model
        .add_hop(
            Complex::new(0.05 * lambda, -0.10),
            1,
            0,
            &array![0, 0, 1],
            None,
        )
        .unwrap();
    // σ_y: −0.125i [[0,−i],[i,0]] → H[0,1]=−0.125, H[1,0]=0.125
    model.add_hop(-0.125, 0, 1, &array![0, 0, 1], None).unwrap();
    model.add_hop(0.125, 1, 0, &array![0, 0, 1], None).unwrap();
    model.add_hop(0.225, 0, 0, &array![0, 0, 1], None).unwrap();
    model.add_hop(-0.225, 1, 1, &array![0, 0, 1], None).unwrap();

    // R = (1,1,0): 0.125λ σ_x
    model
        .add_hop(0.125 * lambda, 0, 1, &array![1, 1, 0], None)
        .unwrap();
    model
        .add_hop(0.125 * lambda, 1, 0, &array![1, 1, 0], None)
        .unwrap();

    // R = (1,0,−1): (0.10λ − 0.075i) σ_y
    // σ_y gives: H[0,1] = −i·hop, H[1,0] = i·hop
    // −i·hop = −i(0.10λ−0.075i) = −0.10iλ + 0.075i² = −0.075−0.10iλ
    // i·hop = i(0.10λ−0.075i) = 0.10iλ − 0.075i² = 0.075+0.10iλ
    model
        .add_hop(
            Complex::new(-0.075, -0.10 * lambda),
            0,
            1,
            &array![1, 0, -1],
            None,
        )
        .unwrap();
    model
        .add_hop(
            Complex::new(0.075, 0.10 * lambda),
            1,
            0,
            &array![1, 0, -1],
            None,
        )
        .unwrap();

    // R = (1,1,1): −0.125iλ σ_z
    let hz = Complex::new(0.0, -0.125 * lambda);
    model.add_hop(hz, 0, 0, &array![1, 1, 1], None).unwrap();
    model.add_hop(-hz, 1, 1, &array![1, 1, 1], None).unwrap();

    model
}

// ── Spinless model lists (all Model<false>) ────────────────────────────────

type SpinlessModelFactory = (&'static str, fn() -> Model<false, 2>);

const SPINLESS_MODELS: &[SpinlessModelFactory] = &[
    ("small(2orb)", build_small as fn() -> Model<false, 2>),
    ("medium(18orb)", build_medium as fn() -> Model<false, 2>),
    ("large(50orb)", build_large5 as fn() -> Model<false, 2>),
];

fn build_large5() -> Model<false, 2> {
    build_large(5)
}

/// A 64 MiB hopping array exposes repeated reads without external input files.
fn build_dense() -> Model<false, 1> {
    let mut model = Model::<false, 1>::new(array![[1.0]], Array2::zeros((128, 1)), None).unwrap();
    model.hamR = Array2::from_shape_fn((257, 1), |(ir, _)| ir as isize - 128);
    model.ham = Array3::from_shape_fn((257, 128, 128), |(ir, i, j)| {
        let r = ir as f64 - 128.0;
        Complex::new(
            ((i + j + 1) as f64).cos() / (1.0 + r.abs()),
            (j as f64 - i as f64).sin() / (1.0 + r.abs()),
        )
    });
    model
}

const SPINLESS_SMALL: &[SpinlessModelFactory] = &[
    ("small(2orb)", build_small as fn() -> Model<false, 2>),
    ("medium(18orb)", build_medium as fn() -> Model<false, 2>),
];

const SPINLESS_CURV: &[SpinlessModelFactory] =
    &[("small(2orb)", build_small as fn() -> Model<false, 2>)];

// ── Energy‑cut model builders ───────────────────────────────────────────────

fn build_haldane_2d() -> Model<false, 2> {
    let li = Complex::new(0.0, 1.0);
    let t = Complex::new(-1.0, 0.0);
    let t2 = Complex::new(-0.3, 0.0);
    let delta = 0.7;
    let lat = arr2(&[[1.0, 0.0], [0.5, 3.0_f64.sqrt() / 2.0]]);
    let orb = arr2(&[[1.0 / 3.0, 1.0 / 3.0], [2.0 / 3.0, 2.0 / 3.0]]);
    let mut m = Model::<false, 2>::new(lat, orb, None).unwrap();
    m.set_onsite(&arr1(&[-delta, delta]), None).unwrap();
    for &(i, j) in &[(0, 0), (-1, 0), (0, -1)] {
        m.add_hop(t, 0, 1, &arr1(&[i, j]), None).unwrap();
    }
    for &(i, j) in &[(1, 0), (-1, 1), (0, -1)] {
        m.add_hop(t2 * li, 0, 0, &arr1(&[i, j]), None).unwrap();
    }
    for &(i, j) in &[(-1, 0), (1, -1), (0, 1)] {
        m.add_hop(t2 * li, 1, 1, &arr1(&[i, j]), None).unwrap();
    }
    m
}

// ── Benchmarks ──────────────────────────────────────────────────────────────

fn bench_gen_ham(c: &mut Criterion) {
    let mut group = c.benchmark_group("gen_ham");
    let kvec = arr1(&[0.3, 0.5]);

    for (name, build) in SPINLESS_MODELS.iter() {
        let m = build();
        group.bench_with_input(
            BenchmarkId::new("Lattice", name),
            &(&m, &kvec),
            |b, (m, kv)| b.iter(|| m.hamiltonian(at(black_box(kv)), Gauge::Lattice).unwrap()),
        );
        group.bench_with_input(
            BenchmarkId::new("Atom", name),
            &(&m, &kvec),
            |b, (m, kv)| b.iter(|| m.hamiltonian(at(black_box(kv)), Gauge::Atom).unwrap()),
        );
    }
    // Spinful separately
    {
        let m = build_small_spinful();
        let name = "spinful(4sta)";
        group.bench_with_input(
            BenchmarkId::new("Lattice", name),
            &(&m, &kvec),
            |b, (m, kv)| b.iter(|| m.hamiltonian(at(black_box(kv)), Gauge::Lattice).unwrap()),
        );
        group.bench_with_input(
            BenchmarkId::new("Atom", name),
            &(&m, &kvec),
            |b, (m, kv)| b.iter(|| m.hamiltonian(at(black_box(kv)), Gauge::Atom).unwrap()),
        );
    }
    group.finish();
}

fn bench_gen_v(c: &mut Criterion) {
    let mut group = c.benchmark_group("gen_v");
    let kvec = arr1(&[0.3, 0.5]);

    for (name, build) in SPINLESS_MODELS.iter() {
        let m = build();
        group.bench_with_input(
            BenchmarkId::new("Atom_gauge", name),
            &(&m, &kvec),
            |b, (m, kv)| b.iter(|| m.velocity(at(black_box(kv)), Gauge::Atom).unwrap()),
        );
        group.bench_with_input(
            BenchmarkId::new("Lattice_gauge", name),
            &(&m, &kvec),
            |b, (m, kv)| b.iter(|| m.velocity(at(black_box(kv)), Gauge::Lattice).unwrap()),
        );
    }
    // Spinful separately
    {
        let m = build_small_spinful();
        let name = "spinful(4sta)";
        group.bench_with_input(
            BenchmarkId::new("Atom_gauge", name),
            &(&m, &kvec),
            |b, (m, kv)| b.iter(|| m.velocity(at(black_box(kv)), Gauge::Atom).unwrap()),
        );
        group.bench_with_input(
            BenchmarkId::new("Lattice_gauge", name),
            &(&m, &kvec),
            |b, (m, kv)| b.iter(|| m.velocity(at(black_box(kv)), Gauge::Lattice).unwrap()),
        );
    }
    group.finish();
}

fn bench_solve_onek(c: &mut Criterion) {
    let mut group = c.benchmark_group("solve_onek");
    let kvec = arr1(&[0.3, 0.5]);

    for (name, build) in SPINLESS_SMALL.iter() {
        let m = build();
        group.bench_with_input(
            BenchmarkId::new("eigh", name),
            &(&m, &kvec),
            |b, (m, kv)| b.iter(|| m.eigenpairs(at(black_box(kv))).unwrap()),
        );
    }
    // Spinful separately
    {
        let m = build_small_spinful();
        group.bench_with_input(
            BenchmarkId::new("eigh", "spinful(4sta)"),
            &(&m, &kvec),
            |b, (m, kv)| b.iter(|| m.eigenpairs(at(black_box(kv))).unwrap()),
        );
    }
    group.finish();
}

fn bench_solve_band_parallel(c: &mut Criterion) {
    let mut group = c.benchmark_group("solve_band_all_parallel");
    let model = build_small();
    let nk = 51;
    let kvec = KMesh::new([nk, nk]).unwrap();
    group.bench_function("small_101x101", |b| {
        b.iter(|| model.energies(on(black_box(&kvec)).parallel()).unwrap())
    });

    let medium = build_medium();
    let mesh = KMesh::new([9, 9]).unwrap();
    group.bench_function("medium_18sta_9x9_energies", |b| {
        b.iter(|| medium.energies(on(black_box(&mesh)).parallel()).unwrap())
    });
    group.bench_function("medium_18sta_9x9_eigenpairs", |b| {
        b.iter(|| medium.eigenpairs(on(black_box(&mesh)).parallel()).unwrap())
    });

    let dense = build_dense();
    let points = Array2::from_shape_fn((128, 1), |(i, _)| i as f64 / 128.0);
    group.bench_function("dense_128sta_257R_128k_batched", |b| {
        b.iter(|| dense.energies(on(black_box(&points)).parallel()).unwrap())
    });
    group.bench_function("dense_128sta_257R_128k_pointwise", |b| {
        b.iter(|| {
            let mut bands = Array2::zeros((points.nrows(), dense.nsta()));
            Zip::from(black_box(&points).outer_iter())
                .and(bands.outer_iter_mut())
                .par_for_each(|k, mut row| row.assign(&dense.energies(at(&k)).unwrap()));
            bands
        })
    });
    group.finish();
}

fn bench_batch_construction(c: &mut Criterion) {
    let mut group = c.benchmark_group("batch_construction");
    let model = build_dense();
    let points = Array2::from_shape_fn((16, 1), |(i, _)| i as f64 / 16.0);
    group.bench_function("ham_batch_16k", |b| {
        b.iter(|| {
            model
                .hamiltonian(on(black_box(&points)), Gauge::Atom)
                .unwrap()
        })
    });
    group.bench_function("ham_pointwise_16k", |b| {
        b.iter(|| {
            black_box(&points)
                .outer_iter()
                .map(|k| model.hamiltonian(at(&k), Gauge::Atom).unwrap())
                .collect::<Vec<_>>()
        })
    });
    group.bench_function("velocity_batch_16k", |b| {
        b.iter(|| model.velocity(on(black_box(&points)), Gauge::Atom).unwrap())
    });
    group.bench_function("velocity_pointwise_16k", |b| {
        b.iter(|| {
            black_box(&points)
                .outer_iter()
                .map(|k| model.velocity(at(&k), Gauge::Atom).unwrap())
                .collect::<Vec<_>>()
        })
    });
    group.finish();
}

/// The public counterpart of the response solvers’ kernel: direction-projected
/// velocity blocks with atom-gauge corrections. `build_dense` has zero orbital
/// positions, so the existing velocity benchmarks cannot show the tau term;
/// these models use real fractional positions.
fn bench_gen_v_projected_batch(c: &mut Criterion) {
    let mut group = c.benchmark_group("gen_v_projected_batch");
    group.sample_size(20);
    let directions = arr2(&[[1.0, 0.0], [0.0, 1.0]]);
    let points = Array2::from_shape_fn((512, 2), |(i, d)| {
        (i as f64 * 0.0137 + d as f64 * 0.21).fract()
    });

    let medium = build_medium();
    for (name, gauge) in [("Atom", Gauge::Atom), ("Lattice", Gauge::Lattice)] {
        group.bench_function(format!("{name}/medium(18sta)"), |b| {
            b.iter(|| {
                medium
                    .velocity_projected(on(black_box(&points)), gauge, black_box(&directions))
                    .unwrap()
            })
        });
    }

    let spinful = build_small_spinful();
    group.bench_function("Atom/spinful(4sta)", |b| {
        b.iter(|| {
            spinful
                .velocity_projected(on(black_box(&points)), Gauge::Atom, black_box(&directions))
                .unwrap()
        })
    });
    group.finish();
}

fn bench_occupied_berry_curvature_at(c: &mut Criterion) {
    let mut group = c.benchmark_group("occupied_berry_curvature_at");
    let kvec = arr1(&[0.3, 0.5]);
    let conditions = Conditions::fixed(0.0, 0.0, 0.0);
    let directions = [[1.0, 0.0], [0.0, 1.0]];
    let eta_ev = 1e-3;

    for (name, build) in SPINLESS_CURV.iter() {
        let m = build();
        group.bench_with_input(
            BenchmarkId::new("scalar", name),
            &(&m, &kvec),
            |b, (m, kv)| {
                b.iter(|| {
                    m.occupied_berry_curvature_at(
                        black_box(kv),
                        black_box(&conditions),
                        directions,
                        eta_ev,
                        None,
                    )
                })
            },
        );
    }
    // Spinful: scalar + spin_z
    {
        let m = build_small_spinful();
        let name = "spinful(4sta)";
        group.bench_with_input(
            BenchmarkId::new("scalar", name),
            &(&m, &kvec),
            |b, (m, kv)| {
                b.iter(|| {
                    m.occupied_berry_curvature_at(
                        black_box(kv),
                        black_box(&conditions),
                        directions,
                        eta_ev,
                        None,
                    )
                })
            },
        );
        group.bench_with_input(
            BenchmarkId::new("spin_z", name),
            &(&m, &kvec),
            |b, (m, kv)| {
                b.iter(|| {
                    m.occupied_berry_curvature_at(
                        black_box(kv),
                        black_box(&conditions),
                        directions,
                        eta_ev,
                        Some(SpinDirection::Z),
                    )
                })
            },
        );
    }
    group.finish();
}

fn bench_hall_conductivity(c: &mut Criterion) {
    let mut group = c.benchmark_group("hall_conductivity");
    let model = build_small();
    let nk = 21;
    let params = Parameters {
        conditions: Conditions::fixed(0.0, 0.0, 0.0),
        kmesh: [nk, nk],
        integration: Integration::Direct,
    };

    group.bench_function("small_21x21", |b| {
        b.iter(|| {
            model
                .response(black_box(&params))
                .hall([[1.0, 0.0], [0.0, 1.0]], 1e-3, None)
                .unwrap()
        })
    });
    group.finish();
}

fn bench_dos(c: &mut Criterion) {
    let mut group = c.benchmark_group("dos");
    let model = build_small();
    let shape = [31, 31];

    // Broadening control: at sigma=1 all Gaussian tails are representable.
    for (name, sigma) in [("small_31x31", 1e-2), ("small_31x31_wide", 1.0)] {
        group.bench_function(name, |b| {
            b.iter(|| {
                // Keep both grids inside the timed work for the historical ID.
                let mesh = KMesh::new(black_box(shape)).unwrap();
                let energy = EnergyGrid::new(-3.0, 3.0, 500).unwrap();
                model.dos(&mesh, &energy, sigma).unwrap()
            })
        });
    }
    group.finish();
}

/// Compare per-row (dimension-dispatched) vs BLAS dot for phase factor computation.
fn bench_phase_dot_vs_perrow(c: &mut Criterion) {
    let mut group = c.benchmark_group("phase_dot_vs_perrow");
    let kvec = arr1(&[0.3, 0.5]);
    let pi2 = 2.0 * std::f64::consts::PI;

    for n in [5, 8, 12, 16] {
        let m = build_large(n);
        let dim = m.dim_r();

        // hamR: per-row (dimension-dispatched)
        group.bench_function(BenchmarkId::new("hamR_perrow", n), |b| {
            b.iter(|| {
                let us: Vec<Complex<f64>> = m
                    .hamR
                    .outer_iter()
                    .map(|r| {
                        let mut p = 0.0f64;
                        for d in 0..dim {
                            p += r[d] as f64 * kvec[d];
                        }
                        Complex::new(0.0, pi2 * p).exp()
                    })
                    .collect();
                black_box(us)
            })
        });

        // hamR: BLAS dot (matmul GEMV)
        group.bench_function(BenchmarkId::new("hamR_dot", n), |b| {
            b.iter(|| {
                let hamr_f64 = m.hamR.mapv(|x| x as f64);
                let phases = hamr_f64.dot(&kvec);
                let us: Array1<Complex<f64>> = phases.mapv(|p| Complex::new(0.0, pi2 * p).exp());
                black_box(us)
            })
        });

        // orb: per-row
        group.bench_function(BenchmarkId::new("orb_perrow", n), |b| {
            b.iter(|| {
                let op: Vec<Complex<f64>> = m
                    .orb
                    .outer_iter()
                    .map(|tau| {
                        let mut p = 0.0f64;
                        for d in 0..dim {
                            p += tau[d] * kvec[d];
                        }
                        Complex::new(0.0, pi2 * p).exp()
                    })
                    .collect();
                black_box(op)
            })
        });

        // orb: BLAS dot
        group.bench_function(BenchmarkId::new("orb_dot", n), |b| {
            b.iter(|| {
                let phases = m.orb.dot(&kvec);
                let op: Array1<Complex<f64>> = phases.mapv(|p| Complex::new(0.0, pi2 * p).exp());
                black_box(op)
            })
        });
    }

    group.finish();
}

fn bench_surfgreen(c: &mut Criterion) {
    let mut group = c.benchmark_group("surfgreen");
    let m = build_small();

    group.bench_function("from_Model", |b| {
        b.iter(|| {
            let sg = SurfGreen::from_model(black_box(&m), 0, 0.01, None).unwrap();
            black_box(sg)
        })
    });

    let sg = SurfGreen::from_model(&m, 0, 0.01, None).unwrap();
    let kvec_1d_sg = arr1(&[0.3]);
    group.bench_function("gen_ham_onek", |b| {
        b.iter(|| {
            let (h0, hr) = sg.principal_layer(black_box(&kvec_1d_sg)).unwrap();
            black_box((h0, hr))
        })
    });

    let sg = SurfGreen::from_model(&m, 1, 0.01, None).unwrap();
    let kvec_1d = arr1(&[0.3]);
    group.bench_function("surf_green_one", |b| {
        b.iter(|| {
            let r = sg.spectrum_at(black_box(&kvec_1d), 0.0).unwrap();
            black_box(r)
        })
    });

    let energies = Array1::linspace(-3.0, 3.0, 20);
    group.bench_function("surf_green_onek", |b| {
        b.iter(|| {
            let r = sg
                .spectrum_on(black_box(&kvec_1d), black_box(&energies))
                .unwrap();
            black_box(r)
        })
    });

    group.finish();
}

// ── Energy‑cut benchmarks ────────────────────────────────────────────────────

fn bench_ahc_ec_2d(c: &mut Criterion) {
    let mut group = c.benchmark_group("ahc_ec_2d");
    let model = build_haldane_2d();
    let eta = 0.05;

    for &nk in &[31, 51] {
        let mu = Array1::linspace(-3.0, 3.0, 51);
        let params = Parameters {
            conditions: Conditions {
                t_kelvin: Sampling::Fixed(0.0),
                mu_ev: Sampling::Values(mu),
                omega_ev: Sampling::Fixed(0.0),
            },
            kmesh: [nk, nk],
            integration: Integration::EnergyCut,
        };
        group.bench_function(BenchmarkId::new("nk", nk), |b| {
            b.iter(|| {
                let r = black_box(
                    model
                        .response(black_box(&params))
                        .hall([[1.0, 0.0], [0.0, 1.0]], eta, None)
                        .unwrap(),
                );
                black_box(r)
            })
        });
    }
    group.finish();
}

fn bench_intrinsic_ec_2d(c: &mut Criterion) {
    let mut group = c.benchmark_group("intrinsic_ec_2d");
    let model = build_haldane_2d();
    for &nk in &[21, 31] {
        let mu = Array1::linspace(-3.0, 3.0, 31);
        let params = Parameters {
            conditions: Conditions {
                t_kelvin: Sampling::Fixed(0.0),
                mu_ev: Sampling::Values(mu),
                omega_ev: Sampling::Fixed(0.0),
            },
            kmesh: [nk, nk],
            integration: Integration::EnergyCut,
        };
        group.bench_function(BenchmarkId::new("nk", nk), |b| {
            b.iter(|| {
                let r = black_box(
                    model
                        .response(black_box(&params))
                        .intrinsic_hall([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
                        .unwrap(),
                );
                black_box(r)
            })
        });
    }
    group.finish();
}

// Representative end-to-end paths; model and parameter setup is not timed.
fn bench_response_paths(c: &mut Criterion) {
    let mut group = c.benchmark_group("response_paths");
    group.sample_size(20);
    let medium = build_medium();
    let eta = 0.05;
    let xy = [[1.0, 0.0], [0.0, 1.0]];
    let xxy = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    let xy_diag = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];

    for (label, mu_ev) in [
        ("fixed_mu", Sampling::Fixed(3.0)),
        ("mu16", Sampling::Values(Array1::linspace(2.5, 4.5, 16))),
    ] {
        let params = Parameters {
            conditions: Conditions {
                t_kelvin: Sampling::Fixed(150.0),
                mu_ev,
                omega_ev: Sampling::Fixed(0.0),
            },
            kmesh: [11, 11],
            integration: Integration::Direct,
        };
        group.bench_function(BenchmarkId::new("hall_direct_18", label), |b| {
            b.iter(|| {
                black_box(
                    medium
                        .response(black_box(&params))
                        .hall(xy, eta, None)
                        .unwrap(),
                )
            })
        });
    }

    for (label, mu_ev) in [
        ("fixed_mu", Sampling::Fixed(3.0)),
        ("mu16", Sampling::Values(Array1::linspace(2.5, 4.5, 16))),
    ] {
        let hall_cut = Parameters {
            conditions: Conditions {
                t_kelvin: Sampling::Fixed(150.0),
                mu_ev,
                omega_ev: Sampling::Fixed(0.0),
            },
            kmesh: [11, 11],
            integration: Integration::EnergyCut,
        };
        group.bench_function(BenchmarkId::new("hall_energy_cut_18", label), |b| {
            b.iter(|| {
                black_box(
                    medium
                        .response(black_box(&hall_cut))
                        .hall(xy, eta, None)
                        .unwrap(),
                )
            })
        });
    }

    for (label, integration, tensor) in [
        (
            "optical_simplex_component_18/omega16",
            Integration::Simplex,
            false,
        ),
        (
            "optical_simplex_tensor_18/omega16",
            Integration::Simplex,
            true,
        ),
        (
            "optical_direct_tensor_18/omega16",
            Integration::Direct,
            true,
        ),
    ] {
        let params = Parameters {
            conditions: Conditions {
                t_kelvin: Sampling::Fixed(150.0),
                mu_ev: Sampling::Fixed(3.0),
                omega_ev: Sampling::Values(Array1::linspace(4.0, 12.0, 16)),
            },
            kmesh: [9, 9],
            integration,
        };
        group.bench_function(label, |b| {
            b.iter(|| {
                let result = if tensor {
                    medium.response(black_box(&params)).optical_tensor(eta)
                } else {
                    medium.response(black_box(&params)).optical(xy, eta)
                };
                black_box(result.unwrap())
            })
        });
    }

    for (name, integration) in [
        ("optical_direct_tensor_18", Integration::Direct),
        ("optical_simplex_tensor_18", Integration::Simplex),
    ] {
        for (label, t_kelvin, mu_ev) in [
            (
                "mu16",
                Sampling::Fixed(150.0),
                Sampling::Values(Array1::linspace(2.5, 4.5, 16)),
            ),
            (
                "temperature6",
                Sampling::Values(array![300.0, 0.0, 1e-8, 150.0, 0.0, 4.0]),
                Sampling::Fixed(3.0),
            ),
            ("fixed", Sampling::Fixed(0.0), Sampling::Fixed(3.0)),
        ] {
            let params = Parameters {
                conditions: Conditions {
                    t_kelvin,
                    mu_ev,
                    omega_ev: Sampling::Fixed(7.5),
                },
                kmesh: [9, 9],
                integration,
            };
            group.bench_function(format!("{name}/{label}"), |b| {
                b.iter(|| {
                    let result = medium.response(black_box(&params)).optical_tensor(eta);
                    black_box(result.unwrap())
                })
            });
        }
    }

    let geometry = Parameters {
        conditions: Conditions {
            t_kelvin: Sampling::Values(array![0.0, 100.0, 300.0]),
            mu_ev: Sampling::Fixed(3.0),
            omega_ev: Sampling::Fixed(0.0),
        },
        kmesh: [9, 9],
        integration: Integration::Simplex,
    };
    group.bench_function("geometry_simplex_18/temperature3", |b| {
        b.iter(|| {
            black_box(
                medium
                    .response(black_box(&geometry))
                    .quantum_geometry(xy, eta)
                    .unwrap(),
            )
        })
    });

    let spinful = build_small_spinful();
    for (label, integration, t_kelvin, mu_ev) in [
        (
            "extrinsic_direct_spin4/mu16",
            Integration::Direct,
            Sampling::Fixed(300.0),
            Sampling::Values(Array1::linspace(0.5, 2.0, 16)),
        ),
        (
            "extrinsic_cut_spin4/temperature3",
            Integration::EnergyCut,
            Sampling::Values(array![0.0, 100.0, 300.0]),
            Sampling::Fixed(1.2),
        ),
    ] {
        let params = Parameters {
            conditions: Conditions {
                t_kelvin,
                mu_ev,
                omega_ev: Sampling::Fixed(0.0),
            },
            kmesh: [9, 9],
            integration,
        };
        group.bench_function(label, |b| {
            b.iter(|| {
                black_box(
                    spinful
                        .response(black_box(&params))
                        .extrinsic_hall(
                            xy_diag,
                            eta,
                            Some(SpinDirection::Z),
                            FieldSymmetry::Symmetrized,
                        )
                        .unwrap(),
                )
            })
        });
    }

    let intrinsic_model = build_haldane_2d();
    let intrinsic = Parameters {
        conditions: Conditions {
            t_kelvin: Sampling::Fixed(150.0),
            mu_ev: Sampling::Values(Array1::linspace(-2.5, 2.5, 16)),
            omega_ev: Sampling::Fixed(0.0),
        },
        kmesh: [11, 11],
        integration: Integration::Direct,
    };
    group.bench_function("intrinsic_direct_2/mu16", |b| {
        b.iter(|| {
            black_box(
                intrinsic_model
                    .response(black_box(&intrinsic))
                    .intrinsic_hall(xxy)
                    .unwrap(),
            )
        })
    });

    // Match the finite-temperature allocation probe in bench_memory.
    let intrinsic_cut = Parameters {
        conditions: Conditions {
            t_kelvin: Sampling::Fixed(150.0),
            mu_ev: Sampling::Values(Array1::linspace(2.5, 4.5, 16)),
            omega_ev: Sampling::Fixed(0.0),
        },
        kmesh: [9, 9],
        integration: Integration::EnergyCut,
    };
    group.bench_function("intrinsic_cut_2d_18/mu16", |b| {
        b.iter(|| {
            medium
                .response(black_box(&intrinsic_cut))
                .intrinsic_hall(xy_diag)
                .unwrap()
        })
    });
    group.bench_function("extrinsic_cut_2d_18/mu16", |b| {
        b.iter(|| {
            black_box(
                medium
                    .response(black_box(&intrinsic_cut))
                    .extrinsic_hall(xy_diag, eta, None, FieldSymmetry::Ordered)
                    .unwrap(),
            )
        })
    });

    let intrinsic_3d_model = build_intrinsic_3d();
    for (label, t_kelvin, kmesh) in [("mu16", 0.0, [8, 8, 8]), ("thermal_mu16", 450.0, [3, 4, 3])] {
        let intrinsic_3d = Parameters {
            conditions: Conditions {
                t_kelvin: Sampling::Fixed(t_kelvin),
                mu_ev: Sampling::Values(Array1::linspace(0.6, 3.0, 16)),
                omega_ev: Sampling::Fixed(0.0),
            },
            kmesh,
            integration: Integration::EnergyCut,
        };
        group.bench_function(format!("hall_energy_cut_3d_2/{label}"), |b| {
            b.iter(|| {
                intrinsic_3d_model
                    .response(black_box(&intrinsic_3d))
                    .hall([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], eta, None)
                    .unwrap()
            })
        });
        group.bench_function(format!("intrinsic_cut_3d_2/{label}"), |b| {
            b.iter(|| {
                black_box(
                    intrinsic_3d_model
                        .response(black_box(&intrinsic_3d))
                        .intrinsic_hall([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
                        .unwrap(),
                )
            })
        });
    }
    group.finish();
}

fn bench_floquet_effective(c: &mut Criterion) {
    let mut group = c.benchmark_group("floquet_effective");
    group.sample_size(20);
    for &case in floquet_fixture::CASES {
        let model = case.model();
        let light = case.light();
        let options = case.options();
        floquet_fixture::validate_case(case);
        group.bench_function(case.name, |b| {
            // Criterion's iter also times destruction of each returned model.
            b.iter(|| {
                black_box(
                    black_box(&model)
                        .driven(black_box(&light))
                        .effective(black_box(&options))
                        .unwrap(),
                )
            })
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_gen_ham,
    bench_gen_v,
    bench_solve_onek,
    bench_solve_band_parallel,
    bench_batch_construction,
    bench_gen_v_projected_batch,
    bench_occupied_berry_curvature_at,
    bench_hall_conductivity,
    bench_dos,
    bench_phase_dot_vs_perrow,
    bench_surfgreen,
    bench_ahc_ec_2d,
    bench_intrinsic_ec_2d,
    bench_response_paths,
    bench_floquet_effective,
);
criterion_main!(benches);
