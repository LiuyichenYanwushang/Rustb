//! Allocation-counting benchmark for representative response and Floquet paths.
//!
//! No arguments keep the response benchmark. Floquet modes use exact case IDs
//! from the shared fixture: `--floquet-check` validates all cases and prints
//! the maximum order-2 correction; `--floquet <exact-id>` warms once, then
//! measures one construction while retaining its output. Allocation elapsed
//! excludes output destruction, unlike Criterion's iteration timing.
//!
//! `--floquet-rss <exact-id>` constructs once with counting off, without a
//! warmup or separate fixture validation. Capture peak RSS externally in a
//! fresh process; it includes process/input/thread/backend overhead and is not
//! the same metric as allocator-observed net growth.
//!
//! Phase timing is not instrumented here: the repository has no public stage
//! probe and this WSL image has no usable perf/valgrind backend. End-to-end
//! time plus allocator-observed counts are reported instead; phase timing is
//! intentionally left out rather than guessed.
//!
//! The crate's `mimalloc`/`jemalloc` features install their own global
//! allocator. Under those features the counting allocator is disabled and the
//! allocation columns print `n/a`, so the target still builds and the normal
//! criterion benchmarks still run.
//!
//! `allocated_bytes` is the sum of requested allocation sizes (a reallocation
//! counts its full new size). `peak_live_bytes` is the peak net growth since
//! measurement began, not process peak RSS; frees of pre-existing blocks can
//! make the instantaneous value negative, which the peak ignores.

#[cfg(not(any(feature = "mimalloc", feature = "jemalloc")))]
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering};
use std::time::Instant;

use Rustb::*;
use ndarray::*;
use num_complex::Complex;

#[path = "fixtures/floquet.rs"]
mod floquet_fixture;

#[cfg(not(any(feature = "mimalloc", feature = "jemalloc")))]
struct CountingAllocator;

const ALLOCATION_COUNTING: bool = cfg!(not(any(feature = "mimalloc", feature = "jemalloc")));

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static ALLOCATED_BYTES: AtomicUsize = AtomicUsize::new(0);
static LIVE_BYTES: AtomicIsize = AtomicIsize::new(0);
static PEAK_LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);

#[cfg(not(any(feature = "mimalloc", feature = "jemalloc")))]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() && COUNTING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            ALLOCATED_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            let live = LIVE_BYTES.fetch_add(layout.size() as isize, Ordering::Relaxed)
                + layout.size() as isize;
            PEAK_LIVE_BYTES.fetch_max(live.max(0) as usize, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if COUNTING.load(Ordering::Relaxed) {
            LIVE_BYTES.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        }
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() && COUNTING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
            ALLOCATED_BYTES.fetch_add(new_size, Ordering::Relaxed);
            let delta = new_size as isize - layout.size() as isize;
            let live = LIVE_BYTES.fetch_add(delta, Ordering::Relaxed) + delta;
            PEAK_LIVE_BYTES.fetch_max(live.max(0) as usize, Ordering::Relaxed);
        }
        new_ptr
    }
}

#[cfg(not(any(feature = "mimalloc", feature = "jemalloc")))]
#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

struct Measurement<R> {
    value: R,
    elapsed: std::time::Duration,
    allocations: usize,
    allocated_bytes: usize,
    peak_live_bytes: usize,
}

fn measure<R>(body: impl FnOnce() -> R) -> Measurement<R> {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    ALLOCATED_BYTES.store(0, Ordering::Relaxed);
    LIVE_BYTES.store(0, Ordering::Relaxed);
    PEAK_LIVE_BYTES.store(0, Ordering::Relaxed);
    COUNTING.store(true, Ordering::Relaxed);
    let start = Instant::now();
    let value = body();
    let elapsed = start.elapsed();
    COUNTING.store(false, Ordering::Relaxed);
    Measurement {
        value,
        elapsed,
        allocations: ALLOCATIONS.load(Ordering::Relaxed),
        allocated_bytes: ALLOCATED_BYTES.load(Ordering::Relaxed),
        peak_live_bytes: PEAK_LIVE_BYTES.load(Ordering::Relaxed),
    }
}

fn build_medium() -> Model<false, 2> {
    let li: Complex<f64> = Complex::i();
    let t = Complex::new(2.0, 0.0);
    let t2 = Complex::new(-1.0, 0.0);
    let delta = 0.7;
    let lat = arr2(&[[1.0, 0.0], [0.5, 3.0_f64.sqrt() / 2.0]]);
    let orb = arr2(&[[1.0 / 3.0, 1.0 / 3.0], [2.0 / 3.0, 2.0 / 3.0]]);
    let mut model = Model::<false, 2>::new(lat, orb, None).unwrap();
    model.set_onsite(&arr1(&[-delta, delta]), None).unwrap();
    let r0: Array2<isize> = arr2(&[[0, 0], [-1, 0], [0, -1]]);
    for r in r0.axis_iter(Axis(0)) {
        model.add_hop(t, 0, 1, &r.to_owned(), None).unwrap();
    }
    let r0: Array2<isize> = arr2(&[[1, 0], [-1, 1], [0, -1]]);
    for r in r0.axis_iter(Axis(0)) {
        model.add_hop(t2 * li, 0, 0, &r.to_owned(), None).unwrap();
    }
    let r0: Array2<isize> = arr2(&[[-1, 0], [1, -1], [0, 1]]);
    for r in r0.axis_iter(Axis(0)) {
        model.add_hop(t2 * li, 1, 1, &r.to_owned(), None).unwrap();
    }
    model
        .make_supercell(&array![[3.0, 0.0], [0.0, 3.0]])
        .unwrap()
}

fn run_floquet(case: floquet_fixture::Case, rss: bool) {
    // Prime the global Rayon pool once here, before any timed/allocation-counted
    // construction, so both modes measure construction rather than thread startup.
    rayon::broadcast(|_| ());
    let model = case.model();
    let light = case.light();
    let options = case.options();
    println!(
        "# floquet case={} mode={} nsta={} input_nr={} radius={} order={} harmonic_max={} drive={} omega0_ev={} rayon_threads={}",
        case.name,
        if rss { "rss" } else { "allocation" },
        model.nsta(),
        model.hamR.nrows(),
        case.radius,
        case.order,
        case.harmonic_max,
        case.drive,
        light.omega0_ev,
        rayon::current_num_threads()
    );

    if rss {
        // One public construction only: no warmup or fixture validation here.
        let output = black_box(
            black_box(&model)
                .driven(black_box(&light))
                .effective(black_box(&options))
                .unwrap(),
        );
        println!(
            "# output_nr={} counting=off; capture fresh-process peak RSS externally",
            output.hamR.nrows()
        );
        drop(black_box(output));
        return;
    }

    drop(black_box(model.driven(&light).effective(&options).unwrap()));
    let m = measure(|| {
        black_box(&model)
            .driven(black_box(&light))
            .effective(black_box(&options))
            .unwrap()
    });
    black_box(&m.value);
    println!("# output_nr={}", m.value.hamR.nrows());
    if !ALLOCATION_COUNTING {
        println!("# allocator counting disabled under mimalloc/jemalloc features");
    }
    println!("path\ttime_ms\tallocs\tallocated_bytes\tpeak_live_bytes");
    if ALLOCATION_COUNTING {
        println!(
            "{}\t{:.3}\t{}\t{}\t{}",
            case.name,
            m.elapsed.as_secs_f64() * 1e3,
            m.allocations,
            m.allocated_bytes,
            m.peak_live_bytes
        );
    } else {
        println!(
            "{}\t{:.3}\tn/a\tn/a\tn/a",
            case.name,
            m.elapsed.as_secs_f64() * 1e3
        );
    }
    drop(black_box(m.value));
}

fn main() {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    // Cargo supplies --bench even for a harness=false executable. Strip one
    // such flag; duplicate flags or other unexpected arguments still fail.
    if let Some(index) = args.iter().position(|arg| arg == "--bench") {
        args.remove(index);
    }
    match args.as_slice() {
        [] => {}
        [mode] if mode == "--floquet-check" => {
            println!("case\tmax_abs_order2_correction");
            for &case in floquet_fixture::CASES {
                let correction = floquet_fixture::validate_case(case);
                println!("{}\t{:.12e}", case.name, correction);
            }
            return;
        }
        [mode, name] if mode == "--floquet" || mode == "--floquet-rss" => {
            let case = floquet_fixture::CASES
                .iter()
                .find(|case| case.name == name.as_str())
                .unwrap_or_else(|| {
                    eprintln!(
                        "unknown Floquet case: {name}; use --floquet-check to list exact IDs"
                    );
                    std::process::exit(2);
                });
            run_floquet(*case, mode == "--floquet-rss");
            return;
        }
        _ => {
            eprintln!(
                "usage: bench_memory [--floquet-check | --floquet <exact-id> | --floquet-rss <exact-id>]"
            );
            std::process::exit(2);
        }
    }

    let model = build_medium();
    let kmesh = [9, 9];
    let eta = 0.05;
    let directions = [[1.0, 0.0], [0.0, 1.0]];
    let directions3 = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];

    let hall_direct = Parameters {
        conditions: Conditions {
            t_kelvin: Sampling::Fixed(150.0),
            mu_ev: Sampling::Fixed(3.0),
            omega_ev: Sampling::Fixed(0.0),
        },
        kmesh,
        integration: Integration::Direct,
    };
    let hall_cut = Parameters {
        conditions: Conditions {
            t_kelvin: Sampling::Fixed(0.0),
            mu_ev: Sampling::Values(Array1::linspace(2.5, 4.5, 16)),
            omega_ev: Sampling::Fixed(0.0),
        },
        kmesh,
        integration: Integration::EnergyCut,
    };
    let optical = Parameters {
        conditions: Conditions {
            t_kelvin: Sampling::Fixed(150.0),
            mu_ev: Sampling::Fixed(3.0),
            omega_ev: Sampling::Values(Array1::linspace(4.0, 12.0, 16)),
        },
        kmesh,
        integration: Integration::Simplex,
    };
    let geometry = Parameters {
        conditions: Conditions {
            t_kelvin: Sampling::Values(array![0.0, 100.0, 300.0]),
            mu_ev: Sampling::Fixed(3.0),
            omega_ev: Sampling::Fixed(0.0),
        },
        kmesh,
        integration: Integration::Simplex,
    };
    let intrinsic = Parameters {
        conditions: Conditions {
            t_kelvin: Sampling::Fixed(150.0),
            mu_ev: Sampling::Values(Array1::linspace(2.5, 4.5, 16)),
            omega_ev: Sampling::Fixed(0.0),
        },
        kmesh,
        integration: Integration::EnergyCut,
    };

    let mesh = KMesh::new(kmesh).unwrap();
    model.energies(on(&mesh).parallel()).unwrap();
    model.eigenpairs(on(&mesh).parallel()).unwrap();
    model
        .response(&hall_direct)
        .hall(directions, eta, None)
        .unwrap();
    model
        .response(&hall_cut)
        .hall(directions, eta, None)
        .unwrap();
    model.response(&optical).optical_tensor(eta).unwrap();
    model
        .response(&geometry)
        .quantum_geometry(directions, eta)
        .unwrap();
    model
        .response(&intrinsic)
        .intrinsic_hall(directions3)
        .unwrap();

    if !ALLOCATION_COUNTING {
        println!("# allocator counting disabled under mimalloc/jemalloc features");
    }
    println!("path\ttime_ms\tallocs\tallocated_bytes\tpeak_live_bytes");

    macro_rules! report {
        ($name:expr, $body:expr) => {{
            let m = measure(|| $body);
            black_box(m.value.unwrap());
            if ALLOCATION_COUNTING {
                println!(
                    "{}\t{:.3}\t{}\t{}\t{}",
                    $name,
                    m.elapsed.as_secs_f64() * 1e3,
                    m.allocations,
                    m.allocated_bytes,
                    m.peak_live_bytes
                );
            } else {
                println!(
                    "{}\t{:.3}\tn/a\tn/a\tn/a",
                    $name,
                    m.elapsed.as_secs_f64() * 1e3
                );
            }
        }};
    }

    report!(
        "hall_direct_fixed_mu",
        model.response(&hall_direct).hall(directions, eta, None)
    );
    report!(
        "hall_energy_cut_mu16",
        model.response(&hall_cut).hall(directions, eta, None)
    );
    report!(
        "optical_tensor_simplex_omega16",
        model.response(&optical).optical_tensor(eta)
    );
    report!(
        "qgt_simplex_temperature3",
        model.response(&geometry).quantum_geometry(directions, eta)
    );
    report!(
        "intrinsic_energy_cut_2d_mu16",
        model.response(&intrinsic).intrinsic_hall(directions3)
    );
    report!("energies_18sta_9x9", model.energies(on(&mesh).parallel()));
    report!(
        "eigenpairs_18sta_9x9",
        model.eigenpairs(on(&mesh).parallel())
    );

    for (name, integration) in [
        ("optical_tensor_simplex_mu16", Integration::Simplex),
        ("optical_tensor_direct_mu16", Integration::Direct),
    ] {
        let params = Parameters {
            conditions: Conditions {
                t_kelvin: Sampling::Fixed(150.0),
                mu_ev: Sampling::Values(Array1::linspace(2.5, 4.5, 16)),
                omega_ev: Sampling::Fixed(7.5),
            },
            kmesh,
            integration,
        };
        model.response(&params).optical_tensor(eta).unwrap();
        report!(name, model.response(&params).optical_tensor(eta));
    }

    model
        .response(&intrinsic)
        .extrinsic_hall(directions3, eta, None, FieldSymmetry::Ordered)
        .unwrap();
    report!(
        "extrinsic_energy_cut_2d_mu16",
        model
            .response(&intrinsic)
            .extrinsic_hall(directions3, eta, None, FieldSymmetry::Ordered)
    );
}
