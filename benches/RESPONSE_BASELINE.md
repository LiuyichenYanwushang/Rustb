# Rustb 0.8.0 — response and DOS baseline

For the separate comparison **from** 0.8.0 (`a4a5b7a`) to `0c8bcd5`, see the
[response, Bloch and DOS follow-up](RESPONSE_FOLLOWUP.md). The numbers below
use the earlier baseline and should not be combined with the new ratios.

A is `ac7d80d`; B is the revision introducing this report, including the
periodic-cell and line-intersection fixes. Both use **B's benchmark sources**.
The largest gains here are in multi-μ EnergyCut and multi-frequency optical
calls. The 21² zero-temperature intrinsic cut and 18-state Direct Hall are
close to parity.

## End-to-end wall time

Milliseconds per call, A → B. Ratios are A/B at the **same** worker count,
not parallel scaling. These are short, interleaved local runs on a shared VM,
not performance guarantees. Model construction is outside the timed loops;
DOS includes both grid constructors and diagonalization.

| Case | 1 worker (ms) | A/B | 4 workers (ms) | A/B |
|---|---:|---:|---:|---:|
| DOS 31², 500 bins, σ=0.01 eV | 6.807 → 3.432 | 1.98 | 2.620 → 1.605 | 1.63 |
| DOS 31², 500 bins, σ=1 eV | 7.284 → 5.957 | 1.22 | 2.579 → 2.177 | 1.18 |
| Hall cut 18 states, fixed μ | 23.649 → 15.755 | 1.50 | 7.920 → 6.135 | 1.29 |
| Hall cut 18 states, 16 μ | 301.706 → 148.950 | 2.03 | 82.163 → 42.400 | 1.94 |
| Hall cut 3D, 2 states, 16 μ | 10.931 → 4.630 | 2.36 | 3.677 → 1.955 | 1.88 |
| Intrinsic cut 2D, 18 states, 16 μ | 391.872 → 165.144 | 2.37 | 108.499 → 43.332 | 2.50 |
| Intrinsic cut 3D, 2 states, 16 μ | 10.099 → 7.705 | 1.31 | 3.664 → 2.955 | 1.24 |
| Extrinsic spin cut, 4 states, 3 T | 13.561 → 11.888 | 1.14 | 4.900 → 4.076 | 1.20 |
| Quantum geometry Simplex, 18 states, 3 T | 8.446 → 6.705 | 1.26 | 5.573 → 3.524 | 1.58 |
| Optical Direct tensor, 16 ω | 14.510 → 6.967 | 2.08 | 6.185 → 4.047 | 1.53 |
| Optical Simplex tensor, 16 ω | 21.173 → 15.326 | 1.38 | 18.367 → 12.410 | 1.48 |
| Optical Simplex component, 16 ω | 9.325 → 7.809 | 1.19 | 6.213 → 4.990 | 1.25 |
| Haldane Hall cut 31², 51 μ | 6.199 → 4.867 | 1.27 | 2.531 → 2.150 | 1.18 |
| Haldane intrinsic cut 21², 31 μ | 3.104 → 3.050 | 1.02 | 1.488 → 1.525 | 0.98 |
| Direct Hall 18 states, fixed μ | 6.702 → 6.528 | 1.03 | 2.341 → 2.315 | 1.01 |
| Direct Hall 18 states, 16 μ | 6.913 → 6.834 | 1.01 | 2.499 → 2.504 | 1.00 |

The 18-state Hall cases use 11² at 150 K. Optical (18 states) and 2D
intrinsic (18 states) use 9² at 150 K. Both 3D cases use 8³ at 0 K; the
Haldane cuts also use 0 K. Temperature scans use 9² at 0, 100 and 300 K.
For example, four-worker intrinsic 2D (18 states) process medians in ABBA
order were 109.87, 43.71, 42.95 and 107.13 ms.

### Other workloads (controls)

Microseconds per call, same protocol, separate run. These paths were not
optimization targets. Changes run in **both** directions: the small Direct
Hall case was slower with one worker, and Direct extrinsic was slower in
both configurations. Do not attribute these differences to kernel speedups.
For example, B's two serial small Direct Hall medians were 1,491 and 1,158 µs.

| Case | 1 worker (µs) | 4 workers (µs) |
|---|---:|---:|
| Hamiltonian Atom, 2 orbitals | 0.689 → 0.649 | 0.729 → 0.706 |
| Hamiltonian Atom, 18 | 3.245 → 3.041 | 3.520 → 3.266 |
| Hamiltonian Atom, 50 | 15.476 → 15.165 | 18.338 → 16.265 |
| Hamiltonian Lattice, 18 | 2.509 → 2.473 | 2.730 → 2.550 |
| Velocity Atom, 2 | 1.528 → 1.459 | 1.515 → 1.575 |
| Velocity Atom, 18 | 7.545 → 7.177 | 7.849 → 7.441 |
| Velocity Atom, 50 | 40.140 → 40.099 | 41.435 → 38.666 |
| Velocity Lattice, 18 | 5.866 → 5.308 | 5.566 → 5.664 |
| Projected velocity Atom, 18, batch of 512 | 4022.431 → 3600.808 | 4294.206 → 4027.427 |
| Eigensystem, 18, one k | 45.105 → 42.913 | 48.927 → 45.576 |
| Small bands, 51² (legacy ID `small_101x101`) | 1753.946 → 1759.469 | 1874.736 → 1903.079 |
| Occupied Berry curvature, 2, one k | 3.178 → 3.429 | 3.377 → 3.241 |
| Small Direct Hall, 21² | 1182.480 → 1324.424 | 643.995 → 584.091 |
| Direct extrinsic spin, 4, 16 μ | 495.509 → 538.330 | 424.594 → 465.227 |
| Direct intrinsic, 2, 16 μ | 621.200 → 521.266 | 436.917 → 442.545 |
| Surface Green function, one point | 9.088 → 9.866 | 9.297 → 9.319 |
| Floquet dense16_r9/mixed_o2_n2 | 6305.584 → 5739.003 | 5610.874 → 5518.328 |

## Allocations and trade-offs

Separate [allocation benchmark](bench_memory.rs), one worker, 18 states,
9², one warmed call per process. Both repetitions agreed. The Hall cut is
at **0 K**, not the 150 K timing case. Requested bytes count reallocations
at their full new size. Peak is allocator-observed net growth, **not RSS**.

| Case | Allocations A → B | Requested bytes A → B | Peak bytes (same A, B) |
|---|---:|---:|---:|
| Hall cut, 16 μ | 5678 → 3118 | 8752337 → 8355473 | 930784 |
| Quantum geometry, 3 T | 6482 → 3077 | 8757961 → 8330905 | 930688 |
| Intrinsic cut, 16 μ | 5590 → 5266 | 13200393 → 13853577 | 1810944 |
| Optical Simplex tensor, 16 ω | 2951 → 2951 | 9308097 → 9308097 | 1352128 |
| Direct Hall, fixed μ | 1719 → 1719 | 5605832 → 5605832 | 76688 |

- Intrinsic cuts pack three complex rows and absolute energies per vertex
  for reuse across cuts. The payload grows from 56 to 168 (2D) or 224 (3D)
  bytes per state per active simplex, not per μ. Here total requested bytes
  rose 4.95% despite fewer allocations. Packing can cost more on tiny scans.
- Berry cuts instead interpolate vertex **gaps**. Independent quadrature
  points share a transition row without reordering the band sum. Geometry
  shares interpolation, not occupations, across temperatures or μ.
- Direct optical scans of at least four frequencies reuse occupations per
  k-point and block. Blocks of 2–16 can underfill large pools on short scans.
- DOS skips only unscaled Gaussian terms already rounding to zero at
  |ΔE/σ| ≥ 39. A bound avoids per-term tests for broad peaks but scans the
  bands once more; very few bins or outlying energies may reduce the benefit.

## Numerical and SIMD checks

A separate local cross-build check compared 1,586 finite scalar outputs from
18 public-API cases (including complex parts, 4- and 16-frequency scans,
and 3D cuts at 0 and 450 K). Four processes per build and worker setting ran
in ABBA then BAAB order. All serial outputs matched as printed to 17 decimal
places in scientific notation. Against serial A, both four-worker builds had
maximum `|a-b| / max(1, |a|, |b|)` of 4.94e-15 or less. The largest absolute
difference was 4.58e-5 at magnitude 9.55e10 in intrinsic 2D; Rayon reductions
need not be bitwise identical. This spot check is not a Criterion statistic
or a claim of equivalence at corrected boundaries. Release tests separately
cover single-point periodic axes, spurious near-vertex intersections, large
energy offsets, gap cutoffs, zero weights, strided inputs and repeated samples.
The 2D Fermi-surface cut now rejects intersections outside the edge's energy
interval. It still treats edges with `|ΔE| < 1e-12` eV as degenerate, so a
crossing on an almost flat edge can still be missed.

On this native x86-64 build, `nm -CS` and `objdump -Cd` of `bench_main`
showed masked `vdivpd` on YMM in the four-point `berry_quadrature` called by
`sub_tet_k_quad` (the three-point version uses XMM plus scalar division).
The old general Berry helper already had XMM packed division. Both
`bary_interp_matrix_refs_into` and `eval_berry_complex_at_lam_buf` showed
ZMM `vmulpd`/`vaddpd` in B, versus at most XMM and YMM respectively in A.
The optical multi-frequency helper already had YMM division; Direct now
reuses it. No fast math, architecture-specific intrinsics or new dependency
is required. Instruction selection depends on target and compiler; the
end-to-end ratios include algorithmic changes, not just SIMD.

## Reproduction

WSL x86-64, i9-11900K, eight visible vCPUs, AVX2/AVX-512, rustc 1.90.0
(LLVM 20.1.8), OpenBLAS 0.3.20 pthread. Use the committed manifests and
[benchmark harness](bench_main.rs) from B in both builds. Keep **separate
Cargo target directories**: local packages at identical relative paths can
otherwise reuse an artifact from the other workspace. Independent rebuilds
reproduced both timed executable hashes. Use the same lock in both workspaces
(measured SHA-256 `6c6a279786bbc68e0306926202a49d69860d81824090e58b78b8a7e136f3d8ef`;
the library does not track it, so resolving anew may change dependencies).

From the repository root at B, with LLD and system OpenBLAS installed:

```bash
set -euo pipefail
work=$(mktemp -d)
for v in A B; do
  rev=HEAD; if [[ $v == A ]]; then rev=ac7d80d; fi
  mkdir -p "$work/$v/Rustb"
  printf '[workspace]\nresolver = "3"\nmembers = ["Rustb"]\n' > "$work/$v/Cargo.toml"
  git archive "$rev" | tar -x -C "$work/$v/Rustb"
done
git archive HEAD benches | tar -x -C "$work/A/Rustb"
cargo +1.90.0 generate-lockfile --manifest-path "$work/B/Cargo.toml"
cp "$work/B/Cargo.lock" "$work/A/"
export RUSTFLAGS='-C link-arg=-fuse-ld=lld -C target-cpu=native'
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_PROFILE_BENCH_LTO=false CARGO_PROFILE_BENCH_CODEGEN_UNITS=16
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
main='^(dos/|ahc_ec_2d/nk/31$|intrinsic_ec_2d/nk/21$|response_paths/(hall_energy_cut|intrinsic_cut|extrinsic_cut|geometry_simplex|optical_direct|optical_simplex|hall_direct))'
controls='^(gen_ham/Atom/(small|medium|large)|gen_ham/Lattice/medium|gen_v/Atom_gauge/(small|medium|large)|gen_v/Lattice_gauge/medium|solve_onek/eigh/medium|solve_band_all_parallel/small|gen_v_projected_batch/Atom/medium|occupied_berry_curvature_at/scalar/small|hall_conductivity/|surfgreen/surf_green_one$|response_paths/(extrinsic_direct|intrinsic_direct)|floquet_effective/dense16_r9/mixed_o2_n2$)'
for v in A B; do
  cargo +1.90.0 bench --locked --manifest-path "$work/$v/Rustb/Cargo.toml" \
    --target-dir "$work/$v/target" --features openblas-system,cryspglib \
    --bench bench_main --bench bench_memory --no-run
done
for group in main controls; do
  for t in 1 4; do
    export RAYON_NUM_THREADS=$t
    cpus=2; if [[ $t == 4 ]]; then cpus=2-5; fi
    i=0
    for v in A B B A; do
      i=$((i+1))
      export CRITERION_HOME="$work/$group-$t-$i-$v"
      bins="$work/$v/target/release/deps"
      taskset -c "$cpus" "$bins"/bench_main-???????????????? --bench --noplot \
        --warm-up-time 0.12 --measurement-time 0.32 --sample-size 15 \
        --nresamples 1500 "${!group}"
    done
  done
done
for v in A B B A; do
  RAYON_NUM_THREADS=1 taskset -c 2 "$work/$v/target/release/deps"/bench_memory-????????????????
done
```

For each ID, take `median.point_estimate` in each Criterion `new/estimates.json`
(ns per iteration), then the median of the two process medians per version.
Compute ratios before rounding. Response, projected-velocity and Floquet
groups set 20 samples instead of 15; slow cases can exceed the time budget.
Use longer runs on a quiet machine before acting on small differences.
