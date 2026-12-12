# Rustb: response, Bloch and DOS follow-up to 0.8.0

**A** = `a4a5b7a6b34f4bdcdec91da48cc09d879d257654` (0.8.0 source),
**B** = `0c8bcd52d2cf0faaa6a64a6b941fdca2cd8196c6` (12 local changes).
This is a new comparison, **not** a continuation of the ratio column in the
[earlier baseline](RESPONSE_BASELINE.md). Both builds use B's
[timing](bench_main.rs) and [allocation](bench_memory.rs) drivers and the same lock.

**The biggest gains are in repeated work.** At 18 states and 16 chemical
potentials, the 2D extrinsic cut fell from 187.1 to 49.3 ms on one worker
and from 53.4 to 16.3 ms on four. The Simplex optical tensor took 60.3 → 27.0
and 59.1 → 24.8 ms. Narrow DOS sped up 2.54× and 1.33×, respectively.

Of 57 primary cases, 56 had a lower median on one worker and 53 on four.
Only 29 separated in the faster direction across **all** process medians at
**both** settings. The five slower case/worker combinations all overlap:
Direct Hall μ16 at both settings, plus fixed Direct Hall, spin-Z Direct
extrinsic and the independent surface control on four. Do not infer a general
speedup for single-k diagonalization, Direct Hall or all types of scan.

## End-to-end wall time

**Microseconds per call**, A → B. Ratios are A/B at the **same** worker count;
above 1 means faster. Each value is the median of four independent process
medians. An asterisk marks overlapping A and B ranges of process medians;
these ranges are descriptive, not confidence intervals. Keep the small
changes in perspective: this is one shared WSL VM, not a throughput guarantee.

### Response and DOS

The last 23 IDs omit the common `response_paths/` prefix.

| Criterion ID | 1 worker (µs) | A/B | 4 workers (µs) | A/B |
| --- | ---: | ---: | ---: | ---: |
| `hall_conductivity/small_21x21` | 1,115.3 → 1,053.7 | 1.059\* | 544.71 → 529.97 | 1.028\* |
| `dos/small_31x31` | 3,319.0 → 1,304.2 | 2.545 | 1,583.2 → 1,192.0 | 1.328 |
| `dos/small_31x31_wide` | 5,630.6 → 4,719.8 | 1.193 | 2,237.2 → 2,193.5 | 1.020\* |
| `ahc_ec_2d/nk/31` | 4,325.8 → 3,650.3 | 1.185 | 2,121.4 → 1,710.7 | 1.240 |
| `intrinsic_ec_2d/nk/21` | 2,926.4 → 2,417.5 | 1.211 | 1,507.2 → 1,180.6 | 1.277 |
| `hall_direct_18/fixed_mu` | 6,251.8 → 6,181.9 | 1.011\* | 2,355.6 → 2,364.8 | 0.996\* |
| `hall_direct_18/mu16` | 6,336.9 → 6,364.1 | 0.996\* | 2,528.9 → 2,558.8 | 0.988\* |
| `hall_energy_cut_18/fixed_mu` | 15,067.6 → 12,870.6 | 1.171 | 6,187.1 → 5,880.1 | 1.052 |
| `hall_energy_cut_18/mu16` | 144,658.2 → 100,402.1 | 1.441 | 42,980.0 → 31,802.7 | 1.351 |
| `optical_simplex_component_18/omega16` | 7,589.6 → 7,278.9 | 1.043\* | 5,219.9 → 5,084.1 | 1.027\* |
| `optical_simplex_tensor_18/omega16` | 14,572.2 → 13,908.6 | 1.048\* | 12,829.1 → 11,614.1 | 1.105\* |
| `optical_direct_tensor_18/omega16` | 6,334.9 → 5,644.3 | 1.122 | 4,190.1 → 3,308.9 | 1.266 |
| `optical_direct_tensor_18/mu16` | 15,029.2 → 7,595.4 | 1.979 | 6,534.8 → 3,916.1 | 1.669 |
| `optical_direct_tensor_18/temperature6` | 8,172.4 → 5,679.8 | 1.439 | 4,403.5 → 3,668.1 | 1.200 |
| `optical_direct_tensor_18/fixed` | 5,458.9 → 4,693.5 | 1.163 | 3,173.2 → 2,326.3 | 1.364 |
| `optical_simplex_tensor_18/mu16` | 60,319.7 → 27,004.1 | 2.234 | 59,109.0 → 24,775.8 | 2.386 |
| `optical_simplex_tensor_18/temperature6` | 25,441.4 → 14,827.1 | 1.716 | 24,207.3 → 12,743.6 | 1.900 |
| `optical_simplex_tensor_18/fixed` | 9,202.2 → 8,565.0 | 1.074 | 7,168.5 → 6,606.0 | 1.085\* |
| `geometry_simplex_18/temperature3` | 6,093.3 → 5,847.3 | 1.042\* | 3,623.8 → 3,544.1 | 1.022\* |
| `extrinsic_direct_spin4/mu16` | 457.71 → 410.14 | 1.116 | 410.88 → 411.60 | 0.998\* |
| `extrinsic_cut_spin4/temperature3` | 10,337.7 → 3,986.0 | 2.594 | 4,371.8 → 2,356.4 | 1.855 |
| `intrinsic_direct_2/mu16` | 505.41 → 449.15 | 1.125 | 431.10 → 422.63 | 1.020\* |
| `intrinsic_cut_2d_18/mu16` | 151,157.9 → 100,445.0 | 1.505 | 44,401.1 → 29,936.5 | 1.483 |
| `extrinsic_cut_2d_18/mu16` | 187,094.0 → 49,306.1 | 3.795 | 53,385.3 → 16,276.8 | 3.280 |
| `hall_energy_cut_3d_2/mu16` | 4,307.4 → 3,833.4 | 1.124 | 1,970.0 → 1,749.2 | 1.126 |
| `intrinsic_cut_3d_2/mu16` | 7,172.1 → 5,601.1 | 1.280 | 2,954.1 → 2,300.2 | 1.284 |
| `hall_energy_cut_3d_2/thermal_mu16` | 16,321.2 → 15,945.1 | 1.024\* | 5,156.8 → 4,980.2 | 1.035\* |
| `intrinsic_cut_3d_2/thermal_mu16` | 27,902.4 → 20,094.2 | 1.389 | 8,480.2 → 6,175.1 | 1.373 |

Inputs use eV and K. A sampled axis is `Sampling::Values` in the order given;
other axes are `Fixed`. Unless noted, ω=0, the linear direction pair is x,y,
and η=0.05 where applicable. Models and response parameters are built outside
the timed loop. The 18-state fixture is a 3×3 Haldane-type supercell, **not**
the 2-state small model tiled nine times.

- Hall, 18 states: 11² at 150 K, μ=3 or 16 points in [2.5,4.5].
  Optical tensors and the Simplex xy component: 9². The 16-frequency sweep
  covers [4,12] with μ=3 at 150 K. At fixed ω=7.5, scan the same 16 μ at
  150 K, scan T=[300,0,1e−8,150,0,4] at μ=3, or fix T=0 and μ=3.
- Geometry: 18 states, 9², μ=3, T=[0,100,300]. 2D 18-state nonlinear cuts:
  9², 150 K, 16 μ in [2.5,4.5], directions x,y,x+y in current-first order;
  ordered charge response for the extrinsic cut. The 4-state spin-Z extrinsic
  cases use symmetrized fields, 9², the same directions, 16 μ in [0.5,2] at
  300 K (Direct) or μ=1.2 and the geometry temperatures (cut).
- The distinct 2-state Haldane model uses 31²/51 μ for the Hall cut and
  21²/31 μ for the intrinsic cut, both at 0 K over [−3,3]; Direct intrinsic
  uses 11²/16 μ at 150 K over [−2.5,2.5]. Intrinsic directions are x,x,y.
  The 3D 2-state model uses 8³ at 0 K or 3×4×3 at 450 K, 16 μ in [0.6,3],
  Hall x,y or intrinsic z,x,y. Intrinsic has no η parameter.
- Small (2-state staggered honeycomb) Hall: Direct, 21², μ=T=0, η=0.001.
  DOS: small 31², 500 bins in [−3,3], σ=0.01 or 1 (wide). Both grids and
  diagonalization are in the timed call. Wide DOS still uses changed code.

### Bloch, solvers, point observables and independent control

| Criterion ID | 1 worker (µs) | A/B | 4 workers (µs) | A/B |
| --- | ---: | ---: | ---: | ---: |
| `gen_ham/Lattice/small(2orb)` | 0.526 → 0.504 | 1.043 | 0.548 → 0.526 | 1.042\* |
| `gen_ham/Atom/small(2orb)` | 0.614 → 0.583 | 1.054 | 0.663 → 0.594 | 1.117\* |
| `gen_ham/Lattice/medium(18orb)` | 2.442 → 1.783 | 1.369 | 2.494 → 1.806 | 1.381 |
| `gen_ham/Atom/medium(18orb)` | 2.930 → 2.226 | 1.316 | 3.058 → 2.292 | 1.334 |
| `gen_ham/Lattice/large(50orb)` | 12.728 → 8.789 | 1.448 | 13.519 → 9.178 | 1.473 |
| `gen_ham/Atom/large(50orb)` | 15.02 → 11.40 | 1.318 | 16.00 → 11.16 | 1.434 |
| `gen_ham/Lattice/spinful(4sta)` | 0.655 → 0.637 | 1.028\* | 0.726 → 0.618 | 1.174 |
| `gen_ham/Atom/spinful(4sta)` | 0.769 → 0.722 | 1.065 | 0.828 → 0.713 | 1.161 |
| `gen_v/Atom_gauge/small(2orb)` | 1.416 → 1.310 | 1.081 | 1.454 → 1.379 | 1.054\* |
| `gen_v/Lattice_gauge/small(2orb)` | 1.114 → 1.073 | 1.038\* | 1.158 → 1.106 | 1.047\* |
| `gen_v/Atom_gauge/medium(18orb)` | 6.918 → 5.936 | 1.165 | 7.097 → 6.210 | 1.143 |
| `gen_v/Lattice_gauge/medium(18orb)` | 5.406 → 4.485 | 1.205 | 5.366 → 4.638 | 1.157 |
| `gen_v/Atom_gauge/large(50orb)` | 36.92 → 31.43 | 1.175 | 37.91 → 32.97 | 1.150 |
| `gen_v/Lattice_gauge/large(50orb)` | 28.44 → 22.65 | 1.256 | 28.24 → 22.95 | 1.231 |
| `gen_v/Atom_gauge/spinful(4sta)` | 1.718 → 1.618 | 1.062\* | 1.786 → 1.683 | 1.061 |
| `gen_v/Lattice_gauge/spinful(4sta)` | 1.337 → 1.309 | 1.022\* | 1.392 → 1.295 | 1.075 |
| `solve_onek/eigh/small(2orb)` | 1.362 → 1.319 | 1.033\* | 1.411 → 1.342 | 1.052\* |
| `solve_onek/eigh/medium(18orb)` | 41.36 → 40.87 | 1.012\* | 43.34 → 41.38 | 1.047\* |
| `solve_onek/eigh/spinful(4sta)` | 2.057 → 1.962 | 1.049\* | 2.176 → 1.975 | 1.102\* |
| `solve_band_all_parallel/small_101x101` | 1,679.2 → 1,120.3 | 1.499 | 1,853.4 → 1,793.2 | 1.034\* |
| `solve_band_all_parallel/medium_18sta_9x9_energies` | 1,207.8 → 1,116.3 | 1.082 | 1,172.2 → 1,167.2 | 1.004\* |
| `solve_band_all_parallel/medium_18sta_9x9_eigenpairs` | 3,555.8 → 3,416.6 | 1.041\* | 1,418.7 → 1,407.6 | 1.008\* |
| `gen_v_projected_batch/Atom/medium(18sta)` | 2,829.9 → 2,188.3 | 1.293 | 3,001.4 → 2,188.2 | 1.372 |
| `gen_v_projected_batch/Lattice/medium(18sta)` | 2,055.0 → 1,387.5 | 1.481 | 2,170.8 → 1,433.5 | 1.514 |
| `gen_v_projected_batch/Atom/spinful(4sta)` | 245.42 → 202.10 | 1.214 | 253.39 → 205.66 | 1.232 |
| `occupied_berry_curvature_at/scalar/small(2orb)` | 3.009 → 2.805 | 1.073 | 2.966 → 2.852 | 1.040\* |
| `occupied_berry_curvature_at/scalar/spinful(4sta)` | 4.057 → 3.816 | 1.063\* | 4.047 → 4.011 | 1.009\* |
| `occupied_berry_curvature_at/spin_z/spinful(4sta)` | 4.405 → 4.262 | 1.033\* | 4.476 → 4.213 | 1.062 |
| `surfgreen/surf_green_one` | 8.778 → 8.621 | 1.018\* | 8.674 → 8.815 | 0.984\* |

Point queries use k=(0.3,0.5); 4 states include spin, 50 are a 5×5 supercell
of small. Occupied Berry: xy, T=μ=ω=0, η=0.001, scalar or spin Z. The old
`small_101x101` ID actually uses **51²**. Both medium solves use 9².
Projected velocities use 512 2D k-points `(0.0137 i + 0.21 d).fract()` and x,y;
the API call is serial even with a four-worker pool. SurfGreen is the
independent control (small, direction 1, η=0.01, k=0.3, E=0; setup excluded).

**Separate dense control.** Parallel 1D energies, 128 states, 257 translations,
128 k-points at i/128. Same order and binaries, 10 samples per process, not
part of the 57. Median wall times in **ms**:

| Energy evaluation | 1 worker | A/B | 4 workers | A/B |
|---|---:|---:|---:|---:|
| Batched | 202.96 → 201.78 | 1.006\* | 66.68 → 65.47 | 1.019\* |
| Parallel loop over single k | 1,108.05 → 959.37 | 1.155 | 426.44 → 388.78 | 1.097\* |

The batch was already much faster on A. Each route separately matched
bitwise across versions in the point probe. Comparing the *two routes* at a
fixed version is different: maximum absolute difference 4.55e−13, normalized
9.77e−14 or less, over 16,384 energies. Do not infer bitwise interchangeability.

## Separate fixed-work measurements

CPU / wall are **ms per call**. Each side shows the median over four processes
of mean times for the stated loop count. CPU sums Linux per-task `schedstat`
execution deltas; wall includes reading those counters. Coarse updates and
scheduling can distort short samples. Probe setup, checks and printing are
outside the clock unless noted; conversion of results to vectors is inside
where used. These are independent runs, **not** CPU times inferred from Criterion.

| Probe | Calls | t1 CPU | t1 wall | t4 CPU | t4 wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dos` | 105 | 3.441 → 1.300 (2.646×) | 3.599 → 1.374 (2.619×) | 5.201 → 3.148 (1.652×) | 1.653 → 1.146 (1.442×) |
| `wide` | 105 | 5.634 → 4.600 (1.225×) | 5.894 → 4.827 (1.221×) | 7.485 → 6.925 (1.081×) | 2.258 → 2.164 (1.044×) |
| `control` | 72 | 6.746 → 6.108 (1.104×) | 7.057 → 6.383 (1.106×) | 8.668 → 8.581 (1.010×) | 2.579 → 2.560 (1.008×) |
| `ec0` | 66 | 8.013 → 7.071 (1.133×) | 8.382 → 7.454 (1.124×) | 10.286 → 9.535 (1.079×) | 3.988 → 3.830 (1.041×) |
| `ec1` | 42 | 15.278 → 12.849 (1.189×) | 15.982 → 13.608 (1.174×) | 18.320 → 15.905 (1.152×) | 6.586 → 5.945 (1.108×) |
| `ec16` | 3 | 139.945 → 96.499 (1.450×) | 146.398 → 101.979 (1.436×) | 152.870 → 108.664 (1.407×) | 44.217 → 31.867 (1.388×) |
| `int16` | 3 | 144.014 → 96.294 (1.496×) | 150.647 → 100.747 (1.495×) | 158.199 → 102.732 (1.540×) | 45.328 → 29.832 (1.519×) |
| `ec3d` | 54 | 4.511 → 4.146 (1.088×) | 4.721 → 4.367 (1.081×) | 6.158 → 5.639 (1.092×) | 2.212 → 1.904 (1.162×) |
| `int3d` | 54 | 7.437 → 5.913 (1.258×) | 7.781 → 6.250 (1.245×) | 9.389 → 7.427 (1.264×) | 3.324 → 2.465 (1.348×) |
| `ec3t` | 6 | 15.557 → 15.422 (1.009×) | 16.275 → 16.301 (0.998×) | 17.916 → 17.224 (1.040×) | 5.258 → 4.993 (1.053×) |
| `int3t` | 6 | 26.601 → 19.926 (1.335×) | 27.827 → 21.000 (1.325×) | 29.646 → 21.107 (1.405×) | 8.447 → 6.062 (1.393×) |
| `qgt` | 84 | 6.067 → 5.874 (1.033×) | 6.347 → 6.126 (1.036×) | 8.023 → 7.401 (1.084×) | 3.908 → 3.493 (1.119×) |
| `dipole` | 48 | 10.891 → 4.084 (2.667×) | 11.395 → 4.261 (2.674×) | 12.880 → 6.100 (2.111×) | 4.245 → 2.306 (1.841×) |
| `opt` | 45 | 6.330 → 5.732 (1.104×) | 6.620 → 5.975 (1.108×) | 10.350 → 9.169 (1.129×) | 4.290 → 3.264 (1.314×) |
| `optq` | 45 | 15.292 → 14.017 (1.091×) | 15.897 → 14.677 (1.083×) | 17.616 → 15.844 (1.112×) | 14.072 → 12.340 (1.140×) |
| `opt4z` | 66 | 5.748 → 4.876 (1.179×) | 5.978 → 5.102 (1.172×) | 8.710 → 7.492 (1.163×) | 4.019 → 2.940 (1.367×) |
| `opt16z` | 66 | 6.393 → 5.288 (1.209×) | 6.692 → 5.519 (1.213×) | 10.041 → 8.904 (1.128×) | 4.213 → 3.196 (1.318×) |
| `opt4` | 66 | 5.749 → 4.776 (1.204×) | 5.979 → 4.998 (1.196×) | 8.695 → 7.657 (1.136×) | 3.967 → 3.001 (1.322×) |
| `opdmu` | 9 | 14.986 → 7.630 (1.964×) | 15.584 → 7.953 (1.959×) | 18.816 → 11.226 (1.676×) | 6.735 → 3.853 (1.748×) |
| `opdt` | 18 | 8.161 → 5.548 (1.471×) | 8.513 → 5.768 (1.476×) | 11.088 → 10.008 (1.108×) | 4.531 → 3.757 (1.206×) |
| `opdfixed` | 36 | 5.526 → 4.535 (1.219×) | 5.779 → 4.737 (1.220×) | 7.195 → 6.431 (1.119×) | 3.196 → 2.403 (1.330×) |
| `opqmu` | 9 | 60.380 → 26.618 (2.268×) | 62.647 → 27.374 (2.289×) | 64.827 → 28.564 (2.270×) | 63.182 → 25.843 (2.445×) |
| `opqt` | 18 | 26.449 → 14.376 (1.840×) | 27.791 → 14.798 (1.878×) | 28.264 → 16.209 (1.744×) | 25.011 → 12.575 (1.989×) |
| `opqfixed` | 36 | 10.071 → 8.386 (1.201×) | 10.544 → 8.658 (1.218×) | 11.652 → 10.143 (1.149×) | 8.075 → 6.354 (1.271×) |
| `geod` | 36 | 4.730 → 4.473 (1.057×) | 4.918 → 4.668 (1.054×) | 6.496 → 6.381 (1.018×) | 2.091 → 2.035 (1.028×) |
| `geoq` | 36 | 6.130 → 5.689 (1.078×) | 6.381 → 5.921 (1.078×) | 7.672 → 7.608 (1.008×) | 3.687 → 3.629 (1.016×) |
| `energies` | 300 | 2.048 → 1.118 (1.832×) | 2.136 → 1.176 (1.816×) | 6.000 → 5.655 (1.061×) | 1.890 → 1.839 (1.028×) |
| `bands` | 450 | 0.257 → 0.234 (1.098×) | 0.271 → 0.242 (1.122×) | 0.261 → 0.226 (1.157×) | 0.285 → 0.251 (1.135×) |
| `eigen` | 240 | 0.802 → 0.779 (1.029×) | 0.815 → 0.807 (1.009×) | 0.789 → 0.795 (0.993×) | 0.823 → 0.819 (1.005×) |
| `vatom` | 750 | 1.625 → 0.637 (2.551×) | 1.702 → 0.664 (2.564×) | 1.683 → 0.630 (2.673×) | 1.762 → 0.658 (2.678×) |
| `vlat` | 750 | 1.468 → 0.459 (3.201×) | 1.540 → 0.476 (3.235×) | 1.524 → 0.452 (3.374×) | 1.596 → 0.471 (3.392×) |
| `extdir` | 600 | 0.560 → 0.482 (1.161×) | 0.585 → 0.505 (1.159×) | 1.195 → 1.111 (1.076×) | 0.472 → 0.442 (1.069×) |
| `intdir` | 300 | 8.452 → 8.368 (1.010×) | 8.931 → 8.753 (1.020×) | 10.844 → 10.660 (1.017×) | 3.175 → 3.139 (1.011×) |

| Probe | Calls | t1 CPU | t1 wall | t4 CPU | t4 wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hatom` | 40000 | 0.00746 → 0.00603 (1.238×) | 0.00795 → 0.00641 (1.240×) | 0.00779 → 0.00610 (1.277×) | 0.00815 → 0.00654 (1.246×) |
| `hlat` | 40000 | 0.00502 → 0.00478 (1.051×) | 0.00518 → 0.00493 (1.051×) | 0.00502 → 0.00478 (1.050×) | 0.00531 → 0.00501 (1.060×) |

The 18-state Hall probes are `ec0` (9², 0 K, 16 μ), `ec1` (11², 150 K, μ=3),
`ec16` (11², 150 K, 16 μ) and `control` (same as `ec16`, but Direct).
`intdir` uses **18** states at 11² with the 150 K Hall μ series and x,y,x+y.
`opt4z`, `opt16z`, `opt4` use Direct at 0,0,150 K respectively,
4/16/4 frequencies in [4,12]. `geod`/`geoq` scan μ=[4,2,3,3,2.5,2.5,1.3]
at 0 K. `bands`/`eigen` are serial 18-state solves on **18 reversed, strided
points**, not 9². `v*` uses those points with four reversed directions
(including a zero row); `h*` uses the 4-state model at the same points.

### Boundary and negative controls

- The independent `med_hot16` ordered extrinsic probe confirms lower CPU
  **and** wall cost: 3.94× / 3.95× on one worker and 3.54× / 3.26× on four.
  At 0 K the wall ratios shrink to 1.16× / 1.10×. In the main fixed work,
  thermal 3D Hall wall time on one worker and the strided eigenpair CPU
  time with a four-worker pool were slightly worse (0.998× and 0.993×).
- Repeated cuts are input sensitive. At 260 K, sixteen identical μ on 13²
  with 2 states gave 6.54× / 3.81× wall speedups; sixteen regularly spaced
  μ gave just 1.04× / 1.08×. The 3-state 3D stress test at 1e−20 K, η=0,
  gave 4.95× / 3.92×. Many rounded node positions coincide in that case.
- In the prebuilt-grid DOS controls, **four-worker regressions** include
  7²/513 bins at σ=0.001 (0.266 → 0.310 ms, 0.858×), 31²/256 bins at σ=1
  (0.959×), and 18-state 9²/501 bins at σ=2 (0.987×). Process ranges overlap
  in all three. For the 7² case, B on one worker needed only 0.041 ms.
- A longer, post-hoc four-worker run (eight processes per side) still favored
  A at 7²/513 bins (0.913×). A new case, 7²/256 bins at σ=1, also favored A
  (0.904×). Both blocks agreed on direction, though ranges overlap. The other
  two original slow cases moved to 1.012× and 1.026×; those small differences
  are not robust. The rerun is separate and does not replace the first data.
- Strided, non-Cartesian projected velocities on 18 states/512 points
  (`m_a2`) took 12.206 → 2.262 ms with one worker. This is not the same
  input as the contiguous Cartesian benchmark and does not isolate gauge cost.

The full CPU/wall round tables and definitions for the 56 additional cases
are in the local evidence appendix. Neither repeated chemical potentials nor
narrow Gaussian peaks represent a worst-case guarantee.

### Choosing a worker count

A separate, exploratory sweep repeated 13 fixed workloads on 1/2/4/8 Rayon
workers with single-threaded BLAS. The **B** wall times below are ms per call,
not ratios or replacements for the primary runs.

| Probe | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| 2-state 51² parallel energies | 1.180 | 1.240 | 1.776 | 2.212 |
| 2-state 31² DOS, σ=0.01 | 1.410 | 1.060 | 1.152 | 1.491 |
| 18-state Hall cut, 16 μ | 102.609 | 57.619 | 31.617 | 22.119 |
| 18-state 2D intrinsic cut, 16 μ | 98.761 | 53.321 | 30.138 | 21.080 |
| 18-state Simplex optical tensor, 16 μ | 27.869 | 26.016 | 25.063 | 26.215 |

For these small solves try one worker first. The larger cuts benefited from
more workers, but not for free: the 18-state Hall cut used 97.4 → 131.2 ms
of CPU from one to eight. At eight, B had **higher wall medians** than A in
Direct Hall μ16 (0.966×) and thermal 3D Hall (0.943×); process ranges overlap
in both cases. Most of the Simplex optical μ16 speedup comes from the version
change, not from adding workers. Tune on the target machine.

## Independent allocation measurement

One worker, warmed-up 18-state 9², four processes per side. Rust counting
allocator: calls, cumulative requested bytes and peak live bytes relative to
start. These are **not** RSS or all native-library allocations. The three
counts were constant within each side. Do not compare allocator run time to
Criterion. In particular, these Hall grids are not 11²; the Hall cut uses 0 K.

| Path | Calls | Requested B | Peak live B |
| --- | ---: | ---: | ---: |
| `hall_direct_fixed_mu` | 1,719 → 1,394 | 5,605,832 → 4,345,832 | 76,688 → 66,320 |
| `hall_energy_cut_mu16` | 3,118 → 1,691 | 8,355,473 → 5,266,435 | 930,784 → 925,552 |
| `optical_tensor_simplex_omega16` | 2,951 → 1,437 | 9,308,097 → 4,426,243 | 1,352,128 → 1,321,104 |
| `qgt_simplex_temperature3` | 3,077 → 1,650 | 8,330,905 → 5,241,867 | 930,688 → 925,456 |
| `intrinsic_energy_cut_2d_mu16` | 5,266 → 2,476 | 13,853,577 → 7,885,979 | 1,810,944 → 1,800,512 |
| `energies_18sta_9x9` | 412 → 8 | 1,678,376 → 451,624 | 446,832 → 441,488 |
| `eigenpairs_18sta_9x9` | 413 → 251 | 2,120,312 → 1,677,080 | 866,720 → 861,536 |
| `optical_tensor_simplex_mu16` | 3,439 → 1,439 | 9,651,393 → 4,435,267 | 1,351,672 → 1,321,296 |
| `optical_tensor_direct_mu16` | 1,818 → 1,325 | 6,564,560 → 4,384,176 | 1,350,848 → 1,321,296 |
| `extrinsic_energy_cut_2d_mu16` | 5,590 → 2,500 | 13,013,769 → 7,884,827 | 1,810,944 → 1,800,512 |

Reusing ZHEEV scratch for energy-only batches does not remove the independent
work needed for eigenvectors. Extra per-fold row buffers can **increase** local
scratch, and expanding duplicate Hall cuts needs a temporary vector; lower
cumulative allocations are not a general peak-memory bound.

## What changed and what was checked

- Column-major packing preserves the logical upper triangle for Lattice
  energies and lower triangle for Atom eigenpairs. Scratch belongs to a
  serial k range, never the whole pool. Ket coefficients remain rows.
  Atom velocity still adds the centre correction using the untransformed H
  before applying the grouped phase product. Spin-major centres are independent.
- Optical μ/T scans reuse transitions within blocks of up to 16 samples
  (Direct) or 32 (Simplex); Simplex also shares interpolation within a block.
  The small-gap midpoint rule still applies even to equal occupations. Tracking reuses overlap and permutation storage;
  accumulated overlap order and tie precedence are unchanged. A separate
  cyclic-DFT microbenchmark on 18 states/9² took 1,533 → 869 µs, excluding
  input cloning and response payload permutation. It is not an end-to-end ratio.
- EnergyCut retains both tetrahedron decompositions. Nonlinear thermal
  surfaces skip nodes outside the rounded cut interval. Hall restores all
  72 weighted columns per thermal μ after reusing adjacent cut positions
  equal in **bits**, not to a tolerance; +0 and −0 remain distinct.
- Gaussian tiles preserve the logical band order and skip only terms whose
  unscaled exponential rounds to zero. A nominal chunk size below 16 or a
  potential subtraction overflow selects the bin-wise path for the entire
  call. A short final remainder alone does not.

OpenBLAS and sequential MKL release tests each passed **1,057**, failed **0**,
ignored **14** and **15** respectively, including integration and doc tests.
Both passed the simplex minimum-gap corner exclusion and optical midpoint
regressions. Stable formatting, 1.90 release all-target check and stable
Clippy `-D clippy::correctness` passed;
other warnings remain. The first offline Clippy invocation missed the sparse
index; passing `--config` after `clippy` fixed resolution without changing
inputs. Only the MKL test command preloaded the LP64, sequential and core
libraries (oneAPI 2026.1). No MKL performance inference.

Before timing, 13 cross-build probes compared 727 output rows / **444,156**
finite scalar values per build and worker setting. These include duplicates,
real and imaginary parts and a variety of strides. Serial A and B matched
bitwise after decimal round-trip (17 places after the decimal, signed zeros
included). Against serial A, the maximum four-worker
`abs(a-b)/max(1,abs(a),abs(b))` was **4.934e−15 or less** on both builds,
below the preset 1e−11. There were 1,644 / 1,640 differing scalars in A / B.
The largest absolute difference was **4096** in both, two ulps near 1.821e19
in an extreme intrinsic case; the 35-case primary probe alone had 4.578e−5
or less. Parallel reductions are not bitwise reproducibility guarantees.
Maximum 9² complex eigenpair residual entry was 8.09e−15; Gram error 4.00e−15.
An additional projected velocity/H stream concatenated serial and explicitly
parallel calls for 40 input combinations. The four build/worker combinations
had identical digests; a separate replay also matched every serial block
byte for byte to its parallel counterpart. The raw streams were not retained:
43,024,384 little-endian doubles per stream, SHA-256
`58d500e8fab86f3a170eb53251c148c730277bbf966eac5da1289340acea1bab`.
The point probe unwrapped all three occupied Berry results (Criterion times
the `Result` itself). After the primary runs, 49 more rows (1,923 scalars)
including Haldane cuts, SurfGreen and a 1D optical dimer were identical in
serial; both four-worker maxima (absolute and scaled) were below 4.17e−17.
The dimer has unit intracell hopping, centres 0 and ½, and lattice a=±2.
Direct, 13 k-points, η=0.12 eV gave `−i Δf z / [2(4−z²)]`, `z=ω+iη`,
`Δf=f(−1)−f(+1)` (division by |a| included, e²/ℏ omitted), within 1e−12 for
reversed μ, ω and T scans of 1, 2, 15, 16, 17, 33 and 65 samples. Reversing
one projection negated the response. In 1D tensor and component share a route;
this tests the product, not the absolute sign of one velocity.
An independent stream covering the three exact Cartesian projected
bench inputs also matched across settings (2,039,808 doubles per stream).

**Limits.** These are implementation comparisons, not convergence checks.
The 1e−12 eV near-flat-edge test can still omit a segment; an exactly
coincident shared edge can be counted twice. For a flat band exactly at μ,
zero-temperature Hall counts full occupancy in EnergyCut but half in Direct.
Partial/full quadrature switching need not be continuous. Interpolating absolute energies near the intrinsic
1e−10 eV gap cutoff is cancellation-sensitive, particularly for folded bands.
The benchmark does not settle the zero-broadening degenerate-band limit.
At extreme σ an unscaled Gaussian may underflow before peak normalization.

## Generated code on the measured binaries

Static `nm -SC` / `objdump -Cd` evidence, **not** instruction counts at runtime
or causal attribution (no working WSL perf events).

- The DOS calculation is in Rayon consumers, not just the wrapper. A's
  `403d96 → 357830 → 3f0b00` reaches scalar division. B's
  `310011 → 3b9720 → 382b40 → 3c17b0 → 2fb090` reaches YMM subtract,
  divide, multiply and add with **four scalar libm exp calls** for those
  lanes. B also has the scalar fallback at `3d4460`. No vector exp claim.
- In B, `sub_tet_k_quad` calls `berry_quadrature` at `3c8670` (masked and
  unmasked YMM divisions). The main 3D Hall fixture has only one transition
  per band and **bypasses** the unmasked path. A already had masked packed
  division. The 2-point line version `3c9250` uses XMM, the 3-point triangle
  version `3c8d30` XMM plus scalar division. `optical_spectrum` at `3c9b30`
  has two YMM, two XMM and 14 scalar divide instructions. This is not evidence
  of four-way parallelism across μ or T samples.
- `add_overlaps` mixes XMM and scalar multiplies, not a four-wide guarantee.
  The `checked_velocity_product_into` range checks use packed comparisons;
  that does not prove packed complex multiplication. Both gauge helpers have
  packed multiplies. `EigvalshWorkspace::solve_packed` contains ZHEEV calls
  for the workspace query and solve, not a new eigensolver.

## Reproduction and provenance

WSL x86-64, i9-11900K, eight visible vCPUs, AVX2/AVX-512, Rust 1.90.0
(LLVM 20.1.8), OpenBLAS 0.3.20 pthread, Criterion 0.5.1. SHA-256:

| Input or measured executable | Digest |
|---|---|
| Both locks | `9b74e54c26137585f0cff2b78b5f191fec9002b0b24d385fb7734cd0cb1dfdaa` |
| A → B patch, src and benches | `84b47ce6a3246acf68e73689c30f6fc54810584392d2014c6a9605418c2b629d` |
| A timing | `1edc2da78324d0d1ed6f6e29802a456183b101b8f3630e4ff410c1510a6f41c9` |
| B timing | `edebe4ed9a514c000b9167002a26f67078acf8a58792066a72522c26fc72c9d6` |
| A allocation | `7a2476adf40148ac17fd17582bae054079ebc18a90725e88c644b89218be4004` |
| B allocation | `d7a5165324f827b65b4ba3e1d87d0b1c8e2594ed64b44cf0ee2d7b13234edd31` |
| Raw evidence index (`raw-index.sha256`) | `8c57f1b88b0ede3eef2e88ccd1ef5db0984904eb5bdb63cb0319b95169d9b3c3` |

A's `git.log` describes the host checkout at build time, **not** the isolated
sources. The source hashes and Git blob checks in `verified-bind.log` identify
A's library and the common B drivers. Use the measured lock, not an arbitrary
new resolution. Fresh builds can differ in paths, metadata and code placement.
From the Git root, with Rust, LLD, system OpenBLAS and dependencies cached,
set `EVIDENCE_ROOT` to the absolute unpacked root if not using the original
local files:

```bash
set -euo pipefail
unset LD_PRELOAD CARGO_RESOLVER_LOCKFILE_PATH
w=$(mktemp -d); lock="${EVIDENCE_ROOT:-$PWD}/target/next-perf/A/Cargo.lock"
printf '%s  %s\n' 9b74e54c26137585f0cff2b78b5f191fec9002b0b24d385fb7734cd0cb1dfdaa "$lock" | sha256sum -c -
A=a4a5b7a6b34f4bdcdec91da48cc09d879d257654
B=0c8bcd52d2cf0faaa6a64a6b941fdca2cd8196c6
export RUSTFLAGS='-C link-arg=-fuse-ld=lld -C target-cpu=native'
export CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_PROFILE_BENCH_LTO=false CARGO_PROFILE_BENCH_CODEGEN_UNITS=16
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CARGO_BUILD_JOBS=6
# Use a pre-populated CARGO_HOME with the sparse crates.io index.
export CARGO_INCREMENTAL=0 CARGO_REGISTRIES_CRATES_IO_PROTOCOL=sparse
for v in A B; do
  mkdir -p "$w/$v/Rustb"
  printf '[workspace]\nresolver = "3"\nmembers = ["Rustb"]\n' > "$w/$v/Cargo.toml"
  git archive "${!v}" | tar -x -C "$w/$v/Rustb"
  git archive "$B" benches | tar -x -C "$w/$v/Rustb"
  cp "$lock" "$w/$v/Cargo.lock"
  cargo +1.90.0 --config 'source.crates-io.registry="sparse+https://index.crates.io/"' \
    bench --locked --offline --manifest-path "$w/$v/Rustb/Cargo.toml" \
    --target-dir "$w/$v/target" --features openblas-system,cryspglib \
    --bench bench_main --bench bench_memory --no-run
done
filter='^(gen_ham/|gen_v/|gen_v_projected_batch/|solve_onek/|solve_band_all_parallel/(small_101x101|medium_)|occupied_berry_curvature_at/|hall_conductivity/|dos/|ahc_ec_2d/nk/31$|intrinsic_ec_2d/nk/21$|response_paths/|surfgreen/surf_green_one$)'
for t in 1 4; do
  cpus=2; if [[ $t == 4 ]]; then cpus=2-5; fi
  i=0
  for v in A B B A B A A B; do
    export CRITERION_HOME="$w/run-$t-$((++i))-$v" RAYON_NUM_THREADS=$t
    /usr/bin/time -f '%U %S %e %x' taskset -c "$cpus" \
      "$w/$v/target/release/deps/"bench_main-???????????????? --bench --noplot \
      --warm-up-time 0.25 --measurement-time 0.8 --sample-size 18 \
      --nresamples 4000 "$filter"
  done
done
for v in A B B A B A A B; do
  RAYON_NUM_THREADS=1 taskset -c 2 "$w/$v/target/release/deps/"bench_memory-????????????????
done
```

For each ID take `median.point_estimate` (ns) from each process's fresh
Criterion estimates and divide by 1,000 before aggregating. The 23
`response_paths/` and three `gen_v_projected_batch/` IDs use **20** samples
instead of 18. Slow cases may exceed 0.8 s. The 16 processes supplied 912 case runs / 17,248 samples. Raw sample
times divided by iteration counts reproduce the estimates. Whole-process
CPU/wall (including setup, warmup, variable iterations and analysis) must
not be read as fixed-work ratios: t1 A 79.33/78.77 s, B 72.62/73.12 s; t4 A 141.77/70.85 s, B 149.34/71.78 s.

The local `target/next-perf/response-evidence.tar.gz` contains both source
snapshots, the probes, measured executables, selected rlibs, raw rounds,
assembly extracts, build and test records, `APPENDIX.md` and a file manifest.
It is not part of the crate. Unpack into a **separate empty directory**. From
there, verify with Python 3.10+ (assertions enabled) and GNU coreutils:

```bash
set -euo pipefail
p=target/next-perf
sha256sum --quiet --strict -c "$p/manifest.sha256"
sha256sum --quiet --strict -c "$p/raw-index.sha256"
python3 -I "$p/audit.py"
python3 -I "$p/read-supplement.py"
python3 -I "$p/repeat-check.py"
python3 -I "$p/recheck.py"
# Optional exact assembly text comparison (Ubuntu GNU binutils 2.38):
# LC_ALL=C python3 -I "$p/recheck.py" --disassemble
```

The packaging and Git binding scripts require the original machine. The
historical launch scripts expire at the original deadline. Use the Git-root
recipe above for fresh timings; keep any rerun separate from this data.
