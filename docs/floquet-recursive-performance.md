# Electronic Floquet performance: current probe and historical measurements

**Current implementation.** `Model::floquet_effective_model` and its
`CollinearModel` counterpart use the finite-order Bernoulli recurrence; there
is no separate low-order production solver. With MKL or OpenBLAS, when the
transformed harmonic volume fits its budget, the sweep uses three sequential
parallel stages:
(slice, harmonic) transforms, independent k-point ranges, and (request, slice)
inverse transforms. Otherwise it falls back to disjoint slice ranges or streams
one slice at a time with parallel k-point ranges. These stages do not nest
Rayon regions. The inverse along the last physical axis can still run in
parallel across independent columns. Consecutive positive orders at fixed input
cutoff can share one highest-order recurrence; different cutoffs can share
compatible forward FFTs, not the recurrence coefficients. Measure your own grid,
order, `harmonic_max` and worker counts; this schedule is not always faster.
See [Measure the current implementation](#measure-the-current-implementation).

## Withdrawn Sr comparison (2026-12-03 audit)

The previously reported 129.7 s specialized versus 99.2 s recursive comparison
is invalid. Job 616741 compiled `floquet_scale_old` but its copied submission
script executed `target/release/floquet_scale_test`, an existing copied binary,
not the newly built specialized executable. These numbers do not establish a
specialized/recursive speed ratio; the claimed 1.31x speedup and its proposed
mechanisms are withdrawn.

The printed per-key `wall` values were cumulative sweep completion times, not
individual-request durations. The CPU sampler also divided cumulative CPU time
by cumulative wall time, so it did not measure instantaneous occupancy. A
missing wall-time category is not evidence of page faults or cache-build cost.
The earlier probe omitted production symmetrization and both band-solver
callbacks (1000 path points and a 32-cubed mesh), so it cannot establish
end-to-end production performance.

Git source `4dbe930` does contain the retired specialized production sweep
(`vanvleck::assemble_sweep_pointwise`) with the same input-only harmonic cutoff
contract as the current recursion. A replacement benchmark must execute distinct
verified binaries from those sources on identical input/centres, report numerical
agreement, and separate assembly from callback costs on the same allocation.

## Verified Sr audit, 2026-12-03

The replacement audit (job 616929, node b01) ran distinct, SHA-256-checked
executables built from specialized `4dbe930` and recursive `da3f966` sources.
Both used the current Sr input files, 56 states per channel, zero energy
3.95792879 eV, photon energy W=1 eV, circular amplitude 0.2, the same pair
symmetrization, MKL=OMP=1 and
256 Rayon workers. Raw and symmetrized supports had 1193 and 2277 translations
per channel; the order-three outputs had 125565 translations in both versions.
The only manifest adaptation was the same local cryspglib dependency for both.

For the nine-request sweep (orders 1..3, input h=1..3), assembly excluding the
diagnostic callbacks took 146.81 s specialized and 144.90 s recursive (one
process sample each, not a statistically established speedup). Full complex
Hamiltonians at three fixed k points differed by at most 1.34e-14 eV across all
requests/channels. This is a fixed-k smoke check, not a full-support proof.

A separate order-three h=1 pilot included the 1000-point band path and 32-cubed
band mesh, but no plotting or production band-file output. Two independent
process samples per backend were run in specialized/recursive/recursive/
specialized order on the same allocation:

| Boundary | Specialized range (s) | Recursive range (s) |
|---|---:|---:|
| Sweep excluding callbacks | 22.44–23.56 | 25.88–26.08 |
| Sweep including diagnostic dump, path and mesh | 68.06–68.72 | 71.38–72.06 |

This small h=1 pilot is about 5% slower end-to-end with recursion; it does not
establish the relative performance at large h or the full production workflow.

Job 616938 isolated the k-space budget on one node with 192 Rayon workers:
order three, h=11 and 12, omega=3 eV, same recursive executable, no band
callbacks. Only `RUSTB_KSPACE_MEMORY_GIB` changed:

| Explicit budget | Assembly (s) | Peak process RSS (GiB) |
|---|---:|---:|
| 64 GiB | 918.675 | 44.18 |
| 512 GiB | 761.349 | 271.83 |

Each budget has one process sample. At 512 GiB the flat-stage trace was present;
the solve phases still took 336.47 and 342.81 s per channel. The fixed-k
outputs were identical between budgets. This demonstrates a budget-sensitive
execution-path effect on this fixture, not general safety of a 512 GiB budget.
The existing flat admission accounts only for the transformed harmonic volume,
not the complete peak working set; that separate limitation is not fixed by
finer task scheduling.

The ten-minute read-only production sample (job 616782, process 3854266 on b04)
collected 600 intervals: 86.55 mean user cores on 192 allocated CPUs, about
261 s below 10 cores and 199 s above 180. Representative low-CPU perf windows
showed ndarray assignment and spatial FFTs, while high-CPU windows showed
recurrence GEMMs. There were no major faults or process I/O during that
interval. Whole-run CPU sample shares are not wall-time shares.

A two-CPU Slurm environment check (job 617030) verified the launcher distinction:
the batch shell inherits job task counts and rank-zero IDs without step counts;
`srun -n2` sets step-local/global counts for its two workers. Thus a direct
multithreaded launch must not divide memory by the job allocation's task count
alone. The current helper uses Slurm step counts or MPI local-size declarations,
with one process as the Slurm default when no step count is available.

## Point-task and default-budget fixes (2026-12-03)

Job 617029 measured the previous recursive driver against the fine-task driver
on node b01 with the same Sr data, W=3 eV, 192 Rayon workers, MKL=OMP=1,
order-three requests h=11 and 12, and an explicit 512 GiB allowance. Callbacks
only checked/dumped three fixed k points; their wall time is excluded below.
Neither input loading/symmetrization nor band solving is in this boundary.
Both ELF hashes were checked before and after the allocation. The run order was
coarse/fine/fine/coarse, with a fresh process each time:

| Run | Assembly (s) | Mean CPU cores during assembly | Peak process RSS (GiB) |
|---|---:|---:|---:|
| Coarse 1 | 762.356 | 111.03 | 271.85 |
| Fine 1 | 536.047 | 158.24 | 271.90 |
| Fine 2 | 535.799 | 158.67 | 271.82 |
| Coarse 2 | 761.283 | 111.06 | 271.84 |

The two-sample medians are 761.819 s and 535.923 s: **1.4215x speedup, or
29.65% less wall time**, for this recursive-driver comparison, not a
specialized/recursive comparison. The assembly CPU work remained similar (about
84,550–85,015 CPU-seconds per measured sweep); the gain is better occupancy, not a new
formula or a smaller input window. Fixed-k complex Hamiltonians agreed exactly
in both fine runs and in the repeated coarse run. That smoke check is not a
full Sr real-space comparison; unit tests separately compare every complex
entry of mixed-h/prefix/duplicate outputs across one and eight workers.

The driver now aims for several waves of disjoint point ranges, amortizing
scratch setup over at least eight points where possible. For the measured
35-slice, 5625-point/slice grid, 192 workers receive 1540 ranges rather than
210. Scratch is Rayon-job-local, not one permanently pinned table per worker;
it can be initialized more than once on a worker. Each point retains the same
recurrence and floating-point summation order. Reference Netlib is excluded
from the flat path, preserving its serial pointwise BLAS constraint.

Job 617032 then exercised the combined fixes on b01 without either memory
budget override: one directly launched 192-thread process in a Slurm allocation
that declared 192 tasks. It included the same two requests plus each output's
1000-point path and 32-cubed band mesh, but not plotting or production band-file
writes. The detected k-space allowance was 1176.1 GiB, not the legacy 64 GiB
floor, and the actual flat-stage traces were present:

| Measured boundary | Seconds |
|---|---:|
| Sweep excluding callbacks | 535.765 |
| Callbacks including fixed-k dump, paths and meshes | 90.569 |
| Sweep including those callbacks | 626.333 |

The two mesh callbacks took 37.872 and 37.816 s; peak RSS including callbacks
was 335.00 GiB. Fixed-k outputs matched the coarse reference exactly. This
single default-policy run establishes that the intended path is selected on
this allocation; it is not a repeated end-to-end speedup claim against the
historical production executable. Slurm step counts remain a launcher-declared
heuristic: missing/composite or contradictory declarations and overcommitted
layouts are not a general proof of the number of resident processes.

A follow-up 256-worker check (job 617066, b01) ran only the optimized binary
twice at W=1 eV, order three, h=1, with the same path/mesh callbacks and no
budget overrides. Assembly took 25.266/25.471 s and sweep-plus-callbacks took
71.575/70.987 s. This is close to the earlier unoptimized recursive pilot,
not a compelling small-h speedup; the archived specialized pilot was
68.06–68.72 s. Those cross-job observations are not a newly interleaved
specialized/recursive comparison. No old executable was rerun for this check.
Fixed-k matrices differed from the archived specialized output by at most
7.11e-15 eV. Thus the measured benefit is concentrated in the large-h workload,
not a claim that every cutoff or thread count becomes faster.

The final source was validated with release MKL tests both without and with
`cryspglib`: respectively 736/833 library tests, 14/20 integration tests and
78/83 doctests passed; 9/15 tests were ignored. Physics coefficients,
input-only harmonic cutoff semantics and public APIs are unchanged; there are
no nested Rayon regions.

## Concurrency budget

The earlier scheduler used a fixed 64 GiB working-set guard. The invalid
historical comparison did not establish its performance effect; the controlled
experiment above now demonstrates budget sensitivity on this Sr fixture.
The current allowance comes from available OS/cgroup memory divided by
step-local Slurm or MPI rank declarations, with a 64 GiB floor;
`RUSTB_KSPACE_MEMORY_GIB` overrides it. It is a scheduler allowance, not a
resident-memory cap or a guarantee that the complete process fits.

`RUSTB_FLOQUET_SCHEDULE=1` currently reports the streaming schedule selected
before `inverse_into` decides whether to use the full-volume three-stage path.
It therefore does not reliably identify the actual execution path. Use actual
phase timings and interval CPU samples, not this label, to diagnose occupancy.
The three-stage path stores all transformed slices, allowing point-range tasks
across slices; the streaming fallback retains the slice/point tradeoff.

## Thread scaling when the last axis is thin

With the slice-only scheduler (`144a68a`), embedding the same two-dimensional
Hamiltonian as `(Rx, Ry, 0)` in three dimensions leaves 49 independent k
points at order two, but collapses the streaming axis from seven slices to
one. In a diagnostic run at 80 states/channel (one channel, `N=2`, `h=2`),
the baseline 3D build took 75.6/75.4/75.2/78.0 ms at 1/2/4/8 Rayon workers
(three fresh processes per setting). At eight workers, user + system CPU time
was only 0.93 times elapsed time for the entire process. In a separate 8-worker
`perf record` run on this thin grid, 53.65% of sampled user cycles were in the
GEMM family, 18.86% in the recurrence itself, and 6.69% in the FFT library.
These are exclusive sample shares, not wall-clock phase timings.

The new driver compares two schedules without changing the FFT grid or one
k point's arithmetic. Let `Z` be the number of slices, `L` the number of k
points in a slice, `S` the admitted slice workers and `K` the candidate point
workers. Normally each worker transforms and solves its own slices. If `S`
underfills the pool and `Z ceil(L/K) < ceil(Z/S) L`, splitting a slice shortens
the longest chain of point solves. In that case the driver may stream one
slice at a time and give each of `K` tasks a disjoint, contiguous k range.
Tiles borrow the same input: no per-tile FFT or copy of the harmonic slice.
Each active tile needs one recursion table; if those do not fit, try fewer
tables before reverting to the slice schedule. The work estimate is not a
wall-time model: it does not price bandwidth or the now-serial sequence of
slice FFTs. In particular, on a `7×7` grid eight workers still use seven
slice tasks; the implementation does not mix both parallel levels. Reference
Netlib keeps matrix products serial. The linear-`q` anticommutator is unchanged.

**Full-call comparison, 180 states per channel.** On an Intel i9-11900K
(WSL2, CPUs 0–7), compare `144a68a` to the new scheduler using the same release
build settings and single-threaded system MKL. Time one channel of a `6×6`
graphene+kagome supercell, with or without the equivalent `Rz=0` embedding.
`W=2 eV`, circular drive `a=(0.2, 0.2i)`, input cutoff `h=2`. The table gives
medians of warmed complete calls across four fresh processes per variant (two
old/new and two new/old rounds). RSS is the **largest process peak** over the
four, including model setup and warm-up, not the planner's workspace estimate.

| Geometry / request | Rayon workers | Old → new (ms) | Old/new | Peak RSS old → new (MiB) |
|---|---:|---:|---:|---:|
| `7×7×1`, order 2 | 4 | 803.55 → 437.99 | 1.83× | 232.5 → 285.4 |
| `7×7×1`, order 2 | 8 | 920.71 → 422.11 | 2.18× | 228.8 → 355.8 |
| `7×7×1`, sweep orders 1, 2 | 4 | 1242.95 → 656.64 | 1.89× | 236.5 → 291.5 |
| `7×7×1`, sweep orders 1, 2 | 8 | 1231.52 → 628.49 | 1.96× | 236.5 → 363.6 |
| `7×7`, order 2 | 8 | 333.83 → 344.90 | 0.97× | 346.7 → 350.9 |
| `7×7`, sweep orders 1, 2 | 8 | 439.27 → 458.55 | 0.96× | 373.9 → 372.1 |

All four thin-grid pairs favored the new version in every round; neither
2D eight-worker comparison did (two wins in four rounds each). The smaller
20-state, two-channel varying-`h` sweep also illustrates the trade-off: at four
workers, 7.71 → 8.43 ms in 2D and 16.28 → 9.64 ms on the embedded layer.
These measurements do not establish scaling on a many-socket or 256-core host.

Across all fixture sizes and thread counts, 196 complete model outputs were
checked against the same geometry's one-worker baseline: ordered translations
matched, all matrix elements were finite, and the largest absolute difference
was zero. Comparing the two embeddings separately gave a maximum difference
of `2.23e-16` or less. Single-thread `MKL_VERBOSE` counts were unchanged in
both geometries: 686 ZGEMMs for the 80-state order-2 model, 8,748 for the
45-state three-order prefix, and 4,508 for the 20-state two-channel sweep.
The speedup comes from running the same point solves concurrently, not from
skipping products or approximating the Hamiltonian.

## Sweeping the expansion order at fixed input cutoff

For a group such as `[(3, 2), (1, 2), (2, 2), (3, 2)]`, the order-three
recurrence already computed the first- and second-order means. At each `k`
restore the means to eV once, sum them in ascending order, and copy the
requested sums into their output planes. Inverse transform each on the
order-three grid and add `H_0` once on that result's **own** support. The
callback still sees `3, 1, 2, 3`. A `CollinearModel` shares work separately
inside each original two-request, single-channel batch.

This saves pointwise products but can increase peak memory: each requested
result needs an inverse-FFT volume on the highest order's grid. The existing
workspace budget can split the group. A conservative screen on the input
matrix norm, `W` and the requested order keeps extreme inputs on their
individual grids and arithmetic paths. The guard is not a convergence test:
a larger finite grid can miss a normalization overflow sampled by the smaller
one, and changing the order of summation can disturb exact cancellations.
Mixed orders keep both Fourier sides; order-two input validation still runs.
Changing `h` changes the input Hamiltonian, so those requests cannot reuse
the same coefficients.

**Work and numerical checks against `0f15b13`** (same Bernoulli solver, before
prefix reuse): restrict the 20-state supercell below to its `R=0` block, so
all orders see the same spatial point while the off-diagonal harmonics remain
active. For `[1, 2, 3, 4]` at `h=2`, one complete single-channel sweep issued
**320** complex 20×20 GEMMs, versus **446** for the previous sweep or for four
separate calls. On the dispersive 80-state channel, `[0, 1, 2, 3]` at `h=2`
went from **9,534 to 8,748** 80×80 GEMMs. These counts are from separate
single-thread MKL verbose runs, one full list each, without warm-up. Across the
benchmark set, 49 channel outputs contained 1,747 translation blocks and
6,296,800 complex elements. Row order and support matched the pre-change
individual calls exactly; the maximum elementwise difference was
`2.23e-16 eV` (rounded up). This measures these fixtures, not a general error
bound.

**Complete-sweep timings.** Graphene + kagome PT antiferromagnet, circular
`α=0.2`, `W=2 eV`, release `intel-mkl-system` on an i9-11900K (WSL2; CPUs 0–7;
4 Rayon workers, MKL/OMP 1). Each entry is the median of six fresh processes,
all six orderings of the three variants, with one full-list warm-up per
process. Wall time is ms per full list; RSS is median peak MiB per process,
including warm-up. Pair means both channels, not time per channel. `h=2`
unless the row explicitly scans `h`. Do not compare absolute times across runs.

| States/channel | List | Channels | Previous sweep ms | Prefix sweep ms | Individual calls ms | Old/new | Peak MiB old → new |
|---:|---|---|---:|---:|---:|---:|---:|
| 80 | `N=0,1,2,3` | one | 476.05 | 434.39 | 463.51 | 1.096× | 90.8 → 106.5 |
| 80 | `N=0,1,2,3` | pair | 978.91 | 895.50 | 951.89 | 1.093× | 100.6 → 111.0 |
| 80 | `N=1,2,3` | one | 477.59 | 404.55 | 463.13 | 1.181× | 90.9 → 109.8 |
| 20 | `N=1,2,3,4` | one | 64.54 | 51.03 | 57.39 | 1.265× | 41.5 → 45.5 |
| 20 | `N=4,3,4,2,1` | pair | 239.36 | 185.82 | 218.58 | 1.288× | 39.9 → 40.8 |
| 80 | `N=2`, `h=1,2,3,4` | one | 275.49 | 265.10 | 291.20 | 1.039× | 109.1 → 110.3 |
| 80 | `N=2`, `h=1,2,3,4` | pair | 506.05 | 556.00 | 522.26 | 0.910× | 111.4 → 113.3 |
| 20, `R=0` only | `N=1,2,3,4` | one | 1.214 | 0.744 | 1.741 | 1.631× | 26.0 → 26.1 |
| 20, `R=0` only | `N=4,3,2,1` | one | 1.080 | 0.763 | 1.603 | 1.416× | 26.2 → 27.1 |

The fixed-cutoff 80-state `N=0..3` sweep beat the previous sweep in 6/6
single-channel and 5/6 paired rounds. The variable-cutoff rows are negative
controls: there is no shared recurrence and the paired median was **9.9%
slower** (only 1/6 rounds faster). Independent slabs are still inverse
transformed immediately after their own solve; the cause of this measured
slowdown was not isolated. The single-point control has no cost for expanding
the grid; its speedup is not representative of a spatially dispersive model.

## Unified solver: measured against the pre-migration binaries

Wall time per complete two-channel construction, in **ms**. Each cell is the
median of six fresh processes (min–max in parentheses). The pre-change binary
could run either its production low-order solver or its nested-point recurrence;
the new binary has only the slab-local recurrence. All three used the same
release build settings, MKL 2026.1 (`intel-mkl-system`), CPUs 0–7, and
`MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_DYNAMIC=FALSE`. Each process warmed
up once before timing `count` builds. Process order rotated and reversed;
no build or test ran during timing. The model is the graphene + kagome pair
at `W = 2 eV`, `α = 0.2`. States `d` are **per channel**, not summed.

| d | order | input h | Rayon | count | old specialized | old recurrence | unified recurrence |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 80 | 2 | 2 | 1 | 5 | 153.82 (146.67–171.77) | 148.26 (141.32–163.71) | 150.41 (144.94–160.17) |
| 80 | 2 | 2 | 4 | 12 | 50.97 (48.92–75.95) | 62.63 (53.16–70.15) | 66.44 (57.07–85.15) |
| 80 | 2 | 2 | 8 | 12 | 46.05 (43.04–51.71) | 58.50 (54.64–65.48) | 61.92 (57.19–66.45) |
| 20 | 2 | 2 | 4 | 60 | 3.08 (2.78–3.71) | 3.06 (2.94–3.57) | 2.99 (2.86–3.44) |
| 80 | 2 | 8 | 4 | 2 | 452.35 (444.96–485.55) | 327.39 (315.33–336.88) | 351.71 (334.12–382.47) |
| 80 | 3 | 2 | 4 | 2 | 465.65 (430.08–473.78) | 465.16 (429.78–499.55) | 520.26 (499.16–547.14) |

For `d=80, order=2, h=2`, Linux `getrusage(RUSAGE_CHILDREN)` median
voluntary/involuntary context switches per **process** went from `882/76`
(old recurrence) to `654/70.5` (unified) at four workers and from
`3755/5210.5` to `3572/3454` at eight. These counts include setup, warm-up
and teardown, unlike the wall timer. Fewer switches did **not** translate into
a shorter median here. At `h=8` the unified solver took 22% less time than the
old specialized solver, but more than the old recurrence. This is a comparison
of whole versions (including scratch lifetime and numerical normalization), not
a scheduler-only experiment. For order two this fixture has seven last-axis
slices: at most seven tasks can assemble them, independent of the worker count.
A thin last axis exposes still less assembly parallelism. No tuned threshold
or alternate solver is selected to hide that tradeoff.

## Earlier revisions

**Historical record.** The tables from Test setup through Not implemented
below refer to earlier revisions on the following host. “Optimized”,
“specialized” and “closed form” denote the former order-0–3 implementation.
The timings, tests and scheduling descriptions in those sections are not
measurements of the current implementation.

Branch: `floquet-recursive-orders`. Baseline model: the graphene + kagome PT
antiferromagnet (`examples/floquet_kagome_afm_bench.rs`), expressed as a
`CollinearModel` because the model has no SOC.

## Test setup

| item | value |
|---|---|
| host | WSL2, kernel 5.15.146.1-microsoft, i9-11900K (8 cores) |
| toolchain | rustc 1.100.0, release profile |
| BLAS | OpenBLAS 0.3.20 or Intel MKL, **always 1 thread** (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) |
| Rayon | default pool (8 threads) unless otherwise stated |
| model | 5 orbitals/cell, 2 magnetic + 3 kagome ligand, `nsta/ch = 5·cells²` |
| drive | one circular mode along z, `h = harmonic_max = 2`, `W = 2t`, `α = 0.2` |
| timing | 2 warmups, 7 samples, median, implementations alternated to cancel drift |

The PMU work used `/usr/lib/linux-tools-5.15.0-204/perf`; the `/usr/bin/perf`
wrapper refuses to start because it looks for a kernel-matched build.

## Committed optimizations

| commit | change | effect |
|---|---|---|
| `c498ab0` | terminal-order pruning, dead-cache removal, scratch reuse, exact-parity adjoint reuse, first-commutator antisymmetry | d=16, N=3: 16.35 → 3.67 ms vs `f86e08f` (4.45×); N=4/5: 4.58× / 4.54× |
| `75989e1` | removed per-component scaling / minimum-product / per-coefficient guards from the recurrence | d=16, N=3: 3.715 → 1.686 ms vs `c498ab0` (2.20×) |
| `9ff1406` | one scratch table per worker thread instead of one per point chunk | removes one full table construction per point; a build counter proves the reuse. At `nsta=160`, order 3 the effect was within noise (2012 → 2008 ms) because GEMM dominates, but the per-point allocation was a real cost for order 1/2 and small channels |
| `6c7220c` | `CollinearModel::make_supercell` and channel-local recursion | enabled the collinear test; about 5× faster than spinful storage in the 80-state/channel order-3 run below |
| `701628d` | pairing branches hoisted out of the element loops; `work` shrinking for orders 0/1 | 2×2 32.6 → 26.5 ms, 3×3 108.0 → 80.4 ms, 4×4 434.9 → 429.9 ms (order 3, recursive) |

`harmonic_max` was 2 for every timing above. It is a single constant in the
benchmark. The residuals of `0 / 1.13e-9 / 5.45e-9 eV` for orders 1/2/3
predate cutoff unification and reflect the old mismatch (see round 2).

## Collinear representation: the largest single win

Same physics, no SOC, two different storages:

| representation | states | order 3 effective model |
|---|---:|---:|
| spinful `Model<true, 2>` | 160 | 2478 ms |
| `CollinearModel<2>` | 2 × 80 | 479 ms |

The channel GEMMs scale as `2 × 80³` instead of `160³`, and the FFTs operate
on `80²` entries per channel instead of `160²`. For this spin-diagonal model
the spectra agreed and the measured run time fell by a factor of about five.

## What did not work

### Batched GEMM (reverted)

Idea: for a fixed left block, stack every right block into one wide matrix and
issue two GEMMs instead of `k` pairs.

| nsta/ch | pairwise | batched | result |
|---:|---:|---:|---|
| 5 | 12.17 ms | 14.13 ms | 14% slower |
| 20 | 31.38 ms | 25.96 ms | 21% faster |
| 45 | 108.0 ms | 101.1 ms | 7% faster |
| 80 | 432.9 ms | 667.7 ms | **54% slower** |

Cause: the batching buffers are `4 × (2Nh+1)` blocks. At `nsta=80`, `N=3`, `h=2`
that is about 5.4 MB, which stacked on top of the 7.8 MB scratch pushes the
working set past L3. The GEMM itself does identical FLOPs; only the call count
drops, and at `nsta=80` the call overhead is already negligible.

Verdict: batching only helps a narrow band (`nsta ≈ 10–50`). It is a regression
for production-sized models, so it is not in the tree.

### Merging the normalization / derivative / activity scans (reverted)

Idea: compute `H/W`, `S_1`, and the `nonzero` flags in one pass instead of three.

| nsta/ch | before | merged | result |
|---:|---:|---:|---|
| 5 | 12.17 ms | 13.54 ms | 11% slower |
| 80 | 434.9 ms | 506.1 ms | 17% slower |

Cause: `active |= ...` creates a loop-carried dependency that blocks
vectorization, and the merge loses `Series::refresh`'s short-circuit `any`, which
exits on the first nonzero element. Zero blocks are common, so the early exit was
worth more than the saved pass.

Verdict: reverted. Only the branch hoisting and the `work` shrink were kept.

## Why order 1/2 and order 3 behave differently

PMU counters, spinful model, `nsta=360`, order 3, BLAS single-threaded:

| | specialized | recursive |
|---|---:|---:|
| cycles | 1331.6 G | 1012.8 G |
| instructions | 1765.6 G | 1238.6 G |
| zgemm cycles (68.6% / 60.2%) | 913 G | 609 G |
| cache-miss rate | 40.3% | 55.9% |

The recursive path executes **30% fewer instructions**: the specialized cubic
path spends work on `A/B/C` families and zero blocks that the recursion's
`nonzero` skip and narrower input window avoid. It wins despite a worse miss
rate.

Order 1 is the opposite. Model scale ladder (`nsta = 360`):

| order | nsta | specialized | recursive | cycles ratio | instruction ratio |
|---:|---:|---:|---:|---:|---:|
| 1 | 160 | 4.94 G cycles | 7.12 G cycles | 1.44 | 1.02 |
| 3 | 360 | 1331.6 G cycles | 1012.8 G cycles | 0.76 | 0.70 |

(The two rows use different sizes because that is what the probe runs covered;
the ratios, not the absolute counts, are the comparable quantity.)

At order 1 the instruction counts are equal, so the recursive path loses purely
on cache behaviour: IPC drops 1.39 → 0.99 and the miss rate rises 53% → 62%.
Its working set is larger because the `Series` tables outnumber the specialized
`inner`/`total` pair.

These first timings suggested dispatch by order, but the kernels then used
different `harmonic_max` semantics. They did not solve the same truncated
Hamiltonian on non-bandlimited input. Round 2 repeated the comparison with
matched input cutoffs; neither round benchmarks the current scheduler.

## Round 2: one `harmonic_max` for both paths, and pruned recursion windows

### The two paths disagreed by construction

`harmonic_max = h` used to mean different things. The optimized path truncated
the **outer** indices `m, m'` to `±h` but still read input harmonics up to `±3h`
(order 3) or `±2h` (order 2), so its harmonic cache spanned `order * h`. The
recursive path zeroed the **input** at `|m| > h` and kept generated harmonics
unclipped. The optimized path therefore read `H_2` at `h = 1`, which is not a
truncation of the input at all.

They are now one definition, the input cutoff, so that at equal `(order, h)`
both paths solve the same truncated Hamiltonian. Consequences:

| item | before | after |
|---|---|---|
| optimized cache span | `order * h` | `h` |
| optimized FFT harmonic slots, order 3, `h = 2` | 13 | 5 |
| mixed-family terms | any `|m'-m| <= 2h` | only `|m'-m| <= h`, which is the complete bandlimited sum |
| cubic generated tables | `C`, `B` through `±2h` | unchanged, they are generated, not read |
| `effective_cache_max(order, h)` | order-dependent span | `0` at order zero; `h` otherwise. In this revision the sweep still called the specialized solver. |

The pruned reads are not an approximation: a term with `|m'-m| > h` reads an
input harmonic that is exactly zero, so dropping it is exact. The optimized path
became cheaper *and* its result now equals the recursion's.

### Cross-path agreement (the real check)

A cross-kernel regression test at that revision checked a spinful fixture
for orders 0–3 and `h = 1, 2, 3`, comparing every
real-space block at a `3e-12` relative tolerance. Measured worst entry difference
on the kagome `CollinearModel` at 4×4 (`nsta = 80`), MKL:

| `h` | order | before | after |
|---:|---:|---:|---:|
| 1 | 2 | `9.21e-6` | `3.47e-18` |
| 1 | 3 | `1.27e-5` | `2.78e-17` |
| 2 | 2 | `1.13e-9` | `2.22e-16` |
| 2 | 3 | `5.45e-9` | `2.22e-16` |
| 3 | 2 | `5.56e-13` | `1.11e-16` |
| 3 | 3 | `1.20e-12` | `1.11e-16` |

The before column is the old truncation mismatch, converging like a higher-order
cutoff as `h` grows; that is what made the two paths look "almost equal".

### Measured effect (MKL, 4×4, `nsta = 80`)

Medians of 5 alternating samples, `MKL_NUM_THREADS=1`, default Rayon pool:

| `h` | order | opt before | opt after | rec before | rec after | opt after / rec after |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 11.0 | 10.6 | 13.0 | 13.0 | 0.81 |
| 1 | 2 | 26.9 | 18.5 | 41.6 | 35.0 | 0.53 |
| 1 | 3 | 166.3 | 77.9 | 164.3 | 108.5 | 0.72 |
| 2 | 1 | 12.4 | 14.7 | 17.1 | 16.6 | 0.88 |
| 2 | 2 | 49.9 | 35.0 | 81.7 | 64.7 | 0.54 |
| 2 | 3 | 448.1 | 262.6 | 421.6 | 314.7 | 0.83 |
| 3 | 1 | 17.0 | 17.8 | 22.1 | 22.2 | 0.80 |
| 3 | 2 | 91.9 | 56.4 | 143.6 | 113.6 | 0.50 |
| 3 | 3 | 909.7 | 530.5 | 899.8 | 582.5 | 0.91 |

Order 1 is a control: neither change touches it (`effective_cache_max(1, h) = h`
in both versions), and it moves by up to 19%. Read the order 2/3 ratios against
that noise floor.

- Optimized path: **1.4–2.1×** faster at fixed `(order, h)`. The model is not the
  same one, but at `h = 2` the two models differ by `5e-9 eV`, so the ratio is
  the implementation gain, not a cheaper physical result.
- Recursive path: **1.2–1.5×** faster from window pruning alone; its model is
  bit-identical in intent (same input cutoff) and agrees with the optimized path
  to `2e-16` afterwards.
- The optimized path is now at or ahead of the recursion everywhere measured: it
  is 1.1–2.0× faster at 4×4 for every `(order <= 3, h)`, and the worst 3×3 case
  is 1.02× (opt/rec), i.e. inside the noise floor. Before, it was 0.63–1.08× at
  4×4, so the ordering was mixed.

### Pruned recursion windows

A stored intermediate of degree `p` (a product of `p` input factors) can only
reach the final zero harmonic if the remaining `N + 1 - p` factors can cancel its
harmonic index. Since one factor moves the index by at most `h`,

```
window(p) = h * min(p, N + 1 - p)
```

instead of the full generated `p * h`. The rule applies to `S_n` (degree `n`) and
to `T[r, n]` (degree `n + 1`), is symmetric in `+/-m`, and needs the pair loops to
skip products whose sum lands outside the target window, not just smaller arrays.
`Phi_n` and the transient `work` buffer use the same window, `work` only as wide
as the widest transient.

| `N` | `h` | generator+nested+work blocks before | after |
|---:|---:|---:|---:|
| 3 | 2 | 62 | 42 |
| 6 | 2 | 360 | 192 |

Measured on 3×3 (`nsta = 45`), MKL, medians of 5:

| order | `h` | before ms | after ms | ratio |
|---:|---:|---:|---:|---:|
| 4 | 2 | 387.8 | 248.4 | 1.56 |
| 5 | 2 | 1561.1 | 964.6 | 1.62 |
| 6 | 2 | 3938.1 | 1900.0 | 2.07 |
| 4 | 1 | 94.8 | 87.5 | 1.08 |
| 5 | 1 | 285.8 | 234.0 | 1.22 |
| 6 | 1 | 714.2 | 422.8 | 1.69 |

The gain grows with order because the pruned window saturates at
`h * ceil(N/2)` while the generated range keeps growing like `N * h`. It is the
first optimization that specifically helps orders above three, where the
recursion is the only option. 2×2 numbers (order 5: 183 → 90 ms, order 6:
410 → 242 ms) are noisier because the absolute times are small.

The independent `exp(S)` power-series oracle in `recursive_checks.rs`, the
scratch-payload test and the cross-path test all still pass, so the pruning is
verified against a completely different formulation of the same series.

## Intel PMU: fold the final mean before multiplying

On an i9-11900K, a user-cycle sample of the recursive two-channel Kagome
assembly (`intel-mkl-system`, order 6, 20 states/channel, `h=2`, four Rayon
workers, one MKL thread) put 62.3% in MKL's complex GEMM microkernel and
9.1% in two MKL packing routines. The Rust `add_product` symbol itself took
4.8% **excluding callees**. In a separate untimed check of the same probe
(one warm-up and one measured assembly, both channels), exact adjoint reuse
was eligible at 0/900 k-point solves; at order 3, 80 states/channel, it was
0/324. These are counts for this fixture, not a general property of the input.

The new kernel reduces products in either parity mode. With `m != 0`,
`S_N,m = -Phi_(N-1),m / m` and `S_1,-m = V_-m / m`. Antisymmetry therefore
gives `P0[S_N,V] = P0[S_1,Phi_(N-1)]`. For `N >= 2` the last generator
slot can instead hold `Phi_(N-1)/2 + sum_even_r c_r T[r-1,N-1]`. Contract
this right operand with `S_1` once, not each summand separately. No new
scratch or tolerance is needed. This is a floating-point regrouping, not a
bitwise equality guarantee.

| Order | States/channel | Before → after (ms/assembly) | ZGEMMs/assembly | User cycles | Retired user instructions |
|---:|---:|---:|---:|---:|---:|
| 2 | 80 | 77.5 → 68.4 | 2,744 → 2,352 | −9.5% | −10.3% |
| 3 | 80 | 425.8 → 403.9 | 18,792 → 17,496 | −6.3% | −6.0% |
| 6 | 20 | 338.5 → 331.9 | 820,800 → 810,000 | −1.9% | −1.2% |

Both binaries include the preceding `Zip` and empty-sum changes. Each row
uses `h=2` and four interleaved process runs per build. Wall times are medians
of five-assembly averages **after** warm-up; `perf stat` counters cover the
**whole** process, including setup and warm-up. ZGEMMs were counted separately
with `MKL_VERBOSE=1`, one Rayon worker and `COUNT=1` (two complete assemblies,
including warm-up); those runs were not used for timing. For the sixth-order
row, `perf stat` counted `cycles:u`, `instructions:u` and `cache-misses:u`
with the process pinned to CPUs 0–3: four Rayon workers, one MKL thread,
`CELLS=2`, `ORDER=6`, `COUNT=5`.

## Order two: preserve Hermitian pairing through the spatial FFT

For a Hermitian hopping model, `T_-m(-R) = T_m(R)†`. With the positive Bloch
phase this gives `H_-m(k) = H_m(k)†` at the **same** k, including under circular
drive. Transform `0..=h` rather than `-h..=h`, mirror the positive blocks, and
use an overflow-safe Hermitian midpoint for the zero block. The existing
paired Bernoulli recurrence then reuses these adjoints without a per-point
parity scan. This is not a closed-form order-two dispatch.

For plain Peierls input, certify the bare hopping pairs once on the already
sorted translation rows. A discrepancy within input validity tolerance still
uses the original two-sided transform, not a tolerance-based projection. The
full-position cache already generates exact pairs. Other orders, the closed
form and the input cutoff are unchanged; the full real-space harmonic cache
is still generated, so this halves neither the cache nor the total run time.

| Rayon workers | States/channel | Previous recursion (ms) | Paired recursion (ms) | Closed form (ms) | Old / paired |
|---:|---:|---:|---:|---:|---:|
| 4 | 20 | 4.28 | 3.81 | 3.87 | 1.12× |
| 4 | 45 | 16.44 | 13.31 | 12.90 | 1.24× |
| 4 | 80 | 67.15 | 51.54 | 49.51 | 1.30× |
| 8 | 80 | 68.03 | 62.55 | 49.77 | 1.09× |

Complete two-channel assemblies on the above model, `h=2`, `intel-mkl-system`,
one MKL thread. Each median uses six independent processes per implementation,
interleaved in all six permutations of old/new/closed form, pinned to CPUs
0–3 or 0–7. Exclude one warm-up per process; average 51/23/11 assemblies per
process for 20/45/80 states respectively. The small timing differences versus
the closed form at four workers are not a universal speed ordering.

Separately, `MKL_VERBOSE=1` (one Rayon worker, no timing) counted **2,352 →
1,372** square `80×80` ZGEMMs per assembly; the closed form used 1,568. With
49 k points in each of two channels this is **24 → 14**, versus **16** for the
closed form, per k/channel. For `h=1,2,3` and all three sizes, the largest
matrix-element difference between the two independent methods was `2.22e-16`
on this fixture.

## Why eight Rayon workers do not beat four here

The same model and build, complete two-channel assemblies, one MKL thread,
median of five independent processes per cell:

| States/channel | 1 worker | 2 workers | 4 workers | 8 workers | 4-worker speedup |
|---:|---:|---:|---:|---:|---:|
| 20 | 5.14 ms | 3.53 ms | 3.99 ms | 11.79 ms | 1.3× |
| 45 | 32.83 ms | 20.28 ms | 13.92 ms | 19.28 ms | 2.4× |
| 80 | 140.2 ms | 80.9 ms | 52.5 ms | 55.2 ms | 2.7× |

The ceiling is not arithmetic throughput: a standalone probe of the same 1,372
eighty-cubed ZGEMMs reaches 4.9× on eight workers. Whole-process counters for
the 80-state case (`COUNT=31`) show the cause:

| workers | user cycles | user instructions | IPC | voluntary / involuntary switches | system time |
|---:|---:|---:|---:|---:|---:|
| 1 | 19.8e9 | 37.0e9 | 1.86 | — | — |
| 2 | 20.6e9 | 38.2e9 | 1.86 | — | — |
| 4 | 23.7e9 | 38.3e9 | 1.61 | 3.1k / 8.4k | 0.18 s |
| 8 | 29.5e9 | 38.9e9 | 1.31 | 18.8k / 56.5k | 0.80 s |

Instructions are essentially constant, so the extra threads are not spinning
through more work; cycles rise 25% and IPC falls 19%, i.e. the added workers
contend for memory and are preempted. At 20 states the same run has 61k
voluntary and 208k involuntary switches on eight workers, versus 10k and 20k on
four, and 3.5× the system time.

Two structural limits sit behind that. The production grid for this fixture has
seven k-slices and seven points per slice, so `inverse_polynomial` can only
form seven outer tasks, and each slab then opened further Rayon regions: one per
point batch and one per in-slice transform (`ndfft_inplace_par` over 6,400
lanes, three times per slab for the paired path). With eight workers those tiny
regions woke and parked threads more often than they saved work.

A controlled A/B (forcing the in-slice transforms to the serial entry point,
leaving the slab and point parallelism intact) confirms the split:

| States/channel | 8 workers, nested FFT | 8 workers, serial FFT | ratio |
|---:|---:|---:|---:|
| 20 | 11.39 ms | 5.22 ms | 2.18× |
| 45 | 19.22 ms | 13.74 ms | 1.40× |
| 80 | 52.07 ms | 48.63 ms | 1.07× |
| 125 | 186.3 ms | 185.9 ms | 1.00× |
| 180 | 541.3 ms | 573.3 ms | 0.94× |

So the nested fan-out is a clear loss below ~100 states and a small gain at
180, where each transform finally has enough work.

That revision removed two parallel regions: in-slice transforms and the
per-link coefficient build (usually only a handful of distinct Peierls links).
Slabs, point batches and the final-axis transform were still parallel then;
the subsequent slab-only kernel removed that nested point parallelism. Today's
scheduler chooses between slices and point ranges instead of nesting them.
The combined A/B compared builds differing only at those two sites, with three
interleaved processes per cell:

| States/channel | workers | nested FFT + parallel links | serial FFT + links | ratio |
|---:|---:|---:|---:|---:|
| 20 | 1 | 5.85 ms | 5.54 ms | 1.06× |
| 20 | 4 | 4.26 ms | 3.01 ms | 1.41× |
| 20 | 8 | 11.99 ms | 4.67 ms | 2.57× |
| 45 | 4 | 15.19 ms | 14.24 ms | 1.07× |
| 45 | 8 | 20.25 ms | 15.08 ms | 1.34× |
| 80 | 4 | 58.84 ms | 56.30 ms | 1.05× |
| 80 | 8 | 62.02 ms | 55.63 ms | 1.11× |
| 180 | 4 | 596.6 ms | 616.8 ms | 0.97× |
| 180 | 8 | 622.9 ms | 634.0 ms | 0.98× |

The eight-worker regression is gone at 20–80 states (at 80 it now edges out
four workers), and the cost is 2–3% at 180 states, where the fan-out had enough
work to pay for itself. A work-size threshold would keep both, but the crossover
depends on the grid and the host, so it is not implemented.

The remaining ceiling is unchanged: eight workers still barely beat four,
because the non-GEMM half of the assembly (element-wise contraction,
normalization, memset of the per-task slab buffer) is memory-bound at this size.
The closed form behaves the same way: 47.8 → 44.9 ms from four to eight workers.
Absolute times in this table are higher than the order-two table above because
the host was busier; only the two columns here are directly comparable.

## Not implemented: harmonic-axis FFT

The direct path skips exactly zero blocks and computes only output modes
still needed. Small Bessel coefficients need not be exactly zero: `h`, not
`α`, sets the input cutoff. A harmonic FFT must avoid circular aliasing in the
retained outputs and pay for transforms, layout changes and padding. No such
implementation was benchmarked here; neither a speedup nor a crossover has
been established.

## Measure the current implementation

These examples time `CollinearModel::floquet_effective_model`, not two
backends. Build once and run without an overlapping build or test. The Kagome
benchmark reports the median and minimum of seven complete two-channel
constructions (including output destruction) after one warm-up. The configurable
probe reports a median of five and the lowest eigenvalue in each channel at
one fractional k point; the band solves are outside the timer. A single point
is a diagnostic, not a convergence proof. Choose exactly one BLAS backend.

```bash
export CARGO_TARGET_DIR="$PWD/target"
cargo build --release --features intel-mkl-system \
  --example floquet_kagome_afm_bench --example floquet_semantics_probe
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=4
"$CARGO_TARGET_DIR/release/examples/floquet_kagome_afm_bench"
CELLS=1,2 ORDERS=1,2,4 HMAX=1,2 \
  "$CARGO_TARGET_DIR/release/examples/floquet_semantics_probe"
```

For independent numerical checks, compare orders zero through three against
the explicit input-cutoff formulas and orders four and five against the
finite-Sambe high-frequency scaling:

```bash
cargo test --release --features intel-mkl-system --lib fft_matches_literal_input_cutoffs
cargo test --release --features intel-mkl-system --lib fourth_and_fifth_orders_have_independent_sambe_error_scaling
```

In the `floquet_scratch_profile` probe used for the timings above, `COUNT`
sets the number of timed builds after one warm-up. `MODE=diff` compares
order-two hoppings of the up channel at two **different input cutoffs** (2 and
`HMAX`; choose `HMAX > 2`). It does not compare implementations.

```bash
cargo build --release --features intel-mkl-system --example floquet_scratch_profile
CELLS=2 ORDER=2 HMAX=2 COUNT=5 \
  "$CARGO_TARGET_DIR/release/examples/floquet_scratch_profile"
CELLS=2 MODE=diff HMAX=3 \
  "$CARGO_TARGET_DIR/release/examples/floquet_scratch_profile"
```

Use independent channels only when the Hamiltonian is spin-diagonal.
Vary `RAYON_NUM_THREADS` with BLAS threads fixed; grid shape and memory
bandwidth can limit scaling. Vary `h` separately from the expansion order;
older builds that read up to `order * h` did not truncate the same input at
fixed `h`. Re-converge rather than rescaling those tables.
