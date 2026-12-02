# Electronic Floquet performance: current probe and historical measurements

**Current implementation.** `Model::floquet_effective_model` and its
`CollinearModel` counterpart use the finite-order Bernoulli recurrence; there
is no separate low-order production solver. Workers process disjoint ranges
of spatial FFT slices. The in-slice FFTs and recurrence over points are
serial within each range; the inverse along the last physical axis can run in
parallel across independent columns. Consecutive positive orders at fixed input
cutoff can share one highest-order recurrence; different cutoffs can share
compatible forward FFTs, not the recurrence coefficients. Measure your own grid,
order, `harmonic_max` and worker counts; this schedule is not always faster.
See [Measure the current implementation](#measure-the-current-implementation).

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
**the current kernel no longer parallelizes points inside a slice**. The
combined A/B compared builds differing only at those two sites, with three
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
