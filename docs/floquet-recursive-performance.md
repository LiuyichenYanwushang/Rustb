# Recursive Floquet kernel: what was optimized, what worked, what did not

Measured record for the Floquet van Vleck effective-model kernels: the
optimized order-0–3 assembly and the experimental finite-order Bernoulli
recursion in `src/floquet/kspace/recursive.rs`. Every number below is from this machine
unless a different one is stated. Negative results are kept on purpose: several
plausible optimizations made things slower and were reverted.

Branch: `floquet-recursive-orders`. Baseline model: the graphene + kagome PT
antiferromagnet (`examples/floquet_kagome_afm_bench.rs`), expressed as a
`CollinearModel` because the model has no SOC.

## Test setup

| item | value |
|---|---|
| host | WSL2, kernel 5.15.146.1-microsoft, i9-11900K (8 cores) |
| toolchain | rustc 1.100.0, release profile |
| BLAS | OpenBLAS 0.3.20 or Intel MKL, **always 1 thread** (`OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) |
| Rayon | default pool (8 threads) except where a single thread is stated |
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
| `6c7220c` | `CollinearModel::make_supercell` and `CollinearModel::floquet_effective_recursive_model` | unblocks the Collinear path, which is 5× faster than the equivalent spinful model |
| `701628d` | pairing branches hoisted out of the element loops; `work` shrinking for orders 0/1 | 2×2 32.6 → 26.5 ms, 3×3 108.0 → 80.4 ms, 4×4 434.9 → 429.9 ms (order 3, recursive) |

`harmonic_max` was 2 for every timing above. It is a single constant in the
benchmark; the residual difference between the optimized and recursive paths is
`0 / 1.13e-9 / 5.45e-9 eV` for orders 1/2/3, which is roundoff, not truncation.

## Collinear representation: the largest single win

Same physics, no SOC, two different storages:

| representation | states | order 3 effective model |
|---|---:|---:|
| spinful `Model<true, 2>` | 160 | 2478 ms |
| `CollinearModel<2>` | 2 × 80 | 479 ms |

The channel GEMMs are `2 × 80³` instead of `160³`, and the FFTs are `80²` per
channel instead of `160²`. Roughly 5× for free, with identical spectra.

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

Consequence: dispatch by order is defensible on performance grounds (order 1/2
specialized, order 3+ recursive), but the two paths use different `harmonic_max`
semantics, so mixing them inside one public entry point would change results for
non-bandlimited input. **Superseded by round 2 below**: the semantics are now
shared, the optimized path is faster at every measured order up to three, and
this paragraph is kept only as the record of why the unification was needed.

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
| `effective_cache_max(order, h)` | falls by order | `h` for every order, so the recursion and optimized branches of the sweep merge |

The pruned reads are not an approximation: a term with `|m'-m| > h` reads an
input harmonic that is exactly zero, so dropping it is exact. The optimized path
became cheaper *and* its result now equals the recursion's.

### Cross-path agreement (the real check)

`floquet::recursive_tests::recursive_and_optimized_paths_share_the_input_cutoff`
pins this on a spinful fixture for orders 0–3 and `h = 1, 2, 3`, comparing every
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

## Not implemented: harmonic-axis FFT

Estimate for one commutator at `h = 12`, `L = 25`, `n = 80`:

| step | complex multiply-adds |
|---|---:|
| pairwise GEMM (`k=12`) | ≈ 147 M |
| FFT pointwise GEMM (`L=25`) | ≈ 25.6 M |
| 3× FFTs (`n²·L log L`) | ≈ 2.2 M |
| transpose + gather | ≈ 1 M |
| **FFT total** | ≈ **29 M** |

About 5× fewer FLOPs, but `rustfft` on length-25 transforms has a large constant
and the frequency matrices need a layout change, so the realistic gain is 2–3×.

The blocker is sparsity. `H_m` comes from Bessel coefficients `J_m(α)`, which
vanish for `m > α`. With `α = 0.2` only `m = 0, ±1, ±2` are nonzero, so the
pairwise path does 25 pairs while FFT would transform all 25 frequency bins —
including the zero ones. The FFT is only a win when the input is dense over
`±h`, i.e. `α ≳ h`.

Correct gating therefore is not `h > 12` but

```
use FFT  iff  k_eff² > c · (2h + 1)
```

with `k_eff` the number of active blocks (`Series.nonzero` already tracks it) and
`c ≈ 2–4`. Current production settings (`h = 2`) are far from that regime.

## How to reproduce

```bash
export CARGO_TARGET_DIR="$PWD/target"
cargo build --locked --release --no-default-features --features openblas-system \
  --example floquet_kagome_afm_bench
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  target/release/examples/floquet_kagome_afm_bench
```

`examples/floquet_semantics_probe.rs` is the matched `(order, harmonic_max)`
probe used for the round-2 tables; `CELLS`, `ORDERS` and `HMAX` take
comma-separated lists, and orders above three report the recursion only:

```bash
MKL_NUM_THREADS=1 CELLS=1,2,3,4 ORDERS=1,2,3 HMAX=1,2,3 \
  target/release/examples/floquet_semantics_probe
```

The untracked `examples/floquet_scratch_profile.rs` is the single-configuration
PMU probe:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  CELLS=4 MODE=rec ORDER=3 COUNT=5 \
  target/release/examples/floquet_scratch_profile
perf stat -e cycles,instructions,cache-references,cache-misses \
  env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CELLS=4 MODE=rec ORDER=3 COUNT=1 \
  target/release/examples/floquet_scratch_profile
```

## Practical guidance

- **Use `CollinearModel` when there is no SOC.** It is the cheapest large win and
  it does not change the physics.
- **Use the optimized path for order ≤ 3.** After the round-2 unification it is
  faster than the recursion at every measured `(order, h)` and solves the same
  truncated Hamiltonian, so there is no longer a semantic reason to prefer the
  recursion there.
- **Use the recursive path only for order ≥ 4.** Pruned windows made it 1.6–2.1×
  faster at orders 4–6; the gain keeps growing with order.
- **Do not batch, do not merge the scans, do not add FFT below `α ≈ h`.** Each of
  these was measured to lose at production sizes.
- **Converge `h`, not `order * h`.** `harmonic_max` no longer widens the input
  reads, so old sweep tables computed with the previous convention are not
  comparable at the same `h`; re-converge instead of rescaling. The narrow
  window also changes the per-link time-grid fallback, whose DFT lengths depend
  on the requested window, so `h` scans are not bitwise monotone for those
  links; the Bessel path is unaffected because its ladder depends only on the
  link argument.
