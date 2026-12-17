# Batch SE2 pose graphs: ropt vs GTSAM

> A later [three-way comparison](BATCH_COMPARISON.md) adds Ceres 2.2.0 and
> re-measures all solvers after a symbolic-analysis speedup in ropt.

This study compares complete batch optimization of 2D pose graphs: every
measurement is available up front and solved from the same seeds. ropt uses
Levenberg–Marquardt (LM) with analytic SE2 Jacobians and sparse LDLᵀ under block
minimum-degree ordering. GTSAM 4.3.0 (PyPI wheel, single-threaded, no TBB) runs
its `LevenbergMarquardtOptimizer` and `GaussNewtonOptimizer` with default
parameters apart from the stated tolerances. This is not an incremental (iSAM2)
comparison; see [REAL_ISAM2](REAL_ISAM2.md) and
[CURRENT_NATIVE_ISAM2](CURRENT_NATIVE_ISAM2.md) for those.

## Results

The table shows medians in milliseconds over 5 rounds × 3 timed solves. Each
solver runs in a fresh process pinned to CPU 0, the variant order rotates every
round, and one warm-up solve per process is discarded. "Rounds" counts the rounds
where ropt's median beat both GTSAM optimizers in that same round.

Primary campaign:

| Dataset | Tolerance | ropt LM | ropt LM, default λ₀ | GTSAM LM | GTSAM GN | Best GTSAM / ropt | Rounds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intel943 | 1e-5 | 16.6 | 28.5 | 29.1 | 23.3 | 1.40x | 5/5 |
| Intel943 | 1e-10 | 19.7 | 34.4 | 43.1 | 37.1 | 1.89x | 5/5 |
| CSAIL1045 | 1e-5 | 12.2 | 29.6 | 28.0 | 20.9 | 1.72x | 5/5 |
| CSAIL1045 | 1e-10 | 15.5 | 32.2 | 34.7 | 25.4 | 1.64x | 5/5 |
| Manhattan3500 | 1e-5 | 51.4 | 101.3 | 103.7 | 78.5 | 1.53x | 5/5 |
| Manhattan3500 | 1e-10 | 63.9 | 116.2 | 127.8 | 96.7 | 1.51x | 5/5 |
| Manhattan10000 | 1e-5 | 237.4 | 509.6 | 416.8 | 314.5 | 1.32x | 5/5 |
| Manhattan10000 | 1e-10 | 290.5 | 592.6 | 496.9 | 367.5 | 1.27x | 5/5 |

Independent confirmation campaign (same protocol, separate run):

| Dataset | Tolerance | ropt LM | ropt LM, default λ₀ | GTSAM LM | GTSAM GN | Best GTSAM / ropt | Rounds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intel943 | 1e-5 | 17.6 | 29.3 | 29.3 | 22.6 | 1.29x | 5/5 |
| Intel943 | 1e-10 | 18.7 | 33.1 | 43.7 | 36.0 | 1.93x | 5/5 |
| CSAIL1045 | 1e-5 | 12.1 | 28.9 | 26.2 | 20.6 | 1.70x | 5/5 |
| CSAIL1045 | 1e-10 | 15.3 | 32.6 | 35.0 | 26.1 | 1.70x | 5/5 |
| Manhattan3500 | 1e-5 | 46.4 | 101.9 | 102.3 | 79.6 | 1.71x | 5/5 |
| Manhattan3500 | 1e-10 | 62.7 | 110.7 | 123.8 | 95.7 | 1.53x | 5/5 |
| Manhattan10000 | 1e-5 | 238.8 | 520.6 | 431.4 | 310.1 | 1.30x | 5/5 |
| Manhattan10000 | 1e-10 | 296.0 | 592.4 | 503.6 | 375.7 | 1.27x | 5/5 |

ropt beats the faster GTSAM optimizer in all **80/80 paired rounds**, by
**1.27x–1.93x** on medians. This holds with
[`LoadedPoseGraph2::recommended_options()`](../crates/ropt/src/g2o.rs), whose
initial damping is `1e-8`. With the generic `Options::default()` damping
(`1e-3`), ropt is slower than GTSAM Gauss–Newton on every case, as the
"default λ₀" column shows.

## What changed in ropt

1. **Initial damping for pose graphs.** ropt damps the diagonal relatively:
   `H_kk += λ·max(H_kk, 1)`. Long pose chains have normal-matrix eigenvalues
   around 1e-6 of the diagonal. The default `λ₀ = 1e-3` therefore suppresses the
   global bending modes, so LM needed 7–20 trials, all accepted with gain ratio
   ρ≈1, where GTSAM needed 3–6. Starting at `1e-8` gives 3–8 trials.
   `LoadedPoseGraph2::recommended_options()` packages this with block ordering
   and suitable linear-residual checks; the benchmark driver, CI smoke run and
   playground use it. The generic `Options::default()` keeps `1e-3`. Setting it
   to `1e-8` globally was tried and rejected: three tests and two CI examples
   failed (fixed-lag smoothing and the iSAM batch reference). On nearly linear
   problems the first step reaches the optimum, the next trial is rejected by
   roundoff, and LM reports `NoProgress` instead of convergence.
2. **Planless sparse LDLᵀ updates.** When a factor's Schur-update plan exceeds
   the `max_entries` budget (Manhattan3500/10000 under the default 1e6), each
   update used to binary-search its destination over the whole column, which was
   about 39% of the instructions on Manhattan10000. The update now locates
   destinations the same way the planner does: each search resumes after the
   previous destination, and contiguous suffixes need no search. Destinations and
   arithmetic order are identical, so factors are bit-for-bit unchanged; the
   existing plan/search equality tests and a new sparse loop-graph test check this.
   With `λ₀ = 1e-8`, Manhattan10000 went from about 0.40 s to 0.24 s in a single
   observation (not part of the campaigns).

## Accuracy

Both solvers minimise slightly different objectives. ropt's SE2 residual uses g2o
measurement coordinates, while GTSAM's `BetweenFactor<Pose2>` uses its Pose2 local
coordinates. Initial costs therefore differ a little, for example CSAIL
1.109e6 versus 1.072e6. [`cross_check.py`](batch_gtsam/cross_check.py) scores
both final pose sets under both objectives
([results](results/batch_gtsam/cross_check.jsonl), against GTSAM GN):

- **Tolerance 1e-10:**
  - Intel943 and Manhattan3500/10000: the two solutions agree to at most
    9.1e-5 in position. Each solution's cost is within 7e-8 of the other's
    (at most 3e-10 relative) under both objectives.
  - CSAIL1045: the solutions differ by 2.5e-3 in position. Each is optimal for
    its own objective and worse by about 9e-3 under the other's, so this gap
    reflects the different residual coordinates, not convergence.
- **Tolerance 1e-5:**
  - Manhattan10000: ropt stops earlier than GTSAM, with cost about 4.3e-5
    higher under both objectives (1.5e-8 relative). The solutions differ by up
    to 0.22 in position along a nearly flat mode, so this row is not an
    equal-accuracy comparison. The 1e-10 row is, and ropt still wins it 1.27x.
  - The other three datasets behave as at 1e-10.

## Inputs

[`prepare_datasets.py`](batch_gtsam/prepare_datasets.py) writes the seeded inputs:

- **Intel943**: the recorded graph from `results/real_isam2`, with its provided
  seeds.
- **CSAIL1045**: the recorded edges from `results/csail_real_isam2`, seeded by
  composing the original sequential odometry, because the file has no vertices.
- **Manhattan3500 / Manhattan10000**: deterministic synthetic grid walks (seeds
  3500 and 10000) with odometry noise σt = 0.05 and σθ = 0.01, and
  place-recognition closures. Their seeds are dead reckoning.

ropt fixes the smallest vertex. GTSAM anchors it with a 1e-8 prior. MIT1228 is
excluded: from its all-zero seeds, GTSAM GN raises `IndeterminateSystemException`,
GTSAM LM makes no progress, and ropt does not converge within 200 trials.

## Scope and limits

- GTSAM is the PyPI 4.3.0 wheel, called from Python. Only optimizer construction
  and `optimize()` are timed, as one native call, so Python overhead is
  negligible. The wheel uses generic compiler flags; a natively built GTSAM with
  `-march=native`, TBB or a different ordering may be faster. METIS ordering was
  slower here (0.50 s versus 0.45 s on Manhattan10000, LM).
- ropt is a generic x86-64 release build (Rust 1.99.0). Both run single-threaded
  on a 4-vCPU cloud Xeon @ 2.10GHz. Cloud timing varies; GTSAM GN on
  Manhattan10000 ranged from about 0.31 s to 0.41 s across exploratory runs.
- The recommended options relax sparse LDLᵀ's linear-residual check to an
  absolute tolerance of 1e-9 and a relative tolerance of 1e-10. With the generic
  absolute 1e-12, CSAIL at tolerance 1e-10 fails with `LinearResidualTooLarge`
  (1.3e-12) under the default damping, because information weights near 1e5 put
  roundoff above that threshold.
- Parsing and graph construction are excluded for both solvers. Peak memory is
  not measured.
- This is batch optimization only. It says nothing about incremental latency,
  where native iSAM2 still has better P99 and maximum latency
  ([CURRENT_NATIVE_ISAM2](CURRENT_NATIVE_ISAM2.md)).

## Reproduce

```sh
python3 -m venv /tmp/gtsam-venv && /tmp/gtsam-venv/bin/pip install gtsam==4.3.0
python3 benchmarks/batch_gtsam/prepare_datasets.py /tmp/ropt-batch-data
cargo build -p ropt --example benchmark_batch_se2 --release --locked
python3 benchmarks/batch_gtsam/run_campaign.py --data /tmp/ropt-batch-data \
  --ropt target/release/examples/benchmark_batch_se2 \
  --python /tmp/gtsam-venv/bin/python --out /tmp/ropt-batch-campaign/primary
```

Raw samples are in [`results/batch_gtsam`](results/batch_gtsam): `primary/` and
`confirmation/` hold every timed solve with its iteration count and final cost.
