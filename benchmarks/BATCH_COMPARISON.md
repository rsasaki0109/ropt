# Batch SE2 pose graphs: ropt vs GTSAM vs Ceres

This extends the [ropt vs GTSAM study](BATCH_GTSAM.md) with
[Ceres Solver](http://ceres-solver.org/) 2.2.0. All three solve the same seeded
2D pose graphs in batch, with every measurement available up front. The results
are also in the playground's
[vs GTSAM & Ceres tab](https://rsasaki0109.github.io/ropt/#bench), which can
run ropt's WebAssembly build on the same inputs in your browser.

## Solvers

| Variant | What runs |
| --- | --- |
| ropt LM | `LoadedPoseGraph2::recommended_options()`: LM with λ₀ = 1e-8, analytic SE2 Jacobians, sparse LDLᵀ under block minimum-degree ordering |
| GTSAM LM / GN | GTSAM 4.3.0 PyPI wheel (single-threaded, no TBB), `LevenbergMarquardtOptimizer` / `GaussNewtonOptimizer`, defaults apart from tolerances ([driver](batch_gtsam/gtsam_batch.py)) |
| Ceres LM (default) | Ceres 2.2.0 Ubuntu package, `SPARSE_NORMAL_CHOLESKY` with SuiteSparse CHOLMOD, one thread, autodiff, default initial trust region 1e4 ([driver](batch_ceres/ceres_batch.cpp)) |
| Ceres LM (tuned) | the same, with analytic Jacobians and initial trust region 1e8 |

The Ceres driver uses exactly ropt's residual: g2o measurement coordinates,
whitened by the upper Cholesky factor of the information matrix, with the
smallest vertex held constant. Initial and final costs therefore match ropt's
to all printed digits. Scoring a Ceres solution with ropt's objective reproduces
Ceres's reported cost, for example 273.23055580096 on Intel943. The tuned trust
region of 1e8 corresponds roughly to ropt's λ₀ = 1e-8, since Ceres's LM damping
is the inverse of its trust-region radius. It is the same fix ropt uses for pose
chains, and it gives Ceres a fair comparison.

Ceres's `function_tolerance` and ropt's `cost_tolerance` both bound the relative
cost decrease. GTSAM gets the value as both its relative and absolute error
tolerance. Gradient and parameter tolerances in Ceres are 1e-10. All variants
are capped at 100 iterations, and none reached the cap.

## Results

Medians in milliseconds over two independent campaigns. Each campaign runs
5 rounds × 3 timed solves per variant, so each cell has 30 solves. Every variant
runs in a fresh process pinned to CPU 0, the order rotates each round, and one
warm-up solve per process is discarded ([runner](batch_gtsam/run_campaign.py)).
The ×-values are time relative to ropt, where above 1 means ropt is faster. The
parenthesised counts are paired rounds, out of 10, in which ropt's median beat
that solver's.

| Dataset | Tol. | ropt LM | GTSAM LM | GTSAM GN | Ceres default | Ceres tuned |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Intel943 | 1e-5 | 14.8 | 28.4 1.92x (10) | 23.4 1.58x (10) | 14.6 0.98x (4) | 9.5 0.64x (0) |
| Intel943 | 1e-10 | 17.4 | 43.7 2.51x (10) | 35.9 2.07x (10) | 19.3 1.11x (9) | 11.9 0.68x (0) |
| CSAIL1045 | 1e-5 | 12.1 | 28.7 2.38x (10) | 21.3 1.77x (10) | 23.3 1.93x (10) | 8.8 0.73x (0) |
| CSAIL1045 | 1e-10 | 15.4 | 33.7 2.18x (10) | 25.5 1.65x (10) | 26.0 1.69x (10) | 11.0 0.71x (0) |
| Manhattan3500 | 1e-5 | 39.2 | 112 2.87x (10) | 81.4 2.08x (10) | 55.3 1.41x (10) | 27.2 0.69x (0) |
| Manhattan3500 | 1e-10 | 49.4 | 149 3.01x (10) | 108 2.19x (10) | 67.4 1.36x (10) | 35.2 0.71x (0) |
| Manhattan10000 | 1e-5 | 178 | 465 2.62x (10) | 347 1.95x (10) | 391 2.20x (10) | 125 0.70x (0) |
| Manhattan10000 | 1e-10 | 219 | 565 2.58x (10) | 407 1.86x (10) | 506 2.32x (10) | 164 0.75x (0) |

- **GTSAM:** ropt is faster in all 160 paired rounds, by 1.58x–3.01x.
- **Ceres default:** ropt is faster on CSAIL and both Manhattan worlds
  (1.36x–2.32x, 60 of 60 rounds), and on Intel943 at 1e-10 (1.11x, 9 of 10
  rounds). Intel943 at 1e-5 is a tie: 0.98x, with ropt winning 4 of 10 rounds.
- **Ceres tuned:** Ceres is faster everywhere. ropt takes 1.33x–1.56x its time
  and wins no rounds. Both do the same number of linear solves. Ceres's reported
  iteration count omits a final computed step that its function tolerance
  rejects; `CERES_TRACE=1` prints the full trace. The gap is per-iteration cost:
  on Manhattan10000 at 1e-10, about 31 ms per step for ropt against 23 ms for
  Ceres, which uses CHOLMOD's supernodal Cholesky with BLAS kernels.

The archived samples are in
[`results/batch_three_way`](results/batch_three_way) (`primary/`,
`confirmation/`). The two campaigns rank the solvers identically on every row.
ropt's own medians agree within 6% between them. Some other medians differ by
up to 18% (GTSAM GN on Intel943 at 1e-5), so this cloud machine was noisier for
those processes. The paired round counts are robust to that.
[`before_supernodal/`](results/batch_three_way/before_supernodal) holds the first
campaigns, run before the changes below. There, ropt took 1.45x–1.9x tuned
Ceres's time and lost to default Ceres on Intel943.

## Accuracy

At tolerance 1e-10, ropt and both Ceres variants reach the same cost on every
dataset to at least 9 significant digits. Examples are Intel943 273.2305558 and
Manhattan10000 2833.356181. At 1e-5, default Ceres stops early on
Manhattan10000: its median cost is 2833.40 against ropt's 2833.356. Tuned Ceres
stops at 2833.38 there. So the Manhattan10000 1e-5 row favours Ceres slightly,
and the 1e-10 row is the equal-accuracy comparison. GTSAM minimises its own
Pose2-local objective; the [GTSAM study](BATCH_GTSAM.md#accuracy) covers that
cross-check.

## Changes in ropt measured here

All three leave the factor values bit-for-bit unchanged; every dataset reaches
the identical final cost in the same number of iterations.

1. **Elimination-tree symbolic analysis.** Each column's pattern is merged only
   into its elimination-tree parent instead of every later row of the column.
   The fill is the same by the standard elimination-tree argument.
2. **Supernodal numeric updates.** Symbolic analysis records fundamental
   supernodes: consecutive elimination-tree parents with identical patterns,
   such as the three coordinates of a pose. Each supernode's Schur update to its
   trailing rows is gathered into dense panels and scattered through one
   relative-index map per (supernode, target column). Previously there was one
   destination search per scalar column, and a finiteness branch on every flop.
   Every factor entry still receives `value += -l * a` from one column at a
   time, in ascending column order, so the arithmetic is unchanged. The optional
   update plan now stores these relative maps under the same `max_entries`
   budget.
3. **Assembly reuse.** Without a stored assembly plan, the residual rows of one
   factor share a support and reuse the first row's destinations.

Single A/B observations against `main` at 1e-10 (not part of the campaigns):
Manhattan10000 went from 287 ms to 205 ms, Manhattan3500 from 63 ms to 49 ms,
and Intel943 from 18.9 ms to 17.0 ms. On Manhattan10000, the remaining profile
is about 38% numeric factorization, 28% linearization (allocating analytic
factor callbacks and double-double whitening) and 20% symbolic analysis and
ordering. Analysis runs twice there, because log-map Jacobian entries
proportional to the residual angle are exactly zero at dead-reckoning seeds.
`CsrMatrix` never stores zeros, so the sparsity pattern changes after the first
step.

## Browser (WebAssembly) runs

The playground's **Run ropt in this browser** button runs the same inputs with
the same options through ropt's `wasm32-unknown-unknown` build. It uses the
`pg_bench_prepare` / `pg_bench_solve` ABI, and a test checks it against the
native Intel943 result. In headless Chromium on the benchmark machine, it
reached the same final costs at 1.2x–1.6x native time (Intel943 at 1e-10:
23 ms against 19 ms, before the supernodal change). These runs are not pinned or paired, so read them only
against the native ropt bar, not across solvers.

## Scope and limits

- Every solver is single-threaded, with generic distribution builds (Ubuntu
  `libceres-dev` and the GTSAM PyPI wheel) on a 4-vCPU cloud Xeon @ 2.10GHz.
  Ceres can use several threads and other linear solvers, and GTSAM can use TBB;
  neither was tried.
- Only `ceres::Solve` and GTSAM's `optimize()` are timed. Problem construction
  and parsing are excluded for all three solvers.
- Ceres's analytic Jacobian is the hand-written cost function in the driver,
  equivalent to ropt's analytic SE2 Jacobian.
- This is batch optimization only. For incremental (iSAM2-style) comparisons, see
  [REAL_ISAM2](REAL_ISAM2.md) and [CURRENT_NATIVE_ISAM2](CURRENT_NATIVE_ISAM2.md).

## Reproduce

```sh
sudo apt-get install -y libceres-dev cmake
cmake -S benchmarks/batch_ceres -B /tmp/ropt-ceres-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/ropt-ceres-build
python3 -m venv /tmp/gtsam-venv && /tmp/gtsam-venv/bin/pip install gtsam==4.3.0
python3 benchmarks/batch_gtsam/prepare_datasets.py /tmp/ropt-batch-data
cargo build -p ropt --example benchmark_batch_se2 --release --locked
python3 benchmarks/batch_gtsam/run_campaign.py --data /tmp/ropt-batch-data \
  --ropt target/release/examples/benchmark_batch_se2 \
  --python /tmp/gtsam-venv/bin/python --ceres /tmp/ropt-ceres-build/ceres_batch \
  --out /tmp/ropt-batch-campaign/primary
# Playground data for the comparison tab:
python3 benchmarks/batch_gtsam/site_summary.py site/benchmarks.json \
  benchmarks/results/batch_gtsam/cross_check.jsonl \
  benchmarks/results/batch_three_way/primary benchmarks/results/batch_three_way/confirmation
```

Keep the machine otherwise idle during campaigns. A parallel `cargo` build once
inflated ropt's Intel943 median by 50% in a discarded run.
