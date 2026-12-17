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
| Intel943 | 1e-5 | 17.1 | 26.9 1.58x (10) | 21.5 1.26x (10) | 13.7 0.80x (0) | 9.1 0.53x (0) |
| Intel943 | 1e-10 | 19.3 | 41.2 2.14x (10) | 33.8 1.76x (10) | 18.1 0.94x (4) | 10.9 0.57x (0) |
| CSAIL1045 | 1e-5 | 11.9 | 25.2 2.12x (10) | 18.5 1.56x (10) | 21.5 1.81x (10) | 8.0 0.67x (0) |
| CSAIL1045 | 1e-10 | 14.7 | 31.3 2.12x (10) | 23.2 1.57x (10) | 24.0 1.63x (10) | 10.2 0.69x (0) |
| Manhattan3500 | 1e-5 | 42.2 | 107 2.54x (10) | 82.7 1.96x (10) | 52.0 1.23x (9) | 25.9 0.61x (0) |
| Manhattan3500 | 1e-10 | 57.8 | 133 2.30x (10) | 98.4 1.70x (10) | 62.2 1.08x (10) | 30.9 0.54x (0) |
| Manhattan10000 | 1e-5 | 194 | 458 2.37x (10) | 349 1.81x (10) | 394 2.03x (10) | 127 0.66x (0) |
| Manhattan10000 | 1e-10 | 249 | 560 2.25x (10) | 399 1.60x (10) | 526 2.11x (10) | 163 0.65x (0) |

- **GTSAM:** ropt is faster in all 160 paired rounds, by 1.26x–2.54x.
- **Ceres default:** ropt is faster on CSAIL and both Manhattan worlds
  (1.08x–2.11x, 59 of 60 rounds). It is slower on Intel943: 0.80x at 1e-5, and
  0.94x at 1e-10, where ropt won 4 of 10 rounds.
- **Ceres tuned:** Ceres is faster everywhere. ropt takes 1.45x–1.9x its time
  and wins no rounds. Iteration counts are similar: on Manhattan10000 at 1e-10
  both take 7. The gap is per-iteration cost, about 35 ms for ropt against
  23 ms for Ceres. Ceres factors with CHOLMOD's supernodal Cholesky.

The archived samples are in
[`results/batch_three_way`](results/batch_three_way) (`primary/`,
`confirmation/`). The two campaigns rank the solvers identically on every row, and every median agrees within 11%. The largest gap is default Ceres on CSAIL1045.

## Accuracy

At tolerance 1e-10, ropt and both Ceres variants reach the same cost on every
dataset to at least 9 significant digits. Examples are Intel943 273.2305558 and
Manhattan10000 2833.356181. At 1e-5, default Ceres stops early on
Manhattan10000: its median cost is 2833.40 against ropt's 2833.356. Tuned Ceres
stops at 2833.38 there. So the Manhattan10000 1e-5 row favours Ceres slightly,
and the 1e-10 row is the equal-accuracy comparison. GTSAM minimises its own
Pose2-local objective; the [GTSAM study](BATCH_GTSAM.md#accuracy) covers that
cross-check.

## Change in ropt measured here

Symbolic sparse LDLᵀ analysis now merges each column's pattern only into its
elimination-tree parent. Previously it merged into every later row of the
column. The fill pattern is the same by the standard elimination-tree argument,
so factors are bit-for-bit unchanged and every test passes as before. On
Manhattan10000 at 1e-10, ropt went from about 0.31 s to 0.27 s in paired A/B
runs against `main`; Intel943 went from about 17.1 ms to 14.9 ms. Symbolic
analysis had been about 20% of ropt's profile on Manhattan10000.

## Browser (WebAssembly) runs

The playground's **Run ropt in this browser** button runs the same inputs with
the same options through ropt's `wasm32-unknown-unknown` build. It uses the
`pg_bench_prepare` / `pg_bench_solve` ABI, and a test checks it against the
native Intel943 result. In headless Chromium on the benchmark machine, it
reached the same final costs at 1.2x–1.6x native time (Intel943 at 1e-10:
23 ms against 19 ms). These runs are not pinned or paired, so read them only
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
