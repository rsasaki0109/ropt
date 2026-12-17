#!/usr/bin/env sh
# Local preview of the GitHub Pages playground (mirrors .github/workflows/pages.yml).
set -eu
cd "$(dirname "$0")/.."
cargo build -p ropt-web --target wasm32-unknown-unknown --release --locked
mkdir -p site/data
cp target/wasm32-unknown-unknown/release/ropt_web.wasm site/
cp crates/ropt/tests/data/loop_se2.g2o site/data/loop4.g2o
cp benchmarks/results/real_isam2/intel-vertigo943-original.g2o site/data/intel943.g2o
cp benchmarks/results/csail_real_isam2/csail-se-sync1045-original.g2o site/data/csail1045.g2o
python3 benchmarks/batch_gtsam/prepare_datasets.py site/data/bench
echo "Serve with: python3 -m http.server -d site 8000  ->  http://localhost:8000"
