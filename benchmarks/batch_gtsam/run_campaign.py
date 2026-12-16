#!/usr/bin/env python3
"""Paired batch campaign: ropt LM vs native GTSAM LM / GN on the same seeded inputs.

Every variant runs in its own fresh process pinned to one CPU, in an order that
rotates every round. Each process discards `--warmup` solves and records
`--repeats` timed solves. Writes all samples to OUT/samples.jsonl and prints a
Markdown summary of per-variant medians.

Usage: run_campaign.py --data DIR --ropt BINARY --python GTSAM_PYTHON --out OUT
"""
import argparse
import json
import statistics
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS = ["intel943", "csail1045", "manhattan3500", "manhattan10000"]
TOLERANCES = {"default": 1e-5, "strict": 1e-10}


def variants(a, tolerance):
    """Map variant name to (program prefix, options); the input path goes between."""
    t, common = str(tolerance), ["--repeats", str(a.repeats), "--warmup", str(a.warmup)]
    ropt = ([a.ropt], ["--cost-tolerance", t] + common)
    gtsam = ([a.python, str(HERE / "gtsam_batch.py")],
             ["--relative-tolerance", t, "--absolute-tolerance", t] + common)
    return {
        "ropt-lm": (ropt[0], ropt[1] + ["--initial-damping", "1e-8"]),
        "ropt-lm-default-damping": (ropt[0], ropt[1] + ["--initial-damping", "1e-3"]),
        "gtsam-lm": (gtsam[0], gtsam[1] + ["--algorithm", "lm"]),
        "gtsam-gn": (gtsam[0], gtsam[1] + ["--algorithm", "gn"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ropt", required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--cpu", default="0")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    samples = []
    with open(out / "samples.jsonl", "w") as log:
        for dataset in DATASETS:
            path = str(Path(a.data) / f"{dataset}.g2o")
            for tol_name, tol in TOLERANCES.items():
                commands = variants(a, tol)
                names = list(commands)
                for r in range(a.rounds):
                    order = names[r % len(names):] + names[:r % len(names)]
                    for name in order:
                        program, options = commands[name]
                        cmd = ["taskset", "-c", a.cpu] + program + [path] + options
                        text = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
                        for line in text.splitlines():
                            s = json.loads(line)
                            s.update(variant=name, dataset=dataset, tolerance=tol_name, round=r)
                            samples.append(s)
                            log.write(json.dumps(s) + "\n")
                print(f"done {dataset} {tol_name}", flush=True)
    print()
    print("| Dataset | Tolerance | ropt LM | ropt LM (default λ0) | GTSAM LM | GTSAM GN | best GTSAM / ropt | ropt faster rounds |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for dataset in DATASETS:
        for tol_name in TOLERANCES:
            med, rounds = {}, {}
            for name in ["ropt-lm", "ropt-lm-default-damping", "gtsam-lm", "gtsam-gn"]:
                xs = [s for s in samples if s["dataset"] == dataset and s["tolerance"] == tol_name and s["variant"] == name]
                med[name] = statistics.median(s["seconds"] for s in xs)
                rounds[name] = {r: statistics.median(s["seconds"] for s in xs if s["round"] == r) for r in range(a.rounds)}
            best = min(med["gtsam-lm"], med["gtsam-gn"])
            wins = sum(rounds["ropt-lm"][r] < min(rounds["gtsam-lm"][r], rounds["gtsam-gn"][r]) for r in range(a.rounds))
            ms = lambda v: f"{1000 * v:.1f} ms"
            print(f"| {dataset} | {tol_name} | {ms(med['ropt-lm'])} | {ms(med['ropt-lm-default-damping'])} | {ms(med['gtsam-lm'])} | {ms(med['gtsam-gn'])} | {best / med['ropt-lm']:.2f}x | {wins}/{a.rounds} |")


if __name__ == "__main__":
    main()
