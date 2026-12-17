#!/usr/bin/env python3
"""Summarize archived three-way batch campaigns into site/benchmarks.json for
the playground's "vs GTSAM & Ceres" tab.

Medians pool every timed solve of all given campaign directories. GTSAM's final
cost is in its own Pose2 objective, so its solution's ropt-objective score is
taken from cross_check.jsonl (same inputs and tolerances).

Pose/edge counts are read from the prepared inputs in /tmp/ropt-batch-data
(prepare_datasets.py), which must exist.

Usage: site_summary.py OUT.json CROSS_CHECK.jsonl CAMPAIGN_DIR [CAMPAIGN_DIR ...]
"""
import json
import statistics
import sys
from pathlib import Path

DATASETS = [
    ("intel943", "Intel Research Lab (recorded)"),
    ("csail1045", "MIT CSAIL (recorded, odometry seeds)"),
    ("manhattan3500", "Manhattan 3500 (synthetic)"),
    ("manhattan10000", "Manhattan 10000 (synthetic)"),
]
VARIANTS = [
    ("ropt-lm", "ropt LM", "ropt", False, "recommended pose-graph options, analytic Jacobians"),
    ("gtsam-lm", "GTSAM 4.3 LM", "gtsam", False, "LevenbergMarquardtOptimizer, default λ0"),
    ("gtsam-gn", "GTSAM 4.3 Gauss–Newton", "gtsam", True, "GaussNewtonOptimizer"),
    ("ceres-lm", "Ceres 2.2 LM (default)", "ceres", False, "autodiff, default trust region 1e4"),
    ("ceres-lm-tuned", "Ceres 2.2 LM (tuned)", "ceres", True, "analytic Jacobians, initial trust region 1e8"),
]
TOLERANCES = {"default": 1e-5, "strict": 1e-10}


def main():
    out, cross, dirs = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
    samples = [dict(json.loads(l), campaign=i) for i, d in enumerate(dirs) for l in open(Path(d) / "samples.jsonl")]
    gtsam_ropt_cost = {}
    for l in open(cross):
        c = json.loads(l)
        tol = next(k for k, v in TOLERANCES.items() if abs(v - c["tolerance"]) < 1e-15)
        gtsam_ropt_cost[(c["input"].removesuffix(".g2o"), tol)] = c["gtsam_solution"]["ropt_objective"]
    results, wins = {}, {}
    for tol in TOLERANCES:
        results[tol], wins[tol] = {}, {}
        for ds, _ in DATASETS:
            res = {}
            for vid, *_ in VARIANTS:
                xs = [s for s in samples if s["dataset"] == ds and s["tolerance"] == tol and s["variant"] == vid]
                r = {
                    "ms": round(1000 * statistics.median(s["seconds"] for s in xs), 3),
                    "iterations": statistics.median(s["iterations"] for s in xs),
                    "cost": statistics.median(s["final_cost"] for s in xs),
                    "samples": len(xs),
                    "objective": "gtsam" if vid.startswith("gtsam") else "ropt",
                }
                if vid.startswith("gtsam"):
                    r["ropt_cost"] = gtsam_ropt_cost.get((ds, tol))
                res[vid] = r
            results[tol][ds] = res
            # Rounds (campaign, round) where ropt's per-round median beats each opponent's.
            keys = sorted({(s["campaign"], s["round"]) for s in samples})
            def med(vid, key):
                return statistics.median(s["seconds"] for s in samples if s["dataset"] == ds and s["tolerance"] == tol
                                         and s["variant"] == vid and (s["campaign"], s["round"]) == key)
            wins[tol][ds] = {"rounds": len(keys), "faster_than": {
                v[0]: sum(med("ropt-lm", k) < med(v[0], k) for k in keys) for v in VARIANTS[1:]}}
    datasets = []
    for ds, label in DATASETS:
        lines = (Path("/tmp/ropt-batch-data") / f"{ds}.g2o").read_text().splitlines()
        datasets.append({"id": ds, "label": label, "file": f"data/bench/{ds}.g2o",
                         "poses": sum(l.startswith("VERTEX") for l in lines),
                         "edges": sum(l.startswith("EDGE") for l in lines)})
    json.dump({
        "meta": [
            "ropt (this repository) vs GTSAM 4.3.0 (PyPI wheel, C++ optimizer) vs Ceres 2.2.0 (Ubuntu package, SuiteSparse CHOLMOD).",
            "Ceres uses exactly ropt's residual, so its costs are directly comparable; GTSAM uses Pose2 local coordinates.",
            "\"Tuned\" Ceres starts with a large trust region (like ropt's λ0 = 1e-8) and analytic Jacobians.",
            "<a href=\"https://github.com/rsasaki0109/ropt/blob/main/benchmarks/BATCH_COMPARISON.md\" target=\"_blank\" rel=\"noopener\">Method, accuracy checks and raw samples ↗</a>",
        ],
        "tolerances": TOLERANCES,
        "datasets": datasets,
        "variants": [{"id": v, "label": l, "family": f, "alt": a, "detail": d} for v, l, f, a, d in VARIANTS],
        "results": results,
        "wins": wins,
    }, open(out, "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
