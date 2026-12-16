#!/usr/bin/env python3
"""Time native GTSAM batch optimization of a seeded 2D g2o file.

Only optimizer construction + optimize() are timed (one native call each);
parsing and graph construction are excluded, matching the ropt driver.
The smallest vertex is anchored with a 1e-8 prior (ropt fixes it exactly).
Prints one JSON object per timed repeat.
"""
import argparse
import json
import time

import gtsam


def load(path):
    graph, initial = gtsam.readG2o(path, False)
    first = min(initial.keys())
    graph.add(gtsam.PriorFactorPose2(first, initial.atPose2(first), gtsam.noiseModel.Isotropic.Sigma(3, 1e-8)))
    return graph, initial


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--algorithm", choices=["lm", "gn", "dogleg"], default="lm")
    ap.add_argument("--relative-tolerance", type=float, default=1e-5)
    ap.add_argument("--absolute-tolerance", type=float, default=1e-5)
    ap.add_argument("--max-iterations", type=int, default=100)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--ordering", choices=["colamd", "metis"], default="colamd")
    ap.add_argument("--output", help="write optimized poses as g2o VERTEX_SE2 lines")
    a = ap.parse_args()
    graph, initial = load(a.input)
    for k in range(a.warmup + a.repeats):
        if a.algorithm == "lm":
            p = gtsam.LevenbergMarquardtParams()
            make = gtsam.LevenbergMarquardtOptimizer
        elif a.algorithm == "gn":
            p = gtsam.GaussNewtonParams()
            make = gtsam.GaussNewtonOptimizer
        else:
            p = gtsam.DoglegParams()
            make = gtsam.DoglegOptimizer
        p.setRelativeErrorTol(a.relative_tolerance)
        p.setAbsoluteErrorTol(a.absolute_tolerance)
        p.setMaxIterations(a.max_iterations)
        if a.ordering == "metis":
            p.setOrderingType("METIS")
        t0 = time.perf_counter()
        opt = make(graph, initial, p)
        result = opt.optimize()
        dt = time.perf_counter() - t0
        if k >= a.warmup:
            print(json.dumps({"solver": f"gtsam-{a.algorithm}", "input": a.input, "seconds": dt,
                              "initial_cost": graph.error(initial), "final_cost": graph.error(result),
                              "iterations": opt.iterations()}), flush=True)
    if a.output:
        with open(a.output, "w") as f:
            for key in sorted(result.keys()):
                q = result.atPose2(key)
                f.write(f"VERTEX_SE2 {key} {q.x():.17g} {q.y():.17g} {q.theta():.17g}\n")


if __name__ == "__main__":
    main()
