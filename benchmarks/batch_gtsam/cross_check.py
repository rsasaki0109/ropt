#!/usr/bin/env python3
"""Evaluate both final pose sets under both objectives and report their gap.

ropt's SE2 residual uses g2o measurement coordinates; GTSAM's BetweenFactor uses
its Pose2 local coordinates, so the two optima differ slightly. Each solution is
scored by both objectives (initial cost of a one-trial ropt solve, GTSAM error).
Usage: cross_check.py INPUT.g2o ROPT_POSES.g2o GTSAM_POSES.g2o ROPT_BINARY
"""
import json
import math
import subprocess
import sys
import tempfile

import gtsam


def with_vertices(input_text, poses_text):
    edges = [l for l in input_text.splitlines() if not l.startswith("VERTEX")]
    return poses_text.rstrip("\n") + "\n" + "\n".join(edges) + "\n"


def ropt_cost(binary, text):
    with tempfile.NamedTemporaryFile("w", suffix=".g2o", delete=False) as f:
        f.write(text)
    out = subprocess.run([binary, f.name, "--repeats", "1", "--warmup", "0", "--max-iterations", "1"],
                         check=True, capture_output=True, text=True).stdout
    return json.loads(out.splitlines()[0])["initial_cost"]


def gtsam_cost(input_path, poses_text):
    graph, _ = gtsam.readG2o(input_path, False)
    values = gtsam.Values()
    for line in poses_text.splitlines():
        _, key, x, y, t = line.split()
        values.insert(int(key), gtsam.Pose2(float(x), float(y), float(t)))
    return graph.error(values)


def poses(text):
    return {int(l.split()[1]): tuple(map(float, l.split()[2:5])) for l in text.splitlines()}


def main():
    input_path, ropt_path, gtsam_path, binary = sys.argv[1:5]
    source = open(input_path).read()
    r, g = open(ropt_path).read(), open(gtsam_path).read()
    pr, pg = poses(r), poses(g)
    gap = max(math.hypot(pr[k][0] - pg[k][0], pr[k][1] - pg[k][1]) for k in pr)
    print(json.dumps({
        "input": input_path,
        "ropt_solution": {"ropt_objective": ropt_cost(binary, with_vertices(source, r)), "gtsam_objective": gtsam_cost(input_path, r)},
        "gtsam_solution": {"ropt_objective": ropt_cost(binary, with_vertices(source, g)), "gtsam_objective": gtsam_cost(input_path, g)},
        "max_position_gap": gap,
    }))


if __name__ == "__main__":
    main()
