#!/usr/bin/env python3
"""Write the seeded 2D g2o inputs shared by the ropt and GTSAM batch benchmarks.

Recorded graphs come from benchmarks/results. CSAIL has no VERTEX records, so its
seeds compose the original sequential odometry. Synthetic Manhattan worlds are
deterministic (fixed seeds) noisy random walks with place-recognition closures.
"""
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def compose(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2]))


def between(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return (c * dx + s * dy, -s * dx + c * dy, wrap(b[2] - a[2]))


def seed_from_odometry(text):
    edges = [l.split() for l in text.splitlines() if l.startswith("EDGE_SE2")]
    odo = {int(e[1]): tuple(map(float, e[3:6])) for e in edges if int(e[2]) == int(e[1]) + 1}
    ids = sorted({int(e[1]) for e in edges} | {int(e[2]) for e in edges})
    poses = {ids[0]: (0.0, 0.0, 0.0)}
    for i in ids[1:]:
        poses[i] = compose(poses[i - 1], odo[i - 1])
    vertices = "".join(f"VERTEX_SE2 {i} {p[0]:.17g} {p[1]:.17g} {p[2]:.17g}\n" for i, p in poses.items())
    return vertices + "".join(" ".join(e) + "\n" for e in edges)


def manhattan(n, seed, sigma_t=0.05, sigma_r=0.01, closure=0.6):
    rng = random.Random(seed)
    half = round(max(3.0, 0.9 * math.sqrt(n)))
    truth, cell, heading = [(0.0, 0.0, 0.0)], (0, 0), 0
    dirs = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    for _ in range(1, n):
        r = rng.random()
        heading += 1 if r < 0.15 else (-1 if r < 0.30 else 0)
        for _ in range(4):
            dx, dy = dirs[heading % 4]
            if abs(cell[0] + dx) <= half and abs(cell[1] + dy) <= half:
                break
            heading += 1 if rng.random() < 0.5 else -1
        dx, dy = dirs[heading % 4]
        cell = (cell[0] + dx, cell[1] + dy)
        truth.append((float(cell[0]), float(cell[1]), wrap(heading * math.pi / 2)))
    lt, lr = sigma_t / 2, sigma_r / 2
    info = lambda t, r: f"{1/t**2:.17g} 0 0 {1/t**2:.17g} 0 {1/r**2:.17g}"
    noisy = lambda m, t, r: (m[0] + rng.gauss(0, t), m[1] + rng.gauss(0, t), wrap(m[2] + rng.gauss(0, r)))
    seed_pose, vertices, edges, visited = (0.0, 0.0, 0.0), [(0, (0.0, 0.0, 0.0))], [], {(0, 0): [0]}
    for i in range(1, n):
        m = noisy(between(truth[i - 1], truth[i]), sigma_t, sigma_r)
        seed_pose = compose(seed_pose, m)
        vertices.append((i, seed_pose))
        edges.append(f"EDGE_SE2 {i-1} {i} {m[0]:.17g} {m[1]:.17g} {m[2]:.17g} {info(sigma_t, sigma_r)}")
        key = (round(truth[i][0]), round(truth[i][1]))
        earlier = visited.setdefault(key, [])
        older = [j for j in earlier if i - j > 8]
        if older and rng.random() < closure:
            j = older[-1]
            m = noisy(between(truth[j], truth[i]), lt, lr)
            edges.append(f"EDGE_SE2 {j} {i} {m[0]:.17g} {m[1]:.17g} {m[2]:.17g} {info(lt, lr)}")
        earlier.append(i)
    return "".join(f"VERTEX_SE2 {i} {p[0]:.17g} {p[1]:.17g} {p[2]:.17g}\n" for i, p in vertices) + "\n".join(edges) + "\n"


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/ropt-batch-data")
    out.mkdir(parents=True, exist_ok=True)
    res = ROOT / "benchmarks" / "results"
    (out / "intel943.g2o").write_text((res / "real_isam2/intel-vertigo943-original.g2o").read_text())
    (out / "mit1228.g2o").write_text((res / "real_isam2/intel-mit1228-original.g2o").read_text())
    (out / "csail1045.g2o").write_text(seed_from_odometry((res / "csail_real_isam2/csail-se-sync1045-original.g2o").read_text()))
    (out / "manhattan3500.g2o").write_text(manhattan(3500, 3500))
    (out / "manhattan10000.g2o").write_text(manhattan(10000, 10000))
    for f in sorted(out.glob("*.g2o")):
        lines = f.read_text().splitlines()
        print(f.name, sum(l.startswith("VERTEX") for l in lines), "vertices", sum(l.startswith("EDGE") for l in lines), "edges")


if __name__ == "__main__":
    main()
