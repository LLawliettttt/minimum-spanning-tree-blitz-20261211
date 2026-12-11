#!/usr/bin/env python3
"""Local correctness tests + benchmarks for main.py.

Run by the coordinator (this script does the executing):
    python3 test_local.py

1. Runs main.py via subprocess (MST_INPUT_DIR / MST_OUTPUT_DIR pointing
   at temp dirs) on every public example in the kit and compares with
   examples/reference/*.out.
2. Generates random graphs (n=1, m=0, loops, repeated edges, weight 0,
   weights near 2**62, disconnected graphs, ...) and compares main.py
   against an INDEPENDENT naive Kruskal implementation in this file.
3. Benchmarks wall time of main.py vs a plain baseline Kruskal on
   p1-practice and on large generated graphs (50k vertices / 100k edges,
   dense 390/77,865, chain 49,800, star 39,600) and reports the speedup.
"""

import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

KIT = Path.home() / "workspace" / "makefun" / "minimum-spanning-tree-blitz-20261211" / \
    "kit" / "u-hamsyh-minimum-spanning-tree-blitz-fastest-solver-0ebf78fa-kit" / "examples"
REPO = Path(__file__).resolve().parent
MAIN = REPO / "main.py"

# ---------------------------------------------------------------- helpers

def run_solver(input_path, workdir):
    """Run main.py once on input_path; return (answer_str, wall_seconds)."""
    in_dir = workdir / "in"
    out_dir = workdir / "out"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in in_dir.iterdir():
        p.unlink()
    for p in out_dir.iterdir():
        p.unlink()
    shutil.copy(input_path, in_dir / input_path.name)
    env = dict(os.environ)
    env["MST_INPUT_DIR"] = str(in_dir)
    env["MST_OUTPUT_DIR"] = str(out_dir)
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(MAIN)], env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            "main.py failed on %s (rc=%d):\n%s" % (input_path.name, proc.returncode, proc.stderr))
    outs = list(out_dir.iterdir())
    assert len(outs) == 1, "expected exactly one output file, got %s" % outs
    return outs[0].read_text().strip(), wall


def naive_mst(path):
    """Independent reference Kruskal: tuple edges, union by rank, full
    path compression. Deliberately written differently from main.py."""
    data = open(path, "rb").read().split()
    it = iter(map(int, data))
    n = next(it)
    m = next(it)
    edges = []
    for _ in range(m):
        u = next(it); v = next(it); w = next(it)
        if u != v:
            edges.append((w, u, v))
    edges.sort()
    parent = list(range(n))
    rank = [0] * n

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    total = 0
    taken = 0
    for w, u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            if rank[ru] < rank[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            if rank[ru] == rank[rv]:
                rank[ru] += 1
            total += w
            taken += 1
            if taken == n - 1:
                break
    return total if taken == n - 1 else -1


def write_case(workdir, name, text):
    p = workdir / name
    p.write_text(text)
    return p


def gen_random_text(rng, n, m, wmax, loops=True, repeats=True):
    """Random graph text; weights uniform in [0, wmax]."""
    lines = ["%d %d" % (n, m)]
    for _ in range(m):
        u = rng.randrange(n)
        if loops and rng.random() < 0.05:
            v = u
        else:
            v = rng.randrange(n)
            if not repeats:
                while v == u:
                    v = rng.randrange(n)
        w = rng.randrange(wmax + 1)
        lines.append("%d %d %d" % (u, v, w))
    return "\n".join(lines) + "\n"


def gen_connected_text(rng, n, m, wmax):
    """Random spanning tree first (guarantees connected), then extra edges."""
    perm = list(range(n))
    rng.shuffle(perm)
    edges = []
    for i in range(1, n):
        u = perm[i]
        v = perm[rng.randrange(i)]
        edges.append((u, v, rng.randrange(wmax + 1)))
    while len(edges) < m:
        u = rng.randrange(n)
        v = rng.randrange(n)
        if u != v:
            edges.append((u, v, rng.randrange(wmax + 1)))
    rng.shuffle(edges)
    lines = ["%d %d" % (n, len(edges))]
    lines += ["%d %d %d" % e for e in edges]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- public examples

def test_public_examples(workdir):
    print("== public examples ==")
    ref_dir = KIT / "reference"
    ok = True
    for in_path in sorted((KIT / "input").glob("*.in")):
        expected = (ref_dir / (in_path.stem + ".out")).read_text().strip()
        got, wall = run_solver(in_path, workdir)
        status = "OK " if got == expected else "FAIL"
        if got != expected:
            ok = False
        print("  %s %-14s got=%s expected=%s  (%.3fs)" % (status, in_path.name, got, expected, wall))
    assert ok, "public example mismatch"
    print("  all public examples pass")


def test_determinism(workdir):
    print("== determinism (run twice, same answer) ==")
    p1 = KIT / "input" / "p1-practice.in"
    a, _ = run_solver(p1, workdir)
    b, _ = run_solver(p1, workdir)
    assert a == b, "nondeterministic: %s vs %s" % (a, b)
    print("  p1-practice twice -> %s (identical)" % a)


# ---------------------------------------------------------------- random correctness

def test_random(workdir):
    print("== random graphs vs independent naive Kruskal ==")
    rng = random.Random(20261211)
    cases = []
    # Hand-picked edge cases.
    cases.append(("n1-m0", "1 0\n"))
    cases.append(("n1-loops", "1 5\n0 0 0\n0 0 7\n0 0 4611686018427387903\n0 0 1\n0 0 0\n"))
    cases.append(("n2-m0", "2 0\n"))
    cases.append(("n2-one-edge", "2 1\n0 1 0\n"))
    cases.append(("n2-loop-only", "2 3\n0 0 1\n1 1 2\n0 0 0\n"))
    cases.append(("big-weights", "4 6\n0 1 4611686018427387904\n1 2 4611686018427387903\n"
                   "2 3 9007199254740993\n0 3 9007199254740992\n0 2 0\n1 3 4611686018427387904\n"))
    cases.append(("all-zero", "5 8\n0 1 0\n1 2 0\n2 3 0\n3 4 0\n0 4 0\n1 3 0\n0 0 0\n2 2 0\n"))
    cases.append(("disconnected-two", "6 4\n0 1 1\n1 2 2\n3 4 5\n4 5 6\n"))
    cases.append(("isolated-vertex", "4 3\n0 1 1\n1 2 2\n0 2 3\n"))
    cases.append(("repeated-same-pair", "3 6\n0 1 9\n0 1 9\n0 1 1\n1 0 1\n1 2 5\n0 2 4\n"))
    # Random small graphs, weights tiny (many ties) and huge (near 2**62).
    for i in range(30):
        n = rng.randint(1, 12)
        m = rng.randint(0, 40)
        cases.append(("rand-small-%02d" % i, gen_random_text(rng, n, m, wmax=3)))
    for i in range(20):
        n = rng.randint(2, 15)
        m = rng.randint(0, 50)
        cases.append(("rand-bigw-%02d" % i,
                      gen_random_text(rng, n, m, wmax=(1 << 62) - 1)))
    # Random medium connected / disconnected graphs.
    for i in range(10):
        n = rng.randint(50, 500)
        m = rng.randint(n, 3 * n)
        cases.append(("rand-med-%02d" % i, gen_connected_text(rng, n, m, (1 << 62) - 1)))
    for i in range(5):
        n = rng.randint(100, 300)
        m = rng.randint(0, n - 2)  # m < n-1: must be -1
        cases.append(("rand-disc-%02d" % i, gen_random_text(rng, n, m, wmax=1000)))

    fails = 0
    for name, text in cases:
        path = write_case(workdir, name + ".in", text)
        expected = naive_mst(path)
        got, _ = run_solver(path, workdir)
        if got != str(expected):
            fails += 1
            print("  FAIL %-18s got=%s expected=%s" % (name, got, expected))
    print("  %d cases, %d failures" % (len(cases), fails))
    assert fails == 0, "%d random cases failed" % fails


# ---------------------------------------------------------------- benchmark

BASELINE = '''\
import os

def main():
    in_dir = os.environ.get("MST_INPUT_DIR", "/input")
    out_dir = os.environ.get("MST_OUTPUT_DIR", "/output")
    name = os.listdir(in_dir)[0]
    data = open(in_dir + "/" + name, "rb").read()
    nums = list(map(int, data.split()))
    n, m = nums[0], nums[1]
    edges = []
    for i in range(2, len(nums), 3):
        u, v, w = nums[i], nums[i + 1], nums[i + 2]
        if u != v:
            edges.append((w, u, v))
    edges.sort()
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    total = 0
    taken = 0
    for w, u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[rv] = ru
            total += w
            taken += 1
            if taken == n - 1:
                break
    ans = total if taken == n - 1 else -1
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    open(out_dir + "/" + out_name, "w").write(str(ans) + "\\n")

main()
'''


def bench_one(path, program, workdir, reps=3):
    """Median wall time of running `program` (a .py file) on path."""
    times = []
    for _ in range(reps):
        in_dir = workdir / "in"
        out_dir = workdir / "out"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        for p in in_dir.iterdir():
            p.unlink()
        for p in out_dir.iterdir():
            p.unlink()
        shutil.copy(path, in_dir / path.name)
        env = dict(os.environ)
        env["MST_INPUT_DIR"] = str(in_dir)
        env["MST_OUTPUT_DIR"] = str(out_dir)
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, str(program)], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        times.append(time.perf_counter() - t0)
        assert proc.returncode == 0, proc.stderr
    return statistics.median(times)


def build_bench_graphs(workdir):
    rng = random.Random(987654321)
    graphs = {}
    graphs["p1-practice"] = KIT / "input" / "p1-practice.in"
    # 50,000 vertices / 100,000 edges, connected.
    graphs["random-50k-100k"] = write_case(
        workdir, "bench-random-50k.in",
        gen_connected_text(rng, 50000, 100000, (1 << 62) - 1))
    # Dense: 390 vertices, all pairs + 2,000 repeats + 10 loops = 77,865.
    n = 390
    edges = []
    for u in range(n):
        for v in range(u + 1, n):
            edges.append((u, v, rng.randrange(1 << 62)))
    for _ in range(2000):
        u = rng.randrange(n); v = rng.randrange(n)
        if u != v:
            edges.append((u, v, rng.randrange(1 << 62)))
    for _ in range(10):
        u = rng.randrange(n)
        edges.append((u, u, rng.randrange(1 << 62)))
    lines = ["%d %d" % (n, len(edges))] + ["%d %d %d" % e for e in edges]
    graphs["dense-390"] = write_case(workdir, "bench-dense.in", "\n".join(lines) + "\n")
    # Chain: 49,800 vertices, shuffled path + 9,201 extra edges.
    n = 49800
    perm = list(range(n))
    rng.shuffle(perm)
    edges = []
    for i in range(1, n):
        edges.append((perm[i - 1], perm[i], rng.randrange(1 << 62)))
    for _ in range(9201):
        u = rng.randrange(n); v = rng.randrange(n)
        if u != v:
            edges.append((u, v, rng.randrange(1 << 62)))
    lines = ["%d %d" % (n, len(edges))] + ["%d %d %d" % e for e in edges]
    graphs["chain-49800"] = write_case(workdir, "bench-chain.in", "\n".join(lines) + "\n")
    # Star: centre 0 to 39,599 others + 18,480 extra edges.
    n = 39600
    edges = [(0, v, rng.randrange(1 << 62)) for v in range(1, n)]
    for _ in range(18480):
        u = rng.randrange(1, n); v = rng.randrange(1, n)
        if u != v:
            edges.append((u, v, rng.randrange(1 << 62)))
    lines = ["%d %d" % (n, len(edges))] + ["%d %d %d" % e for e in edges]
    graphs["star-39600"] = write_case(workdir, "bench-star.in", "\n".join(lines) + "\n")
    return graphs


def test_benchmark(workdir):
    print("== benchmark (median of 3 runs, wall seconds, incl. interpreter start) ==")
    baseline = workdir / "baseline.py"
    baseline.write_text(BASELINE)
    graphs = build_bench_graphs(workdir)
    print("  %-16s %10s %10s %8s" % ("case", "main.py", "baseline", "speedup"))
    for name, path in graphs.items():
        t_main = bench_one(path, MAIN, workdir)
        t_base = bench_one(path, baseline, workdir)
        print("  %-16s %10.3f %10.3f %7.2fx" % (name, t_main, t_base, t_base / t_main))
    print("  (note: both timings include the same Python startup; the")
    print("   difference is the solver work. Reference on the grader:")
    print("   0.23-0.32s wall per hidden test, null entry 0.04-0.09s.)")


def main():
    with tempfile.TemporaryDirectory(prefix="mst-test-") as td:
        workdir = Path(td)
        test_public_examples(workdir)
        test_determinism(workdir)
        test_random(workdir)
        test_benchmark(workdir)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
