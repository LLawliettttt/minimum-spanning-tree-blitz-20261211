# Minimum Spanning Tree Blitz -- fast Kruskal solver.
#
# Reads one graph from /input/<id>.in (or $MST_INPUT_DIR) and writes the
# total weight of a minimum spanning tree, or -1 if the graph is not
# connected, to /output/<id>.out (or $MST_OUTPUT_DIR).
# Python 3.13, standard library only. No stdin/stdout use.
#
# Speed notes:
# - The header line is read first, so the n == 1 case (answer 0) and the
#   m < n - 1 case (a spanning tree needs n - 1 edges, so the graph cannot
#   be connected) are answered without ever parsing the edge lines.
# - The rest of the file is parsed in one C-level pass:
#   map(int, data.split()) over the raw bytes, feeding zip(it, it, it).
# - Each edge is packed into ONE int, key = (w << 32) | (u << 16) | v
#   (n <= 50000 < 2**16, w < 2**62, so the fields never overlap). Sorting
#   a list of plain ints is the fastest sort available, and it orders by
#   weight first, exactly what Kruskal needs. Loops (u == v) can never
#   join a tree and are dropped while parsing.
# - Union-find is iterative path halving + union by size, with the find
#   inlined (no function call per edge). The loop stops as soon as
#   n - 1 edges are accepted, so the tail of the sorted list is never
#   touched. All weights stay exact Python ints (no floats anywhere).

import os


def main():
    in_dir = os.environ.get("MST_INPUT_DIR", "/input")
    out_dir = os.environ.get("MST_OUTPUT_DIR", "/output")
    names = os.listdir(in_dir)
    name = None
    for cand in names:
        if cand.endswith(".in"):
            name = cand
            break
    if name is None:
        name = names[0]
    in_path = in_dir + "/" + name
    if name.endswith(".in"):
        out_name = name[:-3] + ".out"
    else:
        out_name = name + ".out"
    out_path = out_dir + "/" + out_name

    with open(in_path, "rb") as f:
        head = f.readline()
        nums = head.split()
        n = int(nums[0])
        m = int(nums[1])
        if n == 1:
            # One vertex is connected by definition; every edge is a loop.
            with open(out_path, "w") as o:
                o.write("0\n")
            return
        if m < n - 1:
            # A spanning tree needs n - 1 edges; fewer edges cannot connect.
            with open(out_path, "w") as o:
                o.write("-1\n")
            return
        data = f.read()

    # Parse every edge number; pack each edge into a single sortable int.
    it = map(int, data.split())
    edges = [(w << 32) | (u << 16) | v
             for u, v, w in zip(it, it, it) if u != v]
    edges.sort()

    parent = list(range(n))
    size = [1] * n
    total = 0
    taken = 0
    need = n - 1
    for e in edges:
        u = (e >> 16) & 65535
        v = e & 65535
        # Path halving with the parent cached in a local: same assignments
        # and same root as parent[parent[ru]] form, but two fewer list
        # lookups per halving step (this loop runs for every edge).
        ru = u
        pu = parent[ru]
        while pu != ru:
            gpu = parent[pu]
            parent[ru] = gpu
            ru = gpu
            pu = parent[ru]
        rv = v
        pv = parent[rv]
        while pv != rv:
            gpv = parent[pv]
            parent[rv] = gpv
            rv = gpv
            pv = parent[rv]
        if ru != rv:
            if size[ru] < size[rv]:
                ru, rv = rv, ru
            parent[rv] = ru
            size[ru] += size[rv]
            total += e >> 32
            taken += 1
            if taken == need:
                break

    ans = total if taken == need else -1
    with open(out_path, "w") as o:
        o.write(str(ans) + "\n")


main()
