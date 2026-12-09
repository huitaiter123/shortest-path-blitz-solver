"""Fastest single-source shortest path solver for Shortest Path Blitz.

Reads the single case file in /input/<id>.in, writes answers to
/output/<id>.out. One Dijkstra run per distinct query source, stopping
as soon as every target asked from that source is settled.
"""
import os
import sys
from heapq import heappop, heappush

INF = 1 << 62


def main():
    # Locate the case file: grading mounts exactly one *.in in /input.
    in_dir = "/input"
    in_path = None
    out_path = None
    try:
        names = os.listdir(in_dir)
    except OSError:
        names = []
    for name in names:
        if name.endswith(".in"):
            in_path = os.path.join(in_dir, name)
            out_path = os.path.join("/output", name[:-3] + ".out")
            break
    if in_path is None:
        # Local fallback: stdin in, stdout out (never used in grading).
        data = sys.stdin.buffer.read().split()
        if not data:
            return
        in_path = None
        out_path = None
    else:
        with open(in_path, "rb") as f:
            data = f.read().split()

    it = iter(data)
    n = int(next(it))
    m = int(next(it))
    q = int(next(it))

    # Adjacency as lists of (neighbour, weight). Parallel edges are kept:
    # Dijkstra handles them, and deduping would cost more than it saves
    # on the large sparse graphs this bounty grades.
    adj = [[] for _ in range(n)]
    for _ in range(m):
        u = int(next(it))
        v = int(next(it))
        w = int(next(it))
        adj[u].append((v, w))

    queries_s = [0] * q
    queries_t = [0] * q
    for i in range(q):
        queries_s[i] = int(next(it))
        queries_t[i] = int(next(it))

    ans = [-1] * q

    if m == 0:
        # No edges: only s == t is reachable, at distance 0.
        for i in range(q):
            if queries_s[i] == queries_t[i]:
                ans[i] = 0
    else:
        # Group query indices by source, keeping each source's targets.
        by_source = {}
        for i in range(q):
            s = queries_s[i]
            lst = by_source.get(s)
            if lst is None:
                by_source[s] = [i]
            else:
                lst.append(i)

        # Distance array reused across sources with a stamp array, so a
        # run never pays O(N) to clear distances for a small reach.
        dist = [0] * n
        stamp = [0] * n
        run_id = 0

        heappush_local = heappush
        heappop_local = heappop

        for s, idxs in by_source.items():
            # Targets still unsettled for this source, with their count.
            # s == t answers are 0 without any search.
            targets = {}
            remaining = 0
            for i in idxs:
                t = queries_t[i]
                if t == s:
                    ans[i] = 0
                else:
                    if t not in targets:
                        targets[t] = [i]
                        remaining += 1
                    else:
                        targets[t].append(i)
            if remaining == 0:
                continue

            run_id += 1
            stamp[s] = run_id
            dist[s] = 0
            heap = [(0, s)]
            adj_local = adj
            dist_local = dist
            stamp_local = stamp
            targets_get = targets.get

            while heap:
                d, u = heappop_local(heap)
                if stamp_local[u] != run_id or dist_local[u] != d:
                    continue
                # u is settled now; if it was asked for, answer it.
                lst = targets_get(u)
                if lst is not None:
                    for i in lst:
                        ans[i] = d
                    del targets[u]
                    remaining -= 1
                    if remaining == 0:
                        break
                nd_base = d
                for v, w in adj_local[u]:
                    nd = nd_base + w
                    if stamp_local[v] != run_id or nd < dist_local[v]:
                        stamp_local[v] = run_id
                        dist_local[v] = nd
                        heappush_local(heap, (nd, v))

    out = "\n".join(str(x) for x in ans)
    if out_path is None:
        sys.stdout.write(out + "\n")
    else:
        os.makedirs("/output", exist_ok=True)
        with open(out_path, "w") as f:
            f.write(out + "\n")


if __name__ == "__main__":
    main()
