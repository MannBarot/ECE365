import csv, math, statistics as st, sys
E = sys.argv[1]
base = {r["scene_id"]: r for r in csv.DictReader(open(f"{E}/eval_C_adaptive_e59_val/episodes.csv"))}
def binom_p(b, c):
    n = b + c
    if n == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return c - h, c + h
S = lambda r: r["reason"] == "success"
for v in ["base", "thr010", "thr030", "thr010fh"]:
    if v == "base":
        rows = [base[s] for s in sorted(base) if int(base[s]["index"]) < 30]
    else:
        rows = []
        for c in (0, 1, 2): rows += list(csv.DictReader(open(f"{E}/eval_C_sel_{v}_val/chunk_{c}/episodes.csv")))
    n = len(rows); b = [base[r["scene_id"]] for r in rows]
    k = sum(map(S, rows)); lo, hi = wilson(k, n)
    win = sum(S(r) and not S(x) for r, x in zip(rows, b)); loss = sum(S(x) and not S(r) for r, x in zip(rows, b))
    tr = [float(r["time_ratio"]) for r in rows if S(r) and r["time_ratio"]]
    dens = "/".join(str(sum(S(r) for r in rows if r["density"] == d)) for d in ("sparse", "medium", "dense"))
    cnt = lambda key: sum(r["reason"] == key for r in rows)
    ov = sum(int(r["n_overrun"]) > 0.05 * int(r["steps"]) for r in rows)
    print(f"{v:9s} n={n} succ {k} ({100*k/n:.1f}% [{100*lo:.0f}-{100*hi:.0f}]) S/M/D(of 30) {dens} "
          f"coll {cnt('collision_tree')} tout {cnt('timeout')} oob {cnt('out_of_bounds')} | vs base +{win}/-{loss} "
          f"p={binom_p(win, loss):.3f} | time_ratio med {st.median(tr):.2f} | overrun>5% eps {ov}")
