import csv, glob, math, statistics as st, sys
E = sys.argv[1]
AVAL = sys.argv[2]
def load(paths):
    d = {}
    for p in paths:
        for r in csv.DictReader(open(p)): d[r["scene_id"]] = r
    return d
base = load([f"{E}/eval_C_adaptive_e59_val/episodes.csv"])
new = load(glob.glob(f"{E}/eval_C_sel_thr010fh_val/chunk_*/episodes.csv") + glob.glob(f"{E}/eval_C_sel_thr010fh_val_rest/chunk_*/episodes.csv"))
aval = load([AVAL])
assert set(new) == set(base) == set(aval) and len(new) == 300, (len(new), len(base), len(aval))
S = lambda r: r["reason"] == "success"
def binom_p(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return 100 * (c - h), 100 * (c + h)
ids = sorted(new)
def summary(name, D, keep=None):
    rs = [D[i] for i in ids if keep is None or i in keep]; n = len(rs); k = sum(map(S, rs)); lo, hi = wilson(k, n)
    dens = " / ".join(f"{100*sum(S(r) for r in rs if r['density']==d)/sum(r['density']==d for r in rs):.0f}" for d in ("sparse", "medium", "dense"))
    c = lambda key: 100 * sum(r["reason"] == key for r in rs) / n
    tr = st.median(float(r["time_ratio"]) for r in rs if S(r) and r["time_ratio"])
    print(f"{name:28s} n={n} success {100*k/n:.1f}% [{lo:.0f}-{hi:.0f}]  S/M/D {dens}  coll {c('collision_tree'):.0f}%  timeout {c('timeout'):.0f}%  oob {c('out_of_bounds'):.0f}%  time_ratio {tr:.2f}")
def paired(a, b, la, lb, keep=None):
    ii = [i for i in ids if keep is None or i in keep]
    w = sum(S(a[i]) and not S(b[i]) for i in ii); l = sum(S(b[i]) and not S(a[i]) for i in ii)
    print(f"  {la} vs {lb}: {la} only {w}, {lb} only {l}, p = {binom_p(w, l):.4f}")
summary("C deployed (val)", base); summary("C thr0.10+fwd+hyst (val)", new); summary("A final (val)", aval)
paired(new, base, "new", "deployed"); paired(new, aval, "new", "A")
for d in ("sparse", "medium", "dense"):
    paired(new, base, "new", "deployed", keep={i for i in ids if new[i]["density"] == d}); print("   ^", d)
first, rest = {i for i in ids if int(new[i]["index"]) < 30}, {i for i in ids if int(new[i]["index"]) >= 30}
paired(new, base, "new", "deployed", keep=first); print("   ^ indices 0-29 (the small test)")
paired(new, base, "new", "deployed", keep=rest); print("   ^ indices 30-99 (fresh)")
ov = {i for i in ids if int(new[i]["n_overrun"]) > 0.05 * int(new[i]["steps"]) or int(base[i]["n_overrun"]) > 0.05 * int(base[i]["steps"])}
print("episodes with >5% overrun steps in either run:", len(ov))
paired(new, base, "new", "deployed", keep=set(ids) - ov); print("   ^ excluding them")
print("either C version succeeds:", sum(S(new[i]) or S(base[i]) for i in ids), "/ 300")
