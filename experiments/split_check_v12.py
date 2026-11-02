"""Development-only winner's-curse check on D (not evidence): patients of D split in two halves (RandomState(5));
for each rule family, the configuration with the highest genuine acceptance and FA = 0 among the ordered pairs of
half A (genuine attempts of half-A genuine patients) is evaluated on the ordered pairs of half B, and vice versa."""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "experiments"))
_a = sys.argv; sys.argv = [_a[0]]
from conformance_v10 import grid_configs
sys.argv = _a
import cost_v12 as CV

out = sys.argv[1]; N = 2000
half = np.zeros(N, int); half[np.random.RandomState(5).permutation(N)[:N // 2]] = 1
cfgs = grid_configs()
F0 = np.load(os.path.join(out, "feat_seed0_D.npz")); gidx = F0["gen_idx"]
RULES = [("R0", None, 1, (0,)), ("R2", None, 3, (0, 1, 2)), ("R3", 0, 3, (0, 1, 2)), ("R3", 1, 3, (0, 1, 2)), ("R2", None, 2, (0, 1, 2))]
stats = {r: [] for r in RULES}
for gi in range(20):
    Ls = {s: dict(np.load(os.path.join(out, f"cost_seed{s}_D_g{gi:02d}.npz"))) for s in (0, 1, 2)}
    for ci in Ls[0]["cfg_idx"]:
        c = cfgs[ci]
        if c["msg_bits"] - 32 < 64:
            continue
        si = list(Ls[0]["s_values"]).index(c["s"]); b = CV.bound_of(c)
        for rule in RULES:
            name, d, k, seeds = rule
            keys = []; gacc = 0
            for s in seeds:
                L = Ls[s]; r = L["rows"]; r = r[r[:, 2] == si]
                thr = np.full(N, b) if d is None else np.minimum(b, L["minsB"][:, si] - 2 * (1 + d))
                acc = r[:, 3] <= thr[r[:, 0]]
                keys.append(r[acc, 0].astype(np.int64) * N + r[acc, 1])
                gacc = gacc + (L["gen"][..., si] <= thr[gidx][:, None]).astype(int)
            u, cnt = np.unique(np.concatenate(keys), return_counts=True); u = u[cnt >= k]
            i, j = u // N, u % N
            fa = {h: int(((half[i] == h) & (half[j] == h)).sum()) for h in (0, 1)}
            g = (gacc >= k)
            gar = {h: float(g[half[gidx] == h].mean()) for h in (0, 1)}
            stats[rule].append((int(ci), fa, gar))
res = {}
for rule, L in stats.items():
    row = []
    for h in (0, 1):
        ok = [x for x in L if x[1][h] == 0]
        best = max(ok, key=lambda x: x[2][h])
        row.append(dict(select_half=h, cfg=best[0], GAR_sel=best[2][h], FA_sel=0, GAR_other=best[2][1 - h], FA_other=best[1][1 - h]))
    res[str(rule)] = row
    print(rule, row)
pairs_half = (N // 2) * (N // 2 - 1)
print("ordered pairs per half", pairs_half)
json.dump(dict(pairs_per_half=pairs_half, results=res), open(os.path.join(out, "split_check_D.json"), "w"), indent=1)
