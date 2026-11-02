# experiments/select_v12.py  (revision 12, calibration on C2; protocol plan v3, amendment A7)
"""Primary rule R2 (k = 3): a probe is accepted only if all three models (seeds 0, 1, 2) accept it with the same
Hachimoji configuration (bounded-distance condition, cost <= n - K).
Ranking over the Hachimoji grid configurations with >= 64 content bits (T = 32):
  constraint: FA = 0 among all ordered pairs of C2 (condition-based, from cost_seed*_C2_g*.npz);
  order: highest genuine acceptance (300 patients x 24 operations, an attempt counts if all three models accept),
         ties: larger content, smaller q, index order before keyed order, grid order (as revision 10).
The ranked list is written; full decoding of the top candidate (and, if it fails, the next ones) is done by
fullcheck_v12.py. Reference rule R0 (model 0 alone) is ranked the same way and reported.
Usage: python experiments/select_v12.py <out_dir> <out.json>
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "experiments"))
_a = sys.argv; sys.argv = [_a[0]]
from conformance_v10 import grid_configs                                    # noqa: E402
sys.argv = _a
import cost_v12 as CV                                                       # noqa: E402

SEEDS = (0, 1, 2)


def main(out_dir, out_json):
    cfgs = grid_configs()
    N = len(np.load(os.path.join(out_dir, "feat_seed0_C2.npz"))["z"])
    rows = []
    for gi in range(20):
        Ls = {s: dict(np.load(os.path.join(out_dir, f"cost_seed{s}_C2_g{gi:02d}.npz"))) for s in SEEDS}
        for s in SEEDS:
            assert list(Ls[s]["cfg_idx"]) == list(Ls[0]["cfg_idx"])
        for ci in Ls[0]["cfg_idx"]:
            c = cfgs[ci]
            if c["msg_bits"] - 32 < 64:
                continue
            si = list(Ls[0]["s_values"]).index(c["s"]); b = CV.bound_of(c)
            keys, gacc = [], 0
            for s in SEEDS:
                r = Ls[s]["rows"]; r = r[(r[:, 2] == si) & (r[:, 3] <= b)]
                keys.append(np.unique(r[:, 0].astype(np.int64) * N + r[:, 1]))
                gacc = gacc + (Ls[s]["gen"][..., si] <= b).astype(int)
            u, cnt = np.unique(np.concatenate(keys), return_counts=True)
            rows.append(dict(cfg=int(ci), content=c["msg_bits"] - 32, q=c["q"], il=bool(c["il"]),
                             FA_R2=int((cnt == 3).sum()), GAR_R2=float((gacc == 3).mean()),
                             FA_R0=int(len(keys[0])), GAR_R0=float((Ls[0]["gen"][..., si] <= b).mean()),
                             FA_any_model=[int(len(k)) for k in keys]))
    def ranked(fa, gar):
        ok = [r for r in rows if r[fa] == 0]
        return sorted(ok, key=lambda r: (-r[gar], -r["content"], r["q"], r["il"], r["cfg"]))
    out = dict(N=N, pairs=N * (N - 1), n_configs=len(rows), rule="R2 k=3",
               ranked_R2=ranked("FA_R2", "GAR_R2"), ranked_R0=ranked("FA_R0", "GAR_R0"), table=rows)
    json.dump(out, open(out_json, "w"), indent=1)
    for name in ("ranked_R2", "ranked_R0"):
        top = out[name][:3]
        print(name, len(out[name]), "feasible;", [(t["cfg"], round(t["GAR_" + name[-2:]], 4)) for t in top])


if __name__ == "__main__":
    main(*sys.argv[1:])
