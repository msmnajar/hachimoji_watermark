# experiments/rules_v12.py  (revision 12)
"""Evaluates rules R0-R3 from cached costs (costs_run_v12.py) on one set (D for development, C2 for calibration).

For a Hachimoji configuration c (s erasures, bound b = n - K, content >= 64 bits with the 32-bit tag):
  R0      single model (seed 0): accept iff cost <= b.
  R1(d)   single model (seed 0), record-specific radius: accept iff cost <= min(b, minB_i - 2 (1 + d)), where minB_i is the
          smallest cost of any background image under record i (registration-time screening; d extra errors of margin).
          A record whose radius is below s cannot accept any image ("enrollment failure"); it is counted as rejecting.
  R2(k)   three models, same configuration: accept iff at least k models accept under R0.
  R3(d,k) three models, each with its R1(d) radius: accept iff at least k models accept.
Outputs one row per (rule, configuration, parameter): FA among all ordered pairs, genuine acceptance (attempts =
genuine patients x 24 operations, an attempt counts once), enrollment-failure rate.
Usage: python experiments/rules_v12.py <set> <out_dir> <out.json>
"""
import glob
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

D_MARGIN = (0, 1, 2, 3, 4)
SEEDS = (0, 1, 2)


def load(set_name, out_dir, seed, gi):
    return dict(np.load(os.path.join(out_dir, f"cost_seed{seed}_{set_name}_g{gi:02d}.npz")))


def accept_sets(L, si, b, N, d=None):
    """Accepted impostor pair keys (i*N + j) and genuine acceptance matrix for one model."""
    r = L["rows"]; r = r[r[:, 2] == si]
    thr_rec = np.full(L["minsB"].shape[0], b)
    if d is not None:
        thr_rec = np.minimum(b, L["minsB"][:, si] - 2 * (1 + d))
    acc = r[:, 3] <= thr_rec[r[:, 0]]
    keys = r[acc, 0].astype(np.int64) * N + r[acc, 1]
    return keys, thr_rec


def main(set_name, out_dir, out_json):
    cfgs = grid_configs()
    files = sorted(glob.glob(os.path.join(out_dir, f"cost_seed0_{set_name}_g*.npz")))
    N = None; res = []
    for f in files:
        gi = int(f[-6:-4])
        Ls = {s: load(set_name, out_dir, s, gi) for s in SEEDS}
        gen_idx_rows = Ls[0]["minsB"].shape[0]
        N = gen_idx_rows
        F0 = np.load(os.path.join(out_dir, f"feat_seed0_{set_name}.npz"))
        gidx = F0["gen_idx"]
        for ci in Ls[0]["cfg_idx"]:
            c = cfgs[ci]
            if c["msg_bits"] - 32 < 64:
                continue
            si = list(Ls[0]["s_values"]).index(c["s"]); b = CV.bound_of(c)
            for rule, params in (("R0", [None]), ("R1", D_MARGIN)):
                for d in params:
                    keys, thr = accept_sets(Ls[0], si, b, N, d)
                    g = Ls[0]["gen"][..., si] <= thr[gidx][:, None]
                    res.append(dict(rule=rule, cfg=int(ci), d=d, k=None, FA=int(len(keys)), GAR=float(g.mean()),
                                    enroll_fail=float((thr < c["s"]).mean()), content=c["msg_bits"] - 32))
            for rule, params in (("R2", [None]), ("R3", D_MARGIN)):
                for d in params:
                    per = [accept_sets(Ls[s], si, b, N, d) for s in SEEDS]
                    allk = np.concatenate([p[0] for p in per])
                    u, cnt = np.unique(allk, return_counts=True)
                    gacc = sum((Ls[s]["gen"][..., si] <= per[s][1][gidx][:, None]).astype(int) for s in SEEDS)
                    ef = np.mean([(p[1] < c["s"]).mean() for p in per])
                    for k in (2, 3):
                        res.append(dict(rule=rule, cfg=int(ci), d=d, k=k, FA=int((cnt >= k).sum()),
                                        GAR=float((gacc >= k).mean()), enroll_fail=float(ef), content=c["msg_bits"] - 32))
    out = dict(set=set_name, N=N, pairs=N * (N - 1), rows=res)
    json.dump(out, open(out_json, "w"))
    print(len(res), "rule rows;", "pairs", N * (N - 1))


if __name__ == "__main__":
    main(*sys.argv[1:])
