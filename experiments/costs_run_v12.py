# experiments/costs_run_v12.py  (revision 12)
"""Computes and caches, for one model seed and one Hachimoji decoder group:
  * impostor costs among the records of a set (all ordered pairs, sparse rows cost <= group max bound),
  * per-record minimum cost over the background set B (registration-time screening),
  * genuine costs of the attacked copies.
Output: <out_dir>/cost_seed<s>_<set>_g<group index>.npz (temporary name, then renamed; existing files are skipped).
Families: Hachimoji GF(64) and GF(8) only (protocol plan v12, amendment 1).
Usage: python experiments/costs_run_v12.py <seed> <set> <out_dir>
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

FAMILIES = ("HRS64", "HRS8")
SCREEN = os.environ.get("V12_SCREEN", "1") == "1"     # registration-time screening against B (R1/R3); off for C2 (amendment A7)


def group_list():
    cfgs = grid_configs()
    G = CV.groups(cfgs, FAMILIES)
    keys = sorted(G, key=str)
    return cfgs, [(k, G[k]) for k in keys]


def main(seed, set_name, out_dir):
    if set_name not in ("D", "C2"):
        raise SystemExit("only D and C2 are evaluated here")
    F = dict(np.load(os.path.join(out_dir, f"feat_seed{seed}_{set_name}.npz")))
    B = dict(np.load(os.path.join(out_dir, f"feat_seed{seed}_B.npz"))) if SCREEN else None
    cfgs, glist = group_list()
    for gi, (key, (grp, idx)) in enumerate(glist):
        fp = os.path.join(out_dir, f"cost_seed{seed}_{set_name}_g{gi:02d}.npz")
        if os.path.exists(fp):
            continue
        rows, _ = CV.impostor_costs(grp, F)
        minsB = CV.impostor_costs(grp, F, B)[1] if SCREEN else np.zeros((len(F["z"]), len(grp.s_values)), np.int16)
        gen = CV.genuine_costs(grp, F)
        tmp = fp + ".tmp.npz"
        assert rows.size == 0 or rows.max() < 32767
        np.savez(tmp, rows=rows.astype(np.int16), minsB=minsB, gen=gen, s_values=np.array(grp.s_values), cfg_idx=np.array(idx),
                 key=np.array(json.dumps(key)))
        os.replace(tmp, fp)
        print(seed, set_name, gi, key, "rows", len(rows), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], sys.argv[3])
