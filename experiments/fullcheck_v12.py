# experiments/fullcheck_v12.py  (revision 12)
"""Full decoding (v10_decision.Coder.verify_batch: complete decoder, bounded-distance rule, tag check) of one
configuration on every ordered pair and every genuine attempt of a set, for one model seed.
Records: content drawn by numpy RandomState(1) in set order (as revision 10), T = 32.
Writes <out_dir>/full_seed<s>_<set>_cfg<idx>.npz: accepted impostor pairs with their status, genuine status counts,
genuine accept matrix, and the number of attempts where the full decision differs from the cost condition (T1 check).
Usage: python experiments/fullcheck_v12.py <seed> <set> <cfg_index> <out_dir>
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
import v10_decision as VD                                                   # noqa: E402
from core.key_generator import PatientKey                                   # noqa: E402
from eval_cached import meta_2d                                             # noqa: E402

ACC = ("accept_genuine", "accept_other")


def main(seed, set_name, ci, out_dir):
    c = grid_configs()[ci]
    F = dict(np.load(os.path.join(out_dir, f"feat_seed{seed}_{set_name}.npz")))
    z, names, gi, za = F["z"], F["names"], F["gen_idx"], F["z_att"]
    N = len(z); rs = np.random.RandomState(1); gpos = {int(g): k for k, g in enumerate(gi)}
    acc_pairs, counts, t1 = [], {}, 0
    gen = np.zeros((len(gi), za.shape[1]), bool); gcount = {}
    for i in range(N):
        cd = VD.Coder(PatientKey(meta_2d(str(names[i]))).sub("hrs"), c, 32)
        rec = cd.register(z[i], list(rs.randint(0, 2, cd.content_bits)))
        probes = np.delete(np.arange(N), i)
        cond, st = cd.verify_batch(z[probes], rec)
        for j, x, cnd in zip(probes, st, cond):
            counts[x] = counts.get(x, 0) + 1
            t1 += int((x == "accept_genuine") != bool(cnd))
            if x in ACC:
                acc_pairs.append((i, int(j), ACC.index(x)))
        if i in gpos:
            cond2, st2 = cd.verify_batch(za[gpos[i]], rec)
            gen[gpos[i]] = [x == "accept_genuine" for x in st2]
            for x, cnd in zip(st2, cond2):
                gcount[x] = gcount.get(x, 0) + 1
                t1 += int((x == "accept_genuine") != bool(cnd))
    fp = os.path.join(out_dir, f"full_seed{seed}_{set_name}_cfg{ci}.npz")
    tmp = fp + ".tmp.npz"
    np.savez(tmp, acc_pairs=np.array(acc_pairs, dtype=np.int32).reshape(-1, 3), gen=gen,
             counts=json.dumps(counts), gcounts=json.dumps(gcount), t1_mismatch=t1, N=N)
    os.replace(tmp, fp)
    print(seed, set_name, ci, counts, gcount, "T1 mismatches", t1, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4])
