# experiments/conformance_v12.py  (revision 12)
"""Conformance of one selected configuration on C2 for one model seed, with the unchanged revision-10 routine
conformance_v10.final_config: T1 (condition vs pipeline), T2 (pipeline vs independent reference implementation
ref_v10.py: 10,000 random impostor pairs plus every pair the pipeline did not reject at decoding, plus all genuine
attempts), T3 (exhaustive search, GF(4)/GF(8) only), registration helper data.
Usage: python experiments/conformance_v12.py <seed> <cfg_index> <out_dir>
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "experiments"))
_a = sys.argv; sys.argv = [_a[0]]
import conformance_v10 as CF                                                # noqa: E402
sys.argv = _a


def main(seed, ci, out_dir):
    cfg = CF.grid_configs()[ci]
    F = dict(np.load(os.path.join(out_dir, f"feat_seed{seed}_C2.npz")))
    st = CF.final_config(F, cfg, 32)
    st.update(seed=seed, cfg_index=ci, cfg=cfg, T=32)
    fp = os.path.join(out_dir, f"conformance_seed{seed}_cfg{ci}.json")
    json.dump(st, open(fp + ".tmp", "w"), indent=1); os.replace(fp + ".tmp", fp)
    print(json.dumps(st), flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
