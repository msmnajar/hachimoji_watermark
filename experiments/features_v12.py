# experiments/features_v12.py  (revision 12, NIH development, background and calibration sets only)
"""AIF-Net logits for the revision-12 sets D, B and C2 (manifest_v12.json), with the frozen revision-10 feature code
(features_v10.job: 5-view TTA clean logits, ROI cell flags, and logits after the 24 operations for a genuine subset).
T_NIH is refused: the test population is featurized only after the freeze, by a separate guarded script.
Genuine subset: numpy RandomState(2027) permutation of the set order, first N_GEN[set] patients (D: 200, B: 0, C2: 300).
Output: <out_dir>/feat_seed<s>_<set>.npz (written to a temporary name, then renamed).
Usage: python experiments/features_v12.py <seed> <weights> <manifest_v12.json> <img_root> <out_dir> <set> [<set> ...]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "experiments"))
import features_v10 as FV                                                  # noqa: E402

N_GEN = {"D": 200, "B": 0, "C2": 300}


def extract(items, set_name, weights, img_root, nproc=2):
    from multiprocessing import Pool
    gen = set(np.random.RandomState(2027).permutation(len(items))[:N_GEN[set_name]].tolist())
    args = [(FV.load_image("nih", it, img_root), weights, i in gen) for i, it in enumerate(items)]
    with Pool(nproc) as pool:
        res = pool.map(FV.job, args, chunksize=4)
    g = sorted(gen)
    return dict(names=np.array([FV.key_name(it) for it in items]), patients=np.array([it["patient"] for it in items]),
                z=np.stack([r[0] for r in res]), cls=np.stack([r[2] for r in res]), gen_idx=np.array(g, dtype=int),
                z_att=np.stack([res[i][1] for i in g]) if g else np.zeros((0, len(FV.OPS), res[0][0].shape[0])),
                ops=np.array(FV.OPS))


def main(seed, weights, manifest, img_root, out_dir, *sets):
    M = json.load(open(manifest))
    for s in sets:
        if s not in N_GEN:
            raise SystemExit(f"set {s} not allowed here (T_NIH is featurized only after the freeze)")
        fp = os.path.join(out_dir, f"feat_seed{seed}_{s}.npz")
        if os.path.exists(fp):
            print("exists", fp, flush=True); continue
        F = extract(M["sets"][s], s, weights, img_root)
        tmp = fp + ".tmp.npz"
        np.savez(tmp, **F); os.replace(tmp, fp)
        print("wrote", fp, F["z"].shape, F["z_att"].shape, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), *sys.argv[2:])
