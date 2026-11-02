# experiments/build_manifest_v12.py  (revision 12, NIH only)
"""Partitions of the NIH patients not used in any earlier revision (protocol plan v12, Section 1.1).
Reads release listings only (no image content).
Excluded: training pool and revision-9 test (partitions.json), revision-10 calibration cohort and every patient
drawn into the revision-10 untouched cohort (manifest_v10.json).
Eligible patients are permuted with numpy RandomState(2027): D (development) = first 2000, B (background) = next 2000,
C2 (calibration) = next 3000, T_NIH (test population) = the rest. T_NIH is only listed; it is sampled after the freeze.
One image per patient: <patient>_000.png.
Usage: python experiments/build_manifest_v12.py <nih_all.lst> <manifest_v10.json> <out.json>
"""
import hashlib
import json
import sys

import numpy as np

SEED = 2027
SIZES = (("D", 2000), ("B", 2000), ("C2", 3000))


def main(nih_lst, man10, out):
    names = sorted(l.strip() for l in open(nih_lst) if l.strip().endswith(".png"))
    first = {}
    for n in names:
        p = n.split("_")[0]
        first[p] = min(first.get(p, n), n)
    assert all(v.endswith("_000.png") for v in first.values())
    M10 = json.load(open(man10))["modalities"]["nih"]
    used = {e["patient"] for k in ("pool", "test", "calib", "untouched") for e in M10[k]}
    elig = sorted(set(first) - used)
    perm = [str(x) for x in np.random.RandomState(SEED).permutation(elig)]
    sets, i = {}, 0
    for name, n in SIZES:
        sets[name] = sorted(perm[i:i + n]); i += n
    sets["T_NIH"] = sorted(perm[i:])
    allp = [p for v in sets.values() for p in v]
    assert len(allp) == len(set(allp)) == len(elig) and not (set(allp) & used)
    M = dict(seed=SEED, n_release_patients=len(first), n_used_earlier=len(used & set(first)), n_eligible=len(elig),
             sizes={k: len(v) for k, v in sets.items()},
             listing_sha256=hashlib.sha256(open(nih_lst, "rb").read()).hexdigest(),
             manifest_v10_sha256=hashlib.sha256(open(man10, "rb").read()).hexdigest(),
             sets={k: [dict(patient=p, file=f"NIH_ChestXray14/images/{first[p]}") for p in v] for k, v in sets.items()})
    json.dump(M, open(out, "w"), indent=1)
    print({k: M[k] for k in ("n_release_patients", "n_used_earlier", "n_eligible", "sizes")})


if __name__ == "__main__":
    main(*sys.argv[1:])
