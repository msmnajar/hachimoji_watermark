# experiments/make_freeze_v12.py  (revision 12)
"""Freezes the revision-12 primary rule and the test design.
Refuses unless: the selected configuration (calib_selection_v12.json, top of ranked_R2) has FA = 0 under R2 in the
full-decoding check of all C2 pairs (full_seed{0,1,2}_C2_cfg<idx>.npz) with 0 T1 mismatches; conformance (T1, T2,
T3, helper) shows 0 mismatches for all three seeds; the git tree is clean.
Writes draws_v12.json (from the T_NIH listing only: 60,000 i.i.d. draws with replacement, RandomState(2029); 500 genuine
patients without replacement, RandomState(2030)), frozen_rule_v12.json, and freeze_record_v12.json with the SHA-256 of
every file the test depends on, the git commit, pip freeze and platform.
Usage: python experiments/make_freeze_v12.py <out_dir> <protocol.md>
"""
import datetime
import glob
import hashlib
import json
import os
import platform
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = {"seed0": "/home/claude/v3/models/aifnet_v4.pt", "seed1": "/home/claude/runs/multi/seed1/aifnet_v4.pt",
           "seed2": "/home/claude/runs/multi/seed2/aifnet_v4.pt"}
K_PAIRS = 30000          # 29,956 fails the claim after the finite-population correction (1.00004e-4); 30,000 gives 0.99857e-4 at FA = 0


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, shell=isinstance(cmd, str)).stdout.strip()


def main(out_dir, protocol):
    S = json.load(open(os.path.join(out_dir, "calib_selection_v12.json")))
    top = S["ranked_R2"][0]; ci = top["cfg"]
    N = S["N"]; keys = []
    for s in (0, 1, 2):
        d = np.load(os.path.join(out_dir, f"full_seed{s}_C2_cfg{ci}.npz"))
        if int(d["t1_mismatch"]) != 0:
            raise SystemExit(f"T1 mismatch in full check, seed {s}")
        a = d["acc_pairs"]; keys.append(set((a[:, 0].astype(int) * N + a[:, 1]).tolist()))
    fa_full = len(keys[0] & keys[1] & keys[2])
    if fa_full != 0:
        raise SystemExit(f"full decoding: R2 FA = {fa_full} on C2 - take the next ranked configuration")
    for s in (0, 1, 2):
        c = json.load(open(os.path.join(out_dir, f"conformance_seed{s}_cfg{ci}.json")))
        if any(c[k] for k in ("T1_mismatch", "T2_mismatch", "T3_mismatch", "helper_mismatch")):
            raise SystemExit(f"conformance mismatch, seed {s}")
    if run(["git", "-C", HERE, "status", "--porcelain"]):
        raise SystemExit("git tree not clean")
    M = json.load(open(os.path.join(out_dir, "manifest_v12.json")))
    T = [e["patient"] for e in M["sets"]["T_NIH"]]
    draws = [str(x) for x in np.random.RandomState(2029).choice(T, 2 * K_PAIRS, replace=True)]
    genp = sorted(str(x) for x in np.random.RandomState(2030).choice(T, 500, replace=False))
    json.dump(dict(population_size=len(T), k_pairs=K_PAIRS, draws=draws, genuine_patients=genp,
                   distinct_patients=len(set(draws) | set(genp))), open(os.path.join(out_dir, "draws_v12.json"), "w"))
    sys.argv = [sys.argv[0]]
    sys.path.insert(0, os.path.join(HERE, "experiments"))
    from conformance_v10 import grid_configs
    json.dump(dict(rule="R2: all three models (seeds 0, 1, 2) accept; bounded-distance Hachimoji decoder, T = 32",
                   cfg_index=ci, cfg=grid_configs()[ci], calibration=top, full_check_FA_R2=fa_full),
              open(os.path.join(out_dir, "frozen_rule_v12.json"), "w"), indent=1)
    files = [protocol] + [os.path.join(out_dir, f) for f in ("manifest_v12.json", "draws_v12.json", "frozen_rule_v12.json",
                                                             "calib_selection_v12.json", "rules_D.json", "split_check_D.json")]
    files += sorted(glob.glob(os.path.join(out_dir, f"full_seed*_C2_cfg{ci}.npz")) +
                    glob.glob(os.path.join(out_dir, f"conformance_seed*_cfg{ci}.json")))
    for d in ("experiments", "models", "watermarking", "core", "evaluation", "training"):
        files += sorted(glob.glob(os.path.join(HERE, d, "*.py")))
    files += sorted(glob.glob(os.path.join(HERE, "*.py"))) + list(WEIGHTS.values())
    import creedsolo, reedsolo, galois                                     # noqa: E401
    files += [creedsolo.__file__, reedsolo.__file__]
    rec = dict(utc=datetime.datetime.utcnow().isoformat() + "Z", git_commit=run(["git", "-C", HERE, "rev-parse", "HEAD"]),
               python=sys.version, platform=platform.platform(), cpu=run("lscpu | grep 'Model name'"),
               pip_freeze=run([sys.executable, "-m", "pip", "freeze"]).splitlines(), weights=WEIGHTS,
               galois=galois.__version__, files={p: sha(p) for p in files})
    json.dump(rec, open(os.path.join(out_dir, "freeze_record_v12.json"), "w"), indent=1)
    print("frozen: cfg", ci, "; files", len(files), "; record sha256", sha(os.path.join(out_dir, "freeze_record_v12.json")))


if __name__ == "__main__":
    main(*sys.argv[1:])
