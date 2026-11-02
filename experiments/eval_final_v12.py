# experiments/eval_final_v12.py  (revision 12) - the ONLY script that reads T_NIH images or features
"""Primary NIH certification test (protocol plan v4, Section 4.1) of the frozen rule.
Guard: runs only if freeze_record_v12.json exists, every file it lists has the recorded SHA-256 (protocol, frozen rule,
manifest, draws, scripts, weights), the weights given are the frozen weights, and the git tree is clean.
Every access is appended to access_log_T.txt.

Design (fixed in draws_v12.json at the freeze, from the listing only):
  impostor draws: 2k = 60,000 i.i.d. draws with replacement from T_NIH (RandomState(2029)); pair r = (draw 2r, draw 2r+1),
                  registrant first, probe second; pairs of the same patient are not impostor attempts (h' = 0);
  genuine patients: 500 patients of T_NIH without replacement (RandomState(2030)), 24 operations each.
Steps per model seed s (0, 1, 2) with the frozen configuration and T = 32:
  1. features (features_v10.job: 5-view TTA; attacked copies only for the genuine patients), cached per seed;
  2. records: content drawn by RandomState(1) in pair order (registrants) / genuine order;
  3. full decoding (v10_decision.Coder.verify_batch) of every probe against its registrant and of every attacked copy.
Rule R2 (primary): accept iff all three models accept (accept_genuine or accept_other). R0 (model 0) reported as reference.
Statistics: FA among k pairs; Clopper-Pearson one-sided 95% upper bound on p' = E h'; p <= bound / (1 - 1/P), P = |T_NIH|;
claim "FAR <= 1e-4 (95%)" iff that bound <= 1e-4. Genuine acceptance with a 95% patient-cluster bootstrap CI (B = 2000, seed 0).
Usage: python experiments/eval_final_v12.py <out_dir> <img_root>
"""
import datetime
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "experiments"))
_a = sys.argv; sys.argv = [_a[0]]
import features_v10 as FV                                                   # noqa: E402
from conformance_v10 import grid_configs                                    # noqa: E402
sys.argv = _a
import v10_decision as VD                                                   # noqa: E402
from core.key_generator import PatientKey                                   # noqa: E402
from eval_cached import meta_2d                                             # noqa: E402

ACC = ("accept_genuine", "accept_other")
CHUNK = int(os.environ.get("V12_CHUNK", "1000"))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def guard(out_dir):
    rp = os.path.join(out_dir, "freeze_record_v12.json")
    if not os.path.exists(rp):
        raise SystemExit("GUARD: not frozen")
    R = json.load(open(rp))
    for path, h in R["files"].items():
        if not os.path.exists(path) or sha(path) != h:
            raise SystemExit(f"GUARD: hash mismatch {path}")
    if subprocess.run(["git", "-C", HERE, "status", "--porcelain"], capture_output=True, text=True).stdout.strip():
        raise SystemExit("GUARD: git tree not clean")
    with open(os.path.join(out_dir, "access_log_T.txt"), "a") as f:
        f.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), argv=sys.argv,
                                freeze_record_sha256=sha(rp))) + "\n")
    return R


def cp_upper(x, n, alpha=0.05):
    from scipy.stats import beta
    return float(beta.ppf(1 - alpha, x + 1, n - x)) if x < n else 1.0


def features(items, gen_set, weights, img_root, fp):
    """Resumable: items are processed in chunks of CHUNK, each saved atomically; the chunks are then assembled."""
    if os.path.exists(fp):
        return dict(np.load(fp))
    from multiprocessing import Pool
    z, att = [None] * len(items), {}
    for c0 in range(0, len(items), CHUNK):
        cp = f"{fp[:-4]}_chunk{c0 // CHUNK:03d}.npz"
        idx = list(range(c0, min(c0 + CHUNK, len(items))))
        if not os.path.exists(cp):
            args = [(FV.load_image("nih", items[i], img_root), weights, i in gen_set) for i in idx]
            with Pool(2) as pool:
                res = pool.map(FV.job, args, chunksize=4)
            g = [k for k, i in enumerate(idx) if i in gen_set]
            np.savez(cp + ".tmp.npz", idx=np.array(idx), z=np.stack([r[0] for r in res]),
                     gidx=np.array([idx[k] for k in g], int),
                     z_att=np.stack([res[k][1] for k in g]) if g else np.zeros((0, len(FV.OPS), 512)))
            os.replace(cp + ".tmp.npz", cp)
        with np.load(cp) as C:                      # [deviation D1] read each array once and copy rows (memory)
            Ci, Cz, Cg, Ca = C["idx"], C["z"], C["gidx"], C["z_att"]
        for k, i in enumerate(Ci):
            z[int(i)] = Cz[k].copy()
        for k, i in enumerate(Cg):
            att[int(i)] = Ca[k].copy()
    g = sorted(gen_set)
    F = dict(z=np.stack(z), names=np.array([FV.key_name(it) for it in items]),
             gen_pos=np.array(g, int), z_att=np.stack([att[i] for i in g]))
    np.savez(fp + ".tmp.npz", **F); os.replace(fp + ".tmp.npz", fp)
    return F


DCHUNK = int(os.environ.get("V12_DCHUNK", "1000"))


def _pair(a):
    """One impostor attempt: register the registrant's record, full decoding of the probe (as before deviation D2)."""
    name, za, zb, bits, cfg = a
    cd = VD.Coder(PatientKey(meta_2d(name)).sub("hrs"), cfg, 32)
    rec = cd.register(za, bits)
    return str(cd.verify_batch(zb[None], rec)[1][0])


def _genuine(a):
    name, za, zatt, bits, cfg = a
    cd = VD.Coder(PatientKey(meta_2d(name)).sub("hrs"), cfg, 32)
    rec = cd.register(za, bits)
    return [bool(x == "accept_genuine") for x in cd.verify_batch(zatt, rec)[1]]


def decisions(s, F, draws, gen_patients, pos, cfg, out_dir):
    """[deviation D2] Same decisions as the sequential loop of the frozen script, made resumable and run on 2 processes:
    the record contents are drawn first, in the same order from the same RandomState(1) stream (content_bits is fixed by
    the configuration), then the attempts are decided in chunks of DCHUNK pairs, each chunk saved atomically."""
    from multiprocessing import Pool
    k = len(draws) // 2
    names = [str(x) for x in F["names"]]
    nb = VD.Coder(PatientKey(meta_2d(names[pos[draws[0]]])).sub("hrs"), cfg, 32).content_bits
    rs = np.random.RandomState(1)
    bits = []
    for r in range(k):
        a = pos[draws[2 * r]]
        cb = VD.Coder(PatientKey(meta_2d(names[a])).sub("hrs"), cfg, 32).content_bits
        assert cb == nb
        bits.append(list(rs.randint(0, 2, cb)))
    st = []
    for c0 in range(0, k, DCHUNK):
        cp = os.path.join(out_dir, f"T_status_seed{s}_chunk{c0 // DCHUNK:03d}.json")
        if not os.path.exists(cp):
            args = [(names[pos[draws[2 * r]]], F["z"][pos[draws[2 * r]]], F["z"][pos[draws[2 * r + 1]]], bits[r], cfg)
                    for r in range(c0, min(c0 + DCHUNK, k))]
            with Pool(2) as pool:
                res = pool.map(_pair, args, chunksize=8)
            json.dump(res, open(cp + ".tmp", "w")); os.replace(cp + ".tmp", cp)
        st += json.load(open(cp))
    gp = os.path.join(out_dir, f"T_genuine_seed{s}.json")
    if not os.path.exists(gp):
        gpos = {int(g): j for j, g in enumerate(F["gen_pos"])}
        rs = np.random.RandomState(1); args = []
        for p in gen_patients:
            a = pos[p]
            cb = VD.Coder(PatientKey(meta_2d(names[a])).sub("hrs"), cfg, 32).content_bits
            args.append((names[a], F["z"][a], F["z_att"][gpos[a]], list(rs.randint(0, 2, cb)), cfg))
        with Pool(2) as pool:
            res = pool.map(_genuine, args, chunksize=4)
        json.dump(res, open(gp + ".tmp", "w")); os.replace(gp + ".tmp", gp)
    return st, np.array(json.load(open(gp)), bool)


def main(out_dir, img_root):
    R = guard(out_dir)
    FR = json.load(open(os.path.join(out_dir, "frozen_rule_v12.json")))
    D = json.load(open(os.path.join(out_dir, "draws_v12.json")))
    cfg = grid_configs()[FR["cfg_index"]]
    assert cfg == FR["cfg"]
    draws, gen_patients = D["draws"], D["genuine_patients"]
    uniq = sorted(set(draws) | set(gen_patients))
    pos = {p: i for i, p in enumerate(uniq)}
    items = [dict(patient=p, file=f"NIH_ChestXray14/images/{p}_000.png") for p in uniq]
    gen_set = {pos[p] for p in gen_patients}
    k = len(draws) // 2
    status, gen = {}, {}
    for s in (0, 1, 2):
        w = R["weights"][f"seed{s}"]
        F = features(items, gen_set, w, img_root, os.path.join(out_dir, f"T_features_seed{s}.npz"))
        status[s], gen[s] = decisions(s, F, draws, gen_patients, pos, cfg, out_dir)   # [deviation D2]
    same = np.array([draws[2 * r] == draws[2 * r + 1] for r in range(k)])
    acc = {s: np.array([x in ACC for x in status[s]]) & ~same for s in (0, 1, 2)}
    P = D["population_size"]
    out = dict(rule=FR, k_pairs=k, same_patient_pairs=int(same.sum()), population_size=P)
    for name, a in (("R2", acc[0] & acc[1] & acc[2]), ("R0", acc[0])):
        x = int(a.sum()); ub = cp_upper(x, k)
        out[name] = dict(FA=x, cp_upper95_p_prime=ub, upper95_finite_population=ub / (1 - 1 / P),
                         claim_FAR_le_1e4=bool(ub / (1 - 1 / P) <= 1e-4))
    out["mechanism_b_any_model"] = {s: int(sum(x == "accept_other" for x in status[s])) for s in (0, 1, 2)}
    out["per_model_FA"] = {s: int(acc[s].sum()) for s in (0, 1, 2)}
    for name, G in (("R2", gen[0] & gen[1] & gen[2]), ("R0", gen[0])):
        rng = np.random.default_rng(0); n = len(G)
        boot = [G[rng.integers(0, n, n)].mean() for _ in range(2000)]
        out[name]["genuine_accept"] = float(G.mean())
        out[name]["genuine_accept_ci95"] = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
        out[name]["genuine_per_op"] = dict(zip([str(o) for o in FV.OPS], G.mean(0).round(4).tolist()))
    json.dump(out, open(os.path.join(out_dir, "T_results_v12.json"), "w"), indent=1)
    print(json.dumps({kk: out[kk] for kk in ("k_pairs", "same_patient_pairs")}),
          {r: {kk: out[r][kk] for kk in ("FA", "upper95_finite_population", "claim_FAR_le_1e4", "genuine_accept")} for r in ("R2", "R0")})


if __name__ == "__main__":
    main(*sys.argv[1:])
