# experiments/cost_v12.py  (revision 12)
"""Decoding cost of every verification attempt, for every grid configuration of a decoder group.

For an attempt (record i, received logits z) and a configuration with s erasures, the decoding cost is
    cost = max over blocks b of (2 e_b + s),
where e_b counts the NON-erased symbols of block b that differ from the registrant's own symbols (the s least reliable
received symbols per block are erased, stable order). The revision-10 bounded-distance rule accepts with the
registrant's own code word iff cost <= n - K (RS) or <= 2t (BCH) - the exact condition of revision 10 (T1 conformance:
0 mismatches against the complete decoder). The other acceptance mechanism of revision 10, a different code word
passing the tag, never occurred there (FA_b = 0 in all 144 rules) and is checked by full decoding of the final rule.

Rules of revision 12 are functions of these costs:
  R0: cost <= bound(cfg);  R1: cost <= min(bound(cfg), r_i), r_i = record-specific radius set at registration;
  R2: at least k of 3 models accept.
"""
import numpy as np

import v10_decision as VD
from core.key_generator import PatientKey
from eval_cached import meta_2d


def group_key(c):
    return (c["fam"], c["q"], c["il"]) + ((c["nblk"], c["nc"]) if c["fam"] == "BCH" else ())


def bound_of(c):
    return 2 * c["t"] if c["fam"] == "BCH" else c["nc"] - c["k"]


class Group:
    """All grid configurations sharing symbols (same family, q, bit order; same blocks for BCH)."""

    def __init__(self, cfgs):
        self.cfgs = cfgs
        self.c0 = cfgs[0]
        self.s_values = sorted({c["s"] for c in cfgs})
        self.max_bound = max(bound_of(c) for c in cfgs)

    def coder(self, name):
        return VD.Coder(PatientKey(meta_2d(str(name))).sub("hrs"), self.c0, 0, check_content=False)

    def costs(self, z_reg, name_reg, Z):
        """Costs (len(Z), len(s_values)) of the received logits Z against the record of (z_reg, name_reg)."""
        cd = self.coder(name_reg)
        S = VD.sel_idx(z_reg, self.c0["q"]); order, rules = cd.stream(len(S))
        sig0, _ = cd.symbols(z_reg[S][None], order, rules)
        sig, rel = cd.symbols(Z[:, S], order, rules)
        P, nb, nc = len(Z), cd.nblk, cd.nc
        err = (sig != sig0).reshape(P, nb, nc)
        o = np.argsort(rel.reshape(P, nb, nc), -1, kind="stable")
        cum = np.concatenate([np.zeros((P, nb, 1), int), np.cumsum(np.take_along_axis(err, o, -1), -1)], -1)
        tot = err.sum(-1)
        return np.stack([(2 * (tot - cum[..., s]) + s).max(-1) for s in self.s_values], -1)


def groups(cfgs, families=None):
    G = {}
    for i, c in enumerate(cfgs):
        if families and c["fam"] not in families:
            continue
        G.setdefault(group_key(c), []).append(i)
    return {k: (Group([cfgs[i] for i in v]), v) for k, v in G.items()}


def impostor_costs(grp, F_reg, F_probe=None, exclude_self=True):
    """Sparse impostor costs: rows (i, j, s_index, cost) with cost <= group max bound, plus, per record and s value,
    the minimum cost over all probes (dense, for registration-time screening).
    F_probe None: probes are the other images of F_reg (ordered pairs i != j)."""
    same = F_probe is None
    Zp = F_reg["z"] if same else F_probe["z"]
    rows, mins = [], np.zeros((len(F_reg["z"]), len(grp.s_values)), np.int16)
    for i in range(len(F_reg["z"])):
        C = grp.costs(F_reg["z"][i], F_reg["names"][i], Zp)
        if same and exclude_self:
            C[i] = 10 ** 4
        mins[i] = C.min(0)
        j, k = np.nonzero(C <= grp.max_bound)
        if len(j):
            rows.append(np.stack([np.full(len(j), i), j, k, C[j, k]], 1))
    return (np.concatenate(rows).astype(np.int32) if rows else np.zeros((0, 4), np.int32)), mins


def genuine_costs(grp, F):
    """Costs (n_gen, n_ops, len(s_values)) of the attacked copies against their own records."""
    out = []
    for k, i in enumerate(F["gen_idx"]):
        out.append(grp.costs(F["z"][i], F["names"][i], F["z_att"][k]))
    return np.stack(out) if out else np.zeros((0, 0, len(grp.s_values)), int)
