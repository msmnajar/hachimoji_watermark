"""Exploratory (not pre-specified) analysis of the accepted impostor pairs of the revision-10 evaluation.
Reads frozen_v10.json, U_pairs_seed*_*.npy and U_features_seed*_*.npz (patient ids only) from this folder;
writes verified/exploratory_fa_structure.json and verified/exploratory_fa_overlap.json. Changes nothing in the method."""
import json
import numpy as np

FZ = json.load(open('frozen_v10.json'))
R = {s: json.load(open(f'verified/U_results_seed{s}.json')) for s in (0, 1, 2)}


def label_to_file(seed, mod):                 # same distinct-configuration order as eval_final_v10.py
    done, m = {}, {}
    for label, item in FZ[str(seed)][mod]['codes'].items():
        if item == 'none':
            continue
        key = json.dumps([item['cfg'], item['T']], sort_keys=True)
        if key not in done:
            done[key] = len(done)
        m[label] = f'U_pairs_seed{seed}_{mod}_{done[key]}.npy'
    return m


def accepted(seed, mod, lab):
    m = label_to_file(seed, mod)
    if lab not in m:
        return None, None
    pat = np.load(f'U_features_seed{seed}_{mod}.npz')['patients']
    x = np.load(m[lab], allow_pickle=True)
    a = x[np.isin(x[:, 2], ['accept_genuine', 'accept_other'])][:, :2].astype(int)
    a = a[pat[a[:, 0]] != pat[a[:, 1]]]                     # different patients only (= reported FA)
    assert len(a) == R[seed]['modalities'][mod][lab]['FA']
    return a, len(pat)


structure, overlap = {}, {}
for mod in ('brats', 'nih', 'isic'):
    for s in (0, 1, 2):
        for lab in ('Hachimoji|T32|OP-A', 'DNA4|T32|OP-A', 'BCH|T32|OP-A', 'Hachimoji|T32|OP-B'):
            a, N = accepted(s, mod, lab)
            if a is None:
                continue
            if len(a) == 0:
                structure[f'{mod}|{s}|{lab}'] = dict(FA=0); continue
            deg = np.bincount(a.ravel(), minlength=N); k = max(1, int(np.ceil(0.01 * N)))
            hubs = np.argsort(deg)[::-1][:k]; und = {tuple(p) for p in a.tolist()}
            structure[f'{mod}|{s}|{lab}'] = dict(
                FA=len(a), involved=int((deg > 0).sum()), pct_involved=round(100 * (deg > 0).mean(), 1), max_per_patient=int(deg.max()),
                top1pct_k=k, top1pct_share=round(100 * np.isin(a, hubs).any(1).mean(), 1),
                reciprocal_pct=round(100 * sum((b, c) in und for c, b in und) / len(a), 1), unordered=len({tuple(sorted(p)) for p in und}))
    H = [{tuple(sorted(p)) for p in accepted(s, mod, 'Hachimoji|T32|OP-A')[0].tolist()} for s in (0, 1, 2)]
    U = H[0] | H[1] | H[2]
    fam = []
    for s in (0, 1, 2):
        row = dict(seed=s, hachimoji=len(H[s]))
        for f in ('BCH', 'DNA4'):
            a, _ = accepted(s, mod, f'{f}|T32|OP-A')
            row[f'shared_with_{f}'] = None if a is None else len(H[s] & {tuple(sorted(p)) for p in a.tolist()})
        fam.append(row)
    overlap[mod] = dict(union_over_seeds=len(U), in_all_3_seeds=len(H[0] & H[1] & H[2]),
                        in_at_least_2_seeds=sum(sum(p in h for h in H) >= 2 for p in U), within_seed_family_overlap=fam)
json.dump(structure, open('verified/exploratory_fa_structure.json', 'w'), indent=1)
json.dump(overlap, open('verified/exploratory_fa_overlap.json', 'w'), indent=1)
print(json.dumps(overlap, indent=1))
