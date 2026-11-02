# Revision 12: certified verification by agreement of three models (second pre-registered study, NIH)

This revision adds the second pre-registered study of the verification decision: its protocol, scripts, freeze records and results. It also adds the deviation log, the raw decisions and the run logs. The rev12 manuscript reports this study in Sections 4.2 and 5.6 and Table 3.

**Result.** The frozen rule accepts an image only if AIF-Net seeds 0, 1 and 2 all decode its record with Hachimoji configuration 1185.
- It made **0 false acceptances among 30,000** independent impostor pairs drawn from 22,326 unused NIH patients.
- Clopper–Pearson one-sided 95% bound: 0.99857 × 10⁻⁴ after the finite-population correction.
- So "FAR ≤ 10⁻⁴ at 95% confidence" holds for that population.
- Genuine acceptance: 0.6653 (95% CI 0.6584–0.6718).
- See `results_v12/T_RESULTS_v12.md` for the limits, including that model 0 alone also had 0 false acceptances on this test.

## Contents
| Path | What |
|---|---|
| `results_v12/PROTOCOL_v12.md` | Frozen protocol (version 4; SHA-256 cb8c6605…). `PROTOCOL_v12_PLAN_v*.md` are the earlier versions. |
| `results_v12/manifest_v12.json`, `listings/` | NIH partitions D 2000, B 2000, C2 3000, T 22,326 (identifiers only, no images); the laptop listings and archive hashes. |
| `results_v12/rules_D.json`, `split_check_D.json`, `early_seed0_D.json` | Development on D: feasibility gate and split-half check. Development evidence only. |
| `results_v12/calib_selection_v12.json` | Calibration on C2: every configuration, ranked under R2 (k = 3) and R0. |
| `results_v12/full_seed*_C2_cfg1185.npz`, `conformance_seed*_cfg1185.json` | Full decoding of every C2 pair, and conformance against the independent reference (`experiments/ref_v10.py`). |
| `results_v12/freeze_record_v12.json` | Current freeze record: SHA-256 3533f5db…, git commit 10f8565. `freeze_record_v12_original.json` (9b4b4e43…) and `freeze_record_v12_D1.json` (d65690a4…) are the records before deviations D1 and D2; each differs only in the hash of `experiments/eval_final_v12.py`. |
| `results_v12/draws_v12.json`, `frozen_rule_v12.json` | Test draws (fixed at the freeze from the listing) and the frozen rule. |
| `results_v12/T_results_v12.json`, `T_RESULTS_v12.md` | Final test results and the report. |
| `results_v12/decisions/` | Raw decisions: the status of every impostor pair per model (`T_status_seed*_chunk*.json`, in pair order) and the genuine accept matrices (500 patients × 24 operations; `T_genuine_seed*.json`). |
| `results_v12/DEVIATIONS_v12.md`, `access_log_T.txt`, `T_authorization_log.txt`, `T_transfer_log.txt`, `logs/` | Deviations D1 and D2, every guarded access, the authorization, the image transfer, and the run logs. |
| `results_v12/CHANGES_rev12.md` | Manuscript changes and the source file of every new number. |
| `experiments/*_v12.py` | Scripts: manifest, image preparation, features, cost engine, rules, split check, selection, full check, conformance, freeze, guarded final test. |
| `results_v10/exploratory_fa_analysis.py`, `results_v10/verified/exploratory_fa_*.json` | Revision 11: the exploratory analysis of the revision-10 false acceptances (not pre-specified). |

## Order of operations
1. `build_manifest_v12.py` → `prep_v12.py` (on the laptop) → `features_v12.py` (D, B, C2) → `costs_run_v12.py` → `rules_v12.py`, `split_check_v12.py` (development).
2. `select_v12.py` (C2) → `fullcheck_v12.py` → `conformance_v12.py` → `make_freeze_v12.py`.
3. `eval_final_v12.py`. It refuses to run unless every hash matches the freeze record and the git tree is clean, and it logs every access.

## Verify the headline numbers from the raw decisions
```python
import json, glob, numpy as np
D = json.load(open("results_v12/draws_v12.json")); k = D["k_pairs"]; d = D["draws"]
same = np.array([d[2*r] == d[2*r+1] for r in range(k)])
acc = [np.array(sum((json.load(open(f)) for f in sorted(glob.glob(f"results_v12/decisions/T_status_seed{s}_chunk*.json"))), [])) for s in (0, 1, 2)]
acc = [np.isin(a, ["accept_genuine", "accept_other"]) & ~same for a in acc]
print("FA (all three models):", int((acc[0] & acc[1] & acc[2]).sum()), "of", k)
```

## Not included
- Images (available from the NIH ChestX-ray14 provider).
- Feature and cost caches (`*.npz` outside `full_seed*`).
- Third-party pretrained weights.

The AIF-Net weights are those of revision 10 (`models/aifnet_v4*.pt`; hashes in the freeze record).
