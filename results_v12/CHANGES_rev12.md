# Revision 12 (no page limit): certified decision by agreement of three models

Base: `JAIR_submission_rev11` (unchanged). All revision 10 and 11 numbers are kept. One new result is added: the second pre-registered study (revision 12 protocol, version 4, frozen).

## Source of every new number
| Value | Source file (`runs/v12`) |
|---|---|
| 29,326 eligible NIH patients; D 2000, B 2000, C2 3000, T 22,326 | `manifest_v12.json` |
| D gate and split-half check | `rules_D.json`, `split_check_D.json` (development; described, not reported as evidence) |
| 726 configurations, 2 feasible, configuration 1185, GAR 0.6568, single-model FA 8/127/70 on C2 | `calib_selection_v12.json`, `full_seed{0,1,2}_C2_cfg1185.npz` |
| 51,820 conformance attempts (17,209 + 17,338 + 17,273), 0 mismatches | `conformance_seed{0,1,2}_cfg1185.json` |
| 30,000 pairs, 20,838 distinct patients, 1 same-patient pair, FA 0, bounds 0.99853e-4 / 0.99857e-4 | `T_results_v12.json`, `draws_v12.json` (recomputed independently from `T_status_seed*`) |
| Genuine acceptance 0.6653 [0.6584, 0.6718]; model 0 0.7274 [0.7207, 0.7338]; per operation | `T_results_v12.json`, `T_genuine_seed*.json` |
| 0.25 s per registration per model | timed on development set D (40 records) |
| Freeze: commit 10f8565, record 3533f5db…; deviations D1, D2 | `freeze_record_v12.json`, `DEVIATIONS_v12.md` |

## Manuscript changes
| Location | Change |
|---|---|
| Abstract, Results | The "not demonstrated" statement is now limited to the single-model rules. New: the second pre-registered study; agreement of all three models; 0 false acceptances among 30,000 independent impostor pairs; FAR ≤ 1e-4 at 95% for 22,326 NIH patients; 66.5% genuine acceptance (95.4–100% for clinical operations, ≤ 1% for rotation and cropping). |
| Abstract, Conclusions | Single-model control does not transfer; model agreement reaches the certified bound at reduced genuine acceptance. |
| Contributions | New item 6, "Certified verification by model agreement". Volumetric verification becomes item 7. |
| Section 3.3 | New paragraph "Model agreement": one offset per model, same content and tag; three feature extractions. |
| Section 4.1 | Mentions the 29,326 unused NIH patients. |
| Section 4.2 | New paragraph "Second pre-registered study". It covers: motivation (disclosed); partitions; development on D; rule fixed before calibration; selection criterion; freeze; test design; Clopper–Pearson bound (new reference, verified); claim rule; genuine acceptance with bootstrap; model 0 as reference. |
| Section 5.6 (new) | "Certified Decision by Model Agreement": calibration, test, Table 3 (per operation), and interpretation. |
| Section 6 | Scope: the certified result's population, and the planned external test. Decision reliability: rewritten; the bound is set by the test size, and the test cannot separate agreement from a single model. Screening was dropped and remains untested. Robustness: the certified configuration rejects rotation and cropping. |
| Conclusion | The final sentence now reports the certified result with its genuine acceptance and limits. |
| Checklist explanation | The second study's history: four protocol versions, amendments, D not used as evidence, freeze record, the two deviations and their handling, independent recomputation. |
| References | Added Clopper and Pearson (1934), Biometrika 26(4), 404–413, doi:10.1093/biomet/26.4.404. Checked on the OUP article page. |

## Honest limits stated in the paper
- The bound of 1e-4 is the most that 30,000 error-free pairs can certify; it is not an estimate of the rate.
- Model 0 alone also had 0 false acceptances on the test. Its C2 rate predicts about 0.03, so the test does not show that agreement is safer. That evidence comes from C2 and D only.
- Agreement costs 6.2 points of genuine acceptance against model 0 with the same configuration.
- The certified configuration does not tolerate rotation, cropping or histogram equalisation.
- The certificate covers random impostors from one NIH population, one image per patient; not adversarial images and not other institutions.

## Not changed
- Title, Tables 1–2, all revision 10/11 numbers, and the first study's statistics.
- Wording note: the protocol text calls the test pairs "patient-disjoint". They are independent, but a patient can appear in several pairs (the draws are with replacement). The paper therefore says "independent".
