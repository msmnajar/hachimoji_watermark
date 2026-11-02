# Revision 12: primary NIH test, results (computed 2026-11-02)

Frozen rule: R2 (all three AIF-Net v4 models, seeds 0, 1, 2, must accept). Configuration 1185: HRS8, GF(8), 24 blocks, n = 7, K = 4, s = 0, 256 content bits, HMAC tag T = 32.
Freeze record SHA-256 3533f5db… (after deviations D1 and D2; see `DEVIATIONS_v12.md`). Last guarded access: 2026-11-02 08:35 UTC.

## Test design
- 30,000 impostor pairs from 60,000 i.i.d. draws with replacement from T_NIH (P = 22,326 patients; 20,838 distinct images).
- 1 same-patient pair, excluded as an impostor attempt; all three models accepted it as genuine.
- 500 genuine patients × 24 operations.

## Primary result (R2)
- False acceptances: **0 / 30,000**.
- Clopper–Pearson one-sided 95% upper bound: 0.99853e-4; after the finite-population factor 1/(1 − 1/P): **0.99857e-4**.
- **Pre-registered claim "FAR ≤ 1e-4 (95% confidence)": holds.** Margin: a single false acceptance would have failed it.
- Genuine acceptance: **0.6653**, 95% patient-cluster bootstrap CI [0.6584, 0.6718]. Calibration value on C2 was 0.6568.

## Reference and mechanism checks
- R0 (model 0 alone): 0 false acceptances (same bound); genuine acceptance 0.7274, CI [0.7207, 0.7338].
- Per-model false acceptances: 0, 0, 0. Wrong-content acceptances (mechanism b): 0, 0, 0.
- Single-model genuine acceptance: 0.7274 / 0.7376 / 0.7409.
- Independent recomputation from the saved decision files reproduces every number above.

## Interpretation
- **R0 is not shown to fail at this size.** R0 also had 0 false acceptances. Its single-model rates on C2 (8–127 per 9.0M pairs) predict well under 1 false acceptance in 30,000 pairs. So this test certifies R2 at 1e-4 but cannot show that R2 is safer than R0.
  - R0 was ruled out at selection (C2), not by this test.
  - R2 costs about 6 points of genuine acceptance.
- **The 1e-4 bound is a sample-size ceiling, not an estimate.** It is the best any 30,000-pair test with 0 errors can certify. The development and calibration data suggest the true rate is far lower, but that is not certified.

## Genuine acceptance per operation (R2 / R0)
| Operation | R2 | R0 |
|---|---|---|
| Gaussian noise 5 / 10 / 20 / 40 | 0.976 / 0.934 / 0.720 / 0.354 | 0.990 / 0.964 / 0.880 / 0.618 |
| Salt-and-pepper 1% / 5% / 10% | 0.894 / 0.690 / 0.374 | 0.954 / 0.848 / 0.686 |
| JPEG 90 / 70 / 50 / 30 | 1.000 / 0.992 / 0.988 / 0.954 | 1.000 / 1.000 / 0.996 / 0.972 |
| Median 3 / 5 | 0.992 / 0.970 | 1.000 / 0.990 |
| Rotation 5° / 10° / 30° | 0.002 / 0.000 / 0.000 | 0.082 / 0.008 / 0.000 |
| Scaling 0.5 / 0.75; downsampling ×2 | 0.998 / 0.998; 0.998 | 1.000 / 1.000; 1.000 |
| Crop 10% / 25% | 0.008 / 0.000 | 0.096 / 0.000 |
| Histogram equalisation | 0.126 | 0.374 |
| PACS PNG / PACS JPEG95 | 1.000 / 1.000 | 1.000 / 1.000 |
