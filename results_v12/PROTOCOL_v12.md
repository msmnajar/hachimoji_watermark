# Revision 12 (parallel study): collision-aware, certifiable zero-watermark verification
**Protocol, version 4 (for freezing).** Version 3 plus Section 12 (calibration on C2, checks of the selected rule, and the final test design). T_NIH has not been featurized or viewed. Status: manifest built; D, B and C2 images prepared and transferred; features being extracted. **T_NIH has not been featurized.**

Working title: *Certified false-acceptance control for medical zero-watermark verification: collision-aware registration and model agreement*

---

## 0. Why this study, and what it must deliver

Revision 10 found three things, and this study builds on them:
- A rule calibrated on 300 patients did not keep its false-acceptance budget on new patients. At the 8/89,700 operating point, the observed rates were 1.1–2.1 × 10⁻⁴ (BraTS, NIH).
- A 95% claim "FAR ≤ 10⁻⁴" needs about 30,000 patient-disjoint impostor pairs with no false acceptance, which means about 60,000 patient draws.
- An exploratory analysis (not pre-specified) found that the false acceptances are feature collisions:
  - they are concentrated on few patients: the top 1% of patients take part in 37–63% of them;
  - they rarely recur across independently trained models: of 176/334/237 colliding pairs, 1/5/2 occur in all three models.

**Disclosure that must appear in the paper:** the method ideas below were motivated by that revision-10 analysis. The revision-10 untouched cohort is never used again: not for design, not for calibration, not for testing.

**Target contribution:**
1. The first certified result, if it holds: a medical zero-watermark decision that verifies attacked images with an exact payload at a one-sided 95% FAR bound ≤ 10⁻⁴ on a stated chest-radiograph population. The novelty claim requires the literature check in Section 9.
2. An external, cross-institution test of the same frozen rule on a second chest-radiograph release.

The study is designed so that a negative outcome is still publishable. In that case it reports how far collision-aware registration and model agreement reduce the FAR, with exact counts.

**Primary hypothesis (H1).** The frozen rule has FA = 0 among ≥ 29,956 patient-disjoint impostor pairs drawn i.i.d. from the NIH test population. This gives a Clopper–Pearson one-sided 95% bound ≤ 10⁻⁴. Its genuine acceptance is reported, not a hypothesis.

**Power (exact, for planning only).** P(FA = 0 among 29,956 independent pairs) by true FAR:

| True FAR | P(FA = 0) |
|---|---|
| 1 × 10⁻⁶ | 0.97 |
| 3 × 10⁻⁶ | 0.91 |
| 1 × 10⁻⁵ | 0.74 |
| 3 × 10⁻⁵ | 0.41 |
| 1 × 10⁻⁴ | 0.05 |

So the method must reduce the FAR roughly 10–100× below the revision-10 OP-A rates before the test has a realistic chance. Development (Section 3) checks this before anything is frozen.

---

## 1. Data

### 1.1 NIH ChestX-ray14: already on the laptop (112,120 images, all patients); no download needed
- **Eligible:** every NIH patient not used in any earlier revision (training pool, revision-9 test, revision-10 calibration and untouched cohorts). This leaves about 29,300 patients. *The exact number is computed by the manifest script from the release listing; the value here is approximate.*
- **One image per patient:** `<patient>_000.png`, as in revision 10.
- **Disjoint partitions** (seeded permutation, `RandomState(2027)`; sizes to be confirmed in review):

| Partition | Patients | Use |
|---|---|---|
| D (development) | 2,000 | Free use for method design and debugging. Never reported as evidence. |
| B (background) | 2,000 | Part of the method: every new record is screened against B at registration (Section 2, R1). |
| C2 (calibration) | 3,000 | Selection of the configuration and the margin. 8,997,000 ordered pairs. |
| T_NIH (test population) | remaining, about 22,300 | Population for the primary test. Sampled only by i.i.d. draws with replacement (Section 4). Never featurized before the freeze. |

### 1.2 CheXpert: external test (requires your registration)
- **Size:** 224,316 radiographs of 65,240 patients (Irvin et al., 2019, arXiv:1901.07031; abstract checked).
- **Version:** `CheXpert-v1.0-small` (downsampled JPGs). The full-resolution release does not fit the 20 GB free on drive E:.
  - The size of the small version is *unverified — requires confirmation* (commonly reported as about 11 GB).
  - The downsampling is a preprocessing difference from NIH (1024 px PNG) and will be reported as part of the domain shift.
- **Access:** registration and acceptance of the Stanford Research Use Agreement on the CheXpert page, in your name. Neither Claude's cloud workspace nor your laptop's sandbox can reach the download hosts.
- **Use:** the external test of the frozen rule, by i.i.d. draws from the CheXpert patients (first frontal image per patient). Nothing from CheXpert is used for design or calibration.

### 1.3 Optional second external set (decide in review)
- **PadChest:** more than 160,000 images of 67,000 patients (Bustos et al., arXiv:1901.07441; abstract checked). Registration is required, and the full release is far larger than the free disk.
- **MIMIC-CXR-JPG:** 377,110 images. It requires PhysioNet credentialing, CITI training and a data use agreement, which take weeks.
- **Recommendation:** not in version 1.

### 1.4 BraTS and ISIC: out of scope for certification
Their releases have no patients left in the same population. Other releases (other BraTS cohorts, other ISIC archive years) are different populations. If used at all, they are labelled as exploratory external robustness checks.

---

## 2. Method candidates (frozen AIF-Net seeds 0, 1, 2; no retraining)

All candidates use the revision-10 pipeline: features, key-stream order, the bounded-distance decoder, and HMAC tag T = 32. Revision 10 showed that tag length is irrelevant to these false acceptances.

| ID | Rule | What it targets |
|---|---|---|
| R0 | Revision-10 rule, re-selected on C2. Reference only. | Baseline: shows the effect of a 10× larger calibration cohort alone. |
| R1 | **Collision-aware registration (record-specific radius).** At registration, the new record is tested against the clean images of background set B. The record stores the largest correction radius r_i ≤ the code capacity at which no B image is accepted, minus a margin δ. Verification accepts only if the decoded word lies within r_i. | Hub records, the "lambs" of Doddington et al. (1998; see note). These are records that many different images can match. |
| R2 | **Model agreement.** Accept only if k of the 3 independently trained models accept (k = 2 or 3, selected on C2). | Collisions are model-specific; across the three models they rarely recur. |
| R3 | R1 + R2. | Both. |

- **Doddington et al. (1998)**, "Sheep, goats, lambs and wolves: a statistical analysis of speaker performance in the NIST 1998 speaker recognition evaluation". Title and authors were checked on the MIT Lincoln Laboratory page. The venue (ICSLP 1998) is *unverified — requires confirmation*.
- **Record contents:** r_i adds a few bits to the record, which stays a zero-watermark record (no pixel changes). Whether r_i leaks information is analyzed in the paper.
- **Costs:** registration cost grows with |B| (R1) and with the number of models (R2); both are reported.

### 2.1 Selection on C2 (pre-specified)
For each candidate, the grid (configurations × δ for R1 × k for R2) is ranked by genuine acceptance on C2: 300 patients × 24 operations, with attacked copies. Constraints:
- FA = 0 among all 8,997,000 ordered pairs of C2;
- at least 64 content bits.

Further rules:
- **Full decoding** of the top candidate, down the ranked list with no cap, as in revision 10.
- **Primary rule** = the best candidate across R0–R3 under this criterion. Ties go to the simpler rule (R0 < R1 < R2 < R3).
- If no candidate qualifies, the study stops before testing and reports this.

### 2.2 Feasibility gate (before freezing)
- On D only, estimate the FAR of R1–R3 from all ordered pairs of D (3,998,000 pairs) and their genuine acceptance.
- If no candidate shows an estimated FAR ≤ 1 × 10⁻⁵ at genuine acceptance ≥ 0.70, report this to you and the reviewer before freezing. The power table in Section 0 shows why.
- These D numbers are development evidence only; they are never reported as results.

---

## 3. Development (D only)
- Implement R1 and R2 in new scripts. The revision-10 scripts stay frozen and untouched.
- Unit tests: the reduced-radius decision agrees with the independent reference decoder (`ref_v10.py`, extended), and conformance on D is 0 mismatches.
- Measure registration and verification time.

---

## 4. Final evaluation (after freeze and explicit approval)

### 4.1 Primary: NIH certification test
- **Draws:** 2k = 59,912 draws with replacement (`RandomState(2029)`) from T_NIH, paired as (1,2), (3,4), …, which gives k = 29,956 ordered pairs. Within a pair, the first draw is the registrant and the second the probe.
- **Same-patient pairs** (probability about 1/22,300 each) are not impostor attempts. They are excluded by the kernel h′, as in revision 10; their number is reported.
- **Statistic:** FA among the k pairs.
  - Clopper–Pearson one-sided 95% upper bound on p′ = E h′.
  - The bound on the NIH finite-population FAR divides by (1 − 1/P), as in revision 10.
  - The pairs are independent because draws are i.i.d. and no draw is shared, so no U-statistic argument is needed.
- **Claim rule (fixed):** "FAR ≤ 10⁻⁴ at 95% confidence on the NIH population" only if this bound ≤ 10⁻⁴, which in practice means FA = 0.
- **Genuine acceptance:** 500 patients drawn from T_NIH × 24 operations.

### 4.2 Secondary: external CheXpert test (same frozen rule, no recalibration)
- Same design: i.i.d. draws from the CheXpert patient population, with k as large as the data allow (about 30,000 pairs need about 60,000 draws). Plus genuine acceptance on 500 patients × 24 operations.
- **Same claim rule,** stated for the CheXpert population.
- **Cross-institution statement:** the frozen NIH rule applied without change to another hospital's release.

### 4.3 Also reported
- R0 under the same test, as the reference;
- the mechanism of every false acceptance;
- patients involved;
- registration and verification time;
- NC robustness on the test draws (descriptive).

---

## 5. Statistics summary

| Quantity | Status |
|---|---|
| Clopper–Pearson bound on k i.i.d. disjoint pairs (NIH, CheXpert) | Primary / secondary, rigorous for the stated finite populations |
| Genuine acceptance (proportion over 500 patients × 24 operations) with a patient-cluster bootstrap 95% CI | Reported |
| Anything on BraTS/ISIC, any revision-10 data | Not used |
| Development numbers on D | Never reported as evidence |

The bound covers impostor images drawn at random from the stated population, not adversarially chosen images.

---

## 6. Integrity safeguards (as in revision 10)
- Guarded scripts, freeze record with SHA-256 hashes, git commit, access log, verification script, `DEVIATIONS.md`, and an independent reference implementation.
- The test populations are never featurized before the freeze.
- Results seen after any deviation are labelled exploratory.

---

## 7. Compute and logistics (estimates, to be measured on D)
- **Features:** about 20,800 distinct NIH test images (expected number of distinct patients among 59,912 draws from about 22,300) × 3 models × 5-view test-time augmentation. Plus D, B and C2 (7,000 patients). CheXpert similar. This takes hours to a day on the 2-vCPU machine, per set.
- **Decoding:** about 30,000 pairs × 3 models, which is negligible. Calibration on C2 (9 M pairs) is comparable to revision 10.
- **Data transfer:** the images are on the laptop and computing is in the cloud workspace, with a 30 MB per-file transfer limit. Plan: preprocess to 256 × 256 on the laptop and transfer packed archives. Alternatively, run feature extraction on the laptop if Python with PyTorch is available there (to be checked).
- **Disk:** 20 GB free on E: is enough for CheXpert-small (if about 11 GB), not for full-resolution sets.

---

## 8. Order of operations
1. You and the reviewer review this plan (versions as needed).
2. **[You]** Register for CheXpert and download `CheXpert-v1.0-small` into `My Thesis/datasets/CheXpert` (only needed before step 9).
3. NIH manifest and partitions (listings only, no image content) and machine check.
4. Development on D: implement R1/R2, run the conformance tests, and apply the feasibility gate (Section 2.2). Report to you.
5. Calibration on C2 and selection.
6. Final conformance; freeze (protocol hash, scripts, weights, frozen rule).
7. **[Your explicit authorization]** Primary NIH test.
8. Verification and report.
9. **[Your explicit authorization]** External CheXpert test.
10. Paper.

---

## 9. Open items for review
- **Literature check before any novelty claim:**
  - certified or statistically bounded FAR in medical zero-watermarking and DNA watermarking;
  - user-specific thresholds and hubness in biometric verification;
  - fuzzy-commitment FAR analysis.
  All references must be verified against publisher records.
- Partition sizes; whether R2 uses k = 2 or 3; the genuine-acceptance floor in the gate (0.70 proposed).
- Whether to retrain AIF-Net on more NIH data. This is not proposed: it would replace the model and invalidate the comparison with revision 10.
- Whether to add PadChest later as a second external population.

---

## 10. Amendments in version 2 (development stage; no C2 or test result had been computed)

| # | Amendment | Reason |
|---|---|---|
| A1 | **Families: the Hachimoji decoder only** ($\mathrm{GF}(64)$ and $\mathrm{GF}(8)$; 796 grid configurations, 726 with ≥ 64 content bits at T = 32). | Compute: 9 M calibration pairs × 3 models. The study concerns the proposed decoder; four-letter and BCH codes were compared in revision 10. |
| A2 | **Cost-based evaluation.** For every attempt and configuration, the decoding cost = max over blocks of (2e + s), with e counted against the registrant's own symbols. R0 accepts iff cost ≤ n − K; R1 iff cost ≤ min(n − K, minB_i − 2(1 + d)), where minB_i is the smallest cost of any background image under record i and d ∈ {0,…,4} extra errors of margin; R2/R3 use k ∈ {2, 3} of the three models with the same configuration. | This is the exact revision-10 condition (T1 conformance: 0 mismatches with the complete decoder). The engine `cost_v12.py` reproduced the revision-10 calibration tables exactly (FA and genuine acceptance of all 1236 configurations, NIH seed 0: 0 mismatches). The frozen rule is also checked by the complete decoder and by the independent reference implementation before the freeze, which also covers tag collisions (mechanism b). |
| A3 | **Enrollment failure.** Under R1, a record whose radius falls below s cannot accept any image. It is counted as rejecting in genuine acceptance, and the enrollment-failure rate is reported. | Honest accounting of R1's cost. |
| A4 | **Genuine subsets:** D 200, C2 300 patients × 24 operations (RandomState(2027) permutation of the set order); none for B. | Compute. |
| A5 | **Image preparation:** `prep_v12.py`, the same conversion as revision 10 (gray level, LANCZOS 512 × 512 PNG), with atomic writes. All 7000 D/B/C2 images were checked to decode; archive hashes matched after transfer. | Prevents the revision-10 truncation incident. |
| A6 | **Code check.** The full pipeline (`costs_run_v12.py`, `rules_v12.py`) was tested on revision-10 calibration features as stand-ins: R0 = revision-10 tables (0 mismatches in 726 rows), and R1 never exceeds R0. These numbers are a code test, not evidence. | Bug check before use on D. |

---

## 11. Development results on D and amendments A7–A8 (version 3)

**Evidence status:** D results are development evidence only. They are best-of-grid selections on the same data, so they are optimistic. They are never reported as results.

### 11.1 Feasibility gate (Section 2.2): passed
D: 2000 patients, 3,998,000 ordered impostor pairs; 200 genuine patients × 24 operations. Best genuine acceptance by rule:

| Rule | FA = 0 | FA ≤ 40 (≈ 1 × 10⁻⁵) |
|---|---|---|
| R0 (model 0) | 0.693 | 0.794 |
| R1, d = 0–4 | 0.045–0.693 | 0.794–0.813 |
| R2, k = 2 | 0.713 | 0.814 |
| R2, k = 3 | **0.784** | 0.820 |
| R3, k = 3, d = 0 | 0.800 (enrollment failure 0.7%) | 0.852 |

Source: `rules_D.json` (rules_v12.py).

The gate asks for an estimated FAR ≤ 1 × 10⁻⁵ at genuine acceptance ≥ 0.70. It is met by every rule family. The best of them, with FA = 0 among about 4 M pairs at ≥ 0.70, are R2 and R3.

### 11.2 Winner's-curse check (split-half, `split_check_v12.py`, `split_check_D.json`)
D patients were split in two halves (`RandomState(5)`). In each half, the configuration with FA = 0 and the highest genuine acceptance was selected, then its FA was counted among the 999,000 ordered pairs of the other half:

| Rule | FA in other half (two directions) | Genuine acceptance (selected / other half) |
|---|---|---|
| R0 | 0, 0 | 0.690 / 0.695, 0.695 / 0.690 |
| R2, k = 3 | 1, 0 | 0.793 / 0.796, 0.785 / 0.782 |
| R2, k = 2 | 1, 1 | 0.744 / 0.745, 0.764 / 0.761 |
| R3, k = 3, d = 0 | 6, 0 | 0.821 / 0.827, 0.802 / 0.799 |
| R3, k = 3, d = 1 | 3, 0 | 0.816 / 0.814, 0.807 / 0.805 |

Selection on about 1 M pairs transfers with 0–6 false acceptances per 1 M pairs. Genuine acceptance transfers within about 1 point.

### 11.3 Amendments
| # | Amendment | Reason |
|---|---|---|
| A7 | **Primary rule fixed to R2 with k = 3:** accept only if all three independently trained models accept, with one common configuration. The configuration is selected on C2 as before: the highest genuine acceptance with FA = 0 among all 8,997,000 ordered C2 pairs and ≥ 64 content bits; full decoding of the selected rule. R1/R3 (screening) are dropped from the confirmatory path, and C2 costs are computed without screening. R0 (model 0) is reported under the same test as the reference. | On D, R3 gains about 1–2 points of genuine acceptance over R2 but transfers worse in the split-half check (up to 6 vs at most 1 false acceptances per 1 M held-out pairs). R2 needs no background set and no extra record field. Fixing the rule family before C2 avoids a second, rule-level selection on C2. |
| A8 | Cost rows are stored as int16; all values are < 32767 (asserted). | Disk. |

**Expected power (planning only, not a result).** If the true FAR of the selected rule is in the range suggested by the split-half check, scaled to selection on 9 M pairs (≈ 1 × 10⁻⁶ or below), P(FA = 0 among 29,956 test pairs) ≈ 0.97. At 6 × 10⁻⁶ it would be ≈ 0.84.

---

## 12. Calibration, checks, and the final test design (version 4)

### 12.1 Selection on C2 (`select_v12.py`, `calib_selection_v12.json`)
- **C2:** 3000 patients, 8,997,000 ordered pairs; 300 genuine patients × 24 operations.
- **Feasible configurations:** of the 726 Hachimoji configurations, **2** have FA = 0 under R2 (k = 3).
- **Selected:** **configuration 1185**: $\mathrm{GF}(8)$, 24 blocks of n = 7, K = 4, s = 0, keyed bit order, q = 1.0, 256 content bits + 32-bit tag. Genuine acceptance under R2: **0.6568**.
  - Single-model FA: 8, 127, 70 (models 0, 1, 2).
  - Pairwise intersections of the accepted pairs: 0 (models 0/1), 2 (0/2), 6 (1/2); triple intersection 0.
- **Runner-up:** configuration 1051, genuine acceptance 0.6146.
- **R0 (model 0 alone): no configuration** has FA = 0 on C2. The best R0 configuration has FA = 8.
- **Genuine acceptance of configuration 1185 by operation (R2, C2):**

| Operations | Acceptance |
|---|---|
| JPEG 90, scaling 0.75, PACS PNG, PACS JPEG 95 | 1.000 |
| Downsampling ×2, scaling 0.5, median 3, JPEG 70/50/30, Gaussian σ 5 | 0.960–0.993 |
| Median 5, Gaussian σ 10 | 0.937 and 0.920 |
| Salt-and-pepper 1% | 0.857 |
| Gaussian σ 20, salt-and-pepper 5% | 0.733 and 0.680 |
| Salt-and-pepper 10%, Gaussian σ 40 | 0.347 and 0.320 |
| Histogram equalization | 0.083 |
| Crop 10%, crop 25% | 0.013 and 0.003 |
| Rotations 5°, 10°, 30° | 0.000 |

  The rule verifies routine clinical processing, not geometric changes. This is a limitation of the selected rule and will be stated as such.
- **Frontier (descriptive):** allowing FA ≤ 1 on C2 would select configuration 1169 with genuine acceptance 0.746. The pre-specified criterion (FA = 0) excludes it.

### 12.2 Checks of the selected rule
- **Full decoding** (`fullcheck_v12.py`) of every C2 pair and genuine attempt, for each model:
  - accepted pairs 8 / 127 / 70, identical to the cost-based counts;
  - 0 accepted through a tag collision (mechanism b);
  - T1 (condition vs complete decoder): 0 mismatches;
  - R2 FA = **0 of 8,997,000**; genuine acceptance 0.6568, identical.
- **Conformance** (unchanged revision-10 routine; `conformance_v12.py`), against the independent reference implementation:
  - models 0 and 1: 17,209 and 17,338 attempts; T1, T2, T3 (300 exhaustive) and registration all **0 mismatches**;
  - model 2: 17,273 attempts, likewise **0 mismatches** in every test.
- **Dry run** of `eval_final_v12.py` on D (100 pairs, 10 genuine patients, stand-in freeze record):
  - a forced same-patient pair was excluded;
  - the bound at FA = 0 is 2.95 × 10⁻², as expected;
  - the chunked feature cache gave identical results;
  - the guard refused to run on an uncommitted tree.

### 12.3 Amendment A9: test size
k = **30,000** pairs (60,000 draws) instead of 29,956. With 29,956 pairs and FA = 0, the Clopper–Pearson bound divided by (1 − 1/P), P = 22,326, is 1.00004 × 10⁻⁴, so the claim could not be reached. With 30,000 pairs it is 0.99857 × 10⁻⁴.

### 12.4 Final test (`eval_final_v12.py`; runs only after the freeze and the author's explicit authorization)
- **Draws** (`draws_v12.json`, written at the freeze from the T_NIH listing only):
  - 60,000 i.i.d. draws with replacement (`RandomState(2029)`), giving pairs (2r, 2r+1);
  - 500 genuine patients without replacement (`RandomState(2030)`).
- **Images:** prepared on the laptop with `prep_v12.py` (atomic writes), transferred with hashes, decode-checked.
- **Primary claim rule:** "FAR ≤ 10⁻⁴ at 95% confidence on the NIH T_NIH population" iff FA = 0 among the 30,000 pairs, i.e. the bound ≤ 10⁻⁴.
- **Reported in all cases:**
  - FA, with each false acceptance's mechanism;
  - same-patient pairs;
  - per-model FA;
  - R0 as the reference;
  - genuine acceptance with a 95% patient-cluster bootstrap CI, and per operation.
- **Expected compute:** about 21,000 distinct images × 3 models; resumable chunks of 1000 images.
