# Revision 12: deviations and incidents

## D1 (2026-11-01): memory bug in the final test script; re-freeze
- **What happened:** the first run of `eval_final_v12.py` (access logged 2026-11-01 10:59 UTC) was killed by the out-of-memory killer after about 14 minutes (exit 137; kernel log: memory cgroup OOM, process anon-rss about 6 GB).
- **What had been computed:** feature chunks 000–002 of model 0 (3000 of 20,838 test images). These are clean and attacked AIF-Net logits only. **No decision, false-acceptance count, genuine acceptance or statistic had been computed.**
- **Cause:** in the assembly of the chunked feature cache, each feature vector was taken as a view of an array re-read from the chunk file for every row. The views kept every re-read array alive (about 2 GB per chunk of 1000 images).
- **Fix:** read each array once and copy the rows (`eval_final_v12.py`, `features()`, 6 lines; git commit "deviation D1"). The feature computation (`features_v10.job`), the decision, the statistics and the design are unchanged. The dry run on development data gives results identical to the dry run before the fix.
- **Re-freeze:** `make_freeze_v12.py` was run again on the committed fix.
  - New record: SHA-256 d65690a4…; the original is kept as `freeze_record_v12_original.json` (SHA-256 9b4b4e43…).
  - The two records differ only in the hash of `eval_final_v12.py`.
  - `draws_v12.json`, `frozen_rule_v12.json` and `PROTOCOL_v12.md` are byte-identical (hashes checked before and after).
- **Reuse:** chunks 000–002 of model 0 were produced by the unchanged feature code and are reused.
- **Effect on results:** none intended or expected. The fix changes memory use only.

## D2 (2026-11-02): decision step too slow to finish inside one run; made resumable; re-freeze
- **What happened:** the run started 2026-11-02 00:32 UTC (access logged) was stopped by the 2-hour limit of the execution environment with no output. It had loaded the model-0 features and was in the decision loop of model 0.
- **Cause:** registering one record takes about 0.25 s (timed on development set D), so 30,000 impostor pairs take about 2 hours per model. The frozen script decided them in one unsaved loop, so the run could never finish within the limit.
- **What had been computed:** decisions of model 0, held only in memory and lost. **No decision, count or statistic was written, printed or seen.**
- **Fix (commit 10f8565):** the decision step was moved into `decisions()`.
  - The record contents are drawn first, in the same order from the same RandomState(1) stream.
  - The attempts are then decided in chunks of 1000 pairs on 2 processes, each chunk saved atomically (`T_status_seed<s>_chunk<c>.json`, `T_genuine_seed<s>.json`).
  - The configuration, decoder, rule, statistics and design are unchanged.
- **Equivalence check (development data only):** on 400 pairs and 40 genuine patients of set D, the new step gives statuses and genuine decisions identical to the frozen sequential loop, both on a fresh run and when resumed from saved chunks.
- **Re-freeze:** `make_freeze_v12.py` was run again.
  - New record: SHA-256 3533f5db…; the previous one is kept as `freeze_record_v12_D1.json` (d65690a4…).
  - The records differ only in the hash of `eval_final_v12.py`.
  - `draws_v12.json`, `frozen_rule_v12.json` and `PROTOCOL_v12.md` are byte-identical.
- **Reuse:** the model-0 test features (unchanged feature code) are reused.
