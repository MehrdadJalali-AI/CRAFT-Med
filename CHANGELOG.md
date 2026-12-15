# Changelog

## v4.3
- `run_extra_v43.sh` and `scripts/09_extra.py`: CPU-only extra analyses of a finished run (no training): 3-seed ensemble, 32 Monte-Carlo samples for the EIG, a fixed troponin-first rule as a recommender, a sensitivity analysis without CK-MB, ACS AUROC and rule-out with patient-level bootstrap CIs.
- Step 07 adds paired bootstrap CIs between explanation methods and a banded top-K stability (exportable without small cells).
- `read_released` also accepts the pandas 3 string dtype.

## v4.2
- Fix: the belief-consistency penalty could sample an already revealed test and add the sampled result id onto the revealed id, giving an out-of-vocabulary concept id (CUDA gather crash). Such rows are now excluded and ids are replaced, not added. Sampled EIG bins are clamped to the slot's bins.
- `compute.check_index` (default false) checks concept-id ranges on every forward pass, for debugging.

## v4.1
- Result bins are sampled only from the valid bins of each slot, with a uniform fallback for non-finite rows; batches with a non-finite loss are skipped (the run stops with a clear message after 20).

## v4
- Coherent EIG (`eig.prior: mixture`): the prior is the mean of the sampled posteriors, so EIG is the mutual information I(Y; R_a | s) and never negative. `eig.prior: model` reproduces v3.
- E0 belief quality table (cross-entropy against the prevalence baseline) and the martingale gap in E6.
- GBM baseline without early-stopping leakage (iterations chosen on 10 % held-out stays).
- Neutral evaluator regularisation by grouped 5-fold cross-validation (`eval.neutral_C: auto`).
- `model.min_epochs` (default 10) and readiness gates at the end of `SUMMARY.md`.

## v3
- Schema-based exporter with small-cell suppression (`min_cell`), complementary suppression and an independent audit that blocks the export on any failure.

## v2
- First complete pipeline (steps 00-08).
