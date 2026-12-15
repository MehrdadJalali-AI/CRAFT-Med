
# CRAFT-Med


**CRAFT: a counterfactual retrieval-augmented graph transformer for explainable next-test recommendation in emergency medicine**
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="CRAFT1.jpeg">
    <img src="CRAFT1.jpeg" alt="CRAFT: Explainable Next-Test Recommendation" width="100%" style="max-width: 1200px; border-radius: 8px; box-shadow: 0 4px 20px rgba(0,0,0,0.06);">
  </picture>
</p>

# CRAFT-Med

**CRAFT: a counterfactual retrieval-augmented graph transformer for explainable next-test recommendation in emergency medicine**
At a decision time in the emergency department (ED), CRAFT-Med ranks the diagnostic tests that have not yet been ordered for a chest-pain patient by their expected information gain (EIG) about the differential diagnosis, and explains every recommendation with a counterfactual: the smallest plausible change of the current evidence that would remove the test from the top-3 list.

This repository contains **code only**. It contains no patient data, no derived patient-level files, no model checkpoints and no results. The models are trained and evaluated on MIMIC-IV, MIMIC-IV-ED and MIMIC-IV-ECG, which every user has to obtain from PhysioNet under their own credentialed access (see [Data](#1-data-access-mimic-iv-on-physionet)).

- Decision times: **T0** = index ECG + 5 min (primary), **T1** = ED arrival + 1 h.
- Actions (orderable tests): TROP, CKMB, BMP, CBC, DDIMER, NTPROBNP, LACTATE, COAG, LIPASE, ECG_REPEAT.
- Targets (differential diagnosis): ACS, pulmonary embolism, heart failure, pneumonia, atrial fibrillation, pancreatitis, aortic dissection.
- Baselines: gradient-boosting value of information (GBM), clinician ordering propensity, popularity, random, and a fixed troponin-first rule.
- Primary evaluator: a **neutral** logistic regression fitted on a separate SELECT split that no recommender uses.

---

## Contents

```
CRAFT-Med/
├── run_craftmed.sh          # full pipeline, steps 00-08 (resumable)
├── run_extra_v43.sh         # extra CPU analyses of a finished run (steps 07, 09, 08)
├── requirements.txt
├── configs/
│   ├── craftmed.yaml        # single source of truth: paths, actions, targets, model, evaluation
│   ├── smoke.yaml           # quick check on a 3,000-patient subsample
│   └── smoke3.yaml          # longer smoke run with two ablations
├── craftmed/                # library: data building, graph encoding, model, EIG, GBM, evaluation,
│                            #          counterfactuals, privacy suppression and audited export
├── scripts/                 # one script per pipeline step (00_check ... 09_extra)
└── tests/                   # unit tests and a synthetic data generator (no real data)
```

---

## 1. Data access (MIMIC-IV on PhysioNet)

The data are **not** included and must never be committed to this repository. Each user needs their own access.

1. Create an account at <https://physionet.org> and apply to become a **credentialed user** (identity check and a reference).
2. Complete the required human-subjects research training (CITI "Data or Specimens Only Research") and upload the certificate to PhysioNet.
3. On each dataset page, sign the **PhysioNet Credentialed Health Data Use Agreement (DUA) 1.5.0**. The DUA forbids sharing the data, or any patient-level derivative, with anyone who has not signed it, and forbids sending the data to external services (including online AI/LLM APIs).
4. Download the three datasets:

| Dataset | Version | DOI | Files used |
|---|---|---|---|
| MIMIC-IV | 3.1 | [10.13026/kpb9-mt58](https://doi.org/10.13026/kpb9-mt58) | `hosp/labevents.csv.gz`, `hosp/d_labitems.csv.gz`, `hosp/diagnoses_icd.csv.gz` |
| MIMIC-IV-ED | 2.2 | [10.13026/5ntk-km72](https://doi.org/10.13026/5ntk-km72) | `ed/diagnosis.csv.gz` (plus the ED tables used to build the cohort) |
| MIMIC-IV-ECG | 1.0 | [10.13026/4nqg-sb35](https://doi.org/10.13026/4nqg-sb35) | `record_list.csv`, `machine_measurements.csv` |

Please also cite the MIMIC-IV paper (Johnson et al., *Scientific Data* 10:1, 2023, [10.1038/s41597-022-01899-x](https://doi.org/10.1038/s41597-022-01899-x)) and PhysioNet (Goldberger et al., *Circulation* 101:e215, 2000).

Example download (replace `USER`; you will be asked for your PhysioNet password):

```bash
cd <ROOT>/data/raw
wget -r -N -c -np -nH --cut-dirs=3 --user USER --ask-password https://physionet.org/files/mimiciv/3.1/       -P mimic-iv
wget -r -N -c -np -nH --cut-dirs=3 --user USER --ask-password https://physionet.org/files/mimic-iv-ed/2.2/    -P mimic-iv-ed
wget -r -N -c -np -nH --cut-dirs=3 --user USER --ask-password https://physionet.org/files/mimic-iv-ecg/1.0/   -P mimic-iv-ecg
```

For MIMIC-IV-ECG only the two CSV files above are needed, not the waveforms.

---

## 2. Where to put the files and how the config links them

All paths are set in `configs/craftmed.yaml` under `paths:` and are relative to `paths.root`:

```yaml
paths:
  root: ~/vault/Sabzevari                       # <ROOT>: change to your own folder
  prev_processed: data/processed/main           # cohort and decision-time features (see 2.2)
  raw_ecg: data/raw/mimic-iv-ecg
  raw_hosp: data/raw/mimic-iv/hosp
  raw_ed: data/raw/mimic-iv-ed/ed
  ecg_tools: data/processed/main/agents/ecg_tools.parquet   # optional
  out_root: CRAFT-Med/outputs                   # every output of this package
```

Either edit `root` in the file or override it on the command line: `--set paths.root=/data/mimic_project`.

### 2.1 Expected layout

```
<ROOT>/
├── data/
│   ├── raw/
│   │   ├── mimic-iv/hosp/        labevents.csv.gz, d_labitems.csv.gz, diagnoses_icd.csv.gz, ...
│   │   ├── mimic-iv-ed/ed/       diagnosis.csv.gz, ...
│   │   └── mimic-iv-ecg/         record_list.csv, machine_measurements.csv
│   └── processed/main/           cohort_final.parquet, static_T0.parquet, static_T1.parquet,
│                                 events_T0.parquet, events_T1.parquet  [agents/ecg_tools.parquet]
└── CRAFT-Med/                    this repository (git clone here)
    └── outputs/                  created by the pipeline; never commit it
```

The package only **reads** `data/` and only **writes** below `<ROOT>/CRAFT-Med/outputs/`.

### 2.2 Cohort and decision-time files (`data/processed/main/`)

CRAFT-Med reuses the chest-pain cohort, the patient-level splits and the time-anchored features of an earlier ACS study on the same data (Sabzevari et al.). These files are built from MIMIC-IV/-ED/-ECG and are patient-level, so they are not distributed. To rebuild them, produce Parquet files with the following columns (`tests/make_synthetic.py` writes files with exactly this schema and is the reference):

| File | One row per | Required columns |
|---|---|---|
| `cohort_final.parquet` | ED stay | `stay_id`, `subject_id`, `hadm_id`, `t_arr` (ED arrival), `outtime` (ED departure), `t_ecg_index`, `index_study_id` (MIMIC-IV-ECG study of the index ECG), `T0`, `T1` (decision timestamps), `age`, `sex`, `label_acs` (0/1), `split` |
| `static_T0.parquet`, `static_T1.parquet` | ED stay | `stay_id` + numeric features known at the decision time. The column prefix sets the node type: `age`, `sex_male`, `arrival_*` (demographic), `acuity` (triage), `triage_*` (vital), `cc_*` (chief complaint), `hx_*` (prior disease, only from encounters that ended before arrival), `med_*`, `medrecon_done` (home medication) |
| `events_T0.parquet`, `events_T1.parquet` | event | `stay_id`, `item` (e.g. `vital_heartrate`), `value`, `dt_hours` (hours before the decision time), `source` (rows with `source == "vital"` are used) |
| `agents/ecg_tools.parquet` (optional) | ECG study | `study_id` + ST-flag columns of the index ECG; skipped if absent |

`split` takes the values `train`, `val`, `select`, `calib`, `test` and `test_temporal`. Splits are **by patient** (all stays of a subject are in one split); `test_temporal` holds the stays with `anchor_year_group` 2017-2019. Laboratory results, censored values ("<0.01"), pending/performed tests, turnaround times and the diagnosis targets are built by step 01 directly from the raw MIMIC files.

Lab itemids are listed in `labs.items` of the config. Step 00 prints the `d_labitems` label of every itemid; check them before a full run.

---

## 3. Installation

Python 3.10-3.13. A CUDA GPU is recommended for step 04 (training) and helps steps 06-07; everything else runs on the CPU.

```bash
git clone https://github.com/MehrdadJalali-AI/CRAFT-Med.git <ROOT>/CRAFT-Med
cd <ROOT>/CRAFT-Med
python -m venv .venv && source .venv/bin/activate     # or a conda environment
pip install -r requirements.txt                       # install torch first from pytorch.org if you need a specific CUDA build
python -m pytest -q tests                             # 37 tests, synthetic data only
```

`run_craftmed.sh` uses `$PYTHON` if it is set (e.g. `export PYTHON=/path/to/env/bin/python`), otherwise `python`, and stops with a clear message if a package is missing.

---

## 4. Running

### 4.1 Synthetic check (no real data)

```bash
python tests/make_synthetic.py /tmp/craft_synth
bash run_craftmed.sh --set paths.root=/tmp/craft_synth --set project.run_tag=synthetic --set compute.device=cpu
```

This only tests the code; the numbers have no meaning.

### 4.2 Main pipeline: `run_craftmed.sh`

```bash
cd <ROOT>/CRAFT-Med
bash run_craftmed.sh --smoke                    # first: 3,000-patient subsample, about 10-20 min
bash run_craftmed.sh --set project.run_tag=main # full run
```

| Step | What it does |
|---|---|
| `00_check` | checks that every input exists; prints the `d_labitems` label of each configured itemid |
| `01_build` | streams `labevents` once; builds targets, decision-time state and test actions (pending / performed / results / turnaround) |
| `02_encode` | builds the typed, time-stamped visit-concept graph (bins fitted on TRAIN only) |
| `03_propensity` | ordering-propensity models: IPW weights, the "clinician" recommender, selection-bias strata |
| `04_train_craft` | trains CRAFT (3 seeds, plus ablations with seed 11) |
| `05_train_gbm` | GBM value-of-information baseline and the neutral evaluator (SELECT split) |
| `06_evaluate` | E1-E6: ranking (NDCG@3, hit@1), acquisition curves, ACS rule-out, robustness, selection bias, concordance |
| `07_counterfactual` | E7: counterfactual explanations (CRAFT beam vs saliency, random, nearest neighbour) |
| `08_report` | figures, `SUMMARY.md` and the privacy-audited export zip |

- **Resumable:** each finished step writes a marker in `outputs/logs/<run_tag>/done/` and is skipped next time. Delete a marker to repeat that step.
- **Config overrides:** `--set key=value` for any config value (e.g. `--set eval.bootstrap_n=200`, `--set "decisions=[T0]"`); `--extra-config file.yaml` merges a config file. Write floats with a dot (`0.001`, not `1e-3`).
- **Device:** `compute.device: auto` uses a visible GPU; `--set compute.device=cpu` forces the CPU (steps 06-07 then take many hours on the full cohort).
- Each run writes under its own `run_tag`; nothing of another run tag is changed.

### 4.3 Extra analyses: `run_extra_v43.sh`

Runs on the CPU only, with no training. It reads the processed arrays and checkpoints of a finished run (`extra.source_tag`) and writes a new run tag:

```bash
cp -r outputs/results/main outputs/results/main_x   # optional: the new export then also holds the old tables
bash run_extra_v43.sh --set project.run_tag=main_x --set extra.source_tag=main
bash run_extra_v43.sh --set project.run_tag=main_xT1 --set extra.source_tag=main --set "extra.decisions=[T1]"
```

It re-runs step 07 (paired CIs and banded stability for the counterfactuals), runs step `09_extra` (3-seed ensemble, 32 Monte-Carlo samples, the troponin-first rule, a sensitivity analysis without CK-MB, ACS AUROC and rule-out at sensitivity 0.98 with bootstrap CIs) and exports with step 08.

---

## 5. Privacy and aggregate-only export

The pipeline is built for data that must not leave the institution:

- No external API or web service is called. Run everything on a secured server that is covered by your DUA.
- Patient-level intermediate files (`outputs/processed/`, `outputs/checkpoints/`, the per-explanation rows in `outputs/results/<run_tag>/cf_rows/`) and the logs stay on the server.
- **Only** the export zip `outputs/export/<run_tag>/CRAFTMed_Results_<date>_<time>.zip` may be copied off the server. It holds aggregate tables, figures, `SUMMARY.md`, the configuration, `MANIFEST.json` and `PRIVACY_AUDIT.txt`.
- **Small-cell rule, `min_cell: 10`** (`craftmed/privacy.py`, `craftmed/export_schema.py`):
  - every exportable file has a schema that gives each column a role (key, count, rate, statistic); undeclared files or columns are not exported;
  - a cell is suppressed if it can reveal 1-9 stays: direct counts, denominators, complements (total − count), and counts rebuilt from rate × denominator or bounded mean × denominator;
  - linked cells are suppressed together, and complementary suppression prevents recovery by subtraction from a released total;
  - statistics over fewer than 10 stays, or with an unknown denominator, are suppressed (fail closed).
- An independent audit re-reads exactly the files listed in `MANIFEST.json`, re-checks every rule on the released values, redraws the figures, rebuilds `SUMMARY.md` and compares bytes. **If any check fails, no zip is written.** Check that `PRIVACY_AUDIT.txt` says `PASSED` before you share an export.
- Re-export an existing run with only step 08: `python scripts/08_report.py --set project.run_tag=<tag>` (with the same config options as the run).

`.gitignore` excludes `outputs/`, `data/` and common data and checkpoint formats, so that nothing derived from MIMIC is committed by accident.

---

## 6. Requirements

`requirements.txt`: numpy, pandas (2.x or 3.x), pyarrow, scipy, scikit-learn, PyTorch (≥ 2.1), PyYAML, matplotlib, and pytest for the tests. The full run was done on one NVIDIA H200 GPU (training) and CPU (all other steps). Memory: step 01 streams `labevents` in 64 MB blocks; at least 64 GB RAM is recommended for the full cohort (about 61,000 ED stays).

---

## 7. Limitations of the method

- Results exist only for tests that were performed, so all offline metrics are conditional on clinician ordering; E5 quantifies, but cannot remove, this selection bias.
- An expected information gain is not proof that a test is clinically necessary. Recommendations need prospective clinical evaluation before any use in care.
- Diagnosis targets come from ICD codes, not from clinical adjudication.
- Counterfactuals explain the model; they are not interventions on the patient.

Version history: [CHANGELOG.md](CHANGELOG.md).

## Contact

Mehrdad Jalali, SRH University Heidelberg ([@MehrdadJalali-AI](https://github.com/MehrdadJalali-AI)).
