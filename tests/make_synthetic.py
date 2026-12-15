#!/usr/bin/env python
"""Synthetic stand-in for the server layout (NO real data) to test the pipeline end to end.
   python tests/make_synthetic.py /tmp/craft_synth   then   bash run_craftmed.sh --set paths.root=/tmp/craft_synth"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
rng = np.random.default_rng(1)
P = root / "data/processed/main"; H = root / "data/raw/mimic-iv/hosp"; E = root / "data/raw/mimic-iv-ed/ed"
G = root / "data/raw/mimic-iv-ecg"
for d in (P, H, E, G):
    d.mkdir(parents=True, exist_ok=True)
n_pat, N = 1600, 2000
subj = rng.integers(0, n_pat, N) + 10_000_000
t_arr = pd.Timestamp("2150-01-01") + pd.to_timedelta(rng.integers(0, 3_000_000, N), unit="min")
acs = rng.random(N) < 0.12
pe = rng.random(N) < 0.05
hf = rng.random(N) < 0.10
pna = rng.random(N) < 0.08
c = pd.DataFrame({"stay_id": np.arange(N) + 30_000_000, "subject_id": subj, "hadm_id": np.where(rng.random(N) < .5, np.arange(N) + 20_000_000, np.nan),
                  "t_arr": t_arr, "outtime": t_arr + pd.to_timedelta(rng.integers(180, 900, N), unit="min")})
c["t_ecg_index"] = c["t_arr"] + pd.to_timedelta(rng.integers(-10, 60, N), unit="min")
c["index_study_id"] = np.arange(N) + 40_000_000
c["T0"] = c["t_ecg_index"] + pd.Timedelta(minutes=5)
c["T1"] = c["t_arr"] + pd.Timedelta(minutes=60)
c["T3"] = c["t_arr"] + pd.Timedelta(minutes=180)
c["age"] = rng.integers(25, 90, N); c["sex"] = np.where(rng.random(N) < .5, "M", "F"); c["label_acs"] = acs.astype(int)
grp = (pd.Series(subj).map(lambda s: s % 5) == 0)
sp = np.where(grp, "test_temporal", rng.choice(["train", "val", "select", "calib", "test"], N, p=[.6, .1, .1, .05, .15]))
first = pd.DataFrame({"subject_id": subj, "sp": sp}).groupby("subject_id")["sp"].first()
c["split"] = c["subject_id"].map(first)
c.to_parquet(P / "cohort_final.parquet", index=False)
for D in ("T0", "T1", "T3"):
    st = pd.DataFrame({"stay_id": c.stay_id, "age": c.age.astype(float), "sex_male": (c.sex == "M").astype(float),
                       "arrival_ambulance": (rng.random(N) < .3).astype(float), "acuity": rng.integers(1, 5, N).astype(float),
                       "triage_heartrate": rng.normal(85, 15, N) + 10 * pe, "triage_o2sat": rng.normal(97, 2, N) - 3 * pe,
                       "triage_sbp": rng.normal(135, 20, N), "cc_chest_pain": (rng.random(N) < .7).astype(float),
                       "cc_dyspnoea": (rng.random(N) < .2 + .4 * hf).astype(float), "hx_cad": (rng.random(N) < .2 + .3 * acs).astype(float),
                       "hx_heart_failure": (rng.random(N) < .1 + .4 * hf).astype(float), "med_statin": (rng.random(N) < .3).astype(float),
                       "medrecon_done": (rng.random(N) < .8).astype(float)})
    st.to_parquet(P / f"static_{D}.parquet", index=False)
    ev = pd.DataFrame({"stay_id": np.repeat(c.stay_id, 2), "item": np.tile(["vital_heartrate", "vital_o2sat"], N),
                       "value": np.ravel(np.c_[rng.normal(85, 15, N) + 12 * pe, rng.normal(97, 2, N) - 3 * pe]),
                       "dt_hours": rng.random(2 * N), "source": "vital"})
    ev.to_parquet(P / f"events_{D}.parquet", index=False)
items = {"troponin_t": 51003, "ck_mb": 50911, "creatinine": 50912, "potassium": 50971, "sodium": 50983, "glucose": 50931,
         "bun": 51006, "bicarbonate": 50882, "hemoglobin": 51222, "wbc": 51301, "platelets": 51265, "ntprobnp": 50963,
         "d_dimer": 50915, "lactate": 50813, "inr": 51237, "lipase": 50956}
pd.DataFrame({"itemid": list(items.values()), "label": list(items), "fluid": "Blood", "category": "Chemistry"}).to_csv(H / "d_labitems.csv.gz", index=False)
rows = []
mean = {"troponin_t": lambda i: 0.01 + 0.5 * acs[i], "d_dimer": lambda i: 400 + 1500 * pe[i], "ntprobnp": lambda i: 300 + 3000 * hf[i],
        "wbc": lambda i: 8 + 6 * pna[i]}
for i in range(N):
    for name, iid in items.items():
        p_order = .8 if name in ("troponin_t", "creatinine", "potassium", "sodium", "glucose", "bun", "bicarbonate", "hemoglobin", "wbc", "platelets") else .25
        if rng.random() > p_order:
            continue
        for k in range(1 if rng.random() < .6 else 2):
            ct = c.t_arr[i] + pd.Timedelta(minutes=int(rng.integers(5, 300)))
            mu = mean.get(name, lambda i: 10.0)(i)
            v = abs(rng.normal(mu, 0.3 * mu + 0.01))
            txt, vn = (("<0.01", np.nan) if (name == "troponin_t" and v < 0.01) else (f"{v:.3f}", v))
            rows.append((subj[i], iid, ct, ct + pd.Timedelta(minutes=int(rng.integers(20, 90))), txt, vn, 1.0))
    if rng.random() < .5:
        ct = c.t_arr[i] - pd.Timedelta(days=int(rng.integers(10, 300)))
        rows.append((subj[i], 50912, ct, ct + pd.Timedelta(hours=1), "1.0", 1.0, 1.2))
lab = pd.DataFrame(rows, columns=["subject_id", "itemid", "charttime", "storetime", "value", "valuenum", "ref_range_upper"])
lab.insert(0, "labevent_id", np.arange(len(lab)))
lab.to_csv(H / "labevents.csv.gz", index=False, date_format="%Y-%m-%d %H:%M:%S")
dx = []
for i in range(N):
    for flag, code in ((pe[i], "I269"), (hf[i], "I509"), (pna[i], "J189"), (acs[i], "I214")):
        if flag:
            dx.append((subj[i], c.stay_id[i], 1, code, 10, "x"))
pd.DataFrame(dx, columns=["subject_id", "stay_id", "seq_num", "icd_code", "icd_version", "icd_title"]).to_csv(E / "diagnosis.csv.gz", index=False)
pd.DataFrame({"subject_id": [subj[0]], "hadm_id": [1], "seq_num": [1], "icd_code": ["I10"], "icd_version": [10]}).to_csv(H / "diagnoses_icd.csv.gz", index=False)
rec = [(subj[i], c.index_study_id[i], c.t_ecg_index[i]) for i in range(N)]
rec += [(subj[i], 50_000_000 + i, c.T0[i] + pd.Timedelta(minutes=int(rng.integers(20, 200)))) for i in range(N) if rng.random() < .4]
r = pd.DataFrame(rec, columns=["subject_id", "study_id", "ecg_time"]); r["file_name"] = "x"; r["path"] = "files/x"
r.to_csv(G / "record_list.csv", index=False)
m = pd.DataFrame({"study_id": r.study_id, "rr_interval": rng.normal(800, 100, len(r)), "p_onset": 40, "p_end": 100,
                  "qrs_onset": 200, "qrs_end": 200 + rng.normal(95, 10, len(r)), "t_end": 600 + rng.normal(0, 20, len(r)),
                  "p_axis": rng.normal(50, 20, len(r)), "qrs_axis": rng.normal(30, 30, len(r)), "t_axis": rng.normal(40, 30, len(r))})
m.to_csv(G / "machine_measurements.csv", index=False)
print("synthetic root written:", root, "labs:", len(lab))
