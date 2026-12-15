#!/usr/bin/env python
"""Step 01: labs stream (once), differential-diagnosis targets, decision-time states and test actions.
Outputs (outputs/processed/<tag>/): labs_craft.parquet, stays.parquet, state_<D>.parquet, actions_<D>.parquet
Aggregate tables: results/<tag>/tables/actions_<D>.csv, targets.csv"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from craftmed import dataset as DS  # noqa: E402
from craftmed.common import Paths, Timer, config_from_args, parser, setup_logging, write_json  # noqa: E402


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("01_build", cfg, paths)
    c = pd.read_parquet(paths.prev / "cohort_final.parquet")
    lim = cfg.get("limit_subjects")
    if lim:
        keep = np.random.default_rng(0).choice(c["subject_id"].unique(), min(lim, c["subject_id"].nunique()), replace=False)
        c = c[c["subject_id"].isin(keep)]
        log.warning("SUBSAMPLED to %d subjects (smoke run)", lim)
    c = c.sort_values("stay_id").reset_index(drop=True)
    log.info("cohort: %d stays, %d patients", len(c), c["subject_id"].nunique())

    lab_cache = paths.processed / "labs_craft.parquet"
    if lab_cache.exists():
        labs = pd.read_parquet(lab_cache)
        log.info("lab cache reused: %d rows", len(labs))
    else:
        with Timer(log, "labevents stream"):
            ids = sorted({i for v in cfg["labs"]["items"].values() for i in v})
            labs = DS.stream_labevents(paths, ids, c["subject_id"].unique(), log)
        labs.to_parquet(lab_cache, index=False)
    labs = DS.lab_values(labs, cfg)
    log.info("lab rows with value: %d (censored parsed: %d)", int(labs["val"].notna().sum()), int((labs["censored"] != 0).sum()))

    with Timer(log, "targets"):
        tg = DS.targets(c, paths, cfg)
    stays = c[["stay_id", "subject_id", "split", "t_arr", "outtime", "t_ecg_index", *cfg["decisions"]]].merge(tg, on="stay_id")
    stays.to_parquet(paths.processed / "stays.parquet", index=False)
    ycols = [x for x in stays if x.startswith("y_")]
    prev = stays.melt(id_vars="split", value_vars=ycols, var_name="target", value_name="y")
    prev = prev.groupby(["split", "target"])["y"].agg(n="size", positives="sum", prevalence="mean").reset_index()
    (paths.results / "tables").mkdir(parents=True, exist_ok=True)
    prev.to_csv(paths.results / "tables" / "targets.csv", index=False)
    log.info("target positives per split:\n%s", stays.groupby("split")[[x for x in stays if x.startswith("y_")]].sum().to_string())

    with Timer(log, "ECG records + machine measurements"):
        rec = DS.read_csv(paths.raw_ecg / "record_list.csv", usecols=["subject_id", "study_id", "ecg_time"], parse_dates=["ecg_time"])
        rec = rec[rec["subject_id"].isin(c["subject_id"])]
        w = rec.merge(c[["subject_id", "t_arr", "outtime"]], on="subject_id")
        w = w[(w["ecg_time"] >= w["t_arr"] - pd.Timedelta(hours=1)) & (w["ecg_time"] <= w["outtime"].fillna(w["t_arr"] + pd.Timedelta(hours=24)))]
        rec = rec[rec["study_id"].isin(w["study_id"])].drop_duplicates("study_id")
        ids = np.union1d(rec["study_id"].to_numpy(), c["index_study_id"].to_numpy())
        ecgmm = DS.ecg_measurements(paths, ids, cfg["ecg"]["measurement_missing_sentinel"])
        tools = DS.ecg_tool_flags(paths)
        log.info("ECGs during ED stays: %d; with measurements: %d; ECG tool flags: %s", len(rec), len(ecgmm),
                 "yes" if tools is not None else "no")

    summary = {}
    for D in cfg["decisions"]:
        with Timer(log, f"decision {D}"):
            st = DS.state_table(c, labs, D, paths, cfg, ecgmm, tools)
            ac = DS.action_table(c, labs, rec, ecgmm, D, cfg)
        st.to_parquet(paths.processed / f"state_{D}.parquet", index=False)
        ac.to_parquet(paths.processed / f"actions_{D}.parquet", index=False)
        ac = ac.merge(c[["stay_id", "split"]], on="stay_id")
        tab = ac.groupby("action").agg(available=("available", "mean"), pending=("pending", "mean"),
                                       performed=("observed", "mean"), n_performed=("observed", "sum"),
                                       turnaround_median_h=("turnaround_h", "median"),
                                       stays=("stay_id", "size"))   # denominator for the export audit
        tab["performed_if_available"] = ac[ac.available == 1].groupby("action")["observed"].mean()
        tab.to_csv(paths.results / "tables" / f"actions_{D}.csv")
        log.info("%s actions:\n%s", D, tab.round(3).to_string())
        summary[D] = {"state_features": int(st.shape[1] - 1), "stays": int(len(st))}
    write_json(paths.processed / "build_summary.json", summary)


if __name__ == "__main__":
    main()
