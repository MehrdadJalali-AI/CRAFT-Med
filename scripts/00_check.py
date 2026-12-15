#!/usr/bin/env python
"""Step 00: check every input exists, print the d_labitems labels of the configured items (VERIFY)
and the split sizes of the ACS-project cohort. Aggregates only."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from craftmed.common import Paths, config_from_args, parser, setup_logging, write_json  # noqa: E402


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("00_check", cfg, paths)
    need = [paths.prev / "cohort_final.parquet", paths.hosp("labevents"), paths.hosp("d_labitems"),
            paths.hosp("diagnoses_icd"), paths.ed("diagnosis"), paths.raw_ecg / "record_list.csv",
            paths.raw_ecg / "machine_measurements.csv"]
    need += [paths.prev / f"{k}_{d}.parquet" for d in cfg["decisions"] for k in ("static", "events")]
    missing = [str(p) for p in need if not p.exists()]
    for p in need:
        log.info("%-8s %s", "OK" if p.exists() else "MISSING", p)
    if missing:
        raise SystemExit("Missing inputs:\n  " + "\n  ".join(missing))
    log.info("optional ECG tool file (ST flags): %s", "found" if paths.ecg_tools.exists() else "not found -> skipped")
    d = pd.read_csv(paths.hosp("d_labitems"))
    rows = []
    for name, ids in cfg["labs"]["items"].items():
        for i in ids:
            hit = d[d["itemid"] == i]
            lab = f"{hit['label'].iloc[0]} | {hit['fluid'].iloc[0]} | {hit['category'].iloc[0]}" if len(hit) else "NOT FOUND"
            rows.append({"name": name, "itemid": i, "d_labitems": lab})
            log.info("lab %-12s itemid=%-6d -> %s", name, i, lab)
    c = pd.read_parquet(paths.prev / "cohort_final.parquet", columns=["stay_id", "subject_id", "split", "label_acs"])
    summ = c.groupby("split").agg(stays=("stay_id", "size"), acs=("label_acs", "sum"))
    log.info("ACS-project splits:\n%s", summ.to_string())
    (paths.results / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(paths.results / "tables" / "lab_items_check.csv", index=False)
    write_json(paths.results / "check.json", {"missing": missing, "splits": summ.reset_index().to_dict("records")})


if __name__ == "__main__":
    main()
