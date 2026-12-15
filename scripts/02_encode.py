#!/usr/bin/env python
"""Step 02: visit-concept graph encoding. Bins fit on TRAIN only (pooled over decision times).
Outputs: registry.json, encoded_<D>.npz (+ _meta.json); table graph_summary.csv"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from craftmed.common import Paths, config_from_args, parser, setup_logging, write_json  # noqa: E402
from craftmed.encode import TYPES, Registry, encode_decision, merge_values, slot_feature, train_values  # noqa: E402
from craftmed.store import save_arrays  # noqa: E402


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("02_encode", cfg, paths)
    stays = pd.read_parquet(paths.processed / "stays.parquet")
    tr = stays["split"] == "train"
    keep = []
    for col in [x for x in stays if x.startswith("y_")]:
        n = int(stays.loc[tr, col].sum())
        if n >= cfg["targets"]["min_train_positives"]:
            keep.append(col)
        else:
            log.warning("target %s dropped: %d training positives", col, n)
    stays = stays.drop(columns=[x for x in stays if x.startswith("y_") and x not in keep])
    data = {D: (pd.read_parquet(paths.processed / f"state_{D}.parquet"),
                pd.read_parquet(paths.processed / f"actions_{D}.parquet")) for D in cfg["decisions"]}
    reg = Registry.fit(merge_values([train_values(stays, s, a, cfg) for s, a in data.values()]), cfg["encode"]["n_bins"])
    dropped = []
    for a, spec in list(cfg["actions"].items()):
        if not any(slot_feature(it) in reg.by_name for it in spec["items"]):
            dropped.append(a)
            del cfg["actions"][a]
    if dropped:
        log.warning("actions without any training result dropped: %s", dropped)
    write_json(paths.processed / "registry.json", reg.to_json())
    write_json(paths.processed / "actions_used.json", {"actions": list(cfg["actions"]), "dropped": dropped,
                                                      "targets": [k[2:] for k in keep]})
    rows = []
    for D, (st, ac) in data.items():
        ac = ac[ac["action"].isin(cfg["actions"])]
        arr = encode_decision(stays, st, ac, cfg, reg, log)
        ntok = (arr["state_cid"] > 0).sum(1)
        types = reg.concept_type[arr["state_cid"][arr["state_cid"] > 0]]
        row = {"decision": D, "visits": len(ntok), "concept_nodes": reg.n_concepts - 1,
               "edges_visit_concept": int(ntok.sum()), "mean_edges_per_visit": float(ntok.mean())}
        for t in range(1, len(TYPES)):
            row[f"edges_{TYPES[t]}"] = int((types == t).sum())
        rows.append(row)
        log.info("%s: %s", D, row)
        save_arrays(paths.processed / f"encoded_{D}.npz", arr)
    (paths.results / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(paths.results / "tables" / "graph_summary.csv", index=False)
    feats = pd.DataFrame([{k: f[k] for k in ("name", "type", "binary", "n_bins", "normal_bin")} for f in reg.features])
    feats.to_csv(paths.results / "tables" / "concept_features.csv", index=False)



if __name__ == "__main__":
    main()
