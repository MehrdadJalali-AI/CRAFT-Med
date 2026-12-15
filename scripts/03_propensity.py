#!/usr/bin/env python
"""Step 03: ordering propensity pi_a(s) = P(test a performed | state at T, a available), one gradient
boosting model per test, fit on TRAIN. Used for inverse-probability weighting of the result models,
as the "clinician" recommender and for selection-bias strata. Output: propensity_<D>.npz, table."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from craftmed.common import Paths, config_from_args, parser, setup_logging  # noqa: E402
from craftmed.gbm import hgb  # noqa: E402
from craftmed.store import load_arrays  # noqa: E402


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("03_propensity", cfg, paths)
    for D in cfg["decisions"]:
        arr, meta = load_arrays(paths, D)
        X, obs, av, split = arr["tab"], arr["observed"], arr["available"], arr["split"]
        pi = np.ones(obs.shape)
        rows = []
        for a, name in enumerate(meta["actions"]):
            tr = (split == "train") & av[:, a]
            va = (split == "val") & av[:, a]
            y = obs[:, a]
            if y[tr].min() == y[tr].max():
                pi[:, a] = float(y[tr].mean()) if tr.any() else 1.0
                continue
            m = hgb(y[tr], 0, 200).fit(X[tr], y[tr])
            pi[:, a] = m.predict_proba(X)[:, 1]
            auc = roc_auc_score(y[va], pi[va, a]) if 0 < y[va].sum() < va.sum() else np.nan
            rows.append({"decision": D, "action": name, "train_rate": float(y[tr].mean()), "val_auroc": float(auc),
                         "pi_p05": float(np.percentile(pi[tr, a], 5)), "pi_p95": float(np.percentile(pi[tr, a], 95)),
                         # denominators for the export audit (craftmed/export_schema.py)
                         "n_train_available": int(tr.sum()), "n_train_performed": int(y[tr].sum()),
                         "n_val_available": int(va.sum()), "n_val_performed": int(y[va].sum())})
            log.info("%s %-10s performed=%.3f propensity AUROC(val)=%.3f", D, name, y[tr].mean(), auc)
        np.savez_compressed(paths.processed / f"propensity_{D}.npz", pi=pi.astype(np.float32))
        pd.DataFrame(rows).to_csv(paths.results / "tables" / f"propensity_{D}.csv", index=False)


if __name__ == "__main__":
    main()
