#!/usr/bin/env python
"""Step 05: non-graph value-of-information baseline (HistGradientBoosting belief + result models) and the
neutral evaluator (logistic regression fitted on the SELECT split, used only for judging)."""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from craftmed.common import Paths, Timer, config_from_args, parser, setup_logging  # noqa: E402
from craftmed.gbm import GbmBelief, NeutralEvaluator  # noqa: E402
from craftmed.store import load_arrays, load_propensity, load_registry  # noqa: E402


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("05_train_gbm", cfg, paths)
    reg = load_registry(paths)
    for D in cfg["decisions"]:
        out = paths.checkpoints / f"gbm_{D}.pkl"
        arr, meta = load_arrays(paths, D)
        if out.exists() and (paths.checkpoints / f"neutral_{D}.pkl").exists():
            log.info("skip %s (exists)", out.name)
            continue
        pi = load_propensity(paths, D)
        ipw = 1.0 / np.clip(pi, cfg["model"]["ipw_clip"], 1.0)
        if not out.exists():
            g = GbmBelief(arr, meta, cfg, reg, ipw)
            with Timer(log, f"GBM {D}"):
                g.fit(np.where(arr["split"] == "train")[0], arr["observed"], log, seed=cfg["project"]["seeds"][0])
            with open(out, "wb") as fh:
                pickle.dump({"tmodels": g.tmodels, "rmodels": g.rmodels}, fh)
        ne = NeutralEvaluator(arr, meta, cfg)
        fit = np.where(arr["split"] == cfg["eval"]["neutral_split"])[0]
        with Timer(log, f"neutral evaluator {D}"):
            ne.fit(fit, arr["observed"], log, seed=cfg["project"]["seeds"][0])
        with open(paths.checkpoints / f"neutral_{D}.pkl", "wb") as fh:
            pickle.dump(ne.models, fh)


if __name__ == "__main__":
    main()
