#!/usr/bin/env python
"""Step 04: train the CRAFT graph model for each decision time and seed (+ ablations with the first
seed). Resumable: finished runs (checkpoint present) are skipped. Uses the GPU if visible."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch  # noqa: E402

from craftmed.common import Paths, Timer, config_from_args, device, parser, set_seed, setup_logging, write_json  # noqa: E402
from craftmed.store import load_arrays, load_propensity, load_registry  # noqa: E402
from craftmed.train import train  # noqa: E402


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("04_train_craft", cfg, paths)
    dev = device(cfg)
    log.info("device=%s", dev)
    reg = load_registry(paths)
    seeds = cfg["project"]["seeds"]
    jobs = [("main", s) for s in seeds] + [(v, seeds[0]) for v in cfg["model"]["ablations"]]
    summary = {}
    for D in cfg["decisions"]:
        arr, meta = load_arrays(paths, D)
        pi = load_propensity(paths, D)
        for variant, seed in jobs:
            out = paths.checkpoints / f"craft_{D}_{variant}_s{seed}.pt"
            if out.exists():
                log.info("skip %s (exists)", out.name)
                continue
            set_seed(seed)
            with Timer(log, f"train {D} {variant} s{seed}"):
                model, best = train(arr, meta, reg, cfg, pi, dev, seed, variant, log)
            torch.save({"state": {k: v.cpu() for k, v in model.state_dict().items()}, "variant": variant,
                        "seed": seed, "decision": D, "val_loss": best}, out)
            summary[f"{D}_{variant}_s{seed}"] = best
    write_json(paths.results / f"craft_training_{len(summary)}.json", summary)


if __name__ == "__main__":
    main()
