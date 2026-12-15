"""Config, paths, logging, seeding and IO helpers for CRAFT-Med.

The package only READS the raw PhysioNet files and the processed files of the ACS project, and only
WRITES below <root>/<paths.out_root>/. Logs contain counts and aggregates only, never patient rows.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import os
import platform
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- config
def _apply_set(cfg: dict, assignment: str) -> None:
    key, raw = assignment.split("=", 1)
    node = cfg
    parts = key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = yaml.safe_load(raw)


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_config(config: str | None = None, extra: list[str] | None = None, sets: list[str] | None = None) -> dict:
    with open(config or PACKAGE_ROOT / "configs" / "craftmed.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    for path in extra or []:
        with open(path, encoding="utf-8") as fh:
            cfg = _merge(cfg, yaml.safe_load(fh) or {})
    for s in sets or []:
        _apply_set(cfg, s)
    return cfg


def parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=None)
    p.add_argument("--extra-config", action="append", default=[])
    p.add_argument("--set", action="append", default=[], dest="sets")
    return p


def config_from_args(args) -> dict:
    return load_config(args.config, args.extra_config, args.sets)


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


# ----------------------------------------------------------------------------- paths
class Paths:
    def __init__(self, cfg: dict):
        p = cfg["paths"]
        self.root = Path(os.path.expanduser(p["root"])).resolve()
        tag = cfg["project"]["run_tag"]
        self.prev = self.root / p["prev_processed"]
        self.raw_ecg = self.root / p["raw_ecg"]
        self.raw_hosp = self.root / p["raw_hosp"]
        self.raw_ed = self.root / p["raw_ed"]
        self.ecg_tools = self.root / p["ecg_tools"]
        out = self.root / p["out_root"]
        self.processed = out / "processed" / tag
        self.results = out / "results" / tag
        self.logs = out / "logs" / tag
        self.checkpoints = out / "checkpoints" / tag
        self.export = out / "export" / tag

    def ensure(self) -> "Paths":
        for d in (self.processed, self.results, self.logs, self.checkpoints, self.export):
            d.mkdir(parents=True, exist_ok=True)
        return self

    def hosp(self, t: str) -> Path:
        return self.raw_hosp / f"{t}.csv.gz"

    def ed(self, t: str) -> Path:
        return self.raw_ed / f"{t}.csv.gz"


# ----------------------------------------------------------------------------- logging
def setup_logging(script: str, cfg: dict, paths: Paths) -> logging.Logger:
    paths.ensure()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log = logging.getLogger(script)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(paths.logs / f"{script}_{stamp}.log")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.propagate = False
    log.info("script=%s run_tag=%s config_hash=%s host=%s python=%s", script, cfg["project"]["run_tag"],
             config_hash(cfg), platform.node(), sys.version.split()[0])
    with open(paths.logs / f"{script}_{stamp}_config.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
    return log


class Timer:
    def __init__(self, log, what):
        self.log, self.what = log, what

    def __enter__(self):
        self.t0 = time.time()
        self.log.info("START %s", self.what)
        return self

    def __exit__(self, *exc):
        self.log.info("DONE  %s in %.1f min", self.what, (time.time() - self.t0) / 60)


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device(cfg: dict):
    import torch
    d = cfg["compute"]["device"]
    if d == "auto":
        d = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(d)


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=_jdefault) + "\n", encoding="utf-8")


def _jdefault(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(path: Path, hint: str = "") -> Path:
    if not Path(path).exists():
        raise FileNotFoundError(f"Required input missing: {path}. {hint}")
    return Path(path)
