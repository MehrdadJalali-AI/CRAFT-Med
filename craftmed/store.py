"""Loading / saving of the encoded arrays, registry and propensities."""

from __future__ import annotations

import numpy as np

from craftmed.common import read_json, require, write_json
from craftmed.encode import Registry


def save_arrays(path, arrays: dict) -> None:
    meta = arrays.pop("_meta")
    np.savez_compressed(path, **arrays)
    write_json(str(path).replace(".npz", "_meta.json"), meta)
    arrays["_meta"] = meta


def load_arrays(paths, D: str):
    p = require(paths.processed / f"encoded_{D}.npz", "run step 02 first")
    with np.load(p, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = read_json(str(p).replace(".npz", "_meta.json"))
    return arrays, meta


def load_registry(paths) -> Registry:
    return Registry.from_json(read_json(require(paths.processed / "registry.json")))


def load_propensity(paths, D: str):
    with np.load(require(paths.processed / f"propensity_{D}.npz", "run step 03 first")) as z:
        return z["pi"]
