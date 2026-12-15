"""Heterogeneous visit-concept graph encoding (step 02).

Every ED visit is linked to concept nodes: (feature, value bin) for demographics, triage, complaint,
prior diseases, home medications, current and historical labs, vitals and ECG measurements. Edges carry
the time between availability and the decision time. A test result adds edges to the same concept nodes
(flagged as "acquired"), so the state and acquired results share one vocabulary.
Bins are quantiles fit on the TRAIN split only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HIST_DT = 720.0          # history labs: fixed age (30 days) on the time encoding


def feature_type(name: str) -> str:
    if name in ("age", "sex_male") or name.startswith("arrival_"):
        return "demographic"
    if name == "acuity":
        return "triage"
    if name.startswith("triage_") or name.startswith("vital_"):
        return "vital"
    if name.startswith("cc_"):
        return "complaint"
    if name.startswith("hx_"):
        return "disease"
    if name.startswith("med_") or name == "medrecon_done":
        return "medication"
    if name.startswith("lab_"):
        return "lab"
    if name.startswith("hist_"):
        return "labhist"
    if name.startswith("ecg_"):
        return "ecg"
    return "other"


TYPES = ["pad", "demographic", "triage", "vital", "complaint", "disease", "medication", "lab", "labhist",
         "ecg", "other"]


def slot_feature(item: str) -> str:
    return item if item.startswith("ecg_") else "lab_" + item


class Registry:
    """Feature -> concept ids, quantile edges, normal bin and per-bin representative values."""

    def __init__(self, features: list[dict]):
        self.features = features
        self.by_name = {f["name"]: i for i, f in enumerate(features)}
        n = 1 + sum(f["n_bins"] for f in features)
        self.n_concepts = n
        self.concept_type = np.zeros(n, np.int64)
        self.concept_feature = np.full(n, -1, np.int64)
        self.concept_bin = np.full(n, -1, np.int64)
        for i, f in enumerate(features):
            sl = slice(f["offset"], f["offset"] + f["n_bins"])
            self.concept_type[sl] = TYPES.index(f["type"])
            self.concept_feature[sl] = i
            self.concept_bin[sl] = np.arange(f["n_bins"])

    @classmethod
    def fit(cls, train_values: dict[str, np.ndarray], n_bins: int) -> "Registry":
        feats, off = [], 1
        for name, v in train_values.items():
            v = v[np.isfinite(v)]
            if len(v) == 0:
                continue
            binary = set(np.unique(v)).issubset({0.0, 1.0})
            if binary:
                if (v == 1).sum() == 0:
                    continue
                f = dict(name=name, type=feature_type(name), binary=True, edges=[], n_bins=1, normal_bin=-1,
                         bin_values=[1.0])
            else:
                edges = np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)[1:-1]))
                b = np.searchsorted(edges, v, side="right")
                nb = len(edges) + 1
                vals = [float(np.median(v[b == k])) if (b == k).any() else float("nan") for k in range(nb)]
                normal = int(np.searchsorted(edges, np.median(v), side="right"))
                f = dict(name=name, type=feature_type(name), binary=False, edges=edges.tolist(), n_bins=nb,
                         normal_bin=normal, bin_values=vals)
            f["offset"] = off
            off += f["n_bins"]
            feats.append(f)
        return cls(feats)

    def to_json(self):
        return {"features": self.features}

    @classmethod
    def from_json(cls, d):
        return cls(d["features"])

    def bin_of(self, name: str, values: np.ndarray) -> np.ndarray:
        """Bin index per value (-1 = missing / absent)."""
        f = self.features[self.by_name[name]]
        values = np.asarray(values, float)
        out = np.full(len(values), -1, np.int64)
        ok = np.isfinite(values)
        if f["binary"]:
            out[ok & (values == 1)] = 0
        else:
            out[ok] = np.searchsorted(np.asarray(f["edges"]), values[ok], side="right")
        return out

    def concept(self, name: str, bins: np.ndarray) -> np.ndarray:
        f = self.features[self.by_name[name]]
        return np.where(bins >= 0, f["offset"] + bins, 0)


def train_values(stays: pd.DataFrame, state: pd.DataFrame, actions: pd.DataFrame, cfg: dict) -> dict:
    """Training-split values of every state feature and every result slot (for the bins)."""
    tr = stays.loc[stays["split"] == "train", ["stay_id"]]
    st = tr.merge(state, on="stay_id", how="left")
    vals = {c: st[c].to_numpy(dtype=float) for c in st.columns if c != "stay_id" and not c.startswith("dt__")}
    act = actions[actions["stay_id"].isin(tr["stay_id"])]
    for a, spec in cfg["actions"].items():
        sub = act[act["action"] == a]
        for it in spec["items"]:
            f = slot_feature(it)
            vals[f] = np.concatenate([vals.get(f, np.array([])), sub["res__" + it].to_numpy(dtype=float)])
    return vals


def merge_values(dicts: list[dict]) -> dict:
    out: dict = {}
    for d in dicts:
        for k, v in d.items():
            out[k] = np.concatenate([out.get(k, np.array([])), v])
    return out


def encode_decision(stays: pd.DataFrame, state: pd.DataFrame, actions: pd.DataFrame, cfg: dict,
                    reg: Registry, log) -> dict:
    """Build the arrays for one decision time (registry fit beforehand on TRAIN values)."""
    st = stays[["stay_id"]].merge(state, on="stay_id", how="left")
    feat_cols = [c for c in st.columns if c != "stay_id" and not c.startswith("dt__")]
    acts = list(cfg["actions"])
    slots = [(ai, it, slot_feature(it)) for ai, a in enumerate(acts) for it in cfg["actions"][a]["items"]]
    A, S, N = len(acts), len(slots), len(st)
    act = actions.set_index(["action", "stay_id"])

    def agrid(col):
        out = np.zeros((N, A), float)
        for ai, a in enumerate(acts):
            out[:, ai] = act.loc[a][col].reindex(st["stay_id"]).to_numpy(dtype=float)
        return out

    res_val = np.full((N, S), np.nan, np.float64)
    for si, (ai, it, _) in enumerate(slots):
        res_val[:, si] = act.loc[acts[ai]]["res__" + it].reindex(st["stay_id"]).to_numpy(dtype=float)

    # state tokens
    toks, dts = [], []
    for c in feat_cols:
        if c not in reg.by_name:
            continue
        b = reg.bin_of(c, st[c].to_numpy(dtype=float))
        cid = reg.concept(c, b)
        if ("dt__" + c) in st:
            dt = st["dt__" + c].to_numpy(dtype=float)
        elif c.startswith("hist_"):
            dt = np.full(N, HIST_DT)
        else:
            dt = np.zeros(N)
        toks.append(cid)
        dts.append(np.nan_to_num(np.clip(dt, 0, None), nan=0.0))
    toks = np.stack(toks, 1)
    dts = np.stack(dts, 1)
    order = np.argsort(toks == 0, axis=1, kind="stable")              # non-pad first
    toks = np.take_along_axis(toks, order, 1)
    dts = np.take_along_axis(dts, order, 1)
    L = int(max(1, (toks > 0).sum(1).max()))
    Lmax = cfg["encode"]["max_state_tokens"]
    if L > Lmax:
        log.warning("state tokens truncated from %d to %d", L, Lmax)
        L = Lmax
    toks, dts = toks[:, :L], dts[:, :L]

    res_bin = np.full((N, S), -1, np.int64)
    slot_offset = np.zeros(S, np.int64)
    slot_nb = np.zeros(S, np.int64)
    for si, (ai, it, fname) in enumerate(slots):
        f = reg.features[reg.by_name[fname]]
        slot_offset[si], slot_nb[si] = f["offset"], f["n_bins"]
        res_bin[:, si] = reg.bin_of(fname, res_val[:, si])

    trm = (stays["split"] == "train").to_numpy()
    tab_cols = [c for c in feat_cols if c in reg.by_name and st.loc[trm, c].notna().sum() >= 2
                and st.loc[trm, c].nunique() >= 2]
    tnames = [c for c in stays.columns if c.startswith("y_")]
    arrays = dict(
        stay_id=stays["stay_id"].to_numpy(np.int64), subject_id=stays["subject_id"].to_numpy(np.int64),
        split=stays["split"].to_numpy(str), y=stays[tnames].to_numpy(np.float32),
        state_cid=toks.astype(np.int64), state_dt=dts.astype(np.float32),
        res_bin=res_bin, res_val=res_val.astype(np.float32), slot_action=np.array([s[0] for s in slots]),
        slot_offset=slot_offset, slot_nb=slot_nb,
        observed=agrid("observed").astype(bool), available=agrid("available").astype(bool),
        pending=agrid("pending").astype(bool), tat=agrid("turnaround_h").astype(np.float32),
        tab=st[tab_cols].to_numpy(np.float32),
    )
    meta = dict(actions=acts, slots=[[int(a), it, f] for a, it, f in slots], targets=[t[2:] for t in tnames],
                tab_cols=tab_cols)
    return arrays | {"_meta": meta}
