#!/usr/bin/env python
"""Step 07: counterfactual explanations of the top-K recommendations (E7).

For each sampled stay (stratified by ACS) and each test in its CRAFT top-K list, every method searches
for a change of the mutable evidence that removes the test from the top-K:
  craft_beam        beam search over remove/normalize edits, minimal size, then maximal top-K stability
  greedy_saliency   edits ordered by their single-edit effect, applied cumulatively
  random            random edit order, applied cumulatively
  nearest_neighbour mutable evidence of the most similar training visit whose top-K excludes the test
Metrics: validity, number of edits, stability of the other recommended tests, plausibility (share of
'normalize' edits; similarity of the edited visit to its 10 nearest training visits relative to the
original), runtime. Output: results/<tag>/cf/<D>/*.csv (aggregates only).
v4.3: also X7_cf_paired.csv (validity of craft_beam minus each other method, patient-level bootstrap CI over
the same explained stay x test pairs) and X7_cf_stability_band.csv (top-K stability of valid explanations as a
band whose width is 2 x min_cell lost slots, so that it can be released when the exact mean would reveal a
small number of lost slots). Per-explanation rows stay on the server (results/<tag>/cf_rows/, no schema,
never exported)."""
import copy
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from craftmed.belief import CraftBelief  # noqa: E402
from craftmed.common import Paths, Timer, config_from_args, device, parser, setup_logging  # noqa: E402
from craftmed.counterfactual import CFSearch, topk  # noqa: E402
from craftmed.store import load_arrays, load_registry  # noqa: E402
from craftmed.train import load_model  # noqa: E402


def main():
    torch.set_grad_enabled(False)
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("07_counterfactual", cfg, paths)
    src_cfg = copy.deepcopy(cfg)                       # v4.3: read arrays/checkpoints of extra.source_tag
    src_cfg["project"]["run_tag"] = cfg.get("extra", {}).get("source_tag") or cfg["project"]["run_tag"]
    spaths = Paths(src_cfg)
    log.info("reading processed arrays and checkpoints of run tag %s", src_cfg["project"]["run_tag"])
    dev = device(cfg)
    reg = load_registry(spaths)
    C, K = cfg["cf"], cfg["eval"]["top_k"]
    D = cfg["primary_decision"]
    arr, meta = load_arrays(spaths, D)
    model = load_model(spaths.checkpoints / f"craft_{D}_main_s{cfg['project']['seeds'][0]}.pt", arr, meta, reg, cfg, dev)
    B = CraftBelief(model, arr, meta, cfg, dev, reg)
    acts = meta["actions"]
    av = arr["available"]
    split = arr["split"]
    rng = np.random.default_rng(C["seed"])
    ia = meta["targets"].index("acs") if "acs" in meta["targets"] else 0
    pool = np.where((split == C["split"]) & (av.sum(1) > K))[0]
    pos, neg = pool[arr["y"][pool, ia] == 1], pool[arr["y"][pool, ia] == 0]
    n2 = C["n_stays"] // 2
    sample = np.concatenate([rng.choice(pos, min(n2, len(pos)), replace=False),
                             rng.choice(neg, min(C["n_stays"] - min(n2, len(pos)), len(neg)), replace=False)])
    log.info("explaining %d stays (%d with ACS)", len(sample), int(arr["y"][sample, ia].sum()))

    # reference set for the nearest-neighbour baseline: training visits with their top-K
    ref = rng.choice(np.where(split == "train")[0], min(3000, int((split == "train").sum())), replace=False)
    with Timer(log, "reference top-K"):
        eref, _ = B.eig(ref, np.zeros((len(ref), len(acts)), bool))
        ref_top = [topk(eref[j], av[ref[j]], K) for j in range(len(ref))]
        href = torch.nn.functional.normalize(model.q(B.state_embedding(arr["state_cid"][ref], arr["state_dt"][ref])), dim=-1)

    cf = CFSearch(B, reg, cfg, av, K)
    e0, _ = B.eig(sample, np.zeros((len(sample), len(acts)), bool))
    rows, edits_count = [], Counter()
    with Timer(log, "counterfactual search"):
        for n, i in enumerate(sample):
            base_top = topk(e0[n], av[i], K)
            hq = torch.nn.functional.normalize(model.q(B.state_embedding(arr["state_cid"][[i]], arr["state_dt"][[i]])), dim=-1)
            sims = (hq @ href.T).cpu().numpy()[0]
            sim0 = float(model.neighbours(B.state_embedding(arr["state_cid"][[i]], arr["state_dt"][[i]]), 10).item())
            for a in base_top:
                nn_state = None
                for j in np.argsort(-sims):
                    if a not in ref_top[j]:
                        nn_state = (arr["state_cid"][ref[j]], arr["state_dt"][ref[j]])
                        break
                for method in C["methods"]:
                    r = cf.explain(i, a, base_top, method, rng, C["max_edits"], C["beam"], nn_state)
                    plaus = np.nan
                    if "state" in r and r["valid"]:
                        h = B.state_embedding(r["state"][0][None], r["state"][1][None])
                        plaus = float(model.neighbours(h, 10).item()) / sim0 if sim0 else np.nan
                    kinds = [e[1] for e in r["edits"]]
                    rows.append({"stay": int(n), "subject": int(arr["subject_id"][i]), "method": method, "action": acts[a], "acs": int(arr["y"][i, ia]), "valid": r["valid"],
                                 "n_edits": r["n_edits"], "stability": r["stability"], "plausibility_ratio": plaus,
                                 "normalize_share": (kinds.count("normalize") / len(kinds)) if kinds and method != "nearest_neighbour" else np.nan,
                                 "seconds": r["seconds"]})
                    if method == "craft_beam" and r["valid"]:
                        for j, kind, new in r["edits"]:
                            c = int(arr["state_cid"][i][j])
                            f = reg.features[reg.concept_feature[c]]["name"]
                            edits_count[(acts[a], f, kind)] += 1
            if (n + 1) % 20 == 0:
                log.info("explained %d / %d stays", n + 1, len(sample))
    out = paths.results / "cf" / D
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    agg = df.groupby("method").agg(explanations=("valid", "size"), validity=("valid", "mean"),
                                   seconds_mean=("seconds", "mean"))
    v = df[df["valid"]]
    agg = agg.join(v.groupby("method").agg(edits_mean=("n_edits", "mean"), edits_median=("n_edits", "median"),
                                           stability_mean=("stability", "mean"),
                                           plausibility_ratio_mean=("plausibility_ratio", "mean"),
                                           normalize_share=("normalize_share", "mean")))
    agg.to_csv(out / "E7_cf_summary.csv")
    by = df.groupby(["method", "action"]).agg(n=("valid", "size"), validity=("valid", "mean"))
    by = by.join(v.groupby(["method", "action"]).agg(edits_mean=("n_edits", "mean"), stability_mean=("stability", "mean")))
    by.to_csv(out / "E7_cf_by_action.csv")
    ec = pd.DataFrame([{"action": a, "feature": f, "edit": k, "count": c} for (a, f, k), c in edits_count.items()])
    if len(ec):
        ec = ec[ec["count"] >= cfg["min_cell"]].sort_values(["action", "count"], ascending=[True, False])
    ec.to_csv(out / "E7_cf_edit_features.csv", index=False)
    log.info("counterfactual summary:\n%s", agg.round(3).to_string())
    extra_cf_tables(df, out, paths.results / "cf_rows" / D, cfg, K, log)


def extra_cf_tables(df, out, rows_dir, cfg, K, log):
    """v4.3: paired validity differences with CIs and banded stability (aggregates only)."""
    rows_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(rows_dir / "E7_rows.parquet", index=False)              # server only, never exported
    E = cfg["eval"]
    nb, seed = int(cfg.get("extra", {}).get("bootstrap_n", E["bootstrap_n"])), E["bootstrap_seed"]
    piv = df.pivot_table(index=["subject", "stay", "action"], columns="method", values="valid", aggfunc="first")
    piv = piv.astype(float).reset_index()
    ref = "craft_beam"
    uniq, inv = np.unique(piv["subject"].to_numpy(), return_inverse=True)
    members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    rng = np.random.default_rng(seed)
    picks = [np.concatenate([members[j] for j in rng.integers(0, len(uniq), len(uniq))]) for _ in range(nb)]
    rows = []
    for m in [c for c in cfg["cf"]["methods"] if c != ref and c in piv.columns]:
        d = (piv[ref] - piv[m]).to_numpy()
        ok = np.isfinite(d)
        bs = [np.nanmean(d[p]) for p in picks]
        rows.append({"method": m, "ref": ref, "metric": "validity", "explanations": int(ok.sum()),
                     "ref_minus_this": float(np.nanmean(d)), "diff_lo": float(np.nanpercentile(bs, 2.5)),
                     "diff_hi": float(np.nanpercentile(bs, 97.5))})
    pd.DataFrame(rows).to_csv(out / "X7_cf_paired.csv", index=False)
    W = 2 * int(cfg["min_cell"])
    rows = []
    for m, g in df.groupby("method"):
        v = g[g["valid"]]
        slots = len(v) * (K - 1)
        lost = int(round(((1 - v["stability"].fillna(1.0)) * (K - 1)).sum()))
        if slots == 0:
            lo = hi = np.nan
        elif lost == 0:
            lo = hi = 1.0
        else:
            B = int(np.ceil(lost / W)) * W
            lo, hi = max(0.0, 1 - B / slots), 1 - max(B - W + 1, 1) / slots
        rows.append({"method": m, "explanations": int(len(g)), "stability_band_lo": lo, "stability_band_hi": hi})
    pd.DataFrame(rows).to_csv(out / "X7_cf_stability_band.csv", index=False)
    log.info("v4.3 paired validity and stability bands written")


if __name__ == "__main__":
    main()
