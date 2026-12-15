#!/usr/bin/env python
"""Step 06: recommendation experiments (validation, then test and temporal test if eval.final_test).

E1  ranking of the performed tests (NDCG@K, Hit@1) against realised value; PRIMARY evaluator = neutral
    logistic regression fitted on the select split (used by no recommender); CRAFT and GBM evaluators are
    reported to quantify self-evaluation bias
E2  sequential acquisition curves (cross-entropy, entropy, ACS AUROC/AUPRC, macro AUROC, turnaround)
E3  rule-out efficiency for ACS after k tests (neutral evaluator; threshold for sensitivity 0.99 fixed on val)
E4  robustness: CRAFT seeds and ablations (no retrieval, no IPW, no time encoding)
E5  selection bias: propensity strata and result-shift sensitivity (lambda toward the normal bin)
E6  concordance with clinician ordering and top-1 recommendation frequencies
E0  (v4) belief quality of every evaluator against the prevalence-only baseline (cross-entropy, entropy), and
    the mean martingale gap of the CRAFT and GBM beliefs per action (diagnostic of incoherent EIG)
Outputs: results/<tag>/eval/<D>/<split>/*.csv  (aggregates only)"""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from craftmed.belief import CraftBelief, ce_np, entropy_np, objective_weights  # noqa: E402
from craftmed.common import Paths, Timer, config_from_args, device, parser, setup_logging, write_json  # noqa: E402
from craftmed.evaluate import cluster_boot, greedy_curve, hit_at_1, ndcg_at_k, realised_value, topk_overlap  # noqa: E402
from craftmed.gbm import GbmBelief, NeutralEvaluator  # noqa: E402
from craftmed.store import load_arrays, load_propensity, load_registry  # noqa: E402
from craftmed.train import load_model  # noqa: E402

MAIN = ["craft_eig", "craft_eig_time", "gbm_eig", "clinician", "popularity", "random"]


def main():
    import torch
    torch.set_grad_enabled(False)
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("06_evaluate", cfg, paths)
    dev = device(cfg)
    reg = load_registry(paths)
    E = cfg["eval"]
    K, steps, nb = E["top_k"], E["max_steps"], E["bootstrap_n"]
    seeds = cfg["project"]["seeds"]
    splits = E["splits"] if E["final_test"] else ["val"]
    summary = {}
    for D in cfg["decisions"]:
        arr, meta = load_arrays(paths, D)
        pi = load_propensity(paths, D)
        targets, acts = meta["targets"], meta["actions"]
        A = len(acts)
        w = objective_weights(cfg, targets)
        split = arr["split"]
        tr = split == "train"
        obs, av = arr["observed"], arr["available"]

        def craft(variant, seed):
            p = paths.checkpoints / f"craft_{D}_{variant}_s{seed}.pt"
            return CraftBelief(load_model(p, arr, meta, reg, cfg, dev, variant), arr, meta, cfg, dev, reg) if p.exists() else None

        Bc = craft("main", seeds[0])
        extra = {f"craft_eig_s{s}": craft("main", s) for s in seeds[1:]}
        extra |= {f"craft_eig_{v}": craft(v, seeds[0]) for v in cfg["model"]["ablations"]}
        extra = {k: v for k, v in extra.items() if v is not None}
        g = GbmBelief(arr, meta, cfg, reg, 1.0 / np.clip(pi, cfg["model"]["ipw_clip"], 1))
        with open(paths.checkpoints / f"gbm_{D}.pkl", "rb") as fh:
            st = pickle.load(fh)
        g.tmodels, g.rmodels = st["tmodels"], st["rmodels"]
        ne = NeutralEvaluator(arr, meta, cfg)
        with open(paths.checkpoints / f"neutral_{D}.pkl", "rb") as fh:
            ne.models = pickle.load(fh)
        evaluators = {"neutral": ne, "craft": Bc, "gbm": g}   # neutral = primary (judges only)

        tat_cfg = [cfg["actions"][a].get("turnaround_h") for a in acts]
        tat_med = np.array([t if t else np.nanmedian(arr["tat"][tr & obs[:, i], i]) if (tr & obs[:, i]).any() else 1.0
                            for i, t in enumerate(tat_cfg)])
        tat_med = np.nan_to_num(tat_med, nan=1.0)
        pop = np.array([obs[tr & av[:, a], a].mean() if (tr & av[:, a]).any() else 0 for a in range(A)])
        R = np.random.default_rng(E["bootstrap_seed"]).random(obs.shape)
        off = cfg["eig"]["time_offset_h"]
        scorers = {
            "craft_eig": lambda i, q: Bc.eig(i, q)[0],
            "craft_eig_time": lambda i, q: Bc.eig(i, q)[0] / (tat_med + off),
            "gbm_eig": lambda i, q: g.eig(i, q)[0],
            "clinician": lambda i, q: pi[i].astype(float),
            "popularity": lambda i, q: np.tile(pop, (len(i), 1)),
            "random": lambda i, q: R[i],
        }
        for name, b in extra.items():
            scorers[name] = (lambda bb: (lambda i, q: bb.eig(i, q)[0]))(b)
        write_json(paths.results / "eval" / D / "action_constants.json",
                   {"actions": acts, "turnaround_median_h": tat_med.tolist(), "train_perform_rate": pop.tolist(),
                    "targets": targets, "objective_weights": w.tolist(),
                    "train_available_n": [int((tr & av[:, a]).sum()) for a in range(A)],
                    "train_performed_n": [int((tr & av[:, a] & obs[:, a]).sum()) for a in range(A)]})
        thresholds = {}
        for s in splits:
            idx = np.where(split == s)[0]
            if len(idx) < 50:
                log.warning("%s %s: only %d stays -> skipped", D, s, len(idx))
                continue
            out = paths.results / "eval" / D / s
            out.mkdir(parents=True, exist_ok=True)
            y, grp = arr["y"][idx], arr["subject_id"][idx]
            avail, cand = av[idx], obs[idx] & av[idx]
            acq0 = np.zeros((len(idx), A), bool)
            log.info("%s %s: %d stays, mean performed tests %.2f, stays with >=2 performed %d", D, s, len(idx),
                     cand.sum(1).mean(), int((cand.sum(1) >= 2).sum()))

            # ---------------- E1 / E4: ranking of performed tests
            with Timer(log, f"{D} {s} step-0 scores"):
                S0 = {k: f(idx, acq0) for k, f in scorers.items()}
                gap0 = {"craft": None if Bc.last_gap is None else Bc.last_gap.copy(),
                        "gbm": None if g.last_gap is None else g.last_gap.copy()}
                rel = {e: realised_value(ev, idx, acq0, cand, y, w) for e, ev in evaluators.items()}

            # ---------------- E0 (v4): belief quality vs. the prevalence-only baseline
            prev = np.clip(arr["y"][tr].mean(0), 1e-6, 1 - 1e-6)
            rows = []
            eig_key = {"craft": "craft_eig", "gbm": "gbm_eig"} | {k: k for k in extra}
            for e, ev in [("prevalence", None)] + list(evaluators.items()) + list(extra.items()):
                p_state = np.tile(prev, (len(idx), 1)) if ev is None else ev.target_probs(idx, acq0)
                p_full = p_state if ev is None else ev.target_probs(idx, cand.copy())
                ea = (np.nanmean(np.where(avail, S0[eig_key[e]], np.nan), 0) if e in eig_key
                      else np.full(A, np.nan))
                rows.append({"evaluator": e,
                             "ce_state": float(ce_np(y, p_state, w).mean()),
                             "ce_all_performed": float(ce_np(y, p_full, w).mean()),
                             "entropy_state": float(entropy_np(p_state, w).mean()),
                             "mean_eig": float(np.nanmean(ea)) if np.isfinite(ea).any() else np.nan,
                             "min_action_mean_eig": float(np.nanmin(ea)) if np.isfinite(ea).any() else np.nan})
            e0 = pd.DataFrame(rows)
            e0["ce_state_minus_prevalence"] = e0["ce_state"] - float(e0.loc[0, "ce_state"])
            e0.to_csv(out / "E0_belief_quality.csv", index=False)
            rows = []
            for e in evaluators:
                nd = {k: ndcg_at_k(v, rel[e], cand, K) for k, v in S0.items()}
                h1 = {k: hit_at_1(v, rel[e], cand) for k, v in S0.items()}
                for metric, vals in ((f"ndcg@{K}", nd), ("hit@1", h1)):
                    est, diff = cluster_boot(vals, grp, nb, E["bootstrap_seed"], ref="craft_eig")
                    for k, (m, lo, hi) in est.items():
                        d = diff.get(k, (np.nan, np.nan, np.nan))
                        rows.append({"evaluator": e, "metric": metric, "recommender": k, "mean": m, "lo": lo, "hi": hi,
                                     "n": int(np.isfinite(vals[k]).sum()), "craft_minus_this": d[0],
                                     "diff_lo": d[1], "diff_hi": d[2]})
            pd.DataFrame(rows).to_csv(out / "E1_ranking.csv", index=False)

            # ---------------- E5a: propensity strata
            mpi = np.where(avail, pi[idx], np.nan)
            mpi = np.nanmean(np.where(np.isfinite(mpi), mpi, np.nan), 1)
            q = pd.qcut(pd.Series(mpi).rank(method="first"), 5, labels=False).to_numpy()
            rows = []
            for e in evaluators:
                for k in MAIN:
                    nd = ndcg_at_k(S0[k], rel[e], cand, K)
                    for qq in range(5):
                        v = nd[q == qq]
                        rows.append({"evaluator": e, "recommender": k, "propensity_quintile": qq + 1,
                                     "ndcg": float(np.nanmean(v)) if np.isfinite(v).any() else np.nan,
                                     "n": int(np.isfinite(v).sum())})
            pd.DataFrame(rows).to_csv(out / "E5_propensity_strata.csv", index=False)

            # ---------------- E2 / E3: acquisition curves
            curves, stats, rule = [], [], []
            per = {}
            with Timer(log, f"{D} {s} acquisition curves"):
                for k in MAIN:
                    r, ce, first, pacs = greedy_curve(k, scorers[k], evaluators, idx, cand, y, w, arr["tat"][idx],
                                                      steps, targets)
                    curves += r
                    per[k] = (ce, pacs)
            for e in evaluators:
                for label, fn in (("ce_step1", lambda c: c[:, 1]), (f"ce_mean_steps1-{steps}", lambda c: c[:, 1:].mean(1))):
                    vals = {k: fn(per[k][0][e]) for k in MAIN}
                    est, diff = cluster_boot(vals, grp, nb, E["bootstrap_seed"], ref="craft_eig")
                    for k, (m, lo, hi) in est.items():
                        d = diff.get(k, (np.nan,) * 3)
                        stats.append({"evaluator": e, "metric": label, "recommender": k, "mean": m, "lo": lo, "hi": hi,
                                      "this_minus_craft": -d[0], "diff_lo": -d[2], "diff_hi": -d[1]})
            ia = targets.index("acs") if "acs" in targets else 0
            ya = y[:, ia]
            for k in MAIN:
                pa_ = per[k][1]["neutral"]
                for st_ in range(steps + 1):
                    key = (k, st_)
                    if s == "val":
                        pos = np.sort(pa_[ya == 1, st_])
                        thresholds[key] = float(pos[int(np.floor((1 - E["rule_out_sensitivity"]) * len(pos)))]) if len(pos) else 0.0
                    thr = thresholds.get(key)
                    if thr is None:
                        continue
                    ro = pa_[:, st_] < thr
                    rule.append({"recommender": k, "step": st_, "threshold": thr, "ruled_out_frac": float(ro.mean()),
                                 "sensitivity": float(1 - (ro & (ya == 1)).sum() / max(1, ya.sum())),
                                 "missed_acs": int((ro & (ya == 1)).sum()),
                                 "stays": int(len(idx)), "acs_positives": int(ya.sum())})
            pd.DataFrame(curves).to_csv(out / "E2_curves.csv", index=False)
            pd.DataFrame(stats).to_csv(out / "E2_curve_stats.csv", index=False)
            pd.DataFrame(rule).to_csv(out / "E3_rule_out.csv", index=False)

            # ---------------- E5b: result-shift sensitivity
            rows = []
            base = S0["craft_eig"]
            for lam in E["shift_lambdas"]:
                sl = Bc.eig(idx, acq0, shift=lam)[0]
                ov = topk_overlap(base, sl, avail, K)
                r_ = {"lambda": lam, f"top{K}_overlap_vs_0": float(np.nanmean(ov)), "n": int(np.isfinite(ov).sum())}
                for e in evaluators:
                    r_[f"ndcg_{e}"] = float(np.nanmean(ndcg_at_k(sl, rel[e], cand, K)))
                rows.append(r_)
            pd.DataFrame(rows).to_csv(out / "E5_result_shift.csv", index=False)

            # ---------------- E6: concordance and recommendation frequencies
            rows, freq = [], []
            perf = obs[idx]
            for k in MAIN:
                sc = np.where(avail, S0[k], -np.inf)
                top = np.argsort(-sc, 1, kind="stable")[:, :K]
                okk = np.take_along_axis(np.isfinite(sc), top, 1)
                hit = np.take_along_axis(perf, top, 1) & okk
                rows.append({"recommender": k, f"precision@{K}": float(hit.sum() / max(1, okk.sum())),
                             f"recall@{K}": float(hit.sum() / max(1, (perf & avail).sum())),
                             "hits": int(hit.sum()), "slots": int(okk.sum()),
                             "performed_available": int((perf & avail).sum())})
                t1 = top[:, 0][okk[:, 0]]
                for a in range(A):
                    freq.append({"recommender": k, "action": acts[a], "top1_frac": float((t1 == a).mean()),
                                 "in_topK_frac": float((top[okk] == a).sum() / len(idx)),
                                 "stays": int(len(idx)), "n_top1": int(okk[:, 0].sum())})
            for a in range(A):
                freq.append({"recommender": "observed_ordering", "action": acts[a],
                             "top1_frac": np.nan, "in_topK_frac": float((perf[:, a] & avail[:, a]).mean()),
                             "stays": int(len(idx)), "n_top1": np.nan})
            pd.DataFrame(rows).to_csv(out / "E6_concordance.csv", index=False)
            pd.DataFrame(freq).to_csv(out / "E6_recommendation_frequency.csv", index=False)
            eg = np.where(avail, S0["craft_eig"], np.nan)
            gmean = lambda k: (np.nanmean(np.where(avail, gap0[k], np.nan), 0) if gap0[k] is not None  # noqa: E731
                               else np.full(A, np.nan))
            pd.DataFrame({"action": acts, "mean_eig_craft": np.nanmean(eg, 0),
                          "mean_eig_gbm": np.nanmean(np.where(avail, S0["gbm_eig"], np.nan), 0),
                          "mean_gap_craft": gmean("craft"), "mean_gap_gbm": gmean("gbm"),
                          "available_frac": avail.mean(0), "performed_frac": cand.mean(0)}).to_csv(out / "E6_eig_by_action.csv", index=False)
            summary[f"{D}/{s}"] = {"stays": int(len(idx)), "ranked_stays": int((cand.sum(1) >= 2).sum()),
                                   "positives": {t: int(y[:, j].sum()) for j, t in enumerate(targets)}}
            log.info("%s %s done", D, s)
    write_json(paths.results / "eval" / "summary.json", summary)


if __name__ == "__main__":
    main()
