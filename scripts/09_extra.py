#!/usr/bin/env python
"""Step 09 (v4.3): extra analyses of a FINISHED run, CPU only, no training, aggregates only.

Reads the processed arrays, propensities and checkpoints of `extra.source_tag` (default: this run tag) and
writes results/<run_tag>/extra/<D>/<split>/*.csv:

X1  ranking of the performed tests (as E1) with extra recommenders:
      craft_ens3        CRAFT EIG averaged over the seeds (project.seeds)
      craft_eig_m{M}    CRAFT EIG of the first seed with M Monte-Carlo samples (extra.mc_samples)
      craft_ens3_m{M}   seed ensemble with M samples
      rule_trop_first   fixed clinical rule: extra.rule_order first (TROP, ECG, NT-proBNP, D-dimer), then the
                        remaining tests by training popularity
    X1_ranking_nockmb: the same with the actions in extra.drop_actions (CK-MB) removed from the action set
X2  acquisition curves (as E2) with the extra recommenders; X2_curve_stats has differences with CIs against
    two references (craft_eig and clinician); X2_auroc gives ACS AUROC and macro AUROC after k tests with
    patient-level bootstrap CIs and paired differences against the same references (all and no-CK-MB)
X3  ACS rule-out at a FIXED sensitivity (extra.rule_out_sensitivity, threshold set on the same split, i.e. an
    operating point of the ROC curve): share of stays ruled out after k tests, bootstrap CI, difference vs
    clinician. Counts of missed ACS are not reported (they are small by construction).
X5  seed / Monte-Carlo stability: mean top-K overlap between CRAFT seeds with 8 and with M samples, and between
    8 and M samples of the same seed
Primary evaluator: neutral. Splits: extra.splits. Decisions: extra.decisions."""
import copy
import itertools
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from craftmed.belief import CraftBelief, objective_weights  # noqa: E402
from craftmed.common import Paths, Timer, config_from_args, device, parser, setup_logging  # noqa: E402
from craftmed.evaluate import (cluster_boot, fast_auc, greedy_curve, hit_at_1, ndcg_at_k,  # noqa: E402
                               realised_value, topk_overlap)
from craftmed.gbm import GbmBelief, NeutralEvaluator  # noqa: E402
from craftmed.store import load_arrays, load_propensity, load_registry  # noqa: E402
from craftmed.train import load_model  # noqa: E402

REFS = ("craft_eig", "clinician")


def boot_members(groups):
    uniq, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    return len(uniq), np.split(order, np.cumsum(np.bincount(inv))[:-1])


def boot_stat(fn, recs, groups, n_boot, seed, refs):
    """fn(rec, rows) -> statistic on a subset of stays. Patient-level bootstrap.
    Returns {rec: (est, lo, hi)}, {(rec, ref): (diff, lo, hi)} with diff = rec - ref."""
    rng = np.random.default_rng(seed)
    nu, members = boot_members(groups)
    allr = np.arange(len(groups))
    est = {k: fn(k, allr) for k in recs}
    draws = {k: [] for k in recs}
    for _ in range(n_boot):
        pick = np.concatenate([members[i] for i in rng.integers(0, nu, nu)])
        for k in recs:
            draws[k].append(fn(k, pick))
    ci = lambda a: (float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5)))  # noqa: E731
    out = {k: (float(est[k]),) + ci(np.array(draws[k], float)) for k in recs}
    diffs = {}
    for ref in refs:
        if ref not in recs:
            continue
        for k in recs:
            if k == ref:
                continue
            d = np.array(draws[k], float) - np.array(draws[ref], float)
            diffs[(k, ref)] = (float(est[k] - est[ref]),) + ci(d)
    return out, diffs


def main():
    import torch
    torch.set_grad_enabled(False)
    cfg = config_from_args(parser(__doc__).parse_args())
    X = cfg.get("extra", {})
    src_cfg = copy.deepcopy(cfg)
    src_cfg["project"]["run_tag"] = X.get("source_tag") or cfg["project"]["run_tag"]
    paths, spaths = Paths(cfg).ensure(), Paths(src_cfg)
    log = setup_logging("09_extra", cfg, paths)
    log.info("source run tag: %s (read only)", src_cfg["project"]["run_tag"])
    dev = device(cfg)
    reg = load_registry(spaths)
    E = cfg["eval"]
    K, steps = E["top_k"], E["max_steps"]
    nb = int(X.get("bootstrap_n", E["bootstrap_n"]))
    bseed = E["bootstrap_seed"]
    seeds = cfg["project"]["seeds"]
    M2 = int(X.get("mc_samples", 32))
    sens = float(X.get("rule_out_sensitivity", 0.98))
    auc_steps = list(X.get("auc_steps", [1, 2, 3, 4]))
    drop = list(X.get("drop_actions", ["CKMB"]))
    for D in X.get("decisions", [cfg["primary_decision"]]):
        arr, meta = load_arrays(spaths, D)
        pi = load_propensity(spaths, D)
        targets, acts = meta["targets"], meta["actions"]
        A = len(acts)
        w = objective_weights(cfg, targets)
        split = arr["split"]
        tr = split == "train"
        obs, av = arr["observed"], arr["available"]

        def craft(seed, M):
            c = copy.deepcopy(cfg)
            c["eig"]["n_samples"] = M
            p = spaths.checkpoints / f"craft_{D}_main_s{seed}.pt"
            if not p.exists():
                log.warning("missing checkpoint %s", p.name)
                return None
            return CraftBelief(load_model(p, arr, meta, reg, cfg, dev, "main"), arr, meta, c, dev, reg)

        M0 = int(cfg["eig"]["n_samples"])
        B8 = {s: craft(s, M0) for s in seeds}
        B8 = {s: b for s, b in B8.items() if b is not None}
        BM = {s: craft(s, M2) for s in B8} if M2 != M0 else {}
        s0 = seeds[0]
        g = GbmBelief(arr, meta, cfg, reg, 1.0 / np.clip(pi, cfg["model"]["ipw_clip"], 1))
        with open(spaths.checkpoints / f"gbm_{D}.pkl", "rb") as fh:
            st = pickle.load(fh)
        g.tmodels, g.rmodels = st["tmodels"], st["rmodels"]
        ne = NeutralEvaluator(arr, meta, cfg)
        with open(spaths.checkpoints / f"neutral_{D}.pkl", "rb") as fh:
            ne.models = pickle.load(fh)
        evaluators = {"neutral": ne, "craft": B8[s0], "gbm": g}

        pop = np.array([obs[tr & av[:, a], a].mean() if (tr & av[:, a]).any() else 0 for a in range(A)])
        R = np.random.default_rng(bseed).random(obs.shape)              # same draws as step 06
        order = [a for a in X.get("rule_order", ["TROP", "ECG_REPEAT", "NTPROBNP", "DDIMER"]) if a in acts]
        rule = pop.copy()
        for r_, a in enumerate(order):
            rule[acts.index(a)] = 10.0 + len(order) - r_

        def ens(bs):
            def f(i, q):
                e = np.stack([b.eig(i, q)[0] for b in bs])
                return np.where(np.isfinite(e).all(0), e.mean(0), -np.inf)
            return f

        scorers = {
            "craft_eig": lambda i, q: B8[s0].eig(i, q)[0],
            "craft_ens3": ens(list(B8.values())),
            "gbm_eig": lambda i, q: g.eig(i, q)[0],
            "clinician": lambda i, q: pi[i].astype(float),
            "rule_trop_first": lambda i, q: np.tile(rule, (len(i), 1)),
            "popularity": lambda i, q: np.tile(pop, (len(i), 1)),
            "random": lambda i, q: R[i],
        }
        curve_recs = [k for k in X.get("curve_recommenders", list(scorers)) if k in scorers]
        ia = targets.index("acs") if "acs" in targets else 0
        keep_all = np.ones(A, bool)
        keep_nock = np.array([a not in drop for a in acts])
        for s in X.get("splits", ["test", "test_temporal"]):
            idx = np.where(split == s)[0]
            if len(idx) < 50:
                log.warning("%s %s: only %d stays -> skipped", D, s, len(idx))
                continue
            out = paths.results / "extra" / D / s
            out.mkdir(parents=True, exist_ok=True)
            y, grp = arr["y"][idx], arr["subject_id"][idx]
            ya = y[:, ia]
            acq0 = np.zeros((len(idx), A), bool)
            with Timer(log, f"{D} {s} step-0 scores"):
                S0 = {k: f(idx, acq0) for k, f in scorers.items() if k != "craft_ens3"}
                seed8 = {sd: S0["craft_eig"] if sd == s0 else B8[sd].eig(idx, acq0)[0] for sd in B8}
                S0["craft_ens3"] = np.where(np.isfinite(np.stack(list(seed8.values()))).all(0),
                                            np.mean(np.stack(list(seed8.values())), 0), -np.inf)
                if BM:
                    seedM = {sd: b.eig(idx, acq0)[0] for sd, b in BM.items()}
                    S0[f"craft_eig_m{M2}"] = seedM[s0]
                    S0[f"craft_ens3_m{M2}"] = np.mean(np.stack(list(seedM.values())), 0)
            avail_all = av[idx]

            # ---------------- X5: seed and Monte-Carlo stability (all actions)
            rows = []
            for M, sc in [(M0, seed8)] + ([(M2, seedM)] if BM else []):
                for a_, b_ in itertools.combinations(sorted(sc), 2):
                    ov = topk_overlap(sc[a_], sc[b_], avail_all, K)
                    rows.append({"comparison": f"s{a_}_vs_s{b_}", "mc_samples": M,
                                 f"top{K}_overlap": float(np.nanmean(ov)), "n": int(np.isfinite(ov).sum())})
            if BM:
                for sd in sorted(BM):
                    ov = topk_overlap(seed8[sd], seedM[sd], avail_all, K)
                    rows.append({"comparison": f"s{sd}_m{M0}_vs_m{M2}", "mc_samples": M2,
                                 f"top{K}_overlap": float(np.nanmean(ov)), "n": int(np.isfinite(ov).sum())})
            pd.DataFrame(rows).to_csv(out / "X5_seed_stability.csv", index=False)

            for variant, keep in (("", keep_all), ("_nockmb", keep_nock)):
                avail = avail_all & keep
                cand = obs[idx] & avail
                tag = variant or "_all"
                # ---------------- X1: ranking
                with Timer(log, f"{D} {s}{variant} X1"):
                    rel = {e: realised_value(ev, idx, acq0, cand, y, w) for e, ev in evaluators.items()}
                    recs = [k for k in S0 if variant == "" or not k.endswith(f"_m{M2}")]
                    rows = []
                    for e in evaluators:
                        nd = {k: ndcg_at_k(S0[k], rel[e], cand, K) for k in recs}
                        h1 = {k: hit_at_1(S0[k], rel[e], cand) for k in recs}
                        for metric, vals in ((f"ndcg@{K}", nd), ("hit@1", h1)):
                            est, diff = cluster_boot(vals, grp, nb, bseed, ref="craft_eig")
                            for k, (m, lo, hi) in est.items():
                                d = diff.get(k, (np.nan,) * 3)
                                rows.append({"evaluator": e, "metric": metric, "recommender": k, "mean": m, "lo": lo,
                                             "hi": hi, "n": int(np.isfinite(vals[k]).sum()), "craft_minus_this": d[0],
                                             "diff_lo": d[1], "diff_hi": d[2]})
                    pd.DataFrame(rows).to_csv(out / f"X1_ranking{variant}.csv", index=False)

                # ---------------- X2 / X3: acquisition curves
                per, curves = {}, []
                with Timer(log, f"{D} {s}{variant} X2 curves"):
                    for k in curve_recs:
                        r, ce, _, pacs = greedy_curve(k, scorers[k], {"neutral": ne}, idx, cand, y, w,
                                                      arr["tat"][idx], steps, targets)
                        per[k] = (ce["neutral"], pacs["neutral"])
                        curves += r
                stats = []
                for label, fn in (("ce_step1", lambda c: c[:, 1]), (f"ce_mean_steps1-{steps}", lambda c: c[:, 1:].mean(1))):
                    vals = {k: fn(per[k][0]) for k in curve_recs}
                    for ref in REFS:
                        if ref not in vals:
                            continue
                        est, diff = cluster_boot(vals, grp, nb, bseed, ref=ref)
                        for k, (m, lo, hi) in est.items():
                            d = diff.get(k, (np.nan,) * 3)
                            stats.append({"evaluator": "neutral", "metric": label, "ref": ref, "recommender": k,
                                          "mean": m, "lo": lo, "hi": hi, "this_minus_ref": -d[0],
                                          "diff_lo": -d[2], "diff_hi": -d[1]})
                pd.DataFrame(stats).to_csv(out / f"X2_curve_stats{variant}.csv", index=False)

                # AUROC after k tests (neutral evaluator), patient-level bootstrap
                rows = []
                with Timer(log, f"{D} {s}{variant} X2 AUROC bootstrap"):
                    for st_ in [k for k in auc_steps if k <= steps]:
                        def acs_auc(k, r, st_=st_):
                            return fast_auc(ya[r], per[k][1][r, st_])
                        est, diff = boot_stat(acs_auc, curve_recs, grp, nb, bseed, REFS)
                        for ref in REFS:
                            for k in curve_recs:
                                m = est[k]
                                d = diff.get((k, ref), (np.nan,) * 3)
                                rows.append({"evaluator": "neutral", "metric": "acs_auroc", "step": st_, "ref": ref,
                                             "recommender": k, "mean": m[0], "lo": m[1], "hi": m[2],
                                             "this_minus_ref": d[0], "diff_lo": d[1], "diff_hi": d[2]})
                pd.DataFrame(rows).to_csv(out / f"X2_auroc{variant}.csv", index=False)

                # X3: rule-out at fixed sensitivity (operating point on this split)
                def ruled_out(k, r, st_):
                    p, yy = per[k][1][r, st_], ya[r]
                    pos = np.sort(p[yy == 1])
                    if len(pos) == 0:
                        return np.nan
                    thr = pos[int(np.floor((1 - sens) * len(pos)))]
                    return float((p < thr).mean())
                rows = []
                with Timer(log, f"{D} {s}{variant} X3 rule-out bootstrap"):
                    for st_ in range(steps + 1):
                        est, diff = boot_stat(lambda k, r, st_=st_: ruled_out(k, r, st_), curve_recs, grp, nb, bseed,
                                              ("clinician",))
                        for k in curve_recs:
                            m = est[k]
                            d = diff.get((k, "clinician"), (np.nan,) * 3)
                            rows.append({"recommender": k, "step": st_, "sensitivity_target": sens,
                                         "ruled_out_frac": m[0], "lo": m[1], "hi": m[2],
                                         "this_minus_clinician": d[0], "diff_lo": d[1], "diff_hi": d[2],
                                         "stays": int(len(idx)), "acs_positives": int(ya.sum())})
                pd.DataFrame(rows).to_csv(out / f"X3_rule_out{variant}.csv", index=False)
                log.info("%s %s%s done (%s)", D, s, variant, tag)
    log.info("extra analyses written to %s", paths.results / "extra")


if __name__ == "__main__":
    main()
