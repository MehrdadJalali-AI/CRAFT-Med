"""Synthetic AGGREGATE result tables (no real data) with the schemas written by steps 00-07.

The numbers are invented to contain known disclosure cases:
  * E7 summary: explanations x validity reveals 3 invalid CRAFT-beam explanations and 6 valid random ones
    (the smoke2 finding), while every `explanations` value is >= 10;
  * E7 by action: two actions with n < 10, one row whose complement (n - valid) is 1, and edit-feature
    rows whose hidden remainder is 6 edits;
  * E1: hit@1 of the CRAFT row with 7 misses (complement) -> its paired differences must go too;
  * E5: one propensity quintile with n = 8 (sum of quintiles = E1 n);
  * E2/E3/E6/targets/actions/check/summary: small numerators, small complements, a small denominator,
    valid zeros and values exactly at the threshold (10) and just below it (9).
Usage: python tests/fixtures_results.py <results_dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ACTIONS = ["TROP", "BMP", "CBC", "DDIMER", "NTPROBNP"]
RECS = ["craft_eig", "craft_eig_time", "gbm_eig", "clinician", "popularity", "random"]
EVALS = ["neutral", "craft", "gbm"]
METHODS = ["craft_beam", "greedy_saliency", "random", "nearest_neighbour"]

# E7: n per action (identical for every method) and valid explanations per (method, action)
E7_N = {"TROP": 20, "BMP": 18, "CBC": 12, "DDIMER": 6, "NTPROBNP": 4}          # sum 60 = 20 stays x top-3
E7_VALID = {"craft_beam": [19, 18, 12, 5, 3], "greedy_saliency": [10, 9, 6, 3, 2],
            "random": [2, 2, 1, 1, 0], "nearest_neighbour": [16, 15, 10, 4, 3]}
E7_EDITS = {"craft_beam": 29}          # all CRAFT-beam edits of TROP (19 valid explanations)


def _w(df: pd.DataFrame, p: Path, index=False):
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=index)


def write_fixture(res: Path) -> Path:
    res = Path(res)
    D = "T0"
    # ---------------------------------------------------------------- tables/
    _w(pd.DataFrame({"name": ["troponin_t", "lipase"], "itemid": [51003, 50956],
                     "d_labitems": ["Troponin T | Blood | Chemistry", "Lipase | Blood | Chemistry"]}),
       res / "tables/lab_items_check.csv")
    tg = []
    for s, n in (("train", 1200), ("val", 180), ("test", 200)):
        for t, pos in (("y_acs", {"train": 150, "val": 22, "test": 25}[s]),
                       ("y_pulmonary_embolism", {"train": 40, "val": 9, "test": 5}[s]),
                       ("y_heart_failure", {"train": 120, "val": 10, "test": 20}[s])):
            tg.append({"split": s, "target": t, "n": n, "positives": pos, "prevalence": pos / n})
    _w(pd.DataFrame(tg), res / "tables/targets.csv")
    stays_all = 1580
    act = []
    for a, (av, pend, perf) in zip(ACTIONS, ((1570, 10, 900), (1576, 4, 1100), (1580, 0, 1000),
                                             (1500, 80, 9), (1580, 0, 0))):
        act.append({"action": a, "available": av / stays_all, "pending": pend / stays_all,
                    "performed": perf / stays_all, "n_performed": perf,
                    "turnaround_median_h": 0.9 if perf else float("nan"),
                    "performed_if_available": perf / av, "stays": stays_all})
    _w(pd.DataFrame(act).set_index("action"), res / f"tables/actions_{D}.csv", index=True)
    _w(pd.DataFrame([{"decision": D, "visits": 1580, "concept_nodes": 412, "edges_visit_concept": 61000,
                      "mean_edges_per_visit": 61000 / 1580, "edges_demographic": 4740, "edges_triage": 1580,
                      "edges_vital": 9480, "edges_complaint": 1700, "edges_disease": 900,
                      "edges_medication": 3000, "edges_lab": 20000, "edges_labhist": 15000,
                      "edges_ecg": 4600, "edges_other": 0}]),
       res / "tables/graph_summary.csv")
    _w(pd.DataFrame({"name": ["age", "lab_troponin_t"], "type": ["demographic", "lab"], "binary": [False, False],
                     "n_bins": [5, 5], "normal_bin": [2, 1]}), res / "tables/concept_features.csv")
    _w(pd.DataFrame([{"decision": D, "action": "TROP", "train_rate": 600 / 1180, "val_auroc": 0.71,
                      "pi_p05": 0.2, "pi_p95": 0.8, "n_train_available": 1180, "n_train_performed": 600,
                      "n_val_available": 170, "n_val_performed": 90},
                     {"decision": D, "action": "DDIMER", "train_rate": 7 / 1120, "val_auroc": 0.66,
                      "pi_p05": 0.001, "pi_p95": 0.02, "n_train_available": 1120, "n_train_performed": 7,
                      "n_val_available": 160, "n_val_performed": 2}]),
       res / f"tables/propensity_{D}.csv")
    # ---------------------------------------------------------------- JSON
    (res / "check.json").write_text(json.dumps({"missing": [], "splits": [
        {"split": "train", "stays": 1200, "acs": 150}, {"split": "val", "stays": 180, "acs": 22},
        {"split": "test", "stays": 200, "acs": 25}, {"split": "test_temporal", "stays": 14, "acs": 9}]}, indent=2))
    (res / "eval").mkdir(parents=True, exist_ok=True)
    (res / "eval/summary.json").write_text(json.dumps({
        f"{D}/val": {"stays": 180, "ranked_stays": 140,
                     "positives": {"acs": 22, "pulmonary_embolism": 9, "heart_failure": 10}},
        f"{D}/test": {"stays": 200, "ranked_stays": 150,
                      "positives": {"acs": 25, "pulmonary_embolism": 5, "heart_failure": 20}}}, indent=2))
    (res / f"eval/{D}").mkdir(parents=True, exist_ok=True)
    (res / f"eval/{D}/action_constants.json").write_text(json.dumps({
        "actions": ACTIONS, "targets": ["acs", "pulmonary_embolism", "heart_failure"],
        "objective_weights": [1.0, 1.0, 1.0],
        "turnaround_median_h": [0.9, 0.8, 0.7, 1.1, 1.0], "train_perform_rate": [0.5, 0.6, 0.55, 7 / 1120, 0.0],
        "train_available_n": [1180, 1190, 1200, 1120, 1200], "train_performed_n": [590, 714, 660, 7, 0]}, indent=2))
    (res / "craft_training_2.json").write_text(json.dumps({"T0_main_s11": 1.234, "T0_no_retrieval_s11": 1.301}))
    # ---------------------------------------------------------------- eval/T0/test
    d = res / f"eval/{D}/test"
    e1 = []
    hits = {"craft_eig": 133, "craft_eig_time": 120, "gbm_eig": 70, "clinician": 80, "popularity": 60, "random": 50}
    for ev in EVALS:
        for metric, n in (("ndcg@3", 150), ("hit@1", 140)):
            for r in RECS:
                mean = hits[r] / n if metric == "hit@1" else 0.5 + 0.05 * RECS.index(r)
                craft = hits["craft_eig"] / n if metric == "hit@1" else 0.5
                e1.append({"evaluator": ev, "metric": metric, "recommender": r, "mean": mean, "lo": mean - 0.03,
                           "hi": min(1.0, mean + 0.03), "n": n,
                           "craft_minus_this": float("nan") if r == "craft_eig" else craft - mean,
                           "diff_lo": float("nan") if r == "craft_eig" else craft - mean - 0.02,
                           "diff_hi": float("nan") if r == "craft_eig" else craft - mean + 0.02})
    _w(pd.DataFrame(e1), d / "E1_ranking.csv")
    cur, stats = [], []
    for r in RECS:
        for ev in EVALS:
            for step, acq in ((0, 0.0), (1, 194 / 200), (2, 1.9)):
                cur.append({"recommender": r, "evaluator": ev, "step": step, "mean_ce": 1.2 - 0.1 * step,
                            "mean_entropy": 1.1 - 0.1 * step, "mean_n_acquired": acq,
                            "mean_cum_turnaround_h": 0.8 * step, "acs_auroc": 0.8, "acs_auprc": 0.4,
                            "macro_auroc": 0.75})
            for met in ("ce_step1", "ce_mean_steps1-2"):
                stats.append({"evaluator": ev, "metric": met, "recommender": r, "mean": 1.1, "lo": 1.0, "hi": 1.2,
                              "this_minus_craft": 0.01, "diff_lo": -0.01, "diff_hi": 0.03})
    _w(pd.DataFrame(cur), d / "E2_curves.csv")
    _w(pd.DataFrame(stats), d / "E2_curve_stats.csv")
    e3 = []
    for r, missed, ro in (("craft_eig", 0, 0.30), ("gbm_eig", 2, 0.35), ("clinician", 10, 0.50), ("random", 15, 0.6)):
        e3.append({"recommender": r, "step": 1, "threshold": 0.05, "ruled_out_frac": ro,
                   "sensitivity": 1 - missed / 25, "missed_acs": missed, "stays": 200, "acs_positives": 25})
    _w(pd.DataFrame(e3), d / "E3_rule_out.csv")
    strata = []
    for ev in EVALS:
        for r in ["craft_eig", "craft_eig_time", "gbm_eig", "clinician", "popularity", "random"]:
            for q, n in zip(range(1, 6), (30, 30, 30, 52, 8)):
                strata.append({"evaluator": ev, "recommender": r, "propensity_quintile": q, "ndcg": 0.6, "n": n})
    _w(pd.DataFrame(strata), d / "E5_propensity_strata.csv")
    _w(pd.DataFrame([{"lambda": 0.0, "top3_overlap_vs_0": 1.0, "ndcg_neutral": 0.6, "ndcg_craft": 0.7,
                      "ndcg_gbm": 0.65, "n": 150},
                     {"lambda": 0.25, "top3_overlap_vs_0": 1 - 1.5 / 150, "ndcg_neutral": 0.6, "ndcg_craft": 0.7,
                      "ndcg_gbm": 0.65, "n": 150},
                     {"lambda": 0.5, "top3_overlap_vs_0": 0.9, "ndcg_neutral": 0.6, "ndcg_craft": 0.7,
                      "ndcg_gbm": 0.65, "n": 150}]), d / "E5_result_shift.csv")
    conc = []
    for r, h in (("craft_eig", 300), ("gbm_eig", 280), ("clinician", 595), ("random", 5)):
        conc.append({"recommender": r, "precision@3": h / 600, "recall@3": h / 640, "hits": h, "slots": 600,
                     "performed_available": 640})
    _w(pd.DataFrame(conc), d / "E6_concordance.csv")
    freq = []
    topk = {"craft_eig": [180, 170, 150, 96, 4], "gbm_eig": [160, 160, 160, 60, 60]}
    top1 = {"craft_eig": [120, 50, 20, 10, 0], "gbm_eig": [100, 50, 30, 10, 10]}
    for r in topk:
        for a, kk, t1 in zip(ACTIONS, topk[r], top1[r]):
            freq.append({"recommender": r, "action": a, "top1_frac": t1 / 200, "in_topK_frac": kk / 200,
                         "stays": 200, "n_top1": 200})
    for a, p in zip(ACTIONS, (120, 150, 140, 9, 0)):
        freq.append({"recommender": "observed_ordering", "action": a, "top1_frac": float("nan"),
                     "in_topK_frac": p / 200, "stays": 200, "n_top1": float("nan")})
    _w(pd.DataFrame(freq), d / "E6_recommendation_frequency.csv")
    _w(pd.DataFrame({"action": ACTIONS, "mean_eig_craft": [0.1, 0.08, 0.05, 0.02, 0.01],
                     "mean_eig_gbm": [0.09, 0.07, 0.05, 0.03, 0.01],
                     "mean_gap_craft": [0.01, 0.01, 0.02, 0.0, 0.0], "mean_gap_gbm": [0.05, 0.04, 0.02, 0.01, 0.0],
                     "available_frac": [1.0, 196 / 200, 1.0, 1.0, 1.0],
                     "performed_frac": [0.6, 0.75, 0.7, 9 / 200, 0.0]}), d / "E6_eig_by_action.csv")
    _w(pd.DataFrame({"evaluator": ["prevalence", "neutral", "craft", "gbm"], "ce_state": [1.5, 1.3, 1.2, 1.25],
                     "ce_all_performed": [1.5, 1.2, 1.1, 1.15], "entropy_state": [1.5, 1.25, 1.2, 1.2],
                     "ce_state_minus_prevalence": [0.0, -0.2, -0.3, -0.25],
                     "mean_eig": [float("nan"), float("nan"), 0.05, 0.04],
                     "min_action_mean_eig": [float("nan"), float("nan"), 0.01, 0.0]}), d / "E0_belief_quality.csv")
    # ---------------------------------------------------------------- cf/T0 (E7)
    c = res / f"cf/{D}"
    summ, by = [], []
    for m in METHODS:
        valid = sum(E7_VALID[m])
        n_all = sum(E7_N.values())
        edits = {"craft_beam": E7_EDITS["craft_beam"] / 19, "nearest_neighbour": 14.2}.get(m, 1.8)
        summ.append({"method": m, "explanations": n_all, "validity": valid / n_all, "seconds_mean": 0.4,
                     "edits_mean": edits if m != "craft_beam" else 1.6, "edits_median": 1.0, "stability_mean": 0.8,
                     "plausibility_ratio_mean": 0.97, "normalize_share": float("nan") if m == "nearest_neighbour" else 0.5})
        for a, v in zip(ACTIONS, E7_VALID[m]):
            n = E7_N[a]
            em = (E7_EDITS["craft_beam"] / 19 if (m == "craft_beam" and a == "TROP") else
                  (14.0 if m == "nearest_neighbour" else 1.5)) if v else float("nan")
            by.append({"method": m, "action": a, "n": n, "validity": v / n, "edits_mean": em,
                       "stability_mean": 0.75 if v else float("nan")})
    _w(pd.DataFrame(summ).set_index("method"), c / "E7_cf_summary.csv", index=True)
    _w(pd.DataFrame(by).set_index(["method", "action"]), c / "E7_cf_by_action.csv", index=True)
    _w(pd.DataFrame([{"action": "TROP", "feature": "vital_heartrate", "edit": "normalize", "count": 12},
                     {"action": "TROP", "feature": "lab_troponin_t", "edit": "remove", "count": 11},
                     {"action": "BMP", "feature": "lab_creatinine", "edit": "normalize", "count": 18}]),
       c / "E7_cf_edit_features.csv")
    # ---------------------------------------------------------------- files without a schema
    (res / "figures").mkdir(parents=True, exist_ok=True)
    (res / "figures/F9_raw.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 32)    # drawn from raw tables
    (res / "SUMMARY.md").write_text("# raw summary with 3 missed ACS\n")
    _w(pd.DataFrame({"stay_id": [1, 2], "p": [0.1, 0.2]}), d / "E9_predictions.csv")
    return res


if __name__ == "__main__":
    print(write_fixture(Path(sys.argv[1])))
