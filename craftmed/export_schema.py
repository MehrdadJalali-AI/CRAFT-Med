"""Explicit export schemas: every file that may leave the server, with the role of every column.

Only files listed here can be exported. A listed table with a column that is not declared is excluded.
Roles are defined in craftmed/privacy.py. Units: unless `per_stay` says otherwise, a count is a count of
ED stays. Denominator expressions: column names, `ctx:<name>` (per decision/split context from
eval/summary.json), `ctx[val]:<name>`, `cfg:<path>`, `a*b`, `a-b` and `a|b` (first known alternative).

Context (from eval/summary.json; built from the RAW file when sanitizing and from the RELEASED file when
auditing): stays, ranked_stays, positives.<target> and min_class (smallest positive or negative class
over all targets) per (decision, split).

Additive relations (complementary suppression, see privacy.py):
  E7  per method: sum over actions of `n` = `explanations`; sum over actions of valid explanations =
      valid explanations (summary validity x explanations); per action: sum of edit-feature counts +
      hidden remainder = all CRAFT-beam edits of that action (edits_mean x valid, by_action).
  E5  per evaluator: sum over propensity quintiles of `n` = E1 `n` of ndcg@K.
  E6  per recommender: sum over actions of in-top-K counts = all top-K slots (treated as known);
      sum over actions of top-1 counts = stays with a top-1 recommendation (treated as known).
  graph_summary: edges_<type> add up to edges_visit_concept.
  targets / check / summary: counts over splits add up to the cohort (treated as known: it is published).
"""

from __future__ import annotations

import copy
import re

import pandas as pd

from craftmed.privacy import (Count, Group, Key, Member, Meta, Rate, Stat, TableSchema, When,
                              _float)

TOPK = "cfg:eval.top_k"
MAX_EDITS = "cfg:cf.max_edits"
MAX_TOK = "cfg:encode.max_state_tokens"
STAYS = "ctx:stays"


def _is_hit(v) -> bool:
    return str(v).startswith("hit@")


def _not_nn(v) -> bool:
    return str(v) != "nearest_neighbour"


# ============================================================================ CSV tables
LAB_ITEMS = TableSchema("lab_items_check", {
    "name": Key(), "itemid": Key(),
    "d_labitems": Meta("label text of d_labitems (dictionary, no patient data)")})

TARGETS = TableSchema("targets", {
    "split": Key(), "target": Key(),
    "n": Count(qid=("split_size_build", "{split}")),
    "positives": Count(total="n", qid=("target_pos", "{split}", "{target}")),
    "prevalence": Rate("n", qid=("target_pos", "{split}", "{target}"))})

ACTIONS = TableSchema("actions", {
    "action": Key(),
    "stays": Count(qid=("stays_all", "{D}")),
    "available": Rate("stays", qid=("available", "{D}", "{action}")),
    "pending": Rate("stays", qid=("pending", "{D}", "{action}")),
    "performed": Rate("stays", qid=("performed", "{D}", "{action}")),
    "n_performed": Count(total="stays", qid=("performed", "{D}", "{action}")),
    "turnaround_median_h": Stat("n_performed"),
    "performed_if_available": Rate("available*stays")})

GRAPH = TableSchema("graph_summary", {
    "decision": Key(),
    "visits": Count(qid=("visits", "{decision}")),
    "concept_nodes": Meta("size of the concept vocabulary (feature x bin), not a count of stays"),
    "edges_visit_concept": Count(per_stay=MAX_TOK),
    "mean_edges_per_visit": Stat("visits")},
    patterns={r"edges_[a-z]+": Count(per_stay=MAX_TOK)})

FEATURES = TableSchema("concept_features", {
    "name": Key(),
    "type": Meta("node type of the feature"), "binary": Meta("feature is binary"),
    "n_bins": Meta("number of quantile bins (config)"), "normal_bin": Meta("index of the training-median bin")})

PROPENSITY = TableSchema("propensity", {
    "decision": Key(), "action": Key(),
    "train_rate": Rate("n_train_available", qid=("train_performed", "{D}", "{action}")),
    "val_auroc": Stat("n_val_available", need=("n_val_performed", "n_val_available-n_val_performed")),
    "pi_p05": Stat("n_train_available"), "pi_p95": Stat("n_train_available"),
    "n_train_available": Count(qid=("train_available", "{D}", "{action}")),
    "n_train_performed": Count(total="n_train_available", qid=("train_performed", "{D}", "{action}")),
    "n_val_available": Count(),
    "n_val_performed": Count(total="n_val_available")})

_CI1 = ("lo", "hi", "craft_minus_this", "diff_lo", "diff_hi")
E1 = TableSchema("E1_ranking", {
    "evaluator": Key(), "metric": Key(), "recommender": Key(),
    "n": Count(qid=("e1_n", "{D}", "{split}", "{evaluator}", "{metric}")),
    "mean": When("metric", _is_hit, Rate("n", deps=_CI1), Stat("n", deps=_CI1)),
    "lo": Stat("n"), "hi": Stat("n"),
    "craft_minus_this": Stat("n"), "diff_lo": Stat("n"), "diff_hi": Stat("n")})

_AUC_NEED = ("ctx:positives.acs", "ctx:stays-ctx:positives.acs")
E2_CURVES = TableSchema("E2_curves", {
    "recommender": Key(), "evaluator": Key(), "step": Key(),
    "mean_ce": Stat(STAYS), "mean_entropy": Stat(STAYS), "mean_cum_turnaround_h": Stat(STAYS),
    "mean_n_acquired": Rate(STAYS, lo=0.0, hi="step"),
    "acs_auroc": Stat(STAYS, need=_AUC_NEED), "acs_auprc": Stat(STAYS, need=_AUC_NEED),
    "macro_auroc": Stat(STAYS, need=("ctx:min_class",))})

E2_STATS = TableSchema("E2_curve_stats", {
    "evaluator": Key(), "metric": Key(), "recommender": Key(),
    **{c: Stat(STAYS) for c in ("mean", "lo", "hi", "this_minus_craft", "diff_lo", "diff_hi")}})

_ACS_POS = "acs_positives|ctx:positives.acs"
E3 = TableSchema("E3_rule_out", {
    "recommender": Key(), "step": Key(),
    "threshold": Stat(STAYS, need=("ctx[val]:positives.acs",)),
    "ruled_out_frac": Rate("stays|ctx:stays"),
    "sensitivity": Rate(_ACS_POS, deps=("missed_acs",)),
    "missed_acs": Count(total=_ACS_POS, deps=("sensitivity",)),
    "stays": Count(qid=("stays", "{D}", "{split}")),
    "acs_positives": Count(total="stays", qid=("pos_acs", "{D}", "{split}"))})

E5_STRATA = TableSchema("E5_propensity_strata", {
    "evaluator": Key(), "recommender": Key(), "propensity_quintile": Key(),
    "ndcg": Stat("n"),
    "n": Count(qid=("e5_n", "{D}", "{split}", "{evaluator}", "{propensity_quintile}"))})

E5_SHIFT = TableSchema("E5_result_shift", {
    "lambda": Meta("result-shift parameter from the config"),
    "n": Count(qid=("e5_shift_n", "{D}", "{split}"))},
    patterns={r"top\d+_overlap_vs_0": Rate("n"), r"ndcg_[a-z]+": Stat(STAYS)})

E6_CONC = TableSchema("E6_concordance", {
    "recommender": Key(),
    "hits": Count(total="slots", per_stay=TOPK, qid=("e6_hits", "{D}", "{split}", "{recommender}")),
    "slots": Count(per_stay=TOPK),
    "performed_available": Count(per_stay=TOPK, qid=("e6_perf_avail", "{D}", "{split}"))},
    patterns={r"precision@\d+": Rate("slots", per_stay=TOPK, qid=("e6_hits", "{D}", "{split}", "{recommender}")),
              r"recall@\d+": Rate("performed_available", per_stay=TOPK,
                                  qid=("e6_hits", "{D}", "{split}", "{recommender}"))})

E6_FREQ = TableSchema("E6_recommendation_frequency", {
    "recommender": Key(), "action": Key(),
    "top1_frac": Rate("n_top1"),
    "in_topK_frac": Rate("stays|ctx:stays"),
    "stays": Count(qid=("stays", "{D}", "{split}")),
    "n_top1": Count(qid=("e6_n_top1", "{D}", "{split}", "{recommender}"))})

E6_EIG = TableSchema("E6_eig_by_action", {
    "action": Key(),
    "mean_eig_craft": Stat("available_frac*ctx:stays"), "mean_eig_gbm": Stat("available_frac*ctx:stays"),
    "mean_gap_craft": Stat("available_frac*ctx:stays"), "mean_gap_gbm": Stat("available_frac*ctx:stays"),
    "available_frac": Rate(STAYS), "performed_frac": Rate(STAYS)})

E0_BELIEF = TableSchema("E0_belief_quality", {
    "evaluator": Key(),
    **{c: Stat(STAYS) for c in ("ce_state", "ce_all_performed", "entropy_state", "ce_state_minus_prevalence",
                                  "mean_eig", "min_action_mean_eig")}})

_VALID = "validity*explanations"
E7_SUMMARY = TableSchema("E7_cf_summary", {
    "method": Key(),
    "explanations": Count(per_stay=TOPK, qid=("cf_explanations", "{D}")),
    "validity": Rate("explanations", per_stay=TOPK, qid=("cf_valid", "{D}", "{method}")),
    "seconds_mean": Stat("explanations"),
    "edits_mean": When("method", _not_nn, Rate(_VALID, lo=1.0, hi=MAX_EDITS, per_stay=TOPK), Stat(_VALID)),
    "edits_median": Stat(_VALID),
    "stability_mean": Rate(_VALID, per_stay=TOPK),
    "plausibility_ratio_mean": Stat(_VALID),
    "normalize_share": Rate(_VALID, per_stay=TOPK)})

_VALID_A = "validity*n"
E7_BY_ACTION = TableSchema("E7_cf_by_action", {
    "method": Key(), "action": Key(),
    "n": Count(qid=("cf_n", "{D}", "{action}")),
    "validity": Rate("n", qid=("cf_valid_action", "{D}", "{method}", "{action}")),
    "edits_mean": When("method", _not_nn, Rate(_VALID_A, lo=1.0, hi=MAX_EDITS), Stat(_VALID_A)),
    "stability_mean": Rate(_VALID_A)})

E7_EDITS = TableSchema("E7_cf_edit_features", {
    "action": Key(), "feature": Key(), "edit": Key(),
    "count": Count()})

# ---------------------------------------------------------------- v4.3 extra analyses (scripts/09_extra.py)
def _x1(qtag):
    return TableSchema("X1_ranking", {
        "evaluator": Key(), "metric": Key(), "recommender": Key(),
        "n": Count(qid=(qtag, "{D}", "{split}", "{evaluator}", "{metric}")),
        "mean": When("metric", _is_hit, Rate("n", deps=_CI1), Stat("n", deps=_CI1)),
        "lo": Stat("n"), "hi": Stat("n"),
        "craft_minus_this": Stat("n"), "diff_lo": Stat("n"), "diff_hi": Stat("n")})


X1_ALL = _x1("e1_n")                 # same performed-test candidates as E1 -> the same n as E1 (linked)
X1_NOCKMB = _x1("x1_nockmb_n")       # CK-MB removed from the action set

X2_STATS = TableSchema("X2_curve_stats", {
    "evaluator": Key(), "metric": Key(), "ref": Key(), "recommender": Key(),
    **{c: Stat(STAYS) for c in ("mean", "lo", "hi", "this_minus_ref", "diff_lo", "diff_hi")}})

X2_AUROC = TableSchema("X2_auroc", {
    "evaluator": Key(), "metric": Key(), "step": Key(), "ref": Key(), "recommender": Key(),
    **{c: Stat(STAYS, need=_AUC_NEED) for c in ("mean", "lo", "hi", "this_minus_ref", "diff_lo", "diff_hi")}})

# Rule-out at a fixed sensitivity: the number of missed ACS is floor((1 - target) x positives), a function of
# the released positives and a config constant, so it carries no information beyond them and is not exported.
_X3_DEPS = ("lo", "hi", "this_minus_clinician", "diff_lo", "diff_hi")
X3 = TableSchema("X3_rule_out", {
    "recommender": Key(), "step": Key(),
    "sensitivity_target": Meta("rule-out sensitivity from the config (extra.rule_out_sensitivity)"),
    "ruled_out_frac": Rate("stays|ctx:stays", deps=_X3_DEPS),
    **{c: Stat(STAYS, need=_AUC_NEED) for c in _X3_DEPS},
    "stays": Count(qid=("stays", "{D}", "{split}")),
    "acs_positives": Count(total="stays", qid=("pos_acs", "{D}", "{split}"))})

X5 = TableSchema("X5_seed_stability", {
    "comparison": Key(), "mc_samples": Meta("number of Monte-Carlo samples (config)"),
    "n": Count(qid=("e5_shift_n", "{D}", "{split}"))},
    patterns={r"top\d+_overlap": Rate("n")})

X7_PAIRED = TableSchema("X7_cf_paired", {
    "method": Key(), "ref": Key(), "metric": Key(),
    "explanations": Count(per_stay=TOPK, qid=("cf_explanations", "{D}")),
    "ref_minus_this": Stat("explanations"), "diff_lo": Stat("explanations"), "diff_hi": Stat("explanations")})

# Banded stability: lost slots are rounded UP to a multiple of 2 x min_cell before release, so a band never
# pins a number of lost slots in 1..min_cell-1 (a band starting at 1 discloses no more than a suppressed cell).
X7_BAND = TableSchema("X7_cf_stability_band", {
    "method": Key(),
    "explanations": Count(per_stay=TOPK, qid=("cf_explanations", "{D}")),
    "stability_band_lo": Stat("explanations"), "stability_band_hi": Stat("explanations")})

CSV_SCHEMAS = [
    (r"tables/lab_items_check\.csv", LAB_ITEMS),
    (r"tables/targets\.csv", TARGETS),
    (r"tables/actions_(?P<D>[^/]+)\.csv", ACTIONS),
    (r"tables/graph_summary\.csv", GRAPH),
    (r"tables/concept_features\.csv", FEATURES),
    (r"tables/propensity_(?P<D>[^/]+)\.csv", PROPENSITY),
    (r"eval/(?P<D>[^/]+)/(?P<split>[^/]+)/E0_belief_quality\.csv", E0_BELIEF),
    (r"eval/(?P<D>[^/]+)/(?P<split>[^/]+)/E1_ranking\.csv", E1),
    (r"eval/(?P<D>[^/]+)/(?P<split>[^/]+)/E2_curves\.csv", E2_CURVES),
    (r"eval/(?P<D>[^/]+)/(?P<split>[^/]+)/E2_curve_stats\.csv", E2_STATS),
    (r"eval/(?P<D>[^/]+)/(?P<split>[^/]+)/E3_rule_out\.csv", E3),
    (r"eval/(?P<D>[^/]+)/(?P<split>[^/]+)/E5_propensity_strata\.csv", E5_STRATA),
    (r"eval/(?P<D>[^/]+)/(?P<split>[^/]+)/E5_result_shift\.csv", E5_SHIFT),
    (r"eval/(?P<D>[^/]+)/(?P<split>[^/]+)/E6_concordance\.csv", E6_CONC),
    (r"eval/(?P<D>[^/]+)/(?P<split>[^/]+)/E6_recommendation_frequency\.csv", E6_FREQ),
    (r"eval/(?P<D>[^/]+)/(?P<split>[^/]+)/E6_eig_by_action\.csv", E6_EIG),
    (r"cf/(?P<D>[^/]+)/E7_cf_summary\.csv", E7_SUMMARY),
    (r"cf/(?P<D>[^/]+)/E7_cf_by_action\.csv", E7_BY_ACTION),
    (r"cf/(?P<D>[^/]+)/E7_cf_edit_features\.csv", E7_EDITS),
    (r"extra/(?P<D>[^/]+)/(?P<split>[^/]+)/X1_ranking\.csv", X1_ALL),
    (r"extra/(?P<D>[^/]+)/(?P<split>[^/]+)/X1_ranking_nockmb\.csv", X1_NOCKMB),
    (r"extra/(?P<D>[^/]+)/(?P<split>[^/]+)/X2_curve_stats(_nockmb)?\.csv", X2_STATS),
    (r"extra/(?P<D>[^/]+)/(?P<split>[^/]+)/X2_auroc(_nockmb)?\.csv", X2_AUROC),
    (r"extra/(?P<D>[^/]+)/(?P<split>[^/]+)/X3_rule_out(_nockmb)?\.csv", X3),
    (r"extra/(?P<D>[^/]+)/(?P<split>[^/]+)/X5_seed_stability\.csv", X5),
    (r"cf/(?P<D>[^/]+)/X7_cf_paired\.csv", X7_PAIRED),
    (r"cf/(?P<D>[^/]+)/X7_cf_stability_band\.csv", X7_BAND),
]


# ============================================================================ JSON files
def _records(df: pd.DataFrame, cols, count_cols=()) -> list[dict]:
    out = []
    for _, row in df.iterrows():
        rec = {}
        for c in cols:
            v = row[c]
            if isinstance(v, str):
                rec[c] = v
            else:
                f = _float(v)
                rec[c] = None if f is None else (int(f) if c in count_cols and f.is_integer() else f)
        out.append(rec)
    return out


class JsonAdapter:
    """A JSON file as one or more tables, plus metadata leaves that are validated by type."""
    name = "json"

    def problems(self, obj) -> list[str]:
        raise NotImplementedError

    def tables(self, obj) -> dict:
        raise NotImplementedError

    def rebuild(self, obj, released: dict):
        raise NotImplementedError


CHECK_SPLITS = TableSchema("check_splits", {
    "split": Key(),
    "stays": Count(qid=("cohort_split", "{split}")),
    "acs": Count(total="stays", qid=("cohort_acs", "{split}"))})


class CheckJson(JsonAdapter):
    name = "check"

    def problems(self, obj):
        p = []
        if not isinstance(obj, dict) or set(obj) - {"missing", "splits"}:
            return ["unexpected keys"]
        if not all(isinstance(x, str) for x in obj.get("missing", [])):
            p.append("'missing' must be a list of path strings")
        for rec in obj.get("splits", []):
            if not isinstance(rec, dict) or set(rec) - {"split", "stays", "acs"}:
                p.append("unexpected keys in 'splits'")
        return p

    def tables(self, obj):
        return {"splits": (pd.DataFrame(obj.get("splits", []), columns=["split", "stays", "acs"]), CHECK_SPLITS)}

    def rebuild(self, obj, released):
        out = copy.deepcopy(obj)
        out["splits"] = _records(released["splits"], ["split", "stays", "acs"], {"stays", "acs"})
        return out


RUN_SUMMARY = TableSchema("run_summary", {
    "key": Key(), "D": Key(), "split": Key(),
    "stays": Count(qid=("stays", "{D}", "{split}")),
    "ranked_stays": Count(total="stays")},
    patterns={r"positives\.[A-Za-z0-9_]+": Count(total="stays")})


class SummaryJson(JsonAdapter):
    """eval/summary.json: {"T0/val": {"stays": .., "ranked_stays": .., "positives": {target: ..}}}"""
    name = "summary"

    def problems(self, obj):
        if not isinstance(obj, dict):
            return ["not an object"]
        p = []
        for k, v in obj.items():
            if not re.fullmatch(r"[^/]+/[^/]+", str(k)) or not isinstance(v, dict):
                p.append("unexpected key")
            elif set(v) - {"stays", "ranked_stays", "positives"}:
                p.append("unexpected keys in a run entry")
            elif "positives" in v and not isinstance(v["positives"], dict):
                p.append("'positives' must be an object")
        return p

    def tables(self, obj):
        rows = []
        for k, v in obj.items():
            D, s = k.split("/", 1)
            row = {"key": k, "D": D, "split": s, "stays": v.get("stays"), "ranked_stays": v.get("ranked_stays")}
            for t, n in (v.get("positives") or {}).items():
                row[f"positives.{t}"] = n
            rows.append(row)
        return {"runs": (pd.DataFrame(rows), RUN_SUMMARY)}

    def rebuild(self, obj, released):
        df = released["runs"]
        out = {}
        for rec in _records(df, list(df.columns), set(df.columns)):
            e = {"stays": rec["stays"], "ranked_stays": rec["ranked_stays"]}
            pos = {c.split(".", 1)[1]: rec[c] for c in df.columns if c.startswith("positives.")}
            if pos:
                e["positives"] = pos
            out[rec["key"]] = e
        return out


ACTION_CONST = TableSchema("action_constants", {
    "action": Key(),
    "turnaround_median_h": Stat("train_performed_n"),
    "train_perform_rate": Rate("train_available_n", qid=("train_performed", "{D}", "{action}")),
    "train_available_n": Count(qid=("train_available", "{D}", "{action}")),
    "train_performed_n": Count(total="train_available_n", qid=("train_performed", "{D}", "{action}"))})


class ActionConstantsJson(JsonAdapter):
    name = "action_constants"
    LISTS = ["turnaround_median_h", "train_perform_rate", "train_available_n", "train_performed_n"]
    META = {"actions", "targets", "objective_weights"}

    def problems(self, obj):
        if not isinstance(obj, dict) or set(obj) - set(self.LISTS) - self.META:
            return ["unexpected keys"]
        n = len(obj.get("actions", []))
        p = []
        if not all(isinstance(x, str) for x in obj.get("actions", []) + obj.get("targets", [])):
            p.append("'actions'/'targets' must be lists of names")
        if not all(isinstance(x, (int, float)) for x in obj.get("objective_weights", [])):
            p.append("'objective_weights' must be numbers (config)")
        for k in self.LISTS:
            if k in obj and len(obj[k]) != n:
                p.append(f"'{k}' does not align with 'actions'")
        return p

    def tables(self, obj):
        df = pd.DataFrame({"action": obj.get("actions", [])})
        for k in self.LISTS:
            if k in obj:
                df[k] = obj[k]
        return {"actions": (df, ACTION_CONST)}

    def rebuild(self, obj, released):
        out = copy.deepcopy(obj)
        df = released["actions"]
        recs = _records(df, list(df.columns), {"train_available_n", "train_performed_n"})
        for k in self.LISTS:
            if k in df.columns:
                out[k] = [r[k] for r in recs]
        return out


TRAINING = TableSchema("craft_training", {
    "model": Key(),
    "val_loss": Meta("best validation loss of a trained model (one number over the whole validation split)")})


class TrainingJson(JsonAdapter):
    name = "craft_training"

    def problems(self, obj):
        if not isinstance(obj, dict) or not all(isinstance(v, (int, float)) for v in obj.values()):
            return ["expected {model: loss}"]
        return []

    def tables(self, obj):
        return {"models": (pd.DataFrame({"model": list(obj), "val_loss": list(obj.values())}), TRAINING)}

    def rebuild(self, obj, released):
        df = released["models"]
        return {r["model"]: r["val_loss"] for r in _records(df, ["model", "val_loss"])}


JSON_SCHEMAS = [
    (r"check\.json", CheckJson()),
    (r"eval/summary\.json", SummaryJson()),
    (r"eval/(?P<D>[^/]+)/action_constants\.json", ActionConstantsJson()),
    (r"craft_training_\d+\.json", TrainingJson()),
]


def match(relpath: str, schemas):
    for pat, sch in schemas:
        m = re.fullmatch(pat, relpath)
        if m:
            return sch, {k: v for k, v in m.groupdict().items() if v is not None}
    return None, None


# ============================================================================ context
def build_context(eng) -> dict:
    """(D, split) -> {stays, ranked_stays, positives.<t>, min_class}; HIDDEN where suppressed (audit)."""
    ctx: dict = {}
    t = eng.tables.get("eval/summary.json#runs")
    if t is None:
        return ctx
    for r in range(len(t.df)):
        D, s = str(t.df.at[r, "D"]), str(t.df.at[r, "split"])
        d = {c: eng.value(t, r, c) for c in t.df.columns if c not in ("key", "D", "split")}
        pos = [c for c in d if c.startswith("positives.")]
        st = d.get("stays")
        if pos and _float(st) is not None and all(_float(d[c]) is not None for c in pos):
            d["min_class"] = min(min(d[c], st - d[c]) for c in pos)
        ctx[(D, s)] = d
    return ctx


# ============================================================================ relations
def _tables(eng, pattern):
    for tid, t in eng.tables.items():
        if re.fullmatch(pattern, tid):
            yield tid, t


def _member(eng, tid, r, c, per_stay=1):
    v, comp = eng.carried(tid, r, c)
    return Member([(tid, r, c)], v, comp, per_stay)


def rel_e7(eng):
    groups = []
    for tid, t in _tables(eng, r"cf/[^/]+/E7_cf_by_action\.csv"):
        D = t.vars["D"]
        sid = f"cf/{D}/E7_cf_summary.csv"
        s = eng.tables.get(sid)
        for method in t.df["method"].unique():
            rows = [r for r in range(len(t.df)) if t.df.at[r, "method"] == method]
            srow = [r for r in range(len(s.df)) if s.df.at[r, "method"] == method] if s is not None else []
            tot_n = [(sid, srow[0], "explanations")] if srow else []
            tot_v = [(sid, srow[0], "validity")] if srow else []
            tn, _ = eng.carried(sid, srow[0], "explanations") if srow else (None, None)
            tv, tc = eng.carried(sid, srow[0], "validity") if srow else (None, None)
            groups.append(Group(f"{tid} n by action ({method})", [_member(eng, tid, r, "n") for r in rows],
                                tot_n, assumed_known=not srow, total_value=tn))
            if "validity" in t.df.columns:
                groups.append(Group(f"{tid} valid explanations by action ({method})",
                                    [_member(eng, tid, r, "validity") for r in rows], tot_v,
                                    assumed_known=not srow, total_value=tv, total_comp=tc))
        # edit features: released rows + hidden remainder = all CRAFT-beam edits of the action
        eid = f"cf/{D}/E7_cf_edit_features.csv"
        e = eng.tables.get(eid)
        if e is None or "count" not in e.df.columns:
            continue
        me = eng.per_stay(MAX_EDITS)
        for r in [r for r in range(len(t.df)) if t.df.at[r, "method"] == "craft_beam"]:
            a = t.df.at[r, "action"]
            erows = [x for x in range(len(e.df)) if e.df.at[x, "action"] == a]
            vals = [eng.value(t, r, c) for c in ("edits_mean", "validity", "n")]
            total = None
            if all(_float(v) is not None for v in vals):
                total = round(vals[0] * vals[1] * vals[2])
            members = [_member(eng, eid, x, "count") for x in erows]
            if total is not None and all(_float(m.value) is not None for m in members):
                rest = total - sum(m.value for m in members)
            else:
                rest = None
            if eng.mode == "sanitize" and total is None:
                rest = 0.0      # no valid CRAFT-beam explanation of this action -> no edits at all
            members.append(Member([], rest, None, me))
            groups.append(Group(f"{eid} edits of {a}", members, [], assumed_known=True, total_value=total))
    return groups


def rel_e5(eng):
    groups = []
    for tid, t in _tables(eng, r"eval/[^/]+/[^/]+/E5_propensity_strata\.csv"):
        D, s = t.vars["D"], t.vars["split"]
        e1 = eng.tables.get(f"eval/{D}/{s}/E1_ranking.csv")
        K = eng.cfgval("eval.top_k")
        for ev in t.df["evaluator"].unique():
            members, seen = [], set()
            for r in range(len(t.df)):
                if t.df.at[r, "evaluator"] != ev:
                    continue
                q = t.df.at[r, "propensity_quintile"]
                if q in seen:
                    continue
                seen.add(q)
                cells = eng.cells_of(("e5_n", D, s, ev, q))
                v, _ = eng.carried(tid, r, "n")
                members.append(Member(cells, v))
            tot = eng.cells_of(("e1_n", D, s, ev, f"ndcg@{K}")) if e1 is not None else []
            tv = None
            if tot:
                tv, _ = eng.carried(*tot[0])
            groups.append(Group(f"{tid} n by quintile ({ev})", members, tot, assumed_known=not tot, total_value=tv))
    return groups


def rel_e6(eng):
    groups = []
    for tid, t in _tables(eng, r"eval/[^/]+/[^/]+/E6_recommendation_frequency\.csv"):
        for rec in t.df["recommender"].unique():
            if rec == "observed_ordering":
                continue        # multi-label: performed tests do not add up to a known total
            rows = [r for r in range(len(t.df)) if t.df.at[r, "recommender"] == rec]
            for col in ("in_topK_frac", "top1_frac"):
                if col in t.df.columns:
                    groups.append(Group(f"{tid} {col} by action ({rec})",
                                        [_member(eng, tid, r, col) for r in rows], [], assumed_known=True))
    return groups


def rel_graph(eng):
    groups = []
    for tid, t in _tables(eng, r"tables/graph_summary\.csv"):
        types = [c for c in t.df.columns if re.fullmatch(r"edges_[a-z]+", c) and c != "edges_visit_concept"]
        m = eng.per_stay(MAX_TOK)
        for r in range(len(t.df)):
            tv, _ = eng.carried(tid, r, "edges_visit_concept") if "edges_visit_concept" in t.df.columns else (None, None)
            groups.append(Group(f"{tid} edges by type (row {r + 1})", [_member(eng, tid, r, c, m) for c in types],
                                [(tid, r, "edges_visit_concept")] if "edges_visit_concept" in t.df.columns else [],
                                assumed_known=False, total_value=tv))
    return groups


def rel_splits(eng):
    """Counts over splits add up to cohort totals, which are public (treated as known)."""
    groups = []
    for tid, t in _tables(eng, r"tables/targets\.csv"):
        for tg in t.df["target"].unique():
            rows = [r for r in range(len(t.df)) if t.df.at[r, "target"] == tg]
            groups.append(Group(f"{tid} positives by split ({tg})", [_member(eng, tid, r, "positives") for r in rows],
                                [], assumed_known=True))
        first = t.df["target"].iloc[0] if len(t.df) else None
        rows = [r for r in range(len(t.df)) if t.df.at[r, "target"] == first]
        groups.append(Group(f"{tid} stays by split", [_member(eng, tid, r, "n") for r in rows], [], assumed_known=True))
    t = eng.tables.get("check.json#splits")
    if t is not None:
        for c in ("stays", "acs"):
            groups.append(Group(f"check.json {c} by split", [_member(eng, "check.json#splits", r, c)
                                                             for r in range(len(t.df))], [], assumed_known=True))
    t = eng.tables.get("eval/summary.json#runs")
    if t is not None:
        for D in t.df["D"].unique():
            rows = [r for r in range(len(t.df)) if t.df.at[r, "D"] == D]
            groups.append(Group(f"eval/summary.json stays by split ({D})",
                                [_member(eng, "eval/summary.json#runs", r, "stays") for r in rows], [],
                                assumed_known=True))
    return groups


RELATIONS = [rel_e7, rel_e5, rel_e6, rel_graph, rel_splits]


# ============================================================================ custom rules
def custom_e1_reference(eng) -> bool:
    """E1 paired differences: this = CRAFT - (CRAFT - this). If the CRAFT row's mean is suppressed, every
    released difference of its (evaluator, metric) group would let it be recovered."""
    changed = False
    for tid, t in _tables(eng, r"(eval/[^/]+/[^/]+/E1_ranking|extra/[^/]+/[^/]+/X1_ranking(_nockmb)?)\.csv"):
        for (ev, met), g in t.df.groupby(["evaluator", "metric"]).groups.items():
            ref = [r for r in g if t.df.at[r, "recommender"] == "craft_eig"]
            if ref and eng.masked(t, ref[0], "mean"):
                cells = [(tid, r, c) for r in g for c in ("craft_minus_this", "diff_lo", "diff_hi")
                         if c in t.df.columns]
                changed |= eng.enforce(cells, "paired difference to a suppressed CRAFT mean")
    return changed


CUSTOMS = [custom_e1_reference]

# Which released tables each figure is drawn from (relative to the export root; {D} / {split} filled in).
FIGURE_SOURCES = {
    "F1_acquisition": ["eval/{D}/{split}/E2_curves.csv"],
    "F2_ranking": ["eval/{D}/{split}/E1_ranking.csv"],
    "F3_frequency": ["eval/{D}/{split}/E6_recommendation_frequency.csv"],
    "F4_propensity": ["eval/{D}/{split}/E5_propensity_strata.csv"],
    "F5_counterfactual": ["cf/{D}/E7_cf_summary.csv"],
}
