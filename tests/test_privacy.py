"""Regression tests for the privacy-safe exporter (synthetic aggregate fixtures only; no real data).

Run:  python -m pytest -q tests/test_privacy.py
The end-to-end E7 test runs scripts/08_report.py of the package in $CRAFTMED_PACKAGE_ROOT (default: this
package). Pointing it at the v2 package shows that v2 releases the E7 `explanations x validity` disclosure.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
PKG = HERE.parent
sys.path.insert(0, str(PKG))
sys.path.insert(0, str(HERE))

from craftmed import export_schema as XS  # noqa: E402
from craftmed.common import load_config  # noqa: E402
from craftmed.privacy import SUPPRESSED, Table, released_frame  # noqa: E402
from craftmed.report import audit_export, engine, export_results, sha256  # noqa: E402
from fixtures_results import E7_N, E7_VALID, write_fixture  # noqa: E402

K = 10
CONFIG = PKG / "configs" / "craftmed.yaml"


def cfg_(**sets):
    return load_config(sets=[f"{k}={v}" for k, v in sets.items()])


# ----------------------------------------------------------------------------- helpers
def sanitize(tables: dict, cfg=None):
    """{relpath: DataFrame} -> ({relpath: released DataFrame}, engine)."""
    cfg = cfg or cfg_()
    tt = {}
    for rel, df in tables.items():
        schema, pv = XS.match(rel, XS.CSV_SCHEMAS)
        tt[rel] = Table(rel, schema, pv, df)
    eng = engine(tt, cfg, "sanitize")
    return {rel: released_frame(t) for rel, t in tt.items()}, eng


def audit_tables(tables: dict, cfg=None):
    cfg = cfg or cfg_()
    tt = {}
    for rel, df in tables.items():
        schema, pv = XS.match(rel, XS.CSV_SCHEMAS)
        tt[rel] = Table(rel, schema, pv, df)
    return engine(tt, cfg, "audit").violations


def num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def is_small(x, k=K):
    return x is not None and 1 <= round(x) <= k - 1


def e7_disclosures(ex: Path, k=K) -> list[str]:
    """Independent attacker: counts in 1..k-1 rebuilt from the released E7 tables (unit: explanations)."""
    out = []
    s = pd.read_csv(ex / "cf/T0/E7_cf_summary.csv", dtype=str)
    for _, r in s.iterrows():
        n, v = num(r["explanations"]), num(r["validity"])
        if n is not None and v is not None:
            valid = n * v
            if is_small(valid, k) or is_small(n - valid, k):
                out.append(f"summary {r['method']}: explanations x validity = {valid:g} valid, {n - valid:g} invalid")
    b = pd.read_csv(ex / "cf/T0/E7_cf_by_action.csv", dtype=str)
    for _, r in b.iterrows():
        n, v = num(r["n"]), num(r["validity"])
        if is_small(n, k):
            out.append(f"by_action {r['method']} {r['action']}: n = {n:g}")
        if n is not None and v is not None and (is_small(n * v, k) or is_small(n - n * v, k)):
            out.append(f"by_action {r['method']} {r['action']}: n x validity = {n * v:g}")
    # subtraction: summary total minus the released actions
    for m, g in b.groupby("method"):
        srow = s[s["method"] == m].iloc[0]
        tn, tv = num(srow["explanations"]), num(srow["validity"])
        ns = [num(x) for x in g["n"]]
        if tn is not None and sum(x is None for x in ns) == 1:
            out.append(f"{m}: one hidden n recoverable as {tn - sum(x for x in ns if x is not None):g}")
        vs = [num(a) * num(b_) if num(a) is not None and num(b_) is not None else None
              for a, b_ in zip(g["validity"], g["n"])]
        if tn is not None and tv is not None and sum(x is None for x in vs) == 1:
            out.append(f"{m}: one hidden valid count recoverable as {tn * tv - sum(x for x in vs if x is not None):g}")
    return out


def run_08(root: Path, package_root: Path, tag="fx"):
    cmd = [sys.executable, str(package_root / "scripts/08_report.py"), "--set", f"paths.root={root}",
           "--set", f"project.run_tag={tag}"]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(root))
    exports = sorted((root / "CRAFT-Med/outputs/export" / tag).glob("CRAFTMed_Results_*"))
    dirs = [d for d in exports if d.is_dir()]
    return p, (dirs[-1] if dirs else None), [z for z in exports if z.suffix == ".zip"]


@pytest.fixture()
def fx(tmp_path):
    res = tmp_path / "CRAFT-Med/outputs/results/fx"
    write_fixture(res)
    return tmp_path, res


def do_export(res: Path, tmp: Path, cfg=None):
    cfg = cfg or cfg_(**{"project.run_tag": "fx"})
    return export_results(res, tmp / "export", cfg, CONFIG)


# ============================================================================= E7 (the smoke2 finding)
def test_e7_explanations_x_validity_end_to_end(fx):
    """Known E7-style case: every `explanations` >= 10 but explanations x validity reveals 3 invalid
    CRAFT-beam and 6 valid random explanations. Fails on v2 (released, audit PASSED); passes on v3."""
    root, res = fx
    pkg = Path(os.environ.get("CRAFTMED_PACKAGE_ROOT", PKG))
    p, ex, zips = run_08(root, pkg)
    assert p.returncode == 0, p.stdout + p.stderr
    assert zips, "no zip written"
    assert "PASSED" in (ex / "PRIVACY_AUDIT.txt").read_text()
    found = e7_disclosures(ex)
    assert not found, "released E7 tables reveal small counts:\n" + "\n".join(found)
    # not a blanket suppression: safe cells are still released
    s = pd.read_csv(ex / "cf/T0/E7_cf_summary.csv", dtype=str).set_index("method")
    assert s.loc["greedy_saliency", "validity"] == "0.5" and s.loc["craft_beam", "explanations"] == "60"


def test_e7_disclosure_case_is_present_in_raw_fixture(fx):
    """Guards the test above: the raw fixture does contain the disclosure."""
    _, res = fx
    s = pd.read_csv(res / "cf/T0/E7_cf_summary.csv").set_index("method")
    invalid = s.loc["craft_beam", "explanations"] * (1 - s.loc["craft_beam", "validity"])
    assert round(invalid) == 3 and s["explanations"].min() >= K


def test_e7_summary_rate_rules():
    cfg = cfg_()
    df = pd.DataFrame({"method": ["a", "b", "c", "d"], "explanations": [600, 600, 600, 600],
                       "validity": [597 / 600, 0.5, 6 / 600, 570 / 600]})
    out, _ = sanitize({"cf/T0/E7_cf_summary.csv": df}, cfg)
    v = out["cf/T0/E7_cf_summary.csv"].set_index("method")["validity"]
    assert v["a"] == SUPPRESSED          # 3 invalid
    assert v["c"] == SUPPRESSED          # 6 valid
    assert v["b"] == 0.5                 # 300 / 300
    assert v["d"] == 570 / 600           # 30 invalid = 10 stays x top-3 (at the threshold)


def test_e7_explanations_are_counted_in_stays():
    """explanations count (stay, test) pairs: 20 pairs may come from 7 stays (top-3) -> small."""
    out, _ = sanitize({"cf/T0/E7_cf_summary.csv": pd.DataFrame(
        {"method": ["a"], "explanations": [20], "validity": [0.5]})})
    r = out["cf/T0/E7_cf_summary.csv"].iloc[0]
    assert r["explanations"] == SUPPRESSED and r["validity"] == SUPPRESSED


def test_e7_bounded_means_over_valid_explanations():
    """edits_mean in [1, max_edits] over valid explanations: (mean-1)/(max-1) x valid may be few stays."""
    cfg = cfg_(**{"cf.max_edits": 2})
    df = pd.DataFrame({"method": ["craft_beam", "greedy_saliency"], "action": ["TROP", "TROP"], "n": [40, 40],
                       "validity": [1.0, 1.0], "edits_mean": [1 + 3 / 40, 1.5], "stability_mean": [1.0, 0.5]})
    out, _ = sanitize({"cf/T0/E7_cf_by_action.csv": df}, cfg)
    r = out["cf/T0/E7_cf_by_action.csv"]
    assert r.loc[0, "edits_mean"] == SUPPRESSED      # 3 explanations with 2 edits
    assert r.loc[1, "edits_mean"] == 1.5             # 20 / 20


# ============================================================================= numerators / denominators
def test_small_numerator_and_complement_and_threshold():
    df = pd.DataFrame({"split": ["a", "b", "c", "d", "e", "f"], "target": ["y"] * 6,
                       "n": [200, 200, 200, 200, 200, 200], "positives": [9, 10, 0, 191, 190, 200],
                       "prevalence": [9 / 200, 10 / 200, 0.0, 191 / 200, 190 / 200, 1.0]})
    out, _ = sanitize({"tables/targets.csv": df})
    r = out["tables/targets.csv"].set_index("split")
    assert r.loc["a", "positives"] == SUPPRESSED and r.loc["a", "prevalence"] == SUPPRESSED      # 9
    assert r.loc["d", "positives"] == SUPPRESSED and r.loc["d", "prevalence"] == SUPPRESSED      # complement 9
    assert r.loc["b", "positives"] == 10 and r.loc["e", "positives"] == 190                    # at threshold
    assert r.loc["c", "positives"] == 0 and r.loc["c", "prevalence"] == 0.0                     # valid zero
    assert r.loc["f", "positives"] == 200                                                       # complement 0


def test_small_denominator_blanks_every_metric_of_the_row():
    df = pd.DataFrame({"method": ["craft_beam"] * 2, "action": ["TROP", "LIPASE"], "n": [30, 9],
                       "validity": [0.5, 1.0], "edits_mean": [1.0, 1.0], "stability_mean": [1.0, 1.0]})
    out, _ = sanitize({"cf/T0/E7_cf_by_action.csv": df})
    r = out["cf/T0/E7_cf_by_action.csv"].set_index("action").loc["LIPASE"]
    assert all(r[c] == SUPPRESSED for c in ("n", "validity", "edits_mean", "stability_mean"))


def test_rate_without_denominator_fails_closed():
    """v2 tables (e.g. smoke2) have no hits/slots columns: precision/recall cannot be checked -> suppressed."""
    df = pd.DataFrame({"recommender": ["craft_eig"], "precision@3": [0.5], "recall@3": [0.4]})
    out, _ = sanitize({"eval/T0/test/E6_concordance.csv": df})
    r = out["eval/T0/test/E6_concordance.csv"].iloc[0]
    assert r["precision@3"] == SUPPRESSED and r["recall@3"] == SUPPRESSED


def _run_summary(stays=200, acs=25):
    df = pd.DataFrame({"key": ["T0/test"], "D": ["T0"], "split": ["test"], "stays": [stays], "ranked_stays": [150],
                       "positives.acs": [acs], "positives.heart_failure": [20]})
    return Table("eval/summary.json#runs", XS.RUN_SUMMARY, {}, df)


def test_bounded_mean_of_acquired_tests_uses_context_denominator():
    df = pd.DataFrame({"recommender": ["r"] * 2, "evaluator": ["neutral"] * 2, "step": [1, 1],
                       "mean_ce": [1.0, 1.0], "mean_entropy": [1.0, 1.0], "mean_n_acquired": [194 / 200, 0.5],
                       "mean_cum_turnaround_h": [1.0, 1.0], "acs_auroc": [0.8, 0.8], "acs_auprc": [0.4, 0.4],
                       "macro_auroc": [0.7, 0.7]})
    rel = "eval/T0/test/E2_curves.csv"
    schema, pv = XS.match(rel, XS.CSV_SCHEMAS)
    tt = {rel: Table(rel, schema, pv, df), "eval/summary.json#runs": _run_summary()}
    engine(tt, cfg_(), "sanitize")
    r = released_frame(tt[rel])
    assert r.loc[0, "mean_n_acquired"] == SUPPRESSED      # 6 stays without any performed test
    assert r.loc[1, "mean_n_acquired"] == 0.5 and r.loc[0, "mean_ce"] == 1.0 and r.loc[0, "acs_auroc"] == 0.8
    # AUROC needs both classes >= 10
    tt = {rel: Table(rel, schema, pv, df), "eval/summary.json#runs": _run_summary(acs=8)}
    engine(tt, cfg_(), "sanitize")
    assert (released_frame(tt[rel])["acs_auroc"] == SUPPRESSED).all()
    # without eval/summary.json the denominators are unknown -> fail closed
    out, _ = sanitize({rel: df})
    assert (out[rel]["mean_ce"] == SUPPRESSED).all()


# ============================================================================= complementary suppression
def _e7_tables():
    rows = []
    for m, valid in E7_VALID.items():
        for a, v in zip(E7_N, valid):
            rows.append({"method": m, "action": a, "n": E7_N[a], "validity": v / E7_N[a],
                         "edits_mean": 1.0 if v else float("nan"), "stability_mean": 1.0 if v else float("nan")})
    summ = pd.DataFrame({"method": list(E7_VALID), "explanations": 60,
                         "validity": [sum(v) / 60 for v in E7_VALID.values()]})
    return {"cf/T0/E7_cf_by_action.csv": pd.DataFrame(rows), "cf/T0/E7_cf_summary.csv": summ}


def test_complementary_suppression_by_action():
    out, _ = sanitize(_e7_tables())
    b = out["cf/T0/E7_cf_by_action.csv"]
    for m, g in b.groupby("method"):
        hidden_n = (g["n"] == SUPPRESSED).sum()
        assert hidden_n != 1, f"{m}: a single hidden n is recoverable from the total"
        hid = g[g["n"] == SUPPRESSED]["action"]
        assert sum(E7_N[a] for a in hid) == 0 or sum(E7_N[a] for a in hid) >= K
        hidden_v = (g["validity"] == SUPPRESSED).sum()
        assert hidden_v != 1
    # linked: an action's n is hidden for every method or for none
    for a, g in b.groupby("action"):
        assert g["n"].eq(SUPPRESSED).all() or not g["n"].eq(SUPPRESSED).any()
    # and the independent audit agrees
    assert audit_tables({k: v for k, v in out.items()}) == []


def test_audit_detects_single_hidden_member():
    t = _e7_tables()
    b = t["cf/T0/E7_cf_by_action.csv"].astype(object)
    b.loc[(b["action"] == "NTPROBNP"), ["n", "validity", "edits_mean", "stability_mean"]] = SUPPRESSED
    t["cf/T0/E7_cf_by_action.csv"] = b
    msgs = audit_tables(t)
    assert any("recoverable by subtraction" in m for m in msgs)
    assert any("validity" in m for m in msgs)             # and the raw E7 rates are flagged


def test_edit_feature_remainder():
    """Released edit-feature rows + hidden remainder = all CRAFT-beam edits of the action."""
    t = {"cf/T0/E7_cf_by_action.csv": pd.DataFrame({"method": ["craft_beam"], "action": ["TROP"], "n": [40],
                                                    "validity": [1.0], "edits_mean": [1.25],
                                                    "stability_mean": [1.0]}),
         "cf/T0/E7_cf_edit_features.csv": pd.DataFrame({"action": ["TROP", "TROP"],
                                                        "feature": ["vital_hr", "lab_trop"],
                                                        "edit": ["normalize", "remove"], "count": [25, 20]})}
    out, _ = sanitize(t, cfg_(**{"cf.max_edits": 2}))
    e = out["cf/T0/E7_cf_edit_features.csv"]
    # 50 edits in all, 45 released -> remainder 5 -> the smallest row must go as well
    assert e.loc[e["feature"] == "lab_trop", "count"].iloc[0] == SUPPRESSED


def test_e5_quintiles_add_up_to_e1():
    e1 = pd.DataFrame({"evaluator": ["neutral"], "metric": ["ndcg@3"], "recommender": ["craft_eig"], "mean": [0.6],
                       "lo": [0.5], "hi": [0.7], "n": [150], "craft_minus_this": [float("nan")],
                       "diff_lo": [float("nan")], "diff_hi": [float("nan")]})
    e5 = pd.DataFrame({"evaluator": "neutral", "recommender": "craft_eig", "propensity_quintile": [1, 2, 3, 4, 5],
                       "ndcg": 0.6, "n": [30, 30, 30, 52, 8]})
    out, _ = sanitize({"eval/T0/test/E1_ranking.csv": e1, "eval/T0/test/E5_propensity_strata.csv": e5})
    n = out["eval/T0/test/E5_propensity_strata.csv"]["n"]
    assert (n == SUPPRESSED).sum() >= 2


def test_e1_paired_differences_follow_the_craft_row():
    rows = []
    for r, hits in (("craft_eig", 133), ("gbm_eig", 70)):
        rows.append({"evaluator": "neutral", "metric": "hit@1", "recommender": r, "mean": hits / 140, "lo": 0.4,
                     "hi": 0.96, "n": 140, "craft_minus_this": float("nan") if r == "craft_eig" else (133 - hits) / 140,
                     "diff_lo": 0.1, "diff_hi": 0.2})
    out, _ = sanitize({"eval/T0/test/E1_ranking.csv": pd.DataFrame(rows)})
    g = out["eval/T0/test/E1_ranking.csv"].set_index("recommender")
    assert g.loc["craft_eig", "mean"] == SUPPRESSED                        # 7 misses
    assert g.loc["gbm_eig", "mean"] == 0.5                                 # 70 / 70
    assert g.loc["gbm_eig", "craft_minus_this"] == SUPPRESSED              # else craft = gbm + diff


# ============================================================================= JSON / Markdown / figures
def test_json_summary_and_check(fx, tmp_path):
    _, res = fx
    out = do_export(res, tmp_path)
    ex = out["export_dir"]
    summ = json.loads((ex / "eval/summary.json").read_text())
    assert summ["T0/test"]["positives"]["pulmonary_embolism"] == SUPPRESSED      # 5
    assert summ["T0/test"]["positives"]["acs"] == 25 and summ["T0/test"]["stays"] == 200
    chk = json.loads((ex / "check.json").read_text())
    tt = [s for s in chk["splits"] if s["split"] == "test_temporal"][0]
    assert tt["acs"] == SUPPRESSED                                              # 9 (and complement 5)
    hidden = [s["split"] for s in chk["splits"] if s["acs"] == SUPPRESSED]
    assert len(hidden) >= 2                                                     # total ACS is public
    ac = json.loads((ex / "eval/T0/action_constants.json").read_text())
    i = ac["actions"].index("DDIMER")
    assert ac["train_perform_rate"][i] == SUPPRESSED and ac["turnaround_median_h"][i] == SUPPRESSED


def test_json_audit_rejects_small_count(fx, tmp_path):
    _, res = fx
    ex = do_export(res, tmp_path)["export_dir"]
    p = ex / "eval/summary.json"
    obj = json.loads(p.read_text())
    obj["T0/test"]["positives"]["pulmonary_embolism"] = 5
    p.write_text(json.dumps(obj))
    _update_manifest(ex, "eval/summary.json")
    probs = audit_export(ex, cfg_(**{"project.run_tag": "fx"}), CONFIG)
    assert any("positives.pulmonary_embolism" in x for x in probs)


def test_markdown_summary_built_from_suppressed_tables(fx, tmp_path):
    _, res = fx
    ex = do_export(res, tmp_path)["export_dir"]
    md = (ex / "SUMMARY.md").read_text()
    assert SUPPRESSED in md
    e3 = [ln for ln in md.splitlines() if ln.startswith("| gbm_eig | 1 |")]
    assert e3 and "| 2 |" not in e3[0]                                          # missed_acs = 2 not shown
    (ex / "SUMMARY.md").write_text(md.replace("| gbm_eig | 1 | 0.05 | 0.35 | suppressed | suppressed",
                                              "| gbm_eig | 1 | 0.05 | 0.35 | 0.92 | 2"))
    _update_manifest(ex, "SUMMARY.md")
    probs = audit_export(ex, cfg_(**{"project.run_tag": "fx"}), CONFIG)
    assert any(x.startswith("SUMMARY.md") for x in probs)


def test_figures_only_from_sanitized_tables(fx, tmp_path):
    _, res = fx
    out = do_export(res, tmp_path)
    ex = out["export_dir"]
    man = json.loads((ex / "MANIFEST.json").read_text())
    figs = {r: m for r, m in man["files"].items() if m["kind"] == "figure"}
    assert figs and all(man["files"][s]["kind"] == "table" for m in figs.values() for s in m["sources"])
    assert not (ex / "figures/F9_raw.png").exists()                            # raw-table figure excluded
    assert out["zip"] is not None
    # a figure redrawn from RAW tables differs from one drawn from the released tables -> rejected
    from craftmed.report import render_figures
    raw = tmp_path / "rawfigs"
    render_figures(res, cfg_(**{"project.run_tag": "fx"}), raw)
    (ex / "figures/F5_counterfactual.png").write_bytes((raw / "figures/F5_counterfactual.png").read_bytes())
    _update_manifest(ex, "figures/F5_counterfactual.png")
    probs = audit_export(ex, cfg_(**{"project.run_tag": "fx"}), CONFIG)
    assert any("F5_counterfactual.png: figure differs" in x for x in probs)


# ============================================================================= unknown artifacts
def test_unknown_artifacts_are_excluded_and_rejected(fx, tmp_path):
    _, res = fx
    pd.DataFrame({"method": ["a"], "explanations": [600], "validity": [0.5], "patients_listed": [3]}).to_csv(
        res / "cf/T0/E7_cf_summary.csv", index=False)                          # undeclared column
    out = do_export(res, tmp_path)
    ex = out["export_dir"]
    excl = dict(out["excluded"])
    assert "eval/T0/test/E9_predictions.csv" in excl and "figures/F9_raw.png" in excl
    assert "undeclared" in excl["cf/T0/E7_cf_summary.csv"]
    assert not (ex / "eval/T0/test/E9_predictions.csv").exists() and not (ex / "cf/T0/E7_cf_summary.csv").exists()
    cfg = cfg_(**{"project.run_tag": "fx"})
    assert audit_export(ex, cfg, CONFIG) == []
    (ex / "notes.txt").write_text("1 patient")                                  # dropped into the export
    assert any("notes.txt: file not in manifest" in x for x in audit_export(ex, cfg, CONFIG))
    (ex / "notes.txt").unlink()
    man = json.loads((ex / "MANIFEST.json").read_text())
    (ex / "extra.bin").write_bytes(b"x")
    man["files"]["extra.bin"] = {"kind": "blob", "sha256": sha256(ex / "extra.bin")}
    (ex / "MANIFEST.json").write_text(json.dumps(man))
    assert any("unknown artifact kind" in x for x in audit_export(ex, cfg, CONFIG))


def test_audit_rejects_the_known_e7_disclosure(fx, tmp_path):
    """The audit itself (not only the sanitizer) fails on the smoke2-style E7 release."""
    _, res = fx
    ex = do_export(res, tmp_path)["export_dir"]
    raw = pd.read_csv(res / "cf/T0/E7_cf_summary.csv")
    rel = pd.read_csv(ex / "cf/T0/E7_cf_summary.csv", dtype=str)
    rel["validity"] = raw["validity"].astype(str)
    rel.to_csv(ex / "cf/T0/E7_cf_summary.csv", index=False)
    _update_manifest(ex, "cf/T0/E7_cf_summary.csv")
    probs = audit_export(ex, cfg_(**{"project.run_tag": "fx"}), CONFIG)
    assert any("E7_cf_summary.csv: column validity" in x for x in probs)


def test_zero_rows_and_full_pipeline_pass(fx, tmp_path):
    _, res = fx
    out = do_export(res, tmp_path)
    assert out["problems"] == [] and out["zip"] is not None
    act = pd.read_csv(out["export_dir"] / "tables/actions_T0.csv", dtype=str).set_index("action")
    assert act.loc["NTPROBNP", "n_performed"] == "0" and act.loc["NTPROBNP", "performed"] == "0.0"


# ============================================================================= never overwrite
def test_existing_exports_are_never_touched(fx, tmp_path):
    root, res = fx
    exroot = tmp_path / "export"
    exroot.mkdir()
    q = exroot / "CRAFTMed_Results_20261213.zip"                 # stands in for the quarantined smoke2 zip
    q.write_bytes(b"quarantined")
    qd = exroot / "CRAFTMed_Results_20261213"
    qd.mkdir()
    (qd / "x.csv").write_text("a\n1\n")
    before = hashlib.sha256(q.read_bytes()).hexdigest()
    out = do_export(res, tmp_path)
    assert out["export_dir"].name != qd.name
    assert hashlib.sha256(q.read_bytes()).hexdigest() == before and (qd / "x.csv").read_text() == "a\n1\n"
    assert not (res / "SUMMARY.md").read_text().startswith("# CRAFT-Med results")   # results/ untouched


def _update_manifest(ex: Path, rel: str):
    man = json.loads((ex / "MANIFEST.json").read_text())
    man["files"][rel]["sha256"] = sha256(ex / rel)
    (ex / "MANIFEST.json").write_text(json.dumps(man))
