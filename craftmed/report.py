"""Privacy-safe export of the aggregate results (used by scripts/08_report.py).

Flow (nothing is written outside a NEW export folder; existing exports are never touched):
  1. load   every file below results/<tag>/ that has an explicit schema (craftmed/export_schema.py);
            files without a schema and tables with undeclared columns are EXCLUDED and listed;
  2. sanitize all tables together (privacy.Engine, mode 'sanitize'): primary, linked, complementary;
  3. write  the sanitized CSV/JSON files;
  4. draw   the figures from the sanitized files only, and build SUMMARY.md from them only;
  5. MANIFEST.json lists every exported file with its kind, schema, sources and sha256;
  6. audit  (privacy.Engine, mode 'audit') re-reads exactly the files in the manifest, re-checks every
            rule on the released values, re-draws every figure and re-builds SUMMARY.md and compares
            bytes, and rejects any file that is unlisted, changed, of an unknown kind or without schema;
  7. zip    only if the audit passed, with exactly the manifest files + MANIFEST.json + PRIVACY_AUDIT.txt.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from craftmed import export_schema as XS
from craftmed.privacy import SUPPRESSED, Engine, Table, released_frame

FIG_EXT = (".png", ".pdf")
MAGIC = {".png": b"\x89PNG\r\n\x1a\n", ".pdf": b"%PDF-"}
COL = {"craft_eig": "#0072B2", "craft_eig_time": "#56B4E9", "gbm_eig": "#E69F00", "clinician": "#009E73",
       "popularity": "#CC79A7", "random": "#999999"}
FIXED = {"MANIFEST.json", "PRIVACY_AUDIT.txt"}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- loading
def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def load_tables(root: Path, relpaths) -> tuple[dict, dict, list]:
    """Tables of the given files -> (tables, json documents, excluded [(relpath, reason)])."""
    tables, docs, excluded = {}, {}, []
    for rel in relpaths:
        f = root / rel
        if rel.endswith(".csv"):
            schema, pv = XS.match(rel, XS.CSV_SCHEMAS)
            if schema is None:
                excluded.append((rel, "no export schema"))
                continue
            try:
                df = _read_csv(f)
            except Exception as e:  # noqa: BLE001
                excluded.append((rel, f"unreadable CSV ({type(e).__name__})"))
                continue
            bad = schema.undeclared(df.columns)
            if bad:
                excluded.append((rel, f"undeclared column(s) {bad}"))
                continue
            tables[rel] = Table(rel, schema, pv, df)
        elif rel.endswith(".json"):
            adapter, pv = XS.match(rel, XS.JSON_SCHEMAS)
            if adapter is None:
                excluded.append((rel, "no export schema"))
                continue
            try:
                obj = json.loads(f.read_text(encoding="utf-8"))
            except Exception as e:  # noqa: BLE001
                excluded.append((rel, f"unreadable JSON ({type(e).__name__})"))
                continue
            probs = adapter.problems(obj)
            parts = {} if probs else adapter.tables(obj)
            bad = {p: s.undeclared(df.columns) for p, (df, s) in parts.items() if s.undeclared(df.columns)}
            if probs or bad:
                excluded.append((rel, f"unexpected structure {probs or bad}"))
                continue
            docs[rel] = (adapter, obj)
            for part, (df, s) in parts.items():
                tables[f"{rel}#{part}"] = Table(f"{rel}#{part}", s, pv, df)
        else:
            excluded.append((rel, "not a CSV/JSON result table (figures and summaries are rebuilt)"))
    return tables, docs, excluded


def engine(tables: dict, cfg: dict, mode: str) -> Engine:
    return Engine(tables, cfg, int(cfg["min_cell"]), mode, XS.build_context, XS.RELATIONS, XS.CUSTOMS).run()


# ----------------------------------------------------------------------------- released tables
def read_released(path: Path) -> pd.DataFrame:
    """A released CSV with suppressed cells as NaN (numeric columns become numeric)."""
    df = pd.read_csv(path)
    for c in df.columns:
        if (df[c].dtype == object or pd.api.types.is_string_dtype(df[c])) and df[c].astype(str).eq(SUPPRESSED).any():
            df[c] = pd.to_numeric(df[c].where(df[c] != SUPPRESSED), errors="coerce")
    return df


def _split_dirs(ex: Path, D: str):
    for s in ("test", "val"):
        if (ex / "eval" / D / s).is_dir():
            return s
    return None


# ----------------------------------------------------------------------------- figures (sanitized only)
def render_figures(ex: Path, cfg: dict, out: Path | None = None) -> dict:
    """Draw every figure from the RELEASED tables in `ex`; write into `out` (default ex). -> {rel: sources}"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = out or ex
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "svg.hashsalt": "craftmed", "pdf.compression": 6})
    made = {}
    K = cfg["eval"]["top_k"]

    def save(fig, name, sources, exts=FIG_EXT):
        for ext in exts:
            rel = f"figures/{name}{ext}"
            p = out / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            meta = {"Software": None} if ext == ".png" else {"Creator": None, "Producer": None, "CreationDate": None}
            fig.savefig(p, metadata=meta)
            made[rel] = sources
        plt.close(fig)

    for D in cfg["decisions"]:
        s = _split_dirs(ex, D)
        if s is None:
            continue
        src = lambda key: [x.format(D=D, split=s) for x in XS.FIGURE_SOURCES[key]]  # noqa: E731
        p = ex / f"eval/{D}/{s}/E2_curves.csv"
        if p.exists():
            cur = read_released(p)
            fig, ax = plt.subplots(1, 3, figsize=(10, 3))
            for j, (met, lab) in enumerate((("mean_ce", "Cross-entropy (neutral evaluator)"),
                                            ("acs_auprc", "ACS AUPRC (neutral evaluator)"),
                                            ("mean_cum_turnaround_h", "Cumulative turnaround (h)"))):
                if met in cur:
                    for r, g in cur[cur.evaluator == "neutral"].groupby("recommender"):
                        ax[j].plot(g["step"], pd.to_numeric(g[met], errors="coerce"), marker="o", ms=3, lw=1.4,
                                   color=COL.get(r), label=r)
                ax[j].set_xlabel("tests acquired")
                ax[j].set_xticks(sorted(cur["step"].unique()))
                ax[j].set_title(lab, fontsize=9)
            ax[0].legend(fontsize=7, frameon=False)
            fig.tight_layout()
            save(fig, f"F1_acquisition_{D}_{s}", src("F1_acquisition"))
        p = ex / f"eval/{D}/{s}/E1_ranking.csv"
        if p.exists():
            rk = read_released(p)
            fig, ax = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
            for j, ev in enumerate(("neutral", "craft", "gbm")):
                g = rk[(rk.evaluator == ev) & (rk.metric == f"ndcg@{K}")]
                g = g[pd.to_numeric(g["mean"], errors="coerce").notna()].sort_values("mean")
                lo = (g["mean"] - pd.to_numeric(g["lo"], errors="coerce")).fillna(0).clip(lower=0)
                hi = (pd.to_numeric(g["hi"], errors="coerce") - g["mean"]).fillna(0).clip(lower=0)
                ax[j].barh(g["recommender"], g["mean"], xerr=[lo, hi],
                           color=[COL.get(r, "#bbbbbb") for r in g["recommender"]], capsize=2)
                ax[j].set_title(f"NDCG@{K} of performed tests ({ev} evaluator)", fontsize=9)
            fig.tight_layout()
            save(fig, f"F2_ranking_{D}_{s}", src("F2_ranking"))
        p = ex / f"eval/{D}/{s}/E6_recommendation_frequency.csv"
        if p.exists():
            fq = read_released(p)
            fq["in_topK_frac"] = pd.to_numeric(fq["in_topK_frac"], errors="coerce")
            piv = fq.pivot(index="action", columns="recommender", values="in_topK_frac")
            cols = [c for c in ("observed_ordering", "craft_eig", "gbm_eig", "clinician") if c in piv]
            fig, ax = plt.subplots(figsize=(8, 3))
            if cols:
                piv[cols].plot.bar(ax=ax, color=["#444444", COL["craft_eig"], COL["gbm_eig"], COL["clinician"]][:len(cols)])
            ax.set_ylabel(f"share of stays (top-{K} / ordered)")
            fig.tight_layout()
            save(fig, f"F3_frequency_{D}_{s}", src("F3_frequency"), exts=(".png",))
        p = ex / f"eval/{D}/{s}/E5_propensity_strata.csv"
        if p.exists():
            stt = read_released(p)
            fig, ax = plt.subplots(figsize=(4.5, 3))
            for r, g in stt[stt.evaluator == "neutral"].groupby("recommender"):
                ax.plot(g["propensity_quintile"], pd.to_numeric(g["ndcg"], errors="coerce"), marker="o", ms=3,
                        color=COL.get(r), label=r)
            ax.set_xlabel("ordering-propensity quintile")
            ax.set_ylabel(f"NDCG@{K} (neutral evaluator)")
            ax.legend(fontsize=7, frameon=False)
            fig.tight_layout()
            save(fig, f"F4_propensity_{D}_{s}", src("F4_propensity"), exts=(".png",))
    D = cfg["primary_decision"]
    p = ex / f"cf/{D}/E7_cf_summary.csv"
    if p.exists():
        cs = read_released(p)
        fig, ax = plt.subplots(1, 3, figsize=(9, 2.8))
        for j, (c, lab) in enumerate((("validity", "validity"), ("edits_mean", "edits (valid)"),
                                      ("stability_mean", "top-K stability (valid)"))):
            if c in cs:
                ax[j].bar(cs["method"], pd.to_numeric(cs[c], errors="coerce").fillna(0), color="#0072B2")
            ax[j].set_title(lab, fontsize=9)
            ax[j].tick_params(axis="x", rotation=35, labelsize=7)
        fig.tight_layout()
        save(fig, "F5_counterfactual", [x.format(D=D) for x in XS.FIGURE_SOURCES["F5_counterfactual"]],
             exts=(".png",))
    return made


# ----------------------------------------------------------------------------- summary (sanitized only)
def _fmt(v: str) -> str:
    if re.fullmatch(r"-?\d+\.\d{5,}(e-?\d+)?", v):
        return f"{float(v):.4f}"
    return v


def md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join(_fmt(str(x)) for x in r) + " |" for r in df.values]
    return "\n".join([head, sep] + rows)


def render_summary(ex: Path, cfg: dict, created: str) -> str:
    """SUMMARY.md built ONLY from the released (already suppressed) CSV files in `ex`."""
    rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)  # noqa: E731
    md = [f"# CRAFT-Med results ({cfg['project']['run_tag']}, {created})", "",
          f"Cells that could reveal 1-{int(cfg['min_cell']) - 1} stays are shown as '{SUPPRESSED}' "
          "(primary, linked and complementary suppression; see PRIVACY_AUDIT.txt).", ""]
    for D in cfg["decisions"]:
        s = _split_dirs(ex, D)
        if s is None:
            continue
        d = ex / "eval" / D / s
        for title, fn in (("E1 Ranking of performed tests (primary evaluator: neutral)", "E1_ranking.csv"),
                          ("E2 Acquisition curves (bootstrap)", "E2_curve_stats.csv"),
                          ("E3 Rule-out (ACS, neutral evaluator)", "E3_rule_out.csv"),
                          ("E5 Result-shift sensitivity", "E5_result_shift.csv"),
                          ("E6 Concordance with clinician ordering", "E6_concordance.csv")):
            if (d / fn).exists():
                md += [f"### {D} {s}: {title}", "", md_table(rd(d / fn)), ""]
    cf = ex / "cf" / cfg["primary_decision"] / "E7_cf_summary.csv"
    if cf.exists():
        md += ["## E7 Counterfactual explanations", "", md_table(rd(cf)), ""]
    md += extra_summary(ex, cfg, rd)
    md += readiness_gates(ex, cfg)
    return "\n".join(md)


def extra_summary(ex: Path, cfg: dict, rd) -> list[str]:
    """v4.3: extra analyses (scripts/09_extra.py, X7 tables of step 07), from released files only."""
    md = []
    root = ex / "extra"
    if root.is_dir():
        md += ["## v4.3 extra analyses (CPU, no retraining; primary evaluator: neutral)", ""]
        for D in sorted(p.name for p in root.iterdir() if p.is_dir()):
            for s in sorted(p.name for p in (root / D).iterdir() if p.is_dir()):
                d = root / D / s
                for title, fn, filt in (
                        ("X1 Ranking incl. seed ensemble, 32 MC samples and the TROP-first rule", "X1_ranking.csv",
                         lambda t: t[t["evaluator"] == "neutral"]),
                        ("X1 Ranking without CK-MB", "X1_ranking_nockmb.csv", lambda t: t[t["evaluator"] == "neutral"]),
                        ("X2 Cross-entropy after k tests vs references", "X2_curve_stats.csv", None),
                        ("X2 ACS AUROC after k tests (bootstrap CI, difference vs reference)", "X2_auroc.csv", None),
                        ("X2 ACS AUROC after k tests without CK-MB", "X2_auroc_nockmb.csv", None),
                        ("X3 ACS rule-out at fixed sensitivity", "X3_rule_out.csv", None),
                        ("X3 ACS rule-out at fixed sensitivity without CK-MB", "X3_rule_out_nockmb.csv", None),
                        ("X5 Seed and Monte-Carlo stability of the CRAFT top-K", "X5_seed_stability.csv", None)):
                    if (d / fn).exists():
                        t = rd(d / fn)
                        if filt is not None and len(t):
                            t = filt(t)
                        md += [f"### {D} {s}: {title}", "", md_table(t), ""]
    for fn, title in (("X7_cf_paired.csv", "X7 Counterfactual validity: craft_beam minus other methods (paired)"),
                      ("X7_cf_stability_band.csv", "X7 Top-K stability of valid explanations (banded)")):
        f = ex / "cf" / cfg["primary_decision"] / fn
        if f.exists():
            md += [f"## {title}", "", md_table(rd(f)), ""]
    return md


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def readiness_gates(ex: Path, cfg: dict) -> list[str]:
    """v4: diagnostics and readiness gates for the full run, computed ONLY from the released tables.
    A gate is n/a when a needed cell is suppressed or a table is missing."""
    rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)  # noqa: E731
    K = cfg["eval"]["top_k"]
    md = ["## Diagnostics and readiness gates (v4)", ""]
    gates = []
    for D in cfg["decisions"]:
        s = _split_dirs(ex, D)
        if s is None:
            continue
        d = ex / "eval" / D / s
        if (d / "E0_belief_quality.csv").exists():
            md += [f"### {D} {s}: E0 Belief quality vs. prevalence-only baseline", "",
                   md_table(rd(d / "E0_belief_quality.csv")), ""]
        if (d / "E6_eig_by_action.csv").exists():
            md += [f"### {D} {s}: E6 Mean EIG and martingale gap by action", "",
                   md_table(rd(d / "E6_eig_by_action.csv")), ""]

        def gate(name, ok):
            gates.append((f"{D} {s}", name, "n/a" if ok is None else ("PASS" if ok else "FAIL")))

        e0 = rd(d / "E0_belief_quality.csv") if (d / "E0_belief_quality.csv").exists() else None
        ce = {} if e0 is None else {r["evaluator"]: _num(r["ce_state"]) for _, r in e0.iterrows()}
        for ev in ("craft", "neutral", "gbm"):
            a, b = ce.get(ev), ce.get("prevalence")
            gate(f"{ev} cross-entropy below prevalence-only baseline", None if a is None or b is None else a < b)
        eig = rd(d / "E6_eig_by_action.csv") if (d / "E6_eig_by_action.csv").exists() else None
        for col in ("mean_eig_craft", "mean_eig_gbm"):
            v = None if eig is None or col not in eig else [_num(x) for x in eig[col]]
            gate(f"{col} >= 0 for every action", None if v is None or any(x is None for x in v)
                 else min(v) >= -1e-9)
        e1 = rd(d / "E1_ranking.csv") if (d / "E1_ranking.csv").exists() else None
        nd = {} if e1 is None else {r["recommender"]: _num(r["mean"]) for _, r in e1.iterrows()
                                   if r["evaluator"] == "neutral" and r["metric"] == f"ndcg@{K}"}
        main = [k for k in ("craft_eig", "craft_eig_time", "gbm_eig", "clinician", "popularity", "random") if k in nd]
        vals = [nd[k] for k in main]
        gate(f"random has the lowest neutral NDCG@{K}",
             None if not vals or any(v is None for v in vals) or "random" not in nd
             else nd["random"] <= min(vals))
        fq = rd(d / "E6_recommendation_frequency.csv") if (d / "E6_recommendation_frequency.csv").exists() else None
        eff, n_sup = None, 0
        if fq is not None:
            v = [_num(x) for x in fq.loc[fq["recommender"] == "craft_eig", "in_topK_frac"]]
            n_sup = sum(x is None for x in v)
            v = [0.0 if x is None else x for x in v]        # suppressed cells are small: counted as 0
            if v and sum(v) > 0:
                q = np.array(v) / sum(v)
                q = q[q > 0]
                eff = float(np.exp(-(q * np.log(q)).sum()))
        md += [f"Effective number of actions in the CRAFT top-{K} ({D} {s}): "
               + ("n/a" if eff is None else f"{eff:.2f}")
               + (f" ({n_sup} suppressed cells counted as 0)" if n_sup else ""), ""]
        gate(f"CRAFT top-{K} is not a fixed list (effective number of actions > {K + 0.5})",
             None if eff is None else eff > K + 0.5)
    if gates:
        md += ["### Readiness gates for the full run", "",
               md_table(pd.DataFrame(gates, columns=["decision/split", "gate", "result"])), ""]
    return md


SUMMARY_SOURCES = r"(eval/[^/]+/[^/]+/(E0_belief_quality|E1_ranking|E2_curve_stats|E3_rule_out|E5_result_shift|E6_concordance|E6_eig_by_action|E6_recommendation_frequency)\.csv|cf/[^/]+/(E7_cf_summary|X7_cf_paired|X7_cf_stability_band)\.csv|extra/[^/]+/[^/]+/X[0-9]_[a-z_]+\.csv)"


# ----------------------------------------------------------------------------- audit
def audit_export(ex: Path, cfg: dict, package_config: Path) -> list[str]:
    """Independent check of exactly the files in the export folder. Returns problems (empty = PASSED)."""
    ex = Path(ex)
    probs: list[str] = []
    mpath = ex / "MANIFEST.json"
    if not mpath.exists():
        return ["MANIFEST.json missing"]
    man = json.loads(mpath.read_text(encoding="utf-8"))
    if int(man.get("min_cell", -1)) != int(cfg["min_cell"]):
        probs.append("manifest min_cell differs from the configuration")
    files = man.get("files", {})
    present = {p.relative_to(ex).as_posix() for p in ex.rglob("*") if p.is_file()} - FIXED
    for rel in sorted(present - set(files)):
        probs.append(f"{rel}: file not in manifest (unknown artifact)")
    for rel in sorted(set(files) - present):
        probs.append(f"{rel}: listed in manifest but missing")
    for rel, meta in files.items():
        f = ex / rel
        if not f.exists():
            continue
        if sha256(f) != meta.get("sha256"):
            probs.append(f"{rel}: content differs from manifest")
        kind = meta.get("kind")
        if kind == "table" and XS.match(rel, XS.CSV_SCHEMAS)[0] is None:
            probs.append(f"{rel}: table without export schema")
        elif kind == "json" and XS.match(rel, XS.JSON_SCHEMAS)[0] is None:
            probs.append(f"{rel}: JSON without export schema")
        elif kind == "figure":
            if not re.fullmatch(r"figures/F\d_[A-Za-z0-9_.-]+\.(png|pdf)", rel):
                probs.append(f"{rel}: unexpected figure name")
            elif not f.read_bytes().startswith(MAGIC[f.suffix]):
                probs.append(f"{rel}: not a {f.suffix} file")
            for src in meta.get("sources", []):
                if files.get(src, {}).get("kind") != "table":
                    probs.append(f"{rel}: drawn from {src}, which is not an audited exported table")
        elif kind == "summary" and rel != "SUMMARY.md":
            probs.append(f"{rel}: unexpected summary file")
        elif kind == "config":
            if rel != "craftmed.yaml" or sha256(f) != sha256(package_config):
                probs.append(f"{rel}: not the package configuration")
        elif kind not in ("table", "json", "figure", "summary", "config"):
            probs.append(f"{rel}: unknown artifact kind {kind!r}")
    # rules on the released values
    rels = [r for r, m in files.items() if m.get("kind") in ("table", "json") and (ex / r).exists()]
    tables, _, excluded = load_tables(ex, rels)
    probs += [f"{r}: {why}" for r, why in excluded]
    probs += engine(tables, cfg, "audit").violations
    # figures: must equal a fresh drawing from the released tables
    figs = {r for r, m in files.items() if m.get("kind") == "figure"}
    with tempfile.TemporaryDirectory() as tmp:
        redrawn = render_figures(ex, cfg, Path(tmp))
        for rel in sorted(figs | set(redrawn)):
            if rel not in redrawn:
                probs.append(f"{rel}: figure is not produced from the released tables")
            elif rel not in figs:
                probs.append(f"{rel}: expected figure missing from manifest")
            elif sha256(Path(tmp) / rel) != sha256(ex / rel):
                probs.append(f"{rel}: figure differs from a drawing of the released tables")
    # summary: must equal a fresh build from the released tables
    if "SUMMARY.md" in files:
        if (ex / "SUMMARY.md").read_text(encoding="utf-8") != render_summary(ex, cfg, man.get("created", "")):
            probs.append("SUMMARY.md: differs from a summary built from the released tables")
    return probs


# ----------------------------------------------------------------------------- export
def export_results(results: Path, export_root: Path, cfg: dict, package_config: Path, log=None) -> dict:
    """Write a NEW export folder (never overwrites) and, if the audit passes, its zip."""
    say = (log.info if log else print)
    results, export_root = Path(results), Path(export_root)
    created = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    name = f"CRAFTMed_Results_{datetime.now():%Y%m%d_%H%M%S}"
    ex, zpath = export_root / name, export_root / f"{name}.zip"
    if ex.exists() or zpath.exists():
        raise SystemExit(f"refusing to overwrite an existing export: {ex}")
    rels = sorted(p.relative_to(results).as_posix() for p in results.rglob("*") if p.is_file())
    tables, docs, excluded = load_tables(results, rels)
    eng = engine(tables, cfg, "sanitize")
    ex.mkdir(parents=True, exist_ok=False)
    files = {}
    for tid, t in tables.items():
        if "#" in tid:
            continue
        p = ex / tid
        p.parent.mkdir(parents=True, exist_ok=True)
        released_frame(t).to_csv(p, index=False)
        files[tid] = {"kind": "table", "schema": t.schema.name}
    for rel, (adapter, obj) in docs.items():
        parts = {tid.split("#", 1)[1]: released_frame(t) for tid, t in tables.items() if tid.startswith(rel + "#")}
        p = ex / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(adapter.rebuild(obj, parts), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        files[rel] = {"kind": "json", "schema": adapter.name}
    for rel, sources in render_figures(ex, cfg).items():
        files[rel] = {"kind": "figure", "sources": sources}
    (ex / "SUMMARY.md").write_text(render_summary(ex, cfg, created), encoding="utf-8")
    files["SUMMARY.md"] = {"kind": "summary",
                           "sources": sorted(r for r in files if re.fullmatch(SUMMARY_SOURCES, r))}
    shutil.copy2(package_config, ex / "craftmed.yaml")
    files["craftmed.yaml"] = {"kind": "config"}
    for rel in files:
        files[rel]["sha256"] = sha256(ex / rel)
    k = int(cfg["min_cell"])
    (ex / "MANIFEST.json").write_text(json.dumps({"min_cell": k, "created": created,
                                                  "run_tag": cfg["project"]["run_tag"], "files": files},
                                                 indent=2, sort_keys=True) + "\n", encoding="utf-8")
    problems = audit_export(ex, cfg, package_config)
    counts = eng.suppressed_cells()
    lines = [f"min_cell={k}", f"created={created}",
             (f"PASSED: {len(files)} files audited; no released value reveals a count in 1..{k - 1}"
              if not problems else "FAILED:"), *problems, "",
             "Suppressed cells per table (primary + linked + complementary):",
             *[f"  {tid}: {n}" for tid, n in sorted(counts.items()) if n],
             "", "Excluded from the export (no schema or unsafe structure):",
             *[f"  {r}: {why}" for r, why in excluded], ""]
    (ex / "PRIVACY_AUDIT.txt").write_text("\n".join(lines), encoding="utf-8")
    out = {"export_dir": ex, "zip": None, "problems": problems, "excluded": excluded, "suppressed": counts}
    if problems:
        return out
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in sorted(files) + sorted(FIXED):
            zf.write(ex / rel, f"{name}/{rel}")
    with zipfile.ZipFile(zpath) as zf:
        expect = {f"{name}/{r}" for r in list(files) + list(FIXED)}
        if set(zf.namelist()) != expect:
            zpath.unlink()
            out["problems"] = ["zip content differs from the audited file list"]
            return out
    out["zip"] = zpath
    say(f"export written: {zpath}")
    return out
