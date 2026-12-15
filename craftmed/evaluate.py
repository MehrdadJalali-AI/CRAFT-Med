"""Offline evaluation of test recommendations under observational test ordering.

Only tests that were actually performed have a known result, so
  * ranking metrics compare the recommender's ORDER of the performed tests with their realised value
    (reduction of the cross-entropy of the true diagnoses when the true result is added), and
  * acquisition curves add performed tests one at a time in the recommender's order.
Realised value is measured with two independent evaluators (CRAFT and GBM) so that no recommender is
judged only by its own model. Selection bias is examined by propensity strata and a result-shift analysis.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from craftmed.belief import ce_np, entropy_np


def ndcg_at_k(scores, rel, cand, k):
    """scores, rel: (N, A); cand: (N, A) bool. NDCG@k over candidate actions per row (NaN if < 2 cands)."""
    out = np.full(len(scores), np.nan)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    for i in range(len(scores)):
        c = np.where(cand[i])[0]
        if len(c) < 2:
            continue
        g = np.maximum(rel[i, c], 0)
        if g.max() <= 0:
            continue
        order = c[np.argsort(-scores[i, c], kind="stable")][:k]
        dcg = (np.maximum(rel[i, order], 0) * disc[:len(order)]).sum()
        idcg = (np.sort(g)[::-1][:k] * disc[:min(k, len(c))]).sum()
        out[i] = dcg / idcg
    return out


def hit_at_1(scores, rel, cand):
    out = np.full(len(scores), np.nan)
    for i in range(len(scores)):
        c = np.where(cand[i])[0]
        if len(c) < 2 or np.ptp(rel[i, c]) <= 0:
            continue
        out[i] = float(rel[i, c[np.argmax(scores[i, c])]] >= rel[i, c].max() - 1e-12)
    return out


def realised_value(ev, idx, acquired, cand, y, w):
    """(N, A): CE(y, p | acquired) - CE(y, p | acquired + true result of a) for candidate actions."""
    p0 = ev.target_probs(idx, acquired)
    ce0 = ce_np(y, p0, w)
    rel = np.full(cand.shape, np.nan)
    for a in range(cand.shape[1]):
        rows = np.where(cand[:, a])[0]
        if len(rows) == 0:
            continue
        acq = acquired[rows].copy()
        acq[:, a] = True
        rel[rows, a] = ce0[rows] - ce_np(y[rows], ev.target_probs(idx[rows], acq), w)
    return rel


def safe_auc(y, p, fn):
    return float(fn(y, p)) if 0 < y.sum() < len(y) else float("nan")


def fast_auc(y, p):
    """ROC AUC by ranks (ties averaged); NaN if a class is empty (v4.3, used in bootstraps)."""
    y = np.asarray(y).astype(bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(p)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def greedy_curve(rec_name, scorer, evaluators, idx, cand0, y, w, tat, max_steps, targets):
    """Acquire performed tests in the recommender's order; returns per-step metrics and per-stay CE."""
    N, A = cand0.shape
    acquired = np.zeros((N, A), bool)
    rows, per_stay = [], {e: [] for e in evaluators}
    pacs = {e: [] for e in evaluators}
    ia = targets.index("acs") if "acs" in targets else 0
    cum_tat = np.zeros(N)
    first = np.full(N, -1)
    for k in range(max_steps + 1):
        for ename, ev in evaluators.items():
            p = ev.target_probs(idx, acquired)
            ce = ce_np(y, p, w)
            per_stay[ename].append(ce)
            pacs[ename].append(p[:, ia])
            r = {"recommender": rec_name, "evaluator": ename, "step": k, "mean_ce": float(ce.mean()),
                 "mean_entropy": float(entropy_np(p, w).mean()),
                 "mean_n_acquired": float(acquired.sum(1).mean()), "mean_cum_turnaround_h": float(cum_tat.mean())}
            r["acs_auroc"] = safe_auc(y[:, ia], p[:, ia], roc_auc_score)
            r["acs_auprc"] = safe_auc(y[:, ia], p[:, ia], average_precision_score)
            aucs = [safe_auc(y[:, t], p[:, t], roc_auc_score) for t in range(y.shape[1])]
            r["macro_auroc"] = float(np.nanmean(aucs))
            rows.append(r)
        if k == max_steps:
            break
        left = cand0 & ~acquired
        if not left.any():
            continue
        s = scorer(idx, acquired)
        s = np.where(left, s, -np.inf)
        pick = s.argmax(1)
        has = left.any(1)
        acquired[np.where(has)[0], pick[has]] = True
        cum_tat[has] += np.nan_to_num(tat[np.where(has)[0], pick[has]], nan=0.0)
        if k == 0:
            first[has] = pick[has]
    return (rows, {e: np.stack(v, 1) for e, v in per_stay.items()}, first,
            {e: np.stack(v, 1) for e, v in pacs.items()})


def cluster_boot(values: dict, groups, n_boot, seed, ref=None):
    """Patient-level bootstrap of row means (NaN rows ignored). values: name -> (N,) array.
    Returns name -> (mean, lo, hi) and, if ref given, name -> (diff, lo, hi) vs ref."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(inv))[:-1])
    stats = {k: [] for k in values}
    diffs = {k: [] for k in values if ref is not None and k != ref}
    for _ in range(n_boot):
        pick = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        means = {k: np.nanmean(v[pick]) for k, v in values.items()}
        for k in stats:
            stats[k].append(means[k])
        for k in diffs:
            ok = np.isfinite(values[k][pick]) & np.isfinite(values[ref][pick])
            diffs[k].append(np.mean(values[ref][pick][ok] - values[k][pick][ok]) if ok.any() else np.nan)
    ci = lambda a: (float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5)))  # noqa: E731
    out = {k: (float(np.nanmean(v)),) + ci(np.array(stats[k])) for k, v in values.items()}
    dout = {}
    for k in diffs:
        ok = np.isfinite(values[k]) & np.isfinite(values[ref])
        dout[k] = (float(np.mean(values[ref][ok] - values[k][ok])),) + ci(np.array(diffs[k]))
    return out, dout


def topk_overlap(s1, s2, avail, k):
    out = np.full(len(s1), np.nan)
    for i in range(len(s1)):
        c = np.where(avail[i])[0]
        if len(c) <= k:
            continue
        a = set(c[np.argsort(-s1[i, c], kind="stable")][:k])
        b = set(c[np.argsort(-s2[i, c], kind="stable")][:k])
        out[i] = len(a & b) / k
    return out
