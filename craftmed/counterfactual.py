"""Counterfactual explanations of test recommendations (CRAFT-CF).

Question answered for a stay and a test a in its top-K recommendation:
  "What is the smallest plausible change of the CURRENT evidence that removes a from the top-K,
   while the other recommended tests stay as stable as possible?"
Edits act on edges of the visit to mutable concept nodes (vitals, current labs, ECG, complaints):
  remove     -> the finding had not been observed
  normalize  -> the value moves to the bin containing the training median (plausible normal value)
Immutable evidence (age, sex, prior diseases, home medications, history labs, acuity) is never edited.
These are explanations of the model, not interventions on the patient.
"""

from __future__ import annotations

import time

import numpy as np

from craftmed.encode import TYPES


def topk(scores, avail, k):
    s = np.where(avail, scores, -np.inf)
    return [int(a) for a in np.argsort(-s, kind="stable")[:k] if np.isfinite(s[a])]


class CFSearch:
    def __init__(self, belief, reg, cfg, avail, k):
        self.b, self.reg, self.cfg, self.k = belief, reg, cfg, k
        mut = {TYPES.index(t) for t in cfg["encode"]["mutable_types"]}
        self.mutable = np.isin(reg.concept_type, list(mut))
        self.avail = avail

    def candidate_edits(self, cid):
        edits = []
        for j, c in enumerate(cid):
            if c == 0 or not self.mutable[c]:
                continue
            edits.append((j, "remove", 0))
            f = self.reg.features[self.reg.concept_feature[c]]
            if not f["binary"] and self.reg.concept_bin[c] != f["normal_bin"]:
                edits.append((j, "normalize", f["offset"] + f["normal_bin"]))
        return edits

    def apply(self, cid, dt, edits):
        c, d = cid.copy(), dt.copy()
        for j, _, new in edits:
            c[j] = new
            if new == 0:
                d[j] = 0.0
        return c, d

    def scores(self, i, states):
        """EIG of all actions for a list of edited states of stay i."""
        sc = np.stack([s[0] for s in states])
        sd = np.stack([s[1] for s in states])
        idx = np.full(len(states), i)
        acq = np.zeros((len(states), self.b.A), bool)
        e, _ = self.b.eig(idx, acq, state=(sc, sd))
        return e

    def evaluate(self, i, a, base_top, states):
        e = self.scores(i, states)
        others = [x for x in base_top if x != a]
        res = []
        for s in e:
            tk = topk(s, self.avail[i], self.k)
            valid = a not in tk
            stab = (len(set(others) & set(tk)) / len(others)) if others else 1.0
            rest = [s[x] for x in np.where(self.avail[i])[0] if x != a]
            kth = np.sort(rest)[::-1][self.k - 1] if len(rest) >= self.k else -np.inf
            res.append(dict(valid=valid, stability=stab, margin=float(s[a] - kth)))
        return res

    def explain(self, i, a, base_top, method, rng, max_edits, beam, nn_state=None):
        t0 = time.time()
        cid, dt = self.b.state_cid[i], self.b.state_dt[i]
        cands = self.candidate_edits(cid)
        best = None
        if method == "nearest_neighbour":
            if nn_state is None:
                return dict(valid=False, n_edits=0, stability=np.nan, edits=[], seconds=time.time() - t0)
            nc, nd = nn_state
            m_q = {int(c) for c in cid if c and self.mutable[c]}
            m_n = {int(c) for c in nc if c and self.mutable[c]}
            new, new_dt = cid.copy(), dt.copy()
            slots = [j for j, c in enumerate(cid) if c == 0 or self.mutable[c]]
            src = [j for j, c in enumerate(nc) if c and self.mutable[c]]
            new[slots] = 0
            new_dt[slots] = 0.0
            for j, k in zip(slots, src):
                new[j], new_dt[j] = nc[k], nd[k]
            edits = [(-1, "swap", c) for c in sorted(m_q ^ m_n)]
            r = self.evaluate(i, a, base_top, [(new, new_dt)])[0]
            return dict(valid=r["valid"], n_edits=len(edits), stability=r["stability"], edits=edits,
                        state=(new, new_dt), seconds=time.time() - t0)
        if not cands:
            return dict(valid=False, n_edits=0, stability=np.nan, edits=[], seconds=time.time() - t0)
        if method in ("random", "greedy_saliency"):
            if method == "random":
                order = [cands[j] for j in rng.permutation(len(cands))]
            else:
                r1 = self.evaluate(i, a, base_top, [self.apply(cid, dt, [e]) for e in cands])
                order = [cands[j] for j in np.argsort([r["margin"] for r in r1])]
            chosen, used = [], set()
            for e in order:
                if e[0] in used:
                    continue
                chosen.append(e)
                used.add(e[0])
                r = self.evaluate(i, a, base_top, [self.apply(cid, dt, chosen)])[0]
                if r["valid"] or len(chosen) >= max_edits:
                    best = dict(r, edits=list(chosen))
                    break
        else:                                                    # craft_beam
            frontier = [[]]
            for depth in range(1, max_edits + 1):
                states, sets = [], []
                for fs in frontier:
                    used = {e[0] for e in fs}
                    for e in cands:
                        if e[0] in used:
                            continue
                        key = tuple(sorted(fs + [e]))
                        if key in {tuple(sorted(s)) for s in sets}:
                            continue
                        sets.append(fs + [e])
                        states.append(self.apply(cid, dt, fs + [e]))
                if not states:
                    break
                res = self.evaluate(i, a, base_top, states)
                valid = [j for j, r in enumerate(res) if r["valid"]]
                if valid:
                    j = max(valid, key=lambda j: (res[j]["stability"], -res[j]["margin"]))
                    best = dict(res[j], edits=sets[j])
                    break
                order = np.argsort([r["margin"] for r in res])[:beam]
                frontier = [sets[j] for j in order]
                best = dict(res[order[0]], edits=sets[order[0]])
        out = dict(valid=bool(best and best["valid"]), n_edits=len(best["edits"]) if best else 0,
                   stability=best["stability"] if best else np.nan, edits=best["edits"] if best else [],
                   seconds=time.time() - t0)
        if best:
            out["state"] = self.apply(cid, dt, best["edits"])
        return out
