"""Non-graph value-of-information baseline: HistGradientBoosting belief model.

Target models see [state features, revealed result values (NaN if not acquired), acquired flags] and are
trained on several copies of the training split with random subsets of the performed tests revealed.
Result models (one per result slot, multi-class over the same value bins) see the state features and are
fitted on stays where the slot was observed, with inverse-propensity weights.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from craftmed.belief import eig_prior, entropy_np, martingale_gap, mixture_eig, objective_weights, sample_bins


def _usable(c):
    v = c[np.isfinite(c)]
    if len(v) < 20:
        return False
    _, cnt = np.unique(v, return_counts=True)
    return len(cnt) >= 2 and (len(v) - cnt.max()) >= 10


class SafeHGB:
    """HistGradientBoosting that ignores columns with < 2 distinct values in the fitting data and uses
    early stopping only when every class has enough members."""

    def __init__(self, y, seed, max_iter=300, lr=0.05, leaves=31):
        counts = np.unique(np.asarray(y), return_counts=True)[1]
        es = bool(len(counts) > 1 and counts.min() >= 20 and len(y) >= 200)
        self.m = HistGradientBoostingClassifier(max_iter=max_iter if es else min(max_iter, 150), learning_rate=lr,
                                                max_leaf_nodes=leaves, early_stopping=es, validation_fraction=0.1,
                                                random_state=seed)

    def fit(self, X, y, sample_weight=None, groups=None):
        """groups (v4): one id per ED stay. When rows are augmented copies of the same stays, the built-in
        early stopping would validate on copies of training stays (leakage -> no early stopping, over-
        confident model). With groups, the number of iterations is chosen on held-out STAYS (10 %), and
        the model is refitted on all rows with that number of iterations."""
        X = np.asarray(X, np.float32)
        y = np.asarray(y)
        self.cols = np.array([_usable(c) for c in X.T], bool)
        if not self.cols.any():
            self.cols[:] = True
        X = X[:, self.cols]
        self.best_iter = None
        if groups is not None and self.m.early_stopping:
            from sklearn.base import clone
            g = np.asarray(groups)
            ug = np.unique(g)
            rng = np.random.default_rng(int(self.m.random_state or 0))
            hold = np.isin(g, rng.choice(ug, max(1, int(0.1 * len(ug))), replace=False))
            ok = (len(np.unique(y[~hold])) == len(np.unique(y))) and len(np.unique(y[hold])) > 1
            if ok:
                m = clone(self.m).set_params(early_stopping=False)
                sw = None if sample_weight is None else np.asarray(sample_weight)[~hold]
                m.fit(X[~hold], y[~hold], sample_weight=sw)
                cls = list(m.classes_)
                yi = np.searchsorted(cls, y[hold])
                losses = [float(-np.log(np.clip(pp[np.arange(len(yi)), yi], 1e-12, 1)).mean())
                          for pp in m.staged_predict_proba(X[hold])]
                self.best_iter = int(np.argmin(losses)) + 1
                self.m = clone(self.m).set_params(early_stopping=False, max_iter=self.best_iter)
        self.m.fit(X, y, sample_weight=sample_weight)
        self.classes_ = self.m.classes_
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(np.asarray(X, np.float32)[:, self.cols])


def hgb(y, seed, max_iter=300, lr=0.05, leaves=31):
    return SafeHGB(y, seed, max_iter, lr, leaves)


class GbmBelief:
    def __init__(self, arrays, meta, cfg, registry, ipw):
        self.cfg, self.meta = cfg, meta
        self.A = len(meta["actions"])
        self.targets = meta["targets"]
        self.w = objective_weights(cfg, self.targets)
        self.slot_action = np.asarray(arrays["slot_action"])
        self.slot_nb = np.asarray(arrays["slot_nb"])
        self.res_bin, self.res_val, self.tab = arrays["res_bin"], arrays["res_val"], arrays["tab"]
        self.M = cfg["eig"]["n_samples"]
        self.bmax = int(max(1, self.slot_nb.max()))
        self.ipw = ipw
        self.y = arrays["y"]
        self.bin_values = []
        self.normal = []
        for _, _, f in meta["slots"]:
            if f in registry.by_name:
                ff = registry.features[registry.by_name[f]]
                self.bin_values.append(np.nan_to_num(np.asarray(ff["bin_values"], float), nan=0.0))
                self.normal.append(ff["normal_bin"])
            else:
                self.bin_values.append(np.zeros(1))
                self.normal.append(0)
        self.normal = np.array(self.normal)
        rng = np.random.default_rng(cfg["eval"]["bootstrap_seed"] + 1)
        self.U = rng.random((len(self.tab), len(self.slot_action), self.M)).astype(np.float32)
        self.prior = eig_prior(cfg)
        self.last_gap = None

    def _hgb(self, seed, y):
        g = self.cfg["gbm"]
        return hgb(y, seed, g["max_iter"], g["learning_rate"], g["max_leaf_nodes"])

    def X(self, idx, res_val_revealed, acquired):
        return np.hstack([self.tab[idx], res_val_revealed, acquired.astype(np.float32)])

    def fit(self, train_idx, observed, log, seed=0):
        rng = np.random.default_rng(seed)
        reps = []
        for _ in range(self.cfg["gbm"]["aug_copies"]):
            p = rng.random((len(train_idx), 1))
            acq = observed[train_idx] & (rng.random((len(train_idx), self.A)) < p)
            reps.append((train_idx, acq))
        Xs = np.vstack([self.X(i, self.revealed_vals(i, a), a) for i, a in reps])
        Y = np.vstack([np.asarray(self.y[i]) for i, _ in reps])
        G = np.concatenate([np.asarray(i) for i, _ in reps])          # stay of every augmented row
        self.tmodels = []
        for t in range(Y.shape[1]):
            m = self._hgb(seed + t, Y[:, t])
            m.fit(Xs, Y[:, t], groups=G)
            self.tmodels.append(m)
        log.info("GBM target models fitted on %d augmented rows, %d features; iterations chosen on held-out "
                 "stays: %s", len(Xs), Xs.shape[1], [getattr(m, "best_iter", None) for m in self.tmodels])
        self.rmodels = []
        for s in range(len(self.slot_action)):
            ok = train_idx[self.res_bin[train_idx, s] >= 0]
            classes = np.unique(self.res_bin[ok, s]) if len(ok) else np.array([])
            if len(classes) < 2:
                self.rmodels.append(classes)                 # constant / unknown
                continue
            m = self._hgb(seed + 100 + s, self.res_bin[ok, s])
            w = self.ipw[ok, self.slot_action[s]]
            m.fit(self.tab[ok], self.res_bin[ok, s], sample_weight=w / w.mean())
            self.rmodels.append(m)
        return self

    def revealed_vals(self, idx, acquired):
        v = self.res_val[idx].copy()
        v[~acquired[:, self.slot_action]] = np.nan
        return v

    def tprobs(self, X):
        return np.stack([m.predict_proba(X)[:, 1] for m in self.tmodels], 1)

    def rprobs(self, idx):
        out = np.zeros((len(idx), len(self.slot_action), self.bmax))
        for s, m in enumerate(self.rmodels):
            nb = max(1, self.slot_nb[s])
            if isinstance(m, np.ndarray):
                if len(m) == 1:
                    out[:, s, int(m[0])] = 1.0
                else:
                    out[:, s, :nb] = 1.0 / nb
                continue
            out[:, s, m.classes_.astype(int)] = m.predict_proba(self.tab[idx])
        return out

    def target_probs(self, idx, acquired, state=None):
        return self.tprobs(self.X(idx, self.revealed_vals(idx, acquired), acquired))

    def eig(self, idx, acquired, state=None, shift=0.0, rf=None):
        idx = np.asarray(idx)
        base = self.revealed_vals(idx, acquired)
        p0 = self.tprobs(self.X(idx, base, acquired))
        H0 = entropy_np(p0, self.w)
        bins = sample_bins(self.rprobs(idx), self.U[idx], shift, np.broadcast_to(self.normal, (len(idx), len(self.normal))))
        N, M, A = len(idx), self.M, self.A
        out = np.full((N, A), -np.inf)
        gap = np.zeros((N, A))
        for a in range(A):
            ss = np.where(self.slot_action == a)[0]
            acq = acquired.copy()
            acq[:, a] = True
            Ps = []
            for m_ in range(M):
                v = base.copy()
                for s in ss:
                    bv = self.bin_values[s]
                    v[:, s] = bv[np.clip(bins[:, s, m_], 0, len(bv) - 1)]
                Ps.append(self.tprobs(self.X(idx, v, acq)))
            P = np.stack(Ps, 1)                                                   # (N, M, T)
            out[:, a] = mixture_eig(P, self.w, H0 if self.prior == "model" else None)
            gap[:, a] = martingale_gap(P, p0, self.w)
        out[acquired] = -np.inf
        gap[acquired] = np.nan
        self.last_gap = gap
        return out, p0


class NeutralEvaluator:
    """Independent evaluator for realised value: L2 logistic regression per target on
    [state, revealed result values, acquired flags] (median imputation + missingness indicators),
    fitted on the SELECT split, which neither CRAFT nor the GBM baseline uses for fitting.
    It is used only to judge recommendations, never to make them, so no recommender is scored by its
    own belief model."""

    def __init__(self, arrays, meta, cfg):
        self.cfg = cfg
        self.A = len(meta["actions"])
        self.slot_action = np.asarray(arrays["slot_action"])
        self.tab, self.res_val, self.y = arrays["tab"], arrays["res_val"], arrays["y"]

    def revealed_vals(self, idx, acquired):
        v = self.res_val[idx].copy()
        v[~acquired[:, self.slot_action]] = np.nan
        return v

    def X(self, idx, acquired):
        return np.hstack([self.tab[idx], self.revealed_vals(idx, acquired), acquired.astype(np.float32)])

    C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)

    def fit(self, fit_idx, observed, log, seed=0, copies=3):
        """v4: the L2 strength is chosen per target by 5-fold cross-validated log loss with folds by STAY
        (augmented copies of a stay stay in one fold), unless eval.neutral_C is a number. v3 used C = 0.1,
        which was over-confident on small fitting splits."""
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import GroupKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        rng = np.random.default_rng(seed)
        Xs, Ys = [], []
        for _ in range(copies):
            p = rng.random((len(fit_idx), 1))
            acq = observed[fit_idx] & (rng.random((len(fit_idx), self.A)) < p)
            Xs.append(self.X(fit_idx, acq))
            Ys.append(self.y[fit_idx])
        X, Y = np.vstack(Xs), np.vstack(Ys)
        G = np.tile(np.asarray(fit_idx), copies)
        cfg_C = self.cfg.get("eval", {}).get("neutral_C", "auto")
        pipe = lambda C: make_pipeline(SimpleImputer(strategy="median", add_indicator=True),  # noqa: E731
                                       StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        self.models, self.C = [], []
        for t in range(Y.shape[1]):
            yt = Y[:, t]
            if yt.min() == yt.max():
                self.models.append(float(yt.mean()))
                self.C.append(None)
                continue
            C = cfg_C
            if C == "auto" or C is None:
                C = 0.1
                if min(yt.sum(), len(yt) - yt.sum()) >= 5 * copies:
                    folds = list(GroupKFold(n_splits=5).split(X, yt, G))
                    best = np.inf
                    for c in self.C_GRID:
                        ll = []
                        for a, b in folds:
                            if yt[a].min() == yt[a].max():
                                continue
                            pr = np.clip(pipe(c).fit(X[a], yt[a]).predict_proba(X[b])[:, 1], 1e-6, 1 - 1e-6)
                            ll.append(-np.mean(yt[b] * np.log(pr) + (1 - yt[b]) * np.log(1 - pr)) * len(b))
                        v = np.sum(ll) / len(yt) if ll else np.inf
                        if v < best - 1e-9:
                            best, C = v, c
            self.models.append(pipe(float(C)).fit(X, yt))
            self.C.append(float(C))
        log.info("neutral evaluator fitted on %d stays (%d augmented rows); C per target: %s",
                 len(fit_idx), len(X), self.C)
        return self

    def target_probs(self, idx, acquired, state=None):
        X = self.X(np.asarray(idx), acquired)
        return np.stack([np.full(len(X), m) if isinstance(m, float) else m.predict_proba(X)[:, 1]
                         for m in self.models], 1)
