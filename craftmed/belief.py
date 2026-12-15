"""Belief models: target probabilities given (state + acquired results), result distributions and the
expected information gain (EIG) of each candidate test. Two implementations share one interface:

  CraftBelief  graph model (craftmed.model)
  GbmBelief    non-graph value-of-information baseline (craftmed.gbm)

EIG(a) = H(Y | s) - E_{r ~ p(r_a | s)} H(Y | s, a = r),  H = weighted sum of binary target entropies
(objective "differential") or the ACS entropy only (objective "acs").

v4 (eig.prior = "mixture", default): the prior belief of the EIG is the average of the posteriors over the
sampled results, p_bar_a = (1/M) sum_m p(y | s, a = r_m), so that
    EIG(a) = H(p_bar_a) - (1/M) sum_m H(p(y | s, a = r_m))
which is the mutual information I(Y; R_a | s) of the model's own joint distribution: it is >= 0 by
concavity of the entropy, and it is 0 when the result does not change the prediction, even if adding any
result token shifts the prediction (the failure that the belief-consistency penalty targeted).
eig.prior = "model" reproduces v3 (H(Y | s) from the state-only prediction; can be negative when the state-only
prediction and the posteriors are not coherent). The mean martingale gap |p_bar_a - p(y | s)| (weighted over
targets) is kept in `last_gap` as a diagnostic of that incoherence.
Monte-Carlo samples of r use fixed uniforms per stay (common random numbers), so differences between
states (e.g. counterfactual edits) are not driven by sampling noise.
"""

from __future__ import annotations

import numpy as np
import torch

EPS = 1e-6


def entropy_np(p, w):
    p = np.clip(p, EPS, 1 - EPS)
    return (-(p * np.log(p) + (1 - p) * np.log(1 - p)) * w).sum(-1)


def ce_np(y, p, w):
    p = np.clip(p, EPS, 1 - EPS)
    return (-(y * np.log(p) + (1 - y) * np.log(1 - p)) * w).sum(-1)


def mixture_eig(P, w, H0=None):
    """P: (..., M, T) posterior target probabilities over M sampled results.
    H0 given (v3 'model' prior): H0 - mean_m H(P_m); else mutual information H(mean_m P_m) - mean_m H(P_m)."""
    Hm = entropy_np(P, w).mean(-1)
    if H0 is not None:
        return H0 - Hm
    return np.maximum(entropy_np(P.mean(-2), w) - Hm, 0.0)       # >= 0 up to rounding


def martingale_gap(P, p0, w):
    """Weighted mean absolute difference between the averaged posterior and the state-only prediction."""
    return (np.abs(P.mean(-2) - p0) * w).sum(-1) / max(float(np.sum(w)), 1e-12)


def eig_prior(cfg):
    pr = cfg.get("eig", {}).get("prior", "mixture")
    if pr not in ("mixture", "model"):
        raise ValueError(f"eig.prior must be 'mixture' or 'model', not {pr!r}")
    return pr


def objective_weights(cfg, targets):
    w = np.array([cfg["targets"][t].get("weight", 1.0) for t in targets], float)
    if cfg["eig"]["objective"] == "acs":
        w = np.array([1.0 if t == "acs" else 0.0 for t in targets])
    return w


def sample_bins(rp, U, shift=0.0, normal=None):
    """rp: (..., S, B) probabilities; U: (..., S, M) uniforms -> (..., S, M) sampled bins."""
    if shift > 0:
        oh = np.zeros_like(rp)
        nb = np.clip(normal, 0, rp.shape[-1] - 1)
        np.put_along_axis(oh, np.broadcast_to(nb[..., None], rp.shape[:-1] + (1,)), 1.0, -1)
        rp = (1 - shift) * rp + shift * oh
    cdf = np.cumsum(rp, -1)
    cdf[..., -1] = 1.0 + 1e-9
    return (U[..., None, :] > cdf[..., :, None]).sum(-2)          # (..., S, M)


class CraftBelief:
    def __init__(self, model, arrays, meta, cfg, dev, registry):
        self.m, self.cfg, self.dev = model.eval(), cfg, dev
        self.A = len(meta["actions"])
        self.targets = meta["targets"]
        self.w = objective_weights(cfg, self.targets)
        self.slot_action = np.asarray(arrays["slot_action"])
        self.slot_offset = np.asarray(arrays["slot_offset"])
        self.slot_nb = np.asarray(arrays["slot_nb"])
        self.res_bin = arrays["res_bin"]
        self.state_cid, self.state_dt = arrays["state_cid"], arrays["state_dt"]
        self.subj = arrays["subject_id"]
        self.M = cfg["eig"]["n_samples"]
        self.bs = cfg["compute"]["infer_batch"]
        self.normal = np.array([registry.features[registry.by_name[f]]["normal_bin"] if f in registry.by_name else 0
                                for _, _, f in meta["slots"]])
        rng = np.random.default_rng(cfg["eval"]["bootstrap_seed"])
        self.U = rng.random((len(self.state_cid), len(self.slot_action), self.M)).astype(np.float32)
        self._rcache: dict = {}
        self.prior = eig_prior(cfg)
        self.last_gap = None

    # -------------------------------------------------------------- tensors
    def _t(self, x, dtype=torch.long):
        return torch.as_tensor(np.asarray(x), dtype=dtype, device=self.dev)

    def res_cid(self, bins):
        return np.where(bins >= 0, self.slot_offset + np.maximum(bins, 0), 0)

    @torch.no_grad()
    def rfeat(self, idx, state_cid=None, state_dt=None):
        """Retrieval features of (possibly edited) states; cached for unedited states."""
        if state_cid is None:
            miss = [i for i in idx if i not in self._rcache]
            for s in range(0, len(miss), self.bs):
                b = np.array(miss[s:s + self.bs])
                hs = self.m.encode(self._t(self.state_cid[b]), self._t(self.state_dt[b], torch.float32),
                                   torch.zeros(len(b), self.state_cid.shape[1], dtype=torch.long, device=self.dev))
                r = self.m.retrieve(hs, self._t(self.subj[b])).cpu().numpy()
                for j, i in enumerate(b):
                    self._rcache[int(i)] = r[j]
            return np.stack([self._rcache[int(i)] for i in idx])
        out = []
        for s in range(0, len(state_cid), self.bs):
            c = self._t(state_cid[s:s + self.bs])
            hs = self.m.encode(c, self._t(state_dt[s:s + self.bs], torch.float32), torch.zeros_like(c))
            out.append(self.m.retrieve(hs, self._t(self.subj[np.asarray(idx)[s:s + self.bs]])).cpu().numpy())
        return np.concatenate(out)

    @torch.no_grad()
    def state_embedding(self, state_cid, state_dt):
        out = []
        for s in range(0, len(state_cid), self.bs):
            c = self._t(state_cid[s:s + self.bs])
            out.append(self.m.encode(c, self._t(state_dt[s:s + self.bs], torch.float32), torch.zeros_like(c)))
        return torch.cat(out)

    @torch.no_grad()
    def probs(self, state_cid, state_dt, rescid, rfeat):
        """rescid: (N, S) concept ids of revealed results (0 = not revealed)."""
        tp, rp = [], []
        for s in range(0, len(state_cid), self.bs):
            sc = self._t(state_cid[s:s + self.bs])
            rc = self._t(rescid[s:s + self.bs])
            cid = torch.cat([sc, rc], 1)
            dt = torch.cat([self._t(state_dt[s:s + self.bs], torch.float32), torch.zeros_like(rc, dtype=torch.float32)], 1)
            acq = torch.cat([torch.zeros_like(sc), torch.ones_like(rc)], 1)
            tl, rl = self.m.head(self.m.encode(cid, dt, acq), self._t(rfeat[s:s + self.bs], torch.float32))
            tp.append(torch.sigmoid(tl / self.m.temp).cpu().numpy())
            rp.append(torch.softmax(rl, -1).cpu().numpy())
        return np.concatenate(tp), np.concatenate(rp)

    # -------------------------------------------------------------- public API
    def revealed(self, idx, acquired):
        """True results of the acquired actions: (N, S) concept ids."""
        b = self.res_bin[idx]
        keep = acquired[:, self.slot_action] & (b >= 0)
        return np.where(keep, self.res_cid(b), 0)

    def target_probs(self, idx, acquired, state=None):
        sc, sd = (self.state_cid[idx], self.state_dt[idx]) if state is None else state
        rf = self.rfeat(idx) if state is None else self.rfeat(idx, sc, sd)
        return self.probs(sc, sd, self.revealed(idx, acquired), rf)[0]

    def eig(self, idx, acquired, state=None, shift=0.0, rf=None):
        """(N, A) expected information gain; acquired actions get -inf."""
        idx = np.asarray(idx)
        sc, sd = (self.state_cid[idx], self.state_dt[idx]) if state is None else state
        if rf is None:
            rf = self.rfeat(idx) if state is None else self.rfeat(idx, sc, sd)
        base = self.revealed(idx, acquired)
        p0, rp = self.probs(sc, sd, base, rf)
        H0 = entropy_np(p0, self.w)
        bins = sample_bins(rp, self.U[idx], shift, np.broadcast_to(self.normal, rp.shape[:2]))   # (N,S,M)
        N, S, M, A = len(idx), len(self.slot_action), self.M, self.A
        out = np.full((N, A), -np.inf)
        gap = np.zeros((N, A))
        chunk = max(1, self.bs // (A * M))
        for s0 in range(0, N, chunk):
            sl = slice(s0, s0 + chunk)
            n = len(range(N)[sl])
            hyp = np.repeat(np.repeat(base[sl][:, None, None, :], A, 1), M, 2)           # (n,A,M,S)
            for a in range(A):
                ss = np.where((self.slot_action == a) & (self.slot_nb > 0))[0]
                if len(ss):
                    b = bins[sl][:, ss, :]                                                    # (n, s, M)
                    b = np.minimum(b, self.slot_nb[ss][None, :, None] - 1)              # v4.2: float rounding
                    cid = np.where(b >= 0, self.slot_offset[ss][None, :, None] + b, 0)
                    hyp[:, a, :, :][:, :, ss] = cid.transpose(0, 2, 1)
            rows = hyp.reshape(n * A * M, S)
            rep = lambda x: np.repeat(x, A * M, 0)                                         # noqa: E731
            p, _ = self.probs(rep(sc[sl]), rep(sd[sl]), rows, rep(rf[sl]))
            P = p.reshape(n, A, M, -1)
            out[sl] = mixture_eig(P, self.w, H0[sl, None] if self.prior == "model" else None)
            gap[sl] = martingale_gap(P, p0[sl][:, None, :], self.w)
        out[acquired] = -np.inf
        gap[acquired] = np.nan
        self.last_gap = gap
        return out, p0
