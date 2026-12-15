"""CRAFT model: heterogeneous visit-concept graph attention + visit-visit case retrieval.

  * visit-concept graph: a visit node attends over its concept nodes (feature x value bin; node types:
    demographic, triage, vital, complaint, disease, medication, lab, history lab, ECG). Edge features:
    node type, "acquired" flag and a Time2Vec encoding of the hours between availability and decision.
  * visit-visit graph: the presentation (state-only) embedding retrieves the k most similar TRAINING
    visits of other patients; their embeddings and outcome vectors are aggregated with attention.
  * heads: differential-diagnosis targets (multi-label) and the result distribution of every test
    result slot (value bin), which supplies the predictive distribution for value of information.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Time2Vec(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(1, 1)
        self.per = nn.Linear(1, d - 1)

    def forward(self, t):                                   # t: hours >= 0
        t = torch.log1p(t.clamp(min=0)).unsqueeze(-1)
        return torch.cat([self.lin(t), torch.sin(self.per(t))], -1)


class CraftModel(nn.Module):
    def __init__(self, n_concepts: int, concept_type, n_targets: int, slot_nb, cfg: dict,
                 use_time: bool = True, use_retrieval: bool = True):
        super().__init__()
        m = cfg["model"]
        d = m["d_model"]
        self.d, self.k, self.tau = d, m["k_neighbors"], m["retrieval_tau"]
        self.use_time, self.use_retrieval = use_time, use_retrieval
        self.register_buffer("concept_type", torch.as_tensor(concept_type, dtype=torch.long))
        nb = torch.as_tensor(slot_nb, dtype=torch.long)
        self.register_buffer("slot_nb", nb)
        self.bmax = int(max(1, nb.max().item()))
        self.S = len(nb)
        self.emb = nn.Embedding(n_concepts, d, padding_idx=0)
        self.type_emb = nn.Embedding(int(self.concept_type.max().item()) + 1, d)
        self.acq_emb = nn.Embedding(2, d)
        self.t2v = Time2Vec(d)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, m["n_heads"], 4 * d, m["dropout"], batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, m["n_layers"], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.lab = nn.Linear(n_targets, d)
        self.trunk = nn.Sequential(nn.Linear(3 * d, 2 * d), nn.GELU(), nn.Dropout(m["dropout"]), nn.Linear(2 * d, d),
                                   nn.GELU())
        self.target_head = nn.Linear(d, n_targets)
        self.result_head = nn.Linear(d, self.S * self.bmax)
        self.register_buffer("temp", torch.ones(n_targets))
        self.register_buffer("bank_h", torch.zeros(0, d))
        self.register_buffer("bank_y", torch.zeros(0, n_targets))
        self.register_buffer("bank_subj", torch.zeros(0, dtype=torch.long))
        mask = torch.arange(self.bmax).unsqueeze(0) >= nb.unsqueeze(1)          # invalid classes
        self.register_buffer("cls_mask", mask)

    # ------------------------------------------------------------------ graph encoder
    check_index = False                                     # v4.2: set by compute.check_index (debugging)

    def encode(self, cid, dt, acq):
        if self.check_index:
            lo, hi = int(cid.min()), int(cid.max())
            if lo < 0 or hi >= self.emb.num_embeddings:
                raise IndexError(f"concept id out of range: min {lo}, max {hi}, vocabulary {self.emb.num_embeddings}")
        x = self.emb(cid) + self.type_emb(self.concept_type[cid]) + self.acq_emb(acq)
        if self.use_time:
            x = x + self.t2v(dt)
        x = torch.cat([self.cls.expand(len(cid), -1, -1), x], 1)
        pad = torch.cat([torch.zeros(len(cid), 1, dtype=torch.bool, device=cid.device), cid == 0], 1)
        return self.norm(self.encoder(x, src_key_padding_mask=pad)[:, 0])

    # ------------------------------------------------------------------ case retrieval
    def retrieve(self, h_state, subj=None):
        B = len(h_state)
        if not self.use_retrieval or len(self.bank_h) == 0:
            return torch.zeros(B, 2 * self.d, device=h_state.device)
        q = F.normalize(self.q(h_state), dim=-1)
        keys = F.normalize(self.q(self.bank_h), dim=-1)
        sim = q @ keys.T
        if subj is not None:
            sim = sim.masked_fill(subj.unsqueeze(1) == self.bank_subj.unsqueeze(0), -1e4)
        k = min(self.k, sim.shape[1])
        top, idx = sim.topk(k, dim=1)
        w = torch.softmax(top / self.tau, dim=1).unsqueeze(-1)
        r = (w * self.v(self.bank_h[idx])).sum(1)
        ylab = (w * self.bank_y[idx]).sum(1)
        return torch.cat([r, self.lab(ylab)], -1)

    def neighbours(self, h_state, k: int):
        """Cosine similarity to the k nearest training visits (used for plausibility)."""
        q = F.normalize(self.q(h_state), dim=-1)
        keys = F.normalize(self.q(self.bank_h), dim=-1)
        return (q @ keys.T).topk(min(k, len(keys)), dim=1).values.mean(1)

    # ------------------------------------------------------------------ heads
    def head(self, h, rfeat):
        z = self.trunk(torch.cat([h, rfeat], -1))
        tl = self.target_head(z)
        rl = self.result_head(z).view(len(z), self.S, self.bmax).masked_fill(self.cls_mask, -1e4)
        return tl, rl

    def forward(self, cid, dt, acq, state_cid, state_dt, subj=None, rfeat=None):
        if rfeat is None:
            hs = self.encode(state_cid, state_dt, torch.zeros_like(state_cid))
            rfeat = self.retrieve(hs, subj)
        return self.head(self.encode(cid, dt, acq), rfeat)

    @torch.no_grad()
    def set_bank(self, h, y, subj):
        self.bank_h = h.detach().clone()
        self.bank_y = y.detach().clone().float()
        self.bank_subj = subj.detach().clone().long()
