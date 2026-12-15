"""v4.1: a non-finite result head must not produce out-of-range concept ids (CUDA gather assert)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftmed.model import CraftModel  # noqa: E402
from craftmed.train import Batch, losses  # noqa: E402


def _toy():
    rng = np.random.default_rng(0)
    n, L, A = 32, 6, 2
    slot_action = np.array([0, 0, 1])
    slot_nb = np.array([3, 5, 2])
    slot_offset = np.array([20, 23, 28])
    n_concepts = 30
    arrays = {"state_cid": rng.integers(1, 20, (n, L)), "state_dt": rng.random((n, L)),
              "res_bin": np.stack([rng.integers(0, k, n) for k in slot_nb], 1), "slot_offset": slot_offset,
              "observed": np.ones((n, A), bool), "y": (rng.random((n, 2)) < .3).astype(float),
              "subject_id": np.arange(n), "slot_action": slot_action}
    cfg = {"model": {"d_model": 16, "n_layers": 1, "n_heads": 2, "dropout": 0.0, "k_neighbors": 3,
                     "retrieval_tau": 0.1}}
    m = CraftModel(n_concepts, np.zeros(n_concepts, int), 2, slot_nb, cfg)
    return m, Batch(arrays, "cpu"), n, A, n_concepts


def test_nan_result_head_does_not_break_consistency_sampling():
    m, B, n, A, n_concepts = _toy()
    with torch.no_grad():
        m.result_head.weight.fill_(float("nan"))
    lt, lr, loss = losses(m, B, torch.arange(n), torch.zeros(n, A, dtype=torch.bool), torch.ones(n, 3), 0.5, 1.0)
    assert not torch.isfinite(loss)            # reported as non-finite (skipped by train), no index error


def test_sampled_bins_stay_inside_each_slot():
    m, B, n, A, n_concepts = _toy()
    seen = []
    orig = m.encode

    def spy(cid, dt, acq):
        seen.append(int(cid.max()))
        return orig(cid, dt, acq)
    m.encode = spy
    for _ in range(20):
        losses(m, B, torch.arange(n), torch.zeros(n, A, dtype=torch.bool), torch.ones(n, 3), 0.5, 1.0)
    assert max(seen) < n_concepts


def test_all_actions_revealed_does_not_create_out_of_vocab_ids():
    """v4.2: when every action of a stay is revealed, the consistency penalty used to pick a revealed action
    (weights 1e-6) and ADD a sampled result id onto the revealed id -> id beyond the vocabulary."""
    m, B, n, A, n_concepts = _toy()
    seen = []
    orig = m.encode

    def spy(cid, dt, acq):
        seen.append(int(cid.max()))
        return orig(cid, dt, acq)
    m.encode = spy
    for _ in range(5):
        losses(m, B, torch.arange(n), torch.ones(n, A, dtype=torch.bool), torch.ones(n, 3), 0.5, 1.0)
    assert max(seen) < n_concepts
