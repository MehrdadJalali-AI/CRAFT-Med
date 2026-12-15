"""v4: coherent EIG (mixture prior), diagnostics and readiness gates. Synthetic numbers only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftmed.belief import entropy_np, martingale_gap, mixture_eig  # noqa: E402
from craftmed import export_schema as XS  # noqa: E402

W = np.ones(3)


def test_mixture_eig_is_nonnegative():
    rng = np.random.default_rng(0)
    P = rng.random((500, 8, 3))
    assert (mixture_eig(P, W) >= 0).all()


def test_uninformative_result_has_zero_eig_even_if_it_shifts_the_prediction():
    p0 = np.array([[0.2, 0.3, 0.1]])
    P = np.repeat(np.array([[[0.6, 0.3, 0.1]]]), 8, 1)          # same posterior for every sampled result
    assert np.allclose(mixture_eig(P, W), 0.0)
    v3 = mixture_eig(P, W, entropy_np(p0, W))                   # v3: H(p0) - mean H(posterior) != 0
    assert abs(v3[0]) > 0.05
    assert martingale_gap(P, p0, W)[0] > 0.1


def test_incoherent_v3_prior_can_be_negative_but_mixture_is_not():
    p0 = np.array([[0.5, 0.5, 0.5]])                            # very uncertain state-only prediction
    P = np.stack([np.full(3, 0.05), np.full(3, 0.1)])[None]   # confident posteriors that ignore p0
    assert mixture_eig(P, W, entropy_np(p0, W))[0] > 0
    p0 = np.array([[0.01, 0.01, 0.01]])                         # over-confident prior
    P = np.stack([np.full(3, 0.4), np.full(3, 0.6)])[None]
    assert mixture_eig(P, W, entropy_np(p0, W))[0] < 0          # v3 form: negative
    assert mixture_eig(P, W)[0] >= 0


def test_informative_result_has_positive_eig():
    P = np.stack([np.full(3, 0.05), np.full(3, 0.95)])[None]
    assert mixture_eig(P, W)[0] > 1.0


def test_new_columns_and_table_have_export_schemas():
    names = {sch.name: sch for _, sch in XS.CSV_SCHEMAS}
    assert "E0_belief_quality" in names
    cols = names["E6_eig_by_action"].columns
    assert "mean_gap_craft" in cols and "mean_gap_gbm" in cols


def test_readiness_gates_from_released_tables(tmp_path):
    from craftmed.report import readiness_gates
    d = tmp_path / "eval" / "T0" / "test"
    d.mkdir(parents=True)
    pd.DataFrame({"evaluator": ["prevalence", "neutral", "craft", "gbm"], "ce_state": [1.5, 1.9, 1.6, "suppressed"],
                  "ce_all_performed": 1, "entropy_state": 1, "ce_state_minus_prevalence": 0}).to_csv(
        d / "E0_belief_quality.csv", index=False)
    pd.DataFrame({"action": list("ABCD"), "mean_eig_craft": [0.1, 0.0, 0.2, 0.01],
                  "mean_eig_gbm": [0.1, -0.2, 0.1, 0.0]}).to_csv(d / "E6_eig_by_action.csv", index=False)
    rows = [{"evaluator": "neutral", "metric": "ndcg@3", "recommender": r, "mean": m}
            for r, m in (("craft_eig", 0.6), ("popularity", 0.62), ("random", 0.7))]
    pd.DataFrame(rows).to_csv(d / "E1_ranking.csv", index=False)
    pd.DataFrame({"recommender": "craft_eig", "action": list("ABCD"), "in_topK_frac": [1, 1, 1, "suppressed"]}).to_csv(
        d / "E6_recommendation_frequency.csv", index=False)
    cfg = {"decisions": ["T0"], "eval": {"top_k": 3}}
    md = "\n".join(readiness_gates(tmp_path, cfg))
    assert "| T0 test | craft cross-entropy below prevalence-only baseline | FAIL |" in md
    assert "| T0 test | neutral cross-entropy below prevalence-only baseline | FAIL |" in md
    assert "| T0 test | gbm cross-entropy below prevalence-only baseline | n/a |" in md
    assert "| T0 test | mean_eig_craft >= 0 for every action | PASS |" in md
    assert "| T0 test | mean_eig_gbm >= 0 for every action | FAIL |" in md
    assert "random has the lowest neutral NDCG@3 | FAIL |" in md
    assert "effective number of actions > 3.5) | FAIL |" in md


def test_gbm_early_stopping_uses_held_out_stays_not_copies():
    from craftmed.gbm import SafeHGB
    rng = np.random.default_rng(0)
    n = 400
    X = rng.normal(size=(n, 5))
    y = (rng.random(n) < 1 / (1 + np.exp(-X[:, 0]))).astype(int)
    Xc, yc, g = np.vstack([X] * 3), np.concatenate([y] * 3), np.tile(np.arange(n), 3)
    m = SafeHGB(yc, 0, max_iter=300).fit(Xc, yc, groups=g)
    assert m.best_iter is not None and m.best_iter < 300          # stopped on held-out stays
    p = m.predict_proba(X)[:, 1]
    assert np.isfinite(p).all()


def test_neutral_C_is_chosen_by_grouped_cv():
    import logging
    from craftmed.gbm import NeutralEvaluator
    rng = np.random.default_rng(1)
    n, A = 300, 2
    arrays = {"slot_action": np.array([0, 1]), "tab": rng.normal(size=(n, 4)).astype(np.float32),
              "res_val": rng.normal(size=(n, 2)), "y": (rng.random((n, 2)) < 0.3).astype(float)}
    cfg = {"eval": {"neutral_C": "auto"}}
    ne = NeutralEvaluator(arrays, {"actions": ["A", "B"]}, cfg).fit(np.arange(n), np.ones((n, A), bool),
                                                                      logging.getLogger("t"))
    assert all(c in NeutralEvaluator.C_GRID for c in ne.C)
    assert ne.C[0] <= 0.1                                        # noise only -> strong regularisation
