"""v4.3: extra analyses (synthetic only)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftmed import export_schema as XS  # noqa: E402
from craftmed.evaluate import fast_auc  # noqa: E402


def test_fast_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.random(500) < 0.2
    p = np.round(rng.random(500), 1)            # many ties
    assert abs(fast_auc(y, p) - roc_auc_score(y, p)) < 1e-12
    assert np.isnan(fast_auc(np.zeros(5), np.arange(5)))


def test_every_extra_table_has_a_schema():
    for rel in ["extra/T0/test/X1_ranking.csv", "extra/T0/test/X1_ranking_nockmb.csv",
                "extra/T0/test_temporal/X2_curve_stats.csv", "extra/T0/test/X2_curve_stats_nockmb.csv",
                "extra/T0/test/X2_auroc.csv", "extra/T0/test/X2_auroc_nockmb.csv",
                "extra/T0/test/X3_rule_out.csv", "extra/T0/test/X3_rule_out_nockmb.csv",
                "extra/T0/test/X5_seed_stability.csv", "cf/T0/X7_cf_paired.csv", "cf/T0/X7_cf_stability_band.csv"]:
        sch, pv = XS.match(rel, XS.CSV_SCHEMAS)
        assert sch is not None, rel
        if rel.startswith("extra/"):
            assert pv["D"] == "T0" and pv["split"] in ("test", "test_temporal")
    assert XS.match("cf_rows/T0/E7_rows.parquet", XS.CSV_SCHEMAS)[0] is None   # per-row file never exported


def _band(lost, slots, k=10):
    W = 2 * k
    if lost == 0:
        return 1.0, 1.0
    B = int(np.ceil(lost / W)) * W
    return max(0.0, 1 - B / slots), 1 - max(B - W + 1, 1) / slots


def test_stability_band_never_pins_a_small_number_of_lost_slots():
    slots = 638
    for lost in range(1, 60):
        lo, hi = _band(lost, slots)
        n_lo, n_hi = round((1 - hi) * slots), round((1 - lo) * slots)     # lost slots compatible with the band
        assert n_lo <= lost <= n_hi
        assert n_hi - n_lo + 1 >= 20                                       # at least 2 x min_cell values
    assert _band(0, slots) == (1.0, 1.0)


def test_band_matches_step07_helper(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("s07", Path(__file__).resolve().parents[1] / "scripts/07_counterfactual.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rows = []
    for i in range(300):
        for meth in ("craft_beam", "greedy_saliency"):
            rows.append({"stay": i, "subject": i // 2, "method": meth, "action": "TROP",
                         "valid": bool(i % 3) if meth == "craft_beam" else bool(i % 2),
                         "stability": 0.5 if i in (1, 2, 4) else 1.0})
    df = pd.DataFrame(rows)
    cfg = {"eval": {"bootstrap_n": 50, "bootstrap_seed": 1}, "min_cell": 10,
           "cf": {"methods": ["craft_beam", "greedy_saliency"]}}

    class L:
        def info(self, *a):
            pass
    m.extra_cf_tables(df, tmp_path, tmp_path / "rows", cfg, 3, L())
    band = pd.read_csv(tmp_path / "X7_cf_stability_band.csv").set_index("method")
    lo, hi = band.loc["craft_beam", ["stability_band_lo", "stability_band_hi"]]
    exact = 1 - 2 / (200 * 2)            # craft_beam: 200 valid, stays 1, 2 lost one slot each (4 is invalid)
    assert lo <= exact <= hi and hi - lo > 0.04
    pr = pd.read_csv(tmp_path / "X7_cf_paired.csv")
    assert abs(pr.loc[0, "ref_minus_this"] - (200 / 300 - 150 / 300)) < 1e-9
    assert pr.loc[0, "diff_lo"] <= pr.loc[0, "ref_minus_this"] <= pr.loc[0, "diff_hi"]
