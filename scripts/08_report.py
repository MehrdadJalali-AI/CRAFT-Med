#!/usr/bin/env python
"""Step 08: privacy-safe export of AGGREGATES ONLY (figures, SUMMARY.md and the export zip).

Every exported table has an explicit schema (craftmed/export_schema.py). Suppression covers direct
counts, denominators, complements and counts that can be rebuilt from rates x denominators or from sums
over related tables (craftmed/privacy.py). Figures and SUMMARY.md are built from the suppressed files
only. An independent audit re-checks exactly the exported files; the zip is written only if it passes.
A NEW folder outputs/export/<tag>/CRAFTMed_Results_<date>_<time>/ is written every time; existing
exports are never moved, overwritten or deleted. Nothing is written below results/."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from craftmed.common import PACKAGE_ROOT, Paths, config_from_args, parser, setup_logging  # noqa: E402
from craftmed.report import export_results  # noqa: E402


def main():
    cfg = config_from_args(parser(__doc__).parse_args())
    paths = Paths(cfg).ensure()
    log = setup_logging("08_report", cfg, paths)
    out = export_results(paths.results, paths.export, cfg, PACKAGE_ROOT / "configs" / "craftmed.yaml", log)
    for rel, why in out["excluded"]:
        log.warning("not exported: %s (%s)", rel, why)
    log.info("suppressed cells: %d in %d tables", sum(out["suppressed"].values()),
             sum(1 for v in out["suppressed"].values() if v))
    if out["problems"]:
        log.error("privacy audit FAILED (%d problems) -> no zip written; see %s", len(out["problems"]),
                  out["export_dir"] / "PRIVACY_AUDIT.txt")
        raise SystemExit(1)
    log.info("privacy audit passed; export written: %s (aggregates only)", out["zip"])


if __name__ == "__main__":
    main()
