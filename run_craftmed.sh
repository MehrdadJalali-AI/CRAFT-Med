#!/usr/bin/env bash
# CRAFT-Med: one command runs every step (resumable; finished steps are skipped).
#
#   bash run_craftmed.sh                 # full run on the real data (run_tag main)
#   bash run_craftmed.sh --smoke         # quick end-to-end check on a 3,000-patient subsample (run_tag smoke)
#   bash run_craftmed.sh --set eval.bootstrap_n=200      # any config override
#
# Re-run a finished step:  rm CRAFT-Med/outputs/logs/<run_tag>/done/<step>
# Reads only ~/vault/Sabzevari/data/... ; writes only ~/vault/Sabzevari/CRAFT-Med/outputs/...
set -euo pipefail
cd "$(dirname "$0")"
ARGS=()
for a in "$@"; do
  if [[ "$a" == "--smoke" ]]; then ARGS+=(--extra-config configs/smoke.yaml); else ARGS+=("$a"); fi
done

# environment of the ACS project (same packages); fall back to the current python
if [[ -z "${CONDA_PREFIX:-}" && -d "$HOME/vault/Sabzevari/env" ]]; then
  if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"; conda activate "$HOME/vault/Sabzevari/env" || true
  fi
fi
PY="${PYTHON:-python}"
$PY - <<'PYEOF'
import importlib.util, sys
missing = [m for m in ("numpy", "pandas", "pyarrow", "scipy", "sklearn", "torch", "yaml", "matplotlib")
           if importlib.util.find_spec(m) is None]
if missing:
    sys.exit("missing python packages: " + ", ".join(missing) + "  (activate ~/vault/Sabzevari/env)")
import torch
print("python", sys.version.split()[0], "| torch", torch.__version__, "| GPU:", torch.cuda.is_available())
PYEOF

LOGS="$($PY scripts/_paths.py ${ARGS[@]+"${ARGS[@]}"})"
DONE="$LOGS/done"; mkdir -p "$DONE"
step() {
  local name="$1"; shift
  if [[ -f "$DONE/$name" ]]; then echo "== skip $name (done)"; return; fi
  echo "== $(date '+%F %T') START $name"
  "$@" 2>&1 | tee -a "$LOGS/run_craftmed.out"
  touch "$DONE/$name"
  echo "== $(date '+%F %T') DONE  $name"
}
step 00_check         $PY scripts/00_check.py ${ARGS[@]+"${ARGS[@]}"}
step 01_build         $PY scripts/01_build.py ${ARGS[@]+"${ARGS[@]}"}
step 02_encode        $PY scripts/02_encode.py ${ARGS[@]+"${ARGS[@]}"}
step 03_propensity    $PY scripts/03_propensity.py ${ARGS[@]+"${ARGS[@]}"}
step 04_train_craft   $PY scripts/04_train_craft.py ${ARGS[@]+"${ARGS[@]}"}
step 05_train_gbm     $PY scripts/05_train_gbm.py ${ARGS[@]+"${ARGS[@]}"}
step 06_evaluate      $PY scripts/06_evaluate.py ${ARGS[@]+"${ARGS[@]}"}
step 07_counterfactual $PY scripts/07_counterfactual.py ${ARGS[@]+"${ARGS[@]}"}
rm -f "$DONE/08_report"
step 08_report        $PY scripts/08_report.py ${ARGS[@]+"${ARGS[@]}"}
echo
echo "Finished. Summary: $(dirname "$LOGS")/../../results/*/SUMMARY.md"
echo "Aggregate export (safe to share): CRAFT-Med/outputs/export/<run_tag>/CRAFTMed_Results_<date>.zip"
