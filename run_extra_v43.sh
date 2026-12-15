#!/usr/bin/env bash
# CRAFT-Med v4.3: extra analyses of a finished run on the CPU (no training, no GPU).
#
#   bash run_extra_v43.sh --set project.run_tag=main_v4c_x --set extra.source_tag=main_v4c
#
# Reads processed arrays and checkpoints of extra.source_tag (read only). Writes only below
# outputs/{results,logs,export}/<run_tag>/ . Steps: 07 counterfactuals again (adds paired CIs and banded
# stability), 09 extra analyses, 08 export with privacy audit. Resumable (markers in logs/<tag>/done/).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
export CUDA_VISIBLE_DEVICES=""          # CPU only, whatever the config says
ARGS=(--set compute.device=cpu "$@")
LOGS="$($PY scripts/_paths.py "${ARGS[@]}")"
DONE="$LOGS/done"; mkdir -p "$DONE"
step() {
  local name="$1"; shift
  if [[ -f "$DONE/$name" ]]; then echo "== skip $name (done)"; return; fi
  echo "== $(date '+%F %T') START $name"
  "$@" 2>&1 | tee -a "$LOGS/run_extra_v43.out"
  touch "$DONE/$name"
  echo "== $(date '+%F %T') DONE  $name"
}
step 07_counterfactual_v43 $PY scripts/07_counterfactual.py "${ARGS[@]}"
step 09_extra              $PY scripts/09_extra.py "${ARGS[@]}"
rm -f "$DONE/08_report_v43"
step 08_report_v43         $PY scripts/08_report.py "${ARGS[@]}"
echo "Aggregate export (safe to share): CRAFT-Med/outputs/export/<run_tag>/CRAFTMed_Results_<date>.zip"
