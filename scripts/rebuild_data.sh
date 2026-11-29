#!/usr/bin/env bash
# Rebuild every derived dataset from data/raw/ (REPRODUCIBILITY.md section 3,
# steps 2-9). CPU only; safe to run on battery. Stops at the first failing
# step, except the strict re-audit, whose exit 1 on the residual valid<->test
# overlap is expected and documented.
#
#   bash scripts/rebuild_data.sh [python]      # default: .venv/Scripts/python
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${1:-.venv/Scripts/python}"
mkdir -p artifacts/reports

step() {
  local name="$1"; shift
  echo "=== [$(date +%H:%M:%S)] $name"
  "$PY" "$@"
  local code=$?
  echo "=== [$(date +%H:%M:%S)] $name -> exit $code"
  return $code
}

step "2 inspect"      -m backend.ml.preprocessing.inspect_dataset || exit 1
step "3 audit raw"    -m backend.ml.preprocessing.audit_splits --dir data/raw \
                        --json artifacts/reports/leakage_raw.json || exit 1
step "4 preprocess"   -m backend.ml.preprocessing.preprocess_primevul || exit 1
step "5 clean leaks"  -m backend.ml.preprocessing.clean_split_duplicates \
                        --in-dir data/processed --out-dir data/processed_clean \
                        --dimensions exact_code normalized_code hash idx big_vul_idx commit_id || exit 1
step "6 re-audit"     -m backend.ml.preprocessing.audit_splits --dir data/processed_clean \
                        --strict --json artifacts/reports/leakage_clean.json
echo "    (exit 1 above is expected: residual valid<->test overlap, documented)"
step "7 balance"      -m backend.ml.preprocessing.balance_dataset --dir data/processed_clean || exit 1
step "8 chunk"        -m backend.ml.preprocessing.chunk_dataset \
                        --in-dir data/processed_clean --out-dir data/chunked || exit 1
step "9 undersample"  -m backend.ml.preprocessing.undersample_chunked --ratio 10 || exit 1
echo "=== DATA REBUILD COMPLETE"
