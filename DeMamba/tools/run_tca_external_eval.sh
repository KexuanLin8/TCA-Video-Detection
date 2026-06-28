#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
  echo "Usage: $0 <adapter_heldout_name> <external_name> <external_csv>" >&2
  echo "Example: $0 WildScrape OpenSet_KlingHunyuan /path/to/external_kling_hunyuan.csv" >&2
  exit 1
fi

ADAPTER_HELDOUT="$1"
EXTERNAL_NAME="$2"
EXTERNAL_CSV="$3"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEMAMBA_ROOT="${DEMAMBA_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
CODE_ROOT="${CODE_ROOT:-$(cd "${DEMAMBA_ROOT}/.." && pwd)}"
D3_ROOT="${D3_ROOT:-${CODE_ROOT}/D3}"
ADAPTER_DIR="${ADAPTER_DIR:-${CODE_ROOT}/outputs/temporal_adapter_loo/${ADAPTER_HELDOUT}}"
OUT_DIR="${OUT_DIR:-${CODE_ROOT}/outputs/tca_external/${ADAPTER_HELDOUT}/${EXTERNAL_NAME}}"

mkdir -p "${OUT_DIR}"

cd "${DEMAMBA_ROOT}"
config_path="configs/XCLIP_DeMamba_4090_loo_${ADAPTER_HELDOUT}.yaml"
checkpoint="results/XCLIP_DeMamba_4090_LOO_${ADAPTER_HELDOUT}/best_acc.pth"

if [ ! -f "${checkpoint}" ]; then
  echo "Missing checkpoint: ${checkpoint}" >&2
  exit 1
fi
if [ ! -f "${ADAPTER_DIR}/adapter_model.json" ]; then
  echo "Missing adapter: ${ADAPTER_DIR}/adapter_model.json" >&2
  echo "Run tools/run_temporal_adapter_loo.sh ${ADAPTER_HELDOUT} first." >&2
  exit 1
fi
if [ ! -f "${EXTERNAL_CSV}" ]; then
  echo "Missing external CSV: ${EXTERNAL_CSV}" >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES=0 python tools/export_demamba_scores_csv.py \
  --config "${config_path}" \
  --checkpoint "${checkpoint}" \
  --csv "${EXTERNAL_CSV}" \
  --out "${OUT_DIR}/demamba_external.csv" \
  2>&1 | tee "${OUT_DIR}/export_demamba_external.log"

cd "${D3_ROOT}"
CUDA_VISIBLE_DEVICES=0 python export_ptcd_features.py \
  --input-csv "${OUT_DIR}/demamba_external.csv" \
  --out "${OUT_DIR}/features_external.csv" \
  --gpu-id 0 \
  --loss l2 \
  --encoder XCLIP-16 \
  2>&1 | tee "${OUT_DIR}/export_features_external.log"

cd "${DEMAMBA_ROOT}"
python tools/eval_temporal_adapter.py \
  --adapter-dir "${ADAPTER_DIR}" \
  --test-demamba "${OUT_DIR}/demamba_external.csv" \
  --test-features "${OUT_DIR}/features_external.csv" \
  --out-dir "${OUT_DIR}" \
  2>&1 | tee "${OUT_DIR}/external_eval.log"

echo "Saved external evaluation to ${OUT_DIR}"
