#!/usr/bin/env bash
set -euo pipefail

HELDOUT_LIST=("$@")
if [ "${#HELDOUT_LIST[@]}" -eq 0 ]; then
  HELDOUT_LIST=(Crafter Gen2 HotShot Lavie ModelScope MoonValley MorphStudio Show_1 Sora WildScrape)
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEMAMBA_ROOT="${DEMAMBA_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
CODE_ROOT="${CODE_ROOT:-$(cd "${DEMAMBA_ROOT}/.." && pwd)}"
SOURCE_ROOT="${SOURCE_ROOT:-${CODE_ROOT}/outputs/temporal_adapter_loo}"
OUT_ROOT="${OUT_ROOT:-${CODE_ROOT}/outputs/tca_ablation_loo}"

mkdir -p "${OUT_ROOT}"

for heldout in "${HELDOUT_LIST[@]}"; do
  echo "========== TCA Ablation LOO ${heldout} =========="
  src_dir="${SOURCE_ROOT}/${heldout}"
  out_dir="${OUT_ROOT}/${heldout}"
  mkdir -p "${out_dir}"

  for f in demamba_train.csv demamba_val.csv demamba_test.csv features_train.csv features_val.csv features_test.csv; do
    if [ ! -f "${src_dir}/${f}" ]; then
      echo "Missing ${src_dir}/${f}" >&2
      echo "Run tools/run_temporal_adapter_loo.sh first, or copy the exported CSVs into ${src_dir}." >&2
      exit 1
    fi
  done

  cd "${DEMAMBA_ROOT}"
  python tools/train_tca_ablation.py \
    --heldout "${heldout}" \
    --train-demamba "${src_dir}/demamba_train.csv" \
    --train-features "${src_dir}/features_train.csv" \
    --val-demamba "${src_dir}/demamba_val.csv" \
    --val-features "${src_dir}/features_val.csv" \
    --test-demamba "${src_dir}/demamba_test.csv" \
    --test-features "${src_dir}/features_test.csv" \
    --out-dir "${out_dir}" \
    --d3-positive real \
    --select-metric ap \
    --constraint acc_facc \
    --constraint-tol 0.0 \
    --seed 42 \
    2>&1 | tee "${out_dir}/ablation.log"
done

python "${DEMAMBA_ROOT}/tools/summarize_tca_ablation_loo.py" \
  --root "${OUT_ROOT}" \
  --out "${OUT_ROOT}/summary.csv"
