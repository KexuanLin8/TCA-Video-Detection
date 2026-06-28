#!/usr/bin/env bash
set -euo pipefail

HELDOUT_LIST=("$@")
if [ "${#HELDOUT_LIST[@]}" -eq 0 ]; then
  HELDOUT_LIST=(Crafter Gen2 HotShot Lavie ModelScope MoonValley MorphStudio Show_1 Sora WildScrape)
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEMAMBA_ROOT="${DEMAMBA_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
CODE_ROOT="${CODE_ROOT:-$(cd "${DEMAMBA_ROOT}/.." && pwd)}"
D3_ROOT="${D3_ROOT:-${CODE_ROOT}/D3}"
OUT_ROOT="${OUT_ROOT:-${CODE_ROOT}/outputs/temporal_adapter_loo}"

mkdir -p "${OUT_ROOT}"

for heldout in "${HELDOUT_LIST[@]}"; do
  echo "========== Temporal Adapter LOO ${heldout} =========="
  out_dir="${OUT_ROOT}/${heldout}"
  mkdir -p "${out_dir}"

  cd "${DEMAMBA_ROOT}"
  python tools/build_genvideo_demamba_csv.py --heldout "${heldout}"

  config_path="configs/XCLIP_DeMamba_4090_loo_${heldout}.yaml"
  checkpoint="results/XCLIP_DeMamba_4090_LOO_${heldout}/best_acc.pth"
  if [ ! -f "${checkpoint}" ]; then
    echo "Missing checkpoint: ${checkpoint}" >&2
    exit 1
  fi

  CUDA_VISIBLE_DEVICES=0 python tools/export_demamba_scores_csv.py \
    --config "${config_path}" \
    --checkpoint "${checkpoint}" \
    --csv GenVideo/datasets/train.csv \
    --out "${out_dir}/demamba_train.csv" \
    2>&1 | tee "${out_dir}/export_demamba_train.log"

  CUDA_VISIBLE_DEVICES=0 python tools/export_demamba_scores_csv.py \
    --config "${config_path}" \
    --checkpoint "${checkpoint}" \
    --csv GenVideo/datasets/val_id.csv \
    --out "${out_dir}/demamba_val.csv" \
    2>&1 | tee "${out_dir}/export_demamba_val.log"

  CUDA_VISIBLE_DEVICES=0 python tools/export_demamba_scores_csv.py \
    --config "${config_path}" \
    --checkpoint "${checkpoint}" \
    --csv GenVideo/datasets/val_ood.csv \
    --out "${out_dir}/demamba_test.csv" \
    2>&1 | tee "${out_dir}/export_demamba_test.log"

  cd "${D3_ROOT}"
  CUDA_VISIBLE_DEVICES=0 python export_ptcd_features.py \
    --input-csv "${out_dir}/demamba_train.csv" \
    --out "${out_dir}/features_train.csv" \
    --gpu-id 0 \
    --loss l2 \
    --encoder XCLIP-16 \
    2>&1 | tee "${out_dir}/export_features_train.log"

  CUDA_VISIBLE_DEVICES=0 python export_ptcd_features.py \
    --input-csv "${out_dir}/demamba_val.csv" \
    --out "${out_dir}/features_val.csv" \
    --gpu-id 0 \
    --loss l2 \
    --encoder XCLIP-16 \
    2>&1 | tee "${out_dir}/export_features_val.log"

  CUDA_VISIBLE_DEVICES=0 python export_ptcd_features.py \
    --input-csv "${out_dir}/demamba_test.csv" \
    --out "${out_dir}/features_test.csv" \
    --gpu-id 0 \
    --loss l2 \
    --encoder XCLIP-16 \
    2>&1 | tee "${out_dir}/export_features_test.log"

  cd "${DEMAMBA_ROOT}"
  python tools/train_temporal_adapter.py \
    --heldout "${heldout}" \
    --train-demamba "${out_dir}/demamba_train.csv" \
    --train-features "${out_dir}/features_train.csv" \
    --val-demamba "${out_dir}/demamba_val.csv" \
    --val-features "${out_dir}/features_val.csv" \
    --test-demamba "${out_dir}/demamba_test.csv" \
    --test-features "${out_dir}/features_test.csv" \
    --out-dir "${out_dir}" \
    --d3-positive real \
    --select-metric ap \
    --constraint acc_facc \
    --constraint-tol 0.0 \
    --seed 42 \
    --bootstrap 1000 \
    2>&1 | tee "${out_dir}/adapter.log"
done

python tools/summarize_temporal_adapter_loo.py --root "${OUT_ROOT}" --out "${OUT_ROOT}/summary.csv"
