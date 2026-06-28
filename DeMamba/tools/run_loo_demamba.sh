#!/usr/bin/env bash
set -euo pipefail

HELDOUT_LIST=("$@")
if [ "${#HELDOUT_LIST[@]}" -eq 0 ]; then
  HELDOUT_LIST=(Crafter Gen2 HotShot Lavie ModelScope MoonValley MorphStudio Show_1 Sora WildScrape)
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEMAMBA_ROOT="${DEMAMBA_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
CODE_ROOT="${CODE_ROOT:-$(cd "${DEMAMBA_ROOT}/.." && pwd)}"
OUT_ROOT="${OUT_ROOT:-${CODE_ROOT}/outputs/demamba_loo}"

cd "${DEMAMBA_ROOT}"
mkdir -p "${OUT_ROOT}"

for heldout in "${HELDOUT_LIST[@]}"; do
  echo "========== LOO ${heldout} =========="

  python tools/build_genvideo_demamba_csv.py --heldout "${heldout}"
  config_path=$(python tools/make_loo_config.py --heldout "${heldout}")
  result_dir="results/XCLIP_DeMamba_4090_LOO_${heldout}"

  rm -rf "${result_dir}"

  CUDA_VISIBLE_DEVICES=0 python train.py --config "${config_path}" \
    2>&1 | tee "${OUT_ROOT}/train_${heldout}.log"

  CUDA_VISIBLE_DEVICES=0 python test_ood.py \
    --config "${config_path}" \
    --checkpoint "${result_dir}/best_acc.pth" \
    2>&1 | tee "${OUT_ROOT}/test_${heldout}.log"

  cp "${config_path}" "${OUT_ROOT}/"
  cp "${result_dir}"/*.txt "${OUT_ROOT}/" || true
  cp "${result_dir}/ood_predictions.csv" "${OUT_ROOT}/ood_predictions_${heldout}.csv"
done
