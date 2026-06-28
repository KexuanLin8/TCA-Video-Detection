#!/usr/bin/env bash
set -euo pipefail

HELDOUT_LIST=("$@")
if [ "${#HELDOUT_LIST[@]}" -eq 0 ]; then
  HELDOUT_LIST=(WildScrape Sora ModelScope)
fi

ATTACKS=(
  "jpeg:50"
  "jpeg:30"
  "blur:1.0"
  "blur:2.0"
  "resize:0.50"
  "resize:0.25"
)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEMAMBA_ROOT="${DEMAMBA_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
CODE_ROOT="${CODE_ROOT:-$(cd "${DEMAMBA_ROOT}/.." && pwd)}"
D3_ROOT="${D3_ROOT:-${CODE_ROOT}/D3}"
ADAPTER_ROOT="${ADAPTER_ROOT:-${CODE_ROOT}/outputs/temporal_adapter_loo}"
OUT_ROOT="${OUT_ROOT:-${CODE_ROOT}/outputs/temporal_adapter_robustness}"

mkdir -p "${OUT_ROOT}"

for heldout in "${HELDOUT_LIST[@]}"; do
  echo "========== Temporal Adapter Robustness ${heldout} =========="
  adapter_dir="${ADAPTER_ROOT}/${heldout}"
  if [ ! -f "${adapter_dir}/adapter_model.json" ]; then
    echo "Missing trained adapter in ${adapter_dir}; run tools/run_temporal_adapter_loo.sh first." >&2
    exit 1
  fi

  cd "${DEMAMBA_ROOT}"
  python tools/build_genvideo_demamba_csv.py --heldout "${heldout}"
  config_path="configs/XCLIP_DeMamba_4090_loo_${heldout}.yaml"
  checkpoint="results/XCLIP_DeMamba_4090_LOO_${heldout}/best_acc.pth"

  for spec in "${ATTACKS[@]}"; do
    attack="${spec%%:*}"
    severity="${spec##*:}"
    tag="${attack}_${severity}"
    out_dir="${OUT_ROOT}/${heldout}/${tag}"
    mkdir -p "${out_dir}"
    echo "---- ${heldout} ${tag} ----"

    CUDA_VISIBLE_DEVICES=0 python tools/export_demamba_scores_attack.py \
      --config "${config_path}" \
      --checkpoint "${checkpoint}" \
      --split ood \
      --out "${out_dir}/demamba_test.csv" \
      --attack "${attack}" \
      --severity "${severity}" \
      2>&1 | tee "${out_dir}/export_demamba.log"

    cd "${D3_ROOT}"
    CUDA_VISIBLE_DEVICES=0 python export_ptcd_features_attack.py \
      --input-csv "${out_dir}/demamba_test.csv" \
      --out "${out_dir}/features_test.csv" \
      --gpu-id 0 \
      --loss l2 \
      --encoder XCLIP-16 \
      --attack "${attack}" \
      --severity "${severity}" \
      2>&1 | tee "${out_dir}/export_features.log"

    cd "${DEMAMBA_ROOT}"
    python tools/eval_temporal_adapter.py \
      --adapter-dir "${adapter_dir}" \
      --test-demamba "${out_dir}/demamba_test.csv" \
      --test-features "${out_dir}/features_test.csv" \
      --out-dir "${out_dir}" \
      2>&1 | tee "${out_dir}/adapter_eval.log"
  done
done

python tools/summarize_temporal_adapter_robustness.py --root "${OUT_ROOT}" --out "${OUT_ROOT}/summary.csv"
