# TCA: Temporal Consistency Adapter for Cross-Generator AIGC Video Detection

This directory contains the source code used in the TCA project for **data preprocessing, model training, feature export, evaluation, ablation studies, and robustness testing**. Result files, manuscripts, figures, model checkpoints, and datasets are not included in this directory.

> All commands below assume that the open-sourced `code/` directory is the project root. Please do not use absolute paths from the authors' internal experiment environment as default paths.

## 1. Directory Structure

```text
code/
|-- README.md
|-- requirements.txt
|-- DeMamba/
|   |-- train.py
|   |-- test_ood.py
|   |-- dataloader.py
|   |-- util.py
|   |-- configs/
|   |-- models/
|   |-- Preprocess/
|   |   |-- video2frame.py
|   |   |-- folder2csv.py
|   |   `-- compress.py
|   `-- tools/
|       |-- make_loo_config.py
|       |-- run_loo_demamba.sh
|       |-- export_demamba_scores_csv.py
|       |-- run_temporal_adapter_loo.sh
|       |-- train_temporal_adapter.py
|       |-- summarize_temporal_adapter_loo.py
|       |-- run_temporal_adapter_robustness.sh
|       |-- summarize_temporal_adapter_robustness.py
|       |-- run_tca_ablation_loo.sh
|       |-- train_tca_ablation.py
|       |-- summarize_tca_ablation_loo.py
|       |-- run_tca_external_eval.sh
|       `-- summarize_tca_external.py
`-- D3/
    |-- export_ptcd_features.py
    |-- export_ptcd_features_attack.py
    |-- eval.py
    |-- export_scores.py
    |-- export_scores_attack.py
    |-- data/
    |-- models/
    `-- utils/
```

## 2. Environment Setup

We recommend creating an isolated Conda environment:

```bash
conda create -n tca-aigv python=3.10 -y
conda activate tca-aigv
```

Install PyTorch according to your local CUDA version. For example, for CUDA 12.1:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Then install the remaining dependencies:

```bash
cd /path/to/code
pip install -r requirements.txt
```

If you already have a working PyTorch/CUDA environment, you may simply run:

```bash
pip install -r requirements.txt
```

## 3. Dataset and Checkpoint Preparation

### 3.1 Where to Obtain the Datasets

This repository does **not** provide automatic download scripts for the full datasets, which may occupy hundreds of gigabytes. GenVideo, DeCoF, and related resources are large-scale datasets that usually require compliance with the official release policy, storage quotas, or access procedures. Please obtain the data from the official project pages first:

```text
GenVideo / DeMamba official repository:
https://github.com/chenhaoxing/DeMamba

DeCoF official repository:
https://github.com/wuwuwuyue/DeCoF
```

If the official data links change, please follow the latest instructions in the corresponding official README or paper page. After downloading the data, use the preprocessing and CSV-construction scripts provided in this repository.

### 3.2 What Data Preparation Utilities Are Included

This repository includes preprocessing utilities for **video frame extraction, folder-to-CSV conversion, and LOGO split construction**, including:

```text
DeMamba/Preprocess/video2frame.py
DeMamba/Preprocess/folder2csv.py
D3/utils/video2frame.py
D3/utils/folder2csv.py
DeMamba/tools/build_genvideo_demamba_csv.py
```

In other words:

- Dataset download must be completed by the user according to the official dataset instructions.
- Video frame extraction is supported through `video2frame.py`.
- CSV generation from frame folders is supported through `folder2csv.py` and `build_genvideo_demamba_csv.py`.
- LOGO train/val/test CSV construction is supported through `build_genvideo_demamba_csv.py`.

### 3.3 Build Frames and CSV Files from Raw Videos

After downloading the official videos, extract frames with explicit input/output paths. For the DeMamba branch:

```bash
cd /path/to/code/DeMamba
python Preprocess/video2frame.py \
  --video-root /path/to/raw_videos \
  --frame-root /path/to/code/D3/GenVideo/frames \
  --fps 2 \
  --min-frames 8 \
  --workers 8
```

For the D3/TCA temporal-feature branch, use the deterministic fixed-length clip extractor:

```bash
cd /path/to/code/D3
python utils/video2frame.py \
  --video-root /path/to/raw_videos \
  --frame-root /path/to/code/D3/GenVideo/frames \
  --fps 8 \
  --clip-seconds 3 \
  --seed 42 \
  --workers 16
```

Convert extracted frame folders to a GenVideo-style CSV:

```bash
cd /path/to/code/DeMamba
python Preprocess/folder2csv.py \
  --frame-root /path/to/code/D3/GenVideo/frames/WildScrape \
  --out GenVideo/datasets/wildscrape.csv \
  --label 1 \
  --type-id WildScrape
```

The generated CSV contains `content_path`, `image_path`, `type_id`, `activity_id`, `label`, `frame_len`, and `frame_seq`. If your frames are stored outside `code/D3/GenVideo/frames`, either keep absolute paths in the CSV or set:

```bash
export GENVIDEO_FRAME_ROOT=/path/to/frame/root
```

### 3.4 Recommended Data Layout

Open-source users may store the datasets either inside the `code/` directory or on external storage, as long as the paths recorded in the CSV files are valid.

A recommended directory structure is:

```text
code/
|-- DeMamba/
|   `-- GenVideo/
|       |-- datasets/
|       |   |-- train.csv
|       |   |-- val_id.csv
|       |   `-- val_ood.csv
|       `-- pretrained_weights/
|           `-- xclip/
|-- D3/
|   `-- GenVideo/
|       `-- frames/
`-- outputs/
```

By default, `dataloader.py` maps `GenVideo/...` paths to the D3 frame directory. If you change the data layout, please also verify the path-handling logic in:

```text
DeMamba/dataloader.py
D3/export_ptcd_features.py
```

### 3.5 Required CSV Fields

The DeMamba pipeline expects the CSV file to contain at least the following fields:

```text
content_path
image_path
frame_seq
activity_id
label
```

Field definitions:

- `label=0` denotes a real video.
- `label=1` denotes an AI-generated video.
- `frame_seq` is a list of frame indices, e.g. `[0, 1, 2, ...]`.
- `content_path` points to the relative path of the frame directory for the corresponding video.

CSV files used for external-dataset evaluation should follow the same schema.

## 4. Path Conventions

Unless otherwise specified, the commands below assume that you have entered:

```bash
cd /path/to/code/DeMamba
```

The shell scripts in this repository assume the following relative structure:

```text
code/DeMamba
code/D3
code/outputs
```

If your directory layout differs, you may override the default paths using environment variables:

```bash
export DEMAMBA_ROOT=/your/path/code/DeMamba
export D3_ROOT=/your/path/code/D3
export OUT_ROOT=/your/path/outputs/temporal_adapter_loo
```

## 5. Generate LOGO Configurations

To create a LOGO configuration with `WildScrape` as the held-out generator:

```bash
cd /path/to/code/DeMamba
python tools/make_loo_config.py --heldout WildScrape --out-dir configs
```

Example generated file:

```text
configs/XCLIP_DeMamba_4090_loo_WildScrape.yaml
```

## 6. Train the DeMamba Baseline

To train all held-out generator settings:

```bash
cd /path/to/code/DeMamba
bash tools/run_loo_demamba.sh
```

To train only selected held-out generators:

```bash
bash tools/run_loo_demamba.sh WildScrape Sora ModelScope
```

After training, the checkpoint for each held-out generator is typically stored at:

```text
DeMamba/results/XCLIP_DeMamba_4090_LOO_<Heldout>/best_acc.pth
```

If your `run_loo_demamba.sh` script writes results to a different directory, please follow the actual output path.

To summarize DeMamba results:

```bash
python tools/summarize_loo.py \
  --log-dir ../outputs/demamba_loo \
  --out ../outputs/demamba_loo/summary.csv
```

## 7. Train and Evaluate TCA

The main TCA pipeline consists of:

1. Export DeMamba train/val/test scores.
2. Export temporal/frequency descriptors through the D3-based feature pipeline.
3. Train candidate TCA adapters.
4. Select the final model on the seen-generator validation split.
5. Evaluate on the held-out generator.
6. Summarize LOGO results.

To run all held-out generator settings:

```bash
cd /path/to/code/DeMamba
bash tools/run_temporal_adapter_loo.sh
```

To run only selected held-out generators:

```bash
bash tools/run_temporal_adapter_loo.sh WildScrape Sora ModelScope
```

Default output directory:

```text
code/outputs/temporal_adapter_loo/
```

For each held-out generator, the pipeline typically produces:

```text
demamba_train.csv
demamba_val.csv
demamba_test.csv
features_train.csv
features_val.csv
features_test.csv
adapter_selection.csv
adapter_model.json
adapter_normalizer.joblib
adapter_test_predictions.csv
adapter_report.json
```

To summarize the main TCA results:

```bash
python tools/summarize_temporal_adapter_loo.py \
  --root ../outputs/temporal_adapter_loo \
  --out ../outputs/temporal_adapter_loo/summary.csv
```

## 8. Ablation Experiments

The ablation experiments reuse the DeMamba scores and D3/TCA features exported by the main TCA pipeline.

Therefore, please first run:

```bash
bash tools/run_temporal_adapter_loo.sh
```

Then execute:

```bash
cd /path/to/code/DeMamba
bash tools/run_tca_ablation_loo.sh
```

Or specify selected held-out generators:

```bash
bash tools/run_tca_ablation_loo.sh WildScrape Sora ModelScope
```

Default output directory:

```text
code/outputs/tca_ablation_loo/
```

Summary files:

```text
summary.csv
summary_mean.csv
```

## 9. Robustness Experiments

The robustness experiments apply degradations such as JPEG compression, Gaussian blur, and resizing to selected held-out generators.

Run:

```bash
cd /path/to/code/DeMamba
bash tools/run_temporal_adapter_robustness.sh WildScrape Sora ModelScope
```

Default output directory:

```text
code/outputs/temporal_adapter_robustness/
```

To summarize the robustness results:

```bash
python tools/summarize_temporal_adapter_robustness.py \
  --root ../outputs/temporal_adapter_robustness \
  --out ../outputs/temporal_adapter_robustness/summary.csv
```

## 10. External Dataset Evaluation

External evaluation uses an adapter already trained under a specific LOGO setting. The adapter is **not** retrained or tuned on the external dataset.

Example:

```bash
cd /path/to/code/DeMamba
bash tools/run_tca_external_eval.sh \
  WildScrape \
  External_DeCoF \
  /path/to/external_decof.csv
```

Argument meanings:

```text
WildScrape      use the adapter trained under the WildScrape-LOGO setting
External_DeCoF  external dataset name, used for naming the output directory
/path/to/...    CSV file of the external dataset
```

Default output directory:

```text
code/outputs/tca_external/WildScrape/External_DeCoF/
```

To summarize external-evaluation results:

```bash
python tools/summarize_tca_external.py \
  --root ../outputs/tca_external \
  --out ../outputs/tca_external/summary.csv
```

## 11. Key Scripts

DeMamba training and score export:

```text
DeMamba/train.py
DeMamba/test_ood.py
DeMamba/tools/run_loo_demamba.sh
DeMamba/tools/export_demamba_scores_csv.py
```

Main TCA experiments:

```text
DeMamba/tools/train_temporal_adapter.py
DeMamba/tools/eval_temporal_adapter.py
DeMamba/tools/run_temporal_adapter_loo.sh
DeMamba/tools/summarize_temporal_adapter_loo.py
```

TCA ablation:

```text
DeMamba/tools/train_tca_ablation.py
DeMamba/tools/run_tca_ablation_loo.sh
DeMamba/tools/summarize_tca_ablation_loo.py
```

Robustness and external evaluation:

```text
DeMamba/tools/run_temporal_adapter_robustness.sh
DeMamba/tools/summarize_temporal_adapter_robustness.py
DeMamba/tools/run_tca_external_eval.sh
DeMamba/tools/summarize_tca_external.py
```

D3/PTCD feature export:

```text
D3/export_ptcd_features.py
D3/export_ptcd_features_attack.py
```

Data preprocessing:

```text
DeMamba/Preprocess/video2frame.py
DeMamba/Preprocess/folder2csv.py
D3/utils/video2frame.py
D3/utils/folder2csv.py
DeMamba/tools/build_genvideo_demamba_csv.py
```

## 12. Reproducibility Notes

- Under the LOGO protocol, the held-out generator must not participate in training, normalization, validation-based model selection, or manual tuning.
- The TCA normalizer must be fitted only on the seen-generator training split.
- TCA candidate selection must use only the seen-generator validation split.
- External-dataset evaluation must not retrain the adapter on the external test set.
- This repository includes preprocessing utilities but does not include automatic download scripts for large-scale datasets.
- If you use a different data layout, please update the CSV paths and/or the path-mapping logic in the dataloader accordingly.

## 13. Citation

If you use this code, please cite the corresponding TCA paper/report together with the upstream DeMamba and D3 works.
