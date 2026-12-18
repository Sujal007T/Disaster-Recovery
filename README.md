# DisaSense — Disaster Recovery

Dual-track framework for post-disaster satellite damage assessment, coupling polygon-level building damage grading (**Track A**, xBD) with counterfactually audited vision-language situation reporting (**Track B**, DisasterM3).

## Overview
- **Track A (Spatial Building Damage Grading — xBD):** Extracts building patches with an $\alpha = 0.8$ context buffer and combines a post-disaster `ResNet-50` classifier (`w = 0.75`) with a bi-temporal Siamese `ResNet-50` change-detection classifier (`w = 0.25`) via validation-tuned soft voting (`72.25%` accuracy, `0.6810` macro-$F_1$ across `3,982` buildings from `184` tile-disjoint xBD test tiles).
- **Track B (Vision-Language Reporting & Grounding Audit — DisasterM3):** Adapts `Qwen/Qwen2.5-VL-3B-Instruct` with 4-bit QLoRA (`r = 16`, `alpha = 32`, `250` steps) to produce 7-field situation reports (`DISASTER`, `BUILDING`, `ROAD`, `VEGETATION`, `WATER_BODY`, `AGRICULTURE`, `CONCLUSION`) and 5-option Disaster Type Recognition (`60.0%` DTR accuracy across `200` items in `8` categories, verified against blank-gray, cross-disaster, same-disaster, and zero-visual-token controls).

## Setup
```bash
pip install -r requirements.txt
```
Place raw datasets (not tracked in Git due to size) under `data/raw/xbd/` and `data/raw/disasterm3/` as configured in `configs/config.yaml`.

## Repository Structure
- `configs/`: Model, LoRA, DisasterM3 schema, and rule-extraction configs (`config.yaml`, `disasterm3_schema.yaml`, `lora_config.json`, `section_rules.yaml`, `condition_k_central_report.json`).
- `src/`:
  - `preprocessing/`: xBD patch extraction (`patch_cropper.py`), event splitting (`event_splitter.py`), disaster filtering (`filter_disasters.py`), and benchmark image fetching (`fetch_bench_images.py`).
  - `models/`: Track A `ResNet-50` (`baseline_a_cnn.py`), Siamese change CNN (`baseline_b_change.py`), zero-shot BLIP-2 comparator (`baseline_c_vlm.py`), and soft-voting ensemble (`ensemble.py`).
  - `training/`: Track B QLoRA training (`train_track_b_full.py`) and checkpoint utilities (`checkpoint_manager.py`).
  - `inference/`: Track B multi-condition benchmark runner (`eval_trackb.py`), matched counterfactual controls (`eval_d_matched_controls.py`), diagnosis matrix (`eval_d_diagnosis_matrix.py`), controls (`eval_controls.py`), and validation DTR (`eval_val_dtr.py`).
  - `evaluation/`: Metric computation (`metrics_trackb.py`), sentence-aware parser & grounding analysis (`grounding_analysis.py`), freeze manifest/summary scripts (`generate_freeze_manifest.py`, `run_final_consistent_analysis.py`, `run_final_freeze_audit.py`, `run_track_a_final.py`), and auditing utilities.
- `data/processed/`: Processed Track B training and validation JSONL splits (`track_b_train.jsonl`, `track_b_val.jsonl`).
- `results/`: Frozen v3 audit claims, manifest, tables, and summary metrics (`results/final_freeze/v3/`), benchmark evaluation IDs (`results/track_b_v2/bench_eval_ids.json`), matched control metrics (`results/track_b_v2/final/`), and Track A test summaries (`results/baselines/`).
- `notebooks/`: Exploratory analysis and evaluation notebooks (`01_eda.ipynb` – `06_trackb_results.ipynb`).
- `paper/`: Revised IEEE two-column manuscript (`DisaSense_Manuscript.tex`), compiled PDF (`DisaSense.pdf`), and `figures/` (`architecture.png`, `results.png`).
- `docs/`: Project deliverables (`poster/`, `presentation/`, `reports/`).

## Experimental Conditions (Track B)
| Condition | Description |
| :--- | :--- |
| **Condition B** | Zero-shot base `Qwen2.5-VL-3B-Instruct`, post-disaster image, task-token prompt |
| **Condition C** | Zero-shot base model, pre + post + $2\times 2$ post patches, task-token prompt |
| **Condition O** | Zero-shot base model, pre + post images, official DisasterM3 protocol prompt |
| **Condition D** | QLoRA fine-tuned model, pre + post + $2\times 2$ post patches, task-token prompt |
| **Controls** | `blank_gray`, `shuffled_diff_type`, `shuffled_same_type`, `text_only` (zero visual tokens), `D_shuffled` |

## Key Evaluation Commands
```bash
# Track A baselines & ensemble
python -m src.models.baseline_a_cnn
python -m src.models.baseline_b_change
python -m src.models.ensemble

# Track B benchmark & counterfactual controls
python -m src.inference.eval_trackb --conditions B C O D
python -m src.inference.eval_d_matched_controls

# Rebuild frozen v3 paper summary
python results/final_freeze/v3/build_v3.py
```
