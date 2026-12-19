# Base model and checkpoints

## Hosting

All model weights are hosted in the Hugging Face repository:

https://huggingface.co/CPLASF2049/Q-Laya/tree/main

## Contents of the HF repository

- `base_model/` — base Laya model (`convaiinnovations/laya`, revision `e333cb7c823cd1787276228260f56d02fbf5180b`, 804 MB)
- `checkpoints/hybrid_q8/seed_<seed>/checkpoint/` — 30 hybrid_q8 Stage-B checkpoints
- `checkpoints/native/seed_<seed>/checkpoint/` — 30 native Stage-B checkpoints
- `stage_a/vqc_q8/seed_<seed>/` and `stage_a/native/seed_<seed>/` — Stage-A heads
- 61 `model.safetensors` files total (base model + 30 hybrid + 30 native); about 48 GB

If the repository requires authentication, run `hf auth login` (or pass a Hugging Face token) before downloading.

## GitHub contents

This GitHub repository contains code, `data/typed_decisions/`, and all metrics/reports under `results_4090_30seed/`. The checkpoint manifest (`results_4090_30seed/checkpoint_manifest.csv`) records the 4090-side paths and sizes from the export.
