# Base model and checkpoints

## Base model

- Repository: `convaiinnovations/laya`
- Revision: `e333cb7c823cd1787276228260f56d02fbf5180b`
- Size: 804 MB (`model.safetensors`)
- It is not stored in normal Git because GitHub's per-file limit is 100 MB.

## 30-seed checkpoints

The clean 4090 run produced:

- 30 hybrid_q8 checkpoints (Stage B hybrid)
- 30 native checkpoints (Stage B native)
- 30 vqc_q8 Stage-A heads and 30 native Stage-A heads
- Total Stage-B checkpoint size: about 50 GB

These are not stored in normal Git. `results_4090_30seed/checkpoint_manifest.csv` lists every checkpoint path and size on the 4090 instance. The checkpoints need GitHub LFS / GitHub Releases or an external model host (for example Hugging Face) if they must be distributed; free GitHub LFS quota is 1 GB, far below 50 GB.

The metrics, per-seed summaries, test evaluations, Stage-A results, and report are complete in `results_4090_30seed/`.
