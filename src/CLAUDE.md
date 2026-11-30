# Claude Code Guidelines — Source (src/)

The canonical instructions for this directory are `AGENTS.md`; read it before changing code. This file is a summary only. The repo-wide entry point is the root `CLAUDE.md`, and the research goals/collaboration rules are in the root `AGENTS.md`.

## Entry Points and Configuration

- Training: `python -m src.train --config-name <config>`. `UnifiedTrainer` dispatches VAE/diffusion by `model.stage`; datasets are looked up by `dataset.name`.
- Multi-GPU is controlled by `trainer.devices`; `batch_size` and `num_workers` are per GPU. Formal evaluation and NPZ export still require `trainer.devices=1` to avoid distributed-sampler duplication.
- Runs default to `${IMG2BREP_RUNS_ROOT:-/mnt/d/hola_runs}/<exp_name>/<UTC timestamp>/`. `trainer.run_dir` names a full run; `trainer.resume_from_checkpoint` resumes it. Weight-only init starts a new run and is not resume. Never overwrite an existing run without a resume marker.
- Model factory: `models/__init__.py:build_model`. VAE: `models/vae/`; shared operators: `models/blocks.py`. Diffusion: `models/diffusion/`. Old `src/brepnet/...` paths map to the new layout via the table in the root `AGENTS.md`; migrate old checkpoints with `tools/migrate_checkpoint.py`.
- Behavior belongs in `configs/model/`, `dataset/`, `condition/`, `trainer/`, `datagen/` (preference pair generation). Do not revive the removed `model.py`, `diffusion_model.py`, or `train_diffusion.py` entry points.

## Checkpoint Contracts

- Full current models use strict loading. `strict=False` is not a migration strategy and must not hide old/new key mismatches.
- Grey SVR inference strictly loads the published model and checks the DPO checkpoint against its original DINO and reference before replacing the policy.
- Resume skips component initialization. Init-from-checkpoint paths are explicit, per-variant, and do not restore optimizer state.
- Changing VAE or normalization requires stating whether old latent caches, AE checkpoints, and diffusion checkpoints remain compatible.

## Diffusion Data Flow

The maintained path is the two-stage grey SVR DPO model. The Transformer is in `models/diffusion/denoiser.py`, the DPO objective in `losses.py`, and the joint GT and pair forward pass in `preference.py`. The detailed tensor shapes, training stages and evaluation protocol are in this directory’s `AGENTS.md` and the repository README.

GT random padding duplicates and permutes the rotation-0 posterior means. Face-level labels must use the same slot mapping. Sampling deduplicates the generated slots and decodes them with the published VAE. `AutoEncoder_dataset3` accepts canonical and legacy field names and rejects conflicting definitions.

## Verification

Run only tests relevant to the change under `tests/` (it is not a dependency-free unified suite). Check imports, config consumption, real small-batch forward/backward, finite gradients, permutation consistency, and train/inference interfaces where applicable. Research validity is decided by fixed-protocol downstream results, not smoke tests. Document-only changes do not require training or model downloads.
