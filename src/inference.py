"""Reconstruct a B-Rep from one image using a full SVR, DPO, or flow checkpoint."""

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from src.eval.preference import metric_seed
from src.models.diffusion.flow import load_flow_svr, sample_flow_candidate
from src.models.diffusion.image_loading import svr_image_transform
from src.models.diffusion.legacy import load_legacy_svr, load_preference_svr, sample_candidates
from src.postprocess.construct_brep import construct_brep_from_datanpz
from src.preference.generate import candidate_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-checkpoint", type=Path, required=True, help="Full SVR checkpoint with DINO and VAE")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--diffusion-weights", type=Path, help="Trained grey-render DPO checkpoint")
    weights.add_argument("--flow-weights", type=Path, help="GT-only velocity checkpoint, 32 Euler evaluations")
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-samples", type=int, default=1)
    args = parser.parse_args()
    if args.num_samples < 1 or len({p.stem for p in args.input}) != len(args.input):
        parser.error("Use a positive sample count and distinct input file stems")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.flow_weights:
        model, _ = load_flow_svr(args.original_checkpoint, args.flow_weights, device)
    elif args.diffusion_weights:
        model, _ = load_preference_svr(args.original_checkpoint, args.diffusion_weights, device)
    else:
        model, _ = load_legacy_svr(args.original_checkpoint, device)
    transform = svr_image_transform()
    raw_root = args.output_dir / "network_pred"
    for path in args.input:
        with Image.open(path) as source:
            image = transform(np.asarray(source.convert("RGB")))[None]
        for index in range(args.num_samples):
            name = f"{path.stem}_{index:02d}"
            seed = candidate_seed(args.seed, path.stem, index)
            raw_dir = raw_root / name
            raw_dir.mkdir(parents=True, exist_ok=False)
            if args.flow_weights:
                result = sample_flow_candidate(model, image, seed)
            else:
                result = sample_candidates(model, image, [seed])[0]
            raw = result["raw"]
            raw["pred_edge_face_connectivity"] = raw["pred_edge_face_connectivity"].astype(np.int64)
            np.savez_compressed(raw_dir / "data.npz", **raw)
            post_seed = metric_seed(args.seed, path.stem, f"post:c{index:02d}")
            random.seed(post_seed)
            np.random.seed(post_seed)
            construct_brep_from_datanpz(raw_root, args.output_dir / "after_post", name,
                                        is_log=False, post_policy="recover_v1", time_budget_seconds=180)


if __name__ == "__main__":
    main()
