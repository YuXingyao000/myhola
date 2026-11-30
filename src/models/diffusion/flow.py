"""Conditional straight-line flow on the published 30 × 32 SVR latent."""
from pathlib import Path

import torch
from torch import Tensor, nn

from src.common.io import sha256_file
from .legacy import build_legacy_svr, decode_candidate, load_legacy_svr
from .losses import per_sample_mse


class FlowMatchingSVR(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        if cfg.get("restoring_checkpoint", False):
            model, source = build_legacy_svr(cfg["legacy_model_config"], dino_repo=cfg.get("dino_repo"))
        else:
            model, source = load_legacy_svr(cfg["legacy_checkpoint"], dino_repo=cfg.get("dino_repo"))
        self.legacy_model_config = source["model_config"]
        self.policy = model.policy.requires_grad_(True)
        self.image_encoder = model.img_model.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.image_encoder.eval()
        return self

    def forward(self, batch: dict, v_test: bool = False) -> dict[str, Tensor]:
        clean = batch["gt_latent"]
        noise = torch.randn_like(clean)
        # t=0 is data, t=1 is noise; the pretrained embedding uses the 0..999 scale.
        t = torch.rand(len(clean), device=clean.device)
        path = torch.lerp(clean, noise, t[:, None, None])
        with torch.no_grad():
            cls = self.image_encoder(batch["gt_image"])
        velocity = self.policy(path, 999 * t, self.policy.image_condition(cls))
        loss = per_sample_mse(velocity, noise - clean).mean()
        return {"velocity_mse": loss, "total_loss": loss}


@torch.no_grad()
def euler32(policy, latent: Tensor, condition: Tensor) -> Tensor:
    """Integrate from t=1 (noise) to t=0 (data), with exactly 32 network evaluations."""
    for i in range(32, 0, -1):
        time = latent.new_full((len(latent),), 999 * i / 32)
        latent = latent - policy(latent, time, condition) / 32
    return latent


@torch.no_grad()
def sample_flow_candidate(model, image: Tensor, seed: int) -> dict:
    device = next(model.parameters()).device
    initial = torch.randn((1, 30, 32), generator=torch.Generator(device="cpu").manual_seed(seed)).to(device)
    condition = model.policy.image_condition(model.img_model(image.to(device)))
    latent = euler32(model.policy, initial, condition)
    return {**decode_candidate(model, latent[0]), "seed": seed}


def load_flow_svr(original_checkpoint, flow_checkpoint, device="cpu", *, dino_repo=None):
    """Load the learned velocity and verify its frozen image encoder against the published SVR."""
    model, source = load_legacy_svr(original_checkpoint, "cpu", dino_repo=dino_repo)
    checkpoint = torch.load(flow_checkpoint, map_location="cpu", mmap=True, weights_only=False)
    cfg = checkpoint["hyper_parameters"]
    if cfg["model"]["name"] != "FlowMatchingSVR" or cfg["model"]["legacy_model_config"] != source["model_config"]:
        raise ValueError("Expected a GT-only flow checkpoint with the same SVR architecture")
    if cfg["dataset"]["provenance"]["source_checkpoint_sha256"] != sha256_file(Path(original_checkpoint)):
        raise ValueError("Flow and published SVR sources differ")
    state = checkpoint["state_dict"]
    for key, tensor in model.img_model.state_dict().items():
        if not torch.equal(state[f"model.image_encoder.{key}"], tensor):
            raise ValueError(f"Frozen flow DINO differs from source: {key}")
    modules = nn.ModuleDict({"model": nn.ModuleDict({"policy": model.policy, "image_encoder": model.img_model})})
    modules.load_state_dict(state, strict=True)
    model.to(device).eval()
    source["native_inference_preserved"] = False
    source["sampling"] = {"sampler": "Euler", "steps": 32, "prediction_type": "velocity",
                          "initial_noise": "CPU generator seeded per CAD", "candidate_batch_size": 1}
    source["flow"] = {"checkpoint": str(flow_checkpoint), "sha256": sha256_file(Path(flow_checkpoint)),
                      "global_step": checkpoint["global_step"], "sampler": "Euler", "nfe": 32}
    return model, source
