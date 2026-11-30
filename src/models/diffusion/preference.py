"""原版 SVR：保留 GT 去噪训练，用离线同图偏好对更新相对生成倾向。"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import torch
from torch import Tensor, nn
from .losses import diffusion_dpo_loss, per_sample_mse


@contextmanager
def deterministic_policy(policy: nn.Module):
    """偏好比较关闭 dropout，但保留 policy 梯度，防止随机 mask 伪造优劣。"""
    was_training = policy.training
    policy.eval()
    try:
        yield
    finally:
        policy.train(was_training)


class PreferenceDiffusion(nn.Module):
    """共享一个冻结 DINO；policy 可训练，reference 固定；训练不加载 OCC。"""

    def __init__(self, cfg: dict):
        super().__init__()
        from .legacy import build_legacy_svr, load_legacy_svr

        loader_options = dict(dino_repo=cfg.get("dino_repo"))
        if cfg.get("restoring_checkpoint", False):
            legacy, self.provenance = build_legacy_svr(
                cfg["legacy_model_config"], **loader_options)
        else:
            legacy, self.provenance = load_legacy_svr(cfg["legacy_checkpoint"], **loader_options)
        self.legacy_model_config = self.provenance["model_config"]
        self.noise_scheduler = legacy.noise_scheduler
        self.image_encoder = legacy.img_model.requires_grad_(False).eval()
        self.policy = legacy.policy.requires_grad_(True)
        self.reference = deepcopy(self.policy).requires_grad_(False).eval()
        self.policy.middle_block_passes = cfg.get("middle_block_passes", 1)
        self.beta = float(cfg["beta_dpo"])
        self.preference_weight = float(cfg["preference_weight"])
        if self.beta <= 0 or self.preference_weight < 0:
            raise ValueError("beta_dpo must be positive; preference_weight must be nonnegative.")

    def initialize_preference_weights(self, path: str | Path, data_provenance: dict) -> dict:
        """Load the first policy for another 5k steps with a fresh Adam and the original reference."""
        from omegaconf import OmegaConf
        from src.common.io import sha256_file

        path = Path(path).expanduser().resolve()
        checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        hp = checkpoint["hyper_parameters"]
        if OmegaConf.is_config(hp):
            hp = OmegaConf.to_container(hp, resolve=True)
        model_config = hp["model"]
        if (model_config["name"] != "PreferenceDiffusion" or
                model_config["legacy_model_config"] != self.legacy_model_config or
                (model_config.get("geometry") or {}).get("enabled")):
            raise ValueError("Initialize from the same pre-geometry PreferenceDiffusion architecture")
        if float(model_config["beta_dpo"]) != self.beta or float(model_config["preference_weight"]) != self.preference_weight:
            raise ValueError("Preference objective differs from the initialization checkpoint")
        if hp["dataset"]["provenance"] != data_provenance:
            raise ValueError("Initialization requires the same pair pool, GT split and source checkpoint")
        expected = {f"model.{key}": value for key, value in self.state_dict().items()}
        weights = checkpoint["state_dict"]
        if set(weights) != set(expected):
            raise ValueError("Preference initialization state keys differ")
        for key, current in expected.items():
            value = weights[key]
            if value.shape != current.shape or value.dtype != current.dtype:
                raise ValueError(f"Preference initialization shape/dtype differs: {key}")
            if not key.startswith("model.policy.") and not torch.equal(value, current):
                raise ValueError(f"Initialization frozen reference/DINO differs from original SVR: {key}")
        prefix = "model.policy."
        self.policy.load_state_dict({key[len(prefix):]: value for key, value in weights.items()
                                     if key.startswith(prefix)}, strict=True)
        return {"checkpoint": str(path), "sha256": sha256_file(path),
                "source_global_step": checkpoint["global_step"], "source_epoch": checkpoint["epoch"],
                "policy_strict_load": True, "reference_and_dino_equal_original": True,
                "optimizer_restored": False, "additional_trainable_parameters": 0}

    def train(self, mode: bool = True):
        super().train(mode)
        self.image_encoder.eval()
        self.reference.eval()
        return self

    def _noise(self, clean: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        timestep = torch.randint(
            self.noise_scheduler.config.num_train_timesteps, (len(clean),), device=clean.device,
        )
        noise = torch.randn_like(clean)
        return self.noise_scheduler.add_noise(clean, noise, timestep), timestep, noise

    def forward(self, batch: dict, v_test: bool = False) -> dict[str, Tensor]:
        # GT 与 pair 从不同对象流抽样；一次 DINO forward，冻结特征由双方共享。
        has_pairs = not v_test and "winner_latent" in batch
        images = torch.cat((batch["gt_image"], batch["pair_image"])) if has_pairs else batch["gt_image"]
        with torch.no_grad():
            image_features = self.image_encoder(images)
        batch_size = len(batch["gt_latent"])
        gt_features = image_features[:batch_size]
        noisy_gt, gt_timestep, gt_noise = self._noise(batch["gt_latent"])
        gt_prediction = self.policy(noisy_gt, gt_timestep, self.policy.image_condition(gt_features))
        ddpm_loss = per_sample_mse(gt_prediction, gt_noise).mean()
        result = {"ddpm_loss": ddpm_loss, "total_loss": ddpm_loss}
        if not has_pairs:
            return result

        winner, loser = batch["winner_latent"], batch["loser_latent"]
        noisy_winner, timestep, noise = self._noise(winner)
        noisy_loser = self.noise_scheduler.add_noise(loser, noise, timestep)
        noisy_pairs = torch.cat((noisy_winner, noisy_loser))
        pair_timestep = timestep.repeat(2)
        targets = noise.repeat(2, 1, 1)
        pair_features = image_features[batch_size:]
        with deterministic_policy(self.policy):
            condition = self.policy.image_condition(pair_features).repeat(2, 1, 1)
            policy_losses = per_sample_mse(self.policy(noisy_pairs, pair_timestep, condition), targets)
        with torch.no_grad():
            condition = self.reference.image_condition(pair_features).repeat(2, 1, 1)
            reference_losses = per_sample_mse(self.reference(noisy_pairs, pair_timestep, condition), targets)
        policy_winner, policy_loser = policy_losses.chunk(2)
        reference_winner, reference_loser = reference_losses.chunk(2)
        preference_loss, logits = diffusion_dpo_loss(
            policy_winner, policy_loser, reference_winner, reference_loser, self.beta,
        )
        result.update({
            "preference_loss": preference_loss,
            "preference_logit": logits.detach().mean(),
            "preference_accuracy": (logits.detach() > 0).float().mean(),
            "winner_mse": policy_winner.detach().mean(),
            "loser_mse": policy_loser.detach().mean(),
            "reference_winner_mse": reference_winner.mean(),
            "reference_loser_mse": reference_loser.mean(),
            "total_loss": ddpm_loss + self.preference_weight * preference_loss,
        })
        return result

    @torch.no_grad()
    def sample_latents(
        self,
        images: Tensor,
        *,
        initial_generator: torch.Generator | None = None,
        step_generator: torch.Generator | None = None,
    ) -> Tensor:
        """原生 CPU 初始噪声 + device 上逐步噪声；返回去重前的 latent。

        省略 generator 时沿用各设备的全局 RNG；显式复现需分别为 CPU 和
        images.device 建立同 seed generator。原始协议比较使用 batch=1。
        """
        if self.training:
            raise ValueError("Call eval() before sampling.")
        device = images.device
        condition = self.policy.image_condition(self.image_encoder(images))
        latent = torch.randn((len(images), 30, 32), generator=initial_generator).to(device)
        self.noise_scheduler.set_timesteps(1000, device=device)
        for timestep in self.noise_scheduler.timesteps:
            time_batch = timestep.expand(len(images))
            prediction = self.policy(latent, time_batch, condition)
            latent = self.noise_scheduler.step(
                prediction, timestep, latent, generator=step_generator,
            ).prev_sample
        return latent
