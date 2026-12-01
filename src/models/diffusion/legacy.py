"""Strict checkpoint loading, original GT encoding and single-view DDPM sampling."""

from pathlib import Path
from typing import Sequence

from diffusers import DDPMScheduler
import numpy as np
from omegaconf import OmegaConf
import torch
from torch import nn

from src.common.io import sha256_file
from src.datasets.brep import denormalize_coord1112
from src.models.vae.legacy import AutoEncoder_light
from .denoiser import SVRDenoiser, projection


class SingleViewSVR(nn.Module):
    """Published checkpoint layout at the load boundary, native DPO policy in memory."""

    def __init__(self, config: dict, dino_root: Path, with_autoencoder: bool):
        super().__init__()
        self.policy = SVRDenoiser()
        self.img_model = torch.hub.load(
            str(dino_root), "dinov2_vitl14_reg", source="local", pretrained=False,
        ).requires_grad_(False)
        if with_autoencoder:
            self.ae_model = AutoEncoder_light(config).requires_grad_(False)
            # The full published checkpoint also registers two unused heads.
            self.classifier = projection(32, 32, 1)
            self.camera_embedding = nn.Sequential(
                nn.Embedding(8, 256), nn.Linear(256, 256), nn.LayerNorm(256),
                nn.SiLU(), nn.Linear(256, 256),
            )


def _construct_svr(config: dict, dino_repo: str | Path | None, with_autoencoder: bool):
    root = Path(dino_repo) if dino_repo else Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    with torch.device("meta"):
        model = SingleViewSVR(config, root, with_autoencoder)
    model.noise_scheduler = DDPMScheduler(
        num_train_timesteps=1000, beta_schedule=config["beta_schedule"],
        beta_start=config["beta_start"], beta_end=config["beta_end"], variance_type=config["variance_type"],
        prediction_type=config["diffusion_type"], clip_sample=False,
    )
    return model, {"dino_repository": str(root), "model_config": config}


def build_legacy_svr(config: dict, *, dino_repo: str | Path | None = None):
    """Build only policy and DINO when restoring a complete training checkpoint."""
    model, provenance = _construct_svr(config, dino_repo, with_autoencoder=False)
    return model.to_empty(device="cpu").eval(), provenance


def load_legacy_svr(
    checkpoint: str | Path,
    device: str | torch.device = "cpu",
    *,
    dino_repo: str | Path | None = None,
) -> tuple[torch.nn.Module, dict]:
    """Load the published denoiser, DINO and original DeepCAD VAE from one file."""
    checkpoint_path = Path(checkpoint).expanduser().resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
    hparams = checkpoint["hyper_parameters"]
    if OmegaConf.is_config(hparams):
        hparams = OmegaConf.to_container(hparams, resolve=False)
    config = dict(hparams["model"])
    if config["name"] != "Diffusion_condition" or config["condition"] != ["single_img"]:
        raise ValueError("This backend supports only the historical Diffusion_condition single_img model.")
    contract = {
        "diffusion_latent": 768, "num_max_faces": 30, "pad_method": "random",
        "addition_tag": False, "diffusion_type": "epsilon", "loss": "l2",
        "autoencoder": "AutoEncoder_1119_light", "train_decoder": False,
    }
    if any(config[key] != value for key, value in contract.items()):
        raise ValueError(f"The historical SVR checkpoint must satisfy {contract}.")
    weights = checkpoint["state_dict"]
    if len(weights) != 1375 or any(not key.startswith("model.") for key in weights):
        raise ValueError("Unexpected checkpoint signature: expected 1375 model.* tensors.")
    weights = {key[len("model."):]: value for key, value in weights.items()}

    # 完整 checkpoint 已带 AE；不重新读取另一份 AE，也不下载 DINO 权重。
    original_ae_path = config["autoencoder_weights"]
    config["autoencoder_weights"] = None
    added_is_aug = "is_aug" not in config
    if added_is_aug:
        config["is_aug"] = hparams["dataset"]["is_aug"]
    model, source_provenance = _construct_svr(config, dino_repo, with_autoencoder=True)
    model.policy.middle_block_passes = config.get("middle_block_passes", 1)
    policy_keys = model.policy.state_dict().keys()
    weights = {(f"policy.{key}" if key in policy_keys else key): value for key, value in weights.items()}
    result = model.load_state_dict(weights, strict=True, assign=True)
    if any(tensor.is_meta for tensor in (*model.parameters(), *model.buffers())):
        raise RuntimeError("Historical model still contains unmaterialized meta tensors.")
    model.to(device).eval()
    provenance = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "global_step": checkpoint["global_step"], "epoch": checkpoint["epoch"],
        **source_provenance,
        "model_class": "src.models.diffusion.legacy.SingleViewSVR",
        "autoencoder_class": "src.models.vae.legacy.AutoEncoder_light",
        "original_autoencoder_path": original_ae_path,
        "autoencoder_weight_source": "model.ae_model.* in the complete diffusion checkpoint",
        "dino_model": "dinov2_vitl14_reg",
        "dino_weight_source": "model.img_model.* in the complete diffusion checkpoint",
        "constructor_added_is_aug": config["is_aug"] if added_is_aug else None,
        "strict_load": True, "state_key_count": len(weights),
        "missing_keys": list(result.missing_keys), "unexpected_keys": list(result.unexpected_keys),
        "native_inference_preserved": True,
        "model_config": config,
        "sampling": {
            "initial_noise": "CPU torch.randn then transfer to model device",
            "step_noise": "DDPMScheduler default generator on model device",
            "candidate_batch_size": 1,
            "steps": len(model.noise_scheduler.timesteps),
            "prediction_type": model.noise_scheduler.config.prediction_type,
        },
        "input_shapes": {"images": "[B,3,224,224]"},
    }
    return model, provenance


def load_preference_svr(
    original_checkpoint: str | Path,
    preference_checkpoint: str | Path,
    device: str | torch.device = "cpu",
    *,
    dino_repo: str | Path | None = None,
) -> tuple[torch.nn.Module, dict]:
    """严格把 DPO policy 装回原生 SVR，保留原 AE、DINO 与完整采样行为。

    reference 和冻结 DINO 必须逐 tensor 等于原 checkpoint；只替换实际
    训练的五个模块。所有合同先检查，再更新权重，不宽松加载或重建新 VAE。
    """

    original_path = Path(original_checkpoint).expanduser().resolve()
    preference_path = Path(preference_checkpoint).expanduser().resolve()
    model, provenance = load_legacy_svr(
        original_path, "cpu", dino_repo=dino_repo,
    )
    checkpoint = torch.load(preference_path, map_location="cpu", mmap=True, weights_only=False)
    hparams = checkpoint["hyper_parameters"]
    if OmegaConf.is_config(hparams):
        hparams = OmegaConf.to_container(hparams, resolve=False)
    if hparams["model"]["name"] != "PreferenceDiffusion":
        raise ValueError("Expected a complete PreferenceDiffusion checkpoint.")
    if hparams["model"]["legacy_model_config"] != provenance["model_config"]:
        raise ValueError("DPO legacy model configuration differs from the original SVR checkpoint.")
    original_hash = sha256_file(original_path)
    if hparams["dataset"]["provenance"]["source_checkpoint_sha256"] != original_hash:
        raise ValueError("DPO source checkpoint hash differs from the original SVR checkpoint.")

    original_policy = model.policy.state_dict()
    original_dino = model.img_model.state_dict()
    expected = {
        **{f"model.policy.{key}": value for key, value in original_policy.items()},
        **{f"model.reference.{key}": value for key, value in original_policy.items()},
        **{f"model.image_encoder.{key}": value for key, value in original_dino.items()},
    }
    if (hparams["model"].get("geometry") or {}).get("enabled") or hparams["model"].get("model_source") == "photo":
        raise ValueError("Expected a grey SVR DPO policy without auxiliary geometry loss.")
    weights = checkpoint["state_dict"]
    missing, unexpected = set(expected) - set(weights), set(weights) - set(expected)
    if missing or unexpected:
        raise ValueError(f"DPO state keys differ: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
    for key, original in expected.items():
        value = weights[key]
        if value.shape != original.shape or value.dtype != original.dtype:
            raise ValueError(f"DPO tensor shape/dtype differs from the original SVR: {key}")
        if not key.startswith("model.policy.") and not torch.equal(value, original):
            raise ValueError(f"Frozen DPO reference/DINO differs from the original SVR: {key}")

    # 仅替换 policy；原生模型中的其他模块和 scheduler 均保持原 checkpoint。
    model.policy.middle_block_passes = hparams["model"].get("middle_block_passes", 1)
    model.policy.load_state_dict(
        {key: weights[f"model.policy.{key}"] for key in original_policy}, strict=True, assign=True,
    )
    model.to(device).eval()
    provenance["checkpoint_sha256"] = original_hash
    provenance["preference"] = {
        "checkpoint": str(preference_path), "checkpoint_sha256": sha256_file(preference_path),
        "global_step": checkpoint["global_step"], "epoch": checkpoint["epoch"],
        "source_checkpoint_sha256": original_hash,
        "strict_load": True, "model_config_equal": True,
        "middle_block_passes": model.policy.middle_block_passes,
        "policy_modules": list(model.policy._modules), "policy_tensor_count": len(original_policy),
        "reference_equal_original": True, "reference_tensor_count": len(original_policy),
        "dino_equal_original": True, "dino_tensor_count": len(original_dino),
        "autoencoder_weight_source": "unchanged original complete SVR checkpoint",
        "training_geometry_enabled": False,
    }
    return model, provenance


@torch.no_grad()
def encode_original_gt(model: torch.nn.Module, gt_npz: str | Path) -> np.ndarray:
    """原版 AE 以 FP32 编码 identity GT，返回未 padding 的 [N,64]=mean/std。

    输入面、半边及 face order 直接来自原始 data.npz；去掉 self-face
    connectivity 的规则与历史 VAE dataset 相同，不做旋转或图像条件编码。
    """
    autoencoder = model.ae_model
    if autoencoder.training or next(autoencoder.parameters()).dtype != torch.float32:
        raise ValueError("GT encoding requires the original AE in eval mode and float32.")
    device = next(autoencoder.parameters()).device
    with np.load(gt_npz) as arrays:
        faces = torch.as_tensor(arrays["sample_points_faces"], dtype=torch.float32, device=device)
        edges = torch.as_tensor(arrays["sample_points_lines"], dtype=torch.float32, device=device)
        connectivity = torch.as_tensor(arrays["edge_face_connectivity"], dtype=torch.long, device=device)
    connectivity = connectivity[connectivity[:, 1] != connectivity[:, 2]]
    batch = {
        "face_points": faces,
        "edge_points": edges,
        "edge_face_connectivity": connectivity,
        "attn_mask": torch.zeros((len(faces), len(faces)), dtype=torch.bool, device=device),
        "face_counts": torch.tensor([len(faces)], dtype=torch.long, device=device),
    }
    with torch.autocast(device_type=device.type, enabled=False):
        encoded = autoencoder.encode(batch, True)["face_features"]
        # 原 sample() 即使 use_mean 也抽噪声；直接保留同一 posterior 公式，
        # 避免 GT 缓存写入消耗候选采样的随机状态。
        posterior = autoencoder.gaussian_proj(encoded).reshape(-1, autoencoder.face_feature_dim, 2)
        mean = posterior[:, :, 0]
        std = torch.exp(0.5 * posterior[:, :, 1])
        statistics = torch.cat((mean, std), dim=1)
    return statistics.cpu().numpy()


def _greedy_mapping(distance: torch.Tensor, threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
    """复用旧版按顺序保留首个不重复面的规则，同时记录所有输入的归属。"""
    kept: list[int] = []
    assignment: list[int] = []
    # 30 个面的小矩阵一次转 CPU，避免逐元素 GPU 同步。
    for row in distance.detach().cpu():
        duplicate = next((index for index, previous in enumerate(kept) if row[previous] < threshold), None)
        if duplicate is None:
            assignment.append(len(kept))
            kept.append(len(assignment) - 1)
        else:
            assignment.append(duplicate)
    return torch.tensor(kept, dtype=torch.long), torch.tensor(assignment, dtype=torch.long)


@torch.no_grad()
def decode_candidate(model: torch.nn.Module, latent: torch.Tensor) -> dict:
    """以旧版两级去重解码一组 [30,32]，保留原生 raw 字段及面索引映射。"""
    if latent.shape != (30, 32):
        raise ValueError(f"Expected one [30,32] latent, received {tuple(latent.shape)}.")
    distance = (latent[:, None] - latent[None, :]).abs().mean(dim=-1)
    keep, slots_to_face = _greedy_mapping(distance, 1e-2)
    face_z = latent[keep.to(latent.device)]

    # 捕获原生 decode 已经算出的曲面，避免另一次 AE 前向改变数值。
    decoded: dict[str, torch.Tensor] = {}
    handles = [
        model.ae_model.face_points_decoder.register_forward_hook(
            lambda module, inputs, output: decoded.__setitem__("local", output)),
        model.ae_model.face_center_scale_decoder.register_forward_hook(
            lambda module, inputs, output: decoded.__setitem__("bbox", output)),
    ]
    try:
        raw = model.ae_model.inference(face_z)
    finally:
        for handle in handles:
            handle.remove()
    # Keep the raw on-disk schema used for the original 3,505 comparisons.
    raw["face_features"] = raw.pop("face_latents")
    surface = denormalize_coord1112(decoded["local"], decoded["bbox"])
    # 原 AE 的去重距离同时含 XYZ 和 normal 六通道，严格保留其语义。
    geometry_distance = torch.sqrt(
        ((surface[:, None] - surface[None, :]) ** 2).sum(dim=-1),
    ).mean(dim=(-1, -2))
    geometry_keep, face_to_geometry = _greedy_mapping(geometry_distance, 1e-3)
    return {
        "latent": latent.detach().float().cpu(),
        "raw": {
            key: value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
            for key, value in raw.items()
        },
        "latent_keep_indices": keep,
        "slot_to_face": slots_to_face,
        "geometry_keep_indices": geometry_keep,
        "face_to_geometry": face_to_geometry,
    }


@torch.no_grad()
def sample_candidates(
    model: torch.nn.Module,
    images: torch.Tensor,
    seeds: Sequence[int],
    *, steps: int = 1000,
) -> list[dict]:
    """逐候选采样，保持旧版 batch=1 的 RNG 与浮点语义。

    ``images`` 是已完成旧版 resize/ImageNet normalize 的 [B,3,224,224]。
    每张图对应一个 seed；生成 K 个候选时显式重复图片和提供 K 个 seed。
    返回的 latent 未去重，可直接用于偏好训练；raw 完全沿用原 AE 输出。
    """
    if images.ndim != 4 or images.shape[1:] != (3, 224, 224):
        raise ValueError("images must have shape [B,3,224,224].")
    if len(images) != len(seeds):
        raise ValueError("Each image must have one candidate seed.")
    if model.training:
        raise ValueError("Candidate generation requires model.eval().")
    if len(model.noise_scheduler.timesteps) != steps:
        model.noise_scheduler.set_timesteps(steps)
    device = next(model.parameters()).device
    cuda_devices = [device.index] if device.type == "cuda" else []
    results = []
    for image, seed in zip(images, seeds):
        # 保存调用方 RNG；初始噪声原生在 CPU 采样，step noise 则在 model device。
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(int(seed))
            if device.type == "cuda":
                torch.cuda.default_generators[device.index].manual_seed(int(seed))
            latent = torch.randn((1, 30, 32)).to(device)
            condition = model.policy.image_condition(model.img_model(image.to(device)[None]))
            for timestep in model.noise_scheduler.timesteps:
                prediction = model.policy(latent, timestep.reshape(-1).to(device), condition)
                latent = model.noise_scheduler.step(prediction, timestep, latent).prev_sample
            result = decode_candidate(model, latent[0])
            result["seed"] = int(seed)
            results.append(result)
    return results
