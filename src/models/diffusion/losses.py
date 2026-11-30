"""Grey SVR diffusion preference objective. Each candidate is one 30 × 32 latent."""

from torch import Tensor
import torch.nn.functional as F


def per_sample_mse(prediction: Tensor, target: Tensor) -> Tensor:
    """每个完整 [30,32] latent 等权，不按去重后的面数加权。"""
    return (prediction.float() - target.float()).square().flatten(1).mean(1)


def diffusion_dpo_loss(
    policy_winner: Tensor,
    policy_loser: Tensor,
    reference_winner: Tensor,
    reference_loser: Tensor,
    beta: float,
) -> tuple[Tensor, Tensor]:
    """输入为逐样本 epsilon MSE；正 logit 表示偏好较 reference 改善。

    沿用 Diffusion-DPO 官方实现的 uniform-t、mean-MSE 与 -beta/2 约定：
    https://github.com/SalesforceAIResearch/DiffusionDPO/blob/main/train.py
    beta 已是该简化目标的有效系数，不再额外乘 diffusion 步数。
    """
    policy_gap = policy_winner - policy_loser
    reference_gap = reference_winner.detach() - reference_loser.detach()
    logits = -0.5 * beta * (policy_gap - reference_gap)
    return -F.logsigmoid(logits).mean(), logits
