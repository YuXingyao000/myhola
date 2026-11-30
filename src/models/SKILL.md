---
name: img2brep-diffusion-model-maintenance
description: Maintain the grey-render HoLa SVR denoiser, DPO training objective and published checkpoint loader.
---

# Diffusion 模块维护

- `diffusion/denoiser.py` 定义单图全局 CLS concat 和面 slot 的 24 层 Transformer。`diffusion/losses.py` 定义逐对象 epsilon MSE 和 DPO logit。`diffusion/preference.py` 管理 policy、冻结 reference、冻结 DINO 与两项训练损失。
- `../datasets/preference.py` 读取 GT posterior mean 与同图离线偏好对。缓存后 32 维为 std。随机复制、打乱 GT 面以填充 30 个 slot。面级标签需要同一个 padding index。
- `diffusion/legacy.py` 加载发布 SVR 的完整权重，将五个去噪子模块映射到 policy。DPO checkpoint 的冻结 reference 和 DINO 必须与发布权重一致。推理经原 DDPM、latent 去重和冻结 VAE 解码。
- 第一轮用 `train_diffusion_preference`，第二轮用 `train_diffusion_preference_continue` 和第一轮 policy。第二轮重新建立 Adam，完整断点续训才恢复 optimizer。
- 更换网络、latent 语义或归一化时说明对权重、缓存、训练和解码的影响。用严格加载、真实小批量梯度和固定 seed 的逐数组采样对照验证。训练与评估资产见 `blackboard/results/deepcad_svr_dpo.md`。
