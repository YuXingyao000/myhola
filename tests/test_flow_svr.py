from unittest.mock import patch

import torch
from torch import nn

from src.models.diffusion.flow import FlowMatchingSVR, euler32


def test_straight_path_velocity_and_frozen_image_encoder():
    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.0))
        def image_condition(self, cls):
            return cls
        def forward(self, x, t, condition):
            self.point, self.time = x, t
            return self.weight * torch.ones_like(x)

    source = nn.Module()
    source.policy = Policy()
    source.img_model = nn.Linear(1, 1)
    with patch("src.models.diffusion.flow.load_legacy_svr", return_value=(source, {"model_config": {}})):
        model = FlowMatchingSVR({"legacy_checkpoint": "fixture"}).train()
    clean = torch.zeros(2, 30, 32)
    noise = torch.full_like(clean, 3)
    t = torch.tensor([0.25, 0.75])
    with patch("torch.rand", return_value=t), patch("torch.randn_like", return_value=noise):
        result = model({"gt_latent": clean, "gt_image": torch.ones(2, 1)})
    torch.testing.assert_close(source.policy.point, clean.lerp(noise, t[:, None, None]))
    torch.testing.assert_close(source.policy.time, 999 * t)
    assert result["total_loss"].item() == 4
    result["total_loss"].backward()
    torch.testing.assert_close(source.policy.weight.grad, torch.tensor(-4.0))
    assert not model.image_encoder.training and model.image_encoder.weight.grad is None


def test_euler32_integrates_from_noise_to_data():
    steps = []
    clean, noise = torch.randn(2, 30, 32), torch.randn(2, 30, 32)
    def velocity(x, t, condition):
        steps.append(t[0].item())
        return noise - clean
    restored = euler32(velocity, noise, torch.zeros(2, 1, 256))
    torch.testing.assert_close(restored, clean, rtol=1e-5, atol=4e-6)
    assert steps == [999*i/32 for i in range(32, 0, -1)]
