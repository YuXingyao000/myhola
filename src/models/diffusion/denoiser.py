"""HoLa single-view denoiser used by both grey-render DPO stages."""

import torch
from torch import Tensor, nn

from src.models.blocks import sincos_embedding


def projection(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
        nn.Linear(hidden_dim, output_dim),
    )


def encode_face_tokens(encoder: nn.TransformerEncoder, tokens: Tensor, middle_passes: int) -> Tensor:
    if middle_passes == 1:
        return encoder(tokens)
    layers = encoder.layers
    for i in range(6):
        tokens = layers[i](tokens)
    for _ in range(middle_passes):
        for i in range(6, 18):
            tokens = layers[i](tokens)
    for i in range(18, 24):
        tokens = layers[i](tokens)
    return encoder.norm(tokens)


class SVRDenoiser(nn.Module):
    """Predict epsilon for 30 face slots using one shared DINOv2 CLS vector."""

    middle_block_passes = 1

    def __init__(self):
        super().__init__()
        # Preserve the registration order used by the DPO Adam checkpoints.
        self.p_embed = projection(32, 768, 768)
        self.time_embed = projection(1024, 1024, 1024)
        layer = nn.TransformerEncoderLayer(
            d_model=1024, nhead=16, dim_feedforward=2048, dropout=0.1,
            activation="relu", batch_first=True, norm_first=True,
        )
        self.net1 = nn.TransformerEncoder(layer, 24, norm=nn.LayerNorm(1024), enable_nested_tensor=False)
        self.fc_out = projection(1024, 1024, 32)
        self.img_fc = projection(1024, 1024, 256)

    def image_condition(self, cls: Tensor) -> Tensor:
        return self.img_fc(cls)[:, None]  # [B,1,256]

    def forward(self, noisy_latent: Tensor, timestep: Tensor, condition: Tensor) -> Tensor:
        time = self.time_embed(sincos_embedding(timestep, self.time_embed[0].in_features))[:, None]
        face = self.p_embed(noisy_latent)  # [B,30,768]
        tokens = torch.cat((face, condition.expand(-1, face.shape[1], -1)), dim=-1)
        tokens = tokens + time
        return self.fc_out(encode_face_tokens(self.net1, tokens, self.middle_block_passes))
