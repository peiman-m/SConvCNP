import torch

from ...utils.helpers import preprocess_observations
from ..mlp import MLP
from ..transformers import (
    TEEfficientQueryTransformerEncoder,
    TETransformerEncoder,
)
from .base import BaseEncoder


class TETNPEncoder(BaseEncoder):
    def __init__(
        self,
        transformer_encoder: (
            TETransformerEncoder
            | TEEfficientQueryTransformerEncoder
        ),
        y_encoder: MLP,
    ) -> None:
        super().__init__()

        self.transformer_encoder = transformer_encoder
        self.y_encoder = y_encoder

    def _encode_inputs(
        self, yc: torch.Tensor, yt: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Encode y values separately
        zc = self.y_encoder(yc)
        zt = self.y_encoder(yt)

        return zc, zt

    def _create_attention_mask(
        self, batch_size: int, nc: int, nt: int, device: torch.device
    ) -> torch.Tensor:
        # Create a mask where only context points can be attended to
        total_points = nc + nt
        mask = torch.full(
            (batch_size, total_points, total_points), float("-inf"), device=device
        )
        mask[:, :, :nc] = 0.0

        return mask

    def forward(
        self, xc: torch.Tensor, yc: torch.Tensor, xt: torch.Tensor
    ) -> torch.Tensor:
        # Preprocess observations (adding density channels, etc.)
        yc, yt = preprocess_observations(xt, yc)

        # Encode observations
        zc, zt = self._encode_inputs(yc, yt)

        # Create attention mask
        batch_size, nc, nt = *xc.shape[:2], xt.shape[1]
        mask = self._create_attention_mask(batch_size, nc, nt, xc.device)

        # Apply transformer encoder
        return self.transformer_encoder(zc, zt, xc, xt, mask)
