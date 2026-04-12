import torch
import torch.nn as nn

from ...utils.helpers import preprocess_observations
from ..mlp import MLP
from ..transformers import (
    EfficientQueryTransformerEncoder,
    TransformerEncoder,
)
from .base import BaseEncoder


class TNPEncoder(BaseEncoder):
    def __init__(
        self,
        transformer_encoder: (
            TransformerEncoder
            | EfficientQueryTransformerEncoder
        ),
        xy_encoder: MLP,
        x_encoder: MLP | None = None,
        y_encoder: MLP | None = None,
    ) -> None:
        super().__init__()

        self.transformer_encoder = transformer_encoder
        self.xy_encoder = xy_encoder
        self.x_encoder = x_encoder or nn.Identity()
        self.y_encoder = y_encoder or nn.Identity()

    def _encode_inputs(
        self, xc: torch.Tensor, yc: torch.Tensor, xt: torch.Tensor, yt: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nc, nt = xc.shape[1], xt.shape[1]

        # Encode x values
        x = torch.cat((xc, xt), dim=1)
        x_encoded = self.x_encoder(x)
        xc_encoded, xt_encoded = x_encoded.split((nc, nt), dim=1)

        # Encode y values
        y = torch.cat((yc, yt), dim=1)
        y_encoded = self.y_encoder(y)
        yc_encoded, yt_encoded = y_encoded.split((nc, nt), dim=1)

        # Concatenate and encode x,y pairs
        zc = self.xy_encoder(torch.cat((xc_encoded, yc_encoded), dim=-1))
        zt = self.xy_encoder(torch.cat((xt_encoded, yt_encoded), dim=-1))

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

        # Encode inputs
        zc, zt = self._encode_inputs(xc, yc, xt, yt)

        # Create attention mask
        batch_size, nc, nt = *xc.shape[:2], xt.shape[1]
        mask = self._create_attention_mask(batch_size, nc, nt, xc.device)

        # Apply transformer encoder
        return self.transformer_encoder(zc, zt, mask)
