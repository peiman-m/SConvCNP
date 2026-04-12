import torch

from ..mlp import MLP
from .base import BaseDecoder


class CNPDecoder(BaseDecoder):
    def __init__(
        self,
        z_decoder: MLP,
    ) -> None:
        super().__init__()
        self.z_decoder = z_decoder

    def forward(self, z: torch.Tensor, xt: torch.Tensor | None = None) -> torch.Tensor:
        # Process target points if provided
        zt = z if xt is None else z[..., -xt.shape[-2] :, :]
        zt = self.z_decoder(zt)
        return zt
