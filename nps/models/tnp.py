import torch
import torch.nn as nn

from ..core.decoders import TNPDecoder
from ..core.encoders import TNPEncoder
from .base import BaseNeuralProcess, NPOutput


class TNP(BaseNeuralProcess):
    def __init__(
        self,
        encoder: TNPEncoder,
        decoder: TNPDecoder,
        likelihood: nn.Module | None = None,
    ) -> None:
        super().__init__(encoder, decoder, likelihood)

    def forward(
        self, xc: torch.Tensor, yc: torch.Tensor, xt: torch.Tensor, **kwargs
    ) -> NPOutput:
        encoder_out = self.encoder(xc, yc, xt, **kwargs)
        decoder_out = self.decoder(encoder_out, xt)
        return NPOutput(
            likelihood=self.likelihood(decoder_out),
        )
