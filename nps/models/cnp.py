import torch
import torch.nn as nn

from ..core.decoders import CNPDecoder
from ..core.encoders import CNPEncoder
from .base import BaseNeuralProcess, NPOutput


class CNP(BaseNeuralProcess):
    def __init__(
        self,
        encoder: CNPEncoder,
        decoder: CNPDecoder,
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
