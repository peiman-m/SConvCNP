import torch
import torch.nn as nn

from ..core.decoders import ConvCNPDecoder
from ..core.encoders import ConvCNPEncoder, GridConvCNPEncoder
from .base import BaseNeuralProcess, NPOutput


class ConvCNP(BaseNeuralProcess):
    def __init__(
        self,
        encoder: ConvCNPEncoder,
        decoder: ConvCNPDecoder,
        likelihood: nn.Module,
    ) -> None:
        super().__init__(encoder, decoder, likelihood)

    def forward(
        self,
        xc: torch.Tensor,
        yc: torch.Tensor,
        xt: torch.Tensor,
    ) -> NPOutput:
        encoder_out = self.encoder(xc, yc, xt)
        decoder_out = self.decoder(encoder_out)
        return NPOutput(
            likelihood=self.likelihood(decoder_out),
        )


class GridConvCNP(BaseNeuralProcess):
    def __init__(
        self,
        encoder: GridConvCNPEncoder,
        decoder: ConvCNPDecoder,
        likelihood: nn.Module,
    ) -> None:
        super().__init__(encoder, decoder, likelihood)

    def forward(
        self,
        y_mc: torch.Tensor,
        y: torch.Tensor,
        y_mt: torch.Tensor,
    ) -> NPOutput:
        encoder_out = self.encoder(y_mc, y, y_mt)
        decoder_out = self.decoder(encoder_out)
        return NPOutput(
            likelihood=self.likelihood(decoder_out),
        )
