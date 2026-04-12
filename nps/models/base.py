from abc import ABC, abstractmethod

import torch.nn as nn

from ..core.decoders import BaseDecoder
from ..core.encoders import BaseEncoder
from ..core.output_types import NPOutput


class BaseNeuralProcess(nn.Module, ABC):
    """Represents a neural process base class"""

    def __init__(
        self,
        encoder: BaseEncoder,
        decoder: BaseDecoder,
        likelihood: nn.Module,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.likelihood = likelihood

    @abstractmethod
    def forward(self, *args, **kwargs) -> NPOutput:
        pass


# class ConditionalNeuralProcess(BaseNeuralProcess):
#     def forward(
#         self,
#         xc: torch.Tensor,
#         yc: torch.Tensor,
#         xt: torch.Tensor,
#         **kwargs
#     ) -> NPOutput:
#         encoder_out = self.encoder(xc, yc, xt, **kwargs)
#         decoder_out = self.decoder(encoder_out.tensor, xt)
#         return NPOutput(
#             likelihood=self.likelihood(decoder_out.tensor),
#             decoder_output=decoder_out,
#             encoder_output=encoder_out,
#         )


# class LatentNeuralProcess(BaseNeuralProcess):
#     def forward(
#         self,
#         xc: torch.Tensor,
#         yc: torch.Tensor,
#         xt: torch.Tensor,
#         num_latent_samples: int = 1,
#         **kwargs,
#     ) -> NPOutput:
#         encoder_out = self.encoder(
#             xc, yc, xt, num_latent_samples=num_latent_samples, **kwargs
#         )
#         decoder_out = self.decoder(encoder_out.tensor, xt)
#         return NPOutput(
#             likelihood=self.likelihood(decoder_out.tensor),
#             encoder_output=encoder_out,
#             decoder_output=decoder_out,
#             num_latent_samples=num_latent_samples,
#         )
