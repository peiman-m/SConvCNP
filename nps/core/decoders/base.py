from abc import ABC, abstractmethod

import torch.nn as nn

from ..output_types import NPOutput


class BaseDecoder(nn.Module, ABC):
    """Represents a neural process decoder base class"""

    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def forward(self, *args, **kwargs) -> NPOutput:
        pass
