"""
Type definitions for the NPS project.

This module contains all the dataclass type definitions used throughout the project.
Centralizing these types here makes it easier to:
1. Import them consistently from a single location
2. Make changes to type definitions that will reflect across the entire codebase
3. Maintain clean dependency structures
"""

from dataclasses import dataclass, field
from typing import Any

import torch
from torch.distributions import Distribution


@dataclass
class AttentionOutput:
    """Dataclass for attention outputs."""

    tensor: torch.Tensor
    weights: torch.Tensor | None = None
    info: str | None = None


@dataclass
class OperatorOutput:
    """Dataclass for operator outputs to improve type safety and readability."""

    tensor: torch.Tensor | tuple[torch.Tensor, ...] | None
    misc: Any = None
    info: str = None
    free_tensor: bool = field(default=True)

    def __post_init__(self) -> None:
        """Automatically free tensors if free_tensor is True."""
        if self.free_tensor:
            self._free_prev_tensors()

    def _free_prev_tensors(self) -> None:
        """Free memory by setting tensor attributes to None in misc instances."""
        if self.misc is None:
            return

        if isinstance(self.misc, (tuple, list)):
            for out in self.misc:
                if hasattr(out, "tensor") and out.tensor is not None:
                    out.tensor = None  # Direct assignment instead of replace()
        elif hasattr(self.misc, "tensor") and self.misc.tensor is not None:
            self.misc.tensor = None  # Direct assignment instead of replace()


@dataclass
class KernelOutput:
    """Dataclass for kernel outputs."""

    weights: torch.Tensor | tuple[torch.Tensor, ...]
    distribution: Distribution | tuple[Distribution, ...] | None = None
    info: str | None = None


@dataclass
class NPOutput:
    """Dataclass for neural process outputs to improve type safety and readability."""

    likelihood: Distribution  # Final layer output
    decoder_output: OperatorOutput | None = None
    encoder_output: OperatorOutput | None = None
    num_latent_samples: int | None = (
        None  # We use this to unify the metric computations across all models
    )
