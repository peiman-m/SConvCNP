from abc import ABC, abstractmethod
from collections.abc import Callable

import torch
import torch.nn as nn
from omegaconf import ListConfig


class BaseEmbedding(nn.Module, ABC):
    """
    Base class for an embedding.

    Args:
        active_dims (int | list[int] | tuple[int] | set[int]): The indices of input
            dimensions to be embedded.
    """

    def __init__(self, active_dims: int | list[int] | tuple[int] | set[int]):
        super().__init__()

        # Convert OmegaConf ListConfig to list if needed
        if isinstance(active_dims, ListConfig):
            active_dims = list(active_dims)

        # Normalize `active_dims` to a tuple for consistent handling
        if isinstance(active_dims, int):
            self.active_dims = (active_dims,)
        elif isinstance(active_dims, (list, tuple, set)):
            self.active_dims = tuple(set(active_dims))
        else:
            raise ValueError(
                "`active_dims` must be an integer or "
                "a collection of integers (e.g., list, tuple, set)."
            )

        self.in_dim = None  # Placeholder for input dimension
        self.out_dim = None  # Placeholder for output dimension

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the embedding.

        Args:
            x (torch.Tensor): Input tensor of shape (B, ..., D).

        Returns:
            torch.Tensor: Embedded tensor.
        """
        if x.ndim < 2:
            raise ValueError(
                "Input tensor must have at least 2 dimensions "
                "(batch size and feature dimensions)."
            )

        D = x.shape[-1]

        # Validate active_dims range
        if max(self.active_dims) >= D or min(self.active_dims) < -D:
            raise ValueError(
                f"`active_dims` indices must be in range [{-D}, {D - 1}], "
                f"got {self.active_dims}."
            )

        # Adjust negative indices to positive equivalents and remove duplicates
        adjusted_active_dims = tuple(
            set(dim if dim >= 0 else D + dim for dim in self.active_dims)
        )

        # Extract active dimensions for embedding
        # Shape: (B, ..., len(active_dims))
        x_active = x[..., adjusted_active_dims]

        # Perform embedding on active dimensions
        # Shape: (B, ..., out_dim)
        x_embedded = self._embed(x_active)

        # Concatenate non-active dimensions with embedded dimensions
        non_active_dims = [i for i in range(D) if i not in adjusted_active_dims]
        x_non_active = x[..., non_active_dims]  # Shape: (B, ..., len(non_active_dims))

        return torch.cat((x_non_active, x_embedded), dim=-1)

    @abstractmethod
    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        """
        Abstract method to define the embedding operation.

        Args:
            x (torch.Tensor): Tensor with active dimensions of
                shape (B, ..., len(active_dims)).

        Returns:
            torch.Tensor: Embedded tensor.
        """
        pass


class RandomFourierFeaturesEmbedding(BaseEmbedding):
    """
    Random Fourier Feature Embedding: Maps inputs into a
    higher-dimensional space using sin and cos functions of
    randomly initialized frequencies.

    Args:
        in_dim (int): Input dimensionality of the data.
        active_dims (int | list[int] | tuple[int] | set[int] | None): Indices of input
            dimensions to be embedded. If None, all dimensions are used.
        num_frequencies (int): Number of frequencies for the Fourier features.
        init_frequencies_fn (Callable | None): Function to initialize random
            frequencies. Should accept two arguments: (num_active_dims, num_frequencies).
    """

    def __init__(
        self,
        in_dim: int,
        num_frequencies: int,
        active_dims: int | list[int] | tuple[int] | set[int] | None = None,
        init_frequencies_fn: Callable | None = None,
    ):
        # If active_dims is None, use all dimensions
        if active_dims is None:
            active_dims = tuple(range(in_dim))

        # Convert OmegaConf ListConfig to list if needed
        if isinstance(active_dims, ListConfig):
            active_dims = list(active_dims)

        super().__init__(active_dims=active_dims)

        # Validate inputs
        if num_frequencies <= 0:
            raise ValueError("`num_frequencies` must be a positive integer.")
        if in_dim <= 0:
            raise ValueError("`in_dim` must be a positive integer.")
        if max(self.active_dims) >= in_dim or min(self.active_dims) < -in_dim:
            raise ValueError(
                "`active_dims` indices must be in range " f"[{-in_dim}, {in_dim - 1}]."
            )

        # Adjust negative indices to positive equivalents and remove duplicates
        self.active_dims = tuple(
            sorted(set(dim if dim >= 0 else in_dim + dim for dim in self.active_dims))
        )

        # Initialize random frequencies
        if init_frequencies_fn is not None:
            random_weights = init_frequencies_fn(len(self.active_dims), num_frequencies)
        else:
            random_weights = torch.rand(len(self.active_dims), num_frequencies)

        # Register random frequencies as a buffer to avoid training updates
        self.register_buffer("random_frequencies", random_weights)

        # Set input and output dimensions
        self.in_dim = in_dim
        self.num_frequencies = num_frequencies

        # Calculate out_dim: 2 modes (sin and cos) for each frequency,
        # plus non-transformed dimensions
        self.out_dim = 2 * num_frequencies + (in_dim - len(self.active_dims))

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        """
        Embeds the active dimensions of the input tensor using Fourier features.

        Args:
            x (torch.Tensor): Input tensor of shape (B, ..., len(active_dims)).

        Returns:
            torch.Tensor: Tensor of shape (B, ..., out_dim) with Fourier features.
        """
        # Ensure the input tensor matches the expected dimensions
        D = x.shape[-1]
        if D != len(self.active_dims):
            raise ValueError(
                f"Expected input tensor with {len(self.active_dims)} "
                f"dimensions, got {D}."
            )

        # Compute sin and cos projections
        # Shape: (B, ..., num_frequencies)
        prod = 2 * torch.pi * x @ self.random_frequencies
        encoding = torch.cat(
            (torch.sin(prod), torch.cos(prod)), dim=-1
        )  # Shape: (B, ..., 2 * num_frequencies)

        return encoding
