import warnings
from collections.abc import Sequence

import einops
import torch
import torch.nn as nn

from ...utils.helpers import compress_batch_dimensions
from ..convolution_blocks import FourierBlock, SequentialBlock
from ..mlp import MLP
from .base import BaseCNN


class FNO(BaseCNN):
    """Fourier Neural Operator.

    Args:
        spatial_dim (int): Dimensionality (1D or 2D).
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        modes (int | tuple[int, ...] | tuple[tuple[int, ...], ...] | None): Number of Fourier modes to keep.
            If an int, this number of modes is used for all dimensions and layers.
            If a tuple with dim elements, these modes are used for each dimension in all layers.
            If a tuple of tuples, each inner tuple specifies modes for each dimension in a layer.
        groups (int | tuple[int, ...] | None): Number of groups for grouped spectral convolution.
            If None, all convolutions use groups=1 (standard convolution).
            If an int, this groups number is used for all layers.
            If tuple, specifies the groups number for each layer individually.
        channels (int | tuple[int, ...] | None): Number of channels at every intermediate layer.
            If int, creates `num_layers` layers with the same channel count.
            If tuple, specifies the channel count for each layer individually.
        num_layers (int | None): Number of layers. Used if `channels` is an int.
        activation (nn.Module | None): Activation function to use. Defaults to nn.GELU().
        p_dropout (float): Dropout probability (default: 0.0).
        residual (bool): Use residual connections. Defaults to True.
        separable (bool): Use depthwise separable spectral convolutions. Defaults to False.
        use_pos_encoding (bool): Include positional embedding. Defaults to False.
    """

    def __init__(
        self,
        spatial_dim: int,
        in_channels: int,
        out_channels: int,
        modes: int | tuple[int, ...] | tuple[tuple[int, ...]],
        groups: int | tuple[int, ...] | None = None,
        channels: int | tuple[int, ...] = None,
        num_layers: int = None,
        activation: nn.Module | None = None,
        p_dropout: float = 0.0,
        separable: bool = False,
        residual: bool = True,
        use_pos_encoding: bool = False,
    ) -> None:
        super().__init__(
            spatial_dim=spatial_dim,
            in_channels=in_channels,
            out_channels=out_channels,
        )

        activation = nn.GELU() if activation is None else activation
        effective_in_channels = (
            in_channels + spatial_dim if use_pos_encoding else in_channels
        )
        self.channels = self._process_channels(channels, num_layers)
        self.layer_modes = self._process_modes(
            spatial_dim, len(self.channels) + 1, modes
        )
        self.layer_groups = self._process_groups(len(self.channels) + 1, groups)

        self.use_pos_encoding = use_pos_encoding
        self.position_encoding_cache = {}

        # Build FNO layers
        layers = []

        # Input projection
        layers.append(
            MLP(
                in_dim=effective_in_channels,
                out_dim=self.channels[0],
                feature_axis=1,
            )
        )

        for i, out_ch in enumerate(self.channels):
            layers.append(
                FourierBlock(
                    spatial_dim=spatial_dim,
                    in_channels=self.channels[i - 1] if i > 0 else self.channels[0],
                    out_channels=out_ch,
                    modes=self.layer_modes[i],
                    groups=self.layer_groups[i],
                    activation=activation,
                    separable=separable,
                    residual=residual,
                )
            )
            if p_dropout > 0:
                layers.append(nn.Dropout(p_dropout))

        # Final spectral block
        layers.append(
            FourierBlock(
                spatial_dim=spatial_dim,
                in_channels=self.channels[-1],
                out_channels=self.channels[-1],
                modes=self.layer_modes[-1],
                groups=self.layer_groups[-1],
                activation=activation,
                separable=separable,
                residual=residual,
            )
        )

        # output projection
        layers.append(
            MLP(
                in_dim=self.channels[-1],
                out_dim=out_channels,
                feature_axis=1,
            )
        )

        self.net = SequentialBlock(*layers)

    def _process_channels(self, channels, num_layers):
        if isinstance(channels, int):
            if num_layers is None:
                warnings.warn(
                    "Single int `channels` and no `num_layers` provided. Using 1 layer."
                )
            return (channels,) * (num_layers or 1)
        if isinstance(channels, Sequence):
            if num_layers is not None:
                warnings.warn("`channels` is a sequence. `num_layers` will be ignored.")
            return tuple(channels)
        raise TypeError("`channels` must be an int or a sequence of ints.")

    def _process_modes(self, spatial_dim, num_layers, modes):
        if isinstance(modes, int):
            return [(modes,) * spatial_dim] * num_layers

        if isinstance(modes, Sequence):
            flat_ints = all(isinstance(m, int) for m in modes)
            matches_per_dim = flat_ints and len(modes) == spatial_dim
            matches_per_layer = len(modes) == num_layers
            if matches_per_dim and matches_per_layer:
                raise ValueError(
                    f"Ambiguous `modes`: flat length-{len(modes)} sequence could mean "
                    f"per-dimension or per-layer (spatial_dim == num_layers == {spatial_dim}). "
                    f"Use a nested tuple for per-layer, e.g. (({','.join(str(m) for m in modes)}),) * {num_layers}."
                )
            if matches_per_dim:
                return [tuple(modes)] * num_layers
            if matches_per_layer:
                processed = []
                for m in modes:
                    if isinstance(m, int):
                        processed.append((m,) * spatial_dim)
                    elif len(m) == spatial_dim:
                        processed.append(tuple(m))
                    else:
                        raise ValueError(
                            f"Each mode tuple must have {spatial_dim} elements, got {len(m)}."
                        )
                return processed
            raise ValueError(
                f"`modes` must have length {num_layers}, got {len(modes)}."
            )

        raise TypeError(
            "`modes` must be int, tuple of ints (per dimension), "
            "or tuple of tuples (per layer)."
        )

    def _process_groups(self, num_layers, groups):
        if groups is None:
            return [None] * num_layers
        if isinstance(groups, int):
            return [groups] * num_layers
        if isinstance(groups, Sequence):
            if len(groups) == num_layers:
                return tuple(groups)
            raise ValueError(
                f"`groups` must have length {num_layers}, got {len(groups)}."
            )
        raise TypeError("`groups` must be None, an int, or a sequence of ints.")

    def _encode_position(self, tensor: torch.Tensor) -> torch.Tensor:

        B, C, *spatial_shape = tensor.shape

        cache_key = tuple(spatial_shape)

        if cache_key not in self.position_encoding_cache:
            grids = torch.meshgrid(
                [torch.linspace(-1, 1, steps=d) for d in spatial_shape],
                indexing="ij",
            )
            self.position_encoding_cache[cache_key] = torch.stack(grids, dim=0)

        position_encoding = self.position_encoding_cache[cache_key].to(tensor.device)
        return einops.repeat(position_encoding, "... -> b ...", b=B)

    def forward(
        self,
        z: torch.Tensor,
        x: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_pos_encoding:
            if x is None:
                x = self._encode_position(z)
            z = torch.cat((x, z), dim=1)

        z, uncompress = compress_batch_dimensions(z, self.spatial_dim + 1)
        z = self.net(z)
        return uncompress(z)
