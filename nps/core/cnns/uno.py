import warnings
from collections.abc import Sequence

import einops
import torch
import torch.nn as nn

from ..convolution_blocks import FourierBlock
from ..mlp import MLP
from .base import BaseCNN


class UNO(BaseCNN):
    """U-shaped Neural Operator.

    Args:
        spatial_dim (int): Dimensionality (1D or 2D).
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        modes (int | tuple[int, ...] | tuple[tuple[int, ...], ...] | None): Number of Fourier modes to keep.
            If an int, this number of modes is used for all dimensions and layers.
            If a tuple with dim elements, these modes are used for each dimension in all layers.
            If a tuple of tuples, each inner tuple specifies modes for each dimension in a layer.
        channels (int | tuple[int, ...] | None): Number of channels at every intermediate layer.
            If int, creates `num_layers` layers with the same channel count.
            If tuple, specifies the channel count for each layer individually.
        groups (int | tuple[int, ...] | None): Number of groups for grouped spectral convolution.
            If None, all convolutions use groups=1 (standard convolution).
            If an int, this groups number is used for all layers.
            If tuple, specifies the groups number for each layer individually.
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
        channels: int | tuple[int, ...] | None = None,
        num_layers: int | None = None,
        groups: int | tuple[int, ...] | None = None,
        activation: nn.Module | None = None,
        separable: bool = False,
        residual: bool = True,
        use_pos_encoding: bool = True,
    ) -> None:
        super().__init__(
            spatial_dim=spatial_dim,
            in_channels=in_channels,
            out_channels=out_channels,
        )

        # Default activation if not provided (GELU is common in FNO)
        activation = activation or nn.GELU()

        # Determine layer configurations
        if channels is not None:
            if isinstance(channels, int):
                if num_layers is None:
                    warnings.warn(
                        "`channels` is a single integer and `num_layers` is None. "
                        f"This will create a single hidden layer with {channels} channels."
                    )
                channels = (channels,) * (num_layers or 1)
            elif isinstance(channels, Sequence):
                if num_layers is not None:
                    warnings.warn(
                        "`channels` is a tuple and `num_layers` is provided. "
                        "Ignoring `num_layers`."
                    )
                channels = tuple(channels)
            else:
                raise TypeError("`channels` must be an int or a tuple of ints.")
        else:
            raise ValueError("`channels` must be provided.")

        # Determine number of groups
        if groups is None:
            groups = (1,) * (len(channels) - 1)
        else:
            if isinstance(groups, int):
                groups = (groups,) * (len(channels) - 1)
            elif isinstance(groups, Sequence):
                assert len(groups) == (len(channels) - 1), (
                    f"Groups is an interable with {len(groups)}"
                    f"which is less than num conv layers: {len(channels) - 1}"
                )
                groups = tuple(groups)
            else:
                raise TypeError("`groups` must be an int or a tuple of ints.")

        # Process modes parameter
        layer_modes = self._process_modes(spatial_dim, len(channels) - 1, modes)

        effective_in_channels = (
            in_channels + spatial_dim if use_pos_encoding else in_channels
        )

        self.input_proj = MLP(
            in_dim=effective_in_channels,
            out_dim=channels[0],
            num_layers=1,
            layer_dim=channels[0],
            activation=activation,
            feature_axis=1,  # Channel dimension
        )

        self.l1 = FourierBlock(
            spatial_dim=spatial_dim,
            in_channels=channels[0],
            out_channels=channels[1],
            modes=layer_modes[0],
            groups=groups[0],
            separable=separable,
            residual=residual,
        )
        self.l2 = FourierBlock(
            spatial_dim=spatial_dim,
            in_channels=channels[1],
            out_channels=channels[2],
            modes=layer_modes[1],
            groups=groups[1],
            separable=separable,
            residual=residual,
        )
        self.l3 = FourierBlock(
            spatial_dim=spatial_dim,
            in_channels=channels[2],
            out_channels=channels[3],
            modes=layer_modes[2],
            groups=groups[2],
            separable=separable,
            residual=residual,
        )
        self.l4 = FourierBlock(
            spatial_dim=spatial_dim,
            in_channels=channels[3],
            out_channels=channels[4],
            modes=layer_modes[3],
            groups=groups[3],
            separable=separable,
            residual=residual,
        )
        self.l5 = FourierBlock(
            spatial_dim=spatial_dim,
            in_channels=channels[4] + channels[1],
            out_channels=channels[5],
            modes=layer_modes[4],
            groups=groups[4],
            separable=separable,
            residual=residual,
        )

        self.output_proj = MLP(
            in_dim=channels[0] + channels[5],
            out_dim=out_channels,
            layer_dim=out_channels,
            num_layers=1,
            activation=activation,
            feature_axis=1,  # Channel dimension
        )

        self.use_pos_encoding = use_pos_encoding
        self.position_encoding_cache = {}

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
            x = self._encode_position(z) if x is None else x
            z = torch.cat((z, x), dim=1)

        # Input projection
        h = self.input_proj(z)

        d = h.size(-1)

        h1 = self.l1(h, out_size=d // 2)
        h2 = self.l2(h1, out_size=d // 4)
        h3 = self.l3(h2, out_size=d // 4)
        h4 = self.l4(h3, out_size=d // 2)
        h4 = torch.cat((h4, h1), dim=1)
        h5 = self.l5(h4, out_size=d)
        h5 = torch.cat((h5, h), dim=1)

        out = self.output_proj(h5)
        return out

    def _process_modes(
        self,
        spatial_dim: int,
        num_layers: int,
        modes: int | tuple[int, ...] | tuple[tuple[int, ...]],
    ) -> tuple[int | tuple[int, ...]]:
        """Process the modes argument to return a list of modes for each layer."""
        if isinstance(modes, int):
            return [(modes,) * spatial_dim] * num_layers

        if isinstance(modes, Sequence):
            if len(modes) == 0:
                raise ValueError("'modes' cannot be an empty tuple or list.")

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
            if matches_per_layer and all(isinstance(m, (Sequence, int)) for m in modes):
                processed_modes = []
                for m in modes:
                    if isinstance(m, int):
                        processed_modes.append((m,) * spatial_dim)
                    elif len(m) == spatial_dim:
                        processed_modes.append(tuple(m))
                    else:
                        raise ValueError(
                            f"Each inner tuple in 'modes' must have length {spatial_dim} "
                            f"(matching dimension), but got {len(m)}."
                        )
                return processed_modes
            raise ValueError(
                f"'modes' as a sequence of mode specifications must have length {num_layers} "
                f"(number of layers), but got {len(modes)}."
            )

        raise ValueError(
            "'modes' must be an int, a tuple of length matching dimension, "
            "or a tuple of mode specifications for each layer."
        )


class UNO_V2(BaseCNN):
    """U-shaped Neural Operator.

    Args:
        spatial_dim (int): Dimensionality (1D or 2D).
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        modes (int | tuple[int, ...] | tuple[tuple[int, ...], ...] | None): Number of Fourier modes to keep.
            If an int, this number of modes is used for all dimensions and layers.
            If a tuple with dim elements, these modes are used for each dimension in all layers.
            If a tuple of tuples, each inner tuple specifies modes for each dimension in a layer.
        channels (int | tuple[int, ...] | None): Number of channels at every intermediate layer.
            If int, creates `num_layers` layers with the same channel count.
            If tuple, specifies the channel count for each layer individually.
        groups (int | tuple[int, ...] | None): Number of groups for grouped spectral convolution.
            If None, all convolutions use groups=1 (standard convolution).
            If an int, this groups number is used for all layers.
            If tuple, specifies the groups number for each layer individually.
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
        channels: int | tuple[int, ...] | None = None,
        num_layers: int | None = None,
        groups: int | tuple[int, ...] | None = None,
        activation: nn.Module | None = None,
        separable: bool = False,
        residual: bool = True,
        use_pos_encoding: bool = True,
    ) -> None:
        super().__init__(
            spatial_dim=spatial_dim,
            in_channels=in_channels,
            out_channels=out_channels,
        )

        # Default activation if not provided (GELU is common in FNO)
        activation = activation or nn.GELU()

        # Determine layer configurations
        if channels is not None:
            if isinstance(channels, int):
                if num_layers is None:
                    warnings.warn(
                        "`channels` is a single integer and `num_layers` is None. "
                        f"This will create a single hidden layer with {channels} channels."
                    )
                channels = (channels,) * (num_layers or 1)
            elif isinstance(channels, Sequence):
                if num_layers is not None:
                    warnings.warn(
                        "`channels` is a tuple and `num_layers` is provided. "
                        "Ignoring `num_layers`."
                    )
                channels = tuple(channels)
            else:
                raise TypeError("`channels` must be an int or a tuple of ints.")
        else:
            raise ValueError("`channels` must be provided.")

        # Determine number of groups
        if groups is None:
            groups = (1,) * (len(channels) - 1)  # Default to 1 group for each layer
        else:
            if isinstance(groups, int):
                groups = (groups,) * (len(channels) - 1)
            elif isinstance(groups, Sequence):
                assert len(groups) == (len(channels) - 1), (
                    f"Groups is an interable with {len(groups)}"
                    f"which is less than num conv layers: {len(channels) - 1}"
                )
                groups = tuple(groups)
            else:
                raise TypeError("`groups` must be an int or a tuple of ints.")

        # Process modes parameter
        layer_modes = self._process_modes(spatial_dim, len(channels) - 1, modes)

        effective_in_channels = (
            in_channels + spatial_dim if use_pos_encoding else in_channels
        )

        self.input_proj = MLP(
            in_dim=effective_in_channels,
            out_dim=channels[0],
            num_layers=1,
            layer_dim=channels[0],
            activation=activation,
            feature_axis=1,  # Channel dimension
        )

        self.l1 = FourierBlock(
            spatial_dim=spatial_dim,
            in_channels=channels[0],
            out_channels=channels[1],
            modes=layer_modes[0],
            groups=groups[0],
            separable=separable,
            residual=residual,
        )
        self.l2 = FourierBlock(
            spatial_dim=spatial_dim,
            in_channels=channels[1],
            out_channels=channels[2],
            modes=layer_modes[1],
            groups=groups[1],
            separable=separable,
            residual=residual,
        )
        self.l3 = FourierBlock(
            spatial_dim=spatial_dim,
            in_channels=channels[2],
            out_channels=channels[3],
            modes=layer_modes[2],
            groups=groups[2],
            separable=separable,
            residual=residual,
        )
        self.l4 = FourierBlock(
            spatial_dim=spatial_dim,
            in_channels=channels[3],
            out_channels=channels[4],
            modes=layer_modes[3],
            groups=groups[3],
            separable=separable,
            residual=residual,
        )
        self.l5 = FourierBlock(
            spatial_dim=spatial_dim,
            in_channels=channels[4] + channels[3],
            out_channels=channels[5],
            modes=layer_modes[4],
            groups=groups[4],
            separable=separable,
            residual=residual,
        )
        self.l6 = FourierBlock(
            spatial_dim=spatial_dim,
            in_channels=channels[5] + channels[2],
            out_channels=channels[6],
            modes=layer_modes[5],
            groups=groups[5],
            separable=separable,
            residual=residual,
        )
        self.l7 = FourierBlock(
            spatial_dim=spatial_dim,
            in_channels=channels[6] + channels[1],
            out_channels=channels[7],
            modes=layer_modes[6],
            groups=groups[6],
            separable=separable,
            residual=residual,
        )

        self.output_proj = MLP(
            in_dim=channels[7] + channels[0],
            out_dim=out_channels,
            layer_dim=out_channels,
            num_layers=1,
            activation=activation,
            feature_axis=1,  # Channel dimension
        )

        self.use_pos_encoding = use_pos_encoding
        self.position_encoding_cache = {}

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
            x = self._encode_position(z) if x is None else x
            z = torch.cat((z, x), dim=1)

        # Input projection
        h_in = self.input_proj(z)

        d = h_in.size(-1)

        h1 = self.l1(h_in, out_size=d)
        h2 = self.l2(h1, out_size=d // 4)
        h3 = self.l3(h2, out_size=d // 16)
        h4 = self.l4(h3, out_size=d // 16)
        h43 = torch.cat((h4, h3), dim=1)
        h5 = self.l5(h43, out_size=d // 4)
        h52 = torch.cat((h5, h2), dim=1)
        h6 = self.l6(h52, out_size=d)
        h61 = torch.cat((h6, h1), dim=1)
        h7 = self.l7(h61, out_size=d)
        h7in = torch.cat((h7, h_in), dim=1)

        h_out = self.output_proj(h7in)
        return h_out

    def _process_modes(
        self,
        spatial_dim: int,
        num_layers: int,
        modes: int | tuple[int, ...] | tuple[tuple[int, ...]],
    ) -> tuple[int | tuple[int, ...]]:
        """Process the modes argument to return a list of modes for each layer."""
        if isinstance(modes, int):
            return [(modes,) * spatial_dim] * num_layers

        if isinstance(modes, Sequence):
            if len(modes) == 0:
                raise ValueError("'modes' cannot be an empty tuple or list.")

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
            if matches_per_layer and all(isinstance(m, (Sequence, int)) for m in modes):
                processed_modes = []
                for m in modes:
                    if isinstance(m, int):
                        processed_modes.append((m,) * spatial_dim)
                    elif len(m) == spatial_dim:
                        processed_modes.append(tuple(m))
                    else:
                        raise ValueError(
                            f"Each inner tuple in 'modes' must have length {spatial_dim} "
                            f"(matching dimension), but got {len(m)}."
                        )
                return processed_modes
            raise ValueError(
                f"'modes' as a sequence of mode specifications must have length {num_layers} "
                f"(number of layers), but got {len(modes)}."
            )

        raise ValueError(
            "'modes' must be an int, a tuple of length matching dimension, "
            "or a tuple of mode specifications for each layer."
        )
