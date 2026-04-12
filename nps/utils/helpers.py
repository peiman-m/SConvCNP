import copy
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


def preprocess_observations(
    xt: torch.Tensor,
    yc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Processes the observations by appending an additional density channel:
    - Unobserved target outputs (yt) are initialized as zero tensors and
        assigned a density channel of 1.
    - Observed values (yc) are assigned a density channel of 0.

    Args:
        xt (torch.Tensor): Target inputs.
        yc (torch.Tensor): Context outputs.

    Returns:
        tuple[torch.Tensor, torch.Tensor]:
            Processed yc and yt with appended density channels.
    """
    device, dtype = yc.device, yc.dtype
    kwargs = {"device": device, "dtype": dtype}

    # Create yt with same spatial shape as xt, but last dim matching yc
    yt_shape = xt.shape[:-1] + (yc.shape[-1],)
    yt = torch.zeros(yt_shape, **kwargs)

    # Density channel shape
    yc_density_shape = yc.shape[:-1] + (1,)
    yt_density_shape = yt.shape[:-1] + (1,)

    # Append density channel (0 for yc, 1 for yt)
    yc = torch.cat((yc, torch.zeros(yc_density_shape, **kwargs)), dim=-1)
    yt = torch.cat((yt, torch.ones(yt_density_shape, **kwargs)), dim=-1)

    return yc, yt


def get_clones(
    module: nn.Module,
    n: int,
) -> nn.ModuleList:
    """Create N identical layers.
    Args:
        module (nn.Module): Module to clone.
        n (int): Number of clones.
    Returns:
        nn.ModuleList: List of cloned modules.
    """
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])


def compress_batch_dimensions(
    x: torch.Tensor, other_dims: int
) -> tuple[torch.Tensor, Callable]:
    """Compress multiple batch dimensions of a tensor into a single batch dimension.

    Args:
        x (tensor): Tensor to compress.
        other_dims (int): Number of non-batch dimensions.

    Returns:
        tensor: `x` with batch dimensions compressed.
        function: Function to undo the compression of the batch dimensions.
    """
    batch_shape = x.shape[:-other_dims]

    if len(batch_shape) == 1:
        return x, lambda x: x
    else:

        def uncompress(x_after):
            return x_after.reshape(*batch_shape, *x_after.shape[1:])

        compressed_shape = (int(torch.prod(batch_shape)),) + x.shape[-other_dims:]
        return x.reshape(compressed_shape), uncompress


def convert(value, type_):
    """Convert a value to a specified type if it isn't already of that type.

    Args:
        value: The value to potentially convert.
        type_: The type to convert to.

    Returns:
        The value converted to the specified type if it wasn't already,
        or the original value if it was already of the specified type.
    """
    if isinstance(value, type_):
        return value
    else:
        return type_((value,))


def pad_concat(
    t1: torch.Tensor,
    t2: torch.Tensor,
    dim=1,
    mode="reflect",
) -> torch.Tensor:
    """Optimized concatenation with symmetric padding to match tensor shapes.

    Args:
        t1, t2 (tensor): Input tensors with shapes (batch, channels, ...)
        dim (int): Dimension to concatenate along (default is channel dimension).
        mode (str): Padding mode (default: 'reflect').

    Returns:
        tensor: Concatenated tensor.
    """
    if not (isinstance(t1, torch.Tensor) and isinstance(t2, torch.Tensor)):
        raise TypeError("Inputs must be PyTorch tensors.")

    if t1.dim() != t2.dim():
        raise ValueError("Tensors must have the same number of dimensions.")

    if t1.shape[0] != t2.shape[0]:
        raise ValueError("Batch sizes must match.")

    # Calculate padding for spatial dimensions
    pad1, pad2 = [], []
    for s1, s2 in zip(t1.shape[:0:-1], t2.shape[:0:-1]):  # Reverse spatial dimensions
        diff = s1 - s2
        pad_low, pad_high = abs(diff) // 2, abs(diff) - abs(diff) // 2

        if diff < 0:  # t1 smaller, pad t1
            pad1 += [pad_low, pad_high]
            pad2 += [0, 0]
        else:  # t2 smaller, pad t2
            pad1 += [0, 0]
            pad2 += [pad_low, pad_high]

    if any(pad1):
        t1 = F.pad(t1, pad1, mode=mode)
    if any(pad2):
        t2 = F.pad(t2, pad2, mode=mode)

    return torch.cat([t1, t2], dim=dim)
