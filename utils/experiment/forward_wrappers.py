from collections.abc import Callable
from enum import Enum, auto
from typing import Any, Type

import torch
import torch.nn as nn

from nps.core.output_types import NPOutput
from nps.models import *

from ..data import *
from .registry.base import (
    BaseWrapperRegistry,
    register_class_wrapper,
    register_instance_wrapper,
)


class QuerySubset(Enum):
    """Enum defining where predictions should be made (query subset)."""

    CONTEXT = auto()  # Predict at context points (xc)
    TARGET = auto()  # Predict at target points (xt)
    BOTH = auto()  # Predict at both context and target points

    @classmethod
    def from_str(cls, subset: str) -> "QuerySubset":
        """Convert string to QuerySubset enum (case insensitive).

        Args:
            subset: String representation of the query subset.

        Returns:
            Corresponding QuerySubset enum value.

        Raises:
            ValueError: If the input string doesn't match any valid subset.
        """
        mapping = {
            "context": cls.CONTEXT,
            "target": cls.TARGET,
            "all": cls.BOTH,
            "both": cls.BOTH,
        }

        lower_subset = subset.lower()
        if lower_subset not in mapping:
            valid_options = ", ".join(f"'{k}'" for k in mapping.keys())
            raise ValueError(
                f"Unknown query subset: '{subset}'. "
                f"Valid options are: {valid_options}"
            )

        return mapping[lower_subset]


# Type definition for the wrapper function
ModelForwardWrapper = Callable[[nn.Module, BaseBatch, dict], NPOutput]

# Global registry instance
registry = BaseWrapperRegistry[ModelForwardWrapper]()


def register_forward_wrapper(
    model_cls: Type[nn.Module] | tuple[Type[nn.Module], ...],
    batch_cls: Type[BaseBatch] | tuple[Type[BaseBatch], ...],
) -> Callable[[ModelForwardWrapper], ModelForwardWrapper]:
    """Decorator to register a forward wrapper for specific model and batch types.

    Args:
        model_cls: Model class or tuple of model classes.
        batch_cls: Batch class or tuple of batch classes.

    Returns:
        Decorator function.
    """
    return register_class_wrapper(registry, model_cls, batch_cls)


def register_instance_forward_wrapper(
    model: nn.Module,
) -> Callable[[ModelForwardWrapper], ModelForwardWrapper]:
    """Decorator to register a forward wrapper for a specific model instance.

    Args:
        model: Model instance.

    Returns:
        Decorator function.
    """
    return register_instance_wrapper(registry, model)


def get_forward_wrapper(
    model: nn.Module, batch: BaseBatch
) -> ModelForwardWrapper | None:
    """Get the appropriate forward wrapper for the given model and batch.

    Args:
        model: Model instance.
        batch: Batch instance.

    Returns:
        Forward wrapper function or None if not found.
    """
    return registry.get_wrapper(model, batch)


# Register class-based wrappers
@register_forward_wrapper(
    (
        CNP,
        ACNP,
        TNP,
        TETNP,
        ConvCNP,
    ),
    (
        Batch,
        SyntheticBatch,
        PredPreyBatch,
        TrafficBatch,
    ),
)
def cnp_forward_wrapper(
    model: nn.Module, 
    batch: Batch, 
    **kwargs: Any
) -> NPOutput:
    # Extract and parse query_subset parameter
    query_subset_param = kwargs.pop("query_subset", "target")
    if isinstance(query_subset_param, str):
        query_subset = QuerySubset.from_str(query_subset_param)
    else:
        query_subset = query_subset_param

    # Determine query points based on subset
    if query_subset == QuerySubset.CONTEXT:
        xq = batch.xc
    elif query_subset == QuerySubset.TARGET:
        xq = batch.xt
    elif query_subset == QuerySubset.BOTH:
        xq = batch.x
    else:
        raise ValueError(f"Unsupported query subset: {query_subset}")

    return model(xc=batch.xc, yc=batch.yc, xt=xq, **kwargs)


# Register for multiple model types at once
@register_forward_wrapper(
    (CNP, ACNP, TNP, TETNP, ConvCNP),
    ImageBatch,
)
def flat_xy_cnp_forward_wrapper(
    model: nn.Module, 
    batch: ImageBatch, 
    **kwargs
) -> NPOutput:
    """Forward wrapper for NP variants with ImageBatch."""
    # Extract and parse query_subset parameter
    query_subset_param = kwargs.pop("query_subset", "target")
    if isinstance(query_subset_param, str):
        query_subset = QuerySubset.from_str(query_subset_param)
    else:
        query_subset = query_subset_param

    # Determine query points based on subset
    if query_subset == QuerySubset.CONTEXT:
        xq = batch.xc_flat
    elif query_subset == QuerySubset.TARGET:
        xq = batch.xt_flat
    elif query_subset == QuerySubset.BOTH:
        xq = batch.x_flat
    else:
        raise ValueError(f"Unsupported query subset: {query_subset}")

    return model(xc=batch.xc_flat, yc=batch.yc_flat, xt=xq, **kwargs)


# Register for ConvCNP with ImageBatch
@register_forward_wrapper(
    GridConvCNP,
    ImageBatch,
)
def grid_xy_cnp_forward_wrapper(
    model: nn.Module, 
    batch: ImageBatch, 
    **kwargs
) -> NPOutput:
    """Forward wrapper for GridConvCNP with ImageBatch."""
    # Extract and parse query_subset parameter
    query_subset_param = kwargs.pop("query_subset", "target")
    if isinstance(query_subset_param, str):
        query_subset = QuerySubset.from_str(query_subset_param)
    else:
        query_subset = query_subset_param

    # Determine query mask based on subset
    if query_subset == QuerySubset.CONTEXT:
        y_mq = batch.y_mc_grid
    elif query_subset == QuerySubset.TARGET:
        y_mq = batch.mt_grid
    elif query_subset == QuerySubset.BOTH:
        y_mq = torch.ones_like(batch.y_mc_grid)
    else:
        raise ValueError(f"Unsupported query subset: {query_subset}")

    return model(y_mc=batch.y_mc_grid, y=batch.y_grid, y_mt=y_mq, **kwargs)
