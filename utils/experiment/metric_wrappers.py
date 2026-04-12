from collections.abc import Callable
from typing import Any, Type

import torch.nn as nn

from nps.core.output_types import NPOutput
from nps.models import *

from ..data import *
from .forward_wrappers import QuerySubset
from .metrics import Metric
from .registry.base import (
    BaseWrapperRegistry,
    register_class_wrapper,
    register_instance_wrapper,
)

# Type definition for the wrapper function
MetricCallWrapper = Callable[[Metric, NPOutput, BaseBatch, dict[str, Any]], Any]

# Global registry instance
registry = BaseWrapperRegistry[MetricCallWrapper]()


def register_metric_call_wrapper(
    model_cls: Type[nn.Module] | tuple[Type[nn.Module], ...],
    batch_cls: Type[BaseBatch] | tuple[Type[BaseBatch], ...],
) -> Callable[[MetricCallWrapper], MetricCallWrapper]:
    """Decorator to register a metric call wrapper for specific model and batch types.

    Args:
        model_cls: Model class or tuple of model classes.
        batch_cls: Batch class or tuple of batch classes.

    Returns:
        Decorator function.
    """
    return register_class_wrapper(registry, model_cls, batch_cls)


def register_instance_metric_wrapper(
    model: nn.Module,
) -> Callable[[MetricCallWrapper], MetricCallWrapper]:
    """Decorator to register a metric call wrapper for a specific model instance.

    Args:
        model: Model instance.

    Returns:
        Decorator function.
    """
    return register_instance_wrapper(registry, model)


def get_metric_call_wrapper(
    model: nn.Module, 
    batch: BaseBatch
) -> MetricCallWrapper | None:
    """Get the appropriate metric call wrapper for the given model and batch.

    Args:
        model: Model instance.
        batch: Batch instance.

    Returns:
        The appropriate wrapper function or None if not found.
    """
    return registry.get_wrapper(model, batch)


# Register class-based wrappers for standard neural process models
@register_metric_call_wrapper(
    (
        CNP,
        ACNP,
        TNP,
        TETNP,
        ConvCNP,
    ),
    (Batch, SyntheticBatch, PredPreyBatch, TrafficBatch),
)
def cnp_metric_wrapper(
    metric: Metric, 
    model_output: NPOutput, 
    batch: Batch, 
    **kwargs: Any
) -> Any:
    # Extract and parse query_subset parameter
    query_subset_param = kwargs.pop("query_subset", "target")
    if isinstance(query_subset_param, str):
        query_subset = QuerySubset.from_str(query_subset_param)
    else:
        query_subset = query_subset_param

    # Determine appropriate ground truth based on query subset
    if query_subset == QuerySubset.CONTEXT:
        targets = batch.yc
    elif query_subset == QuerySubset.TARGET:
        targets = batch.yt
    elif query_subset == QuerySubset.BOTH:
        targets = batch.y
    else:
        raise ValueError(f"Unsupported query subset: {query_subset}")

    return metric(model_output=model_output, targets=targets, **kwargs)


# Register for image-specific batches
@register_metric_call_wrapper(
    (CNP, ACNP, TNP, TETNP, ConvCNP, GridConvCNP),
    ImageBatch,
)
def flat_xy_cnp_metric_wrapper(
    metric: Metric, 
    model_output: NPOutput, 
    batch: ImageBatch, 
    **kwargs: Any
) -> Any:
    # Extract and parse query_subset parameter
    query_subset_param = kwargs.pop("query_subset", "target")
    if isinstance(query_subset_param, str):
        query_subset = QuerySubset.from_str(query_subset_param)
    else:
        query_subset = query_subset_param

    # Determine appropriate ground truth based on query subset
    if query_subset == QuerySubset.CONTEXT:
        targets = batch.yc_flat
    elif query_subset == QuerySubset.TARGET:
        targets = batch.yt_flat
    elif query_subset == QuerySubset.BOTH:
        targets = batch.y_flat
    else:
        raise ValueError(f"Unsupported query subset: {query_subset}")

    return metric(model_output=model_output, targets=targets, **kwargs)
