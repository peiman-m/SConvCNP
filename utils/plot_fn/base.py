import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import get_args, get_origin

import matplotlib.pyplot as plt
import wandb
from omegaconf import ListConfig

from nps.models.base import BaseNeuralProcess

from ..data.base import BaseBatch
from ..experiment.forward_wrappers import ModelForwardWrapper, get_forward_wrapper
from ..experiment.metric_wrappers import MetricCallWrapper, get_metric_call_wrapper


class BaseNeuralProcessPlotter(ABC):
    """A class to handle plotting of Neural Process model predictions."""

    @staticmethod
    def _omegaconf_to_python_types(value, target_type):
        """Convert OmegaConf types to corresponding
        Python types based on type hints.

        Args:
            value: The value to convert
                (could be ListConfig, or native Python type)
            target_type: The target type annotation from
                the function signature

        Returns:
            The converted value in the appropriate Python type
        """
        # Handle None values
        if value is None:
            return None

        # Get the origin and args of the type annotation
        origin = get_origin(target_type)
        args = get_args(target_type)

        # Handle Union types (e.g., tuple[float, float] | None)
        if origin is type(None) or (
            hasattr(target_type, "__class__")
            and target_type.__class__.__name__ == "UnionType"
        ):
            # For Union types, try each type in the union
            if hasattr(target_type, "__args__"):
                union_args = target_type.__args__
            elif args:
                union_args = args
            else:
                return value

            for union_type in union_args:
                if union_type is type(None) and value is None:
                    return None
                try:
                    return BaseNeuralProcessPlotter._omegaconf_to_python_types(
                        value, union_type
                    )
                except (ValueError, TypeError):
                    continue
            return value

        # Handle tuple types
        if origin is tuple:
            if isinstance(value, ListConfig):
                # Convert ListConfig to tuple
                if args and len(args) > 0:
                    # Handle tuple[tuple[float, float], ...] - nested tuples
                    if len(args) == 2 and args[1] == ...:
                        # This is a tuple of tuples with variable length
                        inner_type = args[0]
                        return tuple(
                            BaseNeuralProcessPlotter._omegaconf_to_python_types(
                                item, inner_type
                            )
                            for item in value
                        )
                    else:
                        # Fixed-length tuple like tuple[float, float]
                        return tuple(
                            (
                                BaseNeuralProcessPlotter._omegaconf_to_python_types(
                                    item, arg
                                )
                                if len(args) > i
                                else item
                            )
                            for i, (item, arg) in enumerate(zip(value, args))
                        )
                else:
                    return tuple(value)
            elif isinstance(value, (list, tuple)):
                # Convert list to tuple, handling nested structures
                if args and len(args) > 0:
                    if len(args) == 2 and args[1] == ...:
                        inner_type = args[0]
                        return tuple(
                            BaseNeuralProcessPlotter._omegaconf_to_python_types(
                                item, inner_type
                            )
                            for item in value
                        )
                    else:
                        return tuple(
                            (
                                BaseNeuralProcessPlotter._omegaconf_to_python_types(
                                    item, arg
                                )
                                if len(args) > i
                                else item
                            )
                            for i, (item, arg) in enumerate(zip(value, args))
                        )
                else:
                    return tuple(value)
            else:
                return value

        # Handle list types
        elif origin is list:
            if isinstance(value, ListConfig):
                if args and len(args) > 0:
                    inner_type = args[0]
                    return [
                        BaseNeuralProcessPlotter._omegaconf_to_python_types(
                            item, inner_type
                        )
                        for item in value
                    ]
                else:
                    return list(value)
            elif isinstance(value, (list, tuple)):
                if args and len(args) > 0:
                    inner_type = args[0]
                    return [
                        BaseNeuralProcessPlotter._omegaconf_to_python_types(
                            item, inner_type
                        )
                        for item in value
                    ]
                else:
                    return list(value)
            else:
                return value

        # For basic types (int, float, str, bool) or when no conversion is needed
        return value

    @abstractmethod
    def __init__(self) -> None:
        pass

    def _get_forward_wrapper(
        self, model: BaseNeuralProcess, batch: BaseBatch
    ) -> ModelForwardWrapper | None:
        """Get an appropriate forward wrapper for the model and batch.

        This method tries to get a forward wrapper from the registry
        based on model and batch types. If not found, a warning is
        printed and None is returned.

        Args:
            model: Neural Process model.
            batch: Batch instance.

        Returns:
            Forward wrapper function or None if not found.
        """
        # Try to get wrapper from registry
        wrapper = get_forward_wrapper(model, batch)
        if wrapper is None:
            warnings.warn(
                "Could not find a suitable forward wrapper "
                f"for model {model.__class__.__name__} "
                f"with batch type {batch.__class__.__name__}. "
                "Falling back to direct model calls."
            )
        return wrapper

    def _get_metric_wrapper(
        self, model: BaseNeuralProcess, batch: BaseBatch
    ) -> MetricCallWrapper | None:
        """Get an appropriate metric wrapper for the model and batch.

        This method tries to get a metric wrapper from the registry
        based on model and batch types. If not found, a warning is
        printed and None is returned.

        Args:
            model: Neural Process model.
            batch: Batch instance.

        Returns:
            Metric wrapper function or None if not found.
        """
        # Try to get wrapper from registry
        wrapper = get_metric_call_wrapper(model, batch)
        if wrapper is None:
            warnings.warn(
                "Could not find a suitable metric wrapper "
                f"for model {model.__class__.__name__} "
                f"with batch type {batch.__class__.__name__}. "
                "Falling back to default metric calculation."
            )
        return wrapper

    def _handle_figure_output(
        self,
        fig: plt.Figure,
        filename: str | Path,
        savefig: bool = False,
        logging: bool = True,
        show_plots: bool = False,
    ) -> None:
        """Handle figure output: log to wandb as PNG and/or save as PDF and/or show.

        Args:
            fig: Matplotlib figure to handle
            filename: Base filename/path for saving
            savefig: Whether to save the figure as PDF to disk
            logging: Whether to log the figure to wandb as PNG
            show_plots: Whether to display the figure
        """
        # Convert to Path for easier manipulation
        if isinstance(filename, str):
            filename = Path(filename)

        # Log to wandb as PNG if enabled and wandb.run exists
        if wandb.run and logging:
            wandb.log({str(filename): wandb.Image(fig)})

        # Save as PDF if requested
        if savefig:
            # Ensure directory exists
            filename.parent.mkdir(parents=True, exist_ok=True)
            # Change extension to PDF
            pdf_filename = filename.with_suffix(".pdf")
            plt.savefig(pdf_filename, bbox_inches="tight", format="pdf")

        # Show plot if requested
        if show_plots:
            plt.show()

    @abstractmethod
    def __call__(
        self,
        model: BaseNeuralProcess,
        batches: list[BaseBatch],
        name: str = "plot",
        **kwargs,
    ) -> None:
        """
        Generate and display/save plots for given batches.

        Args:
            model (BaseNeuralProcess): The model used for predictions.
            batches (list[BaseBatch]): A list of data batches.
            name (str): Name for saving figures.
            **kwargs: Additional arguments to be passed to the model.
        """
        pass
