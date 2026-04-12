import time
from collections.abc import Callable
from dataclasses import fields
from typing import Any

import lightning.pytorch as pl
import torch
import torch.nn as nn

from nps.core.output_types import NPOutput

from ..data.base import BaseBatch
from ..data.synthetic.generator import SyntheticBatch
from ..plot_fn.base import BaseNeuralProcessPlotter

# Import forward wrappers
from .forward_wrappers import (
    ModelForwardWrapper,
    get_forward_wrapper,
)

# Import metric wrappers
from .metric_wrappers import (
    MetricCallWrapper,
    get_metric_call_wrapper,
)
from .metrics import Metric


class PhaseConfig:
    """
    Configuration class for different phases (train, validation, test).
    This class holds the forward and metric wrappers for each phase.

    Args:
        forward_wrapper: Wrapper function for model forward pass.
        metric_wrapper: Wrapper function for metric computation.
        metric_fn: Metric function or collection of metrics.
        forward_kwargs: Keyword arguments for model forward pass.
        metric_kwargs: Keyword arguments for metric computation.
    """

    def __init__(
        self,
        forward_wrapper: ModelForwardWrapper | None = None,
        metric_wrapper: MetricCallWrapper | None = None,
        metric_fn: Metric | None = None,
        forward_kwargs: dict | None = None,
        metric_kwargs: dict | None = None,
        name: str | None = None,
    ):
        self.forward_wrapper = forward_wrapper
        self.metric_wrapper = metric_wrapper
        self.metric_fn = metric_fn
        self.forward_kwargs = forward_kwargs or {}
        self.metric_kwargs = metric_kwargs or {}
        self.name = name


class LitWrapper(pl.LightningModule):
    """PyTorch Lightning wrapper for Neural Process models."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        train_config: PhaseConfig | list[PhaseConfig] | None = None,
        validation_config: PhaseConfig | list[PhaseConfig] | None = None,
        test_config: PhaseConfig | list[PhaseConfig] | None = None,
        plot_fn: BaseNeuralProcessPlotter | None = None,
        plot_interval: int = 1,
        num_viz_batches: int = 5,
        save_hyperparams: bool = True,
    ) -> None:
        """Initialize the Lightning wrapper.

        Args:
            model: Neural Process model to wrap.
            optimizer: Optimizer for model training.
            train_config: Configuration(s) for training phase. Can be a single PhaseConfig or list.
            validation_config: Configuration(s) for validation phase. Can be a single PhaseConfig or list.
            test_config: Configuration(s) for test phase. Can be a single PhaseConfig or list.
            plot_fn: Function for plotting model outputs.
            plot_interval: Interval (in epochs) for plotting.
            num_viz_batches: Number of batches to keep for plotting.
            save_hyperparams: Whether to save hyperparameters for tracking.
        """
        super().__init__()

        self.model = model
        self.optimizer = optimizer
        self.train_config = self._normalize_config(train_config)
        self.validation_config = self._normalize_config(validation_config)
        self.test_config = self._normalize_config(test_config)

        # Use specified plot_fn or fallback to validation config's plot_fn
        self.plot_fn = plot_fn
        self.plot_interval = plot_interval
        self.num_viz_batches = num_viz_batches

        # Caches for plotting
        self.cached_viz_batches: dict[str, list[BaseBatch]] = {
            "validation": [],
            "test": [],
        }

        # Keep these for logging and analysis
        self.test_outputs: list[Any] = []
        self.current_stage: str | None = None

        # Save hyperparameters for tracking
        if save_hyperparams:
            self.save_hyperparameters(ignore=["model"])

    def _normalize_config(
        self, config: PhaseConfig | list[PhaseConfig] | None
    ) -> list[PhaseConfig]:
        """Normalize config input to always be a list.

        Args:
            config: Configuration(s) for a phase.

        Returns:
            List of PhaseConfig objects.
        """
        if config is None:
            return []
        elif isinstance(config, PhaseConfig):
            return [config]
        else:
            return config

    def forward(
        self, forward_wrapper: ModelForwardWrapper, batch: BaseBatch, **kwargs
    ) -> NPOutput:
        """Forward pass through the model using the specified wrapper.

        Args:
            forward_wrapper: Function that handles the model's forward pass.
            batch: Input batch data.
            **kwargs: Additional arguments for the forward pass.

        Returns:
            Model output from the forward pass.
        """
        return forward_wrapper(self.model, batch, **kwargs)

    def _get_wrapper(
        self,
        get_wrapper_fn: Callable,
        config: PhaseConfig,
        batch: BaseBatch,
        attr_name: str,
    ) -> ModelForwardWrapper | MetricCallWrapper:
        """Get an appropriate wrapper for the model and batch.

        Args:
            get_wrapper_fn: Function to get the wrapper.
            config: Configuration for the current phase.
            batch: Input batch data.
            attr_name: Name of the attribute to retrieve/set.

        Returns:
            The appropriate wrapper for the given phase and batch.
        """
        wrapper = getattr(config, attr_name)

        # Check if config has a wrapper
        if wrapper is None:
            # If no wrapper in config, try to get one from the registry
            # Cache the wrapper in config for future use
            wrapper = get_wrapper_fn(self.model, batch)
            setattr(config, attr_name, wrapper)

        if wrapper is None:
            raise ValueError(
                f"Could not find or create {attr_name} for the given model and batch"
            )

        return wrapper

    def _run_step(
        self, phase: str, batch: BaseBatch, batch_idx: int
    ) -> dict[str, torch.Tensor]:
        """Common implementation for training, validation, and test steps.

        Args:
            phase: Phase name ('train', 'validation', or 'test').
            batch: Input batch data.
            batch_idx: Index of the current batch.

        Returns:
            Dictionary of computed metrics from all configurations.
        """
        configs = {
            "train": self.train_config,
            "validation": self.validation_config,
            "test": self.test_config,
        }.get(phase)

        if not configs:
            raise ValueError(f"No configurations provided for phase: {phase}")

        # Cache batch for plotting (only need to do this once)
        if (
            phase in {"validation", "test"}
            and len(self.cached_viz_batches[phase]) < self.num_viz_batches
        ):
            self.cached_viz_batches[phase].append(batch)

        # Collect all metrics from all configurations
        all_metrics = {}

        for i, config in enumerate(configs):
            # Get appropriate wrappers for this configuration
            fw = self._get_wrapper(
                get_forward_wrapper, config, batch, "forward_wrapper"
            )
            mw = self._get_wrapper(
                get_metric_call_wrapper, config, batch, "metric_wrapper"
            )

            # Forward pass with phase-specific arguments
            output = self(fw, batch, **config.forward_kwargs)

            # Compute metrics
            metrics = mw(config.metric_fn, output, batch, **config.metric_kwargs)

            # Add prefix to metric names
            if config.name:
                prefix = config.name
                if not prefix.endswith("_"):
                    prefix += "_"
            else:
                prefix = ""

            # Add prefixed metrics to the collection
            for metric_name, metric_value in metrics.items():
                prefixed_name = f"{prefix}{metric_name}"
                all_metrics[prefixed_name] = metric_value

        # Process ground truth if available (only once per batch)
        if phase in ("validation", "test"):
            gt_loglik = self._process_ground_truth(batch)
            if gt_loglik is not None:
                all_metrics["gt_loglik"] = gt_loglik.detach().cpu()

        # Log all metrics
        self._log_metrics(phase, all_metrics)

        return all_metrics

    def training_step(
        self,
        batch: BaseBatch,
        batch_idx: int,
    ) -> torch.Tensor:
        """Perform a training step."""
        metrics = self._run_step("train", batch, batch_idx)
        return metrics

    def validation_step(
        self,
        batch: BaseBatch,
        batch_idx: int,
    ) -> None:
        """Perform a validation step."""
        self._run_step("validation", batch, batch_idx)

    def test_step(
        self,
        batch: BaseBatch,
        batch_idx: int,
    ) -> None:
        """Perform a test step."""
        metrics = self._run_step("test", batch, batch_idx)

        # Store metrics for later analysis
        self.test_outputs.append(metrics)

    def on_validation_epoch_end(self) -> None:
        """Run plotting at the end of validation epoch if conditions are met."""
        self._plot("validation")

    def on_test_epoch_end(self) -> None:
        """Run plotting at the end of test epoch if conditions are met."""
        self._plot("test")

    def _log_metrics(
        self,
        stage: str,
        metrics: dict[str, torch.Tensor],
    ) -> None:
        """Log metrics to the logger.

        Args:
            stage: stage for metric names (e.g., 'train', 'validation').
            metrics: Object containing metrics to log.
        """
        for m, value in metrics.items():
            if value is not None:
                # Only log numeric values (tensors or scalars)
                if isinstance(value, (torch.Tensor, int, float)):
                    self.log(
                        f"{stage}_{m}",
                        value,
                        on_step=True,
                        on_epoch=True,
                        prog_bar=True,
                    )

    def _plot(self, phase: str) -> None:
        """Run plotting if conditions are met.

        Args:
            phase: 'validation' or 'test'.
        """
        cached_batches = self.cached_viz_batches[phase]
        if (
            cached_batches
            and self.plot_fn
            and self.current_epoch % self.plot_interval == 0
        ):
            configs = getattr(self, f"{phase}_config")
            # Use the first config for plotting if multiple configs exist
            if configs:
                config = configs[0]
                self.plot_fn(
                    self.model,
                    cached_batches,
                    f"{phase}-epoch-{self.current_epoch:04d}",
                    **config.forward_kwargs,
                )
            cached_batches.clear()

    def _process_ground_truth(
        self,
        batch: BaseBatch,
    ) -> torch.Tensor | None:
        """Process ground truth prediction if available.

        Currently only supports SyntheticBatch.

        Args:
            batch: Input batch potentially containing ground truth predictor.

        Returns:
            Ground truth log-likelihood if available, otherwise None.
        """
        # Early return if not a SyntheticBatch or if gt_pred is not available
        if (
            not isinstance(batch, SyntheticBatch)
            or not hasattr(batch, "gt_pred")
            or batch.gt_pred is None
        ):
            return None

        try:
            _, _, gt_loglik = batch.gt_pred(
                xc=batch.xc, yc=batch.yc, xt=batch.xt, yt=batch.yt
            )
            return gt_loglik.mean()
        except Exception:
            self.log("errors_gt_pred", 1.0, on_step=True, on_epoch=True)
            return None

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Configure optimizers for training."""
        if self.trainer.is_global_zero:
            # Only enable anomaly detection on the main process to avoid overhead
            torch.autograd.set_detect_anomaly(True)
        if self.optimizer is None:
            raise ValueError(f"Optimizer is not initizlied for training!")
        return self.optimizer


class LogPerformanceCallback(pl.Callback):

    def __init__(self) -> None:
        super().__init__()

        self.start_time = 0.0
        self.last_batch_end_time = 0.0
        self.update_count = 0.0
        self.backward_start_time = 0.0
        self.between_step_time = 0.0

        # Forward pass timing for different phases
        self.train_forward_start_time = 0.0
        self.validation_forward_start_time = 0.0
        self.test_forward_start_time = 0.0

        if torch.cuda.is_available():
            self.total_memory = torch.cuda.get_device_properties(
                0
            ).total_memory  # Get total GPU memory

    @pl.utilities.rank_zero_only
    def on_train_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ):
        super().on_train_start(trainer, pl_module)
        self.start_time = time.time()
        self.last_batch_end_time = time.time()
        self.between_step_time = time.time()

    @pl.utilities.rank_zero_only
    def on_train_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        batch_idx: int,
    ):
        super().on_train_batch_start(trainer, pl_module, batch, batch_idx)
        pl_module.log(
            "hardware/performance_between_step_time",
            time.time() - self.between_step_time,
            on_step=True,
            on_epoch=False,
        )
        self.train_forward_start_time = time.time()

    @pl.utilities.rank_zero_only
    def on_before_backward(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        loss: torch.Tensor,
    ):
        super().on_before_backward(trainer, pl_module, loss)
        forward_time = time.time() - self.train_forward_start_time
        pl_module.log(
            "hardware/performance_train_forward_time",
            forward_time,
            on_step=True,
            on_epoch=False,
        )

        # Log GPU memory after forward pass
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated()
            pl_module.log(
                "hardware/gpu_memory_used_after_train_forward_GB",
                memory_allocated / 1e9,
                on_step=True,
                on_epoch=False,
            )
            pl_module.log(
                "hardware/gpu_memory_total_after_forward_GB",
                self.total_memory / 1e9,
                on_step=True,
                on_epoch=False,
            )

        self.backward_start_time = time.time()

    @pl.utilities.rank_zero_only
    def on_after_backward(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ):
        super().on_after_backward(trainer, pl_module)
        backward_time = time.time() - self.backward_start_time
        pl_module.log(
            "hardware/performance_backward_time",
            backward_time,
            on_step=True,
            on_epoch=False,
        )

        # Log GPU memory after gradient calculation
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated()

            pl_module.log(
                "hardware/gpu_memory_used_after_gradients_GB",
                memory_allocated / 1e9,
                on_step=True,
                on_epoch=False,
            )
            pl_module.log(
                "hardware/gpu_memory_total_after_gradients_GB",
                self.total_memory / 1e9,
                on_step=True,
                on_epoch=False,
            )

    @pl.utilities.rank_zero_only
    def on_train_epoch_start(self, *args, **kwargs) -> None:
        super().on_train_epoch_start(*args, **kwargs)
        self.update_count = 0.0
        self.start_time = time.time()
        self.last_batch_end_time = time.time()
        self.between_step_time = time.time()

    @pl.utilities.rank_zero_only
    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: pl.utilities.types.STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ):
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        self.update_count += 1

        # Calculate total elapsed time
        total_elapsed_time = time.time() - self.start_time
        last_elapsed_time = time.time() - self.last_batch_end_time
        self.last_batch_end_time = time.time()

        # Calculate updates per second
        average_updates_per_second = self.update_count / total_elapsed_time
        last_updates_per_second = 1 / last_elapsed_time

        # Log updates per second to wandb using pl_module.log
        pl_module.log(
            "hardware/performance_average_updates_per_second",
            average_updates_per_second,
            on_step=True,
            on_epoch=False,
        )
        pl_module.log(
            "hardware/performance_last_updates_per_second",
            last_updates_per_second,
            on_step=True,
            on_epoch=False,
        )

        # Reset peak memory tracking for next step
        if torch.cuda.is_available():
            torch.cuda.reset_max_memory_allocated()

        self.between_step_time = time.time()

    @pl.utilities.rank_zero_only
    def on_validation_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        batch_idx: int,
    ):
        super().on_validation_batch_start(trainer, pl_module, batch, batch_idx)
        self.validation_forward_start_time = time.time()

    @pl.utilities.rank_zero_only
    def on_validation_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: pl.utilities.types.STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ):
        super().on_validation_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        forward_time = time.time() - self.validation_forward_start_time
        pl_module.log(
            "hardware/performance_validation_forward_time",
            forward_time,
            on_step=True,
            on_epoch=False,
        )

    @pl.utilities.rank_zero_only
    def on_test_batch_start(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        batch: Any,
        batch_idx: int,
    ):
        super().on_test_batch_start(trainer, pl_module, batch, batch_idx)
        self.test_forward_start_time = time.time()

    @pl.utilities.rank_zero_only
    def on_test_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: pl.utilities.types.STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ):
        super().on_test_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        forward_time = time.time() - self.test_forward_start_time
        pl_module.log(
            "hardware/performance_test_forward_time",
            forward_time,
            on_step=True,
            on_epoch=False,
        )


class TaggedModelCheckpoint(pl.callbacks.ModelCheckpoint):
    """
    A subclass of ModelCheckpoint that appends a suffix/tag to the state_key
    to avoid conflicts when multiple ModelCheckpoint instances are used.
    """

    def __init__(self, *args, tag: str = "", **kwargs):
        """
        Initialize TaggedModelCheckpoint with an optional tag.

        Args:
            tag: A suffix to append to the state_key to make it unique
            *args, **kwargs: Arguments passed to parent ModelCheckpoint
        """
        super().__init__(*args, **kwargs)
        self._tag = tag

    @property
    def state_key(self) -> str:
        """
        Generate a unique state_key by appending the tag to the parent's state_key.
        """
        parent_state_key = super().state_key
        if self._tag:
            return f"{parent_state_key}_{self._tag}"
        return parent_state_key


def _batch_to_cpu(batch: BaseBatch):
    batch_kwargs = {
        field.name: (
            getattr(batch, field.name).cpu()
            if isinstance(getattr(batch, field.name), torch.Tensor)
            else getattr(batch, field.name)
        )
        for field in fields(batch)
    }
    return type(batch)(**batch_kwargs)
