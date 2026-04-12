from enum import Enum, auto
from typing import Any, List

import torch
import torch.nn as nn
from omegaconf import ListConfig
from torch.distributions import Distribution

from nps.core.output_types import NPOutput

from .helpers import ReductionType, TensorProcessor


class MetricOutputMode(Enum):
    """Output mode for metrics - either as loss for
    training or as evaluation metrics."""

    AS_LOSS = auto()
    AS_EVAL = auto()

    @classmethod
    def from_str(cls, mode: str) -> "MetricOutputMode":
        """Convert string to MetricOutputMode enum.

        Args:
            mode: String representation of the output mode.

        Returns:
            Corresponding MetricOutputMode enum value.

        Raises:
            ValueError: If the input string doesn't match any valid mode.
        """
        mapping = {
            "eval": cls.AS_EVAL,
            "as_eval": cls.AS_EVAL,
            "loss": cls.AS_LOSS,
            "as_loss": cls.AS_LOSS,
        }

        lower_mode = mode.lower()
        if lower_mode not in mapping:
            valid_options = ", ".join(f"'{k}'" for k in mapping.keys())
            raise ValueError(
                f"Unknown output mode: '{mode}'. " f"Valid options are: {valid_options}"
            )

        return mapping[lower_mode]


class Metric:
    """Unified class for metric computation
    (both for loss and evaluation)."""

    tensor_proc = TensorProcessor()

    def __init__(
        self,
        metrics: "Metric" | List["Metric"] | None = None,
        reduction: str | ReductionType = ReductionType.MEAN,
    ) -> None:
        """Initialize metric function with specified reduction methods.

        Args:
            metrics: Optional metrics to combine (for composite metrics).
            reduction: Reduction method for standard dimensions.
        """
        self.reduction = self._parse_reduction(reduction)

        # Initialize metrics collection (if any)
        self.metrics = None
        if metrics is not None:
            if isinstance(metrics, Metric):
                self.metrics = (metrics,)
            else:
                # Convert omegaconf ListConfig to native Python list if needed
                if isinstance(metrics, ListConfig):
                    metrics = list(metrics)
                self.metrics = tuple(metrics)

    def _parse_reduction(self, reduction: str | ReductionType) -> ReductionType:
        """Parse reduction type from string or enum.

        Args:
            reduction: Reduction type as string or enum.

        Returns:
            Parsed ReductionType enum.
        """
        if isinstance(reduction, str):
            return self.tensor_proc._parse_reduction_type(reduction)
        return reduction

    def __call__(
        self,
        model_output: NPOutput,
        targets: torch.Tensor,
        mode: str | MetricOutputMode = MetricOutputMode.AS_EVAL,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Compute the metric.

        Args:
            model_output: Output from the neural process model.
            targets: Target values.
            mode: Output mode (AS_LOSS or AS_EVAL).

        Returns:
            Dictionary with metric values.
        """
        # If this is a composite metric (containing multiple metrics)
        if self.metrics is not None:
            return self._compute_composite_metrics(
                model_output, targets, mode, **kwargs
            )

        # Otherwise compute the specific metric implementation
        return self._compute_metric(model_output, targets, mode, **kwargs)

    def _compute_composite_metrics(
        self,
        model_output: NPOutput,
        targets: torch.Tensor,
        mode: str | MetricOutputMode,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Compute results for all child metrics.

        Args:
            model_output: Output from the neural process model.
            targets: Target values.
            mode: Output mode (AS_LOSS or AS_EVAL).

        Returns:
            Combined dictionary of all metric values.
        """
        if self.metrics is None:
            return {}

        results = []
        parsed_mode = self.parse_mode(mode)

        for metric_fn in self.metrics:
            results.append(metric_fn(model_output, targets, parsed_mode, **kwargs))

        # Merge dictionaries
        return {k: v for d in results for k, v in d.items()}

    def _compute_metric(
        self,
        model_output: NPOutput,
        targets: torch.Tensor,
        mode: str | MetricOutputMode,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Compute specific metric implementation
        (to be overridden by subclasses).

        Args:
            model_output: Output from the neural process model.
            targets: Target values.
            mode: Output mode (AS_LOSS or AS_EVAL).

        Returns:
            Dictionary with metric values.
        """
        # Default implementation for base class
        return {}

    def compute_log_likelihood(
        self, distribution: Distribution, targets: torch.Tensor, flatten: bool = False
    ) -> torch.Tensor:
        """Compute log likelihood of targets under
            the given distribution.

        Args:
            distribution: Probability distribution.
            targets: Target values.
            flatten: Whether to flatten the output tensor
                starting from dim 1.

        Returns:
            Log likelihood tensor.
        """
        log_prob = distribution.log_prob(targets)
        if flatten:
            return torch.flatten(log_prob, start_dim=1)
        return log_prob

    def compute_mse(
        self,
        distribution: Distribution,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute mean squared error between
        distribution mean and targets.

        Args:
            distribution: Probability distribution.
            targets: Target values.

        Returns:
            Mean squared error tensor.
        """
        return nn.functional.mse_loss(distribution.mean, targets, reduction="none")

    def compute_mae(
        self,
        distribution: Distribution,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute mean absolute error between
        distribution mean and targets.

        Args:
            distribution: Probability distribution.
            targets: Target values.

        Returns:
            Mean absolute error tensor.
        """
        return nn.functional.l1_loss(distribution.mean, targets, reduction="none")

    def parse_mode(self, mode: str | MetricOutputMode) -> MetricOutputMode:
        """Convert mode parameter to MetricOutputMode enum.

        Args:
            mode: Mode as string or enum.

        Returns:
            Parsed MetricOutputMode enum.
        """
        if isinstance(mode, str):
            return MetricOutputMode.from_str(mode)
        return mode


class RMSE(Metric):
    """Root Mean Squared Error."""

    def _compute_metric(
        self,
        model_output: NPOutput,
        targets: torch.Tensor,
        mode: str | MetricOutputMode,
    ) -> dict[str, torch.Tensor]:
        mode = self.parse_mode(mode)

        # Compute MSE and reduce
        mse = self.compute_mse(model_output.likelihood, targets)
        mse = torch.flatten(mse, start_dim=1).mean(dim=-1)

        # Compute RMSE
        rmse = torch.sqrt(mse).mean()

        if mode == MetricOutputMode.AS_LOSS:
            return {"loss": rmse}
        return {"rmse": rmse}


class LogLikelihood(Metric):
    """Log likelihood metric."""

    def _compute_metric(
        self,
        model_output: NPOutput,
        targets: torch.Tensor,
        mode: str | MetricOutputMode,
    ) -> dict[str, torch.Tensor]:
        mode = self.parse_mode(mode)

        # Compute log likelihood
        loglik = self.compute_log_likelihood(
            model_output.likelihood,
            targets,
        )
        loglik = loglik.mean()

        if mode == MetricOutputMode.AS_LOSS:
            return {"loss": -loglik}
        return {"loglik": loglik}
