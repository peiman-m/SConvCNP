import random
from abc import ABC
from dataclasses import dataclass

import numpy as np
import torch
from omegaconf import ListConfig

from ..base import BaseDataGenerator, Batch, GroundTruthPredictor
from .synthetic_input import (
    SyntheticInputGenerator,
    SyntheticInputGeneratorSampleConfig,
)
from .synthetic_output import BaseSyntheticOutputGenerator


@dataclass
class SyntheticBatch(Batch):
    gt_mean: torch.Tensor | None = None
    gt_std: torch.Tensor | None = None
    gt_loglik: torch.Tensor | None = None
    gt_pred: GroundTruthPredictor | None = None

    def __hash__(self):
        """Make SyntheticBatch hashable for registry cache."""
        return id(self)


class SyntheticGenerator(BaseDataGenerator, ABC):
    """Base class for generating synthetic datasets."""

    def __init__(
        self,
        *,
        dim: int,
        min_nc: int,
        max_nc: int,
        min_nt: int,
        max_nt: int,
        input_generator: SyntheticInputGenerator,
        output_generator: BaseSyntheticOutputGenerator,
        **kwargs,
    ) -> None:
        """Initialize synthetic data generator.

        Args:
            dim: Dimensionality of input features
            min_nc: Minimum number of context points
            max_nc: Maximum number of context points
            min_nt: Minimum number of target points
            max_nt: Maximum number of target points
            input_generator: Generator for input data
            output_generator: Generator for output data given inputs
            **kwargs: Additional arguments passed to BaseDataGenerator
        """
        super().__init__(**kwargs)

        # Set synthetic generator parameters
        self.dim = dim
        self.min_nc = min_nc
        self.max_nc = max_nc
        self.min_nt = min_nt
        self.max_nt = max_nt
        self.input_generator = input_generator
        self.output_generator = output_generator

    def _sample_point_counts(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample number of context and target points uniformly.

        Returns:
            Tuple of (num_context, num_target)
        """
        nc = torch.randint(low=self.min_nc, high=self.max_nc + 1, size=())
        nt = torch.randint(low=self.min_nt, high=self.max_nt + 1, size=())
        return nc, nt

    @staticmethod
    def _split_samples(
        points: torch.Tensor, nc: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Split points into context and target sets.

        Args:
            points: Tensor of shape (batch_size, num_points, dim)
            nc: Number of context points

        Returns:
            Tuple of (context_points, target_points)
        """
        if points.size(1) < nc:
            raise ValueError(f"Not enough points to split: {points.size(1)} < {nc}")

        return points[:, :nc, :], points[:, nc:, :]

    def _sample_batch(
        self,
        nc: int,
        nt: int,
        batch_shape: torch.Size,
    ) -> SyntheticBatch:
        """Sample a complete batch of data.

        Args:
            nc: Number of context points
            nt: Number of target points
            batch_shape: Shape of the batch

        Returns:
            SyntheticBatch object with sampled data
        """
        x = self.input_generator.sample(
            SyntheticInputGeneratorSampleConfig(
                nc=nc, nt=nt, dim=self.dim, batch_shape=batch_shape
            )
        )
        y, gt_pred = self.output_generator.sample(x=x)

        # Split into context and target
        xc, xt = self._split_samples(x, nc)
        yc, yt = self._split_samples(y, nc)

        return SyntheticBatch(
            x=x,
            y=y,
            xc=xc,
            yc=yc,
            xt=xt,
            yt=yt,
            gt_pred=gt_pred,
        )

    def generate_batch(self) -> Batch:
        """Generate batch of synthetic data.

        Returns:
            SyntheticBatch containing context and target data with optional ground truth.
        """
        # Sample number of context and target points.
        nc, nt = self._sample_point_counts()

        # Sample entire batch (context and target points).
        batch = self._sample_batch(
            nc=nc,
            nt=nt,
            batch_shape=torch.Size((self.batch_size,)),
        )

        return batch


class MixtureSyntheticGenerator(SyntheticGenerator):
    def __init__(
        self,
        *,
        generators: tuple[SyntheticGenerator, ...],
        mixture_probs: tuple[float, ...],
        mix_samples: bool = False,
        **kwargs,
    ) -> None:
        # Convert OmegaConf ListConfig to tuple if needed
        if isinstance(generators, ListConfig):
            generators = tuple(generators)
        if isinstance(mixture_probs, ListConfig):
            mixture_probs = tuple(mixture_probs)

        assert len(generators) == len(
            mixture_probs
        ), "Must be a mixture prob for each generator."
        assert sum(mixture_probs) == 1, "Sum of mixture_probs must be 1."
        assert all(
            prob > 0 for prob in mixture_probs
        ), "All elements of mixture_probs must be positive."

        super().__init__(**kwargs)

        # Whether or not to sample mixture for each sample in batch.
        self.mix_samples = mix_samples
        self.generators = generators
        self.mixture_probs = mixture_probs

        # Ensure samples per epoch of generators are infinite, so does not stop sampling.
        for generator in self.generators:
            generator.num_batches = np.inf

    def generate_batch(self) -> Batch:
        # Sample generator.
        gen = random.choices(self.generators, weights=self.mixture_probs, k=1)[0]

        # Sample number of context and target points.
        nc, nt = self._sample_point_counts()

        return gen._sample_batch(
            nc=nc, nt=nt, batch_shape=torch.Size((self.batch_size,))
        )
