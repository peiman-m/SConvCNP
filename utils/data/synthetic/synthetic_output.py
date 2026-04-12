import random
from abc import ABC, abstractmethod
from typing import Iterable

import gpytorch
import torch

from ..base import GroundTruthPredictor
from .gp import GPGroundTruthPredictor
from .kernel_func import RandomHyperparameterKernel
from .linear import LinearGroundTruthPredictor


class BaseSyntheticOutputGenerator(ABC):
    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def sample(
        self, *args, **kwargs
    ) -> tuple[torch.Tensor, GroundTruthPredictor | None]:
        pass

    """Sample context and target outputs, given the inputs `x`.

        Arguments:
            x: Tensor of shape (batch_size, nc + nt, dim) containing
                the context and target inputs.

        Returns:
            y: Tensor of shape (batch_size, nc + nt, 1) containing
                the context and target outputs.
        """


class SawtoothWaveGenerator(BaseSyntheticOutputGenerator):
    def __init__(
        self,
        min_freq: float = 1.0,
        max_freq: float = 1.0,
        min_amp: float = 1.0,
        max_amp: float = 1.0,
        noise_std: float = 1.0,
    ) -> None:
        super().__init__()

        self.min_freq = min_freq
        self.max_freq = max_freq
        self.min_amp = min_amp
        self.max_amp = max_amp
        self.noise_std = noise_std

    def sample(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, None]:
        # Sample a frequency.
        batch_size, dim = x.shape[0], x.shape[-1]

        freq = self._sample_freq(batch_size)
        amp = self._sample_amp(batch_size)

        # Sample a direction.
        direction = (2 * torch.randint(0, 2, (batch_size, dim)) - 1).float()

        # Sample a uniformly distributed (conditional on frequency) offset.
        sample = torch.rand((batch_size,))
        offset = sample / freq

        # Construct the sawtooth and add noise.
        f = (
            freq[:, None, None] * (x @ direction[:, :, None] - offset[:, None, None])
        ) % 1

        # Scale by amplitude and center around 0
        f = amp[:, None, None] * (2 * f - 1)

        # Add noise
        y = f + self.noise_std * torch.randn_like(f)

        return y, None

    def _sample_freq(self, batch_size: int) -> torch.Tensor:
        # Sample frequency.
        freq = (
            torch.rand((batch_size,)) * (self.max_freq - self.min_freq) + self.min_freq
        )
        return freq

    def _sample_amp(self, batch_size: int) -> torch.Tensor:
        # Sample amplitude.
        amp = torch.rand((batch_size,)) * (self.max_amp - self.min_amp) + self.min_amp
        return amp


class SquareWaveGenerator(BaseSyntheticOutputGenerator):
    def __init__(
        self,
        min_freq: float = 1.0,
        max_freq: float = 1.0,
        min_amp: float = 1.0,
        max_amp: float = 1.0,
        min_duty_cycle: float = 0.25,
        max_duty_cycle: float = 0.75,
        noise_std: float = 1.0,
    ) -> None:
        super().__init__()

        self.min_freq = min_freq
        self.max_freq = max_freq
        self.min_amp = min_amp
        self.max_amp = max_amp
        self.min_duty_cycle = min_duty_cycle
        self.max_duty_cycle = max_duty_cycle
        self.noise_std = noise_std

    def sample(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, None]:
        # Sample a frequency.
        batch_size, dim = x.shape[0], x.shape[-1]

        freq = self._sample_freq(batch_size)
        amp = self._sample_amp(batch_size)
        duty_cycle = self._sample_duty_cycle(batch_size, dim)

        # Sample a uniformly distributed (conditional on frequency) offset.
        sample = torch.rand((batch_size,))
        offset = sample / freq

        # Construct the wave and add noise.
        f = (freq[:, None, None] * (x - offset[:, None, None])) % 1

        # Convert to square wave by thresholding
        f = (f < duty_cycle[:, None, :]).float()

        # Scale by amplitude and center around 0
        f = amp[:, None, None] * (2 * f - 1)

        # Add noise
        y = f + self.noise_std * torch.randn_like(f)

        return y, None

    def _sample_freq(self, batch_size: int) -> torch.Tensor:
        # Sample frequency.
        freq = (
            torch.rand((batch_size,)) * (self.max_freq - self.min_freq) + self.min_freq
        )
        return freq

    def _sample_amp(self, batch_size: int) -> torch.Tensor:
        # Sample amplitude.
        amp = torch.rand((batch_size,)) * (self.max_amp - self.min_amp) + self.min_amp
        return amp

    def _sample_duty_cycle(self, batch_size: int, dim: int) -> torch.Tensor:
        # Sample duty cycle.
        duty_cycle = (
            torch.rand((batch_size, dim)) * (self.max_duty_cycle - self.min_duty_cycle)
            + self.min_duty_cycle
        )
        return duty_cycle


class LinearGenerator(BaseSyntheticOutputGenerator):
    """
    Implements linear model generation from https://arxiv.org/pdf/2306.15063.pdf
    """

    def __init__(self, noise_std: float) -> None:
        super().__init__()

        self.noise_std = noise_std

    def sample(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, GPGroundTruthPredictor]:
        input_shape = x.shape
        w = self._sample_weight(input_shape[0], input_shape[-1])
        gt_pred = LinearGroundTruthPredictor(prior_std=1.0, noise_std=self.noise_std)

        # Generate observations.
        f = x @ w[..., None]
        y = f + self.noise_std * torch.randn_like(f)

        return y, gt_pred

    def _sample_weight(self, batch_size: int, dim: int) -> torch.Tensor:
        # Sample weight vector.
        w = torch.randn((batch_size, dim))

        return w


class GPSyntheticOutputGenerator(BaseSyntheticOutputGenerator):
    def __init__(
        self,
        kernel: RandomHyperparameterKernel | tuple[RandomHyperparameterKernel, ...],
        noise_std: float,
    ) -> None:
        super().__init__()

        self.kernel = kernel
        if isinstance(self.kernel, Iterable):
            self.kernel = tuple(self.kernel)

        self.noise_std = noise_std

    def _set_up_gp(self) -> GPGroundTruthPredictor:
        if isinstance(self.kernel, tuple):
            kernel = random.choice(self.kernel)
        else:
            kernel = self.kernel

        kernel = kernel()
        kernel.sample_hyperparameters()

        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        likelihood.noise = self.noise_std**2.0

        return GPGroundTruthPredictor(kernel=kernel, likelihood=likelihood)

    def sample(self, x: torch.Tensor) -> tuple[torch.Tensor, GroundTruthPredictor]:
        gt_pred = self._set_up_gp()
        y = gt_pred.sample_outputs(x)
        return y, gt_pred
