import random
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytorch_lightning as pl
import torch


@dataclass
class BaseBatch(ABC):
    """Base class for all batch types."""

    def to(self, device: torch.device) -> "BaseBatch":
        """Move all tensors in the batch to the specified device.

        Args:
            device: The device to move tensors to

        Returns:
            Self with tensors moved to device
        """
        # Move all tensors to the specified device
        for field in self.__dataclass_fields__:
            tensor = getattr(self, field)
            if isinstance(tensor, torch.Tensor):
                setattr(self, field, tensor.to(device))

        return self


@dataclass
class Batch(BaseBatch):
    """Standard batch containing training and context data."""

    x: torch.Tensor  # Input features
    y: torch.Tensor  # output values

    xt: torch.Tensor  # Target input features
    yt: torch.Tensor  # Target target values

    xc: torch.Tensor  # Context input features
    yc: torch.Tensor  # Context target values


class BaseDataGenerator(torch.utils.data.IterableDataset, ABC):
    """Base data generator, which can be used to derive other data generators,
    such as synthetic generators or real data generators.
    """

    def __init__(
        self,
        *,
        samples_per_epoch: int,
        batch_size: int,
        deterministic: bool = False,
        deterministic_seed: int = 0,
        drop_last: bool = True,
        shuffle: bool = True,
        track_indices: bool = False,
        **kwargs,
    ) -> None:
        """Initialize the data generator.

        Args:
            samples_per_epoch: Number of samples per epoch.
            batch_size: Batch size.
            deterministic: If True, generates deterministic batches.
            deterministic_seed: Seed to use for deterministic generation.
            drop_last: If True, drops the last batch if it's smaller than batch_size.
            shuffle: Whether to shuffle samples at the beginning of each epoch.
            track_indices: Whether to track sample indices for sampling purposes.
            **kwargs: Additional arguments passed to parent class.

        Raises:
            ValueError: If samples_per_epoch or batch_size are not positive, or if
                batch_size exceeds samples_per_epoch.
        """
        super().__init__(**kwargs)

        if samples_per_epoch <= 0:
            raise ValueError("samples_per_epoch must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if batch_size > samples_per_epoch:
            raise ValueError("batch_size cannot exceed samples_per_epoch")

        self.samples_per_epoch = samples_per_epoch
        self.batch_size = batch_size
        self.deterministic = deterministic
        self.deterministic_seed = deterministic_seed
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.track_indices = track_indices

        # Calculate batch-related attributes
        self._calculate_batch_properties()

        # Initialize state variables
        self._random_states: dict[str, Any] | None = None
        self._cached_batches: list[BaseBatch] | None = None
        self._sample_indices: list[int] | None = None
        self._batch_indices: list[list[int]] | None = None
        self._batch_counter: int = 0

    def _calculate_batch_properties(self) -> None:
        """Calculate and set batch-related properties."""
        self.num_batches = self.samples_per_epoch // self.batch_size
        remainder = self.samples_per_epoch % self.batch_size

        if not self.drop_last and remainder:
            self.num_batches += 1
            self.final_batch_size = remainder
        else:
            self.final_batch_size = self.batch_size

    def _save_random_states(self) -> None:
        """Save current random states."""
        self._random_states = {
            "torch": torch.get_rng_state().clone(),
            "numpy": np.random.get_state(),
            "random": random.getstate(),
        }

    def _restore_random_states(self) -> None:
        """Restore previously saved random states."""
        if self._random_states is None:
            return

        torch.set_rng_state(self._random_states["torch"])
        np.random.set_state(self._random_states["numpy"])
        random.setstate(self._random_states["random"])

    @contextmanager
    def _random_state_context(self) -> Iterator[None]:
        """Context manager for handling random states."""
        if self.deterministic:
            self._save_random_states()
            try:
                # Use seed_everything with workers=False to avoid affecting other processes
                pl.seed_everything(self.deterministic_seed, workers=False)
            except TypeError:
                # Fallback for older versions of PyTorch Lightning
                pl.seed_everything(self.deterministic_seed)
        try:
            yield
        finally:
            if self.deterministic:
                self._restore_random_states()

    def _init_sample_indices(self) -> None:
        """Initialize sample indices."""
        if not self.track_indices:
            return

        self._sample_indices = list(range(self.samples_per_epoch))
        if self.shuffle:
            with self._random_state_context():
                random.shuffle(self._sample_indices)

    def _group_sample_indices_into_batches(self) -> None:
        """Group sample indices into batches."""
        if not self._sample_indices:
            return

        self._batch_indices = [
            self._sample_indices[i * self.batch_size : (i + 1) * self.batch_size]
            for i in range(self.num_batches)
        ]

    def __len__(self) -> int:
        """Return the number of batches per epoch."""
        # return self.num_batches
        raise TypeError("length is undefined for IterableDataset")

    def __iter__(self) -> Iterator[BaseBatch]:
        """Initialize iteration state and return iterator.

        Returns:
            Iterator over batches
        """
        self._init_sample_indices()
        self._group_sample_indices_into_batches()

        if self.deterministic and self._cached_batches is None:
            with self._random_state_context():
                self._cached_batches = self._generate_all_batches()

        self._batch_counter = 0
        return self

    def __next__(self) -> BaseBatch:
        """Generate next batch of data.

        Returns:
            Next batch of data

        Raises:
            StopIteration: When all batches for the epoch have been generated
        """
        if self._batch_counter >= self.num_batches:
            raise StopIteration

        if self.deterministic and self._cached_batches is not None:
            batch = self._cached_batches[self._batch_counter]
        else:
            is_final_batch = self._batch_counter == self.num_batches - 1
            original_batch_size = self.batch_size

            if is_final_batch and not self.drop_last:
                self.batch_size = self.final_batch_size

            try:
                batch = self.generate_batch()
            finally:
                if is_final_batch and not self.drop_last:
                    self.batch_size = original_batch_size

        self._batch_counter += 1
        return batch

    def _generate_all_batches(self) -> list[BaseBatch]:
        """Generate all batches for deterministic mode.

        Returns:
            List of all batches for the epoch
        """
        original_batch_counter = self._batch_counter
        self._batch_counter = 0
        batches = []
        for _ in range(self.num_batches):
            batches.append(self.generate_batch())
            self._batch_counter += 1
        self._batch_counter = original_batch_counter
        return batches

    def reset_cache(self) -> None:
        """Reset the cached batches and associated state."""
        self._cached_batches = None
        self._sample_indices = None
        self._batch_indices = None
        self._batch_counter = 0

    @abstractmethod
    def generate_batch(self) -> BaseBatch:
        """Generate a single batch of data.

        Returns:
            A batch object containing the generated data.

        This method must be implemented by derived classes.
        """
        pass


class GroundTruthPredictor(ABC):
    """Abstract base class for ground truth prediction models."""

    def __call__(
        self,
        xc: torch.Tensor,
        yc: torch.Tensor,
        xt: torch.Tensor,
        yt: torch.Tensor | None = None,
    ) -> Any:
        """Predict outputs for test inputs given context.

        Args:
            xc: Context input features
            yc: Context target values
            xt: Test input features
            yt: Optional test target values

        Returns:
            Predictions for test inputs
        """
        raise NotImplementedError

    @abstractmethod
    def sample_outputs(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Sample outputs for given inputs.

        Args:
            x: Input features

        Returns:
            Sampled outputs
        """
        raise NotImplementedError
