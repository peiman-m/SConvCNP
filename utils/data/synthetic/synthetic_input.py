from dataclasses import dataclass

import torch
from omegaconf import OmegaConf

from .input_distributions import (
    BaseRandomParameterDistribution,
    BaseRandomParameterDistributionSampleConfig,
)


@dataclass
class SyntheticInputGeneratorSampleConfig:
    """Configuration for synthetic input generation."""

    batch_shape: torch.Size
    dim: int
    nc: int  # Number of context points
    nt: int | None = None  # Number of target points


class SyntheticInputGenerator:
    """Generator for synthetic input data."""

    def __init__(
        self,
        *,
        context_sampler: BaseRandomParameterDistribution,
        context_range: (
            tuple[tuple[float, float], ...]  # dim * range
            | tuple[float, float]  # range
            | torch.Tensor
        ),
        target_sampler: BaseRandomParameterDistribution | None = None,
        target_range: (
            tuple[tuple[float, float], ...]  # dim * range
            | tuple[float, float]  # range
            | torch.Tensor
            | None
        ) = None,
        share_params: bool = False,
    ) -> None:
        """
        Initialize the synthetic input generator.

        Args:
            context_sampler: Distribution for sampling context points
            context_range: Range for context values
            target_sampler: Distribution for sampling target points
            target_range: Range for target values
            share_params: Whether to share parameters between context and target
        """
        self.context_sampler = context_sampler

        # Resolve nested ListConfig objects to native Python types
        if OmegaConf.is_config(context_range):
            context_range = OmegaConf.to_container(context_range, resolve=True)
        self.context_range = BaseRandomParameterDistribution._to_tensor(context_range)

        self.target_sampler = target_sampler or context_sampler

        # Resolve nested ListConfig objects for target_range
        if target_range is not None and OmegaConf.is_config(target_range):
            target_range = OmegaConf.to_container(target_range, resolve=True)
        self.target_range = (
            BaseRandomParameterDistribution._to_tensor(target_range)
            if target_range is not None
            else self.context_range
        )
        self.share_params = (
            share_params
            and (target_sampler is None)
            and type(target_sampler) == type(context_sampler)
        )

    def sample(self, config: SyntheticInputGeneratorSampleConfig) -> torch.Tensor:
        """
        Sample synthetic input data.

        Args:
            config: Sampling configuration

        Returns:
            Tensor of sampled points
        """
        # Sample context points
        context_params = self.context_sampler.sample_params(
            config.batch_shape, config.dim
        )
        xc = self.context_sampler.sample_values(
            BaseRandomParameterDistributionSampleConfig(
                batch_shape=config.batch_shape,
                dim=config.dim,
                n=config.nc,
                values_range=self.context_range,
            ),
            **context_params,
        )

        if config.nt is not None:
            # Sample target points
            target_params = (
                context_params
                if self.share_params
                else self.target_sampler.sample_params(config.batch_shape, config.dim)
            )

            xt = self.target_sampler.sample_values(
                BaseRandomParameterDistributionSampleConfig(
                    batch_shape=config.batch_shape,
                    dim=config.dim,
                    n=config.nt,
                    values_range=self.target_range,
                ),
                **target_params,
            )
            return torch.cat([xc, xt], dim=1)

        return xc
