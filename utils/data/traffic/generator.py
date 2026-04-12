import random
from dataclasses import dataclass

import einops
import torch

from ..base import BaseDataGenerator, Batch
from .dataset import TrafficDataset


@dataclass
class TrafficBatch(Batch):
    """Batch class for Traffic data."""

    x_dense: torch.Tensor  # Dense version of input features (time)
    y_dense: torch.Tensor  # Dense version of output values (traffic flow)


class TrafficGenerator(BaseDataGenerator):
    """Traffic Generator that's compatible with the project's conventions.

    This generator handles batch creation for traffic time series data.
    It retrieves dense windowed time series from TrafficDataset and
    forms context and target data based on range and count specifications.

    Note: This generator relies on the TrafficDataset class to handle data loading and processing.
    """

    def __init__(
        self,
        *,
        dataset: TrafficDataset,
        samples_per_epoch: int | None = None,
        min_nc: int | None = None,  # min number of context points
        max_nc: int | None = None,  # max number of context points
        min_nt: int | None = None,  # min number of target points
        max_nt: int | None = None,  # max number of target points
        use_all_targets: bool = False,  # whether to use all remaining points as targets
        xc_range: tuple[float, float] | None = None,  # min/max times (minutes) for context points
        xt_range: tuple[float, float] | None = None,  # min/max times (minutes) for target points
        **kwargs,
    ) -> None:
        """Initialize the Traffic data generator.

        Args:
            dataset: Dataset containing traffic time series
            samples_per_epoch: Number of samples per epoch.
            min_nc: Minimum number of context points
            max_nc: Maximum number of context points
            min_nt: Minimum number of target points
            max_nt: Maximum number of target points
            use_all_targets: If True, use all remaining points as targets after sampling context
            xc_range: if given, only sample context times x ∈ [xc_range[0], xc_range[1])
            xt_range: if given, only sample target times x ∈ [xt_range[0], xt_range[1])
        """

        # Validate and set samples per epoch
        total_samples = len(dataset)
        samples_per_epoch = samples_per_epoch or total_samples
        samples_per_epoch = min(max(1, samples_per_epoch), total_samples)

        print(f'[TrafficGenerator] Total samples in dataset: {total_samples}')
        print(f'[TrafficGenerator] Samples per epoch: {samples_per_epoch}')

        # Initialize parent class
        super().__init__(
            samples_per_epoch=samples_per_epoch, 
            track_indices=True, 
            **kwargs
        )

        # Get total points from the dataset
        # Each window has steps_per_window points (each 5 minutes)
        total_points = dataset.steps_per_window

        # Initialize point count bounds
        self.min_nc = max(1, min_nc or 1)
        self.max_nc = min(max_nc or total_points, total_points - 1)
        self.min_nt = max(1, min_nt or 1)
        self.max_nt = min(max_nt or total_points - 1, total_points - 1)

        self.xc_range = xc_range
        self.xt_range = xt_range

        # Validate that we can allocate minimum points
        if self.min_nc + self.min_nt > total_points:
            raise ValueError(
                f"Sum of minimum points ({self.min_nc + self.min_nt}) "
                f"exceeds total points ({total_points})"
            )

        self.use_all_targets = use_all_targets

        # Warn if use_all_targets is True but target bounds are specified
        if use_all_targets and (min_nt is not None or max_nt is not None):
            import warnings

            warnings.warn(
                "Target point bounds (min_nt, max_nt) are specified but will be ignored "
                "because use_all_targets=True. All non-context points will be used as targets."
            )

        # Pre-convert dataframe to tensors once for efficiency
        self.time_index = torch.tensor(
            dataset.windows_df.index.values, dtype=torch.float32
        )  # shape: (num_time_steps,)
        self.data_values = torch.tensor(
            dataset.windows_df.values, dtype=torch.float32
        )  # shape: (num_time_steps, num_windows)

    def _init_sample_indices(self) -> None:
        """Initialize sample indices."""
        if not self.track_indices:
            return

        # If samples_per_epoch is less than the total number of data points,
        # first shuffle all indices of the dataset, then select samples_per_epoch indices from them.
        self._sample_indices = list(range(self.data_values.shape[1]))

        if self.shuffle:
            with self._random_state_context():
                random.shuffle(self._sample_indices)

        self._sample_indices = self._sample_indices[: self.samples_per_epoch]

    def _sample_point_counts(self, n_max: int) -> tuple[int, int]:
        """Sample number of context and target points.

        Args:
            n_max: Maximum total number of points

        Returns:
            Tuple of (context_points, target_points)
        """
        # If using all remaining points as targets, 
        # we only need to sample context points
        if self.use_all_targets:
            nc = torch.randint(
                low=self.min_nc,
                high=min(self.max_nc, n_max - self.min_nt) + 1,
                size=(),
            )
            # Use all remaining points as targets
            nt = n_max - nc
            return nc, nt

        n_min = self.min_nc + self.min_nt
        n_max = min(n_max, self.max_nc + self.max_nt)

        if n_min > n_max:
            raise ValueError(
                f"Insufficient points for minimum requirements: "
                f"got {n_max}, need {n_min}"
            )

        # Sample total points
        n = torch.randint(
            low=n_min,
            high=n_max + 1,
            size=(),
        )

        # Sample context points
        nc = torch.randint(
            low=self.min_nc,
            high=min(self.max_nc, n - self.min_nt) + 1,
            size=(),
        )

        nt = n - nc
        return nc, nt

    def generate_batch(self) -> TrafficBatch:
        """Generate a batch of Traffic data.

        Returns:
            Batch of Traffic data with context and target splits.
        """
        if not hasattr(self, "_batch_indices") or self._batch_indices is None:
            raise RuntimeError("Batch indices not initialized")

        # fetch window indices
        batch_idx = self._batch_indices[self._batch_counter]

        # build full x,y tensors using pre-converted tensors
        # Broadcast time index to batch shape
        x = einops.repeat(self.time_index, "n -> b n 1", b=self.batch_size)

        # Index the pre-converted data values and rearrange
        y = self.data_values[:, batch_idx]  # shape: (num_time_steps, batch_size)
        y = einops.rearrange(y, "n b -> b n 1", b=self.batch_size)

        # Get dimensions
        batch_size, num_points, y_dim = y.shape

        # decide how many context/target points
        nc, nt = self._sample_point_counts(num_points)
        nc_val, nt_val = nc, nt

        # if *no* ranges given, fall back to randperm approach
        if self.xc_range is None and self.xt_range is None:
            # Generate random permutation for each time series in the batch
            randperm = torch.rand(batch_size, num_points, 1).argsort(dim=1)

            # Select disjoint indices for context and target
            idx_c = randperm[:, :nc]
            idx_t = randperm[:, nc : nc + nt]
        else:
            # range‐restricted sampling
            # flatten the times for indexing
            x_base = x[0, :, 0]

            # eligible context indices
            if self.xc_range is not None:
                lowc, highc = self.xc_range
                mask_c = (x_base >= lowc) & (x_base < highc)
                eligible_c = torch.nonzero(mask_c, as_tuple=False).view(-1)
            else:
                eligible_c = torch.arange(num_points)

            # eligible target indices
            if self.xt_range is not None:
                lowt, hight = self.xt_range
                mask_t = (x_base >= lowt) & (x_base < hight)
                eligible_t = torch.nonzero(mask_t, as_tuple=False).view(-1)
            else:
                eligible_t = torch.arange(num_points)

            idx_c_list = []
            idx_t_list = []

            for _ in range(batch_size):
                # sample context
                if len(eligible_c) < nc_val:
                    raise ValueError(
                        f"Not enough eligible context points: "
                        f"need {nc_val}, got {len(eligible_c)}"
                    )
                pick_c = eligible_c[torch.randperm(len(eligible_c))[:nc_val]]

                # remove those from the target‐eligible set
                rem_mask = ~torch.isin(eligible_t, pick_c)
                rem_t = eligible_t[rem_mask]
                if self.use_all_targets:
                    pick_t = rem_t
                    nt_val = len(pick_t)
                else:
                    if len(rem_t) < nt_val:
                        raise ValueError(
                            f"Not enough eligible target points: "
                            f"need {nt_val}, got {len(rem_t)}"
                        )
                    pick_t = rem_t[torch.randperm(len(rem_t))[:nt_val]]

                idx_c_list.append(pick_c.view(1, nc_val, 1))
                idx_t_list.append(pick_t.view(1, nt_val, 1))

            idx_c = torch.cat(idx_c_list, dim=0)
            idx_t = torch.cat(idx_t_list, dim=0)

        # Gather context and target points using indices
        # For x: shape is [batch_size, num_points, 1], gathering along dim=1
        xc = torch.gather(x, 1, idx_c)
        xt = torch.gather(x, 1, idx_t)

        # For y: shape is [batch_size, num_points, y_dim]
        # We need to expand indices for the channel dimension
        idx_c_expanded = einops.repeat(idx_c, "... 1 -> ... d", d=y_dim)
        idx_t_expanded = einops.repeat(idx_t, "... 1 -> ... d", d=y_dim)

        yc = torch.gather(y, 1, idx_c_expanded)
        yt = torch.gather(y, 1, idx_t_expanded)

        # Create and return batch with the dense data as well
        return TrafficBatch(x=x, y=y, xc=xc, yc=yc, xt=xt, yt=yt, x_dense=x, y_dense=y)
