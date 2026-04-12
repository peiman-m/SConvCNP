import random
from dataclasses import dataclass

import einops
import torch

from ..base import BaseBatch, BaseDataGenerator


@dataclass
class ImageBatch(BaseBatch):
    x_flat: torch.Tensor  # Flattened pixel coordinates [B, H*W, 2]
    y_flat: torch.Tensor  # Flattened pixel values [B, H*W, C]

    xc_flat: torch.Tensor  # Context pixel coordinates [B, Nc, 2]
    yc_flat: torch.Tensor  # Context pixel values [B, Nc, C]

    xt_flat: torch.Tensor  # Target pixel coordinates [B, Nt, 2]
    yt_flat: torch.Tensor  # Target pixel values [B, Nt, C]

    x_grid: torch.Tensor  # Pixel coordinates [B, 2, H, W]
    y_grid: torch.Tensor  # Pixel values [B, C, H, W]

    # Base masks with channel dim = 1, shared for both x and y grids
    mc_grid: torch.Tensor  # [B, 1, H, W] Context mask (base)
    mt_grid: torch.Tensor  # [B, 1, H, W] Target mask (base)

    # Properties for accessing broadcasted masks
    @property
    def x_mc_grid(self) -> torch.Tensor:
        """Context mask broadcasted to x_grid shape"""
        return self.mc_grid.expand_as(self.x_grid)

    @property
    def y_mc_grid(self) -> torch.Tensor:
        """Context mask broadcasted to y_grid shape"""
        return self.mc_grid.expand_as(self.y_grid)

    @property
    def x_mt_grid(self) -> torch.Tensor:
        """Target mask broadcasted to x_grid shape"""
        return self.mt_grid.expand_as(self.x_grid)

    @property
    def y_mt_grid(self) -> torch.Tensor:
        """Target mask broadcasted to y_grid shape"""
        return self.mt_grid.expand_as(self.y_grid)


class ImageGenerator(BaseDataGenerator):
    """
    Generator for image data with random context/target point sampling.
    We assume that all images in a dataset have similar size
    """

    def __init__(
        self,
        *,
        dataset,
        image_shape: tuple[int, int],
        normalize_coords: bool = True,
        min_nc: int | None = None,  # min number of context points
        max_nc: int | None = None,  # max number of context points
        min_nt: int | None = None,  # min number of target points
        max_nt: int | None = None,  # max number of target points
        samples_per_epoch: int | None = None,
        use_all_targets: bool = False,  # whether to use all remaining pixels as targets
        **kwargs,
    ) -> None:
        """Initialize the image generator.

        Args:
            dataset: Dataset containing image data
            image_shape: (height, width) of images
            normalize_coords: Whether to normalize coordinates to [-1, 1]
            min_nc: Minimum number of context points
            max_nc: Maximum number of context points
            min_nt: Minimum number of target points
            max_nt: Maximum number of target points
            use_all_targets: If True, use all remaining pixels as targets after sampling context
            samples_per_epoch: Number of samples per epoch
            **kwargs: Additional arguments for base class
        """

        self.dataset = dataset
        self.image_shape = image_shape
        self.normalize_coords = normalize_coords
        self.use_all_targets = use_all_targets

        # Validate and set samples per epoch
        total_samples = len(dataset)
        samples_per_epoch = samples_per_epoch or total_samples
        samples_per_epoch = min(max(1, samples_per_epoch), total_samples)

        # Initialize parent class
        super().__init__(
            samples_per_epoch=samples_per_epoch, track_indices=True, **kwargs
        )

        # Initialize point count bounds
        height, width = self.image_shape
        total_pixels = height * width

        # Set defaults
        self.min_nc = max(1, min_nc or 1)
        self.max_nc = min(max_nc or total_pixels - 1, total_pixels - 1)
        self.min_nt = max(1, min_nt or 1)
        self.max_nt = min(max_nt or total_pixels - 1, total_pixels - 1)

        # Validate that we can allocate minimum points
        if self.min_nc + self.min_nt > total_pixels:
            raise ValueError(
                f"Sum of minimum points ({self.min_nc + self.min_nt}) "
                f"exceeds total pixels ({total_pixels})"
            )

        # Warn if use_all_targets is True but target bounds are specified
        if self.use_all_targets and (min_nt is not None or max_nt is not None):
            import warnings

            warnings.warn(
                "Target point bounds (min_nt, max_nt) are specified but will be ignored "
                "because use_all_targets=True. All non-context pixels will be used as targets."
            )

        # Cache for coordinate grids
        self._coord_grid_cache: dict[tuple[int, int], torch.Tensor] = {}

    def _init_sample_indices(self) -> None:
        """Initialize sample indices."""
        if not self.track_indices:
            return

        # If samples_per_epoch is less than the total number of data points,
        # first shuffle all indices of the dataset, then select samples_per_epoch indices from them.
        self._sample_indices = list(range(len(self.dataset)))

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
        # If using all remaining pixels as targets,
        # we only need to sample context points
        if self.use_all_targets:
            nc = torch.randint(
                low=self.min_nc,
                high=min(self.max_nc, n_max - self.min_nt) + 1,
                size=(),
            )
            # Use all remaining pixels as targets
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

    def _get_coordinate_grid(self, height: int, width: int) -> torch.Tensor:
        """Get or create cached coordinate grid."""
        key = (height, width)
        if key not in self._coord_grid_cache:
            self._coord_grid_cache[key] = self._create_coordinate_grid(height, width)
        return self._coord_grid_cache[key]

    def _create_coordinate_grid(self, height: int, width: int) -> torch.Tensor:
        """Create a coordinate grid for the given dimensions."""
        if self.normalize_coords:
            h_coords = torch.linspace(-1, 1, height)
            w_coords = torch.linspace(-1, 1, width)
        else:
            h_coords = torch.arange(height)
            w_coords = torch.arange(width)

        h_grid, w_grid = torch.meshgrid(h_coords, w_coords, indexing="ij")
        return torch.stack([h_grid, w_grid], dim=-1)  # Shape: (H, W, 2)

    def generate_batch(self) -> ImageBatch:
        """Generate a batch of image data.

        Returns:
            Batch containing context and target points
        """
        if not hasattr(self, "_batch_indices") or self._batch_indices is None:
            raise RuntimeError("Batch indices not initialized")

        # Get current batch indices
        batch_idx = self._batch_indices[self._batch_counter]

        images = []
        for idx in batch_idx:
            img_data = self.dataset[idx]
            img = img_data[0] if isinstance(img_data, tuple) else img_data
            images.append(img)

        y = torch.stack(images, dim=0)

        # Ensure 4D tensor (B, C, H, W)
        if y.ndim == 3:  # (B, H, W)
            y = y[:, None, ...]  # Add channel dimension

        batch_size, num_channels, height, width = y.shape
        total_pixels = height * width

        # Sample point counts
        nc, nt = self._sample_point_counts(total_pixels)

        # Create coordinate grid
        coord_grid = self._get_coordinate_grid(height, width)
        x = einops.repeat(coord_grid, "h w d -> b d h w", b=batch_size)

        # Flatten for easier indexing
        y_flat = einops.rearrange(y, "b c h w -> b (h w) c")
        x_flat = einops.rearrange(x, "b d h w -> b (h w) d")

        # Generate random permutation for each image in batch
        randperm = torch.rand(batch_size, total_pixels).argsort(dim=-1)

        # Select disjoint indices …
        idx_c = randperm[:, :nc]
        idx_t = randperm[:, nc : nc + nt]

        # … then sort them so mask‐based flattening and gather both agree
        idx_c, _ = idx_c.sort(dim=1)
        idx_t, _ = idx_t.sort(dim=1)

        # Gather context and target coordinates/values
        xc = torch.gather(x_flat, 1, einops.repeat(idx_c, "b n -> b n d", d=2))
        yc = torch.gather(
            y_flat, 1, einops.repeat(idx_c, "b n -> b n d", d=num_channels)
        )
        xt = torch.gather(x_flat, 1, einops.repeat(idx_t, "b n -> b n d", d=2))
        yt = torch.gather(
            y_flat, 1, einops.repeat(idx_t, "b n -> b n d", d=num_channels)
        )

        # Create base masks with channel dim = 1
        mc = torch.zeros(batch_size, total_pixels)
        mt = torch.zeros(batch_size, total_pixels)
        mc.scatter_(1, idx_c, 1.0)
        mt.scatter_(1, idx_t, 1.0)

        # Reshape masks to base dimensions [B, 1, H, W]
        mc = einops.rearrange(mc, "b (h w) -> b 1 h w", h=height, w=width)
        mt = einops.rearrange(mt, "b (h w) -> b 1 h w", h=height, w=width)

        return ImageBatch(
            x_flat=x_flat,
            y_flat=y_flat,
            xc_flat=xc,
            yc_flat=yc,
            xt_flat=xt,
            yt_flat=yt,
            x_grid=x,
            y_grid=y,
            mc_grid=mc,
            mt_grid=mt,
        )
