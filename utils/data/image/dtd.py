from collections.abc import Callable
from typing import Any

import torch
import torchvision
from torchvision import transforms

from .generator import ImageGenerator


class DTDDataset(torch.utils.data.Dataset):

    #     Height range: 231-778
    #     Width range: 271-900
    #     Channels: {3}
    IMAGE_SHAPE = (64, 64)
    CROP_SIZE = tuple(3 * s for s in IMAGE_SHAPE)

    def __init__(
        self,
        dirpath: str,
        *,
        split: str = "train",
        transform: Callable | None = None,
        download: bool = False,
        **kwargs,
    ) -> None:

        if transform is None:
            transform = transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.RandomCrop(size=self.CROP_SIZE),
                    transforms.Resize(size=self.IMAGE_SHAPE),
                ]
            )

        self.dataset = torchvision.datasets.DTD(
            root=dirpath,
            split=split,
            transform=transform,
            download=download,
            **kwargs,
        )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> torch.Tensor:
        image, _ = self.dataset[idx]  # Discard label
        return image


class DTDGenerator(ImageGenerator):
    """Generator for DTD image datasets."""

    def __init__(self, *, dataset: DTDDataset, **kwargs: dict[str, Any]) -> None:
        if not isinstance(dataset, DTDDataset):
            raise TypeError(f"Expected DTD dataset, got {type(dataset).__name__}")

        super().__init__(
            dataset=dataset,
            image_shape=dataset.IMAGE_SHAPE,
            **kwargs,
        )
