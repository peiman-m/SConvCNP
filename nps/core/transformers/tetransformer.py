import warnings

import torch

from ...utils.helpers import get_clones
from ..attention_layers import MultiHeadTEAttentionLayer
from .base import BaseTransformerEncoder


class TETransformerEncoder(BaseTransformerEncoder):
    """
    TETNPs Transformer Encoder that applies translation-equivariant
    self-attention to all inputs.
    """

    def __init__(
        self,
        layer: MultiHeadTEAttentionLayer,
        num_layers: int,
    ):
        """
        Initialize the translation-equivariant transformer encoder.

        Args:
            layer (MultiHeadTEAttentionLayer): Attention layer to be cloned.
            num_layers (int): Number of transformer layers.
        """
        super().__init__(num_layers=num_layers)
        self.layers = get_clones(layer, num_layers)

    def forward(
        self, 
        z: torch.Tensor, 
        x: torch.Tensor, 
        mask: torch.Tensor | None = None
    ) -> torch.Tensor:

        for layer in self.layers:
            z, _ = layer(zq=z, zk=z, zv=z, xq=x, zkv=x, mask=mask)

        return z


class TEEfficientQueryTransformerEncoder(BaseTransformerEncoder):
    """
    Efficient transformer encoder for TETNPs where context and target inputs
    are processed through separate paths, potentially with shared parameters.
    Based on https://arxiv.org/pdf/2406.12409
    """

    def __init__(
        self,
        layer: MultiHeadTEAttentionLayer,
        num_layers: int,
        share_params: bool = True,
    ):
        """
        Initialize the efficient query translation-equivariant transformer encoder.

        Args:
            layer (MultiHeadTEAttentionLayer): Attention layer to clone.
            num_layers (int): Number of encoder layers.
            share_params (bool): Whether to share parameters between context
                                 and target encoders.
        """
        super().__init__(num_layers=num_layers)

        self.context_to_context_layers = get_clones(layer, num_layers)
        self.context_to_target_layers = (
            self.context_to_context_layers
            if share_params
            else get_clones(layer, num_layers)
        )

    def forward(
        self,
        zc: torch.Tensor,
        zt: torch.Tensor,
        xc: torch.Tensor,
        xt: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mask is not None:
            warnings.warn(
                "The mask will be ignored in the Efficient-Query TETNP Encoder."
            )
        for cntx2cntx_layer, cntx2trgt_layer in zip(
            self.context_to_context_layers, self.context_to_target_layers
        ):
            zc, _ = cntx2cntx_layer(zq=zc, zk=zc, zv=zc, xq=xc, xkv=xc)
            zt, _ = cntx2trgt_layer(zq=zt, zk=zc, zv=zc, xq=xt, xkv=xc)

        return zt
