import warnings
from typing import Literal

import einops
import torch
from omegaconf import DictConfig, ListConfig

ReductionType = (
    Literal["sum"]
    | Literal["mean"]
    | Literal["min"]
    | Literal["max"]
    | Literal["quantile"]
)
ReductionArg = ReductionType | list[ReductionType]


class Aggregator:
    """
    Compute one or more reductions (sum, mean, min, max, quantile)
    over the specified dimension of a tensor, optionally masking out
    elements before reduction. All reductions ignore NaNs.

    Args:
        reduction: A single reduction name or a list of names.
                   Valid options: "sum", "mean", "min", "max", "quantile".
        quantiles: If "quantile" is requested, provide a float or 1D list
                   of floats in [0.0, 1.0]. Ignored otherwise.
        dim:       Dimension along which to reduce.
        keepdim:   Whether to keep the reduced dimension.
    """

    # Move function map to class attribute to avoid rebuilding each __init__
    _FN_MAP = {
        "sum": "_nansum",
        "mean": "_nanmean",
        "min": "_nanmin",
        "max": "_nanmax",
        "quantile": "_nanquantile",
    }

    @staticmethod
    def _convert_omegaconf_to_native(obj):
        """Convert OmegaConf types to native Python types for Aggregator usage."""
        if isinstance(obj, ListConfig):
            return list(Aggregator._convert_omegaconf_to_native(item) for item in obj)
        elif isinstance(obj, DictConfig):
            return {
                key: Aggregator._convert_omegaconf_to_native(value)
                for key, value in obj.items()
            }
        else:
            return obj

    def __init__(
        self,
        reduction: ReductionArg = "mean",
        quantiles: float | list[float] | torch.Tensor | None = None,
        dim: int = 1,
        keepdim: bool = False,
    ) -> None:
        # Convert OmegaConf types to native Python types
        reduction = self._convert_omegaconf_to_native(reduction)
        quantiles = self._convert_omegaconf_to_native(quantiles)

        self.dim = dim
        self.keepdim = keepdim

        # 1) Normalize and deduplicate reductions
        reductions_list = self._normalize_reduction_arg(reduction)
        if len(reductions_list) < (
            1
            if isinstance(reduction, str)
            else len(reduction)  # type: ignore[arg-type]
        ):
            warnings.warn(
                "Duplicate reductions removed. " f"Using: {reductions_list!r}"
            )

        # 2) Validate reductions against allowed keys
        for r in reductions_list:
            if r not in self._FN_MAP:
                raise ValueError(
                    f"Invalid reduction '{r}'. " f"Choose from {set(self._FN_MAP)}."
                )
        self.reductions = reductions_list

        # 3) Handle quantile setup (if requested)
        if "quantile" in self.reductions:
            if quantiles is None:
                raise ValueError(
                    "`quantiles` must be provided when " "'quantile' is in reductions."
                )
            self.quantiles = self._prepare_quantiles_tensor(quantiles)
        else:
            if quantiles is not None:
                warnings.warn(
                    "`quantiles` provided but 'quantile' not in reductions; "
                    "ignoring."
                )
            self.quantiles = None

    @staticmethod
    def _normalize_reduction_arg(reduction: ReductionArg) -> list[ReductionType]:
        """
        Turn a single string or list-of-strings into a lowercase list
        with duplicates removed (preserving order).
        """
        if isinstance(reduction, str):
            items = [reduction.lower()]
        elif isinstance(reduction, list):
            items = [r.lower() for r in reduction]
        else:
            raise TypeError(f"Expected str or list[str], got {type(reduction)}.")

        # Deduplicate while preserving order
        seen: dict[str, None] = {}
        for r in items:
            seen[r] = None
        return list(seen.keys())

    @staticmethod
    def _prepare_quantiles_tensor(
        quantiles: float | list[float] | torch.Tensor,
    ) -> torch.Tensor:
        """
        Convert float / list / 1D tensor into a 1D float tensor of unique,
        sorted quantiles in [0,1].
        """
        # Convert to 1D float-tensor
        if isinstance(quantiles, torch.Tensor):
            if quantiles.ndim != 1:
                raise ValueError(
                    "`quantiles` tensor must be 1D, " f"got {quantiles.ndim}D."
                )
            q = quantiles.to(torch.float)
        elif isinstance(quantiles, (float, int)):
            q = torch.tensor([float(quantiles)], dtype=torch.float)
        elif isinstance(quantiles, list):
            q = torch.tensor(list(quantiles), dtype=torch.float)
        else:
            raise TypeError(f"Expected float/list/torch.Tensor, got {type(quantiles)}.")

        if q.ndim != 1:
            raise ValueError(
                "`quantiles` must be a float or 1D list, "
                f"got shape {tuple(q.shape)}."
            )
        if torch.any((q < 0.0) | (q > 1.0)):
            raise ValueError("All quantiles must be within [0.0, 1.0].")

        # Deduplicate and sort
        q_unique = torch.sort(torch.unique(q)).values
        if q_unique.numel() < q.numel():
            warnings.warn(
                "Duplicate quantile levels removed. " f"Using: {q_unique.tolist()!r}"
            )
        return q_unique

    def _apply_mask(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if mask is None:
            return x

        if mask.dtype != torch.bool:
            raise TypeError(
                "`mask` must have dtype torch.bool, " f"but got {mask.dtype}."
            )

        if mask.shape != x.shape[:-1]:
            raise ValueError(
                f"`mask` must match the spatial shape of `x` "
                "(excluding the last dimension), "
                f"but got mask.shape={mask.shape}, x.shape={x.shape}."
            )

        # Expand mask to match x’s last dimension
        expanded = einops.repeat(mask, "... -> ... d", d=x.shape[-1])
        return x.masked_fill(expanded, torch.nan)

    def _nansum(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nansum(x, dim=self.dim, keepdim=self.keepdim)

    def _nanmean(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nanmean(x, dim=self.dim, keepdim=self.keepdim)

    def _nanquantile(self, x: torch.Tensor, q: float | torch.Tensor) -> torch.Tensor:
        """
        Compute nanquantile at level q (float or 1D tensor).
        If q is 1D, returns a tensor whose dimension at 'dim'
        is expanded to include the quantile axis.
        """
        if isinstance(q, float):
            # Single quantile → direct call
            return torch.nanquantile(x, q, dim=self.dim, keepdim=self.keepdim)

        if isinstance(q, torch.Tensor):
            if q.ndim != 1:
                raise ValueError(f"Tensor of quantiles must be 1D, got {q.ndim}D.")
            # Compute all quantiles at once: result shape = [nq, *, ...]
            raw = torch.nanquantile(
                x, q.to(x.device), dim=self.dim, keepdim=self.keepdim
            )
            return self._reshape_multi_quantiles(raw)

        raise TypeError(f"Expected float or 1D torch.Tensor for 'q', got {type(q)}.")

    def _nanmin(self, x: torch.Tensor) -> torch.Tensor:
        # min is quantile at 0.0
        return self._nanquantile(x, 0.0)

    def _nanmax(self, x: torch.Tensor) -> torch.Tensor:
        # max is quantile at 1.0
        return self._nanquantile(x, 1.0)

    def _reshape_multi_quantiles(self, qvals: torch.Tensor) -> torch.Tensor:

        if self.keepdim:
            nq, *axis, d = qvals.shape

            # Build axis labels
            axis_labels = [f"n{i}" for i in range(len(axis))]
            pattern_in = f"nq {' '.join(axis_labels)} d"

            # pattern: (nq n0 n1 ... nk-1 d) ->
            # (n0 ... n{m-1} (nq n{m}) n{m+1} ... nk-1 d)
            axis_labels[self.dim] = f"(nq {axis_labels[self.dim]})"
            pattern_out = f"{' '.join(axis_labels)} d"
            return einops.rearrange(qvals, f"{pattern_in} -> {pattern_out}")
        else:
            # pattern: (nq ... d) -> (... (nq d))
            return einops.rearrange(qvals, "nq ... d -> ... (nq d)")

    def __call__(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Apply the requested reductions to x (shape [..., D]),
        optionally masking out entries before reducing. Returns
        either a single Tensor or a concatenation across the
        feature-dimension if multiple reductions are requested.

        Args:
            x:    Input tensor of shape [B, N, D] (or more dims,
                    but reduction happens on dim=self.dim).
            mask: Optional boolean mask of shape [B, N];
                    True = mask out that entry.

        Returns:
            If only one reduction was requested,
                returns a Tensor of shape [..., D'].
            If multiple reductions were requested,
                returns a concatenated Tensor
            along the feature dimension (axis=self.dim)
                with shape [..., D_total].
        """
        x_masked = self._apply_mask(x, mask)

        outputs: list[torch.Tensor] = []
        for r in self.reductions:
            fn = getattr(self, self._FN_MAP[r])
            if r == "quantile":
                out = fn(x_masked, self.quantiles)  # type: ignore[arg-type]
            else:
                out = fn(x_masked)  # type: ignore[arg-type]
            outputs.append(out)

        if len(outputs) == 1:
            return outputs[0]

        # If multiple outputs, concatenate along the reduced dimension
        return torch.cat(outputs, dim=self.dim)
