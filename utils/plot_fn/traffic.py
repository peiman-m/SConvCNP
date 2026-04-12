import copy
from pathlib import Path
from typing import get_type_hints

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

from nps.models.base import BaseNeuralProcess

from ..data.base import Batch
from ..data.traffic.generator import TrafficBatch
from ..experiment.metrics import LogLikelihood
from .base import BaseNeuralProcessPlotter

matplotlib.rcParams["mathtext.fontset"] = "stix"
matplotlib.rcParams["font.family"] = "STIXGeneral"


class TrafficPlotter(BaseNeuralProcessPlotter):
    """
    A class to handle plotting of Neural Process model predictions for
    traffic data. This plotter is designed for the TrafficBatch type,
    which has multi-dimensional output representing traffic flow across
    different sensors.
    """

    def __init__(
        self,
        xc_range_eval: tuple[float, float],
        xt_range_eval: tuple[float, float],
        xc_range_train: tuple[float, float] | None = None,
        xt_range_train: tuple[float, float] | None = None,
        y_range: tuple[float, float] | tuple[tuple[float, float], ...] | None = None,
        figsize: tuple[float, float] = (12.0, 8.0),
        points_per_unit: int = 1,
        savefig: bool = False,
        logging: bool = True,
        plot_dir: str = "fig",
        legend_fontsize: int = 12,
        plot_mode: str = "dense",
        show_plots: bool = False,
    ) -> None:
        """Initialize the TrafficPlotter.

        Args:
            xc_range_eval: The range of context data for evaluation
            xt_range_eval: The range of target data for evaluation
            xc_range_train: The range of context data for training (optional)
            xt_range_train: The range of target data for training (optional)
            y_range: Y-axis limits. Can be a single tuple for all sensors or
                     list of tuples per sensor (optional)
            figsize: Base figure size
            points_per_unit: Number of points per unit for input dimension for plotting
            savefig: Whether to save the figure to disk
            logging: Whether to log the figure to wandb
            plot_dir: Directory to save figures to
            legend_fontsize: Font size for the legend
            plot_mode: Mode of plotting, either "dense" to plot the dense trajectories
                      or "points" to plot only the sampled points
        """
        # Get type hints for automatic conversion
        type_hints = get_type_hints(self.__class__.__init__)

        # Convert OmegaConf types to Python types based on type annotations
        xc_range_eval = self._omegaconf_to_python_types(
            xc_range_eval, type_hints.get("xc_range_eval")
        )
        xt_range_eval = self._omegaconf_to_python_types(
            xt_range_eval, type_hints.get("xt_range_eval")
        )
        xc_range_train = self._omegaconf_to_python_types(
            xc_range_train, type_hints.get("xc_range_train")
        )
        xt_range_train = self._omegaconf_to_python_types(
            xt_range_train, type_hints.get("xt_range_train")
        )
        y_range = self._omegaconf_to_python_types(y_range, type_hints.get("y_range"))
        figsize = self._omegaconf_to_python_types(figsize, type_hints.get("figsize"))

        # Convert input ranges to NumPy arrays and validate
        self.x_range_eval = self._compute_x_range(xc_range_eval, xt_range_eval)

        self.x_range_train = (
            self._compute_x_range(xc_range_train, xt_range_train)
            if xc_range_train is not None and xt_range_train is not None
            else None
        )

        # Other configurations
        self.y_range = y_range
        self.figsize = figsize
        self.points_per_unit = points_per_unit
        self.savefig = savefig
        self.logging = logging
        self.plot_dir = Path(plot_dir)
        self.legend_fontsize = legend_fontsize

        # Validate plot_mode
        if plot_mode not in ["dense", "points"]:
            raise ValueError("plot_mode must be either 'dense' or 'points'")
        self.plot_mode = plot_mode

        # Set up the metric function
        self.metric_fn = LogLikelihood(reduction="mean")
        self.show_plots = show_plots

    @staticmethod
    def _to_numpy(range_: tuple | torch.Tensor | np.ndarray) -> np.ndarray:
        """Convert range tuple or tensor to NumPy array if needed."""
        if isinstance(range_, np.ndarray):
            return range_
        if isinstance(range_, torch.Tensor):
            return range_.detach().cpu().numpy()
        return np.array(range_, dtype=float)

    @staticmethod
    def _compute_x_range(xc_range, xt_range) -> np.ndarray:
        """Compute the combined x range from context and target ranges."""
        xc_range = np.squeeze(TrafficPlotter._to_numpy(xc_range)).astype(float)
        xt_range = np.squeeze(TrafficPlotter._to_numpy(xt_range)).astype(float)

        assert (
            xc_range.ndim == 1 and xt_range.ndim == 1
        ), "Currently only supports 1D input and multi-dimensional output for traffic data."

        return np.array([min(xc_range[0], xt_range[0]), max(xc_range[1], xt_range[1])])

    @staticmethod
    def _sort(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sorts input tensor pairs along the first dimension."""
        sorted_indices = torch.argsort(x, dim=1)
        return (
            torch.gather(x, dim=1, index=sorted_indices),
            torch.gather(
                y,
                dim=1,
                index=(
                    sorted_indices.repeat(1, 1, y.shape[2])
                    if y.shape[2] > 1
                    else sorted_indices
                ),
            ),
        )

    @staticmethod
    def _plot_line(
        ax: plt.Axes,
        x: torch.Tensor,
        y_pred: torch.Tensor,
        y_std: torch.Tensor,
        alpha: float = 0.2,
        label: str | None = None,
        color: str = "tab:blue",
    ) -> plt.Line2D:
        """Plots the mean and uncertainty bounds for a model's prediction.

        Args:
            ax: The matplotlib axes to plot on
            x: Input tensor of shape [batch_size, num_points, input_dim]
            y_pred: Predicted means of shape [batch_size, num_points, 1]
            y_std: Predicted standard deviations of shape [batch_size, num_points, 1]
            alpha: Transparency for uncertainty bounds
            label: Label for the plot legend
            color: Color for the plot

        Returns:
            The Line2D object for the mean line (for legend)
        """
        x = x[0, :, 0].detach().cpu().numpy()
        y_pred = y_pred[0, :].detach().cpu().numpy()
        y_std = y_std[0, :].detach().cpu().numpy()

        line = ax.plot(x, y_pred, c=color, lw=2, zorder=10, label=label)[0]
        ax.fill_between(
            x,
            y_pred - 2.0 * y_std,
            y_pred + 2.0 * y_std,
            color=color,
            alpha=alpha,
        )

        return line

    def _plot_dense_window(
        self,
        ax: plt.Axes,
        x_dense: torch.Tensor,
        y_dense: torch.Tensor,
        color: str = "red",
        alpha: float = 0.3,
        linewidth: float = 1.0,
        label: str | None = None,
    ) -> plt.Line2D:
        """Plots the dense trajectory for a specific sensor.

        Args:
            ax: The matplotlib axes to plot on
            x_dense: Dense input times tensor [batch_size, num_points, 1]
            y_dense: Dense output values tensor [batch_size, num_points, 1]
            color: Color for the trajectory line
            alpha: Transparency for the line
            linewidth: Width of the line
            label: Label for the plot legend

        Returns:
            The Line2D object for the trajectory
        """
        x = x_dense[0, :, 0].detach().cpu().numpy()
        y = y_dense[0, :, 0].detach().cpu().numpy()

        # Use line plot for better performance with dense data
        line = ax.plot(x, y, c=color, lw=linewidth, alpha=alpha, label=label)[0]

        return line

    def _plot_predictions(
        self,
        ax: plt.Axes,
        x_plot: torch.Tensor,
        pred_dist_plot: torch.distributions.Distribution,
        color: str = "tab:blue",
    ) -> list[plt.Line2D]:
        """Handles plotting of model predictions.

        Args:
            ax: The matplotlib axes to plot on
            x_plot: Input tensor for plotting
            pred_dist_plot: Prediction distribution
            color: Color for the plot

        Returns:
            List of Line2D objects for the legend
        """
        lines = []

        line = self._plot_line(
            ax,
            x_plot,
            pred_dist_plot.mean[..., 0],
            pred_dist_plot.stddev[..., 0],
            alpha=0.2,
            label="Model",
            color=color,
        )
        lines.append(line)

        return lines

    def __call__(
        self,
        model: BaseNeuralProcess,
        batches: list[Batch],
        name: str = "plot",
        **kwargs,
    ) -> None:
        """
        Generate and display/save plots for given batches.

        Args:
            model (BaseNeuralProcess): The model used for predictions.
            batches (list[Batch]): A list of data batches.
            name (str): Name for saving figures.
            **kwargs: Additional arguments to be passed to the model.
        """
        # Check if batches are TrafficBatch instances
        for batch in batches:
            if not isinstance(batch, TrafficBatch):
                raise TypeError(f"Expected TrafficBatch, got {type(batch).__name__}")

        fig_dir = self.plot_dir / name
        if self.savefig:
            fig_dir.mkdir(parents=True, exist_ok=True)

        steps = int(
            self.points_per_unit * (self.x_range_eval[1] - self.x_range_eval[0])
        )

        x_plot = torch.linspace(self.x_range_eval[0], self.x_range_eval[1], steps).to(
            batches[0].xc
        )[None, :, None]

        for i, batch in enumerate(batches):

            # Create figure with subplots (one per sensor)
            fig, ax = plt.subplots(1, 1, figsize=self.figsize, sharex=True)

            # Ensure sorted input data
            xc, yc = self._sort(batch.xc[:1], batch.yc[:1])
            xt, yt = self._sort(batch.xt[:1], batch.yt[:1])

            batch.xc = xc
            batch.yc = yc
            batch.xt = xt
            batch.yt = yt

            # Get appropriate forward wrapper for this model and batch
            forward_wrapper = self._get_forward_wrapper(model, batch)

            # Create batch objects for forward pass
            eval_batch = copy.deepcopy(batch)  # For actual evaluation
            plot_batch = copy.deepcopy(batch)  # For plotting
            plot_batch.xt = x_plot

            # Compute model predictions
            with torch.no_grad():
                if forward_wrapper:
                    # Use the forward wrapper if provided
                    model_output = forward_wrapper(model, eval_batch, **kwargs)
                    model_output_plot = forward_wrapper(model, plot_batch, **kwargs)
                else:
                    raise RuntimeError(
                        "No forward wrapper found for model's forward call."
                    )

            # Get appropriate metric wrapper for this model and batch
            metric_wrapper = self._get_metric_wrapper(model, batch)

            # Calculate metrics
            if metric_wrapper:
                # Use the metric wrapper if provided
                metrics = metric_wrapper(
                    self.metric_fn, model_output, batch, mode="eval"
                )
            else:
                raise RuntimeError("No metric wrapper found for metric's call.")

            model_loglik = metrics["loglik"]

            pred_dist_plot = model_output_plot.likelihood

            # Common title for the figure
            # fig.suptitle(f"Traffic Flow Prediction: $N = {xc.shape[1]}$, LogP = {model_loglik:.3f}", fontsize=20)

            # Legend elements
            legend_handles = []
            legend_labels = []

            # Plot dense window if in dense mode
            if (
                self.plot_mode == "dense"
                and hasattr(batch, "x_dense")
                and hasattr(batch, "y_dense")
            ):
                window_ts = self._plot_dense_window(
                    ax,
                    batch.x_dense,
                    batch.y_dense,
                    color="r",
                    linewidth=0.7,
                    alpha=0.5,
                    label="Dense TS",
                )
                legend_handles.append(window_ts)
                legend_labels.append("Dense TS")

            # Plot context points
            context_scatter = ax.scatter(
                xc[0, :, 0].detach().cpu(),
                yc[0, :, 0].detach().cpu(),
                c="k",
                s=10,
                zorder=20,
            )
            legend_handles.append(context_scatter)
            legend_labels.append("Context")

            # Plot target points
            target_scatter = ax.scatter(
                xt[0, :, 0].detach().cpu(),
                yt[0, :, 0].detach().cpu(),
                c="blue",
                s=1,
                zorder=15,
                alpha=0.4,
            )
            legend_handles.append(target_scatter)
            legend_labels.append("Target")

            # Plot model predictions and collect legend handles
            lines = self._plot_predictions(ax, x_plot, pred_dist_plot)

            legend_handles.append(lines[0])
            legend_labels.append("Model")

            # Set axis limits and labels
            plt.grid()
            ax.set_xlim(self.x_range_eval)
            ax.set_ylim(self.y_range)
            plt.xticks(fontsize=10)
            plt.yticks(fontsize=10)

            # Only show x-label for the bottom subplot
            # ax.set_xlabel("Time", fontsize=14)

            # Add a common legend at the bottom
            # fig.legend(
            #     legend_handles, legend_labels,
            #     loc='lower center',
            #     bbox_to_anchor=(0.5, 0.02),
            #     ncol=len(legend_handles),
            #     fontsize=self.legend_fontsize,
            #     frameon=True,
            #     fancybox=True,
            #     shadow=True
            # )

            # Adjust layout to make space for the legend
            plt.tight_layout(
                rect=[0, 0.08, 1, 0.96]
            )  # Leave space for title and legend

            # Handle figure output using base class method
            fname = fig_dir / f"{i:03d}"
            self._handle_figure_output(
                fig,
                fname,
                savefig=self.savefig,
                logging=self.logging,
                show_plots=self.show_plots,
            )

            plt.close()
