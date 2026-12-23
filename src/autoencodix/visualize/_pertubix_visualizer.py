from typing import Optional, Sequence, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA  # type: ignore

from autoencodix.visualize._general_visualizer import GeneralVisualizer


class PertubixVisualizer(GeneralVisualizer):
    """Visualizer for ``Pertubix``, adding the disentanglement plots.

    Inherits every plot of :class:`GeneralVisualizer` and adds
    :meth:`show_basal_vs_composed`, the side-by-side view of the basal and the
    composed latent space coloured by the perturbation, and
    :meth:`show_counterfactual_shift`.

    Attributes:
        plots: Dictionary of generated figures, keyed by plot name.
    """

    def __init__(self):
        """Initialize the visualizer with an empty plot registry."""
        super().__init__()

    def __setitem__(self, key, elem):
        """Store a figure under ``key``."""
        self.plots[key] = elem

    @staticmethod
    def _make_loss_plot(
        df_plot: pd.DataFrame, plot_type: str
    ) -> matplotlib.figure.Figure:  # type: ignore
        """Plot the losses, showing the adversarial terms by magnitude.

        The adversarial terms enter the autoencoder objective with a negative
        sign, so their stored values are negative. For the relative (stacked)
        plot their magnitude is what matters, as for the class separation loss of
        ``Supervisix``.

        Args:
            df_plot: Long-format loss table with the columns "Loss Term",
                "Epoch", "Loss Value" and "Split".
            plot_type: "absolute" or "relative".

        Returns:
            The generated figure.
        """
        df_plot = df_plot.copy()
        mask = df_plot["Loss Term"].isin(["adv_pert_loss", "adv_cov_loss"])
        df_plot.loc[mask, "Loss Value"] = df_plot.loc[mask, "Loss Value"].abs()
        return GeneralVisualizer._make_loss_plot(df_plot, plot_type)

    @staticmethod
    def _to_2d(latent: pd.DataFrame, reducer: Optional[PCA] = None) -> np.ndarray:
        """Project a latent space to two dimensions.

        Args:
            latent: Latent space of shape (n_samples, latent_dim).
            reducer: Pre-fitted PCA to reuse; a new one is fitted if None.

        Returns:
            Array of shape (n_samples, 2).
        """
        values = latent.to_numpy()
        if values.shape[1] == 2:
            return values
        if reducer is None:
            reducer = PCA(n_components=2)
            return reducer.fit_transform(values)
        return reducer.transform(values)

    def show_basal_vs_composed(
        self,
        basal: pd.DataFrame,
        composed: pd.DataFrame,
        labels: pd.Series,
        label_name: str = "perturbation",
        figsize: Tuple[float, float] = (11.0, 4.5),
        point_size: float = 8.0,
        shared_projection: bool = False,
    ) -> matplotlib.figure.Figure:  # type: ignore
        """Plot the basal and the composed latent space side by side.

        This is the visual form of the disentanglement claim: coloured by the
        perturbation, the basal latent space should look mixed while the
        composed latent space should separate.

        Args:
            basal: Basal latent space, indexed by sample id.
            composed: Composed latent space, indexed by sample id.
            labels: Label per sample id used for colouring, e.g. the perturbation.
            label_name: Name shown in the legend and the titles.
            figsize: Figure size in inches.
            point_size: Scatter point size.
            shared_projection: If True, both panels use the PCA fitted on the
                composed latent space, so the two panels are directly
                comparable; if False, each panel gets its own projection.

        Returns:
            The created figure, also stored in ``plots["Basal-vs-Composed"]``.
        """
        shared = (
            PCA(n_components=2).fit(composed.to_numpy()) if shared_projection else None
        )
        panels = (("basal", basal), ("composed", composed))
        figure, axes = plt.subplots(1, 2, figsize=figsize)
        for axis, (name, latent) in zip(axes, panels):
            coordinates = self._to_2d(latent, reducer=shared)
            frame = pd.DataFrame(
                {
                    "dim 1": coordinates[:, 0],
                    "dim 2": coordinates[:, 1],
                    label_name: labels.reindex(latent.index).astype(str).to_numpy(),
                }
            )
            sns.scatterplot(
                data=frame,
                x="dim 1",
                y="dim 2",
                hue=label_name,
                s=point_size,
                linewidth=0,
                alpha=0.7,
                ax=axis,
            )
            axis.set_title(f"{name} latent space")
            axis.legend(title=label_name, fontsize="small", loc="best")
        figure.suptitle(f"Basal vs. composed latent space, coloured by {label_name}")
        figure.tight_layout()
        self.plots["Basal-vs-Composed"] = figure
        return figure

    def show_counterfactual_shift(
        self,
        shift: pd.DataFrame,
        top_n: int = 20,
        gene_names: Optional[Sequence[str]] = None,
        figsize: Tuple[float, float] = (9.0, 4.5),
    ) -> matplotlib.figure.Figure:  # type: ignore
        """Plot the genes that move most in a counterfactual prediction.

        Args:
            shift: Counterfactual minus observed reconstruction, of shape
                (n_cells, n_features).
            top_n: Number of features with the largest mean absolute shift to
                show.
            gene_names: Optional display names for the features, in the column
                order of ``shift``.
            figsize: Figure size in inches.

        Returns:
            The created figure, also stored in ``plots["Counterfactual-Shift"]``.
        """
        mean_shift = shift.mean(axis=0)
        if gene_names is not None:
            mean_shift.index = list(gene_names)
        order = mean_shift.abs().sort_values(ascending=False).index[:top_n]
        selected = mean_shift.loc[order].sort_values()

        figure, axis = plt.subplots(figsize=figsize)
        colors = ["tab:red" if value > 0 else "tab:blue" for value in selected]
        axis.barh(selected.index.astype(str), selected.to_numpy(), color=colors)
        axis.axvline(0.0, color="black", linewidth=0.8)
        axis.set_xlabel("mean counterfactual shift (scaled expression)")
        axis.set_title(f"Top {top_n} features moved by the counterfactual")
        figure.tight_layout()
        self.plots["Counterfactual-Shift"] = figure
        return figure
