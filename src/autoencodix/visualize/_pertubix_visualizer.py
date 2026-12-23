from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from umap import UMAP  # type: ignore

from autoencodix.visualize._general_visualizer import GeneralVisualizer


class PertubixVisualizer(GeneralVisualizer):
    """Visualizer for ``Pertubix``, adding the disentanglement plots.

    Inherits every plot of :class:`GeneralVisualizer` and adds
    :meth:`show_latent_components`, the panel-per-component view of the additive
    latent space, :meth:`show_basal_vs_composed`, its two-panel short form, and
    :meth:`show_counterfactual_shift`.

    Latent spaces are projected with UMAP, as everywhere else in the package.

    Attributes:
        plots: Dictionary of generated figures, keyed by plot name.
    """

    #: Neighbourhood size of the UMAP projections, capped at ``n_samples - 1``.
    UMAP_NEIGHBORS = 15
    #: Minimum distance of the UMAP projections.
    UMAP_MIN_DIST = 0.3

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

    @classmethod
    def _make_reducer(cls, n_samples: int, seed: Optional[int] = 7) -> UMAP:
        """Build the UMAP reducer used by every latent space plot here.

        Args:
            n_samples: Number of points to be projected. ``n_neighbors`` is
                capped below it, since UMAP rejects a neighbourhood that is not
                smaller than the sample.
            seed: Random state, so a figure is reproducible; None leaves UMAP
                free to parallelize.

        Returns:
            An unfitted ``UMAP`` instance.
        """
        neighbors = max(2, min(cls.UMAP_NEIGHBORS, n_samples - 1))
        return UMAP(
            n_components=2,
            n_neighbors=neighbors,
            min_dist=cls.UMAP_MIN_DIST,
            random_state=seed,
        )

    @classmethod
    def _to_2d(
        cls,
        latent: Union[pd.DataFrame, np.ndarray],
        reducer: Optional[UMAP] = None,
        seed: Optional[int] = 7,
    ) -> np.ndarray:
        """Project a latent space to two dimensions with UMAP.

        Args:
            latent: Latent space of shape (n_samples, latent_dim).
            reducer: Pre-fitted reducer to reuse; a new one is fitted if None.
            seed: Random state for a newly fitted reducer.

        Returns:
            Array of shape (n_samples, 2).
        """
        values = latent.to_numpy() if isinstance(latent, pd.DataFrame) else latent
        values = np.asarray(values)
        if values.shape[1] == 2:
            return values
        if reducer is None:
            reducer = cls._make_reducer(values.shape[0], seed)
            return np.asarray(reducer.fit_transform(values))
        return np.asarray(reducer.transform(values))

    def show_latent_components(
        self,
        components: Dict[str, Union[pd.DataFrame, np.ndarray]],
        labels: pd.DataFrame,
        max_levels: int = 12,
        point_size: float = 4.0,
        seed: Optional[int] = 7,
        panel_size: float = 2.6,
    ) -> matplotlib.figure.Figure:  # type: ignore
        """Plot one UMAP panel per additive latent component.

        The ``Pertubix`` latent space is a sum,
        ``z_total = z_basal + V_pert + sum_j V_cov_j``, so it can be taken apart:
        one panel for the basal state, one for the basal state plus each single
        embedding, and one for the total. Each middle panel isolates what one
        embedding does, namely replicate the basal cloud once per level of that
        factor and shift the copies apart.

        The embeddings are not plotted on their own. An embedding takes only as
        many distinct values as its factor has levels, so its projection would be
        a handful of points carrying nothing beyond the embedding table itself.

        Every panel is projected independently, so positions compare *within* a
        panel, not between panels. The rows re-colour the same projections.

        Args:
            components: Component matrices keyed by the panel title, in the
                order they should appear; see
                :meth:`autoencodix.Pertubix.latent_components`.
            labels: Per-sample annotations, one column per row of the figure,
                in the row order of the components.
            max_levels: Annotation columns with more levels than this are
                dropped - a 200-level cell type is not a colouring, it is a
                legend the size of the figure.
            point_size: Scatter marker size.
            seed: UMAP random state, so the figure is reproducible.
            panel_size: Edge length of one panel in inches.

        Returns:
            The created figure, also stored in ``plots["Latent-Components"]``.

        Raises:
            ValueError: If no component is given, or if every annotation column
                was dropped by ``max_levels``.
        """
        if not components:
            raise ValueError("components is empty; nothing to plot.")

        titles = list(components)
        rows: List[str] = []
        for column in labels.columns:
            n_levels = labels[column].astype(str).nunique()
            if n_levels > max_levels:
                continue
            rows.append(column)
        if not rows:
            raise ValueError(
                f"Every annotation column has more than {max_levels} levels, so "
                "there is nothing to colour by. Pass a column with fewer levels, "
                "or raise max_levels."
            )

        embeddings = {
            title: self._to_2d(components[title], seed=seed) for title in titles
        }

        n_rows, n_cols = len(rows), len(titles)
        figure, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(panel_size * n_cols + 3.2, panel_size * n_rows + 1.0),
            squeeze=False,
        )

        for row_index, column_name in enumerate(rows):
            values = labels[column_name].astype(str).to_numpy()
            categories = sorted(set(values.tolist()))
            palette = sns.color_palette("colorblind", len(categories))
            colours = dict(zip(categories, palette))
            for col_index, title in enumerate(titles):
                axis = axes[row_index][col_index]
                coordinates = embeddings[title]
                for category in categories:
                    mask = values == category
                    axis.scatter(
                        coordinates[mask, 0],
                        coordinates[mask, 1],
                        s=point_size,
                        color=colours[category],
                        linewidths=0,
                        alpha=0.75,
                        label=category if col_index == n_cols - 1 else None,
                    )
                axis.set_xticks([])
                axis.set_yticks([])
                for spine in axis.spines.values():
                    spine.set_color("#c8c8c8")
                if row_index == 0:
                    axis.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
                if col_index == 0:
                    axis.set_ylabel(
                        "coloured by\n{}".format(column_name),
                        fontsize=10.5,
                        labelpad=10,
                    )
                if col_index == n_cols - 1:
                    axis.legend(
                        loc="center left",
                        bbox_to_anchor=(1.03, 0.5),
                        fontsize=8.5,
                        frameon=False,
                        markerscale=2.6,
                        handletextpad=0.35,
                        labelspacing=0.5,
                    )

        figure.suptitle(
            "Pertubix latent decomposition: "
            "z total = z basal + each additive embedding",
            fontsize=13,
            fontweight="bold",
            y=0.998,
        )
        figure.text(
            0.44,
            0.012,
            "UMAP per panel, fitted independently - positions compare within a "
            "panel, not between panels. Each row re-colours the same projections.",
            ha="center",
            fontsize=9,
            color="#666666",
        )
        figure.tight_layout(rect=(0, 0.045, 0.88, 0.955))
        self.plots["Latent-Components"] = figure
        return figure

    def show_basal_vs_composed(
        self,
        basal: pd.DataFrame,
        composed: pd.DataFrame,
        labels: pd.Series,
        label_name: str = "perturbation",
        figsize: Tuple[float, float] = (11.0, 4.5),
        point_size: float = 8.0,
        shared_projection: bool = False,
        seed: Optional[int] = 7,
    ) -> matplotlib.figure.Figure:  # type: ignore
        """Plot the basal and the composed latent space side by side.

        This is the visual form of the disentanglement claim: coloured by the
        perturbation, the basal latent space should look mixed while the
        composed latent space should separate. For the full decomposition, one
        panel per embedding, use :meth:`show_latent_components`.

        Args:
            basal: Basal latent space, indexed by sample id.
            composed: Composed latent space, indexed by sample id.
            labels: Label per sample id used for colouring, e.g. the perturbation.
            label_name: Name shown in the legend and the titles.
            figsize: Figure size in inches.
            point_size: Scatter point size.
            shared_projection: If True, both panels use the UMAP fitted on the
                composed latent space, so the two panels are directly
                comparable; if False, each panel gets its own projection.
            seed: UMAP random state, so the figure is reproducible.

        Returns:
            The created figure, also stored in ``plots["Basal-vs-Composed"]``.
        """
        shared = None
        if shared_projection:
            shared = self._make_reducer(len(composed), seed).fit(composed.to_numpy())
        panels = (("basal", basal), ("composed", composed))
        figure, axes = plt.subplots(1, 2, figsize=figsize)
        for axis, (name, latent) in zip(axes, panels):
            coordinates = self._to_2d(latent, reducer=shared, seed=seed)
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
