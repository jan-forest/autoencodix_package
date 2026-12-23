from typing import Any, Dict, List, Optional, Tuple, Type, Union

import numpy as np
import pandas as pd
import torch

from autoencodix.base._base_autoencoder import BaseAutoencoder
from autoencodix.base._base_dataset import BaseDataset
from autoencodix.base._base_evaluator import BaseEvaluator
from autoencodix.base._base_loss import BaseLoss
from autoencodix.base._base_pipeline import BasePipeline
from autoencodix.base._base_preprocessor import BasePreprocessor
from autoencodix.base._base_trainer import BaseTrainer
from autoencodix.base._base_visualizer import BaseVisualizer
from autoencodix.configs.default_config import DefaultConfig
from autoencodix.configs.pertubix_config import PertubixConfig
from autoencodix.data._datasetcontainer import DatasetContainer
from autoencodix.data._datasplitter import DataSplitter
from autoencodix.data._numeric_dataset import NumericDataset
from autoencodix.data.datapackage import DataPackage
from autoencodix.data.general_preprocessor import GeneralPreprocessor
from autoencodix.evaluate._general_evaluator import GeneralEvaluator
from autoencodix.losses.pertubix_loss import PertubixLoss
from autoencodix.modeling._pertubix_architecture import PertubixArchitecture
from autoencodix.trainers._pertubix_trainer import (
    PertubixTrainer,
    resolve_metadata,
    unwrap_model,
)
from autoencodix.utils._result import Result
from autoencodix.visualize._pertubix_visualizer import PertubixVisualizer


class Pertubix(BasePipeline):
    """Compositional perturbation autoencoder (CPA) as an AUTOENCODIX pipeline.

    ``Pertubix`` re-implements the four conceptual elements of the Compositional
    Perturbation Autoencoder (Lotfollahi et al., *Mol Syst Biol* 2023,
    https://doi.org/10.15252/msb.202211517) on top of the ``Varix`` VAE:

    1. an encoder producing a **basal** latent state, trained to carry neither
       perturbation nor covariate information;
    2. **additive embeddings**, one per perturbation level and one per covariate
       level, added to the basal state to form the composed latent state;
    3. **adversarial discriminators** on the basal state, trained in an
       alternating scheme against the autoencoder;
    4. **counterfactual decoding**: swap the perturbation embedding and decode.

    Inherits preprocess, fit, predict, evaluate and visualize from
    ``BasePipeline``; see the parent class for the full list of attributes and
    methods. On top of them it offers :meth:`get_latent_space`,
    :meth:`counterfactual` and :meth:`perturbation_embeddings`.

    Additional Attributes:
        _default_config: Is set to PertubixConfig here.
    """

    def __init__(
        self,
        data: Optional[Union[DataPackage, DatasetContainer]] = None,
        trainer_type: Type[BaseTrainer] = PertubixTrainer,
        dataset_type: Type[BaseDataset] = NumericDataset,
        model_type: Type[BaseAutoencoder] = PertubixArchitecture,
        loss_type: Type[BaseLoss] = PertubixLoss,
        preprocessor_type: Type[BasePreprocessor] = GeneralPreprocessor,
        visualizer: Type[BaseVisualizer] = PertubixVisualizer,
        evaluator: Optional[Type[BaseEvaluator]] = GeneralEvaluator,
        result: Optional[Result] = None,
        datasplitter_type: Type[DataSplitter] = DataSplitter,
        custom_splits: Optional[Dict[str, np.ndarray]] = None,
        ontologies: Optional[Union[List, Dict]] = None,
        config: Optional[DefaultConfig] = None,
    ) -> None:
        """Initialize the Pertubix pipeline with customizable components.

        Some components are passed as types rather than instances because they
        require data that is only available after preprocessing.

        See parent class for full list of Args.
        """
        self._default_config = PertubixConfig.model_construct()

        super().__init__(
            data=data,
            dataset_type=dataset_type,
            trainer_type=trainer_type,
            model_type=model_type,
            loss_type=loss_type,
            preprocessor_type=preprocessor_type,
            visualizer=visualizer,
            evaluator=evaluator,
            result=result,
            datasplitter_type=datasplitter_type,
            config=config,
            custom_split=custom_splits,
            ontologies=ontologies,
        )

    # ------------------------------------------------------------- internals
    def _require_model(self) -> PertubixArchitecture:
        """Return the trained architecture.

        Returns:
            The trained ``PertubixArchitecture``.

        Raises:
            ValueError: If no model has been trained yet.
        """
        if self.result.model is None:
            raise ValueError(
                "No model trained yet; call fit() or run() before asking for "
                "latent spaces or counterfactuals."
            )
        return unwrap_model(self.result.model)

    def _get_split_dataset(self, split: str) -> BaseDataset:
        """Return the dataset of one split.

        Args:
            split: "train", "valid" or "test".

        Returns:
            The dataset of that split.

        Raises:
            ValueError: If the split is unknown or not available.
        """
        if split not in ("train", "valid", "test"):
            raise ValueError(
                f"split must be 'train', 'valid' or 'test', got {split!r}."
            )
        containers = [self.result.new_datasets, self._datasets, self.result.datasets]
        for container in containers:
            dataset = getattr(container, split, None) if container else None
            if dataset is not None:
                return dataset
        raise ValueError(
            f"No {split} dataset available. Run preprocess() first, or keep the "
            "datasets by saving with save_all=True."
        )

    @staticmethod
    def _dense_batches(dataset: BaseDataset, batch_size: int):
        """Yield dense feature batches and their sample ids.

        Args:
            dataset: Dataset to iterate.
            batch_size: Number of samples per batch.

        Yields:
            Tuples of a dense float tensor and the batch's sample ids.
        """
        sample_ids = list(dataset.sample_ids)
        for start in range(0, len(sample_ids), batch_size):
            stop = min(start + batch_size, len(sample_ids))
            rows = [dataset[index][1] for index in range(start, stop)]
            yield torch.stack(rows), sample_ids[start:stop]

    def _conditioning_for(
        self,
        dataset: BaseDataset,
        sample_ids: List[Any],
        device: torch.device,
        perturbation: Optional[str] = None,
    ) -> Tuple[Optional[torch.Tensor], Dict[str, torch.Tensor], Optional[torch.Tensor]]:
        """Encode the conditioning of a batch, optionally overriding the perturbation.

        Args:
            dataset: Dataset the batch comes from, used for its metadata.
            sample_ids: Sample identifiers of the batch.
            device: Device the index tensors are placed on.
            perturbation: Perturbation level to use for every cell instead of the
                observed one; None keeps the observed level.

        Returns:
            Tuple of the perturbation indices, the covariate indices per column
            and the dose.

        Raises:
            ValueError: If ``perturbation`` is not a known level, or if the
                metadata is missing.
        """
        model = self._require_model()
        metadata = resolve_metadata(getattr(dataset, "metadata", None))
        if metadata is None:
            raise ValueError(
                "The dataset carries no metadata, so the perturbation and "
                "covariate levels of its cells are unknown."
            )
        pert_index = None
        if model.pert_levels:
            if perturbation is not None:
                if perturbation not in model.pert_levels:
                    raise ValueError(
                        f"perturbation {perturbation!r} is not a known level. "
                        f"Known levels: {model.pert_levels}"
                    )
                pert_index = torch.full(
                    (len(sample_ids),),
                    model.pert_levels.index(perturbation),
                    dtype=torch.long,
                    device=device,
                )
            else:
                column = self.config.perturbation_param
                values = metadata.loc[sample_ids, column].astype(str).to_numpy()
                lookup = {level: index for index, level in enumerate(model.pert_levels)}
                pert_index = torch.as_tensor(
                    np.array([lookup[value] for value in values], dtype=np.int64),
                    device=device,
                )

        cov_index: Dict[str, torch.Tensor] = {}
        for column, levels in model.cov_levels.items():
            values = metadata.loc[sample_ids, column].astype(str).to_numpy()
            lookup = {level: index for index, level in enumerate(levels)}
            cov_index[column] = torch.as_tensor(
                np.array([lookup[value] for value in values], dtype=np.int64),
                device=device,
            )

        dose = None
        dose_param = getattr(self.config, "dose_param", None)
        if dose_param is not None:
            values = metadata.loc[sample_ids, dose_param].to_numpy().astype(np.float32)
            dose = torch.as_tensor(values, device=device)
        return pert_index, cov_index, dose

    # ----------------------------------------------------------- public API
    def get_latent_space(
        self, kind: str = "composed", split: str = "test", use_mean: bool = True
    ) -> pd.DataFrame:
        """Return the basal or the composed latent space of one split.

        The **basal** latent space is the encoder output alone; the **composed**
        latent space adds the perturbation and covariate embeddings. Comparing
        the two is the visual and quantitative form of the disentanglement claim:
        the perturbation should be invisible in the basal space and visible in
        the composed space.

        Args:
            kind: "basal" or "composed".
            split: "train", "valid" or "test".
            use_mean: Use the posterior mean rather than a sample from it. The
                ``Varix`` encoder clamps ``logvar`` from below, so a sampled
                latent always carries noise of unit scale; the mean is the
                deterministic summary used for the probes and the plots.

        Returns:
            DataFrame of shape (n_samples, latent_dim) indexed by sample id.

        Raises:
            ValueError: If ``kind`` is unknown or no model has been trained.
        """
        if kind not in ("basal", "composed"):
            raise ValueError(f"kind must be 'basal' or 'composed', got {kind!r}.")
        model = self._require_model()
        dataset = self._get_split_dataset(split)
        device = next(model.parameters()).device
        model.eval()

        latents = []
        index: List[Any] = []
        with torch.no_grad():
            for features, sample_ids in self._dense_batches(
                dataset, self.config.batch_size
            ):
                features = features.to(
                    device=device, dtype=next(model.parameters()).dtype
                )
                z_basal = model.get_basal_latent(features, use_mean=use_mean)
                if kind == "composed":
                    pert_index, cov_index, dose = self._conditioning_for(
                        dataset, sample_ids, device
                    )
                    model.set_conditioning(
                        pert_index=pert_index, cov_index=cov_index, dose=dose
                    )
                    z_pert, z_cov, _ = model._compose(z_basal)
                    latents.append((z_basal + z_pert + z_cov).cpu().numpy())
                else:
                    latents.append(z_basal.cpu().numpy())
                index.extend(sample_ids)
        model.clear_conditioning()
        return pd.DataFrame(
            np.concatenate(latents, axis=0),
            index=index,
            columns=[f"L{i}" for i in range(self.config.latent_dim)],
        )

    @staticmethod
    def _split_names(split: str) -> List[str]:
        """Expand a split argument into the splits to concatenate.

        Args:
            split: "train", "valid", "test", or "all" for every cell.

        Returns:
            The split names in a fixed order.
        """
        if split == "all":
            return ["train", "valid", "test"]
        return [split]

    def latent_components(
        self, split: str = "test", use_mean: bool = True
    ) -> Dict[str, pd.DataFrame]:
        """Return the additive parts the composed latent space is built from.

        The model composes ``z_total = z_basal + V_pert + sum_j V_cov_j``. This
        returns, in plotting order, the basal state, the basal state plus each
        single embedding, and the total:

        ``{"z basal": ..., "z basal + <perturbation>": ...,
        "z basal + <covariate>": ..., "z total": ...}``

        Each middle entry isolates one embedding's effect: it replicates the
        basal cloud once per level of that factor and shifts the copies apart.
        The embeddings alone are available from
        :meth:`perturbation_embeddings` and :meth:`covariate_embeddings`.

        Args:
            split: "train", "valid", "test", or "all" for every cell.
            use_mean: Use the posterior mean rather than a sample from it; see
                :meth:`get_latent_space`.

        Returns:
            Ordered dictionary of DataFrames of shape (n_samples, latent_dim),
            all sharing the same sample-id index.

        Raises:
            ValueError: If the split is unknown or no model has been trained.
        """
        model = self._require_model()
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        model.eval()

        basal_chunks: List[np.ndarray] = []
        pert_chunks: List[np.ndarray] = []
        cov_chunks: Dict[str, List[np.ndarray]] = {
            column: [] for column in (model.cov_levels or {})
        }
        index: List[Any] = []

        with torch.no_grad():
            for name in self._split_names(split):
                dataset = self._get_split_dataset(name)
                for features, sample_ids in self._dense_batches(
                    dataset, self.config.batch_size
                ):
                    features = features.to(device=device, dtype=dtype)
                    basal_chunks.append(
                        model.get_basal_latent(features, use_mean=use_mean)
                        .cpu()
                        .numpy()
                    )
                    index.extend(sample_ids)
                    pert_index, cov_index, _ = self._conditioning_for(
                        dataset, sample_ids, device
                    )
                    if pert_index is not None and model.pert_embedding is not None:
                        table = model.effective_pert_embedding()
                        pert_chunks.append(table[pert_index].cpu().numpy())
                    for column, indices in (cov_index or {}).items():
                        table = model.cov_embeddings[column]
                        cov_chunks[column].append(table[indices].cpu().numpy())

        columns = [f"L{i}" for i in range(self.config.latent_dim)]

        def _frame(values: np.ndarray) -> pd.DataFrame:
            return pd.DataFrame(values, index=index, columns=columns)

        basal = np.concatenate(basal_chunks, axis=0)
        components: Dict[str, pd.DataFrame] = {"z basal": _frame(basal)}
        total = basal.copy()
        if pert_chunks:
            contribution = np.concatenate(pert_chunks, axis=0)
            components[f"z basal + {self.config.perturbation_param}"] = _frame(
                basal + contribution
            )
            total = total + contribution
        for column, chunks in cov_chunks.items():
            if not chunks:
                continue
            contribution = np.concatenate(chunks, axis=0)
            components[f"z basal + {column}"] = _frame(basal + contribution)
            total = total + contribution
        components["z total"] = _frame(total)
        return components

    def annotations(
        self, split: str = "test", columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Return the metadata of one or more splits.

        Args:
            split: "train", "valid", "test", or "all" for every cell.
            columns: Columns to keep; None keeps the perturbation and the
                covariates, which is what the latent space plots colour by.

        Returns:
            DataFrame indexed by sample id.

        Raises:
            ValueError: If a dataset carries no metadata, or a column is absent.
        """
        frames = []
        for name in self._split_names(split):
            dataset = self._get_split_dataset(name)
            metadata = resolve_metadata(getattr(dataset, "metadata", None))
            if metadata is None:
                raise ValueError(
                    f"The {name} dataset carries no metadata, so its cells have "
                    "no annotations to return."
                )
            frames.append(metadata.loc[list(dataset.sample_ids)])
        table = pd.concat(frames)
        if columns is None:
            columns = [self.config.perturbation_param] + list(
                self.config.covariate_params or []
            )
        missing = [column for column in columns if column not in table.columns]
        if missing:
            raise ValueError(
                f"Columns {missing} are not in the metadata. Available: "
                f"{list(table.columns)}"
            )
        return table[columns]

    def show_latent_components(
        self,
        split: str = "test",
        color_by: Optional[List[str]] = None,
        use_mean: bool = True,
        max_levels: int = 12,
        point_size: float = 4.0,
        seed: Optional[int] = 7,
    ):
        """Plot one UMAP panel per additive latent component.

        Convenience wrapper that gathers :meth:`latent_components` and
        :meth:`annotations` and hands them to
        :meth:`autoencodix.visualize.PertubixVisualizer.show_latent_components`.

        Args:
            split: "train", "valid", "test", or "all" for every cell.
            color_by: Metadata columns to use as the figure's rows; None uses
                the perturbation and the covariates.
            use_mean: Use the posterior mean rather than a sample from it.
            max_levels: Annotation columns with more levels than this are
                dropped as colourings.
            point_size: Scatter marker size.
            seed: UMAP random state, so the figure is reproducible.

        Returns:
            The created matplotlib figure, also stored in the visualizer's
            ``plots["Latent-Components"]``.
        """
        components = self.latent_components(split=split, use_mean=use_mean)
        labels = self.annotations(split=split, columns=color_by)
        labels = labels.reindex(next(iter(components.values())).index)
        return self.visualizer.show_latent_components(
            components=components,
            labels=labels,
            max_levels=max_levels,
            point_size=point_size,
            seed=seed,
        )

    def counterfactual(
        self,
        target_perturbation: str,
        split: str = "test",
        source_perturbation: Optional[str] = None,
        use_mean: bool = True,
    ) -> Dict[str, pd.DataFrame]:
        """Predict what the cells would look like under another perturbation.

        The basal latent state is taken from the observed cells and recomposed
        with the embedding of ``target_perturbation``, keeping each cell's
        covariates; the recomposed latent state is then decoded. This is CPA's
        counterfactual prediction.

        Args:
            target_perturbation: Perturbation level to decode the cells under.
            split: Split whose cells are used as the starting point.
            source_perturbation: If given, only cells observed under this level
                are used; typically the control level.
            use_mean: Start from the posterior mean rather than a sample, which
                makes the prediction deterministic.

        Returns:
            Dict with "observed" (the reconstruction under the observed
            perturbation), "counterfactual" (the reconstruction under
            ``target_perturbation``), "shift" (counterfactual minus observed) and
            "latent" (the counterfactual composed latent state), all as
            DataFrames indexed by sample id.

        Raises:
            ValueError: If no model has been trained, the level is unknown, or
                ``source_perturbation`` selects no cells.
        """
        model = self._require_model()
        dataset = self._get_split_dataset(split)
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        model.eval()

        keep: Optional[set] = None
        if source_perturbation is not None:
            metadata = resolve_metadata(getattr(dataset, "metadata", None))
            column = self.config.perturbation_param
            mask = metadata[column].astype(str) == source_perturbation
            keep = set(metadata.index[mask])
            if not keep:
                raise ValueError(
                    f"No cell in the {split} split carries perturbation "
                    f"{source_perturbation!r}."
                )

        observed, counterfactual, latent = [], [], []
        index: List[Any] = []
        with torch.no_grad():
            for features, sample_ids in self._dense_batches(
                dataset, self.config.batch_size
            ):
                if keep is not None:
                    selected = [
                        position
                        for position, sample_id in enumerate(sample_ids)
                        if sample_id in keep
                    ]
                    if not selected:
                        continue
                    features = features[selected]
                    sample_ids = [sample_ids[position] for position in selected]
                features = features.to(device=device, dtype=dtype)

                pert_index, cov_index, dose = self._conditioning_for(
                    dataset, sample_ids, device
                )
                recon_observed, _ = model.counterfactual(
                    features,
                    pert_index=pert_index,
                    cov_index=cov_index,
                    dose=dose,
                    use_mean=use_mean,
                )
                observed.append(recon_observed.cpu().numpy())

                target_index, cov_index, dose = self._conditioning_for(
                    dataset, sample_ids, device, perturbation=target_perturbation
                )
                recon_cf, z_cf = model.counterfactual(
                    features,
                    pert_index=target_index,
                    cov_index=cov_index,
                    dose=dose,
                    use_mean=use_mean,
                )
                counterfactual.append(recon_cf.cpu().numpy())
                latent.append(z_cf.cpu().numpy())
                index.extend(sample_ids)
        model.clear_conditioning()

        features_ids = list(dataset.feature_ids)
        observed_df = pd.DataFrame(
            np.concatenate(observed, axis=0), index=index, columns=features_ids
        )
        counterfactual_df = pd.DataFrame(
            np.concatenate(counterfactual, axis=0), index=index, columns=features_ids
        )
        return {
            "observed": observed_df,
            "counterfactual": counterfactual_df,
            "shift": counterfactual_df - observed_df,
            "latent": pd.DataFrame(
                np.concatenate(latent, axis=0),
                index=index,
                columns=[f"L{i}" for i in range(self.config.latent_dim)],
            ),
        }

    def perturbation_embeddings(self) -> pd.DataFrame:
        """Return the learned perturbation embeddings, control row included.

        Returns:
            DataFrame of shape (n_perturbation_levels, latent_dim), indexed by
            level. The control level's row is exactly zero.

        Raises:
            ValueError: If the model carries no perturbation embedding.
        """
        model = self._require_model()
        weight = model.effective_pert_embedding()
        if weight is None:
            raise ValueError(
                "This Pertubix model has no perturbation embedding "
                "(use_perturbation_embedding=False)."
            )
        return pd.DataFrame(
            weight.detach().cpu().numpy(),
            index=model.pert_levels,
            columns=[f"L{i}" for i in range(self.config.latent_dim)],
        )

    def covariate_embeddings(self) -> Dict[str, pd.DataFrame]:
        """Return the learned covariate embeddings per covariate column.

        Returns:
            Dict mapping each covariate column to a DataFrame of shape
            (n_levels, latent_dim), indexed by level.
        """
        model = self._require_model()
        return {
            column: pd.DataFrame(
                weight.detach().cpu().numpy(),
                index=model.cov_levels[column],
                columns=[f"L{i}" for i in range(self.config.latent_dim)],
            )
            for column, weight in model.cov_embeddings.items()
        }
