import warnings
from typing import Any, Dict, List, Optional, Type

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from autoencodix.base._base_autoencoder import BaseAutoencoder
from autoencodix.base._base_dataset import BaseDataset
from autoencodix.base._base_loss import BaseLoss
from autoencodix.configs.default_config import DefaultConfig
from autoencodix.trainers._general_trainer import GeneralTrainer
from autoencodix.utils._model_output import ModelOutput
from autoencodix.utils._result import Result


def resolve_metadata(metadata: Any) -> Optional[pd.DataFrame]:
    """Return a dataset's sample metadata as a DataFrame.

    Bulk pipelines store the annotation as ``{"paired": DataFrame}`` while
    single-cell pipelines store ``adata.obs`` directly, so both shapes occur.

    Args:
        metadata: A dataset's ``metadata`` attribute.

    Returns:
        The metadata as a DataFrame, or None if there is none.
    """
    if isinstance(metadata, pd.DataFrame):
        return metadata
    if isinstance(metadata, pd.Series):
        return metadata.to_frame()
    if isinstance(metadata, dict):
        paired = metadata.get("paired")
        if isinstance(paired, (pd.DataFrame, pd.Series)):
            return resolve_metadata(paired)
        for value in metadata.values():
            if isinstance(value, (pd.DataFrame, pd.Series)):
                return resolve_metadata(value)
    return None


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the plain module behind Lightning Fabric and compile wrappers.

    Args:
        model: A model that may be wrapped by ``Fabric`` or ``torch.compile``.

    Returns:
        The innermost module, so that Pertubix-specific methods can be called.
    """
    seen = 0
    while seen < 8:
        for attribute in ("_forward_module", "_orig_mod", "module"):
            candidate = getattr(model, attribute, None)
            if isinstance(candidate, nn.Module) and candidate is not model:
                model = candidate
                break
        else:
            return model
        seen += 1
    return model


class PertubixTrainer(GeneralTrainer):
    """Trainer implementing the alternating adversarial scheme of ``Pertubix``.

    Two things set it apart from :class:`GeneralTrainer`:

    1. The conditioning of a batch (the perturbation and covariate level of each
       cell) is read from the split's metadata and attached to the model and to
       the loss before every forward pass, through ``pertubix_forward_hook``.
    2. After each autoencoder update the adversarial discriminators are updated
       on the **detached** basal latent state with their own optimiser, through
       ``pertubix_adv_hook``. The autoencoder maximises the discriminators'
       loss (the term enters its objective with a negative sign) while the
       discriminators minimise it, which is the alternating scheme of CPA.

    Attributes:
        pert_levels: Ordered level vocabulary of the perturbation column.
        cov_levels: Ordered level vocabulary per covariate column.
    """

    def __init__(
        self,
        trainset: Optional[BaseDataset],
        validset: Optional[BaseDataset],
        result: Result,
        config: DefaultConfig,
        model_type: Type[BaseAutoencoder],
        loss_type: Type[BaseLoss],
        **kwargs,
    ):
        """Initialize the trainer and fix the level vocabularies.

        The level vocabularies are derived from the training (and validation)
        metadata before the model and the loss are built, because both need to
        know how many embedding rows and discriminator classes to create.

        Args:
            trainset: The dataset used for training.
            validset: The dataset used for validation, if provided.
            result: An object to store and manage training results.
            config: Configuration object; the Pertubix fields are read and, where
                empty, filled in place.
            model_type: The autoencoder model class to be trained.
            loss_type: The loss function class specific to the model.
            **kwargs: Additional keyword arguments passed to ``GeneralTrainer``.
        """
        self._adv_optimizer: Optional[torch.optim.Optimizer] = None
        self._batch_labels: Optional[Dict[str, Any]] = None
        self._predict_metadata: Optional[pd.DataFrame] = None
        self._fill_level_vocabularies(config, trainset, validset)
        self.pert_levels: List[str] = list(
            getattr(config, "perturbation_levels", None) or []
        )
        self.cov_levels: Dict[str, List[str]] = {
            key: list(values)
            for key, values in (getattr(config, "covariate_levels", None) or {}).items()
        }
        super().__init__(
            trainset=trainset,
            validset=validset,
            result=result,
            config=config,
            model_type=model_type,
            loss_type=loss_type,
            **kwargs,
        )

    # ------------------------------------------------------------- vocabulary
    @staticmethod
    def _collect_metadata(
        trainset: Optional[BaseDataset], validset: Optional[BaseDataset]
    ) -> Optional[pd.DataFrame]:
        """Concatenate the metadata of the training and validation splits.

        Args:
            trainset: Training dataset, or None.
            validset: Validation dataset, or None.

        Returns:
            The concatenated metadata, or None if neither split carries any.
        """
        frames = [
            resolve_metadata(getattr(dataset, "metadata", None))
            for dataset in (trainset, validset)
            if dataset is not None
        ]
        frames = [frame for frame in frames if isinstance(frame, pd.DataFrame)]
        if not frames:
            return None
        if len(frames) == 1:
            return frames[0]
        return pd.concat(frames, axis=0)

    def _fill_level_vocabularies(
        self,
        config: DefaultConfig,
        trainset: Optional[BaseDataset],
        validset: Optional[BaseDataset],
    ) -> None:
        """Fill ``perturbation_levels`` and ``covariate_levels`` from the data.

        Levels already present in the config are kept, so that a user can fix the
        embedding order across runs. The control level is always placed first in
        the perturbation vocabulary.

        Args:
            config: Configuration object, modified in place.
            trainset: Training dataset used to read the levels from.
            validset: Validation dataset used to read the levels from.

        Raises:
            ValueError: If a configured annotation column is missing from the
                metadata, or if the control level does not occur in the data.
        """
        pert_param = getattr(config, "perturbation_param", None)
        cov_params = list(getattr(config, "covariate_params", None) or [])
        if pert_param is None and not cov_params:
            return
        if config.perturbation_levels is not None and (
            not cov_params or config.covariate_levels is not None
        ):
            return

        metadata = self._collect_metadata(trainset, validset)
        if metadata is None:
            raise ValueError(
                "Pertubix needs sample metadata to derive the perturbation and "
                "covariate levels, but the datasets carry none. Provide the "
                "levels explicitly via config.perturbation_levels and "
                "config.covariate_levels."
            )

        if pert_param is not None and config.perturbation_levels is None:
            if pert_param not in metadata.columns:
                raise ValueError(
                    f"perturbation_param {pert_param!r} is not a column of the "
                    f"sample metadata. Available columns: "
                    f"{list(metadata.columns)[:20]}"
                )
            levels = sorted(
                str(level) for level in pd.unique(metadata[pert_param].dropna())
            )
            control = getattr(config, "control_level", None)
            if control is not None:
                if control not in levels:
                    raise ValueError(
                        f"control_level {control!r} does not occur in column "
                        f"{pert_param!r}. Observed levels: {levels}"
                    )
                levels = [control] + [level for level in levels if level != control]
            config.perturbation_levels = levels

        if cov_params and config.covariate_levels is None:
            cov_levels: Dict[str, List[str]] = {}
            for column in cov_params:
                if column not in metadata.columns:
                    raise ValueError(
                        f"covariate_params entry {column!r} is not a column of "
                        f"the sample metadata. Available columns: "
                        f"{list(metadata.columns)[:20]}"
                    )
                cov_levels[column] = sorted(
                    str(level) for level in pd.unique(metadata[column].dropna())
                )
            config.covariate_levels = cov_levels

    # ----------------------------------------------------------------- setup
    def setup_trainer(self, old_model=None):
        """Set up the model and loss, then the separate adversarial optimiser.

        Args:
            old_model: Previously trained model to reuse; see ``BaseTrainer``.
        """
        super().setup_trainer(old_model=old_model)
        self._setup_adversaries()

    def _setup_adversaries(self) -> None:
        """Rebuild the discriminators, move them to the device, give them an optimiser.

        The rebuild is not redundant. ``BaseTrainer.setup_trainer`` constructs
        the loss *before* it seeds the random number generators, so the
        discriminators created in ``PertubixLoss.__init__`` carry weights drawn
        from an unseeded generator and differ from process to process. Building
        them again here - after ``super().setup_trainer()`` has seeded
        everything and built the autoencoder - makes a Pertubix run
        reproducible, which it measurably is not otherwise.
        """
        self._adv_optimizer = None
        if not getattr(self._loss_fn, "adv_enabled", False):
            return
        if hasattr(self._loss_fn, "build_discriminators"):
            self._loss_fn.build_discriminators()
        self._loss_fn = self._fabric.to_device(self._loss_fn)
        parameters = list(self._loss_fn.discriminator_parameters())
        if not parameters:
            return
        self._adv_optimizer = torch.optim.AdamW(
            params=parameters,
            lr=self._config.adv_learning_rate,
            weight_decay=self._config.adv_weight_decay,
        )

    # ----------------------------------------------------------- conditioning
    def _metadata_for(self, dataset_type: str) -> Optional[pd.DataFrame]:
        """Return the metadata of one split.

        Args:
            dataset_type: "train", "valid" or "test".

        Returns:
            The split's metadata, or None if it is not available.
        """
        if dataset_type == "train":
            return resolve_metadata(getattr(self._trainset, "metadata", None))
        if dataset_type == "valid":
            return resolve_metadata(getattr(self._validset, "metadata", None))
        return resolve_metadata(self._predict_metadata)

    def _encode_column(
        self,
        metadata: pd.DataFrame,
        sample_ids: Any,
        column: str,
        levels: List[str],
    ) -> torch.Tensor:
        """Map a metadata column of one batch to level indices.

        Args:
            metadata: Metadata of the split, indexed by sample id.
            sample_ids: Sample identifiers of the batch.
            column: Metadata column to encode.
            levels: Ordered level vocabulary.

        Returns:
            A long tensor of shape (batch_size,) with the index of each cell's
            level.

        Raises:
            ValueError: If the batch holds a level outside the vocabulary.
        """
        values = metadata.loc[list(sample_ids), column].astype(str).to_numpy()
        lookup = {level: index for index, level in enumerate(levels)}
        unknown = sorted(set(values) - set(lookup))
        if unknown:
            raise ValueError(
                f"Column {column!r} holds level(s) {unknown} that are not in the "
                f"level vocabulary {levels} fixed at the start of training. Set "
                "config.perturbation_levels / config.covariate_levels explicitly "
                "to cover every level that can occur."
            )
        indices = np.array([lookup[value] for value in values], dtype=np.int64)
        return torch.as_tensor(indices, device=self.device)

    def _batch_conditioning(
        self, sample_ids: Any, dataset_type: str
    ) -> Optional[Dict[str, Any]]:
        """Build the conditioning of one batch from the split's metadata.

        Args:
            sample_ids: Sample identifiers of the batch.
            dataset_type: "train", "valid" or "test".

        Returns:
            ``{"pert": LongTensor | None, "cov": {name: LongTensor},
            "dose": FloatTensor | None}``, or None if no metadata is available.
        """
        metadata = self._metadata_for(dataset_type)
        if metadata is None or not isinstance(metadata, pd.DataFrame):
            return None
        if isinstance(sample_ids, torch.Tensor):
            sample_ids = sample_ids.cpu().numpy().tolist()

        pert_param = getattr(self._config, "perturbation_param", None)
        pert_index = None
        if pert_param is not None and self.pert_levels:
            pert_index = self._encode_column(
                metadata, sample_ids, pert_param, self.pert_levels
            )

        cov_index: Dict[str, torch.Tensor] = {}
        for column, levels in self.cov_levels.items():
            cov_index[column] = self._encode_column(
                metadata, sample_ids, column, levels
            )

        dose = None
        dose_param = getattr(self._config, "dose_param", None)
        if dose_param is not None:
            if dose_param not in metadata.columns:
                raise ValueError(
                    f"dose_param {dose_param!r} is not a column of the sample "
                    "metadata."
                )
            values = (
                metadata.loc[list(sample_ids), dose_param].to_numpy().astype(np.float32)
            )
            dose = torch.as_tensor(values, device=self.device)

        return {"pert": pert_index, "cov": cov_index, "dose": dose}

    # ------------------------------------------------------------------ hooks
    def pertubix_forward_hook(
        self,
        model: nn.Module,
        x: torch.Tensor,
        sample_ids: Any,
        dataset_type: str,
    ) -> ModelOutput:
        """Attach the batch's conditioning, then run the model's forward pass.

        Args:
            model: The model to run, possibly wrapped by Fabric.
            x: The input batch.
            sample_ids: Sample identifiers of the batch.
            dataset_type: "train", "valid" or "test".

        Returns:
            The model output.
        """
        labels = self._batch_conditioning(sample_ids, dataset_type)
        self._batch_labels = labels
        inner = unwrap_model(model)
        if hasattr(inner, "set_conditioning"):
            if labels is None:
                inner.clear_conditioning()
            else:
                inner.set_conditioning(
                    pert_index=labels["pert"],
                    cov_index=labels["cov"],
                    dose=labels["dose"],
                )
        if hasattr(self._loss_fn, "set_batch_labels"):
            self._loss_fn.set_batch_labels(labels)
            # The loss owns the discriminators, so it follows the model's mode.
            self._loss_fn.train(dataset_type == "train")
        return model(x)

    def pertubix_adv_hook(
        self, model_output: ModelOutput, sample_ids: Any, epoch: int
    ) -> None:
        """Update the adversarial discriminators on the detached basal latent.

        Args:
            model_output: Output of the autoencoder forward pass of this batch.
            sample_ids: Sample identifiers of the batch (unused; the labels of
                this batch were stored by ``pertubix_forward_hook``).
            epoch: Current training epoch.
        """
        if (
            getattr(self, "_adv_optimizer", None) is None
            or getattr(self, "_batch_labels", None) is None
        ):
            return
        info = model_output.additional_info or {}
        z_basal = info.get("z_basal")
        if z_basal is None:
            return
        z_basal = z_basal.detach().requires_grad_(True)
        self._adv_optimizer.zero_grad()
        objective, _ = self._loss_fn.adversarial_objective(z_basal, self._batch_labels)
        self._fabric.backward(objective)
        self._adv_optimizer.step()

    def purge(self) -> None:
        """Drop the trainer's large or unpicklable attributes.

        In addition to what ``GeneralTrainer`` purges, the separate adversarial
        optimiser is removed: like the autoencoder's optimiser it cannot be
        pickled, and it is rebuilt by ``setup_trainer``.
        """
        for attribute in ("_adv_optimizer", "_batch_labels"):
            if getattr(self, attribute, None) is not None:
                setattr(self, attribute, None)
        super().purge()

    # ---------------------------------------------------------------- predict
    def predict(
        self, data: BaseDataset, model: Optional[torch.nn.Module] = None, **kwargs
    ) -> Result:
        """Run inference, keeping the prediction split's metadata available.

        Args:
            data: Dataset to predict on.
            model: Trained model to use; defaults to the trainer's own model.
            **kwargs: Additional keyword arguments for ``GeneralTrainer.predict``.

        Returns:
            The ``Result`` object updated with latent spaces and reconstructions.
        """
        self._predict_metadata = getattr(data, "metadata", None)
        if self._predict_metadata is None and getattr(
            self._config, "perturbation_param", None
        ):
            warnings.warn(
                "The prediction data carry no metadata, so Pertubix cannot "
                "compose the latent space; the reported latent space is the "
                "basal latent space."
            )
        return super().predict(data=data, model=model, **kwargs)
