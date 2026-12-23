import torch

import gc
import os
import numpy as np
from typing import Optional, Type, Union, Tuple, Any, Dict, List
from collections import defaultdict
from torch.utils.data import DataLoader
import warnings

from autoencodix.base._base_dataset import BaseDataset
from autoencodix.base._base_loss import BaseLoss
from autoencodix.base._base_autoencoder import BaseAutoencoder
from autoencodix.base._base_trainer import BaseTrainer
from autoencodix.utils._result import Result
from autoencodix.configs.default_config import DefaultConfig
from autoencodix.utils._model_output import ModelOutput


class GeneralTrainer(BaseTrainer):
    """Handles general training logic for autoencoder models.

    Attributes:
         _trainset: The dataset used for training.
         _validset: The dataset used for validation, if provided.
         _result: An object to store and manage training results.
         _config: Configuration object containing training hyperparameters and settings.
         _model_type: The autoencoder model class to be trained.
         _loss_fn: Instantiated loss function specific to the model.
         _trainloader: DataLoader for the training dataset.
         _validloader: DataLoader for the validation dataset, if provided.
         _model: The instantiated model architecture.
         _optimizer: The optimizer used for training.
         _fabric: Lightning Fabric wrapper for device and precision management.
         n_train: Number of training samples.
         n_valid: Number of validation samples.
         n_test: Number of test samples (set during prediction).
         n_features: Number of input features.
         latent_dim: Dimensionality of the latent space.
         device: Device on which the model is located.
         _n_cpus: Number of CPU cores available.
         _reconstruction_buffer: Buffer to store reconstructions during training/validation/testing.
         _latentspace_buffer: Buffer to store latent representations during training/validation/testing.
         _mu_buffer: Buffer to store latent means (for VAE) during training/validation
         _sigma_buffer: Buffer to store latent log-variances (for VAE) during training/validation/testing.
         _sample_ids_buffer: Buffer to store sample IDs during training/validation/testing.

    """

    def __init__(
        self,
        trainset: Optional[BaseDataset],
        validset: Optional[BaseDataset],
        result: Result,
        config: DefaultConfig,
        model_type: Type[BaseAutoencoder],
        loss_type: Type[BaseLoss],
        ontologies: Optional[Union[Tuple, List]] = None,
        **kwargs,
    ):
        """Initializes the GeneralTrainer.

        Args:
            trainset: The dataset used for training.
            validset: The dataset used for validation, if provided.
            result: An object to store and manage training results.
            config: Configuration object containing training hyperparameters and settings.
            model_type: The autoencoder model class to be trained.
            loss_type: The loss function class specific to the model.
            ontologies: Ontology information, if provided for Ontix.
            **kwargs: Additional keyword arguments passed to ``BaseTrainer``.
        """
        self._n_cpus = os.cpu_count()
        if self._n_cpus is None:
            self._n_cpus = 0

        super().__init__(
            trainset, validset, result, config, model_type, loss_type, ontologies
        )

        self.latent_dim = config.latent_dim
        if ontologies is not None:
            if not hasattr(self._model, "latent_dim"):
                raise ValueError(
                    "Model must have a 'latent_dim' attribute when ontologies are provided."
                )
            self.latent_dim = self._model.latent_dim

        # we will set this later, in the predict method
        self.n_test: Optional[int] = None
        self.n_train = len(trainset) if trainset else 0
        self.n_valid = len(validset) if validset else 0
        self.n_features = trainset.get_input_dim() if trainset else 0
        self.device = next(self._model.parameters()).device
        self._init_buffers()

    def _init_buffers(self, input_data: Optional[BaseDataset] = None) -> None:
        """Pre-allocate buffers for latent spaces, reconstructions, means and log-variances.

        Buffers are created per split; with ``save_memory`` only the test split is
        buffered, and with ``save_vram`` buffers live on the CPU instead of the GPU.

        Args:
            input_data: Dataset used to determine the number of features; the
                previously set ``n_features`` is kept if None.

        (LLM-generated docstring, pending human review.)
        """
        if input_data:
            self.n_features = input_data.get_input_dim()

        def make_tensor_buffer(size: int, dim: Union[int, Tuple[int, ...]]):
            if isinstance(dim, int):
                if self._config.save_vram:
                    return torch.zeros(
                        (size, dim), device="cpu"
                    )  # Move to CPU to avoid GPU OOM, but will be slower
                else:
                    return torch.zeros((size, dim), device=self.device)
            else:
                if self._config.save_vram:
                    return torch.zeros(
                        (size, *dim), device="cpu"
                    )  # Move to CPU to avoid GPU OOM, but will be slower
                else:
                    return torch.zeros((size, *dim), device=self.device)

        def make_numpy_buffer(size: int):
            return np.empty((size,), dtype=object)

        # Always create sample ID buffers
        self._sample_ids_buffer = {
            "train": make_numpy_buffer(self.n_train),
            "valid": make_numpy_buffer(self.n_valid) if self.n_valid else None,
            "test": make_numpy_buffer(self.n_test) if self.n_test else None,
        }

        splits = ["test"] if self._config.save_memory else ["train", "valid", "test"]

        def make_split_buffers(dim):
            return {
                split: (
                    make_tensor_buffer(getattr(self, f"n_{split}"), dim)
                    if getattr(self, f"n_{split}", 0) and (split in splits)
                    else None
                )
                for split in ["train", "valid", "test"]
            }

        self._latentspace_buffer = make_split_buffers(self.latent_dim)
        self._reconstruction_buffer = make_split_buffers(self.n_features)
        self._mu_buffer = make_split_buffers(self.latent_dim)
        self._sigma_buffer = make_split_buffers(self.latent_dim)

    def _ontix_hook(self):
        """Hook called after each optimizer step; no-op here, overridden by ``OntixTrainer``.

        (LLM-generated docstring, pending human review.)
        """
        pass

    def train(self, epochs_overwrite=None) -> Result:
        """Orchestrates training over multiple epochs, including training and validation phases.

        Args:
            epochs_overwrite: If provided, overrides the number of epochs specified in the config.
                This is only there so we can use the train method for pretraining.Any
        Returns:
            Result object containing training results and dynamics like latent spaces and reconstructions.
        """
        epochs = self._config.epochs
        if epochs_overwrite:
            epochs = epochs_overwrite
        with self._fabric.autocast():
            self._grad_clip_warning_sent = (
                False  # Reset the warning flag for gradient clipping
            )
            for epoch in range(epochs):
                self._init_buffers()
                should_checkpoint: bool = self._should_checkpoint(epoch)
                self._model.train()

                epoch_loss, epoch_sub_losses = self._train_epoch(
                    should_checkpoint=should_checkpoint, epoch=epoch
                )
                if not np.isfinite(epoch_loss) and not getattr(
                    self, "_nonfinite_loss_warning_sent", False
                ):
                    warnings.warn(
                        f"Training loss is not finite (NaN or Inf) in epoch {epoch}. "
                        "The model has diverged and its results are not usable. Try a "
                        "lower learning_rate, a different scaling or, if the config "
                        "offers it, clamp_logvar=True."
                    )
                    self._nonfinite_loss_warning_sent = True
                self._log_losses(
                    epoch=epoch,
                    split="train",
                    total_loss=epoch_loss,
                    sub_losses=epoch_sub_losses,
                    should_checkpoint=should_checkpoint,
                )

                if self._validset:
                    valid_loss, valid_sub_losses = self._validate_epoch(
                        should_checkpoint=should_checkpoint, epoch=epoch
                    )
                    self._log_losses(
                        epoch=epoch,
                        split="valid",
                        total_loss=valid_loss,
                        sub_losses=valid_sub_losses,
                        should_checkpoint=should_checkpoint,
                    )

                if should_checkpoint:
                    self._store_checkpoint(epoch)

        self._result.model = next(self._model.children())
        return self._result

    def maskix_hook(self, X: torch.Tensor):
        """Only active when override from MaskixTrainer is used"""
        return X

    def supervisix_capture_hook(
        self,
        model_output: ModelOutput,
        sample_ids: list[str],
        dataset_type: str,
        batch_class_means: dict[str, torch.Tensor],
    ):
        """Only active when override from SupervisixTrainer is used"""
        pass

    def supervisix_get_hook(self, dataset_type: str):
        """Only active when override from SupervisixTrainer is used"""
        pass

    def supervisix_update_hook(
        self, batch_class_means: dict[str, torch.Tensor], dataset_type: str
    ):
        """Only active when override from SupervisixTrainer is used"""
        pass

    def pertubix_forward_hook(
        self,
        model: torch.nn.Module,
        x: torch.Tensor,
        sample_ids: Any,
        dataset_type: str,
    ) -> ModelOutput:
        """Run the model's forward pass; plain ``model(x)`` unless overridden.

        Architectures whose forward pass needs per-sample conditioning that is
        not part of the input tensor (``Pertubix``: the perturbation and
        covariate level of each cell) override this to attach that conditioning
        before calling the model.

        Args:
            model: The model to run.
            x: The input batch.
            sample_ids: Sample identifiers of the batch.
            dataset_type: "train", "valid" or "test".

        Returns:
            The model output.
        """
        return model(x)

    def pertubix_adv_hook(
        self, model_output: ModelOutput, sample_ids: Any, epoch: int
    ) -> None:
        """Only active when override from PertubixTrainer is used"""
        pass

    def _train_epoch(
        self, should_checkpoint: bool, epoch: int
    ) -> Tuple[float, Dict[str, float]]:
        """Handles loss computation, backwards pass and checkpointing for one epoch.

        Args:
            should_checkpoint: Whether to checkpoint this epoch.
            epoch: The current epoch number.
        Returns:
            total_loss: The total loss for the epoch.
            sub_losses: A dictionary of sub-losses accumulated over the epoch.
        """
        total_loss = 0.0
        sub_losses: Dict[str, float] = defaultdict(float)
        current_batch = 0
        # Initialize batch class means collector for supervisix trainer
        batch_class_means: Dict[str, torch.Tensor] = {}

        for indices, features, sample_ids in self._trainloader:
            current_batch += 1
            self._optimizer.zero_grad()
            X: torch.Tensor = self.maskix_hook(features)
            # _model(x) runs the model (autoencoder type)'s forward method
            model_outputs = self.pertubix_forward_hook(
                self._model, X, sample_ids, "train"
            )
            loss, batch_sub_losses = self._loss_fn(
                model_output=model_outputs,
                targets=features,
                corrupted_input=X,  # only relevant for MaskixLoss
                epoch=epoch,
                n_samples=len(
                    self._trainloader.dataset
                ),  # Pass n_samples for disentangled loss calculations
                sample_ids=sample_ids,  # Pass sample IDs for class separation loss calculations
                metadata=self._trainset.metadata,  # Pass metadata for class separation loss calculations
                last_epoch_class_means=self.supervisix_get_hook(
                    "train"
                ),  # Pass last epoch class means for class separation loss calculations
            )
            self._fabric.backward(loss)

            # Gradient clipping if specified in the config
            if self._config.grad_clip_max_norm is not None:
                total_norm = torch.nn.utils.clip_grad_norm_(
                    self._model.parameters(), self._config.grad_clip_max_norm
                )
                # Scale total_norm to input feature size if loss reduction is set to "sum"
                if self._config.loss_reduction == "sum":
                    # check if self.n_features is multi-dimensional tensor, if so take the product of its dimensions
                    if isinstance(self.n_features, (tuple, list)):
                        n_features = np.prod(self.n_features)
                    else:
                        n_features = self.n_features

                    total_norm /= n_features
                # Give warning about gradient clipping if it is applied (warn only once)
                if (
                    not self._grad_clip_warning_sent
                    and total_norm > self._config.grad_clip_max_norm
                ):
                    warnings.warn(
                        f"Gradient clipping was first applied in epoch {epoch}. Total norm of gradients (adjusted for number of features): {total_norm:.4f} exceeded max norm of {self._config.grad_clip_max_norm}."
                    )
                    self._grad_clip_warning_sent = True

            self._optimizer.step()
            self._ontix_hook()
            # Only active when override from PertubixTrainer is used
            self.pertubix_adv_hook(model_outputs, sample_ids, epoch)

            total_loss += loss.item()
            for k, v in batch_sub_losses.items():
                if "_factor" not in k:  # Skip factor losses
                    sub_losses[k] += v.item()
                else:
                    sub_losses[k] = v.item()

            # Only active when override from SupervisixTrainer is used
            self.supervisix_capture_hook(
                model_outputs, sample_ids, "train", batch_class_means
            )

            if should_checkpoint:
                self._capture_dynamics(model_outputs, "train", indices, sample_ids)

        # self._grad_clip_warning_sent = False  # Reset the warning flag for gradient clipping

        # Only active when override from SupervisixTrainer is used
        self.supervisix_update_hook(batch_class_means, "train")

        for k, v in sub_losses.items():
            if "_factor" not in k:
                sub_losses[k] = v / len(
                    self._trainloader.dataset
                )  # Average over all samples
        total_loss = total_loss / len(
            self._trainloader.dataset
        )  # Average over all samples
        return total_loss, sub_losses

    def _validate_epoch(
        self, should_checkpoint: bool, epoch: int
    ) -> Tuple[float, Dict[str, float]]:
        """Handles validation for one epoch.

        Args:
            should_checkpoint: Whether to checkpoint this epoch.
            epoch: The current epoch number.

        Returns:
            total_loss: The total loss for the epoch.
            sub_losses: A dictionary of sub-losses accumulated over the epoch.
        """
        total_loss = 0.0
        sub_losses: Dict[str, float] = defaultdict(float)
        self._model.eval()
        # Initialize batch class means collector for supervisix trainer
        batch_class_means: Dict[str, torch.Tensor] = {}

        with torch.no_grad():
            for indices, features, sample_ids in self._validloader:
                X: torch.Tensor = self.maskix_hook(features)
                model_outputs = self.pertubix_forward_hook(
                    self._model, X, sample_ids, "valid"
                )
                loss, batch_sub_losses = self._loss_fn(
                    model_output=model_outputs,
                    targets=features,
                    corrupted_input=X,
                    epoch=epoch,
                    n_samples=len(
                        self._validloader.dataset
                    ),  # Pass n_samples for disentangled loss calculations
                    sample_ids=sample_ids,  # Pass sample IDs for class separation loss calculations
                    metadata=self._validset.metadata,  # Pass metadata for class separation loss calculations
                    last_epoch_class_means=self.supervisix_get_hook(
                        "valid"
                    ),  # Pass last epoch class means for class separation loss calculations
                )

                total_loss += loss.item()
                for k, v in batch_sub_losses.items():
                    if "_factor" not in k:  # Skip factor losses
                        sub_losses[k] += v.item()
                    else:
                        sub_losses[k] = v.item()

                # Only active when override from SupervisixTrainer is used
                self.supervisix_capture_hook(
                    model_outputs, sample_ids, "valid", batch_class_means
                )

                if should_checkpoint:
                    self._capture_dynamics(model_outputs, "valid", indices, sample_ids)

        # Only active when override from SupervisixTrainer is used
        self.supervisix_update_hook(batch_class_means, "valid")

        for k, v in sub_losses.items():
            if "_factor" not in k:
                sub_losses[k] = v / len(
                    self._validloader.dataset
                )  # Average over all samples
        total_loss = total_loss / len(
            self._validloader.dataset
        )  # Average over all samples
        return total_loss, sub_losses

    def _log_losses(
        self,
        epoch: int,
        split: str,
        total_loss: float,
        sub_losses: Dict[str, float],
        should_checkpoint: bool = False,
    ) -> None:
        """Logs the total and sub-losses for an epoch and stores them in the Result object.

        Args:
            epoch: The current epoch number.
            split: The data split ("train" or "valid").
            total_loss: The total loss for the epoch.
            sub_losses: A dictionary of sub-losses for the epoch.
            should_checkpoint: Whether to checkpoint this epoch.
        """
        # dataset_len = len(
        #     self._trainloader.dataset if split == "train" else self._validloader.dataset
        # )
        self._result.losses.add(epoch=epoch, split=split, data=total_loss)
        self._result.sub_losses.add(
            epoch=epoch,
            split=split,
            data={k: v if "_factor" not in k else v for k, v in sub_losses.items()},
        )

        if should_checkpoint:
            self._fabric.print(
                f"Epoch {epoch + 1} - {split.capitalize()} Loss: {total_loss:.4f}"
            )
            self._fabric.print(
                f"Sub-losses: {', '.join([f'{k}: {v:.4f}' for k, v in sub_losses.items()])}"
            )

    def _store_checkpoint(self, epoch: int) -> None:
        """Stores model checkpoints and training dynamics to result object.

        Args:
            epoch: The current epoch number.
        """
        self._result.model_checkpoints.add(epoch=epoch, data=self._model.state_dict())
        if self._config.save_memory:
            return
        self._dynamics_to_result(epoch, "train")
        if self._validset:
            self._dynamics_to_result(epoch, "valid")

    def _capture_dynamics(
        self,
        model_output: Union[ModelOutput, Any],
        split: str,
        indices: torch.Tensor,
        sample_ids: Any,
        **kwargs,
    ) -> None:
        """Writes model dynamics (latent space, reconstructions, etc.) to buffers.

        Args:
            model_output: The output from the model containing dynamics information.
            split: The data split ("train", "valid", or "test").
            indices: The indices of the samples in the current batch.
            sample_ids: The sample IDs corresponding to the current batch.
            **kwargs: Additional arguments (not used here).

        """
        indices_np = (
            indices.cpu().numpy()
            if isinstance(indices, torch.Tensor)
            else np.array(indices)
        )
        if isinstance(sample_ids, torch.Tensor):
            sample_ids = sample_ids.cpu().numpy()
        self._sample_ids_buffer[split][indices_np] = np.array(sample_ids)
        if self._config.save_memory and split != "test":
            return
        indices_np = (
            indices.cpu().numpy()
            if isinstance(indices, torch.Tensor)
            else np.array(indices)
        )

        self._sample_ids_buffer[split][indices_np] = np.array(sample_ids)

        if self._config.save_vram:  # Move to CPU to avoid GPU OOM, but will be slower
            self._latentspace_buffer[split][
                indices_np
            ] = model_output.latentspace.cpu().detach()
            self._reconstruction_buffer[split][
                indices_np
            ] = model_output.reconstruction.cpu().detach()
            if model_output.latent_logvar is not None:
                self._sigma_buffer[split][
                    indices_np
                ] = model_output.latent_logvar.cpu().detach()
            if model_output.latent_mean is not None:
                self._mu_buffer[split][
                    indices_np
                ] = model_output.latent_mean.cpu().detach()
        else:
            self._latentspace_buffer[split][
                indices_np
            ] = model_output.latentspace.detach()
            self._reconstruction_buffer[split][
                indices_np
            ] = model_output.reconstruction.detach()
            if model_output.latent_logvar is not None:
                self._sigma_buffer[split][
                    indices_np
                ] = model_output.latent_logvar.detach()
            if model_output.latent_mean is not None:
                self._mu_buffer[split][indices_np] = model_output.latent_mean.detach()

    def _dynamics_to_result(self, epoch: int, split: str) -> None:
        """Transfers buffered dynamics to the Result object.

        Args:
            epoch: The current epoch number.
            split: The data split ("train", "valid", or "test").
        """

        def maybe_add(buffer, target):
            if buffer[split] is not None and buffer[split].sum() != 0:
                target.add(
                    epoch=epoch, split=split, data=buffer[split].cpu().detach().numpy()
                )

        self._result.latentspaces.add(
            epoch=epoch,
            split=split,
            data=self._latentspace_buffer[split].cpu().detach().numpy(),
        )
        self._result.reconstructions.add(
            epoch=epoch,
            split=split,
            data=self._reconstruction_buffer[split].cpu().detach().numpy(),
        )
        self._result.sample_ids.add(
            epoch=epoch, split=split, data=self._sample_ids_buffer[split]
        )
        maybe_add(self._mu_buffer, self._result.mus)
        maybe_add(self._sigma_buffer, self._result.sigmas)

    def predict(
        self, data: BaseDataset, model: Optional[torch.nn.Module] = None, **kwargs
    ) -> Result:
        """Decided to add predict method to the trainer class.

        This violates SRP, but the trainer class has a lot of attributes and methods
        that are needed for prediction. So this way we don't need to write so much duplicate code

        Args:
            data: BaseDataset unseen data to run inference on
            model: torch.nn.Module model to run inference with
            **kwargs: Additional arguments (not used here).

        Returns:
            self._result: Result object containing the inference results

        """
        if model is None:
            model: torch.nn.Module = self._model
            import warnings

            warnings.warn(
                "No model provided for prediction, using the trained model from the trainer."
            )
        model.eval()
        inference_loader = DataLoader(
            data,
            batch_size=self._config.batch_size,
            shuffle=False,
        )
        self.n_test = len(data)
        self._init_buffers(input_data=data)
        inference_loader = self._fabric.setup_dataloaders(inference_loader)  # type: ignore
        with self._fabric.autocast(), torch.inference_mode():
            processed_samples = 0
            for idx, data, sample_ids in inference_loader:
                model_output = self.pertubix_forward_hook(
                    model, data, sample_ids, "test"
                )
                processed_samples += len(data)
                print(
                    f"Processed {processed_samples} / {self.n_test} samples", end="\r"
                )
                self._capture_dynamics(
                    model_output=model_output,
                    split="test",
                    sample_ids=sample_ids,
                    indices=idx,
                )
        self._dynamics_to_result(epoch=-1, split="test")

        return self._result

    def decode(self, x: torch.Tensor):
        """Decodes the input tensor x using the trained model.

        Args:
            x: Input tensor to be decoded.
        Returns:
            Decoded tensor.
        """
        with self._fabric.autocast(), torch.no_grad():
            x = self._fabric.to_device(obj=x)
            if not isinstance(x, torch.Tensor):
                raise TypeError(
                    f"Expected input to be a torch.Tensor, got {type(x)} instead."
                )
            return self._model.decode(x=x)

    def get_model(self) -> torch.nn.Module:
        """Getter method for the trained model.

        Returns:

            The trained model as a torch.nn.Module.
        """
        return self._model

    def purge(self) -> None:
        """Cleans up any resources used during training, such as cached data or large attributes."""

        attrs_to_delete = [
            "_trainloader",
            "_validloader",
            "_model",
            "_optimizer",
            "_latentspace_buffer",
            "_reconstruction_buffer",
            "_mu_buffer",
            "_sigma_buffer",
            "_sample_ids_buffer",
            "_trainset",
            "_loss_fn",
            "_validset",
        ]

        for attr in attrs_to_delete:
            if hasattr(self, attr):
                value = getattr(self, attr)
                # Optional: ensure non-None before deletion
                if value is not None:
                    delattr(self, attr)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        gc.collect()
