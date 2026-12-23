from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from autoencodix.configs.default_config import DefaultConfig
from autoencodix.losses.varix_loss import VarixLoss
from autoencodix.modeling._classifier import Classifier
from autoencodix.utils._model_output import ModelOutput


class PertubixLoss(VarixLoss):
    """Loss of the compositional perturbation autoencoder.

    On top of the ``Varix`` reconstruction and variational terms this loss owns
    the adversarial discriminators that are trained on the **basal** latent state
    and enforce that the basal state carries no perturbation and no covariate
    information. As in the reference implementation the discriminators belong to
    the training objective rather than to the autoencoder module, which keeps
    them out of the autoencoder's parameter set and out of its optimiser.

    The autoencoder objective is::

        total = recon + beta * var
                - lambda_adv_pert * ce_pert - lambda_adv_cov * sum_j ce_cov_j
                + lambda_embedding_reg * ||embeddings||^2

    The discriminators themselves are trained on the detached basal latent state
    with their own objective, ``adversarial_objective``; the alternation is
    driven by :class:`~autoencodix.trainers._pertubix_trainer.PertubixTrainer`.

    Attributes:
        config: Configuration object.
        pert_discriminator: Classifier predicting the perturbation level from the
            basal latent state, or None if ``lambda_adv_pert`` is 0.
        cov_discriminators: Classifiers predicting each covariate level from the
            basal latent state; empty if ``lambda_adv_cov`` is 0.
    """

    def __init__(self, config: DefaultConfig, annealing_scheduler=None):
        """Build the loss and its adversarial discriminators.

        Args:
            config: Configuration object; the Pertubix fields decide which
                discriminators are built.
            annealing_scheduler: Custom annealer class; defaults to the package
                implementation.

        Raises:
            ValueError: If a discriminator is requested but the corresponding
                level vocabulary is missing from the config.
        """
        super().__init__(config, annealing_scheduler=annealing_scheduler)

        self.pert_discriminator: Optional[nn.Module] = None
        self.cov_discriminators: Dict[str, nn.Module] = {}
        self._adv_ce = nn.CrossEntropyLoss(reduction=config.loss_reduction)
        self._batch_labels: Optional[Dict[str, Any]] = None
        self.build_discriminators()

    def build_discriminators(self) -> None:
        """(Re)create the adversarial discriminators from the config.

        ``__init__`` calls this, so a standalone ``PertubixLoss`` is ready to
        use. ``PertubixTrainer`` calls it a **second** time during
        ``setup_trainer``, and that call is the one that matters for
        reproducibility: ``BaseTrainer.setup_trainer`` constructs the loss
        before it seeds the random number generators, so discriminators built
        in ``__init__`` would get weights from an unseeded generator and differ
        between processes. Every other pipeline's loss holds no parameters, so
        the ordering is invisible there.

        Raises:
            ValueError: If a discriminator is requested but the corresponding
                level vocabulary is missing from the config.
        """
        config = self.config
        # On a rebuild these names are already registered submodules, and a
        # module name cannot be re-assigned a plain dict: unregister them first
        # so that the degenerate case keeps a plain empty dict, which is what
        # makes the module graph identical to Varix's.
        for name in ("pert_discriminator", "cov_discriminators"):
            self._modules.pop(name, None)
        self.pert_discriminator = None
        self.cov_discriminators = {}

        latent_dim = config.latent_dim
        hidden = getattr(config, "adv_hidden_dim", 128)

        if getattr(config, "lambda_adv_pert", 0.0) > 0:
            levels = getattr(config, "perturbation_levels", None)
            if not levels:
                raise ValueError(
                    "PertubixLoss needs config.perturbation_levels to build the "
                    "perturbation discriminator. It is normally filled from the "
                    "training data by PertubixTrainer."
                )
            self.pert_discriminator = Classifier(
                input_dim=latent_dim, n_modalities=len(levels), n_hidden=hidden
            )

        if getattr(config, "lambda_adv_cov", 0.0) > 0:
            cov_levels = getattr(config, "covariate_levels", None)
            if not cov_levels:
                raise ValueError(
                    "PertubixLoss needs config.covariate_levels to build the "
                    "covariate discriminators. It is normally filled from the "
                    "training data by PertubixTrainer."
                )
            discriminators = nn.ModuleDict()
            for key, levels in cov_levels.items():
                discriminators[key] = Classifier(
                    input_dim=latent_dim, n_modalities=len(levels), n_hidden=hidden
                )
            self.cov_discriminators = discriminators

    # ------------------------------------------------------------- helpers
    @property
    def adv_enabled(self) -> bool:
        """Whether any adversarial discriminator is in use."""
        return self.pert_discriminator is not None or len(self.cov_discriminators) > 0

    def set_batch_labels(self, labels: Optional[Dict[str, Any]]) -> None:
        """Store the true level indices of the batch about to be evaluated.

        The ``GeneralTrainer`` loss call has a fixed keyword signature, so the
        trainer hands the batch's conditioning to the loss here instead.

        Args:
            labels: ``{"pert": LongTensor, "cov": {name: LongTensor}}`` or None.
        """
        self._batch_labels = labels

    def discriminator_parameters(self):
        """Yield the parameters of all adversarial discriminators.

        Yields:
            The parameters that must be optimised by the separate adversarial
            optimiser rather than by the autoencoder's optimiser.
        """
        if self.pert_discriminator is not None:
            for parameter in self.pert_discriminator.parameters():
                yield parameter
        for discriminator in self.cov_discriminators.values():
            for parameter in discriminator.parameters():
                yield parameter

    def adversarial_terms(
        self,
        z_basal: torch.Tensor,
        labels: Dict[str, Any],
        compute_penalty: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Compute the discriminator losses, accuracies and gradient penalties.

        Args:
            z_basal: Basal latent states of shape (batch_size, latent_dim). For
                the discriminator update this must be detached from the encoder.
            labels: ``{"pert": LongTensor, "cov": {name: LongTensor}}`` with the
                true level index per cell.
            compute_penalty: Whether to compute the squared gradient of the
                discriminator logits with respect to ``z_basal``. Requires
                ``z_basal`` to require grad and must not be used under
                ``torch.no_grad``.

        Returns:
            Dict with ``adv_pert``, ``adv_cov``, ``acc_pert``, ``acc_cov`` and,
            when requested, ``penalty``, all as scalar tensors.
        """
        device = z_basal.device
        dtype = z_basal.dtype
        zero = torch.zeros((), device=device, dtype=dtype)
        out: Dict[str, torch.Tensor] = {
            "adv_pert": zero,
            "adv_cov": zero,
            "acc_pert": zero,
            "acc_cov": zero,
            "penalty": zero,
        }
        if not self.adv_enabled:
            return out

        if compute_penalty and not z_basal.requires_grad:
            z_basal = z_basal.requires_grad_(True)

        logits: Dict[str, torch.Tensor] = {}
        if self.pert_discriminator is not None and labels.get("pert") is not None:
            logits["__pert__"] = self.pert_discriminator(z_basal)
        for key, discriminator in self.cov_discriminators.items():
            if labels.get("cov", {}).get(key) is None:
                continue
            logits[key] = discriminator(z_basal)

        if "__pert__" in logits:
            target = labels["pert"].long().to(device)
            out["adv_pert"] = self._adv_ce(logits["__pert__"], target)
            out["acc_pert"] = (
                (logits["__pert__"].argmax(dim=1) == target).to(dtype).mean()
            )

        cov_losses = []
        cov_accuracies = []
        for key in self.cov_discriminators:
            if key not in logits:
                continue
            target = labels["cov"][key].long().to(device)
            cov_losses.append(self._adv_ce(logits[key], target))
            cov_accuracies.append(
                (logits[key].argmax(dim=1) == target).to(dtype).mean()
            )
        if cov_losses:
            out["adv_cov"] = torch.stack(cov_losses).sum()
            out["acc_cov"] = torch.stack(cov_accuracies).mean()

        if compute_penalty and logits:
            penalties = []
            for value in logits.values():
                gradient = torch.autograd.grad(
                    value.sum(),
                    z_basal,
                    create_graph=True,
                    retain_graph=True,
                    only_inputs=True,
                )[0]
                penalties.append(gradient.pow(2).mean())
            out["penalty"] = torch.stack(penalties).sum()

        return out

    def adversarial_objective(
        self, z_basal: torch.Tensor, labels: Dict[str, Any]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Return the objective minimised by the discriminators themselves.

        Args:
            z_basal: Detached basal latent states of shape
                (batch_size, latent_dim).
            labels: True level indices, see :meth:`adversarial_terms`.

        Returns:
            Tuple of the scalar discriminator objective (classification losses
            plus the weighted gradient penalty) and the dict of its terms.
        """
        terms = self.adversarial_terms(z_basal, labels, compute_penalty=True)
        objective = (
            terms["adv_pert"]
            + terms["adv_cov"]
            + self.config.adv_gradient_penalty * terms["penalty"]
        )
        return objective, terms

    # ------------------------------------------------------------- forward
    def forward(
        self,
        model_output: ModelOutput,
        targets: torch.Tensor,
        epoch: Optional[int] = None,
        total_epochs: Optional[int] = None,
        pertubix_labels: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute the autoencoder objective of ``Pertubix``.

        Args:
            model_output: Output of ``PertubixArchitecture.forward``; its
                ``additional_info`` must carry ``z_basal`` and
                ``embedding_sq_norm`` when the adversarial or regularisation
                terms are active.
            targets: Original data to compare with the reconstruction.
            epoch: Current training epoch.
            total_epochs: Total number of epochs (set during pretraining;
                otherwise ``config.epochs`` is used).
            pertubix_labels: True perturbation and covariate level indices of the
                batch. Defaults to what ``PertubixTrainer`` last passed to
                :meth:`set_batch_labels`.
            **kwargs: Ignored; accepted for a uniform trainer interface.

        Returns:
            Tuple of the total loss and a dict of its components. In a degenerate
            configuration the dict holds exactly the ``Varix`` terms.
        """
        total_loss, sub_losses = super().forward(
            model_output=model_output,
            targets=targets,
            epoch=epoch,
            total_epochs=total_epochs,
        )

        info = model_output.additional_info or {}
        if pertubix_labels is None:
            pertubix_labels = self._batch_labels

        if self.adv_enabled and pertubix_labels is not None:
            z_basal = info.get("z_basal", model_output.latentspace)
            in_warmup = epoch is not None and epoch < self.config.adv_warmup_epochs
            terms = self.adversarial_terms(
                z_basal, pertubix_labels, compute_penalty=False
            )
            weighted_pert = self.config.lambda_adv_pert * terms["adv_pert"]
            weighted_cov = self.config.lambda_adv_cov * terms["adv_cov"]
            if in_warmup:
                # The discriminators are trained from the start, but they do not
                # yet push back on the encoder, so nothing is reported either.
                weighted_pert = torch.zeros_like(weighted_pert)
                weighted_cov = torch.zeros_like(weighted_cov)
            else:
                total_loss = total_loss - weighted_pert - weighted_cov
            sub_losses["adv_pert_loss"] = -weighted_pert
            sub_losses["adv_cov_loss"] = -weighted_cov
            sub_losses["adv_pert_accuracy_factor"] = terms["acc_pert"].detach()
            sub_losses["adv_cov_accuracy_factor"] = terms["acc_cov"].detach()

        if self.config.lambda_embedding_reg > 0:
            emb_sq = info.get("embedding_sq_norm")
            if emb_sq is not None:
                reg = self.config.lambda_embedding_reg * emb_sq
                total_loss = total_loss + reg
                sub_losses["embedding_reg_loss"] = reg

        return total_loss, sub_losses
