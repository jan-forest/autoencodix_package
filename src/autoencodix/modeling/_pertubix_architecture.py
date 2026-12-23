import warnings
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

from autoencodix.configs.default_config import DefaultConfig
from autoencodix.utils._model_output import ModelOutput

from ._varix_architecture import VarixArchitecture

#: Standard deviation of the normal initialisation of the additive embeddings.
#: Neither the CPA paper nor the reference code state an initialisation for the
#: perturbation and covariate embeddings (the reference relies on the
#: ``nn.Embedding`` default N(0, 1), which is large relative to a 16-dimensional
#: latent space). A small value keeps the composed latent close to the basal one
#: at the start of training.
EMBEDDING_INIT_STD = 0.1


class PertubixArchitecture(VarixArchitecture):
    """Compositional perturbation autoencoder on top of the ``Varix`` VAE.

    The encoder produces a **basal** latent state ``z_basal``. Learned additive
    embeddings, one row per perturbation level and one row per covariate level,
    are added to it to form the **composed** latent state that is decoded::

        z = z_basal + z_pert + sum_j z_cov_j

    The embedding row of the control perturbation level is held at exactly zero
    by a mask buffer, so a control cell's composed latent equals its basal
    latent. The adversarial discriminators that keep perturbation and covariate
    information out of ``z_basal`` live in
    :class:`~autoencodix.losses.pertubix_loss.PertubixLoss`, not here, mirroring
    the reference implementation where they belong to the training plan.

    The conditioning of a batch (which perturbation and covariate level each cell
    carries) is not part of the input tensor, so it is pushed onto the model with
    :meth:`set_conditioning` before each forward pass; this is done by
    :class:`~autoencodix.trainers._pertubix_trainer.PertubixTrainer`.

    Attributes:
        input_dim: Number of input features.
        pert_embedding: Perturbation embedding of shape (n_pert_levels, latent_dim),
            or None if ``use_perturbation_embedding`` is False.
        cov_embeddings: Covariate embeddings per covariate column, or an empty
            ``ParameterDict`` if ``use_covariate_embeddings`` is False.
        pert_levels: Ordered level vocabulary of the perturbation column.
        cov_levels: Ordered level vocabulary per covariate column.
        control_index: Row index of the control level in ``pert_embedding``.
    """

    def __init__(
        self,
        config: Optional[Union[None, DefaultConfig]],
        input_dim: int,
        ontologies: Optional[Union[Tuple, Dict]] = None,
        feature_order: Optional[Union[Tuple, Dict]] = None,
    ) -> None:
        """Initialize the compositional perturbation autoencoder.

        Args:
            config: ``PertubixConfig`` (or any config carrying the Pertubix
                fields); defaults are used if None.
            input_dim: Number of input features.
            ontologies: Accepted for a uniform constructor interface across
                architectures; not used.
            feature_order: Accepted for a uniform constructor interface across
                architectures; not used.
        """
        self._conditioning: Optional[Dict[str, torch.Tensor]] = None
        self._missing_conditioning_warned = False
        super().__init__(
            config=config,
            input_dim=input_dim,
            ontologies=ontologies,
            feature_order=feature_order,
        )

    # ------------------------------------------------------------------ build
    def _build_network(self) -> None:
        """Build the ``Varix`` encoder/decoder and the additive embeddings.

        The embeddings are only created when the config asks for them, so that a
        degenerate configuration holds exactly the ``Varix`` parameter set.
        """
        super()._build_network()

        config = self._config
        self.pert_levels = list(getattr(config, "perturbation_levels", None) or [])
        cov_levels = getattr(config, "covariate_levels", None) or {}
        self.cov_levels = {key: list(values) for key, values in cov_levels.items()}
        self.control_level = getattr(config, "control_level", None)
        self.control_index: Optional[int] = None

        self.pert_embedding: Optional[nn.Parameter] = None
        if getattr(config, "use_perturbation_embedding", False):
            if not self.pert_levels:
                raise ValueError(
                    "PertubixArchitecture needs config.perturbation_levels to "
                    "build the perturbation embedding. It is normally filled "
                    "from the training data by PertubixTrainer; set it in the "
                    "config when building the model directly."
                )
            if self.control_level not in self.pert_levels:
                raise ValueError(
                    f"control_level {self.control_level!r} is not in "
                    f"perturbation_levels {self.pert_levels}."
                )
            self.control_index = self.pert_levels.index(self.control_level)
            weight = torch.empty(len(self.pert_levels), self._config.latent_dim)
            nn.init.normal_(weight, mean=0.0, std=EMBEDDING_INIT_STD)
            self.pert_embedding = nn.Parameter(weight)
            mask = torch.ones(len(self.pert_levels), 1)
            mask[self.control_index] = 0.0
            self.register_buffer("pert_embedding_mask", mask)

        # Only registered as a ParameterDict when it actually holds embeddings,
        # so that a degenerate configuration keeps the Varix module graph.
        self.cov_embeddings: Union[Dict[str, torch.Tensor], nn.ParameterDict] = {}
        if getattr(config, "use_covariate_embeddings", False):
            if not self.cov_levels:
                raise ValueError(
                    "PertubixArchitecture needs config.covariate_levels to build "
                    "the covariate embeddings. It is normally filled from the "
                    "training data by PertubixTrainer; set it in the config when "
                    "building the model directly."
                )
            embeddings = nn.ParameterDict()
            for key, levels in self.cov_levels.items():
                weight = torch.empty(len(levels), self._config.latent_dim)
                nn.init.normal_(weight, mean=0.0, std=EMBEDDING_INIT_STD)
                embeddings[key] = nn.Parameter(weight)
            self.cov_embeddings = embeddings

    # ------------------------------------------------------------ properties
    @property
    def composes(self) -> bool:
        """Whether anything is added to the basal latent state."""
        return self.pert_embedding is not None or len(self.cov_embeddings) > 0

    def effective_pert_embedding(self) -> Optional[torch.Tensor]:
        """Return the perturbation embedding with the control row zeroed.

        Returns:
            The masked embedding matrix of shape (n_pert_levels, latent_dim), or
            None if no perturbation embedding is used.
        """
        if self.pert_embedding is None:
            return None
        return self.pert_embedding * self.pert_embedding_mask

    # ---------------------------------------------------------- conditioning
    def set_conditioning(
        self,
        pert_index: Optional[torch.Tensor] = None,
        cov_index: Optional[Dict[str, torch.Tensor]] = None,
        dose: Optional[torch.Tensor] = None,
    ) -> None:
        """Set the per-cell conditioning used by the next forward pass.

        Args:
            pert_index: Long tensor of shape (batch_size,) with the row index of
                each cell's perturbation level.
            cov_index: Long tensors of shape (batch_size,) per covariate column.
            dose: Optional float tensor of shape (batch_size,) scaling the
                perturbation embedding.
        """
        self._conditioning = {
            "pert_index": pert_index,
            "cov_index": cov_index or {},
            "dose": dose,
        }

    def clear_conditioning(self) -> None:
        """Forget the conditioning of the last batch."""
        self._conditioning = None

    def _compose(
        self, z_basal: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build the additive perturbation and covariate contributions.

        Args:
            z_basal: Basal latent states of shape (batch_size, latent_dim); only
                its shape, device and dtype are used.

        Returns:
            Tuple of the perturbation contribution, the summed covariate
            contribution and the squared L2 norm of the embeddings in use. All
            three are exact zeros when nothing is composed.
        """
        zeros = torch.zeros_like(z_basal)
        z_pert = zeros
        z_cov = zeros
        emb_sq = torch.zeros((), device=z_basal.device, dtype=z_basal.dtype)

        if not self.composes:
            return z_pert, z_cov, emb_sq

        conditioning = self._conditioning
        if conditioning is None:
            if not self._missing_conditioning_warned:
                warnings.warn(
                    "PertubixArchitecture.forward was called without "
                    "conditioning; the composed latent falls back to the basal "
                    "latent. Call set_conditioning() before the forward pass "
                    "(PertubixTrainer does this for every batch)."
                )
                self._missing_conditioning_warned = True
            return z_pert, z_cov, emb_sq

        pert_weight = self.effective_pert_embedding()
        if pert_weight is not None and conditioning.get("pert_index") is not None:
            one_hot = torch.nn.functional.one_hot(
                conditioning["pert_index"].long(), num_classes=pert_weight.shape[0]
            ).to(pert_weight.dtype)
            dose = conditioning.get("dose")
            if dose is not None:
                one_hot = one_hot * dose.to(pert_weight.dtype).view(-1, 1)
            z_pert = one_hot @ pert_weight
            emb_sq = emb_sq + pert_weight.pow(2).sum()

        for key, weight in self.cov_embeddings.items():
            index = conditioning.get("cov_index", {}).get(key)
            if index is None:
                continue
            one_hot = torch.nn.functional.one_hot(
                index.long(), num_classes=weight.shape[0]
            ).to(weight.dtype)
            z_cov = z_cov + one_hot @ weight
            emb_sq = emb_sq + weight.pow(2).sum()

        return z_pert, z_cov, emb_sq

    # --------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor) -> ModelOutput:
        """Encode, compose the latent state additively and decode.

        Args:
            x: Input tensor of shape (batch_size, input_dim).

        Returns:
            ModelOutput whose ``latentspace`` is the composed latent state and
            whose ``additional_info`` carries ``z_basal``, ``z_pert``, ``z_cov``
            and ``embedding_sq_norm``.
        """
        mu, logvar = self.encode(x)
        z_basal = self.reparameterize(mu, logvar)
        z_pert, z_cov, emb_sq = self._compose(z_basal)
        z = z_basal + z_pert + z_cov
        x_hat = self.decode(z)
        return ModelOutput(
            reconstruction=x_hat,
            latentspace=z,
            latent_mean=mu,
            latent_logvar=logvar,
            additional_info={
                "z_basal": z_basal,
                "z_pert": z_pert,
                "z_cov": z_cov,
                "embedding_sq_norm": emb_sq,
            },
        )

    # -------------------------------------------------------- counterfactuals
    def get_basal_latent(self, x: torch.Tensor, use_mean: bool = False) -> torch.Tensor:
        """Return the basal latent state of the input, without composition.

        Args:
            x: Input tensor of shape (batch_size, input_dim).
            use_mean: Return the posterior mean instead of a sample from it.
                The ``Varix`` encoder clamps ``logvar`` from below, so a sample
                always carries noise of unit scale; the mean is the better
                deterministic summary for probes and plots.

        Returns:
            The basal latent state of shape (batch_size, latent_dim).
        """
        mu, logvar = self.encode(x)
        if use_mean:
            return mu
        return self.reparameterize(mu, logvar)

    def counterfactual(
        self,
        x: torch.Tensor,
        pert_index: Optional[torch.Tensor] = None,
        cov_index: Optional[Dict[str, torch.Tensor]] = None,
        dose: Optional[torch.Tensor] = None,
        use_mean: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode the cells under a different perturbation.

        The basal latent state is taken from the data and recomposed with the
        requested perturbation (and, if given, covariate) embeddings, which is
        the counterfactual question "what would this cell look like, had it been
        perturbed differently".

        Args:
            x: Input tensor of shape (batch_size, input_dim).
            pert_index: Long tensor of shape (batch_size,) with the target
                perturbation level per cell.
            cov_index: Long tensors of shape (batch_size,) per covariate column;
                the observed covariates are normally kept.
            dose: Optional dose scaling of shape (batch_size,).
            use_mean: Start from the posterior mean instead of a sample, which
                makes the counterfactual deterministic.

        Returns:
            Tuple of the counterfactual reconstruction and the counterfactual
            composed latent state.
        """
        previous = self._conditioning
        try:
            self.set_conditioning(pert_index=pert_index, cov_index=cov_index, dose=dose)
            z_basal = self.get_basal_latent(x, use_mean=use_mean)
            z_pert, z_cov, _ = self._compose(z_basal)
            z = z_basal + z_pert + z_cov
            return self.decode(z), z
        finally:
            self._conditioning = previous
