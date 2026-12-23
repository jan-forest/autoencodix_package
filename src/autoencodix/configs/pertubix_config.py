from typing import Dict, List, Optional

from pydantic import Field, model_validator

from .varix_config import VarixConfig


class PertubixConfig(VarixConfig):
    """Configuration for the ``Pertubix`` compositional perturbation autoencoder.

    Extends :class:`~autoencodix.configs.varix_config.VarixConfig` with the four
    elements of the Compositional Perturbation Autoencoder (CPA, Lotfollahi et
    al., Mol Syst Biol 2023): the annotation columns that define the
    perturbation and the covariates, the additive embeddings added to the basal
    latent state, the adversarial discriminators trained on that basal state,
    and the weights of the corresponding loss terms.

    Setting ``use_perturbation_embedding=False``, ``use_covariate_embeddings=False``,
    ``lambda_adv_pert=0`` and ``lambda_adv_cov=0`` makes the model structurally
    identical to ``Varix``; see ``PertubixConfig.is_degenerate``.

    Note:
        As for ``SupervisixConfig``, a model validator checks that
        ``perturbation_param`` is set whenever a perturbation embedding or a
        perturbation discriminator is requested. ``PertubixConfig()`` without
        arguments therefore raises; the class method
        ``PertubixConfig.print_schema()`` still works.
    """

    # --- annotation roles ---------------------------------------------------
    perturbation_param: Optional[str] = Field(
        default=None,
        description="Metadata column holding the perturbation label (PERT). Required unless all perturbation embeddings and discriminators are switched off.",
    )
    control_level: Optional[str] = Field(
        default=None,
        description="Level of perturbation_param that acts as the control. Its perturbation embedding is held at exactly zero, so the composed latent of a control cell equals its basal latent.",
    )
    covariate_params: Optional[List[str]] = Field(
        default=None,
        description="Metadata columns holding the covariates (COV, e.g. a tissue and a batch column). Each gets its own additive embedding and its own adversarial discriminator.",
    )
    dose_param: Optional[str] = Field(
        default=None,
        description="Optional numeric metadata column scaling the perturbation embedding (dose). If None, every perturbed cell receives the full embedding.",
    )

    # --- level vocabularies (normally filled from the data) -----------------
    perturbation_levels: Optional[List[str]] = Field(
        default=None,
        description="Ordered level vocabulary of perturbation_param. Filled from the training data by PertubixTrainer if not given; set it explicitly to fix the embedding order across runs.",
    )
    covariate_levels: Optional[Dict[str, List[str]]] = Field(
        default=None,
        description="Ordered level vocabulary per covariate column. Filled from the training data by PertubixTrainer if not given.",
    )

    # --- composition switches ----------------------------------------------
    use_perturbation_embedding: bool = Field(
        default=True,
        description="Whether to add a learned perturbation embedding to the basal latent state. False removes the embedding parameters entirely (Varix-equivalent composition).",
    )
    use_covariate_embeddings: bool = Field(
        default=True,
        description="Whether to add learned covariate embeddings to the basal latent state. False removes the covariate embedding parameters entirely.",
    )

    # --- adversarial scheme --------------------------------------------------
    lambda_adv_pert: float = Field(
        default=10.0,
        ge=0,
        description="Weight of the perturbation discriminator's loss in the autoencoder objective (entering with a negative sign). 0 disables the perturbation discriminator. Larger values push more perturbation information out of the basal latent. The cross-entropy uses the configured loss_reduction, so the weight is relative to a reconstruction loss summed over genes: a few percent of the reconstruction loss is a sensible magnitude.",
    )
    lambda_adv_cov: float = Field(
        default=10.0,
        ge=0,
        description="Weight of the covariate discriminators' loss in the autoencoder objective (entering with a negative sign), summed over the covariates. 0 disables the covariate discriminators. Scaled like lambda_adv_pert.",
    )
    adv_gradient_penalty: float = Field(
        default=3.0,
        ge=0,
        description="Weight of the gradient penalty on the discriminators, computed as the squared gradient of the discriminator logits with respect to the basal latent (CPA's pen_adv, paper default 3).",
    )
    adv_hidden_dim: int = Field(
        default=128,
        ge=2,
        description="Width of the first hidden layer of each adversarial discriminator (CPA paper default 128).",
    )
    adv_learning_rate: float = Field(
        default=3e-4,
        gt=0,
        description="Learning rate of the separate optimiser used for the adversarial discriminators (CPA paper default 3e-4).",
    )
    adv_weight_decay: float = Field(
        default=1e-4,
        ge=0,
        description="Weight decay of the separate optimiser used for the adversarial discriminators (CPA paper default 1e-4).",
    )
    adv_warmup_epochs: int = Field(
        default=0,
        ge=0,
        description="Number of initial epochs in which the autoencoder is trained without the adversarial term; the discriminators are trained from the start.",
    )

    # --- embedding regularisation -------------------------------------------
    lambda_embedding_reg: float = Field(
        default=0.0,
        ge=0,
        description="Weight of an L2 penalty on the perturbation and covariate embeddings. High values shrink the embeddings and make the counterfactual shift vanish.",
    )

    @property
    def is_degenerate(self) -> bool:
        """Whether this configuration reduces ``Pertubix`` to ``Varix``.

        Returns:
            True if no embedding is added to the basal latent state and no
            adversarial discriminator is trained, in which case the architecture
            holds exactly the ``Varix`` parameters and the loss exactly the
            ``Varix`` terms.
        """
        return (
            not self.use_perturbation_embedding
            and not self.use_covariate_embeddings
            and self.lambda_adv_pert == 0
            and self.lambda_adv_cov == 0
        )

    @model_validator(mode="after")
    def _check_pertubix_params(self) -> "PertubixConfig":
        """Check that the annotation roles match the requested model elements.

        Returns:
            The validated config.

        Raises:
            ValueError: If a perturbation embedding or discriminator is requested
                without ``perturbation_param``, if a covariate embedding or
                discriminator is requested without ``covariate_params``, or if
                ``control_level`` is not among ``perturbation_levels``.
        """
        needs_pert = self.use_perturbation_embedding or self.lambda_adv_pert > 0
        if needs_pert and self.perturbation_param is None:
            raise ValueError(
                "perturbation_param must be set for Pertubix. Add "
                "perturbation_param=<column name> to the config, naming the "
                "metadata column that holds the perturbation label, or switch "
                "off the perturbation parts with use_perturbation_embedding=False "
                "and lambda_adv_pert=0."
            )
        needs_cov = self.use_covariate_embeddings or self.lambda_adv_cov > 0
        if needs_cov and not self.covariate_params:
            raise ValueError(
                "covariate_params must be set for Pertubix when covariate "
                "embeddings or covariate discriminators are used. Add "
                "covariate_params=[<column name>, ...] to the config, or switch "
                "the covariate parts off with use_covariate_embeddings=False "
                "and lambda_adv_cov=0."
            )
        if self.use_perturbation_embedding and self.control_level is None:
            raise ValueError(
                "control_level must be set for Pertubix when a perturbation "
                "embedding is used. It names the level of "
                f"{self.perturbation_param!r} whose embedding is held at zero."
            )
        if (
            self.perturbation_levels is not None
            and self.control_level is not None
            and self.control_level not in self.perturbation_levels
        ):
            raise ValueError(
                f"control_level {self.control_level!r} is not in "
                f"perturbation_levels {self.perturbation_levels}."
            )
        return self
