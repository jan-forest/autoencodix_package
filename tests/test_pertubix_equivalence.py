"""Pertubix == Varix consistency check, tiers 1 and 2 of the requirement's 6.3.

Tier 1 is structural identity, tier 2 is forward and one-optimiser-step
agreement on a fixed batch. Tier 3 (statistical equivalence of the training
outcome over paired seeds) needs full training runs and lives in the experiment
scripts under ``experiments/pertubix_feasibility/``, not in the test suite.
"""

import pytest
import torch

from autoencodix.configs.pertubix_config import PertubixConfig
from autoencodix.configs.varix_config import VarixConfig
from autoencodix.losses.pertubix_loss import PertubixLoss
from autoencodix.losses.varix_loss import VarixLoss
from autoencodix.modeling._pertubix_architecture import PertubixArchitecture
from autoencodix.modeling._varix_architecture import VarixArchitecture

#: Hyperparameters shared by the two architectures under comparison.
COMMON = dict(
    latent_dim=8,
    n_layers=2,
    enc_factor=4,
    drop_p=0.1,
    beta=0.1,
    epochs=5,
    batch_size=16,
    loss_reduction="sum",
    reconstruction_loss="mse",
    default_vae_loss="kl",
    anneal_function="logistic-mid",
    global_seed=7,
    device="cpu",
)
#: Tolerances pre-registered in the requirement document for tier 2.
RTOL = 1e-5
ATOL = 1e-6
N_FEATURES = 40
BATCH_SIZE = 16


def degenerate_config() -> PertubixConfig:
    """Return the Pertubix config that is conceptually equivalent to Varix.

    Returns:
        A config with every embedding and adversarial contribution switched off.
    """
    return PertubixConfig(
        use_perturbation_embedding=False,
        use_covariate_embeddings=False,
        lambda_adv_pert=0.0,
        lambda_adv_cov=0.0,
        lambda_embedding_reg=0.0,
        **COMMON,
    )


@pytest.fixture
def configs():
    """A Varix config and the degenerate Pertubix config beside it."""
    return VarixConfig(**COMMON), degenerate_config()


def build_pair(configs):
    """Build a Varix and a degenerate Pertubix model from the same seed.

    Args:
        configs: The ``(VarixConfig, PertubixConfig)`` pair.

    Returns:
        The two architectures.
    """
    varix_config, pertubix_config = configs
    torch.manual_seed(0)
    varix = VarixArchitecture(config=varix_config, input_dim=N_FEATURES)
    torch.manual_seed(0)
    pertubix = PertubixArchitecture(config=pertubix_config, input_dim=N_FEATURES)
    return varix, pertubix


class TestTier1StructuralIdentity:
    """Exact structural identity between degenerate Pertubix and Varix."""

    def test_config_reports_itself_degenerate(self, configs):
        assert configs[1].is_degenerate

    def test_parameter_names_and_count_are_identical(self, configs):
        varix, pertubix = build_pair(configs)
        varix_parameters = dict(varix.named_parameters())
        pertubix_parameters = dict(pertubix.named_parameters())
        assert set(varix_parameters) == set(pertubix_parameters)
        assert sum(p.numel() for p in varix_parameters.values()) == sum(
            p.numel() for p in pertubix_parameters.values()
        )

    def test_module_graph_matches(self, configs):
        varix, pertubix = build_pair(configs)
        assert [name for name, _ in varix.named_modules()] == [
            name for name, _ in pertubix.named_modules()
        ]

    def test_no_embedding_parameters_are_created(self, configs):
        _, pertubix = build_pair(configs)
        assert pertubix.pert_embedding is None
        assert len(pertubix.cov_embeddings) == 0
        assert not pertubix.composes

    def test_state_dicts_have_the_same_keys(self, configs):
        varix, pertubix = build_pair(configs)
        assert set(varix.state_dict()) == set(pertubix.state_dict())

    def test_initialisation_is_identical(self, configs):
        varix, pertubix = build_pair(configs)
        varix_parameters = dict(varix.named_parameters())
        for name, parameter in pertubix.named_parameters():
            assert torch.equal(varix_parameters[name], parameter), name

    def test_composed_latent_equals_the_basal_latent(self, configs):
        _, pertubix = build_pair(configs)
        pertubix.eval()
        out = pertubix(torch.randn(BATCH_SIZE, N_FEATURES))
        assert torch.equal(out.latentspace, out.additional_info["z_basal"])

    def test_the_loss_has_no_adversarial_part(self, configs):
        loss = PertubixLoss(config=configs[1])
        assert not loss.adv_enabled
        assert not list(loss.discriminator_parameters())


class TestTier1ControlEmbeddingAndAdversarialPath:
    """The remaining tier-1 claims, which need the non-degenerate model."""

    @staticmethod
    def _full_config() -> PertubixConfig:
        return PertubixConfig(
            perturbation_param="pert",
            control_level="ctrl",
            covariate_params=["cov"],
            perturbation_levels=["ctrl", "drug"],
            covariate_levels={"cov": ["a", "b"]},
            **COMMON,
        )

    def test_the_control_embedding_is_exactly_zero(self):
        config = self._full_config()
        model = PertubixArchitecture(config=config, input_dim=N_FEATURES)
        with torch.no_grad():
            model.pert_embedding.add_(1.0)  # even after an update it stays zero
        weight = model.effective_pert_embedding()
        assert torch.all(weight[model.control_index] == 0.0)
        assert torch.all(weight[1] != 0.0)

    def test_counterfactual_of_the_observed_level_is_the_reconstruction(self):
        config = self._full_config()
        model = PertubixArchitecture(config=config, input_dim=N_FEATURES)
        model.eval()
        features = torch.randn(BATCH_SIZE, N_FEATURES)
        pert_index = torch.randint(0, 2, (BATCH_SIZE,))
        cov_index = {"cov": torch.randint(0, 2, (BATCH_SIZE,))}
        model.set_conditioning(pert_index=pert_index, cov_index=cov_index)
        torch.manual_seed(5)
        observed = model(features).reconstruction
        torch.manual_seed(5)
        counterfactual, _ = model.counterfactual(
            features, pert_index=pert_index, cov_index=cov_index
        )
        assert torch.allclose(observed, counterfactual, rtol=RTOL, atol=ATOL)

    def test_the_adversarial_gradient_reaches_the_encoder(self):
        config = self._full_config()
        model = PertubixArchitecture(config=config, input_dim=N_FEATURES)
        loss = PertubixLoss(config=config)
        pert_index = torch.randint(0, 2, (BATCH_SIZE,))
        cov_index = {"cov": torch.randint(0, 2, (BATCH_SIZE,))}
        model.set_conditioning(pert_index=pert_index, cov_index=cov_index)
        out = model(torch.randn(BATCH_SIZE, N_FEATURES))
        terms = loss.adversarial_terms(
            out.additional_info["z_basal"],
            {"pert": pert_index, "cov": cov_index},
            compute_penalty=False,
        )
        (-terms["adv_pert"] - terms["adv_cov"]).backward()
        total = sum(
            float(parameter.grad.abs().sum())
            for name, parameter in model.named_parameters()
            if parameter.grad is not None and name.startswith(("_encoder", "_mu"))
        )
        assert total > 0.0


class TestTier2ForwardAndStepAgreement:
    """Forward pass, loss terms and one optimiser step must agree with Varix."""

    @staticmethod
    def _batch() -> torch.Tensor:
        torch.manual_seed(123)
        return torch.randn(BATCH_SIZE, N_FEATURES)

    def test_forward_agrees(self, configs):
        varix, pertubix = build_pair(configs)
        varix.eval()
        pertubix.eval()
        batch = self._batch()
        torch.manual_seed(1)
        varix_out = varix(batch)
        torch.manual_seed(1)
        pertubix_out = pertubix(batch)
        assert torch.allclose(
            varix_out.reconstruction,
            pertubix_out.reconstruction,
            rtol=RTOL,
            atol=ATOL,
        )
        assert torch.allclose(
            varix_out.latentspace, pertubix_out.latentspace, rtol=RTOL, atol=ATOL
        )
        assert torch.allclose(
            varix_out.latent_mean, pertubix_out.latent_mean, rtol=RTOL, atol=ATOL
        )

    def test_every_loss_term_agrees(self, configs):
        varix_config, pertubix_config = configs
        varix, pertubix = build_pair(configs)
        varix.eval()
        pertubix.eval()
        batch = self._batch()
        torch.manual_seed(1)
        varix_out = varix(batch)
        torch.manual_seed(1)
        pertubix_out = pertubix(batch)

        varix_loss = VarixLoss(config=varix_config)
        pertubix_loss = PertubixLoss(config=pertubix_config)
        torch.manual_seed(2)
        varix_total, varix_terms = varix_loss(
            model_output=varix_out, targets=batch, epoch=3
        )
        torch.manual_seed(2)
        pertubix_total, pertubix_terms = pertubix_loss(
            model_output=pertubix_out, targets=batch, epoch=3
        )
        assert set(varix_terms) == set(pertubix_terms)
        assert torch.allclose(varix_total, pertubix_total, rtol=RTOL, atol=ATOL)
        for name, value in varix_terms.items():
            assert torch.allclose(
                value, pertubix_terms[name], rtol=RTOL, atol=ATOL
            ), name

    def test_one_optimiser_step_agrees(self, configs):
        varix_config, pertubix_config = configs
        varix, pertubix = build_pair(configs)
        batch = self._batch()
        varix_before = {k: v.detach().clone() for k, v in varix.named_parameters()}
        pertubix_before = {
            k: v.detach().clone() for k, v in pertubix.named_parameters()
        }
        varix_optimizer = torch.optim.AdamW(
            varix.parameters(), lr=1e-3, weight_decay=0.01
        )
        pertubix_optimizer = torch.optim.AdamW(
            pertubix.parameters(), lr=1e-3, weight_decay=0.01
        )
        varix_loss = VarixLoss(config=varix_config)
        pertubix_loss = PertubixLoss(config=pertubix_config)

        varix.train()
        torch.manual_seed(3)
        loss_value, _ = varix_loss(model_output=varix(batch), targets=batch, epoch=3)
        varix_optimizer.zero_grad()
        loss_value.backward()
        varix_optimizer.step()

        pertubix.train()
        torch.manual_seed(3)
        loss_value, _ = pertubix_loss(
            model_output=pertubix(batch), targets=batch, epoch=3
        )
        pertubix_optimizer.zero_grad()
        loss_value.backward()
        pertubix_optimizer.step()

        for name, parameter in varix.named_parameters():
            varix_delta = parameter.detach() - varix_before[name]
            pertubix_delta = (
                dict(pertubix.named_parameters())[name].detach() - pertubix_before[name]
            )
            assert torch.allclose(
                varix_delta, pertubix_delta, rtol=RTOL, atol=ATOL
            ), name
