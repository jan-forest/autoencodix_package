"""Tests for the Pertubix pipeline: config, shapes, loss terms and composition."""

import numpy as np
import pandas as pd
import pytest
import torch

import autoencodix as acx
from autoencodix.configs.default_config import DataCase
from autoencodix.configs.pertubix_config import PertubixConfig
from autoencodix.data._numeric_dataset import NumericDataset
from autoencodix.data.datapackage import DataPackage
from autoencodix.losses.pertubix_loss import PertubixLoss
from autoencodix.modeling._pertubix_architecture import PertubixArchitecture
from autoencodix.utils._model_output import ModelOutput

PERT = "treatment"
COV = "tissue"
BATCH = "assay"
CONTROL = "control"
LATENT_DIM = 4
N_SAMPLES = 96
N_FEATURES = 24


def make_annotation(n_samples: int = N_SAMPLES) -> pd.DataFrame:
    """Build a fully crossed PERT x COV x BATCH annotation table.

    Args:
        n_samples: Number of samples; must be divisible by 8.

    Returns:
        Annotation DataFrame indexed by sample id.
    """
    samples = [f"s{i}" for i in range(n_samples)]
    repeats = n_samples // 8
    frame = pd.DataFrame(
        {
            PERT: ([CONTROL] * 4 + ["drugA"] * 4) * repeats,
            COV: (["liver", "liver", "lung", "lung"] * 2) * repeats,
            BATCH: (["b1", "b2"] * 4) * repeats,
        },
        index=samples,
    )
    return frame


def make_datapackage(seed: int = 0) -> DataPackage:
    """Build a small bulk DataPackage with a crossed perturbation design.

    Args:
        seed: Seed of the random expression matrix.

    Returns:
        A DataPackage with one numeric modality and the annotation.
    """
    annotation = make_annotation()
    rng = np.random.default_rng(seed)
    values = rng.normal(size=(len(annotation), N_FEATURES))
    # Give the perturbation and the covariate a real signal to learn.
    values[(annotation[PERT] == "drugA").to_numpy(), :4] += 3.0
    values[(annotation[COV] == "lung").to_numpy(), 4:8] -= 2.5
    data = pd.DataFrame(
        values,
        index=annotation.index,
        columns=[f"g{j}" for j in range(N_FEATURES)],
    )
    return DataPackage(
        multi_bulk={"rna": data}, annotation={"paired": annotation.copy()}
    )


def make_config(**overrides) -> PertubixConfig:
    """Build a small Pertubix config for the tests.

    Args:
        **overrides: Fields overriding the defaults used here.

    Returns:
        The config.
    """
    parameters = dict(
        data_case=DataCase.MULTI_BULK,
        device="cpu",
        epochs=2,
        checkpoint_interval=1,
        batch_size=16,
        latent_dim=LATENT_DIM,
        n_layers=1,
        beta=0.1,
        loss_reduction="sum",
        annotation_columns=[PERT, COV, BATCH],
        perturbation_param=PERT,
        control_level=CONTROL,
        covariate_params=[COV, BATCH],
    )
    parameters.update(overrides)
    return PertubixConfig(**parameters)


@pytest.fixture
def trained_pertubix():
    """A Pertubix pipeline trained for two epochs on the synthetic design."""
    pipeline = acx.Pertubix(data=make_datapackage(), config=make_config())
    pipeline.preprocess()
    pipeline.fit()
    pipeline.predict()
    return pipeline


# --------------------------------------------------------------------- config
class TestPertubixConfig:
    """The config must validate the annotation roles and print its schema."""

    def test_print_schema_lists_the_new_fields(self, capsys):
        PertubixConfig.print_schema()
        printed = capsys.readouterr().out
        for field in (
            "perturbation_param",
            "control_level",
            "covariate_params",
            "lambda_adv_pert",
            "lambda_adv_cov",
            "adv_gradient_penalty",
            "lambda_embedding_reg",
        ):
            assert field in printed

    def test_every_new_field_has_a_description(self):
        inherited = set(acx.Varix(config=None).config.model_fields)
        parameters = PertubixConfig.get_params()
        for name, info in parameters.items():
            if name in inherited:
                continue
            assert info["description"] != "No description available", name

    def test_missing_perturbation_param_raises(self):
        with pytest.raises(ValueError, match="perturbation_param"):
            PertubixConfig(covariate_params=[COV])

    def test_missing_covariate_params_raises(self):
        with pytest.raises(ValueError, match="covariate_params"):
            PertubixConfig(perturbation_param=PERT, control_level=CONTROL)

    def test_missing_control_level_raises(self):
        with pytest.raises(ValueError, match="control_level"):
            PertubixConfig(perturbation_param=PERT, covariate_params=[COV])

    def test_control_level_outside_levels_raises(self):
        with pytest.raises(ValueError, match="not in"):
            PertubixConfig(
                perturbation_param=PERT,
                control_level="nope",
                covariate_params=[COV],
                perturbation_levels=[CONTROL, "drugA"],
                covariate_levels={COV: ["liver", "lung"]},
            )

    def test_is_degenerate(self):
        config = PertubixConfig(
            use_perturbation_embedding=False,
            use_covariate_embeddings=False,
            lambda_adv_pert=0.0,
            lambda_adv_cov=0.0,
        )
        assert config.is_degenerate
        assert not make_config().is_degenerate


# ---------------------------------------------------------------- end to end
class TestPertubixPipeline:
    """The pipeline must run with the standard API and fill the Result."""

    def test_run_produces_latents_and_reconstructions(self):
        pipeline = acx.Pertubix(data=make_datapackage(), config=make_config())
        result = pipeline.run()
        latent = result.latentspaces.get(epoch=-1, split="test")
        assert latent.shape[1] == LATENT_DIM
        recon = result.reconstructions.get(epoch=-1, split="test")
        assert recon.shape[1] == N_FEATURES

    def test_level_vocabularies_are_filled_with_control_first(self, trained_pertubix):
        config = trained_pertubix.config
        assert config.perturbation_levels[0] == CONTROL
        assert set(config.perturbation_levels) == {CONTROL, "drugA"}
        assert config.covariate_levels == {
            COV: ["liver", "lung"],
            BATCH: ["b1", "b2"],
        }

    def test_sub_losses_hold_the_adversarial_terms(self, trained_pertubix):
        keys = set(trained_pertubix.result.sub_losses.keys())
        assert {"recon_loss", "var_loss", "adv_pert_loss", "adv_cov_loss"} <= keys

    def test_basal_and_composed_latent_have_the_same_shape_and_differ(
        self, trained_pertubix
    ):
        basal = trained_pertubix.get_latent_space(kind="basal", split="test")
        composed = trained_pertubix.get_latent_space(kind="composed", split="test")
        assert basal.shape == composed.shape
        assert list(basal.index) == list(composed.index)
        assert not np.allclose(basal.to_numpy(), composed.to_numpy())

    def test_get_latent_space_rejects_unknown_kind(self, trained_pertubix):
        with pytest.raises(ValueError, match="basal"):
            trained_pertubix.get_latent_space(kind="nonsense")

    def test_latent_components_sum_to_the_composed_latent(self, trained_pertubix):
        components = trained_pertubix.latent_components(split="test")
        assert list(components) == [
            "z basal",
            f"z basal + {PERT}",
            f"z basal + {COV}",
            f"z basal + {BATCH}",
            "z total",
        ]
        basal = components["z basal"].to_numpy()
        rebuilt = basal.copy()
        for title, frame in components.items():
            if title in ("z basal", "z total"):
                continue
            rebuilt = rebuilt + (frame.to_numpy() - basal)
        np.testing.assert_allclose(
            rebuilt, components["z total"].to_numpy(), rtol=1e-5, atol=1e-6
        )
        composed = trained_pertubix.get_latent_space(kind="composed", split="test")
        np.testing.assert_allclose(
            components["z total"].to_numpy(),
            composed.loc[components["z total"].index].to_numpy(),
            rtol=1e-5,
            atol=1e-6,
        )

    def test_latent_components_over_all_splits_covers_every_cell(
        self, trained_pertubix
    ):
        components = trained_pertubix.latent_components(split="all")
        total = sum(
            len(trained_pertubix._get_split_dataset(name).sample_ids)
            for name in ("train", "valid", "test")
        )
        assert len(components["z total"]) == total

    def test_annotations_default_to_the_perturbation_and_covariates(
        self, trained_pertubix
    ):
        labels = trained_pertubix.annotations(split="test")
        assert list(labels.columns) == [PERT, COV, BATCH]
        assert list(labels.index) == list(
            trained_pertubix.latent_components(split="test")["z basal"].index
        )

    def test_annotations_rejects_an_unknown_column(self, trained_pertubix):
        with pytest.raises(ValueError, match="not in the metadata"):
            trained_pertubix.annotations(split="test", columns=["nonsense"])

    def test_control_embedding_is_exactly_zero(self, trained_pertubix):
        embeddings = trained_pertubix.perturbation_embeddings()
        assert embeddings.index.tolist()[0] == CONTROL
        assert np.all(embeddings.loc[CONTROL].to_numpy() == 0.0)
        assert np.any(embeddings.loc["drugA"].to_numpy() != 0.0)

    def test_covariate_embeddings_cover_every_covariate(self, trained_pertubix):
        embeddings = trained_pertubix.covariate_embeddings()
        assert set(embeddings) == {COV, BATCH}
        assert embeddings[COV].shape == (2, LATENT_DIM)

    def test_save_and_load_round_trip(self, trained_pertubix, tmp_path):
        weights = next(trained_pertubix.result.model.parameters()).detach().clone()
        path = str(tmp_path / "pertubix.pkl")
        trained_pertubix.save(path, save_all=True)
        loaded = acx.Pertubix.load(path)
        assert torch.equal(next(loaded.result.model.parameters()).detach(), weights)
        assert loaded.config.perturbation_levels == (
            trained_pertubix.config.perturbation_levels
        )

    def test_generate_still_works(self, trained_pertubix):
        generated = trained_pertubix.generate(n_samples=5)
        assert generated.shape == (5, N_FEATURES)


# ------------------------------------------------------------ counterfactual
class TestCounterfactual:
    """Counterfactual decoding must be callable and must move the prediction."""

    def test_counterfactual_shapes_and_shift(self, trained_pertubix):
        out = trained_pertubix.counterfactual(
            target_perturbation="drugA", split="test", source_perturbation=CONTROL
        )
        assert set(out) == {"observed", "counterfactual", "shift", "latent"}
        assert out["observed"].shape == out["counterfactual"].shape
        assert out["latent"].shape[1] == LATENT_DIM
        # The control embedding is zero, so a control cell's observed
        # reconstruction is its basal decoding and the counterfactual must move.
        assert float(out["shift"].abs().to_numpy().mean()) > 0.0

    def test_counterfactual_of_the_observed_level_equals_the_reconstruction(
        self, trained_pertubix
    ):
        # Tier 1 of the consistency check: decoding the observed perturbation
        # counterfactually must reproduce the ordinary reconstruction.
        model = trained_pertubix._require_model()
        model.eval()
        dataset = trained_pertubix._get_split_dataset("test")
        features = torch.stack([dataset[i][1] for i in range(8)])
        sample_ids = list(dataset.sample_ids)[:8]
        pert_index, cov_index, dose = trained_pertubix._conditioning_for(
            dataset, sample_ids, features.device
        )
        model.set_conditioning(pert_index=pert_index, cov_index=cov_index, dose=dose)
        torch.manual_seed(0)
        observed = model(features).reconstruction
        torch.manual_seed(0)
        counterfactual, _ = model.counterfactual(
            features, pert_index=pert_index, cov_index=cov_index, dose=dose
        )
        assert torch.allclose(observed, counterfactual, rtol=1e-5, atol=1e-6)

    def test_counterfactual_rejects_unknown_level(self, trained_pertubix):
        with pytest.raises(ValueError, match="not a known level"):
            trained_pertubix.counterfactual(target_perturbation="drugZ")


# ------------------------------------------------------------- architecture
class TestPertubixArchitecture:
    """Composition identity, masking and the shape of the model output."""

    @staticmethod
    def _architecture(**overrides) -> PertubixArchitecture:
        config = make_config(
            perturbation_levels=[CONTROL, "drugA"],
            covariate_levels={COV: ["liver", "lung"], BATCH: ["b1", "b2"]},
            **overrides,
        )
        return PertubixArchitecture(config=config, input_dim=N_FEATURES)

    def test_forward_output_carries_the_composition(self):
        model = self._architecture()
        model.set_conditioning(
            pert_index=torch.tensor([0, 1, 1, 0]),
            cov_index={
                COV: torch.tensor([0, 1, 0, 1]),
                BATCH: torch.tensor([0, 0, 1, 1]),
            },
        )
        out = model(torch.randn(4, N_FEATURES))
        assert isinstance(out, ModelOutput)
        info = out.additional_info
        assert set(info) >= {"z_basal", "z_pert", "z_cov", "embedding_sq_norm"}
        assert torch.allclose(
            out.latentspace, info["z_basal"] + info["z_pert"] + info["z_cov"]
        )

    def test_control_rows_get_a_zero_perturbation_contribution(self):
        model = self._architecture()
        model.set_conditioning(
            pert_index=torch.tensor([0, 1]),
            cov_index={COV: torch.tensor([0, 0]), BATCH: torch.tensor([0, 0])},
        )
        out = model(torch.randn(2, N_FEATURES))
        z_pert = out.additional_info["z_pert"]
        assert torch.all(z_pert[0] == 0.0)
        assert torch.any(z_pert[1] != 0.0)

    def test_control_embedding_receives_no_gradient(self):
        model = self._architecture()
        model.set_conditioning(
            pert_index=torch.tensor([0, 1]),
            cov_index={COV: torch.tensor([0, 1]), BATCH: torch.tensor([0, 1])},
        )
        out = model(torch.randn(2, N_FEATURES))
        out.reconstruction.sum().backward()
        assert torch.all(model.pert_embedding.grad[model.control_index] == 0.0)

    def test_dose_scales_the_perturbation_embedding(self):
        model = self._architecture(dose_param="dose")
        model.set_conditioning(
            pert_index=torch.tensor([1, 1]),
            cov_index={COV: torch.tensor([0, 0]), BATCH: torch.tensor([0, 0])},
            dose=torch.tensor([1.0, 0.5]),
        )
        out = model(torch.randn(2, N_FEATURES))
        z_pert = out.additional_info["z_pert"]
        assert torch.allclose(z_pert[1], 0.5 * z_pert[0])

    def test_missing_conditioning_falls_back_to_the_basal_latent(self):
        model = self._architecture()
        model.clear_conditioning()
        with pytest.warns(UserWarning, match="without"):
            out = model(torch.randn(3, N_FEATURES))
        assert torch.equal(out.latentspace, out.additional_info["z_basal"])


# -------------------------------------------------------------------- loss
class TestPertubixLoss:
    """Loss terms, their weighting and the adversarial objective."""

    @staticmethod
    def _loss(**overrides) -> PertubixLoss:
        config = make_config(
            perturbation_levels=[CONTROL, "drugA"],
            covariate_levels={COV: ["liver", "lung"], BATCH: ["b1", "b2"]},
            **overrides,
        )
        return PertubixLoss(config=config)

    @staticmethod
    def _output(batch_size: int = 8) -> ModelOutput:
        z_basal = torch.randn(batch_size, LATENT_DIM, requires_grad=True)
        return ModelOutput(
            reconstruction=torch.randn(batch_size, N_FEATURES),
            latentspace=z_basal,
            latent_mean=torch.zeros(batch_size, LATENT_DIM),
            latent_logvar=torch.zeros(batch_size, LATENT_DIM),
            additional_info={
                "z_basal": z_basal,
                "z_pert": torch.zeros(batch_size, LATENT_DIM),
                "z_cov": torch.zeros(batch_size, LATENT_DIM),
                "embedding_sq_norm": torch.tensor(4.0),
            },
        )

    @staticmethod
    def _labels(batch_size: int = 8) -> dict:
        return {
            "pert": torch.zeros(batch_size, dtype=torch.long),
            "cov": {
                COV: torch.zeros(batch_size, dtype=torch.long),
                BATCH: torch.ones(batch_size, dtype=torch.long),
            },
        }

    def test_adversarial_terms_are_reported_negative(self):
        loss = self._loss()
        total, terms = loss(
            model_output=self._output(),
            targets=torch.randn(8, N_FEATURES),
            epoch=1,
            pertubix_labels=self._labels(),
        )
        assert terms["adv_pert_loss"].item() <= 0.0
        assert terms["adv_cov_loss"].item() <= 0.0
        assert "adv_pert_accuracy_factor" in terms

    def test_zero_lambda_disables_the_discriminators(self):
        loss = self._loss(lambda_adv_pert=0.0, lambda_adv_cov=0.0)
        assert not loss.adv_enabled
        assert loss.pert_discriminator is None
        assert len(loss.cov_discriminators) == 0

    def test_embedding_regularisation_adds_a_term(self):
        plain = self._loss(lambda_embedding_reg=0.0)
        regularised = self._loss(lambda_embedding_reg=2.0)
        output = self._output()
        targets = torch.randn(8, N_FEATURES)
        torch.manual_seed(0)
        total_plain, terms_plain = plain(
            model_output=output, targets=targets, epoch=1, pertubix_labels=None
        )
        torch.manual_seed(0)
        total_reg, terms_reg = regularised(
            model_output=output, targets=targets, epoch=1, pertubix_labels=None
        )
        assert "embedding_reg_loss" not in terms_plain
        assert terms_reg["embedding_reg_loss"].item() == pytest.approx(8.0)
        assert total_reg.item() == pytest.approx(total_plain.item() + 8.0, rel=1e-5)

    def test_warmup_suppresses_the_adversarial_term(self):
        loss = self._loss(adv_warmup_epochs=3)
        _, terms = loss(
            model_output=self._output(),
            targets=torch.randn(8, N_FEATURES),
            epoch=0,
            pertubix_labels=self._labels(),
        )
        assert terms["adv_pert_loss"].item() == 0.0
        assert terms["adv_cov_loss"].item() == 0.0

    def test_adversarial_objective_includes_the_gradient_penalty(self):
        loss = self._loss(adv_gradient_penalty=3.0)
        z_basal = torch.randn(8, LATENT_DIM, requires_grad=True)
        objective, terms = loss.adversarial_objective(z_basal, self._labels())
        assert terms["penalty"].item() > 0.0
        assert objective.item() == pytest.approx(
            terms["adv_pert"].item()
            + terms["adv_cov"].item()
            + 3.0 * terms["penalty"].item(),
            rel=1e-5,
        )

    def test_discriminator_parameters_are_separate_from_the_model(self):
        loss = self._loss()
        names = {id(parameter) for parameter in loss.discriminator_parameters()}
        model = PertubixArchitecture(config=loss.config, input_dim=N_FEATURES)
        assert names
        assert not names & {id(parameter) for parameter in model.parameters()}


# ----------------------------------------------------------------- trainer
class TestPertubixTrainerAdversarialStep:
    """The alternating step must train the discriminators and reach the encoder."""

    def test_adversarial_gradient_reaches_the_encoder(self):
        config = make_config(
            perturbation_levels=[CONTROL, "drugA"],
            covariate_levels={COV: ["liver", "lung"], BATCH: ["b1", "b2"]},
        )
        model = PertubixArchitecture(config=config, input_dim=N_FEATURES)
        loss = PertubixLoss(config=config)
        model.set_conditioning(
            pert_index=torch.tensor([0, 1, 0, 1]),
            cov_index={
                COV: torch.tensor([0, 1, 0, 1]),
                BATCH: torch.tensor([0, 0, 1, 1]),
            },
        )
        features = torch.randn(4, N_FEATURES)
        output = model(features)
        labels = {
            "pert": torch.tensor([0, 1, 0, 1]),
            "cov": {
                COV: torch.tensor([0, 1, 0, 1]),
                BATCH: torch.tensor([0, 0, 1, 1]),
            },
        }
        terms = loss.adversarial_terms(
            output.additional_info["z_basal"], labels, compute_penalty=False
        )
        (-terms["adv_pert"] - terms["adv_cov"]).backward()
        encoder_grads = [
            parameter.grad
            for name, parameter in model.named_parameters()
            if name.startswith("_mu") and parameter.grad is not None
        ]
        assert encoder_grads
        assert any(float(grad.abs().sum()) > 0.0 for grad in encoder_grads)

    def test_training_updates_the_discriminators(self):
        pipeline = acx.Pertubix(data=make_datapackage(), config=make_config())
        pipeline.preprocess()
        before = None
        pipeline.fit()
        trainer = pipeline._trainer
        assert trainer._adv_optimizer is not None
        after = next(trainer._loss_fn.discriminator_parameters()).detach().clone()
        # Rebuild an untrained discriminator with the same seed to compare.
        before = next(
            PertubixLoss(config=pipeline.config).discriminator_parameters()
        ).detach()
        assert not torch.allclose(before, after)

    def test_unknown_level_in_a_batch_is_rejected(self):
        config = make_config(
            perturbation_levels=[CONTROL],
            covariate_levels={COV: ["liver"], BATCH: ["b1"]},
            use_perturbation_embedding=False,
            lambda_adv_cov=0.0,
            use_covariate_embeddings=False,
        )
        annotation = make_annotation(16)
        dataset = NumericDataset(
            data=torch.randn(16, N_FEATURES),
            config=config,
            sample_ids=list(annotation.index),
            metadata=annotation,
        )
        from autoencodix.trainers._pertubix_trainer import PertubixTrainer
        from autoencodix.utils._result import Result

        trainer = PertubixTrainer(
            trainset=dataset,
            validset=None,
            result=Result(),
            config=config,
            model_type=PertubixArchitecture,
            loss_type=PertubixLoss,
        )
        with pytest.raises(ValueError, match="level vocabulary"):
            trainer._batch_conditioning(list(annotation.index), "train")
