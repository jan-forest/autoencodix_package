"""Generate ``Tutorials/PipelineTutorials/Pertubix.ipynb`` without outputs.

Keeping the notebook's source in one Python file makes it reviewable in a diff;
the notebook is then executed in place (``jupyter nbconvert --execute``) so that
it is committed with its outputs, as the other pipeline tutorials are.
"""

import json
import os

NOTEBOOK_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "Tutorials",
    "PipelineTutorials",
    "Pertubix.ipynb",
)

MARKDOWN = "markdown"
CODE = "code"

CELLS = [
    (
        MARKDOWN,
        "> **Note:** This environment variable is required for fully deterministic "
        "CuBLAS ops on CUDA >= 10.2 when `reproducible=True` is set below. Without "
        "it, PyTorch raises a `RuntimeError` instead of training deterministically. "
        "It must be set before `torch` is imported. See the "
        "[README FAQ](../../README.md#reproducibility-and-cublas_workspace_config) "
        "for details.",
    ),
    (CODE, "%env CUBLAS_WORKSPACE_CONFIG=:16:8"),
    (
        MARKDOWN,
        """# How to Train and Use Pertubix: A Compositional Perturbation Autoencoder

`Pertubix` is a variant of the `Varix` pipeline that re-implements the
**Compositional Perturbation Autoencoder** (CPA) of
[Lotfollahi et al. (2023)](https://doi.org/10.15252/msb.202211517).
Instead of learning one latent space that mixes everything, it splits the latent
state into a **basal** part that is trained to carry *no* information about the
perturbation or the covariates, and **additive embeddings** that put that
information back in before decoding.

**IMPORTANT**

> This tutorial only shows the specifics of the Pertubix pipeline. If you're
> unfamiliar with general concepts, we recommend following the
> `Getting Started - Vanillix` tutorial first.

## What You'll Learn

- What the four elements of a CPA are and how they appear in this pipeline:
  - a **basal latent state** free of perturbation and covariate information,
  - **additive embeddings** per perturbation and covariate level,
  - **adversarial discriminators** on the basal state, trained in an alternating
    scheme,
  - **counterfactual decoding**: swap the perturbation embedding and decode.
- How to build a non-confounded perturbation design from an annotated corpus.
- Which new config parameters control each of those parts
  (`perturbation_param`, `control_level`, `covariate_params`,
  `lambda_adv_pert`, `lambda_adv_cov`, `adv_gradient_penalty`,
  `lambda_embedding_reg`).
- How to read the disentanglement off the latent space, and how to call
  `counterfactual()`.""",
    ),
    (
        MARKDOWN,
        """## 1) The Loss Terms and the Adversarial Scheme

`PertubixLoss` extends the `Varix` loss. For each batch it computes:

1. **Reconstruction loss** (`recon_loss`) — how well the decoded output matches
   the input, decoded from the *composed* latent state.
2. **Variational loss** (`var_loss`) — how well the posterior matches the prior,
   exactly as in `Varix`.
3. **Adversarial perturbation loss** (`adv_pert_loss`) — the cross-entropy of a
   discriminator that tries to predict the perturbation label from the **basal**
   latent state.
4. **Adversarial covariate loss** (`adv_cov_loss`) — the same, one discriminator
   per covariate column, summed.
5. **Embedding regularisation** (`embedding_reg_loss`, off by default) — an L2
   penalty on the additive embeddings.

The autoencoder's objective is

```python
total_loss = recon_loss
             + beta * var_loss
             - lambda_adv_pert * ce_perturbation
             - lambda_adv_cov * sum(ce_covariate)
             + lambda_embedding_reg * ||embeddings||**2
```

Note the **minus** signs: the autoencoder *maximises* the discriminators' loss,
which is what pushes perturbation and covariate information out of the basal
state. The discriminators themselves *minimise* it, on the **detached** basal
state and with their own optimiser and their own learning rate
(`adv_learning_rate`), plus a gradient penalty weighted by
`adv_gradient_penalty`. The two updates alternate: every batch first updates the
autoencoder, then the discriminators. Because `adv_pert_loss` and `adv_cov_loss`
enter with a negative sign, they are stored as negative numbers; the relative
loss plot below shows their magnitude.

### The composition

With $z^{\\mathrm{basal}}_i$ the encoder output for cell $i$, $p_i$ its
perturbation level and $c_{ij}$ its level of covariate $j$, the decoded latent
state is

$$ z_i = z^{\\mathrm{basal}}_i + V^{\\mathrm{pert}}_{p_i} + \\sum_j V^{\\mathrm{cov}_j}_{c_{ij}} $$

The row of $V^{\\mathrm{pert}}$ belonging to `control_level` is held at
**exactly zero** by a mask, so for a control cell the composed latent state *is*
the basal latent state. That is also what makes the whole model collapse back to
plain `Varix` when the embeddings and adversarial weights are switched off — we
check that at the end of this tutorial.""",
    ),
    (MARKDOWN, "## Requirements 1: Be in the correct directory (execute below)"),
    (
        CODE,
        """import os

# Walk up to the repository root, i.e. the first parent that holds both
# pyproject.toml and src/autoencodix. Recognising the root by its contents
# rather than by the name of the clone keeps this working whatever the
# directory the repository was cloned into is called.
path = os.getcwd()
while not all(
    os.path.exists(os.path.join(path, part))
    for part in ("pyproject.toml", os.path.join("src", "autoencodix"))
):
    parent = os.path.dirname(path)
    if parent == path:
        raise FileNotFoundError(
            f"no repository root above {os.getcwd()}: run this notebook from "
            "inside your clone of the AUTOENCODIX repository"
        )
    path = parent
os.chdir(path)
print(f"Changed to: {os.getcwd()}")""",
    ),
    (
        MARKDOWN,
        """## 2) Building a non-confounded perturbation design

A compositional model can only learn that "perturbation" and "tissue" are
separate effects if the two are **crossed** in the data: every perturbation level
has to occur in every covariate level, with enough cells in each combination.
If `diseased` cells only ever came from lung and `normal` cells only from brain,
no additive decomposition could be identified, and the whole experiment would be
void.

We build such a design from `census_tune_split.h5ad` of the Hugging Face dataset
[autoencodix/census-large](https://huggingface.co/datasets/autoencodix/census-large)
(~177,000 human cells x 16,375 genes from the CZ CELLxGENE Census, already
`log1p`-transformed):

| Role | Column | Levels |
|---|---|---|
| perturbation (`PERT`) | `is_diseased` | `normal` (control), `diseased` |
| covariate (`COV`) | `tissue_general` | `brain`, `colon`, `lung` |
| batch (`BATCH`) | `assay` | `10x 3' v2`, `10x 3' v3` |

All 2 x 3 x 2 = 12 combinations exist in the source with at least 633 cells, so
we can draw the **same number of cells from each of them**. `is_diseased` was
chosen over `disease` because the 231 specific disease levels are tissue-specific
and therefore confounded with the covariate; `brain`, `colon` and `lung` are the
three tissues that are well filled under both assays; `assay` stands in for a
technical batch effect and is modelled as a second covariate so that we can also
probe how much batch information survives in the basal state.

> **Read this before interpreting anything below.** The "perturbation" here is a
> **condition label from an observational corpus, not a controlled perturbation
> experiment**: the diseased and the normal cells come from different donors and
> studies. Nothing in this tutorial shows that the model solves a
> perturbation-prediction task. What it shows is that the *architecture behaves
> as designed* — that the basal state loses the label, the composed state
> recovers it, and the counterfactual decoding moves the prediction.

The subsetting is committed as code in
`experiments/pertubix_feasibility/subset.py`, is seeded, and writes no data file.
To keep this tutorial quick we draw 300 cells per combination (3,600 cells); the
module's default of 600 is what the accompanying evaluation uses.""",
    ),
    (
        CODE,
        """import sys

sys.path.insert(0, os.path.join("experiments", "pertubix_feasibility"))
import subset as pertubix_subset

print("perturbation:", pertubix_subset.PERT_COLUMN,
      "| control level:", pertubix_subset.CONTROL_LEVEL)
print("covariate:   ", pertubix_subset.COV_COLUMN)
print("batch:       ", pertubix_subset.BATCH_COLUMN)
print("levels:      ", pertubix_subset.DESIGN_LEVELS)""",
    ),
    (
        CODE,
        """# Deterministic, seeded draw of the same number of cells per
# PERT x COV x BATCH combination. First call downloads ~850 MB from the Hub.
adata = pertubix_subset.build_tutorial_subset(cells_per_combination=300)
print(adata.shape)
adata.obs[[pertubix_subset.PERT_COLUMN,
           pertubix_subset.COV_COLUMN,
           pertubix_subset.BATCH_COLUMN]].head()""",
    ),
    (
        CODE,
        """# The cross-tabulation that has to be filled: every perturbation level in
# every covariate and batch level, with the same number of cells.
pertubix_subset.design_crosstab(adata.obs)""",
    ),
    (
        MARKDOWN,
        """### A note on double transformation

The source values are **already `log1p`-transformed** (the file carries
`uns['log1p']`). The AUTOENCODIX single-cell preprocessing would by default run
`scanpy`'s total-count normalisation on them, which is meaningless in log space,
and `DataInfo.log_transform` would log them a second time. We therefore set
`normalize_counts=False` and `log_transform=False` explicitly and leave only the
global `scaling="STANDARD"` (a z-score per gene) on top.""",
    ),
    (
        MARKDOWN,
        """## 3) Initialize and Run Pertubix

Beside the usual `Varix` parameters, the config needs to know **which column is
the perturbation** (`perturbation_param`), **which of its levels is the control**
(`control_level`, whose embedding stays zero) and **which columns are the
covariates** (`covariate_params`). The strength of the adversarial pressure is
set by `lambda_adv_pert` and `lambda_adv_cov`.

A word on their scale: the cross-entropy of the discriminators uses the same
reduction as the reconstruction loss, and with `loss_reduction="sum"` the
reconstruction term is a sum over ~1,500 genes. The adversarial weights are
therefore large numbers — the default of 10 makes the adversarial term a few
percent of the reconstruction term. Setting them to 0 removes the discriminators
entirely.""",
    ),
    (
        CODE,
        """import mudata

import autoencodix as acx
from autoencodix.configs.pertubix_config import PertubixConfig
from autoencodix.configs.default_config import DataCase, DataConfig, DataInfo
from autoencodix.data.datapackage import DataPackage

sc_data = DataPackage()
sc_data.multi_sc = {"multi_sc": mudata.MuData({"rna": adata})}


def general_params():
    \"\"\"Return the hyperparameters that every pipeline in this tutorial shares.

    A **fresh** ``DataConfig`` per call, deliberately: ``preprocess()`` fills the
    instance it is given with a default entry for every modality slot the
    framework knows (``rna``, ``multi_bulk``, ``annotation``, ``img``, ...), each
    marked as bulk. Handing the same instance to a second pipeline would then
    fail its validation with "All numeric datasets must be either single cell or
    bulk".
    \"\"\"
    return dict(
        data_case=DataCase.MULTI_SINGLE_CELL,
        k_filter=1500,
        latent_dim=16,
        n_layers=2,
        drop_p=0.1,
        scaling="STANDARD",
        loss_reduction="sum",
        # epochs=40,  # the setting the feasibility experiment measured
        epochs=200,  # longer run, to explore the behaviour of the implementation
        batch_size=128,
        learning_rate=0.001,
        beta=0.1,
        checkpoint_interval=10,
        global_seed=7,
        reproducible=True,
        # device stays at its default "auto": CUDA if one is available, else CPU.
        annotation_columns=pertubix_subset.annotation_columns(),
        data_config=DataConfig(
            data_info={
                "multi_sc": DataInfo(
                    is_single_cell=True,
                    data_type="NUMERIC",
                    # the source is already log1p: do not transform it twice
                    normalize_counts=False,
                    log_transform=False,
                )
            }
        ),
    )


pertubix_cfg = PertubixConfig(
    perturbation_param=pertubix_subset.PERT_COLUMN,
    control_level=pertubix_subset.CONTROL_LEVEL,
    covariate_params=[pertubix_subset.COV_COLUMN, pertubix_subset.BATCH_COLUMN],
    # the feasibility experiment measured 10.0 / 10.0 / 3.0; doubled here to
    # explore how the architecture behaves under heavier adversarial pressure
    lambda_adv_pert=10.0 * 2,
    lambda_adv_cov=10.0 * 2,
    adv_gradient_penalty=3.0 * 2,
    lambda_embedding_reg=0.0,
    **general_params(),
)

pertubix = acx.Pertubix(data=sc_data, config=pertubix_cfg)""",
    ),
    (
        MARKDOWN,
        "All Pertubix parameters with their defaults and descriptions are available "
        "as usual:",
    ),
    (
        CODE,
        """PertubixConfig.print_schema(
    filter_params=[
        "perturbation_param",
        "control_level",
        "covariate_params",
        "dose_param",
        "lambda_adv_pert",
        "lambda_adv_cov",
        "adv_gradient_penalty",
        "lambda_embedding_reg",
        "adv_warmup_epochs",
        "use_perturbation_embedding",
        "use_covariate_embeddings",
    ]
)""",
    ),
    (CODE, "result = pertubix.run()"),
    (
        MARKDOWN,
        """#### 3.1) Obtain Results

This works as for the other pipelines, but we have the two additional
adversarial sub-losses, plus the discriminators' accuracies, which are recorded
as `*_factor` entries (the value of the last batch of the epoch, not an average):""",
    ),
    (CODE, "sorted(result.sub_losses.keys())"),
    (
        MARKDOWN,
        """#### 3.2) Visualize Results

The relative loss plot shows how much of the objective each term accounts for.
`PertubixVisualizer` plots the magnitude of the two adversarial terms, since they
enter the objective with a negative sign.""",
    ),
    (CODE, 'pertubix.visualizer.show_loss(plot_type="relative")'),
    (
        CODE,
        "pertubix.show_result(params=[pertubix_subset.PERT_COLUMN, "
        "pertubix_subset.COV_COLUMN])",
    ),
    (
        MARKDOWN,
        """## 4) The disentanglement: taking the latent space apart

This is the plot the whole architecture exists for. The composed latent state is
a **sum**,

$$ z_i = z^{\\mathrm{basal}}_i + V^{\\mathrm{pert}}_{p_i} + \\sum_j V^{\\mathrm{cov}_j}_{c_{ij}} $$

so it can be plotted one addend at a time. `show_latent_components()` does
exactly that: one UMAP panel for the basal state, one for the basal state plus
each single embedding, and one for the total. Every row re-colours the *same*
projections by one annotation.

How to read it:

- **z basal** — the encoder output alone. Coloured by the perturbation it should
  look **mixed**: the adversarial discriminators have been pushing that
  information out of it.
- **z basal + \\<factor\\>** — what that one embedding does on its own. Because the
  model is additive, adding an embedding replicates the basal cloud once per
  level of that factor and shifts the copies apart, so this panel isolates the
  effect of a single factor.
- **z total** — the basal state plus *all* embeddings, i.e. what the decoder
  actually sees.

The embeddings are **not** plotted on their own: an embedding takes only as many
distinct values as its factor has levels, so its projection would be a handful of
points carrying nothing beyond the embedding table. Use
`perturbation_embeddings()` and `covariate_embeddings()` to look at those
directly (section 6).

Two conventions worth knowing. Every panel uses the posterior mean rather than a
sample from it, because the `Varix` encoder clamps `logvar` from below and a
sampled latent therefore always carries noise of unit scale. And each panel is
projected independently, so positions compare *within* a panel, not between
panels.""",
    ),
    (
        CODE,
        """pertubix.show_latent_components(split="all")""",
    ),
    (
        MARKDOWN,
        """The rows are the perturbation and the covariates by default; pass `color_by=`
to colour by any other metadata column, and `split=` to restrict the figure to
one split. The pieces are available as plain DataFrames too, if you would rather
plot them yourself:

```python
components = pertubix.latent_components(split="test")
list(components)        # panel titles, in order
components["z basal"]   # (n_cells, latent_dim), indexed by sample id
```

If you only care about one factor, `show_basal_vs_composed()` is the two-panel
short form. With `shared_projection=True` both panels use the UMAP fitted on the
composed space, so they are directly comparable:""",
    ),
    (
        CODE,
        """pertubix.visualizer.show_basal_vs_composed(
    basal=pertubix.get_latent_space(kind="basal", split="test"),
    composed=pertubix.get_latent_space(kind="composed", split="test"),
    labels=pertubix.annotations(split="test")[pertubix_subset.PERT_COLUMN],
    label_name=pertubix_subset.PERT_COLUMN,
    shared_projection=True,
)""",
    ),
    (
        MARKDOWN,
        """Visual impressions are easy to over-read, so let us put a number on it. We fit
a plain logistic regression on the **training** split's latent coordinates and
score it on the **test** split. For a disentangled basal state the balanced
accuracy should sit near chance (0.5 for the two perturbation levels, 1/3 for the
three tissues); for the composed state it should be well above it.""",
    ),
    (
        CODE,
        """import warnings

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

# scipy >= 1.15 no longer accepts lbfgs' "iprint" option, which this scikit-learn
# still passes; the warning says nothing about the fit and only clutters the
# output below.
warnings.filterwarnings("ignore", message="Unknown solver options: iprint")


def probe(kind, column):
    \"\"\"Balanced accuracy of predicting `column` from the `kind` latent space.\"\"\"
    train = pertubix.get_latent_space(kind=kind, split="train")
    test = pertubix.get_latent_space(kind=kind, split="test")
    train_y = pertubix.result.datasets.train.metadata.loc[train.index, column]
    test_y = pertubix.result.datasets.test.metadata.loc[test.index, column]
    scaler = StandardScaler().fit(train.to_numpy())
    model = LogisticRegression(max_iter=2000).fit(
        scaler.transform(train.to_numpy()), train_y.astype(str)
    )
    predicted = model.predict(scaler.transform(test.to_numpy()))
    return balanced_accuracy_score(test_y.astype(str), predicted)


rows = []
for column in pertubix_subset.annotation_columns()[:3]:
    n_levels = pertubix.result.datasets.train.metadata[column].nunique()
    rows.append(
        {
            "label": column,
            "chance": round(1 / n_levels, 3),
            "basal": round(probe("basal", column), 3),
            "composed": round(probe("composed", column), 3),
        }
    )
pd.DataFrame(rows).set_index("label")""",
    ),
    (
        MARKDOWN,
        """## 5) Counterfactual prediction

`counterfactual()` takes the cells of one split, keeps their basal state and
their covariates, and decodes them with the embedding of a **different**
perturbation. Below we take the control cells of the test split and ask what they
would look like had they been `diseased`.

Because the control embedding is exactly zero, the "observed" reconstruction of a
control cell is the decoding of its basal state plus its covariates, so the
difference between the two is precisely the effect of the perturbation
embedding.""",
    ),
    (
        CODE,
        """cf = pertubix.counterfactual(
    target_perturbation="diseased",
    split="test",
    source_perturbation=pertubix_subset.CONTROL_LEVEL,
)
print({name: frame.shape for name, frame in cf.items()})
print("mean absolute shift (scaled expression):",
      round(float(cf["shift"].abs().to_numpy().mean()), 4))""",
    ),
    (
        CODE,
        """gene_names = (
    adata.var.loc[cf["shift"].columns, "feature_name"]
    if "feature_name" in adata.var.columns
    else cf["shift"].columns
)
pertubix.visualizer.show_counterfactual_shift(
    cf["shift"], top_n=20, gene_names=list(gene_names)
)""",
    ),
    (
        MARKDOWN,
        "The learned embeddings themselves are available too. The control row is "
        "exactly zero by construction:",
    ),
    (
        CODE,
        """embeddings = pertubix.perturbation_embeddings()
print("control row is exactly zero:",
      bool((embeddings.loc[pertubix_subset.CONTROL_LEVEL] == 0).all()))
embeddings.round(3)""",
    ),
    (
        MARKDOWN,
        """## 6) Comparison against `Varix` and `Supervisix`

We now run the plain `Varix` and the metadata-aware `Supervisix` on **the same
data with the same general parameters**, and compare what the three latent spaces
contain. `Supervisix` gets the perturbation as its `class_param`, which is the
closest thing it has to a perturbation-aware objective — note that it pulls the
classes *apart*, which is the opposite of what the Pertubix basal state is for.""",
    ),
    (
        CODE,
        """from autoencodix.configs.varix_config import VarixConfig
from autoencodix.configs.supervisix_config import SupervisixConfig

varix = acx.Varix(data=sc_data, config=VarixConfig(**general_params()))
varix_result = varix.run()

supervisix = acx.Supervisix(
    data=sc_data,
    config=SupervisixConfig(
        class_param=pertubix_subset.PERT_COLUMN,
        gamma_class_separation=20.0,
        delta_class_cohesion=70.0,
        **general_params(),
    ),
)
supervisix_result = supervisix.run()""",
    ),
    (
        CODE,
        """import numpy as np
import torch


def encode(pipeline, split):
    \"\"\"Posterior mean of a pipeline's own latent space, for a fair comparison.\"\"\"
    model = pipeline.result.model
    dataset = getattr(pipeline.result.datasets, split)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(dataset.sample_ids), 128):
            stop = min(start + 128, len(dataset.sample_ids))
            features = torch.stack(
                [dataset[i][1] for i in range(start, stop)]
            ).to(device=device, dtype=dtype)
            mu, _ = model.encode(features)
            chunks.append(mu.cpu().numpy())
    return pd.DataFrame(np.concatenate(chunks), index=list(dataset.sample_ids))


def probe_frames(train, test, pipeline, column):
    \"\"\"Balanced accuracy of predicting `column` from given latent frames.\"\"\"
    train_y = pipeline.result.datasets.train.metadata.loc[train.index, column]
    test_y = pipeline.result.datasets.test.metadata.loc[test.index, column]
    scaler = StandardScaler().fit(train.to_numpy())
    model = LogisticRegression(max_iter=2000).fit(
        scaler.transform(train.to_numpy()), train_y.astype(str)
    )
    predicted = model.predict(scaler.transform(test.to_numpy()))
    return balanced_accuracy_score(test_y.astype(str), predicted)


comparison = []
for name, pipeline in [("Varix", varix), ("Supervisix", supervisix)]:
    train, test = encode(pipeline, "train"), encode(pipeline, "test")
    comparison.append(
        {
            "model": name,
            "latent": "standard",
            **{
                column: round(probe_frames(train, test, pipeline, column), 3)
                for column in pertubix_subset.annotation_columns()[:3]
            },
        }
    )
for kind in ("composed", "basal"):
    comparison.append(
        {
            "model": "Pertubix",
            "latent": kind,
            **{
                column: round(probe(kind, column), 3)
                for column in pertubix_subset.annotation_columns()[:3]
            },
        }
    )
pd.DataFrame(comparison).set_index(["model", "latent"])""",
    ),
    (
        MARKDOWN,
        """Read the table by column. `Varix` and `Supervisix` keep the perturbation, the
tissue and the assay readable in their single latent space — they have no reason
not to. `Pertubix` splits that: its **composed** latent space is at least as
readable as theirs, while its **basal** latent space is markedly less so. That
gap, not any accuracy number, is what the architecture buys.

A caveat worth stating: a single run per model on one small subset is not a
benchmark. The accompanying evaluation repeats this over several seeds; the
numbers there carry spreads, and being *better* than the baselines was never the
goal.""",
    ),
    (
        CODE,
        """recon_rows = []
for name, pipeline in [
    ("Varix", varix),
    ("Supervisix", supervisix),
    ("Pertubix", pertubix),
]:
    dataset = pipeline.result.datasets.test
    reconstruction = pipeline.result.reconstructions.get(epoch=-1, split="test")
    targets = torch.stack(
        [dataset[i][1] for i in range(len(dataset.sample_ids))]
    ).cpu().numpy()
    recon_rows.append(
        {
            "model": name,
            "test MSE": round(
                float(np.mean((np.asarray(reconstruction) - targets) ** 2)), 4
            ),
        }
    )
pd.DataFrame(recon_rows).set_index("model")""",
    ),
    (
        MARKDOWN,
        """## 7) The consistency check: `Pertubix` with everything off *is* `Varix`

A compositional model that silently changed the base architecture would be hard
to trust, so the pipeline is built so that switching off every embedding and
every adversarial weight leaves exactly the `Varix` model behind. Here are the
first two of the three tiers this is checked in (the third, statistical
equivalence over paired training runs, needs full runs and lives in the
evaluation scripts):

1. **structural identity** — same parameter names, same parameter count, same
   module graph, and a composed latent state that *is* the basal one;
2. **forward and one-step agreement** — same initialisation, `eval()` mode, one
   fixed batch: the reconstruction and every loss term agree to
   `rtol=1e-5`.""",
    ),
    (
        CODE,
        """from autoencodix.losses.pertubix_loss import PertubixLoss
from autoencodix.losses.varix_loss import VarixLoss
from autoencodix.modeling._pertubix_architecture import PertubixArchitecture
from autoencodix.modeling._varix_architecture import VarixArchitecture

CHECK = dict(
    latent_dim=16, n_layers=2, drop_p=0.1, beta=0.1, epochs=40,
    batch_size=128, loss_reduction="sum", global_seed=7, device="cpu",
)
varix_cfg_check = VarixConfig(**CHECK)
degenerate_cfg = PertubixConfig(
    use_perturbation_embedding=False,
    use_covariate_embeddings=False,
    lambda_adv_pert=0.0,
    lambda_adv_cov=0.0,
    **CHECK,
)
print("config reports itself degenerate:", degenerate_cfg.is_degenerate)

n_features = 1500
torch.manual_seed(0)
varix_model = VarixArchitecture(config=varix_cfg_check, input_dim=n_features)
torch.manual_seed(0)
degenerate_model = PertubixArchitecture(
    config=degenerate_cfg, input_dim=n_features
)

varix_params = dict(varix_model.named_parameters())
degenerate_params = dict(degenerate_model.named_parameters())
print("same parameter names:", set(varix_params) == set(degenerate_params))
print("same parameter count:",
      sum(p.numel() for p in varix_params.values()),
      sum(p.numel() for p in degenerate_params.values()))
print("same module graph:",
      [n for n, _ in varix_model.named_modules()]
      == [n for n, _ in degenerate_model.named_modules()])
print("identical initialisation:",
      all(torch.equal(varix_params[k], degenerate_params[k])
          for k in varix_params))""",
    ),
    (
        CODE,
        """varix_model.eval()
degenerate_model.eval()
batch = torch.randn(128, n_features)

torch.manual_seed(1)
varix_out = varix_model(batch)
torch.manual_seed(1)
degenerate_out = degenerate_model(batch)

print("composed latent IS the basal latent:",
      torch.equal(degenerate_out.latentspace,
                  degenerate_out.additional_info["z_basal"]))
print("reconstruction agrees (rtol=1e-5):",
      torch.allclose(varix_out.reconstruction, degenerate_out.reconstruction,
                     rtol=1e-5, atol=1e-6))

torch.manual_seed(2)
varix_total, varix_terms = VarixLoss(config=varix_cfg_check)(
    model_output=varix_out, targets=batch, epoch=3
)
torch.manual_seed(2)
deg_total, deg_terms = PertubixLoss(config=degenerate_cfg)(
    model_output=degenerate_out, targets=batch, epoch=3
)
print("same loss terms:", set(varix_terms) == set(deg_terms))
print("total loss agrees:",
      torch.allclose(varix_total, deg_total, rtol=1e-5, atol=1e-6),
      float(varix_total.detach()), float(deg_total.detach()))""",
    ),
    (
        MARKDOWN,
        """## 8) Save and Load

There are no `Pertubix`-specific steps here; see the
`Getting Started - Vanillix` tutorial for details. Note that the adversarial
discriminators belong to the loss, not to the model, and are therefore not part
of the saved model — a loaded pipeline can encode, decode and predict
counterfactually, but training it further starts its discriminators afresh.""",
    ),
    (
        CODE,
        """import glob

outpath = os.path.join("tutorial_res", "pertubix")
pertubix.save(file_path=outpath, save_all=True)
print("files:", sorted(glob.glob(os.path.join("tutorial_res", "pertubix*"))))

pertubix_loaded = acx.Pertubix.load(outpath)
_ = pertubix_loaded.predict(data=pertubix.result.datasets)
print("loaded perturbation levels:", pertubix_loaded.config.perturbation_levels)
pertubix_loaded.perturbation_embeddings().round(3)""",
    ),
    (
        MARKDOWN,
        """## Summary

- `Pertubix` adds a **basal / composed** split to the `Varix` latent space, with
  **additive embeddings** per perturbation and covariate level and a zero
  embedding for the control level.
- **Adversarial discriminators** on the basal state, trained in an alternating
  scheme with their own optimiser and a gradient penalty, are what keeps the
  basal state free of that information; `lambda_adv_pert` and `lambda_adv_cov`
  set how hard they push.
- `get_latent_space(kind=...)` gives you either latent space, and
  `counterfactual()` decodes cells under a perturbation they were never observed
  under.
- With all of that switched off the pipeline *is* `Varix`, which is checked
  structurally and numerically rather than asserted.
- The perturbation used here is a condition label from an observational corpus.
  Treat the tutorial as a demonstration that the architecture behaves as
  designed, not as evidence about disease biology.""",
    ),
]


def build() -> None:
    """Write the notebook with empty outputs to :data:`NOTEBOOK_PATH`."""
    cells = []
    for kind, source in CELLS:
        lines = source.split("\n")
        source_lines = [line + "\n" for line in lines[:-1]] + [lines[-1]]
        cell = {
            "id": "cell-%02d" % len(cells),
            "cell_type": kind,
            "metadata": {},
            "source": source_lines,
        }
        if kind == CODE:
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as handle:
        json.dump(notebook, handle, indent=1)
        handle.write("\n")
    print(f"wrote {NOTEBOOK_PATH} with {len(cells)} cells")


if __name__ == "__main__":
    build()
