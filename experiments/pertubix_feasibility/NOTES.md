# Pertubix feasibility experiment — working notes

Append-only lab notebook for issue #218. Timestamps are UTC and are taken from
the corresponding entries in `experiment_log-tools/out/notes.jsonl` (field `t`),
so that this file and the instrument log can be checked against each other.

**No measured quantity is written out here.** Run times, token counts and costs
live in the generated files and are cited as `file#field` in
[`REPORT.md`](REPORT.md) and [`cost_interpretation.md`](cost_interpretation.md).

---

## Phase A — context warm-up

### 2026-12-23 11:53:08 — milestone: sources read

Read in full before writing any code: the paper (Lotfollahi et al. 2023,
[doi:10.15252/msb.202211517](https://doi.org/10.15252/msb.202211517)), the
reference implementation (`theislab/CPA`: `_module.py`, `_task.py`, `_utils.py`),
and the AUTOENCODIX base classes (`_base_pipeline.py`, `_base_trainer.py`,
`_general_trainer.py`, `_varix_architecture.py`, `varix_loss.py`,
`general_preprocessor.py`, `_sc_filter.py`) plus `Supervisix` as the closest
precedent for a metadata-aware pipeline.

### 2026-12-23 11:53:08 — decision: the data design

Source: `census_tune_split.h5ad` of the HF dataset `autoencodix/census-large`
(177,077 cells × 16,375 genes). The design is **fully crossed 2 × 3 × 2**:

| Role | Column | Levels |
|---|---|---|
| perturbation | `is_diseased` | `normal` (control), `diseased` |
| covariate | `tissue_general` | `brain`, `colon`, `lung` |
| batch (second covariate) | `assay` | `10x 3' v2`, `10x 3' v3` |

All 12 combinations exist in the source with ≥ 633 cells, so the subset draws
the **same number of cells from every combination** (600 for the evaluation,
300 for the tutorial). The printed cross-tabulation in the tutorial shows every
cell of the design equally filled, i.e. the design is not confounded: no
perturbation level is tied to a tissue or an assay.

Downstream label for the §6.1 utility probe: `cell_type`.
Reserved for the §6.4 stretch goal: the combination `diseased × colon`.

The subsetting is committed as code in [`subset.py`](subset.py), is seeded
(`SUBSET_SEED = 218`), draws in a fixed combination order with
`np.random.default_rng`, and returns sorted cell ids, so it is deterministic.

### 2026-12-23 11:53:08 — decision: designs rejected, and why

- **`disease` as the perturbation** (231 levels): the specific disease levels are
  tissue-specific, so the perturbation would be confounded with the covariate —
  exactly what §2.2 forbids. `is_diseased` is the coarse, crossable version of it.
- **`blood` as a third tissue**: `diseased × blood × 10x 3' v2` has only 160
  cells, which would break the balance.
- **`sex` as the covariate with `assay` held fixed**: would leave no technical
  factor to probe for leakage, and the batch probe is one of the three §6.3
  equivalence metrics.
- **`donor_id` / `dataset_id` as the batch factor**: 532 and 8,289 levels — far
  outside the "2–4 levels, well filled" requirement.

### 2026-12-23 11:53:08 — information gap: the values are already `log1p`

`uns['log1p']` is present in the source and the maximum value of the built subset
is 10.37, both consistent with `log1p` counts. AUTOENCODIX's
`DataInfo.log_transform` defaults to `False` (safe), but `normalize_counts`
defaults to `True`, which would run `scanpy.pp.normalize_total` **on log-space
values**. Both are therefore set explicitly to `False` in
[`common.py`](common.py) and in the tutorial, leaving only the global
`scaling="STANDARD"` on top. This is a default that silently does the wrong
thing for pre-transformed single-cell data; it is worth a line in the package
docs.

### 2026-12-23 11:55:19–11:55:20 — information gaps in the paper

Five places where the paper alone was not sufficient to re-implement the method
and the reference code had to decide:

1. **Gradient penalty.** Table 1 lists a discriminator hyperparameter "Gradient
   penalty" (default 3) that the text never describes. Only
   `_task.py::adversarial_loss` shows what it is: an R1-style penalty
   `grad(predictions.sum(), z_basal)² .mean()` added to the discriminator loss.
   Implemented as `adv_gradient_penalty`.
2. **"Number of learning steps" (default 3).** Undefined in the text. The code
   shows it is a batch cycle: batches with `batch_idx % adv_steps != 0` update
   *only* the discriminators and the remaining one updates the autoencoder. The
   code also offers `adv_steps=None`, where both are updated every batch.
3. **"Regularization strength" (default 5).** Never tied to the λ of the
   adversarial term in the text; only `reg_adv` in the code identifies it. How λ
   is shared across the per-covariate terms is left ambiguous; this
   implementation gives the perturbation and the covariates one weight each
   (`lambda_adv_pert`, `lambda_adv_cov`), the latter shared over all covariate
   columns.
4. **Deterministic vs. variational.** The paper states a *deterministic*
   autoencoder with a Gaussian NLL and calls a variational version future work;
   the reference code defaults to a non-variational encoder with an NB
   likelihood and offers a variational option. Neither matches AUTOENCODIX
   `Varix` (VAE with MSE/KL), which the requirement document names as the base.
   Pertubix is therefore a *variational* CPA — a deliberate departure from both
   sources, forced by the host architecture, and the main reason the numbers
   here are not comparable to the paper's.
5. **Embedding regularisation.** The paper explicitly states the embeddings are
   *not* normalised or regularised; the reference code only applies optimiser
   weight decay. The `lambda_embedding_reg` knob that §6.2 asks to sweep has no
   counterpart in either source and is an addition of this re-implementation.

### Where a human would have been asked (phase A)

- **Which column is "the perturbation".** The corpus has no perturbation in the
  experimental sense. `is_diseased` is a *condition label from an observational
  corpus*: the diseased and normal cells come from different donors and studies,
  so the "perturbation effect" the model learns is confounded with everything
  else that differs between those donors. I would have asked whether this is
  acceptable as a mechanics demonstration. I proceeded on the reading that §2.2
  ("you choose which column is the perturbation") authorises it, and said so
  plainly in the tutorial and the report rather than letting the framing imply a
  perturbation experiment.
- **Variational or deterministic.** §3 fixes the file layout and §4 fixes `Varix`
  as the base, which forces the variational choice; I would have liked that
  confirmed, since it is the one place where the re-implementation cannot match
  the paper.

---

## Phase B — core implementation

### 2026-12-23 12:11:49 — milestone: the pipeline runs end to end

`PertubixConfig`, `PertubixArchitecture`, `PertubixLoss`, `PertubixTrainer`,
`Pertubix` and `PertubixVisualizer` implemented;
`acx.Pertubix(data=..., config=...).run()` completes on the tutorial subset and
all 420 pre-existing fast tests still pass.

Mapping of the four non-negotiable elements onto the code:

| Element | Where |
|---|---|
| basal latent free of perturbation/covariate information | `PertubixArchitecture.get_basal_latent`; `additional_info["z_basal"]` |
| additive embeddings per perturbation and covariate level | `pert_embedding`, `cov_embeddings`, `_compose()` |
| adversarial discriminators with an alternating scheme | `PertubixLoss.adversarial_terms/adversarial_objective` + `PertubixTrainer.pertubix_adv_hook` |
| counterfactual decoding | `PertubixArchitecture.counterfactual`, `Pertubix.counterfactual` |

### 2026-12-23 12:11:49 — decision: the one shared-code change (justified)

Two **no-op hooks** added to `src/autoencodix/trainers/_general_trainer.py`, in
the style of the existing `supervisix_*_hook` / `maskix_hook` that §4 names as
the precedent:

- `pertubix_forward_hook(model, x, sample_ids, dataset_type) -> ModelOutput`,
  defaulting to `return model(x)`, used at the three existing forward call sites
  (`_train_epoch`, `_validate_epoch`, `predict`).
- `pertubix_adv_hook(model_output, sample_ids, epoch) -> None`, a no-op, called
  immediately after the existing `self._ontix_hook(...)`.

Why both are needed: the conditioning of a batch (which perturbation and
covariate level each cell has) is only knowable from `sample_ids`, which the base
trainer does not pass to the model; and the discriminator update has to happen
once per batch after the autoencoder step. Diff: 42 insertions, 3 deletions.
Every default preserves the previous behaviour exactly, which the unchanged
pre-existing test suite confirms.

Everything else touched outside the new files is **export-only**: `Pertubix` in
`__init__.py`, `PertubixConfig` in `configs/__init__.py`, `PertubixTrainer` in
`trainers/__init__.py`, `PertubixVisualizer` in `visualize/__init__.py`,
`PertubixArchitecture` in `modeling/__init__.py`, `PertubixLoss` in
`utils/_losses.py`; plus two `mkdocs.yml` nav entries, the `docs/api/pertubix.md`
stub and one README table row with a short section. No protected file was
changed and no existing test was edited. No new dependency.

### 2026-12-23 12:11:49 — decision: deviation from the reference's alternation

CPA's batch-level `adv_steps=3` alternation (two of every three batches update
*only* the discriminators) would require **skipping the autoencoder's optimizer
step**, which a no-op hook in `GeneralTrainer` cannot express — and expressing it
would mean changing the training loop itself, i.e. protected shared logic.
Implemented instead the reference code's own `adv_steps=None` variant: every
batch does one autoencoder update against the negated discriminator loss, then
one discriminator update on the **detached** basal latent, with its own `AdamW`
(`adv_learning_rate`, `adv_weight_decay`) and the gradient penalty. This is a
documented option of the reference implementation rather than an invention, and
it keeps the shared change to two no-op hooks.

### 2026-12-23 12:11:49 — decision: discriminators live in the loss, not the model

`PertubixLoss` owns `pert_discriminator` and `cov_discriminators`. The reason is
mechanical: `BaseTrainer` builds exactly one `AdamW` over
`self._model.parameters()`. Had the discriminators been submodules of the
architecture, that single optimiser would have updated them *in the same
direction as* the autoencoder's objective — i.e. trained them to be *worse* —
which is the opposite of the adversarial game. Keeping them in the loss gives
them a separate optimiser without touching `BaseTrainer`. A visible consequence,
stated in the tutorial: the discriminators are not part of the saved model, so a
loaded pipeline can encode, decode and predict counterfactually, but resuming
training starts its discriminators afresh.

### 2026-12-23 12:11:49 — decision: the λ defaults, after a pilot

A 3-epoch pilot at `lambda_adv_pert = lambda_adv_cov = 100` was degenerate: with
`loss_reduction="sum"` the adversarial term exceeded the reconstruction term and
drove the discriminator cross-entropy to ≈ 7, i.e. *confidently wrong*
predictions, which is what the autoencoder gets rewarded for when the weight is
too large. Defaults lowered to **10.0**, where the adversarial term is a few
percent of the reconstruction term. The defaults were **not** re-tuned after
seeing the §6.1 numbers, to keep the sweep honest.

### Dead ends and false starts (phase B)

- **Backed sparse subsetting.** `adata[positions].to_memory()` on the backed
  source fails with `AttributeError: 'backed_csr_matrix' object has no attribute
  '_validate_indices'` (anndata 0.10.8 + scipy 1.18), and the non-raising path
  silently yields `X = None`. Dead end; replaced by `_read_csr_rows()`, which
  reads `X/indptr`, `X/data` and `X/indices` directly through `h5py`. Side
  benefit: peak memory stays at the subset's size.
- **Metadata shape.** `Pertubix` first raised "needs sample metadata" for bulk
  DataPackages, because the general preprocessor hands single-cell datasets a
  `DataFrame` but bulk datasets a `{"paired": DataFrame}` dict. Fixed with a
  `resolve_metadata()` helper used in all three places that read metadata, so the
  pipeline is not silently single-cell-only.
- **`save()` crash.** `_pickle.PicklingError: Can't pickle sentinel` on save,
  traced by dill-pickling each trainer attribute in turn: the culprit was my
  `_adv_optimizer`, since the base `purge()` clears `_optimizer` but knows
  nothing of mine. Fixed with a `PertubixTrainer.purge()` override.

---

## Phase C — tests, evaluation, tutorial

### 2026-12-23 12:27:25 — fix (attempt 1): the §6.1 comparison probed the wrong latent

`evaluate_run` compared pipelines through `model.encode()`, which for Pertubix
returns the **basal** latent — so the `leakage` and `leakage_basal` columns came
out identical and Pertubix looked artificially disentangled on the column meant
to be comparable across models. The latent that is comparable to Varix's is the
**composed** one, since that is what Pertubix decodes and reports. `evaluate_run`
now probes the composed latent as the main one and reports the basal latent
beside it. `metrics.json` was deleted and block 6.1 restarted from scratch rather
than patched.

### 2026-12-23 12:28:00 — decision: pre-registered predictions for §6.2

Stated **before** any sweep run (see `notes.jsonl` seq 14):

- **P1** — raising `lambda_adv_pert` over 0 → 10 → 100 lowers the balanced
  accuracy of the PERT probe on the basal latent monotonically.
- **P2** — raising `lambda_adv_cov` over 0 → 10 → 100 lowers the balanced
  accuracy of the COV and BATCH probes on the basal latent monotonically.
- **P3** — raising `lambda_embedding_reg` over 0 → 0.1 → 10 shrinks the
  perturbation and covariate embedding norms monotonically, and shrinks the mean
  absolute counterfactual shift with them.
- **P4** — varying `beta` over 0.01 → 0.1 → 1.0 reproduces the known `Varix`
  trade-off: the test reconstruction MSE rises monotonically while the
  variational loss term falls.

Outcomes are recorded further down, after the sweep.

### 2026-12-23 12:28:00 — decision: pre-registered margin for §6.3 tier 3

Restating the requirement document, fixed before any equivalence run: with `s`
the per-seed standard deviation of the Varix runs on a metric, equivalence holds
if `|mean(Pertubix_degenerate) − mean(Varix)| ≤ 0.5·s` **and** every paired
per-seed difference satisfies `|Δᵢ| ≤ 2·s`. Metrics: `test_mse` and the PERT and
COV leakage probes. n = 5 paired seeds (1…5). This margin was not changed after
seeing data.

### Decision: all probes use the posterior mean

`VarixArchitecture.encode` clamps `logvar` to `[0.01, 20]`, so a *sampled* latent
always carries noise of roughly unit scale — which would dominate any probe of a
16-dimensional latent space. Every leakage probe, every latent plot and every
counterfactual therefore uses the posterior mean (`use_mean=True`). This is
documented in the docstrings and applied identically to all three pipelines, so
the comparison stays fair.

### 2026-12-23 — milestone: block 6.1 complete

5 Varix + 3 Supervisix + 3 Pertubix seeds on identical data and identical
general hyperparameters. Numbers in [`metrics.json`](metrics.json), tabulated by
`python experiments/pertubix_feasibility/make_tables.py --block 6.1`.

### 2026-12-23 — observation: block 6.2 outcome against the pre-registration

*(This paragraph describes the sweep as finally measured, after the
reproducibility fix recorded further down; the discarded pre-fix sweep is in the
notes log at seq 17.)*

P1 and P2 held, monotonically and well outside the seed spread. P3 held in
direction at all three values, but the step from `0` to `0.1` is inside the
per-seed spread, so only the step to `10` is a resolved effect: the penalty has
a threshold below which it does nothing. P4 held once the reported
quantity is read correctly — `var_loss` as recorded is the **β-weighted** term
(`varix_loss.py`, the returned dict multiplies by `effective_beta`), so the
regularisation term proper is proportional to `var_loss / beta`, and that falls
monotonically while the test MSE rises. Full numbers and the prediction table are
in [`REPORT.md`](REPORT.md).

An unpredicted side effect, recorded because it is the kind of thing a sweep is
for: at `lambda_embedding_reg = 10` the basal covariate and batch leakage *rises*.
Shrinking the embeddings leaves the covariate information with nowhere to go but
the basal state, where it then fights the adversary. The two regularisers pull
against each other.

### 2026-12-23 — milestone: block 6.3 tier 3 passed

All five paired seeds, all three pre-registered metrics, and the gaps were not
merely inside the margin but **exactly zero**: the degenerate Pertubix reproduced
the Varix runs bit for bit, seed by seed. Together with the tier-1 and tier-2
tests in `tests/test_pertubix_equivalence.py`, the reduction to `Varix` is
demonstrated rather than asserted. Both pipelines also report the same parameter
count at the real feature size (2,136,782).

### 2026-12-23 — dead end: a helper named `tabulate.py`

The table helper was first called `tabulate.py`. Because every block script puts
its own directory on `sys.path`, that shadowed the third-party `tabulate` package
that `torch` imports, which surfaced as an `AttributeError` inside a `torch`
atexit callback. Harmless where it appeared, but it would have broken any real
use of that package. Renamed to `make_tables.py`.

### 2026-12-23 — two sharp edges met while writing the tutorial

1. **The directory cell.** Every existing pipeline tutorial opens with a cell
   that hardcodes the clone's folder name (`autoencodix_package`) and raises
   `FileNotFoundError` in a checkout named anything else — this one is
   `acx_pertubix_218`, so the copied cell failed on the first execution. The new
   tutorial finds the repository root by looking for `pyproject.toml` and
   `src/autoencodix` in the parent chain instead. The existing tutorials have the
   same latent problem; I did not touch them, because §4 protects them.
2. **`DataConfig` is mutated by `preprocess()`.** Probed and confirmed (job
   `probe_dataconfig-171ebaac`): after one `preprocess()`, the `DataConfig`
   instance that was passed in has gained a default entry for every modality slot
   the framework knows — `rna`, `multi_bulk`, `annotation`, `img`,
   `from_modality`, `to_modality` — each with `is_single_cell=False`. Passing one
   instance to several pipelines, which is the natural way to express "identical
   general parameters", therefore makes the *second* config fail validation with
   "All numeric datasets must be either single cell or bulk". The tutorial now
   builds a fresh `DataConfig` per pipeline. Worth a line in the package docs;
   not fixed here, since the preprocessing is protected.

### 2026-12-23 — failure (numerical) and fix: Pertubix was not reproducible

**The failure.** Two executions of the same tutorial, same `global_seed`, same
`reproducible=True`, gave identical `Varix` and `Supervisix` numbers but
different `Pertubix` ones (test MSE 0.6079 vs 0.6114). This was found by
accident, while re-running the notebook only to clean up warning noise in its
outputs.

**Localising it.** [`check_reproducibility.py`](check_reproducibility.py) trains
one short run and prints the test MSE and every final sub-loss, so two processes
can be compared directly:

| variant | process A | process B |
|---|---|---|
| `no_adv` (embeddings on, `lambda_adv_* = 0`) | 0.649824290042 | 0.649824290042 |
| `full` (`lambda_adv_* = 10`) | 0.657277161015 | 0.656343903460 |

So the additive embeddings and the composition are reproducible; the
discriminators are not, and the divergence is already present in the first
logged epoch.

**The cause.** `BaseTrainer.setup_trainer` constructs the loss at
`_base_trainer.py:98`, one line *before* `_handle_reproducibility()` at
`_base_trainer.py:100` sets the seeds. For every other pipeline the loss holds no
parameters, so the ordering is invisible. `PertubixLoss` owns the adversarial
discriminators — the decision recorded in phase B — so their weights were drawn
from an unseeded generator and differed from process to process, even with
`torch.use_deterministic_algorithms(True)` in force.

**The fix.** `PertubixLoss.build_discriminators()` was extracted from
`__init__`, which still calls it so that a standalone loss works, and
`PertubixTrainer._setup_adversaries()` now calls it again — after
`super().setup_trainer()` has seeded everything. The rebuild has to unregister
the two submodule names first, because a registered module name cannot be
re-assigned a plain dict and the degenerate case must keep a plain empty dict to
leave the module graph identical to Varix's. Two independent processes then agree
to twelve decimals (0.655727149811 twice). Only `pertubix_loss.py` and
`_pertubix_trainer.py` changed; all 47 Pertubix tests still pass.

**What it cost.** The Pertubix runs of blocks 6.1 and 6.2 had been measured with
unseeded discriminators. They were valid samples of the method's behaviour, but
not re-runnable, so all 27 affected records were dropped from `metrics.json` and
re-measured after the fix. The conclusions of block 6.1 did not change. One
verdict in block 6.2 did: on the discarded sweep the strict monotone form of
prediction P3 was refuted, while on the re-measured one it holds (with the
0 -> 0.1 step still inside the seed spread). The pre-fix observation is kept in
the notes log at seq 17 rather than quietly replaced. Block 6.3 needed no
re-run: its degenerate configuration builds no discriminators at all, which is
precisely what the `no_adv` row above demonstrates, and its runs were already
bit-identical to Varix's.

**Where a human would have been asked.** Whether to re-measure or to report the
two blocks as measured pre-fix. I re-measured, because a reproducibility claim
that the artefacts themselves contradict is worse than 40 minutes of GPU time.
