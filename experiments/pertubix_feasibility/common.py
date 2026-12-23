"""Shared pieces of the Pertubix feasibility evaluation.

Holds the hyperparameters that every block of the evaluation shares, the
construction of the three pipelines on identical settings, the latent-space
probes (downstream utility and label leakage) and the append-only writer for
``metrics.json``.

Nothing here authors a cost or timing number: the ``job_id`` written into every
record is read back from the instrument log ``experiment_log-tools/out/jobs.jsonl``
so that each result can be traced to the wrapped job that produced it.
"""

import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import anndata as ad  # type: ignore
import mudata  # type: ignore
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression  # type: ignore
from sklearn.metrics import accuracy_score, balanced_accuracy_score  # type: ignore
from sklearn.preprocessing import StandardScaler  # type: ignore

import autoencodix as acx
from autoencodix.configs.default_config import DataCase, DataConfig, DataInfo
from autoencodix.configs.pertubix_config import PertubixConfig
from autoencodix.configs.supervisix_config import SupervisixConfig
from autoencodix.configs.varix_config import VarixConfig
from autoencodix.data.datapackage import DataPackage
from autoencodix.trainers._pertubix_trainer import resolve_metadata, unwrap_model

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import subset as S  # noqa: E402

EXPERIMENT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(EXPERIMENT_DIR))
METRICS_PATH = os.path.join(EXPERIMENT_DIR, "metrics.json")
JOBS_LOG = os.path.join(
    REPO_ROOT, "experiment_log-tools", "out", "jobs.jsonl"
)
#: Cached copy of the subset, so that repeated runs do not rebuild it. The
#: directory is gitignored; the subset itself is reproducible from subset.py.
SUBSET_CACHE = os.path.join(REPO_ROOT, "data", "pertubix_tutorial_subset.h5ad")

#: Hyperparameters shared by Varix, Supervisix and Pertubix in every block, so
#: that the comparison of 6.1 varies only the architecture.
GENERAL_PARAMS: Dict[str, Any] = dict(
    data_case=DataCase.MULTI_SINGLE_CELL,
    k_filter=2000,
    latent_dim=16,
    n_layers=2,
    enc_factor=4,
    drop_p=0.1,
    scaling="STANDARD",
    loss_reduction="sum",
    epochs=60,
    batch_size=128,
    learning_rate=0.001,
    beta=0.1,
    anneal_function="logistic-mid",
    checkpoint_interval=20,
    reproducible=True,
    device="cuda",
)
#: Labels probed from the latent space.
LEAKAGE_LABELS = (S.PERT_COLUMN, S.COV_COLUMN, S.BATCH_COLUMN)


# ------------------------------------------------------------------- logging
def current_job_id() -> str:
    """Return the ``job_id`` of the wrapped job this process runs inside.

    The log is read, never written: ``run.py`` appends a ``start`` record before
    launching the command and the matching ``end`` record afterwards, so the
    open job is the one this process belongs to.

    More than one job is open at a time during the parallel sweep of block 6.2,
    and then "the open job" is ambiguous. The driver therefore exports
    ``PERTUBIX_JOB_LABEL`` with the same label it passes to ``run.py``; since a
    job id is ``<label>-<8 hex digits>``, that picks the right one out of the
    open jobs.

    Returns:
        The job id, or ``"unwrapped"`` if the process was not started through
        ``run.py`` (which ``verify.py`` then reports as a failure).
    """
    if not os.path.exists(JOBS_LOG):
        return "unwrapped"
    started: Dict[str, float] = {}
    with open(JOBS_LOG, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("event") == "start":
                started[record["job_id"]] = record["t_start"]
            elif record.get("event") == "end":
                started.pop(record.get("job_id"), None)
    if not started:
        return "unwrapped"
    label = os.environ.get("PERTUBIX_JOB_LABEL", "").strip()
    if label:
        matching = {
            job_id: t for job_id, t in started.items() if job_id.startswith(label + "-")
        }
        if matching:
            started = matching
    return max(started.items(), key=lambda item: item[1])[0]


def append_metrics(records: List[Dict[str, Any]]) -> None:
    """Append evaluation records to ``metrics.json``.

    The read-modify-write is guarded by an exclusive lock file, because the
    block 6.2 sweep runs several of these processes at once and an unguarded
    append would silently drop records.

    Args:
        records: One object per run, each with ``run_id``, ``job_id``,
            ``pipeline``, ``block``, ``seed``, ``config`` and ``metrics``.

    Raises:
        TimeoutError: If the lock could not be taken within two minutes.
    """
    lock_path = METRICS_PATH + ".lock"
    deadline = time.time() + 120.0
    while True:
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.time() > deadline:
                raise TimeoutError(
                    f"could not take {lock_path} within 120 s; "
                    "remove it if no writer is running"
                )
            time.sleep(0.2)
    try:
        existing: List[Dict[str, Any]] = []
        if os.path.exists(METRICS_PATH):
            with open(METRICS_PATH, "r", encoding="utf-8") as handle:
                content = handle.read().strip()
            if content:
                existing = json.loads(content)
        existing.extend(records)
        with open(METRICS_PATH, "w", encoding="utf-8") as handle:
            json.dump(existing, handle, indent=2, sort_keys=True)
            handle.write("\n")
    finally:
        os.close(descriptor)
        os.unlink(lock_path)


# ---------------------------------------------------------------------- data
def load_subset(cells_per_combination: int = S.CELLS_PER_COMBINATION) -> ad.AnnData:
    """Return the tutorial subset, using a local cache if one exists.

    Args:
        cells_per_combination: Cells per design combination.

    Returns:
        The subset as an ``AnnData``.
    """
    if cells_per_combination == S.CELLS_PER_COMBINATION and os.path.exists(
        SUBSET_CACHE
    ):
        return ad.read_h5ad(SUBSET_CACHE)
    adata = S.build_tutorial_subset(cells_per_combination=cells_per_combination)
    if cells_per_combination == S.CELLS_PER_COMBINATION:
        os.makedirs(os.path.dirname(SUBSET_CACHE), exist_ok=True)
        adata.write_h5ad(SUBSET_CACHE)
    return adata


def make_datapackage(adata: ad.AnnData) -> DataPackage:
    """Wrap the subset into the DataPackage the pipelines expect.

    Args:
        adata: The tutorial subset.

    Returns:
        A ``DataPackage`` with one single-cell modality.
    """
    package = DataPackage()
    package.multi_sc = {"multi_sc": mudata.MuData({"rna": adata})}
    return package


def data_config() -> DataConfig:
    """Return the per-modality data settings.

    The source values are already ``log1p``-transformed, so neither the count
    normalisation nor the log transform of the single-cell preprocessing may run;
    only the global ``STANDARD`` scaling is applied on top.

    Returns:
        The data configuration.
    """
    return DataConfig(
        data_info={
            "multi_sc": DataInfo(
                is_single_cell=True,
                data_type="NUMERIC",
                normalize_counts=False,
                log_transform=False,
            )
        }
    )


# ------------------------------------------------------------------ pipelines
def build_pipeline(
    pipeline: str,
    seed: int,
    data: DataPackage,
    overrides: Optional[Dict[str, Any]] = None,
):
    """Build one of the three pipelines on the shared hyperparameters.

    Args:
        pipeline: "varix", "supervisix", "pertubix" or "pertubix_degenerate".
        seed: Global seed of the run.
        data: The data package.
        overrides: Extra config fields, used by the behaviour sweep.

    Returns:
        The constructed pipeline.

    Raises:
        ValueError: If ``pipeline`` is unknown.
    """
    parameters = dict(GENERAL_PARAMS)
    parameters["global_seed"] = seed
    parameters["annotation_columns"] = S.annotation_columns()
    parameters["data_config"] = data_config()

    if pipeline == "varix":
        return acx.Varix(data=data, config=VarixConfig(**parameters))
    if pipeline == "supervisix":
        return acx.Supervisix(
            data=data,
            config=SupervisixConfig(
                class_param=S.PERT_COLUMN,
                gamma_class_separation=20.0,
                delta_class_cohesion=70.0,
                **parameters,
            ),
        )
    if pipeline in ("pertubix", "pertubix_degenerate"):
        pertubix_parameters = dict(parameters)
        if pipeline == "pertubix_degenerate":
            pertubix_parameters.update(
                use_perturbation_embedding=False,
                use_covariate_embeddings=False,
                lambda_adv_pert=0.0,
                lambda_adv_cov=0.0,
                lambda_embedding_reg=0.0,
            )
        else:
            pertubix_parameters.update(
                perturbation_param=S.PERT_COLUMN,
                control_level=S.CONTROL_LEVEL,
                covariate_params=[S.COV_COLUMN, S.BATCH_COLUMN],
            )
        if overrides:
            pertubix_parameters.update(overrides)
        return acx.Pertubix(data=data, config=PertubixConfig(**pertubix_parameters))
    raise ValueError(f"unknown pipeline {pipeline!r}")


# -------------------------------------------------------------------- probes
def encode_split(pipeline, split: str, kind: str = "standard") -> pd.DataFrame:
    """Encode one split with the trained model.

    Args:
        pipeline: A trained pipeline.
        split: "train", "valid" or "test".
        kind: "standard" for the pipeline's own latent space, or "basal" /
            "composed" for the two Pertubix latent spaces.

    Returns:
        DataFrame of latent coordinates indexed by sample id. The posterior mean
        is used throughout, see ``Pertubix.get_latent_space``.

    Raises:
        ValueError: If ``kind`` is not "standard" but the model is not Pertubix.
    """
    if kind != "standard":
        return pipeline.get_latent_space(kind=kind, split=split, use_mean=True)

    model = unwrap_model(pipeline.result.model)
    dataset = _split_dataset(pipeline, split)
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    model.eval()
    chunks, index = [], []
    sample_ids = list(dataset.sample_ids)
    with torch.no_grad():
        for start in range(0, len(sample_ids), GENERAL_PARAMS["batch_size"]):
            stop = min(start + GENERAL_PARAMS["batch_size"], len(sample_ids))
            features = torch.stack(
                [dataset[i][1] for i in range(start, stop)]
            ).to(device=device, dtype=dtype)
            mu, _ = model.encode(features)
            chunks.append(mu.cpu().numpy())
            index.extend(sample_ids[start:stop])
    return pd.DataFrame(
        np.concatenate(chunks, axis=0),
        index=index,
        columns=[f"L{i}" for i in range(pipeline.config.latent_dim)],
    )


def _split_dataset(pipeline, split: str):
    """Return the dataset of a split from a pipeline.

    Args:
        pipeline: The pipeline.
        split: "train", "valid" or "test".

    Returns:
        The dataset.

    Raises:
        ValueError: If the split is not available.
    """
    for container in (pipeline._datasets, pipeline.result.datasets):
        dataset = getattr(container, split, None) if container else None
        if dataset is not None:
            return dataset
    raise ValueError(f"no {split} dataset available")


def split_metadata(pipeline, split: str) -> pd.DataFrame:
    """Return the metadata of one split as a DataFrame.

    Args:
        pipeline: The pipeline.
        split: "train", "valid" or "test".

    Returns:
        The split's metadata.
    """
    return resolve_metadata(getattr(_split_dataset(pipeline, split), "metadata", None))


def probe_label(
    train_latent: pd.DataFrame,
    train_labels: pd.Series,
    test_latent: pd.DataFrame,
    test_labels: pd.Series,
    seed: int = 0,
) -> Dict[str, float]:
    """Predict a label from a latent space with multinomial logistic regression.

    The same probe is used for the downstream-utility metrics and for the
    leakage metrics, so that the two are directly comparable: the only
    difference is which label is predicted and whether a high or a low score is
    the desired outcome.

    Args:
        train_latent: Latent coordinates of the training split.
        train_labels: Labels of the training split, aligned by index.
        test_latent: Latent coordinates of the test split.
        test_labels: Labels of the test split, aligned by index.
        seed: Seed of the solver.

    Returns:
        Dict with ``accuracy``, ``balanced_accuracy``, ``chance`` (the balanced
        accuracy of a uniform guess) and ``n_classes``.
    """
    train_labels = train_labels.reindex(train_latent.index).astype(str)
    test_labels = test_labels.reindex(test_latent.index).astype(str)
    scaler = StandardScaler().fit(train_latent.to_numpy())
    model = LogisticRegression(max_iter=2000, random_state=seed)
    model.fit(scaler.transform(train_latent.to_numpy()), train_labels.to_numpy())
    predicted = model.predict(scaler.transform(test_latent.to_numpy()))
    n_classes = int(train_labels.nunique())
    return {
        "accuracy": float(accuracy_score(test_labels.to_numpy(), predicted)),
        "balanced_accuracy": float(
            balanced_accuracy_score(test_labels.to_numpy(), predicted)
        ),
        "chance": 1.0 / n_classes,
        "n_classes": n_classes,
    }


def leakage(
    pipeline, kind: str = "standard", seed: int = 0
) -> Dict[str, Dict[str, float]]:
    """Measure how well the design labels can be read off a latent space.

    Args:
        pipeline: A trained pipeline.
        kind: Which latent space to probe, see :func:`encode_split`.
        seed: Seed of the probe.

    Returns:
        Dict keyed by label with the probe result of :func:`probe_label`.
    """
    train_latent = encode_split(pipeline, "train", kind=kind)
    test_latent = encode_split(pipeline, "test", kind=kind)
    train_meta = split_metadata(pipeline, "train")
    test_meta = split_metadata(pipeline, "test")
    return {
        label: probe_label(
            train_latent,
            train_meta[label],
            test_latent,
            test_meta[label],
            seed=seed,
        )
        for label in LEAKAGE_LABELS
    }


def downstream_utility(
    pipeline, kind: str = "standard", seed: int = 0, top_k: int = 10
) -> Dict[str, Dict[str, float]]:
    """Probe the biological signal that survives in a latent space.

    Args:
        pipeline: A trained pipeline.
        kind: Which latent space to probe, see :func:`encode_split`.
        seed: Seed of the probe.
        top_k: Keep only the ``top_k`` most frequent classes of the downstream
            label and merge the rest into "other"; the subset holds 234 cell
            types, most of them with a handful of cells.

    Returns:
        Dict with the probe result for the downstream label.
    """
    train_latent = encode_split(pipeline, "train", kind=kind)
    test_latent = encode_split(pipeline, "test", kind=kind)
    train_meta = split_metadata(pipeline, "train")
    test_meta = split_metadata(pipeline, "test")
    label = S.DOWNSTREAM_LABEL
    keep = set(
        train_meta[label].astype(str).value_counts().index[:top_k].tolist()
    )

    def collapse(values: pd.Series) -> pd.Series:
        return values.astype(str).where(values.astype(str).isin(keep), "other")

    return {
        label: probe_label(
            train_latent,
            collapse(train_meta[label]),
            test_latent,
            collapse(test_meta[label]),
            seed=seed,
        )
    }


def reconstruction_error(pipeline, split: str = "test") -> Dict[str, float]:
    """Return the reconstruction error of one split.

    Args:
        pipeline: A trained pipeline, after ``predict``.
        split: Split to score; ``predict`` fills the test split.

    Returns:
        Dict with ``mse`` and ``mae`` in the scaled space the model trained on.
    """
    reconstruction = pipeline.result.reconstructions.get(epoch=-1, split=split)
    dataset = _split_dataset(pipeline, split)
    sample_ids = list(dataset.sample_ids)
    targets = (
        torch.stack([dataset[i][1] for i in range(len(sample_ids))]).cpu().numpy()
    )
    difference = np.asarray(reconstruction, dtype=np.float64) - targets.astype(
        np.float64
    )
    return {
        "mse": float(np.mean(difference**2)),
        "mae": float(np.mean(np.abs(difference))),
    }


def latent_structure(pipeline, kind: str = "standard") -> Dict[str, float]:
    """Summarise the structure of a latent space.

    Args:
        pipeline: A trained pipeline.
        kind: Which latent space to summarise, see :func:`encode_split`.

    Returns:
        Dict with the silhouette score of the downstream label and of the
        perturbation, the mean absolute off-diagonal correlation between latent
        dimensions, and the share of dimensions that are effectively constant.
    """
    from sklearn.metrics import silhouette_score  # type: ignore

    latent = encode_split(pipeline, "test", kind=kind)
    metadata = split_metadata(pipeline, "test")
    values = latent.to_numpy()
    correlation = np.corrcoef(values, rowvar=False)
    correlation = np.nan_to_num(correlation, nan=0.0)
    off_diagonal = correlation[~np.eye(correlation.shape[0], dtype=bool)]

    out: Dict[str, float] = {
        "mean_abs_offdiag_correlation": float(np.mean(np.abs(off_diagonal))),
        "dead_dimension_share": float(np.mean(values.std(axis=0) < 1e-6)),
    }
    for label in (S.DOWNSTREAM_LABEL, S.PERT_COLUMN):
        groups = metadata[label].reindex(latent.index).astype(str)
        if groups.nunique() < 2 or values.std() == 0:
            out[f"silhouette_{label}"] = float("nan")
            continue
        out[f"silhouette_{label}"] = float(
            silhouette_score(values, groups.to_numpy())
        )
    return out


def counterfactual_summary(pipeline) -> Dict[str, float]:
    """Summarise the size of the counterfactual shift and the embedding norms.

    Args:
        pipeline: A trained Pertubix pipeline.

    Returns:
        Dict with the mean absolute counterfactual shift of the control cells
        when decoded as perturbed, the L2 norm of the perturbation embedding of
        the non-control level, and the mean L2 norm of the covariate embeddings.
    """
    target = [
        level
        for level in pipeline.config.perturbation_levels
        if level != S.CONTROL_LEVEL
    ][0]
    out = pipeline.counterfactual(
        target_perturbation=target,
        split="test",
        source_perturbation=S.CONTROL_LEVEL,
    )
    embeddings = pipeline.perturbation_embeddings()
    covariate = pipeline.covariate_embeddings()
    return {
        "counterfactual_mean_abs_shift": float(
            out["shift"].abs().to_numpy().mean()
        ),
        "counterfactual_target_level": target,
        "pert_embedding_norm": float(
            np.linalg.norm(embeddings.loc[target].to_numpy())
        ),
        "cov_embedding_norm_mean": float(
            np.mean(
                [
                    np.linalg.norm(frame.to_numpy(), axis=1).mean()
                    for frame in covariate.values()
                ]
            )
        )
        if covariate
        else 0.0,
    }


def evaluate_run(
    pipeline,
    name: str,
    seed: int,
    block: str,
    run_id: str,
    extra_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Score one trained pipeline and build its ``metrics.json`` record.

    Args:
        pipeline: The trained pipeline, after ``predict``.
        name: Pipeline name, e.g. "varix" or "pertubix".
        seed: Global seed of the run.
        block: Evaluation block, e.g. "6.1".
        run_id: Identifier of this run within the block.
        extra_config: Config fields worth recording beside the shared ones.

    Returns:
        The record, ready to be appended to ``metrics.json``.
    """
    is_pertubix = isinstance(pipeline, acx.Pertubix) and not (
        pipeline.config.is_degenerate
    )
    # The latent space a Pertubix model reports and decodes is the composed one,
    # so that is what the comparison against Varix and Supervisix must use; the
    # basal latent is reported beside it, not instead of it.
    main_kind = "composed" if is_pertubix else "standard"
    metrics: Dict[str, Any] = {
        "latent_kind": main_kind,
        "reconstruction": reconstruction_error(pipeline, "test"),
        "downstream": downstream_utility(pipeline, kind=main_kind, seed=seed),
        "latent_structure": latent_structure(pipeline, kind=main_kind),
        "leakage": leakage(pipeline, kind=main_kind, seed=seed),
    }
    if is_pertubix:
        metrics["leakage_basal"] = leakage(pipeline, kind="basal", seed=seed)
        metrics["leakage_composed"] = metrics["leakage"]
        metrics["downstream_basal"] = downstream_utility(
            pipeline, kind="basal", seed=seed
        )
        metrics["latent_structure_basal"] = latent_structure(pipeline, kind="basal")
        metrics["counterfactual"] = counterfactual_summary(pipeline)

    record = {
        "run_id": run_id,
        "job_id": current_job_id(),
        "pipeline": name,
        "block": block,
        "seed": seed,
        "config": {
            "general": {
                key: (value.value if isinstance(value, DataCase) else value)
                for key, value in GENERAL_PARAMS.items()
                if key != "data_config"
            },
            "pipeline_specific": extra_config or {},
            "subset": {
                "cells_per_combination": S.CELLS_PER_COMBINATION,
                "subset_seed": S.SUBSET_SEED,
                "perturbation": S.PERT_COLUMN,
                "control_level": S.CONTROL_LEVEL,
                "covariate": S.COV_COLUMN,
                "batch": S.BATCH_COLUMN,
            },
        },
        "metrics": metrics,
    }
    return record


def summarise(values: List[float]) -> Tuple[float, float]:
    """Return the mean and the sample standard deviation of a list.

    Args:
        values: The values.

    Returns:
        Tuple of mean and standard deviation; the deviation is 0.0 for a single
        value.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.size < 2:
        return float(array.mean()), 0.0
    return float(array.mean()), float(array.std(ddof=1))
