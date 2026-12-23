"""Deterministic tutorial subset for the Pertubix feasibility experiment.

The only data source is ``census_tune_split.h5ad`` from the Hugging Face dataset
`autoencodix/census-large <https://huggingface.co/datasets/autoencodix/census-large>`_
(~177,000 cells x 16,375 genes, human scRNA-seq from CELLxGENE Census, already
``log1p``-transformed). No data file is committed; this module rebuilds exactly
the same subset from that source.

Design
------
=========  =====================  ==========================================
Role       Column                 Levels
=========  =====================  ==========================================
PERT       ``is_diseased``        ``normal`` (control), ``diseased``
COV        ``tissue_general``     ``brain``, ``colon``, ``lung``
BATCH      ``assay``              ``10x 3' v2``, ``10x 3' v3``
=========  =====================  ==========================================

The design is **fully crossed**: all 2 x 3 x 2 = 12 combinations exist in the
source with at least 633 cells each, and the subset draws the same number of
cells from every one of them. Each perturbation level therefore occurs in every
covariate and batch level with the same weight, which is what additive
composition needs in order to be learnable and testable.

The perturbation is a *condition label from an observational corpus*, not a
controlled perturbation experiment: ``diseased`` cells come from different
donors than ``normal`` ones. The point of the experiment is that the
architecture behaves as designed, not that it solves a perturbation-prediction
task.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import anndata as ad  # type: ignore
import h5py  # type: ignore
import numpy as np
import pandas as pd
import scipy.sparse as sp

#: Metadata column acting as the perturbation.
PERT_COLUMN = "is_diseased"
#: Level of :data:`PERT_COLUMN` acting as the control.
CONTROL_LEVEL = "normal"
#: Metadata column acting as the biological covariate.
COV_COLUMN = "tissue_general"
#: Metadata column acting as the batch covariate.
BATCH_COLUMN = "assay"
#: Levels kept per design column; everything else is dropped.
DESIGN_LEVELS: Dict[str, List[str]] = {
    PERT_COLUMN: ["normal", "diseased"],
    COV_COLUMN: ["brain", "colon", "lung"],
    BATCH_COLUMN: ["10x 3' v2", "10x 3' v3"],
}
#: Cells drawn per (PERT x COV x BATCH) combination.
CELLS_PER_COMBINATION = 600
#: Seed of the subsampling.
SUBSET_SEED = 218
#: Downstream label used for the evaluation's utility probe.
DOWNSTREAM_LABEL = "cell_type"
#: File name in the Hugging Face dataset repository.
SOURCE_FILENAME = "census_tune_split.h5ad"
#: Hugging Face dataset repository id.
SOURCE_REPO = "autoencodix/census-large"


def source_path() -> str:
    """Download (or find in the cache) the source ``h5ad`` and return its path.

    Returns:
        Absolute path of ``census_tune_split.h5ad`` in the Hugging Face cache.
    """
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id=SOURCE_REPO, repo_type="dataset", filename=SOURCE_FILENAME
    )


def select_cell_ids(
    obs: pd.DataFrame,
    cells_per_combination: int = CELLS_PER_COMBINATION,
    seed: int = SUBSET_SEED,
) -> List[str]:
    """Pick the subset's cell ids from the source annotations, deterministically.

    Cells are restricted to :data:`DESIGN_LEVELS` and then drawn without
    replacement, the same number from every ``PERT x COV x BATCH`` combination.
    Combinations are visited in a fixed order and the draw uses a seeded
    ``numpy`` generator, so the result depends only on ``seed``,
    ``cells_per_combination`` and the source file.

    Args:
        obs: The source ``adata.obs``.
        cells_per_combination: Cells to draw per design combination.
        seed: Seed of the random draw.

    Returns:
        The selected cell ids, sorted so the order does not depend on the
        iteration order of the groups.

    Raises:
        ValueError: If a design combination holds fewer cells than requested,
            which would make the design unbalanced.
    """
    mask = pd.Series(True, index=obs.index)
    for column, levels in DESIGN_LEVELS.items():
        mask &= obs[column].astype(str).isin(levels)
    candidates = obs.loc[mask]

    generator = np.random.default_rng(seed)
    selected: List[str] = []
    for pert in DESIGN_LEVELS[PERT_COLUMN]:
        for cov in DESIGN_LEVELS[COV_COLUMN]:
            for batch in DESIGN_LEVELS[BATCH_COLUMN]:
                group = candidates.index[
                    (candidates[PERT_COLUMN].astype(str) == pert)
                    & (candidates[COV_COLUMN].astype(str) == cov)
                    & (candidates[BATCH_COLUMN].astype(str) == batch)
                ].to_numpy()
                if len(group) < cells_per_combination:
                    raise ValueError(
                        f"Combination ({pert}, {cov}, {batch}) holds only "
                        f"{len(group)} cells, fewer than the requested "
                        f"{cells_per_combination}. The design would not be "
                        "balanced; lower cells_per_combination or change the "
                        "design levels."
                    )
                group = np.sort(group)
                selected.extend(
                    generator.choice(group, size=cells_per_combination, replace=False)
                )
    return sorted(selected)


def design_crosstab(obs: pd.DataFrame) -> pd.DataFrame:
    """Return the ``PERT x (COV, BATCH)`` cross-tabulation of a subset's obs.

    Args:
        obs: Annotations of the subset (or of the source).

    Returns:
        A DataFrame with the perturbation levels as rows and the
        covariate/batch combinations as columns.
    """
    return pd.crosstab(
        obs[PERT_COLUMN].astype(str),
        [obs[COV_COLUMN].astype(str), obs[BATCH_COLUMN].astype(str)],
    )


def _read_obs(path: str) -> pd.DataFrame:
    """Read only the annotations of the source file.

    Args:
        path: Path of the source ``h5ad``.

    Returns:
        The source's ``obs`` DataFrame.
    """
    from anndata.experimental import read_elem  # type: ignore

    with h5py.File(path, "r") as handle:
        return read_elem(handle["obs"])


def _read_csr_rows(path: str, positions: Sequence[int]) -> sp.csr_matrix:
    """Read selected rows of the CSR matrix stored in ``X``.

    The rows are read directly with ``h5py`` instead of through AnnData's backed
    mode, because ``anndata`` 0.10 cannot subset a backed sparse matrix with the
    installed ``scipy`` (``backed_csr_matrix`` has no ``_validate_indices``).
    Reading the rows here keeps the peak memory at the size of the subset rather
    than of the whole 177k-cell matrix.

    Args:
        path: Path of the source ``h5ad``.
        positions: Row positions to read, in the order they should appear.

    Returns:
        The selected rows as a CSR matrix.
    """
    with h5py.File(path, "r") as handle:
        group = handle["X"]
        indptr = group["indptr"][:]
        n_columns = int(group.attrs["shape"][1])
        data_parts, index_parts = [], []
        new_indptr = np.zeros(len(positions) + 1, dtype=np.int64)
        for order, position in enumerate(positions):
            start, stop = int(indptr[position]), int(indptr[position + 1])
            data_parts.append(group["data"][start:stop])
            index_parts.append(group["indices"][start:stop])
            new_indptr[order + 1] = new_indptr[order] + (stop - start)
    return sp.csr_matrix(
        (
            np.concatenate(data_parts) if data_parts else np.array([], dtype=np.float32),
            np.concatenate(index_parts) if index_parts else np.array([], dtype=np.int32),
            new_indptr,
        ),
        shape=(len(positions), n_columns),
    )


def build_tutorial_subset(
    cells_per_combination: int = CELLS_PER_COMBINATION,
    seed: int = SUBSET_SEED,
    path: Optional[str] = None,
) -> ad.AnnData:
    """Build the Pertubix tutorial subset from the Census tune split.

    Args:
        cells_per_combination: Cells drawn per ``PERT x COV x BATCH``
            combination; 12 combinations in total.
        seed: Seed of the deterministic draw.
        path: Path of the source ``h5ad``; downloaded from the Hugging Face Hub
            if None.

    Returns:
        An ``AnnData`` with ``cells_per_combination * 12`` cells and all genes of
        the source. The design columns are turned into plain string categories
        with only the kept levels, and ``uns["pertubix_design"]`` records the
        design. Expression values are the source's ``log1p`` values, untouched.
    """
    path = path or source_path()
    obs = _read_obs(path)
    cell_ids = select_cell_ids(
        obs, cells_per_combination=cells_per_combination, seed=seed
    )
    positions = obs.index.get_indexer(cell_ids)
    with h5py.File(path, "r") as handle:
        from anndata.experimental import read_elem  # type: ignore

        var = read_elem(handle["var"])
    subset = ad.AnnData(
        X=_read_csr_rows(path, positions),
        obs=obs.loc[cell_ids].copy(),
        var=var,
    )

    for column in DESIGN_LEVELS:
        subset.obs[column] = pd.Categorical(
            subset.obs[column].astype(str), categories=DESIGN_LEVELS[column]
        )
    subset.obs[DOWNSTREAM_LABEL] = subset.obs[DOWNSTREAM_LABEL].astype(str)
    subset.uns["pertubix_design"] = {
        "perturbation": PERT_COLUMN,
        "control_level": CONTROL_LEVEL,
        "covariate": COV_COLUMN,
        "batch": BATCH_COLUMN,
        "levels": DESIGN_LEVELS,
        "cells_per_combination": cells_per_combination,
        "seed": seed,
        "source": f"{SOURCE_REPO}/{SOURCE_FILENAME}",
    }
    return subset


def annotation_columns() -> List[str]:
    """Return the annotation columns used for plots and evaluation.

    Returns:
        The perturbation, covariate and batch columns plus the downstream label.
    """
    return [PERT_COLUMN, COV_COLUMN, BATCH_COLUMN, DOWNSTREAM_LABEL]


def holdout_combination() -> Tuple[str, str]:
    """Return the ``PERT x COV`` combination reserved for the stretch goal.

    Returns:
        The perturbation and covariate level held out in the optional
        compositional-generalisation check of the requirement document's 6.4.
    """
    return "diseased", "colon"
