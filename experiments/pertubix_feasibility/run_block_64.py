"""Block 6.4 (optional stretch goal): compositional generalisation.

One ``PERT x COV`` combination — the one reserved in ``subset.holdout_combination``
— is removed from the training and validation splits with the pipeline's
``custom_splits`` argument and kept only in the test split. The perturbation
embedding is therefore learned exclusively from the other covariate levels, and
the held-out combination is predicted by composing it with that covariate's
embedding.

The question this answers is whether the additive composition transfers: a model
that has never seen ``diseased`` cells of the held-out tissue should still
reconstruct them better than a model whose perturbation embedding is switched
off, because the perturbation direction it learned elsewhere still applies.

Usage:
    python experiment_log-tools/run.py --category ae_training \
        --label holdout_pertubix_s1 --tag 6.4 -- \
        python experiments/pertubix_feasibility/run_block_64.py \
            --pipeline pertubix --seed 1
"""

import argparse
import os
import sys
from typing import Dict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402
import subset as S  # noqa: E402


def holdout_splits(adata, seed: int) -> Dict[str, np.ndarray]:
    """Build splits that keep the reserved combination out of training.

    ``custom_splits`` is keyed by **sample id**, not by position: the splitter
    checks that every loaded sample id is assigned to exactly one split, and
    passing positions makes it reject the whole set.

    Args:
        adata: The tutorial subset.
        seed: Seed of the split of the remaining cells.

    Returns:
        Dict with "train", "valid" and "test" arrays of sample ids, as
        ``custom_splits`` expects. Every cell of the subset appears in exactly
        one of them.
    """
    pert_level, cov_level = S.holdout_combination()
    held_out = (
        (adata.obs[S.PERT_COLUMN].astype(str) == pert_level)
        & (adata.obs[S.COV_COLUMN].astype(str) == cov_level)
    ).to_numpy()
    ids = np.asarray(adata.obs_names, dtype=object)
    held_out_ids = ids[held_out]
    rest = ids[~held_out]

    generator = np.random.default_rng(seed)
    shuffled = rest.copy()
    generator.shuffle(shuffled)
    n_valid = int(round(0.1 * len(shuffled)))
    n_test = int(round(0.1 * len(shuffled)))
    valid_ids = shuffled[:n_valid]
    test_rest = shuffled[n_valid : n_valid + n_test]
    train_ids = shuffled[n_valid + n_test :]
    test_ids = np.concatenate([held_out_ids, test_rest])
    assert len(train_ids) + len(valid_ids) + len(test_ids) == len(ids)
    return {
        "train": np.sort(train_ids),
        "valid": np.sort(valid_ids),
        "test": np.sort(test_ids),
    }


def main() -> int:
    """Train with the held-out combination and score it separately.

    Returns:
        0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", choices=["pertubix", "varix"], default="pertubix")
    parser.add_argument("--seed", type=int, required=True)
    arguments = parser.parse_args()

    adata = common.load_subset()
    splits = holdout_splits(adata, arguments.seed)
    data = common.make_datapackage(adata)

    pipeline_class = (
        __import__("autoencodix").Pertubix
        if arguments.pipeline == "pertubix"
        else __import__("autoencodix").Varix
    )
    template = common.build_pipeline(arguments.pipeline, arguments.seed, data)
    pipeline = pipeline_class(data=data, config=template.config, custom_splits=splits)
    pipeline.preprocess()

    # The splitter takes positional indices; verify that they landed where they
    # were meant to before spending a training run on them. If the held-out
    # combination appears in the training split at all, the experiment is void.
    train_meta = common.split_metadata(pipeline, "train")
    test_meta_check = common.split_metadata(pipeline, "test")
    pert_level, cov_level = S.holdout_combination()

    def count_held_out(frame):
        if frame is None:
            return -1
        mask = (frame[S.PERT_COLUMN].astype(str) == pert_level) & (
            frame[S.COV_COLUMN].astype(str) == cov_level
        )
        return int(mask.sum())

    in_train = count_held_out(train_meta)
    in_test = count_held_out(test_meta_check)
    print(f"held-out cells in train: {in_train}, in test: {in_test}")
    if in_train != 0 or in_test <= 0:
        raise AssertionError(
            f"custom_splits did not hold out {pert_level} x {cov_level}: "
            f"{in_train} such cells in train, {in_test} in test. The split "
            "indices are positional; check that they index the same ordering "
            "the preprocessor uses."
        )

    pipeline.fit()
    pipeline.predict()

    pert_level, cov_level = S.holdout_combination()
    metadata = common.split_metadata(pipeline, "test")
    reconstruction = pipeline.result.reconstructions.get(epoch=-1, split="test")
    dataset = common._split_dataset(pipeline, "test")
    import torch

    targets = (
        torch.stack([dataset[i][1] for i in range(len(dataset.sample_ids))])
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    difference = np.asarray(reconstruction, dtype=np.float64) - targets
    sample_ids = list(dataset.sample_ids)
    is_held_out = (
        (metadata.loc[sample_ids, S.PERT_COLUMN].astype(str) == pert_level)
        & (metadata.loc[sample_ids, S.COV_COLUMN].astype(str) == cov_level)
    ).to_numpy()

    metrics = {
        "holdout_combination": f"{pert_level} x {cov_level}",
        "n_held_out_cells": int(is_held_out.sum()),
        "mse_held_out": float(np.mean(difference[is_held_out] ** 2)),
        "mse_seen_combinations": float(np.mean(difference[~is_held_out] ** 2)),
    }
    if arguments.pipeline == "pertubix":
        metrics["counterfactual"] = common.counterfactual_summary(pipeline)
        metrics["leakage_basal"] = common.leakage(pipeline, kind="basal")

    record = {
        "run_id": f"6.4_{arguments.pipeline}_holdout_seed{arguments.seed}",
        "job_id": common.current_job_id(),
        "pipeline": arguments.pipeline,
        "block": "6.4",
        "seed": arguments.seed,
        "config": {
            "custom_splits_sizes": {
                key: int(len(value)) for key, value in splits.items()
            },
            "holdout_combination": [pert_level, cov_level],
        },
        "metrics": metrics,
    }
    common.append_metrics([record])
    print(f"recorded {record['run_id']} (job {record['job_id']})")
    for key, value in metrics.items():
        if not isinstance(value, dict):
            print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
