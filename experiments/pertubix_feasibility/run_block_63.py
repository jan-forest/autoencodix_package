"""Block 6.3 tier 3: statistical equivalence of degenerate Pertubix and Varix.

One call trains one model, either ``varix`` or ``pertubix_degenerate``, on one
seed with every other hyperparameter identical. ``--summarise`` then reads the
recorded runs back and applies the margin pre-registered in the requirement
document and in ``NOTES.md``:

* ``s`` is the per-seed standard deviation within the Varix runs;
* pass if ``|mean(Pertubix_0) - mean(Varix)| <= 0.5 * s``;
* and every paired difference satisfies ``|delta_i| <= 2 * s``.

Tiers 1 and 2 (structural identity, forward and one-step agreement) are in
``tests/test_pertubix_equivalence.py``.

Usage:
    python experiment_log-tools/run.py --category ae_training \
        --label eq_varix_s1 --tag 6.3 -- \
        python experiments/pertubix_feasibility/run_block_63.py \
            --pipeline varix --seed 1
    python experiment_log-tools/run.py --category ae_evaluation \
        --label eq_summary --tag 6.3 -- \
        python experiments/pertubix_feasibility/run_block_63.py --summarise
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402
import subset as S  # noqa: E402

#: Metrics the equivalence is decided on, as pre-registered.
EQUIVALENCE_METRICS = {
    "test_mse": ("reconstruction", "mse"),
    f"leakage_{S.PERT_COLUMN}": ("leakage", S.PERT_COLUMN),
    f"leakage_{S.COV_COLUMN}": ("leakage", S.COV_COLUMN),
}
#: Pre-registered margins, as multiples of the Varix per-seed spread ``s``.
MEAN_MARGIN = 0.5
PAIRED_MARGIN = 2.0


def read_metric(record: Dict[str, Any], metric: str) -> float:
    """Extract one equivalence metric from a recorded run.

    Args:
        record: A ``metrics.json`` record.
        metric: A key of :data:`EQUIVALENCE_METRICS`.

    Returns:
        The metric's value.
    """
    group, name = EQUIVALENCE_METRICS[metric]
    value = record["metrics"][group][name]
    if isinstance(value, dict):
        return float(value["balanced_accuracy"])
    return float(value)


def summarise() -> int:
    """Apply the pre-registered margin to the recorded 6.3 runs.

    Returns:
        0 if every metric passes both parts of the margin, 1 otherwise.
    """
    with open(common.METRICS_PATH, "r", encoding="utf-8") as handle:
        records = json.load(handle)
    runs = [record for record in records if record["block"] == "6.3"]
    by_pipeline: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for record in runs:
        by_pipeline.setdefault(record["pipeline"], {})[record["seed"]] = record

    varix = by_pipeline.get("varix", {})
    degenerate = by_pipeline.get("pertubix_degenerate", {})
    seeds = sorted(set(varix) & set(degenerate))
    if len(seeds) < 5:
        print(
            f"Only {len(seeds)} paired seeds recorded ({seeds}); the "
            "pre-registered check needs at least 5."
        )
        return 1

    results: List[Dict[str, Any]] = []
    passed = True
    for metric in EQUIVALENCE_METRICS:
        varix_values = np.array([read_metric(varix[s], metric) for s in seeds])
        other_values = np.array([read_metric(degenerate[s], metric) for s in seeds])
        spread = float(varix_values.std(ddof=1))
        differences = other_values - varix_values
        mean_gap = float(abs(other_values.mean() - varix_values.mean()))
        mean_ok = mean_gap <= MEAN_MARGIN * spread
        paired_ok = bool(np.all(np.abs(differences) <= PAIRED_MARGIN * spread))
        effect_size = float(mean_gap / spread) if spread > 0 else float("inf")
        passed = passed and mean_ok and paired_ok
        results.append(
            {
                "metric": metric,
                "seeds": seeds,
                "varix_mean": float(varix_values.mean()),
                "varix_spread_s": spread,
                "pertubix_degenerate_mean": float(other_values.mean()),
                "mean_gap": mean_gap,
                "mean_margin": MEAN_MARGIN * spread,
                "mean_within_margin": bool(mean_ok),
                "paired_differences": [float(d) for d in differences],
                "paired_margin": PAIRED_MARGIN * spread,
                "paired_within_margin": paired_ok,
                "effect_size_in_units_of_s": effect_size,
            }
        )
        print(
            f"{metric}: varix {varix_values.mean():.6f} +- {spread:.6f}, "
            f"degenerate {other_values.mean():.6f}, gap {mean_gap:.6f} "
            f"(margin {MEAN_MARGIN * spread:.6f}) -> "
            f"{'pass' if mean_ok else 'FAIL'}; paired max "
            f"{np.abs(differences).max():.6f} (margin "
            f"{PAIRED_MARGIN * spread:.6f}) -> "
            f"{'pass' if paired_ok else 'FAIL'}"
        )

    common.append_metrics(
        [
            {
                "run_id": "6.3_tier3_summary",
                "job_id": common.current_job_id(),
                "pipeline": "pertubix_degenerate_vs_varix",
                "block": "6.3",
                "seed": -1,
                "config": {
                    "pre_registered_mean_margin": MEAN_MARGIN,
                    "pre_registered_paired_margin": PAIRED_MARGIN,
                    "n_paired_seeds": len(seeds),
                },
                "metrics": {"tier3": results, "tier3_passed": bool(passed)},
            }
        ]
    )
    print("\nTIER 3:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


def main() -> int:
    """Train one equivalence run, or summarise the recorded ones.

    Returns:
        0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pipeline", choices=["varix", "pertubix_degenerate"], default=None
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--summarise", action="store_true")
    arguments = parser.parse_args()

    if arguments.summarise:
        return summarise()
    if arguments.pipeline is None or arguments.seed is None:
        parser.error("give --pipeline and --seed, or --summarise")

    adata = common.load_subset()
    data = common.make_datapackage(adata)
    pipeline = common.build_pipeline(arguments.pipeline, arguments.seed, data)
    pipeline.preprocess()
    pipeline.fit()
    pipeline.predict()

    extra: Dict[str, Any] = {}
    if arguments.pipeline == "pertubix_degenerate":
        extra = {
            "is_degenerate": pipeline.config.is_degenerate,
            "use_perturbation_embedding": pipeline.config.use_perturbation_embedding,
            "use_covariate_embeddings": pipeline.config.use_covariate_embeddings,
            "lambda_adv_pert": pipeline.config.lambda_adv_pert,
            "lambda_adv_cov": pipeline.config.lambda_adv_cov,
            "n_parameters": sum(
                p.numel() for p in pipeline.result.model.parameters()
            ),
        }
    else:
        extra = {
            "n_parameters": sum(
                p.numel() for p in pipeline.result.model.parameters()
            )
        }

    record = common.evaluate_run(
        pipeline,
        name=arguments.pipeline,
        seed=arguments.seed,
        block="6.3",
        run_id=f"6.3_{arguments.pipeline}_seed{arguments.seed}",
        extra_config=extra,
    )
    common.append_metrics([record])
    print(f"recorded {record['run_id']} (job {record['job_id']})")
    print("  test mse:", record["metrics"]["reconstruction"]["mse"])
    print("  n parameters:", extra["n_parameters"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
