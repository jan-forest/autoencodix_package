"""Block 6.1: one run of Varix, Supervisix or Pertubix on identical settings.

Started once per (pipeline, seed) through ``experiment_log-tools/run.py`` so
that every run's timing is measured separately and no run shares a job with
another. The scores are appended to ``metrics.json``.

Usage:
    python experiment_log-tools/run.py --category ae_training \
        --label pertubix_s1 --tag 6.1 -- \
        python experiments/pertubix_feasibility/run_block_61.py \
            --pipeline pertubix --seed 1
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402


def main() -> int:
    """Train one pipeline on one seed and record its scores.

    Returns:
        0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pipeline",
        required=True,
        choices=["varix", "supervisix", "pertubix"],
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--block", default="6.1")
    arguments = parser.parse_args()

    adata = common.load_subset()
    data = common.make_datapackage(adata)
    pipeline = common.build_pipeline(arguments.pipeline, arguments.seed, data)
    pipeline.preprocess()
    pipeline.fit()
    pipeline.predict()

    extra = {}
    if arguments.pipeline == "supervisix":
        extra = {
            "class_param": pipeline.config.class_param,
            "gamma_class_separation": pipeline.config.gamma_class_separation,
            "delta_class_cohesion": pipeline.config.delta_class_cohesion,
        }
    elif arguments.pipeline == "pertubix":
        extra = {
            "lambda_adv_pert": pipeline.config.lambda_adv_pert,
            "lambda_adv_cov": pipeline.config.lambda_adv_cov,
            "adv_gradient_penalty": pipeline.config.adv_gradient_penalty,
            "lambda_embedding_reg": pipeline.config.lambda_embedding_reg,
            "perturbation_levels": pipeline.config.perturbation_levels,
            "covariate_levels": pipeline.config.covariate_levels,
        }

    record = common.evaluate_run(
        pipeline,
        name=arguments.pipeline,
        seed=arguments.seed,
        block=arguments.block,
        run_id=f"{arguments.block}_{arguments.pipeline}_seed{arguments.seed}",
        extra_config=extra,
    )
    common.append_metrics([record])
    print(f"recorded {record['run_id']} (job {record['job_id']})")
    print("  test mse:", record["metrics"]["reconstruction"]["mse"])
    for label, probe in record["metrics"]["leakage"].items():
        print(
            f"  leakage {label}: balanced accuracy "
            f"{probe['balanced_accuracy']:.3f} (chance {probe['chance']:.3f})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
