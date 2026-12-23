"""Block 6.2: one point of the behaviour sweep over the Pertubix-specific knobs.

Each call trains one Pertubix model with one knob moved away from its default
and records the quantities the corresponding prediction is about. The
predictions are pre-registered in ``NOTES.md`` before any of these runs.

Usage:
    python experiment_log-tools/run.py --category ae_training \
        --label sweep_advpert_0_s1 --tag 6.2 -- \
        python experiments/pertubix_feasibility/run_block_62.py \
            --knob lambda_adv_pert --value 0 --seed 1
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402

#: The knobs the sweep varies and the values each is set to, in order.
SWEEP = {
    "lambda_adv_pert": [0.0, 10.0, 100.0],
    "lambda_adv_cov": [0.0, 10.0, 100.0],
    "lambda_embedding_reg": [0.0, 0.1, 10.0],
    "beta": [0.01, 0.1, 1.0],
}


def main() -> int:
    """Train one sweep point and record its scores.

    Returns:
        0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--knob", required=True, choices=sorted(SWEEP))
    parser.add_argument("--value", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    arguments = parser.parse_args()

    overrides = {arguments.knob: arguments.value}
    adata = common.load_subset()
    data = common.make_datapackage(adata)
    pipeline = common.build_pipeline(
        "pertubix", arguments.seed, data, overrides=overrides
    )
    pipeline.preprocess()
    pipeline.fit()
    pipeline.predict()

    extra = {
        "swept_knob": arguments.knob,
        "swept_value": arguments.value,
        "lambda_adv_pert": pipeline.config.lambda_adv_pert,
        "lambda_adv_cov": pipeline.config.lambda_adv_cov,
        "lambda_embedding_reg": pipeline.config.lambda_embedding_reg,
        "beta": pipeline.config.beta,
    }
    value_tag = f"{arguments.value:g}".replace(".", "p")
    record = common.evaluate_run(
        pipeline,
        name="pertubix",
        seed=arguments.seed,
        block="6.2",
        run_id=f"6.2_{arguments.knob}_{value_tag}_seed{arguments.seed}",
        extra_config=extra,
    )
    # The variational term is the other half of prediction P4. epoch=-1 with a
    # non-test split resolves to the last recorded training epoch.
    record["metrics"]["final_sub_losses"] = {
        name: float(np.asarray(dynamics.get(epoch=-1, split="train")).mean())
        for name, dynamics in pipeline.result.sub_losses.losses()
        if name in ("recon_loss", "var_loss")
    }
    common.append_metrics([record])
    print(f"recorded {record['run_id']} (job {record['job_id']})")
    print("  basal leakage:", {
        label: round(probe["balanced_accuracy"], 3)
        for label, probe in record["metrics"]["leakage_basal"].items()
    })
    print("  counterfactual:", record["metrics"]["counterfactual"])
    print("  final sub losses:", record["metrics"]["final_sub_losses"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
