"""Diagnostic: is a Pertubix run reproducible across processes?

Two executions of the tutorial notebook with identical settings produced
identical ``Varix`` and ``Supervisix`` numbers but different ``Pertubix`` ones,
so something in the adversarial path is not reproducible even though
``reproducible=True`` sets ``torch.use_deterministic_algorithms(True)``.

This script trains one short run and prints its test MSE and the final value of
every sub-loss. Running it twice with the same ``--variant`` and comparing the
printed lines localises the problem: ``full`` has the discriminators,
``no_adv`` keeps the additive embeddings but switches the adversarial weights
off, and ``varix`` is the baseline that is known to reproduce.

Usage:
    python experiment_log-tools/run.py --category ae_training \
        --label repro_full_a -- \
        python experiments/pertubix_feasibility/check_reproducibility.py \
            --variant full
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402

#: Short run: the question is whether two processes agree, not how good it gets.
EPOCHS = 10


def main() -> int:
    """Train one short run and print numbers to compare across processes.

    Returns:
        0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["full", "no_adv", "varix"], required=True)
    parser.add_argument("--seed", type=int, default=1)
    arguments = parser.parse_args()

    overrides = {"epochs": EPOCHS}
    if arguments.variant == "no_adv":
        overrides.update({"lambda_adv_pert": 0.0, "lambda_adv_cov": 0.0})
    name = "varix" if arguments.variant == "varix" else "pertubix"

    adata = common.load_subset()
    data = common.make_datapackage(adata)
    pipeline = common.build_pipeline(name, arguments.seed, data, overrides=overrides)
    pipeline.preprocess()
    pipeline.fit()
    pipeline.predict()

    errors = common.reconstruction_error(pipeline, "test")
    print("VARIANT %s seed %s" % (arguments.variant, arguments.seed))
    print("  test_mse %.12f" % errors["mse"])
    for loss_name, dynamics in sorted(pipeline.result.sub_losses.losses()):
        value = np.asarray(dynamics.get(epoch=-1, split="train"))
        if value.size:
            print("  %-28s %.12f" % (loss_name, float(value.mean())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
