"""Render the Pertubix latent-component figure from a saved pipeline.

Thin wrapper around ``Pertubix.show_latent_components``, which lives in the
package; this script only loads a pipeline from disk and writes the figure to
SVG and PNG, so the plot can be regenerated without re-running the tutorial.

Usage:
    python experiments/pertubix_feasibility/plot_latent_components.py \
        --pipeline tutorial_res/pertubix --split all
"""

import argparse
import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")

warnings.filterwarnings("ignore", message=".*n_jobs value.*")
warnings.filterwarnings("ignore", category=UserWarning, module="umap")


def main() -> int:
    """Load a pipeline, plot its latent decomposition and write the files.

    Returns:
        0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pipeline",
        default="tutorial_res/pertubix",
        help="path the pipeline was saved to",
    )
    parser.add_argument(
        "--split",
        default="all",
        help='"train", "valid", "test", or "all" for every cell',
    )
    parser.add_argument(
        "--color-by",
        nargs="*",
        default=None,
        help="metadata columns to use as rows; default: perturbation + covariates",
    )
    parser.add_argument(
        "--max-levels",
        type=int,
        default=12,
        help="skip colourings with more levels than this",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--point-size", type=float, default=4.0)
    parser.add_argument(
        "--out",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "latent_components"
        ),
        help="output path without extension",
    )
    arguments = parser.parse_args()

    import autoencodix as acx

    pipeline = acx.Pertubix.load(arguments.pipeline)
    figure = pipeline.show_latent_components(
        split=arguments.split,
        color_by=arguments.color_by,
        max_levels=arguments.max_levels,
        point_size=arguments.point_size,
        seed=arguments.seed,
    )
    for extension in ("svg", "png"):
        path = f"{arguments.out}.{extension}"
        figure.savefig(path, facecolor="white", bbox_inches="tight", dpi=150)
        print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
