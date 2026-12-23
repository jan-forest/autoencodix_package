"""Turn ``metrics.json`` into the tables the report quotes.

Reads only the per-run records written by the block scripts and prints
mean +- sample standard deviation per pipeline (block 6.1) or per sweep point
(block 6.2). It computes nothing about runtime, tokens or cost: those are the
collectors' business.

The file is deliberately not called ``tabulate.py``: the block scripts put this
directory on ``sys.path``, and that name would shadow the third-party
``tabulate`` package that ``torch`` imports.

Usage:
    python experiments/pertubix_feasibility/make_tables.py --block 6.1
    python experiments/pertubix_feasibility/make_tables.py --block 6.2
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
METRICS_PATH = os.path.join(HERE, "metrics.json")

# (column label, path into the record's "metrics" object)
BLOCK_61_COLUMNS = [
    ("test_mse", ("reconstruction", "mse")),
    ("test_mae", ("reconstruction", "mae")),
    ("cell_type_bacc", ("downstream", "cell_type", "balanced_accuracy")),
    ("pert_bacc", ("leakage", "is_diseased", "balanced_accuracy")),
    ("cov_bacc", ("leakage", "tissue_general", "balanced_accuracy")),
    ("batch_bacc", ("leakage", "assay", "balanced_accuracy")),
    ("silhouette_cell_type", ("latent_structure", "silhouette_cell_type")),
    ("silhouette_pert", ("latent_structure", "silhouette_is_diseased")),
    ("mean_abs_offdiag_corr", ("latent_structure", "mean_abs_offdiag_correlation")),
    ("dead_dim_share", ("latent_structure", "dead_dimension_share")),
]

BLOCK_61_BASAL_COLUMNS = [
    ("basal_pert_bacc", ("leakage_basal", "is_diseased", "balanced_accuracy")),
    ("basal_cov_bacc", ("leakage_basal", "tissue_general", "balanced_accuracy")),
    ("basal_batch_bacc", ("leakage_basal", "assay", "balanced_accuracy")),
    (
        "basal_cell_type_bacc",
        ("downstream_basal", "cell_type", "balanced_accuracy"),
    ),
    ("pert_embedding_norm", ("counterfactual", "pert_embedding_norm")),
    ("cf_mean_abs_shift", ("counterfactual", "counterfactual_mean_abs_shift")),
]


def dig(record: Dict[str, Any], path) -> Optional[float]:
    """Follow a key path into a nested dict.

    Args:
        record: The nested dict.
        path: Sequence of keys.

    Returns:
        The value, or None if any key is missing.
    """
    current: Any = record
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return float(current) if isinstance(current, (int, float)) else None


def load(block: str) -> List[Dict[str, Any]]:
    """Return all records of one block.

    Args:
        block: Block identifier, e.g. "6.1".

    Returns:
        The matching records.
    """
    with open(METRICS_PATH, "r", encoding="utf-8") as handle:
        records = json.load(handle)
    return [r for r in records if r.get("block") == block]


def fmt(values: List[float]) -> str:
    """Format a list as ``mean +- sd`` with the number of runs.

    Args:
        values: The per-seed values.

    Returns:
        A string, or "-" if nothing was measured.
    """
    clean = [v for v in values if v is not None]
    if not clean:
        return "-"
    array = np.asarray(clean, dtype=np.float64)
    spread = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return "%.4f +- %.4f (n=%d)" % (float(array.mean()), spread, array.size)


def table_61() -> None:
    """Print the block 6.1 comparison table."""
    records = load("6.1")
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(record["pipeline"], []).append(record)

    order = [name for name in ("varix", "supervisix", "pertubix") if name in groups]
    order += [name for name in sorted(groups) if name not in order]

    print("## Block 6.1 - reference comparison (mean +- sample sd over seeds)\n")
    print("Latent space probed per pipeline:")
    for name in order:
        kinds = sorted({r["metrics"].get("latent_kind", "?") for r in groups[name]})
        seeds = sorted(r["seed"] for r in groups[name])
        print("  %-12s %-9s seeds %s" % (name, ",".join(kinds), seeds))
    print()

    width = max(len(label) for label, _ in BLOCK_61_COLUMNS) + 2
    header = "metric".ljust(width) + "".join(n.ljust(26) for n in order)
    print(header)
    print("-" * len(header))
    for label, path in BLOCK_61_COLUMNS:
        row = label.ljust(width)
        for name in order:
            row += fmt([dig(r["metrics"], path) for r in groups[name]]).ljust(26)
        print(row)

    pertubix = groups.get("pertubix", [])
    if pertubix:
        print("\n### Pertubix only: the basal latent beside the composed one\n")
        width = max(len(label) for label, _ in BLOCK_61_BASAL_COLUMNS) + 2
        for label, path in BLOCK_61_BASAL_COLUMNS:
            print(label.ljust(width) + fmt([dig(r["metrics"], path) for r in pertubix]))
        print("\n### Basal vs composed, same runs\n")
        pairs = [
            ("is_diseased (PERT)", "leakage_basal", "leakage_composed", "is_diseased"),
            (
                "tissue_general (COV)",
                "leakage_basal",
                "leakage_composed",
                "tissue_general",
            ),
            ("assay (BATCH)", "leakage_basal", "leakage_composed", "assay"),
        ]
        print("%-22s %-26s %-26s %s" % ("label", "basal", "composed", "difference"))
        for title, basal_key, composed_key, column in pairs:
            basal = [
                dig(r["metrics"], (basal_key, column, "balanced_accuracy"))
                for r in pertubix
            ]
            composed = [
                dig(r["metrics"], (composed_key, column, "balanced_accuracy"))
                for r in pertubix
            ]
            differences = [
                c - b
                for b, c in zip(basal, composed)
                if b is not None and c is not None
            ]
            print(
                "%-22s %-26s %-26s %s"
                % (title, fmt(basal), fmt(composed), fmt(differences))
            )


SWEEP_COLUMNS = [
    ("test_mse", ("reconstruction", "mse")),
    ("basal_pert_bacc", ("leakage_basal", "is_diseased", "balanced_accuracy")),
    ("basal_cov_bacc", ("leakage_basal", "tissue_general", "balanced_accuracy")),
    ("basal_batch_bacc", ("leakage_basal", "assay", "balanced_accuracy")),
    ("composed_pert_bacc", ("leakage_composed", "is_diseased", "balanced_accuracy")),
    ("pert_emb_norm", ("counterfactual", "pert_embedding_norm")),
    ("cov_emb_norm", ("counterfactual", "cov_embedding_norm_mean")),
    ("cf_mean_abs_shift", ("counterfactual", "counterfactual_mean_abs_shift")),
    ("final_recon_loss", ("final_sub_losses", "recon_loss")),
    ("final_var_loss", ("final_sub_losses", "var_loss")),
]


def table_62() -> None:
    """Print one table per swept knob, values in sweep order."""
    records = load("6.2")
    knobs: Dict[str, Dict[float, List[Dict[str, Any]]]] = {}
    for record in records:
        knob = record["config"]["pipeline_specific"].get("swept_knob")
        value = record["config"]["pipeline_specific"].get("swept_value")
        if knob is None:
            continue
        knobs.setdefault(knob, {}).setdefault(float(value), []).append(record)

    print("## Block 6.2 - behaviour sweep (mean +- sample sd over seeds)\n")
    for knob in sorted(knobs):
        print("### %s\n" % knob)
        values = sorted(knobs[knob])
        width = max(len(label) for label, _ in SWEEP_COLUMNS) + 2
        header = "metric".ljust(width) + "".join(
            ("%s=%g" % (knob, v)).ljust(26) for v in values
        )
        print(header)
        print("-" * len(header))
        for label, path in SWEEP_COLUMNS:
            row = label.ljust(width)
            empty = True
            cells = []
            for value in values:
                text = fmt([dig(r["metrics"], path) for r in knobs[knob][value]])
                empty = empty and text == "-"
                cells.append(text.ljust(26))
            if not empty:
                print(row + "".join(cells))
        print()


def aggregate(values: List[float]) -> Optional[Dict[str, Any]]:
    """Return mean, sample sd and n for a list of per-seed values.

    Args:
        values: The per-seed values, possibly with None entries.

    Returns:
        Dict with ``mean``, ``sd`` and ``n``, or None if nothing was measured.
    """
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    array = np.asarray(clean, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "n": int(array.size),
    }


def write_summary() -> str:
    """Write every aggregate the report quotes to ``summary.json``.

    The report must cite a field in a machine-written file for each number it
    states. The per-run values live in ``metrics.json``; the means and spreads
    over seeds are derived here, so they need a generated home of their own
    rather than being typed into the prose.

    Returns:
        The path written.
    """
    summary: Dict[str, Any] = {
        "note": (
            "Generated by make_tables.py --write from metrics.json. "
            "mean/sd/n are over seeds; sd is the sample standard deviation and "
            "is 0.0 for a single run."
        ),
        "6.1": {},
        "6.2": {},
    }

    groups: Dict[str, List[Dict[str, Any]]] = {}
    for record in load("6.1"):
        groups.setdefault(record["pipeline"], []).append(record)
    for pipeline, records in groups.items():
        entry: Dict[str, Any] = {
            "seeds": sorted(r["seed"] for r in records),
            "latent_kind": sorted(
                {r["metrics"].get("latent_kind", "?") for r in records}
            ),
        }
        for label, path in BLOCK_61_COLUMNS + BLOCK_61_BASAL_COLUMNS:
            value = aggregate([dig(r["metrics"], path) for r in records])
            if value is not None:
                entry[label] = value
        summary["6.1"][pipeline] = entry

    knobs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for record in load("6.2"):
        knob = record["config"]["pipeline_specific"].get("swept_knob")
        value = record["config"]["pipeline_specific"].get("swept_value")
        if knob is None:
            continue
        knobs.setdefault(knob, {}).setdefault("%g" % float(value), []).append(record)
    for knob, by_value in knobs.items():
        summary["6.2"][knob] = {}
        for value, records in by_value.items():
            entry = {"seeds": sorted(r["seed"] for r in records)}
            for label, path in SWEEP_COLUMNS:
                aggregated = aggregate([dig(r["metrics"], path) for r in records])
                if aggregated is not None:
                    entry[label] = aggregated
            summary["6.2"][knob][value] = entry

    path = os.path.join(HERE, "summary.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return path


def main() -> int:
    """Print the requested table, or write the aggregates to ``summary.json``.

    Returns:
        0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", choices=["6.1", "6.2"])
    parser.add_argument(
        "--write",
        action="store_true",
        help="write summary.json with every aggregate the report cites",
    )
    arguments = parser.parse_args()
    if arguments.write:
        print("wrote", write_summary())
        return 0
    if not arguments.block:
        parser.error("give --block or --write")
    if arguments.block == "6.1":
        table_61()
    else:
        table_62()
    return 0


if __name__ == "__main__":
    sys.exit(main())
