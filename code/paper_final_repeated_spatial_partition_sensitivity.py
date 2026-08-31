from __future__ import annotations

"""Repeated geographic-partition sensitivity for the inventory increment.

This submission-stage sensitivity keeps the frozen sample, df=4 formulas, and
fold-wise design-matrix construction.  It varies only the seed used to form
five geographic k-means folds and compares the terrain-plus-spatial-only model
with the frozen full specification under the same folds in every repetition.

The repetitions are robustness scenarios, not independent observations.  Their
empirical distribution is therefore summarized descriptively without a p value
or confidence interval.
"""

import json
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import patsy

import analyze_wsci_plot_relationships as exploratory
import paper_final_nested_model_comparison as nested
import paper_final_wsci_analysis as paper


N_REPETITIONS = 50
FIRST_SEED = paper.RANDOM_SEED
N_FOLDS = 5


def spatial_cv_metrics(data: pd.DataFrame, formula: str) -> dict[str, float]:
    observed = data["wsci_matched"].to_numpy(dtype=float)
    folds = data["spatial_fold"].to_numpy(dtype=int)
    prediction = np.full(len(data), np.nan, dtype=float)
    for fold in sorted(np.unique(folds)):
        train = data.loc[folds != fold]
        test = data.loc[folds == fold]
        y_train, x_train = patsy.dmatrices(formula, train, return_type="dataframe")
        x_test = np.asarray(
            patsy.build_design_matrices([x_train.design_info], test)[0], dtype=float
        )
        beta, *_ = np.linalg.lstsq(
            np.asarray(x_train, dtype=float),
            np.asarray(y_train, dtype=float).ravel(),
            rcond=None,
        )
        prediction[folds == fold] = x_test @ beta
    if not np.isfinite(prediction).all():
        raise AssertionError("Repeated spatial CV produced incomplete predictions")
    return {
        key: float(value)
        for key, value in exploratory._regression_metrics(observed, prediction).items()
    }


def describe(values: pd.Series) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)),
        "minimum": float(values.min()),
        "q025": float(values.quantile(0.025)),
        "q25": float(values.quantile(0.25)),
        "median": float(values.median()),
        "q75": float(values.quantile(0.75)),
        "q975": float(values.quantile(0.975)),
        "maximum": float(values.max()),
    }


def partition_signature(folds: np.ndarray) -> str:
    """Return a label-invariant hash of the fold membership sets."""
    memberships = [tuple(np.flatnonzero(folds == fold).tolist()) for fold in np.unique(folds)]
    memberships.sort()
    payload = "|".join(",".join(map(str, members)) for members in memberships)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()[:16]


def run(project_root: str | Path) -> pd.DataFrame:
    root = Path(project_root).resolve()
    _, data, metadata = paper.load_analysis_sample(root)
    specifications = nested.model_specifications()
    terrain_formula = specifications["terrain_spatial_only"][1]
    full_formula = specifications["full"][1]

    rows: list[dict[str, Any]] = []
    for repetition, seed in enumerate(range(FIRST_SEED, FIRST_SEED + N_REPETITIONS), start=1):
        repeated = exploratory.assign_validation_folds(data, n_folds=N_FOLDS, seed=seed)
        terrain = spatial_cv_metrics(repeated, terrain_formula)
        full = spatial_cv_metrics(repeated, full_formula)
        fold_sizes = repeated["spatial_fold"].value_counts()
        rows.append(
            {
                "repetition": repetition,
                "seed": seed,
                "n": int(len(repeated)),
                "folds": int(fold_sizes.size),
                "smallest_fold_n": int(fold_sizes.min()),
                "largest_fold_n": int(fold_sizes.max()),
                "partition_signature": partition_signature(
                    repeated["spatial_fold"].to_numpy(dtype=int)
                ),
                "terrain_spatial_cv_r2": terrain["r2"],
                "full_spatial_cv_r2": full["r2"],
                "inventory_increment_spatial_cv_r2": full["r2"] - terrain["r2"],
                "terrain_spatial_cv_rmse": terrain["rmse"],
                "full_spatial_cv_rmse": full["rmse"],
                "inventory_rmse_reduction": terrain["rmse"] - full["rmse"],
                "terrain_spatial_cv_mae": terrain["mae"],
                "full_spatial_cv_mae": full["mae"],
                "inventory_mae_reduction": terrain["mae"] - full["mae"],
            }
        )

    result = pd.DataFrame(rows)
    primary = result.loc[result["seed"] == paper.RANDOM_SEED].iloc[0]
    if not np.isclose(primary["terrain_spatial_cv_r2"], 0.5704193433847868, atol=1e-12):
        raise AssertionError("Primary terrain-plus-spatial CV result did not reproduce")
    if not np.isclose(primary["full_spatial_cv_r2"], 0.6259875659971692, atol=1e-12):
        raise AssertionError("Primary full-model spatial CV result did not reproduce")
    if int(result["n"].nunique()) != 1 or int(result["n"].iloc[0]) != 1129:
        raise AssertionError("Repeated sensitivity changed the frozen sample")
    if int(result["folds"].min()) != N_FOLDS:
        raise AssertionError("A repeated partition did not contain five folds")

    increment_summary = describe(result["inventory_increment_spatial_cv_r2"])
    rmse_summary = describe(result["inventory_rmse_reduction"])
    mae_summary = describe(result["inventory_mae_reduction"])
    positive_r2 = int((result["inventory_increment_spatial_cv_r2"] > 0).sum())
    positive_rmse = int((result["inventory_rmse_reduction"] > 0).sum())
    unique_partitions = int(result["partition_signature"].nunique())
    unique = result.drop_duplicates("partition_signature").copy()
    unique_increment_summary = describe(unique["inventory_increment_spatial_cv_r2"])
    unique_rmse_summary = describe(unique["inventory_rmse_reduction"])
    unique_positive_r2 = int((unique["inventory_increment_spatial_cv_r2"] > 0).sum())
    unique_positive_rmse = int((unique["inventory_rmse_reduction"] > 0).sum())

    summary_row = pd.DataFrame(
        [
            {
                "repetitions": N_REPETITIONS,
                "seed_start": FIRST_SEED,
                "seed_end": FIRST_SEED + N_REPETITIONS - 1,
                "unique_partitions": unique_partitions,
                "unique_partition_increment_r2_median": unique_increment_summary["median"],
                "unique_partition_increment_r2_q25": unique_increment_summary["q25"],
                "unique_partition_increment_r2_q75": unique_increment_summary["q75"],
                "unique_partition_increment_r2_min": unique_increment_summary["minimum"],
                "unique_partition_increment_r2_max": unique_increment_summary["maximum"],
                "unique_partitions_with_positive_increment": unique_positive_r2,
                "unique_positive_increment_fraction": unique_positive_r2 / unique_partitions,
                "seed_weighted_increment_r2_median": increment_summary["median"],
                "positive_increment_repetitions": positive_r2,
                "positive_increment_fraction": positive_r2 / N_REPETITIONS,
                "unique_partition_rmse_reduction_median": unique_rmse_summary["median"],
                "unique_partition_rmse_reduction_q25": unique_rmse_summary["q25"],
                "unique_partition_rmse_reduction_q75": unique_rmse_summary["q75"],
                "unique_partitions_with_rmse_reduction": unique_positive_rmse,
                "unique_positive_rmse_reduction_fraction": unique_positive_rmse / unique_partitions,
                "seed_weighted_rmse_reduction_median": rmse_summary["median"],
                "positive_rmse_reduction_repetitions": positive_rmse,
                "positive_rmse_reduction_fraction": positive_rmse / N_REPETITIONS,
            }
        ]
    )

    detail_path = root / "paper_final_repeated_spatial_partitions_2022.csv"
    summary_path = root / "paper_final_repeated_spatial_partition_summary_2022.csv"
    json_path = root / "paper_final_repeated_spatial_partition_validation_2022.json"
    result.to_csv(detail_path, index=False, encoding="utf-8-sig")
    summary_row.to_csv(summary_path, index=False, encoding="utf-8-sig")

    validation = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "VERIFIED",
        "scope": (
            "Submission-stage sensitivity only. The frozen primary sample, formulas, "
            "and primary seed-2026 folds were not changed."
        ),
        "design": {
            "n": int(len(data)),
            "repetitions": N_REPETITIONS,
            "seeds": [FIRST_SEED, FIRST_SEED + N_REPETITIONS - 1],
            "folds_per_repetition": N_FOLDS,
            "unique_partitions": unique_partitions,
            "partition_method": "scipy.cluster.vq.kmeans2 on approximate-kilometer coordinates",
            "paired_models": ["terrain_spatial_only", "full"],
            "source_metadata": metadata,
        },
        "primary_partition_reproduction": primary.to_dict(),
        "inventory_increment_spatial_cv_r2": increment_summary,
        "inventory_rmse_reduction": rmse_summary,
        "inventory_mae_reduction": mae_summary,
        "unique_partition_summaries": {
            "inventory_increment_spatial_cv_r2": unique_increment_summary,
            "inventory_rmse_reduction": unique_rmse_summary,
            "positive_r2_increment_count": unique_positive_r2,
            "positive_rmse_reduction_count": unique_positive_rmse,
        },
        "directional_stability": {
            "positive_r2_increment_count": positive_r2,
            "positive_r2_increment_fraction": positive_r2 / N_REPETITIONS,
            "positive_rmse_reduction_count": positive_rmse,
            "positive_rmse_reduction_fraction": positive_rmse / N_REPETITIONS,
        },
        "interpretation_boundary": [
            "Repeated partitions are robustness scenarios, not independent statistical replicates.",
            "The empirical ranges are descriptive and are not confidence intervals.",
            "The sensitivity tests whether the direction of inventory gain depends on one k-means partition.",
            "It does not replace the frozen primary folds or reselect the model.",
        ],
    }
    json_path.write_text(
        json.dumps(validation, ensure_ascii=False, indent=2, default=paper._json_default),
        encoding="utf-8",
    )

    print(summary_row.to_string(index=False))
    print(f"Wrote {detail_path.name}, {summary_path.name}, and {json_path.name}")
    return result


if __name__ == "__main__":
    run(Path(__file__).resolve().parent)
