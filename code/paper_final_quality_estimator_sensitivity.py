from __future__ import annotations

"""Final-model quality-threshold and estimator sensitivity analysis.

This module leaves the frozen primary analysis unchanged.  It applies the same
df=4 natural-spline specification to alternative WSCI quality-coverage
thresholds and, on the frozen primary sample, to inverse-uncertainty WLS and
Huber robust regression.  All reported pseudo-R2 values are calculated on the
unweighted response scale so estimator comparisons have a common definition.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf

import analyze_wsci_plot_relationships as exploratory
import paper_final_wsci_analysis as paper


RANDOM_SEED = 2026


def _formula(
    outcome: str,
    omitted_block: str | None = None,
    alternative_structure: bool = False,
) -> str:
    components = paper.formula_components(paper.SPLINE_DF)
    if alternative_structure:
        components["tree_structure"] = "z_log_stem + z_qmd + z_dbh_cv"
    ordered_blocks = [
        "context",
        "tree_structure",
        "mean_height",
        "species",
        "terrain",
        "spatial",
    ]
    terms = [components[key] for key in ordered_blocks if key != omitted_block]
    return f"{outcome} ~ " + " + ".join(terms)


def _clipped_uncertainty_weights(data: pd.DataFrame) -> np.ndarray:
    raw = 1.0 / np.square(data["total_sd_matched"].to_numpy(dtype=float))
    low, high = np.quantile(raw, [0.05, 0.95])
    return np.clip(raw, low, high)


def _unweighted_metrics(observed: np.ndarray, predicted: np.ndarray, p: int) -> dict[str, float]:
    residual = observed - predicted
    sse = float(np.sum(np.square(residual)))
    sst = float(np.sum(np.square(observed - observed.mean())))
    r2 = 1.0 - sse / sst
    n = len(observed)
    adjusted = 1.0 - (1.0 - r2) * (n - 1) / (n - p) if n > p else float("nan")
    return {
        "unweighted_r2": r2,
        "unweighted_adjusted_r2": adjusted,
        "unweighted_rmse": float(np.sqrt(np.mean(np.square(residual)))),
    }


def _fit(
    data: pd.DataFrame,
    formula: str,
    estimator: str,
) -> tuple[Any, np.ndarray, dict[str, float]]:
    observed = data[formula.split("~", 1)[0].strip()].to_numpy(dtype=float)
    if estimator == "OLS":
        model = smf.ols(formula, data=data).fit()
    elif estimator == "WLS":
        model = smf.wls(
            formula,
            data=data,
            weights=_clipped_uncertainty_weights(data),
        ).fit()
    elif estimator == "Huber":
        model = smf.rlm(formula, data=data, M=sm.robust.norms.HuberT()).fit(maxiter=500)
    else:
        raise ValueError(estimator)
    predicted = np.asarray(model.fittedvalues, dtype=float)
    metrics = _unweighted_metrics(observed, predicted, len(model.params))
    return model, predicted, metrics


def _cross_validate(
    data: pd.DataFrame,
    formula: str,
    estimator: str,
) -> dict[str, float]:
    outcome = formula.split("~", 1)[0].strip()
    observed = data[outcome].to_numpy(dtype=float)
    prediction = np.full(len(data), np.nan, dtype=float)
    folds = data["spatial_fold"].to_numpy(dtype=int)

    for fold in sorted(np.unique(folds)):
        train = data.loc[folds != fold]
        test = data.loc[folds == fold]
        y_train, x_train = patsy.dmatrices(formula, train, return_type="dataframe")
        x_test = np.asarray(
            patsy.build_design_matrices([x_train.design_info], test)[0], dtype=float
        )
        y_array = np.asarray(y_train, dtype=float).ravel()
        x_array = np.asarray(x_train, dtype=float)

        if estimator == "OLS":
            beta, *_ = np.linalg.lstsq(x_array, y_array, rcond=None)
        elif estimator == "WLS":
            weights = _clipped_uncertainty_weights(train)
            root_weight = np.sqrt(weights)
            beta, *_ = np.linalg.lstsq(
                x_array * root_weight[:, None],
                y_array * root_weight,
                rcond=None,
            )
        elif estimator == "Huber":
            fitted = sm.RLM(y_array, x_array, M=sm.robust.norms.HuberT()).fit(maxiter=500)
            beta = np.asarray(fitted.params, dtype=float)
        else:
            raise ValueError(estimator)
        prediction[folds == fold] = x_test @ beta

    if not np.isfinite(prediction).all():
        raise AssertionError(f"Incomplete spatial-CV predictions for {estimator}")
    metrics = exploratory._regression_metrics(observed, prediction)
    return {
        "spatial_cv_r2": float(metrics["r2"]),
        "spatial_cv_rmse": float(metrics["rmse"]),
    }


def _block_deltas(
    data: pd.DataFrame,
    outcome: str,
    estimator: str,
    full_r2: float,
    alternative_structure: bool = False,
) -> dict[str, float]:
    result: dict[str, float] = {}
    for block in ("terrain", "species", "mean_height", "tree_structure", "context", "spatial"):
        _, _, reduced_metrics = _fit(
            data,
            _formula(outcome, block, alternative_structure),
            estimator,
        )
        result[f"{block}_delta_unweighted_r2"] = (
            full_r2 - reduced_metrics["unweighted_r2"]
        )
    return result


def _scenario_row(
    data: pd.DataFrame,
    scenario: str,
    label: str,
    outcome: str,
    estimator: str,
    primary_ols_fitted: np.ndarray | None = None,
    alternative_structure: bool = False,
) -> dict[str, Any]:
    formula = _formula(outcome, alternative_structure=alternative_structure)
    model, fitted, metrics = _fit(data, formula, estimator)
    cv = _cross_validate(data, formula, estimator)
    row: dict[str, Any] = {
        "scenario": scenario,
        "scenario_label": label,
        "outcome": outcome,
        "estimator": estimator,
        "n": int(len(data)),
        "parameters": int(len(model.params)),
        **metrics,
        **cv,
        **_block_deltas(
            data,
            outcome,
            estimator,
            metrics["unweighted_r2"],
            alternative_structure,
        ),
    }
    if estimator == "OLS" and hasattr(model, "rsquared_adj"):
        row["native_adjusted_r2"] = float(model.rsquared_adj)
        row["aic"] = float(model.aic)
    elif estimator == "WLS":
        row["native_adjusted_r2"] = float(model.rsquared_adj)
        row["aic"] = float(model.aic)
    else:
        row["native_adjusted_r2"] = float("nan")
        row["aic"] = float("nan")

    if primary_ols_fitted is not None and len(primary_ols_fitted) == len(fitted):
        row["fitted_pearson_r_vs_primary_ols"] = float(
            np.corrcoef(primary_ols_fitted, fitted)[0, 1]
        )
        row["fitted_mae_vs_primary_ols"] = float(
            np.mean(np.abs(primary_ols_fitted - fitted))
        )
    else:
        row["fitted_pearson_r_vs_primary_ols"] = float("nan")
        row["fitted_mae_vs_primary_ols"] = float("nan")
    return row


def run(project_root: str | Path) -> pd.DataFrame:
    root = Path(project_root).resolve()
    full, primary, _ = paper.load_analysis_sample(root)

    primary_formula = _formula("wsci_matched")
    _, primary_fitted, _ = _fit(primary, primary_formula, "OLS")
    rows = [
        _scenario_row(
            primary,
            "qc_90_ols",
            "Frozen primary sample: QC-covered area >= 0.90",
            "wsci_matched",
            "OLS",
            primary_fitted,
        )
    ]

    quality_scenarios = [
        ("qc_any_ols", "QC-covered area > 0", full["cover_qc_matched"].gt(0)),
        ("qc_95_ols", "QC-covered area >= 0.95", full["cover_qc_matched"].ge(0.95)),
        ("qc_100_ols", "QC-covered area = 1.00", full["cover_qc_matched"].ge(1.0)),
    ]
    base_mask = full["has_tree_data"].eq(1) & full["wsci_matched"].notna()
    for scenario, label, quality_mask in quality_scenarios:
        subset = full.loc[base_mask & quality_mask].copy()
        subset, _ = exploratory.add_model_variables(subset)
        subset = exploratory.assign_validation_folds(subset, seed=RANDOM_SEED)
        rows.append(_scenario_row(subset, scenario, label, "wsci_matched", "OLS"))

    for estimator, scenario, label in [
        ("WLS", "qc_90_wls", "Frozen primary sample: inverse-uncertainty WLS"),
        ("Huber", "qc_90_huber", "Frozen primary sample: Huber robust regression"),
    ]:
        rows.append(
            _scenario_row(
                primary,
                scenario,
                label,
                "wsci_matched",
                estimator,
                primary_fitted,
            )
        )

    rows.append(
        _scenario_row(
            primary,
            "qc_90_alternative_structure",
            "Frozen primary sample: alternative stem-density, QMD and DBH-CV block",
            "wsci_matched",
            "OLS",
            primary_fitted,
            alternative_structure=True,
        )
    )

    result = pd.DataFrame(rows)
    csv_path = root / "paper_final_quality_estimator_sensitivity_2022.csv"
    json_path = root / "paper_final_quality_estimator_sensitivity_2022.json"
    result.to_csv(csv_path, index=False, encoding="utf-8-sig")
    payload = {
        "purpose": (
            "Sensitivity analysis only; the frozen primary sample and primary OLS model "
            "are unchanged."
        ),
        "formula": primary_formula,
        "quality_thresholds": [">0", ">=0.90", ">=0.95", "=1.00"],
        "weighting": "1 / total_sd_matched^2, clipped at the 5th and 95th percentiles",
        "comparison_metric": (
            "Unweighted response-scale R2 and RMSE are used for cross-estimator comparisons."
        ),
        "rows": result.replace({np.nan: None}).to_dict(orient="records"),
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    output = run(Path(__file__).resolve().parent)
    columns = [
        "scenario",
        "n",
        "estimator",
        "unweighted_adjusted_r2",
        "spatial_cv_r2",
        "spatial_cv_rmse",
        "terrain_delta_unweighted_r2",
        "species_delta_unweighted_r2",
        "mean_height_delta_unweighted_r2",
        "fitted_pearson_r_vs_primary_ols",
    ]
    print(output[columns].to_string(index=False))
