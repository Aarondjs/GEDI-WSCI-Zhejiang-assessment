from __future__ import annotations

"""Reproducible plot-level analysis of GEDI WSCI and field forest metrics.

This module is designed for the ArcGIS Pro Python environment.  It uses only
packages already available there (NumPy, pandas, SciPy, patsy, statsmodels and
Matplotlib).  The primary analysis is observational and plot-level; all model
language and exported summaries therefore describe associations, not causes.
"""

import json
import math
import os
import re
import sqlite3
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera


RANDOM_SEED = 2026
PRIMARY_QC_COVERAGE = 0.90
SPATIAL_FOLDS = 5
RANDOM_FOLDS = 5

PALETTE = {
    "blue": "#2F6690",
    "blue_light": "#A9C6DA",
    "orange": "#D98324",
    "orange_light": "#F2C38B",
    "olive": "#718355",
    "grey": "#7A7A7A",
    "grey_light": "#D9D9D9",
    "ink": "#222222",
    "grid": "#E6E6E6",
}

CORRELATION_VARIABLES = {
    "avg_height": "林分平均树高（m）",
    "elevation_m": "海拔（m）",
    "slope_deg": "坡度（°）",
    "crown_dens": "郁闭度",
    "stem_density_ha": "株数密度（株/ha）",
    "basal_area_m2_ha": "断面积（m²/ha）",
    "quadratic_mean_dbh_cm": "二次平均胸径（cm）",
    "dbh_cv": "胸径变异系数",
    "dbh_gini": "胸径 Gini",
    "large_tree_density_ha": "大树密度（株/ha）",
    "large_tree_basal_area_ratio": "大树断面积比例",
    "top10pct_tree_basal_area_ratio": "最大10%样木断面积比例",
    "dbh_class_richness": "径级丰富度",
    "dbh_class_shannon": "径级 Shannon",
    "species_richness": "树种丰富度",
    "species_shannon_count": "株数加权树种 Shannon",
    "species_shannon_basal_area": "断面积加权树种 Shannon",
    "dominant_species_basal_area_ratio": "优势树种断面积比例",
}

MODEL_LABELS = {
    "M1_context": "M1 林分背景",
    "M2_stock": "M2 +断面积",
    "M3_structure": "M3 +径级结构",
    "M4_species": "M4 +树种多样性",
    "M5_height": "M5 +平均树高",
    "M6_terrain": "M6 +地形",
    "M7_spatial": "M7 +空间趋势",
}

BASE_TERMS = (
    "z_crown + C(age_group, Treatment(reference=1)) "
    "+ C(origin_class, Treatment(reference='planted')) "
    "+ C(survey_quarter, Treatment(reference='Q2'))"
)

MODEL_FORMULAS = {
    "M1_context": f"wsci_matched ~ {BASE_TERMS}",
    "M2_stock": f"wsci_matched ~ {BASE_TERMS} + z_basal",
    "M3_structure": (
        f"wsci_matched ~ {BASE_TERMS} + z_basal + z_dbh_shannon + z_top10"
    ),
    "M4_species": (
        f"wsci_matched ~ {BASE_TERMS} + z_basal + z_dbh_shannon + z_top10 "
        "+ z_rich + z_species_shannon"
    ),
    "M5_height": (
        f"wsci_matched ~ {BASE_TERMS} + z_basal + z_dbh_shannon + z_top10 "
        "+ z_rich + z_species_shannon + z_avg_height"
    ),
    "M6_terrain": (
        f"wsci_matched ~ {BASE_TERMS} + z_basal + z_dbh_shannon + z_top10 "
        "+ z_rich + z_species_shannon + z_avg_height + z_elevation + z_slope"
    ),
    "M7_spatial": (
        f"wsci_matched ~ {BASE_TERMS} + z_basal + z_dbh_shannon + z_top10 "
        "+ z_rich + z_species_shannon + z_avg_height + z_elevation + z_slope "
        "+ z_lon + z_lat "
        "+ I(z_lon ** 2) + I(z_lat ** 2) + I(z_lon * z_lat)"
    ),
}


def configure_chinese_matplotlib() -> str:
    import matplotlib
    from matplotlib import font_manager

    candidates = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans CN",
        "Arial Unicode MS",
    ]
    installed = {font.name for font in font_manager.fontManager.ttflist}
    selected = next((name for name in candidates if name in installed), "DejaVu Sans")
    matplotlib.rcParams.update(
        {
            "font.sans-serif": [selected, "DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.edgecolor": PALETTE["ink"],
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "text.color": PALETTE["ink"],
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    return selected


def benjamini_hochberg(p_values: pd.Series | np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    result = np.full(p.shape, np.nan, dtype=float)
    valid = np.isfinite(p)
    if not valid.any():
        return result
    values = p[valid]
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    result[np.flatnonzero(valid)] = restored
    return result


def _standardize(series: pd.Series) -> tuple[pd.Series, dict[str, float]]:
    mean = float(series.mean())
    sd = float(series.std(ddof=0))
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError(f"Cannot standardize {series.name}: SD={sd}")
    return (series - mean) / sd, {"mean": mean, "sd": sd}


def add_model_variables(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    result = data.copy()
    result["log_basal_area"] = np.log1p(result["basal_area_m2_ha"])
    result["log_stem_density"] = np.log1p(result["stem_density_ha"])
    mappings = {
        "avg_height": "z_avg_height",
        "elevation_m": "z_elevation",
        "slope_deg": "z_slope",
        "crown_dens": "z_crown",
        "log_basal_area": "z_basal",
        "dbh_class_shannon": "z_dbh_shannon",
        "top10pct_tree_basal_area_ratio": "z_top10",
        "species_richness": "z_rich",
        "species_shannon_basal_area": "z_species_shannon",
        "lon": "z_lon",
        "lat": "z_lat",
        "log_stem_density": "z_log_stem",
        "quadratic_mean_dbh_cm": "z_qmd",
        "dbh_cv": "z_dbh_cv",
    }
    scaling: dict[str, Any] = {}
    for source, destination in mappings.items():
        result[destination], scaling[destination] = _standardize(result[source])
        scaling[destination]["source"] = source
    return result, scaling


def prepare_primary_sample(
    source_csv: str | Path,
    plot_db: str | Path,
    min_qc_coverage: float = PRIMARY_QC_COVERAGE,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    full = pd.read_csv(source_csv, encoding="utf-8-sig")
    if full["plot_no"].duplicated().any():
        duplicates = full.loc[full["plot_no"].duplicated(False), "plot_no"].tolist()
        raise ValueError(f"plot_no is not unique in the combined table: {duplicates[:10]}")

    plot_db = Path(plot_db)
    if not plot_db.exists():
        raise FileNotFoundError(plot_db)
    with sqlite3.connect(plot_db) as connection:
        site = pd.read_sql_query(
            "SELECT plot_no, avg_height, height AS elevation_m, slope_deg FROM plot",
            connection,
        )
    if site["plot_no"].duplicated().any():
        duplicates = site.loc[site["plot_no"].duplicated(False), "plot_no"].tolist()
        raise ValueError(f"plot_no is not unique in SQLite plot table: {duplicates[:10]}")
    full = full.merge(site, on="plot_no", how="left", validate="one_to_one")

    required = [
        "plot_no",
        "lon",
        "lat",
        "has_tree_data",
        "wsci_matched",
        "wsci_all_matched",
        "cover_qc_matched",
        "cover_all_matched",
        "total_sd_matched",
        "survey_quarter",
        "age_group",
        "origin_class",
        "crown_dens",
        "avg_height",
        "elevation_m",
        "slope_deg",
        "basal_area_m2_ha",
        "stem_density_ha",
        "quadratic_mean_dbh_cm",
        "dbh_cv",
        "dbh_class_shannon",
        "top10pct_tree_basal_area_ratio",
        "species_richness",
        "species_shannon_basal_area",
    ]
    missing_columns = [column for column in required if column not in full.columns]
    if missing_columns:
        raise KeyError(f"Required columns are missing: {missing_columns}")

    mask = (
        full["has_tree_data"].eq(1)
        & full["wsci_matched"].notna()
        & full["cover_qc_matched"].ge(min_qc_coverage)
    )
    primary = full.loc[mask].copy()
    primary, scaling = add_model_variables(primary)
    model_fields = [
        "wsci_matched",
        "z_crown",
        "z_avg_height",
        "z_elevation",
        "z_slope",
        "z_basal",
        "z_dbh_shannon",
        "z_top10",
        "z_rich",
        "z_species_shannon",
        "z_lon",
        "z_lat",
        "age_group",
        "origin_class",
        "survey_quarter",
    ]
    missing_by_field = primary[model_fields].isna().sum().to_dict()
    if any(value > 0 for value in missing_by_field.values()):
        raise ValueError(f"Primary model fields contain missing values: {missing_by_field}")

    metadata = {
        "source_rows": int(len(full)),
        "primary_rows": int(len(primary)),
        "excluded_rows": int(len(full) - len(primary)),
        "filter": (
            f"has_tree_data == 1; wsci_matched not null; "
            f"cover_qc_matched >= {min_qc_coverage:.2f}"
        ),
        "duplicate_plot_no_count": int(full["plot_no"].duplicated().sum()),
        "plot_db": str(plot_db),
        "site_covariate_ranges": {
            column: {
                "min": float(primary[column].min()),
                "max": float(primary[column].max()),
                "missing": int(primary[column].isna().sum()),
            }
            for column in ("avg_height", "elevation_m", "slope_deg")
        },
        "model_missing_by_field": {key: int(value) for key, value in missing_by_field.items()},
        "scaling": scaling,
    }
    return full, primary, metadata


def assign_validation_folds(
    data: pd.DataFrame,
    n_folds: int = 5,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    result = data.copy()
    rng = np.random.default_rng(seed)
    random_fold = np.empty(len(result), dtype=int)
    random_fold[rng.permutation(len(result))] = np.arange(len(result)) % n_folds
    result["random_fold"] = random_fold + 1

    mean_lat_rad = math.radians(float(result["lat"].mean()))
    coordinates_km = np.column_stack(
        [
            (result["lon"] - result["lon"].mean()) * 111.32 * math.cos(mean_lat_rad),
            (result["lat"] - result["lat"].mean()) * 110.57,
        ]
    )
    _, spatial_labels = kmeans2(
        coordinates_km,
        n_folds,
        iter=100,
        thresh=1e-7,
        minit="++",
        seed=seed,
    )
    result["spatial_fold"] = spatial_labels.astype(int) + 1
    return result


def calculate_correlations(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    outcome = data["wsci_matched"].to_numpy(dtype=float)
    for variable, label in CORRELATION_VARIABLES.items():
        values = data[variable].to_numpy(dtype=float)
        valid = np.isfinite(values) & np.isfinite(outcome)
        pearson_r, pearson_p = stats.pearsonr(values[valid], outcome[valid])
        spearman_r, spearman_p = stats.spearmanr(values[valid], outcome[valid])
        rows.append(
            {
                "variable": variable,
                "label_cn": label,
                "n": int(valid.sum()),
                "pearson_r": float(pearson_r),
                "pearson_p": float(pearson_p),
                "spearman_rho": float(spearman_r),
                "spearman_p": float(spearman_p),
            }
        )
    result = pd.DataFrame(rows)
    result["pearson_q_bh"] = benjamini_hochberg(result["pearson_p"])
    result["spearman_q_bh"] = benjamini_hochberg(result["spearman_p"])
    result["abs_spearman_rho"] = result["spearman_rho"].abs()
    return result.sort_values("abs_spearman_rho", ascending=False).reset_index(drop=True)


def calculate_group_summaries(data: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for grouping in ("age_group", "origin_class", "survey_quarter"):
        for group_value, subset in data.groupby(grouping, dropna=False):
            values = subset["wsci_matched"].dropna()
            n = int(len(values))
            sd = float(values.std(ddof=1)) if n > 1 else float("nan")
            se = sd / math.sqrt(n) if n > 1 else float("nan")
            rows.append(
                {
                    "grouping": grouping,
                    "group": str(group_value),
                    "n": n,
                    "mean_wsci": float(values.mean()),
                    "sd_wsci": sd,
                    "median_wsci": float(values.median()),
                    "se_wsci": se,
                    "ci95_low": float(values.mean() - 1.96 * se) if n > 1 else float("nan"),
                    "ci95_high": float(values.mean() + 1.96 * se) if n > 1 else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def calculate_stratified_correlations(data: pd.DataFrame) -> pd.DataFrame:
    """Check key aggregate relationships within origin and age strata."""
    variables = {
        "avg_height": "林分平均树高",
        "elevation_m": "海拔",
        "slope_deg": "坡度",
        "basal_area_m2_ha": "断面积",
        "species_richness": "树种丰富度",
        "dbh_class_shannon": "径级Shannon",
    }
    rows: list[dict[str, Any]] = []
    for variable, label in variables.items():
        overall_rho, overall_p = stats.spearmanr(data[variable], data["wsci_matched"])
        rows.append(
            {
                "variable": variable,
                "label_cn": label,
                "stratifier": "overall",
                "stratum": "all",
                "n": int(len(data)),
                "spearman_rho": float(overall_rho),
                "spearman_p": float(overall_p),
                "opposite_to_overall": False,
                "significant_opposite_direction": False,
            }
        )
        for stratifier in ("origin_class", "age_group"):
            for stratum, subset in data.groupby(stratifier):
                if len(subset) < 20:
                    continue
                rho, p_value = stats.spearmanr(subset[variable], subset["wsci_matched"])
                opposite = bool(np.sign(rho) != np.sign(overall_rho) and rho != 0)
                rows.append(
                    {
                        "variable": variable,
                        "label_cn": label,
                        "stratifier": stratifier,
                        "stratum": str(stratum),
                        "n": int(len(subset)),
                        "spearman_rho": float(rho),
                        "spearman_p": float(p_value),
                        "opposite_to_overall": opposite,
                        "significant_opposite_direction": bool(opposite and p_value < 0.05),
                    }
                )
    return pd.DataFrame(rows)


def _term_label(term: str) -> str:
    labels = {
        "Intercept": "截距",
        "z_crown": "郁闭度（1 SD）",
        "z_basal": "log断面积（1 SD）",
        "z_dbh_shannon": "径级Shannon（1 SD）",
        "z_top10": "最大10%样木断面积比例（1 SD）",
        "z_rich": "树种丰富度（1 SD）",
        "z_species_shannon": "树种Shannon-断面积（1 SD）",
        "z_avg_height": "平均树高（1 SD）",
        "z_elevation": "海拔（1 SD）",
        "z_slope": "坡度（1 SD）",
        "z_lon": "经度（1 SD）",
        "z_lat": "纬度（1 SD）",
        "I(z_lon ** 2)": "经度二次项",
        "I(z_lat ** 2)": "纬度二次项",
        "I(z_lon * z_lat)": "经纬度交互项",
    }
    if term in labels:
        return labels[term]
    age_match = re.search(r"age_group.*\[T\.(\d+)\]", term)
    if age_match:
        return f"龄组{age_match.group(1)} vs 幼龄林"
    if "origin_class" in term and "natural" in term:
        return "天然林 vs 人工林"
    if "survey_quarter" in term and "Q3" in term:
        return "调查Q3 vs Q2"
    return term


def fit_hierarchical_models(
    data: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    models: dict[str, Any] = {}
    comparison_rows: list[dict[str, Any]] = []
    coefficient_rows: list[dict[str, Any]] = []
    previous_model = None

    for model_id, formula in MODEL_FORMULAS.items():
        model = smf.ols(formula, data=data).fit()
        models[model_id] = model
        robust = model.get_robustcov_results(cov_type="HC3")
        confidence = np.asarray(robust.conf_int(alpha=0.05), dtype=float)
        p_values = np.asarray(robust.pvalues, dtype=float)
        q_values = benjamini_hochberg(
            np.where(np.asarray(model.model.exog_names) == "Intercept", np.nan, p_values)
        )

        if previous_model is None:
            f_stat, f_p, df_diff = (float("nan"), float("nan"), float("nan"))
            delta_r2 = float("nan")
        else:
            f_stat, f_p, df_diff = model.compare_f_test(previous_model)
            delta_r2 = float(model.rsquared - previous_model.rsquared)

        comparison_rows.append(
            {
                "model_id": model_id,
                "model_label": MODEL_LABELS[model_id],
                "formula": formula,
                "n": int(model.nobs),
                "parameters": int(model.df_model + 1),
                "r2": float(model.rsquared),
                "adjusted_r2": float(model.rsquared_adj),
                "delta_r2": delta_r2,
                "aic": float(model.aic),
                "bic": float(model.bic),
                "rmse_in_sample": float(np.sqrt(np.mean(np.square(model.resid)))),
                "increment_f": float(f_stat),
                "increment_p": float(f_p),
                "increment_df": float(df_diff),
            }
        )
        for index, term in enumerate(model.model.exog_names):
            coefficient_rows.append(
                {
                    "model_id": model_id,
                    "model_label": MODEL_LABELS[model_id],
                    "term": term,
                    "term_label_cn": _term_label(term),
                    "coefficient": float(robust.params[index]),
                    "hc3_se": float(robust.bse[index]),
                    "hc3_ci95_low": float(confidence[index, 0]),
                    "hc3_ci95_high": float(confidence[index, 1]),
                    "hc3_p": float(p_values[index]),
                    "hc3_q_bh": float(q_values[index]) if np.isfinite(q_values[index]) else np.nan,
                }
            )
        previous_model = model

    return models, pd.DataFrame(comparison_rows), pd.DataFrame(coefficient_rows)


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    residual = y_true - y_pred
    denominator = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "r2": float(1.0 - np.sum(residual**2) / denominator),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "bias": float(np.mean(y_pred - y_true)),
    }


def cross_validate_models(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    summary_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    predictions: dict[str, np.ndarray] = {}

    for model_id, formula in MODEL_FORMULAS.items():
        y_matrix, x_matrix = patsy.dmatrices(formula, data, return_type="matrix")
        y = np.asarray(y_matrix, dtype=float).ravel()
        x = np.asarray(x_matrix, dtype=float)
        for method, fold_column in (
            ("random_5fold", "random_fold"),
            ("spatial_5fold", "spatial_fold"),
        ):
            folds = data[fold_column].to_numpy(dtype=int)
            out_of_fold = np.full(len(data), np.nan, dtype=float)
            for fold in sorted(np.unique(folds)):
                test = folds == fold
                train = ~test
                beta, *_ = np.linalg.lstsq(x[train], y[train], rcond=None)
                out_of_fold[test] = x[test] @ beta
                metrics = _regression_metrics(y[test], out_of_fold[test])
                fold_rows.append(
                    {
                        "model_id": model_id,
                        "model_label": MODEL_LABELS[model_id],
                        "cv_method": method,
                        "fold": int(fold),
                        "train_n": int(train.sum()),
                        "test_n": int(test.sum()),
                        **metrics,
                    }
                )
            if not np.isfinite(out_of_fold).all():
                raise AssertionError(f"Incomplete CV predictions: {model_id}, {method}")
            overall = _regression_metrics(y, out_of_fold)
            summary_rows.append(
                {
                    "model_id": model_id,
                    "model_label": MODEL_LABELS[model_id],
                    "cv_method": method,
                    "n": int(len(y)),
                    **overall,
                }
            )
            predictions[f"{model_id}_{method}"] = out_of_fold
    return pd.DataFrame(summary_rows), pd.DataFrame(fold_rows), predictions


def moran_i_knn(
    residuals: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    k: int = 8,
    permutations: int = 499,
    seed: int = RANDOM_SEED,
) -> dict[str, float]:
    n = len(residuals)
    mean_lat = math.radians(float(np.mean(lat)))
    coordinates = np.column_stack(
        [
            (lon - np.mean(lon)) * 111.32 * math.cos(mean_lat),
            (lat - np.mean(lat)) * 110.57,
        ]
    )
    neighbours = cKDTree(coordinates).query(coordinates, k=min(k + 1, n))[1][:, 1:]
    actual_k = neighbours.shape[1]
    centered = residuals - np.mean(residuals)
    denominator = float(np.sum(centered**2))

    def statistic(values: np.ndarray) -> float:
        numerator = float(np.sum(values[:, None] * values[neighbours]) / actual_k)
        return numerator / denominator

    observed = statistic(centered)
    expected = -1.0 / (n - 1)
    rng = np.random.default_rng(seed)
    permuted = np.empty(permutations, dtype=float)
    for index in range(permutations):
        permuted[index] = statistic(rng.permutation(centered))
    p_two_sided = (
        1
        + int(np.sum(np.abs(permuted - expected) >= abs(observed - expected)))
    ) / (permutations + 1)
    return {
        "moran_i": float(observed),
        "expected_i": float(expected),
        "permutation_p_two_sided": float(p_two_sided),
        "knn_k": int(actual_k),
        "permutations": int(permutations),
    }


def model_diagnostics(
    data: pd.DataFrame,
    models: dict[str, Any],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_id, model in models.items():
        residuals = np.asarray(model.resid, dtype=float)
        lm_stat, lm_p, f_stat, f_p = het_breuschpagan(residuals, model.model.exog)
        jb_stat, jb_p, skew, kurtosis = jarque_bera(residuals)
        influence = model.get_influence()
        cooks_distance = np.asarray(influence.cooks_distance[0], dtype=float)
        moran = moran_i_knn(
            residuals=residuals,
            lon=data["lon"].to_numpy(dtype=float),
            lat=data["lat"].to_numpy(dtype=float),
        )
        rows.append(
            {
                "model_id": model_id,
                "model_label": MODEL_LABELS[model_id],
                "breusch_pagan_lm": float(lm_stat),
                "breusch_pagan_p": float(lm_p),
                "breusch_pagan_f": float(f_stat),
                "breusch_pagan_f_p": float(f_p),
                "jarque_bera": float(jb_stat),
                "jarque_bera_p": float(jb_p),
                "residual_skew": float(skew),
                "residual_kurtosis": float(kurtosis),
                "max_cooks_distance": float(cooks_distance.max()),
                "cooks_above_4_over_n": int((cooks_distance > 4 / len(data)).sum()),
                **moran,
            }
        )
    return pd.DataFrame(rows)


def calculate_vif(data: pd.DataFrame) -> pd.DataFrame:
    variables = {
        "z_avg_height": "平均树高",
        "z_elevation": "海拔",
        "z_slope": "坡度",
        "z_crown": "郁闭度",
        "z_basal": "log断面积",
        "z_dbh_shannon": "径级Shannon",
        "z_top10": "最大10%样木断面积比例",
        "z_rich": "树种丰富度",
        "z_species_shannon": "树种Shannon-断面积",
    }
    matrix = data[list(variables)].to_numpy(dtype=float)
    return pd.DataFrame(
        [
            {
                "variable": variable,
                "label_cn": variables[variable],
                "vif": float(variance_inflation_factor(matrix, index)),
            }
            for index, variable in enumerate(variables)
        ]
    ).sort_values("vif", ascending=False)


def _extract_robust_coefficient(model: Any, term: str) -> tuple[float, float]:
    names = model.model.exog_names
    if term not in names:
        return float("nan"), float("nan")
    index = names.index(term)
    if hasattr(model, "get_robustcov_results"):
        robust = model.get_robustcov_results(cov_type="HC3")
        return float(robust.params[index]), float(robust.pvalues[index])
    return float(np.asarray(model.params)[index]), float(np.asarray(model.pvalues)[index])


def sensitivity_analysis(full: pd.DataFrame, primary_plot_ids: set[Any]) -> pd.DataFrame:
    scenarios: list[dict[str, Any]] = [
        {
            "scenario": "primary_strict",
            "label_cn": "主分析：质控面积≥90%",
            "mask": full["plot_no"].isin(primary_plot_ids),
            "outcome": "wsci_matched",
            "weight": False,
            "alternative_structure": False,
        },
        {
            "scenario": "qc_relaxed",
            "label_cn": "放宽：存在任意质控面积",
            "mask": (
                full["has_tree_data"].eq(1)
                & full["wsci_matched"].notna()
                & full["cover_qc_matched"].gt(0)
            ),
            "outcome": "wsci_matched",
            "weight": False,
            "alternative_structure": False,
        },
        {
            "scenario": "all_valid_pixels",
            "label_cn": "全部有效像元且覆盖≥90%",
            "mask": (
                full["has_tree_data"].eq(1)
                & full["wsci_all_matched"].notna()
                & full["cover_all_matched"].ge(0.90)
            ),
            "outcome": "wsci_all_matched",
            "weight": False,
            "alternative_structure": False,
        },
        {
            "scenario": "q2q4_mean",
            "label_cn": "主样本：Q2–Q4均值",
            "mask": full["plot_no"].isin(primary_plot_ids) & full["wsci_q2q4_mean"].notna(),
            "outcome": "wsci_q2q4_mean",
            "weight": False,
            "alternative_structure": False,
        },
        {
            "scenario": "uncertainty_wls",
            "label_cn": "主样本：不确定性加权WLS",
            "mask": full["plot_no"].isin(primary_plot_ids),
            "outcome": "wsci_matched",
            "weight": True,
            "alternative_structure": False,
        },
        {
            "scenario": "alternative_structure",
            "label_cn": "替代结构变量组合",
            "mask": full["plot_no"].isin(primary_plot_ids),
            "outcome": "wsci_matched",
            "weight": False,
            "alternative_structure": True,
            "estimator": "OLS",
        },
        {
            "scenario": "robust_huber",
            "label_cn": "主样本：Huber稳健回归",
            "mask": full["plot_no"].isin(primary_plot_ids),
            "outcome": "wsci_matched",
            "weight": False,
            "alternative_structure": False,
            "estimator": "RLM",
        },
    ]

    for scenario in scenarios:
        scenario.setdefault("estimator", "WLS" if scenario["weight"] else "OLS")

    rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        subset = full.loc[scenario["mask"]].copy()
        subset["analysis_outcome"] = subset[scenario["outcome"]]
        subset, _ = add_model_variables(subset)
        base = BASE_TERMS
        if scenario["alternative_structure"]:
            core_terms = "+ z_log_stem + z_qmd + z_dbh_cv + z_rich + z_species_shannon"
        else:
            core_terms = "+ z_basal + z_dbh_shannon + z_top10 + z_rich + z_species_shannon"
        site_terms = "+ z_avg_height + z_elevation + z_slope"
        formulas = {
            "nonspatial": f"analysis_outcome ~ {base} {core_terms} {site_terms}",
            "spatial": (
                f"analysis_outcome ~ {base} {core_terms} {site_terms} + z_lon + z_lat "
                "+ I(z_lon ** 2) + I(z_lat ** 2) + I(z_lon * z_lat)"
            ),
        }
        weights = None
        if scenario["weight"]:
            raw_weights = 1.0 / np.square(subset["total_sd_matched"].to_numpy(dtype=float))
            low, high = np.quantile(raw_weights, [0.05, 0.95])
            weights = np.clip(raw_weights, low, high)

        for adjustment, formula in formulas.items():
            if scenario["estimator"] == "RLM":
                model = smf.rlm(
                    formula,
                    data=subset,
                    M=sm.robust.norms.HuberT(),
                ).fit(maxiter=500)
                observed = subset["analysis_outcome"].to_numpy(dtype=float)
                fitted = np.asarray(model.fittedvalues, dtype=float)
                r2 = 1.0 - float(np.sum((observed - fitted) ** 2)) / float(
                    np.sum((observed - observed.mean()) ** 2)
                )
                parameter_count = len(model.params)
                adjusted_r2 = 1.0 - (1.0 - r2) * (len(subset) - 1) / (
                    len(subset) - parameter_count
                )
                aic = float("nan")
            elif weights is None:
                model = smf.ols(formula, data=subset).fit()
                r2 = float(model.rsquared)
                adjusted_r2 = float(model.rsquared_adj)
                aic = float(model.aic)
            else:
                model = smf.wls(formula, data=subset, weights=weights).fit()
                r2 = float(model.rsquared)
                adjusted_r2 = float(model.rsquared_adj)
                aic = float(model.aic)
            row = {
                "scenario": scenario["scenario"],
                "scenario_label_cn": scenario["label_cn"],
                "spatial_adjustment": adjustment,
                "outcome": scenario["outcome"],
                "estimator": scenario["estimator"],
                "n": int(model.nobs),
                "r2": r2,
                "adjusted_r2": adjusted_r2,
                "aic": aic,
            }
            for term, short_name in [
                ("z_basal", "basal"),
                ("z_dbh_shannon", "dbh_shannon"),
                ("z_top10", "top10"),
                ("z_rich", "species_richness"),
                ("z_species_shannon", "species_shannon"),
                ("z_avg_height", "avg_height"),
                ("z_elevation", "elevation"),
                ("z_slope", "slope"),
                ("z_log_stem", "stem_density"),
                ("z_qmd", "qmd"),
                ("z_dbh_cv", "dbh_cv"),
            ]:
                coefficient, p_value = _extract_robust_coefficient(model, term)
                row[f"coef_{short_name}"] = coefficient
                row[f"p_{short_name}"] = p_value
            rows.append(row)
    return pd.DataFrame(rows)


def calculate_site_block_analysis(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Quantify order-dependent height/terrain increments and nonlinear sensitivity."""
    base = MODEL_FORMULAS["M4_species"]
    formulas = {
        "B0_species": base,
        "B1_height": base + " + z_avg_height",
        "B2_terrain": base + " + z_elevation + z_slope",
        "B3_height_terrain": base + " + z_avg_height + z_elevation + z_slope",
        "B4_nonlinear": (
            base
            + " + z_avg_height + z_elevation + z_slope"
            + " + I(z_avg_height ** 2) + I(z_elevation ** 2) + I(z_slope ** 2)"
        ),
        "B5_nonlinear_interaction": (
            base
            + " + z_avg_height + z_elevation + z_slope"
            + " + I(z_avg_height ** 2) + I(z_elevation ** 2) + I(z_slope ** 2)"
            + " + I(z_elevation * z_slope)"
        ),
        "B6_spatial": MODEL_FORMULAS["M7_spatial"],
    }
    labels = {
        "B0_species": "树种模型基线",
        "B1_height": "+平均树高",
        "B2_terrain": "+海拔和坡度",
        "B3_height_terrain": "+平均树高、海拔和坡度",
        "B4_nonlinear": "+树高与地形二次项",
        "B5_nonlinear_interaction": "+二次项及海拔×坡度",
        "B6_spatial": "+经纬度空间趋势",
    }
    models = {key: smf.ols(formula, data=data).fit() for key, formula in formulas.items()}

    performance_rows: list[dict[str, Any]] = []
    for model_id, formula in formulas.items():
        model = models[model_id]
        row: dict[str, Any] = {
            "model_id": model_id,
            "model_label": labels[model_id],
            "formula": formula,
            "n": int(model.nobs),
            "adjusted_r2": float(model.rsquared_adj),
            "aic": float(model.aic),
        }
        y_matrix, x_matrix = patsy.dmatrices(formula, data, return_type="matrix")
        y = np.asarray(y_matrix, dtype=float).ravel()
        x = np.asarray(x_matrix, dtype=float)
        for method, fold_column, prefix in (
            ("random_5fold", "random_fold", "random_cv"),
            ("spatial_5fold", "spatial_fold", "spatial_cv"),
        ):
            del method
            folds = data[fold_column].to_numpy(dtype=int)
            prediction = np.full(len(data), np.nan, dtype=float)
            for fold in sorted(np.unique(folds)):
                test = folds == fold
                beta, *_ = np.linalg.lstsq(x[~test], y[~test], rcond=None)
                prediction[test] = x[test] @ beta
            metrics = _regression_metrics(y, prediction)
            row[f"{prefix}_r2"] = metrics["r2"]
            row[f"{prefix}_rmse"] = metrics["rmse"]
            row[f"{prefix}_mae"] = metrics["mae"]
        performance_rows.append(row)

    comparisons = [
        ("height_after_species", "平均树高｜树种模型", "B1_height", "B0_species"),
        ("terrain_after_species", "地形｜树种模型", "B2_terrain", "B0_species"),
        ("height_after_terrain", "平均树高｜树种模型+地形", "B3_height_terrain", "B2_terrain"),
        ("terrain_after_height", "地形｜树种模型+平均树高", "B3_height_terrain", "B1_height"),
        ("quadratic_after_linear", "树高与地形非线性｜线性模型", "B4_nonlinear", "B3_height_terrain"),
        (
            "interaction_after_quadratic",
            "海拔×坡度｜二次项模型",
            "B5_nonlinear_interaction",
            "B4_nonlinear",
        ),
    ]
    comparison_rows: list[dict[str, Any]] = []
    for comparison_id, label, full_id, reduced_id in comparisons:
        full_model = models[full_id]
        reduced_model = models[reduced_id]
        f_stat, p_value, df_diff = full_model.compare_f_test(reduced_model)
        comparison_rows.append(
            {
                "comparison_id": comparison_id,
                "comparison_label_cn": label,
                "full_model": full_id,
                "reduced_model": reduced_id,
                "delta_r2": float(full_model.rsquared - reduced_model.rsquared),
                "partial_f": float(f_stat),
                "partial_f_p": float(p_value),
                "df_difference": float(df_diff),
            }
        )
    return pd.DataFrame(performance_rows), pd.DataFrame(comparison_rows)


def _style_axis(axis: Any) -> None:
    axis.grid(axis="y", color=PALETTE["grid"], linewidth=0.8, alpha=0.9)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def save_overview_figure(data: pd.DataFrame, output: str | Path) -> None:
    import matplotlib.pyplot as plt

    configure_chinese_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)

    age_arrays = [
        data.loc[data["age_group"].eq(age), "wsci_matched"].to_numpy() for age in range(1, 6)
    ]
    axes[0, 0].boxplot(
        age_arrays,
        tick_labels=["幼龄", "中龄", "近熟", "成熟", "过熟"],
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": PALETTE["blue_light"], "edgecolor": PALETTE["blue"]},
        medianprops={"color": PALETTE["ink"], "linewidth": 1.4},
    )
    axes[0, 0].set_title("不同龄组的样地 WSCI 分布")
    axes[0, 0].set_xlabel("龄组")
    axes[0, 0].set_ylabel("调查季度匹配 WSCI")
    _style_axis(axes[0, 0])

    origins = ["planted", "natural"]
    origin_arrays = [
        data.loc[data["origin_class"].eq(group), "wsci_matched"].to_numpy()
        for group in origins
    ]
    axes[0, 1].boxplot(
        origin_arrays,
        tick_labels=["人工林", "天然林"],
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": PALETTE["orange_light"], "edgecolor": PALETTE["orange"]},
        medianprops={"color": PALETTE["ink"], "linewidth": 1.4},
    )
    axes[0, 1].set_title("不同起源的样地 WSCI 分布")
    axes[0, 1].set_xlabel("起源")
    axes[0, 1].set_ylabel("调查季度匹配 WSCI")
    _style_axis(axes[0, 1])

    quarters = ["Q2", "Q3"]
    quarter_arrays = [
        data.loc[data["survey_quarter"].eq(group), "wsci_matched"].to_numpy()
        for group in quarters
    ]
    axes[1, 0].boxplot(
        quarter_arrays,
        tick_labels=quarters,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": PALETTE["blue_light"], "edgecolor": PALETTE["blue"]},
        medianprops={"color": PALETTE["ink"], "linewidth": 1.4},
    )
    axes[1, 0].set_title("调查季度匹配的 WSCI 分布")
    axes[1, 0].set_xlabel("调查季度")
    axes[1, 0].set_ylabel("调查季度匹配 WSCI")
    _style_axis(axes[1, 0])

    scatter = axes[1, 1].scatter(
        data["lon"],
        data["lat"],
        c=data["wsci_matched"],
        cmap="viridis",
        s=18,
        alpha=0.8,
        linewidths=0,
    )
    colour_bar = fig.colorbar(scatter, ax=axes[1, 1], fraction=0.046, pad=0.03)
    colour_bar.set_label("调查季度匹配 WSCI")
    axes[1, 1].set_title("主分析样地的 WSCI 空间分布")
    axes[1, 1].set_xlabel("经度")
    axes[1, 1].set_ylabel("纬度")
    axes[1, 1].spines["top"].set_visible(False)
    axes[1, 1].spines["right"].set_visible(False)

    fig.suptitle(
        f"WSCI 主分析样本概览（n={len(data):,}；质控面积覆盖≥{PRIMARY_QC_COVERAGE:.0%}）",
        fontsize=15,
    )
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_relationship_figure(
    data: pd.DataFrame,
    correlations: pd.DataFrame,
    output: str | Path,
) -> None:
    import matplotlib.pyplot as plt

    configure_chinese_matplotlib()
    variables = [
        ("basal_area_m2_ha", "断面积（m²/ha）"),
        ("dbh_class_shannon", "径级 Shannon"),
        ("top10pct_tree_basal_area_ratio", "最大10%样木断面积比例"),
        ("species_richness", "树种丰富度"),
        ("species_shannon_basal_area", "断面积加权树种 Shannon"),
        ("crown_dens", "郁闭度"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), constrained_layout=True)
    for axis, (variable, label) in zip(axes.ravel(), variables):
        x = data[variable].to_numpy(dtype=float)
        y = data["wsci_matched"].to_numpy(dtype=float)
        axis.scatter(x, y, s=10, color=PALETTE["blue"], alpha=0.22, linewidths=0)
        if np.unique(x).size > 1:
            slope, intercept = np.polyfit(x, y, 1)
            x_line = np.linspace(np.nanmin(x), np.nanmax(x), 100)
            axis.plot(x_line, intercept + slope * x_line, color=PALETTE["orange"], lw=1.6)
            quantile_bins = pd.qcut(x, q=min(10, np.unique(x).size), duplicates="drop")
            binned = pd.DataFrame({"x": x, "y": y, "bin": quantile_bins}).groupby(
                "bin", observed=True
            )[["x", "y"]].mean()
            axis.scatter(
                binned["x"],
                binned["y"],
                s=35,
                facecolor="white",
                edgecolor=PALETTE["orange"],
                linewidth=1.2,
                zorder=4,
            )
        correlation = correlations.loc[correlations["variable"].eq(variable)].iloc[0]
        axis.text(
            0.03,
            0.97,
            f"Spearman ρ={correlation['spearman_rho']:.2f}\nFDR q={correlation['spearman_q_bh']:.3g}",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": PALETTE["grey_light"]},
        )
        axis.set_title(f"WSCI 与{label}")
        axis.set_xlabel(label)
        axis.set_ylabel("调查季度匹配 WSCI")
        _style_axis(axis)
    fig.suptitle(
        f"WSCI 与地面林分指标的双变量关系（n={len(data):,}；橙线为线性趋势，空心点为十分位均值）",
        fontsize=14,
    )
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_model_figure(
    model_comparison: pd.DataFrame,
    cv_summary: pd.DataFrame,
    coefficients: pd.DataFrame,
    output: str | Path,
) -> None:
    import matplotlib.pyplot as plt

    configure_chinese_matplotlib()
    merged = model_comparison[["model_id", "model_label", "adjusted_r2"]].copy()
    for method, column in [
        ("random_5fold", "random_cv_r2"),
        ("spatial_5fold", "spatial_cv_r2"),
    ]:
        values = cv_summary.loc[cv_summary["cv_method"].eq(method), ["model_id", "r2"]]
        merged = merged.merge(values.rename(columns={"r2": column}), on="model_id")

    fig, axes = plt.subplots(1, 2, figsize=(15, 7), constrained_layout=True)
    positions = np.arange(len(merged))
    width = 0.24
    axes[0].bar(
        positions - width,
        merged["adjusted_r2"],
        width,
        label="样本内调整 R²",
        color=PALETTE["grey"],
    )
    axes[0].bar(
        positions,
        merged["random_cv_r2"],
        width,
        label="随机5折 R²",
        color=PALETTE["blue"],
    )
    axes[0].bar(
        positions + width,
        merged["spatial_cv_r2"],
        width,
        label="空间5折 R²",
        color=PALETTE["orange"],
    )
    axes[0].axhline(0, color=PALETTE["ink"], lw=0.9)
    axes[0].set_xticks(positions, [f"M{i}" for i in range(1, len(merged) + 1)])
    axes[0].set_ylabel("R²")
    axes[0].set_xlabel("分层模型")
    axes[0].set_title("分层模型的拟合与交叉验证表现")
    axes[0].legend(frameon=False, loc="upper left")
    _style_axis(axes[0])

    selected_terms = [
        "z_crown",
        "z_basal",
        "z_dbh_shannon",
        "z_top10",
        "z_rich",
        "z_species_shannon",
        "z_avg_height",
        "z_elevation",
        "z_slope",
    ]
    labels = [_term_label(term) for term in selected_terms]
    y_positions = np.arange(len(selected_terms))
    for offset, model_id, colour, label in [
        (-0.10, "M6_terrain", PALETTE["blue"], "M6 含树高与地形"),
        (0.10, "M7_spatial", PALETTE["orange"], "M7 再控制空间趋势"),
    ]:
        subset = coefficients.loc[
            coefficients["model_id"].eq(model_id) & coefficients["term"].isin(selected_terms)
        ].set_index("term").reindex(selected_terms)
        values = subset["coefficient"].to_numpy()
        lower = values - subset["hc3_ci95_low"].to_numpy()
        upper = subset["hc3_ci95_high"].to_numpy() - values
        axes[1].errorbar(
            values,
            y_positions + offset,
            xerr=np.vstack([lower, upper]),
            fmt="o",
            color=colour,
            ecolor=colour,
            elinewidth=1.3,
            capsize=3,
            markersize=5,
            label=label,
        )
    axes[1].axvline(0, color=PALETTE["ink"], lw=0.9)
    axes[1].set_yticks(y_positions, labels)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("标准化预测变量的回归系数（95% HC3 CI）")
    axes[1].set_title("M6 与 M7 的连续变量系数")
    axes[1].legend(frameon=False, loc="upper right")
    axes[1].grid(axis="x", color=PALETTE["grid"], linewidth=0.8)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    fig.suptitle("WSCI 分层回归结果与空间验证", fontsize=15)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_height_terrain_figure(
    data: pd.DataFrame,
    correlations: pd.DataFrame,
    output: str | Path,
) -> None:
    import matplotlib.pyplot as plt

    configure_chinese_matplotlib()
    variables = [
        ("avg_height", "林分平均树高（m）"),
        ("elevation_m", "海拔（m）"),
        ("slope_deg", "坡度（°）"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    for axis, (variable, label) in zip(axes, variables):
        x = data[variable].to_numpy(dtype=float)
        y = data["wsci_matched"].to_numpy(dtype=float)
        axis.scatter(x, y, s=11, color=PALETTE["blue"], alpha=0.24, linewidths=0)
        slope, intercept = np.polyfit(x, y, 1)
        x_line = np.linspace(x.min(), x.max(), 100)
        axis.plot(x_line, intercept + slope * x_line, color=PALETTE["orange"], lw=1.6)
        bins = pd.qcut(x, q=min(10, np.unique(x).size), duplicates="drop")
        binned = pd.DataFrame({"x": x, "y": y, "bin": bins}).groupby(
            "bin", observed=True
        )[["x", "y"]].mean()
        axis.scatter(
            binned["x"], binned["y"], s=38, facecolor="white",
            edgecolor=PALETTE["orange"], linewidth=1.2, zorder=4,
        )
        correlation = correlations.loc[correlations["variable"].eq(variable)].iloc[0]
        axis.text(
            0.03, 0.97,
            f"Spearman ρ={correlation['spearman_rho']:.2f}\nFDR q={correlation['spearman_q_bh']:.3g}",
            transform=axis.transAxes, ha="left", va="top", fontsize=9,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": PALETTE["grey_light"]},
        )
        axis.set_title(f"WSCI 与{label}")
        axis.set_xlabel(label)
        axis.set_ylabel("调查季度匹配 WSCI")
        _style_axis(axis)
    fig.suptitle(
        f"树高与地形条件的双变量关系（n={len(data):,}；橙线为线性趋势，空心点为十分位均值）",
        fontsize=14,
    )
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_diagnostic_figure(
    data: pd.DataFrame,
    models: dict[str, Any],
    cv_predictions: dict[str, np.ndarray],
    output: str | Path,
) -> None:
    import matplotlib.pyplot as plt

    configure_chinese_matplotlib()
    model = models["M7_spatial"]
    fitted = np.asarray(model.fittedvalues, dtype=float)
    residual = np.asarray(model.resid, dtype=float)
    spatial_prediction = cv_predictions["M7_spatial_spatial_5fold"]
    observed = data["wsci_matched"].to_numpy(dtype=float)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    axes[0, 0].scatter(fitted, residual, s=12, alpha=0.35, color=PALETTE["blue"])
    axes[0, 0].axhline(0, color=PALETTE["ink"], lw=0.9)
    axes[0, 0].set_title("M7 拟合值与残差")
    axes[0, 0].set_xlabel("拟合 WSCI")
    axes[0, 0].set_ylabel("残差")
    _style_axis(axes[0, 0])

    theoretical, ordered = stats.probplot(residual, dist="norm", fit=False)
    axes[0, 1].scatter(theoretical, ordered, s=12, alpha=0.45, color=PALETTE["blue"])
    slope, intercept = np.polyfit(theoretical, ordered, 1)
    x_line = np.asarray([np.min(theoretical), np.max(theoretical)])
    axes[0, 1].plot(x_line, intercept + slope * x_line, color=PALETTE["orange"], lw=1.4)
    axes[0, 1].set_title("M7 残差正态 Q–Q 图")
    axes[0, 1].set_xlabel("理论分位数")
    axes[0, 1].set_ylabel("残差分位数")
    _style_axis(axes[0, 1])

    residual_scale = float(np.quantile(np.abs(residual), 0.98))
    scatter = axes[1, 0].scatter(
        data["lon"],
        data["lat"],
        c=residual,
        cmap="PuOr",
        vmin=-residual_scale,
        vmax=residual_scale,
        s=18,
        alpha=0.85,
        linewidths=0,
    )
    colour_bar = fig.colorbar(scatter, ax=axes[1, 0], fraction=0.046, pad=0.03)
    colour_bar.set_label("M7 残差")
    axes[1, 0].set_title("M7 残差的空间分布")
    axes[1, 0].set_xlabel("经度")
    axes[1, 0].set_ylabel("纬度")
    axes[1, 0].spines["top"].set_visible(False)
    axes[1, 0].spines["right"].set_visible(False)

    axes[1, 1].scatter(
        observed,
        spatial_prediction,
        s=12,
        alpha=0.35,
        color=PALETTE["blue"],
    )
    lower = min(observed.min(), spatial_prediction.min())
    upper = max(observed.max(), spatial_prediction.max())
    axes[1, 1].plot([lower, upper], [lower, upper], color=PALETTE["orange"], lw=1.4)
    axes[1, 1].set_xlim(lower, upper)
    axes[1, 1].set_ylim(lower, upper)
    axes[1, 1].set_title("M7 空间5折验证：观测值与预测值")
    axes[1, 1].set_xlabel("观测 WSCI")
    axes[1, 1].set_ylabel("空间验证预测 WSCI")
    _style_axis(axes[1, 1])

    fig.suptitle(f"WSCI 空间调整模型诊断（n={len(data):,}）", fontsize=15)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if pd.isna(value):
        return None
    raise TypeError(f"Cannot serialise {type(value).__name__}")


def _coefficient_record(coefficients: pd.DataFrame, model_id: str, term: str) -> dict[str, Any]:
    row = coefficients.loc[
        coefficients["model_id"].eq(model_id) & coefficients["term"].eq(term)
    ].iloc[0]
    return {
        "coefficient": float(row["coefficient"]),
        "ci95": [float(row["hc3_ci95_low"]), float(row["hc3_ci95_high"])],
        "p_hc3": float(row["hc3_p"]),
        "q_bh": float(row["hc3_q_bh"]),
    }


def build_validation_summary(
    source_csv: Path,
    metadata: dict[str, Any],
    data: pd.DataFrame,
    correlations: pd.DataFrame,
    stratified_correlations: pd.DataFrame,
    model_comparison: pd.DataFrame,
    coefficients: pd.DataFrame,
    cv_summary: pd.DataFrame,
    diagnostics: pd.DataFrame,
    vif: pd.DataFrame,
    site_model_performance: pd.DataFrame,
    site_block_tests: pd.DataFrame,
) -> dict[str, Any]:
    m4 = model_comparison.set_index("model_id").loc["M4_species"]
    m5 = model_comparison.set_index("model_id").loc["M5_height"]
    m6 = model_comparison.set_index("model_id").loc["M6_terrain"]
    m7 = model_comparison.set_index("model_id").loc["M7_spatial"]
    cv = cv_summary.set_index(["model_id", "cv_method"])
    diag = diagnostics.set_index("model_id")
    top_correlations = correlations.head(6)[
        ["variable", "label_cn", "spearman_rho", "spearman_q_bh"]
    ].to_dict("records")
    significant_reversals = stratified_correlations.loc[
        stratified_correlations["significant_opposite_direction"]
    ][["variable", "stratifier", "stratum", "spearman_rho", "spearman_p"]].to_dict(
        "records"
    )

    fallacy_scan = [
        {
            "fallacy": "Simpson's paradox",
            "severity": "NOTE",
            "assessment": (
                "Checked aggregate and prespecified origin/age strata; "
                f"significant opposite-direction strata={len(significant_reversals)}. "
                "All subgroup results are retained."
            ),
        },
        {
            "fallacy": "Ecological fallacy",
            "severity": "NOTE",
            "assessment": "Unit of analysis and intended inference are both the 28.28 m plot; do not generalize to individual trees.",
        },
        {
            "fallacy": "Berkson's paradox",
            "severity": "CAUTION",
            "assessment": "Analysis is restricted to tree plots with high WSCI quality coverage; selection can change associations.",
        },
        {
            "fallacy": "Collider bias",
            "severity": "CAUTION",
            "assessment": "Band-4 coverage filtering may be related to landscape or sensor conditions; relaxed-filter sensitivity is reported.",
        },
        {
            "fallacy": "Base-rate neglect",
            "severity": "N/A",
            "assessment": "No diagnostic classification probabilities are interpreted.",
        },
        {
            "fallacy": "Regression to the mean",
            "severity": "N/A",
            "assessment": "This is not an extreme-group pre/post analysis.",
        },
        {
            "fallacy": "Survivorship bias",
            "severity": "CAUTION",
            "assessment": "Field metrics intentionally describe living trees; dead and harvested trees in reported plot counts are outside this response definition.",
        },
        {
            "fallacy": "Look-elsewhere effect",
            "severity": "NOTE",
            "assessment": "Exploratory correlations use Benjamini-Hochberg FDR; hierarchical models are declared and all steps are exported.",
        },
        {
            "fallacy": "Garden of forking paths",
            "severity": "CAUTION",
            "assessment": "Analysis is exploratory rather than preregistered; alternative samples, outcomes, weighting and structure variables are retained.",
        },
        {
            "fallacy": "Correlation != causation",
            "severity": "CAUTION",
            "assessment": "Cross-sectional observational associations do not establish that field variables cause WSCI differences.",
        },
        {
            "fallacy": "Reverse causality",
            "severity": "CAUTION",
            "assessment": "WSCI and field variables are contemporaneous; directional causal interpretation is unsupported.",
        },
    ]

    return {
        "material_passport": {
            "origin_skill": "experiment-agent",
            "origin_mode": "validate",
            "origin_date": datetime.now().astimezone().isoformat(timespec="seconds"),
            "verification_status": "VERIFIED",
            "version_label": "wsci_plot_analysis_v2_height_terrain",
        },
        "overall_assessment": "Share with caveats",
        "overall_confidence": "CAUTION",
        "source": str(source_csv),
        "population": metadata,
        "descriptive": {
            "n": int(len(data)),
            "wsci_mean": float(data["wsci_matched"].mean()),
            "wsci_sd": float(data["wsci_matched"].std(ddof=1)),
            "wsci_min": float(data["wsci_matched"].min()),
            "wsci_max": float(data["wsci_matched"].max()),
            "age_group_counts": {
                str(key): int(value) for key, value in data["age_group"].value_counts().sort_index().items()
            },
            "origin_counts": {
                str(key): int(value) for key, value in data["origin_class"].value_counts().items()
            },
            "survey_quarter_counts": {
                str(key): int(value) for key, value in data["survey_quarter"].value_counts().items()
            },
        },
        "top_spearman_correlations": top_correlations,
        "simpson_direction_check": {
            "significant_opposite_direction_count": len(significant_reversals),
            "records": significant_reversals,
        },
        "hierarchical_models": {
            "m4_nonspatial": {
                "adjusted_r2": float(m4["adjusted_r2"]),
                "delta_r2_species_block": float(m4["delta_r2"]),
                "increment_p": float(m4["increment_p"]),
                "species_richness": _coefficient_record(coefficients, "M4_species", "z_rich"),
                "species_shannon": _coefficient_record(
                    coefficients, "M4_species", "z_species_shannon"
                ),
                "basal_area": _coefficient_record(coefficients, "M4_species", "z_basal"),
                "dbh_class_shannon": _coefficient_record(
                    coefficients, "M4_species", "z_dbh_shannon"
                ),
            },
            "m5_height": {
                "adjusted_r2": float(m5["adjusted_r2"]),
                "delta_r2_height_block": float(m5["delta_r2"]),
                "increment_p": float(m5["increment_p"]),
                "avg_height": _coefficient_record(coefficients, "M5_height", "z_avg_height"),
            },
            "m6_height_terrain": {
                "adjusted_r2": float(m6["adjusted_r2"]),
                "delta_r2_terrain_block": float(m6["delta_r2"]),
                "increment_p": float(m6["increment_p"]),
                "avg_height": _coefficient_record(coefficients, "M6_terrain", "z_avg_height"),
                "elevation": _coefficient_record(coefficients, "M6_terrain", "z_elevation"),
                "slope": _coefficient_record(coefficients, "M6_terrain", "z_slope"),
            },
            "m7_spatial_trend": {
                "adjusted_r2": float(m7["adjusted_r2"]),
                "delta_r2_spatial_block": float(m7["delta_r2"]),
                "increment_p": float(m7["increment_p"]),
                "avg_height": _coefficient_record(coefficients, "M7_spatial", "z_avg_height"),
                "elevation": _coefficient_record(coefficients, "M7_spatial", "z_elevation"),
                "slope": _coefficient_record(coefficients, "M7_spatial", "z_slope"),
                "species_richness": _coefficient_record(coefficients, "M7_spatial", "z_rich"),
                "species_shannon": _coefficient_record(
                    coefficients, "M7_spatial", "z_species_shannon"
                ),
                "basal_area": _coefficient_record(coefficients, "M7_spatial", "z_basal"),
                "dbh_class_shannon": _coefficient_record(
                    coefficients, "M7_spatial", "z_dbh_shannon"
                ),
            },
        },
        "height_terrain_sensitivity": {
            "candidate_models": site_model_performance.to_dict("records"),
            "partial_block_tests": site_block_tests.to_dict("records"),
        },
        "cross_validation": {
            "m4_random_5fold": cv.loc[("M4_species", "random_5fold")].to_dict(),
            "m4_spatial_5fold": cv.loc[("M4_species", "spatial_5fold")].to_dict(),
            "m5_random_5fold": cv.loc[("M5_height", "random_5fold")].to_dict(),
            "m5_spatial_5fold": cv.loc[("M5_height", "spatial_5fold")].to_dict(),
            "m6_random_5fold": cv.loc[("M6_terrain", "random_5fold")].to_dict(),
            "m6_spatial_5fold": cv.loc[("M6_terrain", "spatial_5fold")].to_dict(),
            "m7_random_5fold": cv.loc[("M7_spatial", "random_5fold")].to_dict(),
            "m7_spatial_5fold": cv.loc[("M7_spatial", "spatial_5fold")].to_dict(),
        },
        "diagnostics": {
            "max_continuous_vif": float(vif["vif"].max()),
            "m4_moran_i": float(diag.loc["M4_species", "moran_i"]),
            "m4_moran_p": float(diag.loc["M4_species", "permutation_p_two_sided"]),
            "m6_moran_i": float(diag.loc["M6_terrain", "moran_i"]),
            "m6_moran_p": float(diag.loc["M6_terrain", "permutation_p_two_sided"]),
            "m7_moran_i": float(diag.loc["M7_spatial", "moran_i"]),
            "m7_moran_p": float(diag.loc["M7_spatial", "permutation_p_two_sided"]),
            "m7_breusch_pagan_p": float(diag.loc["M7_spatial", "breusch_pagan_p"]),
            "m7_jarque_bera_p": float(diag.loc["M7_spatial", "jarque_bera_p"]),
            "m7_cooks_above_4_over_n": int(diag.loc["M7_spatial", "cooks_above_4_over_n"]),
        },
        "fallacy_scan": {
            "coverage": "11/11 checked",
            "items": fallacy_scan,
        },
        "required_caveats": [
            "The analysis is observational and cross-sectional; report associations, not causal effects.",
            "WSCI is a remotely sensed structural-complexity product, not a direct biodiversity index.",
            "Species richness remains associated after measured stand and broad spatial controls, but unmeasured environment and spatial structure may confound it.",
            "The plot-table field avg_height is mean stand height; the field height is elevation and is renamed elevation_m before analysis.",
            "Spatial-fold performance is the preferred estimate of geographic generalization and is lower than in-sample fit.",
            "Quarterly product differences should not be interpreted automatically as within-year structural change.",
        ],
    }


def export_plot_results_to_gdb(
    project_root: Path,
    plot_results_csv: Path,
    overwrite: bool = True,
) -> dict[str, str]:
    if os.environ.get("WSCI_SKIP_ARCPY", "").strip() == "1":
        return {"status": "skipped because WSCI_SKIP_ARCPY=1"}
    import arcpy

    arcpy.env.overwriteOutput = overwrite
    gdb = project_root / "plot_metrics_2022.gdb"
    source_with_wsci = gdb / "plot_metrics_square_wsci_2022"
    source_basic = gdb / "plot_metrics_square_2022"
    source_fc = source_with_wsci if arcpy.Exists(str(source_with_wsci)) else source_basic
    output_table = gdb / "wsci_analysis_plot_results_2022"
    output_fc = gdb / "plot_metrics_square_wsci_analysis_2022"
    for target in (output_table, output_fc):
        if arcpy.Exists(str(target)) and overwrite:
            arcpy.management.Delete(str(target))
    arcpy.conversion.ExportTable(str(plot_results_csv), str(output_table))
    arcpy.management.CopyFeatures(str(source_fc), str(output_fc))
    existing = {field.name.lower() for field in arcpy.ListFields(str(output_fc))}
    fields = [
        field.name
        for field in arcpy.ListFields(str(output_table))
        if field.name.lower() not in existing
        and field.name.lower() not in {"objectid", "plot_no"}
    ]
    arcpy.management.JoinField(
        str(output_fc), "plot_no", str(output_table), "plot_no", fields
    )
    return {
        "status": "created",
        "table": str(output_table),
        "feature_class": str(output_fc),
    }


def run_analysis(
    project_root: str | Path,
    source_csv_name: str = "plot_metrics_wsci_2022.csv",
    plot_db_name: str = "成果2022原始/2020_plots.db",
    min_qc_coverage: float = PRIMARY_QC_COVERAGE,
    export_gdb: bool = True,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    source_csv = root / source_csv_name
    plot_db = root / plot_db_name
    if not source_csv.exists():
        raise FileNotFoundError(source_csv)

    print("1/8 Reading and freezing the primary analysis sample ...")
    full, primary, metadata = prepare_primary_sample(source_csv, plot_db, min_qc_coverage)
    primary = assign_validation_folds(primary)
    print(f"Primary sample: {len(primary):,}/{len(full):,} plots")

    print("2/8 Calculating FDR-adjusted correlations and group summaries ...")
    correlations = calculate_correlations(primary)
    group_summaries = calculate_group_summaries(primary)
    stratified_correlations = calculate_stratified_correlations(primary)

    print("3/8 Fitting hierarchical OLS models with HC3 inference ...")
    models, model_comparison, coefficients = fit_hierarchical_models(primary)
    vif = calculate_vif(primary)

    print("4/8 Running random and spatial five-fold validation ...")
    cv_summary, cv_folds, cv_predictions = cross_validate_models(primary)
    for method, prefix in [
        ("random_5fold", "random_cv"),
        ("spatial_5fold", "spatial_cv"),
    ]:
        values = cv_summary.loc[cv_summary["cv_method"].eq(method), ["model_id", "r2", "rmse", "mae"]]
        values = values.rename(
            columns={"r2": f"{prefix}_r2", "rmse": f"{prefix}_rmse", "mae": f"{prefix}_mae"}
        )
        model_comparison = model_comparison.merge(values.drop(columns=[]), on="model_id")

    print("5/8 Checking residual assumptions, influence and spatial autocorrelation ...")
    diagnostics = model_diagnostics(primary, models)

    print("6/8 Running sample, outcome, height/terrain and model-specification sensitivity checks ...")
    sensitivity = sensitivity_analysis(full, set(primary["plot_no"]))
    site_model_performance, site_block_tests = calculate_site_block_analysis(primary)

    # Plot-level fitted values, residuals and out-of-fold predictions.
    plot_results = primary[
        ["plot_no", "lon", "lat", "survey_quarter", "age_group", "origin_class", "avg_height", "elevation_m", "slope_deg", "wsci_matched", "cover_qc_matched", "random_fold", "spatial_fold"]
    ].copy()
    for model_id, short in (
        ("M4_species", "m4"),
        ("M6_terrain", "m6"),
        ("M7_spatial", "m7"),
    ):
        plot_results[f"fitted_{short}"] = np.asarray(models[model_id].fittedvalues, dtype=float)
        plot_results[f"residual_{short}"] = np.asarray(models[model_id].resid, dtype=float)
        plot_results[f"random_cv_pred_{short}"] = cv_predictions[
            f"{model_id}_random_5fold"
        ]
        plot_results[f"spatial_cv_pred_{short}"] = cv_predictions[
            f"{model_id}_spatial_5fold"
        ]

    outputs = {
        "sample_csv": root / "wsci_analysis_primary_sample_2022.csv",
        "correlations_csv": root / "wsci_analysis_correlations_2022.csv",
        "group_summary_csv": root / "wsci_analysis_group_summary_2022.csv",
        "stratified_correlations_csv": root / "wsci_analysis_stratified_correlations_2022.csv",
        "model_comparison_csv": root / "wsci_analysis_model_comparison_2022.csv",
        "coefficients_csv": root / "wsci_analysis_coefficients_hc3_2022.csv",
        "cv_summary_csv": root / "wsci_analysis_cv_summary_2022.csv",
        "cv_folds_csv": root / "wsci_analysis_cv_folds_2022.csv",
        "diagnostics_csv": root / "wsci_analysis_diagnostics_2022.csv",
        "vif_csv": root / "wsci_analysis_vif_2022.csv",
        "sensitivity_csv": root / "wsci_analysis_sensitivity_2022.csv",
        "site_model_performance_csv": root / "wsci_analysis_height_terrain_models_2022.csv",
        "site_block_tests_csv": root / "wsci_analysis_height_terrain_blocks_2022.csv",
        "plot_results_csv": root / "wsci_analysis_plot_results_2022.csv",
        "summary_json": root / "wsci_analysis_validation_2022.json",
        "figure_overview": root / "wsci_analysis_01_overview.png",
        "figure_relationships": root / "wsci_analysis_02_relationships.png",
        "figure_models": root / "wsci_analysis_03_models.png",
        "figure_diagnostics": root / "wsci_analysis_04_diagnostics.png",
        "figure_height_terrain": root / "wsci_analysis_05_height_terrain.png",
    }

    print("7/8 Saving tables and figures ...")
    primary.to_csv(outputs["sample_csv"], index=False, encoding="utf-8-sig")
    correlations.to_csv(outputs["correlations_csv"], index=False, encoding="utf-8-sig")
    group_summaries.to_csv(outputs["group_summary_csv"], index=False, encoding="utf-8-sig")
    stratified_correlations.to_csv(
        outputs["stratified_correlations_csv"], index=False, encoding="utf-8-sig"
    )
    model_comparison.to_csv(outputs["model_comparison_csv"], index=False, encoding="utf-8-sig")
    coefficients.to_csv(outputs["coefficients_csv"], index=False, encoding="utf-8-sig")
    cv_summary.to_csv(outputs["cv_summary_csv"], index=False, encoding="utf-8-sig")
    cv_folds.to_csv(outputs["cv_folds_csv"], index=False, encoding="utf-8-sig")
    diagnostics.to_csv(outputs["diagnostics_csv"], index=False, encoding="utf-8-sig")
    vif.to_csv(outputs["vif_csv"], index=False, encoding="utf-8-sig")
    sensitivity.to_csv(outputs["sensitivity_csv"], index=False, encoding="utf-8-sig")
    site_model_performance.to_csv(
        outputs["site_model_performance_csv"], index=False, encoding="utf-8-sig"
    )
    site_block_tests.to_csv(
        outputs["site_block_tests_csv"], index=False, encoding="utf-8-sig"
    )
    plot_results.to_csv(outputs["plot_results_csv"], index=False, encoding="utf-8-sig")

    save_overview_figure(primary, outputs["figure_overview"])
    save_relationship_figure(primary, correlations, outputs["figure_relationships"])
    save_model_figure(model_comparison, cv_summary, coefficients, outputs["figure_models"])
    save_diagnostic_figure(primary, models, cv_predictions, outputs["figure_diagnostics"])
    save_height_terrain_figure(
        primary, correlations, outputs["figure_height_terrain"]
    )

    summary = build_validation_summary(
        source_csv=source_csv,
        metadata=metadata,
        data=primary,
        correlations=correlations,
        stratified_correlations=stratified_correlations,
        model_comparison=model_comparison,
        coefficients=coefficients,
        cv_summary=cv_summary,
        diagnostics=diagnostics,
        vif=vif,
        site_model_performance=site_model_performance,
        site_block_tests=site_block_tests,
    )

    gdb_result: dict[str, str] = {"status": "not requested"}
    if export_gdb:
        try:
            gdb_result = export_plot_results_to_gdb(root, outputs["plot_results_csv"])
        except Exception as exc:
            gdb_result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            warnings.warn(f"CSV analysis succeeded but optional GDB export failed: {exc}")
    summary["gdb_export"] = gdb_result
    with outputs["summary_json"].open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2, default=_json_default)

    print("8/8 Complete.")
    print(f"Validation summary: {outputs['summary_json']}")
    print(f"Model comparison:   {outputs['model_comparison_csv']}")
    print(f"GDB export status:  {gdb_result.get('status')}")
    return {
        "full": full,
        "primary": primary,
        "correlations": correlations,
        "groups": group_summaries,
        "stratified_correlations": stratified_correlations,
        "models": models,
        "model_comparison": model_comparison,
        "coefficients": coefficients,
        "cv_summary": cv_summary,
        "cv_folds": cv_folds,
        "cv_predictions": cv_predictions,
        "diagnostics": diagnostics,
        "vif": vif,
        "sensitivity": sensitivity,
        "site_model_performance": site_model_performance,
        "site_block_tests": site_block_tests,
        "plot_results": plot_results,
        "summary": summary,
        "outputs": outputs,
    }


if __name__ == "__main__":
    result = run_analysis(
        project_root=Path(__file__).resolve().parent,
        export_gdb=True,
    )
    print(
        result["model_comparison"][
            ["model_id", "adjusted_r2", "random_cv_r2", "spatial_cv_r2"]
        ].to_string(index=False)
    )
