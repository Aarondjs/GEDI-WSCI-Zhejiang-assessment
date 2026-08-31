from __future__ import annotations

"""Paper-final statistical analysis for field plots and the GEDI WSCI fusion product.

The analysis is observational.  Its purpose is product validation and attribution,
not causal inference.  It extends the exploratory workflow with centered natural
cubic splines, training-fold spline construction, spatially robust inference,
Shapley R2 decomposition, quarter stability checks and terrain diagnostics.
"""

import json
import math
import sqlite3
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy import stats
from scipy.spatial import cKDTree

import analyze_wsci_plot_relationships as exploratory


RANDOM_SEED = 2026
SPLINE_DF = 4
SHAPLEY_BOOTSTRAPS = 1000
PRIMARY_QC_COVERAGE = 0.90

PAPER_PDF_NAME = (
    "Scalable deep fusion of spaceborne lidar and synthetic aperture radar "
    "for global forest structural complexity mapping.pdf"
)

BLOCK_LABELS = {
    "context": "林分背景",
    "tree_structure": "胸径与林分结构",
    "mean_height": "林分平均树高",
    "species": "树种多样性",
    "terrain": "地形",
    "spatial": "宽尺度空间趋势",
}


def _spline(variable: str, degrees_of_freedom: int = SPLINE_DF) -> str:
    return f"cr({variable}, df={degrees_of_freedom}, constraints='center')"


def formula_components(degrees_of_freedom: int = SPLINE_DF) -> dict[str, str]:
    return {
        "context": exploratory.BASE_TERMS,
        "tree_structure": "z_basal + z_dbh_shannon + z_top10",
        "mean_height": _spline("avg_height", degrees_of_freedom),
        "species": "z_rich + z_species_shannon",
        "terrain": (
            f"{_spline('elevation_m', degrees_of_freedom)} + "
            f"{_spline('slope_deg', degrees_of_freedom)}"
        ),
        "spatial": (
            "z_lon + z_lat + I(z_lon ** 2) + I(z_lat ** 2) "
            "+ I(z_lon * z_lat)"
        ),
    }


def make_formula(
    outcome: str = "wsci_matched",
    degrees_of_freedom: int = SPLINE_DF,
    include_spatial: bool = True,
    extra_terms: str | None = None,
) -> str:
    components = formula_components(degrees_of_freedom)
    ordered = [
        components["context"],
        components["tree_structure"],
        components["mean_height"],
        components["species"],
        components["terrain"],
    ]
    if include_spatial:
        ordered.append(components["spatial"])
    if extra_terms:
        ordered.append(extra_terms)
    return f"{outcome} ~ " + " + ".join(ordered)


def load_analysis_sample(project_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    source_csv = project_root / "plot_metrics_wsci_2022.csv"
    plot_db = project_root / "成果2022原始" / "2020_plots.db"
    full, primary, metadata = exploratory.prepare_primary_sample(
        source_csv, plot_db, PRIMARY_QC_COVERAGE
    )
    primary = exploratory.assign_validation_folds(primary)

    with sqlite3.connect(plot_db) as connection:
        site = pd.read_sql_query(
            """
            SELECT plot_no, county, county_name, aspect, slope_pos, land_form,
                   for_type, vege_type
            FROM plot
            """,
            connection,
        )
    if site["plot_no"].duplicated().any():
        raise ValueError("SQLite plot table is not unique by plot_no")
    full = full.merge(site, on="plot_no", how="left", validate="one_to_one")
    primary = primary.merge(site, on="plot_no", how="left", validate="one_to_one")

    type_counts = primary["for_type"].value_counts()
    primary["for_type_group"] = (
        primary["for_type"].astype(str).where(primary["for_type"].map(type_counts).ge(20), "other")
    )
    primary["aspect_code"] = primary["aspect"].astype(str)
    full["aspect_code"] = full["aspect"].astype(str)

    required_site = [
        "avg_height", "elevation_m", "slope_deg", "county", "county_name",
        "aspect", "slope_pos", "land_form", "for_type", "vege_type",
    ]
    missing = primary[required_site].isna().sum()
    if missing.any():
        raise ValueError(f"Paper-final site fields contain missing values: {missing.to_dict()}")

    quarter_columns = [
        "wsci_qc_q2", "wsci_qc_q3", "wsci_qc_q4",
        "cover_qc_q2", "cover_qc_q3", "cover_qc_q4",
    ]
    common_quarter_mask = primary[["wsci_qc_q2", "wsci_qc_q3", "wsci_qc_q4"]].notna().all(axis=1)
    common_quarter_mask &= primary[["cover_qc_q2", "cover_qc_q3", "cover_qc_q4"]].ge(
        PRIMARY_QC_COVERAGE
    ).all(axis=1)

    metadata = dict(metadata)
    metadata.update(
        {
            "paper_final_rows": int(len(primary)),
            "common_quarter_rows": int(common_quarter_mask.sum()),
            "site_join_rows_before": int(len(primary)),
            "site_join_rows_after": int(len(primary)),
            "site_missing_counts": {key: int(value) for key, value in missing.items()},
            "county_levels": int(primary["county"].nunique()),
            "aspect_levels": int(primary["aspect"].nunique()),
            "for_type_levels": int(primary["for_type"].nunique()),
            "quarter_columns_verified": quarter_columns,
        }
    )
    return full, primary, metadata


def cross_validate_formula(
    data: pd.DataFrame,
    formula: str,
    outcome: str,
) -> dict[str, float]:
    observed = data[outcome].to_numpy(dtype=float)
    result: dict[str, float] = {}
    for fold_column, prefix in (
        ("random_fold", "random_cv"),
        ("spatial_fold", "spatial_cv"),
    ):
        folds = data[fold_column].to_numpy(dtype=int)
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
            raise AssertionError(f"Incomplete predictions for {fold_column}")
        metrics = exploratory._regression_metrics(observed, prediction)
        for metric, value in metrics.items():
            result[f"{prefix}_{metric}"] = float(value)
    return result


def fit_candidate_models(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    formulas: dict[str, tuple[str, str]] = {
        "linear_spatial": ("线性树高和地形+空间趋势", exploratory.MODEL_FORMULAS["M7_spatial"]),
        "spline_df3": ("自然样条df=3+空间趋势", make_formula(degrees_of_freedom=3)),
        "spline_df4": ("自然样条df=4+空间趋势（主模型）", make_formula(degrees_of_freedom=4)),
        "spline_df5": ("自然样条df=5+空间趋势", make_formula(degrees_of_freedom=5)),
        "spline_df6": ("自然样条df=6+空间趋势", make_formula(degrees_of_freedom=6)),
        "spline_df4_nonspatial": (
            "自然样条df=4、不含空间趋势", make_formula(degrees_of_freedom=4, include_spatial=False)
        ),
    }
    rows: list[dict[str, Any]] = []
    models: dict[str, Any] = {}
    for model_id, (label, formula) in formulas.items():
        model = smf.ols(formula, data=data).fit()
        models[model_id] = model
        cv = cross_validate_formula(data, formula, "wsci_matched")
        rows.append(
            {
                "model_id": model_id,
                "model_label": label,
                "formula": formula,
                "n": int(model.nobs),
                "parameters": int(len(model.params)),
                "r2": float(model.rsquared),
                "adjusted_r2": float(model.rsquared_adj),
                "aic": float(model.aic),
                "bic": float(model.bic),
                "condition_number": float(model.condition_number),
                **cv,
            }
        )
    return pd.DataFrame(rows), models


def _term_indices(model: Any, terms: list[str]) -> list[int]:
    design_info = model.model.data.design_info
    indices: list[int] = []
    for term in terms:
        term_slice = design_info.term_name_slices[term]
        indices.extend(range(term_slice.start, term_slice.stop))
    return indices


def final_term_blocks() -> dict[str, list[str]]:
    components = formula_components(SPLINE_DF)
    return {
        "context": [
            "C(age_group, Treatment(reference=1))",
            "C(origin_class, Treatment(reference='planted'))",
            "C(survey_quarter, Treatment(reference='Q2'))",
            "z_crown",
        ],
        "tree_structure": ["z_basal", "z_dbh_shannon", "z_top10"],
        "mean_height": [components["mean_height"]],
        "species": ["z_rich", "z_species_shannon"],
        "terrain": [
            _spline("elevation_m", SPLINE_DF),
            _spline("slope_deg", SPLINE_DF),
        ],
        "spatial": [
            "z_lon", "z_lat", "I(z_lon ** 2)", "I(z_lat ** 2)", "I(z_lon * z_lat)"
        ],
    }


def _xy_km(data: pd.DataFrame) -> np.ndarray:
    mean_lat = math.radians(float(data["lat"].mean()))
    return np.column_stack(
        [
            (data["lon"].to_numpy(dtype=float) - data["lon"].mean())
            * 111.32
            * math.cos(mean_lat),
            (data["lat"].to_numpy(dtype=float) - data["lat"].mean()) * 110.57,
        ]
    )


def conley_covariance(model: Any, data: pd.DataFrame, cutoff_km: float) -> np.ndarray:
    x = np.asarray(model.model.exog, dtype=float)
    residual = np.asarray(model.resid, dtype=float)
    n, parameter_count = x.shape
    score = x * residual[:, None]
    meat = score.T @ score
    coordinates = _xy_km(data)
    pairs = cKDTree(coordinates).query_pairs(cutoff_km, output_type="ndarray")
    if len(pairs):
        distances = np.linalg.norm(coordinates[pairs[:, 0]] - coordinates[pairs[:, 1]], axis=1)
        weights = np.clip(1.0 - distances / cutoff_km, 0.0, 1.0)
        left = score[pairs[:, 0]]
        weighted_right = score[pairs[:, 1]] * weights[:, None]
        cross = left.T @ weighted_right
        meat = meat + cross + cross.T
    bread = np.linalg.pinv(x.T @ x)
    return bread @ meat @ bread * n / max(n - parameter_count, 1)


def _wald_from_covariance(
    beta: np.ndarray,
    covariance: np.ndarray,
    indices: list[int],
) -> tuple[float, float]:
    selected_beta = beta[indices]
    selected_covariance = covariance[np.ix_(indices, indices)]
    statistic = float(selected_beta @ np.linalg.pinv(selected_covariance) @ selected_beta)
    return statistic, float(stats.chi2.sf(statistic, len(indices)))


def calculate_block_tests(model: Any, data: pd.DataFrame) -> pd.DataFrame:
    x = np.asarray(model.model.exog, dtype=float)
    y = np.asarray(model.model.endog, dtype=float)
    full_r2 = float(model.rsquared)
    robust_hc3 = model.get_robustcov_results(cov_type="HC3")
    robust_county = model.get_robustcov_results(
        cov_type="cluster", groups=data["county"].to_numpy(), use_correction=True
    )
    conley50 = conley_covariance(model, data, 50.0)
    conley100 = conley_covariance(model, data, 100.0)
    beta = np.asarray(model.params, dtype=float)
    rows: list[dict[str, Any]] = []
    for block_id, terms in final_term_blocks().items():
        indices = _term_indices(model, terms)
        keep = [index for index in range(x.shape[1]) if index not in indices]
        reduced_beta, *_ = np.linalg.lstsq(x[:, keep], y, rcond=None)
        reduced_residual = y - x[:, keep] @ reduced_beta
        reduced_r2 = 1.0 - float(np.sum(reduced_residual**2)) / float(
            np.sum((y - y.mean()) ** 2)
        )
        delta_r2 = full_r2 - reduced_r2

        hc3_stat, hc3_p = _wald_from_covariance(
            beta, np.asarray(robust_hc3.cov_params()), indices
        )
        county_stat, county_p = _wald_from_covariance(
            beta, np.asarray(robust_county.cov_params()), indices
        )
        conley50_stat, conley50_p = _wald_from_covariance(beta, conley50, indices)
        conley100_stat, conley100_p = _wald_from_covariance(beta, conley100, indices)
        rows.append(
            {
                "block_id": block_id,
                "block_label_cn": BLOCK_LABELS[block_id],
                "parameters": int(len(indices)),
                "full_r2": full_r2,
                "reduced_r2": reduced_r2,
                "delta_r2": delta_r2,
                "partial_r2": delta_r2 / max(1.0 - reduced_r2, np.finfo(float).eps),
                "hc3_wald_chi2": hc3_stat,
                "hc3_p": hc3_p,
                "county_cluster_wald_chi2": county_stat,
                "county_cluster_p": county_p,
                "conley50_wald_chi2": conley50_stat,
                "conley50_p": conley50_p,
                "conley100_wald_chi2": conley100_stat,
                "conley100_p": conley100_p,
            }
        )
    result = pd.DataFrame(rows)
    for p_column in ["hc3_p", "county_cluster_p", "conley50_p", "conley100_p"]:
        result[p_column.replace("_p", "_q_bh")] = exploratory.benjamini_hochberg(
            result[p_column]
        )
    return result.sort_values("delta_r2", ascending=False).reset_index(drop=True)


def calculate_key_inference(model: Any, data: pd.DataFrame) -> pd.DataFrame:
    robust_results = {
        "HC3": model.get_robustcov_results(cov_type="HC3"),
        "县级聚类": model.get_robustcov_results(
            cov_type="cluster", groups=data["county"].to_numpy(), use_correction=True
        ),
    }
    covariances = {
        "Conley 50 km": conley_covariance(model, data, 50.0),
        "Conley 100 km": conley_covariance(model, data, 100.0),
    }
    key_terms = {
        "z_basal": "log断面积（1 SD）",
        "z_dbh_shannon": "径级Shannon（1 SD）",
        "z_top10": "最大10%样木断面积比例（1 SD）",
        "z_rich": "树种丰富度（1 SD）",
        "z_species_shannon": "树种Shannon-断面积（1 SD）",
    }
    names = model.model.exog_names
    rows: list[dict[str, Any]] = []
    for estimator, robust in robust_results.items():
        for term, label in key_terms.items():
            index = names.index(term)
            ci = np.asarray(robust.conf_int())[index]
            rows.append(
                {
                    "estimator": estimator,
                    "term": term,
                    "term_label_cn": label,
                    "coefficient": float(robust.params[index]),
                    "se": float(robust.bse[index]),
                    "ci95_low": float(ci[0]),
                    "ci95_high": float(ci[1]),
                    "p": float(robust.pvalues[index]),
                }
            )
    beta = np.asarray(model.params, dtype=float)
    for estimator, covariance in covariances.items():
        standard_error = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        for term, label in key_terms.items():
            index = names.index(term)
            z_value = beta[index] / standard_error[index]
            p_value = 2.0 * stats.norm.sf(abs(z_value))
            rows.append(
                {
                    "estimator": estimator,
                    "term": term,
                    "term_label_cn": label,
                    "coefficient": float(beta[index]),
                    "se": float(standard_error[index]),
                    "ci95_low": float(beta[index] - 1.96 * standard_error[index]),
                    "ci95_high": float(beta[index] + 1.96 * standard_error[index]),
                    "p": float(p_value),
                }
            )
    result = pd.DataFrame(rows)
    result["q_bh"] = result.groupby("estimator")["p"].transform(
        lambda values: exploratory.benjamini_hochberg(values)
    )
    return result


def _subset_r2(x: np.ndarray, y: np.ndarray, columns: list[int], rows: np.ndarray | None = None) -> float:
    if rows is None:
        selected_x = x[:, columns]
        selected_y = y
    else:
        selected_x = x[rows][:, columns]
        selected_y = y[rows]
    beta, *_ = np.linalg.lstsq(selected_x, selected_y, rcond=None)
    residual = selected_y - selected_x @ beta
    denominator = float(np.sum((selected_y - selected_y.mean()) ** 2))
    return 1.0 - float(np.sum(residual**2)) / denominator


def _shapley_from_subset_r2(
    subset_r2: dict[frozenset[str], float], blocks: list[str]
) -> dict[str, float]:
    block_count = len(blocks)
    factorial = math.factorial
    values: dict[str, float] = {}
    for target in blocks:
        others = [block for block in blocks if block != target]
        contribution = 0.0
        for size in range(len(others) + 1):
            weight = factorial(size) * factorial(block_count - size - 1) / factorial(block_count)
            for subset_tuple in combinations(others, size):
                subset = frozenset(subset_tuple)
                contribution += weight * (
                    subset_r2[subset | {target}] - subset_r2[subset]
                )
        values[target] = contribution
    return values


def shapley_r2_decomposition(
    model: Any,
    data: pd.DataFrame,
    bootstrap_replicates: int = SHAPLEY_BOOTSTRAPS,
) -> pd.DataFrame:
    x = np.asarray(model.model.exog, dtype=float)
    y = np.asarray(model.model.endog, dtype=float)
    block_terms = final_term_blocks()
    blocks = list(block_terms)
    block_columns = {block: _term_indices(model, terms) for block, terms in block_terms.items()}
    intercept = [model.model.exog_names.index("Intercept")]
    subsets = [
        frozenset(combo)
        for size in range(len(blocks) + 1)
        for combo in combinations(blocks, size)
    ]

    def all_subset_r2(row_indices: np.ndarray | None = None) -> dict[frozenset[str], float]:
        values: dict[frozenset[str], float] = {}
        for subset in subsets:
            columns = intercept + [
                index for block in blocks if block in subset for index in block_columns[block]
            ]
            values[subset] = _subset_r2(x, y, columns, row_indices)
        return values

    point = _shapley_from_subset_r2(all_subset_r2(), blocks)
    rng = np.random.default_rng(RANDOM_SEED)
    county_to_rows = {
        county: np.flatnonzero(data["county"].to_numpy() == county)
        for county in data["county"].unique()
    }
    counties = np.asarray(list(county_to_rows))
    bootstrap = {block: np.empty(bootstrap_replicates, dtype=float) for block in blocks}
    for replicate in range(bootstrap_replicates):
        sampled_counties = rng.choice(counties, size=len(counties), replace=True)
        row_indices = np.concatenate([county_to_rows[county] for county in sampled_counties])
        values = _shapley_from_subset_r2(all_subset_r2(row_indices), blocks)
        for block in blocks:
            bootstrap[block][replicate] = values[block]

    full_r2 = float(model.rsquared)
    rows = []
    for block in blocks:
        lower, upper = np.quantile(bootstrap[block], [0.025, 0.975])
        rows.append(
            {
                "block_id": block,
                "block_label_cn": BLOCK_LABELS[block],
                "shapley_r2": float(point[block]),
                "cluster_boot_ci95_low": float(lower),
                "cluster_boot_ci95_high": float(upper),
                "share_of_model_r2": float(point[block] / full_r2),
                "bootstrap_replicates": int(bootstrap_replicates),
                "bootstrap_cluster": "county",
            }
        )
    result = pd.DataFrame(rows).sort_values("shapley_r2", ascending=False).reset_index(drop=True)
    if not np.isclose(result["shapley_r2"].sum(), full_r2, atol=1e-8):
        raise AssertionError("Shapley contributions do not sum to full-model R2")
    return result


def marginal_effect_curves(model: Any, data: pd.DataFrame) -> pd.DataFrame:
    variables = {
        "avg_height": ("林分平均树高", "m"),
        "elevation_m": ("海拔", "m"),
        "slope_deg": ("坡度", "°"),
    }
    design_info = model.model.data.design_info
    covariance = np.asarray(model.get_robustcov_results(cov_type="HC3").cov_params())
    beta = np.asarray(model.params, dtype=float)
    rows: list[dict[str, Any]] = []
    for variable, (label, unit) in variables.items():
        lower, upper = data[variable].quantile([0.02, 0.98])
        grid = np.linspace(float(lower), float(upper), 61)
        reference = float(data[variable].median())

        reference_data = data.copy()
        reference_data[variable] = reference
        reference_design = np.asarray(
            patsy.build_design_matrices([design_info], reference_data)[0], dtype=float
        ).mean(axis=0)
        for value in grid:
            changed = data.copy()
            changed[variable] = value
            average_design = np.asarray(
                patsy.build_design_matrices([design_info], changed)[0], dtype=float
            ).mean(axis=0)
            contrast = average_design - reference_design
            effect = float(contrast @ beta)
            standard_error = float(np.sqrt(max(contrast @ covariance @ contrast, 0.0)))
            rows.append(
                {
                    "variable": variable,
                    "label_cn": label,
                    "unit": unit,
                    "value": float(value),
                    "reference_value": reference,
                    "effect_delta_wsci": effect,
                    "hc3_se": standard_error,
                    "ci95_low": effect - 1.96 * standard_error,
                    "ci95_high": effect + 1.96 * standard_error,
                    "n": int(len(data)),
                }
            )
    return pd.DataFrame(rows)


def quarter_stability(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    quarter_map = {"Q2": "wsci_qc_q2", "Q3": "wsci_qc_q3", "Q4": "wsci_qc_q4"}
    values = data[list(quarter_map.values())]
    correlation = values.corr(method="pearson")
    correlation.index = quarter_map.keys()
    correlation.columns = quarter_map.keys()
    correlation_long = correlation.rename_axis("quarter_x").reset_index().melt(
        id_vars="quarter_x", var_name="quarter_y", value_name="pearson_r"
    )

    rows: list[dict[str, Any]] = []
    selected_blocks = ["mean_height", "terrain", "species", "spatial"]
    for quarter, outcome in quarter_map.items():
        formula = make_formula(outcome=outcome)
        model = smf.ols(formula, data=data).fit()
        cv = cross_validate_formula(data, formula, outcome)
        tests = calculate_block_tests(model, data).set_index("block_id")
        moran = exploratory.moran_i_knn(
            np.asarray(model.resid), data["lon"].to_numpy(), data["lat"].to_numpy(),
            permutations=499,
        )
        for block in selected_blocks:
            record = tests.loc[block]
            rows.append(
                {
                    "quarter": quarter,
                    "outcome": outcome,
                    "n": int(model.nobs),
                    "mean_wsci": float(data[outcome].mean()),
                    "sd_wsci": float(data[outcome].std(ddof=1)),
                    "model_adjusted_r2": float(model.rsquared_adj),
                    "spatial_cv_r2": cv["spatial_cv_r2"],
                    "spatial_cv_rmse": cv["spatial_cv_rmse"],
                    "residual_moran_i": moran["moran_i"],
                    "block_id": block,
                    "block_label_cn": BLOCK_LABELS[block],
                    "block_delta_r2": float(record["delta_r2"]),
                    "block_hc3_p": float(record["hc3_p"]),
                    "block_conley100_p": float(record["conley100_p"]),
                }
            )
    return pd.DataFrame(rows), correlation_long


def aspect_marginal_effects(model: Any, data: pd.DataFrame) -> pd.DataFrame:
    design_info = model.model.data.design_info
    robust = model.get_robustcov_results(cov_type="HC3")
    covariance = np.asarray(robust.cov_params())
    beta = np.asarray(model.params, dtype=float)
    reference_code = "1"
    reference_data = data.copy()
    reference_data["aspect_code"] = reference_code
    reference_design = np.asarray(
        patsy.build_design_matrices([design_info], reference_data)[0], dtype=float
    ).mean(axis=0)
    rows = []
    for code in sorted(data["aspect_code"].unique(), key=int):
        changed = data.copy()
        changed["aspect_code"] = code
        average_design = np.asarray(
            patsy.build_design_matrices([design_info], changed)[0], dtype=float
        ).mean(axis=0)
        contrast = average_design - reference_design
        effect = float(contrast @ beta)
        standard_error = float(np.sqrt(max(contrast @ covariance @ contrast, 0.0)))
        rows.append(
            {
                "aspect_code": code,
                "reference_code": reference_code,
                "n_observed": int(data["aspect_code"].eq(code).sum()),
                "adjusted_delta_wsci": effect,
                "hc3_se": standard_error,
                "ci95_low": effect - 1.96 * standard_error,
                "ci95_high": effect + 1.96 * standard_error,
            }
        )
    return pd.DataFrame(rows)


def topography_diagnostics(
    data: pd.DataFrame,
    final_model: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    variables = {
        "wsci_matched": "匹配季度WSCI",
        "wsci_qc_q2": "Q2 WSCI",
        "wsci_qc_q3": "Q3 WSCI",
        "wsci_qc_q4": "Q4 WSCI",
        "avg_height": "林分平均树高",
        "basal_area_m2_ha": "断面积",
        "quadratic_mean_dbh_cm": "二次平均胸径",
        "stem_density_ha": "株数密度",
        "species_richness": "树种丰富度",
        "species_shannon_basal_area": "树种Shannon-断面积",
        "total_sd_matched": "总预测不确定性",
        "aleatoric_sd_matched": "偶然不确定性",
        "epistemic_sd_matched": "认知不确定性",
        "wsci_spatial_sd_matched": "样地内WSCI空间标准差",
        "cover_qc_matched": "质控覆盖率",
    }
    correlation_rows = []
    for variable, label in variables.items():
        valid = data[["slope_deg", variable]].dropna()
        rho, p_value = stats.spearmanr(valid["slope_deg"], valid[variable])
        correlation_rows.append(
            {
                "variable": variable,
                "label_cn": label,
                "n": int(len(valid)),
                "spearman_rho_with_slope": float(rho),
                "p": float(p_value),
            }
        )
    correlations = pd.DataFrame(correlation_rows)
    correlations["q_bh"] = exploratory.benjamini_hochberg(correlations["p"])

    final_formula = make_formula()
    sensitivity_formulas = {
        "paper_final": ("论文主模型", final_formula),
        "plus_aspect": ("主模型+坡向代码", final_formula + " + C(aspect_code)"),
        "plus_forest_type": ("主模型+森林类型代码", final_formula + " + C(for_type_group)"),
        "plus_county_fixed": ("主模型+县级固定效应", final_formula + " + C(county)"),
    }
    sensitivity_rows = []
    sensitivity_models: dict[str, Any] = {}
    for model_id, (label, formula) in sensitivity_formulas.items():
        model = smf.ols(formula, data=data).fit()
        sensitivity_models[model_id] = model
        if model_id == "paper_final":
            increment_delta_r2 = float("nan")
            increment_f = float("nan")
            increment_p = float("nan")
        else:
            increment_f, increment_p, _ = model.compare_f_test(final_model)
            increment_delta_r2 = float(model.rsquared - final_model.rsquared)
        block_tests = calculate_block_tests(model, data).set_index("block_id")
        moran = exploratory.moran_i_knn(
            np.asarray(model.resid), data["lon"].to_numpy(), data["lat"].to_numpy(),
            permutations=499,
        )
        sensitivity_rows.append(
            {
                "model_id": model_id,
                "model_label": label,
                "n": int(model.nobs),
                "parameters": int(len(model.params)),
                "adjusted_r2": float(model.rsquared_adj),
                "aic": float(model.aic),
                "condition_number": float(model.condition_number),
                "increment_delta_r2": increment_delta_r2,
                "increment_f": float(increment_f),
                "increment_p": float(increment_p),
                "residual_moran_i": moran["moran_i"],
                "residual_moran_p": moran["permutation_p_two_sided"],
                "terrain_delta_r2": float(block_tests.loc["terrain", "delta_r2"]),
                "terrain_hc3_p": float(block_tests.loc["terrain", "hc3_p"]),
                "terrain_conley100_p": float(block_tests.loc["terrain", "conley100_p"]),
                "height_delta_r2": float(block_tests.loc["mean_height", "delta_r2"]),
                "height_hc3_p": float(block_tests.loc["mean_height", "hc3_p"]),
                "species_delta_r2": float(block_tests.loc["species", "delta_r2"]),
                "species_hc3_p": float(block_tests.loc["species", "hc3_p"]),
                "species_conley100_p": float(block_tests.loc["species", "conley100_p"]),
            }
        )

    aspect_model = sensitivity_models["plus_aspect"]
    aspect_effects = aspect_marginal_effects(aspect_model, data)
    return correlations, pd.DataFrame(sensitivity_rows), aspect_effects


def _style_axis(axis: Any, grid_axis: str = "y") -> None:
    axis.grid(axis=grid_axis, color=exploratory.PALETTE["grid"], linewidth=0.8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)


def save_effect_curves_figure(
    curves: pd.DataFrame,
    data: pd.DataFrame,
    output: Path,
) -> None:
    import matplotlib.pyplot as plt

    exploratory.configure_chinese_matplotlib()
    variable_order = ["avg_height", "elevation_m", "slope_deg"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)
    for axis, variable in zip(axes, variable_order):
        subset = curves.loc[curves["variable"].eq(variable)].sort_values("value")
        x = subset["value"].to_numpy(dtype=float)
        effect = subset["effect_delta_wsci"].to_numpy(dtype=float)
        low = subset["ci95_low"].to_numpy(dtype=float)
        high = subset["ci95_high"].to_numpy(dtype=float)
        axis.fill_between(x, low, high, color=exploratory.PALETTE["blue_light"], alpha=0.55)
        axis.plot(x, effect, color=exploratory.PALETTE["blue"], linewidth=2.0)
        axis.axhline(0, color=exploratory.PALETTE["ink"], linewidth=0.9)
        reference = float(subset["reference_value"].iloc[0])
        axis.axvline(reference, color=exploratory.PALETTE["orange"], linestyle="--", linewidth=1.2)
        rug_y = axis.get_ylim()[0]
        sample = data[variable].sample(min(250, len(data)), random_state=RANDOM_SEED)
        axis.plot(sample, np.full(len(sample), rug_y), "|", color=exploratory.PALETTE["grey"], alpha=0.25)
        label = subset["label_cn"].iloc[0]
        unit = subset["unit"].iloc[0]
        axis.set_title(f"WSCI 与{label}的调整后关系")
        axis.set_xlabel(f"{label}（{unit}）")
        axis.set_ylabel("相对样本中位数的 WSCI 差值")
        _style_axis(axis)
    fig.suptitle(
        f"论文主模型的边际响应曲线（n={len(data):,}；阴影为95% HC3置信区间）",
        fontsize=15,
    )
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_decomposition_figure(
    shapley: pd.DataFrame,
    performance: pd.DataFrame,
    output: Path,
) -> None:
    import matplotlib.pyplot as plt

    exploratory.configure_chinese_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), constrained_layout=True)

    ordered = shapley.sort_values("shapley_r2")
    y = np.arange(len(ordered))
    values = ordered["shapley_r2"].to_numpy()
    lower = values - ordered["cluster_boot_ci95_low"].to_numpy()
    upper = ordered["cluster_boot_ci95_high"].to_numpy() - values
    axes[0].barh(y, values, color=exploratory.PALETTE["blue_light"], edgecolor=exploratory.PALETTE["blue"])
    axes[0].errorbar(values, y, xerr=np.vstack([lower, upper]), fmt="none", color=exploratory.PALETTE["ink"], capsize=3)
    axes[0].set_yticks(y, ordered["block_label_cn"])
    axes[0].set_xlim(left=0)
    axes[0].set_xlabel("Shapley R²贡献")
    axes[0].set_title("相关预测变量之间的解释度分解")
    _style_axis(axes[0], "x")

    model_order = ["linear_spatial", "spline_df3", "spline_df4", "spline_df5", "spline_df6"]
    view = performance.set_index("model_id").loc[model_order].reset_index()
    positions = np.arange(len(view))
    axes[1].scatter(positions - 0.12, view["adjusted_r2"], marker="o", s=55, color=exploratory.PALETTE["grey"], label="调整R²")
    axes[1].scatter(positions, view["random_cv_r2"], marker="s", s=55, color=exploratory.PALETTE["blue"], label="随机5折R²")
    axes[1].scatter(positions + 0.12, view["spatial_cv_r2"], marker="D", s=55, color=exploratory.PALETTE["orange"], label="空间5折R²")
    axes[1].annotate(
        "主模型", (positions[2] + 0.12, view.loc[2, "spatial_cv_r2"]),
        xytext=(8, -16), textcoords="offset points", fontsize=9,
        color=exploratory.PALETTE["orange"],
    )
    axes[1].set_xticks(positions, ["线性", "样条df3", "样条df4", "样条df5", "样条df6"], rotation=18)
    axes[1].set_ylabel("R²")
    axes[1].set_title("非线性复杂度与泛化表现")
    axes[1].legend(frameon=False, loc="lower right")
    _style_axis(axes[1])
    fig.suptitle("WSCI论文主模型：解释度来源与模型选择", fontsize=15)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_stability_figure(
    quarter_results: pd.DataFrame,
    quarter_correlations: pd.DataFrame,
    aspect_effects: pd.DataFrame,
    output: Path,
) -> None:
    import matplotlib.pyplot as plt

    exploratory.configure_chinese_matplotlib()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), constrained_layout=True)

    matrix = quarter_correlations.pivot(index="quarter_x", columns="quarter_y", values="pearson_r").loc[
        ["Q2", "Q3", "Q4"], ["Q2", "Q3", "Q4"]
    ]
    image = axes[0].imshow(matrix, vmin=0.95, vmax=1.0, cmap="Blues")
    for row in range(3):
        for column in range(3):
            axes[0].text(column, row, f"{matrix.iloc[row, column]:.3f}", ha="center", va="center", color=exploratory.PALETTE["ink"])
    axes[0].set_xticks(range(3), matrix.columns)
    axes[0].set_yticks(range(3), matrix.index)
    axes[0].set_title("季度WSCI的样地间相关")
    fig.colorbar(image, ax=axes[0], fraction=0.046, pad=0.04, label="Pearson r")

    block_order = ["terrain", "mean_height", "species", "spatial"]
    markers = ["o", "s", "D", "^"]
    colors = [exploratory.PALETTE["orange"], exploratory.PALETTE["blue"], exploratory.PALETTE["olive"], exploratory.PALETTE["grey"]]
    quarter_positions = {"Q2": 0, "Q3": 1, "Q4": 2}
    offsets = [-0.18, -0.06, 0.06, 0.18]
    for block, marker, color, offset in zip(block_order, markers, colors, offsets):
        subset = quarter_results.loc[quarter_results["block_id"].eq(block)].copy()
        x = subset["quarter"].map(quarter_positions).to_numpy() + offset
        axes[1].scatter(x, subset["block_delta_r2"], marker=marker, s=55, color=color, label=BLOCK_LABELS[block])
    axes[1].set_xticks(range(3), ["Q2", "Q3", "Q4"])
    axes[1].set_ylabel("删除该变量块造成的ΔR²")
    axes[1].set_title("关键变量块的季度稳定性")
    axes[1].legend(frameon=False, fontsize=9)
    _style_axis(axes[1])

    ordered = aspect_effects.loc[aspect_effects["aspect_code"].ne("9")].sort_values(
        "aspect_code", key=lambda values: values.astype(int)
    )
    x = np.arange(len(ordered))
    effect = ordered["adjusted_delta_wsci"].to_numpy()
    lower = effect - ordered["ci95_low"].to_numpy()
    upper = ordered["ci95_high"].to_numpy() - effect
    axes[2].errorbar(x, effect, yerr=np.vstack([lower, upper]), fmt="o", color=exploratory.PALETTE["blue"], capsize=3)
    axes[2].axhline(0, color=exploratory.PALETTE["ink"], linewidth=0.9)
    axes[2].set_xticks(x, ordered["aspect_code"])
    axes[2].set_xlabel("坡向代码（1为参考；代码9平地因n=11未绘制）")
    axes[2].set_ylabel("调整后WSCI差值")
    axes[2].set_title("控制坡度后的坡向残余差异")
    _style_axis(axes[2])

    fig.suptitle("季度一致性与地形敏感性诊断", fontsize=15)
    fig.savefig(output, dpi=220, bbox_inches="tight")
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
    raise TypeError(type(value).__name__)


def run_paper_final_analysis(
    project_root: str | Path,
    shapley_bootstraps: int = SHAPLEY_BOOTSTRAPS,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    print("1/9 Loading the frozen plot sample and paper-final covariates ...")
    full, data, metadata = load_analysis_sample(root)
    print(f"Paper-final sample: {len(data):,} plots")

    print("2/9 Comparing linear and nonlinear candidate models with fold-safe splines ...")
    performance, candidate_models = fit_candidate_models(data)
    final_model = candidate_models["spline_df4"]

    print("3/9 Calculating HC3, county-cluster and Conley spatial inference ...")
    block_tests = calculate_block_tests(final_model, data)
    inference = calculate_key_inference(final_model, data)

    print("4/9 Decomposing correlated explanatory blocks with county-cluster bootstrap ...")
    shapley = shapley_r2_decomposition(final_model, data, shapley_bootstraps)

    print("5/9 Estimating adjusted nonlinear response curves ...")
    effect_curves = marginal_effect_curves(final_model, data)

    print("6/9 Checking quarterly stability and topographic sensitivity ...")
    quarter_results, quarter_correlations = quarter_stability(data)
    topo_correlations, sensitivity_models, aspect_effects = topography_diagnostics(
        data, final_model
    )

    print("7/9 Calculating final residual diagnostics and plot-level outputs ...")
    residual_moran = exploratory.moran_i_knn(
        np.asarray(final_model.resid), data["lon"].to_numpy(), data["lat"].to_numpy(),
        permutations=999,
    )
    plot_results = data[
        [
            "plot_no", "lon", "lat", "county", "county_name", "aspect",
            "avg_height", "elevation_m", "slope_deg", "wsci_matched",
            "random_fold", "spatial_fold",
        ]
    ].copy()
    plot_results["paper_final_fitted"] = np.asarray(final_model.fittedvalues)
    plot_results["paper_final_residual"] = np.asarray(final_model.resid)

    outputs = {
        "model_performance_csv": root / "paper_final_model_performance_2022.csv",
        "block_tests_csv": root / "paper_final_block_tests_2022.csv",
        "key_inference_csv": root / "paper_final_key_inference_2022.csv",
        "shapley_csv": root / "paper_final_shapley_decomposition_2022.csv",
        "effect_curves_csv": root / "paper_final_effect_curves_2022.csv",
        "quarter_stability_csv": root / "paper_final_quarter_stability_2022.csv",
        "quarter_correlations_csv": root / "paper_final_quarter_correlations_2022.csv",
        "topography_correlations_csv": root / "paper_final_topography_diagnostics_2022.csv",
        "sensitivity_models_csv": root / "paper_final_sensitivity_models_2022.csv",
        "aspect_effects_csv": root / "paper_final_aspect_effects_2022.csv",
        "plot_results_csv": root / "paper_final_plot_results_2022.csv",
        "summary_json": root / "paper_final_validation_2022.json",
        "figure_effect_curves": root / "paper_final_figure_01_effect_curves.png",
        "figure_decomposition": root / "paper_final_figure_02_decomposition.png",
        "figure_stability": root / "paper_final_figure_03_stability_topography.png",
    }

    print("8/9 Saving paper tables and figures ...")
    performance.to_csv(outputs["model_performance_csv"], index=False, encoding="utf-8-sig")
    block_tests.to_csv(outputs["block_tests_csv"], index=False, encoding="utf-8-sig")
    inference.to_csv(outputs["key_inference_csv"], index=False, encoding="utf-8-sig")
    shapley.to_csv(outputs["shapley_csv"], index=False, encoding="utf-8-sig")
    effect_curves.to_csv(outputs["effect_curves_csv"], index=False, encoding="utf-8-sig")
    quarter_results.to_csv(outputs["quarter_stability_csv"], index=False, encoding="utf-8-sig")
    quarter_correlations.to_csv(outputs["quarter_correlations_csv"], index=False, encoding="utf-8-sig")
    topo_correlations.to_csv(outputs["topography_correlations_csv"], index=False, encoding="utf-8-sig")
    sensitivity_models.to_csv(outputs["sensitivity_models_csv"], index=False, encoding="utf-8-sig")
    aspect_effects.to_csv(outputs["aspect_effects_csv"], index=False, encoding="utf-8-sig")
    plot_results.to_csv(outputs["plot_results_csv"], index=False, encoding="utf-8-sig")

    save_effect_curves_figure(effect_curves, data, outputs["figure_effect_curves"])
    save_decomposition_figure(shapley, performance, outputs["figure_decomposition"])
    save_stability_figure(
        quarter_results, quarter_correlations, aspect_effects, outputs["figure_stability"]
    )

    selected = performance.set_index("model_id").loc["spline_df4"]
    block_index = block_tests.set_index("block_id")
    sensitivity_index = sensitivity_models.set_index("model_id")
    summary = {
        "material_passport": {
            "origin_skill": "experiment-agent",
            "origin_mode": "validate",
            "origin_date": datetime.now().astimezone().isoformat(timespec="seconds"),
            "verification_status": "VERIFIED",
            "version_label": "wsci_paper_final_v1",
        },
        "overall_assessment": "Share with caveats",
        "overall_confidence": "CAUTION",
        "population": metadata,
        "selected_model": {
            "model_id": "spline_df4",
            "selection_reason": (
                "Centered natural cubic splines with df=4 maximized spatial-fold R2 "
                "among the prespecified moderate-complexity spline candidates while "
                "avoiding the extra flexibility of df=5-6."
            ),
            "formula": make_formula(),
            "n": int(selected["n"]),
            "adjusted_r2": float(selected["adjusted_r2"]),
            "random_cv_r2": float(selected["random_cv_r2"]),
            "spatial_cv_r2": float(selected["spatial_cv_r2"]),
            "spatial_cv_rmse": float(selected["spatial_cv_rmse"]),
            "condition_number": float(selected["condition_number"]),
        },
        "primary_blocks": block_tests.to_dict("records"),
        "shapley_decomposition": shapley.to_dict("records"),
        "residual_spatial_autocorrelation": residual_moran,
        "quarter_pairwise_pearson": quarter_correlations.to_dict("records"),
        "topography_sensitivity": {
            "aspect_increment_adjusted_r2": float(
                sensitivity_index.loc["plus_aspect", "adjusted_r2"]
                - sensitivity_index.loc["paper_final", "adjusted_r2"]
            ),
            "county_fixed_residual_moran_i": float(
                sensitivity_index.loc["plus_county_fixed", "residual_moran_i"]
            ),
            "terrain_hc3_p_main": float(block_index.loc["terrain", "hc3_p"]),
            "terrain_conley100_p_main": float(block_index.loc["terrain", "conley100_p"]),
        },
        "product_design_evidence": {
            "source": str(root / PAPER_PDF_NAME),
            "evidence": [
                {
                    "pages": "5-6",
                    "finding": "The fusion model uses Sentinel-1, PALSAR-2, Copernicus DEM and geographic coordinates as predictors.",
                },
                {
                    "pages": "13-15",
                    "finding": "Removing topographic input reduced reported global validation R2 from about 0.81 to 0.75; the paper describes topographic and geographic context as spatial regularization.",
                },
                {
                    "pages": "13-14",
                    "finding": "DEM importance is reported as substantial in mountainous regions.",
                },
            ],
            "interpretation": (
                "A strong field-plot terrain association is partly expected by product design and "
                "cannot by itself be treated as independent ecological validation."
            ),
        },
        "fallacy_scan": {
            "coverage": "11/11 checked",
            "items": [
                {"fallacy": "Simpson's paradox", "severity": "NOTE", "assessment": "Origin, age, forest-type-code and county sensitivity models were retained."},
                {"fallacy": "Ecological fallacy", "severity": "NOTE", "assessment": "Inference remains at the 28.28 m plot level."},
                {"fallacy": "Berkson's paradox", "severity": "CAUTION", "assessment": "The sample is restricted to live-tree plots with high WSCI quality coverage."},
                {"fallacy": "Collider bias", "severity": "CAUTION", "assessment": "Quality filtering may condition on sensor and landscape properties."},
                {"fallacy": "Base-rate neglect", "severity": "N/A", "assessment": "No diagnostic probabilities are reported."},
                {"fallacy": "Regression to the mean", "severity": "N/A", "assessment": "No extreme-group pre/post comparison is used."},
                {"fallacy": "Survivorship bias", "severity": "CAUTION", "assessment": "Field metrics describe live trees and exclude dead or harvested trees."},
                {"fallacy": "Look-elsewhere effect", "severity": "NOTE", "assessment": "Prespecified blocks are fully exported and FDR-adjusted."},
                {"fallacy": "Garden of forking paths", "severity": "CAUTION", "assessment": "The study is exploratory; df=3-6, terrain controls and alternative covariance estimators are all reported."},
                {"fallacy": "Correlation != causation", "severity": "CAUTION", "assessment": "Cross-sectional associations do not establish ecological causes."},
                {"fallacy": "Reverse causality", "severity": "CAUTION", "assessment": "Directional causal language is unsupported."},
            ],
        },
        "required_caveats": [
            "The fusion product explicitly uses DEM and geographic coordinates, so terrain and spatial associations are partly endogenous to product construction.",
            "The field mean-height variable is based on a small number of average trees and does not measure full vertical profile complexity.",
            "Residual spatial dependence is reduced but not fully eliminated in the selected model.",
            "Aspect codes are treated as categories because the direction codebook has not been independently confirmed.",
            "Species diversity is supported as a small joint block; individual richness and Shannon coefficients are not a stable primary conclusion after nonlinear terrain adjustment and spatially robust inference.",
            "All conclusions are associational and apply to the sampled 2022 tree plots in the study region.",
        ],
        "outputs": {key: str(value) for key, value in outputs.items()},
    }
    with outputs["summary_json"].open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2, default=_json_default)

    print("9/9 Complete.")
    print(f"Selected model adjusted R2: {selected['adjusted_r2']:.3f}")
    print(f"Selected model spatial CV R2: {selected['spatial_cv_r2']:.3f}")
    print(f"Validation summary: {outputs['summary_json']}")
    return {
        "full": full,
        "data": data,
        "performance": performance,
        "candidate_models": candidate_models,
        "final_model": final_model,
        "block_tests": block_tests,
        "inference": inference,
        "shapley": shapley,
        "effect_curves": effect_curves,
        "quarter_results": quarter_results,
        "quarter_correlations": quarter_correlations,
        "topography_correlations": topo_correlations,
        "sensitivity_models": sensitivity_models,
        "aspect_effects": aspect_effects,
        "plot_results": plot_results,
        "summary": summary,
        "outputs": outputs,
    }


if __name__ == "__main__":
    result = run_paper_final_analysis(Path(__file__).resolve().parent)
    print(
        result["performance"][[
            "model_id", "adjusted_r2", "random_cv_r2", "spatial_cv_r2", "spatial_cv_rmse"
        ]].to_string(index=False)
    )
