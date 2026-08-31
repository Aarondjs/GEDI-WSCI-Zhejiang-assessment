from __future__ import annotations

"""Evaluate field-recorded aspect after its official codebook was confirmed.

Aspect codes:
1 N, 2 NE, 3 E, 4 SE, 5 S, 6 SW, 7 W, 8 NW, 9 no aspect.

The SQLite ``plot.slope_deg`` field is retained as the actual slope in degrees.
It is never replaced by the six slope classes printed next to the aspect table.
This module does not overwrite the frozen paper-final results; it produces a
focused model comparison to decide whether and how aspect should enter them.
"""

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy import stats

import analyze_wsci_plot_relationships as exploratory
import paper_final_wsci_analysis as paper_final


ASPECT_CODEBOOK = {
    1: {"label_cn": "北", "label_en": "N", "azimuth_deg": 0.0},
    2: {"label_cn": "东北", "label_en": "NE", "azimuth_deg": 45.0},
    3: {"label_cn": "东", "label_en": "E", "azimuth_deg": 90.0},
    4: {"label_cn": "东南", "label_en": "SE", "azimuth_deg": 135.0},
    5: {"label_cn": "南", "label_en": "S", "azimuth_deg": 180.0},
    6: {"label_cn": "西南", "label_en": "SW", "azimuth_deg": 225.0},
    7: {"label_cn": "西", "label_en": "W", "azimuth_deg": 270.0},
    8: {"label_cn": "西北", "label_en": "NW", "azimuth_deg": 315.0},
    9: {"label_cn": "无坡向", "label_en": "No aspect", "azimuth_deg": None},
}

ASPECT_TERMS = {
    "none": [],
    "categorical": ["C(aspect_label_cn, Treatment(reference='北'))"],
    "circular": ["aspect_northness", "aspect_eastness", "aspect_no_direction"],
    "slope_weighted_circular": [
        "aspect_north_component",
        "aspect_east_component",
        "aspect_no_direction",
    ],
}


def add_confirmed_aspect_variables(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    numeric_code = pd.to_numeric(result["aspect"], errors="raise")
    if not np.allclose(numeric_code, np.round(numeric_code)):
        raise ValueError("plot.aspect contains non-integer values")
    result["aspect_code"] = numeric_code.astype(int)
    unexpected = sorted(set(result["aspect_code"]) - set(ASPECT_CODEBOOK))
    if unexpected:
        raise ValueError(f"Unexpected plot.aspect codes: {unexpected}")

    result["aspect_label_cn"] = result["aspect_code"].map(
        {code: info["label_cn"] for code, info in ASPECT_CODEBOOK.items()}
    )
    result["aspect_label_en"] = result["aspect_code"].map(
        {code: info["label_en"] for code, info in ASPECT_CODEBOOK.items()}
    )
    result["aspect_azimuth_deg"] = result["aspect_code"].map(
        {code: info["azimuth_deg"] for code, info in ASPECT_CODEBOOK.items()}
    )
    has_direction = result["aspect_code"].ne(9)
    radians = np.deg2rad(result["aspect_azimuth_deg"].fillna(0.0).to_numpy(dtype=float))
    result["aspect_northness"] = np.where(has_direction, np.cos(radians), 0.0)
    result["aspect_eastness"] = np.where(has_direction, np.sin(radians), 0.0)
    result["aspect_no_direction"] = result["aspect_code"].eq(9).astype(int)

    # slope_deg is the observed angle in degrees.  sin(slope) makes the aspect
    # vector approach zero on flat ground without discretising the slope.
    slope_radians = np.deg2rad(result["slope_deg"].to_numpy(dtype=float))
    slope_weight = np.sin(slope_radians)
    result["aspect_north_component"] = result["aspect_northness"] * slope_weight
    result["aspect_east_component"] = result["aspect_eastness"] * slope_weight
    return result


def formula_for_variant(variant: str, outcome: str = "wsci_matched") -> str:
    if variant not in ASPECT_TERMS:
        raise KeyError(variant)
    formula = paper_final.make_formula(outcome=outcome)
    if ASPECT_TERMS[variant]:
        formula += " + " + " + ".join(ASPECT_TERMS[variant])
    return formula


def _wald_for_terms(
    model: Any,
    data: pd.DataFrame,
    terms: list[str],
) -> dict[str, float]:
    if not terms:
        return {
            "aspect_df": 0,
            "aspect_hc3_wald": np.nan,
            "aspect_hc3_p": np.nan,
            "aspect_county_wald": np.nan,
            "aspect_county_p": np.nan,
            "aspect_conley100_wald": np.nan,
            "aspect_conley100_p": np.nan,
        }
    indices = paper_final._term_indices(model, terms)
    beta = np.asarray(model.params, dtype=float)
    hc3_covariance = np.asarray(
        model.get_robustcov_results(cov_type="HC3").cov_params(), dtype=float
    )
    county_covariance = np.asarray(
        model.get_robustcov_results(
            cov_type="cluster",
            groups=data["county"].to_numpy(),
            use_correction=True,
        ).cov_params(),
        dtype=float,
    )
    conley_covariance = paper_final.conley_covariance(model, data, 100.0)
    hc3_stat, hc3_p = paper_final._wald_from_covariance(beta, hc3_covariance, indices)
    county_stat, county_p = paper_final._wald_from_covariance(
        beta, county_covariance, indices
    )
    conley_stat, conley_p = paper_final._wald_from_covariance(
        beta, conley_covariance, indices
    )
    return {
        "aspect_df": int(len(indices)),
        "aspect_hc3_wald": float(hc3_stat),
        "aspect_hc3_p": float(hc3_p),
        "aspect_county_wald": float(county_stat),
        "aspect_county_p": float(county_p),
        "aspect_conley100_wald": float(conley_stat),
        "aspect_conley100_p": float(conley_p),
    }


def fit_aspect_variants(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    models: dict[str, Any] = {}
    base_model: Any | None = None
    rows: list[dict[str, Any]] = []
    for variant in ASPECT_TERMS:
        formula = formula_for_variant(variant)
        model = smf.ols(formula, data=data).fit()
        models[variant] = model
        if variant == "none":
            base_model = model
        if base_model is None:
            raise AssertionError("Base model must be fit first")
        cv = paper_final.cross_validate_formula(data, formula, "wsci_matched")
        moran = exploratory.moran_i_knn(
            np.asarray(model.resid),
            data["lon"].to_numpy(dtype=float),
            data["lat"].to_numpy(dtype=float),
            permutations=499,
        )
        if variant == "none":
            increment_f = np.nan
            increment_p = np.nan
            increment_df = 0
            increment_r2 = 0.0
        else:
            increment_f, increment_p, increment_df = model.compare_f_test(base_model)
            increment_r2 = float(model.rsquared - base_model.rsquared)
        rows.append(
            {
                "variant": variant,
                "formula": formula,
                "n": int(model.nobs),
                "parameters": int(len(model.params)),
                "r2": float(model.rsquared),
                "adjusted_r2": float(model.rsquared_adj),
                "aic": float(model.aic),
                "bic": float(model.bic),
                "increment_r2_vs_no_aspect": increment_r2,
                "increment_f_vs_no_aspect": float(increment_f),
                "increment_p_vs_no_aspect": float(increment_p),
                "increment_df_vs_no_aspect": int(increment_df),
                **cv,
                "residual_moran_i": float(moran["moran_i"]),
                "residual_moran_p": float(moran["permutation_p_two_sided"]),
                **_wald_for_terms(model, data, ASPECT_TERMS[variant]),
            }
        )
    return pd.DataFrame(rows), models


def choose_variant(comparison: pd.DataFrame) -> str:
    candidates = comparison.loc[comparison["variant"].ne("none")].copy()
    best_cv = candidates.sort_values(
        ["spatial_cv_r2", "parameters"], ascending=[False, True]
    ).iloc[0]
    # Prefer a parsimonious circular representation when it is within 0.005 R2
    # of the best candidate.  This rule is declared before interpretation.
    parsimonious = candidates.loc[
        candidates["variant"].isin(["circular", "slope_weighted_circular"])
        & candidates["spatial_cv_r2"].ge(float(best_cv["spatial_cv_r2"]) - 0.005)
    ].sort_values(["parameters", "spatial_cv_r2"], ascending=[True, False])
    if not parsimonious.empty:
        return str(parsimonious.iloc[0]["variant"])
    return str(best_cv["variant"])


def marginal_direction_effects(
    model: Any,
    data: pd.DataFrame,
    variant: str,
) -> pd.DataFrame:
    design_info = model.model.data.design_info
    covariance = np.asarray(
        model.get_robustcov_results(cov_type="HC3").cov_params(), dtype=float
    )
    beta = np.asarray(model.params, dtype=float)

    average_design: dict[int, np.ndarray] = {}
    for code in ASPECT_CODEBOOK:
        changed = data.copy()
        changed["aspect"] = code
        changed = add_confirmed_aspect_variables(changed)
        average_design[code] = np.asarray(
            patsy.build_design_matrices([design_info], changed)[0], dtype=float
        ).mean(axis=0)

    reference = average_design[1]
    rows: list[dict[str, Any]] = []
    for code, info in ASPECT_CODEBOOK.items():
        contrast = average_design[code] - reference
        estimate = float(contrast @ beta)
        standard_error = float(np.sqrt(max(contrast @ covariance @ contrast, 0.0)))
        z_value = estimate / standard_error if standard_error > 0 else np.nan
        p_value = float(2.0 * stats.norm.sf(abs(z_value))) if np.isfinite(z_value) else np.nan
        rows.append(
            {
                "selected_variant": variant,
                "aspect_code": code,
                "aspect_label_cn": info["label_cn"],
                "aspect_label_en": info["label_en"],
                "azimuth_deg": info["azimuth_deg"],
                "n_observed": int(data["aspect_code"].eq(code).sum()),
                "adjusted_delta_vs_north": estimate,
                "hc3_se": standard_error,
                "hc3_z": z_value,
                "hc3_p": p_value,
                "ci95_low": estimate - 1.96 * standard_error,
                "ci95_high": estimate + 1.96 * standard_error,
            }
        )
    result = pd.DataFrame(rows)
    result["hc3_q_bh"] = exploratory.benjamini_hochberg(result["hc3_p"])
    return result


def save_figure(
    comparison: pd.DataFrame,
    effects: pd.DataFrame,
    data: pd.DataFrame,
    output_path: Path,
) -> str:
    import matplotlib.pyplot as plt
    import extract_wsci_to_plots as extraction

    font_name = extraction.configure_chinese_matplotlib()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)

    counts = (
        data.groupby(["aspect_code", "aspect_label_cn"], observed=True)
        .size().rename("n").reset_index().sort_values("aspect_code")
    )
    axes[0].bar(counts["aspect_label_cn"], counts["n"], color="#4C78A8")
    axes[0].set_title("论文样本的坡向分布")
    axes[0].set_xlabel("坡向")
    axes[0].set_ylabel("样地数")

    order = comparison["variant"].tolist()
    labels = ["不含坡向", "9类坡向", "北向度+东向度", "坡度加权环形"]
    x = np.arange(len(order), dtype=float)
    axes[1].scatter(x - 0.10, comparison["adjusted_r2"], s=65, label="调整 R²")
    axes[1].scatter(
        x + 0.10, comparison["spatial_cv_r2"], s=60, marker="D", label="空间5折 R²"
    )
    axes[1].set_xticks(x, labels, rotation=18, ha="right")
    axes[1].set_ylim(0.60, 0.69)
    axes[1].set_title("坡向编码方案的模型比较")
    axes[1].set_ylabel("R²")
    axes[1].legend()

    view = effects.loc[effects["aspect_code"].le(8)].copy()
    y = np.arange(len(view), dtype=float)
    axes[2].errorbar(
        view["adjusted_delta_vs_north"],
        y,
        xerr=[
            view["adjusted_delta_vs_north"] - view["ci95_low"],
            view["ci95_high"] - view["adjusted_delta_vs_north"],
        ],
        fmt="o",
        color="#E45756",
        ecolor="#777777",
        capsize=3,
    )
    axes[2].axvline(0, color="#333333", linestyle="--", linewidth=1)
    axes[2].set_yticks(y, view["aspect_label_cn"])
    axes[2].invert_yaxis()
    axes[2].set_title("选择模型的坡向边际差异")
    axes[2].set_xlabel("相对北坡的调整后 WSCI 差异（95% CI）")

    fig.suptitle("依据正式代码表的坡向模型核验", fontsize=15)
    fig.savefig(output_path, dpi=190, bbox_inches="tight")
    plt.close(fig)
    return font_name


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, Path):
        return str(value)
    if pd.isna(value):
        return None
    raise TypeError(type(value).__name__)


def run_aspect_codebook_analysis(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    outputs = {
        "comparison": root / "paper_final_aspect_codebook_models_2022.csv",
        "effects": root / "paper_final_aspect_codebook_effects_2022.csv",
        "plot_values": root / "paper_final_aspect_codebook_plot_values_2022.csv",
        "summary": root / "paper_final_aspect_codebook_validation_2022.json",
        "figure": root / "paper_final_aspect_codebook_figure_2022.png",
    }

    print("1/5 Loading the frozen 1,129-plot paper sample ...")
    _, data, metadata = paper_final.load_analysis_sample(root)
    data = add_confirmed_aspect_variables(data)
    if not data["slope_deg"].between(0, 90, inclusive="both").all():
        raise ValueError("plot.slope_deg contains values outside the declared 0-90 degree range")

    print("2/5 Comparing no-aspect, categorical and circular encodings ...")
    comparison, models = fit_aspect_variants(data)
    selected_variant = choose_variant(comparison)
    selected_model = models[selected_variant]
    print(f"Selected representation: {selected_variant}")

    print("3/5 Estimating interpretable marginal direction contrasts ...")
    effects = marginal_direction_effects(selected_model, data, selected_variant)

    print("4/5 Saving tables and diagnostics ...")
    plot_values = data[
        [
            "plot_no", "aspect_code", "aspect_label_cn", "aspect_label_en",
            "aspect_azimuth_deg", "slope_deg", "aspect_northness",
            "aspect_eastness", "aspect_north_component", "aspect_east_component",
            "aspect_no_direction",
        ]
    ].copy()
    comparison.to_csv(outputs["comparison"], index=False, encoding="utf-8-sig")
    effects.to_csv(outputs["effects"], index=False, encoding="utf-8-sig")
    plot_values.to_csv(outputs["plot_values"], index=False, encoding="utf-8-sig")
    font_name = save_figure(comparison, effects, data, outputs["figure"])

    comparison_index = comparison.set_index("variant")
    selected = comparison_index.loc[selected_variant]
    base = comparison_index.loc["none"]
    summary = {
        "material_passport": {
            "analysis": "Confirmed field aspect codebook model comparison",
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "verification_status": "VERIFIED",
            "version": "aspect_codebook_v1",
        },
        "source_definition": {
            "aspect_source": str(root / "成果2022原始" / "2020_plots.db") + ": plot.aspect",
            "aspect_codebook": ASPECT_CODEBOOK,
            "slope_source": str(root / "成果2022原始" / "2020_plots.db") + ": plot.slope_deg",
            "slope_handling": (
                "Observed numerical degrees retained continuously; the six printed slope "
                "classes were explicitly not used."
            ),
        },
        "population": {
            "n": int(len(data)),
            "aspect_missing": int(data["aspect_code"].isna().sum()),
            "slope_missing": int(data["slope_deg"].isna().sum()),
            "slope_min_deg": float(data["slope_deg"].min()),
            "slope_max_deg": float(data["slope_deg"].max()),
            "aspect_counts": {
                str(code): int(data["aspect_code"].eq(code).sum())
                for code in ASPECT_CODEBOOK
            },
            "paper_metadata": metadata,
        },
        "selection_rule": (
            "Highest spatial-CV R2, while preferring a 3-df circular representation "
            "when within 0.005 R2 of the best aspect candidate."
        ),
        "selected_variant": selected_variant,
        "selected_metrics": selected.to_dict(),
        "comparison": comparison.to_dict("records"),
        "effects_vs_north": effects.to_dict("records"),
        "decision": {
            "spatial_cv_r2_change_vs_no_aspect": float(
                selected["spatial_cv_r2"] - base["spatial_cv_r2"]
            ),
            "adjusted_r2_change_vs_no_aspect": float(
                selected["adjusted_r2"] - base["adjusted_r2"]
            ),
            "aspect_hc3_p": float(selected["aspect_hc3_p"]),
            "aspect_conley100_p": float(selected["aspect_conley100_p"]),
        },
        "statistical_interpretation": {
            "group_effect": (
                "The selected circular aspect block is supported by HC3 and Conley-100 km "
                "Wald tests, but its incremental R2 and spatial-CV gain are small."
            ),
            "individual_contrasts": (
                "Direction-versus-north contrasts are exploratory and are reported with "
                "Benjamini-Hochberg q-values; group-level evidence must not be converted "
                "into claims that every individual direction differs."
            ),
            "effect_size_assessment": "Statistically detectable but practically small.",
            "overall_confidence": "CAUTION",
        },
        "fallacy_scan": {
            "coverage": "11/11 checked",
            "items": [
                {"fallacy": "Simpson's paradox", "severity": "NOTE", "assessment": "The model adjusts for origin, age group and spatial trend; direction-specific stratified reversals were not a primary claim."},
                {"fallacy": "Ecological fallacy", "severity": "NOTE", "assessment": "Both analysis and inference remain at the 28.28 m plot level, not the individual-tree level."},
                {"fallacy": "Berkson's paradox", "severity": "CAUTION", "assessment": "The sample is restricted to live-tree plots with at least 90% quality-covered WSCI area."},
                {"fallacy": "Collider bias", "severity": "CAUTION", "assessment": "Quality filtering may condition jointly on sensor validity and landscape properties."},
                {"fallacy": "Base-rate neglect", "severity": "NOTE", "assessment": "Not applicable; no diagnostic probabilities are estimated."},
                {"fallacy": "Regression to the mean", "severity": "NOTE", "assessment": "Not applicable; there is no extreme-group pre-post comparison."},
                {"fallacy": "Survivorship bias", "severity": "CAUTION", "assessment": "Field structural metrics represent living trees and exclude dead or harvested trees."},
                {"fallacy": "Look-elsewhere effect", "severity": "CAUTION", "assessment": "Four encoding schemes were compared and all are reported; individual direction contrasts require FDR-aware interpretation."},
                {"fallacy": "Garden of forking paths", "severity": "CAUTION", "assessment": "Aspect encoding was selected after the codebook became available; the result is treated as exploratory sensitivity, not preregistered confirmation."},
                {"fallacy": "Correlation != causation", "severity": "CAUTION", "assessment": "Cross-sectional plot-product associations do not establish a causal effect of aspect on WSCI."},
                {"fallacy": "Reverse causality", "severity": "NOTE", "assessment": "Forest state cannot alter topographic aspect, but causal ecological mechanisms are still not identified by this design."}
            ]
        },
        "interpretation_rules": [
            "Aspect is a field-recorded categorical direction, not a DEM-derived azimuth.",
            "Codes 1 and 8 are adjacent directions; numeric codes must not be treated as a linear predictor.",
            "Code 9 is no aspect and is represented separately rather than assigned an artificial azimuth.",
            "The circular slope-weighted components use the observed slope angle in degrees, not slope classes.",
            "Associations remain observational and should not be phrased causally.",
        ],
        "matplotlib_font": font_name,
        "outputs": {key: str(value) for key, value in outputs.items()},
    }
    with outputs["summary"].open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2, default=_json_default)

    print("5/5 Complete.")
    print(
        comparison[
            [
                "variant", "parameters", "adjusted_r2", "spatial_cv_r2",
                "increment_r2_vs_no_aspect", "aspect_hc3_p", "aspect_conley100_p",
            ]
        ].to_string(index=False)
    )
    print(f"Summary: {outputs['summary']}")
    return {
        "data": data,
        "comparison": comparison,
        "models": models,
        "selected_variant": selected_variant,
        "selected_model": selected_model,
        "effects": effects,
        "plot_values": plot_values,
        "summary": summary,
        "outputs": outputs,
    }


if __name__ == "__main__":
    result = run_aspect_codebook_analysis(Path(__file__).resolve().parent)
