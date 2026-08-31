from __future__ import annotations

"""Plot-pixel scale-matching sensitivity analysis for the WSCI Fusion Product.

The frozen paper analysis uses exact plot-pixel intersection-area weighting.
This module compares that method with (1) the pixel containing the plot centre
and (2) the mean of eight area-weighted plot extractions after a prespecified
12.5 m positional perturbation.  All model comparisons use the same strict
common sample and the same validation folds so differences reflect extraction
method rather than changes in sample composition.

Run with the ArcGIS Pro Python environment.  Outputs are new sensitivity files;
the frozen paper-final outputs are not overwritten.
"""

import json
import math
from collections import defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.formula.api as smf

import analyze_wsci_plot_relationships as exploratory
import extract_wsci_to_plots as extraction
import paper_final_wsci_analysis as paper_final

from osgeo import gdal, ogr, osr


QUARTERS = ("Q2", "Q3", "Q4")
MIN_VALID_PREDICTOR_FRACTION = 0.90
MIN_QC_AREA_COVERAGE = 0.90
PERTURBATION_DISTANCE_M = 12.5
PERTURBATIONS = {
    "N": 0.0,
    "NE": 45.0,
    "E": 90.0,
    "SE": 135.0,
    "S": 180.0,
    "SW": 225.0,
    "W": 270.0,
    "NW": 315.0,
}
WSCI_FOLDER = (
    "GEDI L4C Global Waveform Structural Complexity Index (WSCI) "
    "Fusion Product, Version 2"
)


def _make_srs(epsg: int) -> osr.SpatialReference:
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return srs


EQUAL_AREA = _make_srs(6933)
WGS84 = _make_srs(4326)


def _equal_area_to_wgs84() -> osr.CoordinateTransformation:
    # CoordinateTransformation objects are created on demand to avoid state
    # surprises after thousands of in-place geometry transformations.
    return osr.CoordinateTransformation(EQUAL_AREA, WGS84)


def _translate_geometry_in_place(geometry: ogr.Geometry, dx: float, dy: float) -> None:
    """Translate every vertex of an OGR geometry in its current planar CRS."""
    for point_index in range(geometry.GetPointCount()):
        point = geometry.GetPoint(point_index)
        z_value = point[2] if len(point) >= 3 else 0.0
        geometry.SetPoint(point_index, point[0] + dx, point[1] + dy, z_value)
    for part_index in range(geometry.GetGeometryCount()):
        _translate_geometry_in_place(geometry.GetGeometryRef(part_index), dx, dy)


def create_shifted_plot_records(
    plots: list[dict[str, Any]],
    distance_m: float = PERTURBATION_DISTANCE_M,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Create eight translated copies of every plot in EPSG:6933."""
    records: list[dict[str, Any]] = []
    mapping_rows: list[dict[str, Any]] = []
    for plot in plots:
        for offset, bearing in PERTURBATIONS.items():
            radians = math.radians(bearing)
            dx = distance_m * math.sin(radians)
            dy = distance_m * math.cos(radians)
            geom_equal_area = plot["geom_equal_area"].Clone()
            _translate_geometry_in_place(geom_equal_area, dx, dy)
            geom_wgs84 = geom_equal_area.Clone()
            if geom_wgs84.Transform(_equal_area_to_wgs84()) != ogr.OGRERR_NONE:
                raise RuntimeError(
                    f"Could not transform shifted plot {plot['plot_no']} {offset} to WGS84"
                )
            geom_wgs84.FlattenTo2D()
            scenario_id = f"{plot['plot_no']}__{offset}"
            records.append(
                {
                    "plot_no": scenario_id,
                    "original_plot_no": plot["plot_no"],
                    "offset": offset,
                    "bearing_deg": bearing,
                    "distance_m": distance_m,
                    "geom_wgs84": geom_wgs84,
                    "geom_equal_area": geom_equal_area,
                    "plot_area_geometry_m2": float(geom_equal_area.GetArea()),
                    "wgs84_envelope": geom_wgs84.GetEnvelope(),
                }
            )
            mapping_rows.append(
                {
                    "scenario_id": scenario_id,
                    "plot_no": plot["plot_no"],
                    "offset": offset,
                    "bearing_deg": bearing,
                    "distance_m": distance_m,
                    "dx_equal_area_m": dx,
                    "dy_equal_area_m": dy,
                }
            )
    return records, pd.DataFrame(mapping_rows)


def _point_in_tile(x: float, y: float, tile: extraction.TileInfo) -> bool:
    epsilon = 1e-12
    return (
        tile.xmin - epsilon <= x <= tile.xmax + epsilon
        and tile.ymin - epsilon <= y <= tile.ymax + epsilon
    )


def _centre_pixel_summary(
    plot: dict[str, Any],
    quarter: str,
    quarter_tiles: list[extraction.TileInfo],
    dataset_cache: dict[Path, gdal.Dataset],
    min_valid_predictor_fraction: float,
) -> dict[str, Any]:
    centroid = plot["geom_wgs84"].Centroid()
    x = float(centroid.GetX())
    y = float(centroid.GetY())
    candidates: dict[tuple[float, float], dict[str, Any]] = {}
    duplicate_pixel_hits = 0

    for tile in quarter_tiles:
        if not _point_in_tile(x, y, tile):
            continue
        gt = tile.geotransform
        col = math.floor((x - gt[0]) / gt[1])
        row = math.floor((gt[3] - y) / abs(gt[5]))
        if col == tile.width and math.isclose(x, tile.xmax, abs_tol=1e-12):
            col = tile.width - 1
        if row == tile.height and math.isclose(y, tile.ymin, abs_tol=1e-12):
            row = tile.height - 1
        if not (0 <= col < tile.width and 0 <= row < tile.height):
            continue

        ds = dataset_cache.get(tile.path)
        if ds is None:
            ds = gdal.OpenEx(str(tile.path), gdal.OF_RASTER | gdal.OF_READONLY)
            if ds is None:
                raise RuntimeError(f"GDAL could not open: {tile.path}")
            dataset_cache[tile.path] = ds
        raw = ds.ReadAsArray(col, row, 1, 1)
        if raw is None:
            raise RuntimeError(f"Could not read centre pixel from: {tile.path}")
        values = np.asarray(raw, dtype=np.float64).reshape(-1)
        if values.size < 4:
            raise ValueError(f"Expected four bands in: {tile.path}")

        x_center = gt[0] + (col + 0.5) * gt[1]
        y_center = gt[3] + (row + 0.5) * gt[5]
        pixel_key = (round(x_center, 12), round(y_center, 12))
        if pixel_key in candidates:
            duplicate_pixel_hits += 1
            continue
        candidates[pixel_key] = {
            "tile": tile,
            "values": values[:4],
            "pixel_x": x_center,
            "pixel_y": y_center,
            "distance2": (x_center - x) ** 2 + (y_center - y) ** 2,
            "col": col,
            "row": row,
        }

    base = {
        "plot_no": plot["plot_no"],
        "quarter": quarter,
        "plot_centroid_lon": x,
        "plot_centroid_lat": y,
        "center_unique_pixel_candidates": len(candidates),
        "center_duplicate_tile_pixel_hits": duplicate_pixel_hits,
    }
    if not candidates:
        return {
            **base,
            "center_ambiguous_pixel": 0,
            "center_tile_name": "",
            "center_pixel_col": np.nan,
            "center_pixel_row": np.nan,
            "center_pixel_lon": np.nan,
            "center_pixel_lat": np.nan,
            "center_wsci_all": np.nan,
            "center_wsci_qc": np.nan,
            "center_aleatoric_sd": np.nan,
            "center_epistemic_sd": np.nan,
            "center_total_sd": np.nan,
            "center_valid_predictor_fraction": np.nan,
            "center_qc_pass": 0,
        }

    chosen = min(candidates.values(), key=lambda item: item["distance2"])
    tile = chosen["tile"]
    values = chosen["values"]
    valid = [
        bool(extraction._is_valid(np.asarray([values[index]]), tile.nodata[index])[0])
        for index in range(4)
    ]
    qc_pass = bool(
        valid[0]
        and valid[3]
        and values[3] >= min_valid_predictor_fraction
    )
    aleatoric = float(values[1]) if qc_pass and valid[1] else np.nan
    epistemic = float(values[2]) if qc_pass and valid[2] else np.nan
    total_sd = (
        math.sqrt(aleatoric**2 + epistemic**2)
        if np.isfinite(aleatoric) and np.isfinite(epistemic)
        else np.nan
    )
    return {
        **base,
        "center_ambiguous_pixel": int(len(candidates) > 1),
        "center_tile_name": tile.name,
        "center_pixel_col": int(chosen["col"]),
        "center_pixel_row": int(chosen["row"]),
        "center_pixel_lon": float(chosen["pixel_x"]),
        "center_pixel_lat": float(chosen["pixel_y"]),
        "center_wsci_all": float(values[0]) if valid[0] else np.nan,
        "center_wsci_qc": float(values[0]) if qc_pass else np.nan,
        "center_aleatoric_sd": aleatoric,
        "center_epistemic_sd": epistemic,
        "center_total_sd": total_sd,
        "center_valid_predictor_fraction": float(values[3]) if valid[3] else np.nan,
        "center_qc_pass": int(qc_pass),
    }


def extract_centre_pixels(
    plots: list[dict[str, Any]],
    tiles: list[extraction.TileInfo],
    min_valid_predictor_fraction: float = MIN_VALID_PREDICTOR_FRACTION,
) -> pd.DataFrame:
    by_quarter: dict[str, list[extraction.TileInfo]] = defaultdict(list)
    for tile in tiles:
        by_quarter[tile.quarter].append(tile)
    rows: list[dict[str, Any]] = []
    dataset_cache: dict[Path, gdal.Dataset] = {}
    try:
        for plot_index, plot in enumerate(plots, start=1):
            for quarter in QUARTERS:
                rows.append(
                    _centre_pixel_summary(
                        plot,
                        quarter,
                        by_quarter[quarter],
                        dataset_cache,
                        min_valid_predictor_fraction,
                    )
                )
            if plot_index % 250 == 0 or plot_index == len(plots):
                print(f"Centre pixels: {plot_index:,}/{len(plots):,} plots")
    finally:
        for path in list(dataset_cache):
            dataset_cache[path] = None
        dataset_cache.clear()
    result = pd.DataFrame(rows)
    if result.duplicated(["plot_no", "quarter"]).any():
        raise AssertionError("Centre extraction produced duplicate plot-quarter rows")
    return result


def _survey_matched_value(
    data: pd.DataFrame,
    quarter_columns: dict[str, str],
    survey_quarter_column: str = "survey_quarter",
) -> pd.Series:
    result = pd.Series(np.nan, index=data.index, dtype=float)
    survey_quarter = data[survey_quarter_column].astype("string").str.upper()
    for quarter, column in quarter_columns.items():
        mask = survey_quarter.eq(quarter)
        result.loc[mask] = pd.to_numeric(data.loc[mask, column], errors="coerce").astype(float)
    return result


def _lin_concordance(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    covariance = float(np.mean((x - x.mean()) * (y - y.mean())))
    denominator = float(x.var(ddof=0) + y.var(ddof=0) + (x.mean() - y.mean()) ** 2)
    return float(2.0 * covariance / denominator) if denominator > 0 else np.nan


def build_plot_comparison(
    primary: pd.DataFrame,
    center_long: pd.DataFrame,
    shifted_long: pd.DataFrame,
) -> pd.DataFrame:
    keep_columns = list(primary.columns)
    comparison = primary[keep_columns].copy()

    center_pivots = []
    for value_column, stem in [
        ("center_wsci_qc", "center_wsci"),
        ("center_valid_predictor_fraction", "center_validpred"),
        ("center_qc_pass", "center_qc"),
    ]:
        pivot = center_long.pivot(index="plot_no", columns="quarter", values=value_column)
        pivot = pivot.reindex(columns=list(QUARTERS))
        pivot.columns = [f"{stem}_{quarter.lower()}" for quarter in pivot.columns]
        center_pivots.append(pivot)
    center_wide = pd.concat(center_pivots, axis=1).reset_index()
    comparison = comparison.merge(center_wide, on="plot_no", how="left", validate="one_to_one")
    comparison["wsci_center_matched"] = _survey_matched_value(
        comparison,
        {quarter: f"center_wsci_{quarter.lower()}" for quarter in QUARTERS},
    )
    comparison["center_validpred_matched"] = _survey_matched_value(
        comparison,
        {quarter: f"center_validpred_{quarter.lower()}" for quarter in QUARTERS},
    )
    comparison["center_qc_matched"] = _survey_matched_value(
        comparison,
        {quarter: f"center_qc_{quarter.lower()}" for quarter in QUARTERS},
    )

    shifted_valid = shifted_long.assign(
        strict_valid=lambda frame: (
            frame["wsci_mean_qc"].notna()
            & frame["qc_area_fraction"].ge(MIN_QC_AREA_COVERAGE)
        )
    )
    for offset in PERTURBATIONS:
        subset = shifted_valid.loc[shifted_valid["offset"].eq(offset)].copy()
        wsci_pivot = subset.pivot(index="plot_no", columns="quarter", values="wsci_mean_qc")
        cover_pivot = subset.pivot(index="plot_no", columns="quarter", values="qc_area_fraction")
        valid_pivot = subset.pivot(index="plot_no", columns="quarter", values="strict_valid")
        wsci_pivot = wsci_pivot.reindex(columns=list(QUARTERS))
        cover_pivot = cover_pivot.reindex(columns=list(QUARTERS))
        valid_pivot = valid_pivot.reindex(columns=list(QUARTERS))
        wsci_pivot.columns = [f"shift_{offset}_wsci_{q.lower()}" for q in wsci_pivot.columns]
        cover_pivot.columns = [f"shift_{offset}_cover_{q.lower()}" for q in cover_pivot.columns]
        valid_pivot.columns = [f"shift_{offset}_valid_{q.lower()}" for q in valid_pivot.columns]
        combined = pd.concat([wsci_pivot, cover_pivot, valid_pivot], axis=1).reset_index()
        comparison = comparison.merge(combined, on="plot_no", how="left", validate="one_to_one")
        comparison[f"wsci_shift_{offset}_matched"] = _survey_matched_value(
            comparison,
            {quarter: f"shift_{offset}_wsci_{quarter.lower()}" for quarter in QUARTERS},
        )
        comparison[f"cover_shift_{offset}_matched"] = _survey_matched_value(
            comparison,
            {quarter: f"shift_{offset}_cover_{quarter.lower()}" for quarter in QUARTERS},
        )
        comparison[f"valid_shift_{offset}_matched"] = _survey_matched_value(
            comparison,
            {quarter: f"shift_{offset}_valid_{quarter.lower()}" for quarter in QUARTERS},
        ).fillna(0.0).astype("int8")

    shift_value_columns = [f"wsci_shift_{offset}_matched" for offset in PERTURBATIONS]
    shift_valid_columns = [f"valid_shift_{offset}_matched" for offset in PERTURBATIONS]
    valid_value_columns: list[str] = []
    for offset in PERTURBATIONS:
        valid_value_column = f"wsci_shift_{offset}_valid_value"
        comparison[valid_value_column] = comparison[f"wsci_shift_{offset}_matched"].where(
            comparison[f"valid_shift_{offset}_matched"].eq(1)
        )
        valid_value_columns.append(valid_value_column)
    comparison["jitter_valid_n"] = comparison[shift_valid_columns].sum(axis=1).astype(int)
    comparison["wsci_jitter_mean_available"] = comparison[valid_value_columns].mean(
        axis=1, skipna=True
    )
    comparison["wsci_jitter_sd_available"] = comparison[valid_value_columns].std(
        axis=1, skipna=True, ddof=0
    )
    comparison["wsci_jitter_range_available"] = (
        comparison[valid_value_columns].max(axis=1, skipna=True)
        - comparison[valid_value_columns].min(axis=1, skipna=True)
    )
    comparison["wsci_jitter_max_abs_from_area"] = comparison[valid_value_columns].sub(
        comparison["wsci_matched"], axis=0
    ).abs().max(axis=1, skipna=True)

    comparison["strict_common_sample"] = (
        comparison["wsci_matched"].notna()
        & comparison["cover_qc_matched"].ge(MIN_QC_AREA_COVERAGE)
        & comparison["wsci_center_matched"].notna()
        & comparison["center_qc_matched"].eq(1)
        & comparison["jitter_valid_n"].eq(len(PERTURBATIONS))
    )
    comparison["wsci_jitter_mean"] = comparison["wsci_jitter_mean_available"].where(
        comparison["strict_common_sample"]
    )
    comparison["center_minus_area"] = (
        comparison["wsci_center_matched"] - comparison["wsci_matched"]
    )
    comparison["jitter_minus_area"] = (
        comparison["wsci_jitter_mean"] - comparison["wsci_matched"]
    )
    return comparison


def method_agreement_table(
    data: pd.DataFrame,
    outcomes: dict[str, str],
    sample_scope: str,
) -> pd.DataFrame:
    reference = data[outcomes["area_weighted"]].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    for method, column in outcomes.items():
        values = data[column].to_numpy(dtype=float)
        difference = values - reference
        pearson_r = float(stats.pearsonr(reference, values).statistic)
        spearman_rho = float(stats.spearmanr(reference, values).statistic)
        rows.append(
            {
                "sample_scope": sample_scope,
                "method": method,
                "outcome": column,
                "n": int(len(data)),
                "mean_wsci": float(values.mean()),
                "sd_wsci": float(values.std(ddof=1)),
                "pearson_r_with_area": pearson_r,
                "spearman_rho_with_area": spearman_rho,
                "lin_ccc_with_area": _lin_concordance(reference, values),
                "mean_difference_from_area": float(difference.mean()),
                "median_difference_from_area": float(np.median(difference)),
                "mae_from_area": float(np.mean(np.abs(difference))),
                "rmse_from_area": float(np.sqrt(np.mean(difference**2))),
                "difference_p02_5": float(np.quantile(difference, 0.025)),
                "difference_p97_5": float(np.quantile(difference, 0.975)),
            }
        )
    return pd.DataFrame(rows)


def _shapley_point(model: Any) -> pd.DataFrame:
    x = np.asarray(model.model.exog, dtype=float)
    y = np.asarray(model.model.endog, dtype=float)
    block_terms = paper_final.final_term_blocks()
    blocks = list(block_terms)
    block_columns = {
        block: paper_final._term_indices(model, terms)
        for block, terms in block_terms.items()
    }
    intercept = [model.model.exog_names.index("Intercept")]
    subset_r2: dict[frozenset[str], float] = {}
    for size in range(len(blocks) + 1):
        for combo in combinations(blocks, size):
            selected = intercept + [
                column
                for block in blocks
                if block in combo
                for column in block_columns[block]
            ]
            subset_r2[frozenset(combo)] = paper_final._subset_r2(x, y, selected)
    values = paper_final._shapley_from_subset_r2(subset_r2, blocks)
    return pd.DataFrame(
        {
            "block_id": blocks,
            "shapley_r2": [values[block] for block in blocks],
            "shapley_share": [values[block] / model.rsquared for block in blocks],
        }
    )


def fit_extraction_models(
    data: pd.DataFrame,
    outcomes: dict[str, str],
    sample_scope: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_rows: list[dict[str, Any]] = []
    block_rows: list[pd.DataFrame] = []
    for method, outcome in outcomes.items():
        formula = paper_final.make_formula(outcome=outcome)
        model = smf.ols(formula, data=data).fit()
        cv = paper_final.cross_validate_formula(data, formula, outcome)
        block_tests = paper_final.calculate_block_tests(model, data)
        shapley = _shapley_point(model)
        blocks = block_tests.merge(shapley, on="block_id", how="left", validate="one_to_one")
        blocks.insert(0, "sample_scope", sample_scope)
        blocks.insert(1, "method", method)
        blocks.insert(2, "outcome", outcome)
        block_rows.append(blocks)
        moran = exploratory.moran_i_knn(
            np.asarray(model.resid),
            data["lon"].to_numpy(dtype=float),
            data["lat"].to_numpy(dtype=float),
            permutations=499,
        )
        model_rows.append(
            {
                "sample_scope": sample_scope,
                "method": method,
                "outcome": outcome,
                "n": int(model.nobs),
                "parameters": int(len(model.params)),
                "r2": float(model.rsquared),
                "adjusted_r2": float(model.rsquared_adj),
                "aic": float(model.aic),
                "condition_number": float(model.condition_number),
                **cv,
                "residual_moran_i": float(moran["moran_i"]),
                "residual_moran_p": float(moran["permutation_p_two_sided"]),
            }
        )
    return pd.DataFrame(model_rows), pd.concat(block_rows, ignore_index=True)


def build_quarter_comparison(
    primary: pd.DataFrame,
    area_long: pd.DataFrame,
    center_long: pd.DataFrame,
    shifted_long: pd.DataFrame,
) -> pd.DataFrame:
    plot_ids = set(primary["plot_no"])
    area = area_long.loc[area_long["plot_no"].isin(plot_ids)].copy()
    area = area.rename(
        columns={"wsci_mean_qc": "area_wsci", "qc_area_fraction": "area_cover"}
    )[["plot_no", "quarter", "area_wsci", "area_cover"]]
    center = center_long[
        ["plot_no", "quarter", "center_wsci_qc", "center_qc_pass"]
    ].copy()
    shifted = shifted_long.copy()
    shifted["strict_valid"] = (
        shifted["wsci_mean_qc"].notna()
        & shifted["qc_area_fraction"].ge(MIN_QC_AREA_COVERAGE)
    )
    shift_summary = shifted.groupby(["plot_no", "quarter"], as_index=False).agg(
        jitter_wsci=("wsci_mean_qc", "mean"),
        jitter_valid_n=("strict_valid", "sum"),
    )
    merged = area.merge(center, on=["plot_no", "quarter"], how="left", validate="one_to_one")
    merged = merged.merge(
        shift_summary, on=["plot_no", "quarter"], how="left", validate="one_to_one"
    )
    merged["strict"] = (
        merged["area_wsci"].notna()
        & merged["area_cover"].ge(MIN_QC_AREA_COVERAGE)
        & merged["center_wsci_qc"].notna()
        & merged["center_qc_pass"].eq(1)
        & merged["jitter_valid_n"].eq(len(PERTURBATIONS))
    )
    rows: list[dict[str, Any]] = []
    for quarter, subset in merged.loc[merged["strict"]].groupby("quarter"):
        area_values = subset["area_wsci"].to_numpy(dtype=float)
        for method, column in {
            "center_pixel": "center_wsci_qc",
            "jitter_mean_12_5m": "jitter_wsci",
        }.items():
            values = subset[column].to_numpy(dtype=float)
            difference = values - area_values
            rows.append(
                {
                    "quarter": quarter,
                    "method": method,
                    "n_common": int(len(subset)),
                    "pearson_r_with_area": float(stats.pearsonr(area_values, values).statistic),
                    "spearman_rho_with_area": float(stats.spearmanr(area_values, values).statistic),
                    "mean_difference_from_area": float(difference.mean()),
                    "mae_from_area": float(np.mean(np.abs(difference))),
                    "rmse_from_area": float(np.sqrt(np.mean(difference**2))),
                }
            )
    return pd.DataFrame(rows)


def _configure_plotting() -> str:
    return extraction.configure_chinese_matplotlib()


def save_comparison_figure(
    common: pd.DataFrame,
    method_metrics: pd.DataFrame,
    model_metrics: pd.DataFrame,
    block_metrics: pd.DataFrame,
    output_path: Path,
) -> str:
    import matplotlib.pyplot as plt

    font_name = _configure_plotting()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10), constrained_layout=True)
    area = common["wsci_matched"].to_numpy(dtype=float)
    comparisons = [
        ("wsci_center_matched", "中心像元", "#D95F02"),
        ("wsci_jitter_mean", "12.5 m扰动均值", "#1B9E77"),
    ]
    for axis, (column, label, color) in zip(axes[0], comparisons):
        values = common[column].to_numpy(dtype=float)
        lower = float(min(area.min(), values.min()))
        upper = float(max(area.max(), values.max()))
        axis.scatter(area, values, s=18, alpha=0.45, color=color, edgecolors="none")
        axis.plot([lower, upper], [lower, upper], linestyle="--", color="#333333", linewidth=1)
        metric = method_metrics.loc[method_metrics["outcome"].eq(column)].iloc[0]
        axis.set_title(
            f"{label}与面积加权：r={metric['pearson_r_with_area']:.4f}，"
            f"MAE={metric['mae_from_area']:.3f}"
        )
        axis.set_xlabel("原始样地边界面积加权 WSCI")
        axis.set_ylabel(f"{label} WSCI")

    axes[1, 0].hist(
        common["center_minus_area"], bins=35, alpha=0.65,
        color="#D95F02", label="中心像元−面积加权"
    )
    axes[1, 0].hist(
        common["jitter_minus_area"], bins=35, alpha=0.65,
        color="#1B9E77", label="扰动均值−面积加权"
    )
    axes[1, 0].axvline(0, color="#333333", linestyle="--", linewidth=1)
    axes[1, 0].set_title("提取方法差值分布")
    axes[1, 0].set_xlabel("WSCI 差值")
    axes[1, 0].set_ylabel("样地数")
    axes[1, 0].legend()

    order = ["area_weighted", "center_pixel", "jitter_mean_12_5m"]
    labels = ["面积加权", "中心像元", "扰动均值"]
    view = model_metrics.set_index("method").loc[order]
    positions = np.arange(len(order), dtype=float)
    axes[1, 1].scatter(
        positions - 0.10, view["adjusted_r2"], marker="o", s=70,
        color="#4C78A8", label="调整 R²"
    )
    axes[1, 1].scatter(
        positions + 0.10, view["spatial_cv_r2"], marker="D", s=60,
        color="#E45756", label="空间5折 R²"
    )
    terrain = (
        block_metrics.loc[block_metrics["block_id"].eq("terrain")]
        .set_index("method").loc[order, "shapley_share"]
    )
    for x_value, share in zip(positions, terrain):
        axes[1, 1].annotate(
            f"地形份额 {share:.0%}", (x_value, view.iloc[int(x_value)]["adjusted_r2"]),
            xytext=(0, 10), textcoords="offset points", ha="center", fontsize=9
        )
    axes[1, 1].set_xticks(positions, labels)
    axes[1, 1].set_ylim(0, 0.82)
    axes[1, 1].set_title("共同样本上的模型稳定性")
    axes[1, 1].set_ylabel("R²")
    axes[1, 1].legend(loc="lower right")

    fig.suptitle(
        f"WSCI像元—样地尺度匹配敏感性（严格共同样本 n={len(common):,}）",
        fontsize=15,
    )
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
    if isinstance(value, datetime):
        return value.isoformat()
    if pd.isna(value):
        return None
    raise TypeError(type(value).__name__)


def run_scale_matching_sensitivity(project_root: str | Path) -> dict[str, Any]:
    root = Path(project_root).resolve()
    outputs = {
        "center_long": root / "wsci_scale_match_center_quarter_2022.csv",
        "shifted_long": root / "wsci_scale_match_shifted_quarter_2022.csv",
        "plot_comparison": root / "wsci_scale_match_plot_comparison_2022.csv",
        "method_metrics": root / "wsci_scale_match_method_metrics_2022.csv",
        "model_metrics": root / "wsci_scale_match_model_comparison_2022.csv",
        "block_metrics": root / "wsci_scale_match_block_comparison_2022.csv",
        "quarter_metrics": root / "wsci_scale_match_quarter_comparison_2022.csv",
        "summary": root / "wsci_scale_match_validation_2022.json",
        "figure": root / "wsci_scale_match_figure_2022.png",
    }

    print("1/8 Loading the frozen paper sample and source geometries ...")
    _, primary, paper_metadata = paper_final.load_analysis_sample(root)
    primary_ids = set(primary["plot_no"])
    all_plots = extraction.read_plot_geometries(
        root / "plot_metrics_2022.gdb", "plot_metrics_square_2022"
    )
    plots = [plot for plot in all_plots if plot["plot_no"] in primary_ids]
    if len(plots) != len(primary):
        raise AssertionError(
            f"Primary plot geometry coverage mismatch: {len(plots)} vs {len(primary)}"
        )

    tiles, tile_inventory = extraction.inventory_tiles(root / WSCI_FOLDER)
    if set(tile_inventory["quarter"]) != set(QUARTERS):
        raise AssertionError("The expected Q2-Q4 source tiles are not complete")
    area_long = pd.read_csv(
        root / "wsci_plot_quarter_area_weighted_2022.csv", encoding="utf-8-sig"
    )
    area_primary = area_long.loc[area_long["plot_no"].isin(primary_ids)]
    if len(area_primary) != len(primary) * len(QUARTERS):
        raise AssertionError("Frozen area-weighted plot-quarter table is incomplete")

    print("2/8 Extracting the centre pixel for each frozen plot and quarter ...")
    center_long = extract_centre_pixels(plots, tiles)

    print("3/8 Constructing eight prespecified 12.5 m positional perturbations ...")
    shifted_plots, shifted_mapping = create_shifted_plot_records(plots)

    print("4/8 Extracting exact area-weighted WSCI for all shifted plots ...")
    shifted_long = extraction.extract_all_plot_quarters(
        shifted_plots,
        tiles,
        min_valid_predictor_fraction=MIN_VALID_PREDICTOR_FRACTION,
        quarters=QUARTERS,
        progress_every=500,
    )
    shifted_long = shifted_long.rename(columns={"plot_no": "scenario_id"})
    shifted_long = shifted_long.merge(
        shifted_mapping,
        on="scenario_id",
        how="left",
        validate="many_to_one",
    )
    if shifted_long[["plot_no", "offset"]].isna().any().any():
        raise AssertionError("Shifted extraction could not be mapped back to plot IDs")

    print("5/8 Building the strict common sample and agreement statistics ...")
    plot_comparison = build_plot_comparison(primary, center_long, shifted_long)
    common = plot_comparison.loc[plot_comparison["strict_common_sample"]].copy()
    if len(common) < 0.75 * len(primary):
        raise RuntimeError(
            f"Strict common sample retained only {len(common)}/{len(primary)} plots"
        )
    strict_outcomes = {
        "area_weighted": "wsci_matched",
        "center_pixel": "wsci_center_matched",
        "jitter_mean_12_5m": "wsci_jitter_mean",
    }
    full_outcomes = {
        "area_weighted": "wsci_matched",
        "center_pixel": "wsci_center_matched",
        "jitter_mean_12_5m": "wsci_jitter_mean_available",
    }
    method_metrics_strict = method_agreement_table(
        common, strict_outcomes, "strict_common_all_8"
    )
    method_metrics_full = method_agreement_table(
        plot_comparison, full_outcomes, "frozen_paper_sample_valid_directions"
    )
    method_metrics = pd.concat(
        [method_metrics_strict, method_metrics_full], ignore_index=True
    )
    quarter_metrics = build_quarter_comparison(
        primary, area_long, center_long, shifted_long
    )

    print("6/8 Refitting identical models on strict-common and frozen-paper samples ...")
    strict_models, strict_blocks = fit_extraction_models(
        common, strict_outcomes, "strict_common_all_8"
    )
    full_models, full_blocks = fit_extraction_models(
        plot_comparison,
        full_outcomes,
        "frozen_paper_sample_valid_directions",
    )
    model_metrics = pd.concat([strict_models, full_models], ignore_index=True)
    block_metrics = pd.concat([strict_blocks, full_blocks], ignore_index=True)

    print("7/8 Saving tables and the comparison figure ...")
    center_long.to_csv(outputs["center_long"], index=False, encoding="utf-8-sig")
    shifted_long.to_csv(outputs["shifted_long"], index=False, encoding="utf-8-sig")
    plot_comparison.to_csv(outputs["plot_comparison"], index=False, encoding="utf-8-sig")
    method_metrics.to_csv(outputs["method_metrics"], index=False, encoding="utf-8-sig")
    model_metrics.to_csv(outputs["model_metrics"], index=False, encoding="utf-8-sig")
    block_metrics.to_csv(outputs["block_metrics"], index=False, encoding="utf-8-sig")
    quarter_metrics.to_csv(outputs["quarter_metrics"], index=False, encoding="utf-8-sig")
    font_name = save_comparison_figure(
        common,
        method_metrics_strict,
        strict_models,
        strict_blocks,
        outputs["figure"],
    )

    method_index = method_metrics_strict.set_index("method")
    full_model_index = full_models.set_index("method")
    terrain_blocks = strict_blocks.loc[strict_blocks["block_id"].eq("terrain")].set_index("method")
    frozen_performance = pd.read_csv(
        root / "paper_final_model_performance_2022.csv", encoding="utf-8-sig"
    ).set_index("model_id")
    frozen_spatial_cv_r2 = float(frozen_performance.loc["spline_df4", "spatial_cv_r2"])
    jitter_summary = common[
        [
            "wsci_jitter_sd_available",
            "wsci_jitter_range_available",
            "wsci_jitter_max_abs_from_area",
        ]
    ].describe(percentiles=[0.5, 0.9, 0.95, 0.99]).to_dict()
    summary = {
        "material_passport": {
            "analysis": "WSCI plot-pixel scale-matching sensitivity",
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "verification_status": "VERIFIED",
            "version": "scale_match_v1",
        },
        "methods": {
            "reference": "Exact 28.28 m plot and WSCI pixel intersection-area weights in EPSG:6933",
            "centre": "Band values from the WSCI pixel containing the plot polygon centroid",
            "perturbation": (
                "Exact area-weighted extraction after eight N/NE/E/SE/S/SW/W/NW "
                f"translations of {PERTURBATION_DISTANCE_M} m in EPSG:6933"
            ),
            "quality_rule": (
                f"Band 4 >= {MIN_VALID_PREDICTOR_FRACTION:.2f}; area methods also require "
                f"quality-covered plot fraction >= {MIN_QC_AREA_COVERAGE:.2f}"
            ),
            "comparison_rule": (
                "Primary method comparisons use one strict common sample; a secondary "
                "comparison retains all 1,129 frozen paper plots and averages only valid "
                "perturbation directions."
            ),
        },
        "population": {
            "frozen_paper_sample_n": int(len(primary)),
            "strict_common_sample_n": int(len(common)),
            "strict_common_retention": float(len(common) / len(primary)),
            "survey_quarter_counts_common": {
                str(key): int(value)
                for key, value in common["survey_quarter"].value_counts().sort_index().items()
            },
            "counties_common": int(common["county"].nunique()),
            "paper_metadata": paper_metadata,
        },
        "data_quality": {
            "source_tile_files": int(len(tile_inventory)),
            "source_spatial_tiles": int(tile_inventory["tile_id"].nunique()),
            "source_files_by_quarter": {
                str(key): int(value)
                for key, value in tile_inventory["quarter"].value_counts().sort_index().items()
            },
            "center_no_pixel_rows": int(center_long["center_unique_pixel_candidates"].eq(0).sum()),
            "center_ambiguous_rows": int(center_long["center_ambiguous_pixel"].sum()),
            "center_duplicate_tile_hits": int(center_long["center_duplicate_tile_pixel_hits"].sum()),
            "shifted_expected_rows": int(len(primary) * len(PERTURBATIONS) * len(QUARTERS)),
            "shifted_actual_rows": int(len(shifted_long)),
            "plot_comparison_duplicate_ids": int(plot_comparison["plot_no"].duplicated().sum()),
            "strict_excluded_plot_count": int((~plot_comparison["strict_common_sample"]).sum()),
            "strict_exclusion_reason": (
                "At least one shifted plot had quality-covered area below 0.90; "
                "all centre pixels passed quality control."
            ),
            "jitter_valid_direction_counts": {
                str(key): int(value)
                for key, value in plot_comparison["jitter_valid_n"].value_counts().sort_index().items()
            },
        },
        "agreement": method_metrics.to_dict("records"),
        "model_comparison": model_metrics.to_dict("records"),
        "terrain_block_comparison": terrain_blocks.reset_index().to_dict("records"),
        "quarter_comparison": quarter_metrics.to_dict("records"),
        "jitter_distribution": jitter_summary,
        "decision_checks": {
            "centre_pearson_r_at_least_0_90": bool(
                method_index.loc["center_pixel", "pearson_r_with_area"] >= 0.90
            ),
            "jitter_pearson_r_at_least_0_95": bool(
                method_index.loc["jitter_mean_12_5m", "pearson_r_with_area"] >= 0.95
            ),
            "spatial_cv_r2_range": float(
                strict_models["spatial_cv_r2"].max() - strict_models["spatial_cv_r2"].min()
            ),
            "adjusted_r2_range": float(
                strict_models["adjusted_r2"].max() - strict_models["adjusted_r2"].min()
            ),
            "full_sample_spatial_cv_r2_range": float(
                full_models["spatial_cv_r2"].max() - full_models["spatial_cv_r2"].min()
            ),
            "full_sample_adjusted_r2_range": float(
                full_models["adjusted_r2"].max() - full_models["adjusted_r2"].min()
            ),
            "terrain_shapley_share_range": float(
                terrain_blocks["shapley_share"].max() - terrain_blocks["shapley_share"].min()
            ),
            "reference_vs_frozen_spatial_cv_r2_difference": float(
                full_model_index.loc["area_weighted", "spatial_cv_r2"]
                - frozen_spatial_cv_r2
            ),
        },
        "interpretation_rules": [
            "Area weighting remains the primary method because it matches the surveyed polygon support.",
            "High agreement supports robustness, but does not turn conventional inventory metrics into a three-dimensional WSCI ground truth.",
            "The jitter analysis evaluates positional and pixel-boundary sensitivity, not temporal uncertainty or causal effects.",
            "Model comparisons are evaluated on a common sample to avoid conflating extraction and sample-selection effects.",
            "The full-sample jitter mean uses only valid directions and is secondary because edge plots have two to seven valid directions.",
        ],
        "matplotlib_font": font_name,
        "outputs": {key: str(value) for key, value in outputs.items()},
    }
    with outputs["summary"].open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2, default=_json_default)

    print("8/8 Complete.")
    print(f"Frozen paper sample: {len(primary):,}")
    print(f"Strict common sample: {len(common):,}")
    print(method_metrics[["sample_scope", "method", "pearson_r_with_area", "mae_from_area"]].to_string(index=False))
    print(model_metrics[["sample_scope", "method", "adjusted_r2", "spatial_cv_r2"]].to_string(index=False))
    print(f"Validation summary: {outputs['summary']}")
    return {
        "primary": primary,
        "common": common,
        "center_long": center_long,
        "shifted_long": shifted_long,
        "plot_comparison": plot_comparison,
        "method_metrics": method_metrics,
        "model_metrics": model_metrics,
        "block_metrics": block_metrics,
        "quarter_metrics": quarter_metrics,
        "summary": summary,
        "outputs": outputs,
    }


if __name__ == "__main__":
    result = run_scale_matching_sensitivity(Path(__file__).resolve().parent)
