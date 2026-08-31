#!/usr/bin/env python3
"""Calculate plot-level forest structure and tree-species diversity metrics.

The source database is opened in SQLite read-only mode.  No table in the
original database is created, changed, or deleted.  Results are written to a
UTF-8-SIG CSV file and a JSON quality-control report.

Dataset-specific note
---------------------
In the inspected ``trees_qml_hlm`` table, ``(plot_no, tree_no)`` is unique
across the whole table and every row has a current ``dbh`` value.  The ``year``
column therefore behaves like the year attached to the tree record/cohort, not
like repeated annual measurements of the same tree.  The default is consequently
to aggregate ALL tree rows belonging to each 2022 plot.  Use ``--tree-row-year``
only if a later data dictionary establishes a different meaning for that field.

Only the Python standard library is required.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sqlite3
import statistics
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


DEFAULT_DATABASE = Path("成果2022原始") / "2020_plots.db"
DEFAULT_OUTPUT = Path("plot_metrics_2022.csv")
DEFAULT_QC_OUTPUT = Path("plot_metrics_2022_qc.json")

PLOT_COLUMNS = (
    "plot_no",
    "lon",
    "lat",
    "origin",
    "age_group",
    "crown_dens",
    "surveydate",
    "plot_area",
    "treecount",
    "year",
)

TREE_COLUMNS = (
    "plot_no",
    "tree_no",
    "speciesname",
    "species",
    "dbh",
    "year",
    "cut_manag",
)

AGE_GROUP_LABELS = {
    1: "幼龄林",
    2: "中龄林",
    3: "近熟林",
    4: "成熟林",
    5: "过熟林",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="从SQLite样地与逐木表计算2022年样地级结构和树种多样性指标。"
    )
    parser.add_argument(
        "database",
        nargs="?",
        type=Path,
        default=DEFAULT_DATABASE,
        help=f"SQLite数据库路径（默认：{DEFAULT_DATABASE}）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"样地指标CSV（默认：{DEFAULT_OUTPUT}）",
    )
    parser.add_argument(
        "--qc-output",
        type=Path,
        default=DEFAULT_QC_OUTPUT,
        help=f"质量检查JSON（默认：{DEFAULT_QC_OUTPUT}）",
    )
    parser.add_argument(
        "--survey-year",
        type=int,
        default=2022,
        help="plot表的调查年份（默认：2022）",
    )
    parser.add_argument(
        "--tree-row-year",
        type=int,
        default=None,
        help=(
            "可选：只使用trees_qml_hlm中指定year的行。当前数据库默认不应设置，"
            "否则会遗漏早期入组但2022年仍有当前dbh的树。"
        ),
    )
    parser.add_argument(
        "--default-plot-area-ha",
        type=float,
        default=0.08,
        help="plot_area缺失或无效时采用的样地面积，单位ha（默认：0.08）",
    )
    parser.add_argument(
        "--large-tree-threshold-cm",
        type=float,
        default=20.0,
        help="大径木阈值，单位cm（默认：20）",
    )
    parser.add_argument(
        "--dbh-bin-width-cm",
        type=float,
        default=5.0,
        help="径级Shannon指数的固定组距，单位cm（默认：5）",
    )
    parser.add_argument(
        "--only-with-trees",
        action="store_true",
        help="只输出至少有一株有效胸径记录的样地；默认保留全部样地并加标记。",
    )
    return parser.parse_args()


def connect_read_only(database: Path) -> sqlite3.Connection:
    resolved = database.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"数据库不存在：{resolved}")
    uri = f"file:{resolved.as_posix()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def require_columns(
    connection: sqlite3.Connection, table: str, required: Sequence[str]
) -> None:
    existing = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
    missing = sorted(set(required) - existing)
    if missing:
        raise ValueError(f"表 {table} 缺少字段：{', '.join(missing)}")


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def as_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_iso_date(value: Any) -> date | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def quarter_from_date(value: Any) -> str:
    parsed = parse_iso_date(value)
    if parsed is None:
        return ""
    return f"Q{((parsed.month - 1) // 3) + 1}"


def origin_class(value: Any) -> tuple[str, str]:
    if value is None:
        return "", "未知"
    text = str(value).strip()
    if text.startswith("1"):
        return "natural", "天然林"
    if text.startswith("2"):
        return "planted", "人工林"
    return "unknown", "未知"


def percentile(sorted_values: Sequence[float], proportion: float) -> float | None:
    """Linear-interpolated percentile, equivalent to the common type-7 rule."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * proportion
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def gini_nonnegative(values: Sequence[float]) -> float | None:
    """Gini coefficient for non-negative DBH values."""
    clean = sorted(value for value in values if value >= 0 and math.isfinite(value))
    if not clean:
        return None
    total = sum(clean)
    if total == 0:
        return 0.0
    n = len(clean)
    numerator = sum((2 * index - n - 1) * value for index, value in enumerate(clean, 1))
    return numerator / (n * total)


def diversity(weights: Mapping[Any, float]) -> dict[str, float | None]:
    positive = [float(weight) for weight in weights.values() if weight > 0]
    total = sum(positive)
    richness = len(positive)
    if total <= 0 or richness == 0:
        return {
            "richness": 0,
            "shannon": None,
            "simpson": None,
            "pielou": None,
            "effective": None,
        }
    proportions = [weight / total for weight in positive]
    shannon = -sum(p * math.log(p) for p in proportions)
    simpson = 1.0 - sum(p * p for p in proportions)
    pielou = shannon / math.log(richness) if richness > 1 else None
    return {
        "richness": richness,
        "shannon": shannon,
        "simpson": simpson,
        "pielou": pielou,
        "effective": math.exp(shannon),
    }


def display_species_code(key: tuple[str, str]) -> str:
    kind, value = key
    return value if kind == "code" else ""


def display_species_name(
    key: tuple[str, str], names_by_key: Mapping[tuple[str, str], Counter[str]]
) -> str:
    names = names_by_key.get(key)
    if names:
        # Highest frequency first; lexical order makes ties reproducible.
        return sorted(names.items(), key=lambda item: (-item[1], item[0]))[0][0]
    return key[1] if key[0] == "name" else ""


def dominant_key(weights: Mapping[Any, float]) -> Any | None:
    positive = [(key, weight) for key, weight in weights.items() if weight > 0]
    if not positive:
        return None
    return sorted(positive, key=lambda item: (-item[1], str(item[0])))[0][0]


def empty_tree_metrics(
    large_tree_threshold_cm: float, dbh_bin_width_cm: float
) -> dict[str, Any]:
    return {
        "tree_record_count": 0,
        "valid_dbh_tree_count": 0,
        "invalid_dbh_tree_count": 0,
        "missing_species_tree_count": 0,
        "non11_cut_manag_count": 0,
        "tree_row_year_min": None,
        "tree_row_year_max": None,
        "stem_density_ha": None,
        "basal_area_plot_m2": None,
        "basal_area_m2_ha": None,
        "dbh_mean_cm": None,
        "dbh_median_cm": None,
        "dbh_min_cm": None,
        "dbh_max_cm": None,
        "dbh_p90_cm": None,
        "dbh_p95_cm": None,
        "dbh_sd_population_cm": None,
        "dbh_cv": None,
        "quadratic_mean_dbh_cm": None,
        "dbh_gini": None,
        "dbh_bin_width_cm": dbh_bin_width_cm,
        "dbh_class_richness": 0,
        "dbh_class_shannon": None,
        "dbh_class_simpson": None,
        "dbh_class_pielou": None,
        "large_tree_threshold_cm": large_tree_threshold_cm,
        "large_tree_count": 0,
        "large_tree_density_ha": None,
        "large_tree_count_ratio": None,
        "large_tree_basal_area_ratio": None,
        "top10pct_tree_basal_area_ratio": None,
        "species_richness": 0,
        "species_shannon_count": None,
        "species_simpson_count": None,
        "species_pielou_count": None,
        "species_effective_count": None,
        "species_shannon_basal_area": None,
        "species_simpson_basal_area": None,
        "species_pielou_basal_area": None,
        "species_effective_basal_area": None,
        "dominant_species_count_code": "",
        "dominant_species_count_name": "",
        "dominant_species_count_ratio": None,
        "dominant_species_basal_area_code": "",
        "dominant_species_basal_area_name": "",
        "dominant_species_basal_area_ratio": None,
    }


def calculate_tree_metrics(
    rows: Sequence[sqlite3.Row],
    plot_area_ha: float,
    large_tree_threshold_cm: float,
    dbh_bin_width_cm: float,
    global_qc: dict[str, Any],
) -> dict[str, Any]:
    result = empty_tree_metrics(large_tree_threshold_cm, dbh_bin_width_cm)
    result["tree_record_count"] = len(rows)

    dbh_values: list[float] = []
    basal_areas: list[float] = []
    species_counts: Counter[tuple[str, str]] = Counter()
    species_basal_area: defaultdict[tuple[str, str], float] = defaultdict(float)
    names_by_key: defaultdict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    diameter_classes: Counter[int] = Counter()
    tree_years: list[int] = []
    non11_cut_manag_count = 0
    missing_species_count = 0
    invalid_dbh_count = 0

    for row in rows:
        raw_dbh = as_float(row["dbh"])
        dbh_cm = raw_dbh / 10.0 if raw_dbh is not None else None
        if dbh_cm is None or dbh_cm <= 0:
            invalid_dbh_count += 1
            basal_area_m2 = None
        else:
            dbh_values.append(dbh_cm)
            basal_area_m2 = math.pi * (dbh_cm / 200.0) ** 2
            basal_areas.append(basal_area_m2)
            diameter_class = math.floor(dbh_cm / dbh_bin_width_cm)
            diameter_classes[diameter_class] += 1

        species_code = row["species"]
        species_name = str(row["speciesname"] or "").strip()
        if species_code is not None and str(species_code).strip():
            key = ("code", str(species_code).strip())
        elif species_name:
            key = ("name", species_name)
        else:
            key = None
            missing_species_count += 1

        if key is not None:
            species_counts[key] += 1
            if species_name:
                names_by_key[key][species_name] += 1
                if key[0] == "code":
                    global_qc["species_code_names"][key[1]][species_name] += 1
                    global_qc["species_name_codes"][species_name][key[1]] += 1
            if basal_area_m2 is not None:
                species_basal_area[key] += basal_area_m2

        row_year = as_int(row["year"])
        if row_year is not None:
            tree_years.append(row_year)
        cut_manag = as_int(row["cut_manag"])
        if cut_manag is not None and cut_manag != 11:
            non11_cut_manag_count += 1

    result["valid_dbh_tree_count"] = len(dbh_values)
    result["invalid_dbh_tree_count"] = invalid_dbh_count
    result["missing_species_tree_count"] = missing_species_count
    result["non11_cut_manag_count"] = non11_cut_manag_count
    result["tree_row_year_min"] = min(tree_years) if tree_years else None
    result["tree_row_year_max"] = max(tree_years) if tree_years else None

    global_qc["invalid_dbh_tree_rows"] += invalid_dbh_count
    global_qc["missing_species_tree_rows"] += missing_species_count
    global_qc["non11_cut_manag_rows"] += non11_cut_manag_count

    if dbh_values:
        sorted_dbh = sorted(dbh_values)
        n = len(sorted_dbh)
        total_basal_area = sum(basal_areas)
        mean_dbh = statistics.fmean(sorted_dbh)
        sd_population = statistics.pstdev(sorted_dbh) if n > 1 else 0.0
        result.update(
            {
                "stem_density_ha": n / plot_area_ha,
                "basal_area_plot_m2": total_basal_area,
                "basal_area_m2_ha": total_basal_area / plot_area_ha,
                "dbh_mean_cm": mean_dbh,
                "dbh_median_cm": statistics.median(sorted_dbh),
                "dbh_min_cm": sorted_dbh[0],
                "dbh_max_cm": sorted_dbh[-1],
                "dbh_p90_cm": percentile(sorted_dbh, 0.90),
                "dbh_p95_cm": percentile(sorted_dbh, 0.95),
                "dbh_sd_population_cm": sd_population,
                "dbh_cv": sd_population / mean_dbh if mean_dbh > 0 else None,
                "quadratic_mean_dbh_cm": math.sqrt(
                    statistics.fmean(value * value for value in sorted_dbh)
                ),
                "dbh_gini": gini_nonnegative(sorted_dbh),
            }
        )

        class_diversity = diversity(diameter_classes)
        result.update(
            {
                "dbh_class_richness": class_diversity["richness"],
                "dbh_class_shannon": class_diversity["shannon"],
                "dbh_class_simpson": class_diversity["simpson"],
                "dbh_class_pielou": class_diversity["pielou"],
            }
        )

        large_count = sum(value >= large_tree_threshold_cm for value in sorted_dbh)
        large_basal_area = sum(
            math.pi * (value / 200.0) ** 2
            for value in sorted_dbh
            if value >= large_tree_threshold_cm
        )
        top_count = max(1, math.ceil(n * 0.10))
        result.update(
            {
                "large_tree_count": large_count,
                "large_tree_density_ha": large_count / plot_area_ha,
                "large_tree_count_ratio": large_count / n,
                "large_tree_basal_area_ratio": (
                    large_basal_area / total_basal_area if total_basal_area > 0 else None
                ),
                "top10pct_tree_basal_area_ratio": (
                    sum(sorted(basal_areas, reverse=True)[:top_count]) / total_basal_area
                    if total_basal_area > 0
                    else None
                ),
            }
        )

    count_diversity = diversity(species_counts)
    ba_diversity = diversity(species_basal_area)
    result.update(
        {
            "species_richness": count_diversity["richness"],
            "species_shannon_count": count_diversity["shannon"],
            "species_simpson_count": count_diversity["simpson"],
            "species_pielou_count": count_diversity["pielou"],
            "species_effective_count": count_diversity["effective"],
            "species_shannon_basal_area": ba_diversity["shannon"],
            "species_simpson_basal_area": ba_diversity["simpson"],
            "species_pielou_basal_area": ba_diversity["pielou"],
            "species_effective_basal_area": ba_diversity["effective"],
        }
    )

    dominant_count = dominant_key(species_counts)
    if dominant_count is not None:
        result["dominant_species_count_code"] = display_species_code(dominant_count)
        result["dominant_species_count_name"] = display_species_name(
            dominant_count, names_by_key
        )
        result["dominant_species_count_ratio"] = species_counts[dominant_count] / sum(
            species_counts.values()
        )

    dominant_ba = dominant_key(species_basal_area)
    if dominant_ba is not None:
        total_species_ba = sum(species_basal_area.values())
        result["dominant_species_basal_area_code"] = display_species_code(dominant_ba)
        result["dominant_species_basal_area_name"] = display_species_name(
            dominant_ba, names_by_key
        )
        result["dominant_species_basal_area_ratio"] = (
            species_basal_area[dominant_ba] / total_species_ba
            if total_species_ba > 0
            else None
        )

    return result


def select_plots(connection: sqlite3.Connection, survey_year: int) -> list[sqlite3.Row]:
    columns = ", ".join(PLOT_COLUMNS)
    query = f"SELECT {columns} FROM plot WHERE year = ? ORDER BY plot_no"
    return list(connection.execute(query, (survey_year,)))


def iter_tree_groups(
    connection: sqlite3.Connection, tree_row_year: int | None
) -> Iterable[tuple[int, list[sqlite3.Row]]]:
    columns = ", ".join(TREE_COLUMNS)
    query = f"SELECT {columns} FROM trees_qml_hlm"
    parameters: tuple[Any, ...] = ()
    if tree_row_year is not None:
        query += " WHERE year = ?"
        parameters = (tree_row_year,)
    query += " ORDER BY plot_no, tree_no"
    cursor = connection.execute(query, parameters)
    for plot_no, group in itertools.groupby(cursor, key=lambda row: row["plot_no"]):
        yield int(plot_no), list(group)


def rounded_row(row: Mapping[str, Any], digits: int = 8) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, value in row.items():
        if isinstance(value, float):
            output[key] = round(value, digits) if math.isfinite(value) else ""
        elif value is None:
            output[key] = ""
        else:
            output[key] = value
    return output


def serializable_conflicts(
    mapping: Mapping[str, Counter[str]], limit: int = 20
) -> list[dict[str, Any]]:
    conflicts = []
    for key, counter in mapping.items():
        if len(counter) > 1:
            conflicts.append(
                {
                    "key": key,
                    "values": dict(counter.most_common()),
                    "total_rows": sum(counter.values()),
                }
            )
    conflicts.sort(key=lambda item: (-item["total_rows"], item["key"]))
    return conflicts[:limit]


def main() -> int:
    args = parse_args()
    if args.default_plot_area_ha <= 0:
        raise ValueError("--default-plot-area-ha 必须大于0")
    if args.large_tree_threshold_cm <= 0:
        raise ValueError("--large-tree-threshold-cm 必须大于0")
    if args.dbh_bin_width_cm <= 0:
        raise ValueError("--dbh-bin-width-cm 必须大于0")

    connection = connect_read_only(args.database)
    try:
        require_columns(connection, "plot", PLOT_COLUMNS)
        require_columns(connection, "trees_qml_hlm", TREE_COLUMNS)
        plots = select_plots(connection, args.survey_year)
        if not plots:
            raise ValueError(f"plot表中没有year={args.survey_year}的记录")

        plot_numbers = [int(row["plot_no"]) for row in plots]
        if len(plot_numbers) != len(set(plot_numbers)):
            raise ValueError("plot表在目标年份存在重复plot_no，不能安全地一对多聚合")
        plot_number_set = set(plot_numbers)
        plot_by_number = {int(row["plot_no"]): row for row in plots}

        global_qc: dict[str, Any] = {
            "invalid_dbh_tree_rows": 0,
            "missing_species_tree_rows": 0,
            "non11_cut_manag_rows": 0,
            "species_code_names": defaultdict(Counter),
            "species_name_codes": defaultdict(Counter),
        }

        metrics_by_plot: dict[int, dict[str, Any]] = {}
        orphan_tree_rows = 0
        tree_rows_read = 0
        duplicate_tree_keys = 0
        for plot_no, rows in iter_tree_groups(connection, args.tree_row_year):
            tree_rows_read += len(rows)
            previous_tree_no: Any = object()
            for row in rows:
                if row["tree_no"] == previous_tree_no:
                    duplicate_tree_keys += 1
                previous_tree_no = row["tree_no"]
            if plot_no not in plot_number_set:
                orphan_tree_rows += len(rows)
                continue

            plot_row = plot_by_number[plot_no]
            plot_area_ha = as_float(plot_row["plot_area"])
            if plot_area_ha is None or plot_area_ha <= 0:
                plot_area_ha = args.default_plot_area_ha
            metrics_by_plot[plot_no] = calculate_tree_metrics(
                rows,
                plot_area_ha,
                args.large_tree_threshold_cm,
                args.dbh_bin_width_cm,
                global_qc,
            )
    finally:
        connection.close()

    output_rows: list[dict[str, Any]] = []
    quarter_counts: Counter[str] = Counter()
    origin_counts: Counter[str] = Counter()
    treecount_differences: list[int] = []
    default_area_plot_count = 0

    for plot in plots:
        plot_no = int(plot["plot_no"])
        plot_area_ha = as_float(plot["plot_area"])
        plot_area_source = "database"
        if plot_area_ha is None or plot_area_ha <= 0:
            plot_area_ha = args.default_plot_area_ha
            plot_area_source = "default"
            default_area_plot_count += 1
        plot_area_m2 = plot_area_ha * 10000.0
        origin_code, origin_label = origin_class(plot["origin"])
        quarter = quarter_from_date(plot["surveydate"])
        quarter_counts[quarter or "invalid"] += 1
        origin_counts[origin_code or "missing"] += 1

        tree_metrics = metrics_by_plot.get(
            plot_no,
            empty_tree_metrics(args.large_tree_threshold_cm, args.dbh_bin_width_cm),
        )
        has_tree_data = int(tree_metrics["valid_dbh_tree_count"] > 0)
        if args.only_with_trees and not has_tree_data:
            continue

        reported_treecount = as_int(plot["treecount"])
        computed_treecount = int(tree_metrics["valid_dbh_tree_count"])
        treecount_difference = (
            computed_treecount - reported_treecount
            if reported_treecount is not None
            else None
        )
        if treecount_difference is not None:
            treecount_differences.append(treecount_difference)

        age_group = as_int(plot["age_group"])
        row: dict[str, Any] = {
            "plot_no": plot_no,
            "lon": as_float(plot["lon"]),
            "lat": as_float(plot["lat"]),
            "surveydate": plot["surveydate"] or "",
            "survey_year": args.survey_year,
            "survey_quarter": quarter,
            "origin_code_raw": plot["origin"],
            "origin_class": origin_code,
            "origin_label": origin_label,
            "age_group": age_group,
            "age_group_label": AGE_GROUP_LABELS.get(age_group, "未知"),
            "crown_dens": as_float(plot["crown_dens"]),
            "plot_area_ha": plot_area_ha,
            "plot_area_m2": plot_area_m2,
            "plot_side_m": math.sqrt(plot_area_m2),
            "plot_area_source": plot_area_source,
            "has_tree_data": has_tree_data,
            "treecount_reported": reported_treecount,
            "treecount_computed": computed_treecount,
            "treecount_difference": treecount_difference,
        }
        row.update(tree_metrics)
        output_rows.append(rounded_row(row))

    if not output_rows:
        raise ValueError("筛选后没有可输出的样地")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0].keys()))
        writer.writeheader()
        writer.writerows(output_rows)

    code_name_conflicts = serializable_conflicts(global_qc["species_code_names"])
    name_code_conflicts = serializable_conflicts(global_qc["species_name_codes"])
    plots_with_trees = sum(row["has_tree_data"] for row in output_rows)
    qc_report = {
        "database": str(args.database.resolve()),
        "database_open_mode": "read-only",
        "survey_year": args.survey_year,
        "tree_row_year_filter": args.tree_row_year,
        "tree_row_year_interpretation": (
            "No filter by default: year is attached to unique tree records; current dbh is aggregated."
        ),
        "output_csv": str(args.output.resolve()),
        "plot_rows_selected": len(plots),
        "plot_rows_written": len(output_rows),
        "plots_with_valid_tree_data": plots_with_trees,
        "plots_without_valid_tree_data": len(output_rows) - plots_with_trees,
        "tree_rows_read": tree_rows_read,
        "orphan_tree_rows_for_selected_plots": orphan_tree_rows,
        "duplicate_plot_tree_keys_detected": duplicate_tree_keys,
        "invalid_dbh_tree_rows": global_qc["invalid_dbh_tree_rows"],
        "missing_species_tree_rows": global_qc["missing_species_tree_rows"],
        "non11_cut_manag_rows": global_qc["non11_cut_manag_rows"],
        "default_area_plot_count": default_area_plot_count,
        "survey_quarter_counts": dict(sorted(quarter_counts.items())),
        "origin_class_counts": dict(sorted(origin_counts.items())),
        "treecount_difference_computed_minus_reported": {
            "count": len(treecount_differences),
            "equal_count": sum(value == 0 for value in treecount_differences),
            "min": min(treecount_differences) if treecount_differences else None,
            "max": max(treecount_differences) if treecount_differences else None,
            "mean": (
                statistics.fmean(treecount_differences)
                if treecount_differences
                else None
            ),
        },
        "species_code_with_multiple_names_sample": code_name_conflicts,
        "species_name_with_multiple_codes_sample": name_code_conflicts,
        "metric_definitions": {
            "dbh_cm": "trees_qml_hlm.dbh / 10",
            "basal_area_tree_m2": "pi * (dbh_cm / 200)^2",
            "density_conversion": "count / plot_area_ha",
            "basal_area_m2_ha": "sum(tree basal area m2) / plot_area_ha",
            "dbh_sd": "population SD of all valid DBH values in the plot",
            "dbh_gini": "Gini coefficient of valid DBH values",
            "simpson": "1 - sum(p_i^2)",
            "shannon": "-sum(p_i * ln(p_i)), natural logarithm",
            "large_tree_threshold_cm": args.large_tree_threshold_cm,
            "dbh_class_bin_width_cm": args.dbh_bin_width_cm,
            "top10pct_tree_basal_area_ratio": (
                "Basal-area share of the largest ceil(10% * n) trees"
            ),
        },
    }

    args.qc_output.parent.mkdir(parents=True, exist_ok=True)
    with args.qc_output.open("w", encoding="utf-8") as handle:
        json.dump(qc_report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print(f"完成：{len(output_rows)} 个样地 -> {args.output.resolve()}")
    print(f"质量检查：{args.qc_output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
