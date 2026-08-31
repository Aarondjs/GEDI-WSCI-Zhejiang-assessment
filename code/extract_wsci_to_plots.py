from __future__ import annotations

"""Area-weighted extraction of quarterly GEDI L4C WSCI tiles to field plots.

The implementation deliberately works on the original quarterly 1 x 1 degree
GeoTIFF tiles.  It does not build a mosaic.  Adjacent source tiles share one
boundary row/column, so pixels are de-duplicated by their centre coordinates.

Run this module with the ArcGIS Pro Python environment.  It relies only on
packages bundled with that environment: pandas, NumPy, Matplotlib and GDAL/OGR.
ArcPy is imported only for the optional final File Geodatabase export.
"""

import json
import math
import os
import re
import tempfile
import warnings
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


MODULE_DIR = Path(__file__).resolve().parent
# Keep GDAL proxy metadata out of the public source tree.  This also allows a
# read-only clone to run against a separate private data workspace.
GDAL_PAM_DIR = Path(tempfile.gettempdir()) / "wsci_fusion_v2_gdal_pam"
GDAL_PAM_DIR.mkdir(parents=True, exist_ok=True)
# ArcGIS Pro 3.6's osgeo package may try to create an already existing default
# proxy folder.  Setting this before importing osgeo avoids that Windows issue.
os.environ.setdefault("GDAL_PAM_PROXY_DIR", str(GDAL_PAM_DIR))

from osgeo import gdal, ogr, osr  # noqa: E402


gdal.UseExceptions()
ogr.UseExceptions()


TILE_PATTERN = re.compile(
    r"^GEDI_L4C_WSCI_FUSION_"
    r"(?P<sw>\d{2}[NS]\d{3}[EW])_"
    r"(?P<ne>\d{2}[NS]\d{3}[EW])_"
    r"(?P<start>\d{8})_(?P<end>\d{8})\.tif$",
    flags=re.IGNORECASE,
)

QUARTERS = ("Q2", "Q3", "Q4")
BAND_NAMES = {
    1: "wsci",
    2: "aleatoric_sd",
    3: "epistemic_sd",
    4: "valid_predictor_fraction",
}


def _make_srs(epsg: int) -> osr.SpatialReference:
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(epsg)
    # Force x=longitude, y=latitude under GDAL 3+.
    srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    return srs


WGS84 = _make_srs(4326)
EQUAL_AREA = _make_srs(6933)
WGS84_TO_EQUAL_AREA = osr.CoordinateTransformation(WGS84, EQUAL_AREA)


@dataclass(frozen=True)
class TileInfo:
    path: Path
    name: str
    tile_id: str
    start_date: str
    end_date: str
    quarter: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    width: int
    height: int
    geotransform: tuple[float, float, float, float, float, float]
    nodata: tuple[float | None, ...]
    band_descriptions: tuple[str, ...]

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return self.xmin, self.ymin, self.xmax, self.ymax


def _quarter_from_start_date(start_date: str) -> str:
    dt = datetime.strptime(start_date, "%Y%m%d")
    return f"Q{((dt.month - 1) // 3) + 1}"


def inventory_tiles(wsci_root: str | Path) -> tuple[list[TileInfo], pd.DataFrame]:
    """Read metadata for every original WSCI GeoTIFF in the download folder."""
    root = Path(wsci_root)
    paths = sorted(root.glob("*.tif"))
    if not paths:
        raise FileNotFoundError(f"No .tif files found in: {root}")

    tiles: list[TileInfo] = []
    inventory_rows: list[dict[str, Any]] = []
    for path in paths:
        match = TILE_PATTERN.match(path.name)
        if match is None:
            warnings.warn(f"Skipped unrecognised TIFF name: {path.name}")
            continue

        ds = gdal.OpenEx(str(path), gdal.OF_RASTER | gdal.OF_READONLY)
        if ds is None:
            raise RuntimeError(f"GDAL could not open: {path}")
        if ds.RasterCount < 4:
            raise ValueError(f"Expected four WSCI bands, found {ds.RasterCount}: {path}")

        gt = tuple(float(value) for value in ds.GetGeoTransform())
        if not math.isclose(gt[2], 0.0, abs_tol=1e-15) or not math.isclose(
            gt[4], 0.0, abs_tol=1e-15
        ):
            raise ValueError(f"Rotated rasters are not supported: {path}")
        if gt[1] <= 0 or gt[5] >= 0:
            raise ValueError(f"Expected a north-up raster: {path}")

        xmin = gt[0]
        ymax = gt[3]
        xmax = xmin + ds.RasterXSize * gt[1]
        ymin = ymax + ds.RasterYSize * gt[5]
        start = match.group("start")
        quarter = _quarter_from_start_date(start)
        nodata = tuple(ds.GetRasterBand(i).GetNoDataValue() for i in range(1, 5))
        descriptions = tuple(
            ds.GetRasterBand(i).GetDescription() or BAND_NAMES[i] for i in range(1, 5)
        )
        tile = TileInfo(
            path=path,
            name=path.name,
            tile_id=f"{match.group('sw')}_{match.group('ne')}",
            start_date=start,
            end_date=match.group("end"),
            quarter=quarter,
            xmin=xmin,
            ymin=ymin,
            xmax=xmax,
            ymax=ymax,
            width=ds.RasterXSize,
            height=ds.RasterYSize,
            geotransform=gt,
            nodata=nodata,
            band_descriptions=descriptions,
        )
        tiles.append(tile)
        inventory_rows.append(
            {
                "file_name": tile.name,
                "tile_id": tile.tile_id,
                "quarter": tile.quarter,
                "start_date": tile.start_date,
                "end_date": tile.end_date,
                "xmin": tile.xmin,
                "ymin": tile.ymin,
                "xmax": tile.xmax,
                "ymax": tile.ymax,
                "pixel_width_degree": gt[1],
                "pixel_height_degree": abs(gt[5]),
                "width": tile.width,
                "height": tile.height,
                "band_1": descriptions[0],
                "band_2": descriptions[1],
                "band_3": descriptions[2],
                "band_4": descriptions[3],
            }
        )
        ds = None

    if not tiles:
        raise RuntimeError("No WSCI tiles matched the expected original filename pattern.")
    unexpected = sorted(set(tile.quarter for tile in tiles) - set(QUARTERS))
    if unexpected:
        raise ValueError(f"Unexpected quarters in the 2022 folder: {unexpected}")
    return tiles, pd.DataFrame(inventory_rows)


def _normalise_plot_no(value: Any) -> int | str:
    if value is None:
        raise ValueError("plot_no is null")
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    text = str(value).strip()
    try:
        number = float(text)
        if number.is_integer():
            return int(number)
    except ValueError:
        pass
    return text


def read_plot_geometries(
    plot_gdb: str | Path,
    layer_name: str = "plot_metrics_square_2022",
) -> list[dict[str, Any]]:
    """Read the exact existing plot-square polygons from the File GDB."""
    ds = ogr.Open(str(plot_gdb), 0)
    if ds is None:
        raise RuntimeError(f"OGR could not open the plot geodatabase: {plot_gdb}")
    layer = ds.GetLayerByName(layer_name)
    if layer is None:
        names = [ds.GetLayerByIndex(i).GetName() for i in range(ds.GetLayerCount())]
        raise KeyError(f"Layer {layer_name!r} not found. Available: {names}")

    layer_srs = layer.GetSpatialRef()
    if layer_srs is None:
        raise ValueError(f"Layer has no spatial reference: {layer_name}")
    source_srs = layer_srs.Clone()
    source_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    to_wgs84 = osr.CoordinateTransformation(source_srs, WGS84)

    layer_defn = layer.GetLayerDefn()
    field_names = {
        layer_defn.GetFieldDefn(i).GetName() for i in range(layer_defn.GetFieldCount())
    }
    if "plot_no" not in field_names:
        raise KeyError("plot_no field is missing from the plot-square feature class")

    records: list[dict[str, Any]] = []
    layer.ResetReading()
    for feature in layer:
        source_geom = feature.GetGeometryRef()
        if source_geom is None or source_geom.IsEmpty():
            continue
        geom_wgs84 = source_geom.Clone()
        if geom_wgs84.Transform(to_wgs84) != ogr.OGRERR_NONE:
            raise RuntimeError(f"Failed to transform plot {feature.GetField('plot_no')} to WGS84")
        geom_wgs84.FlattenTo2D()
        geom_equal_area = geom_wgs84.Clone()
        if geom_equal_area.Transform(WGS84_TO_EQUAL_AREA) != ogr.OGRERR_NONE:
            raise RuntimeError(
                f"Failed to transform plot {feature.GetField('plot_no')} to EPSG:6933"
            )
        records.append(
            {
                "plot_no": _normalise_plot_no(feature.GetField("plot_no")),
                "survey_quarter_gdb": (
                    feature.GetField("survey_quarter")
                    if "survey_quarter" in field_names
                    else None
                ),
                "geom_wgs84": geom_wgs84,
                "geom_equal_area": geom_equal_area,
                "plot_area_geometry_m2": float(geom_equal_area.GetArea()),
                "wgs84_envelope": geom_wgs84.GetEnvelope(),
            }
        )
    ds = None

    if not records:
        raise RuntimeError("No non-empty plot polygons were read from the geodatabase.")
    plot_ids = [record["plot_no"] for record in records]
    if len(plot_ids) != len(set(plot_ids)):
        raise ValueError("plot_no is not unique in the plot-square feature class.")
    return records


def _bounds_intersect(
    envelope: tuple[float, float, float, float],
    tile: TileInfo,
) -> bool:
    # OGR envelope order is minX, maxX, minY, maxY.
    minx, maxx, miny, maxy = envelope
    return not (
        maxx <= tile.xmin
        or minx >= tile.xmax
        or maxy <= tile.ymin
        or miny >= tile.ymax
    )


def _pixel_window(
    envelope: tuple[float, float, float, float],
    tile: TileInfo,
) -> tuple[int, int, int, int] | None:
    minx, maxx, miny, maxy = envelope
    gt = tile.geotransform
    pixel_width = gt[1]
    pixel_height = abs(gt[5])

    col0 = math.floor((minx - gt[0]) / pixel_width)
    col1 = math.ceil((maxx - gt[0]) / pixel_width) - 1
    row0 = math.floor((gt[3] - maxy) / pixel_height)
    row1 = math.ceil((gt[3] - miny) / pixel_height) - 1
    col0 = max(0, col0)
    row0 = max(0, row0)
    col1 = min(tile.width - 1, col1)
    row1 = min(tile.height - 1, row1)
    if col1 < col0 or row1 < row0:
        return None
    return col0, row0, col1 - col0 + 1, row1 - row0 + 1


def _pixel_polygon_equal_area(tile: TileInfo, col: int, row: int) -> ogr.Geometry:
    gt = tile.geotransform
    x_left = gt[0] + col * gt[1]
    x_right = x_left + gt[1]
    y_top = gt[3] + row * gt[5]
    y_bottom = y_top + gt[5]
    ring = ogr.Geometry(ogr.wkbLinearRing)
    ring.AddPoint_2D(x_left, y_top)
    ring.AddPoint_2D(x_right, y_top)
    ring.AddPoint_2D(x_right, y_bottom)
    ring.AddPoint_2D(x_left, y_bottom)
    ring.AddPoint_2D(x_left, y_top)
    polygon = ogr.Geometry(ogr.wkbPolygon)
    polygon.AddGeometry(ring)
    if polygon.Transform(WGS84_TO_EQUAL_AREA) != ogr.OGRERR_NONE:
        raise RuntimeError("Failed to transform a WSCI pixel to EPSG:6933")
    return polygon


def _is_valid(values: np.ndarray, nodata: float | None) -> np.ndarray:
    valid = np.isfinite(values)
    if nodata is not None:
        valid &= ~np.isclose(values, nodata, rtol=0.0, atol=1e-6)
    return valid


def _weighted_mean(values: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return float("nan")
    selected_weights = weights[mask]
    weight_sum = float(selected_weights.sum())
    if weight_sum <= 0:
        return float("nan")
    return float(np.sum(values[mask] * selected_weights) / weight_sum)


def _weighted_sd(values: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> float:
    mean = _weighted_mean(values, weights, mask)
    if not np.isfinite(mean):
        return float("nan")
    selected_weights = weights[mask]
    weight_sum = float(selected_weights.sum())
    variance = float(np.sum(selected_weights * (values[mask] - mean) ** 2) / weight_sum)
    return math.sqrt(max(0.0, variance))


def _weighted_rms(values: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return float("nan")
    selected_weights = weights[mask]
    weight_sum = float(selected_weights.sum())
    if weight_sum <= 0:
        return float("nan")
    return math.sqrt(float(np.sum(selected_weights * values[mask] ** 2) / weight_sum))


def _area_fraction(area: float, plot_area: float) -> float:
    """Return a numerically stable 0-1 coverage fraction."""
    if plot_area <= 0:
        return float("nan")
    return float(np.clip(area / plot_area, 0.0, 1.0))


def _summarise_plot_quarter(
    plot: dict[str, Any],
    quarter: str,
    matching_tiles: list[TileInfo],
    dataset_cache: dict[Path, gdal.Dataset],
    min_valid_predictor_fraction: float,
) -> dict[str, Any]:
    plot_geom = plot["geom_equal_area"]
    plot_area = float(plot["plot_area_geometry_m2"])
    seen_pixels: set[tuple[float, float]] = set()
    areas: list[float] = []
    values: list[np.ndarray] = []
    tile_names_used: set[str] = set()
    duplicate_hits = 0

    for tile in matching_tiles:
        window = _pixel_window(plot["wgs84_envelope"], tile)
        if window is None:
            continue
        ds = dataset_cache.get(tile.path)
        if ds is None:
            ds = gdal.OpenEx(str(tile.path), gdal.OF_RASTER | gdal.OF_READONLY)
            if ds is None:
                raise RuntimeError(f"GDAL could not open: {tile.path}")
            dataset_cache[tile.path] = ds

        xoff, yoff, xsize, ysize = window
        array = ds.ReadAsArray(xoff, yoff, xsize, ysize)
        if array is None:
            raise RuntimeError(f"Could not read raster window from: {tile.path}")
        array = np.asarray(array, dtype=np.float64)
        if array.ndim == 2:
            array = array[np.newaxis, :, :]
        if array.shape[0] < 4:
            raise ValueError(f"Expected four bands while reading: {tile.path}")

        gt = tile.geotransform
        for local_row in range(ysize):
            row = yoff + local_row
            y_center = gt[3] + (row + 0.5) * gt[5]
            for local_col in range(xsize):
                col = xoff + local_col
                x_center = gt[0] + (col + 0.5) * gt[1]
                # Shared boundary rows/columns in neighbouring source tiles have
                # exactly the same centre coordinates and values.
                pixel_key = (round(x_center, 12), round(y_center, 12))
                if pixel_key in seen_pixels:
                    duplicate_hits += 1
                    continue

                pixel_geom = _pixel_polygon_equal_area(tile, col, row)
                if not plot_geom.Intersects(pixel_geom):
                    continue
                intersection = plot_geom.Intersection(pixel_geom)
                area = float(intersection.GetArea())
                if area <= 1e-9:
                    continue
                seen_pixels.add(pixel_key)
                areas.append(area)
                values.append(array[:4, local_row, local_col].copy())
                tile_names_used.add(tile.name)

    base = {
        "plot_no": plot["plot_no"],
        "quarter": quarter,
        "plot_area_geometry_m2": plot_area,
        "n_tiles_intersected": len(tile_names_used),
        "n_pixels_intersected": len(areas),
        "n_duplicate_tile_pixel_hits": duplicate_hits,
        "tile_names": ";".join(sorted(tile_names_used)),
    }
    if not areas:
        return {
            **base,
            "n_pixels_valid_wsci": 0,
            "n_pixels_qc": 0,
            "valid_wsci_area_m2": 0.0,
            "valid_wsci_area_fraction": 0.0,
            "qc_area_m2": 0.0,
            "qc_area_fraction": 0.0,
            "wsci_mean_all": float("nan"),
            "wsci_spatial_sd_all": float("nan"),
            "valid_predictor_fraction_mean_all": float("nan"),
            "wsci_mean_qc": float("nan"),
            "wsci_spatial_sd_qc": float("nan"),
            "aleatoric_sd_rms_qc": float("nan"),
            "epistemic_sd_rms_qc": float("nan"),
            "total_sd_rms_qc": float("nan"),
        }

    weights = np.asarray(areas, dtype=np.float64)
    bands = np.vstack(values)
    wsci = bands[:, 0]
    aleatoric = bands[:, 1]
    epistemic = bands[:, 2]
    valid_fraction = bands[:, 3]
    valid_wsci = _is_valid(wsci, matching_tiles[0].nodata[0])
    valid_aleatoric = _is_valid(aleatoric, matching_tiles[0].nodata[1])
    valid_epistemic = _is_valid(epistemic, matching_tiles[0].nodata[2])
    valid_vf = _is_valid(valid_fraction, matching_tiles[0].nodata[3])
    qc = valid_wsci & valid_vf & (valid_fraction >= min_valid_predictor_fraction)
    qc_aleatoric = qc & valid_aleatoric
    qc_epistemic = qc & valid_epistemic

    valid_area = float(weights[valid_wsci].sum())
    qc_area = float(weights[qc].sum())
    aleatoric_rms = _weighted_rms(aleatoric, weights, qc_aleatoric)
    epistemic_rms = _weighted_rms(epistemic, weights, qc_epistemic)
    total_rms = (
        math.sqrt(aleatoric_rms**2 + epistemic_rms**2)
        if np.isfinite(aleatoric_rms) and np.isfinite(epistemic_rms)
        else float("nan")
    )

    return {
        **base,
        "n_pixels_valid_wsci": int(valid_wsci.sum()),
        "n_pixels_qc": int(qc.sum()),
        "valid_wsci_area_m2": valid_area,
        "valid_wsci_area_fraction": _area_fraction(valid_area, plot_area),
        "qc_area_m2": qc_area,
        "qc_area_fraction": _area_fraction(qc_area, plot_area),
        "wsci_mean_all": _weighted_mean(wsci, weights, valid_wsci),
        "wsci_spatial_sd_all": _weighted_sd(wsci, weights, valid_wsci),
        "valid_predictor_fraction_mean_all": _weighted_mean(
            valid_fraction, weights, valid_wsci & valid_vf
        ),
        "wsci_mean_qc": _weighted_mean(wsci, weights, qc),
        "wsci_spatial_sd_qc": _weighted_sd(wsci, weights, qc),
        "aleatoric_sd_rms_qc": aleatoric_rms,
        "epistemic_sd_rms_qc": epistemic_rms,
        "total_sd_rms_qc": total_rms,
    }


def extract_all_plot_quarters(
    plots: list[dict[str, Any]],
    tiles: list[TileInfo],
    min_valid_predictor_fraction: float = 0.9,
    quarters: Iterable[str] = QUARTERS,
    progress_every: int = 100,
) -> pd.DataFrame:
    """Extract all quarters with exact plot-pixel intersection-area weights."""
    by_quarter: dict[str, list[TileInfo]] = defaultdict(list)
    for tile in tiles:
        by_quarter[tile.quarter].append(tile)
    for quarter_tiles in by_quarter.values():
        quarter_tiles.sort(key=lambda tile: tile.name)

    requested_quarters = tuple(quarters)
    missing_quarters = [q for q in requested_quarters if q not in by_quarter]
    if missing_quarters:
        raise ValueError(f"No source tiles were found for quarters: {missing_quarters}")

    dataset_cache: dict[Path, gdal.Dataset] = {}
    rows: list[dict[str, Any]] = []
    total = len(plots) * len(requested_quarters)
    completed = 0
    try:
        for plot_index, plot in enumerate(plots, start=1):
            for quarter in requested_quarters:
                matches = [
                    tile
                    for tile in by_quarter[quarter]
                    if _bounds_intersect(plot["wgs84_envelope"], tile)
                ]
                rows.append(
                    _summarise_plot_quarter(
                        plot=plot,
                        quarter=quarter,
                        matching_tiles=matches,
                        dataset_cache=dataset_cache,
                        min_valid_predictor_fraction=min_valid_predictor_fraction,
                    )
                )
                completed += 1
            if progress_every > 0 and (
                plot_index % progress_every == 0 or plot_index == len(plots)
            ):
                print(
                    f"Processed {plot_index:,}/{len(plots):,} plots "
                    f"({completed:,}/{total:,} plot-quarters)"
                )
    finally:
        for path in list(dataset_cache):
            dataset_cache[path] = None
        dataset_cache.clear()

    result = pd.DataFrame(rows)
    expected = len(plots) * len(requested_quarters)
    if len(result) != expected:
        raise AssertionError(f"Expected {expected} plot-quarter rows, got {len(result)}")
    if result.duplicated(["plot_no", "quarter"]).any():
        raise AssertionError("Duplicate plot_no + quarter rows were produced.")
    return result


WIDE_METRIC_NAMES = {
    "wsci_mean_all": "wsci_all",
    "wsci_mean_qc": "wsci_qc",
    "wsci_spatial_sd_qc": "wsci_sd",
    "aleatoric_sd_rms_qc": "alea_rms",
    "epistemic_sd_rms_qc": "epis_rms",
    "total_sd_rms_qc": "unc_total",
    "valid_predictor_fraction_mean_all": "validpred",
    "valid_wsci_area_fraction": "cover_all",
    "qc_area_fraction": "cover_qc",
    "n_pixels_intersected": "npix",
    "n_pixels_qc": "npix_qc",
    "n_tiles_intersected": "ntile",
    "n_duplicate_tile_pixel_hits": "ndup",
}


def build_wide_table(long_df: pd.DataFrame, metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Create quarterly, survey-matched and Q2-Q4 summary WSCI columns."""
    pieces: list[pd.DataFrame] = []
    for source_name, short_name in WIDE_METRIC_NAMES.items():
        pivot = long_df.pivot(index="plot_no", columns="quarter", values=source_name)
        pivot = pivot.reindex(columns=list(QUARTERS))
        pivot.columns = [f"{short_name}_{quarter.lower()}" for quarter in pivot.columns]
        pieces.append(pivot)
    wide = pd.concat(pieces, axis=1).reset_index()

    metadata = metrics_df[["plot_no", "survey_quarter"]].copy()
    metadata["plot_no"] = metadata["plot_no"].map(_normalise_plot_no)
    if metadata["plot_no"].duplicated().any():
        raise ValueError("plot_no is not unique in the metrics CSV.")
    wide = metadata.merge(wide, on="plot_no", how="left", validate="one_to_one")

    survey_quarter = wide["survey_quarter"].astype("string").str.upper()
    for stem, output_name in [
        ("wsci_all", "wsci_all_matched"),
        ("wsci_qc", "wsci_matched"),
        ("wsci_sd", "wsci_spatial_sd_matched"),
        ("alea_rms", "aleatoric_sd_matched"),
        ("epis_rms", "epistemic_sd_matched"),
        ("unc_total", "total_sd_matched"),
        ("validpred", "validpred_matched"),
        ("cover_all", "cover_all_matched"),
        ("cover_qc", "cover_qc_matched"),
        ("npix", "npix_matched"),
        ("npix_qc", "npix_qc_matched"),
        ("ntile", "ntile_matched"),
    ]:
        wide[output_name] = np.nan
        for quarter in QUARTERS:
            mask = survey_quarter.eq(quarter)
            wide.loc[mask, output_name] = wide.loc[mask, f"{stem}_{quarter.lower()}"]

    wsci_quarters = [f"wsci_qc_{quarter.lower()}" for quarter in QUARTERS]
    wsci_values = wide[wsci_quarters]
    wide["wsci_q2q4_mean"] = wsci_values.mean(axis=1, skipna=True)
    wide["wsci_q2q4_median"] = wsci_values.median(axis=1, skipna=True)
    wide["wsci_q2q4_sd"] = wsci_values.std(axis=1, skipna=True, ddof=0)
    wide["wsci_q2q4_range"] = wsci_values.max(axis=1, skipna=True) - wsci_values.min(
        axis=1, skipna=True
    )
    wide["wsci_q2q4_valid_n"] = wsci_values.notna().sum(axis=1).astype("int16")
    wide["wsci_q3_minus_q2"] = wide["wsci_qc_q3"] - wide["wsci_qc_q2"]
    wide["wsci_q4_minus_q3"] = wide["wsci_qc_q4"] - wide["wsci_qc_q3"]
    return wide


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, Path):
        return str(value)
    if pd.isna(value):
        return None
    raise TypeError(f"Cannot serialise {type(value).__name__}")


def build_qc_summary(
    tiles_df: pd.DataFrame,
    plots: list[dict[str, Any]],
    long_df: pd.DataFrame,
    wide_df: pd.DataFrame,
    min_valid_predictor_fraction: float,
) -> dict[str, Any]:
    quarter_summary: dict[str, Any] = {}
    for quarter in QUARTERS:
        subset = long_df.loc[long_df["quarter"].eq(quarter)].copy()
        quarter_summary[quarter] = {
            "plot_count": int(len(subset)),
            "valid_wsci_all_count": int(subset["wsci_mean_all"].notna().sum()),
            "valid_wsci_qc_count": int(subset["wsci_mean_qc"].notna().sum()),
            "median_valid_wsci_area_fraction": float(
                subset["valid_wsci_area_fraction"].median()
            ),
            "median_qc_area_fraction": float(subset["qc_area_fraction"].median()),
            "qc_area_fraction_below_0_5_count": int(
                subset["qc_area_fraction"].lt(0.5).sum()
            ),
            "qc_area_fraction_below_0_9_count": int(
                subset["qc_area_fraction"].lt(0.9).sum()
            ),
            "multi_tile_plot_count": int(subset["n_tiles_intersected"].gt(1).sum()),
            "shared_boundary_pixel_hits_removed": int(
                subset["n_duplicate_tile_pixel_hits"].sum()
            ),
        }

    area_values = np.asarray([p["plot_area_geometry_m2"] for p in plots], dtype=float)
    no_source_tile_ids = sorted(
        {
            _normalise_plot_no(value)
            for value in long_df.loc[long_df["n_tiles_intersected"].eq(0), "plot_no"]
        },
        key=str,
    )
    tile_but_no_wsci_ids = sorted(
        {
            _normalise_plot_no(value)
            for value in long_df.loc[
                long_df["n_tiles_intersected"].gt(0) & long_df["wsci_mean_all"].isna(),
                "plot_no",
            ]
        },
        key=str,
    )
    no_qc_wsci_ids = sorted(
        {
            _normalise_plot_no(value)
            for value in wide_df.loc[wide_df["wsci_matched"].isna(), "plot_no"]
        },
        key=str,
    )
    return {
        "method": {
            "source": "Original quarterly 1-degree WSCI GeoTIFF tiles; no mosaic created",
            "spatial_weighting": "Exact plot-pixel intersection area in EPSG:6933",
            "tile_overlap_handling": (
                "Shared boundary rows/columns de-duplicated by pixel centre coordinates"
            ),
            "quality_threshold_band_4": min_valid_predictor_fraction,
            "uncertainty_summary": (
                "Area-weighted RMS of per-pixel SD; not the standard error of the plot mean"
            ),
        },
        "source_tiles": {
            "total_files": int(len(tiles_df)),
            "unique_spatial_tiles": int(tiles_df["tile_id"].nunique()),
            "files_by_quarter": {
                key: int(value)
                for key, value in tiles_df["quarter"].value_counts().sort_index().items()
            },
            "pixel_width_degree_unique": sorted(
                float(value) for value in tiles_df["pixel_width_degree"].unique()
            ),
            "band_descriptions": [
                str(tiles_df.iloc[0][f"band_{i}"]) for i in range(1, 5)
            ],
        },
        "plots": {
            "count": int(len(plots)),
            "geometry_area_m2_min": float(area_values.min()),
            "geometry_area_m2_median": float(np.median(area_values)),
            "geometry_area_m2_max": float(area_values.max()),
        },
        "extraction_by_quarter": quarter_summary,
        "survey_matched": {
            "valid_wsci_count": int(wide_df["wsci_matched"].notna().sum()),
            "invalid_wsci_count": int(wide_df["wsci_matched"].isna().sum()),
            "coverage_qc_median": float(wide_df["cover_qc_matched"].median()),
            "coverage_qc_below_0_9_count": int(wide_df["cover_qc_matched"].lt(0.9).sum()),
            "survey_quarter_counts": {
                str(key): int(value)
                for key, value in wide_df["survey_quarter"].value_counts(dropna=False).items()
            },
        },
        "coverage_issues": {
            "no_downloaded_source_tile_plot_count": len(no_source_tile_ids),
            "no_downloaded_source_tile_plot_ids": no_source_tile_ids,
            "source_tile_but_all_wsci_nodata_plot_count": len(tile_but_no_wsci_ids),
            "source_tile_but_all_wsci_nodata_plot_ids": tile_but_no_wsci_ids,
            "no_survey_matched_qc_wsci_plot_count": len(no_qc_wsci_ids),
            "no_survey_matched_qc_wsci_plot_ids": no_qc_wsci_ids,
        },
        "interpretation_notes": [
            "wsci_matched uses the WSCI quarter containing the field survey date.",
            "Q4 has no matching field surveys here and is retained only for multi-quarter summaries.",
            "Q2-Q4 differences should not automatically be interpreted as forest structural change.",
            "Aleatoric and epistemic RMS values describe typical per-pixel model uncertainty within a plot.",
        ],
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
    matplotlib.rcParams["font.sans-serif"] = [selected, "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    return selected


def save_diagnostic_figure(wide_df: pd.DataFrame, output_path: str | Path) -> str:
    import matplotlib.pyplot as plt

    font_name = configure_chinese_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)

    matched = wide_df["wsci_matched"].dropna()
    axes[0, 0].hist(matched, bins=30, color="#2B7A78", alpha=0.85, edgecolor="white")
    axes[0, 0].set_title("调查季度匹配的样地 WSCI")
    axes[0, 0].set_xlabel("面积加权 WSCI（Band 4 达到阈值）")
    axes[0, 0].set_ylabel("样地数")

    quarter_arrays = [
        wide_df[f"wsci_qc_{quarter.lower()}"].dropna().to_numpy() for quarter in QUARTERS
    ]
    axes[0, 1].boxplot(quarter_arrays, tick_labels=list(QUARTERS), showfliers=False)
    axes[0, 1].set_title("各季度 WSCI 分布")
    axes[0, 1].set_xlabel("WSCI 季度")
    axes[0, 1].set_ylabel("面积加权 WSCI")

    axes[1, 0].hist(
        wide_df["cover_qc_matched"].dropna(),
        bins=np.linspace(0, 1.02, 27),
        color="#F4A261",
        alpha=0.9,
        edgecolor="white",
    )
    axes[1, 0].axvline(0.9, color="#B22222", linestyle="--", linewidth=1.4)
    axes[1, 0].set_title("调查季度质量像元面积覆盖率")
    axes[1, 0].set_xlabel("样地面积中 Band 4 达到阈值的比例")
    axes[1, 0].set_ylabel("样地数")

    colours = {"Q2": "#457B9D", "Q3": "#E76F51", "Q4": "#2A9D8F"}
    for quarter, subset in wide_df.groupby(wide_df["survey_quarter"].astype(str).str.upper()):
        axes[1, 1].scatter(
            subset["validpred_matched"],
            subset["wsci_matched"],
            s=12,
            alpha=0.5,
            label=quarter,
            color=colours.get(quarter, "#777777"),
        )
    axes[1, 1].set_title("WSCI 与有效预测变量比例")
    axes[1, 1].set_xlabel("Band 4 面积加权均值")
    axes[1, 1].set_ylabel("调查季度匹配 WSCI")
    axes[1, 1].legend(title="调查季度")

    fig.suptitle("WSCI 原始季度分幅与 28.28 m 样地匹配质检", fontsize=15)
    output = Path(output_path)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return font_name


def export_results_to_gdb(
    output_gdb: str | Path,
    source_square_fc: str | Path,
    wide_csv: str | Path,
    long_csv: str | Path,
    overwrite: bool = True,
) -> dict[str, str]:
    """Optionally create WSCI tables and a joined square feature class with ArcPy."""
    if os.environ.get("WSCI_SKIP_ARCPY", "").strip() == "1":
        return {"status": "skipped because WSCI_SKIP_ARCPY=1"}

    import arcpy

    arcpy.env.overwriteOutput = overwrite
    gdb = Path(output_gdb)
    if not gdb.exists():
        arcpy.management.CreateFileGDB(str(gdb.parent), gdb.name)

    wide_table = str(gdb / "wsci_plot_wide_2022")
    long_table = str(gdb / "wsci_plot_quarter_2022")
    output_fc = str(gdb / "plot_metrics_square_wsci_2022")
    for target in (wide_table, long_table, output_fc):
        if arcpy.Exists(target) and overwrite:
            arcpy.management.Delete(target)

    arcpy.conversion.ExportTable(str(wide_csv), wide_table)
    arcpy.conversion.ExportTable(str(long_csv), long_table)
    arcpy.management.CopyFeatures(str(source_square_fc), output_fc)

    existing_fields = {field.name.lower() for field in arcpy.ListFields(output_fc)}
    join_fields = [
        field.name
        for field in arcpy.ListFields(wide_table)
        if field.name.lower() not in existing_fields
        and field.name.lower() not in {"objectid", "plot_no", "survey_quarter"}
    ]
    arcpy.management.JoinField(output_fc, "plot_no", wide_table, "plot_no", join_fields)
    return {
        "status": "created",
        "wide_table": wide_table,
        "long_table": long_table,
        "joined_square_feature_class": output_fc,
    }


def run_pipeline(
    project_root: str | Path,
    wsci_folder_name: str,
    metrics_csv_name: str = "plot_metrics_2022_arcgis.csv",
    plot_gdb_name: str = "plot_metrics_2022.gdb",
    plot_layer_name: str = "plot_metrics_square_2022",
    min_valid_predictor_fraction: float = 0.9,
    export_gdb: bool = True,
    overwrite_gdb_outputs: bool = True,
    progress_every: int = 100,
) -> dict[str, Any]:
    """Run inventory, exact extraction, temporal matching, QA and export."""
    root = Path(project_root).resolve()
    wsci_root = root / wsci_folder_name
    metrics_csv = root / metrics_csv_name
    plot_gdb = root / plot_gdb_name
    source_square_fc = plot_gdb / plot_layer_name

    if not metrics_csv.exists():
        raise FileNotFoundError(metrics_csv)
    if not plot_gdb.exists():
        raise FileNotFoundError(plot_gdb)

    print("1/6 Inventorying original quarterly WSCI tiles ...")
    tiles, tiles_df = inventory_tiles(wsci_root)
    print(
        f"Found {len(tiles)} files: "
        + ", ".join(
            f"{q}={sum(tile.quarter == q for tile in tiles)}" for q in QUARTERS
        )
    )

    print("2/6 Reading exact 28.28 m plot polygons from the File GDB ...")
    plots = read_plot_geometries(plot_gdb, plot_layer_name)
    metrics_df = pd.read_csv(metrics_csv, encoding="utf-8-sig")
    metrics_df["plot_no"] = metrics_df["plot_no"].map(_normalise_plot_no)
    plot_ids_gdb = {plot["plot_no"] for plot in plots}
    plot_ids_csv = set(metrics_df["plot_no"])
    if plot_ids_gdb != plot_ids_csv:
        raise ValueError(
            "Plot IDs differ between the metrics CSV and square feature class: "
            f"GDB-only={len(plot_ids_gdb - plot_ids_csv)}, "
            f"CSV-only={len(plot_ids_csv - plot_ids_gdb)}"
        )
    print(f"Read {len(plots):,} plot polygons.")

    print("3/6 Extracting Q2-Q4 with exact partial-pixel area weights ...")
    long_df = extract_all_plot_quarters(
        plots=plots,
        tiles=tiles,
        min_valid_predictor_fraction=min_valid_predictor_fraction,
        progress_every=progress_every,
    )

    print("4/6 Building survey-quarter and multi-quarter fields ...")
    wide_df = build_wide_table(long_df, metrics_df)
    final_df = metrics_df.merge(
        wide_df.drop(columns=["survey_quarter"]),
        on="plot_no",
        how="left",
        validate="one_to_one",
    )

    inventory_csv = root / "wsci_tile_inventory_2022.csv"
    long_csv = root / "wsci_plot_quarter_area_weighted_2022.csv"
    wide_csv = root / "wsci_plot_wide_2022.csv"
    final_csv = root / "plot_metrics_wsci_2022.csv"
    qc_json = root / "wsci_matching_2022_qc.json"
    figure_path = root / "wsci_matching_2022_distributions.png"

    tiles_df.to_csv(inventory_csv, index=False, encoding="utf-8-sig")
    long_df.to_csv(long_csv, index=False, encoding="utf-8-sig")
    wide_df.to_csv(wide_csv, index=False, encoding="utf-8-sig")
    final_df.to_csv(final_csv, index=False, encoding="utf-8-sig")

    qc = build_qc_summary(
        tiles_df=tiles_df,
        plots=plots,
        long_df=long_df,
        wide_df=wide_df,
        min_valid_predictor_fraction=min_valid_predictor_fraction,
    )

    print("5/6 Saving diagnostics ...")
    font_name = save_diagnostic_figure(wide_df, figure_path)
    qc["matplotlib_font"] = font_name

    gdb_result: dict[str, str] = {"status": "not requested"}
    if export_gdb:
        try:
            gdb_result = export_results_to_gdb(
                output_gdb=plot_gdb,
                source_square_fc=source_square_fc,
                wide_csv=wide_csv,
                long_csv=long_csv,
                overwrite=overwrite_gdb_outputs,
            )
        except Exception as exc:  # CSV outputs remain usable outside an ArcGIS licence session.
            gdb_result = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            warnings.warn(
                "CSV and QA outputs were created, but the optional ArcGIS GDB export failed: "
                f"{exc}"
            )
    qc["gdb_export"] = gdb_result
    with qc_json.open("w", encoding="utf-8") as file:
        json.dump(qc, file, ensure_ascii=False, indent=2, default=_json_default)

    print("6/6 Complete.")
    print(f"Long quarterly table: {long_csv}")
    print(f"Wide WSCI table:       {wide_csv}")
    print(f"Combined metrics:      {final_csv}")
    print(f"QA summary:            {qc_json}")
    print(f"QA figure:             {figure_path}")
    print(f"GDB export status:     {gdb_result.get('status')}")
    return {
        "tiles": tiles_df,
        "long": long_df,
        "wide": wide_df,
        "combined": final_df,
        "qc": qc,
        "paths": {
            "inventory_csv": inventory_csv,
            "long_csv": long_csv,
            "wide_csv": wide_csv,
            "combined_csv": final_csv,
            "qc_json": qc_json,
            "figure": figure_path,
        },
    }


if __name__ == "__main__":
    result = run_pipeline(
        project_root=MODULE_DIR,
        wsci_folder_name=(
            "GEDI L4C Global Waveform Structural Complexity Index (WSCI) "
            "Fusion Product, Version 2"
        ),
        export_gdb=True,
    )
    print(result["wide"][["plot_no", "survey_quarter", "wsci_matched"]].head())
