from __future__ import annotations

"""Submission-stage nested model comparison for the WSCI manuscript.

The frozen df=4 full model, sample, and validation folds are unchanged.  The
additional models separate inventory-only correspondence from terrain/spatial
predictive structure.  Their R2 values are descriptive/predictive and are not a
causal partition of WSCI or of the Fusion V2 predictor architecture.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import paper_final_wsci_analysis as paper


QUARTER = "C(survey_quarter, Treatment(reference='Q2'))"
FIELD_CONTEXT = (
    "z_crown + C(age_group, Treatment(reference=1)) + "
    "C(origin_class, Treatment(reference='planted'))"
)


def model_specifications() -> dict[str, tuple[str, str, str]]:
    components = paper.formula_components(paper.SPLINE_DF)
    inventory = " + ".join(
        [
            FIELD_CONTEXT,
            components["tree_structure"],
            components["mean_height"],
            components["species"],
        ]
    )
    terrain = components["terrain"]
    spatial = components["spatial"]
    return {
        "quarter_only": (
            "Quarter only",
            f"wsci_matched ~ {QUARTER}",
            "Common temporal control only",
        ),
        "inventory_only": (
            "Inventory only",
            f"wsci_matched ~ {QUARTER} + {inventory}",
            "Independent inventory correspondence without explicit terrain or location",
        ),
        "terrain_spatial_only": (
            "Terrain + spatial only",
            f"wsci_matched ~ {QUARTER} + {terrain} + {spatial}",
            "Terrain and broad geographic structure without inventory attributes",
        ),
        "inventory_terrain": (
            "Inventory + terrain",
            f"wsci_matched ~ {QUARTER} + {inventory} + {terrain}",
            "Inventory correspondence after adding terrain but before broad spatial trend",
        ),
        "full": (
            "Full model (frozen primary specification)",
            paper.make_formula(),
            "Frozen primary df=4 model",
        ),
    }


def run(project_root: str | Path) -> pd.DataFrame:
    root = Path(project_root).resolve()
    _, data, metadata = paper.load_analysis_sample(root)
    specifications = model_specifications()
    rows: list[dict[str, Any]] = []

    for model_id, (label, formula, interpretation) in specifications.items():
        model = smf.ols(formula, data=data).fit()
        cv = paper.cross_validate_formula(data, formula, "wsci_matched")
        rows.append(
            {
                "model_id": model_id,
                "model_label": label,
                "interpretation": interpretation,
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

    result = pd.DataFrame(rows)
    indexed = result.set_index("model_id")
    full = indexed.loc["full"]
    result["delta_r2_vs_quarter_only"] = result["r2"] - indexed.loc["quarter_only", "r2"]
    result["delta_spatial_cv_r2_vs_quarter_only"] = (
        result["spatial_cv_r2"] - indexed.loc["quarter_only", "spatial_cv_r2"]
    )
    result["gap_to_full_r2"] = full["r2"] - result["r2"]
    result["gap_to_full_spatial_cv_r2"] = full["spatial_cv_r2"] - result["spatial_cv_r2"]

    expected = {
        "n": 1129,
        "adjusted_r2": 0.6606178550765656,
        "spatial_cv_r2": 0.6259875659971692,
    }
    if int(full["n"]) != expected["n"]:
        raise AssertionError(f"Frozen sample changed: {int(full['n'])} != {expected['n']}")
    if not np.isclose(full["adjusted_r2"], expected["adjusted_r2"], atol=1e-12):
        raise AssertionError("Frozen full-model adjusted R2 changed")
    if not np.isclose(full["spatial_cv_r2"], expected["spatial_cv_r2"], atol=1e-12):
        raise AssertionError("Frozen full-model spatial-CV R2 changed")
    if not (full["r2"] >= result["r2"] - 1e-12).all():
        raise AssertionError("A reduced model exceeded the nested full-model in-sample R2")

    csv_path = root / "paper_final_nested_model_comparison_2022.csv"
    json_path = root / "paper_final_nested_model_comparison_2022.json"
    result.to_csv(csv_path, index=False, encoding="utf-8-sig")

    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "VERIFIED",
        "scope": (
            "Submission-stage nested comparison; the frozen primary sample, df=4 full model, "
            "and validation folds were not changed."
        ),
        "population": {
            "n": int(len(data)),
            "counties": int(data["county"].nunique()),
            "random_folds": int(data["random_fold"].nunique()),
            "spatial_folds": int(data["spatial_fold"].nunique()),
            "source_metadata": metadata,
        },
        "models": result.to_dict("records"),
        "key_comparisons": {
            "inventory_only_spatial_cv_r2": float(indexed.loc["inventory_only", "spatial_cv_r2"]),
            "terrain_spatial_only_spatial_cv_r2": float(
                indexed.loc["terrain_spatial_only", "spatial_cv_r2"]
            ),
            "inventory_terrain_spatial_cv_r2": float(
                indexed.loc["inventory_terrain", "spatial_cv_r2"]
            ),
            "full_spatial_cv_r2": float(full["spatial_cv_r2"]),
            "inventory_unique_in_sample_r2_beyond_terrain_spatial": float(
                full["r2"] - indexed.loc["terrain_spatial_only", "r2"]
            ),
            "terrain_spatial_unique_in_sample_r2_beyond_inventory": float(
                full["r2"] - indexed.loc["inventory_only", "r2"]
            ),
        },
        "interpretation_boundary": [
            "The models quantify predictive correspondence, not causal attribution.",
            "Inventory, terrain, and geography share explanatory information, so model R2 values are not additive.",
            "Spatial-CV differences compare transfer performance under the frozen folds and are not variance components.",
            "The new reduced models do not replace or reselect the frozen full specification.",
        ],
    }
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=paper._json_default),
        encoding="utf-8",
    )
    print(result[["model_id", "adjusted_r2", "spatial_cv_r2", "spatial_cv_rmse"]].to_string(index=False))
    print(f"Wrote {csv_path.name} and {json_path.name}")
    return result


if __name__ == "__main__":
    run(Path(__file__).resolve().parent)
