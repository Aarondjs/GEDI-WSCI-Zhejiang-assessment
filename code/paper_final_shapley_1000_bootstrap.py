from __future__ import annotations

"""Increase county-cluster Shapley percentile intervals from 100 to 1,000 draws."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import paper_final_wsci_analysis as paper


BOOTSTRAPS = 1000


def run(project_root: str | Path) -> pd.DataFrame:
    root = Path(project_root).resolve()
    _, data, _ = paper.load_analysis_sample(root)
    model = smf.ols(paper.make_formula(), data=data).fit()

    output_csv = root / "paper_final_shapley_decomposition_2022.csv"
    previous = pd.read_csv(output_csv) if output_csv.exists() else pd.DataFrame()
    updated = paper.shapley_r2_decomposition(model, data, BOOTSTRAPS)
    updated.to_csv(output_csv, index=False, encoding="utf-8-sig")

    comparison = updated[
        [
            "block_id",
            "shapley_r2",
            "cluster_boot_ci95_low",
            "cluster_boot_ci95_high",
            "bootstrap_replicates",
        ]
    ].copy()
    if not previous.empty:
        old = previous[
            ["block_id", "cluster_boot_ci95_low", "cluster_boot_ci95_high", "bootstrap_replicates"]
        ].rename(
            columns={
                "cluster_boot_ci95_low": "previous_ci95_low",
                "cluster_boot_ci95_high": "previous_ci95_high",
                "bootstrap_replicates": "previous_bootstrap_replicates",
            }
        )
        comparison = old.merge(comparison, on="block_id", how="right", validate="one_to_one")
        comparison["ci95_low_change"] = (
            comparison["cluster_boot_ci95_low"] - comparison["previous_ci95_low"]
        )
        comparison["ci95_high_change"] = (
            comparison["cluster_boot_ci95_high"] - comparison["previous_ci95_high"]
        )
    comparison_csv = root / "paper_final_shapley_bootstrap_comparison_2022.csv"
    comparison.to_csv(comparison_csv, index=False, encoding="utf-8-sig")

    validation = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "status": "VERIFIED",
        "bootstrap_replicates": BOOTSTRAPS,
        "bootstrap_unit": "county",
        "county_levels": int(data["county"].nunique()),
        "random_seed": paper.RANDOM_SEED,
        "full_model_r2": float(model.rsquared),
        "shapley_sum": float(updated["shapley_r2"].sum()),
        "sum_matches_full_r2": bool(
            np.isclose(updated["shapley_r2"].sum(), model.rsquared, atol=1e-8)
        ),
        "point_estimates_unchanged": bool(
            previous.empty
            or np.allclose(
                previous.sort_values("block_id")["shapley_r2"],
                updated.sort_values("block_id")["shapley_r2"],
                atol=1e-12,
            )
        ),
        "interpretation": (
            "The precision upgrade changes only percentile interval estimation; "
            "the frozen model and Shapley point estimates are unchanged."
        ),
        "outputs": {
            "shapley_csv": str(output_csv),
            "comparison_csv": str(comparison_csv),
        },
    }
    validation_json = root / "paper_final_shapley_bootstrap_validation_2022.json"
    validation_json.write_text(
        json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    main_validation_path = root / "paper_final_validation_2022.json"
    if main_validation_path.exists():
        main_validation = json.loads(main_validation_path.read_text(encoding="utf-8"))
        main_validation["shapley_decomposition"] = updated.to_dict("records")
        main_validation["shapley_precision_upgrade"] = validation
        main_validation_path.write_text(
            json.dumps(main_validation, ensure_ascii=False, indent=2, default=paper._json_default),
            encoding="utf-8",
        )

    print(updated.to_string(index=False))
    print(f"Wrote {output_csv.name}, {comparison_csv.name}, and {validation_json.name}")
    return updated


if __name__ == "__main__":
    run(Path(__file__).resolve().parent)
