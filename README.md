# GEDI WSCI Fusion V2 inventory assessment in Zhejiang

This repository contains the Python code used for the inventory-based
assessment of the GEDI L4C Global Waveform Structural Complexity Index (WSCI)
Fusion Product, Version 2, using the 2022 forest inventory in Zhejiang,
subtropical China.

## Privacy and data boundary

This public release contains **code only**. It does not contain:

- plot-centre coordinates or coordinate tables;
- plot identifiers linked to the source inventory;
- the SQLite inventory database, File Geodatabases, or tree-level records;
- WSCI raster tiles or derived plot-level CSV files;
- API keys, personal access tokens, machine-specific paths, or credentials.

Some scripts refer to spatial fields because the reported analysis included a
broad spatial trend, geographic cross-validation, spatial covariance, and
plot-to-pixel support matching. The field names and algorithms are not location
records. Exact values remain in the restricted source data and are never part
of this repository.

Do not place restricted data inside the cloned repository. Use a separate
private working directory and pass it to `code/run_public_pipeline.py`.

## Code-to-analysis map

| Stage | Script | Purpose |
|---|---|---|
| Inventory metrics | `calculate_plot_metrics.py` | Plot-level DBH structure, basal area, stem density, and species metrics from read-only SQLite input |
| Product extraction | `extract_wsci_to_plots.py` | Exact plot-pixel intersection-area weighting of the original quarterly WSCI tiles |
| Initial analysis | `analyze_wsci_plot_relationships.py` | Primary sample, derived variables, correlations, hierarchical models, and validation folds |
| Support sensitivity | `wsci_scale_matching_sensitivity.py` | Area-weighted, centre-pixel, and prespecified positional-perturbation comparison |
| Primary analysis | `paper_final_wsci_analysis.py` | Nonlinear model, block tests, spatial covariance, Shapley decomposition, quarterly stability, and figures |
| Nested models | `paper_final_nested_model_comparison.py` | Quarter-only, inventory-only, terrain/spatial-only, inventory-plus-terrain, and full models |
| Estimator sensitivity | `paper_final_quality_estimator_sensitivity.py` | Quality thresholds, inverse-variance WLS, Huber regression, and alternative tree-structure metrics |
| Partition sensitivity | `paper_final_repeated_spatial_partition_sensitivity.py` | Fifty seeded geographic-fold repetitions and unique-partition summaries |
| Shapley precision | `paper_final_shapley_1000_bootstrap.py` | County-cluster bootstrap intervals using 1,000 replicates |
| Aspect sensitivity | `paper_final_aspect_codebook_analysis.py` | Categorical and circular treatment of the field aspect codebook |

The notebooks used during interactive development are deliberately excluded
because notebook outputs can retain file paths, previews, and embedded data.

## Software environment

The analysis was run with the ArcGIS Pro Python environment recorded in
`docs/software_environment.md`. The statistical scripts use NumPy, pandas,
SciPy, Patsy, statsmodels, and Matplotlib. The geographic extraction scripts
also require the GDAL/OGR and ArcPy components distributed with ArcGIS Pro.
The fold construction used `scipy.cluster.vq.kmeans2`; scikit-learn was not
used.

For the portable statistical dependencies:

```text
python -m pip install -r requirements.txt
```

ArcPy should not be installed with pip. Run the extraction stage from the
ArcGIS Pro Python environment.

## Private working-directory layout

The original scripts preserve the filenames used in the analysis. A private
working directory therefore needs the following inputs:

```text
PRIVATE_WORKDIR/
  inventory_source/                 # restricted source database
  plot_metrics_2022.gdb/            # restricted plot polygons
  WSCI_FUSION_V2_TILES/             # public quarterly ORNL GeoTIFF tiles
```

The source database and plot feature-class paths can be supplied through the
script arguments documented by `--help` or by adapting the filenames in the
private working copy. They must not be copied back into this repository.

## Typical execution

First calculate inventory metrics in a private location:

```text
python code/calculate_plot_metrics.py PRIVATE_DATABASE \
  --output PRIVATE_WORKDIR/plot_metrics_2022.csv \
  --qc-output PRIVATE_WORKDIR/plot_metrics_2022_qc.json
```

Run a statistical stage against the private working directory:

```text
python code/run_public_pipeline.py --project-root PRIVATE_WORKDIR --phase primary
python code/run_public_pipeline.py --project-root PRIVATE_WORKDIR --phase nested
python code/run_public_pipeline.py --project-root PRIVATE_WORKDIR --phase quality
```

Run all statistical stages only after the private input structure has been
prepared:

```text
python code/run_public_pipeline.py --project-root PRIVATE_WORKDIR --phase statistics
```

The 1,000-replicate Shapley analysis and repeated geographic partitions may
take substantially longer than a single model fit.

## Reproducibility checks

`reference/expected_results.json` records selected aggregate values from the
frozen analysis. It contains no plot-level observations. After rerunning the
analysis on authorized data, compare the newly generated aggregate tables with
these values.

Before every GitHub upload, run:

```text
python code/audit_public_release.py
python -m unittest discover -s tests -v
```

A successful audit confirms that the release contains source/documentation
files only and that no common coordinate-bearing or inventory-data file format
has entered the repository. The audit complements, but does not replace, a
manual review of the staged Git commit.

## Interpretation boundary

The models quantify association, inventory correspondence, and predictive
transfer within Zhejiang. They do not identify causal ecological effects or
external-biome accuracy. The inventory attributes are not a three-dimensional
field truth for waveform structural complexity.

## Citation

See `CITATION.cff`. Add the final GitHub URL and archive DOI after the first
public release and before manuscript submission.

## License

The code is released under the MIT License. Restricted inventory data and GEDI
WSCI data are governed by their respective owners and are not covered by this
software license.
