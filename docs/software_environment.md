# Recorded software environment

The principal analysis was run in the ArcGIS Pro Python environment inspected
on 31 August 2026.

| Component | Recorded version | Role |
|---|---:|---|
| Python | 3.13.7 | Runtime |
| NumPy | 2.2.0 | Numerical arrays and linear algebra |
| pandas | 2.3.0 | Tabular processing |
| SciPy | 1.14.1 | Statistics, spatial trees, and `kmeans2` geographic folds |
| Patsy | 1.0.1 | Formula design matrices and natural cubic splines |
| statsmodels | 0.14.5 | OLS, WLS, Huber regression, and robust covariance |
| Matplotlib | 3.9.4 | Deterministic figures |

The raster and File Geodatabase stages were run with the GDAL/OGR and ArcPy
libraries bundled with ArcGIS Pro. Those proprietary/runtime-coupled
components are not pinned in `requirements.txt`; use the matching ArcGIS Pro
Python environment for those stages.

The geographic folds were produced by `scipy.cluster.vq.kmeans2` with the
reported fixed seeds. The installed ArcGIS Pro environment did not contain
scikit-learn, and scikit-learn was not used by this workflow.
