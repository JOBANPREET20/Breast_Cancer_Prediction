# Datasheet — Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository

Following Gebru et al. (2021), *Datasheets for Datasets*. Facts are from the public source; this repository did not collect any data.

## Motivation
- **Purpose:** public benchmark for clinical diagnosis (oncology, cytology).
- **Source:** [https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).

## Composition
- **Instances:** 569 rows; each row is one patient.
- **Target:** `diagnosis` — 37.3% positive (Malignant).
- **Population:** patients at University of Wisconsin Hospitals, Madison.
- **Missing data:** 0.0% of feature cells overall.

| Column | Description | Type | Missing |
|---|---|---|---|
| `mean_radius` | Mean Radius | numeric | 0.0% |
| `mean_texture` | Mean Texture | numeric | 0.0% |
| `mean_perimeter` | Mean Perimeter | numeric | 0.0% |
| `mean_area` | Mean Area | numeric | 0.0% |
| `mean_smoothness` | Mean Smoothness | numeric | 0.0% |
| `mean_compactness` | Mean Compactness | numeric | 0.0% |
| `mean_concavity` | Mean Concavity | numeric | 0.0% |
| `mean_concave_points` | Mean Concave Points | numeric | 0.0% |
| `mean_symmetry` | Mean Symmetry | numeric | 0.0% |
| `mean_fractal_dimension` | Mean Fractal Dimension | numeric | 0.0% |
| `radius_error` | Radius Error | numeric | 0.0% |
| `texture_error` | Texture Error | numeric | 0.0% |
| `perimeter_error` | Perimeter Error | numeric | 0.0% |
| `area_error` | Area Error | numeric | 0.0% |
| `smoothness_error` | Smoothness Error | numeric | 0.0% |
| `compactness_error` | Compactness Error | numeric | 0.0% |
| `concavity_error` | Concavity Error | numeric | 0.0% |
| `concave_points_error` | Concave Points Error | numeric | 0.0% |
| `symmetry_error` | Symmetry Error | numeric | 0.0% |
| `fractal_dimension_error` | Fractal Dimension Error | numeric | 0.0% |
| `worst_radius` | Worst Radius | numeric | 0.0% |
| `worst_texture` | Worst Texture | numeric | 0.0% |
| `worst_perimeter` | Worst Perimeter | numeric | 0.0% |
| `worst_area` | Worst Area | numeric | 0.0% |
| `worst_smoothness` | Worst Smoothness | numeric | 0.0% |
| `worst_compactness` | Worst Compactness | numeric | 0.0% |
| `worst_concavity` | Worst Concavity | numeric | 0.0% |
| `worst_concave_points` | Worst Concave Points | numeric | 0.0% |
| `worst_symmetry` | Worst Symmetry | numeric | 0.0% |
| `worst_fractal_dimension` | Worst Fractal Dimension | numeric | 0.0% |

## Collection process
See the original source and citation. Collection protocol, consent and sampling are as documented by the dataset authors.

## Preprocessing in this repository
- Target mapped to 0/1 (`{'M': 1, 'B': 0}`); rows with missing target and exact duplicate records dropped (so duplicates cannot straddle train/test or CV folds).
- Imputation, scaling and encoding happen inside the model pipeline (see `src/features.py`); the raw CSV in `dataset/` is unchanged.

## Uses and known limitations
- 569 cases from one institution, digitised in the early 1990s; modern imaging pipelines may produce different feature distributions.
- The 30 features are highly collinear (mean / SE / worst of the same nuclear measurements).
- Intended for education and research; it is not a substitute for histopathology.

## Distribution and maintenance
Redistributed here for reproducibility under the source's terms. Please cite the original authors:

```bibtex
@inproceedings{street1993nuclear,
  author = {Street, W. Nick and Wolberg, William H. and Mangasarian, Olvi L.},
  title = {Nuclear feature extraction for breast tumor diagnosis},
  booktitle = {Biomedical Image Processing and Biomedical Visualization},
  series = {Proc. SPIE},
  volume = {1905},
  pages = {861--870},
  year = {1993},
  doi = {10.1117/12.148698}
}
```
