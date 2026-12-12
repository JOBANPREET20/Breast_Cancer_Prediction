# Model Card — Breast Cancer Prediction

Following Mitchell et al. (2019), *Model Cards for Model Reporting*.

## Model details
- **Developer:** Jobanpreet Gill ([@JOBANPREET20](https://github.com/JOBANPREET20)), 2026.
- **Model:** calibrated Stacking Ensemble, selected from 8 candidates by 5-fold x 3 repeats cross-validated ROC AUC.
- **Hyper-parameters:** tuned with Optuna (30 trials); see `reports/best_params.json`.
- **Output:** calibrated probability of Malignant and a binary decision at threshold 0.487.
- **License:** Apache 2.0.

## Intended use
- **Primary use:** education, research and demonstration of a rigorous ML workflow in clinical diagnosis (oncology, cytology).
- **Out of scope:** clinical diagnosis, triage or treatment decisions; use on populations unlike the training data.

## Factors
- Training population: patients at University of Wisconsin Hospitals, Madison.
- Performance has not been audited across demographic subgroups; subgroup sample sizes are small.

## Metrics
ROC AUC (discrimination), PR AUC (positive-class focus), Brier score and ECE (calibration), sensitivity, specificity, PPV, NPV, F1 and MCC at the chosen threshold. Uncertainty is quantified with 95% bootstrap confidence intervals.

## Training and evaluation data
- Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository — n = 569; 455 training / 114 held-out test rows (stratified, seed 42).
- See [DATASHEET.md](DATASHEET.md).

## Quantitative analysis (held-out test set)
| Metric | Value |
|---|---|
| ROC AUC | 0.996 (95% CI 0.986–1.000) |
| PR AUC | 0.995 (95% CI 0.981–1.000) |
| Brier score | 0.013 (95% CI 0.000–0.034) |
| ECE | 0.016 (95% CI 0.008–0.040) |
| Accuracy | 0.982 (95% CI 0.956–1.000) |
| Balanced accuracy | 0.976 (95% CI 0.938–1.000) |
| Sensitivity | 0.952 (95% CI 0.875–1.000) |
| Specificity | 1.000 (95% CI 1.000–1.000) |
| PPV (precision) | 1.000 (95% CI 1.000–1.000) |
| NPV | 0.973 (95% CI 0.931–1.000) |
| F1 | 0.976 (95% CI 0.933–1.000) |
| MCC | 0.963 (95% CI 0.904–1.000) |

## Ethical considerations
- 569 cases from one institution, digitised in the early 1990s; modern imaging pipelines may produce different feature distributions.
- The 30 features are highly collinear (mean / SE / worst of the same nuclear measurements).
- Intended for education and research; it is not a substitute for histopathology.

## Caveats and recommendations
- Internal validation only; validate externally before any real-world use.
- Re-check calibration and the decision threshold when applying to a new population.
- SHAP values explain model behaviour, not causal mechanisms.
