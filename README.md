# 🎗️ Breast Cancer Prediction

Classify a breast tumor as benign or malignant from digitized fine needle aspirate (FNA) measurements. Built with **Streamlit** and **scikit-learn**.

## Features

- Interactive prediction form with sensible default values
- Prediction with probability score
- Insights page: model metrics, feature importance, target distribution, correlation heatmap and dataset explorer
- Single scikit-learn `Pipeline` (imputation, scaling, one-hot encoding and model) saved as one pickle file

## Project Structure

```
Breast_Cancer_Prediction/
│
├── app.py                 # Streamlit web application
├── train_model.py         # Trains the model and saves it to saved_models/
├── requirements.txt       # Python dependencies
├── dataset/
│   └── breast_cancer.csv   # Dataset
├── saved_models/
│   ├── model.pkl          # Trained pipeline
│   └── metrics.json       # Test metrics and feature importance
└── README.md
```

## Setup and Installation

1. **Clone the repository**
   ```
   git clone https://github.com/JOBANPREET20/Breast_Cancer_Prediction.git
   cd Breast_Cancer_Prediction
   ```

2. **Create and activate a virtual environment**
   ```
   python -m venv .venv
   .\.venv\Scripts\activate     # Windows
   source .venv/bin/activate    # Linux/Mac
   ```

3. **Install required packages**
   ```
   pip install -r requirements.txt
   ```

4. **(Optional) Retrain the model**
   ```
   python train_model.py
   ```

5. **Run the application**
   ```
   streamlit run app.py
   ```

## Inputs

- 30 cell-nucleus measurements (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension), each as mean, standard error and worst value

## Model

- **Task:** Binary classification of `diagnosis`
- **Algorithm:** Random Forest Classifier
- **Train/test split:** 80/20 (455 / 114 rows)
- **Most important features:** Worst Area, Worst Concave Points, Worst Perimeter, Worst Radius, Area Error

| Metric | Test score |
|---|---|
| Accuracy | 0.9737 |
| Precision | 1.0000 |
| Recall | 0.9286 |
| F1 Score | 0.9630 |
| ROC AUC | 0.9944 |

## Dataset

[Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) — 569 rows, 31 columns.

## Disclaimer

This project is for educational purposes only and must not be used as medical advice.

## Acknowledgements

- Dataset: Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository
- Streamlit for the interactive web interface
- Scikit-learn for machine learning models
