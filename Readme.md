# End-to-End Retail Demand Forecasting Pipeline

An end-to-end machine learning and MLOps pipeline for fresh produce demand forecasting, moving from unsupervised segmentation and horizon-based forecasting to explainable store-level modeling, interactive dashboards, and production drift monitoring.

> **Data Confidentiality Notice:** This repository contains only the source code, notebooks, architecture, and methodological documentation developed during the project. Proprietary operational datasets, raw/processed `.parquet` files, and confidential retail identifiers are excluded in accordance with data privacy guidelines.

---

## Project Overview

Forecasting daily demand for fresh fruit and vegetables presents a classic retail operations challenge with asymmetric error costs:
* **Over-forecasting** leads to food spoilage, shrinkage, and write-offs.
* **Under-forecasting** causes out-of-stocks, empty shelves, and lost revenue.

Rather than treating modeling techniques in isolation, this project connects each stage into a cohesive retail workflow—starting from product and store segmentation (`week_2`) through distribution-center and store-level forecasting (`week_3` & `week_4`) to production monitoring and drift-triggered retraining (`week_5`).

---

## Repository Structure

```text
├── Readme.md
├── app.py                    # Interactive Streamlit Cluster Explorer (if applicable)
├── week_1/
│   ├── week_1.md             # Just a readme file about this week 
├── week_2/
│   ├── week_2.ipynb          # Article & store behavioral clustering (K-Means & Hierarchical)
├── week_3/
│   └── week_3.ipynb          # Aggregated univariate forecasting (T+2 & T+7 horizons) + MLflow
├── week_4/
│   └── week_4.ipynb          # Store-article multivariate forecasting (T+3) + SHAP explainability
└── week_5/
    └── week_5.ipynb          # Deployment dashboard, data/prediction drift detection & retraining
```

---

## Pipeline Stages & Key Methodology

### Week 2 — Unsupervised Segmentation & Exploration (`week_2/week_2.ipynb`)
* **Objective:** Group fresh produce articles and retail stores into interpretable behavioral archetypes without relying on raw sales volumes (which differ across weight-based `KG` and unit-based `ST` items).
* **Feature Engineering:** Engineered unit-free behavioral dynamics (daily volatility, seasonality strength, summer-to-winter ratio, weekend ratio, promotion share, promotion uplift, and multi-year trend growth) alongside normalized store demand/price indices, log transforms, iterative correlation pruning ($|r| > 0.85$), and z-score standardization.
* **Modeling & Validation:** Tuned **K-Means** (`k-means++`, multi-start restarts) using Silhouette, Davies–Bouldin, Calinski–Harabasz, and minimum cluster size guardrails, and cross-validated against **Agglomerative Hierarchical Clustering** (`ward` and `average` linkages, cophenetic correlation, ARI/NMI).
* **Delivery:** Exported lightweight aggregated artifacts to power an interactive Streamlit explorer.

### Week 3 — Aggregated Univariate Demand Forecasting (`week_3/week_3.ipynb`)
* **Objective:** Forecast total daily network demand per article at **T+2** and **T+7** horizons to mirror distribution-center replenishment lead times.
* **Methodology:** Benchmarked statistical/baseline methods against machine learning models across distinct behavioral product archetypes (everyday staples, low-promo niche items, and strongly seasonal spikers).
* **Experiment Tracking:** Logged runs, parameters, and retail-specific accuracy/bias metrics (such as WMAPE and forecast bias) in **MLflow**.

### Week 4 — Local Multivariate Forecasting & Explainability (`week_4/week_4.ipynb`)
* **Objective:** Predict granular store-by-article demand at a **T+3** horizon using calendar, pricing, and promotional drivers.
* **Feature Selection & Modeling:** Engineered lag/rolling features, price/promotion indicators, and holiday effects; performed systematic feature selection to prevent leakage and overfitting.
* **Explainability:** Applied **SHAP** to interpret feature contributions across different product archetypes and store profiles.

### Week 5 — Deployment & Model Monitoring (`week_5/week_5.ipynb`)
* **Objective:** Operationalize forecasts into a stakeholder-facing interface with automated reliability checks.
* **Monitoring & Retraining:** Implemented input feature drift and prediction/error drift detection, paired with a backtested retraining strategy to keep models calibrated across seasonal shifts.

---

## Tech Stack

* **Data & Scientific Computing:** Python, `pandas`, `numpy`, `scipy`
* **Machine Learning & Explainability:** `scikit-learn`, gradient boosting frameworks, `shap`
* **Experiment Tracking & Visualization:** `mlflow`, `matplotlib`, `seaborn`, `streamlit`

---

## Setup & Usage

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd <your-repo-name>
   ```
2. **Install dependencies:**
   ```bash
   pip install pandas numpy scikit-learn scipy matplotlib seaborn shap mlflow streamlit
   ```
3. **Note on Data:** To run the notebooks locally, supply a compatible schema-matched dataset in your local data directory (ignored via `.gitignore` to ensure no confidential data is committed).