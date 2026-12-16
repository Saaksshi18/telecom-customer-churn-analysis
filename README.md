# Telecom Customer Churn Analysis

A Python machine learning project that analyzes telecom customer data, predicts churn using classification models, and explains individual predictions with SHAP.

## Application Screenshots

### Dashboard
![Dashboard](screenshots/dashboard.png)

### Customer Input
![Customer Input](screenshots/customer-input.png)

### Churn Prediction and SHAP Explanation
![Prediction and SHAP](screenshots/prediction-shap.png)

### Model Information
![Model Information](screenshots/model-information.png)

## Run locally

```bash
git clone https://github.com/Saaksshi18/telecom-customer-churn-analysis.git
cd telecom-customer-churn-analysis

python -m venv venv
venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

The application expects the trained model files in `models/`. See [Model files](#model-files) if they are not included in your clone.

## What the project does

- Cleans and explores the Telco Customer Churn dataset.
- Examines churn patterns across customer, contract, service, and billing attributes.
- Trains and compares four classification models.
- Uses a validation set to select a classification threshold.
- Explains model predictions using SHAP.
- Provides a Streamlit interface for customer-level churn prediction.

## Dataset

The project uses the IBM Telco Customer Churn dataset.

| Detail | Value |
|---|---:|
| Customer records | 7,043 |
| Original columns | 21 |
| Churned customers | 1,869 |
| Non-churned customers | 5,174 |
| Overall churn rate | 26.54% |
| Target | `Churn` |

The target is binary: `Yes` indicates churn and `No` indicates that the customer stayed.

## Analysis

The exploratory analysis examined customer demographics, tenure, contract type, internet services, support services, and payment methods.

Some observed patterns:

- Month-to-month customers had a churn rate of approximately 42.7%.
- Customers with 0–12 months of tenure had a churn rate of approximately 47.44%.
- Fiber optic customers had a churn rate of approximately 41.89%.
- Customers without online security had a churn rate of approximately 41.77%.
- Customers without technical support had a churn rate of approximately 41.64%.
- Electronic check users had a churn rate of approximately 45.29%.

These are associations in this dataset, not evidence that any individual service or contract choice causes churn.

## Models and evaluation

I trained and compared Logistic Regression, Decision Tree, Random Forest, and XGBoost.

The models were evaluated on a held-out test set using accuracy, precision, recall, F1-score, and ROC-AUC.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 80.55% | 65.72% | 55.88% | 60.40% | 84.21% |
| Decision Tree | 72.11% | 47.55% | 49.20% | 48.36% | 64.77% |
| Random Forest | 78.35% | 61.86% | 48.13% | 54.14% | 82.06% |
| XGBoost | 80.62% | 67.12% | 52.94% | 59.19% | 84.57% |

XGBoost was selected for final evaluation after validation-based threshold exploration.

### Final XGBoost results

The threshold was selected using the validation set and set to `0.35`. The final model was retrained on the full training split and evaluated on the untouched test split.

| Metric | Test score |
|---|---:|
| Accuracy | 77.79% |
| Precision | 56.42% |
| Recall | 71.66% |
| F1-score | 63.13% |
| ROC-AUC | 84.57% |

The lower threshold increased churn recall compared with the default threshold of 0.50, at the cost of lower precision. The model identifies more actual churners, but also flags more customers who do not churn.

## Model explainability

I used SHAP to inspect both overall feature importance and individual predictions.

The analysis included:
- A beeswarm plot showing the direction and distribution of feature contributions.
- A bar plot ranking features by mean absolute SHAP value.
- A waterfall plot explaining one customer's prediction.

Month-to-month contract, tenure, monthly charges, online security, fiber optic service, and technical support were among the important features.

The Streamlit application also calculates SHAP contributions for submitted customer details. Positive contributions push the model output towards churn; negative contributions push it away. These values explain model behavior and do not establish causation.

## Application

The Streamlit application accepts customer details and displays:

- Predicted churn probability.
- Classification using the selected threshold.
- Contract and tenure information.
- Customer-specific SHAP contributions.

Screenshots:

Add screenshots to a `screenshots/` directory and link them here.

```markdown
![Dashboard](screenshots/dashboard.png)
![Prediction](screenshots/prediction.png)
![SHAP explanation](screenshots/shap-explanation.png)
```

## Project structure

```text
telecom-churn-analysis/
├── app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning_preprocessing.ipynb
│   ├── 03_exploratory_data_analysis.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_model_building.ipynb
│   └── 06_model_evaluation.ipynb
├── requirements.txt
└── README.md
```

## Model files

The application loads these files from the `models/` directory:

```text
models/
├── final_xgboost_model.pkl
└── churn_threshold.pkl
```

The model file contains the fitted preprocessing pipeline and XGBoost classifier. The threshold file stores the validation-selected classification threshold.

If these files are not present in the repository clone, place the corresponding saved artifacts in `models/` before running the application.

## Limitations and caveats

- The model was evaluated on one held-out split of the IBM Telco dataset. Results may differ on new customer populations.
- Churn recall is 71.66%, so the model misses some actual churners.
- Precision is 56.42%, so some customers flagged for retention may not actually churn.
- The 0.35 threshold reflects a recall-oriented trade-off, not a universal business optimum.
- SHAP explains the model's predictions; it does not identify causal reasons for customer churn.
- The application is a portfolio project and has not been validated as a production customer-retention system.

## Why I built this

I wanted to work through a complete machine learning workflow using a practical business problem: identifying telecom customers who may leave. The project gave me experience with data cleaning, EDA, classification, threshold selection, model evaluation, explainability, and building a small application around a trained model.

**Repository:** [Saaksshi18/telecom-customer-churn-analysis](https://github.com/Saaksshi18/telecom-customer-churn-analysis)