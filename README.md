# ChurnSense — Telecom Customer Churn Prediction & Analytics

ChurnSense is an end-to-end machine-learning portfolio project for predicting telecom customer churn and exploring customer segments. It combines a scikit-learn classification pipeline with a multi-page Streamlit application for individual predictions, batch CSV scoring, and interactive churn analytics.

## Project Features

- **Customer overview:** Explore the telecom customer dataset and key churn indicators.
- **Individual prediction:** Enter a customer's service and account details to estimate churn.
- **Batch prediction:** Upload a CSV containing multiple customers, generate predictions, and download the results.
- **Analytics dashboard:** Explore predicted churn distributions and compare customer segments, tenure, and monthly charges.
- **Model explainability:** The development notebook includes SHAP-based feature explanations.
- **Reusable ML pipeline:** Numerical and categorical preprocessing are bundled with the classifier.

## Dataset

The project uses the **Telco Customer Churn** dataset, stored in:

`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`

The dataset contains **7,043 customer records** and 21 columns, including the target `Churn` and customer identifier `customerID`. The notebook reports an overall churn rate of approximately **26.54%**.

### Model input features

The model uses 19 customer attributes:

| Category | Features |
|---|---|
| Demographic / account | `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure` |
| Phone services | `PhoneService`, `MultipleLines` |
| Internet and add-on services | `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| Billing and contract | `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |

The identifier `customerID` is not used as a predictive feature.

## Machine-Learning Workflow

The development notebook is `notebooks/Churn Prediction.ipynb`.

1. Load and inspect the customer churn dataset.
2. Explore churn distribution and customer characteristics through exploratory data analysis.
3. Identify numerical and categorical features.
4. Build preprocessing pipelines:
   - Numerical features: median imputation and standard scaling.
   - Categorical features: most-frequent imputation and one-hot encoding.
5. Split the data into training and test sets.
6. Train and compare Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost classifiers.
7. Evaluate models using precision, recall, F1-score, ROC-AUC, classification reports, and confusion matrices.
8. Select and tune candidate models.
9. Use SHAP to explore feature contributions for the Logistic Regression model.
10. Save the fitted preprocessing-and-classification pipeline as `churn_model_v1.pkl`.

The separate reusable training code in `src/` provides another pipeline implementation, using a `ColumnTransformer` and class-weighted Logistic Regression.

## Model Evaluation

The notebook's recorded test-set results for its initial model comparison are:

| Model | Precision (Churn) | Recall (Churn) | F1-score (Churn) | ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.504 | **0.783** | 0.614 | **0.841** |
| Decision Tree | 0.526 | 0.757 | **0.621** | 0.832 |
| Random Forest | 0.506 | 0.783 | 0.615 | 0.839 |
| Gradient Boosting | **0.670** | 0.537 | 0.596 | 0.844 |
| XGBoost | 0.664 | 0.535 | 0.593 | 0.844 |

The Logistic Regression classification report records an overall accuracy of approximately **74%**. Its churn recall of approximately **78%** means it identifies a relatively high share of churn cases, while its churn precision of approximately **50%** indicates that many flagged customers did not churn in the test set.

These results reflect the notebook's recorded experiment and should not be assumed to describe every model artifact or a future deployment. The best model depends on the business trade-off between missed churners and unnecessary retention interventions.

## Streamlit Application

The primary application entry point is **`app/streamlit_app.py`**. It uses Streamlit's navigation framework to provide four sections:

### 1. Overview

The home page presents a customer churn overview using the included dataset, key performance indicators, and interactive charts.

### 2. Predict Churn

Enter one customer's demographic, account, contract, billing, and service information to obtain a churn prediction.

### 3. Batch Prediction

Upload a CSV containing the 19 required model input features. The application:

- Checks that required columns are present.
- Converts numeric fields to numeric values.
- Generates churn predictions.
- Adds a predicted churn status and, when available, churn probability.
- Provides a downloadable CSV with the prediction results.

### 4. Analytics

Upload customer records to explore:

- Predicted churn and non-churn counts.
- Predicted churn rate and average predicted churn probability.
- Predicted churn across contract, internet service, payment method, paperless billing, partner status, and dependent status.
- Predicted churn by tenure group.
- Monthly charge distributions by predicted churn status.
- Comparison with actual churn labels when a `Churn` column is supplied.

**Important distinction:** Analytics based on model predictions describe predicted churn, not confirmed future churn. Actual-versus-predicted comparisons require labeled records.

## Repository Structure

```text
ChurnSense/
├── app.py                         # Simple introductory Streamlit page
├── app/
│   ├── streamlit_app.py           # Primary multi-page app entry point
│   ├── home.py                    # Customer overview dashboard
│   ├── theme.py                   # Shared application theme
│   └── pages/
│       ├── 01_predict.py          # Individual churn prediction
│       ├── 02_batch.py            # Batch CSV prediction
│       └── 03_analytics.py        # Analytics dashboard
├── pages/                         # Earlier Streamlit page implementation
├── src/
│   ├── preprocessing.py           # Reusable preprocessing pipeline
│   ├── model.py                   # Model loading and prediction helpers
│   ├── train.py                   # Model training script
│   └── utils.py                   # Data utility functions
├── notebooks/
│   └── Churn Prediction.ipynb     # EDA, model comparison, tuning and SHAP
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── models/
│   └── churn_model_v1.pkl         # Model pipeline used by the app
├── tests/
│   ├── test_model.py
│   └── test_pipeline.py
├── .streamlit/
│   └── config.toml
├── requirements.txt
├── .gitignore
└── README.md
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/anikettiwari670-alt/ChurnSense.git
cd ChurnSense
```

### 2. Create and activate a virtual environment

**Windows**
```bash
python -m venv .venv
.venv\\Scripts\\activate
```

**macOS / Linux**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the primary Streamlit application

Run this command from the repository root:

```bash
streamlit run app/streamlit_app.py
```

The local application URL is usually `http://localhost:8501`.

> The root-level `app.py` is a separate introductory page. For the complete application with navigation, use `app/streamlit_app.py`.

## Train the Model

The reusable training script is:

```bash
python -m src.train
```

It reads the dataset from the `data/` directory, performs a stratified 80:20 train/test split, fits a preprocessing and Logistic Regression pipeline, prints a classification report and probability-based ROC-AUC, and saves a model artifact.

**Artifact naming note:** The current `src/train.py` saves a new model as `models/churn_model_v2.pkl`, whereas the Streamlit application pages load `models/churn_model_v1.pkl`. Training the model does not automatically replace the model used by the app. Review and deliberately update the app's model path if you intend to deploy the newly trained v2 artifact.

## Run Tests

The repository includes model and pipeline tests under `tests/`. Run them from the project root:

```bash
pytest
```

If pytest is not installed in your environment:

```bash
pip install pytest
```

## Technology Stack

- **Python** — programming language
- **Pandas, NumPy** — data handling and numerical operations
- **Scikit-learn** — preprocessing, classification pipelines, model evaluation
- **Joblib** — model serialization
- **Streamlit** — interactive web application
- **Plotly** — interactive analytics visualizations
- **Matplotlib, Seaborn** — exploratory data visualizations
- **SHAP** — model explainability in the notebook

## Limitations and Responsible Use

- The dataset is a historical sample and may not represent current customers or telecom markets.
- Churn predictions are estimates, not guarantees that a customer will leave.
- Model performance can change across customer populations, time periods, and service providers.
- The notebook's reported metrics should be reproduced against a clearly documented test set before operational use.
- Review false positives, false negatives, probability calibration, and decision thresholds before using predictions to guide retention campaigns.
- Protect customer data. Do not upload personally identifiable or confidential customer records to an untrusted deployment.
- Only load serialized model files from trusted sources; Joblib/pickle artifacts can execute code when loaded.

ChurnSense is intended for learning, portfolio demonstration, and exploratory analysis. It is not a substitute for business validation or a production model governance process.

## Future Improvements

- Consolidate the legacy root-level `app.py` and earlier `pages/` implementation with the primary `app/` application.
- Make the active model artifact path configurable and consistent between training and inference.
- Add model versioning and record evaluation metrics in a reproducible metadata file.
- Add probability calibration and business-cost-based threshold selection.
- Add automated tests for input validation, batch predictions, and Streamlit pages.
- Add temporal validation to evaluate how well the model generalizes to future customer cohorts.
- Document deployment configuration and provide a public demo link if one is available.

---

*ChurnSense — Telecom Customer Churn Prediction & Analytics.*
