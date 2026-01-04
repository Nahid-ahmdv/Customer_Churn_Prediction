# **Customer Churn Prediction (from baselines to an interpretable Random Forest)**


In this project I built an end-to-end **customer churn prediction** workflow around a practical retention question:

> “Who should we contact first, given limited retention budget and imperfect predictions?”

Using the **Telco Customer Churn** dataset, the notebook walks from simple baselines to a tuned Random Forest, then focuses on **operational evaluation** (top‑k targeting and threshold tuning) and **interpretability artifacts** (feature importance, permutation importance, SHAP, and a stakeholder-friendly shallow tree).

## **Installation**

This project is notebook-driven. The notebook imports the following Python packages:

- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `shap`

Install them with pip:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn shap
```

You’ll also need a way to run Jupyter notebooks (e.g., Jupyter Notebook or JupyterLab).

## **Usage**

1. Open the main notebook:

- `main.ipynb`

2. Make sure the dataset is available at the path expected by the notebook:

- `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`

The notebook includes a best-effort download fallback (requires internet):

```python
DATA_DIR = Path("data")
DATA_PATH = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

if not DATA_PATH.exists():
    DATA_DIR.mkdir(exist_ok=True, parents=True)
    url = "https://huggingface.co/spaces/Wenny/Telco-Customer-Churn/raw/main/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    from urllib.request import urlopen
    with urlopen(url, timeout=30) as resp:
        DATA_PATH.write_bytes(resp.read())

df = pd.read_csv(DATA_PATH)
```

3. Run the notebook top-to-bottom.

What you can expect as outputs:

- Dataset sanity checks and cleaning steps (including fixing blank `TotalCharges`)
- EDA plots/tables showing churn signals in numeric and categorical features
- Model training + tuning for multiple classifiers
- Evaluation tables + precision–recall curves
- Top‑k targeting metrics (“contact the riskiest 10%”)
- Threshold tuning examples (F1 and simple cost-based policy)
- Interpretation artifacts (feature importance, permutation importance, SHAP, shallow decision tree)

## **Features**

Implemented directly in the notebook:

- **Leakage-safe preprocessing** via `Pipeline` + `ColumnTransformer`
- Target cleaning/encoding: `Churn` (Yes/No → 1/0)
- Dataset-specific fixes:
  - Blank `TotalCharges` coerced to numeric (`NaN`)
  - `customerID` dropped (identifier)
  - `SeniorCitizen` treated as a categorical segment (0/1 → Yes/No)
- Model progression:
  - `DummyClassifier` (majority baseline)
  - **Logistic Regression** (tuned; interpretable baseline)
  - **KNN** (scaled vs unscaled; tuned)
  - **TruncatedSVD + KNN** (dimensionality reduction + distance model)
  - **Decision Tree** (tuned + diagnostics)
  - **Random Forest** (tuned; best-by-AUC in the provided run)
- Evaluation focused on imbalanced churn:
  - ROC‑AUC, precision/recall, F1
  - **Top‑k retention targeting** (precision@k and recall@k)
  - Threshold tuning: maximize F1 vs minimize a simple cost (FN vs FP)
- Interpretability:
  - Tree/forest feature importance (including aggregation back to original features)
  - Permutation importance (ΔROC‑AUC)
  - **SHAP** global + dependence plots (Random Forest)
  - A shallow “story tree” visualization for stakeholders

## **Data Description**

The notebook uses the Telco churn CSV with feature groups like:

- **Demographics:** `gender`, `SeniorCitizen`, `Partner`, `Dependents`
- **Account / tenure:** `tenure`, `Contract`, `PaymentMethod`, `PaperlessBilling`
- **Services:** `InternetService` and add-ons such as `OnlineSecurity`, `TechSupport`, streaming features
- **Billing:** `MonthlyCharges`, `TotalCharges`
- **Target:** `Churn` (Yes/No)

In the provided notebook run, the split is:

- Train: `(5634, 19)`
- Test: `(1409, 19)`

After one-hot encoding, the (scaled) encoded feature matrix has **46** columns:

- `Encoded feature matrix shape: (5634, 46)`

## **Methodology / Approach**  

### **1) Problem framing**

The notebook frames churn prediction as an operational task: **prioritize outreach** under budget/capacity constraints, not just maximize accuracy.

### **2) Cleaning and preprocessing**

- Stratified train/test split (80/20) with `RANDOM_STATE = 42`
- Numeric pipeline: `SimpleImputer(strategy="median")` → optional `StandardScaler()`
- Categorical pipeline: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`
- Two main preprocessors:
  - `preprocess_scaled` (distance/linear models)
  - `preprocess_unscaled` (tree models)
- A linear-friendly variant:
  - `preprocess_scaled_lr` drops `TotalCharges` (as shown in notebook output: `Dropping for linear models: ['TotalCharges']`)

### **3) Modeling and tuning**

- Cross-validation uses `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- Logistic Regression is tuned over `C` (log-spaced grid)
- KNN is tuned (neighbors, distance power `p`, weights, metric) and compared scaled vs unscaled
- Decision Tree uses `class_weight="balanced"` and is tuned across depth and split/leaf constraints
- Random Forest uses `class_weight="balanced_subsample"` and is tuned via randomized search over common RF hyperparameters

### **4) Evaluation and decision support**

The notebook reports:

- Standard metrics (ROC‑AUC, precision, recall, F1)
- Precision–Recall curves (useful in imbalanced settings)
- A **top‑k targeting** view: “If we contact the highest-risk 10%, how many churners do we catch?”

Example (from the notebook’s `topk_results` table for `k_frac = 0.10`):

- Random Forest (tuned): `precision@10% = 0.758865`, `recall@10% = 0.286096`, `lift_vs_random_precision = 2.858934`

### **5) Interpretation for actionability**

The notebook produces multiple complementary explanations:

- Built-in tree/forest importances (plus aggregation back to original feature names)
- Permutation importance on held-out data (ΔROC‑AUC)
- SHAP for Random Forest:
  - summary (global) plot
  - dependence plots for key drivers (e.g., `tenure`, `Contract_Month-to-month`, `OnlineSecurity_No`)
- A shallow decision tree plot (`max_depth=3`) as a stakeholder-friendly rule summary

## **Examples**

### **Evaluate a fitted model at a chosen threshold**

The notebook defines `evaluate_classifier(...)` and uses it to create a comparable metrics table across models:

```python
m, p = evaluate_classifier(best_rf, X_test, y_test, threshold=0.5, label="Random Forest (tuned)")
m  # dict with roc_auc, accuracy, precision_churn, recall_churn, f1_churn, threshold
```

### **Precision/recall at top‑k targeting**

```python
k, prec_k, rec_k = precision_recall_at_k(y_test, p, k_frac=0.10)
print(k, prec_k, rec_k)
```

### **(Notebook output) Comparative test-set metrics table**

From the notebook’s evaluation table (threshold = 0.5):

| Model | roc_auc | accuracy | precision_churn | recall_churn | f1_churn |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest (tuned) | 0.846007 | 0.757275 | 0.528674 | 0.788770 | 0.633047 |
| Logistic Regression (tuned) | 0.837477 | 0.740241 | 0.506993 | 0.775401 | 0.613108 |
| Decision Tree (tuned) | 0.837350 | 0.754436 | 0.526217 | 0.751337 | 0.618943 |
| KNN (tuned) | 0.828904 | 0.785664 | 0.596774 | 0.593583 | 0.595174 |
| Dummy (most_frequent) | 0.500000 | 0.734564 | 0.000000 | 0.000000 | 0.000000 |

> Note: These numbers are taken from the stored outputs in `main.ipynb`.

---

Thanks for reading, and I hope you find this helpful!