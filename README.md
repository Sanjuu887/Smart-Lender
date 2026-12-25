# Smart Lender

**An intelligent loan risk assessment platform powered by Machine Learning and Explainable AI.**

Smart Lender helps evaluate loan applications using XGBoost, explains prediction factors through TreeSHAP, compares alternative loan scenarios and provides assessment history, analytics and downloadable reports.

- **Live Demo:** https://smart-lender-ai.onrender.com/ *(deployment verification pending latest Render redeploy)*
- **GitHub:** https://github.com/Sanjuu887/Smart-Lender

---

## Overview

Most basic loan-prediction projects only return an "Approved" or "Rejected" label with no explanation or audit trail. Smart Lender turns that single output into a clear, transparent assessment workflow so users can see:

- The model's prediction and estimated score.
- A risk category (`Low Risk`, `Medium Risk` or `High Risk`).
- Which applicant features pushed the score up or down via exact TreeSHAP values.
- How changing income, loan amount or repayment term affects the estimate.
- Historical assessments, portfolio charts and downloadable PDF reports.

Smart Lender is a **decision-support and screening tool**. It is not a bank, credit bureau or final underwriting authority.

---

## Key Features

- **Loan Risk Assessment:** Collects applicant and financial details with live affordability preview (combined income, loan-to-annual-income ratio and illustrative EMI estimate).
- **Exact TreeSHAP Explanations:** Uses XGBoost's native TreeSHAP (`pred_contribs=True`) so feature contributions add up exactly to the model's log-odds margin.
- **Scenario Simulation (Scenario Lab):** Compares an original application against modified income, co-applicant income, loan amount and repayment term using the same model without retraining.
- **Portfolio Dashboard & Model Monitoring:** Combines real SQLite assessment analytics with a 6-model cross-validation benchmark, ROC curves, overfitting comparison, global SHAP rankings and calibration curve.
- **Persistent History:** Stores assessments in SQLite (WAL mode) with search, filtering, sorting, saved report access and confirmation-guarded deletion.
- **PDF Report Export:** Generates a two-page ReportLab report with KPI cards, financial summary, vector TreeSHAP bar chart, structured observations, model metrics and responsible-use disclaimer.
- **Simple Five-Item Navigation:** `Home`, `Assess Loan`, `Dashboard`, `History` and `How It Works` (with Scenario Lab available as a secondary action inside Assess Loan, Assessment Results, Dashboard and the footer).
- **Validation & Security:** Server-side finite/range/category checks, `MAX_CONTENT_LENGTH` limit, safe environment-driven configuration, HTTP security headers, parameterized SQLite queries and no PII debug logging.

---

## Screenshots

Fresh screenshots of the redesigned interface are pending capture from a live online session (offline headless capture could not load external CSS/chart CDNs). Previously archived screenshots are excluded so the README never shows outdated screens.

To inspect the interface locally, follow [Running Locally](#running-locally) and open:
- `/` — Landing page with global TreeSHAP feature preview
- `/predict` — Assessment form with live affordability preview
- `/dashboard` — Portfolio analytics and model benchmark
- `/scenario-lab` — What-if loan comparison tool
- `/history` — Searchable SQLite assessment log
- `/how-it-works` — Concise visual technical overview

---

## How It Works

Every assessment follows a single validated pipeline:

```text
Applicant Input (11 raw fields)
  → Input Validation (server-side type, range & category checks)
  → Data Preprocessing (one-hot encoding into 20 ordered features + StandardScaler)
  → XGBoost Model (models/best_model.pkl, loaded once at startup)
  → Prediction Score (estimated model score)
  → Risk Assessment (Low / Medium / High tier + financial ratios)
  → TreeSHAP Explanation (exact log-odds feature contributions)
  → Assessment Report (web view + 2-page ReportLab PDF)
        ↳ Supporting storage: SQLite3 (WAL mode) for History & Dashboard
```

---

## System Architecture

```mermaid
flowchart LR
    UI["Web UI (Jinja2 + Chart.js)"] --> API["Flask App (app/app.py)"]
    API --> VAL["Validator & Preprocessor (app/predictor.py)"]
    VAL --> XGB["StandardScaler + XGBoost (models/*.pkl)"]
    XGB --> SHAP["Exact TreeSHAP (pred_contribs=True)"]
    XGB --> INTEL["Risk & Decision Summary (app/intelligence.py)"]
    SHAP --> INTEL
    INTEL --> DB["SQLite3 WAL DB (app/database.py)"]
    DB --> PDF["ReportLab PDF (app/pdf_report.py)"]
```

| Layer | File | Responsibility |
| --- | --- | --- |
| Configuration | `app/config.py` | Environment-driven secrets, debug flag parsing, risk thresholds and DB path |
| Inference & XAI | `app/predictor.py` | Single-load artifact management, input validation, XGBoost and exact TreeSHAP |
| Risk Engine | `app/intelligence.py` | Risk classification, financial ratios, illustrative EMI and readable summary |
| Storage | `app/database.py` | Thread-safe SQLite CRUD, search, filter, sort and portfolio aggregations |
| PDF Reporting | `app/pdf_report.py` | Two-page ReportLab PDF generator with vector TreeSHAP bar chart |
| Web & API | `app/app.py` | Page routes, JSON API endpoints, security headers and error handlers |

---

## Machine Learning Evaluation

The deployed model artifacts (`models/best_model.pkl`, `models/scaler.pkl` and `models/feature_names.pkl`) are preserved unchanged for compatibility. To measure generalization honestly, `ml/evaluate_models.py` runs a reproducible, leak-free evaluation on `data/loan_prediction.csv` (614 rows, 68.7% approved / 31.3% not approved) using an 80/20 stratified split (`random_state=42`) and 5-fold Stratified Cross-Validation with `StandardScaler` fitted inside each fold. Outputs are saved to `models/evaluation_report.json`.

### Model Comparison

| Model | Train Acc | Held-Out Test Acc | Gap | Precision | Recall | F1 | Held-Out ROC-AUC | 5-Fold CV Acc | 5-Fold CV AUC | Brier |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 80.0% | 86.2% | -6.1% | 0.840 | 0.988 | 0.908 | 0.852 | 80.3% ±2.5% | 0.751 ±0.025 | 0.117 |
| Decision Tree | 80.6% | 82.1% | -1.5% | 0.832 | 0.929 | 0.878 | 0.773 | 79.3% ±2.2% | 0.719 ±0.031 | 0.144 |
| Random Forest | 80.4% | 85.4% | -4.9% | 0.832 | 0.988 | 0.903 | 0.797 | 80.9% ±2.0% | 0.746 ±0.021 | 0.144 |
| Gradient Boosting | 84.1% | 82.1% | +2.0% | 0.818 | 0.953 | 0.880 | 0.764 | 78.5% ±2.4% | 0.732 ±0.045 | 0.142 |
| **XGBoost (Baseline)** | **98.0%** | **79.7%** | **+18.3%** | **0.841** | **0.871** | **0.856** | **0.778** | **76.7% ±2.1%** | **0.746 ±0.036** | **0.157** |
| XGBoost (Regularized) | 81.3% | 85.4% | -4.1% | 0.838 | 0.977 | 0.902 | 0.778 | 80.3% ±1.6% | 0.746 ±0.028 | 0.135 |

### Original Saved Artifact Metrics (`models/model_metadata.json`)

- **Training Accuracy:** 98.78%
- **Testing Accuracy:** 75.61%
- **Precision / Recall / F1:** 0.750 / 0.938 / 0.833
- **ROC-AUC:** 0.7491

### Probability Calibration (Held-Out Split)

| Variant | Brier Score *(lower is better)* | Held-Out ROC-AUC |
| --- | :---: | :---: |
| Raw XGBoost (Baseline config) | 0.1568 | 0.7783 |
| Platt Scaling (Sigmoid, 5-fold CV) | 0.1437 | 0.7898 |
| Isotonic Regression (5-fold CV) | 0.1417 | 0.7830 |
| Regularized XGBoost + Platt Scaling | 0.1324 | 0.7842 |

> **Note:** The active application continues to use the preserved baseline XGBoost artifact. Because the dataset is small (`n=614`), single-split accuracy varies noticeably and the baseline model shows overfitting (`+18.3%` train-test gap). Regularized XGBoost, Random Forest and Logistic Regression generalize more consistently across cross-validation folds.

---

## TreeSHAP Explainability

Exact TreeSHAP attributions are computed directly inside XGBoost (`pred_contribs=True`), avoiding extra heavyweight SHAP dependencies while matching `shap.TreeExplainer` mathematically.

- **Positive values (+):** Push the log-odds margin toward *Loan Approved*.
- **Negative values (−):** Push the log-odds margin toward *Risk / Needs Review*.
- **Exact additive sum:** `base_value + sum(shap_values) = total_margin` (its sigmoid equals the estimated model score).
- Rule-based checks (such as EMI burden) are shown separately so users never confuse heuristics with internal model weights.

Top global feature drivers on `data/loan_prediction.csv` (mean `|TreeSHAP|`):
1. Credit History (`1.1096`)
2. Loan Amount in Thousands (`0.5471`)
3. Applicant Income (`0.4966`)
4. Co-applicant Income (`0.3969`)
5. Marital Status: Unmarried (`0.2411`)
6. Property Area: Semiurban (`0.2333`)

---

## Risk Assessment & Scenario Simulation

- **Risk categories** are configurable via environment variables:
  - `Low Risk`: score `≥ 0.70` *(held-out approval rate: 84.4%)*
  - `Medium Risk`: `0.45 ≤` score `< 0.70` *(held-out approval rate: 84.6%)*
  - `High Risk`: score `< 0.45` *(held-out approval rate: 27.3%)*
- **Financial indicators** include combined monthly income, loan-to-annual-income ratio and an illustrative reducing-balance EMI (default `9.5%` p.a. assumption, not a bank rate quote).
- **Scenario Lab (`/scenario-lab`)** lets users vary `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount` and `Loan_Amount_Term` while locking all other attributes, comparing original vs. scenario predictions through `POST /api/simulate`.

---

## Dashboard, History & PDF Reports

- **Dashboard (`/dashboard`):** Shows real SQLite portfolio KPIs, risk distribution, loan amount and income bracket charts, assessment trend line and the 6-model benchmark console. Empty databases render clean empty states with zero fake records.
- **History (`/history`):** Provides search, prediction/risk filters, sorting, direct view links, Scenario Lab links, PDF downloads and delete confirmation.
- **PDF Reports (`/download-report/<ref>`):** Two-page ReportLab export containing applicant/financial details, KPI strip, vector TreeSHAP chart, positive/risk indicators, review areas, model metrics and disclaimer.

---

## Technology Stack

- **Frontend:** HTML5, Jinja2, CSS3, Bootstrap 5.3, Vanilla JavaScript, Font Awesome 6, Chart.js 4
- **Backend:** Python 3.11+, Flask 3, Gunicorn
- **Machine Learning:** XGBoost, scikit-learn, Pandas, NumPy, SciPy, Joblib
- **Explainable AI:** XGBoost Native Exact TreeSHAP
- **Database:** SQLite3 (WAL mode, indexed, parameterized queries)
- **Reporting:** ReportLab (Platypus + vector charts)
- **Deployment:** Render (`render.yaml`, `Procfile`, `runtime.txt`)

---

## Project Structure

```text
Smart-Lender/
├── app/
│   ├── app.py                   # Flask routes, REST APIs and security headers
│   ├── config.py                # Env-driven config and risk thresholds
│   ├── database.py              # SQLite persistence and portfolio analytics
│   ├── intelligence.py          # Risk tiering, ratios and decision summary
│   ├── pdf_report.py            # ReportLab 2-page PDF and TreeSHAP chart
│   ├── predictor.py             # Validator, scaler, XGBoost and TreeSHAP
│   ├── static/
│   │   ├── css/smart-lender.css # Unified stylesheet
│   │   ├── images/              # SVG logo mark and favicon
│   │   └── js/predict.js        # Live form validation and ratio preview
│   └── templates/               # base, index, predict, result, dashboard, scenario_lab, history, how_it_works, error
├── data/
│   └── loan_prediction.csv      # Historical training dataset (614 rows)
├── docs/
│   ├── archive/                 # Archived project PDFs
│   ├── personal/                # Local personal/academic docs (gitignored)
│   └── screenshots/             # Directory reserved for UI screenshots
├── ml/
│   └── evaluate_models.py       # Leak-free 6-model CV, calibration and SHAP audit
├── models/
│   ├── best_model.pkl           # Preserved baseline XGBoost classifier
│   ├── scaler.pkl               # Saved StandardScaler
│   ├── feature_names.pkl        # Ordered 20-feature list
│   ├── model_metadata.json      # Original training metadata
│   └── evaluation_report.json   # Computed evaluation and calibration report
├── notebooks/
│   └── Smart_Lender.ipynb       # Original exploration and training notebook
├── .env.example
├── .gitignore
├── Procfile
├── render.yaml
├── requirements.txt
├── runtime.txt
└── README.md
```

---

## Installation & Running Locally

```bash
git clone https://github.com/Sanjuu887/Smart-Lender.git
cd Smart-Lender

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
python -m app.app
```

Open `http://127.0.0.1:5000` in your browser.

### Optional Environment Variables

Copy `.env.example` to `.env` to override defaults:

| Variable | Default | Purpose |
| --- | --- | --- |
| `FLASK_DEBUG` | `false` | Enables Flask debug mode only when `true` |
| `SECRET_KEY` | Random hex | Signs session cookies (set explicitly in production) |
| `DB_PATH` | `data/smart_lender.db` | Optional SQLite database file path |
| `RISK_LOW_THRESHOLD` | `0.70` | Minimum score for `Low Risk` |
| `RISK_MEDIUM_THRESHOLD` | `0.45` | Minimum score for `Medium Risk` |
| `ILLUSTRATIVE_ANNUAL_RATE_PCT` | `9.5` | Annual rate assumption for illustrative EMI |

### Reproducing Model Evaluation

```bash
python ml/evaluate_models.py
```

Updates `models/evaluation_report.json` without overwriting the preserved production model artifacts.

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Readiness and model-loaded check |
| `POST` | `/api/predict` | Validated prediction, TreeSHAP and risk summary |
| `POST` | `/api/simulate` | Compare original inputs against a modified scenario |
| `GET` | `/api/analytics` | Portfolio analytics JSON from SQLite |
| `GET` | `/api/history` | Search, filter and sort saved assessments |
| `DELETE` | `/api/history/<id_or_ref>` | Delete a saved assessment |
| `GET` | `/api/model-info` | Model metadata and evaluation metrics |
| `GET` | `/download-report` | Download PDF for latest session assessment |
| `GET` | `/download-report/<id_or_ref>` | Download PDF for any saved assessment |

---

## Deployment

Configured for **Render** via `render.yaml` and `Procfile`:

- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `gunicorn app.app:app --bind 0.0.0.0:$PORT --workers 2 --timeout 120`
- **Health Check Path:** `/health`
- **Environment Variables:** `FLASK_DEBUG=false`, `SECRET_KEY` (auto-generated by `render.yaml`)

> **Storage note:** Render free instances use ephemeral storage, so SQLite history resets across redeploys unless a persistent disk is attached and `DB_PATH` points to it (or SQLite is migrated to PostgreSQL).

To update https://smart-lender-ai.onrender.com/:
1. Push the latest `main` branch to GitHub.
2. In the Render dashboard, trigger **Manual Deploy → Deploy latest commit** (if auto-deploy is not enabled).
3. Verify `/health` returns `{"model_loaded": true, "status": "ok"}`.

---

## Limitations & Future Improvements

### Limitations
- **Small dataset (`n=614`):** Held-out metrics have sampling variance; evaluate using cross-validation alongside single splits.
- **Baseline overfitting:** The preserved baseline XGBoost artifact shows a `+18.3%` train-to-test gap.
- **Income scale sensitivity:** Historical incomes range from `150` to `81,000` (median `3,812`); out-of-range inputs trigger a notice.
- **Imputed missing data:** Missing values (including 50 `Credit_History` rows) were imputed during evaluation.
- **Demographic fields in original schema:** `Gender` and `Married` exist in the preserved 20-feature model and are monitored for disparity rather than used as standalone rejection rules.
- **Not financial advice:** Estimates do not represent real bank underwriting policies.

### Future Improvements
- Promote the regularized, Platt-calibrated XGBoost model after regression validation.
- Add richer credit features (debt-to-income ratio, bureau score, active credit lines).
- Evaluate fairness-aware feature ablation removing demographic features.
- Move from single-file SQLite to PostgreSQL with optional authentication.
