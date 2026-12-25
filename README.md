# Smart Lender — Intelligent Loan Risk Assessment & Decision Intelligence Platform

> *"Smarter Lending Decisions. Explainable Risk Intelligence."*

![Python](https://img.shields.io/badge/Python-3.11%2B-0b1220?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-0d9488?style=flat-square&logo=flask&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Exact%20TreeSHAP-0f766e?style=flat-square)
![SQLite](https://img.shields.io/badge/Storage-SQLite3%20WAL-334155?style=flat-square&logo=sqlite&logoColor=white)
![ReportLab](https://img.shields.io/badge/PDF-ReportLab%20Vector%20Charts-b45309?style=flat-square)

---

## 1. Project Introduction

**Smart Lender** transforms basic binary loan prediction into a transparent, auditable risk assessment platform. Built with Flask, XGBoost, exact TreeSHAP, SQLite, Chart.js, and ReportLab, it shows not only *what* the model predicts, but *why* it produced that estimate, how sensitive the score is to financial adjustments, and how the preserved baseline compares against five alternative classifiers under leak-free cross-validation.

---

## 2. Live Demo

- **Repository:** https://github.com/Sanjuu887/Smart-Lender
- **Live Demo (Render):** https://smart-lender-ai.onrender.com/ *(deployment verification pending latest push & Render redeploy)*

---

## 3. Overview

Traditional loan-prediction demos return a single "Approved / Rejected" label with no explanation, no calibration study, no history tracking, and no way to test alternative loan terms. **Smart Lender 2.0** addresses these gaps through a clean five-section interface (`Home`, `Assess Loan`, `Dashboard`, `History`, `How It Works`) backed by a single validated inference service and an accessible What-If **Scenario Lab**.

> **Disclaimer:** Smart Lender is an AI-assisted decision-support and screening tool — **not** a bank, credit bureau, or autonomous underwriting system.

---

## 4. Key Features

- **Structured Risk Assessment:** Returns predicted class, estimated model score, configurable risk tier (`Low Risk`, `Medium Risk`, `High Risk`), financial ratios, illustrative EMI burden, and rule-based review indicators.
- **Exact TreeSHAP Explainability:** Computes Shapley additive values natively via XGBoost (`pred_contribs=True`) so feature impacts sum mathematically to the model's log-odds margin.
- **Loan Scenario Simulation:** Compares original applications against modified income, co-applicant income, loan amount, and repayment term without retraining or altering unrelated attributes.
- **Portfolio Analytics & Model Monitoring:** Displays live SQLite portfolio charts alongside a 6-model benchmark table, ROC curves, overfitting diagnostics, global SHAP importance, and Platt probability calibration.
- **Persistent Assessment History:** Full SQLite (WAL mode) history with search, filtering, sorting, saved assessment inspection, PDF export, and confirmation-guarded deletion.
- **Executive 2-Page PDF Reports:** ReportLab export with KPI cards, financial profile, native vector TreeSHAP bar chart, live model evaluation metrics, and disclaimers.
- **Clean Responsive Fintech UI:** Simplified 5-item navigation bar, CSS-perspective hero visual grounded in real global SHAP values, and consistent styling across desktop, tablet, and mobile.
- **Security & Input Hardening:** Server-side finite/range/category validation, `MAX_CONTENT_LENGTH` limit, safe boolean env parsing, HTTP security headers, parameterized SQLite queries, and zero PII debug logging.

---

## 5. Application Screenshots

Fresh screenshots of the Smart Lender 2.0 UI are pending capture from a live online session (headless capture against CDN assets was unavailable in the offline build environment). Previously archived v1 screenshots are intentionally omitted so documentation never displays outdated interfaces.

To view the redesigned interface locally, follow [Running Locally](#19-running-locally) and visit:
- `/` — Landing page with real global TreeSHAP hero preview
- `/predict` — Assessment intake form with live affordability preview
- `/dashboard` — Portfolio analytics & 6-model benchmark console
- `/scenario-lab` — Interactive What-If comparison tool (linked from Assess Loan, Results & Dashboard)
- `/history` — Searchable SQLite assessment log
- `/how-it-works` — Concise 5-section visual technical walkthrough

---

## 6. How It Works

Every assessment passes through a deterministic, validated pipeline:

```text
Applicant Input (11 raw fields)
  → Input Validation (server-side type, finite, range & category checks)
  → Data Preprocessing (one-hot encoding to 20 ordered features + saved StandardScaler)
  → XGBoost Model (models/best_model.pkl, loaded once at startup)
  → Prediction Score (estimated model score)
  → Risk Assessment (Low / Medium / High Risk tier + financial ratios)
  → TreeSHAP Explanation (exact log-odds feature contributions)
  → Assessment Report (web view + 2-page ReportLab PDF)
        ↳ Supporting storage: SQLite3 (WAL mode) for History & Dashboard
```

---

## 7. System Architecture

```mermaid
flowchart LR
    UI["Web UI (Jinja2 + Chart.js)"] --> API["Flask App (app/app.py)"]
    API --> VAL["Validator & Preprocessor (app/predictor.py)"]
    VAL --> XGB["StandardScaler + XGBoost (models/*.pkl)"]
    XGB --> SHAP["Exact TreeSHAP (pred_contribs=True)"]
    XGB --> INTEL["Risk & Intel Engine (app/intelligence.py)"]
    SHAP --> INTEL
    INTEL --> DB["SQLite3 WAL DB (app/database.py)"]
    DB --> PDF["ReportLab PDF (app/pdf_report.py)"]
```

| Layer | File | Responsibility |
| --- | --- | --- |
| Configuration | `app/config.py` | Env-driven secrets, safe debug parsing, configurable risk thresholds, DB path |
| Inference & XAI | `app/predictor.py` | Single-load artifact management, strict input validation, XGBoost + exact TreeSHAP |
| Risk & Intelligence | `app/intelligence.py` | Risk banding, financial ratios, illustrative EMI, structured summary |
| Persistence | `app/database.py` | Thread-safe SQLite CRUD, search/filter/sort, portfolio aggregations |
| PDF Reporting | `app/pdf_report.py` | 2-page ReportLab generator with native vector TreeSHAP bar chart |
| Web & REST API | `app/app.py` | HTML views, JSON APIs, security headers, error handlers |

---

## 8. Machine Learning Evaluation

The original trained artifacts (`models/best_model.pkl`, `models/scaler.pkl`, `models/feature_names.pkl`) are **preserved** for full backward compatibility. To evaluate generalization honestly, `ml/evaluate_models.py` runs a reproducible **leak-free** comparison on `data/loan_prediction.csv` (`614` rows, `68.7%` approved / `31.3%` not approved) using an 80/20 stratified split (`random_state=42`) and **5-fold Stratified Cross-Validation**, with `StandardScaler` fitted strictly inside each training fold. Results are saved to `models/evaluation_report.json`.

### Model Comparison (Real Computed Metrics)

| Model | Train Acc | Held-Out Test Acc | Gap | Precision | Recall | F1 | Held-Out ROC-AUC | 5-Fold CV Acc | 5-Fold CV AUC | Brier |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 80.0% | 86.2% | -6.1% | 0.840 | 0.988 | 0.908 | 0.852 | 80.3% ±2.5% | 0.751 ±0.025 | 0.117 |
| Decision Tree | 80.6% | 82.1% | -1.5% | 0.832 | 0.929 | 0.878 | 0.773 | 79.3% ±2.2% | 0.719 ±0.031 | 0.144 |
| Random Forest | 80.4% | 85.4% | -4.9% | 0.832 | 0.988 | 0.903 | 0.797 | 80.9% ±2.0% | 0.746 ±0.021 | 0.144 |
| Gradient Boosting | 84.1% | 82.1% | +2.0% | 0.818 | 0.953 | 0.880 | 0.764 | 78.5% ±2.4% | 0.732 ±0.045 | 0.142 |
| **XGBoost (Baseline)** | **98.0%** | **79.7%** | **+18.3%** | **0.841** | **0.871** | **0.856** | **0.778** | **76.7% ±2.1%** | **0.746 ±0.036** | **0.157** |
| XGBoost (Regularized) | 81.3% | 85.4% | -4.1% | 0.838 | 0.977 | 0.902 | 0.778 | 80.3% ±1.6% | 0.746 ±0.028 | 0.135 |

### Original Preserved Artifact Metrics (`models/model_metadata.json`)

- **Training Accuracy:** 98.78%
- **Testing Accuracy:** 75.61%
- **Precision / Recall / F1:** 0.750 / 0.938 / 0.833
- **ROC-AUC:** 0.7491

> **Overfitting Note:** Because `n=614` is small, single-split test accuracy varies noticeably across splits. The baseline XGBoost configuration shows a large train-vs-test gap (`+18.3%`), whereas regularized XGBoost (`-4.1%`), Random Forest, and Logistic Regression generalize far more consistently under 5-fold cross-validation (`~80.3%–80.9%` CV accuracy, `~0.746–0.751` CV AUC). A single accuracy number should never be treated as proof of real-world generalization.

---

## 9. Probability Calibration

Evaluated via 5-fold cross-validated calibration on the leak-free held-out split (`models/evaluation_report.json`):

| Variant | Brier Score *(lower is better)* | Held-Out ROC-AUC |
| --- | :---: | :---: |
| Raw XGBoost (Baseline config) | 0.1568 | 0.7783 |
| Platt Scaling (Sigmoid, 5-fold CV) | 0.1437 | 0.7898 |
| Isotonic Regression (5-fold CV) | 0.1417 | 0.7830 |
| Regularized XGBoost + Platt Scaling | 0.1324 | 0.7842 |

Because the preserved baseline artifact outputs uncalibrated scores, Smart Lender labels all probabilities strictly as **estimated model scores**, never as guaranteed real-world approval odds.

---

## 10. TreeSHAP Explainability

Smart Lender computes **exact TreeSHAP** feature attributions natively inside XGBoost (`booster.predict(dmatrix, pred_contribs=True)`), eliminating heavy external SHAP/numba dependency conflicts while matching `shap.TreeExplainer` mathematically.

- **Positive values (+):** Push the log-odds margin toward *Approved*.
- **Negative values (−):** Push the log-odds margin toward *Risk / Needs Review*.
- **Additive check:** `base_value + sum(shap_values) = total_margin` (sigmoid equals the displayed model score).
- **Clear separation:** Heuristic financial ratios (e.g., EMI-to-income) are labeled separately as *Rule-Based* observations so they are never confused with internal ML weights.

Top global drivers across `data/loan_prediction.csv` (mean `|TreeSHAP|`):
1. **Credit History** (`1.1096`)
2. **Loan Amount (Thousands)** (`0.5471`)
3. **Applicant Income** (`0.4966`)
4. **Co-applicant Income** (`0.3969`)
5. **Marital Status: Unmarried** (`0.2411`)
6. **Property Area: Semiurban** (`0.2333`)

---

## 11. Risk Assessment Engine

The engine (`app/intelligence.py`) cleanly separates four layers:
1. **Model Prediction:** Binary XGBoost class (`0` or `1`).
2. **Estimated Risk Category:** Configurable via environment variables:
   - **Low Risk:** score `≥ 0.70` *(held-out approval rate: 84.4%)*
   - **Medium Risk:** `0.45 ≤` score `< 0.70` *(held-out approval rate: 84.6%)*
   - **High Risk:** score `< 0.45` *(held-out approval rate: 27.3%)*
3. **Rule-Based Financial Indicators:** Combined monthly income, loan-to-annual-income ratio, illustrative reducing-balance EMI (default `9.5%` p.a. assumption, explicitly not a bank quote), and distribution-shift notices for incomes outside training quantiles.
4. **Actual Bank Decisions:** Always outside the scope of this platform.

---

## 12. Loan Scenario Simulation

Accessible as a secondary action from **Assess Loan**, **Assessment Results**, **Dashboard**, and the footer (`/scenario-lab`), the Scenario Lab lets users load any saved assessment (or edit a default baseline) and adjust:
- `ApplicantIncome`
- `CoapplicantIncome`
- `LoanAmount`
- `Loan_Amount_Term`

All other attributes stay locked. Each run executes `POST /api/simulate` through the exact same validated XGBoost pipeline without retraining, reporting original vs. scenario scores, risk-tier shifts, score delta (`pp`), and an input diff table.

---

## 13. Dashboard & Portfolio Analytics

The **Dashboard** (`/dashboard`) combines:
- **Live SQLite Portfolio Analytics:** Total assessed, predicted approvals/reviews, risk distribution donut, loan amount distribution, income bracket breakdown, time trend chart, and recent assessments. Empty databases render a clean empty state with zero fabricated rows.
- **Model Benchmark Console:** Full 6-model comparison table, Train/Test/CV overfitting audit chart, ROC curves, Global TreeSHAP importance chart, and Platt calibration reliability curve.

---

## 14. PDF Report Generation

Every assessment exports a 2-page ReportLab PDF (`/download-report/<ref>` and session-compatible `/download-report`) featuring:
- Smart Lender header/footer branding, reference ID, timestamp, and page numbers.
- KPI summary strip (prediction, estimated model score, risk tier).
- Applicant profile, financial profile, and derived ratios.
- Native vector horizontal TreeSHAP feature contribution chart.
- Positive indicators, risk indicators, review areas, and suggested next steps.
- Live model evaluation context from `models/evaluation_report.json` and responsible-use disclaimer.

---

## 15. Technology Stack

- **Frontend:** HTML5, Jinja2, CSS3 (Unified Design System), Bootstrap 5.3, Vanilla ES6 JavaScript, Font Awesome 6, Chart.js 4
- **Backend:** Python 3.11+, Flask 3, Gunicorn
- **Machine Learning:** XGBoost, scikit-learn, Pandas, NumPy, SciPy, Joblib
- **Explainable AI:** XGBoost Native Exact TreeSHAP (`pred_contribs=True`)
- **Database:** SQLite3 (WAL mode, indexed, parameterized queries)
- **Reporting:** ReportLab (Platypus + native vector `Drawing` charts)
- **Deployment:** Render (`render.yaml`, `Procfile`, `runtime.txt`)

---

## 16. Project Structure

```text
Smart-Lender/
├── app/
│   ├── app.py                   # Flask routes, REST APIs, security headers
│   ├── config.py                # Env-driven settings & risk thresholds
│   ├── database.py              # SQLite persistence & portfolio analytics
│   ├── intelligence.py          # Risk banding, ratios, decision summary
│   ├── pdf_report.py            # ReportLab 2-page PDF + TreeSHAP chart
│   ├── predictor.py             # Validator, scaler, XGBoost & TreeSHAP
│   ├── static/
│   │   ├── css/smart-lender.css # Unified fintech design system
│   │   ├── images/              # SVG logo mark & favicon
│   │   └── js/predict.js        # Live form validation & ratio preview
│   └── templates/               # base, index, predict, result, dashboard, scenario_lab, history, how_it_works, error
├── data/
│   └── loan_prediction.csv      # Historical training dataset (614 rows)
├── ml/
│   └── evaluate_models.py       # Leak-free 6-model CV, calibration & SHAP audit
├── models/
│   ├── best_model.pkl           # Preserved baseline XGBoost model
│   ├── scaler.pkl               # Saved StandardScaler
│   ├── feature_names.pkl        # Ordered 20-feature list
│   ├── model_metadata.json      # Original training metadata
│   └── evaluation_report.json   # Computed evaluation & calibration report
├── .env.example                 # Environment variable template
├── .gitignore                   # Excludes venvs, caches, .env, local *.db files
├── Procfile                     # Gunicorn start command
├── render.yaml                  # Render Blueprint configuration
├── requirements.txt             # Python dependencies
├── runtime.txt                  # Python runtime specification
└── README.md
```

---

## 17. Installation

```bash
git clone https://github.com/Sanjuu887/Smart-Lender.git
cd Smart-Lender

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

---

## 18. Environment Configuration

Copy `.env.example` to `.env` if you want to customize runtime settings:

| Variable | Default | Purpose |
| --- | --- | --- |
| `FLASK_DEBUG` | `false` | Enables Flask debug mode only when set to `true` |
| `SECRET_KEY` | Random hex | Signs session cookies (set explicitly in production) |
| `DB_PATH` | `data/smart_lender.db` | Optional custom path for the SQLite database file |
| `RISK_LOW_THRESHOLD` | `0.70` | Minimum score for `Low Risk` classification |
| `RISK_MEDIUM_THRESHOLD` | `0.45` | Minimum score for `Medium Risk` classification |
| `ILLUSTRATIVE_ANNUAL_RATE_PCT` | `9.5` | Annual rate assumption for illustrative EMI indicator |

---

## 19. Running Locally

```bash
python -m app.app
```

Open `http://127.0.0.1:5000` in your browser.

---

## 20. Model Evaluation Instructions

Reproduce the 6-model comparison, probability calibration study, global TreeSHAP rankings, and dataset disparity report without modifying the preserved deployed artifacts:

```bash
python ml/evaluate_models.py
```

This refreshes `models/evaluation_report.json`, which the Flask app automatically reads for the Dashboard, How It Works page, and PDF reports.

---

## 21. API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Readiness & model-loaded check |
| `POST` | `/api/predict` | Validated prediction + exact TreeSHAP + risk summary |
| `POST` | `/api/simulate` | What-if comparison against original inputs |
| `GET` | `/api/analytics` | Portfolio analytics aggregated from SQLite |
| `GET` | `/api/history` | Query saved assessments (`q`, `prediction`, `risk`, `sort`, `dir`) |
| `DELETE` | `/api/history/<id_or_ref>` | Delete a saved assessment record |
| `GET` | `/api/model-info` | Real model metadata & evaluation benchmarks |
| `GET` | `/download-report` | Download PDF for latest session assessment |
| `GET` | `/download-report/<id_or_ref>` | Download PDF for any saved assessment |

---

## 22. Deployment Instructions

Configured for **Render** via `render.yaml` and `Procfile`:

- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `gunicorn app.app:app --bind 0.0.0.0:$PORT --workers 2 --timeout 120`
- **Health Check Path:** `/health`
- **Required Env Vars:** `FLASK_DEBUG=false`, `SECRET_KEY` (auto-generated by `render.yaml`)

> **SQLite note:** Render free web services use an ephemeral filesystem; assessment history resets across redeploys unless a persistent disk is mounted and `DB_PATH` points to it (or SQLite is migrated to PostgreSQL).

To update the existing Render service at https://smart-lender-ai.onrender.com/:
1. Ensure the latest `main` branch is pushed to GitHub.
2. In the Render dashboard, trigger **Manual Deploy → Deploy latest commit** (or wait for auto-deploy).
3. Verify `https://smart-lender-ai.onrender.com/health` returns `{"model_loaded": true, "status": "ok"}`.

---

## 23. Limitations & Responsible Use

- **Small historical dataset (`n=614`):** Held-out metrics exhibit sampling variance; use cross-validation metrics alongside single-split scores.
- **Baseline overfitting gap:** The preserved baseline XGBoost artifact exhibits a notable train-vs-test accuracy gap (`98.0%` vs `79.7%`).
- **Income scale sensitivity:** Training incomes span `150`–`81,000` (median `3,812`); out-of-range inputs trigger an explicit notice.
- **Imputed missing values:** Missing entries (including 50 `Credit_History` rows) were imputed during evaluation.
- **Demographic fields present in original schema:** `Gender` and `Married` remain in the preserved 20-feature model and are monitored for historical disparity, never used as automatic rejection rules.
- **Decision-support only:** Predictions do not represent financial advice, regulatory compliance certification, or any bank's approval decision.

---

## 24. Future Improvements

- Migrate the active artifact to the regularized, Platt-calibrated XGBoost model after versioned regression validation.
- Incorporate richer underwriting signals (debt-to-income ratio, bureau score, active credit lines).
- Evaluate fairness-aware feature ablation (removing demographic inputs) and post-processing.
- Add PostgreSQL persistence and optional authentication for multi-user deployments.
