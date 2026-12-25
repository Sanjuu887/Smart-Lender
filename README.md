# Smart Lender

**An intelligent loan risk assessment platform powered by Machine Learning and Explainable AI.**

Smart Lender helps users evaluate loan applications, understand prediction results, compare different loan scenarios and view assessment history through a simple web interface.

**Live Demo:** https://smart-lender-ai.onrender.com/

**GitHub:** https://github.com/Sanjuu887/Smart-Lender

---

## Overview

Smart Lender is a web-based loan assessment platform built using Flask and XGBoost.

Instead of showing only an approval or rejection prediction, it also helps users understand the factors behind the result.

Users can:

- Enter applicant and financial details.
- Get a loan prediction with an estimated score.
- View a risk category.
- Understand which factors influenced the prediction.
- Compare different loan scenarios.
- View previous assessments and analytics.
- Download assessment reports as PDF files.

Smart Lender is a decision-support project. Its predictions are estimates and do not represent actual decisions made by banks or financial institutions.

---

## Features

### Loan Assessment

Enter applicant details such as income, loan amount, credit history and other relevant information to receive a prediction.

### Explainable AI

Uses TreeSHAP to show how different applicant details influence the model's prediction.

### Risk Assessment

Displays one of three risk categories:

- Low Risk
- Medium Risk
- High Risk

Also provides financial indicators such as combined income, loan-to-income ratio and estimated EMI.

### Scenario Simulation

The Scenario Lab allows users to change selected financial values and compare the results with the original application.

### Dashboard

Displays assessment statistics, risk distribution, financial charts and model evaluation information.

### Assessment History

Stores previous assessments in SQLite and provides options to search, filter, view and delete records.

### PDF Reports

Generates downloadable PDF reports containing assessment details, financial information and prediction explanations.

---

## How It Works

Smart Lender follows a simple assessment process:

1. **Input:** The user enters applicant and financial information.
2. **Validation:** The application checks the submitted information.
3. **Preprocessing:** Input data is converted into the format expected by the trained model.
4. **Prediction:** The XGBoost model generates a prediction score.
5. **Explanation:** TreeSHAP identifies the factors influencing the prediction.
6. **Risk Assessment:** The application displays a risk category and financial indicators.
7. **Report:** The result can be saved, viewed later or downloaded as a PDF.

### Technology Flow

```text
User Input
    ↓
Flask Application
    ↓
Input Validation and Preprocessing
    ↓
XGBoost Model
    ↓
Prediction Result
    ↓
TreeSHAP Explanation
    ↓
Risk Assessment
    ↓
Dashboard / History / PDF Report
```

---

## Machine Learning

The project uses an existing trained XGBoost classification model.

The model processes 20 prepared input features to generate a prediction.

### Model Evaluation

The project also includes a separate evaluation script that compares six machine learning models using a stratified train-test split and 5-fold cross-validation.

The following results are from the recorded evaluation:

| Model | Test Accuracy | Cross-Validation Accuracy |
|---|---:|---:|
| Logistic Regression | 86.2% | 80.3% |
| Decision Tree | 82.1% | 79.3% |
| Random Forest | 85.4% | 80.9% |
| Gradient Boosting | 82.1% | 78.5% |
| XGBoost Baseline | 79.7% | 76.7% |
| XGBoost Regularized | 85.4% | 80.3% |

The currently active application uses the preserved baseline XGBoost model. The regularized model is part of the separate evaluation and has not replaced the active model.

The dataset contains 614 records. These results should not be treated as guaranteed real-world loan approval accuracy.

---

## Explainable AI with TreeSHAP

Smart Lender uses XGBoost's native TreeSHAP functionality to explain individual predictions.

The explanation shows how applicant information contributes to the model's output.

- Positive contributions move the prediction towards the approved class.
- Negative contributions move the prediction away from the approved class.
- The feature contributions add up to the model's prediction margin.

This makes the prediction process easier to understand instead of displaying only a final result.

---

## Technology Stack

**Frontend**
- HTML5
- CSS3
- Bootstrap 5
- JavaScript
- Chart.js

**Backend**
- Python
- Flask
- Gunicorn

**Machine Learning**
- XGBoost
- Scikit-learn
- Pandas
- NumPy
- SciPy
- Joblib

**Explainability**
- XGBoost Native TreeSHAP

**Database and Reports**
- SQLite
- ReportLab

**Deployment**
- Render

---

## Project Structure

```text
Smart-Lender/
│
├── app/
│   ├── app.py
│   ├── config.py
│   ├── database.py
│   ├── intelligence.py
│   ├── pdf_report.py
│   ├── predictor.py
│   ├── static/
│   │   ├── css/
│   │   ├── images/
│   │   └── js/
│   └── templates/
│
├── data/
│   └── loan_prediction.csv
│
├── docs/
│   ├── archive/
│   └── screenshots/
│
├── ml/
│   └── evaluate_models.py
│
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── feature_names.pkl
│   ├── model_metadata.json
│   └── evaluation_report.json
│
├── notebooks/
│   └── Smart_Lender.ipynb
│
├── .env.example
├── .gitignore
├── Procfile
├── render.yaml
├── requirements.txt
├── runtime.txt
└── README.md
```

---

## Run Locally

Follow these steps to run the project on your computer.

### 1. Clone the Repository

```bash
git clone https://github.com/Sanjuu887/Smart-Lender.git
cd Smart-Lender
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Start the Application

```bash
python -m app.app
```

Open your browser and visit:

http://127.0.0.1:5000

---

## Model Evaluation

To run the separate machine learning evaluation:

```bash
python ml/evaluate_models.py
```

The evaluation results are saved to:

```text
models/evaluation_report.json
```

This script evaluates different models without replacing the existing application model.

---

## Deployment

The project is configured for deployment on Render.

The repository includes:

- `render.yaml` for deployment configuration.
- `Procfile` for the application start command.
- `runtime.txt` for the Python runtime version.

**Live Application:** https://smart-lender-ai.onrender.com/

The application provides a `/health` endpoint for checking whether the server and model are ready.

---

## Limitations

- The dataset contains only 614 records, so model performance may vary.
- The active baseline XGBoost model shows signs of overfitting.
- Historical data may contain biases that affect predictions.
- Risk categories are based on configurable thresholds.
- Estimated scores are not actual bank approval probabilities.
- SQLite data on Render's ephemeral storage may not persist after redeployment unless persistent storage is configured.

---

## Future Improvements

- Improve model generalization and prediction reliability.
- Evaluate fairness and reduce potential bias.
- Add more relevant financial and credit-related features.
- Improve data storage and database scalability.
- Add user authentication and access management.

---

**Smart Lender — Making loan risk assessment easier to understand.**
