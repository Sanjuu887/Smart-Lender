"""Smart Lender 2.0 prediction service with centralized validation and exact TreeSHAP."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from app.config import APP_VERSION

FEATURE_DISPLAY_NAMES = {
    "ApplicantIncome": "Applicant Income",
    "CoapplicantIncome": "Co-applicant Income",
    "LoanAmount": "Loan Amount (Thousands)",
    "Loan_Amount_Term": "Loan Term (Months)",
    "Credit_History": "Credit History",
    "Gender_Female": "Gender: Female",
    "Gender_Male": "Gender: Male",
    "Married_No": "Marital Status: Unmarried",
    "Married_Yes": "Marital Status: Married",
    "Dependents_0": "Dependents: 0",
    "Dependents_1": "Dependents: 1",
    "Dependents_2": "Dependents: 2",
    "Dependents_3+": "Dependents: 3+",
    "Education_Graduate": "Education: Graduate",
    "Education_Not Graduate": "Education: Not Graduate",
    "Self_Employed_No": "Self Employed: No",
    "Self_Employed_Yes": "Self Employed: Yes",
    "Property_Area_Rural": "Property Area: Rural",
    "Property_Area_Semiurban": "Property Area: Semiurban",
    "Property_Area_Urban": "Property Area: Urban",
}

VALID_GENDER = {"male", "female"}
VALID_MARRIED = {"yes", "no"}
VALID_DEPENDENTS = {"0", "1", "2", "3+"}
VALID_EDUCATION = {"graduate", "not graduate"}
VALID_SELF_EMPLOYED = {"yes", "no"}
VALID_PROPERTY_AREA = {"urban", "semiurban", "rural"}
VALID_CREDIT_HISTORY = {0, 1}

REQUIRED_MODEL_FIELDS = (
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
)


def _parse_finite_number(raw: Any, field_name: str, *, min_val: float = 0.0, strict_min: bool = False, max_val: float | None = None) -> float:
    if raw is None or str(raw).strip() == "":
        raise ValueError(f"Missing required numeric field: {field_name}.")
    try:
        val = float(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric value for {field_name}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be a finite number.")
    if strict_min and val <= min_val:
        raise ValueError(f"{field_name} must be greater than {min_val:g}.")
    if not strict_min and val < min_val:
        raise ValueError(f"{field_name} cannot be less than {min_val:g}.")
    if max_val is not None and val > max_val:
        raise ValueError(f"{field_name} exceeds maximum allowed value ({max_val:g}).")
    return val


def validate_and_normalize_application(data: Any, *, require_contact: bool = False) -> tuple[dict[str, Any], dict[str, int | float]]:
    """Validate raw form/JSON input on the server and return (normalized_input, encoded_features)."""
    missing = [f for f in REQUIRED_MODEL_FIELDS if data.get(f) is None or str(data.get(f)).strip() == ""]
    if missing:
        raise ValueError(f"Missing required field(s): {', '.join(missing)}")

    app_income = _parse_finite_number(data.get("ApplicantIncome"), "ApplicantIncome", min_val=0, strict_min=True, max_val=10_000_000)
    coapp_income = _parse_finite_number(data.get("CoapplicantIncome"), "CoapplicantIncome", min_val=0, strict_min=False, max_val=10_000_000)
    loan_amount = _parse_finite_number(data.get("LoanAmount"), "LoanAmount", min_val=0, strict_min=True, max_val=100_000)
    loan_term = _parse_finite_number(data.get("Loan_Amount_Term"), "Loan_Amount_Term", min_val=6, strict_min=False, max_val=600)
    credit_raw = _parse_finite_number(data.get("Credit_History"), "Credit_History", min_val=0, strict_min=False, max_val=1)
    credit_history = int(round(credit_raw))
    if credit_history not in VALID_CREDIT_HISTORY or abs(credit_raw - credit_history) > 1e-6:
        raise ValueError("Credit_History must be either 0 (Poor) or 1 (Good).")

    gender_raw = str(data.get("Gender", "")).strip()
    married_raw = str(data.get("Married", "")).strip()
    dependents_raw = str(data.get("Dependents", "")).strip()
    education_raw = str(data.get("Education", "")).strip()
    self_emp_raw = str(data.get("Self_Employed", "")).strip()
    prop_area_raw = str(data.get("Property_Area", "")).strip()

    gender_l = gender_raw.lower()
    married_l = married_raw.lower()
    education_l = education_raw.lower()
    self_emp_l = self_emp_raw.lower()
    prop_area_l = prop_area_raw.lower()

    if gender_l not in VALID_GENDER:
        raise ValueError("Gender must be Male or Female.")
    if married_l not in VALID_MARRIED:
        raise ValueError("Married must be Yes or No.")
    if dependents_raw not in VALID_DEPENDENTS:
        raise ValueError("Dependents must be one of: 0, 1, 2, 3+.")
    if education_l not in VALID_EDUCATION:
        raise ValueError("Education must be Graduate or Not Graduate.")
    if self_emp_l not in VALID_SELF_EMPLOYED:
        raise ValueError("Self_Employed must be Yes or No.")
    if prop_area_l not in VALID_PROPERTY_AREA:
        raise ValueError("Property_Area must be Urban, Semiurban, or Rural.")

    # Optional contact/meta fields (sanitized length, validated only if provided or required)
    applicant_name = str(data.get("ApplicantName", "")).strip()[:120]
    email_address = str(data.get("EmailAddress", "")).strip()[:160]
    phone_number = str(data.get("PhoneNumber", "")).strip()[:20]
    age_raw = str(data.get("Age", "")).strip()
    age: int | None = None

    if require_contact:
        if not applicant_name:
            raise ValueError("Applicant Name is required.")
        if not email_address or not re.match(r"^[^\s@]+@[^\s@]+\.[^\s@]+$", email_address):
            raise ValueError("Please enter a valid Email Address.")
        if not re.match(r"^\d{10}$", phone_number):
            raise ValueError("Please enter a valid 10-digit Phone Number.")
        age_val = _parse_finite_number(age_raw, "Age", min_val=18, max_val=80)
        age = int(round(age_val))
    elif age_raw:
        try:
            parsed_age = int(float(age_raw))
            if 18 <= parsed_age <= 85:
                age = parsed_age
        except (TypeError, ValueError):
            pass

    normalized_input: dict[str, Any] = {
        "ApplicantName": applicant_name,
        "EmailAddress": email_address,
        "PhoneNumber": phone_number,
        "Age": age,
        "Gender": gender_l.capitalize(),
        "Married": married_l.capitalize(),
        "Dependents": dependents_raw,
        "Education": "Graduate" if education_l == "graduate" else "Not Graduate",
        "Self_Employed": self_emp_l.capitalize(),
        "Property_Area": prop_area_l.capitalize(),
        "ApplicantIncome": app_income,
        "CoapplicantIncome": coapp_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
    }

    encoded_features: dict[str, int | float] = {
        "ApplicantIncome": int(app_income) if app_income.is_integer() else app_income,
        "CoapplicantIncome": coapp_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": float(credit_history),
        "Gender_Female": 1 if gender_l == "female" else 0,
        "Gender_Male": 1 if gender_l == "male" else 0,
        "Married_No": 1 if married_l == "no" else 0,
        "Married_Yes": 1 if married_l == "yes" else 0,
        "Dependents_0": 1 if dependents_raw == "0" else 0,
        "Dependents_1": 1 if dependents_raw == "1" else 0,
        "Dependents_2": 1 if dependents_raw == "2" else 0,
        "Dependents_3+": 1 if dependents_raw == "3+" else 0,
        "Education_Graduate": 1 if education_l == "graduate" else 0,
        "Education_Not Graduate": 1 if education_l == "not graduate" else 0,
        "Self_Employed_No": 1 if self_emp_l == "no" else 0,
        "Self_Employed_Yes": 1 if self_emp_l == "yes" else 0,
        "Property_Area_Rural": 1 if prop_area_l == "rural" else 0,
        "Property_Area_Semiurban": 1 if prop_area_l == "semiurban" else 0,
        "Property_Area_Urban": 1 if prop_area_l == "urban" else 0,
    }

    return normalized_input, encoded_features


def _format_feature_raw_value(feature: str, value: Any) -> str:
    if feature == "Credit_History":
        return "Good (1)" if int(round(float(value))) == 1 else "Poor (0)"
    if feature in ("ApplicantIncome", "CoapplicantIncome"):
        return f"{float(value):,.0f}"
    if feature == "LoanAmount":
        return f"{float(value):,.0f}K"
    if feature == "Loan_Amount_Term":
        return f"{float(value):.0f} mo"
    return "Active (1)" if float(value) == 1 else "Inactive (0)"


class SmartLenderPredictor:
    """Load the preserved XGBoost model once and generate predictions + exact TreeSHAP explanations."""

    def __init__(self, model_dir: Path | None = None) -> None:
        self.base_dir = Path(__file__).resolve().parent.parent
        self.model_dir = Path(model_dir) if model_dir is not None else self.base_dir / "models"

        self.model: Any = None
        self.feature_names: list[str] = []
        self.model_metadata: dict[str, Any] = {}
        self.evaluation_report: dict[str, Any] = {}
        self.scaler: Any = None
        self.model_version = APP_VERSION

        self.load_artifacts()

    def load_artifacts(self) -> None:
        """Load model, ordered feature names, metadata, optional scaler, and evaluation report."""
        model_path = self.model_dir / "best_model.pkl"
        feature_names_path = self.model_dir / "feature_names.pkl"
        metadata_path = self.model_dir / "model_metadata.json"
        scaler_path = self.model_dir / "scaler.pkl"
        eval_report_path = self.model_dir / "evaluation_report.json"

        missing_files = [
            str(path.name)
            for path in (model_path, feature_names_path, metadata_path)
            if not path.exists()
        ]
        if missing_files:
            raise FileNotFoundError(
                f"Missing required model artifact(s): {', '.join(missing_files)}"
            )

        self.model = joblib.load(model_path)
        self.feature_names = list(joblib.load(feature_names_path))

        with metadata_path.open("r", encoding="utf-8") as file:
            self.model_metadata = json.load(file)

        self.scaler = joblib.load(scaler_path) if scaler_path.exists() else None

        if eval_report_path.exists():
            with eval_report_path.open("r", encoding="utf-8") as file:
                self.evaluation_report = json.load(file)
        else:
            self.evaluation_report = {}

    def preprocess_input(self, input_data: dict[str, Any]) -> pd.DataFrame:
        """Validate feature completeness/order and apply the saved StandardScaler."""
        if not isinstance(input_data, dict):
            raise TypeError("input_data must be a dictionary.")
        if not self.feature_names:
            raise RuntimeError("Feature names are not loaded.")

        unexpected_features = sorted(set(input_data) - set(self.feature_names))
        if unexpected_features:
            raise ValueError(
                f"Unexpected feature(s) provided: {', '.join(unexpected_features)}"
            )

        missing_features = [f for f in self.feature_names if f not in input_data]
        if missing_features:
            raise ValueError(
                f"Missing required feature(s): {', '.join(missing_features)}"
            )

        ordered_input = {f: float(input_data[f]) for f in self.feature_names}
        if any(not math.isfinite(v) for v in ordered_input.values()):
            raise ValueError("All model feature values must be finite numbers.")

        features_df = pd.DataFrame([ordered_input], columns=self.feature_names)
        if self.scaler is not None:
            scaled_values = self.scaler.transform(features_df)
            features_df = pd.DataFrame(scaled_values, columns=self.feature_names)

        return features_df

    def compute_shap_explanation(
        self,
        raw_input: dict[str, Any],
        processed_input: pd.DataFrame,
    ) -> dict[str, Any]:
        """Compute exact TreeSHAP values using XGBoost native pred_contribs=True."""
        if not hasattr(self.model, "get_booster"):
            return {"available": False, "method": "Unavailable", "base_value": 0.0, "contributions": [], "top_drivers": []}

        try:
            dmatrix = xgb.DMatrix(processed_input, feature_names=self.feature_names)
            contribs_row = self.model.get_booster().predict(dmatrix, pred_contribs=True)[0]
        except Exception:
            return {"available": False, "method": "Unavailable", "base_value": 0.0, "contributions": [], "top_drivers": []}

        shap_vals = contribs_row[:-1]
        base_value = float(contribs_row[-1])
        total_margin = float(np.sum(contribs_row))

        contributions: list[dict[str, Any]] = []
        for idx, feature in enumerate(self.feature_names):
            sv = float(shap_vals[idx])
            raw_val = raw_input.get(feature, 0)
            # Only highlight binary one-hot features that are active or materially non-zero SHAP
            direction = "positive" if sv > 0.005 else ("negative" if sv < -0.005 else "neutral")
            contributions.append({
                "feature": feature,
                "label": FEATURE_DISPLAY_NAMES.get(feature, feature),
                "raw_value": raw_val,
                "display_value": _format_feature_raw_value(feature, raw_val),
                "shap_value": round(sv, 4),
                "abs_shap": round(abs(sv), 4),
                "direction": direction,
            })

        contributions.sort(key=lambda item: item["abs_shap"], reverse=True)
        top_drivers = [c for c in contributions if c["abs_shap"] >= 0.01][:10]

        return {
            "available": True,
            "method": "Exact TreeSHAP (XGBoost pred_contribs)",
            "base_value": round(base_value, 4),
            "total_margin": round(total_margin, 4),
            "contributions": contributions,
            "top_drivers": top_drivers,
        }

    def predict(self, input_data: dict[str, Any], *, include_shap: bool = True) -> dict[str, Any]:
        """Run the preserved prediction pipeline and return class, score, and optional TreeSHAP."""
        processed_input = self.preprocess_input(input_data)

        try:
            raw_prediction = self.model.predict(processed_input)[0]
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(processed_input)[0]
                prob_approved = float(probs[1])
                prob_rejected = float(probs[0])
            else:
                prob_approved = 1.0 if int(raw_prediction) == 1 else 0.0
                prob_rejected = 1.0 - prob_approved
        except Exception as exc:
            raise RuntimeError("Model prediction failed.") from exc

        try:
            prediction_value = int(raw_prediction)
        except (TypeError, ValueError) as exc:
            raise RuntimeError("Model returned a non-integer prediction value.") from exc

        if prediction_value not in (0, 1):
            raise RuntimeError("Model prediction must be either 0 or 1.")

        result = "Loan Approved" if prediction_value == 1 else "Loan Not Approved"
        shap_data = (
            self.compute_shap_explanation(input_data, processed_input)
            if include_shap
            else {"available": False, "contributions": [], "top_drivers": []}
        )

        return {
            "prediction": prediction_value,
            "result": result,
            "probability_approved": round(prob_approved, 4),
            "probability_not_approved": round(prob_rejected, 4),
            "model_version": self.model_version,
            "algorithm": self.model_metadata.get("Best Model Name", "XGBoost"),
            "shap": shap_data,
        }

    def get_model_info(self) -> dict[str, Any]:
        """Return real model metadata and evaluation benchmarks."""
        if self.evaluation_report:
            return self.evaluation_report
        return {
            "model_version": self.model_version,
            "deployed_model": {
                "algorithm": self.model_metadata.get("Best Model Name", "XGBoost"),
                "total_features": len(self.feature_names),
                "original_training_timestamp": self.model_metadata.get("Timestamp", "Unknown"),
                "original_reported_metrics": {
                    "train_accuracy": self.model_metadata.get("Train Accuracy"),
                    "test_accuracy": self.model_metadata.get("Test Accuracy"),
                    "precision": self.model_metadata.get("Precision"),
                    "recall": self.model_metadata.get("Recall"),
                    "f1_score": self.model_metadata.get("F1 Score"),
                    "roc_auc": self.model_metadata.get("ROC-AUC Score"),
                },
            },
        }
