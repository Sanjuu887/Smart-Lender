"""Risk classification, financial indicators, and Decision Intelligence engine."""

from __future__ import annotations

from typing import Any

from app.config import (
    ILLUSTRATIVE_ANNUAL_RATE_PCT,
    RISK_LOW_THRESHOLD,
    RISK_MEDIUM_THRESHOLD,
)


RESPONSIBLE_USE_DISCLAIMER = (
    "Smart Lender is an AI-assisted decision-support and screening tool — not a bank or autonomous "
    "underwriting authority. Model predictions and estimated scores are derived from historical "
    "dataset patterns (n=614) and do not represent a guaranteed loan approval or rejection. "
    "Actual lending decisions require formal verification, income documentation, bureau checks, "
    "and lender-specific policy evaluation."
)


def classify_risk(
    prediction_score: float,
    low_threshold: float = RISK_LOW_THRESHOLD,
    medium_threshold: float = RISK_MEDIUM_THRESHOLD,
) -> dict[str, Any]:
    """Map an estimated model approval score [0, 1] to a structured risk tier."""
    score = max(0.0, min(1.0, float(prediction_score)))
    if score >= low_threshold:
        return {
            "category": "Low Risk",
            "slug": "low",
            "badge_class": "risk-low",
            "description": (
                f"Estimated model score ({score * 100:.1f}%) sits at or above the {low_threshold * 100:.0f}% "
                "Low Risk threshold based on historical model evaluation patterns."
            ),
            "threshold_rule": f"Score ≥ {low_threshold * 100:.0f}%",
        }
    if score >= medium_threshold:
        return {
            "category": "Medium Risk",
            "slug": "medium",
            "badge_class": "risk-medium",
            "description": (
                f"Estimated model score ({score * 100:.1f}%) falls in the borderline review band "
                f"({medium_threshold * 100:.0f}%–{(low_threshold * 100) - 0.1:.1f}%). Additional verification is recommended."
            ),
            "threshold_rule": f"{medium_threshold * 100:.0f}% ≤ Score < {low_threshold * 100:.0f}%",
        }
    return {
        "category": "High Risk",
        "slug": "high",
        "badge_class": "risk-high",
        "description": (
            f"Estimated model score ({score * 100:.1f}%) falls below the {medium_threshold * 100:.0f}% "
            "threshold, indicating elevated estimated risk under the trained model."
        ),
        "threshold_rule": f"Score < {medium_threshold * 100:.0f}%",
    }


def compute_financial_indicators(normalized_input: dict[str, Any]) -> dict[str, Any]:
    """Calculate transparent financial ratios from validated applicant inputs.

    Note on units: LoanAmount in the dataset is stored in thousands; ApplicantIncome and
    CoapplicantIncome are monthly figures in the same base currency unit.
    """
    app_income = float(normalized_input["ApplicantIncome"])
    coapp_income = float(normalized_input["CoapplicantIncome"])
    loan_amount_k = float(normalized_input["LoanAmount"])
    loan_term_months = float(normalized_input["Loan_Amount_Term"])
    credit_history = int(normalized_input["Credit_History"])
    dependents_raw = str(normalized_input.get("Dependents", "0")).strip()
    dependents_count = 3 if dependents_raw == "3+" else int(dependents_raw) if dependents_raw.isdigit() else 0

    total_monthly_income = app_income + coapp_income
    annual_household_income = total_monthly_income * 12.0
    loan_principal = loan_amount_k * 1000.0

    loan_to_annual_income = (
        round(loan_principal / annual_household_income, 2) if annual_household_income > 0 else None
    )
    loan_to_monthly_income = (
        round(loan_principal / total_monthly_income, 1) if total_monthly_income > 0 else None
    )

    # Illustrative reducing-balance EMI calculation (explicitly labeled as illustrative)
    monthly_rate = (ILLUSTRATIVE_ANNUAL_RATE_PCT / 100.0) / 12.0
    estimated_emi: float | None = None
    emi_to_income_pct: float | None = None
    if loan_term_months > 0 and loan_principal > 0:
        if monthly_rate > 0:
            factor = (1.0 + monthly_rate) ** loan_term_months
            estimated_emi = loan_principal * monthly_rate * factor / (factor - 1.0)
        else:
            estimated_emi = loan_principal / loan_term_months
        if total_monthly_income > 0:
            emi_to_income_pct = round((estimated_emi / total_monthly_income) * 100.0, 1)

    income_per_person = round(total_monthly_income / (1 + dependents_count), 0)

    # Note if income or loan deviates noticeably from training distribution
    scale_warnings: list[str] = []
    if app_income > 25000:
        scale_warnings.append(
            "Applicant income is above the typical range of the historical training dataset "
            "(median 3,812; 75th percentile 5,795). Model extrapolation outside the training distribution "
            "may be less reliable."
        )
    if loan_amount_k > 400:
        scale_warnings.append(
            "Requested loan amount exceeds the bulk of historical training samples "
            "(median 128K; 75th percentile 168K)."
        )

    return {
        "applicant_income": app_income,
        "coapplicant_income": coapp_income,
        "total_monthly_income": total_monthly_income,
        "annual_household_income": annual_household_income,
        "loan_amount_thousands": loan_amount_k,
        "loan_principal": loan_principal,
        "loan_term_months": int(loan_term_months),
        "loan_term_years": round(loan_term_months / 12.0, 1),
        "credit_history_label": "Good (1)" if credit_history == 1 else "Poor / Issues (0)",
        "credit_history_code": credit_history,
        "dependents_count": dependents_count,
        "loan_to_annual_income_ratio": loan_to_annual_income,
        "loan_to_monthly_income_months": loan_to_monthly_income,
        "estimated_emi": round(estimated_emi, 2) if estimated_emi is not None else None,
        "emi_to_income_pct": emi_to_income_pct,
        "illustrative_rate_pct": ILLUSTRATIVE_ANNUAL_RATE_PCT,
        "income_per_household_member": income_per_person,
        "has_coapplicant_income": coapp_income > 0,
        "scale_warnings": scale_warnings,
    }


def build_decision_intelligence_summary(
    *,
    prediction: int,
    prediction_score: float,
    risk_info: dict[str, Any],
    indicators: dict[str, Any],
    shap_data: dict[str, Any],
    normalized_input: dict[str, Any],
) -> dict[str, Any]:
    """Generate a structured, transparent explanation grounded in actual TreeSHAP output."""
    contributions = shap_data.get("contributions", [])
    top_positive = [c for c in contributions if c["shap_value"] > 0.005][:4]
    top_negative = [c for c in contributions if c["shap_value"] < -0.005][:4]

    # Rule-based observations (explicitly separated from SHAP model drivers!)
    positive_indicators: list[str] = []
    risk_indicators: list[str] = []
    review_areas: list[str] = []

    if indicators["credit_history_code"] == 1:
        positive_indicators.append(
            "Credit history meets prior repayment expectations (recorded as 1 in the model input)."
        )
    else:
        risk_indicators.append(
            "Credit history reflects prior repayment issues (recorded as 0), which historically strongly lowers estimated approval odds."
        )
        review_areas.append("Obtain a detailed credit bureau report to verify the nature and recency of past delinquencies.")

    if indicators["has_coapplicant_income"]:
        positive_indicators.append(
            f"Co-applicant contributes additional monthly income ({indicators['coapplicant_income']:,.0f}), diversifying household repayment capacity."
        )

    lti = indicators["loan_to_annual_income_ratio"]
    if lti is not None:
        if lti <= 3.0:
            positive_indicators.append(
                f"Loan-to-annual-income ratio ({lti:.2f}x) sits within a conservative range relative to household income."
            )
        elif lti <= 5.0:
            review_areas.append(
                f"Loan-to-annual-income ratio ({lti:.2f}x) is moderate; evaluate existing debt obligations not captured by the dataset."
            )
        else:
            risk_indicators.append(
                f"Loan-to-annual-income ratio ({lti:.2f}x) is elevated relative to stated household income."
            )
            review_areas.append("Assess whether a lower loan principal, longer term, or additional co-applicant income improves affordability.")

    emi_pct = indicators["emi_to_income_pct"]
    if emi_pct is not None:
        if emi_pct <= 35.0:
            positive_indicators.append(
                f"Illustrative EMI burden ({emi_pct:.1f}% of monthly income at {indicators['illustrative_rate_pct']:.1f}% p.a.) appears manageable before existing debts."
            )
        elif emi_pct <= 50.0:
            review_areas.append(
                f"Illustrative EMI burden ({emi_pct:.1f}% of monthly income) leaves tighter headroom for other recurring obligations."
            )
        else:
            risk_indicators.append(
                f"Illustrative EMI burden ({emi_pct:.1f}% of monthly income) exceeds 50% of stated gross household income."
            )

    if str(normalized_input.get("Self_Employed", "")).lower() == "yes":
        review_areas.append("Self-employed profile typically requires multi-year income tax returns or cash-flow verification.")

    if indicators["dependents_count"] >= 3:
        review_areas.append("Higher household dependent count may affect net disposable income available for loan servicing.")

    if not review_areas:
        review_areas.append("Verify standard KYC, bank statements, employment proof, and existing active EMIs not captured in the 11-feature model.")

    for warning in indicators.get("scale_warnings", []):
        review_areas.append(warning)

    outcome_phrase = "predicted as Likely Approved" if prediction == 1 else "flagged as Likely Not Approved / Needs Review"
    overview = (
        f"The XGBoost model {outcome_phrase} with an estimated model score of {prediction_score * 100:.1f}% "
        f"(classified as {risk_info['category']}). This assessment combines exact TreeSHAP feature contributions "
        f"from the model with transparent rule-based financial checks. Final lending decisions always remain with the lender."
    )

    if prediction == 1:
        suggestions = [
            "Prepare standard income proof, bank statements, and identity verification documents.",
            "Keep existing debt obligations and credit utilization low prior to formal underwriting.",
            "Confirm actual lender interest rates, fees, and eligibility policies before committing.",
        ]
    else:
        suggestions = [
            "Use the Scenario Lab to explore how adjusting loan amount, repayment term, or household income affects the model estimate.",
            "Address credit history concerns and review credit bureau records for accuracy.",
            "Consider applying with a qualified co-applicant or reducing requested principal to improve affordability indicators.",
        ]

    # Key prediction drivers directly from exact SHAP
    key_drivers = []
    for item in shap_data.get("top_drivers", [])[:5]:
        effect = "pushed toward approval" if item["shap_value"] > 0 else "pushed toward risk / rejection"
        key_drivers.append(
            f"{item['label']} ({item['shap_value']:+.3f} log-odds) {effect}."
        )

    return {
        "overview": overview,
        "positive_indicators": positive_indicators or ["No standout rule-based positive indicators beyond baseline profile inputs."],
        "risk_indicators": risk_indicators or ["No major rule-based risk flags triggered by stated financial inputs."],
        "key_drivers": key_drivers,
        "top_positive_shap": top_positive,
        "top_negative_shap": top_negative,
        "review_areas": review_areas,
        "suggestions": suggestions,
        "disclaimer": RESPONSIBLE_USE_DISCLAIMER,
    }
