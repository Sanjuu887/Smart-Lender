"""Smart Lender 2.0 — Flask Application & Decision Intelligence API."""

from __future__ import annotations

import secrets
from datetime import datetime
from typing import Any

from flask import (
    Flask,
    Response,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from app.config import (
    APP_NAME,
    APP_TAGLINE,
    APP_VERSION,
    DEBUG,
    RISK_LOW_THRESHOLD,
    RISK_MEDIUM_THRESHOLD,
    SECRET_KEY,
)
from app.database import AssessmentDatabase
from app.intelligence import (
    RESPONSIBLE_USE_DISCLAIMER,
    build_decision_intelligence_summary,
    classify_risk,
    compute_financial_indicators,
)
from app.pdf_report import generate_assessment_pdf
from app.predictor import (
    SmartLenderPredictor,
    validate_and_normalize_application,
)

app = Flask(__name__)
app.config["SECRET_KEY"] = SECRET_KEY
app.config["DEBUG"] = DEBUG
app.config["MAX_CONTENT_LENGTH"] = 256 * 1024  # 256 KB safe request limit
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

# Load ML model artifacts and initialize SQLite database once at startup
predictor = SmartLenderPredictor()
db = AssessmentDatabase()


@app.after_request
def apply_security_headers(response: Response) -> Response:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


@app.context_processor
def inject_app_globals() -> dict[str, Any]:
    return {
        "app_name": APP_NAME,
        "app_tagline": APP_TAGLINE,
        "app_version": APP_VERSION,
        "risk_low_pct": int(round(RISK_LOW_THRESHOLD * 100)),
        "risk_medium_pct": int(round(RISK_MEDIUM_THRESHOLD * 100)),
    }


def _generate_reference_number() -> str:
    now = datetime.now()
    token = secrets.token_hex(3).upper()
    return f"SL-{now.strftime('%Y%m')}-{token}"


def _run_full_assessment(
    raw_data: Any,
    *,
    require_contact: bool = False,
    persist: bool = True,
) -> dict[str, Any]:
    """Execute validation -> preprocessing -> XGBoost -> TreeSHAP -> Risk & Intelligence -> SQLite."""
    normalized, encoded = validate_and_normalize_application(
        raw_data, require_contact=require_contact
    )
    ml_result = predictor.predict(encoded, include_shap=True)
    score = float(ml_result["probability_approved"])
    risk_info = classify_risk(score)
    indicators = compute_financial_indicators(normalized)
    intelligence = build_decision_intelligence_summary(
        prediction=ml_result["prediction"],
        prediction_score=score,
        risk_info=risk_info,
        indicators=indicators,
        shap_data=ml_result["shap"],
        normalized_input=normalized,
    )

    created_at = datetime.now().isoformat(timespec="seconds")
    reference_number = _generate_reference_number()

    record: dict[str, Any] = {
        "reference_number": reference_number,
        "created_at": created_at,
        "applicant_name": normalized.get("ApplicantName", ""),
        "email_address": normalized.get("EmailAddress", ""),
        "phone_number": normalized.get("PhoneNumber", ""),
        "age": normalized.get("Age"),
        "gender": normalized["Gender"],
        "married": normalized["Married"],
        "dependents": normalized["Dependents"],
        "education": normalized["Education"],
        "self_employed": normalized["Self_Employed"],
        "property_area": normalized["Property_Area"],
        "applicant_income": normalized["ApplicantIncome"],
        "coapplicant_income": normalized["CoapplicantIncome"],
        "loan_amount": normalized["LoanAmount"],
        "loan_term": normalized["Loan_Amount_Term"],
        "credit_history": normalized["Credit_History"],
        "prediction": ml_result["prediction"],
        "result_label": ml_result["result"],
        "prediction_score": score,
        "risk_category": risk_info["category"],
        "loan_to_income_ratio": indicators["loan_to_annual_income_ratio"],
        "estimated_emi": indicators["estimated_emi"],
        "emi_to_income_ratio": indicators["emi_to_income_pct"],
        "shap_data": ml_result["shap"],
        "summary_data": {
            **intelligence,
            "risk_info": risk_info,
            "indicators": indicators,
            "probability_not_approved": ml_result["probability_not_approved"],
        },
        "raw_inputs": normalized,
        "model_version": ml_result["model_version"],
    }

    if persist:
        record["id"] = db.save_assessment(record)

    return record


# ---------------------------------------------------------------------------
# Web Pages
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET"])
def index() -> str:
    model_info = predictor.get_model_info()
    analytics = db.get_portfolio_analytics()
    return render_template("index.html", model_info=model_info, analytics=analytics)


@app.route("/predict", methods=["GET"])
def predict_form() -> str:
    return render_template("predict.html", model_info=predictor.get_model_info())


@app.route("/predict", methods=["POST"])
def predict_loan() -> tuple[str, int] | str:
    try:
        assessment = _run_full_assessment(request.form, require_contact=False, persist=True)
        # Keep lightweight reference in session for backward-compatible /download-report
        session["last_assessment_ref"] = assessment["reference_number"]
        return redirect(url_for("view_assessment", identifier=assessment["reference_number"]))
    except ValueError as exc:
        return render_template("error.html", error_message=str(exc), status_code=400), 400
    except RuntimeError as exc:
        return render_template("error.html", error_message=str(exc), status_code=500), 500
    except Exception:
        return (
            render_template(
                "error.html",
                error_message="An unexpected error occurred while processing the assessment.",
                status_code=500,
            ),
            500,
        )


@app.route("/assessment/<identifier>", methods=["GET"])
def view_assessment(identifier: str) -> tuple[str, int] | str:
    assessment = db.get_assessment(identifier)
    if not assessment:
        return (
            render_template(
                "error.html",
                error_message="The requested assessment record could not be found.",
                status_code=404,
            ),
            404,
        )
    session["last_assessment_ref"] = assessment["reference_number"]
    model_info = predictor.get_model_info()
    return render_template(
        "result.html",
        assessment=assessment,
        model_info=model_info,
    )


@app.route("/dashboard", methods=["GET"])
def dashboard() -> str:
    analytics = db.get_portfolio_analytics()
    model_info = predictor.get_model_info()
    return render_template("dashboard.html", analytics=analytics, model_info=model_info)


@app.route("/scenario-lab", methods=["GET"])
def scenario_lab() -> str:
    ref = request.args.get("ref", "").strip()
    seed_assessment = db.get_assessment(ref) if ref else None
    recent = db.list_assessments(limit=12)
    return render_template(
        "scenario_lab.html",
        seed_assessment=seed_assessment,
        recent_assessments=recent,
    )


@app.route("/history", methods=["GET"])
def history_page() -> str:
    search = request.args.get("q", "").strip()
    prediction_filter = request.args.get("prediction", "").strip()
    risk_filter = request.args.get("risk", "").strip()
    sort_by = request.args.get("sort", "date").strip()
    sort_dir = request.args.get("dir", "desc").strip()

    records = db.list_assessments(
        search=search,
        prediction=prediction_filter,
        risk=risk_filter,
        sort_by=sort_by,
        sort_dir=sort_dir,
    )
    analytics = db.get_portfolio_analytics()
    return render_template(
        "history.html",
        records=records,
        totals=analytics["totals"],
        filters={
            "q": search,
            "prediction": prediction_filter,
            "risk": risk_filter,
            "sort": sort_by,
            "dir": sort_dir,
        },
    )


@app.route("/how-it-works", methods=["GET"])
def how_it_works() -> str:
    model_info = predictor.get_model_info()
    return render_template("how_it_works.html", model_info=model_info)


# Preserve legacy routes cleanly without empty/duplicate pages
@app.route("/about", methods=["GET"])
def about_page():
    return redirect(url_for("how_it_works"))


@app.route("/contact", methods=["GET"])
def contact_page():
    return redirect(url_for("how_it_works"))


# ---------------------------------------------------------------------------
# PDF Report Export
# ---------------------------------------------------------------------------

def _pdf_response_for(assessment: dict[str, Any]) -> Response:
    pdf_bytes = generate_assessment_pdf(
        assessment=assessment,
        model_info=predictor.get_model_info(),
    )
    safe_ref = "".join(ch for ch in str(assessment.get("reference_number", "report")) if ch.isalnum() or ch == "-")
    filename = f"smart-lender-{safe_ref}.pdf"
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.route("/download-report", methods=["GET"])
def download_report() -> Response | tuple[str, int]:
    ref = session.get("last_assessment_ref")
    if ref:
        assessment = db.get_assessment(ref)
        if assessment:
            return _pdf_response_for(assessment)
    return (
        render_template(
            "error.html",
            error_message="No recent assessment report is available. Run an assessment first.",
            status_code=404,
        ),
        404,
    )


@app.route("/download-report/<identifier>", methods=["GET"])
def download_report_by_id(identifier: str) -> Response | tuple[str, int]:
    assessment = db.get_assessment(identifier)
    if not assessment:
        return (
            render_template(
                "error.html",
                error_message="Assessment report not found.",
                status_code=404,
            ),
            404,
        )
    return _pdf_response_for(assessment)


# ---------------------------------------------------------------------------
# JSON API Endpoints
# ---------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health_check() -> Response:
    return jsonify({
        "status": "ok",
        "app": APP_NAME,
        "version": APP_VERSION,
        "model_loaded": predictor.model is not None,
    })


@app.route("/api/predict", methods=["POST"])
def api_predict() -> tuple[Response, int] | Response:
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON payload."}), 400
    try:
        persist = bool(payload.get("persist", True))
        assessment = _run_full_assessment(payload, require_contact=False, persist=persist)
        return jsonify({
            "status": "success",
            "assessment": assessment,
            "disclaimer": RESPONSIBLE_USE_DISCLAIMER,
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return jsonify({"error": "Prediction failed due to an internal error."}), 500


@app.route("/api/simulate", methods=["POST"])
def api_simulate() -> tuple[Response, int] | Response:
    """Compare original application inputs against a modified What-if scenario using the same model."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON payload."}), 400

    original_raw = payload.get("original")
    scenario_raw = payload.get("scenario")
    if not isinstance(original_raw, dict) or not isinstance(scenario_raw, dict):
        return jsonify({"error": "Both 'original' and 'scenario' input objects are required."}), 400

    # Restrict scenario overrides strictly to numeric financial sliders while preserving all other fields
    allowed_overrides = {
        "ApplicantIncome",
        "CoapplicantIncome",
        "LoanAmount",
        "Loan_Amount_Term",
    }
    merged_scenario = dict(original_raw)
    for key in allowed_overrides:
        if key in scenario_raw and scenario_raw[key] is not None and str(scenario_raw[key]).strip() != "":
            merged_scenario[key] = scenario_raw[key]

    try:
        orig_norm, orig_enc = validate_and_normalize_application(original_raw, require_contact=False)
        scen_norm, scen_enc = validate_and_normalize_application(merged_scenario, require_contact=False)

        orig_pred = predictor.predict(orig_enc, include_shap=True)
        scen_pred = predictor.predict(scen_enc, include_shap=True)

        orig_risk = classify_risk(orig_pred["probability_approved"])
        scen_risk = classify_risk(scen_pred["probability_approved"])

        orig_ind = compute_financial_indicators(orig_norm)
        scen_ind = compute_financial_indicators(scen_norm)

        score_delta_pct = round(
            (scen_pred["probability_approved"] - orig_pred["probability_approved"]) * 100.0, 2
        )

        # Compute explicit input differences
        diffs = []
        labels = {
            "ApplicantIncome": "Applicant Income",
            "CoapplicantIncome": "Co-applicant Income",
            "LoanAmount": "Loan Amount (K)",
            "Loan_Amount_Term": "Loan Term (Months)",
        }
        for key, label in labels.items():
            ov = float(orig_norm[key])
            sv = float(scen_norm[key])
            diffs.append({
                "field": key,
                "label": label,
                "original": ov,
                "scenario": sv,
                "delta": round(sv - ov, 2),
                "changed": abs(sv - ov) > 1e-9,
            })

        return jsonify({
            "status": "success",
            "original": {
                "prediction": orig_pred["prediction"],
                "result": orig_pred["result"],
                "score": orig_pred["probability_approved"],
                "score_pct": round(orig_pred["probability_approved"] * 100, 1),
                "risk": orig_risk,
                "indicators": orig_ind,
                "shap_top": orig_pred["shap"].get("top_drivers", [])[:6],
            },
            "scenario": {
                "prediction": scen_pred["prediction"],
                "result": scen_pred["result"],
                "score": scen_pred["probability_approved"],
                "score_pct": round(scen_pred["probability_approved"] * 100, 1),
                "risk": scen_risk,
                "indicators": scen_ind,
                "shap_top": scen_pred["shap"].get("top_drivers", [])[:6],
            },
            "comparison": {
                "score_delta_pct": score_delta_pct,
                "prediction_changed": orig_pred["prediction"] != scen_pred["prediction"],
                "risk_changed": orig_risk["category"] != scen_risk["category"],
                "input_diffs": diffs,
            },
            "note": (
                "Simulated results are model estimates evaluated by the same preserved XGBoost pipeline "
                "without retraining. They do not guarantee that a bank will approve a modified application."
            ),
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        return jsonify({"error": "Scenario simulation failed."}), 500


@app.route("/api/analytics", methods=["GET"])
def api_analytics() -> Response:
    return jsonify(db.get_portfolio_analytics())


@app.route("/api/history", methods=["GET"])
def api_history() -> Response:
    records = db.list_assessments(
        search=request.args.get("q", ""),
        prediction=request.args.get("prediction", ""),
        risk=request.args.get("risk", ""),
        sort_by=request.args.get("sort", "date"),
        sort_dir=request.args.get("dir", "desc"),
    )
    return jsonify({"count": len(records), "records": records})


@app.route("/api/history/<identifier>", methods=["DELETE"])
def api_delete_history(identifier: str) -> tuple[Response, int] | Response:
    deleted = db.delete_assessment(identifier)
    if not deleted:
        return jsonify({"error": "Assessment record not found."}), 404
    return jsonify({"status": "deleted", "identifier": identifier})


@app.route("/api/model-info", methods=["GET"])
def api_model_info() -> Response:
    return jsonify(predictor.get_model_info())


# ---------------------------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------------------------

@app.errorhandler(404)
def not_found(_error: Exception) -> tuple[str, int]:
    if request.path.startswith("/api/"):
        return jsonify({"error": "Endpoint not found."}), 404
    return (
        render_template("error.html", error_message="The page you requested was not found.", status_code=404),
        404,
    )


@app.errorhandler(413)
def payload_too_large(_error: Exception) -> tuple[str, int]:
    if request.path.startswith("/api/"):
        return jsonify({"error": "Request payload is too large."}), 413
    return (
        render_template("error.html", error_message="Submitted request is too large.", status_code=413),
        413,
    )


@app.errorhandler(500)
def server_error(_error: Exception) -> tuple[str, int]:
    if request.path.startswith("/api/"):
        return jsonify({"error": "An internal server error occurred."}), 500
    return (
        render_template("error.html", error_message="An internal server error occurred.", status_code=500),
        500,
    )


if __name__ == "__main__":
    app.run(debug=DEBUG)
