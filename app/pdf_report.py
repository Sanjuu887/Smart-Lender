"""Professional ReportLab PDF generator for Smart Lender 2.0 assessments."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import Any

from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.intelligence import RESPONSIBLE_USE_DISCLAIMER

NAVY = colors.HexColor("#0B1220")
NAVY_SOFT = colors.HexColor("#132036")
TEAL = colors.HexColor("#0D9488")
TEAL_LIGHT = colors.HexColor("#CCFBF1")
EMERALD = colors.HexColor("#059669")
AMBER = colors.HexColor("#D97706")
ROSE = colors.HexColor("#DC2626")
SLATE_900 = colors.HexColor("#0F172A")
SLATE_700 = colors.HexColor("#334155")
SLATE_500 = colors.HexColor("#64748B")
SLATE_200 = colors.HexColor("#E2E8F0")
SLATE_50 = colors.HexColor("#F8FAFC")


def _safe_text(value: Any) -> str:
    if value is None or value == "":
        return "-"
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _fmt_money(val: Any) -> str:
    try:
        return f"{float(val):,.0f}"
    except (TypeError, ValueError):
        return "-"


def _build_shap_drawing(top_drivers: list[dict[str, Any]], width_pt: float) -> Drawing:
    """Render a crisp vector horizontal bar chart of exact TreeSHAP feature contributions."""
    items = top_drivers[:8]
    row_h = 18
    pad_top = 18
    pad_bottom = 14
    height_pt = pad_top + pad_bottom + row_h * max(1, len(items))
    drawing = Drawing(width_pt, height_pt)

    label_w = 148
    chart_x = label_w + 8
    chart_w = width_pt - chart_x - 54
    center_x = chart_x + chart_w / 2.0

    # Background panel
    drawing.add(Rect(0, 0, width_pt, height_pt, fillColor=SLATE_50, strokeColor=SLATE_200, strokeWidth=0.6))

    # Axis headers
    drawing.add(String(chart_x, height_pt - 12, "<- Increases Risk", fontName="Helvetica", fontSize=6.8, fillColor=ROSE))
    drawing.add(String(chart_x + chart_w - 72, height_pt - 12, "Supports Approval ->", fontName="Helvetica", fontSize=6.8, fillColor=EMERALD))

    # Zero baseline
    drawing.add(Line(center_x, pad_bottom - 2, center_x, height_pt - pad_top + 2, strokeColor=colors.HexColor("#94A3B8"), strokeWidth=0.8))

    max_abs = max((abs(float(i.get("shap_value", 0))) for i in items), default=0.1) or 0.1
    half_w = chart_w / 2.0 - 4

    for idx, item in enumerate(items):
        y = height_pt - pad_top - (idx + 1) * row_h + 4
        sv = float(item.get("shap_value", 0))
        bar_len = max(2.0, abs(sv) / max_abs * half_w)
        label = str(item.get("label", item.get("feature", "")))[:26]
        drawing.add(String(8, y + 2, label, fontName="Helvetica", fontSize=7.4, fillColor=SLATE_700))

        if sv >= 0:
            drawing.add(Rect(center_x, y, bar_len, 10, fillColor=TEAL, strokeColor=None))
            val_text = f"+{sv:.3f}"
            val_color = EMERALD
        else:
            drawing.add(Rect(center_x - bar_len, y, bar_len, 10, fillColor=ROSE, strokeColor=None))
            val_text = f"{sv:.3f}"
            val_color = ROSE

        drawing.add(String(chart_x + chart_w + 6, y + 2, val_text, fontName="Helvetica-Bold", fontSize=7.0, fillColor=val_color))

    return drawing


def generate_assessment_pdf(
    *,
    assessment: dict[str, Any],
    model_info: dict[str, Any] | None = None,
    scenario_comparison: dict[str, Any] | None = None,
) -> bytes:
    """Build a polished Smart Lender 2.0 PDF report from real assessment data."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=32 * mm,
        bottomMargin=18 * mm,
    )
    avail_w = A4[0] - 32 * mm

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SLTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=18, textColor=SLATE_900, alignment=0, spaceAfter=3))
    styles.add(ParagraphStyle(name="SLSub", parent=styles["Normal"], fontName="Helvetica", fontSize=9, textColor=SLATE_500, spaceAfter=10))
    styles.add(ParagraphStyle(name="SLSection", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11, textColor=NAVY, spaceBefore=11, spaceAfter=5, keepWithNext=1))
    styles.add(ParagraphStyle(name="SLBody", parent=styles["Normal"], fontName="Helvetica", fontSize=8.6, leading=12.4, textColor=SLATE_700))
    styles.add(ParagraphStyle(name="SLMuted", parent=styles["Normal"], fontName="Helvetica", fontSize=7.8, leading=11, textColor=SLATE_500))
    styles.add(ParagraphStyle(name="SLKPI", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=12.5, textColor=SLATE_900, leading=15))
    styles.add(ParagraphStyle(name="SLKPILabel", parent=styles["Normal"], fontName="Helvetica", fontSize=7.2, textColor=SLATE_500, leading=9))

    ref = str(assessment.get("reference_number", "SL-REPORT"))
    created_raw = assessment.get("created_at") or datetime.now().isoformat()
    try:
        dt = datetime.fromisoformat(str(created_raw).replace("Z", "+00:00"))
        dt_str = dt.strftime("%d %b %Y, %I:%M %p")
    except ValueError:
        dt_str = str(created_raw)

    prediction = int(assessment.get("prediction", 0))
    result_label = str(assessment.get("result_label", "Loan Approved" if prediction == 1 else "Loan Not Approved"))
    score = float(assessment.get("prediction_score", 0.0))
    risk_category = str(assessment.get("risk_category", "Unknown"))
    summary_data = assessment.get("summary_data", {}) or {}
    shap_data = assessment.get("shap_data", {}) or {}
    indicators = summary_data.get("indicators", {}) or {}

    if risk_category == "Low Risk":
        risk_color = "#059669"
    elif risk_category == "Medium Risk":
        risk_color = "#D97706"
    else:
        risk_color = "#DC2626"
    pred_color = "#059669" if prediction == 1 else "#DC2626"

    story: list[Any] = []
    story.append(Paragraph("Loan Risk Assessment Report", styles["SLTitle"]))
    story.append(Paragraph(f"Reference: <b>{_safe_text(ref)}</b> &nbsp;|&nbsp; Generated: {_safe_text(dt_str)} &nbsp;|&nbsp; Model Version: {_safe_text(assessment.get('model_version', '2.0.0'))}", styles["SLSub"]))

    # KPI Summary Strip
    kpi_data = [[
        [Paragraph("MODEL PREDICTION", styles["SLKPILabel"]), Paragraph(f"<font color='{pred_color}'>{_safe_text(result_label)}</font>", styles["SLKPI"])],
        [Paragraph("ESTIMATED MODEL SCORE*", styles["SLKPILabel"]), Paragraph(f"{score * 100:.1f}%", styles["SLKPI"])],
        [Paragraph("ESTIMATED RISK TIER", styles["SLKPILabel"]), Paragraph(f"<font color='{risk_color}'>{_safe_text(risk_category)}</font>", styles["SLKPI"])],
    ]]
    kpi_table = Table(kpi_data, colWidths=[avail_w / 3.0] * 3)
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SLATE_50),
        ("BOX", (0, 0), (-1, -1), 0.75, SLATE_200),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, SLATE_200),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(kpi_table)
    story.append(Spacer(1, 3))
    story.append(Paragraph("*Estimated model score reflects the trained XGBoost classifier output and is not a guaranteed probability of real-world bank approval.", styles["SLMuted"]))

    # Overview
    overview = summary_data.get("overview")
    if overview:
        story.append(Paragraph("Assessment Overview", styles["SLSection"]))
        story.append(Paragraph(_safe_text(overview), styles["SLBody"]))

    def _kv_table(title: str, rows: list[tuple[str, str]]) -> None:
        story.append(Paragraph(title, styles["SLSection"]))
        data = [[Paragraph("<b>Attribute</b>", styles["SLBody"]), Paragraph("<b>Submitted / Computed Value</b>", styles["SLBody"])]]
        for k, v in rows:
            data.append([Paragraph(_safe_text(k), styles["SLBody"]), Paragraph(_safe_text(v), styles["SLBody"])])
        tbl = Table(data, colWidths=[avail_w * 0.44, avail_w * 0.56], repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SLATE_50]),
            ("GRID", (0, 0), (-1, -1), 0.35, SLATE_200),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(tbl)

    # Side-by-side layout on page 1: Applicant Profile + Financial Indicators
    _kv_table(
        "Applicant Profile",
        [
            ("Applicant Name", assessment.get("applicant_name") or "Not provided"),
            ("Email Address", assessment.get("email_address") or "Not provided"),
            ("Phone Number", assessment.get("phone_number") or "Not provided"),
            ("Age", str(assessment.get("age")) if assessment.get("age") else "Not provided"),
            ("Gender / Marital Status", f"{assessment.get('gender', '-')} / {assessment.get('married', '-')}"),
            ("Dependents", str(assessment.get("dependents", "-"))),
            ("Education / Self-Employed", f"{assessment.get('education', '-')} / {assessment.get('self_employed', '-')}"),
            ("Property Area", str(assessment.get("property_area", "-"))),
        ],
    )

    lti_val = assessment.get("loan_to_income_ratio")
    emi_val = assessment.get("estimated_emi")
    emi_pct = assessment.get("emi_to_income_ratio")
    rate_pct = indicators.get("illustrative_rate_pct", 9.5)
    credit_label = "Good (1 — Meets prior repayment criteria)" if int(assessment.get("credit_history", 0)) == 1 else "Poor (0 — Prior repayment issues)"

    _kv_table(
        "Financial Profile & Derived Indicators",
        [
            ("Applicant Monthly Income", _fmt_money(assessment.get("applicant_income"))),
            ("Co-applicant Monthly Income", _fmt_money(assessment.get("coapplicant_income"))),
            ("Combined Monthly Income", _fmt_money(float(assessment.get("applicant_income", 0)) + float(assessment.get("coapplicant_income", 0)))),
            ("Requested Loan Amount", f"{_fmt_money(assessment.get('loan_amount'))}K ({_fmt_money(float(assessment.get('loan_amount', 0)) * 1000)})"),
            ("Repayment Term", f"{float(assessment.get('loan_term', 0)):.0f} months"),
            ("Credit History Input", credit_label),
            ("Loan-to-Annual-Income Ratio", f"{float(lti_val):.2f}x" if lti_val is not None else "N/A"),
            (f"Illustrative Monthly EMI ({rate_pct:.1f}% p.a.)", f"{_fmt_money(emi_val)} ({float(emi_pct):.1f}% of gross income)" if emi_val is not None and emi_pct is not None else "N/A"),
        ],
    )

    # === PAGE 2: EXPLAINABILITY, DECISION INTELLIGENCE & MODEL CARD ===
    story.append(PageBreak())
    story.append(Paragraph("Explainability &amp; Decision Intelligence", styles["SLTitle"]))
    story.append(Paragraph("Exact TreeSHAP Feature Attributions &amp; Structured Review Observations", styles["SLSub"]))

    top_drivers = shap_data.get("top_drivers") or []
    if shap_data.get("available") and top_drivers:
        story.append(Paragraph("Exact TreeSHAP Feature Contributions (Log-Odds Impact)", styles["SLSection"]))
        story.append(Paragraph(
            f"Base model log-odds margin: <b>{float(shap_data.get('base_value', 0)):+.3f}</b> &nbsp;|&nbsp; "
            f"Final assessment margin: <b>{float(shap_data.get('total_margin', 0)):+.3f}</b> &nbsp;|&nbsp; "
            "Method: XGBoost native TreeSHAP (pred_contribs).",
            styles["SLMuted"],
        ))
        story.append(Spacer(1, 4))
        story.append(_build_shap_drawing(top_drivers, avail_w))
        story.append(Spacer(1, 4))
    else:
        story.append(Paragraph("TreeSHAP Explainability", styles["SLSection"]))
        story.append(Paragraph("Exact TreeSHAP attribution data was not recorded for this assessment.", styles["SLMuted"]))

    def _bullets(title: str, items: list[str], color_hex: str) -> None:
        if not items:
            return
        story.append(Paragraph(title, styles["SLSection"]))
        html = "<br/>".join(f"<font color='{color_hex}'>&#9632;</font>&nbsp; {_safe_text(item)}" for item in items)
        story.append(Paragraph(html, styles["SLBody"]))

    _bullets("Positive Indicators (Rule-Based Observations)", summary_data.get("positive_indicators", []), "#059669")
    _bullets("Risk Indicators (Rule-Based Observations)", summary_data.get("risk_indicators", []), "#DC2626")
    _bullets("Suggested Areas for Additional Review", summary_data.get("review_areas", []), "#D97706")
    _bullets("Recommended Next Steps", summary_data.get("suggestions", []), "#0D9488")

    # Optional Scenario Comparison section
    if scenario_comparison:
        story.append(Paragraph("What-If Scenario Comparison", styles["SLSection"]))
        orig = scenario_comparison.get("original", {})
        scen = scenario_comparison.get("scenario", {})
        sc_rows = [
            [Paragraph("<b>Metric</b>", styles["SLBody"]), Paragraph("<b>Original</b>", styles["SLBody"]), Paragraph("<b>Scenario</b>", styles["SLBody"])],
            [Paragraph("Prediction", styles["SLBody"]), Paragraph(_safe_text(orig.get("result")), styles["SLBody"]), Paragraph(_safe_text(scen.get("result")), styles["SLBody"])],
            [Paragraph("Estimated Model Score", styles["SLBody"]), Paragraph(f"{float(orig.get('probability_approved', 0)) * 100:.1f}%", styles["SLBody"]), Paragraph(f"{float(scen.get('probability_approved', 0)) * 100:.1f}%", styles["SLBody"])],
            [Paragraph("Risk Category", styles["SLBody"]), Paragraph(_safe_text(orig.get("risk_category")), styles["SLBody"]), Paragraph(_safe_text(scen.get("risk_category")), styles["SLBody"])],
        ]
        sc_tbl = Table(sc_rows, colWidths=[avail_w * 0.4, avail_w * 0.3, avail_w * 0.3])
        sc_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), TEAL_LIGHT),
            ("GRID", (0, 0), (-1, -1), 0.35, SLATE_200),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ]))
        story.append(sc_tbl)

    # Model Information (real metrics from evaluation_report.json)
    story.append(Paragraph("Model Information &amp; Evaluation Context", styles["SLSection"]))
    deployed = (model_info or {}).get("deployed_model", {})
    orig_metrics = deployed.get("original_reported_metrics", {})
    cv_rows = (model_info or {}).get("model_comparison", [])
    xgb_row = next((r for r in cv_rows if r.get("name") == "XGBoost (Baseline)"), {})

    model_rows = [
        [Paragraph("<b>Parameter / Metric</b>", styles["SLBody"]), Paragraph("<b>Value</b>", styles["SLBody"])],
        [Paragraph("Deployed Algorithm", styles["SLBody"]), Paragraph(_safe_text(deployed.get("algorithm", "XGBoost")), styles["SLBody"])],
        [Paragraph("Encoded Features", styles["SLBody"]), Paragraph(str(deployed.get("total_features", 20)), styles["SLBody"])],
        [Paragraph("Original Reported Train / Test Accuracy", styles["SLBody"]), Paragraph(f"{float(orig_metrics.get('train_accuracy', 0)) * 100:.1f}% / {float(orig_metrics.get('test_accuracy', 0)) * 100:.1f}%" if orig_metrics.get("test_accuracy") is not None else "N/A", styles["SLBody"])],
        [Paragraph("5-Fold CV Accuracy / ROC-AUC (XGBoost Baseline)", styles["SLBody"]), Paragraph(f"{float(xgb_row.get('cv_accuracy_mean', 0)) * 100:.1f}% / {float(xgb_row.get('cv_roc_auc_mean', 0)):.3f}" if xgb_row else "N/A", styles["SLBody"])],
        [Paragraph("Original Training Timestamp", styles["SLBody"]), Paragraph(_safe_text(deployed.get("original_training_timestamp", "Unknown")), styles["SLBody"])],
    ]
    m_tbl = Table(model_rows, colWidths=[avail_w * 0.52, avail_w * 0.48])
    m_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SLATE_50]),
        ("GRID", (0, 0), (-1, -1), 0.35, SLATE_200),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
    ]))
    story.append(m_tbl)

    story.append(Paragraph("Responsible Use Disclaimer", styles["SLSection"]))
    story.append(Paragraph(_safe_text(RESPONSIBLE_USE_DISCLAIMER), styles["SLMuted"]))

    def _draw_chrome(canvas, _doc) -> None:
        canvas.saveState()
        # Top navy header bar + thin teal accent strip
        canvas.setFillColor(NAVY)
        canvas.rect(0, A4[1] - 24 * mm, A4[0], 24 * mm, stroke=0, fill=1)
        canvas.setFillColor(TEAL)
        canvas.rect(0, A4[1] - 25.2 * mm, A4[0], 1.2 * mm, stroke=0, fill=1)

        # Geometric logo mark
        lx, ly = 16 * mm, A4[1] - 16.5 * mm
        canvas.setFillColor(TEAL)
        canvas.roundRect(lx, ly, 8.5 * mm, 8.5 * mm, 1.5 * mm, stroke=0, fill=1)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 9.5)
        canvas.drawCentredString(lx + 4.25 * mm, ly + 2.7 * mm, "SL")

        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 12.5)
        canvas.drawString(lx + 11.5 * mm, A4[1] - 12.5 * mm, "Smart Lender")
        canvas.setFillColor(colors.HexColor("#94A3B8"))
        canvas.setFont("Helvetica", 7.8)
        canvas.drawString(lx + 11.5 * mm, A4[1] - 17 * mm, "Intelligent Loan Risk Assessment & Decision Intelligence")

        canvas.setFillColor(colors.HexColor("#CBD5E1"))
        canvas.setFont("Helvetica", 7.8)
        canvas.drawRightString(A4[0] - 16 * mm, A4[1] - 12.5 * mm, f"REF: {ref}")
        canvas.drawRightString(A4[0] - 16 * mm, A4[1] - 17 * mm, dt_str)

        # Footer
        canvas.setStrokeColor(SLATE_200)
        canvas.setLineWidth(0.5)
        canvas.line(16 * mm, 13 * mm, A4[0] - 16 * mm, 13 * mm)
        canvas.setFillColor(SLATE_500)
        canvas.setFont("Helvetica", 7.2)
        canvas.drawString(16 * mm, 8.5 * mm, "Smart Lender 2.0  |  Decision-support estimate — not a final bank decision.")
        canvas.drawRightString(A4[0] - 16 * mm, 8.5 * mm, f"Page {canvas.getPageNumber()}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_draw_chrome, onLaterPages=_draw_chrome)
    buffer.seek(0)
    return buffer.getvalue()
