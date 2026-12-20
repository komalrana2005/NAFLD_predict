"""PDF report construction kept independent from the Streamlit interface."""

from __future__ import annotations

from datetime import datetime
from typing import Any


def _pdf_text(value: Any) -> str:
    """Return text compatible with FPDF's built-in Helvetica font."""
    text = str(value)
    replacements = {
        "masld": "nafld", "MASLD": "NAFLD",
        "—": "-", "–": "-", "’": "'", "‘": "'", "“": '"', "”": '"',
        "•": "-", "…": "...", "×": "x",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text.encode("latin-1", "replace").decode("latin-1")


def _section_title(pdf, title: str) -> None:
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(15, 118, 110)
    pdf.multi_cell(0, 7, _pdf_text(title))
    pdf.set_draw_color(203, 213, 225)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(2)
    pdf.set_text_color(31, 41, 55)


def _body(pdf, text: Any, *, indent: bool = False) -> None:
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 5.5, _pdf_text(text), new_x="LMARGIN", new_y="NEXT")
    if indent:
        pdf.ln(0.5)


def build_pdf_report(
    *,
    mode: str,
    result: dict,
    diet_plan: dict,
    displayed_probability: float,
    clinical_inputs: dict | None = None,
    image_filename: str | None = None,
) -> bytes:
    """Build an educational NAFLD screening report as downloadable PDF bytes.

    ``diet_plan`` is deliberately supplied by the caller so the PDF contains the
    same MedGemma or safe fallback guidance already shown in the UI.
    """
    try:
        from fpdf import FPDF
    except ImportError as exc:  # Helpful if requirements have not been installed yet.
        raise RuntimeError("PDF support is unavailable. Install the project requirements and try again.") from exc

    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.set_margins(16, 16, 16)
    pdf.add_page()

    pdf.set_fill_color(13, 148, 136)
    pdf.rect(0, 0, pdf.w, 30, style="F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_xy(16, 9)
    pdf.cell(0, 8, "NAFLD Screening Report")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_xy(16, 19)
    pdf.cell(0, 5, f"Educational AI screening report | Generated {datetime.now().strftime('%d %b %Y, %H:%M')}")
    pdf.ln(23)
    pdf.set_text_color(31, 41, 55)

    _section_title(pdf, "Screening result")
    _body(pdf, f"Mode: {mode}")
    _body(pdf, f"Prediction: {result.get('prediction', 'Not available')}")
    _body(pdf, f"Risk level: {result.get('risk_level', 'Not available')}")
    _body(pdf, f"Displayed NAFLD probability: {displayed_probability:.2%}")

    _section_title(pdf, "Recommendations")
    for recommendation in result.get("solutions", []):
        _body(pdf, f"- {recommendation}", indent=True)

    _section_title(pdf, "Personalized assessment")
    report_text = diet_plan.get("report") or (
        f"A personalized nutrition and follow-up summary for {result.get('prediction', 'this screening')} based on the current risk level."
    )
    _body(pdf, report_text)

    _section_title(pdf, "Diet plan")
    _body(pdf, diet_plan.get("summary", "General liver-health nutrition guidance."))
    for meal, suggestion in diet_plan.get("meals", {}).items():
        pdf.set_font("Helvetica", "B", 10)
        pdf.multi_cell(0, 5.5, _pdf_text(f"{meal}:"), new_x="LMARGIN", new_y="NEXT")
        _body(pdf, suggestion)
    if diet_plan.get("avoid"):
        pdf.set_font("Helvetica", "B", 10)
        pdf.multi_cell(0, 5.5, "Limit / avoid:", new_x="LMARGIN", new_y="NEXT")
        _body(pdf, diet_plan["avoid"])
    _body(pdf, f"Diet plan source: {diet_plan.get('source', 'Nutrition guidance')}")
    if diet_plan.get("safety_note"):
        _body(pdf, diet_plan["safety_note"])

    _section_title(pdf, "Submitted information")
    if clinical_inputs:
        for label, value in clinical_inputs.items():
            _body(pdf, f"{label}: {value}")
    elif image_filename:
        _body(pdf, f"Uploaded ultrasound filename: {image_filename}")
    else:
        _body(pdf, "No additional submitted information is available.")

    _section_title(pdf, "Important - Consult a Doctor")
    _body(pdf, result.get("doctor_consult", "This report is educational and is not a medical diagnosis. Please consult a qualified clinician."))

    return bytes(pdf.output())
