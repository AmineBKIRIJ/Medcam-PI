"""Génération de rapport PDF structuré (ReportLab)."""
import os
import io
import base64
from datetime import datetime
import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm, mm
from reportlab.lib.colors import HexColor, red, green, orange, black
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                 Image as RLImage, PageBreak)
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from config import REPORTS_FOLDER, RISK_LEVELS


def generate_report(analysis_data, patient_id):
    """Génère un rapport PDF de 3 pages."""
    os.makedirs(REPORTS_FOLDER, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(REPORTS_FOLDER, f"rapport_{patient_id}_{timestamp}.pdf")

    doc = SimpleDocTemplate(report_path, pagesize=A4,
                           leftMargin=2*cm, rightMargin=2*cm,
                           topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Warning", parent=styles["Normal"],
                             textColor=red, fontSize=8, alignment=TA_CENTER))
    elements = []

    # === MENTION LÉGALE ===
    elements.append(Paragraph(
        "<b>AVERTISSEMENT :</b> Ce rapport est un outil d'aide à la décision (CAD). "
        "Tout résultat doit être interprété et validé par un médecin qualifié. "
        "Ce système ne remplace jamais l'expertise clinique.", styles["Warning"]))
    elements.append(Spacer(1, 0.5*cm))

    # === PAGE 1 : Résultats principaux ===
    elements.append(Paragraph("Rapport d'Analyse MedCam-Pi", styles["Title"]))
    elements.append(Spacer(1, 0.3*cm))
    elements.append(Paragraph(f"Patient : {patient_id} | Date : {datetime.now().strftime('%d/%m/%Y %H:%M')}",
                             styles["Normal"]))
    elements.append(Spacer(1, 0.5*cm))

    # Score de risque
    risk = analysis_data.get("risk", {})
    risk_level = risk.get("risk_level", 1)
    risk_color = _get_risk_color(risk_level)
    elements.append(Paragraph(f"<b>Score de risque : {risk_level}/5 — {RISK_LEVELS.get(risk_level, '')}</b>",
                             ParagraphStyle(name="Risk", parent=styles["Heading2"], textColor=risk_color)))
    elements.append(Spacer(1, 0.3*cm))

    # Classification
    classification = analysis_data.get("classification", {})
    elements.append(Paragraph(
        f"Classification : <b>{classification.get('class', 'N/A')}</b> "
        f"(confiance : {classification.get('confidence', 0)*100:.1f}%, "
        f"incertitude : {classification.get('uncertainty', 0)*100:.1f}%)", styles["Normal"]))
    elements.append(Spacer(1, 0.3*cm))

    # Mesures tumorales
    measurements = analysis_data.get("measurements", {})
    if measurements:
        elements.append(Paragraph("<b>Mesures tumorales</b>", styles["Heading3"]))
        meas_data = [
            ["Paramètre", "Valeur"],
            ["Diamètre maximal", f"{measurements.get('diameter_max_mm', 0):.2f} mm"],
            ["Volume", f"{measurements.get('volume_mm3', 0):.2f} mm³"],
            ["Surface", f"{measurements.get('area_mm2', 0):.2f} mm²"],
            ["Ratio surface/volume", f"{measurements.get('surface_volume_ratio', 0):.4f}"],
        ]
        t = Table(meas_data, colWidths=[8*cm, 6*cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), HexColor("#4472C4")),
            ("TEXTCOLOR", (0, 0), (-1, 0), HexColor("#FFFFFF")),
            ("GRID", (0, 0), (-1, -1), 0.5, black),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
        ]))
        elements.append(t)

    # Images (si disponibles en base64)
    images = analysis_data.get("images", {})
    if images:
        elements.append(Spacer(1, 0.5*cm))
        elements.append(Paragraph("<b>Visualisations</b>", styles["Heading3"]))
        for label, b64 in images.items():
            try:
                img_data = base64.b64decode(b64)
                img_io = io.BytesIO(img_data)
                elements.append(Paragraph(f"<i>{label}</i>", styles["Normal"]))
                elements.append(RLImage(img_io, width=6*cm, height=6*cm))
                elements.append(Spacer(1, 0.3*cm))
            except:
                pass

    # === PAGE 2 : Features radiomiques ===
    elements.append(PageBreak())
    elements.append(Paragraph("Features Radiomiques", styles["Heading2"]))
    elements.append(Spacer(1, 0.3*cm))

    features = analysis_data.get("top_features", {})
    if features:
        feat_data = [["Feature", "Valeur"]]
        for k, v in features.items():
            feat_data.append([k, f"{v:.4f}" if isinstance(v, float) else str(v)])
        t = Table(feat_data, colWidths=[10*cm, 4*cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), HexColor("#4472C4")),
            ("TEXTCOLOR", (0, 0), (-1, 0), HexColor("#FFFFFF")),
            ("GRID", (0, 0), (-1, -1), 0.5, black),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
        ]))
        elements.append(t)

    grade = analysis_data.get("radiomics_grade", {})
    if grade:
        elements.append(Spacer(1, 0.5*cm))
        elements.append(Paragraph(
            f"Grade histologique prédit (RF) : <b>{grade.get('grade', 'N/A')}</b> "
            f"(confiance : {grade.get('confidence', 0)*100:.1f}%)", styles["Normal"]))

    # === PAGE 3 : Historique et recommandations ===
    elements.append(PageBreak())
    elements.append(Paragraph("Historique et Recommandations", styles["Heading2"]))
    elements.append(Spacer(1, 0.3*cm))

    # Recommandations par niveau de risque
    recommendations = {
        1: "Aucune anomalie significative détectée. Contrôle de routine recommandé.",
        2: "Anomalie probablement bénigne. Suivi à 6 mois recommandé.",
        3: "Anomalie indéterminée. Biopsie ou imagerie complémentaire recommandée.",
        4: "Forte suspicion de malignité. Biopsie urgente recommandée.",
        5: "Malignité quasi-certaine. Prise en charge oncologique immédiate recommandée.",
    }
    elements.append(Paragraph(f"<b>Recommandation :</b> {recommendations.get(risk_level, '')}",
                             styles["Normal"]))
    elements.append(Spacer(1, 0.5*cm))
    elements.append(Paragraph(
        "<i>Note : Ces recommandations sont générées automatiquement et doivent être "
        "validées par le clinicien référent.</i>", styles["Italic"] if "Italic" in styles else styles["Normal"]))

    doc.build(elements)
    return report_path


def _get_risk_color(level):
    colors = {1: HexColor("#28a745"), 2: HexColor("#6c757d"), 3: HexColor("#ffc107"),
              4: HexColor("#fd7e14"), 5: HexColor("#dc3545")}
    return colors.get(level, black)
