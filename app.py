"""Couche 5 — Interface clinicien Flask."""
import os
import io
import base64
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
from config import (FLASK_HOST, FLASK_PORT, UPLOAD_FOLDER, REPORTS_FOLDER,
                    SUPPORTED_FORMATS, MODALITIES)
from acquisition import load_image, validate_image, save_analysis, get_patient_history, init_database
from preprocessing import preprocess
from models_inference import UNetMobileSegmenter, EfficientNetClassifier, RadiomicsAnalyzer
from clinical_analysis import (compute_gradcam, overlay_gradcam, compute_risk_score,
                               compute_tumor_measurements, _dummy_gradcam)
from report_generator import generate_report

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORTS_FOLDER, exist_ok=True)

# Initialiser les modèles
segmenter = UNetMobileSegmenter()


@app.route("/")
def index():
    return render_template("index.html", modalities=MODALITIES)


@app.route("/analyze", methods=["POST"])
def analyze():
    """Endpoint principal d'analyse d'image."""
    if "image" not in request.files:
        return jsonify({"error": "Aucune image fournie"}), 400

    file = request.files["image"]
    modality = request.form.get("modality", "brain_mri")
    patient_id = request.form.get("patient_id", "anonymous")

    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)

    try:
        # Couche 1 — Chargement
        image, metadata = load_image(filepath)
        validate_image(image)

        # Couche 2 — Prétraitement
        img_seg = preprocess(image, modality, target="segmentation")
        img_cls = preprocess(image, modality, target="classification")

        # Couche 3 — Segmentation
        mask = segmenter.predict(img_seg)

        # Couche 3 — Classification (si masque non vide)
        classifier = EfficientNetClassifier(modality)
        classification = classifier.predict(img_cls, mc_dropout=True)

        # Couche 3 — Radiomics
        analyzer = RadiomicsAnalyzer(modality)
        gray = img_seg[:, :, 0] if img_seg.ndim == 3 else img_seg
        features = analyzer.extract_features(gray, mask)
        grade = analyzer.predict_grade(features)

        # Couche 4 — Mesures tumorales
        pixel_spacing = metadata.get("pixel_spacing", [1.0, 1.0])
        slice_thickness = metadata.get("slice_thickness", 1.0)
        measurements = compute_tumor_measurements(mask, pixel_spacing, slice_thickness)

        # Couche 4 — Score de risque
        risk = compute_risk_score(classification, features, mask, modality)

        # Couche 4 — Grad-CAM (différé, calculé ici pour l'affichage)
        heatmap = _dummy_gradcam(img_cls)
        overlay = overlay_gradcam(img_cls, heatmap)

        # Encoder images pour affichage web
        mask_display = _encode_image(mask * 255)
        overlay_display = _encode_image(overlay)
        original_display = _encode_image(
            (image / image.max() * 255).astype(np.uint8) if image.max() > 0 else image.astype(np.uint8))

        # Sauvegarder en base
        save_analysis(patient_id, modality, filepath, risk["raw_score"],
                     classification["class"], classification["confidence"],
                     measurements["volume_mm3"])

        result = {
            "classification": classification,
            "risk": risk,
            "measurements": measurements,
            "radiomics_grade": grade,
            "top_features": dict(list(features.items())[:10]),
            "images": {
                "original": original_display,
                "mask": mask_display,
                "gradcam": overlay_display,
            },
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/gradcam", methods=["POST"])
def gradcam_on_demand():
    """Calcul Grad-CAM à la demande (optimisation : pas systématique)."""
    filepath = request.form.get("image_path")
    modality = request.form.get("modality", "brain_mri")
    if not filepath or not os.path.exists(filepath):
        return jsonify({"error": "Image non trouvée"}), 404
    image, _ = load_image(filepath)
    img = preprocess(image, modality, target="classification")
    heatmap = _dummy_gradcam(img)  # Remplacer par compute_gradcam avec modèle réel
    overlay = overlay_gradcam(img, heatmap)
    return jsonify({"gradcam": _encode_image(overlay)})


@app.route("/report", methods=["POST"])
def generate_pdf_report():
    """Génère un rapport PDF pour une analyse."""
    data = request.get_json()
    patient_id = data.get("patient_id", "anonymous")
    report_path = generate_report(data, patient_id)
    return send_file(report_path, as_attachment=True, download_name=f"rapport_{patient_id}.pdf")


@app.route("/history/<patient_id>")
def patient_history(patient_id):
    """Historique des analyses d'un patient."""
    history = get_patient_history(patient_id)
    return jsonify({"history": [dict(zip(
        ["id", "patient_id", "modality", "image_path", "date", "risk", "class", "conf", "vol", "report", "created"],
        row)) for row in history]})


@app.route("/annotate", methods=["POST"])
def annotate():
    """Formulaire d'annotation clinicien (feedback loop)."""
    import sqlite3
    from config import DB_PATH
    data = request.get_json()
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""INSERT INTO annotations (analysis_id, clinician_feedback, corrected_label, validated)
                    VALUES (?, ?, ?, ?)""",
                 (data["analysis_id"], data.get("feedback", ""), data.get("corrected_label", ""), data.get("validated", 0)))
    conn.commit()
    conn.close()
    return jsonify({"status": "ok"})


def _encode_image(img):
    """Encode une image numpy en base64 pour affichage web."""
    if img.ndim == 2:
        img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    _, buffer = cv2.imencode(".png", img)
    return base64.b64encode(buffer).decode("utf-8")


if __name__ == "__main__":
    init_database()
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=False)
