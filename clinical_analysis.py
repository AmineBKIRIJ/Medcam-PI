"""Couche 4 — Analyse clinique et explainability."""
import cv2
import numpy as np
from config import RISK_LEVELS, CONFIDENCE_THRESHOLD


# ============================================================
# GRAD-CAM
# ============================================================
def compute_gradcam(model_path, image, class_index=None):
    """Calcule la heatmap Grad-CAM sur la dernière couche convolutionnelle."""
    try:
        import tensorflow as tf
    except ImportError:
        return _dummy_gradcam(image)

    # Charger le modèle Keras complet (non TFLite) pour Grad-CAM
    if not model_path or not os.path.exists(model_path):
        return _dummy_gradcam(image)

    model = tf.keras.models.load_model(model_path)
    # Trouver la dernière couche conv
    last_conv = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv = layer.name
            break
    if last_conv is None:
        return _dummy_gradcam(image)

    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv).output, model.output]
    )
    img_tensor = tf.expand_dims(tf.convert_to_tensor(image, dtype=tf.float32), 0)

    with tf.GradientTape() as tape:
        conv_output, predictions = grad_model(img_tensor)
        if class_index is None:
            class_index = tf.argmax(predictions[0])
        loss = predictions[:, class_index]

    grads = tape.gradient(loss, conv_output)
    weights = tf.reduce_mean(grads, axis=(1, 2))  # Global Average Pooling
    cam = tf.reduce_sum(conv_output[0] * weights[0], axis=-1).numpy()
    cam = np.maximum(cam, 0)  # ReLU
    cam = cam / (cam.max() + 1e-8)  # Normaliser [0, 1]
    cam = cv2.resize(cam, (image.shape[1], image.shape[0]))
    return cam


def overlay_gradcam(image, heatmap, alpha=0.4):
    """Superpose la heatmap Grad-CAM sur l'image originale."""
    heatmap_colored = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
    if image.ndim == 2:
        image = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    elif image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    overlay = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
    return overlay


def _dummy_gradcam(image):
    """Heatmap factice gaussienne centrée pour dev/test."""
    h, w = image.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    cy, cx = h // 2, w // 2
    sigma = min(h, w) / 4
    heatmap = np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * sigma**2))
    return heatmap


import os


# ============================================================
# SCORE DE RISQUE AGRÉGÉ
# ============================================================
def compute_risk_score(classification_result, radiomics_features, mask, modality):
    """Calcule un score de risque normalisé (1-5) combinant CNN + radiomics + masque."""
    # Score CNN (confiance de la classe maligne)
    cnn_score = _get_malignancy_score(classification_result, modality)

    # Score radiomique (anomalies)
    radiomics_score = _compute_radiomics_anomaly_score(radiomics_features)

    # Score surface du masque
    mask_ratio = mask.sum() / (mask.shape[0] * mask.shape[1]) if mask.sum() > 0 else 0
    surface_score = min(mask_ratio * 10, 1.0)  # Normalisé [0, 1]

    # Agrégation pondérée
    raw_score = 0.5 * cnn_score + 0.3 * radiomics_score + 0.2 * surface_score

    # Conversion en échelle 1-5 (BI-RADS / PI-RADS)
    risk_level = int(np.clip(np.ceil(raw_score * 5), 1, 5))

    return {
        "risk_level": risk_level,
        "risk_label": RISK_LEVELS[risk_level],
        "raw_score": float(raw_score),
        "cnn_contribution": float(cnn_score),
        "radiomics_contribution": float(radiomics_score),
        "surface_contribution": float(surface_score),
    }


def _get_malignancy_score(classification_result, modality):
    """Extrait le score de malignité depuis la classification."""
    probs = classification_result.get("probabilities", [])
    if not probs:
        return 0.5
    # Les classes malignes sont généralement les premières
    malign_indices = {
        "brain_mri": [1, 3],  # gliome_high, metastase
        "mammography": [1, 2],  # maligne, microcalcification
        "dermoscopy": [0, 1],  # melanome, bcc
        "histology": [0],  # carcinome
    }
    indices = malign_indices.get(modality, [0])
    return sum(probs[i] for i in indices if i < len(probs))


def _compute_radiomics_anomaly_score(features):
    """Score d'anomalie basé sur les features radiomiques."""
    if not features:
        return 0.5
    # Heuristique : sphéricité faible + volume élevé = plus suspect
    sphericity = features.get("shape_Sphericity", 0.8)
    volume = features.get("shape_Volume", 500)
    contrast = features.get("glcm_Contrast", 50)
    # Score normalisé
    score = (1 - sphericity) * 0.3 + min(volume / 5000, 1.0) * 0.4 + min(contrast / 200, 1.0) * 0.3
    return float(np.clip(score, 0, 1))


# ============================================================
# MESURES TUMORALES
# ============================================================
def compute_tumor_measurements(mask, pixel_spacing=(1.0, 1.0), slice_thickness=1.0):
    """Calcule les mesures tumorales à partir du masque segmenté."""
    if mask.sum() == 0:
        return {"diameter_max_mm": 0, "volume_mm3": 0, "surface_volume_ratio": 0, "area_mm2": 0}

    # Trouver les contours
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"diameter_max_mm": 0, "volume_mm3": 0, "surface_volume_ratio": 0, "area_mm2": 0}

    largest = max(contours, key=cv2.contourArea)

    # Diamètre maximal (Feret)
    if len(largest) >= 5:
        ellipse = cv2.fitEllipse(largest)
        major_axis = max(ellipse[1]) * max(pixel_spacing)
    else:
        _, radius = cv2.minEnclosingCircle(largest)
        major_axis = 2 * radius * max(pixel_spacing)

    # Surface en mm²
    area_pixels = cv2.contourArea(largest)
    area_mm2 = area_pixels * pixel_spacing[0] * pixel_spacing[1]

    # Volume approximé (en supposant une forme ellipsoïdale)
    volume_mm3 = area_mm2 * slice_thickness

    # Périmètre
    perimeter = cv2.arcLength(largest, True) * max(pixel_spacing)

    # Rapport surface/volume (compacité)
    surface_volume_ratio = perimeter / (area_mm2 + 1e-8) if area_mm2 > 0 else 0

    return {
        "diameter_max_mm": float(major_axis),
        "volume_mm3": float(volume_mm3),
        "area_mm2": float(area_mm2),
        "perimeter_mm": float(perimeter),
        "surface_volume_ratio": float(surface_volume_ratio),
    }
