"""Couche 1 — Acquisition et chargement des images médicales."""
import os
import sqlite3
import numpy as np
from PIL import Image
import pydicom
from config import DB_PATH, SUPPORTED_FORMATS


def init_database():
    """Initialise la base SQLite pour stocker les métadonnées."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT UNIQUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT,
            modality TEXT,
            image_path TEXT,
            acquisition_date TEXT,
            risk_score REAL,
            classification TEXT,
            confidence REAL,
            tumor_volume REAL,
            report_path TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS annotations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            analysis_id INTEGER,
            clinician_feedback TEXT,
            corrected_label TEXT,
            validated INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (analysis_id) REFERENCES analyses(id)
        )
    """)
    conn.commit()
    conn.close()


def load_image(filepath):
    """Charge une image médicale (DICOM, PNG, TIFF, JPEG). Retourne (image_array, metadata)."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext not in SUPPORTED_FORMATS:
        raise ValueError(f"Format non supporté: {ext}")

    if ext in [".dcm", ".dicom"]:
        return _load_dicom(filepath)
    return _load_standard(filepath)


def _load_dicom(filepath):
    """Charge un fichier DICOM et extrait les métadonnées."""
    ds = pydicom.dcmread(filepath)
    img = ds.pixel_array.astype(np.float32)

    # Appliquer rescale slope/intercept pour valeurs HU (CT)
    if hasattr(ds, "RescaleSlope") and hasattr(ds, "RescaleIntercept"):
        img = img * ds.RescaleSlope + ds.RescaleIntercept

    metadata = {
        "modality": getattr(ds, "Modality", "Unknown"),
        "patient_id": _anonymize_id(getattr(ds, "PatientID", "anonymous")),
        "acquisition_date": getattr(ds, "AcquisitionDate", ""),
        "pixel_spacing": list(getattr(ds, "PixelSpacing", [1.0, 1.0])),
        "slice_thickness": float(getattr(ds, "SliceThickness", 1.0)),
        "rows": ds.Rows,
        "columns": ds.Columns,
    }
    return img, metadata


def _load_standard(filepath):
    """Charge PNG/TIFF/JPEG."""
    img = np.array(Image.open(filepath)).astype(np.float32)
    metadata = {
        "modality": "Unknown",
        "patient_id": "anonymous",
        "acquisition_date": "",
        "pixel_spacing": [1.0, 1.0],
        "slice_thickness": 1.0,
        "rows": img.shape[0],
        "columns": img.shape[1],
    }
    return img, metadata


def _anonymize_id(patient_id):
    """Anonymise l'identifiant patient via hash."""
    import hashlib
    return hashlib.sha256(patient_id.encode()).hexdigest()[:12]


def validate_image(img, modality=None):
    """Vérifie la cohérence de l'image."""
    if img is None or img.size == 0:
        raise ValueError("Image vide ou corrompue")
    if img.shape[0] < 32 or img.shape[1] < 32:
        raise ValueError(f"Dimensions trop petites: {img.shape}")
    # Vérification HU pour CT
    if modality == "CT" and (img.min() < -2000 or img.max() > 4000):
        raise ValueError(f"Valeurs HU hors plage: [{img.min()}, {img.max()}]")
    return True


def save_analysis(patient_id, modality, image_path, risk_score=None,
                  classification=None, confidence=None, tumor_volume=None, report_path=None):
    """Enregistre une analyse en base."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT OR IGNORE INTO patients (patient_id) VALUES (?)", (patient_id,))
    conn.execute("""
        INSERT INTO analyses (patient_id, modality, image_path, risk_score,
                            classification, confidence, tumor_volume, report_path)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (patient_id, modality, image_path, risk_score, classification, confidence, tumor_volume, report_path))
    conn.commit()
    conn.close()


def get_patient_history(patient_id):
    """Récupère l'historique des analyses d'un patient."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.execute(
        "SELECT * FROM analyses WHERE patient_id = ? ORDER BY created_at DESC", (patient_id,))
    rows = cursor.fetchall()
    conn.close()
    return rows
