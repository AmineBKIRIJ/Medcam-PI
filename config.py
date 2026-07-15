"""Configuration globale MedCam-Pi."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Base de données
DB_PATH = os.path.join(BASE_DIR, "data", "medcam.db")

# Modèles
MODELS_DIR = os.path.join(BASE_DIR, "models")
UNET_MODEL_PATH = os.path.join(MODELS_DIR, "unet_mobile_int8.tflite")
EFFICIENTNET_MODEL_PATH = os.path.join(MODELS_DIR, "efficientnet_b2_{modality}.tflite")
RADIOMICS_MODEL_PATH = os.path.join(MODELS_DIR, "radiomics_rf_{modality}.joblib")

# Image
INPUT_SIZE_SEGMENTATION = (256, 256)
INPUT_SIZE_CLASSIFICATION = (260, 260)  # EfficientNet-B2
SUPPORTED_FORMATS = [".dcm", ".dicom", ".png", ".tiff", ".tif", ".jpg", ".jpeg"]

# Modalités
MODALITIES = ["brain_mri", "mammography", "dermoscopy", "histology"]

# Classes par modalité
CLASSES = {
    "brain_mri": ["gliome_low", "gliome_high", "meningiome", "metastase"],
    "mammography": ["benigne", "maligne", "microcalcification"],
    "dermoscopy": ["melanome", "bcc", "naevus", "keratose", "dermatofibrome", "vasculaire", "akiec", "autre"],
    "histology": ["carcinome", "normal"],
}

# Seuils cliniques
CONFIDENCE_THRESHOLD = 0.7
RISK_LEVELS = {1: "Très faible", 2: "Faible", 3: "Modéré", 4: "Élevé", 5: "Très élevé"}

# Monte Carlo Dropout
MC_DROPOUT_PASSES = 50

# Optimisation
CASCADE_MASK_THRESHOLD = 0.01  # Surface min du masque pour déclencher classification
NUM_THREADS = 4

# Flask
FLASK_HOST = "0.0.0.0"
FLASK_PORT = 5000
UPLOAD_FOLDER = os.path.join(BASE_DIR, "data", "uploads")
REPORTS_FOLDER = os.path.join(BASE_DIR, "data", "reports")

# Radiomics - features sélectionnées par LASSO
SELECTED_RADIOMICS_FEATURES = 20
