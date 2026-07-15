"""Couche 2 — Prétraitement et standardisation par modalité."""
import cv2
import numpy as np
from config import INPUT_SIZE_SEGMENTATION, INPUT_SIZE_CLASSIFICATION


def preprocess(image, modality, target="segmentation"):
    """Pipeline de prétraitement adapté par modalité."""
    size = INPUT_SIZE_SEGMENTATION if target == "segmentation" else INPUT_SIZE_CLASSIFICATION
    processors = {
        "brain_mri": _preprocess_brain_mri,
        "mammography": _preprocess_mammography,
        "dermoscopy": _preprocess_dermoscopy,
        "histology": _preprocess_histology,
    }
    processor = processors.get(modality, _preprocess_default)
    img = processor(image)
    img = cv2.resize(img, size) if img.shape[:2] != size else img
    return img


# --- IRM Cérébrale ---
def _preprocess_brain_mri(img):
    """Normalisation z-score, skull stripping simplifié."""
    if img.ndim == 2:
        img = img[..., np.newaxis]
    # Skull stripping simplifié : seuillage Otsu
    gray = img[:, :, 0] if img.shape[-1] > 1 else img[:, :, 0]
    _, mask = cv2.threshold(gray.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    # Normalisation z-score par canal
    result = np.zeros_like(img, dtype=np.float32)
    for c in range(img.shape[-1]):
        channel = img[:, :, c]
        brain_pixels = channel[mask > 0]
        if brain_pixels.size > 0:
            mean, std = brain_pixels.mean(), brain_pixels.std() + 1e-8
            result[:, :, c] = (channel - mean) / std * (mask > 0)
    return result


# --- Mammographie ---
def _preprocess_mammography(img):
    """CLAHE + correction orientation + détection tissu mammaire."""
    if img.ndim == 3:
        img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    img = img.astype(np.uint8)
    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    img = clahe.apply(img)
    # Correction orientation : le sein doit être à gauche
    left_half = img[:, :img.shape[1] // 2].sum()
    right_half = img[:, img.shape[1] // 2:].sum()
    if right_half > left_half:
        img = cv2.flip(img, 1)
    # Détection tissu mammaire (suppression fond)
    _, mask = cv2.threshold(img, 20, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        img = img[y:y+h, x:x+w]
    return img.astype(np.float32) / 255.0


# --- Dermatoscopie ---
def _preprocess_dermoscopy(img):
    """Suppression artefacts poils (inpainting) + normalisation couleur LAB."""
    img = img.astype(np.uint8)
    # Détection des poils via black-hat morphologique
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, hair_mask = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    # Inpainting pour supprimer les poils
    if img.ndim == 3:
        img = cv2.inpaint(img, hair_mask, 6, cv2.INPAINT_TELEA)
    # Normalisation couleur LAB
    if img.ndim == 3:
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
        lab[:, :, 0] = lab[:, :, 0] / 255.0  # L normalisé
        lab[:, :, 1] = (lab[:, :, 1] - 128) / 128.0  # a normalisé
        lab[:, :, 2] = (lab[:, :, 2] - 128) / 128.0  # b normalisé
        return lab
    return img.astype(np.float32) / 255.0


# --- Histologie ---
def _preprocess_histology(img):
    """Normalisation de coloration Macenko (HE stain normalization)."""
    img = img.astype(np.uint8)
    if img.ndim == 2:
        return img.astype(np.float32) / 255.0
    # Macenko stain normalization simplifié
    img_od = _rgb_to_od(img)
    # Référence HE standard (3 vecteurs : H, E, résiduel)
    he_ref = np.array([[0.5626, 0.2159, 0.1], [0.7201, 0.8012, 0.1], [0.4062, 0.5581, 0.9]])
    stain_matrix = _get_stain_matrix(img_od)
    if stain_matrix is not None:
        concentrations = np.linalg.lstsq(stain_matrix, img_od.reshape(-1, 3).T, rcond=None)[0]
        img_normalized = np.dot(he_ref, concentrations).T.reshape(img.shape)
        img_normalized = np.clip(np.exp(-img_normalized) * 255, 0, 255).astype(np.uint8)
        return img_normalized.astype(np.float32) / 255.0
    return img.astype(np.float32) / 255.0


def _rgb_to_od(img):
    """Convertit RGB en densité optique."""
    img = img.astype(np.float64) + 1
    return -np.log(img / 256.0)


def _get_stain_matrix(od_image):
    """Extrait la matrice de coloration via SVD."""
    od_flat = od_image.reshape(-1, 3)
    od_flat = od_flat[od_flat.sum(axis=1) > 0.15]  # Filtrer le fond
    if od_flat.shape[0] < 100:
        return None
    _, _, vh = np.linalg.svd(od_flat, full_matrices=False)
    plane = vh[:2, :]
    # Projeter sur le plan et trouver les angles extrêmes
    proj = od_flat @ plane.T
    angles = np.arctan2(proj[:, 1], proj[:, 0])
    min_angle = np.percentile(angles, 1)
    max_angle = np.percentile(angles, 99)
    v1 = np.array([np.cos(min_angle), np.sin(min_angle)]) @ plane
    v2 = np.array([np.cos(max_angle), np.sin(max_angle)]) @ plane
    stain_matrix = np.array([v1, v2, np.cross(v1, v2)]).T
    return stain_matrix


# --- Défaut ---
def _preprocess_default(img):
    """Prétraitement par défaut : normalisation simple."""
    return img.astype(np.float32) / 255.0 if img.max() > 1.0 else img.astype(np.float32)


# --- Augmentation (entraînement) ---
def augment(image, mask=None):
    """Augmentation pour l'entraînement : rotation, flip, déformation, bruit."""
    transforms = []
    # Flip horizontal
    if np.random.random() > 0.5:
        image = cv2.flip(image, 1)
        if mask is not None:
            mask = cv2.flip(mask, 1)
    # Rotation aléatoire
    angle = np.random.uniform(-15, 15)
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    image = cv2.warpAffine(image, M, (w, h))
    if mask is not None:
        mask = cv2.warpAffine(mask, M, (w, h))
    # Bruit gaussien contrôlé
    if np.random.random() > 0.5:
        noise = np.random.normal(0, 0.02, image.shape).astype(np.float32)
        image = np.clip(image + noise, 0, 1)
    # Déformation élastique légère
    if np.random.random() > 0.7:
        image = _elastic_deformation(image, alpha=20, sigma=3)
        if mask is not None:
            mask = _elastic_deformation(mask, alpha=20, sigma=3)
    return (image, mask) if mask is not None else image


def _elastic_deformation(image, alpha=20, sigma=3):
    """Déformation élastique légère."""
    h, w = image.shape[:2]
    dx = cv2.GaussianBlur(np.random.randn(h, w).astype(np.float32), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur(np.random.randn(h, w).astype(np.float32), (0, 0), sigma) * alpha
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (x + dx).astype(np.float32)
    map_y = (y + dy).astype(np.float32)
    if image.ndim == 3:
        return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR)
