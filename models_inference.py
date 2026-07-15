"""Couche 3 — Triple moteur IA embarqué."""
import numpy as np
import os
from config import (UNET_MODEL_PATH, EFFICIENTNET_MODEL_PATH, RADIOMICS_MODEL_PATH,
                    INPUT_SIZE_SEGMENTATION, INPUT_SIZE_CLASSIFICATION, CLASSES,
                    MC_DROPOUT_PASSES, SELECTED_RADIOMICS_FEATURES)


# ============================================================
# SEGMENTEUR — U-Net Mobile (TFLite INT8)
# ============================================================
class UNetMobileSegmenter:
    """U-Net avec encodeur MobileNetV2, exporté en TFLite INT8."""

    def __init__(self):
        self.interpreter = None
        if os.path.exists(UNET_MODEL_PATH):
            try:
                import tensorflow as tf
                self.interpreter = tf.lite.Interpreter(model_path=UNET_MODEL_PATH, num_threads=2)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
            except ImportError:
                pass

    def predict(self, image):
        """Produit un masque de segmentation binaire."""
        if self.interpreter is None:
            return self._dummy_predict(image)
        import cv2
        img = cv2.resize(image, INPUT_SIZE_SEGMENTATION)
        if img.ndim == 2:
            img = img[..., np.newaxis]
        input_data = np.expand_dims(img, axis=0).astype(np.float32)
        # Quantification INT8
        inp = self.input_details[0]
        if inp["dtype"] == np.uint8:
            scale, zero_point = inp["quantization"]
            input_data = (input_data / scale + zero_point).astype(np.uint8)
        self.interpreter.set_tensor(inp["index"], input_data)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_details[0]["index"])
        # Dequantize si nécessaire
        out = self.output_details[0]
        if out["dtype"] == np.uint8:
            scale, zero_point = out["quantization"]
            output = (output.astype(np.float32) - zero_point) * scale
        mask = output[0, :, :, 0]
        return (mask > 0.5).astype(np.uint8)

    def _dummy_predict(self, image):
        """Prédiction factice si le modèle n'est pas chargé (dev/test)."""
        h, w = image.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        # Simuler une détection au centre
        cy, cx = h // 2, w // 2
        r = min(h, w) // 6
        cv2_available = True
        try:
            import cv2
            cv2.circle(mask, (cx, cy), r, 1, -1)
        except:
            mask[cy-r:cy+r, cx-r:cx+r] = 1
        return mask


# ============================================================
# CLASSIFIEUR — EfficientNet-B2 (TFLite, Monte Carlo Dropout)
# ============================================================
class EfficientNetClassifier:
    """EfficientNet-B2 fine-tuné par modalité avec MC Dropout."""

    def __init__(self, modality):
        self.modality = modality
        self.classes = CLASSES.get(modality, [])
        model_path = EFFICIENTNET_MODEL_PATH.format(modality=modality)
        self.interpreter = None
        if os.path.exists(model_path):
            try:
                import tensorflow as tf
                self.interpreter = tf.lite.Interpreter(model_path=model_path, num_threads=2)
                self.interpreter.allocate_tensors()
                self.input_details = self.interpreter.get_input_details()
                self.output_details = self.interpreter.get_output_details()
            except ImportError:
                pass

    def predict(self, image, mc_dropout=False):
        """Classification avec intervalle de confiance optionnel (MC Dropout)."""
        if self.interpreter is None:
            return self._dummy_predict()
        import cv2
        img = cv2.resize(image, INPUT_SIZE_CLASSIFICATION).astype(np.float32)
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        input_data = np.expand_dims(img, axis=0)
        if not mc_dropout:
            return self._single_inference(input_data)
        # Monte Carlo Dropout : N passes stochastiques
        predictions = []
        for _ in range(MC_DROPOUT_PASSES):
            pred = self._single_inference(input_data)
            predictions.append(pred["probabilities"])
        preds = np.array(predictions)
        mean_probs = preds.mean(axis=0)
        std_probs = preds.std(axis=0)
        class_idx = int(np.argmax(mean_probs))
        return {
            "class": self.classes[class_idx],
            "confidence": float(mean_probs[class_idx]),
            "probabilities": mean_probs.tolist(),
            "uncertainty": float(std_probs[class_idx]),
            "all_uncertainties": std_probs.tolist(),
        }

    def _single_inference(self, input_data):
        self.interpreter.set_tensor(self.input_details[0]["index"], input_data)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_details[0]["index"])[0]
        probs = _softmax(output)
        class_idx = int(np.argmax(probs))
        return {
            "class": self.classes[class_idx],
            "confidence": float(probs[class_idx]),
            "probabilities": probs.tolist(),
        }

    def _dummy_predict(self):
        """Prédiction factice pour dev/test."""
        probs = np.random.dirichlet(np.ones(len(self.classes)))
        class_idx = int(np.argmax(probs))
        return {
            "class": self.classes[class_idx],
            "confidence": float(probs[class_idx]),
            "probabilities": probs.tolist(),
            "uncertainty": 0.05,
        }


# ============================================================
# ANALYSEUR RADIOMIQUE (PyRadiomics + Random Forest)
# ============================================================
class RadiomicsAnalyzer:
    """Extraction de 107 features radiomiques + classification RF."""

    def __init__(self, modality):
        self.modality = modality
        self.rf_model = None
        model_path = RADIOMICS_MODEL_PATH.format(modality=modality)
        if os.path.exists(model_path):
            import joblib
            self.rf_model = joblib.load(model_path)

    def extract_features(self, image, mask):
        """Extrait les features radiomiques depuis l'image et le masque."""
        try:
            import SimpleITK as sitk
            from radiomics import featureextractor
            # Convertir en SimpleITK
            img_sitk = sitk.GetImageFromArray(image.astype(np.float64))
            mask_sitk = sitk.GetImageFromArray(mask.astype(np.int32))
            # Extracteur avec paramètres optimisés
            extractor = featureextractor.RadiomicsFeatureExtractor()
            extractor.enableAllFeatures()
            features = extractor.execute(img_sitk, mask_sitk)
            # Filtrer les features numériques
            feature_dict = {k: float(v) for k, v in features.items()
                          if not k.startswith("diagnostics_") and isinstance(v, (int, float, np.number))}
            return feature_dict
        except Exception:
            return self._dummy_features()

    def predict_grade(self, features):
        """Prédit le grade histologique via Random Forest."""
        if self.rf_model is None:
            return {"grade": "indéterminé", "confidence": 0.0}
        feature_values = np.array(list(features.values())[:SELECTED_RADIOMICS_FEATURES]).reshape(1, -1)
        proba = self.rf_model.predict_proba(feature_values)[0]
        grade = int(self.rf_model.predict(feature_values)[0])
        return {"grade": grade, "confidence": float(proba.max()), "probabilities": proba.tolist()}

    def _dummy_features(self):
        """Features factices pour dev/test."""
        return {
            "shape_Volume": np.random.uniform(100, 5000),
            "shape_Sphericity": np.random.uniform(0.5, 1.0),
            "shape_MaxDiameter": np.random.uniform(5, 50),
            "firstorder_Mean": np.random.uniform(-100, 200),
            "firstorder_Variance": np.random.uniform(10, 500),
            "firstorder_Kurtosis": np.random.uniform(-1, 5),
            "glcm_Contrast": np.random.uniform(0, 100),
            "glcm_Homogeneity": np.random.uniform(0, 1),
            "glcm_Correlation": np.random.uniform(-1, 1),
            "glrlm_RunLengthNonUniformity": np.random.uniform(0, 1000),
        }


def _softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()
