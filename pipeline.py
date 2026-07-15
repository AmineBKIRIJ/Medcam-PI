"""Pipeline cascade optimisé — Threading, Monte Carlo Dropout, quantification INT8."""
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from config import CASCADE_MASK_THRESHOLD, NUM_THREADS, MC_DROPOUT_PASSES
from models_inference import UNetMobileSegmenter, EfficientNetClassifier, RadiomicsAnalyzer
from clinical_analysis import compute_risk_score, compute_tumor_measurements, _dummy_gradcam


class CascadePipeline:
    """Pipeline cascade : segmentation → classification conditionnelle + radiomics parallèle."""

    def __init__(self, modality):
        self.modality = modality
        self.segmenter = UNetMobileSegmenter()
        self.classifier = EfficientNetClassifier(modality)
        self.radiomics = RadiomicsAnalyzer(modality)
        self.executor = ThreadPoolExecutor(max_workers=NUM_THREADS)

    def run(self, img_seg, img_cls, metadata, compute_gradcam_flag=False):
        """Exécute le pipeline complet avec optimisations cascade."""
        t0 = time.time()
        results = {"timings": {}}

        # Étape 1 : Segmentation (~35ms)
        t1 = time.time()
        mask = self.segmenter.predict(img_seg)
        results["timings"]["segmentation_ms"] = (time.time() - t1) * 1000
        results["mask"] = mask

        # Cascade : si masque vide → pas de classification
        mask_ratio = mask.sum() / (mask.shape[0] * mask.shape[1])
        if mask_ratio < CASCADE_MASK_THRESHOLD:
            results["classification"] = {"class": "normal", "confidence": 0.95, "probabilities": [], "uncertainty": 0.01}
            results["risk"] = {"risk_level": 1, "risk_label": "Très faible", "raw_score": 0.05}
            results["measurements"] = {"diameter_max_mm": 0, "volume_mm3": 0, "area_mm2": 0}
            results["features"] = {}
            results["timings"]["total_ms"] = (time.time() - t0) * 1000
            return results

        # Étape 2 : Classification + Radiomics en parallèle
        future_cls = self.executor.submit(self._classify, img_cls)
        future_rad = self.executor.submit(self._extract_radiomics, img_seg, mask)

        # Attendre les résultats
        t2 = time.time()
        classification = future_cls.result()
        features = future_rad.result()
        results["timings"]["parallel_ms"] = (time.time() - t2) * 1000

        results["classification"] = classification
        results["features"] = features
        results["radiomics_grade"] = self.radiomics.predict_grade(features)

        # Mesures tumorales
        pixel_spacing = metadata.get("pixel_spacing", [1.0, 1.0])
        slice_thickness = metadata.get("slice_thickness", 1.0)
        results["measurements"] = compute_tumor_measurements(mask, pixel_spacing, slice_thickness)

        # Score de risque
        results["risk"] = compute_risk_score(classification, features, mask, self.modality)

        # Grad-CAM différé (seulement si demandé)
        if compute_gradcam_flag:
            t3 = time.time()
            results["gradcam"] = _dummy_gradcam(img_cls)
            results["timings"]["gradcam_ms"] = (time.time() - t3) * 1000

        results["timings"]["total_ms"] = (time.time() - t0) * 1000
        return results

    def _classify(self, img_cls):
        """Classification avec MC Dropout."""
        return self.classifier.predict(img_cls, mc_dropout=True)

    def _extract_radiomics(self, img_seg, mask):
        """Extraction features radiomiques."""
        gray = img_seg[:, :, 0] if img_seg.ndim == 3 else img_seg
        return self.radiomics.extract_features(gray, mask)


# ============================================================
# QUANTIFICATION INT8 — Benchmark
# ============================================================
def quantize_model_int8(keras_model_path, output_path, representative_dataset):
    """Convertit un modèle Keras en TFLite INT8 avec calibration."""
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_saved_model(keras_model_path)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.uint8
    converter.inference_output_type = tf.uint8

    tflite_model = converter.convert()
    with open(output_path, "wb") as f:
        f.write(tflite_model)
    return output_path


def benchmark_quantization(model_fp32_path, model_int8_path, test_images, test_masks):
    """Compare FP32 vs INT8 : Dice, latence, taille."""
    import tensorflow as tf

    results = {"fp32": {}, "int8": {}}
    for label, path in [("fp32", model_fp32_path), ("int8", model_int8_path)]:
        if not os.path.exists(path):
            continue
        interpreter = tf.lite.Interpreter(model_path=path, num_threads=2)
        interpreter.allocate_tensors()
        inp = interpreter.get_input_details()[0]
        out = interpreter.get_output_details()[0]

        dices, latencies = [], []
        for img, gt_mask in zip(test_images, test_masks):
            input_data = np.expand_dims(img, 0).astype(inp["dtype"])
            if inp["dtype"] == np.uint8:
                scale, zp = inp["quantization"]
                input_data = (img / scale + zp).astype(np.uint8)[np.newaxis]

            t = time.time()
            interpreter.set_tensor(inp["index"], input_data)
            interpreter.invoke()
            latencies.append((time.time() - t) * 1000)

            output = interpreter.get_tensor(out["index"])[0, :, :, 0]
            if out["dtype"] == np.uint8:
                scale, zp = out["quantization"]
                output = (output.astype(np.float32) - zp) * scale
            pred_mask = (output > 0.5).astype(np.uint8)
            dices.append(_dice_coefficient(pred_mask, gt_mask))

        results[label] = {
            "mean_dice": float(np.mean(dices)),
            "mean_latency_ms": float(np.mean(latencies)),
            "model_size_mb": os.path.getsize(path) / 1e6,
        }
    return results


def _dice_coefficient(pred, gt):
    intersection = (pred * gt).sum()
    return 2 * intersection / (pred.sum() + gt.sum() + 1e-8)


# ============================================================
# LASSO Feature Selection
# ============================================================
def select_features_lasso(features_matrix, labels, n_features=20):
    """Sélection de features radiomiques via LASSO (L1)."""
    from sklearn.linear_model import LassoCV
    lasso = LassoCV(cv=5, random_state=42).fit(features_matrix, labels)
    importance = np.abs(lasso.coef_)
    top_indices = np.argsort(importance)[-n_features:]
    return top_indices, importance[top_indices]


import os
