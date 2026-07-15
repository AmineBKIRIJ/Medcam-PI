"""Évaluation — Métriques cliniques et visualisations."""
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_curve, auc, confusion_matrix, classification_report,
                             roc_auc_score, precision_recall_curve)
from scipy.stats import pearsonr
from config import CLASSES, MODELS_DIR


def evaluate_classification(y_true, y_pred_proba, modality, output_dir="results"):
    """Évaluation complète du classifieur avec métriques cliniques."""
    os.makedirs(output_dir, exist_ok=True)
    classes = CLASSES[modality]
    y_pred = np.argmax(y_pred_proba, axis=1)
    results = {}

    # Sensibilité (rappel) pour cas malins — objectif > 95%
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True)
    results["classification_report"] = report
    results["sensitivity_malign"] = _compute_sensitivity_malign(y_true, y_pred, modality)

    # Spécificité — objectif > 85%
    results["specificity"] = _compute_specificity(y_true, y_pred, modality)

    # AUC-ROC — objectif > 0.93
    if y_pred_proba.shape[1] == 2:
        results["auc_roc"] = roc_auc_score(y_true, y_pred_proba[:, 1])
    else:
        results["auc_roc"] = roc_auc_score(y_true, y_pred_proba, multi_class="ovr", average="macro")

    # Courbe ROC
    _plot_roc_curves(y_true, y_pred_proba, classes, modality, output_dir)

    # Matrice de confusion
    _plot_confusion_matrix(y_true, y_pred, classes, modality, output_dir)

    # Résumé
    print(f"\n{'='*50}")
    print(f"ÉVALUATION — {modality.upper()}")
    print(f"{'='*50}")
    print(f"AUC-ROC macro : {results['auc_roc']:.4f} (objectif > 0.93)")
    print(f"Sensibilité (malins) : {results['sensitivity_malign']:.4f} (objectif > 0.95)")
    print(f"Spécificité : {results['specificity']:.4f} (objectif > 0.85)")
    print(f"{'='*50}\n")

    return results


def evaluate_segmentation(pred_masks, gt_masks, thresholds=None, output_dir="results"):
    """Évaluation de la segmentation — Dice coefficient. Objectif > 0.88."""
    os.makedirs(output_dir, exist_ok=True)
    if thresholds is None:
        thresholds = np.arange(0.1, 1.0, 0.05)

    # Dice vs seuil
    dice_per_threshold = []
    for t in thresholds:
        dices = [_dice(pred > t, gt) for pred, gt in zip(pred_masks, gt_masks)]
        dice_per_threshold.append(np.mean(dices))

    best_threshold = thresholds[np.argmax(dice_per_threshold)]
    best_dice = max(dice_per_threshold)

    # Courbe Dice vs seuil
    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, dice_per_threshold, "b-o", markersize=4)
    plt.axhline(y=0.88, color="r", linestyle="--", label="Objectif (0.88)")
    plt.xlabel("Seuil de binarisation")
    plt.ylabel("Dice Coefficient")
    plt.title("Dice Coefficient vs Seuil de Binarisation")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, "dice_vs_threshold.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Meilleur Dice : {best_dice:.4f} (seuil = {best_threshold:.2f})")
    return {"best_dice": best_dice, "best_threshold": best_threshold, "dice_per_threshold": dice_per_threshold}


def evaluate_volume_correlation(predicted_volumes, gt_volumes, output_dir="results"):
    """Corrélation de Pearson entre volumes prédits et vérité terrain. Objectif > 0.92."""
    os.makedirs(output_dir, exist_ok=True)
    r, p_value = pearsonr(predicted_volumes, gt_volumes)

    plt.figure(figsize=(6, 6))
    plt.scatter(gt_volumes, predicted_volumes, alpha=0.6, s=20)
    plt.plot([0, max(gt_volumes)], [0, max(gt_volumes)], "r--", label="Idéal")
    plt.xlabel("Volume vérité terrain (mm³)")
    plt.ylabel("Volume prédit (mm³)")
    plt.title(f"Corrélation des volumes (r = {r:.4f})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, "volume_correlation.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Corrélation de Pearson (volumes) : r = {r:.4f} (objectif > 0.92), p = {p_value:.2e}")
    return {"pearson_r": r, "p_value": p_value}


def benchmark_optimizations(results_dict, output_dir="results"):
    """Tableau comparatif des optimisations (quantification, threading, cascade)."""
    os.makedirs(output_dir, exist_ok=True)
    headers = ["Optimisation", "Latence (ms)", "Dice/AUC", "Gain vitesse"]
    rows = []
    for name, data in results_dict.items():
        rows.append([name, f"{data.get('latency_ms', 0):.1f}",
                    f"{data.get('metric', 0):.4f}", f"{data.get('speedup', 1.0):.2f}x"])

    # Sauvegarder en CSV
    import csv
    with open(os.path.join(output_dir, "benchmark_optimizations.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    # Affichage
    print(f"\n{'Optimisation':<25} {'Latence (ms)':<15} {'Dice/AUC':<12} {'Gain':<10}")
    print("-" * 62)
    for row in rows:
        print(f"{row[0]:<25} {row[1]:<15} {row[2]:<12} {row[3]:<10}")
    return rows


# ============================================================
# FONCTIONS INTERNES
# ============================================================
def _compute_sensitivity_malign(y_true, y_pred, modality):
    """Sensibilité pour les classes malignes."""
    malign_map = {"brain_mri": [1, 3], "mammography": [1, 2], "dermoscopy": [0, 1], "histology": [0]}
    malign_indices = malign_map.get(modality, [0])
    malign_mask = np.isin(y_true, malign_indices)
    if malign_mask.sum() == 0:
        return 0.0
    correct = (y_pred[malign_mask] == y_true[malign_mask]).sum()
    return correct / malign_mask.sum()


def _compute_specificity(y_true, y_pred, modality):
    """Spécificité (vrais négatifs / total négatifs)."""
    malign_map = {"brain_mri": [1, 3], "mammography": [1, 2], "dermoscopy": [0, 1], "histology": [0]}
    malign_indices = malign_map.get(modality, [0])
    benign_mask = ~np.isin(y_true, malign_indices)
    if benign_mask.sum() == 0:
        return 0.0
    correct = (~np.isin(y_pred[benign_mask], malign_indices)).sum()
    return correct / benign_mask.sum()


def _dice(pred, gt):
    intersection = (pred * gt).sum()
    return 2 * intersection / (pred.sum() + gt.sum() + 1e-8)


def _plot_roc_curves(y_true, y_pred_proba, classes, modality, output_dir):
    """Trace les courbes ROC par classe."""
    plt.figure(figsize=(8, 6))
    n_classes = len(classes)
    for i in range(n_classes):
        y_bin = (y_true == i).astype(int)
        if y_pred_proba.shape[1] > i:
            fpr, tpr, _ = roc_curve(y_bin, y_pred_proba[:, i])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f"{classes[i]} (AUC={roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("Taux de faux positifs")
    plt.ylabel("Taux de vrais positifs")
    plt.title(f"Courbes ROC — {modality}")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, f"roc_{modality}.png"), dpi=150, bbox_inches="tight")
    plt.close()


def _plot_confusion_matrix(y_true, y_pred, classes, modality, output_dir):
    """Trace la matrice de confusion."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(f"Matrice de confusion — {modality}")
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45, ha="right")
    plt.yticks(tick_marks, classes)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black")
    plt.ylabel("Vrai label")
    plt.xlabel("Label prédit")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"confusion_{modality}.png"), dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    # Exemple d'utilisation avec données synthétiques
    print("=== Test d'évaluation avec données synthétiques ===")
    n_samples = 200
    n_classes = 4
    y_true = np.random.randint(0, n_classes, n_samples)
    y_pred_proba = np.random.dirichlet(np.ones(n_classes), n_samples)

    results = evaluate_classification(y_true, y_pred_proba, "brain_mri")

    # Test segmentation
    pred_masks = [np.random.rand(256, 256) for _ in range(50)]
    gt_masks = [(m > 0.5).astype(np.uint8) for m in pred_masks]
    evaluate_segmentation(pred_masks, gt_masks)

    # Test corrélation volumes
    gt_vols = np.random.uniform(100, 5000, 50)
    pred_vols = gt_vols + np.random.normal(0, 200, 50)
    evaluate_volume_correlation(pred_vols, gt_vols)
