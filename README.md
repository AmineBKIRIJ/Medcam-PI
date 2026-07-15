# 🏥 MedCam-Pi — Système CAD Embarqué

**Système d'aide au diagnostic de tumeurs par imagerie médicale embarqué sur Raspberry Pi 5**

> ⚠️ **AVERTISSEMENT** : Ce projet est un outil d'aide à la décision (CAD). Tout résultat doit être interprété et validé par un médecin qualifié. Ce système ne remplace jamais l'expertise clinique.

---

## 📋 Description

MedCam-Pi est un système CAD (Computer-Aided Detection) portable et autonome capable de traiter des images IRM, mammographies, dermatoscopiques et histologiques directement sur Raspberry Pi 5, hors-ligne, avec une analyse complète en moins de 5 secondes par image.

### Modalités supportées
| Modalité | Dataset | Classes |
|----------|---------|---------|
| IRM Cérébrale | BraTS 2023 (1251 cas) | Gliome low/high, Méningiome, Métastase |
| Mammographie | CBIS-DDSM (2620 images) | Bénigne, Maligne, Microcalcification |
| Dermatoscopie | ISIC 2019 (25331 images) | 8 classes (mélanome, BCC, nævus...) |
| Histologie | NCT-CRC-HE-100K | Carcinome, Normal |

---

## 🏗️ Architecture

```
MedCam-Pi/
├── main.py                 # Point d'entrée principal
├── config.py               # Configuration globale
├── acquisition.py          # Couche 1 — Chargement DICOM/PNG/TIFF/JPEG + SQLite
├── preprocessing.py        # Couche 2 — Prétraitement par modalité
├── models_inference.py     # Couche 3 — U-Net Mobile + EfficientNet-B2 + Radiomics
├── clinical_analysis.py    # Couche 4 — Grad-CAM, score de risque, mesures
├── pipeline.py             # Pipeline cascade optimisé + quantification INT8
├── app.py                  # Couche 5 — Interface Flask
├── report_generator.py     # Génération rapport PDF (ReportLab)
├── train.py                # Scripts d'entraînement
├── evaluate.py             # Évaluation et métriques cliniques
├── templates/index.html    # Interface web responsive
├── models/                 # Modèles TFLite exportés
├── data/                   # Base SQLite + uploads + rapports
└── requirements.txt        # Dépendances
```

---

## 🚀 Installation

### Prérequis
- Raspberry Pi 5 (8 Go RAM) ou PC pour développement
- Python 3.11+
- (Optionnel) Google Coral USB TPU

### Installation
```bash
git clone <repo_url>
cd MedCam-Pi
pip install -r requirements.txt
```

---

## 💻 Utilisation

### Interface Web
```bash
python main.py serve
```
Accéder à `http://localhost:5000`

### Analyse en ligne de commande
```bash
python main.py analyze image.dcm --modality brain_mri --patient_id P001
```

### Benchmark des performances
```bash
python main.py benchmark
```

### Entraînement
```bash
# U-Net Mobile (segmentation)
python train.py --model unet --modality brain_mri --data_dir ./datasets/brats --epochs 100

# EfficientNet-B2 (classification)
python train.py --model efficientnet --modality dermoscopy --data_dir ./datasets/isic --epochs 50

# Random Forest (radiomics)
python train.py --model rf --modality brain_mri --data_dir ./datasets/features
```

### Évaluation
```bash
python evaluate.py
```

---

## 🧠 Triple Moteur IA

### 1. U-Net Mobile (Segmentation)
- Encodeur : MobileNetV2 (pré-entraîné ImageNet)
- Décodeur : 4 niveaux avec skip connections
- Perte : Dice + Binary Cross-Entropy
- Export : TFLite INT8 (~35 ms sur Pi 5)
- **Objectif Dice > 0.88**

### 2. EfficientNet-B2 (Classification)
- Fine-tuning par modalité avec tête dédiée
- Monte Carlo Dropout (50 passes) pour intervalle de confiance
- **Objectif AUC > 0.93**

### 3. Analyseur Radiomique
- 107 features PyRadiomics (forme, intensité, GLCM, GLRLM)
- Réduction à 20 features via LASSO
- Random Forest pour prédiction de grade

---

## ⚡ Optimisations

| Optimisation | Description | Gain |
|---|---|---|
| Quantification INT8 | U-Net FP32 → INT8 (<1% perte Dice) | 3× vitesse |
| Pipeline cascade | Skip classification si masque vide | -18 ms |
| Threading parallèle | EfficientNet + Radiomics en parallèle | 38→22 ms |
| LASSO features | 107→20 features radiomiques | 20→4 ms |
| Grad-CAM différé | Calcul à la demande uniquement | -8 ms/image |
| Monte Carlo Dropout | 50 passes stochastiques | Incertitude bayésienne |

---

## 📊 Métriques Cliniques

| Métrique | Objectif | Description |
|----------|----------|-------------|
| Sensibilité (malins) | > 95% | Minimiser les faux négatifs |
| Spécificité | > 85% | Limiter les faux positifs |
| AUC-ROC | > 0.93 | Performance globale |
| Dice coefficient | > 0.88 | Qualité segmentation |
| Corrélation volumes | > 0.92 | Pearson prédit vs vérité terrain |

---

## 📄 Rapport PDF

Le rapport généré (3 pages) contient :
1. **Page 1** : Image + masque + Grad-CAM, score de risque, mesures tumorales, mention légale
2. **Page 2** : Tableau des features radiomiques, grade histologique prédit
3. **Page 3** : Historique patient, recommandations de suivi par niveau de risque

---

## 🔧 Stack Technique

Python 3.11 | TensorFlow 2.14 / TFLite | PyTorch | OpenCV 4.9 | pydicom | SimpleITK | PyRadiomics | scikit-learn | Flask | ReportLab | SQLite3 | matplotlib

---

## 📜 Éthique et Réglementation

- Anonymisation DICOM systématique (hash SHA-256)
- Mention légale obligatoire sur tout rapport
- Feedback loop clinicien pour amélioration continue
- Conformité cadre réglementaire CE médical (classe IIa)
- Analyse des biais algorithmiques par sous-population

---

## 📁 Datasets Publics

- **BraTS 2023** : 1251 cas IRM multi-paramétriques
- **CBIS-DDSM** : 2620 mammographies annotées
- **ISIC 2019** : 25331 images dermatoscopiques (8 classes)
- **NCT-CRC-HE-100K** : 100000 patches histologiques

---

*Projet d'ingénieur — Système CAD embarqué pour l'aide au diagnostic médical*
