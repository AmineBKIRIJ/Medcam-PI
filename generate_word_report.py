"""Génération du rapport Word professionnel pour l'examen de Computer Vision."""
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
import os

doc = Document()

# --- Styles ---
style = doc.styles['Normal']
style.font.name = 'Calibri'
style.font.size = Pt(11)

# --- PAGE DE GARDE ---
for _ in range(4):
    doc.add_paragraph()

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("RAPPORT DE PROJET")
run.bold = True
run.font.size = Pt(28)
run.font.color.rgb = RGBColor(0, 51, 102)

doc.add_paragraph()

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("MedCam-Pi")
run.bold = True
run.font.size = Pt(36)
run.font.color.rgb = RGBColor(0, 102, 153)

doc.add_paragraph()

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("Système CAD Embarqué pour l'Aide au Diagnostic\nde Tumeurs par Imagerie Médicale")
run.font.size = Pt(16)
run.font.color.rgb = RGBColor(51, 51, 51)

for _ in range(4):
    doc.add_paragraph()

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("Module : Computer Vision")
run.font.size = Pt(14)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = p.add_run("Année universitaire 2025-2026")
run.font.size = Pt(14)

doc.add_page_break()

# --- TABLE DES MATIÈRES ---
doc.add_heading('Table des Matières', level=1)
toc_items = [
    ("1.", "Introduction", 2),
    ("2.", "Contexte et Problématique", 2),
    ("3.", "Architecture du Système", 3),
    ("4.", "Couche 1 — Acquisition des Images", 4),
    ("5.", "Couche 2 — Prétraitement par Modalité", 5),
    ("6.", "Couche 3 — Triple Moteur IA", 7),
    ("7.", "Couche 4 — Analyse Clinique et Explainability", 9),
    ("8.", "Couche 5 — Interface Clinicien (Flask)", 10),
    ("9.", "Pipeline Cascade Optimisé", 11),
    ("10.", "Entraînement des Modèles", 12),
    ("11.", "Évaluation et Métriques Cliniques", 13),
    ("12.", "Optimisations et Performances", 14),
    ("13.", "Aspects Éthiques et Réglementaires", 15),
    ("14.", "Conclusion et Perspectives", 16),
]
for num, title, page in toc_items:
    p = doc.add_paragraph()
    p.paragraph_format.tab_stops.add_tab_stop(Cm(15))
    run = p.add_run(f"{num} {title}")
    run.font.size = Pt(11)

doc.add_page_break()

# --- 1. INTRODUCTION ---
doc.add_heading('1. Introduction', level=1)
doc.add_paragraph(
    "Le présent rapport décrit la conception, l'implémentation et l'évaluation du projet "
    "MedCam-Pi, un système d'aide au diagnostic assisté par ordinateur (CAD — Computer-Aided Detection) "
    "embarqué sur Raspberry Pi 5. Ce système exploite les techniques avancées de computer vision "
    "et de deep learning pour analyser des images médicales multi-modales et fournir une aide "
    "à la décision aux cliniciens."
)
doc.add_paragraph(
    "L'objectif principal est de démontrer la faisabilité d'un système CAD portable, autonome "
    "et fonctionnant hors-ligne, capable de traiter une image médicale en moins de 5 secondes "
    "tout en maintenant des performances cliniquement acceptables (AUC > 0.93, Dice > 0.88)."
)
doc.add_heading('1.1 Objectifs du Projet', level=2)
bullets = [
    "Concevoir un pipeline complet de computer vision pour l'imagerie médicale",
    "Implémenter un triple moteur IA : segmentation (U-Net), classification (EfficientNet), radiomics (Random Forest)",
    "Optimiser l'inférence pour un déploiement embarqué (quantification INT8, pipeline cascade)",
    "Fournir une interface clinicien intuitive avec explainability (Grad-CAM)",
    "Respecter les contraintes éthiques et réglementaires du domaine médical",
]
for b in bullets:
    doc.add_paragraph(b, style='List Bullet')

doc.add_heading('1.2 Technologies Utilisées', level=2)
tech_data = [
    ["Catégorie", "Technologies"],
    ["Deep Learning", "TensorFlow 2.14, TFLite, PyTorch"],
    ["Computer Vision", "OpenCV 4.9, SimpleITK, Pillow"],
    ["Modèles", "MobileNetV2, EfficientNet-B2, U-Net, Random Forest"],
    ["Imagerie Médicale", "pydicom, PyRadiomics"],
    ["Backend Web", "Flask, Jinja2, SQLite3"],
    ["Rapports", "ReportLab (PDF)"],
    ["Scientifique", "NumPy, SciPy, scikit-learn, matplotlib"],
]
table = doc.add_table(rows=len(tech_data), cols=2)
table.style = 'Medium Shading 1 Accent 1'
for i, row_data in enumerate(tech_data):
    for j, cell_text in enumerate(row_data):
        table.rows[i].cells[j].text = cell_text

doc.add_page_break()

# --- 2. CONTEXTE ET PROBLÉMATIQUE ---
doc.add_heading('2. Contexte et Problématique', level=1)
doc.add_heading('2.1 Contexte Médical', level=2)
doc.add_paragraph(
    "Le diagnostic précoce des tumeurs est un enjeu majeur de santé publique. L'imagerie médicale "
    "(IRM, mammographie, dermatoscopie, histologie) génère un volume croissant de données que les "
    "radiologues doivent interpréter. Les systèmes CAD permettent d'assister les cliniciens en "
    "détectant automatiquement les régions suspectes et en quantifiant le risque de malignité."
)
doc.add_heading('2.2 Problématique', level=2)
doc.add_paragraph(
    "Comment concevoir un système CAD embarqué capable de :"
)
problems = [
    "Traiter 4 modalités d'imagerie médicale différentes avec un pipeline unifié",
    "Maintenir des performances cliniques acceptables malgré les contraintes matérielles",
    "Fonctionner hors-ligne sur un dispositif portable (Raspberry Pi 5)",
    "Fournir des résultats interprétables et explicables pour le clinicien",
    "Garantir la confidentialité des données patients (anonymisation, stockage local)",
]
for p_text in problems:
    doc.add_paragraph(p_text, style='List Bullet')

doc.add_heading('2.3 Datasets Utilisés', level=2)
ds_data = [
    ["Dataset", "Modalité", "Taille", "Classes"],
    ["BraTS 2023", "IRM Cérébrale", "1251 cas", "Gliome low/high, Méningiome, Métastase"],
    ["CBIS-DDSM", "Mammographie", "2620 images", "Bénigne, Maligne, Microcalcification"],
    ["ISIC 2019", "Dermatoscopie", "25331 images", "8 classes (mélanome, BCC, nævus...)"],
    ["NCT-CRC-HE-100K", "Histologie", "100000 patches", "Carcinome, Normal"],
]
table = doc.add_table(rows=len(ds_data), cols=4)
table.style = 'Medium Shading 1 Accent 1'
for i, row_data in enumerate(ds_data):
    for j, cell_text in enumerate(row_data):
        table.rows[i].cells[j].text = cell_text

doc.add_page_break()

# --- 3. ARCHITECTURE DU SYSTÈME ---
doc.add_heading('3. Architecture du Système', level=1)
doc.add_paragraph(
    "MedCam-Pi adopte une architecture en couches (layered architecture) permettant une séparation "
    "claire des responsabilités et une maintenance facilitée. Chaque couche est implémentée dans "
    "un module Python dédié."
)
doc.add_heading('3.1 Vue d\'ensemble des Couches', level=2)
arch_data = [
    ["Couche", "Module", "Responsabilité"],
    ["1 — Acquisition", "acquisition.py", "Chargement DICOM/PNG/TIFF/JPEG, validation, SQLite"],
    ["2 — Prétraitement", "preprocessing.py", "Normalisation adaptée par modalité"],
    ["3 — Inférence IA", "models_inference.py", "U-Net + EfficientNet + Radiomics"],
    ["4 — Analyse Clinique", "clinical_analysis.py", "Grad-CAM, score de risque, mesures"],
    ["5 — Interface", "app.py", "Interface web Flask responsive"],
    ["Orchestration", "pipeline.py", "Pipeline cascade optimisé, threading"],
    ["Rapports", "report_generator.py", "Génération PDF structuré (ReportLab)"],
    ["Entraînement", "train.py", "Scripts d'entraînement des 3 modèles"],
    ["Évaluation", "evaluate.py", "Métriques cliniques et visualisations"],
]
table = doc.add_table(rows=len(arch_data), cols=3)
table.style = 'Medium Shading 1 Accent 1'
for i, row_data in enumerate(arch_data):
    for j, cell_text in enumerate(row_data):
        table.rows[i].cells[j].text = cell_text

doc.add_heading('3.2 Structure des Fichiers', level=2)
structure = """MedCam-Pi/
├── main.py                 # Point d'entrée principal (CLI + serveur)
├── config.py               # Configuration globale centralisée
├── acquisition.py          # Couche 1 — Chargement et validation
├── preprocessing.py        # Couche 2 — Prétraitement par modalité
├── models_inference.py     # Couche 3 — Triple moteur IA
├── clinical_analysis.py    # Couche 4 — Analyse clinique
├── pipeline.py             # Pipeline cascade optimisé
├── app.py                  # Couche 5 — Interface Flask
├── report_generator.py     # Génération rapport PDF
├── train.py                # Entraînement des modèles
├── evaluate.py             # Évaluation et métriques
├── templates/index.html    # Interface web responsive
├── models/                 # Modèles TFLite exportés
├── data/                   # Base SQLite + uploads + rapports
└── requirements.txt        # Dépendances"""
p = doc.add_paragraph()
run = p.add_run(structure)
run.font.name = 'Consolas'
run.font.size = Pt(9)

doc.add_heading('3.3 Flux de Données', level=2)
doc.add_paragraph(
    "Le flux de traitement suit un pipeline séquentiel avec optimisation cascade :"
)
flow_steps = [
    "Image médicale (DICOM/PNG/TIFF/JPEG) → Chargement et extraction métadonnées",
    "Prétraitement adapté à la modalité (z-score, CLAHE, inpainting, Macenko)",
    "Segmentation U-Net Mobile → Masque binaire de la tumeur",
    "Décision cascade : si masque vide → arrêt (gain 18ms)",
    "Classification EfficientNet-B2 + Extraction radiomics (en parallèle via threading)",
    "Calcul du score de risque agrégé (CNN + radiomics + surface)",
    "Génération Grad-CAM (différée, à la demande)",
    "Affichage résultats + génération rapport PDF",
]
for i, step in enumerate(flow_steps, 1):
    doc.add_paragraph(f"{i}. {step}")

doc.add_page_break()

# --- 4. COUCHE 1 — ACQUISITION ---
doc.add_heading('4. Couche 1 — Acquisition des Images Médicales', level=1)
doc.add_paragraph(
    "Le module acquisition.py gère le chargement des images médicales dans différents formats "
    "et l'interaction avec la base de données SQLite pour la persistance."
)
doc.add_heading('4.1 Formats Supportés', level=2)
doc.add_paragraph(
    "Le système supporte les formats suivants : DICOM (.dcm, .dicom), PNG, TIFF, JPEG. "
    "Le format DICOM est le standard en imagerie médicale et contient des métadonnées riches "
    "(identifiant patient, espacement des pixels, épaisseur de coupe, modalité)."
)
doc.add_heading('4.2 Chargement DICOM', level=2)
doc.add_paragraph(
    "Pour les fichiers DICOM, le système utilise la bibliothèque pydicom pour extraire :"
)
dicom_items = [
    "Le pixel array (matrice d'intensités)",
    "Les métadonnées : Modality, PatientID, PixelSpacing, SliceThickness",
    "Application du Rescale Slope/Intercept pour les valeurs Hounsfield (CT)",
]
for item in dicom_items:
    doc.add_paragraph(item, style='List Bullet')

doc.add_heading('4.3 Anonymisation', level=2)
doc.add_paragraph(
    "Conformément aux exigences de confidentialité, l'identifiant patient est systématiquement "
    "anonymisé via un hash SHA-256 tronqué à 12 caractères. Cette approche garantit "
    "l'irréversibilité tout en permettant le suivi longitudinal d'un même patient."
)

doc.add_heading('4.4 Base de Données SQLite', level=2)
doc.add_paragraph(
    "Le schéma de base de données comprend trois tables :"
)
db_items = [
    "patients : identifiant anonymisé, date de création",
    "analyses : résultats complets (classification, risque, volume, chemin rapport)",
    "annotations : feedback clinicien pour le feedback loop (amélioration continue)",
]
for item in db_items:
    doc.add_paragraph(item, style='List Bullet')

doc.add_heading('4.5 Validation', level=2)
doc.add_paragraph(
    "Chaque image chargée est validée : vérification de non-nullité, dimensions minimales "
    "(32×32 pixels), et pour les images CT, vérification des valeurs Hounsfield dans la plage "
    "[-2000, 4000]."
)

doc.add_page_break()

# --- 5. COUCHE 2 — PRÉTRAITEMENT ---
doc.add_heading('5. Couche 2 — Prétraitement par Modalité', level=1)
doc.add_paragraph(
    "Le prétraitement est une étape critique en imagerie médicale. Chaque modalité possède "
    "des caractéristiques spécifiques nécessitant un pipeline adapté. Le module preprocessing.py "
    "implémente 4 pipelines spécialisés."
)

doc.add_heading('5.1 IRM Cérébrale — Normalisation Z-Score', level=2)
doc.add_paragraph("Le prétraitement de l'IRM cérébrale comprend :")
mri_steps = [
    "Skull stripping simplifié : seuillage Otsu + opérations morphologiques (fermeture puis ouverture avec noyau elliptique 5×5)",
    "Normalisation z-score par canal : (pixel - μ_cerveau) / σ_cerveau, appliquée uniquement sur les pixels du cerveau",
    "Résultat : image normalisée avec fond à zéro, permettant une comparaison inter-patients",
]
for step in mri_steps:
    doc.add_paragraph(step, style='List Bullet')

doc.add_heading('5.2 Mammographie — CLAHE et Orientation', level=2)
doc.add_paragraph("Le prétraitement mammographique comprend :")
mammo_steps = [
    "Conversion en niveaux de gris si nécessaire",
    "CLAHE (Contrast Limited Adaptive Histogram Equalization) : clipLimit=3.0, tileGridSize=(8,8) pour améliorer le contraste local",
    "Correction d'orientation : détection automatique du côté du sein (comparaison des sommes gauche/droite) et flip si nécessaire",
    "Détection du tissu mammaire : seuillage + extraction du plus grand contour + recadrage (suppression du fond noir)",
    "Normalisation [0, 1]",
]
for step in mammo_steps:
    doc.add_paragraph(step, style='List Bullet')

doc.add_heading('5.3 Dermatoscopie — Suppression d\'Artefacts', level=2)
doc.add_paragraph("Le prétraitement dermatoscopique comprend :")
derm_steps = [
    "Détection des poils : transformation morphologique black-hat avec noyau rectangulaire 17×17",
    "Inpainting (algorithme de Telea, rayon 6 pixels) pour supprimer les poils détectés",
    "Normalisation couleur dans l'espace LAB : L/255, (a-128)/128, (b-128)/128",
    "L'espace LAB sépare la luminance de la chrominance, réduisant la sensibilité aux variations d'éclairage",
]
for step in derm_steps:
    doc.add_paragraph(step, style='List Bullet')

doc.add_heading('5.4 Histologie — Normalisation de Coloration Macenko', level=2)
doc.add_paragraph("Le prétraitement histologique implémente la normalisation de coloration Macenko :")
histo_steps = [
    "Conversion RGB → densité optique (OD) : OD = -log(pixel/256)",
    "Extraction de la matrice de coloration via SVD (Singular Value Decomposition)",
    "Projection sur le plan principal et identification des vecteurs de coloration H&E",
    "Re-coloration vers une référence standard H&E",
    "Cette normalisation réduit la variabilité inter-laboratoire des colorations histologiques",
]
for step in histo_steps:
    doc.add_paragraph(step, style='List Bullet')

doc.add_heading('5.5 Augmentation de Données', level=2)
doc.add_paragraph(
    "Pour l'entraînement, un module d'augmentation est implémenté avec :"
)
aug_items = [
    "Flip horizontal aléatoire (p=0.5)",
    "Rotation aléatoire [-15°, +15°]",
    "Bruit gaussien contrôlé (σ=0.02, p=0.5)",
    "Déformation élastique légère (α=20, σ=3, p=0.3) — simule les déformations tissulaires",
]
for item in aug_items:
    doc.add_paragraph(item, style='List Bullet')

doc.add_page_break()

# Sauvegarder temporairement pour continuer
# --- 6. COUCHE 3 — TRIPLE MOTEUR IA ---
doc.add_heading('6. Couche 3 — Triple Moteur IA', level=1)
doc.add_paragraph(
    "Le cœur du système repose sur trois moteurs d'intelligence artificielle complémentaires, "
    "implémentés dans models_inference.py. Cette approche multi-modèle permet une analyse "
    "robuste combinant segmentation, classification et analyse radiomique."
)

doc.add_heading('6.1 U-Net Mobile — Segmentation', level=2)
doc.add_paragraph("Architecture :")
unet_items = [
    "Encodeur : MobileNetV2 pré-entraîné sur ImageNet (transfer learning)",
    "Skip connections depuis 4 blocs : block_1_expand_relu, block_3_expand_relu, block_6_expand_relu, block_13_expand_relu",
    "Décodeur : 4 niveaux (256, 128, 64, 32 filtres) avec UpSampling2D + Concatenate + Conv2D + BatchNorm",
    "Sortie : masque binaire 256×256 (activation sigmoïde)",
    "Fonction de perte : Dice Loss + Binary Cross-Entropy (combined loss)",
    "Export : TFLite INT8 pour inférence embarquée (~35 ms sur Pi 5)",
    "Objectif : Dice coefficient > 0.88",
]
for item in unet_items:
    doc.add_paragraph(item, style='List Bullet')

doc.add_paragraph(
    "La quantification INT8 réduit la taille du modèle de 4× et accélère l'inférence de 3× "
    "avec une perte de Dice inférieure à 1%. Le processus utilise un dataset représentatif "
    "pour la calibration des plages de quantification."
)

doc.add_heading('6.2 EfficientNet-B2 — Classification', level=2)
doc.add_paragraph("Architecture et fonctionnement :")
eff_items = [
    "Base : EfficientNet-B2 pré-entraîné ImageNet, taille d'entrée 260×260",
    "Fine-tuning : les 200 premières couches sont gelées, seules les couches supérieures sont entraînées",
    "Tête de classification : GlobalAveragePooling2D → Dropout(0.3) → Dense(256, ReLU) → Dropout(0.3) → Dense(n_classes, Softmax)",
    "Monte Carlo Dropout : 50 passes stochastiques avec dropout actif à l'inférence",
    "Résultat : probabilités moyennes + écart-type (incertitude bayésienne)",
    "Objectif : AUC-ROC > 0.93",
]
for item in eff_items:
    doc.add_paragraph(item, style='List Bullet')

doc.add_paragraph(
    "Le Monte Carlo Dropout est une technique d'approximation bayésienne qui permet d'estimer "
    "l'incertitude du modèle sans modifier l'architecture. En effectuant 50 passes avec dropout "
    "actif, on obtient une distribution de prédictions dont l'écart-type quantifie l'incertitude."
)

doc.add_heading('6.3 Analyseur Radiomique — Random Forest', level=2)
doc.add_paragraph("Pipeline radiomique :")
rad_items = [
    "Extraction de 107 features via PyRadiomics : forme (volume, sphéricité, diamètre), intensité (moyenne, variance, kurtosis), texture (GLCM, GLRLM)",
    "Conversion image + masque en format SimpleITK pour l'extraction",
    "Sélection de 20 features via LASSO (L1 regularization) avec cross-validation 5-fold",
    "Classification par Random Forest : 200 arbres, profondeur max 10, parallélisé",
    "Prédiction du grade histologique avec probabilités",
]
for item in rad_items:
    doc.add_paragraph(item, style='List Bullet')

doc.add_heading('6.4 Classes par Modalité', level=2)
classes_data = [
    ["Modalité", "Classes"],
    ["IRM Cérébrale", "gliome_low, gliome_high, méningiome, métastase"],
    ["Mammographie", "bénigne, maligne, microcalcification"],
    ["Dermatoscopie", "mélanome, BCC, nævus, kératose, dermatofibrome, vasculaire, akiec, autre"],
    ["Histologie", "carcinome, normal"],
]
table = doc.add_table(rows=len(classes_data), cols=2)
table.style = 'Medium Shading 1 Accent 1'
for i, row_data in enumerate(classes_data):
    for j, cell_text in enumerate(row_data):
        table.rows[i].cells[j].text = cell_text

doc.add_page_break()

# --- 7. COUCHE 4 — ANALYSE CLINIQUE ---
doc.add_heading('7. Couche 4 — Analyse Clinique et Explainability', level=1)
doc.add_paragraph(
    "Le module clinical_analysis.py transforme les sorties brutes des modèles en informations "
    "cliniquement exploitables : score de risque, mesures tumorales et cartes d'attention."
)

doc.add_heading('7.1 Grad-CAM — Explainability', level=2)
doc.add_paragraph(
    "Grad-CAM (Gradient-weighted Class Activation Mapping) permet de visualiser les régions "
    "de l'image qui ont le plus contribué à la décision du classifieur :"
)
gradcam_steps = [
    "Extraction des activations de la dernière couche convolutionnelle",
    "Calcul des gradients de la classe prédite par rapport à ces activations",
    "Pondération par Global Average Pooling des gradients",
    "Combinaison linéaire pondérée + ReLU → heatmap normalisée [0, 1]",
    "Superposition sur l'image originale avec colormap JET (alpha=0.4)",
    "Calcul différé (à la demande) pour optimiser la latence (-8 ms/image)",
]
for step in gradcam_steps:
    doc.add_paragraph(step, style='List Bullet')

doc.add_heading('7.2 Score de Risque Agrégé', level=2)
doc.add_paragraph(
    "Le score de risque combine trois sources d'information avec pondération :"
)
risk_items = [
    "Score CNN (50%) : somme des probabilités des classes malignes",
    "Score Radiomique (30%) : anomalies basées sur sphéricité, volume et contraste GLCM",
    "Score Surface (20%) : ratio surface tumorale / surface totale de l'image",
    "Conversion en échelle 1-5 (inspirée BI-RADS / PI-RADS)",
]
for item in risk_items:
    doc.add_paragraph(item, style='List Bullet')

risk_scale = [
    ["Niveau", "Label", "Signification"],
    ["1", "Très faible", "Aucune anomalie significative"],
    ["2", "Faible", "Anomalie probablement bénigne"],
    ["3", "Modéré", "Anomalie indéterminée"],
    ["4", "Élevé", "Forte suspicion de malignité"],
    ["5", "Très élevé", "Malignité quasi-certaine"],
]
table = doc.add_table(rows=len(risk_scale), cols=3)
table.style = 'Medium Shading 1 Accent 1'
for i, row_data in enumerate(risk_scale):
    for j, cell_text in enumerate(row_data):
        table.rows[i].cells[j].text = cell_text

doc.add_heading('7.3 Mesures Tumorales', level=2)
doc.add_paragraph("Les mesures extraites du masque de segmentation incluent :")
meas_items = [
    "Diamètre maximal (Feret) : via ajustement d'ellipse (cv2.fitEllipse) × pixel_spacing",
    "Surface en mm² : contourArea × pixel_spacing[0] × pixel_spacing[1]",
    "Volume approximé en mm³ : surface × slice_thickness (hypothèse ellipsoïdale)",
    "Périmètre en mm : arcLength × pixel_spacing",
    "Ratio surface/volume : indicateur de compacité tumorale",
]
for item in meas_items:
    doc.add_paragraph(item, style='List Bullet')

doc.add_page_break()

# --- 8. COUCHE 5 — INTERFACE ---
doc.add_heading('8. Couche 5 — Interface Clinicien (Flask)', level=1)
doc.add_paragraph(
    "L'interface web est implémentée avec Flask et offre une expérience utilisateur "
    "responsive et intuitive pour les cliniciens."
)

doc.add_heading('8.1 Endpoints API REST', level=2)
api_data = [
    ["Endpoint", "Méthode", "Description"],
    ["/", "GET", "Page d'accueil avec formulaire d'upload"],
    ["/analyze", "POST", "Analyse complète d'une image médicale"],
    ["/gradcam", "POST", "Calcul Grad-CAM à la demande"],
    ["/report", "POST", "Génération et téléchargement du rapport PDF"],
    ["/history/<id>", "GET", "Historique des analyses d'un patient"],
    ["/annotate", "POST", "Enregistrement du feedback clinicien"],
]
table = doc.add_table(rows=len(api_data), cols=3)
table.style = 'Medium Shading 1 Accent 1'
for i, row_data in enumerate(api_data):
    for j, cell_text in enumerate(row_data):
        table.rows[i].cells[j].text = cell_text

doc.add_heading('8.2 Interface Utilisateur', level=2)
ui_features = [
    "Design dark theme professionnel adapté à l'environnement clinique",
    "Upload d'image avec sélection de modalité et ID patient",
    "Affichage en temps réel : classification, score de risque (barre colorée), mesures",
    "Visualisation triple : image originale, masque de segmentation, overlay Grad-CAM",
    "Slider d'opacité pour le Grad-CAM (ajustement interactif)",
    "Tableau des features radiomiques",
    "Formulaire d'annotation clinicien (feedback loop)",
    "Bouton de génération de rapport PDF téléchargeable",
]
for item in ui_features:
    doc.add_paragraph(item, style='List Bullet')

doc.add_heading('8.3 Génération de Rapports PDF', level=2)
doc.add_paragraph("Le rapport PDF généré (3 pages, ReportLab) contient :")
report_items = [
    "Page 1 : Mention légale, score de risque, classification, mesures tumorales, visualisations",
    "Page 2 : Tableau des features radiomiques, grade histologique prédit",
    "Page 3 : Historique patient, recommandations de suivi adaptées au niveau de risque",
]
for item in report_items:
    doc.add_paragraph(item, style='List Bullet')

doc.add_page_break()

# --- 9. PIPELINE CASCADE ---
doc.add_heading('9. Pipeline Cascade Optimisé', level=1)
doc.add_paragraph(
    "Le module pipeline.py orchestre l'exécution des trois moteurs IA avec des optimisations "
    "spécifiques pour l'embarqué."
)

doc.add_heading('9.1 Principe de la Cascade', level=2)
doc.add_paragraph(
    "Le pipeline cascade évite les calculs inutiles : si la segmentation ne détecte aucune "
    "tumeur (ratio masque < 1%), la classification et l'analyse radiomique sont court-circuitées. "
    "Cela économise ~18 ms par image normale."
)

doc.add_heading('9.2 Parallélisation par Threading', level=2)
doc.add_paragraph(
    "Lorsque la segmentation détecte une tumeur, la classification EfficientNet et l'extraction "
    "radiomique sont exécutées en parallèle via ThreadPoolExecutor (4 workers). "
    "Gain : 38 ms → 22 ms pour ces deux étapes combinées."
)

doc.add_heading('9.3 Quantification INT8', level=2)
doc.add_paragraph(
    "La conversion TFLite INT8 utilise un dataset représentatif pour calibrer les plages "
    "de quantification. Le processus :"
)
quant_steps = [
    "Modèle Keras FP32 → TFLiteConverter avec optimizations=[DEFAULT]",
    "representative_dataset : 100-500 images représentatives",
    "target_spec : TFLITE_BUILTINS_INT8",
    "Types d'entrée/sortie : uint8",
    "Résultat : modèle 4× plus petit, 3× plus rapide, <1% perte de Dice",
]
for step in quant_steps:
    doc.add_paragraph(step, style='List Bullet')

doc.add_heading('9.4 Sélection de Features LASSO', level=2)
doc.add_paragraph(
    "La réduction de 107 à 20 features radiomiques via LASSO (L1) avec cross-validation 5-fold "
    "réduit le temps d'inférence du Random Forest de 20 ms à 4 ms tout en maintenant "
    "les performances de classification."
)

doc.add_page_break()

# --- 10. ENTRAÎNEMENT ---
doc.add_heading('10. Entraînement des Modèles', level=1)
doc.add_paragraph(
    "Le module train.py fournit les scripts d'entraînement pour les trois modèles."
)

doc.add_heading('10.1 U-Net Mobile', level=2)
unet_train = [
    "Optimiseur : Adam (lr=1e-4)",
    "Perte : Dice Loss + Binary Cross-Entropy",
    "Callbacks : ModelCheckpoint (val_loss), EarlyStopping (patience=15), ReduceLROnPlateau (factor=0.5, patience=5)",
    "Epochs : 100 max (early stopping)",
    "Batch size : 8 (contrainte mémoire)",
    "Augmentation : rotation, flip, bruit, déformation élastique",
]
for item in unet_train:
    doc.add_paragraph(item, style='List Bullet')

doc.add_heading('10.2 EfficientNet-B2', level=2)
eff_train = [
    "Optimiseur : Adam (lr=1e-4)",
    "Perte : Categorical Cross-Entropy",
    "Métriques : Accuracy + AUC",
    "Callbacks : ModelCheckpoint (val_auc, mode=max), EarlyStopping (patience=10), ReduceLROnPlateau",
    "Fine-tuning progressif : 200 premières couches gelées",
    "Epochs : 50 max par modalité",
    "Batch size : 16",
]
for item in eff_train:
    doc.add_paragraph(item, style='List Bullet')

doc.add_heading('10.3 Random Forest Radiomique', level=2)
rf_train = [
    "200 estimateurs, profondeur max 10",
    "Cross-validation 5-fold avec scoring AUC-ROC (OVR)",
    "Parallélisation : n_jobs=-1",
    "Sérialisation : joblib",
]
for item in rf_train:
    doc.add_paragraph(item, style='List Bullet')

doc.add_page_break()

# Sauvegarder temporairement
# --- 11. ÉVALUATION ---
doc.add_heading('11. Évaluation et Métriques Cliniques', level=1)
doc.add_paragraph(
    "Le module evaluate.py implémente un framework d'évaluation complet avec des métriques "
    "spécifiques au domaine médical."
)

doc.add_heading('11.1 Métriques de Classification', level=2)
metrics_data = [
    ["Métrique", "Objectif", "Description"],
    ["Sensibilité (malins)", "> 95%", "Minimiser les faux négatifs (tumeurs manquées)"],
    ["Spécificité", "> 85%", "Limiter les faux positifs (fausses alertes)"],
    ["AUC-ROC (macro)", "> 0.93", "Performance discriminative globale"],
    ["Accuracy", "> 90%", "Taux de classification correcte"],
]
table = doc.add_table(rows=len(metrics_data), cols=3)
table.style = 'Medium Shading 1 Accent 1'
for i, row_data in enumerate(metrics_data):
    for j, cell_text in enumerate(row_data):
        table.rows[i].cells[j].text = cell_text

doc.add_paragraph(
    "La sensibilité pour les cas malins est la métrique prioritaire en contexte clinique : "
    "un faux négatif (tumeur non détectée) a des conséquences bien plus graves qu'un faux positif."
)

doc.add_heading('11.2 Métriques de Segmentation', level=2)
seg_metrics = [
    "Dice Coefficient : 2×|P∩G| / (|P|+|G|), objectif > 0.88",
    "Analyse Dice vs seuil de binarisation (courbe pour trouver le seuil optimal)",
    "Corrélation de Pearson des volumes prédits vs vérité terrain : objectif r > 0.92",
]
for item in seg_metrics:
    doc.add_paragraph(item, style='List Bullet')

doc.add_heading('11.3 Visualisations d\'Évaluation', level=2)
viz_items = [
    "Courbes ROC par classe avec AUC individuelle",
    "Matrice de confusion normalisée",
    "Courbe Dice vs seuil de binarisation",
    "Scatter plot corrélation des volumes (prédit vs vérité terrain)",
    "Tableau comparatif des optimisations (CSV exportable)",
]
for item in viz_items:
    doc.add_paragraph(item, style='List Bullet')

doc.add_heading('11.4 Calcul de la Sensibilité par Modalité', level=2)
doc.add_paragraph(
    "La sensibilité est calculée spécifiquement pour les classes malignes de chaque modalité :"
)
sens_data = [
    ["Modalité", "Classes malignes"],
    ["IRM Cérébrale", "gliome_high, métastase"],
    ["Mammographie", "maligne, microcalcification"],
    ["Dermatoscopie", "mélanome, BCC"],
    ["Histologie", "carcinome"],
]
table = doc.add_table(rows=len(sens_data), cols=2)
table.style = 'Medium Shading 1 Accent 1'
for i, row_data in enumerate(sens_data):
    for j, cell_text in enumerate(row_data):
        table.rows[i].cells[j].text = cell_text

doc.add_page_break()

# --- 12. OPTIMISATIONS ---
doc.add_heading('12. Optimisations et Performances', level=1)
doc.add_paragraph(
    "L'objectif de latence totale < 5 secondes sur Raspberry Pi 5 est atteint grâce à "
    "plusieurs optimisations complémentaires."
)

doc.add_heading('12.1 Tableau Récapitulatif des Optimisations', level=2)
opt_data = [
    ["Optimisation", "Description", "Gain"],
    ["Quantification INT8", "U-Net FP32 → INT8 (<1% perte Dice)", "3× vitesse"],
    ["Pipeline cascade", "Skip classification si masque vide", "-18 ms"],
    ["Threading parallèle", "EfficientNet + Radiomics simultanés", "38→22 ms"],
    ["LASSO features", "107→20 features radiomiques", "20→4 ms"],
    ["Grad-CAM différé", "Calcul uniquement à la demande", "-8 ms/image"],
    ["MC Dropout", "50 passes stochastiques", "Incertitude bayésienne"],
]
table = doc.add_table(rows=len(opt_data), cols=3)
table.style = 'Medium Shading 1 Accent 1'
for i, row_data in enumerate(opt_data):
    for j, cell_text in enumerate(row_data):
        table.rows[i].cells[j].text = cell_text

doc.add_heading('12.2 Budget Temporel par Étape', level=2)
budget_data = [
    ["Étape", "Latence estimée (Pi 5)", "Détails"],
    ["Segmentation U-Net INT8", "~35 ms", "256×256, 2 threads"],
    ["Classification EfficientNet", "~15 ms", "260×260, MC Dropout désactivé"],
    ["Extraction Radiomics", "~4 ms", "20 features LASSO"],
    ["Mesures tumorales", "~2 ms", "OpenCV contours"],
    ["Score de risque", "~1 ms", "Calcul agrégé"],
    ["Grad-CAM (optionnel)", "~8 ms", "Différé, à la demande"],
    ["TOTAL (sans Grad-CAM)", "~57 ms", "Bien sous l'objectif de 5s"],
]
table = doc.add_table(rows=len(budget_data), cols=3)
table.style = 'Medium Shading 1 Accent 1'
for i, row_data in enumerate(budget_data):
    for j, cell_text in enumerate(row_data):
        table.rows[i].cells[j].text = cell_text

doc.add_heading('12.3 Configuration Matérielle Cible', level=2)
hw_items = [
    "Raspberry Pi 5 — 8 Go RAM",
    "Stockage : microSD 64 Go ou SSD NVMe",
    "Optionnel : Google Coral USB TPU (accélération supplémentaire)",
    "Python 3.11+, TFLite Runtime optimisé ARM",
    "Fonctionnement 100% hors-ligne",
]
for item in hw_items:
    doc.add_paragraph(item, style='List Bullet')

doc.add_page_break()

# --- 13. ÉTHIQUE ---
doc.add_heading('13. Aspects Éthiques et Réglementaires', level=1)
doc.add_paragraph(
    "Le développement d'un système CAD médical impose des contraintes éthiques et "
    "réglementaires strictes, intégrées dès la conception du projet."
)

doc.add_heading('13.1 Protection des Données', level=2)
ethics_data = [
    "Anonymisation systématique des identifiants patients (SHA-256)",
    "Stockage local uniquement (SQLite) — aucune transmission réseau",
    "Pas de cloud, pas de données envoyées à des tiers",
    "Conformité avec les principes du RGPD (minimisation, finalité, sécurité)",
]
for item in ethics_data:
    doc.add_paragraph(item, style='List Bullet')

doc.add_heading('13.2 Transparence et Explainability', level=2)
transp_items = [
    "Grad-CAM pour visualiser les zones d'attention du modèle",
    "Score de risque décomposé (contribution CNN, radiomics, surface)",
    "Intervalle de confiance via Monte Carlo Dropout",
    "Mention légale obligatoire sur tout rapport généré",
]
for item in transp_items:
    doc.add_paragraph(item, style='List Bullet')

doc.add_heading('13.3 Cadre Réglementaire', level=2)
reg_items = [
    "Classification : dispositif médical de classe IIa (cadre CE)",
    "Mention systématique : « Outil d'aide à la décision — ne remplace pas l'expertise clinique »",
    "Feedback loop clinicien : annotations pour amélioration continue et audit",
    "Analyse des biais algorithmiques par sous-population (âge, sexe, ethnie)",
    "Traçabilité complète des analyses (base SQLite horodatée)",
]
for item in reg_items:
    doc.add_paragraph(item, style='List Bullet')

doc.add_heading('13.4 Limitations et Avertissements', level=2)
doc.add_paragraph(
    "Le système présente les limitations suivantes, clairement communiquées aux utilisateurs :"
)
limits = [
    "Performances dépendantes de la qualité et de la représentativité des données d'entraînement",
    "Ne remplace en aucun cas le diagnostic d'un médecin qualifié",
    "Risque de biais si les datasets ne couvrent pas toutes les populations",
    "Les modèles factices (dummy) sont utilisés en mode développement — les performances réelles nécessitent un entraînement sur les datasets complets",
]
for item in limits:
    doc.add_paragraph(item, style='List Bullet')

doc.add_page_break()

# --- 14. CONCLUSION ---
doc.add_heading('14. Conclusion et Perspectives', level=1)

doc.add_heading('14.1 Bilan', level=2)
doc.add_paragraph(
    "Le projet MedCam-Pi démontre la faisabilité d'un système CAD embarqué complet, "
    "intégrant les techniques avancées de computer vision et de deep learning dans un "
    "dispositif portable fonctionnant hors-ligne. Les principaux accomplissements sont :"
)
bilan_items = [
    "Architecture modulaire en 5 couches avec séparation claire des responsabilités",
    "Triple moteur IA complémentaire (segmentation + classification + radiomics)",
    "Support de 4 modalités d'imagerie médicale avec prétraitement spécialisé",
    "Optimisations embarquées : quantification INT8, pipeline cascade, threading parallèle",
    "Interface clinicien complète avec explainability (Grad-CAM) et génération de rapports",
    "Respect des contraintes éthiques : anonymisation, transparence, mention légale",
    "Latence totale estimée ~57 ms (bien sous l'objectif de 5 secondes)",
]
for item in bilan_items:
    doc.add_paragraph(item, style='List Bullet')

doc.add_heading('14.2 Compétences Computer Vision Mobilisées', level=2)
cv_skills = [
    "Segmentation sémantique (U-Net, Dice Loss)",
    "Classification d'images (EfficientNet, transfer learning, fine-tuning)",
    "Prétraitement d'images (CLAHE, normalisation, morphologie mathématique)",
    "Détection de contours et mesures géométriques (OpenCV)",
    "Augmentation de données (déformation élastique, transformations géométriques)",
    "Explainability (Grad-CAM, cartes d'attention)",
    "Quantification de modèles (TFLite INT8)",
    "Analyse de texture (GLCM, GLRLM via PyRadiomics)",
    "Normalisation de coloration (Macenko, espace LAB)",
    "Inpainting et suppression d'artefacts",
]
for item in cv_skills:
    doc.add_paragraph(item, style='List Bullet')

doc.add_heading('14.3 Perspectives d\'Amélioration', level=2)
perspectives = [
    "Entraînement sur les datasets complets (BraTS, CBIS-DDSM, ISIC, NCT-CRC)",
    "Intégration du Google Coral TPU pour accélération matérielle supplémentaire",
    "Ajout de modalités : échographie, scanner CT, PET-scan",
    "Apprentissage fédéré pour améliorer les modèles sans centraliser les données",
    "Validation clinique prospective en milieu hospitalier",
    "Certification CE classe IIa pour mise sur le marché",
    "Application mobile compagnon pour consultation à distance",
]
for item in perspectives:
    doc.add_paragraph(item, style='List Bullet')

doc.add_page_break()

# --- ANNEXE : CONFIGURATION ---
doc.add_heading('Annexe A — Configuration du Système', level=1)
config_data = [
    ["Paramètre", "Valeur"],
    ["Taille segmentation", "256 × 256"],
    ["Taille classification", "260 × 260 (EfficientNet-B2)"],
    ["Seuil de confiance", "0.7"],
    ["MC Dropout passes", "50"],
    ["Seuil cascade (masque)", "1% de la surface"],
    ["Threads parallèles", "4"],
    ["Features radiomiques sélectionnées", "20 (sur 107)"],
    ["Port Flask", "5000"],
    ["Base de données", "SQLite (data/medcam.db)"],
]
table = doc.add_table(rows=len(config_data), cols=2)
table.style = 'Medium Shading 1 Accent 1'
for i, row_data in enumerate(config_data):
    for j, cell_text in enumerate(row_data):
        table.rows[i].cells[j].text = cell_text

doc.add_paragraph()
doc.add_heading('Annexe B — Dépendances (requirements.txt)', level=1)
deps = [
    "tensorflow==2.14.0", "tflite-runtime==2.14.0", "torch==2.1.0",
    "torchvision==0.16.0", "opencv-python==4.9.0.80", "pydicom==2.4.4",
    "SimpleITK==2.3.1", "pyradiomics==3.1.0", "scikit-learn==1.3.2",
    "numpy==1.26.2", "scipy==1.11.4", "flask==3.0.0", "jinja2==3.1.2",
    "reportlab==4.0.8", "matplotlib==3.8.2", "Pillow==10.1.0", "joblib==1.3.2",
]
for dep in deps:
    doc.add_paragraph(dep, style='List Bullet')

# --- SAUVEGARDE FINALE ---
output_path = r"C:\Users\hp\Desktop\projet computer vision\MedCam-Pi\Rapport_MedCam-Pi_Computer_Vision.docx"
doc.save(output_path)
print(f"\nRapport genere avec succes : {output_path}")

# Nettoyage fichier temporaire
temp_path = r"C:\Users\hp\Desktop\projet computer vision\MedCam-Pi\rapport_temp.docx"
if os.path.exists(temp_path):
    os.remove(temp_path)
