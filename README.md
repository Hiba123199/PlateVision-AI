# PlateVision AI — Automatic License Plate Detection and Recognition

Projet académique de vision artificielle qui localise les plaques d’immatriculation avec YOLOv8-nano et lit les lignes avec PaddleOCR. L’interface Streamlit affiche la plaque extraite, les deux vues préparées pour l’OCR et le statut de la lecture.

> **Environnement cible** : Windows, CPU uniquement (Intel Core i5, sans GPU dédié).  
> **Dataset de détection** : [Car License Plate Detection (`andrewmvd/car-plate-detection`)](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection).

## Évaluation finale

Sur le jeu de test Kaggle indépendant, **65 images et 73 plaques annotées**, YOLOv8-nano obtient **86,15 % de mAP@50**. PaddleOCR lit exactement **35 des 67 plaques lisibles**, avec **22,18 % de CER**. Parmi ses **28 lectures acceptées et vérifiables**, **24 sont exactes**, pour une couverture de **41,79 %** des plaques lisibles. Une lecture supplémentaire est acceptée sur un faux positif de détection.

[Rapport final](results/final_evaluation/report.md) · [Figures de soutenance (PDF)](results/final_evaluation/figures_soutenance.pdf) · [Manifeste de gel](results/final_evaluation/freeze.json) · [Résultats par plaque](results/final_evaluation/plates.csv)

## Phase 8 — Interface Streamlit

Depuis la racine du projet, installez les dépendances puis lancez l’application. L’application utilise exclusivement PaddleOCR et charge `models/best.pt` et l’[export ONNX officiel de PaddleOCR](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx/tree/3fafbc3). Placez `inference.onnx` et `inference.yml` dans `models/ocr/en_PP-OCRv5_mobile_rec_onnx/` s’ils ne sont pas déjà présents.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

Ouvrez [l’interface locale](http://localhost:8501).

- **Analyse** — importez une photo ou lancez l’exemple de validation. L’interface distingue les lectures acceptées des lectures à vérifier et affiche le score OCR, la confiance YOLO, les deux vues et le temps CPU.
- **Performances et méthode** — consultez les mesures de validation, les résultats du test indépendant et les graphiques de détection et de lecture.
- **Téléchargements** — le JSON conserve la prédiction, le statut et les motifs d’incertitude. Le ZIP inclut le JSON, l’image annotée, les extraits et les deux vues OCR.

La règle d’acceptation de PaddleOCR utilise les deux vues du [benchmark OCR](results/reports/plate_ocr_report.md). Elle demande un accord des chaînes, un score OCR d’au moins 0,90 et une confiance YOLO d’au moins 0,40. Une lecture acceptée peut encore contenir une erreur. Les essais d’import sur les images Kaggle et externes figurent dans le [rapport d’intégration](results/reports/app_ocr_integration.md).

Vérifiez les parcours et les exports de l’interface avec pytest.

```powershell
python -m pytest tests/test_app.py -q
```

## Reproduire l’évaluation gelée

Les modèles et les scripts comparatifs restent disponibles hors interface. Pour retrouver les empreintes de l’interface au moment du gel, travaillez dans une copie du projet et remplacez dans cette copie `app/app.py` et `app/presentation.py` par leurs versions de `experiments/phase8/`. Les tests historiques sont archivés dans `experiments/phase8/workflows.py`.

La reproduction suppose les poids et les données du projet présents aux chemins du manifeste. Le runtime vérifie les empreintes et les versions avant toute inférence sur le test. Cette commande reste indépendante des anciennes phases d’entraînement décrites plus bas.

```powershell
python -m pip install -r requirements.txt -c results/final_evaluation/requirements-frozen.txt
python -m src.evaluation.final_ocr_evaluation
python -m src.evaluation.final_ocr_figures
python -m pytest -q
```

Les modèles requis pour la comparaison sont le YOLOv8-nano du projet, l’export PaddleOCR, `models/easyocr/english_g2.pth` et `models/knn_character_classifier.joblib`. Les empreintes de ces fichiers figurent dans le manifeste. Les versions testées incluent Python 3.11.1 et Streamlit 1.66.1.

---

## Architecture du Projet

```text
PlateVision AI/
├── app/
│   ├── app.py                  # Analyse, performances et méthode dans Streamlit
│   ├── presentation.py         # Annotations d’images et exports
│   └── style.css                # Mise en page responsive
├── configs/
│   └── config.yaml             # Paramètres et chemins relatifs
├── data/
│   ├── raw/                    # Dataset brut Kaggle (images/*.png, annotations/*.xml)
│   ├── processed/              # Images prétraitées 320x320 & split_manifest.json
│   ├── yolo/                   # Dataset structuré YOLOv8 (images/, labels/, data.yaml)
│   ├── plates/
│   │   ├── predicted/          # Plaques extraites par YOLOv8n (train/val/test, résolution originale)
│   │   └── ground_truth/       # Plaques extraites depuis annotations XML (train/val/test)
│   └── characters/
│       ├── train/              # Caractères 32x32 acceptés par classe (0-9, A-Z)
│       ├── val/
│       ├── test/
│       ├── review_queue/       # Échantillons incertains/rejetés à valider manuellement
│       ├── manual_validation.csv
│       └── hog_features.npz    # Matrices X et étiquettes y HOG (train/val/test)
├── models/
│   ├── pretrained/yolov8n.pt   # Poids initiaux COCO (Transfer Learning)
│   ├── easyocr/                # Modèles locaux EasyOCR (comparaison et étiquetage)
│   ├── best.pt                 # Meilleur modèle YOLOv8-nano entraîné
│   └── knn_character_classifier.joblib  # Pipeline K-NN + scaler entraîné
├── notebooks/
│   ├── 01_phase1_exploration.ipynb
│   ├── 02_phase2_detection.ipynb
│   ├── 03_phase3_segmentation_labeling.ipynb
│   ├── 04_phase4_hog_features.ipynb
│   ├── 05_phase5_knn_training.ipynb
│   ├── 06_phase6_full_pipeline.ipynb
│   └── 07_phase7_global_evaluation.ipynb
├── results/
│   ├── evaluation/             # Résultats, CSV/JSON, graphiques et rapport Phase 7
│   ├── figures/                # Visualisations Phase 1 & Phase 2
│   ├── reports/                # Rapports JSON & Markdown Phase 1 & Phase 2
│   └── yolo_runs/              # Logs et artefacts Ultralytics
├── src/
│   ├── utils.py                # Chargement config YAML, chemins relatifs, seed
│   ├── preprocessing/
│   │   ├── dataset_explorer.py     # Audit structure, intégrité, doublons, stats & graphes
│   │   ├── image_preprocessing.py  # Letterboxing 320x320, bboxes & morphologie OpenCV
│   │   ├── yolo_preparation.py     # Split sans fuite (70/15/15), YOLO .txt, data.yaml & validation
│   │   ├── report_generator.py     # Génération du rapport Markdown Phase 1
│   │   └── run_phase1.py           # Point d'entrée CLI de la Phase 1
│   ├── detection/
│   │   ├── detector.py             # Inférence YOLOv8n CPU, mapping boîtes & affichage scores
│   │   ├── train_yolo.py           # Entraînement Transfer Learning CPU & Early Stopping
│   │   ├── plate_extractor.py      # Extraction pleine résolution (prédictions & annotations XML)
│   │   └── run_phase2.py           # Point d'entrée CLI de la Phase 2
│   ├── segmentation/
│   │   ├── char_segmenter.py       # Prétraitement OpenCV, contours, filtrage, tri & 32x32
│   │   ├── char_labeler.py         # Étiquetage EasyOCR, audit incertitudes & export classes
│   │   └── run_phase3.py           # Point d'entrée CLI, validation & rapport Phase 3
│   ├── recognition/
│   │   ├── hog_features.py         # Audit caractères, normalisation 32x32, HOG & .npz
│   │   ├── run_phase4.py           # Point d'entrée CLI, validation .npz & rapport Phase 4
│   │   ├── train_knn.py            # Recherche hyperparamètres K-NN sans fuite & Joblib
│   │   ├── run_phase5_knn.py       # Point d'entrée CLI & rapport Phase 5 (K-NN)
│   │   ├── pipeline.py             # Pipeline complet YOLOv8n -> OpenCV -> HOG -> K-NN
│   │   └── run_phase6.py           # Validation multi-images, inférence & rapport Phase 6
│   └── evaluation/
│       ├── detection_eval.py       # Métriques (P, R, F1, mAP), latence CPU, courbes & matrice
│       ├── knn_eval.py             # Évaluation K-NN test, courbe K, matrice & confusions
│       ├── optimization_compare.py # Comparatif avant/après optimisation (Post-Phase 6)
│       ├── global_eval.py          # Évaluation globale end-to-end & CER (Phase 7)
│       └── run_phase7.py           # Script CLI & rapport Phase 7
├── tests/
│   ├── test_preprocessing.py
│   ├── test_yolo_preparation.py
│   ├── test_detection.py
│   ├── test_segmentation.py
│   ├── test_hog_features.py
│   ├── test_knn_classifier.py
│   ├── test_pipeline.py
│   └── test_global_eval.py
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Prérequis et Installation

```powershell
# Créer et activer un environnement virtuel Python 3.11 (recommandé)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Installer les dépendances
pip install -r requirements.txt
```

---

## Exécution de la Phase 1 (Exploration, Préparation et Validation)

### 1. Téléchargement du dataset brut (si `data/raw/` est vide)

```powershell
curl.exe -L -f -o data/raw/car-plate-detection.zip "https://www.kaggle.com/api/v1/datasets/download/andrewmvd/car-plate-detection"
python -c "import zipfile, pathlib; z = pathlib.Path('data/raw/car-plate-detection.zip'); zipfile.ZipFile(z).extractall('data/raw'); z.unlink()"
```

### 2. Lancer le pipeline complet de Phase 1

```powershell
python -m src.preprocessing.run_phase1 --config configs/config.yaml
```

Cette commande exécute successivement :
1. **Exploration (`dataset_explorer.py`)** : audit des 433 images `.png` et 433 annotations Pascal VOC `.xml`, contrôle d'intégrité, détection de doublons MD5/dHash, analyse des dimensions et génération de `results/reports/exploration_stats.json` ainsi que `dataset_distributions.png` et `sample_ground_truth_boxes.png`.
2. **Préparation (`yolo_preparation.py`)** : regroupement par MD5/dHash pour garantir l'absence de fuite de données entre ensembles, division déterministe (`seed: 42`) en **70 % train / 15 % val / 15 % test**, redimensionnement `320 × 320` par letterboxing avec adaptation des bounding boxes, opérations morphologiques optionnelles (`configs/config.yaml`), export des labels YOLO normalisés et création de `data/yolo/data.yaml`.
3. **Validation (`validate_yolo_dataset`)** : vérification de la correspondance image/label, des dimensions `320 × 320`, de l'erreur roundtrip des coordonnées YOLO, du zéro chevauchement (stems, MD5, dHash) entre splits, et génération de `results/reports/validation_report.json` et `yolo_validation_samples.png`.
4. **Rapport (`report_generator.py`)** : génération de `results/reports/phase1_exploration_report.md`.

### 3. Lancer les scripts individuellement (optionnel)

```powershell
python -m src.preprocessing.dataset_explorer
python -m src.preprocessing.yolo_preparation
```

### 4. Exécuter les tests unitaires

```powershell
pytest tests/ -v
```

---

## Exécution de la Phase 2 (Détection YOLOv8-nano & Extraction des Plaques)

### 1. Test rapide sur CPU (3 époques)

```powershell
python -m src.detection.run_phase2 --smoke-test
```

### 2. Entraînement complet, évaluation et extraction des plaques

```powershell
python -m src.detection.run_phase2 --config configs/config.yaml
```

Cette commande exécute successivement :
1. **Entraînement (`train_yolo.py`)** : vérifie l'intégrité du dataset YOLO (`validate_yolo_dataset`), entraîne `yolov8n.pt` par Transfer Learning à `320 × 320`, `batch=8`, max `50` époques, Early Stopping (`patience=10`), optimisé CPU Windows (`device=cpu`, `workers=0`, `cache=ram`, `amp=False`, `cpu_threads=4`), et sauvegarde le meilleur modèle dans `models/best.pt`.
2. **Évaluation (`detection_eval.py`)** : calcule Precision, Recall, F1-score, mAP@50, mAP@50:95 sur `val` et `test`, mesure la latence d'inférence CPU (`PlateDetector`), et génère `results/figures/yolov8_learning_curves.png`, `results/figures/yolov8_confusion_matrix.png` et `results/reports/detection_evaluation.json`.
3. **Visualisation & Extraction (`detector.py`, `plate_extractor.py`)** : génère `results/figures/detection_samples.png`, extrait les plaques depuis les images **originales** (pleine résolution) en conservant la séparation `train/val/test` pour les détections (`data/plates/predicted/`) et pour les annotations réelles (`data/plates/ground_truth/`), et produit `results/reports/phase2_detection_report.md`.

### 3. Ré-évaluer et ré-extraire sans ré-entraîner

```powershell
python -m src.detection.run_phase2 --skip-train
```

### 4. Lancer l’interface web Streamlit de la phase 8

```powershell
python -m streamlit run app/app.py
```

---

## Exécution de la Phase 3 (Segmentation & Étiquetage des Caractères)

### 1. Segmenter les plaques et générer le dataset `data/characters/`

```powershell
python -m src.segmentation.run_phase3 --config configs/config.yaml
```

Cette commande exécute :
1. **Prétraitement & segmentation OpenCV (`char_segmenter.py`)** : conversion en niveaux de gris, débruitage, binarisation adaptative/Otsu multi-polarité, morphologie (`opening`/`closing`), détection et filtrage des contours, tri dans l'ordre de lecture (1 ou 2 lignes) et redimensionnement à `32 × 32` en conservant les proportions.
2. **Étiquetage assisté par EasyOCR (`char_labeler.py`)** : prédiction sur chaque caractère isolé et comparaison avec le contexte de la plaque complète ; séparation automatique entre caractères acceptés (`data/characters/{train,val,test}/{0-9,A-Z}/`) et échantillons incertains (`data/characters/review_queue/` + `data/characters/manual_validation.csv`).
3. **Validation & rapport (`run_phase3.py`)** : vérification des dimensions `32 × 32`, de l'absence de fuite entre splits et génération de `results/reports/phase3_segmentation_report.md`.

### 2. Appliquer les corrections après validation manuelle

Éditez la colonne `corrected_label` (`A-Z`, `0-9` ou `REJECT`) dans `data/characters/manual_validation.csv`, puis exécutez :

```powershell
python -m src.segmentation.run_phase3 --apply-validation
```

### 3. Valider uniquement l'intégrité de `data/characters/`

```powershell
python -m src.segmentation.run_phase3 --validate-only
```

---

## Exécution de la Phase 4 (Extraction des Caractéristiques HOG)

### 1. Extraire les vecteurs HOG et générer `data/characters/hog_features.npz`

```powershell
python -m src.recognition.run_phase4 --config configs/config.yaml
```

Cette commande exécute :
1. **Audit & normalisation (`hog_features.py`)** : vérifie l'intégrité et le contraste des caractères `data/characters/{train,val,test}/`, normalise à `32 × 32` pixels et extrait les descripteurs HOG (`9` orientations, cellules `8 × 8`, blocs `2 × 2`, normalisation `L2-Hys` → `324` dimensions `float32`).
2. **Export & validation (`run_phase4.py`)** : enregistre `X_train`, `y_train`, `X_val`, `y_val`, `X_test`, `y_test` (ainsi que les étiquettes textuelles et la liste des classes) dans `data/characters/hog_features.npz`, vérifie l'absence de `NaN`/`Inf` et l'équilibre des classes, et génère `results/figures/hog_descriptors_samples.png`, `results/figures/hog_dataset_analysis.png` et `results/reports/phase4_hog_report.md`.

### 2. Revalider uniquement le fichier `.npz`

```powershell
python -m src.recognition.run_phase4 --validate-only
```

---

## Exécution de la Phase 5 (Reconnaissance des Caractères par K-NN)

### Entraîner, optimiser (sur `val`) et évaluer (sur `test`) le classifieur K-NN

```powershell
python -m src.recognition.run_phase5_knn --config configs/config.yaml
```

Cette commande exécute :
1. **Recherche d'hyperparamètres (`train_knn.py`)** : teste `K ∈ {1, 3, 5, 7, 9, 11, 15, 21}`, les distances `euclidean`, `manhattan`, `cosine`, les pondérations `uniform`/`distance` et le `StandardScaler` ajusté uniquement sur `train` (sans fuite de données), sélectionne la meilleure configuration sur `val` et exporte le pipeline vers `models/knn_character_classifier.joblib`.
2. **Évaluation & analyse (`knn_eval.py`, `run_phase5_knn.py`)** : calcule Accuracy, Precision, Recall, F1-score (macro/weighted) et temps d'inférence CPU sur `test`, analyse les paires confondues (`O/0`, `B/8`, `I/1`, etc.), et génère `results/figures/knn_k_curve.png`, `results/figures/knn_confusion_matrix.png`, `results/reports/phase5_knn_summary.json` et `results/reports/phase5_knn_report.md`.

---

## Exécution de la Phase 6 (Pipeline Complet : Détection + Reconnaissance)

### 1. Valider le pipeline sur des images de test et cas limites

```powershell
python -m src.recognition.run_phase6 --config configs/config.yaml
```

Cette commande exécute `PlateRecognitionPipeline` (`YOLOv8n → Extraction pleine résolution → Contours OpenCV (CLAHE + fallback) → HOG (324D) → K-NN`), mesure les temps d'exécution CPU par étape et génère `results/figures/pipeline_end_to_end_samples.png`, `results/figures/pipeline_detail_breakdown.png`, `results/reports/phase6_pipeline_results.json` et `results/reports/phase6_pipeline_report.md`.

### 2. Exécuter le pipeline sur une seule image

```powershell
python -m src.recognition.run_phase6 --image data/raw/images/Cars248.png
```

### 3. Générer le comparatif Avant/Après optimisation

```powershell
python -m src.evaluation.optimization_compare
```

---

## Exécution — Phase 7 (Évaluation globale du système)

Évalue le pipeline complet (`YOLOv8-nano -> OpenCV -> HOG -> K-NN`) sur l'ensemble de test indépendant (`65` images, `73` plaques annotées avec références textuelles vérifiées dans `data/plates/ground_truth/test_plate_references.csv`) sans modifier les modèles ni les hyperparamètres :

```powershell
python -m src.evaluation.run_phase7 --config configs/config.yaml
```

Les résultats (JSON, CSV par image et par plaque, graphiques récapitulatifs et analyse d'erreurs, rapport Markdown) sont sauvegardés dans `results/evaluation/`. Le notebook `notebooks/07_phase7_global_evaluation.ipynb` permet également d'explorer l'évaluation de manière interactive.

## Revue de reconnaissance avant la Phase 8

Avant la phase Streamlit, appliquer la revue visuelle des caractères d'entraînement, réentraîner les candidats HOG + K-NN et mesurer la reconnaissance sur les plaques annotées de validation.

```powershell
python -m src.recognition.validation_optimizer --promote
```

Les décisions de revue figurent dans `data/characters/pre_phase8_train_review.csv`. Chaque caractère indique le label retenu pour un crop, dans l'ordre du manifeste historique. Un tiret désigne un parasite à écarter et un point d'interrogation indique une lecture incertaine. La commande applique cette revue aux dossiers de caractères d'entraînement et produit `results/reports/pre_phase8_recognition_optimization.{json,md}`.

Les transcriptions de plaques figurent dans `data/plates/ground_truth/val_plate_references.csv`. Le classement privilégie le taux de reconnaissance exacte de bout en bout par immatriculation, puis le CER. L'option `--promote` remplace le Joblib uniquement si le candidat progresse sur les deux partitions de validation. L'augmentation synthétique utilise exclusivement le train. L'évaluation de phase 7 demeure une mesure historique.

---

## Configuration (`configs/config.yaml`)

- `preprocessing.target_size: [320, 320]` : dimension cible pour YOLOv8-nano sur CPU.
- `preprocessing.morphology.apply_opening` / `apply_closing` (`false` par défaut) : active ou désactive l'ouverture et la fermeture morphologiques OpenCV (`3 × 3`) sur les images préparées.
- `dataset.split_ratios` : `train: 0.70`, `val: 0.15`, `test: 0.15`.
- `yolo` : `imgsz: 320`, `batch: 8`, `epochs: 50`, `patience: 10`, `device: "cpu"`, `workers: 0`, `cache: "ram"`, `cpu_threads: 4`, `conf_threshold: 0.28`, `iou_threshold: 0.45`.
- `plate_extraction` : `predicted_dir: "data/plates/predicted"`, `ground_truth_dir: "data/plates/ground_truth"`.
- `segmentation` & `character_labeling` : interpolation Lanczos (`96 px`), CLAHE, binarisation adaptative double échelle + segmentation alternative de secours, normalisation `32 × 32`.
- `hog` : `image_size: [32, 32]`, `orientations: 9`, `pixels_per_cell: [8, 8]`, `cells_per_block: [2, 2]`, `block_norm: "L2-Hys"`, `transform_sqrt: true`, `augment_train: true` (`min_train_samples_per_class: 8`), `features_output_npz: "data/characters/hog_features.npz"`.
