# PlateVision AI — Rapport d'Exploration et de Préparation des Données (Phase 1)

## 1. Structure et Inventaire du Dataset Brut

- **Répertoire brut** : `data\raw`
- **Sous-dossiers détectés** : `annotations`, `images`
- **Formats de fichiers** : `.xml` (433), `.png` (433)
- **Nombre total d'images** : 433
- **Nombre total d'annotations** : 433
- **Paires image-annotation correspondantes** : 433
- **Paires valides et lisibles** : 433
- **Annotations manquantes** : 0
- **Images manquantes** : 0
- **Images corrompues** : 0
- **Annotations corrompues** : 0
- **Annotations vides (0 objet)** : 0
- **Bounding boxes hors limites** : 0
- **Bounding boxes invalides (`xmax <= xmin` ou `ymax <= ymin`)** : 0
- **Incohérences dimensions XML vs image réelle** : 0
- **Nombre total de plaques annotées** : 471

### Classes et Annotations des Caractères

- **Distribution des classes** : `licence` (471)
- **Canaux des images** : 3 canaux (110 images), 4 canaux (323 images)
- **Balises XML observées** : `<annotation>`, `<bndbox>`, `<depth>`, `<difficult>`, `<filename>`, `<folder>`, `<height>`, `<name>`, `<object>`, `<occluded>`, `<pose>`, `<segmented>`, `<size>`, `<truncated>`, `<width>`, `<xmax>`, `<xmin>`, `<ymax>`, `<ymin>`
- **Présence d'annotations de caractères** : **Non** — No character-level annotations or OCR text tags exist in the dataset; only plate-level bounding boxes are present.

### Analyse des Doublons (Prévention des Fuites de Données)

- **Groupes de doublons exacts (MD5)** : 83
- **Groupes de quasi-doublons perceptuels (dHash)** : 85

## 2. Statistiques Réelles des Dimensions (Images & Plaques)

| Métrique | Min | P25 | Médiane | Moyenne | P75 | Max | Écart-type |
|---|---:|---:|---:|---:|---:|---:|---:|
| Largeur image (px) | 225.0000 | 400.0000 | 400.0000 | 425.1132 | 400.0000 | 600.0000 | 68.1018 |
| Hauteur image (px) | 141.0000 | 246.0000 | 270.0000 | 292.1386 | 307.0000 | 531.0000 | 66.3857 |
| Ratio aspect image (W/H) | 0.5625 | 1.3333 | 1.4981 | 1.5042 | 1.6857 | 2.8369 | 0.2946 |
| Plaques par image | 1.0000 | 1.0000 | 1.0000 | 1.0878 | 1.0000 | 6.0000 | 0.4422 |
| Largeur plaque (px) | 9.0000 | 47.5000 | 76.0000 | 97.7877 | 128.0000 | 486.0000 | 76.3377 |
| Hauteur plaque (px) | 5.0000 | 19.0000 | 27.0000 | 35.1762 | 39.5000 | 240.0000 | 29.6899 |
| Surface plaque (px²) | 45.0000 | 889.0000 | 2220.0000 | 5245.9809 | 4766.5000 | 116640.0000 | 11102.2783 |
| Surface relative plaque (ratio) | 0.0005 | 0.0083 | 0.0183 | 0.0405 | 0.0377 | 0.7776 | 0.0764 |
| Ratio aspect plaque (W/H) | 0.7273 | 2.0000 | 2.8571 | 2.9601 | 3.8367 | 6.5714 | 1.1431 |

## 3. Préparation des Données & Format YOLO

- **Fichier de configuration YOLO** : `data\yolo\data.yaml`
- **Dimensions cibles (letterboxing avec conservation des proportions)** : `320 × 320`
- **Total d'images préparées** : 433

| Ensemble | Images | % | Labels | Boîtes | Erreur max roundtrip (px) | Images invalides | Labels invalides |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 303 | 69.98% | 303 | 331 | 0.000226 | 0 | 0 |
| `val` | 65 | 15.01% | 65 | 67 | 0.000216 | 0 | 0 |
| `test` | 65 | 15.01% | 65 | 73 | 0.000215 | 0 | 0 |

## 4. Validation de Cohérence et Absence de Fuite de Données

- **Statut global de validation** : **PASSED**
- **Vérification inter-ensembles** :
  - `train_vs_val` : chevauchement stems = 0, MD5 = 0, dHash = 0
  - `train_vs_test` : chevauchement stems = 0, MD5 = 0, dHash = 0
  - `val_vs_test` : chevauchement stems = 0, MD5 = 0, dHash = 0

## 5. Visualisations Générées

- `results/figures/dataset_distributions.png` : Distributions des dimensions des images et des bounding boxes.
- `results/figures/sample_ground_truth_boxes.png` : Exemples d'images brutes avec leurs bounding boxes réelles.
- `results/figures/preprocessing_comparison.png` : Comparaison avant/après (image brute, letterbox 320×320 + bbox adaptée, ouverture, fermeture, ouverture+fermeture).
- `results/figures/yolo_validation_samples.png` : Relecture depuis disque des images et labels YOLO normalisés.
