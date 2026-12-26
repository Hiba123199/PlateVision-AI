# PlateVision AI — Rapport Phase 7 : Évaluation Globale du Système

## 1. Protocole d'Évaluation (Jeu de Test Indépendant)

- **Ensemble évalué** : `test` (`65` images indépendantes, `73` plaques réelles annotées : `67` lisibles vérifiées manuellement dans `data/plates/ground_truth/test_plate_references.csv`, `6` jugées `UNREADABLE` en raison d'une résolution trop faible ou d'un flou/surexposition extrême).
- **Modèles évalués sans modification** : Détecteur `models/best.pt` (`conf=0.28`), Classifieur `models/knn_character_classifier.joblib` (EasyOCR utilisé en inférence : **`False`**).

## 2. Tableau Récapitulatif Global des Performances

| Composant / Métrique | Valeur Réelle | Périmètre |
|---|---:|---|
| **YOLOv8n — Precision / Recall / F1 (Ultralytics)** | `0.9399` / `0.7534` / `0.8364` | `test` (65 img / 73 boîtes) |
| **YOLOv8n — mAP@50 / mAP@50:95** | `0.8615` / `0.4882` | `test` (Ultralytics) |
| **YOLOv8n Pipeline (`conf=0.28`, IoU≥0.50)** | P=`0.8451`, R=`0.8219`, F1=`0.8333` | TP=60, FP=11, FN=13 |
| **Segmentation OpenCV — Taux de réussite (≥2 car.)** | `91.78%` (67/73) | Plaques GT `test` |
| **Segmentation OpenCV — Taux d'échec (échec + <28×12)** | `8.22%` (6/73) | Plaques GT `test` |
| **Segmentation — Taux de caractères bien segmentés (comptage)** | `83.87%` | 67 plaques lisibles |
| **K-NN (HOG) — Accuracy / Weighted F1** | `0.7702` / `0.7768` | `test` (`235` caractères) |
| **K-NN (HOG) — Macro Precision / Recall / F1** | `0.7032` / `0.6879` / `0.6652` | `test` (`235` caractères) |
| **Pipeline Bout-en-Bout — Reconnaissance exacte (détectées)** | `0.00%` (0/59) | Plaques lisibles détectées |
| **Pipeline Bout-en-Bout — Reconnaissance à ≤1 / ≤2 car.** | `3.39%` / `23.73%` | Plaques lisibles détectées |
| **Pipeline Bout-en-Bout — CER (plaques détectées)** | **`0.5266`** (`52.66%`, S=151, D=16, I=61) | 433 car. de référence |
| **Pipeline Bout-en-Bout — CER Global (toutes 67 lisibles)** | **`0.5867`** (`58.67%`, S=151, D=79, I=61) | 496 car. de référence |
| **Reconnaissance sur GT crops isolés — CER / Exact** | `0.5665` / `1.49%` | Sans erreur de détection |
| **Temps d'exécution moyen CPU** | **`96.95 ms`** (médiane `94.16 ms`, **`10.31 FPS`**) | `Intel Core i5`, 65 images |

## 3. Détail des Temps d'Exécution CPU

- **Détection YOLOv8n (`320 × 320`)** : `66.02 ms`
- **Extraction pleine résolution** : `0.05 ms`
- **Segmentation OpenCV** : `9.26 ms`
- **Extraction HOG + Prédiction K-NN** : `17.83 ms`
- **Total moyen** : **`96.95 ms`** (P95 = `138.19 ms`)

## 4. Analyse des Cas de Réussite et d'Échec

### Stratification par Taille et Conditions

| Catégorie | Plaques lisibles | Rappel Détection | CER (Détectées) | CER Global | Exact Match |
|---|---:|---:|---:|---:|---:|
| Plaques normales (`h > 25 px`) | 40 | 90.00% | 0.4944 | 0.5421 | 0.00% |
| Petites plaques (`h ≤ 25 px`) | 27 | 85.19% | 0.5793 | 0.6533 | 0.00% |
| Faible luminosité / fond sombre | 5 | 80.00% | 0.4333 | 0.5278 | 0.00% |

### Faux Positifs de Détection (`11` sur `test`)

| Image | Confiance | Taille crop | Texte prédit |
|---|---:|---|---|
| `Cars173` | 0.4022 | `218×75` | `4AD11S1H` |
| `Cars344` | 0.3738 | `132×44` | `M06D5` |
| `Cars367` | 0.3738 | `132×44` | `M06D5` |
| `Cars207` | 0.4629 | `132×29` | `60N0F150N6` |
| `Cars138` | 0.2838 | `280×57` | `1NE1` |
| `Cars119` | 0.4476 | `26×12` | `[plate_too_small]` |
| `Cars302` | 0.6388 | `72×41` | `BBBH5` |
| `Cars76` | 0.3915 | `172×118` | `MH81` |
| `Cars215` | 0.5980 | `55×32` | `6TN0507265` |
| `Cars316` | 0.3164 | `48×25` | `14CL2` |
| `Cars316` | 0.2879 | `47×20` | `3A` |

## 5. Limites Réelles du Système et Perspectives d'Amélioration

### Limites observées
1. **Sensibilité de K-NN aux confusions structurelles (`0/D`, `8/B`, `R/8`, `M/1`)** : avec seulement `1 072` caractères d'entraînement (dont `3` classes absentes `O`, `Q`, `Z` et un fort déséquilibre en faveur de `1`), K-NN dans l'espace HOG (`324D`) peine à séparer les polices étroites ou dégradées.
2. **Segmentation sur plaques basse résolution (`h ≤ 25 px`) et en-têtes textuels** : les plaques très petites (`10–21 px`) fusionnent ou scindent certains traits (`M`/`N` coupés en deux barres verticales), tandis que les plaques américaines/indiennes comportant des en-têtes (`WASHINGTON`, `VIRGINIA`, `MH 20`) introduisent parfois des contours parasites.
3. **Détection à `320 × 320` sur scènes lointaines** : les plaques occupant `< 0.5 %` de la surface de l'image (`Cars103`, `Cars196`, `Cars227`) échappent parfois à YOLOv8n à `320 × 320`, tandis que les autocollants/textes de carrosserie (`Cars173`, `Cars302`) génèrent quelques faux positifs.

### Perspectives d'amélioration
1. **Comparaison avec un classifieur SVM (RBF / Linéaire avec `class_weight='balanced'`)** sur les mêmes descripteurs HOG (prévu dans le pipeline global du projet), afin d'améliorer la frontière de décision sur les paires `8/B`, `0/D`, `M/1`.
2. **Validation manuelle complète de `data/characters/manual_validation.csv`** pour réintégrer les classes manquantes (`O`, `Q`, `Z`) et rares (`I`, `S`, `U`, `W`, `G`) depuis `review_queue/`.
3. **Filtrage de bande horizontale / géométrique des en-têtes** lors de la segmentation et détection à `416 × 416` ou `640 × 640` si le budget latence CPU le permet.

## 6. Artefacts Sauvegardés (`results/evaluation/`)

- `results/evaluation/global_evaluation_summary.json`
- `results/evaluation/per_image_test_results.csv`
- `results/evaluation/per_plate_test_results.csv`
- `results/evaluation/global_performance_summary.png`
- `results/evaluation/failure_cases_analysis.png`
- `results/evaluation/phase7_global_evaluation_report.md`
