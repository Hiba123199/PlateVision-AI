# PlateVision AI — Rapport Phase 6 : Pipeline Complet (YOLOv8n + OpenCV + HOG + K-NN)

## 1. Temps d'Exécution sur CPU (`Intel Core i5`, `Windows`)

- **Images de test évaluées** : `12`
- **Plaques détectées** : `12` | **Plaques reconnues** : `12`
- **Temps moyen par étape** :
  - Détection YOLOv8n (`320 × 320`) : `56.20 ms`
  - Segmentation OpenCV : `8.37 ms`
  - Extraction HOG + K-NN : `18.19 ms`
  - **Total pipeline complet** : moyenne **`85.50 ms`**, médiane `87.01 ms`, P95 `109.61 ms` (**`11.70 FPS`**)
- **Cas limite sans plaque (`synthetic_no_plate`)** : statut = `no_plate_detected`, détections = `0`, temps = `50.36 ms`

## 2. Résultats Détail par Image de Test

| Image | Statut | Plaques | Chaînes Reconnues (Confiance Détection) | Temps total (ms) |
|---|---|---:|---|---:|
| `Cars248` | `success` | 1 | `1H121E1433` (det=0.84, 10 car.) | 86.09 |
| `Cars244` | `success` | 1 | `21AN80127` (det=0.44, 9 car.) | 93.06 |
| `Cars275` | `success` | 1 | `BA1111A11` (det=0.73, 9 car.) | 84.97 |
| `Cars143` | `success` | 2 | `B10210171` (det=0.69, 9 car.), `11EU334` (det=0.68, 7 car.) | 107.89 |
| `Cars103` | `no_plate_detected` | 0 | — | 61.87 |
| `Cars266` | `success` | 2 | `H111CH88841` (det=0.70, 11 car.), `6TN0507265` (det=0.60, 10 car.) | 111.72 |
| `Cars130` | `success` | 1 | `H826BR90441` (det=0.73, 11 car.) | 95.27 |
| `Cars196` | `no_plate_detected` | 0 | — | 66.34 |
| `Cars227` | `no_plate_detected` | 0 | — | 53.70 |
| `Cars113` | `success` | 1 | `1PPA0HH` (det=0.54, 7 car.) | 76.06 |
| `Cars28` | `success` | 1 | `AP11J11081` (det=0.43, 10 car.) | 87.93 |
| `Cars173` | `success` | 2 | `RH1190311` (det=0.80, 9 car.), `4AD11S1H` (det=0.40, 8 car.) | 101.12 |

## 3. Visualisations Générées

- `results/figures/pipeline_end_to_end_samples.png` : Vue d'ensemble sur 7 images de test + cas sans plaque.
- `results/figures/pipeline_detail_breakdown.png` : Décomposition détaillée (image annotée, plaque extraite, contours triés, caractères 32×32 + prédiction K-NN).
