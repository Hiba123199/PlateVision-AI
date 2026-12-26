# PlateVision AI — Rapport Phase 2 : Détection des Plaques (YOLOv8-nano)

## 1. Configuration et Optimisation CPU (Windows, Intel Core i5)

- **Modèle de base (Transfer Learning)** : `yolov8n.pt`
- **Résolution d'entrée** : `320 × 320`
- **Batch size** : `8`
- **Époques** : `28 / 50` (Early Stopping patience=`10`, déclenché : **Oui**)
- **Optimisations CPU** : `device=cpu`, `workers=0`, `cache=ram`, `amp=False`
- **Durée totale d'entraînement** : `1661.93 s` (`59.35 s/époque`)
- **Meilleur modèle exporté** : `models/best.pt`

### Test rapide préalable (3 époques)

- Durée : `165.47 s` (`55.16 s/époque`), checkpoint : `results\yolo_runs\smoke_test_3ep\weights\best.pt`

## 2. Performances de Détection (Validation & Test)

| Ensemble | Precision | Recall | F1-score | mAP@50 | mAP@50:95 |
|---|---:|---:|---:|---:|---:|
| `val` (Ultralytics) | 0.8939 | 0.8799 | 0.8868 | 0.9287 | 0.5231 |
| `test` (Ultralytics) | 0.9399 | 0.7534 | 0.8364 | 0.8615 | 0.4882 |
| `test` (Pipeline `PlateDetector`, conf≥0.25, IoU≥0.50) | 0.8026 | 0.8356 | 0.8188 | — | — |

- **Matrice de confusion (`test`, IoU≥0.50)** : TP = `61`, FP = `15`, FN = `12` (sur `73` plaques réelles dans `65` images)
- **Temps d'inférence CPU (`PlateDetector`, 65 images test)** : moyenne = `54.30 ms`, médiane = `49.97 ms`, P95 = `77.80 ms` (**18.42 FPS**)

## 3. Extraction des Plaques en Résolution Originale

| Source | Répertoire | Train | Val | Test | Total |
|---|---|---:|---:|---:|---:|
| Détections YOLOv8n | `data/plates/predicted` | 332 | 71 | 76 | 479 |
| Annotations réelles (XML) | `data/plates/ground_truth` | 331 | 67 | 73 | 471 |

## 4. Visualisations Générées

- `results/figures/yolov8_learning_curves.png` : Courbes de pertes et métriques (Precision, Recall, F1, mAP@50, mAP@50:95).
- `results/figures/yolov8_confusion_matrix.png` : Matrice de confusion sur le jeu de test.
- `results/figures/detection_samples.png` : Détections avec bounding boxes et scores de confiance sur des images de test.
- `results/figures/extracted_plates_samples.png` : Comparaison des plaques extraites en pleine résolution (GT vs YOLOv8n).
