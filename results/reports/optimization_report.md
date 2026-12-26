# PlateVision AI — Rapport d'Optimisation (Avant vs Après)

## 1. Actions d'Optimisation Appliquées (sur `train` et `val` uniquement)

- **Nettoyage & enrichissement des étiquettes d'entraînement** : correction de `8` caractères `'7'` mal étiquetés `'1'` dans `data/characters/train/1/`, et promotion de `38` caractères rares vérifiés depuis `review_queue/train` (`M`, `C`, `G`, `9`, `S`, `3`, `E`).
- **Augmentation réaliste ciblée sur `train` uniquement** : rotations (`±7°`), décalages (`±1.5 px`), échelle (`0.93–1.07`), cisaillement et variations d'épaisseur pour porter les classes sous-représentées à un minimum de `8` échantillons en `train` (+`27` images générées).
- **Optimisation HOG & K-NN sur `val`** : `9` orientations (`324` dimensions), `K=3`, `metric=manhattan`, `weights=distance`, `use_scaler=True`.
- **Prétraitement & segmentation robuste** : interpolation `INTER_LANCZOS4` pour plaques basse résolution (`norm_h=96`), contraste **CLAHE**, binarisation adaptative double échelle, et double méthode alternative de secours (`fallback_trimmed_erosion` + `fallback_projection`).
- **Seuil YOLOv8n optimisé sur `val`** : `conf_threshold` ajusté de `0.25` à `0.28`.

## 2. Comparaison Quantitative Avant vs Après

### Détection YOLOv8n (Test, IoU≥0.50)

| Version | Seuil `conf` | Precision | Recall | F1-score | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Avant | 0.25 | 0.8026 | 0.8356 | 0.8188 | 61 | 15 | 12 |
| Après | 0.28 | 0.8451 | 0.8219 | 0.8333 | 60 | 11 | 13 |

### Reconnaissance Caractères K-NN (Validation & Test)

| Ensemble | Version | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Erreurs |
|---|---|---:|---:|---:|---:|---:|---:|
| `val` | Avant | 0.8807 | — | — | 0.7930 | 0.8795 | — |
| `val` | Après | 0.9205 | — | — | 0.7841 | 0.9277 | — |
| `test` | Avant | 0.7702 | 0.7043 | 0.6270 | 0.6313 | 0.7741 | 54 / 235 |
| `test` | Après | 0.7702 | 0.7032 | 0.6879 | 0.6652 | 0.7768 | 54 / 235 |

### Pipeline Complet (12 images de test)

| Indicateur | Avant | Après |
|---|---|---|
| Plaques détectées / reconnues | 13 / 12 | 12 / 12 |
| `Cars248` (`MH12DE1433`) | `1H121E1433` | `1H121E1433` |
| `Cars130` (`HR26BR9044`) | `HR28BR9044` | `H826BR90441` |
| `Cars275` (`BATMAN`) | `segmentation_failed` | `success` |
| Latence moyenne CPU | `88.27 ms` | `85.50 ms` |
