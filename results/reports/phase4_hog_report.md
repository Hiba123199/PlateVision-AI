# PlateVision AI — Rapport Phase 4 : Extraction des Caractéristiques HOG

## 1. Configuration & Descripteur HOG

- **Dimensions normalisées en entrée** : `32 × 32` pixels (niveaux de gris)
- **Orientations** : `9` | **Cellules** : `[8, 8]` px | **Blocs** : `[2, 2]` cellules
- **Normalisation des blocs** : `L2-Hys` | **`transform_sqrt`** : `True`
- **Dimension du vecteur HOG** : **`324`** caractéristiques (`float32`)
- **Fichier exporté** : `data/characters/hog_features.npz` (`1091.66 Ko`)

## 2. Dimensions des Matrices `X` et Vecteurs `y`

| Ensemble | Shape `X` | Shape `y` | Dtype | Classes présentes | Norme L2 moyenne ± std |
|---|---|---|---|---:|---:|
| `train` | `(1072, 324)` | `(1072,)` | `float32` | 33 | 3.0000 ± 0.0000 |
| `val` | `(176, 324)` | `(176,)` | `float32` | 25 | 2.9971 ± 0.0222 |
| `test` | `(235, 324)` | `(235,)` | `float32` | 27 | 3.0000 ± 0.0000 |

## 3. Qualité des Caractères & Équilibre des Classes

- **Total d'échantillons valides extraits** : `1483`
- **Anomalies détectées lors de l'audit** : `0`
- **Classes présentes (`0-9`, `A-Z`)** : `33 / 36`
- **Effectifs en `train`** : min = `8`, médiane = `22.0`, max = `145` (ratio de déséquilibre = `18.12×`)
- **Classes rares en `train` (< 5 échantillons)** : Aucune
- **Classes absentes de `val`** : `D`, `G`, `I`, `J`, `S`, `T`, `U`, `W`
- **Classes absentes de `test`** : `I`, `L`, `S`, `T`, `W`, `Y`

## 4. Validation du Fichier `.npz`

- **Statut de validation** : **PASSED**
- **Erreurs** : `0`

## 5. Visualisations Générées

- `results/figures/hog_descriptors_samples.png` : Images 32×32 et représentations visuelles des gradients HOG.
- `results/figures/hog_dataset_analysis.png` : Équilibre des classes par split et distribution des normes L2.
