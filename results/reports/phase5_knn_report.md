# PlateVision AI — Rapport Phase 5 : Reconnaissance des Caractères par K-NN

## 1. Recherche d'Hyperparamètres (Validation Uniquement, Sans Fuite)

- **Combinaisons évaluées** : `96` en `5.828 s` sur CPU
- **Meilleurs hyperparamètres retenus** :
  - `n_neighbors (K)` : **`3`**
  - `metric` : **`manhattan`**
  - `weights` : **`distance`**
  - `use_scaler` (`StandardScaler` ajusté uniquement sur `train`) : **`True`**
- **Modèle sauvegardé (Joblib)** : `models/knn_character_classifier.joblib` (`929.35 Ko`)

## 2. Performances sur Validation et Test

| Ensemble | Échantillons | Accuracy | Precision (macro) | Precision (weighted) | Recall (macro) | Recall (weighted) | F1-score (macro) | F1-score (weighted) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `val` | 176 | 0.9205 | 0.8131 | 0.9483 | 0.7779 | 0.9205 | 0.7841 | 0.9277 |
| `test` | 235 | 0.7702 | 0.7032 | 0.8307 | 0.6879 | 0.7702 | 0.6652 | 0.7768 |

### Temps d'Inférence CPU (`test`)

- **Batch complet (`235` caractères)** : `84.740 ms` (`0.3606 ms/caractère`)
- **Inférence séquentielle (1 caractère)** : moyenne = `1.4311 ms`, médiane = `1.3785 ms`, P95 = `1.7540 ms` (**698.7 car./s**)
- **Estimation pour une plaque de 7 caractères** : `10.02 ms`

## 3. Analyse des Confusions (O/0, B/8, I/1 et Top Paires Confondues)

- **Erreurs sur `test`** : `54 / 235`

### Paires ressemblantes ciblées (`test` et `val`)

| Paire | `test` (effectifs) | Confusions `test` | `val` (effectifs) | Confusions `val` |
|---|---|---|---|---|
| `O/0` | O=0, 0=16 | 0 (O→0: 0, 0→O: 0) | O=0, 0=13 | 0 (O→0: 0, 0→O: 0) |
| `B/8` | B=8, 8=7 | 4 (B→8: 0, 8→B: 4) | B=1, 8=8 | 1 (B→8: 1, 8→B: 0) |
| `I/1` | I=0, 1=26 | 0 (I→1: 0, 1→I: 0) | I=0, 1=36 | 0 (I→1: 0, 1→I: 0) |

### Paires les plus fréquemment confondues sur `test`

| Réel | Prédit | Occurrences |
|---|---|---:|
| `0` | `D` | 4 |
| `8` | `B` | 4 |
| `R` | `8` | 4 |
| `M` | `1` | 3 |
| `1` | `7` | 2 |
| `3` | `8` | 2 |
| `3` | `B` | 2 |
| `4` | `A` | 2 |
| `6` | `1` | 2 |
| `6` | `8` | 2 |
| `9` | `3` | 2 |
| `9` | `8` | 2 |
| `E` | `B` | 2 |
| `0` | `1` | 1 |
| `1` | `D` | 1 |

## 4. Visualisations Générées

- `results/figures/knn_k_curve.png` : Courbe d'Accuracy et Macro-F1 selon K, la métrique et la pondération.
- `results/figures/knn_confusion_matrix.png` : Matrice de confusion sur l'ensemble de test.
