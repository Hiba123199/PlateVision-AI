# PlateVision AI — Rapport Phase 3 : Segmentation & Étiquetage des Caractères

## 1. Prétraitement & Segmentation OpenCV

- **Source des plaques** : `data/plates/ground_truth/` (résolution originale préservée)
- **Filtre plaques trop petites** : largeur < `28 px` ou hauteur < `12 px`
- **Plaques en entrée** : `471` (lisibles : `411`, ignorées car trop petites : `60`)
- **Taille normalisée des caractères** : `32 × 32` (proportions conservées)
- **Polarités détectées** : `light_on_dark` (71), `dark_on_light` (340)
- **Méthodes de binarisation retenues** : `adaptive` (287), `otsu` (124)

## 2. Étiquetage Assisté par EasyOCR & Audit des Incertitudes

- **Total de caractères segmentés** : `2738`
- **Acceptés automatiquement** (`data/characters/{train,val,test}/`) : `1418`
- **Incertains à valider manuellement** (`needs_review`) : `1178`
- **Rejetés (bruit / non alphanumérique)** (`rejected`) : `142`
- **Manifeste de validation manuelle** : `data/characters/manual_validation.csv`
- **File d'images à vérifier** : `data/characters/review_queue`

### Répartition par Ensemble (`train` / `val` / `test`)

| Ensemble | Plaques totales | Plaques lisibles | Ignorées (trop petites) | Caractères segmentés | Caractères acceptés |
|---|---:|---:|---:|---:|---:|
| `train` | 331 | 282 | 49 | 1918 | 1007 |
| `val` | 67 | 62 | 5 | 337 | 176 |
| `test` | 73 | 67 | 6 | 483 | 235 |

## 3. Classes & Validation de Cohérence

- **Statut de validation** : **PASSED**
- **Classes présentes (`0-9`, `A-Z`)** : `33 / 36`
- **Classes absentes** : `O`, `Q`, `Z`
- **Vérification anti-fuite (plate_stem entre splits)** : `train_vs_val=0`, `train_vs_test=0`, `val_vs_test=0`

## 4. Visualisations Générées

- `results/figures/segmentation_steps_samples.png` : Étapes OpenCV (originale, gris+débruitage, binarisation+morphologie, contours triés, caractères 32×32 + EasyOCR).
- `results/figures/character_class_distribution.png` : Distribution des classes `0-9` / `A-Z` par split et statut d'audit EasyOCR.
- `results/figures/uncertain_characters_review.png` : Échantillons incertains extraits pour validation manuelle.
