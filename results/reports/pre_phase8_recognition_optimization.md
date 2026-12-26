# Reconnaissance des plaques avant la phase 8

Revue visuelle de 285 crops train. 18 labels corrigés, 118 crops ajoutés depuis la file de revue et 13 parasites écartés.

- train — 1150 caractères, 36 classes présentes, 0 conflits de labels sur des crops identiques. Classes absentes — aucune. Moins de 10 exemples — I (4), Q (1), S (8), U (6), W (8), Z (4).
- val — 176 caractères, 25 classes présentes, 0 conflits de labels sur des crops identiques. Classes absentes — D, G, I, J, O, Q, S, T, U, W, Z. Moins de 10 exemples — 3 (2), 4 (7), 7 (4), 8 (8), 9 (8), A (3), B (1), C (5), E (5), F (6), H (2), K (3), L (8), M (2), N (7), P (5), R (6), V (2), X (2), Y (2).
- Glyphes identiques entre train et validation écartés de l’ajustement — 0.

## Validation

50 plaques transcrites visuellement, dont 47 détectées avec une IoU d’au moins 0,50. 17 plaques écartées du score (lecture incertaine, badge, identifiants multiples ou recoupement connu avec le train).
Les vues portant le même texte restent dans la même partition. Une détection manquante contribue une prédiction vide.

| Périmètre | Partition | Exact avant | Exact après | CER avant | CER après | Sur-segmentation avant → après |
|---|---|---:|---:|---:|---:|---:|
| YOLO → texte | selection | 1/25 | 3/25 | 69.61% | 58.01% | 13 → 13 |
| YOLO → texte | confirmation | 1/25 | 0/25 | 52.05% | 61.99% | 15 → 9 |
| YOLO → texte | all | 2/50 | 3/50 | 61.08% | 59.94% | 28 → 22 |
| YOLO → texte | small_all | 1/10 | 1/10 | 62.69% | 67.16% | 6 → 7 |
| Crop annoté → texte | selection | 0/25 | 1/25 | 80.11% | 63.54% | 13 → 12 |
| Crop annoté → texte | confirmation | 2/25 | 1/25 | 52.63% | 59.06% | 14 → 9 |
| Crop annoté → texte | all | 2/50 | 2/50 | 66.76% | 61.36% | 27 → 21 |
| Crop annoté → texte | small_all | 0/10 | 0/10 | 86.57% | 68.66% | 9 → 7 |

La partition small_all regroupe les plaques de hauteur annotée ≤ 25 px. La sur-segmentation est estimée à partir du nombre de segments et de la longueur du texte.

| Configuration | Exact de bout en bout par immatriculation | CER par immatriculation |
|---|---:|---:|
| Baseline | 6.67% | 68.00% |
| legacy | 3.33% | 64.17% |
| coherent_rows | 6.67% | 68.49% |

| Profil OpenCV | Crops annotés avec trop de segments | Trop peu | Longueur correcte |
|---|---:|---:|---:|
| legacy | 27 | 8 | 15 |
| coherent_rows | 21 | 9 | 20 |

| Modèle | Accuracy caractères | Macro-F1 | F1 pondéré |
|---|---:|---:|---:|
| Baseline | 92.05% | 78.41% | 92.77% |
| Candidat | 83.52% | 63.48% | 85.37% |

Les labels historiques de caractères de validation proviennent de l’annotation automatique. Cette comparaison mesure la classification de crops déjà segmentés.

**Candidat choisi** · profil coherent_rows, HOG 9x8, K-NN {'n_neighbors': 1, 'metric': 'cosine', 'weights': 'uniform', 'use_scaler': True}, 284 glyphes synthétiques issus du train.
504 configurations ajustées sur train et comparées pour chaque profil.

Le classement privilégie le taux exact de bout en bout par immatriculation, puis le CER. La promotion exige un gain de bout en bout sur la sélection et sur la confirmation.
**Modèle activé** · non.

## Limites

- Les vues répétées réduisent le nombre d’immatriculations distinctes. Des vues similaires entre train et validation peuvent subsister.
- Les classes rares restent peu diversifiées. Les plaques très floues, inclinées ou à formats mixtes restent difficiles et les contours de validation ne disposent pas d’annotations par caractère.
- Les mesures historiques sur test appartiennent à la phase 7. Cette expérience a utilisé train et validation.
