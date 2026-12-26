# Audit de `data/archive (1)`

Le dossier est déjà décompressé. Il présente le même inventaire que la copie Kaggle locale, avec **433 PNG et 433 XML Pascal VOC**. Les **303 paires d’entraînement** et les **65 paires de validation** sont identiques, octet pour octet, à Kaggle. Seuls les fichiers de ces deux partitions ont été ouverts. Leurs **398 boîtes** portent toutes l’étiquette `licence` et délimitent des plaques entières. La couverture des caractères est donc de **0 classe sur 36**.

## Qualité des données reçues

| Mesure | Entraînement | Validation |
| --- | ---: | ---: |
| Images décodables avec XML correspondant | 303 | 65 |
| Boîtes de plaque valides et dans l’image | 331 | 67 |
| Incohérences entre les dimensions XML et l’image | 0 | 0 |
| Hauteur de boîte, min. / médiane / max. | 5 / 27 / 143 px | 10 / 32 / 240 px |
| Plaques de moins de 20 px de haut | 101 | 15 |
| Boîtes annotées par caractère | 0 | 0 |

Les boîtes disponibles permettent l’extraction de plaques, déjà effectuée dans le pipeline Kaggle. L’extraction supervisée de glyphes, le réglage OpenCV à partir de boîtes de caractères et les entraînements « nouveau seul » et « combiné » restent en attente de l’export Roboflow correspondant.

## Référence Kaggle remesurée

Le K-NN de référence a été réentraîné sur **1 176 découpes réelles d’entraînement** issues du dataset de caractères existant, après retrait de trois doublons ou conflits. Il utilise le même HOG et les paramètres actuels du classifieur, avec trois voisins, distance Manhattan, pondération par distance et standardisation. Les 36 classes sont présentes dans cette collection, dont seulement deux exemples de `Q`. Le modèle actif couvre 33 classes. Aucun seuil ni paramètre n’a été choisi sur la validation.

| Mesure | K-NN actif | K-NN réentraîné sur Kaggle |
| --- | ---: | ---: |
| Classement sur 176 glyphes de validation existants | 162/176 (92,0 %) | 154/176 (87,5 %) |
| Classement sur 140 découpes manuelles de validation | 85/140 (60,7 %) | 86/140 (61,4 %) |
| Reconnaissance exacte sur 50 vues de plaques | 6/50 | 5/50 |
| Taux d’erreur caractère sur les 50 vues, en bout de chaîne | 58,8 % | 54,5 % |
| Reconnaissance exacte en confirmation, 25 vues de 14 immatriculations | 4/25 | 4/25 |
| Immatriculations avec au moins une vue exacte en confirmation | 2/14 | 2/14 |

Le taux d’erreur caractère moyen par immatriculation passe de 66,5 % à 61,6 % sur les 30 immatriculations du total. L’intervalle bootstrap apparié à 95 % de la différence couvre zéro (−10,0 à +0,3 points). Sur les crops de référence, avant l’effet du cadrage YOLO, le nombre de lectures exactes passe de 4 à 3 sur 50. Une baisse des erreurs partielles s’accompagne ici d’une baisse des lectures complètes sur l’ensemble.

La segmentation a été tenue fixe pendant cette comparaison. Sur les neuf plaques réservées annotées à la main lors de l’audit géométrique, la référence OpenCV active a un F1 de **75,6 %** sur les crops YOLO, avec **3 dispositions exactes sur 9**. Les scissions, les fusions et les parasites documentés restent présents. [Audit géométrique OpenCV](segmentation_layout_report.md)

Les fichiers actifs et l’interface sont inchangés. Les copies de YOLOv8-nano et du K-NN figurent dans `models/backups/before-archive-1/` et leurs SHA-256 correspondent aux originaux. Le K-NN de comparaison est resté en mémoire. Aucun calcul relatif à l’entraînement ou à l’évaluation n’a utilisé le jeu de test. EasyOCR n’a pas été utilisé.

Pour reproduire l’audit et la référence Kaggle, exécuter `python -m src.recognition.audit_received_archive`. [Mesures et prédictions par plaque](received_archive_audit.json)
