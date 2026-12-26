# Évaluation de PlateVision AI avec les annotations Roboflow

Les annotations Roboflow améliorent la segmentation sur leur validation et enrichissent les trois classes absentes du K-NN actif. Le gain en reconnaissance complète dépend de la configuration et du lot. **Aucun candidat n’a été activé.**

## Données et protocole

L’export `data/license-plate-characters.v6i.yolov8` contient **10 509 images et annotations d’entraînement** et **793 de validation**. Chaque image décodable mesure 640 × 640 px. Les boîtes sont au format YOLO normalisé et contiennent une étiquette pour chaque caractère. Les **36 classes** de `0–9` et `A–Z` sont observées dans les deux partitions. L’entraînement compte 72 346 lignes d’annotation vérifiées et la validation 5 484. Une annotation d’entraînement délimite un fragment de moins de 3 px dans l’export et trois images d’entraînement ont moins de deux boîtes exploitables.

Les variations issues d’une même image sont regroupées par identifiant source dans le nom du fichier. Les transcriptions provenant des étiquettes, l’identité binaire des images et une distance perceptuelle vérifient aussi les recouvrements. Si une variante rencontre la validation, toutes ses sœurs d’entraînement sont exclues. Cette quarantaine retire **480 groupes et 1 587 images d’entraînement**. La validation Roboflow conserve **723 plaques** après regroupement et vérifications contre les références Kaggle. Des variantes fortement transformées peuvent encore échapper au rapprochement perceptuel.

Les caractères sont découpés depuis les boîtes, normalisés en polarité et ramenés à 32 × 32. Un facteur de correction du redimensionnement carré de **1,637** est estimé sur les rapports largeur/hauteur des glyphes d’entraînement. Le corpus conserve le nom de l’image source et les coordonnées normalisées de chaque caractère. L’échantillonnage limite l’emprise des classes fréquentes à 450 glyphes par classe et garde au plus un glyphe par classe et par groupe source. Il retient **9 382 glyphes de 2 165 groupes source**, comprenant les 36 classes. Les effectifs les plus faibles sont `W` (47), `Q` (72), `I` (77) et `Y` (80). La référence Kaggle comprend **1 176 glyphes**. La combinaison en comprend **10 558**. Les trois K-NN utilisent le même HOG, trois voisins, la distance Manhattan, la pondération par distance et la même standardisation que la référence active.

Le candidat OpenCV compare l’ancienne segmentation aux huit hypothèses du module indépendant suivant le masque et la polarité. Un score de qualité apprend, sur les boîtes Roboflow d’entraînement, quelles géométries correspondent aux vrais glyphes. Il évalue les propriétés des composantes et des lignes. Une marge, calibrée sur d’autres plaques de l’entraînement Roboflow, réserve le changement aux hypothèses qui dépassent le score de la segmentation active. Le calcul du F1 géométrique utilise les appariements uniques entre boîtes à une IoU d’au moins 0,50 et n’utilise aucune prédiction K-NN.

Les plaques Kaggle de sélection, de confirmation et de vérification manuelle sont disjointes par immatriculation. La sélection utilise les plaques du premier groupe. La confirmation et les neuf immatriculations réservées servent à mesurer le transfert. Le comparatif Roboflow est réalisé sur des crops de plaque déjà extraits. La reconnaissance en bout de chaîne, YOLO inclus, est mesurée sur les images originales Kaggle.

Les mesures proviennent des fichiers locaux et des exécutions de PlateVision AI. L’export Roboflow v6 est documenté par son auteur. [Fiche du jeu de données](https://universe.roboflow.com/cardetection-avras/license-plate-characters-rkzpx)

## Segmentation OpenCV

| Validation | OpenCV | Boîtes appariées | Précision | Rappel | F1 | Dispositions exactes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Roboflow, plaques extraites | Actif | 4 506 / 5 000 | 80,9 % | 90,1 % | 85,3 % | 130 / 723 |
| Roboflow, plaques extraites | Calibré | 4 549 / 5 000 | 84,8 % | 91,0 % | 87,8 % | 198 / 723 |
| Kaggle, plaques réservées sur crops YOLO | Actif | 48 / 60 | 71,6 % | 80,0 % | 75,6 % | 3 / 9 |
| Kaggle, plaques réservées sur crops YOLO | Calibré | 49 / 60 | 73,1 % | 81,7 % | 77,2 % | 2 / 9 |

Sur Roboflow, le calibrage fait passer les glyphes scindés de **214 à 103**, les parasites de **655 à 533** et les glyphes sans segment associé de **162 à 79**. Les fusions passent de **145 à 189**. Sur les neuf plaques Kaggle, les scissions passent de **3 à 8**, les fusions de **1 à 2** et les parasites de **9 à 8**. Cars22 passe de trois à cinq correspondances et Cars67 de quatre à sept. Cars170 perd ses trois correspondances et Cars77 en perd deux.

[Galerie des neuf plaques Kaggle](roboflow_segmentation_kaggle.html) · [Exemples annotés de validation Roboflow](roboflow_segmentation_valid.html)

## Classification sur découpes de référence

| Source K-NN | Classes entraînées | Glyphes Kaggle existants (176) | Découpes manuelles Kaggle (140) | Découpes annotées Roboflow (4 993) |
| --- | ---: | ---: | ---: | ---: |
| Actif | 33/36 | 162 (92,0 %) | 85 (60,7 %) | 2 534 (50,8 %) |
| Kaggle seul | 36/36 | 154 (87,5 %) | 86 (61,4 %) | 2 588 (51,8 %) |
| Roboflow seul | 36/36 | 114 (64,8 %) | 86 (61,4 %) | 4 617 (92,5 %) |
| Kaggle et Roboflow | 36/36 | 150 (85,2 %) | 89 (63,6 %) | 4 597 (92,1 %) |

Sept boîtes de la validation Roboflow sont exclues de la classification par le contrôle de taille ou de contraste des découpes. Elles restent dans la mesure géométrique. Les classes `O`, `Q` et `Z`, absentes du modèle actif, sont couvertes par les trois modèles réentraînés. Sur Roboflow, les confusions dominantes du modèle combiné incluent `O → 0` (24 cas), `0 → O` (17) et `C → 0` (11). Sur les découpes manuelles de Kaggle, il reste 51 erreurs malgré les boîtes de référence.

## Lecture complète

YOLOv8-nano apparie 47 des 50 vues Kaggle lisibles. Les vues non appariées entrent dans le calcul de bout en bout comme lectures vides. Le CER compte les substitutions, les suppressions et les insertions. Les exactitudes de confirmation sont aussi agrégées par immatriculation pour éviter que plusieurs vues d’une même plaque ne dominent la décision.

| Modèle / segmentation | Exactes Kaggle, 50 vues | CER Kaggle | Confirmation, vues exactes sur 20 | Confirmation, immatriculations lues au moins une fois sur 9 | Neuf plaques réservées | Exactes Roboflow, crops sur 723 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Actif / active | 6 | 58,8 % | 4 | 2 | 0 | 4 |
| Kaggle / active | 5 | 54,5 % | 3 | 1 | 1 | 6 |
| Kaggle / calibrée | 12 | 47,2 % | 8 | 2 | 0 | 17 |
| Roboflow / active | 4 | 63,9 % | 3 | 1 | 0 | 13 |
| Roboflow / calibrée | 6 | 48,0 % | 4 | 2 | 1 | 95 |
| Kaggle + Roboflow / active | 6 | 57,4 % | 3 | 1 | 1 | 19 |
| Kaggle + Roboflow / calibrée | 14 | 41,8 % | 9 | 3 | 1 | 99 |

La sélection s’appuie sur les 21 vues de **12 immatriculations**, distinctes de la confirmation et des neuf plaques réservées. La configuration combinée avec OpenCV actif y lit deux immatriculations, contre une seule avec le sélecteur calibré. Elle a donc été retenue avant la confirmation, malgré un meilleur résultat brut en nombre de vues pour le sélecteur calibré. Sur la confirmation, elle passe de deux immatriculations lues à une. Son écart de CER moyen par immatriculation a un intervalle bootstrap à 95 % de **−5,6 à +25,0 points**.

La variante combinée avec segmentation calibrée obtient après coup le meilleur score sur les 50 vues. Elle rétablit `PGMN112` sur Cars1, que le système actif lit `PG011N112`. Son écart de CER moyen par immatriculation sur la confirmation est de **−13,5 points**, avec un intervalle descriptif de **−39,4 à +5,6 points**. Elle lit **1 des 9** autres plaques réservées. Ce résultat, la baisse des dispositions géométriques exactes sur cet échantillon et la concentration des réussites sur quelques immatriculations justifient de conserver le pipeline actuel.

## Reproduction

```powershell
python -m src.recognition.evaluate_roboflow
python -m pytest -q -k 'not real_test_plate'
```

Les empreintes SHA-256 des modèles YOLOv8-nano et K-NN actifs correspondent à leurs sauvegardes dans `models/backups/before-archive-1/`. L’interface Streamlit et le dataset Kaggle sont inchangés. EasyOCR et les deux partitions de test sont restés hors de l’évaluation et des réglages. **40 tests réussis, 1 désélectionné.**

[Données et prédictions par plaque](roboflow_recognition_evaluation.json) · [Archive des glyphes et de leur provenance](../../data/characters/roboflow_v6_training_crops.zip)
