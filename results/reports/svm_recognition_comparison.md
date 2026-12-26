# Comparaison de SVM et K-NN pour PlateVision AI

**Modèle recommandé pour l’application · K-NN actif.** Il lit exactement 4 des 30 immatriculations distinctes de validation. Le meilleur résultat SVM sur cette mesure est de 3 sur 30. En confirmation, aucun SVM ne dépasse les 2 immatriculations distinctes sur 14 du K-NN actif. Aucun SVM n’a été activé.

## Protocole

Les six candidats utilisent les mêmes détections YOLOv8-nano, le filtre OpenCV actif et les mêmes descripteurs HOG à 324 composantes. L’entraînement utilise 1 176 glyphes réels de 167 groupes de provenance. Les deux mélanges ajoutent 588 ou 2 352 glyphes issus de l’archive synthétique vérifiée, soit 33,3 % ou 66,7 % du mélange total.

Les 78 combinaisons ont été comparées en trois plis du train réel groupés par provenance. Les glyphes synthétiques n’apparaissent que du côté de l’ajustement. La standardisation et la pondération équilibrée sont recalculées pour chaque pli. Le classement retient le macro-F1 puis l’accuracy des caractères. Les valeurs de C sont 0,01, 0,1, 1 et 10 pour le noyau linéaire, et 0,5, 3 et 12 pour le RBF. Pour le RBF, les gammas évalués sont 0,0006, `scale` et 0,012. La pondération équilibrée est comparée aux poids uniformes.

| Noyau | Part synthétique | C | Gamma | Poids des classes | Macro-F1 sur les plis du train |
|---|---:|---:|---:|---|---:|
| Linéaire | 0 % | 0,01 | — | Équilibrés | 76,98 % |
| RBF | 0 % | 12 | 0,0006 | Équilibrés | 76,52 % |
| Linéaire | 33,3 % | 0,01 | — | Équilibrés | 78,40 % |
| RBF | 33,3 % | 12 | 0,0006 | Uniformes | 79,92 % |
| Linéaire | 66,7 % | 1 | — | Uniformes | 79,26 % |
| RBF | 66,7 % | 12 | 0,0006 | Uniformes | **80,72 %** |

## Validation réelle

Les modèles sont évalués sur les mêmes 176 crops de caractères et les mêmes 50 vues de plaques lisibles. Les crops historiques de caractères sont étiquetés automatiquement et couvrent 25 classes. Tous les SVM entraînés peuvent prédire 36 classes, contre 33 pour le K-NN actif. Cette couverture décrit les classes apprises par les modèles.

Les 50 vues couvrent 30 immatriculations distinctes. YOLO a localisé 47 vues. Les trois détections manquantes comptent comme des prédictions vides. Une immatriculation distincte est comptée comme exacte si au moins une de ses vues est lue à l’identique. Le CER groupé donne le même poids à chaque immatriculation après moyenne de ses vues.

| Modèle | Accuracy caractère | Macro-F1 caractère | Vues exactes | Immatriculations distinctes exactes | CER groupé | Confirmation distincte |
|---|---:|---:|---:|---:|---:|---:|
| **K-NN actif** | **92,05 %** | 87,81 % | **6/50** | **4/30** | 66,49 % | **2/14** |
| Linéaire, 0 % | 86,93 % | 84,66 % | 5/50 | 3/30 | **63,55 %** | 2/14 |
| RBF, 0 % | 87,50 % | 83,56 % | 5/50 | 3/30 | 66,44 % | 2/14 |
| Linéaire, 33,3 % | 86,93 % | 87,44 % | 2/50 | 2/30 | 62,55 % | 1/14 |
| RBF, 33,3 % | 89,20 % | **89,00 %** | 5/50 | 3/30 | 65,82 % | 2/14 |
| Linéaire, 66,7 % | 84,09 % | 87,89 % | 2/50 | 2/30 | 66,84 % | 1/14 |
| RBF, 66,7 % | 87,50 % | 86,00 % | 2/50 | 2/30 | 66,12 % | 1/14 |

Le SVM RBF à 66,7 % de synthétique, sélectionné avant de mesurer les plaques de validation, obtient une lecture exacte sur 16 immatriculations dans la partition de sélection et une sur 14 en confirmation. Le K-NN actif en obtient deux dans chacune de ces partitions. L’intervalle descriptif à 95 % de l’écart de CER groupé pour ce RBF va de −8,16 à +8,00 points, par rééchantillonnage des immatriculations.

Le linéaire à 33,3 % présente le CER groupé le plus bas, à 62,55 %, avec deux immatriculations exactes sur 30. Le RBF à 33,3 % obtient le meilleur macro-F1 sur les caractères de validation et lit cinq extraits de plaques annotés à l’identique, contre quatre pour le K-NN. Sur les crops produits par YOLO, ce RBF reste derrière le K-NN en lecture exacte. Ces écarts justifient de retenir la lecture complète après détection comme critère de déploiement.

La confirmation repose sur 14 immatriculations d’une validation historique qui a déjà servi au projet. Le modèle recommandé reste limité à 4 lectures exactes sur 30 immatriculations. Le jeu de test n’a pas servi aux réglages. Le bundle actif et l’interface sont inchangés.

[Toutes les mesures et les prédictions par plaque](svm_recognition_comparison.json)
