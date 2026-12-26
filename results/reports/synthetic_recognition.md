# Enrichissement synthétique de la reconnaissance

L’expérience a produit **1 120 plaques synthétiques**, dont **854** ont fourni au moins un segment vérifié. Le filtre OpenCV actif a permis de retenir **4 850 glyphes sur les 7 330 dessinés**, avec une couverture des **36 classes**. Le regroupement des vues de validation n’a montré aucun gain de lecture exacte sur des immatriculations distinctes. Aucun nouveau modèle n’a été activé.

## Corpus produit

Le corpus contient 11 polices, des tailles et espacements variables, 197 plaques à deux lignes et 265 images de hauteur inférieure ou égale à 25 px. La génération applique des changements de luminosité, du flou, du bruit, des rotations, des déformations de perspective, des réductions de résolution et une compression JPEG. Les chaînes sont générées aléatoirement à partir des lettres et chiffres.

Chaque lettre ou chiffre est rendu avec un identifiant de masque. Le masque et l’image reçoivent la même transformation géométrique. Après segmentation OpenCV, un caractère reçoit une étiquette si la polarité correspond et si un segment unique couvre au moins 78 % de l’encre du caractère dessiné, avec une IoU d’au moins 0,55 et au plus 10 % d’encre d’un autre caractère. La vérification a été rejouée à partir des masques pour les 4 850 crops exportés. Les crops sont distincts et aucun couple d’images identiques aux étiquettes contradictoires n’a été trouvé dans le corpus synthétique.

Les 1 179 crops réels sont conservés dans les dossiers existants. Les cinq réentraînements utilisent chacun les mêmes **1 176 crops réels distincts**. Chaque mélange non nul reçoit d’abord trois glyphes synthétiques par classe, puis les ajouts vont en priorité aux classes les moins représentées. Le corpus contient 124 `Q`, 128 `Z` et 136 `O`. Dans le mélange à 66,7 %, l’ajustement utilise respectivement 95, 86 et 71 de ces glyphes, en plus des 2 `Q`, 10 `Z` et 26 `O` réels.

[Archive des plaques, masques et glyphes](../../data/characters/synthetic_plate_training.zip) · [Planche de contrôles OpenCV](synthetic_plate_examples.png)

## Comparaison sur la validation réelle

Les K-NN réentraînés utilisent les 324 composantes HOG du bundle actif, trois voisins, la distance de Manhattan, la pondération par distance et la standardisation. La proportion de synthétique est choisie par macro-F1 sur trois plis du train réel groupés par provenance. La proportion ainsi retenue est **66,7 % de synthétique**, avec un macro-F1 de **75,42 %** sur ces plis, contre **69,57 %** pour le réentraînement avec les seuls crops réels.

Le modèle actif et les cinq K-NN réentraînés ont ensuite été évalués sur 50 vues réelles, correspondant à 30 chaînes distinctes. YOLO a localisé 47 vues. Les trois détections manquantes sont comptées comme des lectures vides. Le CER groupé donne le même poids à chaque immatriculation, après moyenne des erreurs de ses vues.

| Modèle ou proportion de synthétique | Glyphes synthétiques | Vues exactes | Immatriculations distinctes exactes | CER groupé |
|---|---:|---:|---:|---:|
| K-NN actif | — | 6/50 | 4/30 | 66,49 % |
| Réentraîné, 0 % | 0 | 5/50 | 3/30 | 61,59 % |
| Réentraîné, 20 % | 294 | 4/50 | 2/30 | 62,28 % |
| Réentraîné, 33,3 % | 588 | 5/50 | 3/30 | 62,50 % |
| Réentraîné, 50 % | 1 176 | 2/50 | 2/30 | 63,68 % |
| Réentraîné, 66,7 % | 2 352 | 2/50 | 2/30 | 61,12 % |

Dans la partition de confirmation, le mélange retenu lit exactement **0 immatriculation distincte sur 14**, contre **2 sur 14** pour le modèle actif. L’écart de CER groupé sur l’ensemble de la validation est de **−5,37 points**. L’intervalle descriptif à 95 % par rééchantillonnage des immatriculations va de **−11,51 à +1,76 points**. Le contrôle d’activation échoue sur la lecture exacte et sur la confirmation du gain de CER.

Les cinq K-NN réentraînés disposent de voisins pour les 36 classes. Le K-NN en service en couvre 33. La comparaison utilise la validation historique et les images d’entraînement réelles ou synthétiques. Le jeu de test n’a pas servi aux réglages. Le bundle actif, YOLOv8-nano et l’interface n’ont pas été modifiés.

[Mesures, proportions par classe et prédictions par plaque](synthetic_recognition.json)
