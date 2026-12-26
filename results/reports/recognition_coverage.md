# Couverture des caractères et validation du K-NN

Le filtre de segmentation actif a été conservé dans toutes les comparaisons. Le K-NN en service possède **33 classes entraînées**. Les classes `O`, `Q` et `Z` sont absentes de ses voisins enregistrés. Le candidat réentraîné possède **36 classes entraînées**, de `0` à `9` et de `A` à `Z`. Son bundle n’a pas été activé.

## Revue des glyphes d’entraînement

Les 33 ajouts ont été relus sur les plaques source du train et sur les crops obtenus. Les annotations enregistrent la position exacte du caractère sur la plaque normalisée. Les données passent de 1 146 à 1 179 crops réels, dont 1 176 distincts utilisés pour l’ajustement. Six `Z` ont été ajoutés. Les deux `Q` réels proviennent de deux sources différentes. Plusieurs vues d’une même plaque restent des observations corrélées.

| Classe vérifiée | Réels avant | Réels après | Variantes synthétiques | Corrects en validation croisée groupée du train |
|---|---:|---:|---:|---:|
| O | 21 | 26 | 0 | 16/26 |
| Q | 1 | 2 | 10 | 0/2 |
| Z | 4 | 10 | 16 | 8/10 |
| I | 4 | 12 | 14 | 2/12 |
| M | 27 | 33 | 0 | 24/33 |
| U | 6 | 9 | 17 | 7/9 |
| W | 8 | 12 | 14 | 1/12 |

Les 193 augmentations sont produites à partir des seuls crops d’entraînement. Elles simulent des rotations et translations légères, des variations d’épaisseur de trait, du flou et des pertes de résolution. Le nombre de variantes est plafonné à cinq par exemple réel. Les 12 configurations K-NN sont comparées sur trois plis du train groupés par image source et par doublons MD5/dHash. L’augmentation est refaite à l’intérieur de chaque pli. La configuration sélectionnée utilise un voisin, la distance de Manhattan et la standardisation, avec les 324 composantes HOG du modèle actif.

[Glyphes relus](recognition_coverage_review.png) · [Annotations des crops](../../data/characters/coverage_train_review.csv) · [Couverture détaillée des 36 classes](recognition_coverage.json)

## Rejet de parasites et réparation de caractères scindés

Un contour court dans une ligne ou situé sur une bande colorée périphérique est écarté si son descripteur est aussi trop éloigné des voisins de la classe prédite. Le rayon est estimé sur les caractères réels du train, en écartant la même source lors de la calibration. Sur les extraits détectés de validation, six segments sont écartés alors que chacun recevait un vote de 100 %. Les sceaux circulaires et les fragments ne sont pas tous éliminés.

Deux segments voisins, étroits et alignés, peuvent être réunis si l’image contient un trait continu entre eux et que le HOG du crop fusionné reste proche d’une classe plausible. La variante exploratoire vérifie aussi le sens des traits centraux pour départager `M` et `W`, avec des seuils estimés exclusivement sur le train. La classe retenue doit rester soutenue par une distance HOG suffisante.

Sur quatre vues de la **même** immatriculation `PGMN112`, la sortie passe de `PG011N112` avec le modèle actif à `PGWN112` après fusion et rejet, puis à `PGMN112` avec le contrôle du sens des traits. Ce résultat illustre une correction effective du `M` scindé et du sceau lu comme `0`. Il représente une seule immatriculation distincte.

## Évaluation de bout en bout

La validation historique comprend 50 vues lisibles et 30 immatriculations distinctes. YOLO localise 47 vues. Les absences de détection comptent comme des prédictions vides. Les répétitions d’une même immatriculation sont regroupées dans une partition et dans l’estimation d’incertitude.

| Variante | Lectures exactes | CER | Vues sur-segmentées | Exact en confirmation |
|---|---:|---:|---:|---:|
| Modèle actif, filtre actuel | 6/50 | 58,81 % | 24/50 | 4/25 |
| K-NN réentraîné, filtre actuel | 5/50 | 55,97 % | 24/50 | 3/25 |
| K-NN réentraîné, rejet et fusion | 5/50 | 53,13 % | 18/50 | 3/25 |
| Contrôle exploratoire des traits M/W | 9/50 | 51,99 % | 18/50 | 3/25 |

Pour le candidat principal, la variation du CER moyen par immatriculation est de −5,19 points, avec un intervalle descriptif par rééchantillonnage des 30 immatriculations de **[−9,91 ; −0,44] points**. Le contrôle d’activation exige également l’absence de recul sur la lecture exacte et le CER dans les deux partitions. La confirmation recule de 4 à 3 lectures exactes. Dans la variante exploratoire, le taux exact moyen par immatriculation reste à **13,33 %**, comme avec le modèle actif. Le regroupement des vues ramène donc à zéro le gain d’exactitude globale observé sur les 50 vues.

La détection, le filtre actif et le K-NN en service conservent leur comportement. Les variantes ont été évaluées sans le jeu de test. L’accuracy sur les 176 crops de validation déjà segmentés descend de 92,05 % à 82,39 % après réentraînement. Leurs étiquettes historiques sont automatiques et ne couvrent ni `O`, ni `Q`, ni `Z`. Le `Z` obtient 8/10 en validation croisée du train, mais n’apparaît dans aucune prédiction de bout en bout du candidat sur ces 50 vues. La performance de `Q` reste non démontrée avec deux exemples réels. En confirmation, le candidat lit `16W` pour `16M` sur Cars329, sans fusion sur cette plaque. Le contrôle des traits utilisé pour réunir les fragments ne corrige donc pas cette confusion sur un caractère déjà entier. La validation a déjà servi au projet et ne constitue pas un nouveau jeu indépendant.

[Mesures, résultats par plaque et décisions de rejet ou de fusion](recognition_coverage.json)
