# Adaptation des glyphes Roboflow au domaine Kaggle

**Le pipeline actif est conservé.** Le meilleur modèle adapté selon les groupes du train classe 87 des 140 glyphes manuels, contre 85 pour l’actif et 89 pour le mélange brut. Il lit exactement 5 des 41 vues Kaggle historiques retenues, contre 6 pour l’actif.

## Protocole

- Les profils d’acquisition sont mesurés sur **245 crops de l’entraînement Kaggle**. Les dimensions, la polarité et le bruit natifs de Kaggle sont estimés sur les contours OpenCV de ces crops. Les mesures Roboflow comparent **500 boîtes annotées**, issues de 500 images sources d’entraînement. Les dimensions Roboflow sont celles de son export étiré à 640 × 640 px.
- Les deux sources passent par la même normalisation en gris. Le premier plan est recentré dans un cadre de 32 × 32 avec une marge blanche et un redimensionnement isotrope. Les augmentations simulent la perte de résolution, le flou, la perte de contraste et le bruit à partir des valeurs observées sur Kaggle. Une variante modifie aussi l’épaisseur des traits selon la classe. Les valeurs des augmentations proviennent uniquement du train Kaggle.
- La pondération est réalisée par échantillonnage des glyphes Roboflow, à environ 0,5, 1 ou 2 fois l’effectif Kaggle par classe. Un minimum de six glyphes Roboflow est prévu lorsque la classe est rare et que la réserve le permet. Les mêmes tirages sont utilisés pour comparer les traitements à ratio égal. Le HOG et les paramètres du K-NN actif sont conservés.
- Le choix du candidat est effectué sur des groupes de sources séparés à l’intérieur du train Kaggle, par F1 macro, puis précision. Les 20 plaques annotées à la main sont utilisées pour mesurer le classement après ce choix. Les neuf plaques réservées précédemment sont entièrement exclues de cette expérience. Les autres immatriculations historiques de validation sont évaluées par groupe sur le pipeline YOLOv8-nano + OpenCV actif + HOG + K-NN.
- La nouvelle partition est figée par annotation manuelle, avant le classement et sans consulter ses prédictions. Elle contient deux images anciennement écartées du calcul global. Cars185 porte deux immatriculations visibles, `ZB064` et `MF9000`, dans un seul crop annoté. Cars295 permet de certifier le bloc principal `8544`, avec des marques secondaires hors du périmètre. Les correspondances de caractères connues avec ces références sont mises en quarantaine dans les sources d’entraînement. Ce petit lot sert à confirmer ou contredire les observations qualitatives. Il n’a pas la couverture nécessaire pour autoriser une activation.

Les mesures avant et après utilisent la même segmentation OpenCV. Une lecture modifiée provient du classifieur ou de sa normalisation des glyphes. Les défauts géométriques restent mesurables indépendamment.

## Différences entre les domaines

| Mesure avant la nouvelle normalisation | Kaggle | Roboflow |
| --- | ---: | ---: |
| Hauteur de glyphe, médiane avant le format 32 × 32 | 15 px | 410,5 px dans l’export étiré |
| Hauteurs aux 10e et 90e percentiles | 8 et 31 px | 242,7 et 487,1 px |
| Largeur de l’encre / hauteur dans le format 32 × 32 | 0,593 | 0,563 |
| Épaisseur indicative du trait / hauteur d’encre | 15,7 % | 10,8 % |
| Contraste après normalisation, écart P90−P10 | 191,9 | 165,9 |
| Gradient médian au bord de l’encre, intensité par pixel | 58,3 | 52,3 |
| Bruit de fond local après normalisation, intensité | 0,00 | 0,44 |
| Polarité claire sur fond sombre, estimée avant normalisation | 329/1 801 (18,3 %) | 31/500 (6,2 %) |

Les statistiques sur le format 32 × 32 sont des médianes des médianes par classe sur les 36 classes communes, pour neutraliser les différences de fréquence. Le contraste brut médian vaut 135 dans les deux échantillons. Le résidu médian par boîte avant normalisation vaut 3 niveaux de gris sur Kaggle et 0 sur le fichier Roboflow exporté. Ce résidu mesure les irrégularités locales après filtre médian. Il ne permet pas d’estimer le bruit à l’acquisition du véhicule Roboflow.

Les crops Kaggle montrent souvent des glyphes plus épais, avec moins d’encre voisine. Les crops Roboflow présentent des formes plus obliques, des traits plus fins et, dans plusieurs exemples, des fragments d’autres signes. Dans le corpus de 9 382 glyphes Roboflow, **5 408 boîtes (57,6 %) recouvrent une autre annotation sur au moins 30 % de leur propre surface**. Le recouvrement des rectangles ne mesure pas la quantité d’encre partagée. Le `0`, le `O`, le `1` et le `B` illustrent ces écarts. Les plus fortes distances cosinus entre centroïdes HOG de même classe sont observées pour `F` (0,170), `L` (0,159), `S` (0,151) et `Z` (0,143). La forme typographique, le cisaillement et le contenu des boîtes peuvent tous y contribuer. Les données disponibles ne permettent pas d’attribuer des noms de polices ou d’isoler causalement leur effet. [Comparaison visuelle par classe](domain_transfer_gallery.html)

## Classement et effet des réglages

| Variante | Glyphes exacts sur la partition interne au train, sur 278 | F1 macro interne | Glyphes manuels exacts sur la validation, sur 140 |
| --- | ---: | ---: | ---: |
| Actif | — | — | 85 |
| Kaggle brut | 194 | 66,6 % | 86 |
| Mélange brut | 196 | 71,2 % | 89 |
| Kaggle harmonisé | 205 | 72,5 % | 85 |
| Mélange harmonisé, ratio 1 | 206 | 72,7 % | 89 |
| Acquisition adaptée, ratio 0,5 | 206 | 72,0 % | 87 |
| Acquisition adaptée, ratio 1 | 203 | 70,2 % | 88 |
| Acquisition adaptée, ratio 2 | 200 | 69,0 % | 85 |
| Acquisition et épaisseur adaptées, ratio 1 | 204 | 71,4 % | 88 |

La normalisation commune seule élève le score interne de 194 à 205 glyphes pour Kaggle. Sur les mêmes exemples Roboflow au ratio 1, la dégradation d’acquisition donne trois bonnes réponses de moins que l’harmonisation seule sur ce lot. L’ajustement des traits en récupère une. Ces comparaisons indiquent que la dégradation testée et l’augmentation du poids Roboflow n’expliquent pas un gain de classement durable. Elles ne permettent pas d’isoler séparément chaque transformation.

Le ratio 0,5 est le meilleur F1 macro parmi les variantes adaptées sur les **44 groupes internes** réservés à la sélection, après entraînement sur **122 groupes**. Le réentraînement final utilise **1 175 glyphes Kaggle** et **595 Roboflow adaptés**, avec **36 classes représentées**. Un groupe de sources Kaggle est retiré par précaution à cause d’une correspondance possible avec les références nouvelles. Aucun glyphe du corpus Roboflow déjà filtré ne correspond aux signatures conservatrices de ces références.

Sur les 140 glyphes manuels, le candidat adapté obtient **62,1 % d’exactitude** et un **F1 macro de 60,1 %**. Le mélange brut obtient **63,6 %** et **57,1 %**, respectivement. Les confusions récurrentes du candidat incluent `0 → 6`, `0 → 7`, `O → 7`, `7 → 2`, `T → 1`, `I → 7` et `M → 7`, avec deux occurrences chacune. La hausse du F1 macro et la baisse du nombre total de glyphes justes par rapport au mélange brut montrent que la redistribution des erreurs entre classes ne suffit pas à améliorer la lecture.

## Pipeline complet et nouveau lot

| Modèle, même segmentation OpenCV | Lectures exactes, 41 vues | Immatriculations avec une vue exacte, sur 21 | CER par caractère |
| --- | ---: | ---: | ---: |
| Actif | 6 | 4 | 54,5 % |
| Mélange brut | 5 | 3 | 54,8 % |
| Mélange harmonisé, ratio 1 | 5 | 3 | 57,9 % |
| Adaptation retenue, ratio 0,5 | 5 | 3 | 56,8 % |

L’écart moyen de CER du candidat par immatriculation est de **+0,8 point** par rapport à l’actif. L’intervalle bootstrap apparié à 95 % va de **−7,4 à +8,5 points**. Les 41 vues excluent explicitement les neuf plaques réservées précédemment.

Sur le nouveau lot, le classement sur les **15 glyphes manuels** passe de **12/15 à 10/15**. La segmentation apparie **11 boîtes sur 15**, pour un F1 géométrique de **61,1 %**, et produit six segments sans correspondance. Ce dernier compte peut inclure des marques situées hors du bloc principal annoté sur Cars295. Aucune des deux sorties complètes ne correspond à la transcription de référence dans les deux pipelines.

- **Cars185.** Sur le crop portant `ZB064` et `MF9000`, la segmentation inclut des caractères latéraux et des marques séparatrices. Le modèle adapté transforme aussi le zéro final de la seconde ligne en `O`.
- **Cars295.** Les quatre chiffres restent lisibles dans `V8544` pour l’actif et `Y8544` pour le candidat. Le premier segment est hors du périmètre de la référence du bloc principal.
- **Cars1.** La lecture `PG011N112` persiste avec les deux modèles. Le `M` scindé et le segment parasite restent des erreurs de segmentation à part entière.
- **Cars159.** Le segment latéral reste présent et le candidat ajoute des confusions sur de vrais caractères. La sortie passe de `1DL7CN5617` à `1DC2CN5612` pour `DL7CN5617`.

Le lot nouvellement annoté apporte une vérification qualitative distincte. Sa taille et le périmètre partiel de Cars295 ne permettent pas d’en déduire un taux de généralisation. Les résultats de classement et de lecture complète ne confirment aucune amélioration susceptible de justifier un changement du pipeline actif.

## Reproduction

```powershell
python -m src.recognition.evaluate_domain_transfer
python -m pytest -q -k 'not real_test_plate'
```

YOLOv8-nano, OpenCV actif, le K-NN sauvegardé et l’interface Streamlit sont inchangés. Les sauvegardes des modèles sont conservées. Aucun moteur EasyOCR ni jeu de test n’a été utilisé. **40 tests réussis et 1 désélectionné.**

[Mesures, confusions et prédictions par image](domain_transfer_evaluation.json) · [Galerie des glyphes et des segmentations](domain_transfer_gallery.html) · [Nouvelle référence manuelle](../../data/characters/manual_reference_domain_transfer.json)
