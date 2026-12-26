# Reconstruction de la segmentation OpenCV

La nouvelle segmentation améliore le F1 géométrique de **79,0 % à 81,4 %** sur les crops YOLO du lot de développement. Sur neuf immatriculations réservées, le F1 passe de **75,6 % à 69,2 %**. Le candidat reste indépendant du pipeline actif.

[Galerie du lot réservé](segmentation_layout_holdout.html) · [Galerie du lot de développement](segmentation_layout_development.html) · [Mesures du lot réservé](segmentation_layout_holdout.json) · [Mesures du lot de développement](segmentation_layout_development.json)

## Fonctionnement du module

- Le crop est prélevé directement dans l’image originale à partir des coordonnées YOLO, avec une marge horizontale de 4,5 % et verticale de 10 %, bornée par l’image. Un quadrilatère de contour cohérent avec la détection permet de corriger la perspective. Deux bords longs et concordants peuvent déclencher une rotation. La transformation est conservée pour replacer chaque glyphe dans l’image source.
- L’image est ramenée à une hauteur de travail allant jusqu’à 128 px en conservant ses proportions. Les petits crops utilisent une interpolation bicubique avec un mélange de gris lissé et de contraste local. Les quatre binarisations sont Otsu, gaussienne adaptative, gaussienne adaptative à fenêtre fine et contraste local. Chacune est essayée dans les deux polarités.
- Les longues règles périphériques et les colonnes latérales fortement saturées sont retirées du masque. La densité d’encre et l’alignement des composantes connexes font émerger des bandes de texte. Le score combine la cohérence des lignes et des glyphes, leur densité et la tonalité dominante de la ligne. Les en-têtes, emblèmes et fixations restent susceptibles de passer quand leur géométrie ressemble à celle d’un caractère.
- La projection verticale sépare les emplacements. Un creux d’encre permet de couper une composante trop large. Des fragments proches et dont la géométrie est compatible sont réunis. Les glyphes sont restitués dans le format 32 × 32 existant. Le score de segmentation est calculé avant le classement et indépendamment de lui.

## Protocole

Les 20 plaques et 140 glyphes du diagnostic manuel servent au développement. Le lot réservé contient **9 autres immatriculations et 60 glyphes**, annotés à la main avant son évaluation. Il contient Cars149, Cars170, Cars220, Cars22, Cars304, Cars407, Cars67, Cars77 et Cars81. Cars251 a été écartée avant l’évaluation, sa référence étant trop sombre pour délimiter les glyphes avec suffisamment de sûreté. Les deux lots proviennent de la validation et sont disjoints par immatriculation. Le code du candidat a été figé avant la première exécution sur le lot réservé.

Les deux méthodes reçoivent les mêmes coordonnées YOLO. Le scénario avec les coordonnées de référence contrôle l’influence du cadrage. Les boîtes de caractères sont projetées dans l’image originale avant l’appariement univoque avec les annotations. Un appariement exige une IoU ≥ 0,50. Le F1 et les taux de précision et de rappel sont calculés sur tous les glyphes du lot. Une disposition exacte exige que tous les glyphes s’apparient un à un, dans l’ordre de lecture et sans segment supplémentaire. Les cas YOLO couvrent les 18/20 détections appariées du développement et les 9/9 détections du lot réservé.

## Résultats géométriques

| Lot et cadrage | Glyphes appariés actif → candidat | Précision actif → candidat | Rappel actif → candidat | F1 actif → candidat | Dispositions exactes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Développement, référence | 93 → 108 / 140 | 66,4 → 74,5 % | 66,4 → 77,1 % | 66,4 → 75,8 % | 3 → 6 / 20 |
| Développement, YOLO | 98 → 107 / 124 | 79,0 → 77,0 % | 79,0 → 86,3 % | 79,0 → 81,4 % | 4 → 10 / 18 |
| Réservé, référence | 43 → 34 / 60 | 59,7 → 44,7 % | 71,7 → 56,7 % | 65,2 → 50,0 % | 3 → 1 / 9 |
| Réservé, YOLO | 48 → 46 / 60 | 71,6 → 63,0 % | 80,0 → 76,7 % | 75,6 → 69,2 % | 3 → 2 / 9 |

| Lot et cadrage | Glyphes scindés | Segments fusionnés | Glyphes sans segment associé | Segments parasites |
| --- | ---: | ---: | ---: | ---: |
| Développement, référence | 20 → 9 | 16 → 9 | 19 → 12 | 15 → 15 |
| Développement, YOLO | 9 → 10 | 8 → 4 | 10 → 5 | 10 → 14 |
| Réservé, référence | 1 → 15 | 1 → 3 | 8 → 4 | 20 → 7 |
| Réservé, YOLO | 3 → 11 | 1 → 5 | 4 → 1 | 9 → 8 |

Les catégories de défaut sont diagnostiquées avec des liens de recouvrement plus permissifs que l’IoU de validation, à partir de 17 % du glyphe et 20 % du segment. Plusieurs défauts peuvent se recouper sur un cas. Une baisse des glyphes sans segment associé peut donc s’accompagner d’une hausse des scissions et d’une baisse du F1.

### Comparaison des binarisations

F1 des hypothèses appliquées systématiquement avec des glyphes sombres sur fond clair, sur les coordonnées YOLO.

| Hypothèse | Développement | Réservé |
| --- | ---: | ---: |
| Otsu | 74,8 % | 53,7 % |
| Gaussien adaptatif | 80,5 % | 73,3 % |
| Gaussien adaptatif fin | 83,3 % | 70,8 % |
| Contraste local | 80,8 % | 71,9 % |
| Sélection automatique avec les deux polarités | 81,4 % | 69,2 % |

Les huit hypothèses sont détaillées dans les JSON. La polarité claire sur fond sombre permet notamment d’isoler les sept glyphes de Cars19 sur le crop YOLO. Elle reste parfois choisie à tort. Sur Cars192, le score automatique privilégie une hypothèse qui produit 11 segments pour cinq caractères. Quatre hypothèses à polarité sombre retrouvent les cinq boîtes de référence mais conservent chacune un segment supplémentaire. Sur les coordonnées YOLO du lot réservé, même la meilleure méthode fixe observée a posteriori reste sous le pipeline actif. Ces chiffres n’ont pas servi à modifier la sélection.

## Échecs et décision

- **Cars1 et Cars159, développement.** Sur Cars1, le `M` passe de deux fragments à une boîte et les sept glyphes sont appariés, avec un parasite restant. Sur Cars159, la marge et le filtrage latéral donnent neuf glyphes et neuf appariements. Le segment issu de la bande rouge disparaît.
- **Cars170, réservé.** Le bandeau sombre et coloré perturbe le cadrage et la sélection du masque après rotation. La référence `983` donne trois appariements dans le pipeline actif et zéro dans le candidat sur les coordonnées YOLO.
- **Cars77, réservé.** Le redressement en perspective redresse le contour de plaque, mais des fragments et des fusions subsistent dans la ligne. Le score passe de dix à sept glyphes appariés.
- **Cars67, réservé.** Le candidat passe de quatre à sept appariements en retrouvant une plus grande partie de la ligne, avec 13 boîtes émises pour dix caractères. La projection et la fusion des fragments restent trop permissives dans ce cas.
- **Cars304, réservé.** La nouvelle segmentation est exacte sur le cadrage YOLO et segmente seulement trois glyphes à IoU suffisante sur le cadrage de référence. Le passage d’un crop à l’autre modifie l’hypothèse choisie, du contraste local à Otsu. La stabilité au recadrage reste insuffisante.

Sur les crops YOLO réservés, la médiane CPU mesurée pour le recadrage et la segmentation passe d’environ **6,6 ms à 59,9 ms** dans ces exécutions, détection exclue. Le lot réservé est suffisamment distinct pour vérifier le transfert sur ces neuf plaques, avec une couverture limitée des formats et des conditions. La baisse observée, les erreurs de découpe restantes et le coût supplémentaire ne justifient pas une activation. La suite du travail devrait rendre la sélection du masque, le redressement et la fusion de fragments plus stables avant d’évaluer une autre version sur de nouvelles immatriculations.

## Reproduction

```powershell
python -m src.segmentation.evaluate_layout development
python -m src.segmentation.evaluate_layout holdout
python -m pytest -q -k 'not real_test_plate'
```

Version figée de `src/segmentation/layout_segmenter.py`, SHA-256 `2D8024BF07EE4321C58D23C38936F657214D1F8472475254C6EF186A7C3C896D`. Les 40 tests existants hors jeu de test ont réussi. Un contrôle synthétique a vérifié une ligne de six glyphes, deux lignes de quatre glyphes, le bornage du crop et l’aller-retour des coordonnées. Les empreintes de YOLOv8-nano, K-NN et de la configuration active ont été vérifiées. Aucun classifieur n’a été réentraîné et l’interface est inchangée. L’évaluation n’utilise ni prédiction K-NN, ni EasyOCR, ni image du jeu de test.
