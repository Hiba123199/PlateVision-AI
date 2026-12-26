# Diagnostic de reconnaissance de PlateVision AI

Sur 20 plaques lisibles de validation, le pipeline actif reconnaît exactement **4 plaques sur 20**. Avec des caractères découpés manuellement dans les plaques de référence, le même HOG et le même K-NN donnent **85 caractères justes sur 140** et **5 plaques exactes sur 20**. Le choix des segments dégrade la lecture, et une segmentation manuelle laisse subsister des erreurs de classement importantes.

[Galerie des preuves visuelles](manual_recognition_audit.html) · [Référence manuelle et vues HOG](manual_reference_20_crops.zip) · [Mesures détaillées](manual_recognition_audit.json)

## Méthode et mesures par étape

Le corpus comprend 20 immatriculations distinctes sélectionnées pour leur lisibilité et la diversité des formats, des contrastes, de la résolution et de l’inclinaison. Les 140 caractères ont été transcrits et délimités à la main. Sur trois plaques inclinées ou stylisées, les polygones isolent les caractères voisins. Les coordonnées sont reportées sur les images à partir de l’agrandissement d’annotation. Les découpes conservent les défauts de prise de vue et passent dans la normalisation OpenCV à 32 × 32 utilisée par le système actif.

Le taux d’erreur caractère (CER) compte les substitutions, suppressions et insertions nécessaires pour retrouver la transcription. La lecture exacte exige tous les caractères dans le bon ordre. Les deux lectures sur crop YOLO comptent une chaîne vide lorsqu’aucune détection n’est appariée. Un appariement demande une IoU d’au moins 0,50 avec la boîte de référence.

| Crop et segmentation | Plaques exactes, sur 20 | S / D / I, sur 140 caractères | CER, sur 20 plaques | Plaques exactes, sur 18 appariées | CER, sur 18 appariées |
| --- | ---: | ---: | ---: | ---: | ---: |
| Référence, découpes manuelles | 5 | 55 / 0 / 0 | 39,29 % | 5 | 32,26 % |
| Référence, segmentation OpenCV | 2 | 68 / 14 / 14 | 68,57 % | 2 | 63,71 % |
| YOLO, découpes manuelles reportées | 4 | 47 / 16 / 0 | 45,00 % | 4 | 37,90 % |
| YOLO, segmentation OpenCV active | 4 | 40 / 27 / 11 | 55,71 % | 4 | 50,00 % |

- **Détection et cadrage.** YOLO apparie 18 plaques sur 20. Cars114 n’a aucune détection appariée et la meilleure IoU de Cars45 est de 0,335. Les deux absences d’appariement représentent 16 suppressions en bout de chaîne. Sur les 18 plaques appariées, avec les découpes manuelles reportées et la polarité tenue fixe, le passage du crop de référence au crop YOLO fait passer le nombre d’erreurs de 40 à 47 sur 124 caractères. Ce delta inclut l’effet du rééchantillonnage du crop.
- **Segmentation.** Sur les mêmes crops YOLO, le passage des découpes manuelles aux segments OpenCV fait passer le total de 47 à 62 erreurs d’édition sur 124 caractères, soit **15 erreurs nettes supplémentaires** et **12,10 points** de CER. Quelques lectures s’améliorent avec les boîtes automatiques et d’autres se dégradent. La lecture exacte reste à 4/18 pour les deux méthodes. Sur les crops de référence appariés, le passage aux boîtes OpenCV ajoute 39 erreurs. Une modification du cadrage peut changer le masque et le seuillage retenus, comme dans Cars192 et Cars340. Ces écarts décrivent les comparaisons à entrée contrôlée et dépendent du cadrage.
- **Classement.** Sur les 140 glyphes manuels, le K-NN en confond 55. Il peut produire **33 classes sur 36**. Il manque `O`, `Q` et `Z`, qui représentent 5 glyphes sur cette référence. Les classes disponibles donnent **85/135 (62,96 %)**. Le vote maximal est de 100 % pour 22 prédictions erronées, dont le `Q` de Cars107 classé `6`. Les votes sont des scores du modèle.

## Ce que montrent les contours et les images

| État du caractère de référence | OpenCV sur crop de référence | OpenCV sur crop YOLO |
| --- | ---: | ---: |
| Boîte unique bien recouverte, prédiction juste | 52 | 68 |
| Boîte unique bien recouverte, prédiction fausse | 25 | 20 |
| Scindé entre plusieurs segments | 22 | 11 |
| Fusionné avec au moins un voisin | 11 | 10 |
| Correspondance avec faible recouvrement | 11 | 5 |
| Sans segment correspondant | 19 | 9 |
| Hors cadre du crop | 0 | 1 |
| Sans détection appariée | 0 | 16 |
| **Segments parasites sans caractère correspondant** | **15** | **10** |

Les appariements sont géométriques. Un lien requiert un recouvrement d’au moins 17 % de la boîte manuelle et 20 % de la boîte automatique. Une boîte unique est considérée comme bien recouverte à partir d’une IoU de 0,50. Les catégories sont exclusives pour les 140 glyphes, et le nombre de segments parasites est compté séparément. L’audit ne constate aucune inversion parmi les correspondances uniques bien recouvertes. Une erreur d’édition et un défaut géométrique sont deux mesures distinctes.

- **Cars1, `PGMN112`.** Les découpes manuelles sur la référence donnent `PGMN112`. Sur le crop YOLO, OpenCV produit `PG011N112` avec un contour parasite classé `0` et deux morceaux du `M` classés `1`.
- **Cars159, `DL7CN5617`.** Les neuf caractères sont correctement reconnus sur le crop YOLO. Une composante de la bande rouge latérale, classée `1`, suffit à invalider la chaîne `1DL7CN5617`.
- **Cars192, `E4GLE`.** Le crop de référence donne `E216115` avec OpenCV et `E4GLE` sur les découpes manuelles. Sur le crop YOLO, OpenCV donne aussi `E4GLE`. Sur la référence, la polarité sélectionnée est inversée et deux segments sont parasites.
- **Cars2, inspection qualitative.** La prédiction `PBBBNDP1` est reproduite, avec **72,87 %** de confiance YOLO et un crop de **41 × 22 px**. La quatrième boîte recouvre l’emblème triangulaire et le K-NN la lit comme `B`. Le dernier segment étroit en bord de plaque est lu comme `1`. L’image ne permet pas de certifier une transcription complète, donc Cars2 est présenté dans la galerie hors du corpus chiffré.

## Contrôles du prétraitement

- **Résolution.** Les crops de référence vont de 51 à 486 px de large et de 17 à 240 px de haut. OpenCV les ramène à 96 px de haut en conservant leur rapport largeur/hauteur. Sur les 17 plaques initialement hautes d’au moins 30 px, une réduction contrôlée à 18 px avant la normalisation fait passer le score des mêmes glyphes manuels de **66/119 (55,46 %)** à **48/119 (40,34 %)**. Le contrôle isole une perte de résolution dans ce sous-ensemble. Cars340, lisible avec le bon cadrage malgré ses 17 px de haut, montre la variabilité d’un cas à l’autre.
- **Polarité.** OpenCV choisit la polarité opposée à la référence manuelle sur trois crops de référence. Appliquée aux 16 mêmes découpes, la polarité sélectionnée automatiquement fait passer le K-NN de **16/16 à 10/16**. L’inversion change la relation entre l’encre, le fond et le remplissage blanc du carré normalisé.
- **Seuillage.** Sur les vingt crops de référence, huit masques choisis utilisent Otsu, sept le seuil adaptatif fin et cinq le seuil adaptatif standard. Les masques servent à former les boîtes. Les pixels des caractères sont prélevés dans le gris de la plaque, puis normalisés en contraste. Le profil actif efface environ 16 % de la hauteur à chaque bord horizontal dans son masque primaire et sa note de sélection valorise les séries de 3 à 10 boîtes de hauteur régulière. Ce calcul peut favoriser des morceaux et des éléments décoratifs de hauteur voisine des lettres. L’audit repère ces défauts par recouvrement, sans isoler le nombre imputable à chaque opération morphologique.
- **Proportions et HOG.** Les rapports largeur/hauteur des boîtes manuelles, reportés à l’échelle native, vont de **0,26 à 1,93**, avec une médiane de **0,59**. La mise en carré conserve ces proportions par remplissage. HOG utilise le même extracteur pour l’entraînement et l’inférence, avec les paramètres chargés du modèle actif lors de l’audit. Les 140 vecteurs de **324** composantes sont finis et non nuls, chacun avec 114 à 302 composantes non nulles. La galerie affiche les gradients de chaque glyphe manuel. Ces contrôles écartent un descripteur vide ou numériquement invalide dans cet échantillon. Ils ne mesurent pas l’adéquation entre la diversité des glyphes d’entraînement et celle des plaques.

## Reconstruction proposée de la segmentation

1. **Redresser et localiser les lignes.** Estimer la perspective du crop avec OpenCV lorsque les bords sont visibles, conserver une marge et localiser une ou deux lignes de texte par densité des composantes. Écarter bandes, cadre et en-têtes en utilisant leur position, leur continuité et leur couleur lorsqu’elle est informative.
2. **Construire plusieurs découpes par ligne.** Produire des hypothèses depuis les composantes connexes de masques à différentes polarités et projections. Utiliser la ligne de base, la hauteur et l’espacement locaux pour fusionner les fragments d’un glyphe ou couper des glyphes collés. Comparer les découpes sur toute la ligne pour disqualifier les fragments, la ponctuation et les symboles isolés.
3. **Mesurer et restituer l’incertitude.** Combiner la cohérence géométrique de la ligne et les distances HOG aux voisins K-NN. Prévoir un résultat partiel lorsque deux découpes se valent ou qu’un segment ressemble à un parasite. Garder le détail des boîtes pour attribuer chaque erreur.
4. **Valider avant activation.** Mesurer les scissions, fusions, omissions, parasites et lectures exactes sur d’autres plaques réelles annotées à la main, regroupées par immatriculation. Conserver le score K-NN sur les découpes manuelles comme contrôle du classement. Les **55 erreurs sur 140 glyphes isolés** montrent que l’étape de classement resterait à traiter après la segmentation.

L’échantillon a été choisi pour être lisible et diversifié. Les résultats décrivent ces 20 plaques et ne constituent pas une estimation globale. Les mesures utilisent exclusivement la validation. Aucun entraînement, réglage, changement de modèle ou modification de l’interface n’a été effectué, et EasyOCR n’a pas été utilisé.

Pour reproduire l’audit depuis la racine du projet, exécuter `python -m src.recognition.run_manual_audit`. Les annotations se trouvent dans `data/characters/manual_reference_20.json`. La commande régénère la galerie HTML, le JSON de mesures et l’archive. La suite hors test d’intégration sur image du jeu de test donne **40 tests réussis, 1 désélectionné**.
