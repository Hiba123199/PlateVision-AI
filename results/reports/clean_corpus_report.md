# Assainissement du corpus de caractères de PlateVision AI

Le corpus final contient **2 413 glyphes des 36 classes**, avec 1 009 exemples Kaggle et 1 404 Roboflow. Le nettoyage améliore légèrement le classement sur les 140 découpes manuelles et réduit les erreurs partielles en bout de chaîne, avec une lecture complète exacte de moins. **Le candidat n’a pas été activé.**

## Protocole

Les 9 382 entrées du corpus Roboflow sont auditées à partir de leurs boîtes et fichiers source dans l’export d’entraînement. Pour chaque annotation, le contrôle essaie Otsu et un seuillage adaptatif dans les deux polarités. Il cherche une composante dont le centre et la hauteur correspondent à la boîte, puis vérifie le contraste, la proportion, les bords et le recouvrement avec le centre des annotations voisines.

Une découpe récupérée conserve le trait en gris et un pixel d’anticrénelage autour de la composante isolée. Le reste est uniformisé sur fond blanc. La géométrie de l’annotation source et la boîte de la composante avant la mise en carré restent traçables. Les crops sans composante plausible, coupés au bord, fusionnés ou trop ambigus sont écartés. Le contrôle de qualité est conservateur et peut aussi rejeter des formes valides, par exemple un glyphe au pochoir constitué de plusieurs parties.

Les conflits de labels sur des crops identiques et les forts désaccords HOG entre sources distinctes sont mis en quarantaine. Une incohérence du label et une ambiguïté de forme ne sont pas équivalentes. Ces alertes entraînent une exclusion, sans réétiquetage automatique. Les découpes Kaggle sont dédoublonnées puis filtrées sur le support d’encre. Le corpus final plafonne chaque classe à 72 glyphes uniques et combine des découpes réelles Kaggle avec les crops Roboflow retenus. Aucun nouvel exemple synthétique n’est ajouté.

[Registre de contrôle des 9 382 glyphes Roboflow](clean_roboflow_glyph_audit.csv) · [Galerie des exemples d’entraînement par classe](clean_glyph_gallery.html)

Le candidat HOG + K-NN est entraîné une fois avec les mêmes descripteurs et paramètres que le modèle actif. Le classement est mesuré d’abord sur les découpes manuelles. La lecture complète est ensuite mesurée sur les images Kaggle avec les mêmes détections et la même segmentation. Les neuf plaques réservées antérieurement sont exclues de cette expérience.

## Bilan de l’audit

| Décision Roboflow | Glyphes |
| --- | ---: |
| Composante acceptable sans contamination apparente | 3 063 |
| Découpe récupérée par isolation | 780 |
| Fusion ou intrusion chez un voisin | 3 750 |
| Glyphe touchant le bord de l’image | 842 |
| Plusieurs composantes en concurrence | 529 |
| Support partiel, illisible ou introuvable | 201 |
| Contraste insuffisant | 204 |
| Forte incohérence du label selon les voisins HOG | 13 |
| **Total** | **9 382** |

Les 13 alertes Roboflow se répartissent entre huit crops initialement conservés et cinq récupérés. Huit autres alertes concernent des glyphes Kaggle. Un glyphe Kaggle est exclu à cause d’un rapprochement possible avec une référence de validation. Les 3 843 glyphes Roboflow admissibles restent traçables dans le registre. L’échantillonnage final retient 1 404 d’entre eux, dont **122 découpes récupérées**. Les effectifs vont de **31 à 72 glyphes par classe**. Les plus petits sont `W` (31), `Q` (35), `I` (43) et `Y` (47). Les 36 classes, dont `O`, `Q` et `Z`, restent représentées.

La vérification visuelle en contexte confirme au moins **quatre étiquettes erronées** parmi les alertes. La boîte de `9/0031.png` contient un `6`, celles de `7/0177.png` et `7/0400.png` contiennent chacune un `2`, et celle de `2/0336.png` contient un `E`. Elle montre aussi un faux signal sur `5/0005.png`, où le `5` est visible dans l’image d’origine et la quarantaine reste conservatrice. Les images signalées restent exclues du candidat. [Alertes dans les images de plaque, du label annoté au label suggéré](clean_label_disagreements.png)

La galerie présente les 2 413 glyphes sélectionnés et un échantillon des rejets par classe. La vérification visuelle sur les images sources montre notamment que certains `O` ouverts ont cette forme avant le recadrage. Les considérer tous comme des coupures aurait éliminé une variante typographique réelle. La galerie et les règles automatiques ne remplacent pas une transcription indépendante par un second annotateur sur chaque exemple.

## Classement HOG + K-NN

| Validation sur des découpes | K-NN actif | K-NN sur le corpus nettoyé |
| --- | ---: | ---: |
| Découpes manuelles de l’audit, exactitude | 85/140 (60,7 %) | 86/140 (61,4 %) |
| Découpes manuelles de l’audit, F1 macro | 53,7 % | 59,3 % |
| Glyphes de validation Kaggle préexistants | 162/176 (92,0 %) | 144/176 (81,8 %) |
| Deux images du diagnostic complémentaire déjà publié | 12/15 (80,0 %) | 12/15 (80,0 %) |

Les confusions les plus fréquentes après nettoyage comprennent `0 → O`, `8 → B`, `2 → E`, `U → D`, `O → D` et `0 → 7`, deux occurrences chacune sur les 140 glyphes. La couverture élargie donne au K-NN davantage d’étiquettes possibles. La distinction reste difficile quand les signatures HOG sont voisines.

## Reconnaissance complète et segmentation

| Mesure en bout de chaîne sur 41 vues de 21 immatriculations | K-NN actif | K-NN sur le corpus nettoyé |
| --- | ---: | ---: |
| Vues exactes | 6/41 | 5/41 |
| Immatriculations avec au moins une vue exacte | 4/21 | 3/21 |
| Taux d’erreur caractère | 54,5 % | 51,7 % |
| Taux d’erreur caractère moyen par immatriculation | 56,3 % | 51,7 % |
| Chaînes avec trop de caractères / trop peu | 20 / 10 | 20 / 10 |

L’écart moyen apparié de CER par immatriculation est de **−4,6 points**, avec un intervalle bootstrap à 95 % de **−13,0 à +2,6 points**. La baisse des erreurs partielles ne s’accompagne pas d’un gain de lecture exacte sur des immatriculations distinctes.

- **Cars1.** Les deux K-NN lisent toujours `PG011N112` pour `PGMN112`. Le `M` reste scindé et la chaîne contient un parasite.
- **Cars159.** Le premier `1` est un segment parasite dans les deux lectures. Avec le nouveau K-NN, une confusion supplémentaire produit `1DL7CN56H7` pour `DL7CN5617`.
- **Cars392.** Avec la segmentation identique, la lecture passe de `17V664B` à `DZVBG49` pour `DZVG49`. Plusieurs prédictions s’améliorent, puis une insertion suffit à faire échouer la lecture exacte.
- **Contrôle géométrique sur les deux images du diagnostic complémentaire.** OpenCV apparie **11 boîtes sur 15 à IoU ≥ 0,50** et produit six segments sans correspondance avec les glyphes annotés. Cars295 ne couvre que son bloc principal de chiffres. Certains segments supplémentaires peuvent correspondre à des marques situées hors de ce périmètre. [Galerie de segmentation](clean_corpus_segmentation.html)

## Décision

Les évaluations de reconnaissance portent sur des références historiques. Elles ne constituent pas une nouvelle confirmation. Je n’ai pas identifié de lot supplémentaire d’immatriculations indépendantes, lisibles et vérifiables dans les données hors test disponibles. Le candidat reste expérimental, avec un classement mitigé et une baisse des lectures complètes. L’archive fournit des exemples contrôlables et les identifiants nécessaires à une future révision.

YOLOv8-nano, OpenCV, le modèle K-NN actif et l’interface Streamlit sont inchangés. Aucun moteur EasyOCR ni jeu de test n’a été utilisé. **40 tests réussis et 1 désélectionné**.

```powershell
python -m src.recognition.evaluate_clean_corpus
python -m pytest -q -k 'not real_test_plate'
```

[Corpus nettoyé et provenance](../../data/characters/clean_joint_training_crops.zip) · [Mesures et prédictions par image](clean_corpus_evaluation.json)
