# PlateVision AI · Reconnaissance de plaques sans découpe des glyphes

**PaddleOCR est le candidat retenu pour la suite.** Sur les 18 immatriculations distinctes du lot de confirmation, il en lit 9 exactement sur au moins une vue, contre 2 pour HOG + K-NN et 1 pour EasyOCR. Le pipeline Streamlit actif est conservé.

## Pipeline et protocole

Le module expérimental conserve le même YOLOv8-nano et applique ses coordonnées dans l’image originale. Il prépare deux vues à partir du même crop. La première conserve l’image et ses proportions, avec un agrandissement si nécessaire. La seconde peut redresser le cadre à partir des bords, enlever une bande fortement saturée, renforcer légèrement le contraste local et séparer deux lignes si un creux horizontal est net. Chaque moteur lit des séquences complètes. Aucun moteur ne dépend des boîtes individuelles de caractères.

PaddleOCR utilise le graphe officiel `en_PP-OCRv5_mobile_rec` au format ONNX, avec prétraitement BGR et décodage CTC du dictionnaire fourni. EasyOCR utilise son modèle anglais `english_g2` existant, en mode reconnaissance uniquement. Les deux moteurs tournent sur CPU. [Export officiel PaddleOCR](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx/tree/3fafbc3) · [Documentation PaddleOCR](https://www.paddleocr.ai/latest/en/version3.x/module_usage/text_recognition.html) · [EasyOCR](https://github.com/JaidedAI/EasyOCR)

Les chiffres portent sur 50 vues lisibles de 30 immatriculations de la validation Kaggle. Les **21 vues de 12 immatriculations** du lot de calibration fixent la vue principale et le seuil de rejet. Les **29 vues de 18 autres immatriculations** servent à comparer les moteurs. Les vues d’une même plaque restent ensemble, y compris les neuf immatriculations déjà réservées lors des audits précédents. YOLO récupère **47 des 50** crops de référence. Les trois absences sont comptées comme des lectures vides. Cars2 est traité séparément faute de vérité terrain certifiée. Le score compare les chaînes alphanumériques normalisées, en majuscules et sans ponctuation.

## Reconnaissance avant rejet

| Pipeline / vue principale choisie en calibration | Exactes sur les 50 vues | CER sur les 50 vues | Exactes en confirmation, sur 29 vues | CER en confirmation | Immatriculations exactes au moins une fois en confirmation, sur 18 |
| --- | ---: | ---: | ---: | ---: | ---: |
| HOG + K-NN actif | 6 | 58,8 % | 4 | 55,8 % | 2 |
| EasyOCR, crop agrandi | 7 | 45,2 % | 5 | 44,7 % | 1 |
| PaddleOCR, crop agrandi | 29 | 16,5 % | 16 | 22,6 % | 9 |

En confirmation, HOG + K-NN commet 63 substitutions, 25 suppressions et 23 insertions. EasyOCR en commet 41, 41 et 7. PaddleOCR en commet 9, 34 et 2. Les omissions dominent les erreurs de PaddleOCR. En moyenne par immatriculation, son CER est de **26,3 %**, contre **71,4 %** pour HOG + K-NN. L’intervalle bootstrap apparié à 95 % de l’écart est de **−68,5 à −21,1 points** sur ce lot.

La vue OpenCV principale, mesurée séparément, donne **19/29** lectures exactes et **19,6 %** de CER avec PaddleOCR en confirmation. Pendant la calibration, elle avait produit **11/21** lectures exactes et **22,9 %** de CER, contre **13/21** et **8,5 %** sur le crop agrandi. La vue principale reste donc celle fixée en calibration. La variante OpenCV récupère `15LK10898` sur Cars167, mais un faux découpage en deux lignes incorpore l’en-tête de Cars19. Elle sert de contrôle de stabilité dans la règle d’incertitude.

## Lectures incertaines et exemples

Une lecture est proposée si les deux vues donnent la même chaîne, si sa longueur est plausible, si YOLO atteint 0,40 et si le score de la vue principale dépasse le seuil fixé en calibration. Une lecture à vérifier conserve sa prédiction brute et les motifs de rejet. Les scores ne sont pas des probabilités d’exactitude calibrées.

Avec le seuil PaddleOCR à **0,90**, **14 des 29** vues de confirmation sont proposées et **13 de ces 14** sont exactes. Les **15 autres** demandent une vérification. Sur l’ensemble des 50 vues, **24** sont proposées et **23** sont exactes. Le filtre laisse passer Cars220 où `PG55585` devient `P055585`, avec le même résultat sur les deux vues. Aucun seuil EasyOCR essayé en calibration n’a satisfait à la fois le minimum de quatre lectures proposées et 90 % d’exactitude parmi elles.

| Image | Référence | HOG + K-NN | EasyOCR | PaddleOCR | Décision PaddleOCR |
| --- | --- | --- | --- | --- | --- |
| Cars1 | `PGMN112` | `PG011N112` | `PGONN12` | `PGMN112` | Proposée |
| Cars2 | Incertaine | `PBBBNDP1` | `PRESLF` | `PREANUP` | À vérifier. La vue OpenCV lit `REANUP` |
| Cars159 | `DL7CN5617` | `1DL7CN5617` | `DLZCN56171` | `DL7CN5617` | Proposée |
| Cars251 | `H982FKL` | `H18B2F11L` | `HPAY` | `H982FKL` | Proposée |
| Cars67 | `MH14BN7077` | `1NM32CDEP6` | `MKJABN7077` | `MH14BN7077` | Proposée |
| Cars77 | `HR26CU6799` | `HR26C06739` | `IR26CU6799` | `HR26CU6799` | Proposée |
| Cars81 | `ROY9` | `11MV81` | `LROO` | `ROY9` | À vérifier. Score insuffisant |

Sur Cars2, YOLO rapporte **72,87 %** pour le crop de **41 × 22 px**. Le résultat est qualitatif. Les plaques sombres, les en-têtes qui ressemblent à une deuxième ligne, le flou, les courtes chaînes et les confusions `G/0` ou `1/I` restent des sources d’erreur. 

[Galerie de validation et crops OpenCV](plate_ocr_gallery.html) · [Mesures et prédictions détaillées](plate_ocr_evaluation.json)

## Temps CPU

Mesure répétée sans exécution de pytest ni autre inférence lancée en parallèle, sur deux threads pour les réseaux. Les modèles sont chargés et préchauffés. Le temps en bout de chaîne comprend la détection et le recadrage. Il exclut la lecture du fichier depuis le disque. Pour les deux OCR, la règle d’incertitude utilise les deux vues.

| Pipeline | Une vue sur crop, médiane | Deux vues sur crop, médiane | Bout de chaîne, médiane / P95 |
| --- | ---: | ---: | ---: |
| HOG + K-NN | 33,5 ms, segmentation comprise | — | 112,3 / 155,7 ms |
| EasyOCR | 89,0 ms | 197,4 ms | 276,7 / 475,1 ms |
| PaddleOCR | 42,3 ms | 118,4 ms | 190,8 / 298,7 ms |

La détection seule a une médiane de 81,1 ms. Les temps d’initialisation mesurés séparément sont de 499,4 ms pour EasyOCR et 663,4 ms pour PaddleOCR. Les temps par crop portent sur les 47 détections appariées. Le calcul de bout de chaîne porte sur les 50 vues.

## Reproduction et suite

```powershell
python -m pip install -r requirements-ocr.txt
python -m src.recognition.evaluate_plate_ocr
python -m src.recognition.evaluate_plate_ocr --image data/raw/images/Cars1.png
python -m pytest -q -k 'not real_test_plate'
```

Les fichiers `inference.onnx` et `inference.yml` proviennent de la révision `3fafbc3` du dépôt officiel et sont stockés dans `models/ocr/en_PP-OCRv5_mobile_rec_onnx/`. Les poids YOLOv8-nano et K-NN, les datasets, la configuration active et l’interface sont inchangés. L’évaluation ne lit aucune image du jeu de test. **44 tests réussis et 1 désélectionné.**

Une reconnaissance CRNN + CTC spécialisée reste une piste si la proportion de lectures à vérifier est trop élevée. Elle demanderait des crops associés à des transcriptions complètes, avec un regroupement par immatriculation, des exemples authentiques de petites plaques et des lignes multiples, puis une nouvelle confirmation indépendante. Aucun CRNN spécialisé n’a été entraîné dans cette phase.
