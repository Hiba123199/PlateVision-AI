# PlateVision AI · Évaluation finale sur le jeu de test

**PaddleOCR est le meilleur des trois moteurs évalués.** Il lit exactement **35 des 67 plaques lisibles** et obtient un **CER de 22,18 %**. Sur les 28 lectures acceptées et vérifiables, **24 sont exactes**. Le filtre accepte également une lecture sur une fausse détection.

## Protocole et configuration figée

Le manifeste d’empreintes SHA-256 a été écrit avant l’ouverture des annotations de test. L’évaluation relit la configuration et vérifie ces empreintes avant et après l’inférence. Les poids, les paramètres et l’interface Streamlit sont conservés. Le script n’entraîne aucun modèle et ne calibre aucun seuil. [Manifeste de gel](freeze.json)

Les trois moteurs partagent YOLOv8-nano, un recadrage dans l’image originale et le même appariement des boîtes. Le détecteur utilise un seuil de confiance de 0,28 et un seuil NMS de 0,45. Une détection est associée à une seule plaque à partir de 0,50 d’IoU. L’AP Ultralytics est mesurée séparément sur les images préparées du même lot, par balayage du score de confiance. Ses résultats ne déterminent aucune lecture OCR.

- **PaddleOCR** utilise l’export officiel anglais `en_PP-OCRv5_mobile_rec`, révision `3fafbc3`, en ONNX sur CPU. Il lit des séquences avec décodage CTC, sur un crop agrandi et une vue OpenCV. Le filtre actif exige une chaîne de 3 à 12 caractères, la concordance des deux vues, un score OCR de 0,90 sur la vue principale et une confiance YOLO de 0,40. [Poids officiels](https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx/tree/3fafbc3)
- **EasyOCR 1.7.2** utilise `english_g2`, les mêmes deux vues et le décodage glouton. La comparaison garde la politique figée de l’application. En calibration, aucun seuil n’a autorisé des acceptations fiables à la couverture minimale prévue. Le seuil de publication du mode comparatif est donc de 1,01. Les prédictions brutes restent évaluables.
- **HOG + K-NN** utilise le fichier historique Joblib et le filtre OpenCV actif. Chaque caractère segmenté est représenté par 324 composantes HOG. Le K-NN utilise trois voisins, la distance Manhattan, une pondération par distance et une standardisation. Il couvre 33 classes et reste expérimental. Le mode n’a pas de règle de publication automatique.

Le benchmark tourne sur Windows et CPU Intel, avec Python 3.11.1, Ultralytics 8.4.235, PyTorch 2.13.0, ONNX Runtime 1.28.0, OpenCV 5.0.0.93 et scikit-learn 1.8.0. Les réseaux PyTorch utilisent la configuration CPU du projet à quatre threads et PaddleOCR utilise deux threads ONNX. OpenCV utilise un thread pour le benchmark. Les modèles sont chargés et préchauffés sur deux images de validation. Les temps par image comprennent la détection, le recadrage, le prétraitement et la lecture. Les durées par moteur additionnent ses propres étapes à la détection partagée. La lecture disque, le chargement des modèles et le rendu de Streamlit sont exclus.

## Données et expérimentations

| Source | Utilisation |
| --- | --- |
| Kaggle Car License Plate Detection | 433 images au total, réparties en 303 d’entraînement, 65 de validation et 65 de test. Les détections sont évaluées sur toutes les boîtes de test. La reconnaissance est évaluée sur les références manuelles lisibles, en exigeant la chaîne alphanumérique normalisée complète. |
| Roboflow License Plate Characters v6 | Annotations par caractère utilisées lors des expériences HOG + K-NN et de l’étude de segmentation. L’export d’entraînement et de validation inspecté totalisait 11 302 images. Les poids PaddleOCR actifs n’ont pas été réentraînés avec ces données. |
| Photos externes | Vérifications de l’intégration Streamlit et de la variante de fiabilité avant ce gel. Elles ne sont pas comptées dans les résultats finaux Kaggle. |

Les partitions, les images et les annotations déjà établies ont été conservées. Les empreintes binaires du train et du test Kaggle ne se recouvrent pas. Cela ne permet pas d’établir le contenu du corpus de préentraînement du moteur PaddleOCR. [Dataset Kaggle](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection) · [Export Roboflow](https://universe.roboflow.com/cardetection-avras/license-plate-characters-rkzpx) · [Contrôle externe des variantes PaddleOCR](../reports/paddle_reliability_report.md)

Les essais antérieurs ont couvert le filtrage des contours, la segmentation par lignes, le rééquilibrage des données, la synthèse de plaques, un comparatif SVM, l’intégration Roboflow et le nettoyage de glyphes. Sur l’audit manuel, l’ancien K-NN classait 85 des 140 glyphes même avec des découpes faites à la main. La segmentation automatique ajoutait ensuite des erreurs. La lecture par séquence évite cette dépendance. Sur la confirmation Kaggle utilisée avant le gel, PaddleOCR lisait 16 vues exactement sur 29, EasyOCR 5 et HOG + K-NN 4. Le candidat qui renforçait le contrôle CTC n’a pas amélioré la fiabilité des lectures acceptées sur les dix nouvelles photos externes et est resté expérimental. [Audit manuel](../reports/manual_recognition_audit.md) · [Segmentation OpenCV](../reports/segmentation_layout_report.md) · [SVM](../reports/svm_recognition_comparison.md) · [Nettoyage du corpus](../reports/clean_corpus_report.md) · [Comparatif OCR de validation](../reports/plate_ocr_report.md)

## Résultats de détection

Le lot de test contient **65 images et 73 plaques annotées**, dont **67 lisibles** et **6 illisibles**. YOLO produit 71 boîtes au seuil actif. Cinq images ne produisent aucune boîte.

| Appariement à IoU ≥ 0,50 | Résultat |
| --- | ---: |
| Vrais positifs | 60 |
| Faux positifs | 11 |
| Plaques annotées non détectées | 13 |
| Plaques lisibles non détectées | 8 sur 67 |
| Précision au seuil actif | 84,51 % |
| Rappel au seuil actif | 82,19 % |
| F1 au seuil actif | 83,33 % |
| mAP@50 sur le test Ultralytics | 86,15 % |
| mAP@50:95 sur le test Ultralytics | 48,82 % |

[Graphique de détection](figures/detection.png)

## Reconnaissance avant la règle d’acceptation

Une plaque manquée compte comme une chaîne vide. La lecture exacte compare l’intégralité de la transcription après normalisation en majuscules et retrait de la ponctuation. Le CER rapporte le total des substitutions, suppressions et insertions à la longueur totale des références. Le calcul porte sur **496 caractères** pour toutes les plaques lisibles et **433** pour les plaques lisibles détectées.

| Moteur | Exactes sur 67 lisibles | CER sur 67 | Exactes sur 59 détectées | CER sur 59 | Immatriculations distinctes lues exactement au moins une fois |
| --- | ---: | ---: | ---: | ---: | ---: |
| **PaddleOCR** | **35 (52,24 %)** | **22,18 %** | **35 (59,32 %)** | **10,85 %** | **21/45** |
| EasyOCR | 6 (8,96 %) | 50,00 % | 6 (10,17 %) | 42,73 % | 4/45 |
| HOG + K-NN | 0 (0,00 %) | 58,06 % | 0 (0,00 %) | 51,96 % | 0/45 |

PaddleOCR totalise **15 substitutions, 91 suppressions et 4 insertions**. Les huit plaques lisibles non détectées représentent **63 suppressions**. EasyOCR totalise 109 substitutions, 110 suppressions et 29 insertions. HOG + K-NN en totalise 154, 77 et 57. Par rééchantillonnage apparié des immatriculations, l’intervalle descriptif à 95 % de l’écart moyen de CER de PaddleOCR va de **−34,7 à −16,6 points** face à EasyOCR et de **−43,9 à −25,5 points** face à HOG + K-NN.

[Graphique comparatif de reconnaissance](figures/reconnaissance.png)

## Fiabilité et couverture des lectures acceptées

La précision parmi les acceptations et la couverture utilisent des dénominateurs différents. La première utilise les plaques lisibles acceptées. La seconde utilise les **67 plaques lisibles**, y compris les plaques manquées. Les acceptations sur faux positifs sont comptées dans une colonne distincte.

| Moteur | Acceptées exactes | Acceptées erronées | Détectées à vérifier | Couverture sur 67 | Exactitude parmi les acceptées vérifiables | Acceptées sur fausse détection |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **PaddleOCR** | **24** | **4** | **31** | **41,79 %** | **85,71 % (24/28)** | **1** |
| EasyOCR | 0 | 0 | 59 | 0,00 % | Non mesurable | 0 |
| HOG + K-NN | — | — | — | Non applicable | Non applicable | — |

PaddleOCR publie **29 lectures sur les 71 détections**, refuse les **42 autres** et ne publie aucune lecture associée à une annotation illisible. Si la fausse détection acceptée entre au dénominateur, **24 des 29 sorties publiées sont correctes (82,76 %)**. Parmi les 31 lectures à vérifier sur une plaque lisible détectée, **11 sont en réalité exactes**. Le dispositif privilégie les lectures stables mais réduit le débit exploitable sans contrôle humain.

[Graphique de couverture et de rejet](figures/couverture.png)

## Temps CPU

| Moteur | Moyenne par image | Médiane | 95e percentile |
| --- | ---: | ---: | ---: |
| PaddleOCR | 239,8 ms | 210,1 ms | 392,9 ms |
| EasyOCR | 566,8 ms | 444,1 ms | 1 519,5 ms |
| HOG + K-NN | 135,3 ms | 124,8 ms | 205,0 ms |

La détection partagée prend **79,9 ms en médiane**, prétraitement YOLO compris. Les chiffres par moteur incluent les deux vues pour PaddleOCR et EasyOCR et les contours individuels pour HOG + K-NN. La comparaison des durées porte sur les mêmes 65 images, y compris celles où aucun moteur de lecture n’est appelé faute de détection.

[Graphique de latence CPU](figures/latence_cpu.png)

## Limites observées et conclusion

- **Petites plaques.** Le CER de PaddleOCR est de **30,15 %** sur les 27 plaques lisibles de hauteur ≤ 25 px et de **16,84 %** sur les 40 plus grandes. La comparaison est descriptive et inclut les détections manquées.
- **Accord trompeur.** `PU18BES` devient `PUI8BES` sur trois vues de la même immatriculation. Cette erreur est acceptée avec un score OCR proche de 99,6 %. Une autre acceptation omet le `B` de `SHAKNBK`. Les quatre erreurs acceptées correspondent à deux immatriculations.
- **Texte hors plaque.** Cars173 produit la lecture acceptée `ITSTHELAW` sur une boîte sans plaque de référence appariée. Le filtre OCR ne peut pas à lui seul valider la nature de la zone choisie par YOLO.
- **Généralisation.** Les 65 photos de test appartiennent à Kaggle. Les taux observés ne s’étendent pas automatiquement à d’autres pays, résolutions ou conditions de prise de vue. Les 45 immatriculations distinctes limitent aussi la précision des estimations.

Le choix de PaddleOCR se confirme sur la lecture complète et le CER. Son gain s’accompagne d’une latence médiane supérieure à HOG + K-NN et d’une couverture d’acceptation limitée. Le statut « acceptée » reste une décision de filtrage, avec des erreurs observées. [Exemples visuels](figures/exemples.png)

## Reproduction et fichiers de soutenance

```powershell
python -m pip install -r requirements.txt -c results/final_evaluation/requirements-frozen.txt
python -m src.evaluation.final_ocr_evaluation
python -m src.evaluation.final_ocr_figures
python -m pytest -q
python -m streamlit run app/app.py
```

L’évaluation refuse de démarrer si les empreintes, versions ou paramètres diffèrent du manifeste. La procédure ne comporte ni entraînement ni étape de calibration.

La suite complète donne **53 tests réussis**, sans désélection. Les quatre avertissements proviennent du chemin EasyOCR avec quantification PyTorch et du chargement des données sur CPU.

[Figures de soutenance en PDF](figures_soutenance.pdf) · [Résultats JSON](results.json) · [Tableau par plaque et moteur](plates.csv) · [Temps et détections par image](images.csv) · [Registre des faux positifs](false_positives.csv)
