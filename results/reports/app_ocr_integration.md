# Intégration de PaddleOCR dans Streamlit

PaddleOCR est sélectionné par défaut dans l’onglet Analyse. Le mode Comparaison transmet les mêmes détections et crops à PaddleOCR, EasyOCR et HOG + K-NN. Le mode HOG + K-NN reste accessible seul et affiche les contours et les descripteurs historiques.

La fiche OCR affiche la prédiction, le score du moteur, la confiance YOLO et la durée cumulée des lectures sur les deux vues. La lecture est acceptée si les vues sont d’accord, si la chaîne a entre trois et douze caractères, si le score PaddleOCR atteint 0,90 et si la confiance YOLO atteint 0,40. Le JSON sépare la prédiction brute de `accepted_text`, qui reste vide pour une lecture à vérifier. Le ZIP comprend la plaque extraite et les vues OCR. Les réglages OCR proviennent du benchmark précédent et sont restés fixes pendant l’intégration. [Benchmark des moteurs](plate_ocr_report.md)

Le test d’intégration utilise l’importateur et le bouton d’analyse avec `Streamlit AppTest`, des poids réels et l’inférence CPU. Les plaques Kaggle proviennent de la validation. Pour les images externes, le véhicule principal et sa plaque de référence ont été identifiés avant l’inférence. Les éventuelles détections sur les autres véhicules sont conservées dans les mesures. [Références et licences des photos externes](../validation/app_ocr_external/references.json)

## Résultats dans l’application

| Image | Référence du véhicule principal | PaddleOCR | Statut | Score OCR | Confiance YOLO | Inférence OCR |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Cars1 | `PGMN112` | `PGMN112` | Acceptée | 94,9 % | 76,5 % | 105,0 ms |
| Cars2 | Incertaine | `PREANUP` | À vérifier | 95,8 % | 72,9 % | 80,2 ms |
| Cars159 | `DL7CN5617` | `DL7CN5617` | Acceptée | 96,4 % | 83,5 % | 95,2 ms |
| Cars67 | `MH14BN7077` | `MH14BN7077` | Acceptée | 98,9 % | 67,1 % | 77,1 ms |
| Cars220 | `PG55585` | `P055585` | Acceptée à tort | 94,2 % | 66,6 % | 106,7 ms |
| Renault Clio à Bordeaux | `FF554MG` | `FF554MGG` | À vérifier | 85,1 % | 75,8 % | 110,7 ms |
| Ford Transit à Veenendaal | `92RKH3` | `92RKH3` | Acceptée | 93,0 % | 64,4 % | 105,7 ms |
| Renault Clio IV RS de présentation | Inscription Renault Sport | — | Aucune détection | — | — | — |
| Renault Clio Dynamique TCe | Plaque masquée | Lecture vide | À vérifier | 0,0 % | 58,2 % | 116,6 ms |
| Renault Clio Iconic | Emplacement vide | — | Aucune détection | — | — | — |

Les durées OCR couvrent la lecture des deux vues de la plaque sélectionnée. La Clio de Bordeaux est rejetée pour désaccord et score insuffisant. Dans la photo du Transit, deux autres zones détectées sont marquées à vérifier. Aucun des trois cas externes sans immatriculation lisible du véhicule principal n’a reçu une lecture acceptée. Sur les deux cas externes lisibles, une lecture exacte est acceptée et une lecture erronée est signalée.

| Mode comparaison | PaddleOCR | EasyOCR | HOG + K-NN |
| --- | --- | --- | --- |
| Cars1 | `PGMN112` | `PGONN12` | `PG011N112` |
| Renault Clio à Bordeaux | `FF554MGG` | `F5G` | `PP554M0` |

Ces essais de fonctionnement sont situés hors du jeu de test. Le petit nombre de cas externes et l’erreur acceptée sur Cars220 ne permettent pas d’assimiler le statut « acceptée » à une lecture garantie. Les scores et seuils n’ont pas été ajustés sur ces images. [Résultats complets des imports Streamlit](app_ocr_smoke_results.json)

Le design et la feuille de style sont conservés. Les poids YOLOv8-nano et HOG + K-NN, la configuration du détecteur et les jeux de données sont préservés. Aucun CRNN n’a été entraîné.

La suite logicielle donne **46 tests réussis et 1 désélectionné** avec `python -m pytest -q -k 'not real_test_plate'`. Les quatre avertissements proviennent du chemin de quantification PyTorch utilisé par EasyOCR dans le mode comparaison et du chargement de données sur CPU.
