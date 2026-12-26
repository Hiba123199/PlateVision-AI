# PlateVision AI — Workflow pour la présentation

Le projet prend une photo de véhicule en entrée et tente de restituer le numéro de sa plaque. Le pipeline fonctionne sur CPU et combine quatre outils. YOLOv8-nano localise la plaque, OpenCV sépare les caractères, HOG décrit leur forme et K-NN prédit les lettres et les chiffres.

## 1. Préparer les données et les modèles

```mermaid
flowchart TD
    A[433 images Kaggle et annotations XML] --> B[Contrôle des données et séparation 70 / 15 / 15]
    B --> C[Images 320 × 320 et annotations au format YOLO]
    C --> D[Entraînement de YOLOv8-nano sur CPU]
    B --> E[Préparation des découpes de plaques]
    E --> F[Segmentation des caractères avec OpenCV]
    F --> G[Étiquetage assisté par EasyOCR et revue manuelle]
    G --> H[Extraction des descripteurs HOG]
    H --> I[Entraînement de K-NN et sélection sur validation]
    D --> J[Évaluation du pipeline sur le jeu de test]
    I --> J
```

1. **Préparer les images.** Les fichiers XML indiquent la position des plaques. Les images similaires sont regroupées avant la séparation en ensembles d’entraînement, de validation et de test. Les images destinées à YOLO sont redimensionnées avec des marges pour conserver leurs proportions.
2. **Entraîner le détecteur.** YOLOv8-nano part de poids préentraînés et apprend à localiser les plaques. Le projet extrait ensuite les plaques à partir des prédictions de YOLO et des annotations de référence, dans des dossiers distincts.
3. **Préparer les exemples de caractères.** OpenCV découpe les caractères et les normalise en `32 × 32`. EasyOCR propose les étiquettes. Les cas incertains sont placés dans une file de revue manuelle.
4. **Entraîner le classifieur.** HOG résume les orientations des contours dans un vecteur de 324 valeurs. K-NN compare ces vecteurs à ceux des caractères d’entraînement. Les paramètres sont choisis sur la validation, puis le jeu de test sert à mesurer les performances.

## 2. Lire une nouvelle image

```mermaid
flowchart LR
    A[Photo du véhicule] --> B[YOLOv8-nano localise la plaque]
    B --> C[Découpe dans la photo originale]
    C --> D[OpenCV isole et trie les caractères]
    D --> E[HOG décrit chaque caractère]
    E --> F[K-NN prédit lettres et chiffres]
    F --> G[Texte de la plaque dans l’ordre de lecture]
```

Le recadrage dans la photo originale préserve les détails disponibles pour la lecture. OpenCV améliore le contraste, binarise l’image et filtre les contours. Le pipeline assemble les prédictions dans l’ordre de lecture, y compris sur les plaques à deux lignes. EasyOCR intervient uniquement lors de la préparation des étiquettes.

## 3. Présenter les résultats

| Mesure | Résultat | Périmètre |
|---|---:|---|
| Détection YOLO, mAP@50 | 86,15 % | 73 plaques annotées dans 65 images de test |
| Classification K-NN, exactitude | 77,02 % | 235 caractères isolés du jeu de test |
| Lecture exacte de la plaque | 0 sur 59 | Plaques lisibles détectées lors du test de bout en bout |
| Taux d’erreur caractère (CER) | 58,67 % | Ensemble des 67 plaques lisibles du test, y compris les plaques manquées |
| Temps moyen du pipeline | 96,95 ms | Par image, sur CPU Intel Core i5 |

Une seule lettre mal classée, un caractère oublié ou un contour parasite suffit à faire échouer la lecture exacte d’une plaque. Les petites plaques et les inscriptions autour du numéro compliquent la segmentation. Le CER compte les substitutions, les suppressions et les insertions relativement au nombre de caractères de référence.

Avant la phase 8, 540 configurations HOG/K-NN ont été comparées à partir des données d’entraînement et de validation. Le modèle en place a été conservé avec **92,05 %** d’exactitude sur les caractères de validation, contre **91,48 %** pour le meilleur candidat selon ce critère. Huit classes sont absentes de cette validation, ce qui limite la portée de la comparaison.

[Évaluation globale sur le jeu de test](../evaluation/phase7_global_evaluation_report.md) · [Revue de reconnaissance avant la phase 8](pre_phase8_recognition_optimization.md)

## 4. Faire la démonstration

Depuis la racine du projet, lancer la lecture complète sur une image d’exemple.

```powershell
python -m src.recognition.run_phase6 --image data/raw/images/Cars248.png
```

La commande génère `results/figures/pipeline_single_result.png`. La version actuelle de Streamlit permet de démontrer la détection et de consulter les métriques et les données.

```powershell
streamlit run app/app.py
```

## Version à dire à l’oral

> PlateVision AI répond à deux questions. Où se trouve la plaque et quels caractères contient-elle ? YOLOv8-nano repère la plaque, puis on la découpe dans la photo originale pour garder les détails. OpenCV isole les caractères. HOG décrit la forme de chacun et K-NN propose une lettre ou un chiffre. On assemble ensuite les prédictions dans l’ordre de lecture. Sur notre jeu de test, YOLO obtient 86,15 % de mAP à un seuil de recouvrement de 50 %. La lecture complète reste la difficulté principale. Aucune des 59 plaques lisibles détectées n’a été retranscrite exactement dans cette évaluation. Même une seule erreur de segmentation ou de classification suffit à rendre le numéro final incorrect.
