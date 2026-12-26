# Fiabilité de PaddleOCR dans PlateVision AI

**Le pipeline intégré reste en service.** Le candidat améliore certaines lectures brutes sur Kaggle. Sur les nouvelles photos, il retire une erreur caractère, sans lecture complète ni lecture acceptée supplémentaire. La confusion `G → 0` qui fait passer Cars220 à tort reste présente.

## Protocole

Le pipeline de référence partage exactement les mêmes détections YOLOv8-nano, coordonnées de crop et poids PaddleOCR que le candidat. Le score exact et le CER sont mesurés sur la chaîne brute avant abstention, y compris les détections manquées. La fiabilité des lectures acceptées est mesurée séparément, avec leur couverture.

Le premier lot Kaggle, **21 vues de 12 immatriculations de validation**, sert au choix de la vue auxiliaire. La règle de contrôle compare les chaînes complètes, contrôle la confiance YOLO, les scores de vue et la force de chaque émission CTC. Pour les caractères proches de `G`, `0`, `O`, `Q` ou d’autres groupes ambigus, elle évalue aussi l’écart entre deux classes plausibles. Une autre vue peut fournir la chaîne affichée à vérifier si ses caractères sont mieux soutenus. Le candidat n’invente jamais une chaîne ni un caractère. Une vue identique au crop natif déclenche le recours à la vue OpenCV existante.

Le choix privilégie les lectures correctes acceptées en pénalisant les erreurs acceptées en calibration. Il est figé avant les **29 vues Kaggle de confirmation** et un nouveau lot externe. L’activation demande de conserver au moins autant d’immatriculations lues exactement, sans hausse du CER ou des fausses acceptations, ni perte de couverture de plus de cinq points, avec un gain sur les lectures acceptées. Le contrôle s’applique aux deux lots de confirmation. En externe, il demande aussi une baisse des erreurs acceptées ou un intervalle apparié de CER entièrement favorable.

Les vues comparées isolent le redressement, le CLAHE modéré, un agrandissement Lanczos à 96 px de haut au lieu de 64 px et une réduction de bruit bilatérale. Les deux vues déjà intégrées, crop agrandi et prétraitement OpenCV combiné, servent de références. Les proportions sont conservées.

Le nouveau lot externe comporte **10 plaques lisibles**, transcrites et encadrées avant l’inférence. Il comprend des véhicules entiers, des vues rapprochées, des plaques claires, jaunes et diplomatiques, des écussons et une photo de plaque française SIV. L’exemple du New Jersey porte une plaque retouchée par le photographe. Les inscriptions et les images sont contrôlées contre les références disponibles des lots précédents et contre les empreintes exactes et perceptuelles du train et de la validation Kaggle. [Photos européennes et provenance](https://huggingface.co/0xnu/european-license-plate-recognition/tree/73f6fd6/examples) · [Registre des transcriptions externes](../validation/paddle_reliability_external/references.json)

Le contrôle de forme `AA123AA` s’applique seulement quand le régime français SIV est établi par une information indépendante de la sortie OCR. Il ne recompose jamais la chaîne. La plaque diplomatique française du lot externe ne reçoit pas cette règle. [Format officiel SIV](https://www.service-public.gouv.fr/particuliers/vosdroits/F17638)

## Prétraitements sur le lot de calibration

| Vue lue seule | Exactes sur 21 vues | CER | Temps médian par crop |
| --- | ---: | ---: | ---: |
| Agrandissement intégré à 64 px | 13 | 8,5 % | 47,4 ms |
| Vue OpenCV intégrée | 11 | 22,9 % | 49,7 ms |
| Redressement seul | 13 | 9,2 % | 49,0 ms |
| CLAHE modéré seul | 13 | 7,8 % | 47,2 ms |
| Agrandissement Lanczos à 96 px | 16 | 4,6 % | 42,2 ms |
| Filtrage bilatéral seul | 11 | 9,8 % | 38,7 ms |

L’agrandissement à 96 px obtient le meilleur résultat lorsqu’il est lu seul en calibration. Comme vue auxiliaire, il obtient les mêmes neuf lectures correctes acceptées que la vue OpenCV intégrée et un CER légèrement plus haut. Le sélecteur retient donc la vue OpenCV intégrée, utilisée aussi par le pipeline actif. Le candidat modifie la sélection de chaîne et les critères d’incertitude. Les vues alternatives restent caractérisées sur la calibration. Aucune n’a été choisie à partir du lot externe.

## Résultats de confirmation

| Lot | Pipeline | Exactes | CER | Lectures acceptées exactes / acceptées | Couverture | Médiane CPU de bout en bout |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Kaggle, 29 vues de 18 immatriculations | Actif | 16/29 | 22,6 % | 13/14 (92,9 %) | 48,3 % | 154,9 ms |
| Kaggle, 29 vues de 18 immatriculations | Candidat | 19/29 | 18,1 % | 13/14 (92,9 %) | 48,3 % | 159,1 ms |
| Externe, 10 immatriculations | Actif | 8/10 | 4,35 % | 6/6 | 60,0 % | 154,7 ms |
| Externe, 10 immatriculations | Candidat | 8/10 | 2,90 % | 6/6 | 60,0 % | 158,3 ms |

Sur Kaggle, le nombre d’immatriculations lues exactement au moins une fois passe de **9 à 10 sur 18**. Les trois détections non appariées comptent comme des chaînes vides. Les substitutions, suppressions et insertions passent respectivement de **9, 34 et 2** à **3, 31 et 2**. Sur les photos externes, les dix plaques sont appariées. Les deux systèmes acceptent les six mêmes lectures exactes. L’écart moyen de CER par immatriculation a un intervalle bootstrap de **−5,6 à 0,0 points** sur Kaggle et de **−5,0 à 0,0 points** en externe.

Le temps CPU inclut la détection, le recadrage, les deux préparations et leurs lectures, hors lecture disque et initialisation. Les durées sont mesurées avec deux threads réseau et un thread OpenCV. Les temps combinés additionnent les durées mesurées des étapes sur chaque image. Le surcoût médian sur crop est de **4,2 ms** en confirmation Kaggle et **3,5 ms** en externe.

## Erreurs restantes

- **Cars220, `PG55585` → `P055585`.** Les deux vues émettent le même `0`. Son pic CTC atteint 0,968 sur la vue agrandie et 0,955 sur la vue OpenCV. Les marges face à la classe proche la mieux notée dépassent 0,92. Le modèle est donc très affirmatif, et le nouveau contrôle ne bloque pas cette faute. Une substitution automatique vers `G` aurait aussi modifié des zéros légitimes.
- **Cars304, `HNYCHIL3` → `HNYCHILHL3`.** Les insertions restent dans la chaîne brute. Le score et le désaccord entre les vues maintiennent la lecture à vérifier.
- **Cars167, `15LK10898`.** La vue OpenCV fournit la chaîne exacte. La sélection l’affiche à vérifier alors que l’actif affiche `50L10898`. Les deux vues divergent, donc aucune chaîne n’est acceptée.
- **Plaque belge `9JAG121`.** Les deux vues incorporent le `B` de la bande latérale dans `B9JAG121`. Le score de la vue principale reste sous le seuil. Le contrôle garde cette lecture à vérifier.
- **Plaque américaine `Z22UKZ`.** La sélection affiche `722UKZ`, contre `72UKZ` pour l’actif. Elle récupère un chiffre et conserve une substitution. C’est la seule réduction du nombre d’erreurs caractère sur le lot externe.
- **Plaque néerlandaise `VRR29X`.** La chaîne proposée à vérifier est correcte, mais la vue OpenCV omet le `X` final. L’accord entre les vues réduit donc la couverture, y compris pour certaines lectures exactes.
- **France SIV, `AP931RH`.** Le marquage et la source permettent d’appliquer le contrôle de format. La lecture respecte la structure et reste à vérifier. La confiance YOLO de 29,4 % et le score de la vue principale de 55,9 % ne passent pas les seuils.

Le gain de CER n’améliore pas ici la fiabilité ni la couverture des lectures acceptées. La règle de déploiement ne passe donc sur aucun des deux lots de confirmation. L’application Streamlit, ses modes, la politique OCR active et le détecteur YOLO restent en place. Aucun CRNN n’a été développé et le jeu de test n’a pas été lu.

```powershell
python -m src.recognition.evaluate_ocr_reliability
python -m pytest -q -k 'not real_test_plate'
```

La suite logicielle donne **50 tests réussis et 1 désélectionné**. Les prédictions de référence sur Kaggle sont identiques à celles du benchmark PaddleOCR précédent. Les empreintes des poids YOLOv8-nano, PaddleOCR et K-NN et de la configuration sont inchangées.

[Résultats par plaque et marges CTC](paddle_reliability_evaluation.json) · [Politique figée](paddle_reliability_frozen_policy.json)
