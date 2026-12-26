# Diagnostic de la reconnaissance des plaques

Le filtrage des contours parasites a été activé avec le K-NN existant. En validation de bout en bout, les lectures exactes passent de **2/50 à 6/50** et le taux d’erreur caractère (CER) de **61,08 % à 58,81 %**. Le K-NN réentraîné a été évalué en mémoire.

## Origine des segments supplémentaires

La [galerie par plaque](recognition_diagnostic.html) montre les boîtes numérotées, chaque caractère segmenté, sa prédiction et le score de vote K-NN. Elle compare le modèle de référence, le filtrage seul et le filtrage avec réentraînement, sur le crop YOLO et sur le crop annoté. Les boîtes orange signalent les contours écartés par le filtre.

Les [exemples annotés](recognition_diagnostic_examples.png) mettent en évidence quatre observations sur des détections réelles de validation.

- **Cars192** — la bande bleue est reconnue comme un `1` au premier rang. Son retrait fait passer la chaîne de `1E4GLE` à `E4GLE`.
- **Cars167** — les tirets sont déjà absents des boîtes retenues. Le premier `1` supplémentaire vient de la bande bleue, ce qui explique la correction `115LK10898` → `15LK10898`.
- **Cars1** — le filtre écarte une bande bleue reconnue comme un `B`. Le sceau circulaire reste lu comme un `0` et les traits du `M` sont scindés en deux segments lus `1`. Ces trois prédictions atteignent 100 % de vote K-NN alors que la chaîne reste fausse.
- **Cars159** — une bande rouge produit un `1` supplémentaire avec 100 % de vote. Le filtrage activé couvre les bandes bleues de bord et conserve ce contour rouge.

Parmi les crops YOLO évalués, le filtre retire huit segments de bande bleue. Sur les crops annotés, il retire neuf segments de bande bleue et un petit contour entre caractères. Les règles de tiret et de bordure ont été vérifiées sur des cas synthétiques. Aucun contour de ces deux types n’a été retiré dans les détections de validation par ce filtre. Le score YOLO mesure la détection de la zone. Le K-NN attribue une classe alphanumérique à chaque segment proposé, y compris à un segment parasite.

La photo de `FK-582-FZ` n’était pas disponible pour ce diagnostic. La longueur de `1E1K5B2E21` dépasse de trois caractères celle de la référence sans tirets, mais l’origine de ses dix segments ne peut pas être vérifiée visuellement. Le K-NN actif ne possède aucune classe entraînée `Z`. Il ne peut donc pas produire cette immatriculation exacte, même si la segmentation est correcte. La même limite vaut pour `O` et `Q`.

## Données et cohérence HOG

La revue visuelle de 72 crops suspects, avec leurs plaques sources, a confirmé 16 étiquettes erronées et quatre fragments à écarter. Parmi les corrections figurent les `S` de `YES BOSS` classés `5`, le `D` final de `CZ17KOD` classé `0` et le `F` de `FV1232` classé `E`. Les quatre fragments ont été déplacés vers la file de revue. Les décisions sont consignées dans le [CSV de revue](../../data/characters/recognition_diagnostic_review.csv).

Sur les 1 146 caractères train corrigés et les 176 caractères de validation, les deux chemins de normalisation et d’extraction HOG produisent exactement les mêmes vecteurs. Le YAML et le bundle actif concordent sur les paramètres du descripteur. Chaque vecteur compte 324 composantes, avec des glyphes de 32 × 32 pixels, neuf orientations, des cellules de 8 × 8 et des blocs de 2 × 2. L’audit relève trois crops dupliqués au sein du train, aucun groupe aux étiquettes contradictoires et aucun crop identique entre train et validation.

Le K-NN conservé a été ajusté historiquement sur 1 072 vecteurs et couvre 33 classes. Le candidat réentraîné couvre les 36 classes et utilise 1 146 crops corrigés et 17 augmentations de train. Ses paramètres restent ceux du modèle actif, avec trois voisins, la distance de Manhattan, la pondération par distance et la standardisation. Les classes `Q`, `I` et `Z` ne comptent que 1, 4 et 4 exemples réels dans le train.

## Validation et décision

Sur 67 plaques de validation, 50 vues disposaient d’une transcription retenue pour l’évaluation. Elles couvrent 30 chaînes distinctes. YOLO a localisé 47 de ces vues avec une IoU d’au moins 0,50. Les trois détections manquantes comptent comme des prédictions vides. Les vues d’une même immatriculation restent dans la même partition. Les partitions de sélection et de confirmation comptent chacune 25 vues. Elles proviennent de la validation historique du projet.

| Variante | Exact de bout en bout | CER | Vues avec trop de segments | Accuracy sur les crops de caractères |
|---|---:|---:|---:|---:|
| Référence | 2/50 | 61,08 % | 28/50 | 92,05 % |
| Filtrage seul, activé | 6/50 | 58,81 % | 24/50 | 92,05 % |
| K-NN réentraîné seul | 0/50 | 57,10 % | 28/50 | 86,93 % |
| Filtrage et K-NN réentraîné | 4/50 | 54,83 % | 24/50 | 86,93 % |

Le filtrage seul arrive premier sur le taux exact par immatriculation dans la partition de sélection. Son taux exact par immatriculation sur l’ensemble de validation passe de 6,67 % à 13,33 %. En confirmation, les lectures exactes passent de 1/25 à 4/25 et le CER de 52,05 % à 50,29 %. Il satisfait le contrôle de déploiement, qui exige une amélioration globale sans recul du taux exact ni hausse du CER dans l’une des partitions. Le bundle enregistre le profil de segmentation et conserve le classifieur existant. Le candidat réentraîné réduit davantage le CER, mais obtient moins de lectures exactes que le filtrage seul. Les étiquettes historiques des 176 crops utilisés pour mesurer l’accuracy proviennent de l’annotation automatique.

Les mesures ne couvrent pas de nouveau jeu indépendant. Les sceaux, bandes d’autres couleurs, glyphes scindés et classes rares restent des sources d’erreur. Seuls le train et la validation ont servi à ce travail. La photo signalée et le jeu de test n’ont pas servi au réglage. Les chiffres par plaque et les empreintes du bundle figurent dans les [résultats JSON](recognition_diagnostic.json).
