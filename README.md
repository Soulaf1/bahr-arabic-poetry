# Bahr : classification du mètre de la poésie arabe

Classification du mètre (*bahr*) de vers arabes en 14 classes, avec un modèle de caractères (GRU bidirectionnel, PyTorch) comparé à une baseline TF-IDF.

> Ce projet prépare le challenge Bahr (NLP). Il utilise un dataset public (MetRec), qui ne contient que le mètre : l'époque historique du poème n'est pas traitée.

## Objectif

Prédire le mètre d'un vers arabe à partir de son texte, et analyser où le modèle se trompe.

## Données

MetRec (Al-shaibani, Alyafeai, Ahmad, 2020) : vers collectés sur le site Aldiwan, avec leur mètre parmi 14 classes. La fiche du dataset ne précise pas la licence : le dataset n'est pas redistribué dans ce repo, il est téléchargé depuis Hugging Face (`Zaid/metrec`).

- 47 124 vers d'entraînement et 8 316 de test à l'origine
- Nettoyage : suppression des doublons exacts (dans le train, dans le test, et entre les deux) et des vers à labels contradictoires
- Après nettoyage : environ 47 050 vers pour l'entraînement et la validation (85 % / 15 %, découpage stratifié, soit 7 058 vers de validation) et 8 290 vers de test
- 89,6 % des vers portent des diacritiques (marques de voyelles), conservés car ils portent le rythme
- Classes déséquilibrées : de 1 033 vers (hazaj) à 4 281 (ramal) dans le jeu d'origine

## Méthode

1. **Baseline** : n-grammes de 1 à 4 caractères (TF-IDF, 134 092 caractéristiques) + régression logistique avec poids de classes.
2. **Modèle de caractères** : embedding de caractères (64), GRU bidirectionnel à 2 couches (128 unités), résumé du vers par moyenne et maximum, couche finale à 14 classes. 456 526 paramètres, entraîné de zéro.
3. **Entraînement** : 20 époques, Adam (lr = 1e-3) avec décroissance cosinus, poids de classes dans la loss, plafonnement des gradients, choix du meilleur modèle sur le F1 macro de validation (époque 17).
4. **Évaluation** : accuracy, F1 par classe, F1 macro et matrice de confusion sur le jeu de test.

## Résultats (jeu de test, 8 290 vers)

| Modèle | Accuracy | F1 macro |
|---|---|---|
| TF-IDF + régression logistique | 55,6 % | 0,555 |
| GRU de caractères | **95,0 %** | **0,948** |

Les résultats varient d'une exécution à l'autre : le GRU a donné entre 94,7 % et 95,4 % d'accuracy sur trois exécutions.

### F1 par mètre (GRU)

| Mètre | Vers de test | F1 |
|---|---|---|
| saree | 731 | 0,913 |
| kamel | 759 | 0,925 |
| mutakareb | 758 | 0,976 |
| mutadarak | 178 | 0,923 |
| munsareh | 680 | 0,951 |
| madeed | 229 | 0,914 |
| mujtath | 303 | 0,969 |
| ramal | 714 | 0,951 |
| baseet | 752 | 0,977 |
| khafeef | 758 | 0,963 |
| taweel | 739 | 0,991 |
| wafer | 765 | 0,968 |
| hazaj | 168 | 0,967 |
| rajaz | 756 | 0,892 |

![Courbes d'entraînement](images/courbes_bahr_gru.png)
![Matrice de confusion](images/matrice_bahr_gru.png)

## Analyse

- Le passage du TF-IDF au GRU apporte environ 39 points d'accuracy : le mètre dépend de l'**ordre** des caractères et des voyelles, que le TF-IDF ne voit pas.
- Les poids de classes améliorent le rappel des petites classes (par exemple hazaj, sur la validation de la baseline : 0,258 → 0,471).
- Les voyelles aident : 95,8 % avec diacritiques contre 88,0 % sans (872 vers seulement, donc à interpréter avec prudence).
- Les mètres les plus difficiles sont rajaz (F1 0,892), saree (0,913) et madeed (0,914). Les confusions les plus fréquentes opposent rajaz à saree et à kamel (environ 20 à 27 vers dans chaque sens).
- Contrôle de fuite : 37 vers du test sont quasi identiques à un vers du train (au diacritique près) ; les retirer ne change pas l'accuracy (0,95).

## Limites

- **Découpage au niveau du vers** : MetRec ne fournit pas d'identifiant de poème. Des vers différents d'un même poème (même mètre, même rime, même style) peuvent se trouver à la fois dans l'entraînement et dans le test, ce qui peut rendre le score optimiste. Cet effet n'a pas pu être mesuré.
- Pas de prédiction de l'**époque historique** (absente du dataset).
- 1 % des vers les plus longs sont tronqués à 85 caractères.
- Un seul découpage et trois exécutions : pas d'intervalle de confiance.

## Pistes d'amélioration

- Découpage par poème si un identifiant est disponible
- Comparaison avec un modèle pré-entraîné (par exemple AraBERT), après vérification de son traitement des diacritiques
- Ajout de la prédiction de l'époque sur le dataset du challenge

## Lancer le projet

Ouvrir le notebook dans Google Colab avec un GPU (T4) et lancer *Restart session and run all* (environ 10 minutes). Le Drive sert à sauvegarder les modèles et les figures.

## Technologies

Python, PyTorch, scikit-learn, Hugging Face Datasets, matplotlib, seaborn
