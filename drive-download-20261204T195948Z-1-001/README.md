# Classification de changements urbains — Random Forest

Projet Kaggle (cours de Machine Learning, 2A). Chaque observation est un **polygone géographique**
observé à 5 dates. Il faut prédire le **type de changement** qui s'y produit, parmi 6 classes :
Demolition, Road, Residential, Commercial, Industrial, Mega Projects.

- Données : 296 146 polygones d'entraînement, 120 526 de test (GeoJSON, EPSG:4326)
- Métrique : **F1 macro**, la moyenne des F1 des 6 classes, chaque classe pesant autant

## Démarche

Le modèle est le même à chaque étape : une Random Forest de 300 arbres avec `class_weight="balanced"`.
Seules les variables changent. Chaque version ajoute une famille de variables à la précédente :

| Version | Variables ajoutées | Nb de variables |
|---|---|---|
| **V1** Géométrie | aire, périmètre, compacité (4πA/P²), calculés en mètres | 3 |
| **V2** + Contexte environnant | `urban_type`, `geography_type` (multi-hot : un polygone peut être « Sparse Urban, Industrial ») | 21 |
| **V3** + Trajectoire temporelle | statuts triés par date → premier et dernier statut, nombre de changements, nombre d'observations par état, écarts en jours entre les dates | 52 |
| **V4** + Images RGB | luminosité et ratio vert/rouge à chaque date, et leur évolution (delta, amplitude, pente) | 70 |

## Résultats

F1 out-of-fold, validation croisée stratifiée sur 5 folds, mêmes folds pour toutes les versions
(`compare_versions.py`) :

| Version | **F1 macro** | Demolition | Road | Residential | Commercial | Industrial | Mega Projects |
|---|---|---|---|---|---|---|---|
| V1 Géométrie | **0,274** | 0,073 | 0,457 | 0,649 | 0,432 | 0,003 | 0,030 |
| V2 + Contexte | **0,314** | 0,177 | 0,526 | 0,683 | 0,491 | 0,009 | 0,000 |
| V3 + Trajectoire | **0,512** | 0,828 | 0,709 | 0,792 | 0,675 | 0,041 | 0,026 |
| V4 + RGB | **0,507** | 0,836 | 0,720 | 0,802 | 0,680 | 0,008 | 0,000 |

**Ce qu'on en retient :**

- **La trajectoire temporelle est le vrai saut (+0,20).** Demolition passe de 0,18 à 0,83 : une démolition
  a une séquence de statuts très reconnaissable, que la forme du polygone ne peut pas montrer.
- **Les couleurs RGB n'aident pas au global.** Elles améliorent légèrement les 4 grandes classes
  (+0,01 environ), mais font baisser Industrial et Mega Projects, ce qui suffit à faire baisser le F1 macro.
  **La V3 est donc retenue comme version finale** : plus simple et meilleure sur la métrique.
- **Les deux classes rares restent le point faible.** Industrial représente 0,45 % des données (1 324 polygones)
  et Mega Projects 0,05 % (151). Même avec `class_weight="balanced"`, la forêt ne les apprend pas,
  et ce sont elles qui plafonnent le F1 macro.

## Random Forest vs XGBoost (variables V3)

`xgboost_v3.py` reprend exactement les 52 variables de la V3 et les mêmes 5 folds. Seul le modèle change :
500 arbres de profondeur 8 entraînés en série (boosting), avec des poids par observation équivalents à
`class_weight="balanced"`. Les hyperparamètres sont des valeurs standard, **non optimisées**.

| Modèle | **F1 macro** | Demolition | Road | Residential | Commercial | Industrial | Mega Projects |
|---|---|---|---|---|---|---|---|
| Random Forest V3 | **0,512** | 0,828 | 0,709 | 0,792 | 0,675 | 0,041 | 0,026 |
| XGBoost V3 | **0,541** | 0,838 | 0,712 | 0,785 | 0,695 | **0,187** | 0,028 |

- **+0,029 de F1 macro**, avec une variabilité entre folds d'environ 0,014 (folds XGBoost : 0,532 à 0,546).
  L'écart est donc réel.
- **Le gain vient presque entièrement d'Industrial** (0,04 → 0,19). Le boosting concentre les arbres
  suivants sur les erreurs des précédents, ce qui aide sur une classe rare que la Random Forest ignorait.
- Mega Projects (151 polygones) reste hors de portée des deux modèles.

### Réglage des hyperparamètres (`xgboost_tuning.py`)

13 configurations testées sur une validation de 20 % : la configuration standard et 12 tirées au hasard
(`max_depth` 4 à 10, `learning_rate` 0,05 à 0,2, `min_child_weight`, `subsample`, `colsample_bytree`).
Le nombre d'arbres est choisi par early stopping sur le **F1 macro de validation** (patience de 100).

| | F1 macro (5 folds) |
|---|---|
| XGBoost standard (profondeur 8, lr 0,1, 500 arbres) | 0,5410 |
| Meilleure configuration (profondeur 10, lr 0,05, 502 arbres) | 0,5414 |

- **Aucun gain significatif** (+0,0004, pour une variabilité entre folds d'environ 0,014) : la configuration
  standard était déjà proche de l'optimum. Elle est conservée dans `xgboost_v3.py`.
- **Les arbres peu profonds pénalisent le modèle** : avec une profondeur de 4, le F1 de validation plafonne
  entre 0,50 et 0,52, même avec 1 500 arbres.
- **Le critère d'arrêt doit être aligné avec la métrique.** Un premier essai d'early stopping sur la log-loss
  pondérée s'arrêtait vers 40 arbres et donnait 0,497. Les Mega Projects, pondérés ~330 fois plus qu'un
  Residential, sont surappris très vite et font remonter la perte, alors que le F1 macro continue de progresser.
- Limite : les 20 % de validation font aussi partie des 5 folds, d'où un score très légèrement optimiste.
  Une validation croisée imbriquée l'éviterait, au prix d'un temps de calcul ~5 fois plus long.

## Importance des variables : deux méthodes, deux classements

| Rang | Random Forest (MDI, `importance_familles_V3.png`) | XGBoost (gain, `importance_familles_XGB_V3.png`) |
|---|---|---|
| 1 | géométrie 0,33 | dernier statut 0,44 |
| 2 | écarts entre dates 0,22 | premier statut 0,26 |
| 3 | dernier statut 0,11 | geography_type 0,09 |
| 4 | temps dans chaque état 0,11 | temps dans chaque état 0,06 |
| … | | géométrie 0,04 |

L'importance MDI de la Random Forest favorise les variables continues (beaucoup de seuils possibles), d'où
la géométrie en tête. Le gain de XGBoost et l'étude d'ablation V1 → V4 vont dans le même sens :
**c'est la trajectoire des statuts qui porte l'essentiel de l'information**. La géométrie seule (V1)
ne fait que 0,274.

## Lancer le projet

```bash
pip install -r requirements.txt          # Python 3.12
# placer train.geojson et test.geojson dans data/

python3 random_forest.py                 # version finale (V3), avec F1 out-of-fold
python3 random_forest.py --version 1     # n'importe quelle version de 1 à 4
python3 random_forest.py --fast          # sans validation croisée : ~3 min
python3 compare_versions.py              # tableau V1 → V4 : ~35 min
python3 xgboost_v3.py                    # XGBoost sur les variables V3 : ~7 min
python3 xgboost_v3.py --fast             # sans validation croisée : ~2 min 30
python3 xgboost_tuning.py                # réglage des hyperparamètres : ~27 min
```

Sorties dans `outputs/` : `submission_vN.csv` (format Kaggle), `importance_familles_VN.png`,
`importance_variables_VN.png`, `resultats_versions.csv`.

Temps mesurés sur un MacBook Air (8 cœurs) : chargement ~50 s, variables V3 ~50 s,
entraînement ~1 min. La validation croisée sur 5 folds ajoute ~6 min par version.

## Structure

```
random_forest.py      variables + modèle, une fonction par famille de variables
compare_versions.py   évalue V1 → V4 dans des conditions identiques
xgboost_v3.py         XGBoost sur les mêmes variables et les mêmes folds que la V3
xgboost_tuning.py     recherche d'hyperparamètres + early stopping sur le F1 macro
data/                 train.geojson, test.geojson (non versionnés, ~830 Mo)
outputs/              fichiers générés
archive/              historique des itérations (RF_LF.py → RF_11_LF.py)
```

## Limites et pistes

- **Le plafond vient des variables, pas des réglages** : le réglage ne gagne rien. Pour progresser, il faut
  de nouvelles informations, pas un autre réglage du modèle.
- **Classes rares** : Mega Projects reste à ~0,03. Pistes : sur-échantillonnage, seuils de décision
  ajustés par classe sur les probabilités prédites.
- **Voisinage spatial** : pas encore exploité. Les types de changement des polygones voisins sont
  probablement corrélés (un grand chantier couvre plusieurs parcelles).
- **Données** : 48 polygones (train) et 48 (test) ont des latitudes > 90° ; leur géométrie est mise à 0.
