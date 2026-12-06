# Analyse des erreurs du modèle LightGBM final (résumé pour une IA)

Ce fichier résume la version humaine `analyse_erreurs.pdf` (même dossier). Tous les chiffres viennent de
`chiffres.json` et de `jumelles_pures.json`, régénérables (voir « Reproduire »). Les MAE sont en points de SoH,
pondérées comme la métrique du serveur (macro : moyenne par cellule, puis sur les cellules).

## 1. Données analysées

- Prédictions hors bloc de la configuration finale (`valider.py --oof`). Elle a les mêmes réglages que la soumission,
  mais 3 modèles principaux au lieu de 5 et 1 modèle « seul » au lieu de 3.
- `cache/oof_cellule.parquet` : découpe par cellule (5 blocs stratifiés par domaine), 131 cellules, 1 418 181 couples.
  MAE macro **2,440** (A 2,26 ; B 3,37 ; C 4,34). Référence en racine 6,40 ; référence linéaire 9,25.
- `cache/oof_condition.parquet` : découpe par condition (GroupKFold sur la clé de condition A). MAE A **3,57** ; le
  modèle « seul » prédit 96,5 % du poids de A. Le modèle principal, sans jumelles, ferait 4,80.
- Poids d'un couple : `w = poids / N_cellules`, avec `poids = 1 / (couples tirés de la cellule)` et `Σw = 1`.
  Contribution d'une classe = `Σ w|e|` ; les contributions s'additionnent en la MAE macro.
  Biais = `Σ w e / Σ w`, avec `e = prédit − vrai` (biais > 0 : prédiction trop optimiste).
- Genou de chaque cellule : ajustement charnière sur toute la série `soh_pct` (sans les 10 premiers % de l'EFC,
  40 nœuds candidats). Genou retenu si la pente après vaut au moins 1,5 fois la pente avant, avec un écart d'au moins
  0,005 point/EFC (`genoux()` dans `analyse_erreurs.py`).
  **Analyse a posteriori seulement** : il utilise le futur et ne doit jamais devenir une variable de la cellule prédite.
- Phases d'un couple : position du dernier CU connu `e*` et de la cible `e_t` par rapport au genou (avant → avant,
  avant → après, après → après, pas de genou).

## 2. Où est l'erreur (découpe par cellule)

| découpe | classe | part du poids | MAE | biais | part de l'erreur |
|---|---|---|---|---|---|
| domaine | A / B / C | 88 / 8 / 5 % | 2,26 / 3,37 / 4,34 | +0,43 / +0,49 / −0,63 | 81 / 11 / 8 % |
| phase genou | avant → après | 23 % | 5,14 | +3,17 (médiane +2,18) | **48 %** |
| phase genou | avant → avant | 42 % | 1,53 | −0,74 (médiane −0,26) | 26 % |
| phase genou | pas de genou | 34 % | 1,78 | −0,07 | 25 % |
| phase genou | après → après | 1 % | 2,16 | +0,41 | 1 % |
| SoH vrai à la cible | < 70 % | 17 % | 4,68 (60–70) ; 10,75 (< 60) | +2,82 ; +9,69 | **42 %** |
| SoH vrai à la cible | 75–95 % | 66 % | 1,4–1,8 | −0,2 à −1,1 | 40 % |
| CU connus à l'origine | 1 / 2 | 17 / 21 % | 3,28 / 2,83 | +0,48 / +0,13 | 23 / 25 % |
| CU connus à l'origine | 3 / 4–5 | 13 / 15 % | 2,56 / 2,39 | +0,87 / +0,73 | 14 / 15 % |
| CU connus à l'origine | ≥ 10 | 17 % | 1,0–1,6 | ≈ 0 | 10 % |
| CU × horizon | ≤ 2 CU et h ≥ 50 EFC | 27 % | 3,71 | | **41 %** |
| horizon (EFC) | < 25 / 50–100 / 200–400 / ≥ 800 | 10 / 12 / 20 / 13 % | 1,12 / 2,46 / 2,88 / 2,80 | | 5 / 12 / 24 / 15 % |
| cible après le dernier CU | oui | 18 % | 3,17 | +1,18 | 23 % |

- **Concentration** : les couples dont l'erreur dépasse 2, 5 et 10 points pèsent 34 / 14 / 4,5 % du poids et font
  82 / 56 / 30 % de l'erreur. L'erreur signée médiane vaut −0,08, avec q10 −3,15 et q90 +4,27 : la perte L1 est
  centrée, et les grosses erreurs sont optimistes.
- **Genou** : on en détecte un dans 86 cellules sur 131 (A 80/115, B 1/10, C 5/6). SoH médian au genou 76 %
  (moitié centrale 71–83 %) ; le genou survient vers 82 % de la vie observée. Le biais des couples avant → après
  monte avec l'horizon, de +0,7 (h < 25) à +4,7 (400–800 EFC).
- **Phase × CU** : l'erreur des couples avant → après est répartie de 1 à 9 CU (8,9 / 10,5 / 6,9 / 8,3 / 7,6 % de
  l'erreur totale pour 1 / 2 / 3 / 4–5 / 6–9 CU). Ce n'est donc pas qu'un problème de premières origines.
- **Queue après le dernier CU** : 59 cellules (A 43, toutes celles de B et C). En A, la pente après le dernier CU vaut
  en médiane 1,67 fois la pente entre les deux derniers CU. Pour C, ces cibles ont une MAE de 8,58 et un biais de
  +3,25 : le genou de C tombe après le dernier CU.
- **Cellules** : MAE médiane 2,11 (P90 4,62). Les 20 % de cellules les plus mal prédites font 43 % de l'erreur.
  |biais| / MAE vaut 0,70 en médiane : l'erreur d'une cellule est surtout systématique. Les cellules courtes
  (< 300 EFC, 22 cellules) ne sont pas plus mal prédites (2,43 contre 2,44). Détail dans `cellules.csv`.

## 3. Conditions et jumelles (domaine A)

- Découpe par cellule, parts relatives au domaine A :

  | critère | classe | part du poids | MAE | part de l'erreur de A |
  |---|---|---|---|---|
  | charge | C/3 | 51 % | 1,67 | 38 % |
  | charge | 1C | 21 % | 2,47 | 23 % |
  | charge | 5C/3 | 28 % | 3,20 | 39 % |
  | bain | 0 / 10 / 25 / 40 °C | | 2,18 à 2,30 | |
  | fenêtre de SoC | | | 2,16 à 2,41 | |
  | famille | WLTP / autoroute / cyclage | | 1,39 / 2,96 / 2,34 | |

  Le bain et la fenêtre de SoC ne discriminent pas.
- **Nombre de jumelles** :

  | jumelles | part du poids de A | MAE | part de l'erreur de A |
  |---|---|---|---|
  | 0 (modèle « seul ») | 18 % | 3,08 | 25 % |
  | 1 | 49 % | 2,05 | |
  | 2 | 32 % | 2,02 | |
  | ≥ 3 (clé fausse aux premières origines) | 1 % | 6,11 | |

  Le modèle principal ferait 3,40 là où le « seul » est utilisé : l'aiguillage gagne environ 0,3.
- **Première origine** (EFC ≈ 1,9, 0 ou 1 ligne de cyclage normal) : la clé reconnue diffère de la clé finale de la
  cellule. Ces couples font 4,4 % du poids de A, avec une MAE de 5,36, soit 10,5 % de l'erreur de A. Le modèle « seul »
  y fait 5,24 : c'est presque irréductible.
- **Prédicteur « jumelles seules »** (`s* − jum_chute_soh`, jumelles du bloc), sur les couples qui ont des jumelles
  (72 % du poids) :

  | couples | modèle : MAE (biais) | jumelles seules : MAE (biais) |
  |---|---|---|
  | tous | 2,08 (+0,32) | 2,39 (+0,15) |
  | avant → après | 4,48 (+2,49) | 5,35 (+1,24) |
  | avant → avant | 1,26 (−0,63) | 1,40 (−0,54) |
  | pas de genou | 1,32 (−0,10) | 1,46 (+0,16) |
  | cible au-delà de la fin des jumelles (6,6 % du poids) | 4,53 (+0,15) | 6,23 (−3,29) |

  Autres repères sur l'ensemble des couples : jumelles alignées sur l'EFC 2,48 ; jumelles avec étirement du temps
  4,73 ; mélange 50/50 modèle et jumelles 2,13 (aucun gain).
- **Reproductibilité du genou entre jumelles** : 28 conditions et 66 cellules ont au moins deux genoux.
  - SoH au genou : écart-type intra-condition **1,58**, contre 6,14 au total.
  - log(EFC du genou) : écart-type intra-condition 0,166, contre 1,13 au total.
  - Dans 10 des 41 conditions à plusieurs cellules, une jumelle a un genou détecté et l'autre non.
- **Découpe par condition (A)** :

  | critère | classe | MAE | biais |
  |---|---|---|---|
  | charge | 5C/3 | 4,99 | +3,00 |
  | charge | 1C | 3,52 | +0,25 |
  | charge | C/3 | 2,83 | +0,57 |
  | bain | 0 / 10 °C | 3,50 / 3,79 | +1,85 / +2,07 |
  | bain | 25 / 40 °C | 3,77 / 3,12 | +0,42 / +0,19 |
  | famille | WLTP | 2,16 | |
  | famille | autoroute | 5,92 | +3,74 |
  | famille | cyclage | 3,65 | |

  Les 4 cellules d'autoroute du train sont à 0 et 10 °C. Une cellule perd en médiane +1,0 par rapport à la découpe par
  cellule.
- **Projection sur le test** (hypothèse K-06 de `physique_batteries/base_connaissances.md`) : 47 cellules A avec
  jumelles et 18 issues de 6 conditions absentes. Cinq de ces conditions sont des profils à 25/40 °C, la sixième un
  cyclage 1C/1C 10–100 % à 0 °C.
  - MAE A attendue ≈ 0,72 × 2,04 + 0,28 × 3,57 ≈ **2,47**.
  - Les conditions absentes feraient alors environ 40 % de l'erreur A du test, contre 25 % en validation.
  - Juger toute modification du modèle « seul » sur la découpe par condition.

## 4. Pistes d'amélioration (par gain attendu ; gains = ordres de grandeur à valider)

1. **Genou des jumelles comme variables.** Cible : les couples avant → après (48 % de l'erreur, dont environ deux
   tiers sur des cellules à jumelles). Gain attendu 0,05 à 0,15 en CV.
   - Dans `var.Jumeaux.__init__` (`submission/variables.py`), calculer pour chaque jumelle son genou `(E_k, S_k)` et sa
     pente après genou `p_k`, par charnière sur sa trajectoire `(e, s)` déjà stockée. Le calcul au chargement garantit
     la même chose à l'entraînement (`paires.bibliotheque`) et à l'inférence (`submission.charger_jumeaux`) ; le
     format de `jumeaux.npz` ne change pas.
   - Nouvelles variables, ajoutées à `VAR_JUMEAUX` :
     - `jum_ecart_genou = s* − médiane(S_k)` ;
     - `jum_pente_genou = médiane(p_k)` ;
     - `jum_horizon_genou = médiane((E_k − e_j) − h)`, où `e_j` est l'EFC d'alignement sur le SoH déjà calculé dans
       `_agreger`. Valeur négative : la cible est après le genou de la jumelle.
     - NaN si aucune jumelle n'a de genou.
   - Garder l'exclusion de la cellule elle-même (`exclure`). `masquer_jumeaux` doit masquer aussi ces colonnes pour le
     modèle « seul » : vérifier `COL_JUMEAUX`.
   - Succès : le biais de la classe avant → après baisse (+3,17 aujourd'hui) sans dégrader avant → avant (1,53).
   - Variante plus risquée : une référence « en deux temps » (loi en racine jusqu'au genou attendu, puis pente `p_k`).
2. **Modèle « seul » (conditions absentes).** Juger sur `--decoupe condition` ; environ 0,03 de MAE A gagné sur le test
   par dixième gagné sur la découpe par condition.
   - Réglages et retrait de variables qui identifient une cellule.
   - `monotone_constraints` LightGBM sur les variables physiques sûres, comme `indice_depot` (croissant vers plus de
     chute). Le biais de +3,0 en charge 5C/3 vient de là.
   - Genou de population : petit modèle hors bloc, qui prédit SoH et EFC du genou à partir des variables de condition,
     utilisé comme variable.
   - Voisines réservées au modèle « seul ». Elles ont échoué dans le modèle principal (2,70 contre 2,56), mais ce
     n'est pas le même usage.
3. **Pas de jumelles trop tôt.** Exiger un minimum de lignes normales, par exemple `n_normales ≥ 3`, avant d'émettre
   une clé dans `cle_condition`, ou reconnaître une clé partielle (bain seul). Gain faible (0,01 à 0,03).
4. **Domaines B et C** : 19 % de l'erreur pour 12 % du poids, gain incertain. Le modèle « seul » pour B et C a déjà
   échoué (2,52 contre 2,47). À ne faire qu'après 1 et 2.

**Ne pas faire** :
- décalage global : la médiane de l'erreur est déjà ≈ 0 ;
- mélange avec la prédiction des jumelles : 2,13 contre 2,08 ;
- plus d'arbres : 2,453 à 300 arbres, 2,440 à 400 ;
- travail sur le bain ou la fenêtre de SoC : l'erreur y est déjà homogène.

**Risque non mesurable** : des cellules calendaires dans le test (moins de 0,5 EFC/jour, hypothèse K-06). Vérifier que
les prédictions restent raisonnables pour une cellule qui cycle très peu.

## 5. Reproduire (depuis `gradient_boosting/`)

```
P='{"num_leaves": 63, "min_data_in_leaf": 300, "num_threads": 3}'
R='{"num_leaves": 15, "min_data_in_leaf": 1000, "feature_fraction": 0.5, "lambda_l2": 10}'
B=(--cibles residu --arbres 400 --sacs 3 --part-cellules 0.8 --aiguillage --params "$P" \
   --params-seul "$R" --sacs-seul 1 --part-seul 1.0)
python valider.py --decoupe cellule   "${B[@]}" --oof cache/oof_cellule.parquet   --sortie journaux/oof_cellule.csv
python valider.py --decoupe condition "${B[@]}" --oof cache/oof_condition.parquet --sortie journaux/oof_condition.csv
python analyse_erreurs/analyse_erreurs.py     # figures/, tables/, chiffres.json, cellules.csv (≈ 15 s)
python analyse_erreurs/jumelles_pures.py      # jumelles_pures.json (après analyse_erreurs.py)
cd analyse_erreurs && lualatex analyse_erreurs.tex && lualatex analyse_erreurs.tex
```

Les deux validations prennent environ 10 minutes chacune et peuvent tourner en parallèle (3 threads chacune). Lancer
avec bash : en zsh, `"${B[@]}"` est indispensable. Dépendances : celles de l'entraînement, plus matplotlib.
