# Prédiction du SoH futur : modèle hybride (physique + LightGBM + réseau de neurones)

Challenge IA Pau 2026, sujet Daher. Ce dossier contient tout le pipeline : variables,
validation croisée, entraînement final et soumission.

## 1. Principe

Pour une origine (historique connu) et une cible (EFC futur `e_t`), la prédiction est :

```
SoH(e_t) = s* - chute_ref + y
```

| terme | définition |
|---|---|
| `s*`, `e*` | SoH et EFC du dernier check-up connu à l'origine (ancrage) |
| `h` | horizon `e_t - e*` |
| `chute_ref` | `r0 · phi · h` : chute prévue par une loi de perte en racine de l'EFC |
| `r0` | pente de perte sur les 4 derniers check-ups (plancher 0,002 point/EFC) ; pente de population si moins de 3 check-ups |
| `phi` | ralentissement prévu par la loi en racine : `(√(e*+h) − √e*) / (h · p)`, où `p` est la pente de `√e` sur la fenêtre de `r0` |
| `y` | correction apprise (cible « résidu », en points de SoH) : mélange de LightGBM et d'un petit réseau de neurones (MLP) |

La physique fournit une référence robuste (ancrage + loi en racine). Les modèles appris
ne donnent que l'écart à cette référence : accélération en fin de vie (genou), effet de la
température, du courant de charge, de la fenêtre de SoC, etc. Deux modèles de nature
différente apprennent cet écart, LightGBM (arbres) et un MLP (réseau de neurones), et la
soumission les mélange : `y = (1 − w) · LightGBM + w · MLP`.

## 2. Variables (uniquement les 27 caractéristiques du challenge)

Toutes sont calculées par `submission/variables.py`, à partir de l'historique jusqu'à
l'origine. Le même code sert à l'entraînement et à l'inférence.

| groupe | exemples |
|---|---|
| check-ups | `s*`, `e*`, nombre de CU, pentes récente / globale / sur 2 CU, accélération, détecteur de genou (pente récente / pente prévue par la loi en racine) |
| condition d'essai | température du bain (médiane de `t_min`), courants de charge et de décharge reconstruits (système à deux inconnues à partir de `charge_Ah`, `discharge_Ah`, `i_rms`, durée active), fenêtre de SoC, profil (cycles ou profil de conduite), capacité implicite (repère le domaine) |
| indicateurs physiques | indice de dépôt de lithium `C_charge · 2^((25−T)/10) · (1 + 1[SoC max = 100 %])`, dose calendaire d'Arrhenius `A(T) · (√(t+Δt) − √t)` |
| dérives de santé | évolution de la durée par EFC, de `v_std` et de `i_rms` entre le début et les lignes récentes |
| horizon | `h`, `phi`, `chute_ref`, `s* − chute_ref`, horizon en jours |
| cellules jumelles | trajectoires des cellules du train ayant la même condition d'essai (domaine A) : chute prévue alignée sur le SoH, sur l'EFC, ou avec étirement du temps |

Pour les cellules jumelles, la condition d'essai de la cellule est reconnue à partir
de ses premières lignes ; les trajectoires SoH(EFC) des cellules du train de même
condition sont stockées dans `submission/jumeaux.npz`. À l'entraînement, une cellule
n'est jamais sa propre jumelle.

## 3. Apprentissage

- Couples (origine, cible) construits comme le protocole du serveur : origines toutes
  les 8 lignes, cibles toutes les 8 lignes après l'origine, EFC cible > EFC origine.
- Tirage d'au plus 4 000 couples par cellule ; poids `1 / (nombre de couples de la
  cellule)` : chaque cellule pèse autant, comme dans la MAE macro du serveur.
- Objectif L1 : la perte d'apprentissage est exactement l'erreur absolue en points de
  SoH, donc la métrique du serveur.
- Deux ensembles de modèles :

| modèle | utilisé pour | réglages | ensemble |
|---|---|---|---|
| principal (avec jumelles) | toutes les cellules, sauf le cas ci-dessous | 63 feuilles, 300 couples min. par feuille, taux 0,03, 400 arbres | 5 modèles, chacun sur 80 % des cellules A tirées au hasard + toutes les cellules B et C |
| « seul » (sans variables de jumelles) | cellules du domaine A dont la condition est absente du train | 15 feuilles, 1 000 couples min. par feuille, 50 % des variables par arbre, L2 = 10, 500 arbres | 3 modèles (graines différentes), toutes les cellules |

  L'ensachage par cellule réduit le sur-apprentissage d'une cellule particulière. Il est
  stratifié : les domaines B et C (10 et 6 cellules) sont gardés en entier, sinon chaque
  modèle en voit trop peu.

- Réseau de neurones (MLP), entraîné sur les mêmes couples, la même cible et la même
  perte L1 (`ameliorations/p3_mlp.py`, `ameliorations/entrainer_mlp.py`) :
  - entrées : les 65 variables, chacune ramenée dans [−1, 1] par sa fonction de
    répartition sur le train (64 quantiles, bornée) ; une variable manquante vaut 0 et
    allume une entrée « manquant » ;
  - 3 couches cachées (256, 128, 64 neurones), activation SiLU, abandon de 10 % ;
  - AdamW, 20 époques, lots de 2 048 couples tirés pour que chaque cellule pèse autant ;
  - deux variantes, comme LightGBM : « principal » et « seul » (sans variables de
    jumelles), 4 réseaux moyennés chacune, toutes les cellules.
- Mélange : part du MLP de 30 % pour le domaine A (avec ou sans jumelles), de 20 % pour
  les domaines B et C. Seul, le MLP est moins bon que LightGBM (2,83 contre 2,43) ; c'est
  le mélange qui gagne, car les deux modèles ne se trompent pas aux mêmes endroits.
- Prédiction bornée entre 30 % et `s* + 0,5`, puis, pour chaque origine, rendue non
  croissante avec l'EFC cible par projection isotone (algorithme PAV : la suite non
  croissante la plus proche des prédictions, au sens des moindres carrés).

## 4. Validation

Deux découpes, chacune en 5 blocs :

- **par cellule** (blocs stratifiés par domaine) : la cellule de validation est nouvelle,
  mais sa condition d'essai peut exister dans le train ;
- **par condition** (domaine A) : toutes les cellules d'une condition sont dans le même
  bloc, donc la condition est inconnue à la validation.

Chaque cellule de validation est notée sur ses couples (jusqu'à 30 000 tirés au hasard),
puis la MAE est moyennée par cellule, comme sur le serveur. Les domaines sont repérés par
la capacité implicite : A ≈ 3,0 Ah (115 cellules), B ≈ 2,5 Ah (10), C ≈ 5,0 Ah (6).

MAE macro (points de SoH), découpe par cellule :

| version | toutes | A | B | C |
|---|---|---|---|---|
| référence linéaire (ancrage + pente récente) | 9,25 | 9,59 | 7,46 | 5,66 |
| référence en racine (ancrage + loi en racine) | 6,40 | 6,59 | 5,25 | 4,71 |
| LightGBM, variables physiques | 2,72 | 2,55 | 3,81 | 4,31 |
| + cellules jumelles | 2,56 | 2,40 | 3,62 | 3,94 |
| jumelles + ensachage simple (3 modèles, 80 % de toutes les cellules) | 2,54 | 2,35 | 3,44 | 4,57 |
| jumelles + ensachage stratifié (80 % des cellules A, B et C en entier) | 2,49 | 2,32 | 3,37 | 4,34 |
| **configuration LightGBM finale** : jumelles + ensachage stratifié + aiguillage | **2,44** | **2,26** | 3,37 | 4,34 |

(validation de cette configuration faite avec 3 modèles principaux et 1 modèle « seul » ;
la soumission en moyenne 5 et 3.)

Mélange avec le MLP, projection isotone comprise (détail dans `AMELIORATIONS.md`) :

| validation | LightGBM seul | LightGBM + MLP | cellules améliorées / dégradées |
|---|---|---|---|
| par cellule, graine 0 | 2,430 | **2,331** | 81 / 48 |
| par cellule, graine 1 | 2,500 | **2,373** | 77 / 52 |
| par condition, domaine A | 3,548 | **3,341** | 93 / 37 (toutes cellules) |

Le gain est le plus fort sur les cellules A sans jumelle (3,08 → 2,76 en validation par
cellule) ; il vaut 0,05 à 0,07 point sur les cellules A avec jumelles.

Domaine A, découpe par condition (condition absente du train) :

| version | A |
|---|---|
| modèle avec jumelles (jumelles absentes) | 4,66 |
| modèle sans jumelles, mêmes réglages | 3,67 |
| modèle sans jumelles, régularisé | 3,54 |
| modèle sans jumelles, régularisé, mélangé au MLP sans jumelles (retenu) | 3,34 |

Les erreurs sur conditions absentes viennent surtout de la charge rapide (5C/3) à 0 et
10 °C : ces cellules meurent en moins de 200 EFC par dépôt de lithium, ce qui est
difficile à prévoir sans cellule de même condition.

Pistes écartées après validation : conditions voisines comme pseudo-jumelles (2,70 au
lieu de 2,56), régularisation forte du modèle principal (2,64), prédictions forcées
décroissantes par minimum cumulé (+0,01 à +0,02), cible « ratio » au lieu de « résidu »
(2,69 au lieu de 2,57 avec jumelles), ensachage du modèle « seul » (2,47 au lieu de 2,44),
modèle « seul » pour les domaines B et C (2,52 au lieu de 2,47).

Genou des jumelles (`amelioration_genou/`, document PDF et résumé `amelioration_genou.md`) :
variables de genou des jumelles, référence = chute des jumelles, référence décalée par le
surplus de genou, pseudo-jumelles pour B et C, taux d'apprentissage 0,02 : toutes moins
bonnes que la configuration finale (2,45 à 2,63 contre 2,44). Le modèle voit déjà le genou
des jumelles à travers leur chute alignée sur le SoH. En revanche, la projection isotone
des prédictions de chaque origine gagne 0,010 point en validation croisée (2,440 → 2,430,
111 cellules sur 131 améliorées, aucune dégradée) : elle est dans la soumission.
Attention au bruit : la même configuration relancée avec une autre graine donne 2,512
au lieu de 2,440 ; un écart de moins de 0,05 point se confirme avec une seconde graine.

**Test de bout en bout** avec l'évaluateur officiel (`evaluate_submissions.py`) : modèles
entraînés sans 26 cellules mises de côté (20 % de chaque domaine), puis évalués sur ces
26 cellules (4 128 origines, 546 948 couples) :

| soumission | MAE macro | A | B | C | temps d'inférence |
|---|---|---|---|---|---|
| LightGBM sans projection isotone | 2,44 | | | | |
| LightGBM + projection isotone | 2,42 | 2,42 | 2,23 | 2,78 | 169 s |
| **LightGBM + MLP + projection isotone (soumission)** | **2,26** | 2,29 | 1,82 | 2,44 | 199 à 225 s |

Environ 50 ms par origine sur un portable, loin de la limite d'une heure du serveur.

Moyenner 10 modèles principaux au lieu de 5 a été testé (`amelioration_genou/`) : 0,003 point
de mieux en validation croisée (moyenne de deux graines), 2,447 au lieu de 2,421 au test de
bout en bout, pour un calcul doublé. Non retenu.

Dernière série d'essais (`AMELIORATIONS.md`) : corriger les prédictions par l'erreur passée
du modèle sur la cellule (−0,01, rejeté) ; mélanger le modèle principal et le modèle
« seul » (−0,005, rejeté) ; mélanger LightGBM et un MLP (−0,10 à −0,13, retenu).

## 5. Fichiers

| fichier | rôle |
|---|---|
| `submission/submission.py` | interface du serveur (`load_model`, `predict`) |
| `submission/variables.py` | toutes les variables (partagé avec l'entraînement) |
| `submission/arbres.py` | évaluation des arbres LightGBM en numpy (pas de dépendance à lightgbm) |
| `submission/reseau.py` | évaluation des réseaux de neurones en numpy (pas de dépendance à torch) |
| `submission/foret.npz` | LightGBM principal (5 modèles moyennés) |
| `submission/foret_seul.npz` | LightGBM sans jumelles (cellules A dont la condition est absente du train) |
| `submission/reseau.npz` | MLP principal (4 réseaux moyennés) |
| `submission/reseau_seul.npz` | MLP sans jumelles (4 réseaux moyennés) |
| `submission/jumeaux.npz` | trajectoires SoH(EFC) des cellules du train, par condition d'essai |
| `submission/modele.json` | colonnes, cible, pente de population, parts du mélange, réglages |
| `submission/README.md` | courte documentation de la soumission (demandée par le règlement) |
| `submission/requirements.txt` | `numpy>=1.24` (versions testées en commentaire, fichier en ASCII) |
| `paires.py` | table des origines et couples (origine, cible) |
| `valider.py` | validation croisée |
| `entrainer.py` | entraînement final de LightGBM et export de la soumission |
| `ameliorations/entrainer_mlp.py` | entraînement final des MLP : part d'une soumission LightGBM et y ajoute les réseaux |
| `ameliorations/` | dernière série d'essais : erreur passée, mélange principal / seul, MLP (scripts `p1_`, `p2_`, `p3_`, sources de `submission.py` et `reseau.py` dans `code/`) |
| `AMELIORATIONS.md` | suivi de ces essais : idée, commandes, résultats, décision |
| `creer_validation.py` | jeu de test local (20 % des cellules) pour l'évaluateur officiel |
| `journaux/` | sorties des validations croisées et des tests de bout en bout |
| `analyse_erreurs/` | analyse des erreurs à partir des prédictions hors bloc (`valider.py --oof`) : script, figures, document PDF et résumé `analyse_erreurs.md` |
| `amelioration_genou/` | audit du modèle (équivalence serveur / entraînement, cas limites), variables de genou des jumelles (code expérimental dans `experimental/`), projection isotone : scripts, document PDF et résumé `amelioration_genou.md` |

## 6. Reproduire

Réglages retenus (à reprendre tels quels) :

```
P='{"num_leaves": 63, "min_data_in_leaf": 300}'
R='{"num_leaves": 15, "min_data_in_leaf": 1000, "feature_fraction": 0.5, "lambda_l2": 10}'
OPTS="--cible residu --arbres 400 --graines 5 --part-cellules 0.8 --aiguillage \
      --arbres-seul 500 --graines-seul 3 --part-seul 1.0"

# validation croisée de la configuration finale
python valider.py --decoupe cellule --cibles residu --arbres 400 --sacs 3 --part-cellules 0.8 \
       --aiguillage --params "$P" --params-seul "$R" --sacs-seul 1 --part-seul 1.0

# soumission, étape 1 : LightGBM sur toutes les cellules du train (écrit submission/)
python entrainer.py $OPTS --params "$P" --params-seul "$R"
# soumission, étape 2 : MLP sur toutes les cellules, ajoutés à une copie de submission/
python ameliorations/entrainer_mlp.py --base submission --sortie ameliorations/soumission_mlp
# puis copier ameliorations/soumission_mlp/ dans submission/

# test de bout en bout sur 20 % des cellules mises de côté
python creer_validation.py
python entrainer.py $OPTS --params "$P" --params-seul "$R" \
       --exclure validation_locale/test.parquet --sortie essai_local/final
python ameliorations/entrainer_mlp.py --base essai_local/final \
       --exclure validation_locale/test.parquet --sortie essai_local/mlp_test/final_mlp
python ../evaluate_submissions.py --data-dir validation_locale --submissions essai_local/mlp_test
```

Environ 5 minutes pour `entrainer.py` et 6 minutes pour `entrainer_mlp.py` sur un portable
(10 cœurs).

Dépendances d'entraînement : numpy, pandas, pyarrow, lightgbm, scikit-learn, et torch pour
les MLP.
Dépendance de la soumission : numpy seulement.

## 7. Règles respectées

- Aucune donnée externe : le modèle n'apprend que sur `train.parquet`. L'article
  source du domaine A a seulement servi à comprendre la physique (choix des variables).
- Les données du challenge ne quittent pas ce dossier. `submission/jumeaux.npz` contient
  des trajectoires tirées du train : la soumission ne doit être envoyée qu'au serveur du
  challenge (pas de dépôt public).
- Licences : numpy, pandas, pyarrow, scikit-learn, torch (BSD), lightgbm (MIT).
