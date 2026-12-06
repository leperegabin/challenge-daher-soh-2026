# Améliorations testées (dernière ligne droite, samedi 5 décembre 2026)

Suivi des pistes testées après `amelioration_genou/`. Une section par piste : idée, ce qui a
été lancé, résultats, décision. La soumission (`submission/`) n'est modifiée que si un gain
est confirmé (deux graines, puis test de bout en bout).

**En bref.**

| piste | gain en validation par cellule (graines 0 / 1) | décision |
|---|---|---|
| 1. Corriger par l'erreur passée du modèle sur la cellule | −0,010 / −0,009 | rejetée |
| 2. Mélanger le modèle principal et le modèle « seul » | −0,005 / −0,005 | rejetée |
| 3. Mélanger LightGBM et un réseau de neurones (MLP) | −0,099 / −0,127 | **retenue**, dans `submission/` |
| 4. Entraîner le MLP deux fois plus longtemps (40 époques) | −0,006 / −0,003 de plus que la piste 3 | rejetée |

Test de bout en bout avec l'évaluateur officiel (26 cellules mises de côté) : 2,421 → 2,263.

Tout le code de ces essais est dans `ameliorations/`. Les commandes se lancent depuis
`gradient_boosting/`, avec l'environnement d'entraînement (pandas, numpy, lightgbm,
scikit-learn).

**Référence** : prédictions hors bloc de la configuration finale à 3 modèles principaux,
validation croisée par cellule, bornes puis projection isotone.

| graine | fichier | toutes | A | B | C | A avec jumelles (93) | A sans jumelle (22) |
|---|---|---|---|---|---|---|---|
| 0 | `cache/oof_genou_g0_temoin.parquet` | 2,430 | 2,250 | 3,355 | 4,342 | 2,053 | 3,082 |
| 1 | `cache/oof_genou_g0_graine1.parquet` | 2,500 | 2,286 | 3,539 | 4,854 | 2,090 | 3,115 |

« Mieux / pire » : nombre de cellules dont la MAE change de plus de 0,005 point (sur 131).

---

## Piste 1 — Corriger par l'erreur passée du modèle sur la cellule : rejetée

**Idée.** À l'origine I, les cibles d'EFC inférieur au dernier CU sont « résolues » : on
connaît leur SoH (interpolation linéaire entre les CU déjà mesurés). Les prédictions faites
pour elles depuis des origines plus anciennes donnent l'erreur de vitesse du modèle sur cette
cellule : ρ = Σ(chute réelle − chute prédite) / Σ horizons, sur une fenêtre récente. On
corrige alors la prédiction : chute corrigée = chute prédite + b · ρ · h. C'est l'erreur
restante identifiée dans `amelioration_genou/` (cellule en avance ou en retard). À
l'inférence, il aurait fallu garder en mémoire les prédictions des origines précédentes de la
cellule (l'évaluateur envoie les origines dans l'ordre).

**Lancé.** Aucun entraînement : tout vient des prédictions hors bloc.

```
python ameliorations/p1_erreur_passee.py groupes   # grille fenêtre × b, par groupe
python ameliorations/p1_erreur_passee.py final     # avec isotone, comparaison appariée
```

Sorties : `ameliorations/p1_groupes.txt`, `ameliorations/p1_final.txt`.
Fenêtre f : cibles résolues et origines passées situées après f × (EFC du dernier CU).

**Résultats** (écart à la référence, avec isotone) :

| réglage | appliqué à | graine 0 | mieux / pire | graine 1 | mieux / pire |
|---|---|---|---|---|---|
| f = 0,85 ; b = 0,15 | toutes | −0,010 | 34 / 26 | −0,009 | 34 / 29 |
| f = 0,75 ; b = 0,15 | toutes | −0,008 | 35 / 41 | −0,012 | 37 / 41 |
| f = 0,75 ; b = 0,25 | toutes | +0,005 | 33 / 51 | −0,003 | 33 / 47 |
| f = 0,75 ; b = 0,25 | C seul | −0,020 | 3 / 3 | −0,025 | 4 / 2 |
| f = 0,75 ; b = 0,15 | B et C | −0,016 | 10 / 5 | −0,020 | 9 / 7 |

- Domaine A : aucun gain, quel que soit le réglage (2,250 → 2,248 au mieux). Le modèle
  n'a pas d'erreur de vitesse persistante qu'il ne connaisse déjà.
- Domaine C : 4,34 → 3,91 (graine 0), 4,85 → 4,30 (graine 1), mais sur 6 cellules dont 3
  ou 4 seulement s'améliorent, avec un réglage choisi après coup.
- Domaine B : sans effet net (3,36 → 3,27 à 3,42 selon le réglage).

**Décision : rejetée.** Appliquée partout, la correction gagne 0,01 point, sous le seuil
de 0,02. Limitée à C, elle atteint 0,02, mais ce gain repose sur 3 ou 4 cellules et il
imposerait un `predict` qui garde un état d'une origine à l'autre : trop de risque pour la
soumission au regard du gain.

**Piège rencontré.** Une première version donnait B à 1,96 : les couples sans passé résolu
recevaient une prédiction non finie et sortaient de la moyenne. `outils.par_cellule` refuse
maintenant toute prédiction non finie.

---

## Piste 2 — Mélanger le modèle principal et le modèle « seul » : rejetée

**Idée.** Les deux modèles sont déjà entraînés et de nature différente (avec ou sans
variables de jumelles, régularisation différente). Prédiction = (1 − w) × modèle choisi par
l'aiguillage + w × l'autre modèle.

**Lancé.** Aucun entraînement.

```
python ameliorations/p2_melange_seul.py
```

**Résultats** (écart à la référence, w appliqué à toutes les cellules) :

| w | graine 0 | mieux / pire | graine 1 | mieux / pire |
|---|---|---|---|---|
| 0,1 | −0,005 | 60 / 58 | −0,005 | 58 / 65 |
| 0,2 | +0,008 | 56 / 72 | +0,008 | 54 / 72 |
| 0,3 | +0,038 | 52 / 79 | +0,039 | 52 / 77 |
| 0,5 | +0,143 | 45 / 85 | +0,144 | 44 / 85 |

Par groupe, le meilleur cas est w = 0,1 sur les cellules A avec jumelles : −0,007 et
−0,009. B et C se dégradent dès w = 0,1.

**Décision : rejetée.** Gain maximal de 0,009 point, sous le seuil de 0,02, avec autant
de cellules dégradées qu'améliorées.

---

## Piste 3 — Réseau de neurones (MLP) mélangé à LightGBM : retenue

**Idée.** Entraîner un petit réseau sur la même cible (« résidu ») et les mêmes variables que
LightGBM, puis mélanger les deux corrections : correction = (1 − w) × LightGBM + w × MLP. Le
réseau donne une réponse lisse là où les arbres font des marches ; les deux modèles ne se
trompent pas aux mêmes endroits.

**Le réseau.**
- Entrées : les 65 variables de `variables.py`. Chacune est ramenée dans [−1, 1] par sa
  fonction de répartition mesurée sur le train (64 quantiles, linéaire par morceaux, bornée :
  pas d'extrapolation hors du train). Une variable manquante vaut 0 et allume une entrée
  « manquant ».
- 3 couches cachées (256, 128, 64 neurones), activation SiLU, abandon de 10 %.
- Apprentissage : perte L1, AdamW (taux 0,003 avec un cycle, décroissance des poids 0,001),
  20 époques, lots de 2 048 couples tirés pour que chaque cellule pèse autant.
- Deux variantes, comme pour LightGBM : « principal » (toutes les variables) et « seul »
  (variables des jumelles masquées). Même aiguillage que LightGBM.
- Un seul réglage a été essayé : aucune recherche d'hyperparamètres.

**Lancé.** `p3_mlp.py` reconstruit exactement les couples de `valider.py` (même générateur
aléatoire), entraîne 2 réseaux par variante et par bloc, et écrit leurs prédictions hors
bloc. Environnement d'entraînement + torch.

```
python ameliorations/p3_mlp.py --decoupe cellule   --graine 0 --sortie cache/mlp_cellule_g0.parquet
python ameliorations/p3_mlp.py --decoupe cellule   --graine 1 --sortie cache/mlp_cellule_g1.parquet
python ameliorations/p3_mlp.py --decoupe condition --graine 0 --sortie cache/mlp_condition_g0.parquet
python ameliorations/p3_partenaires.py cache/oof_genou_g0_temoin.parquet cache/mlp_cellule_g0.parquet   # quel MLP, quel poids, par groupe
python ameliorations/p3_regle.py cache/oof_genou_g0_temoin.parquet cache/mlp_cellule_g0.parquet 0.3 0.3 0.2
```

Sorties : `ameliorations/p3_*.txt` (une par commande). Durée : 8 à 9 minutes par passage de
`p3_mlp.py` sur un portable.

**Résultats du MLP seul** (validation par cellule, graine 0). Il est moins bon que
LightGBM : 2,83 contre 2,43. Sans variables de jumelles, il est en revanche meilleur que le
LightGBM « seul » sur l'ensemble des cellules A : 2,63 contre 2,82, et leur moyenne donne
2,40. Les deux modèles « seul » sont donc très complémentaires.

**Résultats du mélange** (bornes et projection isotone comprises). Règle retenue : part du
MLP de 30 % pour le domaine A (avec ou sans jumelles) et de 20 % pour les autres domaines.

| validation | LightGBM | mélange | écart | mieux / pire |
|---|---|---|---|---|
| par cellule, graine 0 | 2,430 | 2,331 | −0,099 | 81 / 48 |
| par cellule, graine 1 | 2,500 | 2,373 | −0,127 | 77 / 52 |
| par condition (A, conditions absentes du train) | 3,548 | 3,341 | −0,207 | 93 / 37 (toutes cellules) |

Par groupe (validation par cellule, graines 0 et 1) :

| groupe | LightGBM | mélange |
|---|---|---|
| A avec jumelles (93) | 2,053 / 2,090 | 1,999 / 2,017 |
| A sans jumelle (22) | 3,082 / 3,115 | 2,757 / 2,760 |
| B (10) | 3,355 / 3,539 | 3,296 / 3,471 |
| C (6) | 4,342 / 4,854 | 4,311 / 4,639 |

Choix des poids : le résultat varie de moins de 0,01 point entre 20 et 40 % de MLP
(`p3_regle_cellule_g*.txt`). Pour les cellules sans jumelle, 40 % est un peu meilleur en
validation par cellule (2,73) et 30 % en validation par condition (3,34 contre 3,37) : on
garde 30 %, la validation par condition étant celle qui imite ce cas. Pour B et C, au-delà
de 30 % le domaine B se dégrade.

**Test de bout en bout** (`evaluate_submissions.py`, 26 cellules mises de côté, LightGBM et
MLP entraînés sans elles ; 4 réseaux par variante) :

| soumission | MAE macro | A | B | C | temps |
|---|---|---|---|---|---|
| LightGBM (référence) | 2,421 | 2,423 | 2,225 | 2,784 | 169 s |
| LightGBM + MLP (30 / 30 / 20 %) | 2,263 | 2,294 | 1,815 | 2,438 | 199 à 225 s |

```
python ameliorations/entrainer_mlp.py --base essai_local/final \
    --exclure validation_locale/test.parquet --sortie essai_local/mlp_test/final_mlp
python ../evaluate_submissions.py --data-dir validation_locale --submissions essai_local/mlp_test
```

**Décision : retenue.** Gain de 0,10 et 0,13 point aux deux graines, de 0,21 point sur les
conditions absentes du train, et de 0,16 point au test de bout en bout. L'inférence reste en
numpy pur (`reseau.py`, 70 lignes) et coûte environ 20 % de temps en plus.

**Mise en soumission.**

```
python ameliorations/entrainer_mlp.py --base submission --sortie ameliorations/soumission_mlp
```

Le script copie la soumission LightGBM, y ajoute `reseau.py`, le nouveau `submission.py`
(sources dans `ameliorations/code/`), les poids `reseau.npz` et `reseau_seul.npz` (4 réseaux
chacun, entraînés sur les 131 cellules), et inscrit les parts du mélange dans `modele.json`.
Il vérifie que l'évaluation numpy reproduit torch (écart mesuré : 9e-6 point).

**Contrôles de la soumission candidate** (tous passés) :

| contrôle | résultat | fichier |
|---|---|---|
| numpy reproduit torch | écart maximal 9e-6 point | `ameliorations/p3_final_entrainement.txt` |
| serveur rejoué = pipeline d'entraînement (26 cellules, 546 948 couples) | mêmes couples, écart maximal 4e-4 point (arrondi JSON) | `ameliorations/audit_mlp_test.json` |
| cas limites (13 cas × 2 cellules) | 26 sur 26, prédictions non croissantes | `ameliorations/audit_mlp_final.json` |
| Python 3.13.9 du serveur, évaluateur sans lanceur (venv + pip) | s'exécute, MAE 1,0170708043190573 | |
| Python 3.11 / 3.12 / 3.13.9, numpy 1.24.4 à 2.5.5, pandas 1.5.3 à 3.1.2 | même MAE à 1e-13 près | |

(Le 1,017 est mesuré sur 6 cellules vues à l'entraînement : il sert à comparer les
versions, pas à estimer le niveau du modèle.)

`amelioration_genou/audit.py` sait maintenant rejouer le mélange (option `melange` lue dans
`modele.json`).

---

## Piste 4 — MLP entraîné plus longtemps (40 époques au lieu de 20) : rejetée

**Idée.** Le gain de la piste 3 varie peu avec la part du MLP dans le mélange : un MLP
mieux entraîné pourrait rapporter davantage. Seul le nombre d'époques change (le cycle du
taux d'apprentissage s'étire sur 40 époques).

**Lancé.** Mêmes blocs, mêmes couples et mêmes graines que la piste 3 ; les deux graines en
parallèle (23 minutes).

```
python ameliorations/p3_mlp.py --decoupe cellule --graine 0 --epoques 40 --sortie cache/mlp_cellule_g0_e40.parquet
python ameliorations/p3_mlp.py --decoupe cellule --graine 1 --epoques 40 --sortie cache/mlp_cellule_g1_e40.parquet
python ameliorations/p4_comparer_mlp.py cache/oof_genou_g0_temoin.parquet cache/mlp_cellule_g0.parquet cache/mlp_cellule_g0_e40.parquet
python ameliorations/p4_comparer_mlp.py cache/oof_genou_g0_graine1.parquet cache/mlp_cellule_g1.parquet cache/mlp_cellule_g1_e40.parquet
```

Sortie : `ameliorations/p4_comparaison_e40.txt`.

**Résultats** (règle 30 / 30 / 20 %, isotone comprise ; écart et cellules mieux / pire
mesurés par rapport au mélange de la piste 3) :

| graine | MLP seul, 20 → 40 époques | mélange, 20 époques | mélange, 40 époques | écart | mieux / pire |
|---|---|---|---|---|---|
| 0 | 2,826 → 2,773 | 2,331 | 2,325 | −0,006 | 68 / 56 |
| 1 | 2,788 → 2,784 | 2,373 | 2,370 | −0,003 | 64 / 60 |

Par groupe, seul B bouge un peu (3,296 → 3,269 et 3,471 → 3,447) ; A est inchangé à 0,003
point près. Donner une part plus grande au MLP de 40 époques (40 ou 50 % en A) ne fait pas
mieux : +0,002 / −0,001 puis +0,028 / +0,023.

**Décision : rejetée.** Gain de 0,003 à 0,006 point, sous le seuil de 0,02, pour un
entraînement deux fois plus long. Le MLP seul progresse à peine : la durée d'entraînement
n'est pas ce qui le limite. La soumission garde les réseaux de 20 époques.

---

## État final (samedi 5 décembre, 13 h)

- `submission/` contient la soumission LightGBM + MLP (copie exacte de
  `ameliorations/soumission_mlp/`). Les fichiers LightGBM (`foret*.npz`, `jumeaux.npz`,
  `variables.py`, `arbres.py`) n'ont pas changé. Ajouts : `reseau.py`, `reseau.npz`,
  `reseau_seul.npz` ; modifiés : `submission.py`, `modele.json` (clés `melange` et `mlp`),
  `README.md`.
- Archive à envoyer : `rendu/soumission_samedi.zip` (4,6 Mo).
- Repli : `rendu/soumission_lightgbm_seul.zip` et `amelioration_genou/soumission_reference/`
  gardent la soumission précédente (LightGBM seul, 2,421 au test de bout en bout).
- `entrainer.py` copie aussi `reseau.py` quand il écrit dans un autre dossier.

| mesure | avant | après |
|---|---|---|
| validation par cellule, graine 0 / graine 1 | 2,430 / 2,500 | 2,331 / 2,373 |
| validation par condition, domaine A | 3,548 | 3,341 |
| test de bout en bout (26 cellules, évaluateur officiel) | 2,421 | 2,263 |

## Pistes non lancées

- Autres tailles de MLP (plus large, plus profond) : non essayé. La piste 4 montre que
  doubler l'entraînement ne change presque rien au mélange ; rien n'indique qu'une autre
  taille ferait mieux.
- Partenaire « moyenne du MLP principal et du MLP seul » pour les cellules A avec
  jumelles : −0,007 à −0,014 point sur ce groupe (`p3_partenaires_g*.txt`), trop peu pour
  compliquer la règle.
- Arbres plus aléatoires (`extra_trees`), plus de couples par cellule : gain attendu faible.
