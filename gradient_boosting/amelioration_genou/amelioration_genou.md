# Audit et genou des jumelles (notes pour IA)

Contexte : challenge IA Pau 2026, sujet Daher. Modèle de départ = LightGBM hybride de `gradient_boosting/`
(`README.md`), CV par cellule 2,440. Tâche demandée le 2026-12-05 :
1. vérifier que le modèle actuel fonctionne et que rien n'a été oublié ;
2. donner au modèle la position du genou des cellules jumelles (piste n° 1 de `analyse_erreurs/analyse_erreurs.md`).

**Résumé.** Audit : ok (équivalence serveur/entraînement, cas limites, versions). Genou des jumelles : 8 variantes (g1, g2, g5, g6, g7, g9, g10, g11),
aucune ne bat le témoin (A : +0,01 à +0,22 ; g1 confirmé à 2 graines) ; le modèle voit déjà le genou via
`jum_chute_soh`. Retenu : projection isotone des prédictions de chaque origine (CV −0,010 ; évaluateur officiel 2,4350 →
2,4214), sans réentraînement. Non retenu : 10 modèles au lieu de 5 (−0,003, calcul ×2,35). Bruit d'une graine à
l'autre : 0,07 (surtout B, C) ; niveau CV réel de la soumission ≈ 2,453 (moyenne de 2 graines).
Document : `amelioration_genou.pdf` (17 p.).

## 1. Audit du modèle actuel (soumission `essai_local/final`, entraînée sans les 26 cellules de test local)

- `amelioration_genou/audit.py` :
  - `--partie limites` : 13 cas limites sur la cellule de test la plus longue (4 778 lignes) et la plus courte (39) ;
  - `--partie equivalence` : rejoue le protocole du serveur (JSON 15 chiffres, historique cumulé, deepcopy) et
    compare à `paires.Couples` + `Foret`, couple par couple.
- Résultats (`audit_limites.json`, `audit_equivalence.json`) :
  - 26 cellules, 546 948 couples, mêmes couples des deux côtés ;
  - écart max ≤ 4e-14 pour 25 cellules ; 6e-4 pour une origine (32) de `cell_cb39a472…`, à cause de l'arrondi JSON
    (entrées modifiées de ~1e-16, une variable sur un seuil d'arbre) ;
  - 13 cas limites ok × 2 cellules ; 7 ms par prédiction sur 4 778 lignes.
- `submission/arbres.py` : `Foret.predict(X, bloc=2000)` traite les lignes par blocs. Avant : tableaux
  (arbres × lignes), 7,5 Go pour 70 000 couples dans l'audit (jamais le cas sur le serveur : ≤ quelques centaines de
  cibles par appel). Résultats identiques.
- Versions : évaluateur officiel sur 6 cellules (`scratchpad compat.sh`, données = 2 plus courtes + 1 moyenne par
  domaine + la plus longue du test local) : MAE 2,309580170474301 (Py 3.12 / numpy 2.5.5 / pandas 3.1.2),
  2,309580170474305 (Py 3.11 / 1.26.4 / 2.1.4) et (Py 3.11 / 1.24.4 / 1.5.3). `evaluate_submissions.py` exige
  Python ≥ 3.11 (`hashlib.file_digest`) : le serveur est donc en ≥ 3.11.
- `submission/requirements.txt` : `numpy>=1.24  # teste avec ...` en ASCII pur (pip décode avec la locale ; un « é »
  pourrait casser l'installation sur une locale ASCII). Ne pas figer `==2.5.5` (risque d'absence de roue).

## 2. Variables de genou des jumelles (codées dans `submission/variables.py`, version expérimentale)

- `genou_trajectoire(e, s)` : charnière (comme `analyse_erreurs.genoux`), sans les 10 % premiers EFC, 40 nœuds
  quantiles, genou si p2 ≥ 1,5 p1 et p2 − p1 ≥ 0,005 ; minimum 8 points. Sur les trajectoires stockées (1 ligne
  sur 8, cummin) : 86/86 genoux de l'analyse retrouvés, écart médian 0,35 % (EFC), 0,10 point (SoH). 80/115 jumelles
  A ont un genou.
- Calculé dans `Jumeaux.__init__` (tuple jumelle = (cellule, e, s, p, genou)). Variables (`_agreger`, médianes sur
  les jumelles à genou) : `jum_genou_part`, `_ecart` (s* − S_k), `_reste` (E_k − e_j), `_apres` (h − reste),
  `_pente` (p2), `_rapport` (p2/p1) ; dans `matrice` : `_apres_propre` (h − max(écart,0)/r0), `_surplus`
  (max(p2 − r0, 0)·max(après_propre, 0)), `_surplus_jum` (idem avec après). Variante vitesse (`vitesse_cellule(V)`,
  rho = pente récente cellule / pente jumelle sur la même fenêtre avant e_j, bornée [1/3, 3]) : `jum_log_rho`,
  `jum_chute_vitesse`, `jum_ratio_vitesse`, `jum_genou_apres_vitesse`, `jum_genou_surplus_vitesse`.
- `valider.py` : `--masquer` (variables mises à NaN partout ; LightGBM les ignore : le témoin qui masque toutes les
  nouvelles variables redonne exactement 2,440), `--graine`, `--decalage-genou a` (+ a·surplus dans la référence),
  `--base-jumelles b` (référence = chute_ref + b·(jum_chute_soh − chute_ref), modèle « seul » sur chute_ref),
  `--monotone col:-1,...`, `--jumelles-domaine` (B, C : pseudo-jumelles du même domaine), importance des variables
  (`*_importance.csv`).

## 3. Résultats (CV par cellule, configuration finale, graine 0 ; `journaux/genou_*.txt`)

Commande : `cv.sh NOM [options]` = `valider.py --decoupe cellule --cibles residu --arbres 400 --sacs 3
--part-cellules 0.8 --aiguillage --params P --params-seul R --sacs-seul 1 --part-seul 1.0` + options
(P = 63 feuilles / 300 min / 3 threads ; R = 15 / 1000 / ff 0,5 / L2 10). V1 = 9 variables de genou, VIT = 5 vitesse.

| variante (options) | macro | A | B | C |
|---|---|---|---|---|
| g0 témoin (`--masquer V1,VIT`) | 2,440 | 2,260 | 3,367 | 4,342 |
| g0 graine 1 (`--graine 1`) | 2,512 | 2,300 | 3,546 | 4,854 |
| g1 9 variables de genou (`--masquer VIT` ; lancé avant VIT) | 2,489 | 2,310 | 3,338 | 4,514 |
| g1 graine 1 | 2,550 | 2,355 | 3,539 | 4,634 |
| g2 g1 sans `_apres_propre`, `_surplus` | 2,502 | 2,295 | 3,392 | 4,990 |
| g5 seulement écart, reste, après, surplus_jum (pas part/pente/rapport : constantes par jeu de jumelles) | 2,496 | 2,306 | 3,411 | 4,614 |
| g6 `--base-jumelles 1.0` (référence = chute des jumelles) | 2,625 | 2,476 | 3,461 | 4,103 |
| g7 `--decalage-genou 1.0` (référence + surplus_jum ; seule surplus_jum gardée) | 2,557 | 2,379 | 3,442 | 4,496 |
| g8 `--monotone` (chute jumelles ↓ SoH) | impossible : LightGBM refuse monotone_constraints avec l'objectif L1 | | | |
| g9 `--jumelles-domaine` (pseudo-jumelles B, C) | 2,517 | 2,299 | 3,633 | 4,836 |
| g10 taux 0,02, 700 arbres | 2,454 | 2,271 | 3,308 | 4,537 |
| g11 variables vitesse (`--masquer V1`) | 2,464 | 2,292 | 3,343 | 4,298 |

- g1 vs g0 (`comparaison_g1.json`) : avant → après MAE 5,14 → 5,17, biais +3,17 → +3,07 ; avant → avant 1,53 →
  1,59 (biais −0,74 → −0,82) ; A avec jumelles 2,078 → 2,138. Les quantiles de l'erreur des couples qui traversent
  le genou ne bougent pas (médiane +2,18 → +2,22).

## 4. Diagnostics (`diagnostics.py` → `diagnostics.json`, figures `calendrier.png`, `biais_jumelles.png`)

- L'information est bonne : signe de `jum_genou_apres` = phase vraie dans 86 % des cas (78 % des vrais avant → après
  détectés, 9 % de faux) ; EFC du genou estimé e* + reste : log-ratio médian 0,001, |.| médian 0,086 ; SoH du genou :
  écart absolu médian 1,15.
- Mais le témoin est déjà calibré selon ce que disent les jumelles : biais +0,28 / +0,33 / +0,45 / +0,43 / +0,40 /
  −0,66 et médianes ≈ 0 (−0,06 … −1,06) pour `jum_genou_apres` < −200 / −200…−50 / −50…0 / 0…50 / 50…200 / > 200.
  Le genou des jumelles est déjà vu à travers `jum_chute_soh` (trajectoire alignée sur le SoH).
- L'erreur restante = décalage de calendrier cellule / jumelle : avant → après avec jumelles qui disent « avant »
  (3 % du poids) biais +4,41 ; avant → avant avec jumelles qui disent « après » (2 %) biais −3,64.
- Calendrier : 96 paires (cellule, jumelle) avec genoux, écart-type de log(EFC genou cellule / jumelle) 0,206. L'avance
  à SoH égal le prédit à partir de SoH ≈ 92 (corr. 0,18 / 0,36 / 0,55 / 0,62 / 0,72 / 0,64 à 97 / 95 / 92 / 90 / 88 /
  85 ; pente ≈ 1 ; écart-type ramené à 0,14–0,16). `jum_log_kappa` porte déjà cette avance.
- Prédicteurs « jumelles seules » (couples du train, jumelles hors cellule, 119 269 couples A) : aligné SoH 2,43 ;
  étirement complet (e_j/e*) 2,81 ; progressif 2,65 ; demi 2,42 ; référence en racine 6,44. Sur avant → après :
  5,31 (+0,42) contre 5,90 (−0,06) étiré : moins biaisé mais plus bruité.

## 5. Bruit d'entraînement (graine)

- `--graine k` décale tous les tirages (couples d'entraînement et de validation, cellules de chaque sac, graine
  LightGBM) ; les blocs de validation ne changent pas.
- Témoin : graine 0 = 2,440, graine 1 = 2,512. Sur les couples communs (1 151 858) : 2,442 contre 2,514, donc ce
  n'est pas l'échantillon de validation mais le modèle. Par domaine : A +0,04, B +0,18, C +0,51 (6 cellules).
- Conséquence : un écart < 0,05 entre variantes (même graine) n'est pas probant ; confirmer à la graine 1.
- g1 contre g0 : +0,049 (graine 0) et +0,038 (graine 1) ; en A +0,050 et +0,055 → négatif confirmé. Même schéma par
  phase à la graine 1 (`tables/t_phase_g1_graine1.tex`) : avant → avant 1,55 → 1,60, avant → après 5,36 → 5,40.

## 6. Projection isotone (retenue)

- `variables.isotone_decroissante(y)` : PAV (moyennes de blocs), suite non croissante la plus proche au sens L2.
  `variables.bornes(..., monotone="isotone")` trie par EFC cible puis projette. `submission.py` :
  `MONOTONE = "isotone"`. `paires.isotone_par_origine(couples, soh)` fait la même chose côté entraînement (utilisé
  par `valider.py`, ligne `residu_aig_iso@400`, et par `audit.py`).
- CV (OOF, `amelioration_genou/post_traitement.py` → `post_traitement.json`, `tables/t_post_traitement.tex`) :
  g0 2,4402 → 2,4299 (IC95 bootstrap cellules [−0,0135 ; −0,0074]), 111/131 cellules améliorées, 0 dégradée ;
  graine 1 : −0,0128 ; g1, g5, g7 : −0,010 à −0,012. L1 (médianes de blocs) : 2,4304, pareil. Poids 1/√h, 1/h, √h :
  2,4298–2,4303, pareil. Minimum cumulé (ancien `monotone=True`) : 2,4431, moins bien.
- Évaluateur officiel, modèle sans les 26 cellules (5 modèles) : 2,4350 → 2,4214 (A 2,4379 → 2,4227 ; B 2,2268 →
  2,2253 ; C 2,7844 → 2,7843).
- 6 % des pas consécutifs (même origine) montaient avant projection.

## 7. Nombre de modèles moyennés (non retenu : on garde 5)

- `valider.py --sacs 10 --sacs-partiels 3,5` (même tirage : les 3 premiers sacs = ceux du témoin, retrouvés
  exactement ; la graine 1 redonne aussi exactement g0_graine1 avec le code de soumission, sans colonnes de genou).
  Lignes `residu_aig_3sacs@400`, `residu_aig_5sacs@400` ; OOF : `pred_principal_3sacs`, `_5sacs`.

| sacs | graine 0 (A) | graine 1 (A) | moyenne | + isotone (moyenne) |
|---|---|---|---|---|
| 3 | 2,440 (2,260) | 2,512 (2,300) | 2,476 | 2,465 |
| 5 | 2,437 (2,252) | 2,490 (2,291) | 2,464 | 2,453 |
| 10 | 2,457 (2,263) | 2,464 (2,278) | 2,461 | 2,451 |

- Test de bout en bout (évaluateur officiel, isotone) : 5 modèles 2,4214 ; 10 modèles 2,4473 (A 2,4554, B 2,1864,
  C 2,7818) → pas de gain ; temps ×1,8 (machine chargée).
- Décision : 5 modèles (gain 5 → 10 ≈ 0,003, sous le bruit ; calcul doublé ; le jury note le coût de calcul).
  `essai_local/final_g10/` = modèle de test à 10 modèles (gardé pour mémoire).
- Le « vrai » niveau CV de la soumission (5 modèles + isotone) : 2,453 (moyenne de 2 graines), pas 2,440.

## 8. État final (2026-12-05, ~02h)

- `submission/` : modèles inchangés (5 principaux × 400 arbres, 3 « seuls » × 500, entraînés sur les 131 cellules) ;
  code = `amelioration_genou/soumission_reference/` (variables de soumission + `isotone_decroissante`, `bornes`
  monotone="isotone" ; `submission.py` : `MONOTONE = "isotone"`). `README.md` ajouté (copie de
  `scratchpad/genou/README_soumission.md`), `requirements.txt` = `numpy>=1.24  # ...` (ASCII), pas de `__pycache__`.
  `load_model` vérifié (colonnes = modèle).
- `amelioration_genou/soumission_reference/` = copie exacte de `submission/` (vérifié fichier par fichier).
- `essai_local/final/` : même code, modèle sans les 26 cellules du test local (5 modèles). `essai_local/final_g10/` :
  10 modèles (non retenu).
- Vérifications refaites avec le code final :
  - évaluateur officiel, 26 cellules (`journaux/eval_propre_final.txt`) : **2,4214** (A 2,4227 ; B 2,2253 ;
    C 2,7843), 169 s (41 ms/origine), machine libre ; 10 modèles : 2,4473, 398 s ;
  - audit (`amelioration_genou/audit_final.json`, `audit.py --soumission essai_local/final --partie tout`) :
    546 948 couples identiques, écart max 5,9e-4 (même origine, arrondi JSON), sinon ≤ 4e-14 ; 13/13 cas limites ×
    2 cellules, tous non croissants (`non_croissant`) ; côté entraînement, `pr.isotone_par_origine` si
    `sub.MONOTONE == "isotone"` ;
  - versions (`scratchpad/compat/compat.sh submission final`, ENVS récent / ancien / très ancien) : MAE identique à
    3e-15 près (0,9902 : cellules vues à l'entraînement de la soumission complète, test de compatibilité seulement).
  - Python du serveur = 3.13.9 (message des organisateurs, 2026-12-05). Testé : `essai_local/final` avec l'évaluateur
    officiel **sans lanceur** (venv + pip install requirements, comme le serveur), numpy 2.5.5 / pandas 3.1.2 →
    2,421447247268542, identique au bit près à 3.12 (199 s) ; numpy 2.1.3 / pandas 2.2.3 sur les 6 cellules de
    compat → 0,99016221126511, identique. `submission/` complet sur les 26 cellules (vues) : 1,036, ok.
    requirements.txt et README de la soumission mis à jour (copiés dans `soumission_reference/`).
- Code d'entraînement : `paires.py` marche avec les deux `variables.py` (getattr `JUM_BRUTES`, `vitesse_cellule`) ;
  `valider.py` : `--sacs-partiels`, lignes `residu_aig_iso@N` et `residu_aig_{k}sacs@N`, OOF `pred_principal_{k}sacs` ;
  `resume_cv.py` : colonnes `macro_iso`, `macro_{k}sacs` ; `comparer.py` : légendes témoin / variante.
- Scripts du scratchpad (session, non durables) : `genou/cv.sh` (CV avec options), `genou/listes.sh`,
  `genou/final2.sh test|soumission G GS` (entraînement dans `essai_local/final_gG` ou `soumission_gG` + évaluateur),
  `genou/assembler.sh` (compile `amelioration_genou.tex` depuis les `corps_*.tex`).

## 9. Pistes restantes

- B et C (10 et 6 cellules) dominent le bruit d'une graine à l'autre (C : 4,34 / 4,85) : modèle propre plus régularisé,
  ou beaucoup plus de modèles pour ces seules cellules (coût limité : 16 cellules).
- Calendrier en fin de vie : sous ~92 % de SoH, l'avance cellule / jumelle prédit l'avance du genou (corr. 0,6–0,7).
  Un étirement des jumelles seulement dans ce régime n'a pas été testé (l'étirement partout ajoute du bruit, g11).
