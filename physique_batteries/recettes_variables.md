# Recettes de variables et d'algorithmes, issues de la physique (challenge Daher 2026)

> **But du fichier.** Des spécifications précises, prêtes à implémenter, pour une IA ou un humain qui code les modèles.
> Justifications physiques : `base_connaissances.md` (identifiants entre crochets, par exemple [P-02]).
> Version humaine : `physique_batteries.pdf`, chapitre 6.
> Le code de référence des étapes 1 et 3 se trouve dans `analyse_article.py` : fonctions `condition_cellule`,
> `courants_charge_decharge` et `paires_checkups`.
> **Contrainte d'usage** : toutes les variables se calculent à partir de `history_df` seul, c'est-à-dire les lignes de la cellule jusqu'à l'origine. Ne jamais utiliser `soh_pct` en entrée.

## 0. Conventions

- **Colonnes disponibles.** `cell_id`, `domain_id`, `point_index`, et les 27 variables :
  - temps et débit : `EFC`, `age_days`, `delta_EFC`, `duration_hours` ;
  - tension et courant : `v_mean`, `v_std`, `i_mean`, `i_std`, `i_rms`, `charge_Ah`, `discharge_Ah` ;
  - température : `t_mean`, `t_min`, `t_max`, `t_delta` ;
  - état de charge : `soc_mean`, `soc_std`, `soc_delta` ;
  - repos : `rest_fraction`, `max_rest_hours` ;
  - compteurs : `high_soc_hours_cumulative`, `hot_hours_cumulative`, `cold_hours_cumulative`, `high_c_rate_hours_cumulative` ;
  - check-ups : `has_cu`, `soh_last_cu`, `EFC_last_cu`.

  La cible `soh_pct` n'existe que dans le train.
- **Notations.**
  - `history_df` est trié par `point_index` ; l'origine est sa dernière ligne.
  - `e*` = `EFC` à l'origine ; `t*` = `age_days` à l'origine.
  - `h = target_efc − e*` (h > 0).
  - `CU` = liste des check-ups distincts de l'historique : couples (`EFC_last_cu`, `soh_last_cu`) dédoublonnés sur `EFC_last_cu`.
- **Domaines.**
  - A = `domain_b346a28175ee4f3c` (capacité 3,0 Ah) ;
  - B = `domain_e3047dfb4ba7ddb3` (2,5 Ah) ;
  - C = `domain_d18bae7879e18ee9` (5,0 Ah).
- **Capacité implicite d'une cellule.** Médiane de `(charge_Ah + discharge_Ah) / (2 · delta_EFC)` sur ses lignes normales. Elle permet de normaliser les courants en C-rate pour tous les domaines.

## 1. Lignes « normales » [C-06, E-07]

Une ligne est **normale** si les trois conditions suivantes sont réunies :

1. ce n'est pas un nouveau check-up : `EFC_last_cu` n'augmente pas par rapport à la ligne précédente (la première ligne n'est pas un nouveau CU) ;
2. `0,8 < delta_EFC < 1,2` ;
3. pour le domaine A seulement, l'âge est hors de l'incident : `age_days < 46` ou `age_days > 49,5`.

Ces lignes servent à toutes les statistiques de condition et de dérive. Les lignes de CU (≈ 20 h à 25 °C, `rest_fraction` ≈ 0,55) ne décrivent pas l'usage.

## 2. Variables de condition [K-01 à K-03, P-03 à P-06]

### 2.1 Statistiques de base (tous domaines)

On les calcule sur les 150 **premières** lignes normales, ou sur ce qui est disponible. S'il n'y a aucune ligne normale, toutes valent NaN.

| variable | formule |
|---|---|
| `t_bain` | médiane de `t_min` (plus robuste que `t_mean` face à l'échauffement) |
| `h_par_efc` | médiane de `duration_hours / delta_EFC` |
| `jours_par_efc` | `h_par_efc / 24` |
| `repos` | médiane de `rest_fraction` |
| `soc_moy`, `soc_sd`, `v_sd` | médianes de `soc_mean`, `soc_std`, `v_std` |
| `c_rms` | médiane de `i_rms` / capacité implicite |
| `i_haut_C`, `i_bas_C` | §2.2, divisés par la capacité implicite |

### 2.2 Les deux courants (solveur)

Pour chaque ligne normale, on pose :

- `a = charge_Ah`, `b = discharge_Ah` ;
- `D = duration_hours`, `T = D · (1 − rest_fraction)` (temps actif) ;
- `S = i_rms² · D`.

On cherche (I1, I2) tels que `a/I1 + b/I2 = T` et `a·I1 + b·I2 = S`. Avec `x = 1/I1`, cela donne :

```
S·a·x² + (b² − a² − S·T)·x + a·T = 0
```

On prend la première racine `x > 0` telle que `T − a·x > 0`, en commençant par `(−qb − √disc)/(2·qa)`. Puis :

- `y = (T − a·x)/b` ;
- `I1 = 1/x`, `I2 = 1/y` ;
- `haut = max(I1, I2)`, `bas = min(I1, I2)`.

On ignore la ligne si `qa ≤ 0`, `b ≤ 0` ou si le discriminant est négatif. On prend enfin les **médianes** sur les lignes.
C'est une approximation (les phases CV ont un courant variable), mais les familles restent bien séparées.

### 2.3 Classification (domaine A seulement ; seuils validés sur les 115 cellules)

```
bain        = 0 si t_bain < 6 ; 10 si < 18 ; 25 si < 32 ; sinon 40
si h_par_efc > 8,5 :            famille = WLTP complet ; charge = C/3 ; fenêtre = 10-90 si soc_sd < 0,25 sinon 10-100
sinon si repos > 0,3 :          famille = autoroute ; charge = 5C/3 ; fenêtre = 10-90
sinon (cyclage) :
    si i_haut_C < 0,6 :                          (charge, décharge) = (C/3, C/3)
    sinon si i_haut_C < 1,12 et i_bas_C < 0,4 :  (C/3, 1C)
    sinon si i_haut_C < 1,45 :                   (1C, 1C)
    sinon :                                      (5C/3, 1C)
    fenêtre = 0-100  si soc_moy − soc_sd < 0,255 ou v_sd > 0,43
              10-90  sinon si soc_sd < 0,255
              10-100 sinon
```

Contrôle : sur le train, aucune condition ne doit recevoir plus de 3 cellules. Résultat de référence : `conditions_domaine_A.csv`.

### 2.4 Encodage numérique (à donner au modèle)

| variable | valeurs (domaine A) | domaines B et C |
|---|---|---|
| `T_bain` | 0, 10, 25, 40 | `t_bain` brut |
| `C_charge` | 0,333 ; 1,0 ; 1,667 | NaN, ou `i_haut_C` brut |
| `C_decharge` | 0,333 ; 1,0 ; pour un profil, `c_rms` | NaN, ou `i_bas_C` brut |
| `soc_bas` | 0 ou 10 | NaN, ou `100·(soc_moy − soc_sd)` |
| `soc_haut` | 90 ou 100 | NaN, ou `100·(soc_moy + soc_sd)` |
| `est_profil` | 0 ou 1 (WLTP ou autoroute) | 0 |
| `h_par_efc`, `repos` | bruts | bruts |
| `indice_depot` | `C_charge · 2^((25 − T_bain)/10) · (1 + 1[soc_haut = 100])` [HYPOTHÈSE] | même formule avec `i_haut_C` et `t_bain` |

- **Ne pas** donner au modèle une étiquette catégorielle de condition : elle ne dit rien d'une condition absente du train [K-05]. L'étiquette ne sert qu'à P3 (validation) et P9 (jumelles).
- La température **n'est jamais monotone** [P-06]. Les contraintes de monotonie éventuelles, à tester seulement en validation par condition, portent sur la correction `g`, ce qui n'est pas garanti physiquement :
  - croissantes en `C_charge`, `soc_haut` et `indice_depot` ;
  - décroissante en `soc_bas`.

## 3. Pente récente, SoH de départ et loi en racine [E-02, C-09, P-02]

```
r0  = max(pente de perte (régression linéaire de soh sur EFC, signe inversé) sur les 4 derniers CU, 0,002)
      (moins de 3 CU : pente de population, comme dans les documents RF et LightGBM)
s*  = soh_last_cu − r0 · (e* − EFC_last_cu)      # le dernier CU a ≈ 1 point de retard (médiane)
```

**Facteur de la loi en racine** (perte ∝ √EFC) :

```
W = les 4 derniers CU (mêmes points que r0)
si W compte au moins 2 EFC distincts :
    p   = pente de la régression linéaire de √(EFC_i) sur EFC_i, pour i ∈ W
    phi = (√(e* + h) − √e*) / (h · p)
sinon :
    phi = 2 / (1 + √(1 + h/e*))                   # forme approchée (p ≈ 1/(2√e*))
phi = min(phi, 1)
```

Deux usages, à comparer par validation (P1) :

- **en variable** : `log_phi = log(phi)` et `h_sur_e = h / e*` ;
- **dans la référence** : `SoH = s* − r0 · phi · exp(g) · h`, avec la cible d'apprentissage `log(max(r_obs, 0,0002) / (r0 · phi))`.

Gain mesuré sans apprentissage, sur les paires de CU (MAE droite → racine) : A 7,87 → 5,43 ; B 6,54 → 3,22 ; C 6,59 → 6,23.

## 4. Dérives de santé [E-04, E-05, P-08]

On compare deux groupes de lignes normales de l'historique :

- **REF** = les 50 premières ;
- **REC** = les 20 dernières.

| variable | formule |
|---|---|
| `derive_h_efc` | méd(REC : `duration_hours/delta_EFC`) / méd(REF : idem) |
| `derive_v_std` | méd(REC : `v_std`) − méd(REF : `v_std`) |
| `derive_i_rms` | méd(REC : `i_rms`) / méd(REF : `i_rms`) |

- S'il y a moins de 70 lignes normales, prendre REF = la première moitié et REC = la seconde. S'il y en a moins de 10, mettre 1, 0 et 1 : une cellule jeune n'a pas dérivé.
- Repères (domaine A, médianes) :
  - vers 72 % de SoH : ×1,10, +0,031 V, ×0,93 ;
  - vers 57 % : ×1,31, +0,077 V, ×0,82.
- **Inutile** : l'échauffement (`t_max − t_min`) et le « check-up virtuel » [E-08].

## 5. Terme calendaire [P-02, P-10]

```
h_jours       = h · jours_par_efc
A(T)          = exp(−Ea/R · (1/(T+273,15) − 1/298,15)), avec Ea = 50 000 J/mol et R = 8,314
dose_calend   = A(T_bain) · (√(t* + h_jours) − √t*)
```

La valeur d'Ea est un ordre de grandeur (20–60 kJ/mol) : ne pas la régler finement, c'est le modèle qui pondère la variable.

## 6. Variables de genou [E-03, P-07]

| variable | formule | remarque |
|---|---|---|
| `s_star` | s* (§3) | le genou commence vers 75–80 % (domaine A) |
| `perte_depuis_1er_cu` | `soh_last_cu` du 1er CU − s* | efface le départ à 98,3 (A) contre 100 (B, C) |
| `detecteur_genou` | r0 / r_racine, où r_racine est la pente prédite en e* par une loi `s = a − b√e` ajustée sur les CU **antérieurs** aux 4 derniers (au moins 3 CU ; sinon NaN) | > 1 : le genou a commencé |
| `cycles_par_efc` | 100 / s* | l'EFC étant nominal, une cellule à 70 % fait 1,4 cycle par EFC [C-03] |

Calcul de `r_racine` : ajuster par moindres carrés `s_i = a − b·√e_i` sur les CU anciens, puis
`r_racine = b · p`. Ici `p` est la pente de √e sur les 4 derniers CU (§3) : sous une loi en racine pure, le rapport vaut alors environ 1.

## 7. Référence jumelle (P9) [K-07]

```
entrée  : cellule i (condition c_i, s*, e*), horizon h, cellules autorisées J (sans i ; en validation, sans le pli)
T = { j ∈ J : c_j = c_i }
si T est vide : T = cellules des 2 conditions les plus proches
    (distance euclidienne sur [T_bain/10, C_charge, C_decharge, soc_bas/10, soc_haut/10], normalisée)
pour chaque j ∈ T :
    courbe_j = ses CU (EFC, SoH), interpolée linéairement (PCHIP possible), décroissante
    ê_j = EFC où courbe_j = s*   (ignorer j si s* est hors de la plage de courbe_j)
    ŝ_j = courbe_j(ê_j + h)     (ignorer j si ê_j + h dépasse la fin de la série de j)
soh_jumelle   = médiane des ŝ_j  (NaN si aucune)
pente_jumelle = (s* − soh_jumelle) / h
n_jumelles    = nombre de ŝ_j retenus
```

- **Anti-fuite** : à l'entraînement, J exclut la cellule elle-même ; en validation croisée, J exclut toutes les cellules du pli de validation.
- Pour la soumission, l'objet modèle stocke les courbes CU de tout le train : ce sont des données du challenge.
- Si l'on aligne sur l'EFC plutôt que sur le SoH, les petits décalages entre jumelles (±11 % d'EFC) passent dans l'erreur : l'alignement sur le SoH est préférable.

## 8. Validation [K-06]

1. **Scénario « jumelles »** : `GroupKFold` à 5 plis, groupes = `cell_id`, ce qui donne MAE_cell.
2. **Scénario « conditions absentes »** : `GroupKFold` à 5 plis ; groupes = condition reconstruite pour le domaine A, `cell_id` pour B et C. On obtient MAE_cond.
3. **Estimation pour le test** : `0,72 · MAE_cell + 0,28 · MAE_cond`. L'hypothèse est 47 cellules jumelles et 18 orphelines sur 65 ; elle reste à prendre avec prudence.
4. Toujours rapporter la MAE par domaine (A, B, C). La métrique officielle est la moyenne par cellule, puis sur les cellules.
5. Choisir les hyperparamètres sur le scénario le plus pessimiste.

## 9. Post-traitement [E-06, P5]

```
pred = clip(pred, 35, s*)           # plancher : SoH minimum du train 36,7 ; plafond : SoH de départ
```

Contrôle visuel : sur quelques cellules, tracer la prédiction en fonction de h. Elle doit décroître.

## 10. Liste de contrôle des pièges

- [ ] `soh_pct` jamais utilisé en entrée, ni directement ni via une statistique de cellule.
- [ ] Variables de condition calculées sur les lignes normales : ni CU, ni incident.
- [ ] Température du bain tirée de `t_min`, pas de `t_mean`.
- [ ] Pas de monotonie sur la température.
- [ ] Référence jumelle calculée hors pli.
- [ ] Validation par condition en plus de la validation par cellule.
- [ ] Prédictions bornées entre 35 et s*.
- [ ] Aucun chiffre de l'article codé en dur ; aucune donnée externe.
- [ ] Historiques courts (origine à la ligne 8) : toutes les variables existent, éventuellement NaN, sans plantage.
