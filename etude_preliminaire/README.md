# Étude préliminaire : autocorrélation et stationnarité

Script : `autocorrelation_vitesses.py`. Les figures sont dans `figures/`. Pour relancer, depuis la racine du projet :

```bash
uv run --isolated --no-project -p 3.12 --with pandas --with pyarrow --with matplotlib \
    --with scipy --with statsmodels python etude_preliminaire/autocorrelation_vitesses.py
```

## Ce qu'on étudie

L'étude ne porte pas sur `soh_pct` ligne par ligne. Cette colonne est interpolée entre les check-ups : elle est lisse par construction, et son autocorrélation serait artificielle.

On travaille donc sur les **check-ups** (CU), les seules mesures réelles. Les 131 cellules en comptent 1 917, soit 1 786 intervalles entre deux CU consécutifs. Sur chaque intervalle, on calcule la **vitesse de dégradation** :

`v = (SoH précédent − SoH suivant) / (EFC suivant − EFC précédent) × 100`, en points de SoH perdus pour 100 EFC.

## Résultats

### 1. Le SoH brut n'est pas stationnaire (`1_soh_brut_non_stationnaire.png`)

C'était attendu ; la figure le confirme une fois pour toutes.

- **Test ADF :** il ne rejette pas la non-stationnarité pour 82 % des cellules.
- **Test KPSS :** il rejette la stationnarité pour 100 % des cellules.

Sur la vitesse, c'est moins tranché : KPSS ne rejette la stationnarité que pour 35 % des 69 cellules testées (celles qui ont au moins 12 vitesses). Avec si peu de points par cellule, ces tests sont peu puissants, et la figure 2 est bien plus parlante.

### 2. La vitesse n'est pas constante au cours de la vie (`2_vitesse_au_cours_de_la_vie.png`)

Valeurs médianes par domaine :

- **Début de vie :** rodage rapide, environ 5 à 6 points / 100 EFC.
- **Milieu de vie :** plateau autour de 1 point / 100 EFC.
- **Fin de vie (A et C) :** forte accélération, le genou, jusqu'à 6 à 20 points / 100 EFC.
- **Domaine B** (cellules à 48 °C) : il ne montre pas de genou ; sa vitesse continue de baisser.

En fonction du niveau de SoH, le genou du domaine A commence vers **75 %**. C'est une variable candidate directe : « où en est la cellule sur sa courbe ».

**Conséquence :** une pente constante ne peut pas bien prédire à long terme. La forme de la courbe dépend de l'avancement dans la vie.

### 3. La vitesse passée renseigne sur la vitesse future, mais de moins en moins (`3_autocorrelation_vitesse.png`)

La corrélation de Spearman est calculée entre une vitesse et celle mesurée *décalage* check-ups plus tard. Un décalage vaut environ 73 EFC.

| Domaine | Mesure | décalage 1 | décalage 4 | décalage 8 |
|---|---|---|---|---|
| A | vitesses brutes | 0,92 | 0,61 | 0,38 |
| A | écarts à la médiane de la cellule | 0,70 | 0,08 | −0,24 |
| B | vitesses brutes | 0,87 | 0,84 | 0,78 |
| B | écarts à la médiane de la cellule | 0,76 | 0,51 | 0,20 |

**Lecture :**

- **Vitesses brutes :** la corrélation reste élevée. Une cellule qui vieillit vite *continue* de vieillir plus vite que les autres, ce qui permet de reconnaître une cellule « rapide ».
- **Écarts internes à la cellule :** dans le domaine A, ils ne persistent qu'environ 3 check-ups (200 à 300 EFC), puis deviennent négatifs. C'est la signature de la courbe en U de la figure 2 : une phase lente est suivie d'une accélération.
- **Domaine C :** les courbes descendent jusqu'à −0,7. Avec seulement 6 cellules, ces valeurs sont très bruitées et ne doivent pas être interprétées.

### 4. Pente passée et pente future (`4_pente_passee_vs_future.png`)

Depuis chaque check-up, on compare deux pentes :

- **la pente passée,** obtenue par régression sur les CU des 250 derniers EFC ;
- **la pente future réalisée** sur 100, 300 ou 600 EFC.

| horizon | Spearman | futur / passé (médiane) |
|---|---|---|
| 100 EFC | 0,84 | 0,85 |
| 300 EFC | 0,79 | 0,80 |
| 600 EFC | 0,74 | 0,69 |

La pente passée est un bon **classement** des cellules, mais un estimateur **biaisé** de leur pente future : le futur est en médiane plus lent que le passé, d'autant plus que l'horizon est long. Cela explique pourquoi la « pente locale » se dégrade à long terme (chapitre 4 du document).

Pour un même horizon, les points s'étalent sur plus d'un ordre de grandeur, et une partie des cellules accélère nettement (les points au-dessus de la diagonale). C'est le genou.

## Ce qu'on en retient pour le modèle

1. **La pente récente** (sur les 2 à 4 derniers CU) est une variable essentielle.
2. **Il faut corriger la pente selon l'horizon.** Un modèle doit apprendre ce rapport futur / passé, qui dépend de l'horizon et de l'avancement de la vie, au lieu de prolonger la pente telle quelle.
3. **Des variables de position sur la courbe** sont nécessaires pour anticiper le genou : SoH actuel, perte cumulée depuis le début, accélération récente (pente récente / pente plus ancienne).
4. **Les domaines ne se comportent pas pareil** : le domaine B n'a pas de genou. C'est un argument pour inclure des conditions d'usage comme la température.

## Séries reconstituées par domaine (`series_par_domaine.py`)

Les figures `figure_domaine_A.png`, `figure_domaine_B.png` et `figure_domaine_C.png` montrent une case par cellule :

- le trait est la cible `soh_pct` ;
- les points sont les check-ups réels ;
- l'encart donne la température moyenne, le SoC moyen, le C-rate, le nombre de lignes, de CU et de jours.

Les cases sont triées de la cellule la plus lente à la plus rapide. Chaque case a sa propre échelle horizontale.

**Cellules affichées :**

- **Domaine A :** 25 des 115 cellules, prises à intervalles réguliers dans le classement par vitesse, pour couvrir tous les comportements.
- **Domaines B et C :** toutes les cellules (10 et 6).

Pour relancer :

```bash
uv run --isolated --no-project -p 3.12 --with pandas --with pyarrow --with matplotlib \
    python etude_preliminaire/series_par_domaine.py
```

### Observations

- **Domaine A, cellules rapides :** les plus rapides (14 à 51 points pour 100 EFC) n'ont que **2 ou 3 check-ups** en moins de 200 EFC. Leur dernier check-up n'apparaît pas dans `soh_last_cu`, car il a lieu après la dernière ligne. La fin de leur cible repose donc sur une mesure que le modèle ne voit jamais. Pour ces cellules, le passé est presque vide au moment de prédire.
- **Domaine A, cellules lentes et moyennes :** la forme se répète. Un rodage rapide, une longue phase quasi linéaire, puis souvent un genou, parfois très brutal (de 70 % à 45 % en quelques dizaines d'EFC).
- **Domaine B :** deux familles bien distinctes.
  - Les cellules **chaudes** (42 à 53 °C) se dégradent régulièrement, sans genou, en ralentissant avec le temps.
  - Les trois cellules **froides** (8 à 12 °C) chutent **brutalement en marche d'escalier**, puis se stabilisent. La plus spectaculaire passe de 87 % à 57 % en environ 30 EFC.

  Ce comportement est cohérent avec le dépôt de lithium à froid. Il n'est pas linéaire et il ne ressemble pas au genou final du domaine A.
- **Domaine C :** toutes les cellules sont à 16-30 °C. Leurs séries sont assez semblables, avec un genou net pour 4 des 6 cellules.

## Les caractéristiques d'usage (`features_par_domaine.py`)

Pour relancer :

```bash
uv run --isolated --no-project -p 3.12 --with pandas --with pyarrow --with matplotlib --with scipy \
    python etude_preliminaire/features_par_domaine.py
```

### Séries par domaine (`features_domaine_A.png`, `features_domaine_B.png`, `features_domaine_C.png`)

Chaque figure montre 6 cellules par domaine, de la plus lente à la plus rapide. Pour chacune, on trace les séries de :

- SoH ;
- température (moyenne, et bande entre le minimum et le maximum) ;
- SoC (moyenne ± écart-type) ;
- C-rate (`i_rms` divisé par la capacité) ;
- fraction de repos ;
- tension moyenne ;
- compteurs de stress cumulés, divisés par le temps écoulé (la part du temps passée à SoC élevé, à chaud, à froid, à fort courant).

Le trait fin donne la valeur brute de chaque ligne, le trait épais une médiane glissante sur 25 lignes.

**Observations**

- **Les conditions sont presque constantes dans une cellule.** La température, le C-rate et la fenêtre de SoC sont fixés par le protocole de test. Ce sont des *descripteurs de la cellule* plutôt que des signaux qui évoluent.
- **Les pics réguliers sont les check-ups.**
  - Ils apparaissent sur la température, le repos et le C-rate, à peu près tous les 75 EFC.
  - Les tranches où apparaît un nouveau CU durent en médiane 19 h, contre 4,6 h pour les autres, et sont au repos à 48 %, contre 11 %.
  - Il faudra les exclure, ou les traiter à part, pour calculer des moyennes de conditions.
- **Dans le domaine B, le C-rate baisse et la tension moyenne monte au fil de la vie,** de façon régulière. Ces dérives suivent le vieillissement. Ce sont des *indicateurs de santé* potentiels, qui ne demandent pas de check-up.
- **La cellule froide la plus rapide du domaine B (`bd3d8efd`) a un protocole irrégulier** : le SoC et la tension changent de palier plusieurs fois. C'est un cas atypique.
- **Les compteurs cumulés ne diminuent jamais** (vérifié sur toutes les lignes). Les chutes visibles sur la part du temps viennent de tranches très longues : elles ajoutent du temps écoulé sans ajouter d'heures de stress.

### Variabilité dans une cellule et entre cellules (`features_variabilite.png`)

Pour chaque caractéristique, on compare deux écarts-types : celui à l'intérieur d'une cellule (médiane sur les cellules) et celui entre les cellules.

| Groupe | Rapport | Caractéristiques | Rôle |
|---|---|---|---|
| Descripteurs de cellule | < 1 | `t_*`, `c_rate`, `i_std`, `soc_std`, `v_std`, `soc_mean`, `v_mean` | décrivent les conditions de la cellule |
| Variables de tranche | ≈ 1 | `duration_hours`, `charge_Ah`, `discharge_Ah`, `rest_fraction` | dépendent du découpage, surtout utiles moyennées |
| Bruit de tranche | ≫ 1 | `t_delta`, `soc_delta`, `i_mean`, `delta_EFC`, `max_rest_hours` | varient d'une ligne à l'autre sans distinguer les cellules ; probablement peu utiles telles quelles |

### Conditions et vitesse de dégradation (`features_vs_vitesse.png`)

Chaque point est une cellule : sa condition médiane sur sa vie, contre sa vitesse de dégradation. Les corrélations de Spearman sont calculées sur le domaine A (115 cellules) :

| Condition | Spearman | Interprétation |
|---|---|---|
| SoC moyen | +0,54 | SoC élevé → vieillissement plus rapide (croissance de la SEI) |
| part du temps à froid | +0,48 | froid → plus rapide (dépôt de lithium) |
| température moyenne | −0,44 | idem, vu dans l'autre sens |
| part du temps à SoC élevé | +0,30 | cohérent avec le SoC moyen |
| C-rate | +0,25 | fort courant → un peu plus rapide |
| amplitude de SoC | +0,23 | cycles profonds → un peu plus rapide |
| fraction de repos | +0,17 | faible |
| tension moyenne | −0,12 | faible |

Les températures du domaine A sont regroupées en quelques paliers (environ 2, 13, 25 et 40 °C) : ce sont les conditions de l'expérience. La température agit donc plutôt comme une **catégorie de protocole** que comme une variable continue.

**Pour le modèle :**

- résumer les conditions par des **médianes sur l'historique**, en excluant les tranches de check-up ;
- garder la température, le SoC moyen, la part du temps à froid et le C-rate (normalisé par la capacité) ;
- tester les dérives de C-rate et de tension comme indicateurs de santé.

## Analyses complémentaires (`autres_analyses.py`)

Pour relancer :

```bash
uv run --isolated --no-project -p 3.12 --with pandas --with pyarrow --with matplotlib --with scipy \
    python etude_preliminaire/autres_analyses.py
```

### 5. Ce qui pèse dans le score (`5_poids_dans_le_score.png`)

- **Le protocole officiel produit 2,1 millions de paires** (origine, cible) sur le train. Une cellule de longueur T en produit environ (T/8)²/2 : de 10 à 170 000 selon la cellule.
- **En comptant chaque paire autant que les autres,** les horizons de plus de 300 EFC représenteraient 72 % des paires.
- **Mais la MAE macro donne le même poids à chaque cellule,** ce qui redonne du poids aux cellules courtes, donc aux courts horizons. Les horizons de plus de 300 EFC ne pèsent plus que **41 %** du score, et l'horizon médian pondéré est de **227 EFC**.
- **Conséquence :** les courts et moyens horizons comptent autant que les longs. Il faut aussi soigner les cellules courtes, qui pèsent autant que les longues. Le document LaTeX dit que le score est « largement dicté par les prévisions à long terme » : c'est à nuancer. Les longs horizons ont moins de poids que ne le laissait penser le calcul fait pour une seule cellule, mais les erreurs y sont beaucoup plus grandes.
- **Pour l'entraînement :** pondérer les paires comme la métrique, par 1 / (nombre de paires de la cellule).

### 6. Calendrier des check-ups (`6_calendrier_checkups.png`)

- **L'espacement suit des protocoles reconnaissables.**
  - Dans le domaine A, plusieurs lignes nettes : des CU espacés de façon constante (environ 50, 75 ou 100 EFC), et des espacements qui grandissent avec l'âge (CU de plus en plus rares).
  - Dans le domaine B, l'espacement est régulier, autour de 40 à 50 EFC.
- **Ancienneté du dernier CU aux origines évaluées :**
  - médiane de 47 EFC (domaine A), 23 (B) et 38 (C) ;
  - jusqu'à environ 200 EFC dans le domaine A.

  Le modèle doit donc souvent combler 50 à 100 EFC sans mesure avant même l'origine. `EFC − EFC_last_cu` est une variable indispensable.

### 7. Cycles ou jours ? (`7_cycles_ou_jours.png`)

- **Dans le domaine A, le froid est le facteur le plus visible.** Les cellules à moins de 8 °C (en bleu foncé) chutent tôt et brutalement, que l'on compte en EFC ou en jours. Les cellules à 18-32 °C sont les plus durables.
- **L'intensité d'usage (EFC par jour) est presque sans lien avec la vitesse par EFC** (Spearman de −0,14 sur le domaine A). Si le vieillissement calendaire dominait, les cellules peu sollicitées perdraient plus par EFC. Ce n'est pas nettement le cas : dans ces données, **l'EFC est la bonne horloge**, et l'âge en jours apporte peu en plus.

### 8. Prédiction précoce (`8_prediction_precoce.png`)

- **La pente calculée sur les check-ups des 100 premiers EFC est fortement liée à l'EFC où le SoH passe sous 80 %.** La corrélation de Spearman vaut −0,78, sur 125 cellules.
- **C'est un résultat encourageant pour la question de Daher.** Une courte campagne d'essai (100 EFC) donne déjà un bon ordre de grandeur de la durée de vie. Cela permet de prédire la RUL tôt, et de réduire la durée des essais.
- **Limite :** pour les cellules les plus rapides, 100 EFC représentent une bonne partie de leur vie. À une pente donnée, la dispersion reste d'environ un facteur 3.

### 9. Corrélations entre variables (`9_correlations_features.png`)

Calculées sur le domaine A, avec une valeur par cellule : la médiane hors tranches de check-up.

- **Variables redondantes :**
  - la température et la part du temps à froid (−0,9) ;
  - le C-rate, l'écart-type du courant, la part du temps à fort courant et l'EFC par jour (0,8 à 1,0).

  En garder une par groupe suffit pour un modèle interprétable.
- **L'écart-type de la tension est la variable la plus corrélée à la vitesse (+0,7).** Mais il peut être autant une *conséquence* du vieillissement qu'une cause : une cellule usée a une résistance interne plus forte, donc des variations de tension plus amples. C'est un candidat **indicateur de santé**, au même titre que les dérives de tension et de C-rate vues dans le domaine B. À tester comme variable *récente*, et non comme moyenne sur la vie (sinon, fuite du futur dans le résumé).
- **Ensuite viennent le SoC moyen (+0,5), le temps à froid (+0,5) et la température (−0,4).**

### 10. Capacité implicite (`10_capacite_implicite.png`)

Trois pics très nets, à 2,50 Ah (domaine B), 3,00 Ah (A) et 5,00 Ah (C). C'est la preuve que les trois domaines sont trois types de cellules. Il faut normaliser les courants et les Ah par cette capacité, qu'on peut recalculer à partir de l'historique, y compris pour une cellule inconnue du test.
