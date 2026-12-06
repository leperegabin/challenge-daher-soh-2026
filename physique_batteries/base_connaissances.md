# Base de connaissances : physique des batteries et article source (challenge Daher 2026)

> **But du fichier.** Référence pour une IA qui aide à construire les modèles de prédiction du SoH futur.
> Chaque fait porte un identifiant, une source et un niveau de confiance.
> Document humain détaillé : `physique_batteries.pdf` (source : `physique_batteries.tex`).
> Les chiffres marqués [DONNÉES] sont recalculés par `analyse_article.py`. Ses sorties sont `chiffres.json` et
> `conditions_domaine_A.csv`, plus les figures dans `figures/`.
> Recettes de variables et algorithmes : `recettes_variables.md`. Références : `references.md`.

## 0. Règles d'usage (obligatoires)

| id | règle |
|---|---|
| R1 | Le règlement dit : « il n'est pas possible d'apprendre des modèles sur des données externes au challenge ». Seul `train.parquet` sert à l'apprentissage. |
| R2 | Ne **jamais** télécharger ni lire le jeu de données de l'article : RADAR4KIT, DOI 10.35097/1947. Il contient les trajectoires complètes des cellules du test. |
| R3 | Ne jamais coder en dur un chiffre de l'article qui décrit des cellules ou des conditions (par exemple « autoroute à 40 °C : 80 % à 860 EFC »). Ces chiffres servent à comprendre, pas à calibrer. |
| R4 | Tout chiffre utilisé dans un modèle doit être recalculé sur `train.parquet`. |
| R5 | Ne pas diffuser les données : pas de dépôt public. Le code ne doit dépendre que de licences approuvées OSI. |
| R6 | Interface imposée : `load_model()` et `predict(model, history_df, target_efc)`. Les variables ne peuvent utiliser que l'historique de la cellule, jusqu'à l'origine. |

## 1. Légende

- **Sources.**
  - `[ARTICLE]` : Luh & Blank 2024.
  - `[DONNÉES]` : mesuré sur `train.parquet`.
  - `[PHYSIQUE]` : connaissance générale tirée de la littérature.
  - `[HYPOTHÈSE]` : plausible, non démontré, à tester.
- **Confiance.** `haute`, `moyenne` ou `basse`.

## 2. L'article source

### 2.1 Référence

- **A-01 [ARTICLE] (haute).**
  - Luh, M. & Blank, T., « Comprehensive battery aging dataset: capacity and impedance fade measurements of a lithium-ion NMC/C-SiO cell ».
  - *Scientific Data* 11:1004 (2024), DOI 10.1038/s41597-024-03831-x.
  - Les auteurs sont au KIT (IPE). Le PDF est dans `ressources/s41597-024-03831-x.pdf`.
- **A-02 [ARTICLE] (haute).**
  - C'est un *data descriptor* : il ne contient aucun modèle de vieillissement et aucune autopsie de cellule.
  - Les mécanismes avancés par les auteurs (dépôt de lithium, genou) sont des interprétations.
- **A-03 [ARTICLE] (haute).**
  - 228 cellules ont vieilli sous 76 conditions, 3 cellules par condition.
  - Le journal est pris toutes les 2 s : plus de 3 milliards de lignes.
  - Les cellules ont vieilli jusqu'à 40–50 % de la capacité nominale, donc au-delà du genou.

### 2.2 La cellule : LG INR18650HG2

| propriété | valeur |
|---|---|
| format | 18650 cylindrique, environ 46 g |
| capacité nominale | 3,0 Ah (1C = 3,0 A) |
| tension nominale | 3,6 V ; énergie 11 Wh ; 240 Wh/kg ; 640 Wh/l |
| cathode | NMC (LiNi_xMn_yCo_(1-x-y)O2, « H-NMC ») |
| anode | graphite + SiO |
| tensions | autorisées 2,0–4,2 V ; utilisées 2,5–4,2 V |
| courant max | 6 A en charge (2C) ; 20 A en décharge (6,7C) |
| températures | usage de −20 à +75 °C ; charge de −5 à +50 °C |
| fabrication | vers le 26 novembre 2020 ; reçues le 30 août 2022 ; OCV initiale 3,5558 V (environ 26,8 % de SoC) |
| capacité initiale | 2,93 à 2,97 Ah, soit 97,7 à 99,0 % du nominal |

### 2.3 Matrice d'essai

- **A-10 [ARTICLE] (haute). Calendaire** : 16 conditions, 48 cellules.
  - 4 températures : 0, 10, 25 et 40 °C.
  - 4 tensions de repos : 3,300 / 3,736 / 4,089 / 4,200 V, soit environ 10 / 50 / 90 / 100 % de SoC.
- **A-11 [ARTICLE] (haute). Cyclage** : 48 conditions, 144 cellules = 4 températures × 4 couples × 3 fenêtres.
  - Couples (charge, décharge) : (+C/3, −C/3), (+C/3, −1C), (+1C, −1C), (+5C/3, −1C).
  - Fenêtres : 2,5–4,2 V (environ 0–100 %), 3,249–4,2 V (10–100 %), 3,249–4,092 V (10–90 %).
- **A-12 [ARTICLE] (haute). Profils** : 12 conditions, 36 cellules = 4 températures × 3 usages.
  - WLTP classe 3b complet, recharge à C/3 jusqu'à 90 %.
  - WLTP complet, recharge à C/3 jusqu'à 100 %.
  - Partie « extra-haute » seule (autoroute), recharge à 5C/3 jusqu'à 90 %.
  - Hypothèses véhicule : 64 kWh, 96s60p (5 760 cellules), 15,8 kWh/100 km, récupération plafonnée à 64 kW.
  - Le profil est répété jusqu'à ce que le SoC passe sous 10 %. La puissance de décharge est réduite si la tension passe sous 2,5 V.
- **A-13 [ARTICLE + calcul] (moyenne).** Freinage récupératif : 64 kW / 5 760 cellules ≈ 11 W par cellule, soit des impulsions de charge d'environ 0,9C, juste après la recharge, donc à SoC élevé.
- **A-14 [ARTICLE] (haute).** Bains d'huile silicone régulés à ±0,5 K.
  - Surface des cellules : ±2 K en usage doux, jusqu'à +11 K pour une cellule âgée chargée vite dans le froid.
  - Les cellules à fort courant sont placées près du brasseur.

### 2.4 Protocole

- **A-20 [ARTICLE] (haute).** Charge CC-CV, coupure C/10 (0,3 A) pour le cyclage et les profils.
  - Les cellules de cyclage sont aussi **déchargées** en CC-CV.
  - Coupure C/20 pour les recharges calendaires et pour les check-ups.
- **A-21 [ARTICLE] (haute).** Pause de 5 min entre chaque charge et chaque décharge, en usage comme en check-up.
- **A-22 [ARTICLE] (haute).** Les limites sont en **tension**, pas en SoC.
  - Avec la résistance qui augmente, la phase CC raccourcit et la phase CV s'allonge.
  - Cas P017-1 (0 °C, +5C/3/−1C, 0–100 %), en fin de vie : CC < 2 min, CV > 1 h.
- **A-23 [ARTICLE] (haute).** Check-ups (CU) : jour 0, jour 7, puis tous les 21 jours (jours 7 + 21k). Déroulé :
  1. fin du cycle en cours, puis décharge jusqu'à la borne basse ;
  2. passage du bain à 25 °C (environ 1 h 30) ;
  3. décharge à 2,6 V au courant d'usage, puis à 2,5 V à C/3 ;
  4. **mesure de capacité : cycle complet CC-CV 2,5–4,2 V à C/3, coupure C/20** ;
  5. EIS (±C/6, 50 mHz–14,7 kHz) et impulsions (±C/3) à 10, 30, 50, 70 et 90 % de SoC, d'abord à 25 °C puis à la température d'essai ;
  6. retour à la condition d'essai, en commençant par une charge.

  Le CU dure environ 1,5 jour.
- **A-24 [ARTICLE] (haute).** Arrêt d'une cellule : capacité sous 40 % du nominal en usage, ou sous 50 % au CU.

### 2.5 Incidents

- **A-30 [ARTICLE] (haute).** Panne de refroidissement, du 27/11/2022 22:40 au 29/11/2022 16:50 UTC.
  - Les bains froids (0, 10, 25 °C) sont restés à 9–13 °C ; le bain chaud était à 32–33 °C.
- **A-31 [ARTICLE] (haute).** Panne d'un élément Peltier du bain à 25 °C, le 23/04/2023 vers 11:47.
  - Les cellules de ce bain perdent environ 2,5 °C, jusqu'à la fin ; la panne n'a jamais été réparée.

### 2.6 Résultats publiés (pour comprendre ; ne pas réutiliser comme cibles, voir R3)

- **A-40 [ARTICLE].** Calendaire.
  - La perte est plus rapide à SoC et température élevés.
  - À 40 °C, 90 % de SoC vieillit plus vite que 100 % : c'est inattendu, mais déjà observé ailleurs.
  - La perte réaccélère sous 85 % à 40 °C/90 % et à 25–40 °C/100 %.
  - Les CU font faire 43 à 63 EFC aux cellules calendaires.
- **A-41 [ARTICLE].** Cyclage, forme des courbes : perte rapide sur environ 200 cycles, puis plus lente, puis réaccélération sous 70–85 %.
- **A-42 [ARTICLE].** Cyclage, effet de la température.
  - Le froid est presque toujours pire.
  - Exception (+C/3/−C/3, 10–100 %) : 0 °C ≈ 40 °C, et 25 °C est le meilleur.
- **A-43 [ARTICLE].** Charge rapide dans le froid : dégâts sévères, surtout jusqu'à 100 %, attribués au dépôt de lithium.
  - Pire cas : 5C/3, 0–100 %, 0 °C.
- **A-44 [ARTICLE].** Profils.
  - Recharger à 90 % plutôt qu'à 100 % aide, surtout à 40 °C.
  - À 40 °C, l'autoroute vieillit presque comme le profil complet.
  - À 25 °C et en dessous, la charge rapide coûte cher.
- **A-45 [ARTICLE].** Conseils d'usage.
  - Les cellules de cyclage vieillissent aussi « au calendrier ».
  - Il faut modéliser avec les grandeurs mesurées (courant réel, phase CV, échauffement), pas avec la consigne.
- **A-46 [ARTICLE].** Cette cellule est un modèle ancien (2015) ; les cellules automobiles récentes durent plus longtemps.

## 3. Le domaine A est cette expérience

- **D-01 [DONNÉES] (haute).** `domain_b346a28175ee4f3c`, soit le domaine A avec 115 cellules dans le train, est un sous-ensemble des cellules du KIT. Sept indices concordent :

| indice | train (domaine A) | article |
|---|---|---|
| rythme des CU | médiane 20,93 jours | 21 jours (après les jours 0 et 7) |
| SoH au 1er CU | 97,76–98,91 (moyenne 98,30) | 2,93–2,97 Ah / 3,0 Ah |
| paliers de `t_min` (médiane par cellule) | 0,5–3,8 ; 10,2–12,2 ; 24,4–25,9 ; 39,1–40,7 °C | bains à 0 / 10 / 25 / 40 °C |
| panne de refroidissement | jours ≈ 46,3–48,7 : bain 0 °C à 10,5, bain 25 °C à 13, bain 40 °C à 32,7 °C | jours 46,9–48,7 |
| panne du Peltier | bain 25 °C : de 25,24 à 23,28 °C (médiane de `t_min`) après le jour 193 | jour 193,5 |
| CU à 25 °C | le bain 40 °C descend à 25 °C aux jours 49, 196, 217 | CU aux jours 7 + 21k |
| fin d'essai | jour 597 = 31/05/2024 ; cellule +C/3/−C/3, 10–90 %, 25 °C : 2 084 EFC et 81,6 % | fin en mai 2024 ; 2 083–2 091 EFC, > 80 % |

- **D-02 [DONNÉES] (haute).** Les domaines B (`domain_e3047dfb4ba7ddb3`) et C (`domain_d18bae7879e18ee9`) viennent d'autres sources, inconnues.

## 4. Conventions du challenge déduites (domaine A)

- **C-01 [DONNÉES] (haute).** `age_days` est compté en jours depuis le premier CU, le 12/10/2022. Le jour 597 est le 31/05/2024.
  - Daher a une version plus longue (597 jours) que celle de l'article (449 jours).
- **C-02 [DONNÉES] (haute).** `SoH = capacité du CU (C/3, 25 °C) / 3,0 Ah × 100`. Les cellules A démarrent vers 98,3, pas à 100.
- **C-03 [DONNÉES] (haute).** L'EFC est calculé avec la capacité **nominale** : la capacité implicite `(charge_Ah + discharge_Ah)/(2·delta_EFC)` vaut 3,002 Ah à tout âge.
  - Conséquence : à un SoH s %, un cycle complet compte s/100 EFC, et une cellule âgée fait plus de cycles par EFC.
- **C-04 [DONNÉES] (haute).** Aucune cellule calendaire dans le train : les cellules A font de 1,8 à 9,4 EFC par jour.
- **C-05 [DONNÉES] (haute).** La première ligne de chaque cellule A (âge 1,09–1,54 j) contient déjà le CU du jour 0 (`EFC_last_cu ≈ 1,108`).
- **C-06 [DONNÉES] (haute).** Une ligne de CU se reconnaît à `delta_EFC ≈ 1,04`, une durée ≈ 20 h et `rest_fraction ≈ 0,55`. Détection : `EFC_last_cu` augmente.
- **C-07 [DONNÉES] (moyenne).** Compteurs Daher.
  - Le seuil « froid » est à 10 °C : le bain 0 °C y est 92 % du temps, le bain 10 °C jamais.
  - Le seuil « chaud » se situe entre 26 et 39 °C : le bain 40 °C y est 94 % du temps, le bain 25 °C jamais.
- **C-08 [DONNÉES] (haute).** Les séries s'arrêtent toujours sur un CU : rien n'est connu entre ce dernier CU et l'arrêt de la cellule.
- **C-09 [DONNÉES] (haute).** Le dernier CU a en moyenne du retard sur le SoH réel : |`soh_last_cu` − `soh_pct`| a une médiane de 1,05 point.

## 5. Conditions d'essai du domaine A

- **K-01 [DONNÉES] (haute).** La condition de chaque cellule A se reconstruit à partir de ses premières lignes : algorithme dans `recettes_variables.md` §1, résultat dans `conditions_domaine_A.csv`.
  - Vérification : aucune condition ne reçoit plus de 3 cellules, conformément au plan d'essai.
- **K-02 [DONNÉES] (haute). Signatures des familles** (courants en C) :

| famille | courant fort | courant faible | heures par EFC | repos |
|---|---|---|---|---|
| cyclage +C/3/−C/3 | 0,36–0,38 | 0,27–0,31 | 6,2–6,6 | < 0,11 |
| cyclage +C/3/−1C | 0,94–1,04 | 0,29–0,33 | 4,35–4,8 | < 0,11 |
| cyclage +1C/−1C | 1,21–1,29 | 0,49–0,74 | 2,3–3,1 | < 0,11 |
| cyclage +5C/3/−1C | 1,57–1,78 | 0,42–0,79 | 2,0–3,3 | < 0,11 |
| WLTP complet (+C/3) | 0,52–0,56 | 0,167 | 10,0–10,3 | 0,22 |
| autoroute (+5C/3) | 1,39–1,53 | 0,30–0,32 | 6,8–7,1 | 0,42–0,44 |

- **K-03 [DONNÉES] (haute). Signatures des fenêtres.**
  - `soc_std` vaut 0,21–0,24 pour 10–90 %, 0,26–0,29 pour 10–100 % et 0,30–0,33 pour 0–100 %.
  - Pour 0–100 % : `soc_mean − soc_std < 0,255`.
  - En charge rapide à froid, `v_std` vaut 0,44–0,49 pour 0–100 % contre 0,32–0,36 pour 10–100 %.
- **K-04 [DONNÉES] (haute). Couverture** : 54 des 60 conditions de cyclage et de profil sont présentes.
  - Cellules par condition : 20 conditions à 3 cellules, 21 à 2, 13 à 1.
  - Par bain : 27 (0 °C), 33 (10 °C), 30 (25 °C), 25 (40 °C).
  - Par famille : 99 en cyclage, 12 en WLTP complet, 4 en autoroute.
- **K-05 [DONNÉES] (haute). Conditions absentes du train** : cyclage +1C/−1C 10–100 % à 0 °C, WLTP 10–90 % à 25 °C, autoroute à 25 °C, WLTP 10–90 % à 40 °C, WLTP 10–100 % à 40 °C et autoroute à 40 °C.
  - Cinq des six sont des profils chauds.
- **K-06 [HYPOTHÈSE] (moyenne). Composition du test** : si toutes les cellules de cyclage et de profil sont utilisées, le test contient 180 − 115 = 65 cellules A.
  - 47 d'entre elles ont au moins une jumelle dans le train (21×1 + 13×2) ; 18 viennent de conditions absentes (6×3).
  - Pondération de validation suggérée : 0,72 / 0,28.
  - Les cellules calendaires (48) sont soit exclues, soit toutes dans le test. Signal : moins de 0,5 EFC par jour.
- **K-07 [DONNÉES] (haute). Jumelles.** Sur log(EFC au premier passage sous 85 %), pour 114 cellules :
  - écart-type total 0,938 ;
  - écart-type intra-condition (RMS des écarts-types) 0,106.

  La condition explique donc environ 99 % de la variance, et deux jumelles diffèrent d'environ ±11 % en EFC.
- **K-08 [DONNÉES] (haute). EFC au premier passage de `soh_pct` sous 80 %**, médiane par condition. « > N » : aucune cellule n'y passe avant la fin (N EFC). « * » : une partie des cellules n'y passe pas.

| condition (famille, courants, fenêtre) | 0 °C | 10 °C | 25 °C | 40 °C |
|---|---|---|---|---|
| cyclage +C/3/-C/3, 10-90 % | 963 | 1048 | > 2084 | 1582 |
| cyclage +C/3/-C/3, 10-100 % | 591 | 723 | 1548 | 632 |
| cyclage +C/3/-C/3, 0-100 % | 184 | 210 | 339 | 542 |
| cyclage +C/3/-1C, 10-90 % | 681 | 1056 | 2808 | 1829 |
| cyclage +C/3/-1C, 10-100 % | 438 | 635 | 1659 | 841 |
| cyclage +C/3/-1C, 0-100 % | 155 | 180 | 266 | 617 |
| cyclage +1C/-1C, 10-90 % | 312 | 663 | 1733 | 1690 |
| cyclage +1C/-1C, 10-100 % | absente | 395* | 1353 | 758 |
| cyclage +1C/-1C, 0-100 % | 74 | 104 | 200 | 545 |
| cyclage +5C/3/-1C, 10-90 % | 129 | 297 | 760 | 1377 |
| cyclage +5C/3/-1C, 10-100 % | > 40 | 80 | 396* | 680 |
| cyclage +5C/3/-1C, 0-100 % | 48 | 60 | 113 | 415 |
| WLTP complet +C/3, 10-90 % | 356 | 371 | absente | absente |
| WLTP complet +C/3, 10-100 % | 248 | 272 | 893* | absente |
| autoroute +5C/3, 10-90 % | 136 | 226 | absente | absente |

- **K-09 [DONNÉES] (haute). Lectures de la table K-08** :
  - **Charge rapide à froid** : 48–129 EFC à 0 °C en 5C/3, l'effet le plus fort.
  - **Borne basse** : passer de 10–100 % à 0–100 % divise la durée de vie par 2,8 à 6,8 entre 0 et 25 °C (sauf en 5C/3 à 10 °C, où les deux sont déjà mauvaises), mais seulement par 1,2 à 1,6 à 40 °C.
  - **Borne haute** : passer de 10–90 % à 10–100 % divise la durée de vie par 1,3 à 1,9 entre 0 et 25 °C, 2,0 à 2,5 à 40 °C, et 3,7 en 5C/3 à 10 °C.
  - **Optimum de température** : 25 °C en charge lente avec une fenêtre partielle ; 40 °C en 5C/3 et pour toutes les fenêtres 0–100 %.
  - **Courant de décharge** : effet secondaire à 10–40 °C ; à 0 °C, −1C coûte environ 25 %.
  - **Autoroute** : il vieillit comme le cyclage +5C/3/−1C de même fenêtre (0 °C : 136 contre 129).
  - **WLTP complet à 0–10 °C** : 2 à 3 fois plus rapide par EFC que le cyclage +C/3/−C/3 de même fenêtre. Hypothèse : impulsions de récupération à froid, voir P-03.
- **K-10 [DONNÉES] (haute).** Les trois cellules 5C/3, 0–100 % à 0 °C s'arrêtent après le 2e CU (environ 45 EFC, 81–82 %). La seule cellule 5C/3, 10–100 % à 0 °C s'arrête à 40 EFC, à 86 %.
  - [HYPOTHÈSE] Elles ont franchi le critère « 40 % en usage » avant le CU suivant.

## 6. Physique du vieillissement (NMC / graphite + SiO)

- **P-01 [PHYSIQUE] (haute). Trois modes de perte de capacité** :
  - perte de lithium cyclable (LLI) ;
  - perte de matière active à l'anode (LAM_NE) ;
  - perte de matière active à la cathode (LAM_PE).

  S'y ajoute la hausse de résistance, qui réduit la capacité utile sous limites de tension.
- **P-02 [PHYSIQUE] (haute). SEI.** C'est une réduction de l'électrolyte sur l'anode, dont le potentiel est d'environ 0,1 V contre Li à SoC élevé.
  - Croissance limitée par la diffusion, donc LLI ∝ √t.
  - Dépendance en température de type Arrhenius : Ea ≈ 20–60 kJ/mol, soit ×1,3 à ×2,2 par +10 °C autour de 25 °C.
  - Croît avec le SoC, par paliers liés aux plateaux du graphite.
  - Fonction du **temps**, pas des EFC.
- **P-03 [PHYSIQUE] (haute). Dépôt de lithium (plating).** Il apparaît quand le potentiel de surface de l'anode passe sous 0 V contre Li.
  - Favorisé par le froid, un courant de charge élevé, un SoC élevé (fin de charge) et une cellule âgée.
  - Partiellement réversible (stripping) ; le reste devient du lithium mort et de la SEI neuve.
  - Il s'auto-entretient : c'est une cause de genou (Yang 2017).
  - [HYPOTHÈSE] Les impulsions de récupération du WLTP (≈ 0,9C de charge, à SoC élevé) provoquent du dépôt à 0–10 °C.
- **P-04 [PHYSIQUE] (moyenne). Silicium (SiO).** Gros gonflement : fissuration des grains et de la SEI, donc LLI et LAM_NE.
  - Dans une anode graphite + SiO, le silicium travaille surtout à **SoC bas** (fin de décharge).
  - Décharger à 2,5 V (0 %) le sollicite pleinement ; s'arrêter à 3,249 V (10 %) l'épargne.
  - L'effet sur la durée de vie est confirmé par K-09 ; l'attribution au silicium reste une [HYPOTHÈSE].
- **P-05 [PHYSIQUE] (haute). Cathode à 4,2 V.** Oxydation de l'électrolyte, dissolution de métaux de transition qui empoisonnent la SEI, microfissures.
  - Accéléré par la chaleur.
  - S'arrêter à 4,092 V (90 %) soulage la cathode, la SEI et le dépôt en fin de charge.
- **P-06 [PHYSIQUE] (haute). Température : effet en cuvette.** La SEI augmente avec la température, le dépôt de lithium diminue.
  - L'optimum se situe vers 25 °C en charge lente (Waldmann 2014) et se déplace vers le chaud quand la charge accélère.
  - **Pas de monotonie** sur la température.
- **P-07 [PHYSIQUE] (haute). Genou** (revue Attia 2022). Mécanismes possibles :
  - seuil du dépôt de lithium ;
  - anode devenue limitante par perte de matière active (sur-remplissage, puis dépôt) ;
  - résistance qui fait atteindre les limites de tension ;
  - épuisement de l'électrolyte et colmatage des pores.

  Il dépend de l'**état** de la cellule (SoH, résistance), pas seulement de l'EFC.
- **P-08 [PHYSIQUE] (haute). Résistance et phase CV.** En charge, U = U_OCV + R·I : si R augmente, la phase CC finit plus tôt et la phase CV s'allonge.
  - Durée par EFC en hausse, courant efficace en baisse, tension plus souvent aux limites.
  - Échauffement R·I² en hausse.
- **P-09 [PHYSIQUE] (moyenne). Effets réversibles et artefacts** :
  - **overhang** : le lithium migre entre le débord de l'anode et sa partie active, d'où des variations apparentes de l'ordre de 1 % ;
  - **récupération** : un peu de capacité revient après une pause ;
  - **vieillissement par les CU** : chaque CU fait environ 2–3 EFC, avec un cycle complet 0–100 % ;
  - **[HYPOTHÈSE] CU du bain 25 °C** : après le jour 193, ils se feraient vers 23 °C, d'où une capacité lue légèrement plus basse.
- **P-10 [PHYSIQUE] (moyenne). Superposition** : perte totale ≈ part calendaire (temps, T, SoC) + part cyclique (débit, T, courant, profondeur de cycle). C'est la structure des modèles semi-empiriques (Schmalstieg 2014, de Hoog 2017).

## 7. Constats sur les données (domaine A sauf mention)

- **E-01 [DONNÉES] (haute).** Les trois régimes (départ rapide, régime lent, genou) se voient dans presque toutes les conditions. Figure : `figures/trajectoires_par_condition.png`.
- **E-02 [DONNÉES] (haute).** Loi en racine sur les paires de CU (origine k ≥ 4 CU, cible j > k), sans apprentissage.
  - Droite : `s_k − r0·h`. Racine : `s_k − r0·φ·h`.
  - MAE moyennée par cellule puis sur les cellules :

| domaine | paires | Spearman(log φ, log facteur observé) | MAE droite | MAE racine |
|---|---|---|---|---|
| A | 11 447 | 0,70 | 7,87 | 5,43 |
| B | 4 905 | 0,77 | 6,54 | 3,22 |
| C | 206 | 0,52 | 6,59 | 6,23 |

- **E-03 [DONNÉES] (haute).** Genou, domaine A : rapport médian entre perte observée et loi en racine, selon le SoH à l'origine.
  - Classes de SoH : (90,95] 0,93 ; (85,90] 0,89 ; (80,85] 0,97 ; (75,80] 1,09 ; (70,75] 2,20 ; (65,70] 2,16 ; (40,65] 1,43 (dispersé).
  - **Le genou commence vers 75–80 %.**
- **E-04 [DONNÉES] (haute).** Indicateurs de santé, relatifs aux 50 premières lignes normales de chaque cellule ; médiane des cellules par classe de SoH :

| classe de SoH (%) | durée/EFC relative | i_rms relatif | Δ v_std (V) |
|---|---|---|---|
| (45, 50] | 1.217 | 0.866 | +0.087 |
| (50, 55] | 1.179 | 0.889 | +0.076 |
| (55, 60] | 1.311 | 0.818 | +0.077 |
| (60, 65] | 1.249 | 0.847 | +0.079 |
| (65, 70] | 1.162 | 0.890 | +0.061 |
| (70, 75] | 1.101 | 0.928 | +0.031 |
| (75, 80] | 1.053 | 0.964 | +0.013 |
| (80, 85] | 1.028 | 0.983 | +0.001 |
| (85, 90] | 1.009 | 0.995 | -0.003 |
| (90, 95] | 1.000 | 0.999 | -0.003 |
| (95, 100] | 1.000 | 1.000 | +0.000 |

- **E-05 [DONNÉES] (haute).** Comparaison, par cellule, des 50 dernières lignes normales avec les 50 premières (médiane des cellules ; Spearman avec la perte de SoH) :
  - rapport de durée par EFC : 1,166 (0,44) ;
  - écart de `v_std` : +0,055 V (0,56) ;
  - rapport de `i_rms` : 0,90 (−0,45) ;
  - écart d'échauffement (`t_max − t_min`) : 0,09, non informatif.
- **E-06 [DONNÉES] (haute). Fin de vie.**
  - 20 cellules vont jusqu'au jour 597, avec un SoH final de 48 à 82 (médiane 75).
  - 95 s'arrêtent avant, avec une médiane de 61.
  - Beaucoup de cellules froides finissent entre 57 et 69 % : critère « 40 % en usage » franchi avant le CU suivant [HYPOTHÈSE].
  - SoH minimum du train : A 37,8 ; B 36,7 ; C 45,3.
- **E-07 [DONNÉES] (haute). Incidents visibles dans les données.**
  - Lignes des jours 46 à 49,5 : températures anormales.
  - Bain 25 °C à 23,3 °C après le jour 193.
  - Figure : `figures/alignement_calendrier.png`.
- **E-08 [DONNÉES] (haute). Résultat négatif.** Le « check-up virtuel » (charge par demi-cycle, avec un nombre de demi-cycles estimé depuis le temps de repos) donne un Spearman de 0,84 mais une MAE d'environ 11 points.
  - Lissé sur 30 lignes, c'est pire (Spearman 0,22). **Ne pas utiliser.**

## 8. Domaines B et C

| | A | B | C |
|---|---|---|---|
| cellules (train) | 115 | 10 | 6 |
| capacité implicite | 3,0 Ah | 2,5 Ah | 5,0 Ah |
| SoH au 1er CU | 97,8–98,9 | 99,3–100,3 | 100,000 exactement |
| intervalle entre CU | 21 j | 7 j (4,7–11) | 21–37 j (médiane 28,7) |
| température moyenne par cellule | 1,1–41,8 °C | 7,0–54,9 °C (médiane 50) | 15,6–30,2 °C (médiane 17,2) |
| i_rms / capacité | 0,26–1,08C | 0,52–3,0C | 0,31–0,55C |
| soc_mean | 0,42–0,69 | 0,10–0,67 | 0,17–0,95 |
| soc_std | 0,21–0,34 | 0,07–0,34 | 0,05–0,29 |
| EFC par jour | 1,8–9,4 | 2,1–8,7 | 1,8–3,35 |
| allure | genou vers 75–80 % | chaudes (42–55 °C) sans genou ; trois froides (6–12 °C) par marches | genou chez 4 cellules sur 6 |

- **B-01 [DONNÉES + PHYSIQUE] (moyenne).** Domaine B chaud et sans genou : vieillissement dominé par la SEI. C'est là que la loi en racine marche le mieux (MAE divisée par 2).
- **B-02 [HYPOTHÈSE] (moyenne).** Les cellules froides de B montrent des marches : dépôt de lithium, peut-être avec récupération partielle pendant les pauses.
- **B-03 [HYPOTHÈSE] (basse).** Domaine C : une capacité de 5 Ah est typique des cellules 21700 récentes (souvent graphite-Si / riche en nickel). Son genou en conditions douces viendrait d'une perte de matière active ou d'un SoC élevé.
- **B-04 [PHYSIQUE] (haute). Ce qui se transfère d'une chimie à l'autre** : les lois qualitatives (Arrhenius, dépôt froid × courant, ralentissement en racine, genou).
  - Ne se transfèrent pas : les seuils chiffrés (SoH du genou, optimum de température, effet de la fenêtre).
  - Variables à préférer : sans unité (C-rate, perte depuis le 1er CU, durée par EFC), plus le domaine.

## 9. Recommandations (résumé ; détails dans `recettes_variables.md`)

| id | recommandation | coût | gain attendu |
|---|---|---|---|
| P1 | facteur de la loi en racine φ, en variable ou dans la référence | faible | fort |
| P2 | variables de condition continues (bain, courants, bornes de fenêtre, heures/EFC, repos, indice de dépôt) | moyen | fort |
| P3 | validation par cellule **et** par condition, erreur par domaine | faible | évite les illusions |
| P4 | dérives de santé (durée/EFC, v_std, i_rms) | faible | moyen |
| P5 | bornes : plancher à 35 %, SoH ≤ s*, décroissant avec h | très faible | sûreté |
| P6 | terme calendaire (horizon en jours, dose d'Arrhenius en √t) | faible | moyen à 40 °C |
| P7 | variables de genou (s*, perte depuis le 1er CU, détecteur de genou, 100/s*) | faible | moyen à fort |
| P8 | nettoyage (incident, lignes de CU, `t_min` pour le bain, s* corrigé) | faible | petit mais sûr |
| P9 | référence jumelle hors pli, alignée sur le SoH | élevé | fort si le test contient des jumelles |

Ordre conseillé : P8, P5 et P1, puis P2 et P3, puis P4, P6 et P7, et enfin P9.

## 10. Questions ouvertes à tester

1. Le facteur φ est-il plus utile en variable ou dans la référence ? (P1)
2. Les contraintes de monotonie (courant de charge, SoC haut, indice de dépôt : croissantes ; SoC bas : décroissante) aident-elles en validation par condition ? Jamais sur la température.
3. La panne de refroidissement (jours 46–49) a-t-elle laissé une marche de perte chez les cellules du bain 25 °C en charge rapide ?
4. Le test contient-il des cellules calendaires ? Elles feraient moins de 0,5 EFC par jour ; il faudrait alors s'appuyer surtout sur `age_days` et le terme calendaire.
5. L'ajustement d'un exposant libre (t^z au lieu de √t) améliore-t-il le domaine B, qui ralentit plus vite que √ (figure `loi_racine.png`) ?
