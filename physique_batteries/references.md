# Références utiles (challenge Daher 2026)

> **But du fichier.** Lister les lectures qui éclairent le vieillissement de la cellule du domaine A (LG INR18650HG2,
> NMC / graphite + SiO), dire ce que chacune apporte à nos modèles, et indiquer lesquelles ajouter à `ressources/`.
> **Rappel** : ces documents servent à comprendre et à argumenter. Aucune donnée qu'ils contiennent ne doit servir à
> entraîner ou à calibrer un modèle (règlement du challenge).

## 1. L'article source (déjà dans `ressources/`)

- Luh, M. & Blank, T. (2024). « Comprehensive battery aging dataset: capacity and impedance fade measurements of a
  lithium-ion NMC/C-SiO cell ». *Scientific Data* 11:1004.
  - DOI : 10.1038/s41597-024-03831-x.
  - Le jeu de données (RADAR4KIT, DOI 10.35097/1947) est **à ne pas télécharger** : il contient les cellules du test.
- **Informations supplémentaires** (*Supplementary Information*) de l'article, sur la page web de l'article. À ajouter en priorité :
  - Table S1 : correspondance SoC–OCV de la cellule ;
  - Table S2 : problèmes de données connus, qui pourraient expliquer des séries coupées ;
  - Figure S1 : séquence détaillée d'un check-up ;
  - Figure S3 : signature du dépôt et de la redissolution du lithium dans les journaux.

## 2. Références citées par l'article, classées par intérêt pour nous

| n° | référence | ce qu'elle apporte | intérêt |
|---|---|---|---|
| 7 | Yang, X.-G. et al. « Modeling of lithium plating induced aging of lithium-ion batteries: Transition from linear to nonlinear aging ». *J. Power Sources* 360, 28–40 (2017). doi:10.1016/j.jpowsour.2017.05.110 | le dépôt de lithium s'auto-entretient et crée le genou ; explique pourquoi le genou dépend de l'état de la cellule | essentiel |
| 2 | Edge, J. S. et al. « Lithium ion battery degradation: what you need to know ». *Phys. Chem. Chem. Phys.* 23, 8200–8221 (2021). doi:10.1039/D1CP00359C | revue générale, la meilleure entrée en matière | essentiel |
| 5 | Birkl, C. R. et al. « Degradation diagnostics for lithium ion cells ». *J. Power Sources* 341, 373–386 (2017). doi:10.1016/j.jpowsour.2016.12.011 | modes LLI / LAM_NE / LAM_PE et diagnostic | utile |
| 17 | Brodsky Ringler, P. et al. « Modeling of Lithium Plating and Stripping Dynamics during Fast Charging ». *Batteries* 9, 337 (2023). doi:10.3390/batteries9070337 | dépôt et redissolution en charge rapide ; signature citée par l'article | utile |
| 26 | de Hoog, J. et al. « Combined cycling and calendar capacity fade modeling of a Nickel-Manganese-Cobalt Oxide Cell with real-life profile validation ». *Applied Energy* 200, 47–61 (2017). doi:10.1016/j.apenergy.2017.05.018 | modèle calendaire + cyclage pour du NMC, validé sur profils réels : structure proche de notre besoin | utile |
| 37 | Gasper, P. et al. « Machine-Learning Assisted Identification of Accurate Battery Lifetime Models with Uncertainty ». *J. Electrochem. Soc.* 169, 080518 (2022). doi:10.1149/1945-7111/ac86a8 | ML pour trouver des lois de vieillissement, avec incertitude | utile |
| 14 | Wildfeuer, L. et al. « Experimental degradation study of a commercial lithium-ion battery ». *J. Power Sources* 560, 232498 (2023). doi:10.1016/j.jpowsour.2022.232498 | grande étude d'une cellule NCA / graphite-Si ; perte calendaire non monotone en SoC | utile |
| 4 | Vermeer, W. et al. « A Comprehensive Review on the Characteristics and Modeling of Lithium-Ion Battery Aging ». *IEEE Trans. Transp. Electrif.* 8, 2205–2232 (2022). doi:10.1109/TTE.2021.3138357 | revue des modèles de vieillissement | accessoire |
| 15 | Keil, P. « Aging of Lithium-Ion Batteries in Electric Vehicles ». Thèse, TU München (2017) | vieillissement calendaire, effet du SoC (long) | accessoire |
| 16 | Krupp, A. et al. « Calendar aging model for lithium-ion batteries considering the influence of cell characterization ». *J. Energy Storage* 45, 103506 (2022). doi:10.1016/j.est.2021.103506 | modèle calendaire | accessoire |
| 10, 18 | Fiches techniques LG INR18650HG2 | limites d'usage de la cellule | accessoire |
| 13 | Luh, M. & Blank, T. « Battery cycler to generate open li-ion cell aging data and models ». EPE'22 ECCE Europe (2022) | le banc d'essai | accessoire |

## 3. Références non citées par l'article, mais utiles

| référence | ce qu'elle apporte | intérêt |
|---|---|---|
| Attia, P. M. et al. « Review—"Knees" in Lithium-Ion Battery Aging Trajectories ». *J. Electrochem. Soc.* 169, 060517 (2022). doi:10.1149/1945-7111/ac6d13 | la revue de référence sur les mécanismes du genou | essentiel |
| Waldmann, T. et al. « Temperature dependent ageing mechanisms in Lithium-ion batteries – A Post-Mortem study ». *J. Power Sources* 262, 129–135 (2014). doi:10.1016/j.jpowsour.2014.03.112 | optimum de température vers 25 °C (dépôt en dessous, SEI au-dessus), autopsies à l'appui | utile |
| Schmalstieg, J. et al. « A holistic aging model for Li(NiMnCo)O2 based 18650 lithium-ion batteries ». *J. Power Sources* 257, 325–334 (2014). doi:10.1016/j.jpowsour.2014.02.012 | modèle semi-empirique calendaire + cyclage pour une NMC 18650 | utile |
| Severson, K. A. et al. « Data-driven prediction of battery cycle life before capacity degradation ». *Nature Energy* 4, 383–391 (2019). doi:10.1038/s41560-019-0356-8 | prédire la durée de vie à partir des premiers cycles : idées de variables | utile |
| Keil, P. et al. « Calendar Aging of Lithium-Ion Batteries: I. Impact of the Graphite Anode on Capacity Fade ». *J. Electrochem. Soc.* 163, A1872 (2016). doi:10.1149/2.0411609jes | pourquoi la perte calendaire suit les paliers du graphite (effet non monotone du SoC) | accessoire |

## 4. À ajouter dans `ressources/`, par priorité

1. Supplementary Information de Luh & Blank 2024.
2. Attia et al. 2022 (genou).
3. Yang et al. 2017 (dépôt de lithium, genou).
4. Edge et al. 2021 (revue générale).
5. Facultatif : Waldmann 2014, Schmalstieg 2014, Severson 2019.

Une fois ces PDF ajoutés, une IA peut les lire pour compléter `base_connaissances.md`, en respectant les règles R1 à R5
de ce fichier.
