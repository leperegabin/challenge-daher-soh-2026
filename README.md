# Prévoir le vieillissement de cellules lithium-ion à partir de leur historique d'usage

Data Challenge IA Pau 2026, sujet proposé par Daher.
Équipe : LEPERE Gabin, SOULABAIL Romain, COTTE-GRUBIS Clément.
Contact : gabinlepere5@gmail.com, romain.soulabail@enpc.fr, clement.cotte-grubis@enpc.fr.

Le modèle prévoit le SoH futur d'une cellule à partir de son historique. Il ajoute une correction
apprise à une référence physique : l'ancrage sur le dernier check-up et une loi de perte en
racine carrée de l'EFC. La correction est un mélange de LightGBM et d'un petit réseau de
neurones, appris sur 65 variables, dont les trajectoires des cellules « jumelles » de même
condition d'essai. L'inférence ne dépend que de numpy.

| évaluation | MAE macro (points de SoH) |
|---|---|
| serveur du challenge (70 cellules, 9 396 origines, 1 021 594 couples, 261 s) | **2,127** |
| test de bout en bout local (26 cellules mises de côté, évaluateur officiel) | 2,263 |
| validation croisée par cellule (deux graines) | 2,33 et 2,37 |
| exemples fournis sur le serveur : GRU / taux moyen | 4,249 / 24,43 |

## Contenu

| dossier | contenu |
|---|---|
| [`article/`](article/article.pdf) | article de rendu (`article.pdf`) |
| [`gradient_boosting/submission/`](gradient_boosting/submission/) | la soumission évaluée par le serveur (`load_model`, `predict`), identique à celle envoyée |
| [`gradient_boosting/`](gradient_boosting/) | pipeline complet : variables, couples (origine, cible), validation croisée, entraînement, essais écartés, journaux ; détail dans son [README](gradient_boosting/README.md) |
| [`explorateur/`](explorateur/) | interface d'exploration des prévisions sur les 26 cellules mises de côté |
| [`etude_preliminaire/`](etude_preliminaire/) | première analyse des données : stationnarité, autocorrélation, variables par domaine |
| [`physique_batteries/`](physique_batteries/) | analyse physique : reconstruction des conditions d'essai, loi en racine, genou, base de connaissances et références |

## Données

`train.parquet` n'est pas dans le dépôt. Placez la copie fournie par les organisateurs à la
racine, avec `schema.json` et `evaluate_submissions.py`, pour relancer les scripts.

Certains fichiers sont dérivés des données du challenge :
- `gradient_boosting/submission/jumeaux.npz` (trajectoires des cellules du train, nécessaires à l'inférence) ;
- `explorateur/donnees.js` (historiques et prévisions des 26 cellules mises de côté) ;
- `physique_batteries/conditions_domaine_A.csv`.

Le règlement réserve ces données au challenge : **ce dépôt doit rester privé.**

## Tester la soumission

Le dossier `gradient_boosting/submission/` suit le contrat du serveur et n'a besoin que de
numpy. Avec l'évaluateur officiel, depuis un dossier `soumissions/` qui contient une copie de
`submission/` :

```
python evaluate_submissions.py --data-dir <dossier contenant test.parquet et schema.json> --submissions soumissions
```

Le test de bout en bout local (modèles réentraînés sans 20 % des cellules, puis évalués sur
elles) se reproduit avec les commandes de la section « Reproduire » de
[`gradient_boosting/README.md`](gradient_boosting/README.md). Il faut environ 11 minutes
d'entraînement sur un portable.

## Ouvrir l'explorateur

Ouvrir `explorateur/index.html` dans un navigateur. La page est autonome et fonctionne hors ligne.
Pour régénérer `donnees.js` après un réentraînement : `python explorateur/preparer.py`. Il utilise
le modèle du test de bout en bout.

## Dépendances et règles

- Inférence : numpy (BSD).
- Entraînement : pandas, pyarrow, scikit-learn, torch (BSD) et lightgbm (MIT).
- Analyses : matplotlib, scipy et statsmodels, pour les figures et les tests statistiques.
- Le modèle n'apprend que sur `train.parquet`. L'article source du domaine A (Luh et Blank,
  2024) n'a servi qu'à comprendre la physique. Son jeu de données public (RADAR4KIT)
  contient les cellules du test : il n'a jamais été téléchargé.
