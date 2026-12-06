# Soumission : SoH futur par modèle hybride (LightGBM + réseau de neurones) et cellules jumelles

Challenge IA Pau 2026, sujet Daher. Dossier autonome : `predict` n'utilise que numpy et les
fichiers de ce dossier.

## Principe

Pour une origine (historique connu) et un EFC cible `e_t` :

```
SoH(e_t) = s* - chute_ref + correction
```

- `s*`, `e*` : SoH et EFC du dernier check-up connu (ancrage) ;
- `chute_ref` : chute prévue par une loi de perte en racine de l'EFC, avec la pente récente
  de la cellule ;
- `correction` : mélange de deux modèles entraînés sur la même cible et les mêmes variables,
  `(1 - w) * LightGBM + w * MLP` :
  - un ensemble de modèles LightGBM (objectif L1), dont les arbres sont évalués en numpy
    (`arbres.py`) ;
  - un ensemble de petits réseaux de neurones (MLP à 3 couches cachées, perte L1), évalués
    en numpy (`reseau.py`) ;
  - la part `w` du MLP vaut 30 % pour le domaine A et 20 % pour les autres domaines
    (`modele.json`, clé `melange`).

Les prédictions d'une origine sont enfin bornées (entre 30 % et `s* + 0,5`) puis rendues non
croissantes avec l'EFC cible, par projection isotone (algorithme PAV : la suite non croissante
la plus proche, au sens des moindres carrés).

Les variables (`variables.py`) ne lisent que l'historique jusqu'à l'origine : check-ups,
condition d'essai reconstruite (température, courants, fenêtre de SoC), dérives de santé,
horizon. Pour le domaine A, elles comparent aussi la cellule à ses « jumelles », les cellules
du train de même condition d'essai : chute prévue par leurs trajectoires et position de leur
genou (fin de vie accélérée) par rapport au SoH actuel et à la cible.

Si la condition d'essai est reconnue mais absente du train, des modèles sans les variables
de jumelles prennent le relais (`foret_seul.npz` et `reseau_seul.npz`).

Le réseau apporte une réponse lisse là où les arbres font des marches. Seul, il est moins
bon que LightGBM ; mélangé, il fait gagner 0,10 à 0,13 point de MAE en validation croisée
par cellule, et 0,21 point sur les conditions d'essai absentes du train.

## Fichiers

| fichier | rôle |
|---|---|
| `submission.py` | `load_model()` et `predict(model, history_df, target_efc)` |
| `variables.py` | calcul des variables (même code qu'à l'entraînement) |
| `arbres.py` | évaluation numpy des arbres LightGBM exportés |
| `reseau.py` | évaluation numpy des réseaux de neurones exportés |
| `foret.npz` | LightGBM principal (moyenne de 5 modèles) |
| `foret_seul.npz` | LightGBM sans jumelles (moyenne de 3 modèles) |
| `reseau.npz` | MLP principal (moyenne de 4 réseaux) |
| `reseau_seul.npz` | MLP sans jumelles (moyenne de 4 réseaux) |
| `jumeaux.npz` | trajectoires SoH(EFC) des cellules du train, par condition d'essai |
| `modele.json` | colonnes, cible, pente de population, parts du mélange, réglages |
| `requirements.txt` | dépendance d'inférence : numpy |

`jumeaux.npz` contient des données tirées du train du challenge : ce dossier ne doit être
transmis qu'au serveur du challenge.

## Vérifications

- Mêmes prédictions que le pipeline d'entraînement quand `predict` est appelée comme sur
  le serveur (lignes passées en JSON, historique cumulé, `deepcopy` du modèle) : 26 cellules
  mises de côté, 546 948 couples, écart maximal 4e-4 point (arrondi JSON).
- L'évaluation numpy des réseaux reproduit le modèle entraîné avec torch : écart maximal
  9e-6 point.
- Cas limites : historique d'une ligne, check-ups manquants, colonnes de type objet,
  domaine inconnu, cibles désordonnées, cellule qui cycle très peu, horizon de 20 000 EFC,
  capteurs manquants : prédictions finies, de la bonne taille et non croissantes avec
  l'EFC cible.
- Évaluateur officiel : même MAE (à 1e-13 près) avec Python 3.11, 3.12 et 3.13.9 (version
  du serveur), numpy 1.24.4, 1.26.4, 2.1.3 et 2.5.5, pandas 1.5.3, 2.1.4, 2.2.3 et 3.1.2.
  Sous 3.13.9, l'évaluateur a aussi été lancé sans lanceur : il crée son environnement et
  installe `requirements.txt` avec pip, comme sur le serveur.
- Test de bout en bout (modèles entraînés sans 26 cellules, évalués sur elles avec
  l'évaluateur officiel) : MAE macro 2,263 (2,421 avec LightGBM seul) ; 199 à 225 s pour
  4 128 origines, environ 50 ms par origine sur un portable.

## Réentraîner

Depuis le dossier `gradient_boosting/` du projet : `python entrainer.py` avec les options
de `modele.json` pour LightGBM, puis `python ameliorations/entrainer_mlp.py` pour les
réseaux (voir `gradient_boosting/README.md`, section « Reproduire »). L'entraînement des
réseaux utilise torch ; l'inférence n'en dépend pas.
