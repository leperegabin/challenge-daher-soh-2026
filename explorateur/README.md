# Explorateur de prévisions

Interface pour explorer les prévisions du modèle, cellule par cellule. Elle répond au
point 5 du sujet Daher : rendre les résultats lisibles par un expert métier et lui
permettre de juger la fiabilité d'une prévision.

Page locale : ouvrir `index.html` dans un navigateur. Elle n'a pas besoin d'internet et
ne lit aucun fichier hors de son dossier : Safari refuse à une page locale les fichiers
d'un dossier parent.

`releve/` est une copie de la feuille de style et des polices du relevé (`../visuel/`).
Si le style du relevé change, la recopier :

```
cp visuel/style.css visuel/polices.css explorateur/releve/ && cp -R visuel/fonts explorateur/releve/
```

**Ne pas publier en ligne** : `donnees.js` contient des valeurs tirées des données du challenge.

## Ce que montre la page

Pour une cellule et une origine (un instant de sa vie) :

- **le graphique** :
  - les check-ups connus à l'origine et l'ancrage (dernier check-up) ;
  - la prévision, avec sa bande de fiabilité à 80 % ;
  - la référence physique (loi en racine) ;
  - les cellules jumelles du train, alignées sur le SoH de l'ancrage ;
  - le SoH réel (passé en clair, futur en pointillé) ;
  - le seuil de fin de vie, avec les traversées prévue et réelle ;
- **l'erreur de chaque origine** sur toute la vie de la cellule, modèle contre référence
  (un clic s'y place) ;
- **à l'horizon choisi** (clic sur le graphique), de l'ancrage à la prévision :
  - la chute de référence ;
  - la correction LightGBM et la correction du réseau, avec leur poids ;
  - les bornes et la projection isotone ;
- **pourquoi** :
  - la voie suivie (avec jumelles, modèles « seuls », autre domaine) ;
  - la condition d'essai reconnue ;
  - la pente récente, le détecteur de genou ;
  - ce que disent les jumelles à cet horizon ;
- **fiabilité et fin de vie** :
  - la bande attendue, avec le nombre de cellules qui la fondent ;
  - l'EFC prévu et réel du passage sous le seuil (80 % par défaut, réglable) ;
  - la MAE de l'origine.

« Rejouer la vie » fait défiler les origines. Les flèches du clavier avancent d'une
origine. L'adresse (`#cellule=…&o=…&h=…`) garde la vue en cours.

## D'où viennent les données

`preparer.py` écrit `donnees.js` en 4 minutes environ.

- **Cellules** : les 26 cellules mises de côté pour le test de bout en bout
  (`gradient_boosting/validation_locale/test.parquet`).
- **Modèle** : `gradient_boosting/essai_local/mlp_test/final_mlp`, entraîné sans ces cellules,
  avec le même code que la soumission.
  - Le script rejoue le protocole du serveur : une origine toutes les 8 lignes, des cibles
    toutes les 8 lignes.
  - Il retrouve la MAE de l'évaluateur officiel (2,263).
  - Une origine sur 7 est recalculée avec `submission.predict` pour vérifier que les deux
    résultats sont identiques.
- **Bande de fiabilité** :
  - ce sont les quantiles 10 % et 90 % de l'erreur du mélange en validation croisée par
    cellule (prédictions hors bloc de `gradient_boosting/cache/`) ;
  - ils sont calculés sur les 105 autres cellules, par groupe, nombre de check-ups et horizon,
    puis interpolés en log de l'horizon ;
  - sur les 26 cellules, la valeur réelle tombe dans la bande environ 3 fois sur 4, pour
    80 % visés. C'est une mesure honnête de l'erreur attendue, pas un intervalle garanti.

```
uv run --no-project -p 3.12 --with pandas --with pyarrow --with numpy python explorateur/preparer.py
```
