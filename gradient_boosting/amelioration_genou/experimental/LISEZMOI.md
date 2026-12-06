# Code expérimental : variables de genou des jumelles

Ces fichiers sont les versions de `submission/variables.py` et `submission/submission.py` qui
ont servi aux expériences de `amelioration_genou/` : variables de genou des jumelles et
recalage sur la vitesse. Elles n'ont pas été retenues pour la soumission : voir
`amelioration_genou/amelioration_genou.pdf`, chapitres 3 et 4. Les versions retenues sont
dans `amelioration_genou/soumission_reference/`.

`paires.py`, `valider.py` et `entrainer.py` marchent avec les deux versions : rien d'autre à
changer. (`experimental/paires.py` est une copie de `paires.py`, gardée pour mémoire.)

Pour refaire les expériences, depuis `gradient_boosting/` :

```
cp amelioration_genou/experimental/variables.py  submission/variables.py
cp amelioration_genou/experimental/submission.py submission/submission.py

# exemple : témoin (nouvelles variables masquées) puis les 9 variables de genou
V1=jum_genou_part,jum_genou_ecart,jum_genou_reste,jum_genou_apres,jum_genou_pente,jum_genou_rapport,jum_genou_apres_propre,jum_genou_surplus,jum_genou_surplus_jum
VIT=jum_log_rho,jum_chute_vitesse,jum_ratio_vitesse,jum_genou_apres_vitesse,jum_genou_surplus_vitesse
P='{"num_leaves": 63, "min_data_in_leaf": 300, "num_threads": 3}'
R='{"num_leaves": 15, "min_data_in_leaf": 1000, "feature_fraction": 0.5, "lambda_l2": 10}'
B=(--decoupe cellule --cibles residu --arbres 400 --sacs 3 --part-cellules 0.8 --aiguillage
   --params "$P" --params-seul "$R" --sacs-seul 1 --part-seul 1.0)
python valider.py "${B[@]}" --masquer "$V1,$VIT" --oof cache/oof_genou_g0_temoin.parquet --sortie journaux/genou_g0_temoin.csv
python valider.py "${B[@]}" --masquer "$VIT" --oof cache/oof_genou_g1_tout.parquet --sortie journaux/genou_g1_tout.csv
python amelioration_genou/diagnostics.py

# puis remettre les versions retenues (la soumission entraînée en dépend)
cp amelioration_genou/soumission_reference/variables.py submission/variables.py
cp ameliorations/code/submission.py                     submission/submission.py
```

Depuis l'ajout du MLP (`AMELIORATIONS.md`, piste 3), le `submission.py` retenu est celui de
`ameliorations/code/`. `soumission_reference/` garde la soumission LightGBM seule, telle
qu'elle était avant ce mélange.

g1 a été lancé avant l'ajout des variables « vitesse ». Pour le reproduire avec ce code, il
faut donc les masquer. Masquer une variable revient à la retirer : LightGBM ignore une
colonne entièrement manquante, et le témoin redonne exactement 2,440.
