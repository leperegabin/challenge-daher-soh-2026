"""Piste 3 : quel MLP mélanger à LightGBM, et avec quel poids, pour chaque groupe ?

Pour chaque groupe de cellules, MAE du groupe pour
    pred = (1 - w) * LightGBM (choix de l'aiguillage) + w * partenaire,
où le partenaire est le MLP « principal », le MLP « seul » ou leur moyenne.
Usage : python ameliorations/p3_partenaires.py REF.parquet MLP.parquet"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import outils as ou

pd.set_option("display.width", 220)
ou.OOF[9] = Path(sys.argv[1]).resolve()
d = ou.lire(9)
m = pd.read_parquet(sys.argv[2])
d = d.merge(m.drop(columns="s_t"), on=["bloc", "cellule", "I", "J"], how="left", validate="1:1")
assert d["mlp_principal"].notna().all()
d = d.sort_values(["cellule", "I", "e_t"], kind="stable").reset_index(drop=True)
part = {"MLP principal": d["mlp_principal"], "MLP seul": d["mlp_seul"],
        "moyenne des deux": 0.5 * (d["mlp_principal"] + d["mlp_seul"])}
grp = d.groupby("cellule")["groupe"].first()
lignes = []
for nom, p in part.items():
    for w in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        mae = ou.par_cellule(d, ou.finir(d, (1 - w) * d["pred_final"] + w * p))
        lignes.append({"partenaire": nom, "w": w, **mae.groupby(grp.reindex(mae.index)).mean()})
t = pd.DataFrame(lignes).set_index(["partenaire", "w"])
print(t.round(3).to_string())
