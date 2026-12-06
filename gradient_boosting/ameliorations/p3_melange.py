"""Piste 3 : mélange LightGBM + MLP sur les prédictions hors bloc.

pred = (1 - w) * LightGBM + w * MLP, chacun avec le même aiguillage (principal / seul),
puis bornes et projection isotone.

Usage : python ameliorations/p3_melange.py cache/oof_genou_g0_temoin.parquet cache/mlp_cellule_g0.parquet
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import outils as ou

pd.set_option("display.width", 220)
ref_f, mlp_f = sys.argv[1], sys.argv[2]
ou.OOF[9] = Path(ref_f).resolve()
d = ou.lire(9)
m = pd.read_parquet(mlp_f)
n = len(d)
d = d.merge(m.drop(columns="s_t"), on=["bloc", "cellule", "I", "J"], how="left", validate="1:1")
assert len(d) == n and d["mlp_principal"].notna().all(), "couples différents de la référence"
d = d.sort_values(["cellule", "I", "e_t"], kind="stable").reset_index(drop=True)

mlp = np.where(d["seul_utilise"], d["mlp_seul"], d["mlp_principal"])
ref = ou.finir(d, d["pred_final"])
lignes = [ou.resume(d, ref, nom="référence LightGBM"),
          ou.resume(d, ou.finir(d, mlp), ref, "MLP seul (w=1)")]
for w in (0.1, 0.2, 0.3, 0.4, 0.5):
    lignes.append(ou.resume(d, ou.finir(d, (1 - w) * d["pred_final"] + w * mlp), ref, f"w={w}"))
for w in (0.2, 0.3, 0.5):     # mélange limité à un groupe
    for grp in ("A avec jumelles", "A sans jumelle", "B", "C"):
        ww = np.where(d["groupe"] == grp, w, 0.0)
        lignes.append(ou.resume(d, ou.finir(d, (1 - ww) * d["pred_final"] + ww * mlp), ref,
                                f"w={w} {grp}"))
# modèles « seul » comparés sur toutes les cellules A (variables des jumelles masquées)
a = d[d["groupe"].str.startswith("A")]
r0 = ou.borner(a, a["pred_seul"])
print("Modèles « seul » sur toutes les cellules A (sans isotone) :",
      {"LightGBM": round(ou.par_cellule(a, r0).mean(), 3),
       "MLP": round(ou.par_cellule(a, ou.borner(a, a["mlp_seul"])).mean(), 3),
       "moitié-moitié": round(ou.par_cellule(a, ou.borner(a, 0.5 * a["pred_seul"] + 0.5 * a["mlp_seul"])).mean(), 3)})
print(pd.DataFrame(lignes).set_index("essai").round(3).to_string())
