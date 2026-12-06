"""Piste 3 : la règle de mélange telle qu'elle sera codée dans submission.predict.

Pour chaque couple, selon l'origine :
    condition reconnue, aucune jumelle : (1 - w_s) * LightGBM seul      + w_s * MLP seul
    condition reconnue, jumelles       : (1 - w_j) * LightGBM principal + w_j * MLP principal
    autre domaine (B, C)               : (1 - w_a) * LightGBM principal + w_a * MLP principal
puis bornes et projection isotone.
Usage : python ameliorations/p3_regle.py REF.parquet MLP.parquet [w_j w_s w_a]"""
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
assert d["mlp_principal"].notna().all(), "couples différents de la référence"
d = d.sort_values(["cellule", "I", "e_t"], kind="stable").reset_index(drop=True)
reconnue = (d["cle_origine"] != "").to_numpy()
seul = d["seul_utilise"].to_numpy()
mlp = np.where(seul, d["mlp_seul"], d["mlp_principal"])
ref = ou.finir(d, d["pred_final"])


def regle(w_j, w_s, w_a):
    w = np.where(seul, w_s, np.where(reconnue, w_j, w_a))
    return ou.finir(d, (1 - w) * d["pred_final"] + w * mlp)


essais = [(0.3, 0.4, 0.2), (0.3, 0.3, 0.3), (0.2, 0.4, 0.2), (0.3, 0.5, 0.2), (0.3, 0.4, 0.0),
          (0.2, 0.3, 0.1)]
if len(sys.argv) > 3:
    essais = [tuple(float(x) for x in sys.argv[3:6])]
lignes = [ou.resume(d, ref, nom="référence LightGBM")]
for e in essais:
    lignes.append(ou.resume(d, regle(*e), ref, "jumelles {} / sans {} / autres {}".format(*e)))
print(pd.DataFrame(lignes).set_index("essai").round(3).to_string())
