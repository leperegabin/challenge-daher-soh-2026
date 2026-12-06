"""Piste 4 : comparer deux MLP dans le mélange (même règle, mêmes blocs, même graine).

Affiche LightGBM seul, le mélange avec le MLP A (référence) et le mélange avec le MLP B.
Pour le mélange B, l'écart et les cellules améliorées / dégradées sont mesurés par rapport
au mélange A.
Usage : python ameliorations/p4_comparer_mlp.py REF.parquet MLP_A.parquet MLP_B.parquet [w_j w_s w_a]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import outils as ou

pd.set_option("display.width", 220)
ou.OOF[9] = Path(sys.argv[1]).resolve()
d = ou.lire(9)
for nom, f in (("A", sys.argv[2]), ("B", sys.argv[3])):
    m = pd.read_parquet(f).drop(columns="s_t").rename(
        columns={"mlp_principal": f"principal_{nom}", "mlp_seul": f"seul_{nom}"})
    d = d.merge(m, on=["bloc", "cellule", "I", "J"], how="left", validate="1:1")
    assert d[f"principal_{nom}"].notna().all(), "couples différents de la référence"
d = d.sort_values(["cellule", "I", "e_t"], kind="stable").reset_index(drop=True)
w_j, w_s, w_a = (float(x) for x in sys.argv[4:7]) if len(sys.argv) > 4 else (0.3, 0.3, 0.2)
reconnue = (d["cle_origine"] != "").to_numpy()
seul = d["seul_utilise"].to_numpy()
w = np.where(seul, w_s, np.where(reconnue, w_j, w_a))


def mlp(nom):
    return np.where(seul, d[f"seul_{nom}"], d[f"principal_{nom}"])


lgbm = ou.finir(d, d["pred_final"])
mel = {n: ou.finir(d, (1 - w) * d["pred_final"] + w * mlp(n)) for n in "AB"}
lignes = [ou.resume(d, lgbm, nom="LightGBM seul"),
          ou.resume(d, ou.finir(d, mlp("A")), nom="MLP A seul"),
          ou.resume(d, ou.finir(d, mlp("B")), nom="MLP B seul"),
          ou.resume(d, mel["A"], lgbm, "mélange A (écart à LightGBM)"),
          ou.resume(d, mel["B"], mel["A"], "mélange B (écart au mélange A)")]
for ww in (0.4, 0.5):      # un meilleur MLP peut mériter une part plus grande
    wb = np.where(seul, ww, np.where(reconnue, ww, w_a))
    lignes.append(ou.resume(d, ou.finir(d, (1 - wb) * d["pred_final"] + wb * mlp("B")), mel["A"],
                            f"mélange B, part {ww} en A (écart au mélange A)"))
print(pd.DataFrame(lignes).set_index("essai").round(3).to_string())
