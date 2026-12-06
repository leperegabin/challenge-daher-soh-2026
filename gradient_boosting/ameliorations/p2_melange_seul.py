"""Piste 2 : mélanger le modèle principal et le modèle « seul » (déjà entraînés).

pred = (1 - w) * choix actuel + w * autre modèle, pour chaque groupe de cellules.
Tout vient des prédictions hors bloc en cache : aucun entraînement."""
import numpy as np
import pandas as pd

import outils as ou

pd.set_option("display.width", 200)
for graine in (0, 1):
    d = ou.lire(graine)
    ref = ou.finir(d, d["pred_final"])
    autre = np.where(d["seul_utilise"], d["pred_principal"], d["pred_seul"])
    lignes = [ou.resume(d, ref, nom="référence")]
    for w in (0.1, 0.2, 0.3, 0.5):
        lignes.append(ou.resume(d, ou.finir(d, (1 - w) * d["pred_final"] + w * autre), ref,
                                f"w={w} partout"))
        for grp in ("A avec jumelles", "A sans jumelle", "B", "C"):
            ww = np.where(d["groupe"] == grp, w, 0.0)
            lignes.append(ou.resume(d, ou.finir(d, (1 - ww) * d["pred_final"] + ww * autre),
                                    ref, f"w={w} {grp}"))
    print(f"\ngraine {graine}")
    print(pd.DataFrame(lignes).set_index("essai").round(3).to_string())
