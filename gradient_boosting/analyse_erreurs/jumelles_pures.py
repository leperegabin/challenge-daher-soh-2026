"""Prédicteur « jumelles seules » : SoH(e_t) = s* - chute des jumelles alignée sur le SoH.

Sert de repère dans l'analyse des erreurs : sur les cellules qui ont des jumelles, que
gagne le modèle par rapport à la simple copie de la trajectoire de ses jumelles, et
les jumelles annoncent-elles mieux le genou que le modèle ?
Les jumelles sont celles des cellules d'entraînement du bloc (comme en validation croisée).

Usage : python analyse_erreurs/jumelles_pures.py   (depuis gradient_boosting/, après
analyse_erreurs.py qui écrit cellules.csv). Écrit analyse_erreurs/jumelles_pures.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI.parent))
sys.path.insert(0, str(ICI.parent / "submission"))
import paires as pr  # noqa: E402
import valider  # noqa: E402
import variables as var  # noqa: E402

METHODES = ("final", "ref", "jum_soh", "jum_echelle", "jum_efc", "melange")


def resume(r, w):
    """MAE et biais de la classe, couples pondérés comme dans la métrique du serveur."""
    wx = w[r.index] / w[r.index].sum()
    out = {"n_cellules": int(r["cellule"].nunique()), "part": float(w[r.index].sum())}
    for m in METHODES:
        e = r[m] - r["s_t"]
        out[f"classe_mae_{m}"] = float((wx * e.abs()).sum())
        out[f"classe_biais_{m}"] = float((wx * e).sum())
    return out


def main():
    d = pd.read_parquet(ICI.parent / "cache" / "oof_cellule.parquet")
    cel = pd.read_csv(ICI / "cellules.csv", index_col=0)
    O = pr.table_origines(pr.charger())
    cellules, blocs = valider.blocs_validation(O, "cellule")
    res = []
    for b, (i_tr, _) in enumerate(blocs):
        bib = pr.bibliotheque(O, cellules[i_tr])
        x = d[(d["bloc"] == b) & (d["cle_origine"] != "")]
        for (cell, _), y in x.groupby(["cellule", "I"], sort=False):
            J = bib.colonnes(y["cle_origine"].iloc[0], y["s_star"].iloc[0], y["e_star"].iloc[0],
                             y["e_t"].to_numpy(), exclure=cell)
            if J["jum_n"][0] == 0:
                continue
            s, e_t = y["s_star"].to_numpy(), y["e_t"].to_numpy()
            r = pd.DataFrame({"cellule": cell, "s_t": y["s_t"].to_numpy(),
                              "e_t": e_t, "e_star": y["e_star"].to_numpy(),
                              "poids": y["poids"].to_numpy(), "jum_n": J["jum_n"],
                              "couverture": J["jum_couverture"],
                              "final": y["pred_final"].to_numpy(),
                              "ref": y["pred_ref"].to_numpy()})
            for nom in ("soh", "echelle", "efc"):
                p = s - J[f"jum_chute_{nom}"]
                r[f"jum_{nom}"] = var.bornes(np.where(np.isfinite(p), p, r["ref"]), s, e_t,
                                             monotone=False)
            r["melange"] = 0.5 * (r["final"] + r["jum_soh"])
            res.append(r)
    r = pd.concat(res, ignore_index=True)
    eg = r["cellule"].map(cel["efc_genou"])
    r["phase"] = np.where(eg.isna(), "pas de genou",
                          np.where(r["e_t"] < eg, "avant → avant",
                                   np.where(r["e_star"] < eg, "avant → après", "après → après")))
    w = r["poids"] / d["cellule"].nunique()        # poids de la métrique (toutes cellules)
    sortie = {"toutes": resume(r, w)}
    for ph, x in r.groupby("phase"):
        sortie[ph] = resume(x, w)
    # trajectoire de la jumelle couvrant ou non la cible (au-delà : prolongement linéaire)
    for nom, x in (("cible couverte par les jumelles", r[r["couverture"] >= 0.5]),
                   ("cible au-delà de la fin des jumelles", r[r["couverture"] < 0.5])):
        wx = w[x.index]
        sortie[nom] = {"part": float(wx.sum())}
        for m in ("final", "jum_soh"):
            e = x[m] - x["s_t"]
            sortie[nom][f"classe_mae_{m}"] = float((wx * e.abs()).sum() / wx.sum())
            sortie[nom][f"classe_biais_{m}"] = float((wx * e).sum() / wx.sum())
    print(json.dumps(sortie, indent=1, ensure_ascii=False))
    (ICI / "jumelles_pures.json").write_text(json.dumps(sortie, indent=1, ensure_ascii=False),
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
