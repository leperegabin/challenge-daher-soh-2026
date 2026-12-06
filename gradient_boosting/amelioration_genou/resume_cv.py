"""Tableau récapitulatif des validations croisées des variantes (journaux/genou_*.csv).

Usage (depuis gradient_boosting/) : python amelioration_genou/resume_cv.py [motif]
Affiche, pour chaque variante, la MAE macro et par domaine de la prédiction finale
(modèle principal + aiguillage vers le modèle « seul »), au dernier nombre d'arbres ; et,
si valider.py les a notées, la MAE après projection isotone (macro_iso) et avec une
partie seulement des modèles principaux (macro_3sacs, macro_5sacs...).
"""
import re
import sys
from pathlib import Path

import pandas as pd

GB = Path(__file__).resolve().parent.parent
NOMS = {"3.0Ah": "A", "2.5Ah": "B", "5.0Ah": "C"}


def lire(fichier):
    r = pd.read_csv(fichier, index_col=0).rename(columns=NOMS)
    aig = [m for m in r.index if re.fullmatch(r"\w+_aig@\d+", m)]
    if not aig:
        aig = [m for m in r.index if re.fullmatch(r"(residu|ratio)@\d+", m)]
    n = max(int(m.split("@")[1]) for m in aig)
    ligne = r.loc[[m for m in aig if m.endswith(f"@{n}")][0]]
    res = {"arbres": n, **{k: float(ligne[k]) for k in ("macro", "A", "B", "C")},
           **{f"macro@{k}": float(r.loc[m, "macro"]) for m in aig
              for k in [int(m.split("@")[1])] if k != n and k >= 300}}
    # projection isotone et moyennes partielles (--sacs-partiels), si notées
    for m in r.index:
        x = re.fullmatch(r"\w+_aig_(iso|\d+sacs)@(\d+)", m)
        if x and int(x.group(2)) == n:
            res[f"macro_{x.group(1)}"] = float(r.loc[m, "macro"])
    return res


def main():
    motif = sys.argv[1] if len(sys.argv) > 1 else "genou_*"
    lignes = {}
    for f in sorted(GB.glob(f"journaux/{motif}.csv")):
        if f.name.endswith(("_par_cellule.csv", "_importance.csv")):
            continue
        try:
            lignes[f.stem.replace("genou_", "")] = lire(f)
        except (KeyError, ValueError):
            continue
    t = pd.DataFrame(lignes).T
    pd.set_option("display.width", 200)
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
