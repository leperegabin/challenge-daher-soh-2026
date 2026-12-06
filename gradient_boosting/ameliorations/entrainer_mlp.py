"""Entraîne les MLP finaux et construit une soumission candidate LightGBM + MLP.

Part d'un dossier de soumission LightGBM déjà entraîné (--base), le copie dans --sortie,
y ajoute reseau.py, le nouveau submission.py et les poids des réseaux (reseau.npz,
reseau_seul.npz), puis inscrit les parts du mélange dans modele.json.
Les MLP doivent voir les mêmes cellules que les modèles LightGBM de --base (contrôlé).

Usage (depuis gradient_boosting/) :
    python ameliorations/entrainer_mlp.py --base essai_local/final \
        --exclure validation_locale/test.parquet --sortie essai_local/mlp_test/final_mlp
    python ameliorations/entrainer_mlp.py --base submission --sortie ameliorations/soumission_mlp
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
sys.path.insert(0, str(ICI / "code"))
import p3_mlp as p3  # noqa: E402
import reseau as rs  # noqa: E402

pr, var = p3.pr, p3.var


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="dossier de soumission LightGBM")
    ap.add_argument("--sortie", required=True)
    ap.add_argument("--exclure", default="", help="parquet dont les cellules sont exclues")
    ap.add_argument("--modeles", type=int, default=4, help="MLP moyennés par variante")
    ap.add_argument("--melange", default='{"jumelles": 0.3, "sans_jumelle": 0.3, "autres": 0.2}')
    ap.add_argument("--epoques", type=int, default=20)
    ap.add_argument("--lot", type=int, default=2048)
    ap.add_argument("--taux", type=float, default=3e-3)
    ap.add_argument("--decroissance", type=float, default=1e-3)
    ap.add_argument("--abandon", type=float, default=0.1)
    ap.add_argument("--couches", default="256,128,64")
    a = ap.parse_args()
    a.couches = [int(x) for x in a.couches.split(",")]
    base, sortie = (pr.ICI / a.base).resolve(), (pr.ICI / a.sortie).resolve()
    assert sortie != (pr.ICI / "submission").resolve(), "on n'écrit pas dans submission/"
    if sortie.exists():
        shutil.rmtree(sortie)
    shutil.copytree(base, sortie, ignore=shutil.ignore_patterns("__pycache__"))
    for f in ("reseau.py", "submission.py"):
        shutil.copy(ICI / "code" / f, sortie / f)

    O = pr.table_origines(pr.charger())
    cellules = np.sort(O["cell_id"].unique())
    if a.exclure:
        exclues = pd.read_parquet(a.exclure, columns=["cell_id"])["cell_id"].unique()
        cellules = np.setdiff1d(cellules, exclues)
    pente_pop = pr.pente_population(O, cellules)
    meta = json.loads((sortie / "modele.json").read_text(encoding="utf-8"))
    assert meta["cellules_entrainement"] == len(cellules) and \
        abs(meta["pente_population"] - pente_pop) < 1e-12, "cellules différentes de --base"
    bib = pr.bibliotheque(O, cellules)
    print(f"{len(cellules)} cellules d'entraînement")

    debut = time.time()
    for nom, masque in (("reseau", False), ("reseau_seul", True)):
        tableaux, reseaux = None, []
        for g in range(a.modeles):
            rng = np.random.default_rng(200 + g)          # un tirage de couples par réseau
            train = pr.Couples(O, cellules, pente_pop, 4000, rng, bib)
            X = var.masquer_jumeaux(train.X) if masque else np.asarray(train.X, np.float32)
            y = var.cible_depuis_soh(train.s_t, train.s_star, train.chute, "residu")
            if tableaux is None:
                tableaux = rs.ajuster_echelle(X)
            net = p3.entrainer_mlp(rs.entrees(tableaux, X), y, train.poids_cellule, 1000 + g, a)
            reseaux.append(net)
            k = 0
            for couche in net:
                if isinstance(couche, torch.nn.Linear):
                    tableaux[f"W{g}_{k}"] = couche.weight.detach().numpy().T.copy()
                    tableaux[f"b{g}_{k}"] = couche.bias.detach().numpy().copy()
                    k += 1
            print(f"{nom} : réseau {g + 1}/{a.modeles}, {len(train)} couples, "
                  f"{time.time() - debut:.0f} s", flush=True)
        tableaux["n_modeles"], tableaux["n_couches"] = np.int64(a.modeles), np.int64(k)
        np.savez_compressed(sortie / f"{nom}.npz", **tableaux)
        # contrôle : l'évaluation numpy (fichier relu) reproduit torch
        Xc = X[:20000]
        ref = np.mean([p3.predire(n, rs.entrees(tableaux, Xc)) for n in reseaux], axis=0)
        ecart = np.max(np.abs(rs.Reseau.charger(sortie / f"{nom}.npz").predict(Xc) - ref))
        print(f"{nom} : écart numpy / torch = {ecart:.2e}")
        if ecart > 1e-3:
            raise RuntimeError("l'évaluation numpy des réseaux ne reproduit pas torch")

    meta["melange"] = json.loads(a.melange)
    meta["mlp"] = dict(modeles=a.modeles, couches=a.couches, epoques=a.epoques, lot=a.lot,
                       taux=a.taux, decroissance=a.decroissance, abandon=a.abandon)
    (sortie / "modele.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False),
                                        encoding="utf-8")
    print(f"soumission candidate écrite dans {sortie}")


if __name__ == "__main__":
    main()
