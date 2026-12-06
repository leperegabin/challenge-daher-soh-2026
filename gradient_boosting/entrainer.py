"""Entraînement final et export de la soumission.

Usage :
    python entrainer.py                                    # toutes les cellules du train
    python entrainer.py --exclure validation_locale/test.parquet --sortie essai_local/lgbm
        (pour un test de bout en bout avec l'évaluateur officiel)

Écrit dans le dossier de sortie :
    foret.npz       arbres aplatis (moyenne des modèles), lus par arbres.py
    foret_seul.npz  idem pour le modèle sans jumelles (option --aiguillage)
    jumeaux.npz   trajectoires des cellules du train, rangées par condition
    modele.json   colonnes, cible, pente de population, paramètres
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

import paires as pr
import variables as var
from arbres import Foret, aplatir
from valider import PARAMS, entrainer

SUBMISSION = pr.ICI / "submission"
CODE = ["submission.py", "variables.py", "arbres.py", "reseau.py", "requirements.txt"]


def exporter_jumeaux(O, cellules, fichier):
    sel = O[O["cell_id"].isin(cellules)]
    g = sel.groupby("cell_id", sort=True)
    cles = g["cle"].last()
    cles = cles[cles != ""]
    efc = [g.get_group(c)["efc"].to_numpy() for c in cles.index]
    soh = [g.get_group(c)["soh"].to_numpy() for c in cles.index]
    debuts = np.r_[0, np.cumsum([len(e) for e in efc])]
    np.savez_compressed(fichier, cellules=cles.index.to_numpy().astype(str),
                        cles=cles.to_numpy().astype(str), debuts=debuts,
                        efc=np.concatenate(efc), soh=np.concatenate(soh))
    return len(cles)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cible", default="residu")
    ap.add_argument("--arbres", type=int, default=1500)
    ap.add_argument("--max-couples", type=int, default=4000)
    ap.add_argument("--graines", type=int, default=3, help="modèles moyennés")
    ap.add_argument("--part-cellules", type=float, default=1.0,
                    help="part des cellules vue par chaque modèle (ensachage)")
    ap.add_argument("--params", default="{}", help="JSON qui complète PARAMS")
    ap.add_argument("--exclure", default="", help="parquet dont les cellules sont exclues")
    ap.add_argument("--sans-jumeaux", action="store_true")
    ap.add_argument("--aiguillage", action="store_true",
                    help="ajoute un modèle sans jumelles pour les cellules qui n'en ont pas")
    ap.add_argument("--params-seul", default="{}", help="JSON qui complète PARAMS (modèle seul)")
    ap.add_argument("--arbres-seul", type=int, default=0)
    ap.add_argument("--graines-seul", type=int, default=0)
    ap.add_argument("--part-seul", type=float, default=None)
    ap.add_argument("--sortie", default=str(SUBMISSION))
    args = ap.parse_args()
    sortie = Path(args.sortie).resolve()
    sortie.mkdir(parents=True, exist_ok=True)
    if sortie != SUBMISSION.resolve():
        for f in CODE:
            shutil.copy(SUBMISSION / f, sortie / f)

    df = pr.charger()
    O = pr.table_origines(df)
    cellules = np.sort(O["cell_id"].unique())
    if args.exclure:
        exclues = pd.read_parquet(args.exclure, columns=["cell_id"])["cell_id"].unique()
        cellules = np.setdiff1d(cellules, exclues)
    print(f"{len(cellules)} cellules d'entraînement")
    pente_pop = pr.pente_population(O, cellules)
    bib = None if args.sans_jumeaux else pr.bibliotheque(O, cellules)

    params = {**PARAMS, **json.loads(args.params)}
    params_seul = {**params, **json.loads(args.params_seul)}
    debut = time.time()

    def ensemble(nom, p, n_arbres, seul, graines, part):
        """Entraîne `graines` modèles (ensachage stratifié par cellules), exporte leur moyenne."""
        modeles = []
        for g in range(graines):
            rng = np.random.default_rng(100 + g)      # un tirage de cellules et de couples
            cel = pr.tirer_cellules(O, cellules, part, rng)
            train = pr.Couples(O, cel, pente_pop, args.max_couples, rng, bib)
            modeles.append(entrainer(train, args.cible, {**p, "seed": g}, n_arbres, seul))
            print(f"{nom} : modèle {g + 1}/{graines}, {len(train)} couples, "
                  f"{time.time() - debut:.0f} s", flush=True)
        tableaux = aplatir([m.dump_model() for m in modeles])
        np.savez_compressed(sortie / f"{nom}.npz", **tableaux)
        # contrôle : l'évaluation numpy reproduit LightGBM
        X = var.masquer_jumeaux(train.X[:20000]) if seul else train.X[:20000]
        ref = np.mean([m.predict(X) for m in modeles], axis=0)
        ecart = np.max(np.abs(Foret(tableaux).predict(X) - ref))
        print(f"{nom} : écart numpy / LightGBM = {ecart:.2e}")
        if ecart > 1e-6:
            raise RuntimeError("l'évaluation numpy des arbres ne reproduit pas LightGBM")

    ensemble("foret", params, args.arbres, False, args.graines, args.part_cellules)
    aiguillage = args.aiguillage and bib is not None
    if aiguillage:
        ensemble("foret_seul", params_seul, args.arbres_seul or args.arbres, True,
                 args.graines_seul or args.graines,
                 args.part_cellules if args.part_seul is None else args.part_seul)
    elif (sortie / "foret_seul.npz").exists():
        (sortie / "foret_seul.npz").unlink()

    n_jum = 0
    if bib is not None:
        n_jum = exporter_jumeaux(O, cellules, sortie / "jumeaux.npz")
    elif (sortie / "jumeaux.npz").exists():
        (sortie / "jumeaux.npz").unlink()
    meta = dict(colonnes=var.COLONNES, cible=args.cible, pente_population=pente_pop,
                plancher=30.0, jumeaux=bib is not None, aiguillage=aiguillage,
                n_cellules_jumelles=n_jum, params_seul=params_seul if aiguillage else None,
                arbres_seul=(args.arbres_seul or args.arbres) if aiguillage else None,
                graines_seul=(args.graines_seul or args.graines) if aiguillage else None,
                arbres=args.arbres, graines=args.graines, max_couples=args.max_couples,
                part_cellules=args.part_cellules,
                params=params, cellules_entrainement=len(cellules))
    (sortie / "modele.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False),
                                        encoding="utf-8")
    print(f"soumission écrite dans {sortie}")


if __name__ == "__main__":
    main()
