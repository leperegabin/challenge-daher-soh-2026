"""Post-traitements mesurés sur les prédictions hors bloc (OOF) des validations croisées.

1. Projection isotone : pour chaque origine, la suite des SoH prédits (rangés par EFC
   cible) est remplacée par la suite non croissante la plus proche
   (var.isotone_decroissante, la fonction de la soumission).
2. Nombre de modèles moyennés : la moyenne des OOF de deux graines (2 x 3 modèles)
   comparée à chaque graine seule (3 modèles), sur les couples communs ; puis les moyennes
   partielles (3, 5, 10 modèles) d'une même validation (valider.py --sacs 10
   --sacs-partiels 3,5 : les 3 premiers modèles sont ceux de la validation à 3 modèles).

Usage (depuis gradient_boosting/) :
    python amelioration_genou/post_traitement.py
Résultats : amelioration_genou/post_traitement.json et tables/t_post_traitement.tex.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ICI = Path(__file__).resolve().parent
GB = ICI.parent
sys.path.insert(0, str(GB / "submission"))
import variables as var  # noqa: E402

CLE = ["bloc", "cellule", "I", "J"]
VARIANTES = ["g0_temoin", "g0_graine1", "g1_tout", "g1_graine1", "g5_origine", "g7_decal"]
NOMS = {"3.0Ah": "A", "2.5Ah": "B", "5.0Ah": "C"}


def lire(nom):
    f = GB / "cache" / f"oof_genou_{nom}.parquet"
    if not f.exists():
        return None
    d = pd.read_parquet(f, columns=CLE + ["domaine", "e_t", "s_t", "pred_final", "capacite"])
    return d.sort_values(CLE, kind="stable").reset_index(drop=True)


def isotone_par_origine(d, pred):
    """Projection isotone de chaque origine (couples contigus, EFC cible croissant)."""
    sortie = np.asarray(pred, float).copy()
    for idx in d.groupby(["bloc", "cellule", "I"], sort=False).indices.values():
        if idx.size > 1:
            ordre = idx[np.argsort(d["e_t"].to_numpy()[idx], kind="stable")]
            sortie[ordre] = var.isotone_decroissante(sortie[ordre])
    return sortie


def par_cellule(d, pred):
    return pd.Series(np.abs(np.asarray(pred) - d["s_t"].to_numpy())).groupby(
        d["cellule"].to_numpy()).mean()


def domaines(d):
    cap = d.groupby("cellule")["capacite"].median()
    return cap.map(lambda c: "B" if c < 2.75 else ("C" if c > 4.0 else "A"))


def resume(pc, dom):
    return {"macro": round(float(pc.mean()), 4),
            **{k: round(float(x.mean()), 3) for k, x in pc.groupby(dom.reindex(pc.index))}}


def bootstrap(gain, n=2000, graine=0):
    rng = np.random.default_rng(graine)
    v = gain.to_numpy()
    moy = [v[rng.integers(0, v.size, v.size)].mean() for _ in range(n)]
    return [round(float(np.quantile(moy, 0.025)), 4), round(float(np.quantile(moy, 0.975)), 4)]


def main():
    rapport = {"isotone": {}, "graines": {}}
    oof = {}
    for nom in VARIANTES:
        d = lire(nom)
        if d is None:
            continue
        oof[nom] = d
        dom = domaines(d)
        base = par_cellule(d, d["pred_final"])
        iso = par_cellule(d, isotone_par_origine(d, d["pred_final"]))
        gain = iso - base
        rapport["isotone"][nom] = {
            "base": resume(base, dom), "isotone": resume(iso, dom),
            "gain": round(float(gain.mean()), 4), "ic95": bootstrap(gain),
            "cellules_ameliorees": int((gain < -1e-6).sum()),
            "cellules_degradees": int((gain > 1e-6).sum()), "cellules": int(gain.size),
            "pire_cellule": round(float(gain.max()), 4)}
        print(nom, rapport["isotone"][nom], flush=True)

    # deux graines du même modèle : 3 modèles contre 6 (couples communs)
    for a, b in [("g0_temoin", "g0_graine1"), ("g1_tout", "g1_graine1")]:
        if a not in oof or b not in oof:
            continue
        j = oof[a].merge(oof[b][CLE + ["pred_final"]], on=CLE, suffixes=("", "_2"))
        dom = domaines(j)
        r = {"couples_communs": int(len(j)),
             "graine0": resume(par_cellule(j, j["pred_final"]), dom),
             "graine1": resume(par_cellule(j, j["pred_final_2"]), dom),
             "moyenne": resume(par_cellule(j, 0.5 * (j["pred_final"] + j["pred_final_2"])), dom)}
        moy = 0.5 * (j["pred_final"] + j["pred_final_2"])
        r["moyenne_isotone"] = resume(par_cellule(j, isotone_par_origine(j, moy)), dom)
        rapport["graines"][f"{a}+{b}"] = r
        print(a, b, r, flush=True)

    # nombre de modèles principaux : moyennes partielles d'une même validation (--sacs-partiels)
    rapport["sacs"] = {}
    for nom in ("g0_sacs10", "g0_sacs10_graine1"):
        f = GB / "cache" / f"oof_genou_{nom}.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f).sort_values(CLE, kind="stable").reset_index(drop=True)
        dom = domaines(d)
        r = {}
        for k in ("3sacs", "5sacs", "10sacs"):
            principal = d["pred_principal"] if k == "10sacs" else d[f"pred_principal_{k}"]
            final = np.where(d["seul_utilise"], d["pred_seul"], principal)
            r[k] = resume(par_cellule(d, final), dom)
            r[k + "_isotone"] = resume(par_cellule(d, isotone_par_origine(d, final)), dom)
        rapport["sacs"][nom] = r
        print(nom, r, flush=True)

    (ICI / "post_traitement.json").write_text(json.dumps(rapport, indent=1, ensure_ascii=False),
                                              encoding="utf-8")
    ecrire_table(rapport)


def virgule(x, n=3):
    return f"{x:.{n}f}".replace(".", "{,}").replace("-", "$-$")


def ecrire_table(rapport):
    lignes = []
    for nom, r in rapport["isotone"].items():
        lignes.append(f"  {nom.replace('_', chr(92) + '_')} & {virgule(r['base']['macro'])} & "
                      f"{virgule(r['isotone']['macro'])} & {virgule(r['gain'])} & "
                      f"[{virgule(r['ic95'][0])} ; {virgule(r['ic95'][1])}] & "
                      f"{r['cellules_ameliorees']}/{r['cellules']} \\\\")
    tete = ["\\begin{tabular}{l r r r c c}", "  \\toprule",
            "  \\textsc{validation croisée} & \\textsc{mae} & \\textsc{isotone} & \\textsc{gain} & "
            "\\textsc{intervalle à 95~\\%} & \\textsc{cellules améliorées} \\\\", "  \\midrule"]
    pied = ["  \\bottomrule", "\\end{tabular}"]
    (ICI / "tables").mkdir(exist_ok=True)
    (ICI / "tables" / "t_post_traitement.tex").write_text("\n".join(tete + lignes + pied) + "\n",
                                                          encoding="utf-8")


if __name__ == "__main__":
    main()
