"""Outils communs aux essais de `ameliorations/` : lecture des prédictions hors bloc,
score du serveur (MAE par cellule puis moyenne), projection isotone par origine,
comparaison appariée entre deux jeux de prédictions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ICI = Path(__file__).resolve().parent
GB = ICI.parent
sys.path.insert(0, str(GB / "submission"))
import variables as var  # noqa: E402

CACHE = GB / "cache"
OOF = {0: "oof_genou_g0_temoin.parquet", 1: "oof_genou_g0_graine1.parquet"}


def lire(graine):
    """Prédictions hors bloc de la référence (3 modèles principaux), triées par
    cellule, origine puis EFC cible. Ajoute le groupe de chaque cellule."""
    d = pd.read_parquet(CACHE / OOF[graine])
    d = d.sort_values(["cellule", "I", "e_t"], kind="stable").reset_index(drop=True)
    cap = d.groupby("cellule")["capacite"].transform("median")
    seul = d.groupby("cellule")["seul_utilise"].transform("mean") > 0.5   # par cellule
    d["groupe"] = np.where(cap < 2.75, "B", np.where(cap > 4.0, "C",
                           np.where(seul, "A sans jumelle", "A avec jumelles")))
    d["s_connu"] = soh_connu(d)
    return d


def soh_connu(d):
    """SoH d'une cible déjà dépassée, tel que le modèle peut le calculer : interpolation
    linéaire entre les CU mesurés (e_star, s_star) de la cellule. Pour une cible d'EFC
    <= e_star de l'origine courante, seuls des CU déjà connus interviennent."""
    s = np.empty(len(d))
    es, ss, et = d["e_star"].to_numpy(float), d["s_star"].to_numpy(float), d["e_t"].to_numpy()
    for _, idx in d.groupby("cellule", sort=False).indices.items():
        cu = np.unique(np.c_[es[idx], ss[idx]], axis=0)
        s[idx] = np.interp(et[idx], cu[:, 0], cu[:, 1])
    return s


def borner(d, soh):
    return np.clip(np.asarray(soh, float), 30.0, d["s_star"].to_numpy() + 0.5)


def isotone(d, soh):
    """Projection isotone par origine (d trié par cellule, I, e_t)."""
    soh = np.array(soh, dtype=float, copy=True)
    I = d["I"].to_numpy()
    debuts = np.flatnonzero(np.r_[True, I[1:] != I[:-1]])
    fins = np.r_[debuts[1:], len(soh)]
    for a, b in zip(debuts, fins):
        if b - a > 1:
            soh[a:b] = var.isotone_decroissante(soh[a:b])
    return soh


def finir(d, soh):
    """Bornes puis projection isotone : ce que fait submission.predict."""
    return isotone(d, borner(d, soh))


def par_cellule(d, soh):
    err = np.abs(np.asarray(soh) - d["s_t"].to_numpy())
    assert np.isfinite(err).all(), "prédiction non finie : elle serait ignorée par la moyenne"
    return pd.Series(err).groupby(d["cellule"].to_numpy()).mean()


def resume(d, soh, ref=None, nom=""):
    """Score : toutes / A / B / C (+ sous-groupes de A) ; si ref : écart et cellules
    améliorées / dégradées (seuil 0,005 point)."""
    m = par_cellule(d, soh)
    g = d.groupby("cellule")["groupe"].first().reindex(m.index)
    est_a = g.str.startswith("A")
    r = {"essai": nom, "toutes": m.mean(), "A": m[est_a].mean(), "B": m[g == "B"].mean(),
         "C": m[g == "C"].mean(), "A avec": m[g == "A avec jumelles"].mean(),
         "A sans": m[g == "A sans jumelle"].mean()}
    if ref is not None:
        m0 = par_cellule(d, ref)
        r["écart"] = m.mean() - m0.mean()
        r["mieux"] = int((m < m0 - 0.005).sum())
        r["pire"] = int((m > m0 + 0.005).sum())
    return r
