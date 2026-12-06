"""Piste 1 : corriger les prédictions par l'erreur passée du modèle sur la même cellule.

À l'origine I (dernier CU à l'EFC e_star), les cibles d'EFC <= e_star sont « résolues » :
on connaît le SoH mesuré. Les prédictions faites pour elles depuis des origines plus
anciennes donnent l'erreur passée du modèle sur cette cellule :
    chute réelle   d  = s*(I') - SoH(J')
    chute prédite  d^ = s*(I') - pred(I', J')
On teste si le rapport (ou l'écart) entre d et d^ sur une fenêtre récente permet de
corriger la chute prédite à l'origine I. Tout vient des prédictions hors bloc en cache.

Usage : python ameliorations/p1_erreur_passee.py [grille|final]"""
import sys

import numpy as np
import pandas as pd

import outils as ou

pd.set_option("display.width", 220)


def sommes(d, f_cible, f_origine, h_min=0.0, verite="s_connu"):
    """Pour chaque couple : sommes de d, d^ et h sur les couples résolus de sa cellule.

    Résolu pour l'origine I : e_t' <= e_star(I). Fenêtre récente :
      e_t'     >  f_cible   * e_star(I)   (cible résolue récente)
      e_star'  >= f_origine * e_star(I)   (prédiction faite récemment)"""
    n = len(d)
    Sd, Sp, Sh, N = (np.zeros(n) for _ in range(4))
    et, es, I = d["e_t"].to_numpy(), d["e_star"].to_numpy(float), d["I"].to_numpy()
    dr = (d["s_star"] - d[verite]).to_numpy()   # s_connu : calculable à l'inférence
    dp = (d["s_star"] - d["pred_final"]).to_numpy()
    h = d["h"].to_numpy(float)
    for _, idx in d.groupby("cellule", sort=False).indices.items():
        a_et, a_es, a_dr, a_dp, a_h, a_I = et[idx], es[idx], dr[idx], dp[idx], h[idx], I[idx]
        ordre = np.argsort(a_et, kind="stable")
        s_et, s_es, s_dr, s_dp, s_h = a_et[ordre], a_es[ordre], a_dr[ordre], a_dp[ordre], a_h[ordre]
        origines, premier, inverse = np.unique(a_I, return_index=True, return_inverse=True)
        r = np.zeros((len(origines), 4))
        for k, p in enumerate(premier):
            E = a_es[p]
            hi = np.searchsorted(s_et, E, "right")
            lo = np.searchsorted(s_et, f_cible * E, "right")
            if hi <= lo:
                continue
            m = (s_es[lo:hi] >= f_origine * E) & (s_h[lo:hi] >= h_min)
            r[k] = s_dr[lo:hi][m].sum(), s_dp[lo:hi][m].sum(), s_h[lo:hi][m].sum(), m.sum()
        Sd[idx], Sp[idx], Sh[idx], N[idx] = r[inverse].T
    return Sd, Sp, Sh, N


def corriger(d, S, forme, b, c):
    Sd, Sp, Sh, N = S
    chute = (d["s_star"] - d["pred_final"]).to_numpy()
    if forme == "rapport":      # chute prédite multipliée par (rapport passé)^b, c = lissage
        k = (np.maximum(Sd, 0) + c) / (np.maximum(Sp, 0) + c)
        chute = chute * np.clip(k, 0.5, 2.0) ** b
    else:                       # "taux" : écart de vitesse (points par EFC) prolongé sur h
        rho = (Sd - Sp) / np.maximum(Sh + c, 1e-9)     # sans passé résolu : rho = 0
        chute = chute + b * rho * d["h"].to_numpy(float)
    return d["s_star"].to_numpy() - chute


def grille(graine):
    d = ou.lire(graine)
    ref_brut = ou.borner(d, d["pred_final"])
    lignes = [ou.resume(d, ref_brut, nom="référence (sans isotone)")]
    for f_cible, f_origine in ((0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.75, 0.5), (0.75, 0.75)):
        S = sommes(d, f_cible, f_origine)
        for forme, cs in (("rapport", (0.5, 2.0)), ("taux", (0.0, 50.0))):
            for c in cs:
                for b in (0.25, 0.5, 0.75, 1.0):
                    soh = ou.borner(d, corriger(d, S, forme, b, c))
                    lignes.append(ou.resume(d, soh, ref_brut,
                                            f"{forme} fc={f_cible} fo={f_origine} c={c} b={b}"))
    t = pd.DataFrame(lignes).set_index("essai")
    print(f"\ngraine {graine}")
    print(t.round(3).to_string())
    return t


def par_groupe(graine):
    """MAE par groupe de cellules selon la fenêtre, la vérité utilisée et b (forme taux)."""
    d = ou.lire(graine)
    ref = ou.borner(d, d["pred_final"])
    grp = d.groupby("cellule")["groupe"].first()
    def ligne(nom, soh):
        m = ou.par_cellule(d, soh)
        r = m.groupby(grp.reindex(m.index)).mean().to_dict()
        return {"essai": nom, "toutes": m.mean(), **r}
    lignes = [ligne("référence (sans isotone)", ref)]
    for verite in ("s_t", "s_connu"):
        for f in ((0.5, 0.5), (0.75, 0.75), (0.85, 0.85), (0.9, 0.9), (0.75, 0.0)):
            S = sommes(d, *f, verite=verite)
            for b in (0.15, 0.25, 0.35, 0.5, 0.75, 1.0):
                lignes.append(ligne(f"{verite} f={f} b={b}",
                                    ou.borner(d, corriger(d, S, "taux", b, 0.0))))
    t = pd.DataFrame(lignes).set_index("essai")
    print(f"\ngraine {graine} ; cellules par groupe : {grp.value_counts().to_dict()}")
    print(t.round(3).to_string())


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "grille"
    if mode == "grille":
        for g in (0, 1):
            grille(g).to_csv(ou.ICI / f"p1_grille_graine{g}.csv")
    if mode == "groupes":
        for g in (0, 1):
            par_groupe(g)
    if mode == "final":      # avec bornes + isotone, comparaison appariée à la référence
        for g in (0, 1):
            d = ou.lire(g)
            ref = ou.finir(d, d["pred_final"])
            lignes = [ou.resume(d, ref, nom="référence")]
            for f, b in (((0.85, 0.85), 0.15), ((0.75, 0.75), 0.15), ((0.75, 0.75), 0.25)):
                S = sommes(d, *f)
                cor = corriger(d, S, "taux", b, 0.0)
                for nom, sel in (("toutes", np.ones(len(d), bool)), ("C seul", d["groupe"] == "C"),
                                 ("B et C", d["groupe"].isin(["B", "C"]))):
                    soh = ou.finir(d, np.where(sel, cor, d["pred_final"]))
                    lignes.append(ou.resume(d, soh, ref, f"f={f[0]} b={b} {nom}"))
            print(f"\ngraine {g}")
            print(pd.DataFrame(lignes).set_index("essai").round(3).to_string())
