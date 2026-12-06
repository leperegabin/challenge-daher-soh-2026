"""Comparaison de deux validations croisées (prédictions hors bloc) : témoin / variante.

Reprend les découpes de analyse_erreurs/analyse_erreurs.py (même pondération : chaque
cellule pèse autant, comme la MAE macro du serveur) et compare deux fichiers OOF
couple par couple (mêmes cellules, mêmes couples si même graine).

Usage (depuis gradient_boosting/) :
    python amelioration_genou/comparer.py --avant cache/oof_genou_g0_temoin.parquet \
        --apres cache/oof_genou_g1_tout.parquet --nom g1
Sorties : amelioration_genou/tables/*_<nom>.tex, figures/*_<nom>.png, comparaison_<nom>.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ICI = Path(__file__).resolve().parent
GB = ICI.parent
sys.path.insert(0, str(GB / "analyse_erreurs"))
import analyse_erreurs as ae  # noqa: E402

plt = ae.plt
ae.TAB = ICI / "tables"
FIG = ICI / "figures"
AVANT, APRES = "#8C857A", "#B4462E"


def preparer(fichier, info):
    d = ae.charger_oof(fichier)
    d = d.join(info, on="cellule")
    d["phase"] = ae.phase(d)
    d["classe_h"] = pd.cut(d["h_origine"], [0, 25, 50, 100, 200, 400, 800, np.inf], right=False,
                           labels=["< 25", "25-50", "50-100", "100-200", "200-400", "400-800",
                                   "≥ 800"])
    d["classe_cu"] = pd.cut(d["n_cu"], [0, 1, 2, 3, 5, 9, np.inf], right=True,
                            labels=["1", "2", "3", "4-5", "6-9", "≥ 10"])
    d["classe_s_cible"] = pd.cut(d["s_t"], [0, 60, 70, 80, 90, 101], right=False,
                                 labels=["< 60", "60-70", "70-80", "80-90", "≥ 90"])
    d["classe_jum"] = np.where(d["dom"] != "A", "B, C",
                               np.where(d["seul_utilise"], "A sans jumelle",
                                        "A avec jumelles"))
    return d


def resume(d):
    """MAE macro, par domaine, biais."""
    r = {"macro": float(d["ae_final"].sum()), "biais": float(d["se_final"].sum())}
    for dom in ("A", "B", "C"):
        r[dom] = float(ae.mae_cellules(d[d["dom"] == dom]).mean())
    return r


def comparer_decoupe(a, b, cle):
    ra, rb = ae.decouper(a, cle), ae.decouper(b, cle)
    t = pd.DataFrame({"part": ra["part"], "mae_avant": ra["mae_final"],
                      "mae_apres": rb["mae_final"], "biais_avant": ra["biais"],
                      "biais_apres": rb["biais"],
                      "contrib_avant": ra["contrib_final"], "contrib_apres": rb["contrib_final"]})
    t["gain"] = t["contrib_avant"] - t["contrib_apres"]          # en points de MAE macro
    return t


def table_comparaison(nom, t, titre_classe):
    lignes = [[str(k), ae.pct(x["part"]), ae.fr(x["mae_avant"]), ae.fr(x["mae_apres"]),
               ae.fr(x["biais_avant"]), ae.fr(x["biais_apres"]), ae.fr(x["gain"], 3)]
              for k, x in t.iterrows()]
    lignes.append(["total", "100 %", "", "", "", "", ae.fr(t["gain"].sum(), 3)])
    ae.table_tex(nom, [titre_classe, "part du poids", "MAE témoin", "MAE variante",
                       "biais témoin", "biais variante", "gain"], lignes, "l r r r r r r")


def figure_decoupes(tables, fichier):
    fig, ax = plt.subplots(1, len(tables), figsize=(3.3 * len(tables), 3.0))
    for a, (titre, t) in zip(ax, tables):
        x = np.arange(len(t))
        a.bar(x - 0.2, t["mae_avant"], 0.4, color=AVANT, label="témoin")
        a.bar(x + 0.2, t["mae_apres"], 0.4, color=APRES, label="variante")
        a.set_xticks(x, [str(k) for k in t.index], fontsize=7, rotation=25)
        a.set_title(titre, fontsize=8)
        a.set_ylabel("MAE (points de SoH)")
    ax[0].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / fichier, dpi=200)
    plt.close(fig)


def figure_cellules(ca, cb, fichier):
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.2))
    for dom in ("A", "B", "C"):
        m = ca["dom"] == dom
        ax[0].scatter(ca.loc[m, "mae"], cb.loc[m, "mae"], s=12, color=ae.COUL[dom], alpha=0.8,
                      linewidths=0, label=f"domaine {dom}")
    lim = [0, float(max(ca["mae"].max(), cb["mae"].max())) * 1.05]
    ax[0].plot(lim, lim, color=ae.GRIS, lw=0.8)
    ax[0].set_xlabel("MAE de la cellule, témoin")
    ax[0].set_ylabel("MAE de la cellule, variante")
    ax[0].legend(fontsize=7.5)
    delta = (cb["mae"] - ca["mae"]).sort_values()
    ax[1].bar(np.arange(len(delta)), delta, color=[ae.COUL[d] for d in ca["dom"][delta.index]],
              width=1.0)
    ax[1].axhline(0, color=ae.ENCRE, lw=0.6)
    ax[1].set_xlabel("cellules, de la plus améliorée à la plus dégradée")
    ax[1].set_ylabel("variation de MAE (points)")
    fig.tight_layout()
    fig.savefig(FIG / fichier, dpi=200)
    plt.close(fig)


def figure_exemples(a, b, train, fichier, n=4):
    """Trajectoires prédites depuis une origine avant le genou (cellules qui le traversent)."""
    x = b[(b["phase"] == "avant → après") & ~b["seul_utilise"]]
    gain = (a.loc[x.index, "ae_final"] - x["ae_final"]).groupby(x["cellule"]).sum()
    choix = list(gain.sort_values(ascending=False).index[: n - 1])
    choix.append(gain.sort_values().index[0])                      # la plus dégradée
    fig, ax = plt.subplots(1, n, figsize=(2.6 * n, 2.8))
    for k, (cell, axe) in enumerate(zip(choix, ax)):
        c = train[train["cell_id"] == cell]
        axe.plot(c["EFC"], c["soh_pct"], color=ae.ENCRE, lw=1.0, label="SoH vrai")
        xc = x[x["cellule"] == cell]
        # origine : dernier CU vers 70 % de l'EFC du genou de la cellule
        o = xc.loc[(xc["e_star"] - 0.7 * xc["efc_genou"]).abs().idxmin(), "I"]
        pa, pb = a[(a["cellule"] == cell) & (a["I"] == o)], b[(b["cellule"] == cell) & (b["I"] == o)]
        axe.plot(pa["e_t"], pa["pred_final"], color=AVANT, lw=1.4, ls="--", label="témoin")
        axe.plot(pb["e_t"], pb["pred_final"], color=APRES, lw=1.6, label="variante")
        axe.scatter([pb["e_star"].iloc[0]], [pb["s_star"].iloc[0]], s=18, color=ae.ENCRE, zorder=5)
        axe.axvline(pb["efc_genou"].iloc[0], color=ae.GRIS, lw=0.7, ls=":")
        axe.set_title(f"{cell[5:13]} ({'pire' if k == n - 1 else 'gain'})", fontsize=7.5)
        axe.set_xlabel("EFC")
        if k == 0:
            axe.set_ylabel("SoH (%)")
            axe.legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIG / fichier, dpi=200)
    plt.close(fig)
    return choix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--avant", required=True)
    ap.add_argument("--apres", required=True)
    ap.add_argument("--nom", required=True)
    ap.add_argument("--figures", action="store_true", help="écrit aussi les figures")
    args = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    ae.TAB.mkdir(exist_ok=True)

    train = pd.read_parquet(ae.RACINE / "train.parquet").sort_values(["cell_id", "point_index"])
    info = ae.genoux(train)
    a, b = preparer(args.avant, info), preparer(args.apres, info)
    if len(a) != len(b) or not (a["I"].to_numpy() == b["I"].to_numpy()).all() \
            or not (a["J"].to_numpy() == b["J"].to_numpy()).all():
        raise RuntimeError("les deux validations n'ont pas les mêmes couples (graines ?)")
    res = {"avant": resume(a), "apres": resume(b)}
    decoupes = {}
    for cle, titre in (("phase", "phase (genou)"), ("classe_h", "horizon (EFC)"),
                       ("classe_cu", "CU connus"), ("classe_s_cible", "SoH vrai à la cible"),
                       ("classe_jum", "jumelles"), ("dom", "domaine")):
        t = comparer_decoupe(a, b, cle)
        decoupes[cle] = t
        table_comparaison(f"t_{cle}_{args.nom}", t, titre)
        res[cle] = t.round(4).to_dict(orient="index")
    # cellules
    ca = pd.DataFrame({"mae": ae.mae_cellules(a), "dom": a.groupby("cellule")["dom"].first()})
    cb = pd.DataFrame({"mae": ae.mae_cellules(b), "dom": b.groupby("cellule")["dom"].first()})
    delta = cb["mae"] - ca["mae"]
    res["cellules"] = {"ameliorees": int((delta < -0.05).sum()),
                       "degradees": int((delta > 0.05).sum()),
                       "stables": int((delta.abs() <= 0.05).sum()),
                       "plus_forte_baisse": float(delta.min()),
                       "plus_forte_hausse": float(delta.max()),
                       "pires_hausses": {k[5:13]: round(float(v), 3)
                                         for k, v in delta.sort_values().tail(5).items()}}
    # avant -> après, quantiles d'erreur signée (couples qui traversent le genou)
    x = b["phase"] == "avant → après"
    res["traversee_quantiles"] = {
        q: [ae.quantile_pondere(a.loc[x, "err_final"], a.loc[x, "w"], q),
            ae.quantile_pondere(b.loc[x, "err_final"], b.loc[x, "w"], q)]
        for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
    if args.figures:
        figure_decoupes([("phase du couple", decoupes["phase"]),
                         ("horizon (EFC)", decoupes["classe_h"]),
                         ("SoH vrai à la cible", decoupes["classe_s_cible"])],
                        f"decoupes_{args.nom}.png")
        figure_cellules(ca, cb, f"cellules_{args.nom}.png")
        res["exemples"] = figure_exemples(a, b, train, f"exemples_{args.nom}.png")
    (ICI / f"comparaison_{args.nom}.json").write_text(
        json.dumps(ae.cles_texte(res), indent=1, ensure_ascii=False), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(json.dumps({"avant": res["avant"], "apres": res["apres"]}, indent=1))
    for cle in ("phase", "classe_h", "classe_jum", "classe_s_cible"):
        print(decoupes[cle].round(3).to_string())
    print(res["cellules"])


if __name__ == "__main__":
    main()
