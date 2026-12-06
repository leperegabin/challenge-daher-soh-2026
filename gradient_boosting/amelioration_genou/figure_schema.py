"""Figures didactiques : genou d'une jumelle (charnière) et variables de genou.

Usage (depuis gradient_boosting/) : python amelioration_genou/figure_schema.py
Sorties : amelioration_genou/figures/schema_genou.png, charniere.png

Ce script utilise le code expérimental (variables de genou) : copier d'abord
amelioration_genou/experimental/variables.py dans submission/ (voir experimental/LISEZMOI.md),
puis remettre amelioration_genou/soumission_reference/variables.py.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ICI = Path(__file__).resolve().parent
GB = ICI.parent
sys.path.insert(0, str(GB))
import paires as pr  # noqa: E402
import variables as var  # noqa: E402

FIG = ICI / "figures"
FOND = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9)
ENCRE, GRIS, ROUGE, BLEU = "#23252B", "#8C857A", "#B4462E", "#2E6FB4"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRIS, "axes.labelcolor": ENCRE,
                     "xtick.color": ENCRE, "ytick.color": ENCRE, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#E6E2DC",
                     "grid.linewidth": 0.5, "legend.frameon": False})


def paire_exemple(O):
    """Deux cellules de même condition, toutes deux avec un genou net et de durées voisines."""
    meilleur = None
    for cle, g in O[O["cle"] != ""].groupby("cle"):
        cells = g["cell_id"].unique()
        if len(cells) != 2:
            continue
        traj = [O[O["cell_id"] == c] for c in cells]
        genoux = [var.genou_trajectoire(t["efc"].to_numpy(), t["soh"].to_numpy()) for t in traj]
        if any(k is None for k in genoux):
            continue
        e_fin = [t["efc"].max() for t in traj]
        if min(e_fin) < 400 or any(f < 1.12 * k[0] for f, k in zip(e_fin, genoux)):
            continue
        ecart = abs(np.log(genoux[0][0] / genoux[1][0]))
        if 0.02 < ecart < 0.10 and (meilleur is None or genoux[0][3] / genoux[0][2] > meilleur[0]):
            meilleur = (genoux[0][3] / genoux[0][2], cells, traj, genoux)
    return meilleur[1:]


def fr(x, nd):
    return f"{x:.{nd}f}".replace(".", ",")


def main():
    FIG.mkdir(exist_ok=True)
    O = pr.table_origines(pr.charger())
    cells, traj, genoux = paire_exemple(O)
    cel, jum = traj[0], traj[1]
    gc, gj = genoux
    # --- figure 1 : charnière sur la jumelle
    e, s = jum["efc"].to_numpy(), np.minimum.accumulate(jum["soh"].to_numpy())
    ek, sk, pav, pap = gj
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    ax.plot(e, s, color=ENCRE, lw=1.2, label="trajectoire de la jumelle (train)")
    xa = np.linspace(0.1 * e.max(), ek, 20)
    xb = np.linspace(ek, e.max(), 20)
    ax.plot(xa, sk + pav * (ek - xa), color=BLEU, lw=1.6, ls="--", label="segment avant")
    ax.plot(xb, sk - pap * (xb - ek), color=ROUGE, lw=1.6, ls="--", label="segment après")
    ax.scatter([ek], [sk], s=30, color=ROUGE, zorder=5)
    ax.annotate(f"genou : {ek:.0f} EFC, SoH {fr(sk, 1)} %", (ek, sk), (ek * 0.35, sk - 8),
                arrowprops=dict(arrowstyle="->", color=GRIS, lw=0.8), fontsize=8)
    ax.axvspan(0, 0.1 * e.max(), color="#EFEBE5", lw=0)
    ax.text(0.05 * e.max(), s.max() - 1, "exclu\n(10 %)", ha="center", va="top", fontsize=7,
            color=GRIS, bbox=FOND)
    ax.set_xlabel("EFC")
    ax.set_ylabel("SoH (%)")
    ax.set_title(f"pentes : {fr(pav, 3)} puis {fr(pap, 3)} point/EFC "
                 f"(rapport {fr(pap / pav, 1)})", fontsize=8)
    ax.legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "charniere.png", dpi=200)
    plt.close(fig)

    # --- figure 2 : variables de genou pour une origine de la cellule
    ec, sc = cel["efc"].to_numpy(), np.minimum.accumulate(cel["soh"].to_numpy())
    i_o = int(np.searchsorted(ec, 0.6 * gc[0]))          # origine vers 60 % de son genou
    o = cel.iloc[i_o]
    s_star, e_star = float(o["s_star"]), float(o["e_star"])
    e_j = float(np.interp(-s_star, -s, e))
    h = 1.07 * max(ek - e_j, gc[0] - e_star)             # cible après les deux genoux
    cu = cel.iloc[: i_o + 1].drop_duplicates("e_star")     # check-ups connus à l'origine
    cu = cu[cu["n_cu"] > 0]
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 3.4), sharey=True)
    a = ax[0]
    a.plot(ec, sc, color=GRIS, lw=1.0, ls=":", label="SoH vrai (inconnu du modèle)")
    a.plot(cu["e_star"], cu["s_star"], "o-", color=ENCRE, lw=0.9, ms=3,
           label="check-ups connus à l'origine")
    a.scatter([e_star], [s_star], s=28, color=ENCRE, zorder=5)
    a.scatter([gc[0]], [gc[1]], s=22, color=GRIS, zorder=5)
    a.text(gc[0], gc[1] + 1.5, "son genou\n(inconnu)", fontsize=7, color=GRIS, ha="right", bbox=FOND)
    a.annotate("dernier CU\n(e*, s*)", (e_star, s_star), (e_star * 0.25, s_star - 9),
               arrowprops=dict(arrowstyle="->", color=GRIS, lw=0.8), fontsize=7.5)
    a.axvline(e_star + h, color=ROUGE, lw=0.8, ls="--")
    a.text(e_star + h, a.get_ylim()[1] - 1, " cible\n e* + h", color=ROUGE, fontsize=7.5,
           va="top")
    a.set_title("la cellule prédite", fontsize=8.5)
    a.set_xlabel("EFC de la cellule")
    a.set_ylabel("SoH (%)")
    a.legend(fontsize=7, loc="lower left")
    b = ax[1]
    b.plot(e, s, color=BLEU, lw=1.3, label="jumelle (train, trajectoire complète)")
    b.scatter([e_j], [s_star], s=28, color=ENCRE, zorder=5)
    b.scatter([ek], [sk], s=30, color=ROUGE, zorder=5)
    b.axhline(s_star, color=GRIS, lw=0.6, ls=":")
    b.axhline(sk, color=GRIS, lw=0.6, ls=":")
    b.axvline(e_j + h, color=ROUGE, lw=0.8, ls="--")
    y0 = s.min() + 3
    b.annotate("", (ek, y0), (e_j, y0), arrowprops=dict(arrowstyle="<->", color=ENCRE, lw=0.8))
    b.text((e_j + ek) / 2, y0 + 1.6, "reste", ha="center", fontsize=7.5, bbox=FOND)
    b.annotate("", (e_j + h, y0 + 5), (ek, y0 + 5),
               arrowprops=dict(arrowstyle="<->", color=ROUGE, lw=0.8))
    b.text((ek + e_j + h) / 2, y0 + 6.6, "après", ha="center", fontsize=7.5, color=ROUGE, bbox=FOND)
    xe = e_j - 0.06 * e.max()
    b.annotate("", (xe, sk), (xe, s_star), arrowprops=dict(arrowstyle="<->", color=ENCRE, lw=0.8))
    b.text(xe - 0.01 * e.max(), (sk + s_star) / 2, "écart", ha="right", fontsize=7.5, bbox=FOND)
    b.text(e_j - 40, s_star + 2.0, "e_j : même SoH s*", fontsize=7.5, ha="right", bbox=FOND)
    b.text(ek + 60, sk - 3.5, "genou", fontsize=7.5, color=ROUGE, ha="left", bbox=FOND)
    b.set_title("sa jumelle, alignée sur le SoH", fontsize=8.5)
    b.set_xlabel("EFC de la jumelle")
    b.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "schema_genou.png", dpi=200)
    plt.close(fig)
    print("paire :", cells, "genoux :", np.round(gc, 3), np.round(gj, 3),
          "origine", round(e_star, 1), round(s_star, 2), "e_j", round(e_j, 1), "h", round(h, 1))


if __name__ == "__main__":
    main()
