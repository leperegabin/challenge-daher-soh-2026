"""Reconstitution des séries temporelles, domaine par domaine.

Pour chaque domaine, une figure `figures/figure_domaine_<X>.png` : une petite case par cellule, qui montre
la série reconstituée (toutes les lignes de la cellule, triées par point_index) :
  - la cible soh_pct (trait), les check-ups réels (points) ;
  - en encart, les conditions moyennes de la cellule (température, SoC, C-rate).
Les cases sont triées de la cellule qui vieillit le plus lentement à celle qui vieillit le plus vite.

Domaine A (115 cellules) : 25 cellules choisies à intervalles réguliers dans le classement par vitesse de
dégradation, pour couvrir tous les comportements. Domaines B (10) et C (6) : toutes les cellules.

Exécution (depuis la racine du projet) :
    uv run --isolated --no-project -p 3.12 --with pandas --with pyarrow --with matplotlib \
        python etude_preliminaire/series_par_domaine.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

COULEURS = {"A": "#B4462E", "B": "#2E6FB4", "C": "#5B8C3A"}
CAPACITE = {"A": 3.0, "B": 2.5, "C": 5.0}  # Ah, déduite de (charge_Ah + discharge_Ah) / (2 delta_EFC)
N_CELLULES_MAX = 25
ENCRE, GRIS = "#23252B", "#8C857A"
plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": GRIS, "axes.labelcolor": ENCRE, "text.color": ENCRE,
    "xtick.color": GRIS, "ytick.color": GRIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E6E2DC", "grid.linewidth": 0.5, "figure.dpi": 150,
    "savefig.bbox": "tight",
})


def charger():
    d = pd.read_parquet(ROOT / "train.parquet").sort_values(["cell_id", "point_index"])
    ordre = d.groupby("domain_id").cell_id.nunique().sort_values(ascending=False).index
    d["dom"] = d.domain_id.map(dict(zip(ordre, "ABC")))
    return d


def resume_cellules(d):
    g = d.groupby("cell_id")
    s = pd.DataFrame({
        "dom": g.dom.first(),
        "efc_min": g.EFC.min(), "efc_max": g.EFC.max(),
        "soh0": g.soh_pct.first(), "soh_fin": g.soh_pct.last(),
        "t": g.t_mean.mean(), "soc": g.soc_mean.mean(), "i_rms": g.i_rms.mean(),
        "jours": g.age_days.max(),
    })
    s["vitesse"] = (s.soh0 - s.soh_fin) / (s.efc_max - s.efc_min) * 100  # points / 100 EFC
    s["c_rate"] = s.i_rms / s.dom.map(CAPACITE)
    return s


def selection(s, dom):
    x = s[s.dom == dom].sort_values("vitesse")
    if len(x) <= N_CELLULES_MAX:
        return x
    idx = np.unique(np.round(np.linspace(0, len(x) - 1, N_CELLULES_MAX)).astype(int))
    return x.iloc[idx]


def figure_domaine(d, s, dom):
    cellules = selection(s, dom)
    n = len(cellules)
    ncol = 5 if n > 6 else 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.1 * nrow), sharey=True, squeeze=False)
    couleur = COULEURS[dom]
    for ax, (cell, info) in zip(axes.flat, cellules.iterrows()):
        x = d[d.cell_id == cell]
        cu = x[["EFC_last_cu", "soh_last_cu"]].drop_duplicates("EFC_last_cu")
        ax.axhline(80, color=GRIS, lw=0.7, ls="--")
        ax.plot(x.EFC, x.soh_pct, color=couleur, lw=1.4)
        ax.plot(cu.EFC_last_cu, cu.soh_last_cu, "o", ms=3, color=ENCRE, mec="white", mew=0.5)
        ax.set_xlim(0, max(x.EFC.max(), cu.EFC_last_cu.max()) * 1.03)
        ax.set_ylim(35, 102)
        ax.set_title(f"{cell[5:13]}  ·  {info.vitesse:.1f} pt/100 EFC", fontsize=8)
        ax.text(0.97, 0.96,
                f"{info.t:.0f} °C · SoC {info.soc:.2f} · {info.c_rate:.2f}C\n"
                f"{len(x)} lignes · {len(cu)} CU · {info.jours:.0f} j",
                transform=ax.transAxes, fontsize=6.5, color=GRIS, va="top", ha="right")
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("SoH (%)")
    for ax in axes.flat[max(0, n - ncol):n]:
        ax.set_xlabel("EFC")
    total = (s.dom == dom).sum()
    choix = "toutes les cellules" if n == total else f"{n} cellules sur {total}, réparties selon la vitesse de dégradation"
    fig.suptitle(
        f"Domaine {dom} (cellules de {CAPACITE[dom]:.1f} Ah) : séries reconstituées, {choix}\n"
        "trait : soh_pct (interpolé) · points : check-ups réels · tirets : 80 % · "
        "triées de la plus lente à la plus rapide · échelles horizontales propres à chaque case",
        fontsize=9, color=ENCRE, y=1.0)
    fig.tight_layout()
    chemin = OUT / f"figure_domaine_{dom}.png"
    fig.savefig(chemin)
    plt.close(fig)
    return chemin, n, total


def main():
    d = charger()
    s = resume_cellules(d)
    for dom in "ABC":
        chemin, n, total = figure_domaine(d, s, dom)
        print(f"domaine {dom} : {n}/{total} cellules -> {chemin}")


if __name__ == "__main__":
    main()
