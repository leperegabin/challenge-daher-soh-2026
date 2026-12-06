"""Séries temporelles des caractéristiques d'usage, et leur lien avec le vieillissement.

Figures produites dans figures/ :
  - features_domaine_<X>.png : pour 6 cellules du domaine X (colonnes), les séries reconstituées de
    SoH, température, SoC, C-rate, fraction de repos, tension et compteurs de stress (lignes) ;
  - features_variabilite.png : pour chaque caractéristique, variabilité à l'intérieur d'une cellule
    comparée à la variabilité entre cellules (descripteur de cellule ou bruit de tranche ?) ;
  - features_vs_vitesse.png : valeur médiane de chaque caractéristique par cellule, contre la vitesse
    de dégradation de la cellule.

Exécution (depuis la racine du projet) :
    uv run --isolated --no-project -p 3.12 --with pandas --with pyarrow --with matplotlib --with scipy \
        python etude_preliminaire/features_par_domaine.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

DOMAINES = {
    "A": dict(color="#B4462E", marker="o"),
    "B": dict(color="#2E6FB4", marker="s"),
    "C": dict(color="#5B8C3A", marker="^"),
}
CAPACITE = {"A": 3.0, "B": 2.5, "C": 5.0}  # Ah
N_CELLULES = 6
FENETRE = 25  # lignes (≈ EFC) pour la médiane glissante
ENCRE, GRIS = "#23252B", "#8C857A"
# compteurs de stress : couleurs distinctes, ordre fixe, + style de trait (encodage secondaire)
STRESS = [
    ("high_soc_hours_cumulative", "SoC élevé", "#7A4FA0", "-"),
    ("hot_hours_cumulative", "chaud", "#C9822B", "--"),
    ("cold_hours_cumulative", "froid", "#2E6FB4", "-."),
    ("high_c_rate_hours_cumulative", "fort courant", "#23252B", ":"),
]
plt.rcParams.update({
    "font.size": 8, "axes.edgecolor": GRIS, "axes.labelcolor": ENCRE, "text.color": ENCRE,
    "xtick.color": GRIS, "ytick.color": GRIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E6E2DC", "grid.linewidth": 0.5, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def charger():
    d = pd.read_parquet(ROOT / "train.parquet").sort_values(["cell_id", "point_index"])
    ordre = d.groupby("domain_id").cell_id.nunique().sort_values(ascending=False).index
    d["dom"] = d.domain_id.map(dict(zip(ordre, "ABC")))
    cap = d.dom.map(CAPACITE)
    d["c_rate"] = d.i_rms / cap
    # compteurs cumulés -> fraction du temps écoulé passée dans chaque condition
    heures = d.age_days * 24
    for col, *_ in STRESS:
        d[col + "_frac"] = d[col] / heures.where(heures > 0)
    return d


def resume(d):
    g = d.groupby("cell_id")
    s = pd.DataFrame({"dom": g.dom.first(), "efc0": g.EFC.min(), "efc1": g.EFC.max(),
                      "soh0": g.soh_pct.first(), "soh1": g.soh_pct.last()})
    s["vitesse"] = (s.soh0 - s.soh1) / (s.efc1 - s.efc0) * 100
    return s


def selection(s, dom):
    x = s[s.dom == dom].sort_values("vitesse")
    idx = np.unique(np.round(np.linspace(0, len(x) - 1, min(N_CELLULES, len(x)))).astype(int))
    return x.iloc[idx]


def glissante(y):
    return y.rolling(FENETRE, center=True, min_periods=1).median()


# --------------------------------------------------------------------------- figure par domaine
LIGNES = ["SoH (%)", "température (°C)", "SoC", "C-rate (I_rms / C)", "fraction de repos",
          "tension moyenne (V)", "part du temps\nen condition de stress"]


def figure_domaine(d, s, dom):
    cellules = selection(s, dom)
    n = len(cellules)
    couleur = DOMAINES[dom]["color"]
    fig, axes = plt.subplots(len(LIGNES), n, figsize=(2.55 * n, 1.55 * len(LIGNES)),
                             sharex="col", sharey="row", squeeze=False)
    for j, (cell, info) in enumerate(cellules.iterrows()):
        x = d[d.cell_id == cell]
        e = x.EFC
        cu = x[["EFC_last_cu", "soh_last_cu"]].drop_duplicates("EFC_last_cu")
        # 0. SoH
        ax = axes[0, j]
        ax.plot(e, x.soh_pct, color=couleur, lw=1.3)
        ax.plot(cu.EFC_last_cu, cu.soh_last_cu, "o", ms=2.5, color=ENCRE, mec="white", mew=0.4)
        ax.set_title(f"{cell[5:13]}\n{info.vitesse:.1f} pt/100 EFC", fontsize=8)
        # 1. température : bande min-max (lissée) + moyenne
        ax = axes[1, j]
        ax.fill_between(e, glissante(x.t_min), glissante(x.t_max), color=couleur, alpha=0.18, lw=0,
                        label="min–max (médiane glissante)")
        ax.plot(e, x.t_mean, color=couleur, lw=0.3, alpha=0.35)
        ax.plot(e, glissante(x.t_mean), color=couleur, lw=1.3, label="moyenne")
        # 2. SoC : moyenne ± écart-type
        ax = axes[2, j]
        m, sd = glissante(x.soc_mean), glissante(x.soc_std)
        ax.fill_between(e, (m - sd).clip(0), (m + sd).clip(upper=1), color=couleur, alpha=0.18, lw=0,
                        label="± écart-type")
        ax.plot(e, x.soc_mean, color=couleur, lw=0.3, alpha=0.35)
        ax.plot(e, m, color=couleur, lw=1.3, label="moyenne")
        # 3-5. C-rate, repos, tension
        for i, col in [(3, "c_rate"), (4, "rest_fraction"), (5, "v_mean")]:
            ax = axes[i, j]
            ax.plot(e, x[col], color=couleur, lw=0.3, alpha=0.35)
            ax.plot(e, glissante(x[col]), color=couleur, lw=1.3)
        # 6. stress cumulé, en fraction du temps
        ax = axes[6, j]
        for col, nom, c, ls in STRESS:
            ax.plot(e, x[col + "_frac"], color=c, ls=ls, lw=1.3, label=nom)
        axes[-1, j].set_xlabel("EFC")
    for i, nom in enumerate(LIGNES):
        axes[i, 0].set_ylabel(nom)
    axes[0, 0].set_ylim(35, 102)
    axes[2, 0].set_ylim(0, 1)
    axes[4, 0].set_ylim(0, 1)
    axes[6, 0].set_ylim(-0.02, 1)
    axes[1, 0].legend(fontsize=6.5, loc="upper left")
    axes[6, 0].legend(fontsize=6.5, loc="upper left", ncol=2)
    total = (s.dom == dom).sum()
    fig.suptitle(
        f"Domaine {dom} ({CAPACITE[dom]:.1f} Ah) : séries des caractéristiques d'usage, {n} cellules sur {total}, "
        "de la plus lente à la plus rapide\n"
        f"trait fin : valeur brute par ligne · trait épais : médiane glissante sur {FENETRE} lignes · "
        "dernière ligne : compteurs cumulés divisés par le temps écoulé",
        fontsize=9, y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / f"features_domaine_{dom}.png")
    plt.close(fig)


# --------------------------------------------------------------------------- variabilité
FEATURES = ["t_min", "t_mean", "t_max", "c_rate", "i_std", "soc_std", "v_std", "soc_mean", "v_mean",
            "duration_hours", "charge_Ah", "discharge_Ah", "rest_fraction", "t_delta", "soc_delta", "i_mean",
            "delta_EFC", "max_rest_hours"]


def figure_variabilite(d):
    g = d.groupby("cell_id")
    intra = g[FEATURES].std().median()
    inter = g[FEATURES].median().std()
    ratio = (intra / inter).sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    couleurs = [DOMAINES["A"]["color"] if r < 1 else GRIS for r in ratio]
    ax.barh(ratio.index, ratio.values, color=couleurs, height=0.65)
    ax.axvline(1, color=ENCRE, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("écart-type dans une cellule (médiane) / écart-type entre cellules  (échelle log)")
    ax.set_title("Quelles variables décrivent la cellule, lesquelles varient surtout d'une ligne à l'autre ?")
    ax.text(0.95, -1.0, "← fixées par le protocole : décrivent la cellule", color=ENCRE,
            fontsize=8, ha="right", va="center")
    ax.text(1.05, -1.0, "varient surtout d'une ligne à l'autre →", color=GRIS, fontsize=8, va="center")
    ax.set_ylim(len(ratio) - 0.5, -1.7)
    for y, r in enumerate(ratio.values):
        ax.text(r * 1.08, y, f"{r:.2f}", va="center", fontsize=7, color=ENCRE)
    fig.tight_layout()
    fig.savefig(OUT / "features_variabilite.png")
    plt.close(fig)
    return ratio


# --------------------------------------------------------------------------- lien avec la vitesse
CONDITIONS = [
    ("t_mean", "température moyenne (°C)"), ("soc_mean", "SoC moyen"),
    ("soc_std", "amplitude de SoC (écart-type)"), ("c_rate", "C-rate (I_rms / C)"),
    ("rest_fraction", "fraction de repos"), ("v_mean", "tension moyenne (V)"),
    ("high_soc_hours_cumulative_frac", "part du temps à SoC élevé"),
    ("cold_hours_cumulative_frac", "part du temps à froid"),
]


def figure_vs_vitesse(d, s):
    med = d.groupby("cell_id")[[c for c, _ in CONDITIONS]].median()
    # pour les fractions de stress, on prend la valeur finale (fin de vie), plus stable
    fin = d.groupby("cell_id")[[c for c, _ in CONDITIONS if c.endswith("_frac")]].last()
    med[fin.columns] = fin
    t = med.join(s[["dom", "vitesse"]])
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharey=True)
    rhos = {}
    for ax, (col, nom) in zip(axes.flat, CONDITIONS):
        for dom, st in DOMAINES.items():
            x = t[t.dom == dom]
            ax.scatter(x[col], x.vitesse, s=16, color=st["color"], marker=st["marker"],
                       alpha=0.7, lw=0, label=f"domaine {dom}")
        a = t[t.dom == "A"]
        rho = spearmanr(a[col], a.vitesse)[0]
        rhos[col] = rho
        ax.set(yscale="log", xlabel=nom)
        ax.set_title(f"Spearman (domaine A) = {rho:+.2f}", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("vitesse de dégradation\n(points / 100 EFC)")
    axes[0, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Conditions d'usage de chaque cellule (médiane sur sa vie) et vitesse de dégradation  ·  "
                 "un point par cellule", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "features_vs_vitesse.png")
    plt.close(fig)
    return rhos


def main():
    d = charger()
    s = resume(d)
    for dom in "ABC":
        figure_domaine(d, s, dom)
    ratio = figure_variabilite(d)
    print("Rapport variabilité intra / inter cellules :\n", ratio.round(2).to_string())
    rhos = figure_vs_vitesse(d, s)
    print("\nSpearman avec la vitesse (domaine A) :")
    for c, r in rhos.items():
        print(f"  {c:35s} {r:+.2f}")


if __name__ == "__main__":
    main()
