"""Analyses complémentaires du jeu d'entraînement.

Figures produites dans figures/ :
  5_poids_dans_le_score.png    : paires (origine, cible) par cellule et poids des horizons dans la MAE macro
  6_calendrier_checkups.png    : espacement des check-ups et ancienneté du dernier CU aux origines évaluées
  7_cycles_ou_jours.png        : le SoH suit-il les EFC ou le temps calendaire ?
  8_prediction_precoce.png     : la pente des 100 premiers EFC annonce-t-elle la fin de vie ?
  9_correlations_features.png  : corrélations entre conditions d'usage (une valeur par cellule)
  10_capacite_implicite.png    : capacité nominale déduite des données, par domaine

Exécution (depuis la racine du projet) :
    uv run --isolated --no-project -p 3.12 --with pandas --with pyarrow --with matplotlib --with scipy \
        python etude_preliminaire/autres_analyses.py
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
    "A": dict(color="#B4462E", marker="o", ls="-"),
    "B": dict(color="#2E6FB4", marker="s", ls="--"),
    "C": dict(color="#5B8C3A", marker="^", ls=":"),
}
CAPACITE = {"A": 3.0, "B": 2.5, "C": 5.0}
STRIDE = 8  # protocole officiel : une origine et une cible toutes les 8 lignes
ENCRE, GRIS = "#23252B", "#8C857A"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRIS, "axes.labelcolor": ENCRE, "text.color": ENCRE,
    "xtick.color": GRIS, "ytick.color": GRIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E6E2DC", "grid.linewidth": 0.6, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def charger():
    d = pd.read_parquet(ROOT / "train.parquet").sort_values(["cell_id", "point_index"])
    ordre = d.groupby("domain_id").cell_id.nunique().sort_values(ascending=False).index
    d["dom"] = d.domain_id.map(dict(zip(ordre, "ABC")))
    d["c_rate"] = d.i_rms / d.dom.map(CAPACITE)
    heures = (d.age_days * 24).where(d.age_days > 0)
    for c in ["high_soc", "hot", "cold", "high_c_rate"]:
        d[f"{c}_frac"] = d[f"{c}_hours_cumulative"] / heures
    d["nouveau_cu"] = d.groupby("cell_id").EFC_last_cu.diff().fillna(1) > 0
    return d


def resume(d):
    g = d.groupby("cell_id")
    s = pd.DataFrame({"dom": g.dom.first(), "n": g.size(), "efc0": g.EFC.min(), "efc1": g.EFC.max(),
                      "soh0": g.soh_pct.first(), "soh1": g.soh_pct.last(), "jours": g.age_days.max()})
    s["vitesse"] = (s.soh0 - s.soh1) / (s.efc1 - s.efc0) * 100
    s["efc_par_jour"] = s.efc1 / s.jours
    return s


# --------------------------------------------------------------------------- 5. poids dans le score
def paires(d):
    rows = []
    for c, x in d.groupby("cell_id"):
        efc, last = x.EFC.values, x.EFC_last_cu.values
        for o in range(0, len(x), STRIDE):
            t = np.arange(o + STRIDE, len(x), STRIDE)
            t = t[efc[t] > efc[o]]
            if t.size:
                rows.append(pd.DataFrame({"cell": c, "dom": x.dom.iloc[0], "h": efc[t] - efc[o],
                                          "anciennete_cu": efc[o] - last[o]}))
    p = pd.concat(rows, ignore_index=True)
    n_cells = p.cell.nunique()
    p["poids"] = 1 / (n_cells * p.groupby("cell").h.transform("size"))  # poids de chaque paire dans la MAE macro
    return p


def fig_poids(p, s):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    n = p.groupby("cell").size()
    t = s.join(n.rename("paires"))
    for dom, st in DOMAINES.items():
        x = t[t.dom == dom]
        axes[0].scatter(x.n, x.paires, s=18, color=st["color"], marker=st["marker"], alpha=0.75, lw=0,
                        label=f"domaine {dom}")
    xx = np.linspace(30, 5000, 200)
    axes[0].plot(xx, (xx / STRIDE) ** 2 / 2, color=GRIS, ls="--", lw=1, label="≈ (T/8)² / 2")
    axes[0].set(xscale="log", yscale="log", xlabel="longueur de la série T (lignes)",
                ylabel="nombre de paires (origine, cible)",
                title="Une cellule longue produit des milliers de paires…")
    axes[0].legend(fontsize=8)

    bins = np.array([0, 25, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000])
    micro = np.histogram(p.h, bins, weights=np.full(len(p), 1 / len(p)))[0]
    macro = np.histogram(p.h, bins, weights=p.poids)[0]
    centres = np.arange(len(bins) - 1)
    w = 0.4
    axes[1].bar(centres - w / 2, micro * 100, w, color=GRIS, label="part des paires (moyenne simple)")
    axes[1].bar(centres + w / 2, macro * 100, w, color=DOMAINES["A"]["color"],
                label="poids réel dans la MAE macro")
    axes[1].set_xticks(centres, [f"{a}–{b}" for a, b in zip(bins[:-1], bins[1:])], rotation=40, ha="right",
                       fontsize=7.5)
    axes[1].set(xlabel="horizon de prévision (EFC)", ylabel="% du score",
                title="… mais la macro-moyenne redonne du poids aux courts horizons")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "5_poids_dans_le_score.png")
    plt.close(fig)
    med_macro = np.interp(0.5, np.cumsum(macro), bins[1:])
    return dict(paires=len(p), part_h_sup_300_macro=macro[bins[:-1] >= 300].sum(),
                part_h_sup_300_micro=micro[bins[:-1] >= 300].sum(), horizon_median_macro=med_macro)


# --------------------------------------------------------------------------- 6. calendrier des CU
def fig_calendrier(d, p):
    cu = (d[["cell_id", "dom", "EFC_last_cu", "soh_last_cu"]].drop_duplicates(["cell_id", "EFC_last_cu"])
          .sort_values(["cell_id", "EFC_last_cu"]))
    cu["ecart"] = cu.groupby("cell_id").EFC_last_cu.diff()
    cu["rang"] = cu.groupby("cell_id").cumcount()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for dom, st in DOMAINES.items():
        x = cu[(cu.dom == dom) & cu.ecart.notna()]
        axes[0].scatter(x.EFC_last_cu, x.ecart, s=7, color=st["color"], marker=st["marker"], alpha=0.4, lw=0,
                        label=f"domaine {dom}")
        a = p[p.dom == dom].anciennete_cu
        axes[1].hist(a, bins=np.arange(0, 251, 5), density=True, histtype="step", lw=1.8,
                     color=st["color"], ls=st["ls"], label=f"domaine {dom} (médiane {a.median():.0f} EFC)")
    axes[0].set(xscale="log", yscale="log", xlabel="EFC du check-up",
                ylabel="écart avec le check-up précédent (EFC)",
                title="Espacement des check-ups au cours de la vie")
    axes[0].legend(fontsize=8, markerscale=2)
    axes[1].set(xlabel="EFC écoulés depuis le dernier check-up, à l'origine",
                ylabel="densité", title="Ancienneté de la dernière mesure\naux origines évaluées par le serveur")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "6_calendrier_checkups.png")
    plt.close(fig)
    return cu


# --------------------------------------------------------------------------- 7. cycles ou jours
PALIERS = [  # température : bleu (froid) → gris (ambiant) → rouge (chaud), avec style de trait
    ("< 8 °C", -99, 8, "#2E6FB4", "-"),
    ("8–18 °C", 8, 18, "#8FB3DB", "--"),
    ("18–32 °C", 18, 32, "#8C857A", "-."),
    ("> 32 °C", 32, 99, "#B4462E", ":"),
]


def fig_cycles_jours(d, s):
    a = d[d.dom == "A"]
    tmed = a.groupby("cell_id").t_mean.median()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for nom, lo, hi, col, ls in PALIERS:
        cells = tmed[(tmed >= lo) & (tmed < hi)].index
        for i, c in enumerate(cells):
            x = a[a.cell_id == c].iloc[::5]
            lab = f"{nom} ({len(cells)} cellules)" if i == 0 else None
            axes[0].plot(x.EFC, x.soh_pct, color=col, ls=ls, lw=0.9, alpha=0.7, label=lab)
            axes[1].plot(x.age_days, x.soh_pct, color=col, ls=ls, lw=0.9, alpha=0.7)
    axes[0].set(xlabel="EFC", ylabel="SoH (%)", title="Domaine A : SoH selon l'usage (EFC)", xlim=(0, 2500))
    axes[1].set(xlabel="âge (jours)", title="… et selon le temps calendaire")
    axes[0].legend(fontsize=7.5, title="température médiane", title_fontsize=7.5)
    for dom, st in DOMAINES.items():
        x = s[s.dom == dom]
        axes[2].scatter(x.efc_par_jour, x.vitesse, s=18, color=st["color"], marker=st["marker"], alpha=0.75, lw=0,
                        label=f"domaine {dom}")
    rho = spearmanr(s[s.dom == "A"].efc_par_jour, s[s.dom == "A"].vitesse)[0]
    axes[2].set(xscale="log", yscale="log", xlabel="intensité d'usage (EFC par jour)",
                ylabel="vitesse (points / 100 EFC)",
                title=f"Intensité d'usage et vitesse\nSpearman (domaine A) = {rho:+.2f}")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "7_cycles_ou_jours.png")
    plt.close(fig)
    return rho


# --------------------------------------------------------------------------- 8. prédiction précoce
def fig_precoce(d, cu, s, limite=100):
    rows = []
    for c, x in cu.groupby("cell_id"):
        e, v = x.EFC_last_cu.values, x.soh_last_cu.values
        m = e <= limite
        if m.sum() < 2:
            continue
        pente = -np.polyfit(e[m], v[m], 1)[0] * 100
        serie = d[d.cell_id == c]
        sous = serie[serie.soh_pct < 80]
        atteint = len(sous) > 0
        efc80 = sous.EFC.iloc[0] if atteint else serie.EFC.iloc[-1]
        rows.append(dict(cell=c, dom=x.dom.iloc[0], pente=pente, efc80=efc80, atteint=atteint,
                         n_cu=int(m.sum())))
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for dom, st in DOMAINES.items():
        x = t[t.dom == dom]
        ax.scatter(x[x.atteint].pente, x[x.atteint].efc80, s=24, color=st["color"], marker=st["marker"],
                   alpha=0.8, lw=0, label=f"domaine {dom}")
        ax.scatter(x[~x.atteint].pente, x[~x.atteint].efc80, s=24, facecolor="none", edgecolor=st["color"],
                   marker=st["marker"], lw=1)
    ax.scatter([], [], s=24, facecolor="none", edgecolor=GRIS, label="n'a pas atteint 80 % (borne inférieure)")
    ok = t[t.atteint]
    rho = spearmanr(ok.pente, ok.efc80)[0]
    ax.set(xscale="log", yscale="log", xlabel=f"pente sur les check-ups des {limite} premiers EFC (points / 100 EFC)",
           ylabel="EFC où le SoH passe sous 80 %",
           title=f"La pente de début de vie annonce-t-elle la fin de vie ?\n"
                 f"Spearman = {rho:+.2f} ({len(ok)} cellules ayant atteint 80 %)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "8_prediction_precoce.png")
    plt.close(fig)
    return rho, len(t), len(ok)


# --------------------------------------------------------------------------- 9. corrélations
VARS = [("t_mean", "température"), ("soc_mean", "SoC moyen"), ("soc_std", "amplitude SoC"),
        ("c_rate", "C-rate"), ("i_std", "écart-type courant"), ("rest_fraction", "fraction de repos"),
        ("v_mean", "tension moyenne"), ("v_std", "écart-type tension"), ("high_soc_frac", "temps à SoC élevé"),
        ("hot_frac", "temps à chaud"), ("cold_frac", "temps à froid"), ("high_c_rate_frac", "temps fort courant"),
        ("efc_par_jour", "EFC par jour"), ("vitesse", "VITESSE de dégradation")]


def fig_correlations(d, s):
    hors_cu = d[~d.nouveau_cu]  # on exclut les tranches de check-up
    med = hors_cu.groupby("cell_id")[[v for v, _ in VARS[:8]]].median()
    fin = d.groupby("cell_id")[[v for v, _ in VARS[8:12]]].last()
    t = med.join(fin).join(s[["dom", "efc_par_jour", "vitesse"]])
    t = t[t.dom == "A"][[v for v, _ in VARS]]
    r = t.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(r.values, cmap="RdBu_r", vmin=-1, vmax=1)
    noms = [n for _, n in VARS]
    ax.set_xticks(range(len(noms)), noms, rotation=50, ha="right")
    ax.set_yticks(range(len(noms)), noms)
    ax.grid(False)
    for i in range(len(noms)):
        for j in range(len(noms)):
            v = r.values[i, j]
            ax.text(j, i, f"{v:.1f}".replace("-0.0", "0.0"), ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > 0.6 else ENCRE)
    ax.axhline(len(noms) - 1.5, color=ENCRE, lw=1)
    ax.axvline(len(noms) - 1.5, color=ENCRE, lw=1)
    fig.colorbar(im, ax=ax, shrink=0.75, label="corrélation de Spearman")
    ax.set_title("Corrélations entre conditions d'usage (domaine A, une valeur par cellule,\n"
                 "médianes hors tranches de check-up)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "9_correlations_features.png")
    plt.close(fig)
    return r


# --------------------------------------------------------------------------- 10. capacité implicite
def fig_capacite(d):
    m = d.delta_EFC > 0.5
    cap = (d.charge_Ah + d.discharge_Ah)[m] / (2 * d.delta_EFC[m])
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bins = np.linspace(2, 6, 161)
    for dom, st in DOMAINES.items():
        x = cap[d.dom[m] == dom]
        ax.hist(x, bins=bins, color=st["color"], alpha=0.8, label=f"domaine {dom} : médiane {x.median():.2f} Ah")
    ax.set(yscale="log", xlabel="(charge_Ah + discharge_Ah) / (2 × delta_EFC)   (Ah)", ylabel="nombre de lignes",
           title="Capacité nominale implicite : trois types de cellules")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "10_capacite_implicite.png")
    plt.close(fig)


def main():
    d = charger()
    s = resume(d)
    p = paires(d)
    r5 = fig_poids(p, s)
    print("5.", {k: round(v, 3) for k, v in r5.items()})
    cu = fig_calendrier(d, p)
    print("6. ancienneté du dernier CU aux origines : médiane", round(p.anciennete_cu.median(), 1),
          "| 90e centile", round(p.anciennete_cu.quantile(0.9), 1))
    print("7. Spearman EFC/jour vs vitesse (A) :", round(fig_cycles_jours(d, s), 2))
    rho, n, n_ok = fig_precoce(d, cu, s)
    print(f"8. pente précoce vs EFC à 80 % : rho={rho:.2f}, {n_ok}/{n} cellules ont atteint 80 %")
    r = fig_correlations(d, s)
    print("9. corrélations avec la vitesse (A) :\n", r["vitesse"].drop("vitesse").sort_values().round(2).to_string())
    fig_capacite(d)
    print("10. ok")


if __name__ == "__main__":
    main()
