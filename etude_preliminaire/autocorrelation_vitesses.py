"""Étude préliminaire : autocorrélation et stationnarité de la vitesse de dégradation.

On travaille sur les check-ups (CU), seules mesures réelles du SoH. Pour chaque cellule :
  - on extrait la suite des CU distincts (EFC_last_cu, soh_last_cu) ;
  - entre deux CU consécutifs, on calcule la vitesse de dégradation
        v_k = (SoH_{k-1} - SoH_k) / (EFC_k - EFC_{k-1}) * 100   [points de SoH / 100 EFC]

Questions étudiées :
  1. Le SoH brut est-il stationnaire ? (non, attendu : on le montre une fois pour toutes)
  2. La vitesse évolue-t-elle au cours de la vie de la cellule ? (stationnarité de la vitesse)
  3. La vitesse passée renseigne-t-elle sur la vitesse future ? (autocorrélation par décalage)
  4. Sur un horizon donné, la pente passée prédit-elle la pente future ? (lien direct avec la tâche)

Exécution (depuis la racine du projet) :
    uv run --isolated --no-project -p 3.12 --with pandas --with pyarrow --with matplotlib \
        --with scipy --with statsmodels python etude_preliminaire/autocorrelation_vitesses.py
"""
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.tsa.stattools import acf, adfuller, kpss

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
RNG = np.random.default_rng(0)

# Couleurs du document de présentation + encodage secondaire (marqueur / trait)
DOMAINES = {
    "A": dict(color="#B4462E", marker="o", ls="-"),
    "B": dict(color="#2E6FB4", marker="s", ls="--"),
    "C": dict(color="#5B8C3A", marker="^", ls=":"),
}
ENCRE, GRIS = "#23252B", "#8C857A"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRIS, "axes.labelcolor": ENCRE, "text.color": ENCRE,
    "xtick.color": GRIS, "ytick.color": GRIS, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#E6E2DC", "grid.linewidth": 0.6,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


# --------------------------------------------------------------------------- données
def charger():
    d = pd.read_parquet(ROOT / "train.parquet").sort_values(["cell_id", "point_index"])
    ordre = d.groupby("domain_id").cell_id.nunique().sort_values(ascending=False).index
    d["dom"] = d.domain_id.map(dict(zip(ordre, "ABC")))
    return d


def checkups(d):
    """Une ligne par CU distinct : cellule, domaine, EFC, SoH, vitesse depuis le CU précédent."""
    cu = (d[["cell_id", "dom", "EFC_last_cu", "soh_last_cu"]]
          .drop_duplicates(["cell_id", "EFC_last_cu"])
          .rename(columns={"EFC_last_cu": "efc", "soh_last_cu": "soh"})
          .sort_values(["cell_id", "efc"]).reset_index(drop=True))
    g = cu.groupby("cell_id")
    cu["k"] = g.cumcount()
    cu["d_efc"] = g.efc.diff()
    cu["vitesse"] = -g.soh.diff() / cu.d_efc * 100
    cu["efc_mid"] = cu.efc - cu.d_efc / 2
    # avancement dans la vie de la cellule (0 = premier CU, 1 = dernier)
    cu["avancement"] = (cu.efc_mid - g.efc.transform("min")) / (g.efc.transform("max") - g.efc.transform("min"))
    return cu


# --------------------------------------------------------------------------- figure 1
def fig_soh_brut(d, cu):
    """ACF du SoH brut (ligne par ligne) : montre la non-stationnarité triviale."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    lags = 200
    for dom, st in DOMAINES.items():
        acfs = []
        for _, x in d[d.dom == dom].groupby("cell_id"):
            if len(x) > 2 * lags:
                acfs.append(acf(x.soh_pct.values, nlags=lags, fft=True))
        m = np.mean(acfs, axis=0)
        axes[0].plot(np.arange(lags + 1), m, color=st["color"], ls=st["ls"], lw=2,
                     label=f"{dom} ({len(acfs)} cellules)")
    axes[0].set(xlabel="décalage (lignes ≈ EFC)", ylabel="autocorrélation moyenne",
                title="SoH brut (soh_pct) : ACF", ylim=(0, 1.05))
    axes[0].legend()

    # ADF / KPSS par cellule, sur le SoH brut et sur la vitesse entre CU
    res = []
    for c, x in d.groupby("cell_id"):
        s = x.soh_pct.values
        v = cu[(cu.cell_id == c)].vitesse.dropna().values
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = dict(cell=c, dom=x.dom.iloc[0], adf_soh=adfuller(s, autolag="AIC")[1],
                     kpss_soh=kpss(s, nlags="auto")[1])
            if len(v) >= 12:
                r["adf_v"] = adfuller(v, maxlag=2)[1]
                r["kpss_v"] = kpss(v, nlags="auto")[1]
        res.append(r)
    res = pd.DataFrame(res)
    tab = pd.DataFrame({
        "SoH brut": [(res.adf_soh > 0.05).mean(), (res.kpss_soh < 0.05).mean(), len(res)],
        "vitesse entre CU": [(res.adf_v.dropna() > 0.05).mean(), (res.kpss_v.dropna() < 0.05).mean(),
                             res.adf_v.notna().sum()],
    }, index=["ADF : racine unitaire non rejetée", "KPSS : stationnarité rejetée", "cellules testées"])
    axes[1].axis("off")
    lignes = [["", "SoH brut", "vitesse\nentre CU"],
              ["ADF : non-stationnarité\nnon rejetée (p > 5 %)", f"{tab.iloc[0, 0]:.0%}", f"{tab.iloc[0, 1]:.0%}"],
              ["KPSS : stationnarité\nrejetée (p < 5 %)", f"{tab.iloc[1, 0]:.0%}", f"{tab.iloc[1, 1]:.0%}"],
              ["cellules testées", f"{int(tab.iloc[2, 0])}", f"{int(tab.iloc[2, 1])}"]]
    t = axes[1].table(cellText=lignes, loc="center", cellLoc="center", colWidths=[0.5, 0.22, 0.22])
    t.auto_set_font_size(False)
    t.set_fontsize(9)
    t.scale(1, 2.2)
    for (i, j), cell in t.get_celld().items():
        cell.set_edgecolor("#E6E2DC")
        if i == 0 or j == 0:
            cell.set_text_props(color=GRIS)
    axes[1].set_title("Tests de stationnarité, cellule par cellule\n(part des cellules)")
    fig.tight_layout()
    fig.savefig(OUT / "1_soh_brut_non_stationnaire.png")
    plt.close(fig)
    return tab


# --------------------------------------------------------------------------- figure 2
def fig_vitesse_vie(cu):
    """Vitesse en fonction de l'avancement dans la vie, et du niveau de SoH."""
    v = cu.dropna(subset=["vitesse"]).copy()
    # échelle log : les rares vitesses négatives ou nulles (0,2 %, bruit de mesure) sont ramenées à 0,1
    v["vitesse"] = v.vitesse.clip(lower=0.1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    bins_av = np.linspace(0, 1, 11)
    bins_soh = np.arange(40, 101, 5)
    for dom, st in DOMAINES.items():
        x = v[v.dom == dom]
        for ax, col, bins in [(axes[0], "avancement", bins_av), (axes[1], "soh", bins_soh)]:
            # trajectoires individuelles, en fond
            for _, y in x.groupby("cell_id"):
                ax.plot(y[col], y.vitesse, color=st["color"], alpha=0.07 if dom == "A" else 0.2, lw=0.8)
            # médiane et quartiles par classe
            idx = pd.cut(x[col], bins)
            q = x.groupby(idx, observed=True).vitesse.quantile([0.25, 0.5, 0.75]).unstack()
            n = x.groupby(idx, observed=True).size()
            q = q[n >= 5]
            centre = [i.mid for i in q.index]
            ax.fill_between(centre, q[0.25], q[0.75], color=st["color"], alpha=0.15, lw=0)
            ax.plot(centre, q[0.5], color=st["color"], ls=st["ls"], marker=st["marker"], ms=5, lw=2,
                    label=f"domaine {dom} (médiane, quartiles)")
    axes[0].set(xlabel="avancement dans la vie de la cellule (0 = premier CU, 1 = dernier)",
                ylabel="vitesse de dégradation\n(points de SoH / 100 EFC, échelle log)",
                title="La vitesse change au cours de la vie", yscale="log")
    axes[1].set(xlabel="SoH au check-up (%)", title="… et dépend du niveau de SoH")
    axes[1].invert_xaxis()
    axes[0].set_ylim(0.1, 60)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "2_vitesse_au_cours_de_la_vie.png")
    plt.close(fig)


# --------------------------------------------------------------------------- figure 3
def correlation_decalage(v, lag, intra):
    """Spearman entre v_k et v_{k+lag}, toutes cellules regroupées.
    intra=True : on retire la vitesse médiane de chaque cellule (on ne garde que les écarts)."""
    xs, ys = [], []
    for _, y in v.groupby("cell_id"):
        s = y.vitesse.values
        if intra:
            s = s - np.median(s)
        if len(s) > lag:
            xs.append(s[:-lag])
            ys.append(s[lag:])
    if not xs:
        return np.nan, 0
    x, y = np.concatenate(xs), np.concatenate(ys)
    return spearmanr(x, y)[0], len(x)


def bootstrap_cellules(v, lag, intra, n=200):
    cells = v.cell_id.unique()
    out = []
    for _ in range(n):
        tirage = RNG.choice(cells, len(cells), replace=True)
        vv = pd.concat([v[v.cell_id == c].assign(cell_id=f"{c}_{i}") for i, c in enumerate(tirage)])
        out.append(correlation_decalage(vv, lag, intra)[0])
    return np.nanpercentile(out, [5, 95])


def fig_autocorrelation(cu):
    v = cu.dropna(subset=["vitesse"])
    lags = range(1, 9)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    resultats = {}
    for ax, intra, titre in [(axes[0], False, "Vitesses brutes\n(les différences entre cellules comptent)"),
                             (axes[1], True, "Écarts à la vitesse médiane de la cellule\n(seules les variations internes comptent)")]:
        for dom, st in DOMAINES.items():
            x = v[v.dom == dom]
            r = [correlation_decalage(x, k, intra)[0] for k in lags]
            resultats[(dom, intra)] = r
            if dom == "A":  # intervalle bootstrap sur les cellules (domaine A seulement : assez de cellules)
                ic = np.array([bootstrap_cellules(x, k, intra, n=100) for k in lags])
                ax.fill_between(list(lags), ic[:, 0], ic[:, 1], color=st["color"], alpha=0.15, lw=0,
                                label="A : intervalle 90 % (bootstrap sur les cellules)")
            ax.plot(list(lags), r, color=st["color"], ls=st["ls"], marker=st["marker"], lw=2, ms=6,
                    label=f"domaine {dom}")
        ax.axhline(0, color=GRIS, lw=0.8)
        ax.set(xlabel="décalage (nombre de check-ups, ≈ 73 EFC chacun)", title=titre, ylim=(-0.8, 1))
    axes[0].set_ylabel("corrélation de Spearman\nentre v_k et v_{k+décalage}")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "3_autocorrelation_vitesse.png")
    plt.close(fig)
    return resultats


# --------------------------------------------------------------------------- figure 4
def pentes_passe_futur(cu, fenetre=250, horizons=(100, 300, 600)):
    """Pour chaque CU servant d'origine : pente sur les `fenetre` EFC passés (régression sur les CU)
    et pente moyenne réalisée sur les `h` EFC suivants (interpolation linéaire entre CU)."""
    rows = []
    for c, y in cu.groupby("cell_id"):
        e, s, dom = y.efc.values, y.soh.values, y.dom.iloc[0]
        for i in range(len(e)):
            m = (e >= e[i] - fenetre) & (e <= e[i])
            if m.sum() < 3:
                continue
            passe = -np.polyfit(e[m], s[m], 1)[0] * 100
            for h in horizons:
                if e[i] + h > e[-1]:
                    continue
                futur = (s[i] - np.interp(e[i] + h, e, s)) / h * 100
                rows.append(dict(cell=c, dom=dom, h=h, passe=passe, futur=futur))
    return pd.DataFrame(rows)


def fig_passe_futur(pf):
    horizons = sorted(pf.h.unique())
    fig, axes = plt.subplots(1, len(horizons), figsize=(12, 4), sharex=True, sharey=True)
    lim = (0.1, 60)
    stats = {}
    for ax, h in zip(axes, horizons):
        x = pf[pf.h == h]
        for dom, st in DOMAINES.items():
            y = x[x.dom == dom]
            ax.scatter(y.passe.clip(*lim), y.futur.clip(*lim), s=9, color=st["color"], marker=st["marker"],
                       alpha=0.35 if dom == "A" else 0.6, lw=0, label=f"domaine {dom}")
        ax.plot(lim, lim, color=ENCRE, lw=1, ls="--", label="futur = passé")
        rho = spearmanr(x.passe, x.futur)[0]
        ratio = np.median(x.futur.clip(lower=1e-3) / x.passe.clip(lower=1e-3))
        stats[h] = dict(rho=rho, ratio_median=ratio, n=len(x), cellules=x.cell.nunique())
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim,
               title=f"horizon {h} EFC\nSpearman = {rho:.2f}\nfutur / passé (médiane) = {ratio:.2f}",
               xlabel="pente passée (250 derniers EFC)")
    axes[0].set_ylabel("pente future réalisée\n(points / 100 EFC)")
    axes[0].legend(fontsize=8, loc="upper left", markerscale=1.5)
    fig.tight_layout()
    fig.savefig(OUT / "4_pente_passee_vs_future.png")
    plt.close(fig)
    return stats


# --------------------------------------------------------------------------- main
def main():
    d = charger()
    cu = checkups(d)
    v = cu.dropna(subset=["vitesse"])
    print(f"{len(cu)} check-ups, {len(v)} vitesses, {cu.cell_id.nunique()} cellules")
    print(f"écart entre CU (EFC) : médiane {v.d_efc.median():.1f}, min {v.d_efc.min():.1f}")
    print(f"part des vitesses négatives (SoH qui remonte) : {(v.vitesse < 0).mean():.1%}")
    print(v.groupby("dom").vitesse.describe(percentiles=[.1, .5, .9]).round(2))

    tab = fig_soh_brut(d, cu)
    print("\nStationnarité (part des cellules)\n", tab.round(2))
    fig_vitesse_vie(cu)
    r = fig_autocorrelation(cu)
    print("\nAutocorrélation de la vitesse (Spearman), décalages 1..8")
    for (dom, intra), vals in r.items():
        print(f"  {dom} {'intra' if intra else 'brut '} : " + " ".join(f"{x:.2f}" for x in vals))
    pf = pentes_passe_futur(cu)
    s = fig_passe_futur(pf)
    print("\nPente passée vs future")
    for h, st in s.items():
        print(f"  h={h}: rho={st['rho']:.2f}, futur/passé médian={st['ratio_median']:.2f}, "
              f"n={st['n']}, cellules={st['cellules']}")
    print(f"\nFigures écrites dans {OUT}")


if __name__ == "__main__":
    main()
