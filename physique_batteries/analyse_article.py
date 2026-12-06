"""Confronte l'article de Luh & Blank (2024) aux données du challenge, et produit les figures
du document physique_batteries.tex.

Aucune donnée externe n'est utilisée : tout est calculé sur train.parquet. L'article sert
seulement à formuler des hypothèses que l'on vérifie ici.

Usage, depuis la racine du projet :
    uv run --isolated --no-project -p 3.12 --with pandas --with pyarrow --with matplotlib \
        --with scipy python physique_batteries/analyse_article.py

Sorties :
    physique_batteries/figures/*.png
    physique_batteries/conditions_domaine_A.csv   (condition d'essai reconstruite pour chaque cellule)
    physique_batteries/chiffres.json              (chiffres cités dans le document)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

RACINE = Path(__file__).resolve().parent.parent
SORTIE = Path(__file__).resolve().parent
FIG = SORTIE / "figures"
FIG.mkdir(exist_ok=True)

DOMAINES = {"domain_b346a28175ee4f3c": "A", "domain_e3047dfb4ba7ddb3": "B", "domain_d18bae7879e18ee9": "C"}
COUL_BAIN = {0: "#2E6FB4", 10: "#7FB3D5", 25: "#E08E2B", 40: "#B4462E"}
ENCRE, GRIS = "#23252B", "#8C857A"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRIS, "axes.labelcolor": ENCRE, "xtick.color": ENCRE,
                     "ytick.color": ENCRE, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E6E2DC", "grid.linewidth": 0.5, "legend.frameon": False})
CHIFFRES = {}


def charger():
    df = pd.read_parquet(RACINE / "train.parquet").sort_values(["cell_id", "point_index"])
    df["dom"] = df["domain_id"].map(DOMAINES)
    df["nouveau_cu"] = df.groupby("cell_id")["EFC_last_cu"].diff().fillna(0) > 0
    return df.reset_index(drop=True)


def lignes_normales(x, debut=None):
    """Tranches d'usage normal : ni nouveau CU, ni tranche partielle, ni incident thermique (jours 46-49,5)."""
    n = x[(~x["nouveau_cu"]) & (x["delta_EFC"] > 0.8) & (x["delta_EFC"] < 1.2)]
    n = n[(n["age_days"] < 46) | (n["age_days"] > 49.5)]
    return n.head(debut) if debut else n


# ----------------------------------------------------------------------------
# 1. Reconstruction de la condition d'essai (domaine A)
# ----------------------------------------------------------------------------
def courants_charge_decharge(n):
    """Paire {I1 >= I2} (A) telle que Q1/I1 + Q2/I2 = durée active et Q1 I1 + Q2 I2 = i_rms^2 x durée."""
    a, b = n["charge_Ah"].to_numpy(), n["discharge_Ah"].to_numpy()
    D = n["duration_hours"].to_numpy()
    T = D * (1 - n["rest_fraction"].to_numpy())
    S = n["i_rms"].to_numpy() ** 2 * D
    hauts, bas = [], []
    for ai, bi, Ti, Si in zip(a, b, T, S):
        qa, qb, qc = Si * ai, bi ** 2 - ai ** 2 - Si * Ti, ai * Ti   # équation en x = 1/I1
        disc = qb * qb - 4 * qa * qc
        if qa <= 0 or bi <= 0 or disc < 0:
            continue
        for x in ((-qb - np.sqrt(disc)) / (2 * qa), (-qb + np.sqrt(disc)) / (2 * qa)):
            if x > 0 and Ti - ai * x > 0:
                y = (Ti - ai * x) / bi
                hauts.append(max(1 / x, 1 / y)); bas.append(min(1 / x, 1 / y))
                break
    return np.median(hauts), np.median(bas)


def condition_cellule(x, capacite=3.0):
    n = lignes_normales(x, debut=150)
    t = n["t_min"].median()
    bain = 0 if t < 6 else 10 if t < 18 else 25 if t < 32 else 40
    i_haut, i_bas = courants_charge_decharge(n)
    i_haut, i_bas = i_haut / capacite, i_bas / capacite
    h_efc = (n["duration_hours"] / n["delta_EFC"]).median()
    repos = n["rest_fraction"].median()
    soc, soc_sd, v_sd = n["soc_mean"].median(), n["soc_std"].median(), n["v_std"].median()
    if h_efc > 8.5:
        famille, charge, decharge = "profil WLTP complet", "C/3", "WLTP"
        fenetre = "10-90" if soc_sd < 0.25 else "10-100"
    elif repos > 0.3:
        famille, charge, decharge = "profil autoroute", "5C/3", "WLTP autoroute"
        fenetre = "10-90"
    else:
        famille = "cyclage"
        if i_haut < 0.6:
            charge, decharge = "C/3", "C/3"
        elif i_haut < 1.12 and i_bas < 0.4:
            charge, decharge = "C/3", "1C"
        elif i_haut < 1.45:
            charge, decharge = "1C", "1C"
        else:
            charge, decharge = "5C/3", "1C"
        if soc - soc_sd < 0.255 or v_sd > 0.43:
            fenetre = "0-100"
        else:
            fenetre = "10-90" if soc_sd < 0.255 else "10-100"
    return dict(cell_id=x["cell_id"].iloc[0], famille=famille, bain_C=bain, charge=charge, decharge=decharge,
                fenetre_soc=fenetre, t_min_med=round(t, 2), i_haut_C=round(i_haut, 3), i_bas_C=round(i_bas, 3),
                heures_par_efc=round(h_efc, 2), repos=round(repos, 3), soc_moy=round(soc, 3),
                soc_ecart_type=round(soc_sd, 3), v_ecart_type=round(v_sd, 3),
                efc_fin=round(x["EFC"].max(), 1), age_fin_j=round(x["age_days"].max(), 1),
                soh_premier_cu=round(x["soh_last_cu"].dropna().iloc[0], 2), soh_fin=round(x["soh_pct"].iloc[-1], 2))


def matrice_article():
    cles = []
    for b in (0, 10, 25, 40):
        for ch, de in (("C/3", "C/3"), ("C/3", "1C"), ("1C", "1C"), ("5C/3", "1C")):
            for f in ("10-90", "10-100", "0-100"):
                cles.append(("cyclage", b, ch, de, f))
        cles += [("profil WLTP complet", b, "C/3", "WLTP", "10-90"), ("profil WLTP complet", b, "C/3", "WLTP", "10-100"),
                 ("profil autoroute", b, "5C/3", "WLTP autoroute", "10-90")]
    return cles


def reconstruire_conditions(df):
    A = df[df["dom"] == "A"]
    C = pd.DataFrame([condition_cellule(x) for _, x in A.groupby("cell_id")])
    cle = list(zip(C.famille, C.bain_C, C.charge, C.decharge, C.fenetre_soc))
    C["condition"] = [f"{f} | {b} °C | +{c}/-{d} | {w}" for f, b, c, d, w in cle]
    C.to_csv(SORTIE / "conditions_domaine_A.csv", index=False)
    compte = pd.Series(cle).value_counts()
    theo = matrice_article()
    absentes = [k for k in theo if k not in compte.index]
    hors = [k for k in compte.index if k not in theo]
    CHIFFRES["conditions"] = dict(n_cellules=len(C), n_conditions_train=int(len(compte)),
                                  repartition=compte.value_counts().sort_index().astype(int).to_dict(),
                                  absentes=[" | ".join(map(str, k)) for k in absentes],
                                  hors_matrice=[" | ".join(map(str, k)) for k in hors],
                                  par_bain=C.bain_C.value_counts().sort_index().astype(int).to_dict(),
                                  par_famille=C.famille.value_counts().astype(int).to_dict())
    print("conditions :", CHIFFRES["conditions"])
    return C, compte


def figure_courants(C):
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for b, g in C.groupby("bain_C"):
        ax[0].scatter(g.i_haut_C, g.i_bas_C, s=18, color=COUL_BAIN[b], label=f"bain {b} °C", alpha=0.85)
        ax[1].scatter(g.heures_par_efc, g.repos, s=18, color=COUL_BAIN[b], alpha=0.85)
    for x, y, t in ((0.37, 0.25, "+C/3 / -C/3"), (0.98, 0.25, "+C/3 / -1C"), (1.27, 0.75, "+1C / -1C"),
                    (1.72, 0.81, "+5C/3 / -1C"), (0.54, 0.12, "profils WLTP"), (1.48, 0.25, "autoroute")):
        ax[0].annotate(t, (x, y), fontsize=7.5, color=ENCRE)
    ax[0].set_xlabel("courant le plus fort reconstruit (en C)")
    ax[0].set_ylabel("courant le plus faible (en C)")
    ax[0].legend(fontsize=7.5, loc="upper left")
    ax[1].set_xlabel("heures par EFC (hors check-up)")
    ax[1].set_ylabel("fraction du temps au repos")
    ax[1].annotate("cyclage", (2.6, 0.12), fontsize=7.5)
    ax[1].annotate("WLTP complet", (8.6, 0.25), fontsize=7.5)
    ax[1].annotate("autoroute", (6.3, 0.40), fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "conditions_reconstruites.png", dpi=200)
    plt.close(fig)


def lignes_matrice():
    """Les 15 lignes (famille x fenêtre) de la matrice d'essai, hors cellules calendaires."""
    lignes = []
    for ch, de in (("C/3", "C/3"), ("C/3", "1C"), ("1C", "1C"), ("5C/3", "1C")):
        for f in ("10-90", "10-100", "0-100"):
            lignes.append((f"cyclage +{ch}/-{de}, {f} %", ("cyclage", ch, de, f)))
    lignes += [("WLTP complet +C/3, 10-90 %", ("profil WLTP complet", "C/3", "WLTP", "10-90")),
               ("WLTP complet +C/3, 10-100 %", ("profil WLTP complet", "C/3", "WLTP", "10-100")),
               ("autoroute +5C/3, 10-90 %", ("profil autoroute", "5C/3", "WLTP autoroute", "10-90"))]
    return lignes


def figure_efc80(df, C):
    """EFC au premier passage de soh_pct sous 80 %, médiane des cellules de chaque condition.
    Si aucune cellule de la condition n'y passe, on affiche « > EFC atteint » (donnée censurée)."""
    rec = []
    for c, x in df[df["dom"] == "A"].groupby("cell_id"):
        sous = x[x["soh_pct"] < 80]
        rec.append(dict(cell_id=c, efc80=sous["EFC"].iloc[0] if len(sous) else np.nan, efc_max=x["EFC"].max()))
    E = C.merge(pd.DataFrame(rec), on="cell_id")
    lignes = lignes_matrice()
    V = np.full((len(lignes), 4), np.nan)
    T = [["absente"] * 4 for _ in lignes]
    resume = {}
    for i, (nom, (fam, ch, de, f)) in enumerate(lignes):
        for j, b in enumerate((0, 10, 25, 40)):
            g = E[(E.famille == fam) & (E.bain_C == b) & (E.charge == ch) & (E.decharge == de) & (E.fenetre_soc == f)]
            if g.empty:
                continue
            atteint = g.efc80.dropna()
            if len(atteint):
                V[i, j] = atteint.median()
                T[i][j] = f"{atteint.median():.0f}" + ("*" if len(atteint) < len(g) else "")
            else:
                V[i, j] = g.efc_max.max()
                T[i][j] = f"> {g.efc_max.max():.0f}"
            resume[f"{nom} | {b} °C"] = T[i][j]
    CHIFFRES["efc80"] = resume
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("vie", ["#B4462E", "#F3D9D2"])
    cmap.set_bad("#FFFFFF")
    ax.imshow(np.log10(V), cmap=cmap, vmin=np.log10(30), vmax=np.log10(3000), aspect="auto")
    for i in range(len(lignes)):
        for j in range(4):
            sombre = np.isfinite(V[i, j]) and V[i, j] < 300
            ax.text(j, i, T[i][j], ha="center", va="center", fontsize=7.5, color="white" if sombre else ENCRE)
    ax.set_xticks(range(4), [f"{b} °C" for b in (0, 10, 25, 40)])
    ax.set_yticks(range(len(lignes)), [l for l, _ in lignes], fontsize=7.5)
    ax.set_xticks(np.arange(-0.5, 4), minor=True); ax.set_yticks(np.arange(-0.5, len(lignes)), minor=True)
    ax.grid(False); ax.grid(which="minor", color=GRIS, linewidth=0.4)
    ax.tick_params(which="minor", length=0)
    ax.set_title("EFC au passage sous 80 % (médiane par condition)", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "efc80_par_condition.png", dpi=200)
    plt.close(fig)


def figure_matrice(compte):
    lignes = lignes_matrice()
    M = np.zeros((len(lignes), 4))
    for i, (_, (fam, ch, de, f)) in enumerate(lignes):
        for j, b in enumerate((0, 10, 25, 40)):
            M[i, j] = compte.get((fam, b, ch, de, f), 0)
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    cmap = matplotlib.colors.ListedColormap(["#FFFFFF", "#F3D9D2", "#E3A08F", "#B4462E"])
    ax.imshow(M, cmap=cmap, vmin=-0.5, vmax=3.5, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(4):
            v = int(M[i, j])
            ax.text(j, i, "absente" if v == 0 else str(v), ha="center", va="center", fontsize=7.5,
                    color="white" if v == 3 else ENCRE)
    ax.set_xticks(range(4), [f"{b} °C" for b in (0, 10, 25, 40)])
    ax.set_yticks(range(len(lignes)), [l for l, _ in lignes], fontsize=7.5)
    ax.set_xticks(np.arange(-0.5, 4), minor=True); ax.set_yticks(np.arange(-0.5, len(lignes)), minor=True)
    ax.grid(False); ax.grid(which="minor", color=GRIS, linewidth=0.4)
    ax.tick_params(which="minor", length=0)
    ax.set_title("cellules du train par condition (l'essai en compte 3 par condition)", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "matrice_couverture.png", dpi=200)
    plt.close(fig)


def figure_trajectoires(df, C):
    A = df[df["dom"] == "A"].merge(C[["cell_id", "famille", "bain_C", "charge", "decharge", "fenetre_soc"]], on="cell_id")
    familles = [("C/3", "C/3"), ("C/3", "1C"), ("1C", "1C"), ("5C/3", "1C")]
    fenetres = ["10-90", "10-100", "0-100"]
    fig, axes = plt.subplots(3, 4, figsize=(10, 6.6), sharex=True, sharey=True)
    for i, f in enumerate(fenetres):
        for j, (ch, de) in enumerate(familles):
            ax = axes[i, j]
            g = A[(A.famille == "cyclage") & (A.fenetre_soc == f) & (A.charge == ch) & (A.decharge == de)]
            for (c, b), x in g.groupby(["cell_id", "bain_C"]):
                ax.plot(x.EFC, x.soh_pct, color=COUL_BAIN[b], lw=1)
            ax.set_title(f"+{ch} / -{de}, {f} %", fontsize=8)
            if j == 0: ax.set_ylabel("SoH (%)")
            if i == 2: ax.set_xlabel("EFC")
    for b, c in COUL_BAIN.items():
        axes[0, 3].plot([], [], color=c, label=f"{b} °C")
    axes[0, 3].legend(fontsize=7, loc="upper right")
    axes[0, 0].set_xlim(0, 4000); axes[0, 0].set_ylim(35, 101)
    fig.tight_layout()
    fig.savefig(FIG / "trajectoires_par_condition.png", dpi=200)
    plt.close(fig)


def figure_alignement(df):
    A = df[(df["dom"] == "A") & (~df["nouveau_cu"])].copy()
    bain = A.groupby("cell_id")["t_min"].apply(lambda s: s.head(300).median())
    A["bain"] = A["cell_id"].map(lambda c: 0 if bain[c] < 6 else 10 if bain[c] < 18 else 25 if bain[c] < 32 else 40)
    A["jour"] = np.floor(A["age_days"] * 4) / 4
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2), sharey=True)
    for k, (j0, j1, titre) in enumerate(((38, 58, "incident de refroidissement (jours 46 à 48,5)"),
                                          (175, 235, "panne d'un Peltier du bain à 25 °C (jour 193)"))):
        for b, g in A[(A.jour >= j0) & (A.jour <= j1)].groupby("bain"):
            m = g.groupby("jour")["t_min"].median()
            ax[k].plot(m.index, m.values, color=COUL_BAIN[b], lw=1.2, label=f"bain {b} °C")
        ax[k].set_title(titre, fontsize=8)
        ax[k].set_xlabel("age_days")
    ax[0].axvspan(46.27, 48.7, color=GRIS, alpha=0.15)
    ax[1].axvline(193.0, color=GRIS, ls="--", lw=0.8)
    ax[0].set_ylabel("t_min médian (°C)")
    ax[0].legend(fontsize=7, loc="center left")
    fig.tight_layout()
    fig.savefig(FIG / "alignement_calendrier.png", dpi=200)
    plt.close(fig)
    avant = A[(A.bain == 25) & (A.age_days > 150) & (A.age_days < 192.5)]["t_min"].median()
    apres = A[(A.bain == 25) & (A.age_days > 194) & (A.age_days < 300)]["t_min"].median()
    CHIFFRES["peltier_bain25"] = dict(avant=round(float(avant), 2), apres=round(float(apres), 2))


def figure_fin_de_vie(df, C):
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for b, g in C.groupby("bain_C"):
        ax.scatter(g.age_fin_j, g.soh_fin, s=16, color=COUL_BAIN[b], label=f"bain {b} °C", alpha=0.85)
    ax.axhline(50, color=GRIS, ls="--", lw=0.8)
    ax.text(5, 51, "50 % : arrêt au check-up", fontsize=7, color=GRIS)
    ax.axvline(597, color=GRIS, ls=":", lw=0.8)
    ax.text(560, 88, "fin des\ndonnées", fontsize=7, color=GRIS, ha="right")
    ax.set_xlabel("âge à la dernière ligne (jours)")
    ax.set_ylabel("SoH à la dernière ligne (%)")
    ax.legend(fontsize=7, loc="upper center", ncol=4)
    ax.set_ylim(30, 95)
    fig.tight_layout()
    fig.savefig(FIG / "fin_de_vie.png", dpi=200)
    plt.close(fig)
    fin = C.age_fin_j > 590
    CHIFFRES["fin_de_vie"] = dict(n_fin_donnees=int(fin.sum()), soh_fin_donnees_med=float(C[fin].soh_fin.median()),
                                  n_arret_avant=int((~fin).sum()), soh_arret_avant_med=float(C[~fin].soh_fin.median()),
                                  soh_fin_par_bain=C[~fin].groupby("bain_C").soh_fin.median().round(1).to_dict(),
                                  soh_min_train={d: float(df[df.dom == d].soh_pct.min()) for d in "ABC"})


# ----------------------------------------------------------------------------
# 2. Loi en racine carrée et genou (sur les check-ups)
# ----------------------------------------------------------------------------
def pente(e, s):
    return -np.polyfit(e, s, 1)[0] if len(e) >= 2 and np.ptp(e) > 0 else np.nan


def paires_checkups(df):
    res = []
    for c, x in df.groupby("cell_id"):
        cu = x[["EFC_last_cu", "soh_last_cu"]].dropna().drop_duplicates("EFC_last_cu")
        e, s = cu.EFC_last_cu.to_numpy(float), cu.soh_last_cu.to_numpy(float)
        for k in range(3, len(e) - 1):
            ew, sw = e[k - 3:k + 1], s[k - 3:k + 1]
            r0 = max(pente(ew, sw), 0.002)
            p_racine = pente(ew, -np.sqrt(ew))
            for j in range(k + 1, len(e)):
                h = e[j] - e[k]
                ratio = ((np.sqrt(e[j]) - np.sqrt(e[k])) / h) / p_racine
                res.append(dict(dom=x.dom.iloc[0], cell=c, e=e[k], h=h, s=s[k],
                                y=np.log(max((s[k] - s[j]) / h, 0.0002) / r0), y_racine=np.log(ratio),
                                err_ref=abs(s[k] - r0 * h - s[j]), err_racine=abs(s[k] - r0 * h * ratio - s[j])))
    return pd.DataFrame(res)


def figure_loi_racine(R):
    CHIFFRES["loi_racine"] = {}
    for d in "ABC":
        Q = R[R.dom == d]
        mae = Q.groupby("cell")[["err_ref", "err_racine"]].mean().mean()
        CHIFFRES["loi_racine"][d] = dict(paires=int(len(Q)), spearman=round(float(spearmanr(Q.y, Q.y_racine).statistic), 2),
                                         mae_reference=round(float(mae.err_ref), 2),
                                         mae_racine=round(float(mae.err_racine), 2))
    print("loi racine :", CHIFFRES["loi_racine"])
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.5))
    for d, coul in (("A", "#B4462E"), ("B", "#2E6FB4")):
        Q = R[R.dom == d].copy()
        Q["classe"] = pd.qcut(Q.y_racine, 10)
        g = Q.groupby("classe", observed=True).agg(x=("y_racine", "median"), y=("y", "median"),
                                                   q1=("y", lambda v: v.quantile(0.25)),
                                                   q3=("y", lambda v: v.quantile(0.75)))
        ax[0].errorbar(np.exp(g.x), np.exp(g.y), yerr=[np.exp(g.y) - np.exp(g.q1), np.exp(g.q3) - np.exp(g.y)],
                       fmt="o-", color=coul, ms=3.5, lw=1, capsize=2, label=f"domaine {d}")
    ax[0].plot([0.2, 1.05], [0.2, 1.05], color=GRIS, ls="--", lw=0.8, label="égalité")
    ax[0].set_xlabel("facteur prévu par la loi en racine")
    ax[0].set_ylabel("facteur observé (médiane, quartiles)")
    ax[0].legend(fontsize=7.5)
    Q = R[R.dom == "A"].copy()
    Q["classe"] = pd.cut(Q.s, [40, 65, 70, 75, 80, 85, 90, 95, 100])
    g = Q.groupby("classe", observed=True).apply(lambda v: pd.Series(dict(
        med=np.median(v.y - v.y_racine), q1=np.quantile(v.y - v.y_racine, 0.25), q3=np.quantile(v.y - v.y_racine, 0.75))))
    centres = [iv.mid for iv in g.index]
    ax[1].errorbar(centres, np.exp(g.med), yerr=[np.exp(g.med) - np.exp(g.q1), np.exp(g.q3) - np.exp(g.med)],
                   fmt="o-", color="#B4462E", ms=3.5, lw=1, capsize=2)
    ax[1].axhline(1, color=GRIS, ls="--", lw=0.8)
    ax[1].invert_xaxis()
    ax[1].set_xlabel("SoH au check-up d'origine (%)")
    ax[1].set_ylabel("observé / loi en racine")
    ax[1].set_title("domaine A : le genou commence vers 75-80 %", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "loi_racine.png", dpi=200)
    plt.close(fig)
    CHIFFRES["genou_par_soh"] = {str(k): round(float(np.exp(v)), 2) for k, v in g.med.items()}


# ----------------------------------------------------------------------------
# 3. Indicateurs de santé sans check-up
# ----------------------------------------------------------------------------
def figure_indicateurs(df):
    A = df[df["dom"] == "A"]
    lignes = []
    for c, x in A.groupby("cell_id"):
        n = lignes_normales(x)
        if len(n) < 100:
            continue
        ref = n.head(50)
        r = n.assign(h_efc=n.duration_hours / n.delta_EFC)
        r = r.assign(h_rel=r.h_efc / (ref.duration_hours / ref.delta_EFC).median(),
                     irms_rel=r.i_rms / ref.i_rms.median(), vstd_d=r.v_std - ref.v_std.median())
        lignes.append(r[["cell_id", "soh_pct", "h_rel", "irms_rel", "vstd_d"]])
    L = pd.concat(lignes)
    L["classe"] = pd.cut(L.soh_pct, np.arange(45, 101, 5))
    par_cell = L.groupby(["cell_id", "classe"], observed=True)[["h_rel", "irms_rel", "vstd_d"]].median().reset_index()
    g = par_cell.groupby("classe", observed=True)[["h_rel", "irms_rel", "vstd_d"]].median()
    centres = [iv.mid for iv in g.index]
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.0))
    for k, (col, titre) in enumerate((("h_rel", "durée par EFC / début de vie"), ("irms_rel", "courant efficace / début de vie"),
                                      ("vstd_d", "écart-type de tension - début (V)"))):
        ax[k].plot(centres, g[col], "o-", color="#B4462E", ms=3.5, lw=1.2)
        ax[k].invert_xaxis(); ax[k].set_xlabel("SoH (%)"); ax[k].set_title(titre, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "indicateurs_sante.png", dpi=200)
    plt.close(fig)
    CHIFFRES["indicateurs"] = g.round(3).reset_index().assign(classe=lambda t: t.classe.astype(str)).to_dict("records")


# ----------------------------------------------------------------------------
# 4. Jumelles : les cellules d'une même condition se ressemblent-elles ?
# ----------------------------------------------------------------------------
def jumelles(df, C):
    efc85 = {}
    for c, x in df[df.dom == "A"].groupby("cell_id"):
        sous = x[x.soh_pct < 85]
        if len(sous):
            efc85[c] = sous.EFC.iloc[0]
    C = C.assign(efc85=C.cell_id.map(efc85)).dropna(subset=["efc85"])
    C["log_efc85"] = np.log(C.efc85)
    groupes = C.groupby("condition")
    intra = groupes.log_efc85.apply(lambda v: v.std(ddof=1) if len(v) > 1 else np.nan).dropna()
    CHIFFRES["jumelles"] = dict(n_cellules=int(len(C)), ecart_type_total=round(float(C.log_efc85.std()), 3),
                                ecart_type_intra_condition=round(float(np.sqrt((intra ** 2).mean())), 3))
    par_famille = C.groupby(["bain_C", "charge", "decharge"]).efc85.median().round(0)
    CHIFFRES["efc85_median"] = {f"{b} °C +{c}/-{d}": float(v) for (b, c, d), v in par_famille.items()}
    print("jumelles :", CHIFFRES["jumelles"])


# ----------------------------------------------------------------------------
# 5. Fiches des domaines
# ----------------------------------------------------------------------------
def fiches_domaines(df):
    out = {}
    for d in "ABC":
        X = df[df.dom == d]
        fiche = []
        for c, x in X.groupby("cell_id"):
            n = lignes_normales(x)
            cu = x[["age_days", "EFC_last_cu"]].dropna()
            ages = cu[cu.EFC_last_cu.diff().fillna(1) > 0].age_days.to_numpy()
            cap = ((n.charge_Ah + n.discharge_Ah) / (2 * n.delta_EFC)).median()
            fiche.append(dict(t=n.t_mean.median(), c_rate=n.i_rms.median() / cap, soc=n.soc_mean.median(),
                              soc_sd=n.soc_std.median(), cu_jours=np.median(np.diff(ages)) if len(ages) > 2 else np.nan,
                              soh0=x.soh_last_cu.dropna().iloc[0] if x.soh_last_cu.notna().any() else np.nan,
                              efc_jour=x.EFC.max() / x.age_days.max(), capacite=cap))
        F = pd.DataFrame(fiche)
        out[d] = F.describe().loc[["min", "50%", "max"]].round(3).to_dict()
    CHIFFRES["fiches"] = out


def main():
    df = charger()
    C, compte = reconstruire_conditions(df)
    figure_courants(C)
    figure_matrice(compte)
    figure_trajectoires(df, C)
    figure_efc80(df, C)
    figure_alignement(df)
    figure_fin_de_vie(df, C)
    R = paires_checkups(df)
    figure_loi_racine(R)
    figure_indicateurs(df)
    jumelles(df, C)
    fiches_domaines(df)
    (SORTIE / "chiffres.json").write_text(json.dumps(CHIFFRES, indent=2, ensure_ascii=False, default=str),
                                          encoding="utf-8")
    print("terminé : figures dans", FIG)


if __name__ == "__main__":
    main()
