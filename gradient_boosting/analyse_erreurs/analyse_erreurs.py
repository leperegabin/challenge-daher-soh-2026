"""Analyse des erreurs du modèle LightGBM final (prédictions hors bloc).

Entrées : les prédictions hors bloc de la validation croisée, écrites par
    python valider.py ... --oof cache/oof_cellule.parquet     (découpe par cellule)
    python valider.py ... --oof cache/oof_condition.parquet   (découpe par condition)
et train.parquet (trajectoires complètes, pour repérer le genou de chaque cellule).

Sorties (dans ce dossier) : figures/*.png, tables/*.tex, chiffres.json, cellules.csv

Principe : la MAE du serveur moyenne les couples d'une cellule, puis les cellules.
Chaque couple reçoit donc le poids w = 1 / (nombre de cellules x nombre de couples de
sa cellule), avec somme des w = 1. Pour une découpe en classes :
    part(classe)          = somme des w de la classe        (poids dans la métrique)
    MAE(classe)           = somme des w |erreur| / part      (erreur typique)
    contribution(classe)  = somme des w |erreur|             (les contributions s'additionnent
                                                              et donnent la MAE macro)
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ICI = Path(__file__).resolve().parent
GB = ICI.parent
RACINE = GB.parent
FIG, TAB = ICI / "figures", ICI / "tables"

DOMAINES = {"domain_b346a28175ee4f3c": "A", "domain_e3047dfb4ba7ddb3": "B",
            "domain_d18bae7879e18ee9": "C"}
COUL = {"A": "#B4462E", "B": "#2E6FB4", "C": "#5B8C3A"}
COUL_BAIN = {0: "#2E6FB4", 10: "#7FB3D5", 25: "#E08E2B", 40: "#B4462E"}
ENCRE, GRIS, MODELE = "#23252B", "#8C857A", "#B4462E"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRIS, "axes.labelcolor": ENCRE,
                     "xtick.color": ENCRE, "ytick.color": ENCRE, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#E6E2DC",
                     "grid.linewidth": 0.5, "legend.frameon": False})
CHIFFRES = {}


# ----------------------------------------------------------------------------
# Outils
# ----------------------------------------------------------------------------
def fr(x, nd=2):
    """Nombre au format français (virgule décimale)."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def pct(x, nd=0):
    return fr(100 * x, nd) + " %"


def charger_oof(fichier):
    d = pd.read_parquet(fichier)
    d["dom"] = d["domaine"].map(DOMAINES)
    n_cell = d["cellule"].nunique()
    d["w"] = d["poids"] / n_cell                     # somme des w = 1
    for m in ("final", "principal", "seul", "ref", "lin"):
        d[f"err_{m}"] = d[f"pred_{m}"] - d["s_t"]     # > 0 : prédiction trop optimiste
        d[f"ae_{m}"] = d[f"err_{m}"].abs() * d["w"]
    d["se_final"] = d["err_final"] * d["w"]
    return d


def decouper(d, cle):
    """Part, MAE, contribution et biais par classe (voir l'en-tête du fichier)."""
    g = d.groupby(cle, observed=True)
    r = pd.DataFrame({"part": g["w"].sum()})
    for m in ("final", "ref"):
        r[f"contrib_{m}"] = g[f"ae_{m}"].sum()
        r[f"mae_{m}"] = r[f"contrib_{m}"] / r["part"]
    r["biais"] = g["se_final"].sum() / r["part"]
    r["n_cellules"] = g["cellule"].nunique()
    r["n_couples"] = g.size()
    return r


def mae_cellules(d, m="final"):
    """MAE de chaque cellule (la somme des w d'une cellule vaut 1 / nombre de cellules)."""
    g = d.groupby("cellule")
    return g[f"ae_{m}"].sum() / g["w"].sum()


def restreindre(d, masque):
    """Sous-ensemble de couples, poids renormalisés pour que leur somme vaille 1."""
    x = d[masque].copy()
    k = 1.0 / x["w"].sum()
    for c in [c for c in x.columns if c.startswith("ae_")] + ["w", "se_final"]:
        x[c] = x[c] * k
    return x


def cles_texte(o):
    """Clés de dictionnaire en texte (JSON n'accepte pas les entiers numpy)."""
    if isinstance(o, dict):
        return {str(k): cles_texte(v) for k, v in o.items()}
    return o


def quantile_pondere(x, w, q):
    o = np.argsort(np.asarray(x))
    x, c = np.asarray(x)[o], np.cumsum(np.asarray(w)[o])
    return float(x[min(np.searchsorted(c / c[-1], q), len(x) - 1)])


def en_latex(texte):
    """Caractères spéciaux pour LuaLaTeX (EB Garamond n'a ni flèche ni signe ≥)."""
    texte = re.sub(r"(\d)-(\d)", "\\1–\\2", str(texte))
    for a, b in (("%", "\\%"), (" \\%", "~\\%"), ("→", "$\\to$"), ("≥", "$\\geq$"),
                 ("−", "$-$"), ("<", "$<$")):
        texte = texte.replace(a, b)
    return texte


def table_tex(nom, entetes, lignes, format_col):
    """Écrit un tableau booktabs (fragment à inclure avec \\input)."""
    TAB.mkdir(exist_ok=True)
    lignes = [[en_latex(c) for c in l] for l in lignes]
    entetes = [en_latex(c) for c in entetes]
    corps = [" & ".join(l) + r" \\" for l in lignes]
    texte = ("\\begin{tabular}{" + format_col + "}\n\\toprule\n" + " & ".join(entetes)
             + r" \\" + "\n\\midrule\n" + "\n".join(corps) + "\n\\bottomrule\n\\end{tabular}\n")
    (TAB / f"{nom}.tex").write_text(texte, encoding="utf-8")


def lignes_decoupe(r, etiquettes=None):
    lignes = []
    for k, x in r.iterrows():
        lab = etiquettes.get(k, str(k)) if etiquettes else str(k)
        lignes.append([lab, pct(x["part"]), fr(x["mae_final"]), fr(x["mae_ref"]),
                       fr(x["biais"]), pct(x["contrib_final"] / r["contrib_final"].sum())])
    return lignes


ENTETES = ["classe", "part du poids", "MAE modèle", "MAE réf.", "biais", "part de l'erreur"]
FORMAT = "l r r r r r"


def figure_part_mae(r, etiquettes, titre_x, fichier, par_domaine=None):
    """Deux panneaux : MAE par classe (modèle, référence), puis part du poids et de l'erreur."""
    x = np.arange(len(r))
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.1))
    ax[0].plot(x, r["mae_ref"], "o--", color=GRIS, lw=1, ms=3.5, label="référence en racine")
    ax[0].plot(x, r["mae_final"], "o-", color=MODELE, lw=1.6, ms=4, label="modèle final")
    if par_domaine is not None:
        for dom, rr in par_domaine.items():
            if dom == "A":
                continue
            ax[0].plot(np.arange(len(rr)), rr["mae_final"].reindex(r.index), "o:", lw=1, ms=3,
                       color=COUL[dom], label=f"modèle, domaine {dom}")
    ax[0].set_ylabel("MAE (points de SoH)")
    ax[0].legend(fontsize=7.5)
    part_err = r["contrib_final"] / r["contrib_final"].sum()
    ax[1].bar(x - 0.2, 100 * r["part"], width=0.4, color="#D9D4CC", label="part du poids")
    ax[1].bar(x + 0.2, 100 * part_err, width=0.4, color=MODELE, label="part de l'erreur")
    ax[1].set_ylabel("%")
    ax[1].legend(fontsize=7.5)
    for a in ax:
        a.set_xticks(x, [etiquettes.get(k, str(k)) for k in r.index], fontsize=7.5,
                     rotation=0 if len(r) <= 7 else 30)
        a.set_xlabel(titre_x)
    fig.tight_layout()
    fig.savefig(FIG / fichier, dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Genou de chaque cellule (sur la trajectoire complète : analyse a posteriori)
# ----------------------------------------------------------------------------
def genoux(train):
    """Ajustement « charnière » SoH = a - b1 e - b2 max(0, e - e_k) sur toute la série
    soh_pct (la grandeur prédite), sans les 10 premiers % de l'EFC (chute rapide du début
    de vie) ; e_k parmi 40 quantiles de l'EFC. Genou retenu si la pente après e_k vaut au
    moins 1,5 fois la pente avant et la dépasse d'au moins 0,005 point/EFC."""
    res = {}
    for cell, c in train.groupby("cell_id"):
        e, s = c["EFC"].to_numpy(float), c["soh_pct"].to_numpy(float)
        garde = e >= 0.1 * e.max()
        e, s = e[garde][::2], s[garde][::2]
        res[cell] = (np.nan, np.nan, np.nan, np.nan)
        if len(e) < 20:
            continue
        meilleur = None
        for ek in np.quantile(e, np.linspace(0.05, 0.95, 40)):
            A = np.c_[np.ones_like(e), e, np.maximum(0.0, e - ek)]
            coef = np.linalg.lstsq(A, s, rcond=None)[0]
            sse = float(np.sum((A @ coef - s) ** 2))
            if meilleur is None or sse < meilleur[0]:
                meilleur = (sse, ek, coef)
        _, ek, (a, b1, b2) = meilleur
        avant, apres = -b1, -(b1 + b2)
        if apres > 1.5 * max(avant, 1e-4) and apres - avant > 0.005:
            res[cell] = (ek, a + b1 * ek, avant, apres)
    return pd.DataFrame(res, index=["efc_genou", "soh_genou", "pente_avant_genou",
                                    "pente_apres_genou"]).T


def pentes_queue(train, cellules):
    """Pente de perte après le dernier CU / pente entre les deux derniers CU (médiane)."""
    ratios = []
    for cell in cellules:
        c = train[train["cell_id"] == cell]
        cu = c[["EFC_last_cu", "soh_last_cu"]].drop_duplicates("EFC_last_cu").tail(2).to_numpy()
        if len(cu) < 2:
            continue
        avant = (cu[0, 1] - cu[1, 1]) / (cu[1, 0] - cu[0, 0])
        i = (c["EFC"] - cu[1, 0]).abs().idxmin()
        apres = (c.loc[i, "soh_pct"] - c["soh_pct"].iloc[-1]) / (c["EFC"].iloc[-1] - c.loc[i, "EFC"])
        if avant > 0 and np.isfinite(apres):
            ratios.append(apres / avant)
    return float(np.median(ratios))


def phase(d):
    """Position de l'origine (dernier CU connu, e*) et de la cible par rapport au genou."""
    eg = d["efc_genou"]
    p = np.where(eg.isna(), "pas de genou",
                 np.where(d["e_t"] < eg, "avant → avant",
                          np.where(d["e_star"] < eg, "avant → après", "après → après")))
    return pd.Categorical(p, ["avant → avant", "avant → après", "après → après", "pas de genou"])


# ----------------------------------------------------------------------------
# Analyse
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof-cellule", default=str(GB / "cache" / "oof_cellule.parquet"))
    ap.add_argument("--oof-condition", default=str(GB / "cache" / "oof_condition.parquet"))
    args = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    TAB.mkdir(exist_ok=True)

    train = pd.read_parquet(RACINE / "train.parquet").sort_values(["cell_id", "point_index"])
    fin = train.groupby("cell_id").agg(efc_fin=("EFC", "max"), soh_fin=("soh_pct", "last"),
                                       n_lignes=("EFC", "size"),
                                       efc_dernier_cu=("EFC_last_cu", "max"))
    gen = genoux(train)
    cond = pd.read_csv(RACINE / "physique_batteries" / "conditions_domaine_A.csv")
    cond = cond.set_index("cell_id")[["famille", "bain_C", "charge", "decharge", "fenetre_soc",
                                      "condition"]]
    info = fin.join(gen).join(cond)
    info["bain_C"] = info["bain_C"].astype("Int64")

    d = charger_oof(args.oof_cellule)
    d = d.join(info, on="cellule")
    d["phase"] = phase(d)

    # ------------------------------------------------------------------ global
    n_cell = d["cellule"].nunique()
    glob = {m: float(d[f"ae_{m}"].sum()) for m in ("final", "principal", "ref", "lin")}
    CHIFFRES["global"] = {**{f"mae_{k}": v for k, v in glob.items()}, "n_cellules": int(n_cell),
                          "n_couples": int(len(d)), "biais": float(d["se_final"].sum())}
    lignes = []
    for dom in ("A", "B", "C"):
        x = d[d["dom"] == dom]
        n = x["cellule"].nunique()
        mf = mae_cellules(x).mean()
        mr = mae_cellules(x, "ref").mean()
        part = x["w"].sum()
        contrib = x["ae_final"].sum()
        biais = x["se_final"].sum() / part
        CHIFFRES[f"domaine_{dom}"] = dict(n=int(n), mae=float(mf), mae_ref=float(mr),
                                          part=float(part), contrib=float(contrib),
                                          biais=float(biais))
        lignes.append([dom, str(n), pct(part), fr(mf), fr(mr), fr(biais),
                       pct(contrib / glob["final"])])
    lignes.append(["toutes", str(n_cell), "100 %", fr(glob["final"]), fr(glob["ref"]),
                   fr(CHIFFRES["global"]["biais"]), "100 %"])
    table_tex("t_domaines", ["domaine", "cellules", "part du poids", "MAE modèle", "MAE réf.",
                             "biais", "part de l'erreur"], lignes, "l r r r r r r")

    # ------------------------------------------------------------------ cellules
    cel = pd.DataFrame({"mae": mae_cellules(d), "mae_ref": mae_cellules(d, "ref")})
    cel["biais"] = d.groupby("cellule")["se_final"].sum() * n_cell
    cel["n_origines"] = d.groupby("cellule")["I"].nunique()
    cel["part_seul"] = (d["w"] * d["seul_utilise"]).groupby(d["cellule"]).sum() * n_cell
    cel["jum_n"] = d.groupby("cellule")["jum_n"].median()
    cel["dom"] = d.groupby("cellule")["dom"].first()
    cel = cel.join(info)
    cel.sort_values("mae", ascending=False).to_csv(ICI / "cellules.csv")
    q = cel["mae"].quantile([0.1, 0.25, 0.5, 0.75, 0.9])
    pires = cel.sort_values("mae", ascending=False)
    CHIFFRES["cellules"] = dict(
        quantiles={str(k): float(v) for k, v in q.items()},
        part_erreur_10_pires=float(pires["mae"].head(10).sum() / cel["mae"].sum()),
        part_erreur_20_pct_pires=float(pires["mae"].head(round(0.2 * n_cell)).sum()
                                       / cel["mae"].sum()),
        correlation_log_efc_fin=float(np.corrcoef(np.log(cel["efc_fin"]), cel["mae"])[0, 1]),
        mae_cellules_courtes=float(cel.loc[cel["efc_fin"] < 300, "mae"].mean()),
        n_cellules_courtes=int((cel["efc_fin"] < 300).sum()),
        mae_cellules_longues=float(cel.loc[cel["efc_fin"] >= 300, "mae"].mean()),
        # |biais| / MAE proche de 1 : l'erreur de la cellule est surtout systématique
        biais_sur_mae_median=float((cel["biais"].abs() / cel["mae"]).median()),
        part_cellules_trop_optimistes=float((cel["biais"] > 0).mean()),
    )
    lignes = []
    for cell, x in pires.head(15).iterrows():
        nom = nom_condition(x)
        lignes.append([cell[5:13], x["dom"], nom, fr(x["efc_fin"], 0), fr(x["soh_fin"], 1),
                       fr(x["mae"]), fr(x["mae_ref"]), fr(x["biais"])])
    table_tex("t_pires", ["cellule", "dom.", "condition", "EFC fin", "SoH fin", "MAE", "MAE réf.",
                          "biais"], lignes, "l l l r r r r r")

    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.2))
    for k, dom in enumerate(("A", "B", "C")):
        v = cel.loc[cel["dom"] == dom, "mae"].sort_values()
        ax[0].scatter(v, np.full(len(v), k) + np.random.default_rng(k).uniform(-0.18, 0.18, len(v)),
                      s=12, color=COUL[dom], alpha=0.8, linewidths=0)
        ax[0].plot([v.median()] * 2, [k - 0.3, k + 0.3], color=ENCRE, lw=1.2)
    ax[0].set_yticks([0, 1, 2], ["A (3,0 Ah)", "B (2,5 Ah)", "C (5,0 Ah)"])
    ax[0].set_xlabel("MAE de la cellule (points de SoH)")
    ax[0].set_title("une cellule = un point ; trait = médiane", fontsize=8)
    for dom in ("A", "B", "C"):
        x = cel[cel["dom"] == dom]
        ax[1].scatter(x["efc_fin"], x["mae"], s=12, color=COUL[dom], alpha=0.8, linewidths=0,
                      label=f"domaine {dom}")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("EFC en fin de série (durée de vie observée)")
    ax[1].set_ylabel("MAE de la cellule")
    ax[1].legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "cellules.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------ horizon
    bornes_h = [0, 25, 50, 100, 200, 400, 800, np.inf]
    noms_h = ["< 25", "25-50", "50-100", "100-200", "200-400", "400-800", "≥ 800"]
    d["classe_h"] = pd.cut(d["h_origine"], bornes_h, right=False, labels=noms_h)
    r = decouper(d, "classe_h")
    par_dom = {dom: decouper(d[d["dom"] == dom], "classe_h") for dom in ("A", "B", "C")}
    figure_part_mae(r, {}, "horizon (EFC entre l'origine et la cible)", "horizon.png", par_dom)
    table_tex("t_horizon", ENTETES, lignes_decoupe(r), FORMAT)
    CHIFFRES["horizon"] = r.round(4).to_dict(orient="index")
    CHIFFRES["horizon_mediane"] = float(np.average(d["h_origine"], weights=d["w"]))
    longs = d["h_origine"] >= 200
    CHIFFRES["horizon_long"] = dict(part=float(d.loc[longs, "w"].sum()),
                                    contrib=float(d.loc[longs, "ae_final"].sum() / glob["final"]))

    # ------------------------------------------------------------------ nombre de CU
    bornes_cu = [0, 1, 2, 3, 5, 9, 14, 19, np.inf]
    noms_cu = ["1", "2", "3", "4-5", "6-9", "10-14", "15-19", "≥ 20"]
    d["classe_cu"] = pd.cut(d["n_cu"], bornes_cu, right=True, labels=noms_cu)
    r = decouper(d, "classe_cu")
    figure_part_mae(r, {}, "nombre de check-ups connus à l'origine", "nombre_cu.png")
    table_tex("t_nombre_cu", ENTETES, lignes_decoupe(r), FORMAT)
    CHIFFRES["nombre_cu"] = r.round(4).to_dict(orient="index")

    # ------------------------------------------------------------------ ancienneté du CU
    bornes_a = [-np.inf, 10, 25, 50, 100, np.inf]
    noms_a = ["< 10", "10-25", "25-50", "50-100", "≥ 100"]
    d["classe_anc"] = pd.cut(d["anciennete_cu"], bornes_a, right=False, labels=noms_a)
    r = decouper(d, "classe_anc")
    table_tex("t_anciennete", ENTETES, lignes_decoupe(r), FORMAT)
    CHIFFRES["anciennete_cu"] = r.round(4).to_dict(orient="index")

    # ------------------------------------------------------------------ carte CU x horizon
    carte = d.groupby(["classe_cu", "classe_h"], observed=False)
    part = carte["w"].sum().unstack()
    contrib = carte["ae_final"].sum().unstack()
    mae = contrib / part
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.4))
    for a, M, titre, cmap in ((ax[0], mae, "MAE du modèle (points)", "Reds"),
                              (ax[1], 100 * contrib / glob["final"], "part de l'erreur totale (%)",
                               "Reds")):
        im = a.imshow(M.to_numpy(float), cmap=cmap, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.iloc[i, j]
                if np.isfinite(v):
                    a.text(j, i, fr(v, 1), ha="center", va="center", fontsize=6.5,
                           color="white" if v > np.nanmax(M.to_numpy(float)) * 0.6 else ENCRE)
        a.set_xticks(range(M.shape[1]), M.columns, fontsize=7, rotation=30)
        a.set_yticks(range(M.shape[0]), M.index, fontsize=7)
        a.set_xlabel("horizon (EFC)")
        a.set_ylabel("check-ups connus")
        a.set_title(titre, fontsize=8)
        a.grid(False)
    fig.tight_layout()
    fig.savefig(FIG / "carte_cu_horizon.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------ niveau de SoH
    bornes_s = [0, 60, 70, 75, 80, 85, 90, 95, 101]
    noms_s = ["< 60", "60-70", "70-75", "75-80", "80-85", "85-90", "90-95", "≥ 95"]
    d["classe_s_origine"] = pd.cut(d["s_star"], bornes_s, right=False, labels=noms_s)
    d["classe_s_cible"] = pd.cut(d["s_t"], bornes_s, right=False, labels=noms_s)
    r_o = decouper(d, "classe_s_origine").iloc[::-1]
    r_c = decouper(d, "classe_s_cible").iloc[::-1]
    table_tex("t_soh_origine", ENTETES, lignes_decoupe(r_o), FORMAT)
    table_tex("t_soh_cible", ENTETES, lignes_decoupe(r_c), FORMAT)
    CHIFFRES["soh_origine"] = r_o.round(4).to_dict(orient="index")
    CHIFFRES["soh_cible"] = r_c.round(4).to_dict(orient="index")
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.1), sharey=True)
    for a, rr, titre in ((ax[0], r_o, "SoH au dernier check-up connu (origine)"),
                         (ax[1], r_c, "SoH vrai à la cible")):
        x = np.arange(len(rr))
        a.axvspan(x[list(rr.index).index("80-85")] - 0.5, x[list(rr.index).index("70-75")] + 0.5,
                  color="#F3D9D2", alpha=0.6, lw=0,
                  label="SoH des genoux (moitié centrale, 70-85 %)")
        a.plot(x, rr["mae_ref"], "o--", color=GRIS, lw=1, ms=3.5, label="référence en racine")
        a.plot(x, rr["mae_final"], "o-", color=MODELE, lw=1.6, ms=4, label="modèle final")
        a.bar(x, rr["biais"], width=0.5, color="#7FB3D5", alpha=0.8, label="biais du modèle")
        a.axhline(0, color=GRIS, lw=0.6)
        a.set_xticks(x, rr.index, fontsize=7.5)
        a.set_xlabel(titre)
    ax[0].set_ylabel("points de SoH")
    ax[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "niveau_soh.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------------------------ genou
    avec = cel["efc_genou"].notna()
    CHIFFRES["genou"] = dict(
        cellules_avec_genou=int(avec.sum()), cellules=int(len(cel)),
        par_domaine={dom: [int((avec & (cel["dom"] == dom)).sum()), int((cel["dom"] == dom).sum())]
                     for dom in ("A", "B", "C")},
        soh_genou_mediane=float(cel.loc[avec, "soh_genou"].median()),
        soh_genou_q25=float(cel.loc[avec, "soh_genou"].quantile(0.25)),
        soh_genou_q75=float(cel.loc[avec, "soh_genou"].quantile(0.75)),
        efc_genou_sur_fin=float((cel.loc[avec, "efc_genou"] / cel.loc[avec, "efc_fin"]).median()),
    )
    r = decouper(d, "phase")
    table_tex("t_genou", ENTETES, lignes_decoupe(r), FORMAT)
    CHIFFRES["phase"] = r.round(4).to_dict(orient="index")
    # biais selon l'horizon, pour les origines avant le genou et les cibles après
    traverse = d[d["phase"] == "avant → après"]
    rb = decouper(traverse, "classe_h")
    CHIFFRES["traversee_par_horizon"] = rb.round(4).to_dict(orient="index")
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.1))
    x = np.arange(len(r))
    ax[0].bar(x - 0.2, r["mae_ref"], width=0.4, color="#D9D4CC", label="référence en racine")
    ax[0].bar(x + 0.2, r["mae_final"], width=0.4, color=MODELE, label="modèle final")
    for i, (k, v) in enumerate(r.iterrows()):
        ax[0].text(i + 0.2, v["mae_final"] + 0.1, f"{100 * v['part']:.0f} %\ndu poids",
                   ha="center", va="bottom", fontsize=6.5, color=ENCRE)
    ax[0].set_xticks(x, [str(k) for k in r.index], fontsize=7.5)
    ax[0].set_ylabel("MAE (points de SoH)")
    ax[0].set_title("origine → cible, par rapport au genou de la cellule", fontsize=8)
    ax[0].legend(fontsize=7.5)
    ax[0].set_ylim(0, max(r["mae_ref"].max(), r["mae_final"].max()) * 1.3)
    for ph, coul in (("avant → avant", "#7FB3D5"), ("avant → après", MODELE),
                     ("après → après", "#E08E2B")):
        rr = decouper(d[d["phase"] == ph], "classe_h")
        ax[1].plot(np.arange(len(rr)), rr["biais"], "o-", color=coul, lw=1.4, ms=3.5, label=ph)
    ax[1].axhline(0, color=GRIS, lw=0.8)
    ax[1].set_xticks(range(len(noms_h)), noms_h, fontsize=7, rotation=30)
    ax[1].set_xlabel("horizon (EFC)")
    ax[1].set_ylabel("biais (prédit − vrai)")
    ax[1].set_title("biais > 0 : le modèle prévoit un SoH trop haut", fontsize=8)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "genou.png", dpi=200)
    plt.close(fig)
    CHIFFRES["phase_par_domaine"] = {
        dom: decouper(d[d["dom"] == dom], "phase").round(4).to_dict(orient="index")
        for dom in ("A", "B", "C")}
    # médiane et quantiles de l'erreur signée par phase (la perte L1 vise la médiane)
    CHIFFRES["phase_quantiles"] = {
        str(ph): {f"q{int(100 * q)}": quantile_pondere(x["err_final"], x["w"], q)
                  for q in (0.1, 0.5, 0.9)}
        for ph, x in d.groupby("phase", observed=True)}
    CHIFFRES["erreur_quantiles"] = {f"q{int(100 * q)}": quantile_pondere(d["err_final"], d["w"], q)
                                    for q in (0.1, 0.5, 0.9)}
    # concentration : quelle part de l'erreur vient des grosses erreurs ?
    CHIFFRES["concentration"] = {
        f"plus_de_{t}": dict(part_poids=float(d.loc[d["err_final"].abs() > t, "w"].sum()),
                             part_erreur=float(d.loc[d["err_final"].abs() > t, "ae_final"].sum()
                                               / glob["final"]))
        for t in (2, 5, 10)}
    # croisement phase x nombre de CU : part de l'erreur totale (%)
    g = d.groupby(["classe_cu", "phase"], observed=False)
    croise = (100 * g["ae_final"].sum() / glob["final"]).unstack()
    CHIFFRES["phase_x_cu_part_erreur"] = croise.round(2).to_dict(orient="index")
    lignes = [[str(k)] + [fr(v, 1) for v in x] for k, x in croise.iterrows()]
    lignes.append(["total"] + [fr(v, 1) for v in croise.sum()])
    table_tex("t_phase_cu", ["CU connus"] + [str(c) for c in croise.columns], lignes,
              "l r r r r")

    # le genou d'une cellule ressemble-t-il à celui de ses jumelles ?
    ga = cel[(cel["dom"] == "A") & cel["efc_genou"].notna()].copy()
    ga["log_efc_genou"] = np.log(ga["efc_genou"])
    plusieurs = ga.groupby("condition").filter(lambda x: len(x) >= 2)
    intra = plusieurs.groupby("condition")[["soh_genou", "log_efc_genou"]].std(ddof=1)
    CHIFFRES["genou_jumelles"] = dict(
        conditions=int(intra.shape[0]), cellules=int(len(plusieurs)),
        ecart_type_soh_total=float(ga["soh_genou"].std()),
        ecart_type_soh_intra=float(np.sqrt((intra["soh_genou"] ** 2).mean())),
        ecart_type_log_efc_total=float(ga["log_efc_genou"].std()),
        ecart_type_log_efc_intra=float(np.sqrt((intra["log_efc_genou"] ** 2).mean())))
    # conditions où une jumelle a un genou et l'autre non
    cond_a = cel[cel["dom"] == "A"].groupby("condition")["efc_genou"]
    mixte = cond_a.apply(lambda s: 0 < s.notna().sum() < len(s)) & (cond_a.size() >= 2)
    CHIFFRES["genou_jumelles"]["conditions_mixtes"] = int(mixte.sum())
    CHIFFRES["genou_jumelles"]["conditions_a_plusieurs_cellules"] = int((cond_a.size() >= 2).sum())

    # ------------------------------------------------------------------ queue de série
    # cibles situées après le dernier check-up de la cellule : la SoH y est extrapolée
    # vers la mesure de fin d'essai et chute souvent plus vite qu'avant
    d["segment"] = pd.Categorical(
        np.where(d["e_t"] > d["efc_dernier_cu"] + 1, "cible après le dernier CU",
                 "cible avant le dernier CU"),
        ["cible avant le dernier CU", "cible après le dernier CU"])
    r = decouper(d, "segment")
    table_tex("t_queue", ENTETES, lignes_decoupe(r), FORMAT)
    CHIFFRES["queue"] = r.round(4).to_dict(orient="index")
    CHIFFRES["queue_par_domaine"] = {
        dom: decouper(d[d["dom"] == dom], "segment").round(4).to_dict(orient="index")
        for dom in ("A", "B", "C")}
    q = cel[cel["efc_fin"] > cel["efc_dernier_cu"] + 1]
    CHIFFRES["queue_cellules"] = {dom: int((q["dom"] == dom).sum()) for dom in ("A", "B", "C")}
    CHIFFRES["queue_pente_ratio_A_mediane"] = pentes_queue(train, q.index[q["dom"] == "A"])

    # ------------------------------------------------------------------ exemples
    exemples(d, cel, train)

    # ------------------------------------------------------------------ jumelles et aiguillage
    A = restreindre(d, d["dom"] == "A")      # parts relatives au domaine A
    A["classe_jum"] = pd.cut(A["jum_n"], [-0.5, 0.5, 1.5, 2.5, np.inf], labels=["0", "1", "2", "≥ 3"])
    r = decouper(A, "classe_jum")
    table_tex("t_jumelles", ENTETES, lignes_decoupe(r), FORMAT)
    CHIFFRES["jumelles"] = r.round(4).to_dict(orient="index")
    r = decouper(A, "seul_utilise")
    CHIFFRES["aiguillage"] = r.round(4).to_dict(orient="index")
    # condition reconnue à l'origine différente de celle de toute la série (premières origines)
    cle_fin = A.sort_values("I").groupby("cellule")["cle_origine"].last()
    autre = (A["cle_origine"] != "") & (A["cle_origine"] != A["cellule"].map(cle_fin))
    x = A[autre]
    CHIFFRES["cle_differente"] = dict(
        part_A=float(x["w"].sum()), mae=float(x["ae_final"].sum() / x["w"].sum()),
        mae_seul=float(x["ae_seul"].sum() / x["w"].sum()),
        part_erreur_A=float(x["ae_final"].sum() / A["ae_final"].sum()),
        efc_origine_mediane=float(x["efc_origine"].median()),
        part_n_normales_0_1=float(x.loc[x["n_normales"] <= 1, "w"].sum() / x["w"].sum()))
    CHIFFRES["aiguillage_principal_sur_seul"] = float(
        A.loc[A["seul_utilise"], "ae_principal"].sum() / A.loc[A["seul_utilise"], "w"].sum())

    # ------------------------------------------------------------------ conditions (domaine A)
    for cle, nom in (("famille", "famille"), ("bain_C", "bain"), ("charge", "charge"),
                     ("fenetre_soc", "fenetre")):
        r = decouper(A, cle)
        CHIFFRES[f"A_par_{nom}"] = r.round(4).to_dict(orient="index")
        table_tex(f"t_A_{nom}", ENTETES, lignes_decoupe(r), FORMAT)
    matrice_conditions(A, "conditions_cellule.png",
                       "MAE par condition, découpe par cellule (condition vue à l'entraînement)")

    # ------------------------------------------------------------------ découpe par condition
    if Path(args.oof_condition).exists():
        dc = charger_oof(args.oof_condition).join(info, on="cellule")
        Ac = restreindre(dc, dc["dom"] == "A")
        mc = mae_cellules(Ac)
        CHIFFRES["condition_split"] = dict(
            mae_A=float(mc.mean()), mae_A_ref=float(mae_cellules(Ac, "ref").mean()),
            mae_A_principal=float(mae_cellules(Ac, "principal").mean()),
            part_seul=float(Ac.loc[Ac["seul_utilise"], "w"].sum()))
        lignes = []
        for cle in ("famille", "bain_C", "charge"):
            r = decouper(Ac, cle)
            CHIFFRES[f"condition_split_par_{cle}"] = r.round(4).to_dict(orient="index")
            for k, x in r.iterrows():
                lignes.append([{"famille": "famille", "bain_C": "bain (°C)",
                                "charge": "charge"}[cle], str(k), str(int(x["n_cellules"])),
                               fr(x["mae_final"]), fr(x["mae_ref"]), fr(x["biais"])])
        table_tex("t_condition_split", ["critère", "classe", "cellules", "MAE modèle", "MAE réf.",
                                        "biais"], lignes, "l l r r r r")
        matrice_conditions(Ac, "conditions_absentes.png",
                           "MAE par condition, découpe par condition (condition jamais vue)")
        # cellules A : écart découpe condition - découpe cellule
        ecart = (mc - mae_cellules(A)).dropna()
        CHIFFRES["condition_split"]["ecart_median"] = float(ecart.median())

    (ICI / "chiffres.json").write_text(json.dumps(cles_texte(CHIFFRES), indent=1,
                                                  ensure_ascii=False, default=float),
                                       encoding="utf-8")
    print(json.dumps(CHIFFRES["global"], indent=1))


def nom_condition(x):
    """Condition d'essai lisible : « cyclage 40 °C, +5C/3 −1C, 10-100 % »."""
    if not isinstance(x["famille"], str):
        return f"domaine {x['dom']}"
    fam = {"cyclage": "cyclage", "profil WLTP complet": "WLTP",
           "profil autoroute": "autoroute"}[x["famille"]]
    courant = f"+{x['charge']}" + (f" −{x['decharge']}" if fam == "cyclage" else "")
    return f"{fam} {int(x['bain_C'])} °C, {courant}, {x['fenetre_soc']} %"


def matrice_conditions(A, fichier, titre):
    """Carte des MAE par condition (lignes) et température du bain (colonnes)."""
    A = A.copy()
    A["ligne"] = (A["famille"].str.replace("profil ", "").str.replace(" complet", "")
                  + " +" + A["charge"] + "/−" + A["decharge"].str.replace("WLTP autoroute", "")
                  .str.replace("WLTP", "") + " " + A["fenetre_soc"])
    A["ligne"] = A["ligne"].str.replace("/− ", " ").str.replace("  ", " ")
    g = A.groupby(["ligne", "bain_C"])
    M = (g["ae_final"].sum() / g["w"].sum()).unstack()
    n = g["cellule"].nunique().unstack()
    M = M.reindex(sorted(M.index, key=lambda s: (not s.startswith("cyclage"), s)))
    n = n.reindex(M.index)
    fig, ax = plt.subplots(figsize=(6.4, 0.26 * len(M) + 1.1))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("err", ["#FFFFFF", "#E3A08F",
                                                                       "#B4462E"])
    cmap.set_bad("#F4F2EE")
    im = ax.imshow(M.to_numpy(float), cmap=cmap, aspect="auto", vmin=0, vmax=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iloc[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{fr(v, 1)} ({int(n.iloc[i, j])})", ha="center", va="center",
                        fontsize=6.5, color="white" if v > 5 else ENCRE)
    ax.set_xticks(range(M.shape[1]), [f"{int(c)} °C" for c in M.columns], fontsize=7.5)
    ax.set_yticks(range(M.shape[0]), M.index, fontsize=7)
    ax.set_title(titre + " ; (n) = cellules", fontsize=8)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.6, label="MAE (points)")
    fig.tight_layout()
    fig.savefig(FIG / fichier, dpi=200)
    plt.close(fig)


def exemples(d, cel, train):
    """Trajectoire vraie et prédictions depuis quelques origines, pour 4 cellules typiques."""
    choix = []
    A = cel[cel["dom"] == "A"]
    med = A.iloc[(A["mae"] - A["mae"].median()).abs().argsort()[:1]].index[0]
    choix.append((med, "cellule A typique (MAE médiane)"))
    genou = A[A["efc_genou"].notna() & (A["efc_fin"] > 600)].sort_values("mae").iloc[-3:]
    if len(genou):
        choix.append((genou.index[-1], "cellule A à genou marqué (pire MAE)"))
    courte = A[A["efc_fin"] < 250].sort_values("mae")
    if len(courte):
        choix.append((courte.index[-1], "cellule A à vie courte"))
    c = cel[cel["dom"] == "C"].sort_values("mae")
    if len(c):
        choix.append((c.index[-1], "cellule C (pire MAE)"))
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.6))
    for a, (cell, titre) in zip(axes.ravel(), choix):
        t = train[train["cell_id"] == cell]
        a.plot(t["EFC"], t["soh_pct"], color=ENCRE, lw=1.2, label="SoH vrai")
        x = d[d["cellule"] == cell]
        origines = np.sort(x["I"].unique())
        sel = origines[np.linspace(0, len(origines) - 1, 5).round().astype(int)[:-1]]
        for k, o in enumerate(sel):
            y = x[x["I"] == o].sort_values("e_t")
            coul = matplotlib.colormaps["Oranges"](0.35 + 0.15 * k)
            e0, s0 = y["e_star"].iloc[0], y["s_star"].iloc[0]     # ancrage : dernier CU connu
            a.plot(np.r_[e0, y["e_t"]], np.r_[s0, y["pred_final"]], color=coul, lw=1.1)
            a.plot([e0], [s0], "o", color=coul, ms=3.5)
            a.plot([y["efc_origine"].iloc[0]], [s0], "|", color=coul, ms=7, mew=1.2)
        eg = cel.loc[cell, "efc_genou"]
        if np.isfinite(eg):
            a.axvline(eg, color=GRIS, lw=0.8, ls="--")
            a.text(eg, a.get_ylim()[1], " genou", fontsize=7, color=GRIS, va="top")
        a.set_title(f"{titre} : MAE {fr(cel.loc[cell, 'mae'])}", fontsize=8)
        a.set_xlabel("EFC")
        a.set_ylabel("SoH (%)")
    axes[0, 0].plot([], [], "o-", color=matplotlib.colormaps["Oranges"](0.6), ms=3.5,
                    label="prédictions (point : dernier CU connu ; trait : origine)")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "exemples.png", dpi=200)
    plt.close(fig)
    CHIFFRES["exemples"] = [c for c, _ in choix]


if __name__ == "__main__":
    main()
