"""Diagnostics du genou des jumelles : pourquoi les variables de genou n'aident pas.

1. Qualité de l'estimation du genou par les jumelles (couples de validation, domaine A) :
   accord de signe entre « la cible est après le genou des jumelles » et la phase vraie,
   erreur sur l'EFC et le SoH du genou de la cellule.
2. Calendrier : l'avance d'une cellule sur sa jumelle, à SoH égal, prédit-elle l'avance
   de son genou ? (paires de cellules A de même condition, toutes deux avec un genou)
3. Prédicteurs « jumelles seules » sur les couples du train (jumelles hors la cellule) :
   alignement sur le SoH, avec ou sans étirement du calendrier.
4. Biais du modèle actuel (témoin) selon la phase vraie et ce que disent les jumelles.

Entrées : cache/oof_genou_g0_temoin.parquet et cache/oof_genou_g1_tout.parquet (valider.py
--oof, mêmes couples), train.parquet. Sortie : amelioration_genou/diagnostics.json.
Usage (depuis gradient_boosting/) : python amelioration_genou/diagnostics.py

Ce script utilise le code expérimental (variables de genou) : copier d'abord
amelioration_genou/experimental/variables.py dans submission/ (voir experimental/LISEZMOI.md),
puis remettre amelioration_genou/soumission_reference/variables.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ICI = Path(__file__).resolve().parent
GB = ICI.parent
sys.path.insert(0, str(GB))
sys.path.insert(0, str(GB / "analyse_erreurs"))
import analyse_erreurs as ae  # noqa: E402
import paires as pr  # noqa: E402
import variables as var  # noqa: E402

R = {}
FIG = ICI / "figures"
plt = ae.plt


def moyenne(x, w):
    return float(np.average(x, weights=w))


def estimation_genou(d):
    x = d[(d["dom"] == "A") & d["jum_genou_apres"].notna()
          & d["phase"].isin(["avant → avant", "avant → après"])]
    vrai = (x["phase"] == "avant → après").to_numpy()
    dit = (x["jum_genou_apres"] > 0).to_numpy()
    w = x["w"].to_numpy()
    R["phase_par_jumelles"] = {
        "accord": moyenne(dit == vrai, w),
        "vrais_apres_dits_apres": moyenne(dit[vrai], w[vrai]),
        "vrais_avant_dits_apres": moyenne(dit[~vrai], w[~vrai])}
    x = d[(d["dom"] == "A") & d["jum_genou_reste"].notna() & d["efc_genou"].notna()]
    err = np.log((x["e_star"] + x["jum_genou_reste"]) / x["efc_genou"])
    R["efc_genou_estime"] = {"log_ratio_median": float(np.median(err)),
                             "log_ratio_abs_median": float(np.median(np.abs(err)))}
    R["soh_genou_estime_ecart_abs_median"] = float(np.median(np.abs(
        x["s_star"] - x["jum_genou_ecart"] - x["soh_genou"])))


def calendrier(O):
    A = O[O["cle"] != ""]
    traj = {}
    for c, g in A.groupby("cell_id"):
        e, s = g["efc"].to_numpy(), np.minimum.accumulate(g["soh"].to_numpy())
        traj[c] = (g["cle"].iloc[-1], e, s, var.genou_trajectoire(e, s))
    lignes = []
    for c, (cle, e, s, k) in traj.items():
        if k is None:
            continue
        for c2, (cle2, e2, s2, k2) in traj.items():
            if c2 == c or cle2 != cle or k2 is None:
                continue
            r = {"log_genou": np.log(k[0] / k2[0])}
            for niveau in (97, 95, 92, 90, 88, 85):
                if s[-1] < niveau < s[0] and s2[-1] < niveau < s2[0]:
                    ec, ej = np.interp(-niveau, -s, e), np.interp(-niveau, -s2, e2)
                    if 0 < ec < k[0] and 0 < ej < k2[0]:
                        r[niveau] = np.log(ec / ej)
            lignes.append(r)
    d = pd.DataFrame(lignes)
    R["calendrier"] = {"paires": int(len(d)), "ecart_type_log_genou": float(d["log_genou"].std())}
    fig, ax = plt.subplots(1, 2, figsize=(8.8, 3.3), sharey=True)
    for a, niveau in zip(ax, (97, 90)):
        x = d.dropna(subset=[niveau])
        a.scatter(100 * x[niveau], 100 * x["log_genou"], s=12, color=ae.MODELE, alpha=0.7,
                  linewidths=0)
        b = np.polyfit(x[niveau], x["log_genou"], 1)
        xx = np.linspace(x[niveau].min(), x[niveau].max(), 10)
        a.plot(100 * xx, 100 * np.polyval(b, xx), color=ae.ENCRE, lw=1)
        r = np.corrcoef(x[niveau], x["log_genou"])[0, 1]
        a.set_title(f"avance mesurée à SoH {niveau} % (corrélation {ae.fr(r)})", fontsize=8)
        a.set_xlabel("avance de la cellule sur sa jumelle (%, log)")
    ax[0].set_ylabel("avance du genou (%, log)")
    fig.tight_layout()
    fig.savefig(FIG / "calendrier.png", dpi=200)
    plt.close(fig)
    for niveau in (97, 95, 92, 90, 88, 85):
        x = d.dropna(subset=[niveau])
        b = np.polyfit(x[niveau], x["log_genou"], 1)[0]
        R["calendrier"][str(niveau)] = {
            "n": int(len(x)), "correlation": float(np.corrcoef(x[niveau], x["log_genou"])[0, 1]),
            "pente": float(b), "ecart_type_avant": float(x["log_genou"].std()),
            "ecart_type_apres": float((x["log_genou"] - b * x[niveau]).std())}


def jumelles_seules(O, gen):
    cellules = np.sort(O["cell_id"].unique())
    bib = pr.bibliotheque(O, cellules)
    c = pr.Couples(O, cellules, pr.pente_population(O, cellules), 1500,
                   np.random.default_rng(0), bib)
    cles, cid = O["cle"].to_numpy(), O["cell_id"].to_numpy()
    e_star_col = var.COLONNES.index("e_star")
    poids = {"aligne_soh": lambda s: 0.0, "etire": lambda s: 1.0,
             "etire_progressif": lambda s: float(np.clip((97.5 - s) / 6.0, 0, 1)),
             "demi_etire": lambda s: 0.5 * float(np.clip((97.5 - s) / 6.0, 0, 1))}
    P = {k: np.full(len(c), np.nan) for k in poids}
    debuts = np.flatnonzero(np.r_[True, c.I[1:] != c.I[:-1]])
    for a, b in zip(debuts, np.r_[debuts[1:], len(c)]):
        o, s0, e_star = c.I[a], c.s_star[a], c.X[a, e_star_col]
        h = np.maximum(c.e_t[a:b] - e_star, 1.0)
        res = {k: [] for k in poids}
        for _, e, s, p, g in [j for j in bib.par_cle.get(cles[o], ()) if j[0] != cid[o]]:
            if s0 >= s[0] or s0 < s[-1]:
                continue
            e_j = float(np.interp(-s0, -s, e))
            f0 = bib._f(e, s, p, np.array([e_j]))[0]
            for nom, w in poids.items():
                k = (e_j / e_star) ** w(s0) if e_star >= 20 and e_j > 0 else 1.0
                res[nom].append(f0 - bib._f(e, s, p, e_j + k * h))
        for k, v in res.items():
            if v:
                P[k][a:b] = np.median(v, axis=0)
    d = pd.DataFrame({"cellule": c.cellules[c.cellule], "w": c.poids_cellule, "s_t": c.s_t,
                      "s_star": c.s_star, "e_t": c.e_t, "e_star": c.X[:, e_star_col]})
    d = d.join(gen, on="cellule")
    d["phase"] = ae.phase(d)
    ok = np.all([np.isfinite(v) for v in P.values()], axis=0)
    d = d[ok].copy()
    for k in poids:
        d[k] = d["s_star"] - P[k][ok] - d["s_t"]
    d["reference"] = d["s_star"] - c.chute[ok] - d["s_t"]
    cols = list(poids) + ["reference"]

    def tab(x):
        return {k: {"mae": moyenne(x[k].abs(), x["w"]), "biais": moyenne(x[k], x["w"])}
                for k in cols}
    R["jumelles_seules"] = {"couples": int(len(d)), "tous": tab(d)}
    for ph, x in d.groupby("phase", observed=True):
        R["jumelles_seules"][str(ph)] = tab(x)


def biais_temoin(g0, g1):
    g0 = g0.copy()
    for c in ("jum_genou_apres", "jum_chute_soh"):
        g0[c] = g1[c].to_numpy()
    x = g0[(g0["dom"] == "A") & ~g0["seul_utilise"] & g0["jum_genou_apres"].notna()].copy()
    x["dit"] = np.where(x["jum_genou_apres"] > 0, "après", "avant")
    x["err_jum"] = x["s_star"] - x["jum_chute_soh"] - x["s_t"]
    res = {}
    for (ph, dit), t in x.groupby(["phase", "dit"], observed=True):
        res[f"{ph} | jumelles : {dit}"] = {
            "part": float(t["w"].sum()), "mae": moyenne(t["err_final"].abs(), t["w"]),
            "biais": moyenne(t["err_final"], t["w"]),
            "mediane": ae.quantile_pondere(t["err_final"], t["w"], 0.5),
            "biais_jumelles_seules": moyenne(t["err_jum"], t["w"])}
    x["classe"] = pd.cut(x["jum_genou_apres"], [-np.inf, -200, -50, 0, 50, 200, np.inf],
                         labels=["< -200", "-200 à -50", "-50 à 0", "0 à 50", "50 à 200", "> 200"])
    par_classe = {}
    for k, t in x.groupby("classe", observed=True):
        par_classe[str(k)] = {"part": float(t["w"].sum()),
                              "mae": moyenne(t["err_final"].abs(), t["w"]),
                              "biais": moyenne(t["err_final"], t["w"]),
                              "mediane": ae.quantile_pondere(t["err_final"], t["w"], 0.5)}
    R["biais_temoin"] = {"phase_et_jumelles": res, "par_apres_jumelles": par_classe}
    t = pd.DataFrame(par_classe).T
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    xx = np.arange(len(t))
    ax.bar(xx - 0.2, t["biais"], 0.4, color=ae.GRIS, label="biais (moyenne)")
    ax.bar(xx + 0.2, t["mediane"], 0.4, color=ae.MODELE, label="erreur médiane")
    ax.axhline(0, color=ae.ENCRE, lw=0.6)
    ax.set_xticks(xx, t.index, fontsize=7.5)
    ax.set_xlabel("EFC de l'horizon après le genou des jumelles (jum_genou_apres)")
    ax.set_ylabel("erreur signée du modèle actuel")
    ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "biais_jumelles.png", dpi=200)
    plt.close(fig)


def main():
    train = pd.read_parquet(GB.parent / "train.parquet").sort_values(["cell_id", "point_index"])
    gen = ae.genoux(train)
    g0 = ae.charger_oof(GB / "cache" / "oof_genou_g0_temoin.parquet").join(gen, on="cellule")
    g1 = ae.charger_oof(GB / "cache" / "oof_genou_g1_tout.parquet").join(gen, on="cellule")
    if not (g0["I"].to_numpy() == g1["I"].to_numpy()).all():
        raise RuntimeError("couples différents")
    g0["phase"], g1["phase"] = ae.phase(g0), ae.phase(g1)
    estimation_genou(g1)
    biais_temoin(g0, g1)
    O = pr.table_origines(pr.charger())
    calendrier(O)
    jumelles_seules(O, gen)
    (ICI / "diagnostics.json").write_text(json.dumps(R, indent=1, ensure_ascii=False),
                                          encoding="utf-8")
    print(json.dumps(R, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
