"""Prépare les données de l'explorateur de prévisions : explorateur/donnees.js.

Cellules montrées : les 26 cellules mises de côté pour le test de bout en bout
(gradient_boosting/validation_locale/test.parquet).
Modèle : gradient_boosting/essai_local/mlp_test/final_mlp, entraîné SANS ces 26 cellules
(même code que la soumission ; MAE 2,263 avec l'évaluateur officiel).

Pour chaque cellule, on rejoue le protocole du serveur : une origine toutes les 8 lignes,
des cibles toutes les 8 lignes après l'origine. On garde le détail de chaque prévision
(référence physique, correction LightGBM, correction du réseau, voie suivie, jumelles).

Bande de fiabilité : quantiles 10 % et 90 % de l'erreur du mélange en validation croisée
par cellule (prédictions hors bloc), calculés sur les 105 AUTRES cellules, par groupe,
nombre de check-ups connus et horizon. On mesure ensuite sa couverture sur les 26 cellules.

Usage (environnement des scripts du projet) :
    uv run --no-project -p 3.12 --with pandas --with pyarrow --with numpy python explorateur/preparer.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ICI = Path(__file__).resolve().parent
RACINE = ICI.parent
GB = RACINE / "gradient_boosting"
MODELE = GB / "essai_local" / "mlp_test" / "final_mlp"
sys.path.insert(0, str(MODELE))
import submission as sub  # noqa: E402
import variables as var   # noqa: E402

PAS = 8              # protocole du serveur
N_AFFICHE = 28       # cibles gardées pour le tracé, par origine (toutes servent aux scores)
N_JUMELLE = 160      # points gardés par trajectoire de jumelle
CONTROLE = 7         # une origine sur 7 est recalculée avec submission.predict

BORNES_CU = [0, 1, 2, 5, 9, 19, np.inf]
NOMS_CU = ["1", "2", "3-5", "6-9", "10-19", "≥ 20"]
BORNES_H = [-np.inf, 25, 50, 100, 200, 400, 800, np.inf]
NOMS_H = ["< 25", "25-50", "50-100", "100-200", "200-400", "400-800", "≥ 800"]
GROUPES = ["A avec jumelles", "A sans jumelle", "B et C"]
MIN_CELLULES = 10    # en dessous, la case reprend la valeur tous groupes confondus
# centre (moyenne géométrique) de chaque classe d'horizon : la bande est interpolée entre
# ces centres, en log de l'horizon, pour ne pas sauter d'une classe à l'autre
CENTRES_H = [12.5, 35.36, 70.71, 141.42, 282.84, 565.69, 1131.37]


# ----------------------------------------------------------------------------
# Outils
# ----------------------------------------------------------------------------
def c_rate(x):
    if not np.isfinite(x):
        return None
    for v, t in ((1 / 3, "C/3"), (1.0, "1C"), (5 / 3, "5C/3")):
        if abs(x - v) < 1e-3:
            return t
    return f"{x:.2f}C"


def nom_condition(cle):
    """Clé de condition -> texte lisible ; '' si non reconnue (domaines B et C)."""
    if not cle:
        return ""
    bain, cc, cd, bas, haut, prof = (float(x) for x in cle.split("|"))
    fen = f"SoC {bas:.0f}–{haut:.0f} %"
    if prof == 1:
        fam = "profil autoroute" if abs(cc - 5 / 3) < 1e-3 else "profil de conduite complet"
        return f"{bain:.0f} °C · {fam} (charge {c_rate(cc)}) · {fen}"
    return f"{bain:.0f} °C · charge {c_rate(cc)}, décharge {c_rate(cd)} · {fen}"


def indices_affiches(n, k=N_AFFICHE):
    if n <= k:
        return np.arange(n)
    return np.unique(np.round(np.linspace(0, n - 1, k)).astype(int))


def quantile_pondere(x, w, q):
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w) - 0.5 * w
    return np.interp(np.asarray(q) * w.sum(), c, x)


def classe(x, bornes, noms, droite):
    return pd.cut(x, bornes, right=droite, labels=noms).astype(str)


def groupe_couple(capacite, seul):
    capacite = np.asarray(capacite, float)
    return np.where((capacite < 2.75) | (capacite > 4.0), "B et C",
                    np.where(seul, "A sans jumelle", "A avec jumelles"))


# ----------------------------------------------------------------------------
# 1. Prévision détaillée (miroir de submission.predict)
# ----------------------------------------------------------------------------
def predire_detail(model, hist, e_t):
    T = var.tableau(hist)
    L = var.preparer_lignes(T)
    V = var.variables_origine(T, L, len(hist) - 1, model["pente_population"])
    cle = var.cle_condition(V)
    J = sub.JUMEAUX.colonnes(cle, V["s_star"], V["e_star"], e_t)
    X, s_star, chute = var.matrice(V, e_t, J)
    w = model["melange"]
    if cle and J["jum_n"][0] == 0:
        voie, Xu, foret, reseau, ww = 1, var.masquer_jumeaux(X), sub.FORET_SEUL, sub.RESEAU_SEUL, w["sans_jumelle"]
    elif cle:
        voie, Xu, foret, reseau, ww = 0, X, sub.FORET, sub.RESEAU, w["jumelles"]
    else:
        voie, Xu, foret, reseau, ww = 2, X, sub.FORET, sub.RESEAU, w["autres"]
    lgb = foret.predict(Xu)
    mlp = reseau.predict(Xu)
    mix = np.where(np.isfinite(mlp), (1 - ww) * lgb + ww * mlp, lgb)
    soh = var.soh_depuis_sortie(mix, s_star, chute, model["cible"])
    secours = s_star - chute
    soh = np.where(np.isfinite(soh), soh, secours)
    soh = np.where(np.isfinite(soh), soh, s_star)
    final = var.bornes(soh, s_star, e_t, plancher=model["plancher"], monotone=sub.MONOTONE)
    return dict(final=final, ref=s_star - chute, lgb=lgb, mlp=mlp, mix=mix, voie=voie, w=ww,
                cle=cle, jum_n=int(J["jum_n"][0]), V=V)


# ----------------------------------------------------------------------------
# 2. Bande de fiabilité (validation croisée, hors des 26 cellules)
# ----------------------------------------------------------------------------
def table_fiabilite(exclues):
    d = pd.read_parquet(GB / "cache" / "oof_genou_g0_temoin.parquet")
    m = pd.read_parquet(GB / "cache" / "mlp_cellule_g0.parquet")
    n = len(d)
    d = d.merge(m.drop(columns="s_t"), on=["bloc", "cellule", "I", "J"], how="left", validate="1:1")
    assert len(d) == n and d["mlp_principal"].notna().all()
    d = d.sort_values(["cellule", "I", "e_t"], kind="stable").reset_index(drop=True)
    grp = groupe_couple(d["capacite"], d["seul_utilise"].to_numpy(bool))
    w = np.where(grp == "B et C", 0.2, 0.3)
    mlp = np.where(d["seul_utilise"], d["mlp_seul"], d["mlp_principal"])
    brut = (1 - w) * d["pred_final"].to_numpy() + w * mlp
    brut = np.clip(brut, 30.0, d["s_star"].to_numpy() + 0.5)
    # projection isotone par origine, comme la soumission
    pred = brut.copy()
    I = d["cellule"].astype(str).to_numpy() + ":" + d["I"].astype(str).to_numpy()
    debuts = np.flatnonzero(np.r_[True, I[1:] != I[:-1]])
    for a, b in zip(debuts, np.r_[debuts[1:], len(pred)]):
        if b - a > 1:
            pred[a:b] = var.isotone_decroissante(pred[a:b])
    d["err"] = pred - d["s_t"].to_numpy()
    cv = d.assign(ae=d["err"].abs()).groupby("cellule")["ae"].mean().mean()
    print(f"validation par cellule du mélange (131 cellules) : {cv:.3f}")

    d = d[~d["cellule"].isin(exclues)].copy()
    print(f"table de fiabilité : {d['cellule'].nunique()} cellules")
    d["g"] = groupe_couple(d["capacite"], d["seul_utilise"].to_numpy(bool))
    d["cu"] = classe(d["n_cu"], BORNES_CU, NOMS_CU, True)
    d["hc"] = classe(d["h_origine"], BORNES_H, NOMS_H, False)
    d["w"] = d["poids"]

    def stats(x):
        e, ww = x["err"].to_numpy(), x["w"].to_numpy()
        q10, q50, q90 = quantile_pondere(e, ww, [0.1, 0.5, 0.9])
        return [round(float(q10), 2), round(float(q50), 2), round(float(q90), 2),
                round(float(np.average(np.abs(e), weights=ww)), 2), int(x["cellule"].nunique())]

    tout = {(c, h): stats(x) for (c, h), x in d.groupby(["cu", "hc"])}
    par_h = {h: stats(x) for h, x in d.groupby("hc")}
    table = {}
    for g in GROUPES:
        table[g] = []
        for c in NOMS_CU:
            ligne = []
            for h in NOMS_H:
                x = d[(d["g"] == g) & (d["cu"] == c) & (d["hc"] == h)]
                if x["cellule"].nunique() >= MIN_CELLULES:
                    ligne.append(stats(x) + [0])
                elif (c, h) in tout and tout[(c, h)][4] >= MIN_CELLULES:
                    ligne.append(tout[(c, h)] + [1])          # repli : tous groupes
                else:
                    ligne.append(par_h[h] + [2])              # repli : horizon seul
            table[g].append(ligne)
    return table


def chercher_bande(table, groupe, n_cu, h_origine):
    """Quantiles 10 %, 50 %, 90 % et MAE attendus, interpolés en log de l'horizon."""
    c = NOMS_CU.index(classe(np.array([n_cu]), BORNES_CU, NOMS_CU, True)[0])
    ligne = np.array(table[groupe][c], dtype=float)
    x = np.log(np.maximum(np.asarray(h_origine, float), 1.0))
    xs = np.log(CENTRES_H)
    return np.stack([np.interp(x, xs, ligne[:, k]) for k in range(4)], axis=1)


# ----------------------------------------------------------------------------
# 3. Programme
# ----------------------------------------------------------------------------
def main():
    debut = time.time()
    test = pd.read_parquet(GB / "validation_locale" / "test.parquet")
    test = test.sort_values(["cell_id", "point_index"], kind="stable")
    cellules = list(dict.fromkeys(test["cell_id"]))
    table = table_fiabilite(set(cellules))

    model = sub.load_model()
    cles = {}                      # clé de condition -> index
    sortie_cellules = []
    couverture_num = couverture_den = 0.0
    controles = 0
    for cell in cellules:
        g = test[test["cell_id"] == cell].reset_index(drop=True)
        efc = g["EFC"].to_numpy(float)
        soh = g["soh_pct"].to_numpy(float)
        cap = float(np.nanmedian((g["charge_Ah"] + g["discharge_Ah"]) / (2 * g["delta_EFC"])
                                 .where(g["delta_EFC"] > 0.5)))
        dom = "B" if cap < 2.75 else "C" if cap > 4.0 else "A"
        # check-ups : ligne où chacun apparaît
        e_cu, s_cu = g["EFC_last_cu"].to_numpy(float), g["soh_last_cu"].to_numpy(float)
        cu, dernier = [], None
        for i in range(len(g)):
            if np.isfinite(e_cu[i]) and e_cu[i] != dernier:
                dernier = e_cu[i]
                cu.append([i, round(float(e_cu[i]), 2), round(float(s_cu[i]), 3)])
        origines, err_cell, err_ref = [], [], []
        for o in range(0, len(g), PAS):
            cib = np.arange(o + PAS, len(g), PAS)
            cib = cib[efc[cib] > efc[o]]
            if not cib.size:
                continue
            hist = g[var.FEATURES].iloc[:o + 1]
            r = predire_detail(model, hist, efc[cib])
            if len(origines) % CONTROLE == 0:
                attendu = sub.predict(model, hist.copy(), efc[cib])
                assert np.allclose(attendu, r["final"], atol=1e-9), (cell, o)
                controles += 1
            ae = np.abs(r["final"] - soh[cib])
            err_cell.append(ae)
            err_ref.append(np.abs(r["ref"] - soh[cib]))
            V = r["V"]
            groupe = ("B et C" if dom != "A" else
                      "A sans jumelle" if r["voie"] == 1 else "A avec jumelles")
            # B et C n'ont pas de clé : leur voie est « autres domaines »
            bande = chercher_bande(table, groupe, V["n_cu"], efc[cib] - efc[o])
            dedans = (soh[cib] >= r["final"] - bande[:, 2]) & (soh[cib] <= r["final"] - bande[:, 0])
            origines.append(dict(o=o, n=int(cib.size), dedans=float(dedans.mean()), r=r, cib=cib,
                                 mae=float(ae.mean()), mae_ref=float(np.abs(r["ref"] - soh[cib]).mean())))
        mae = float(np.concatenate(err_cell).mean())
        mae_ref = float(np.concatenate(err_ref).mean())
        n_tot = sum(x["n"] for x in origines)
        couv = sum(x["dedans"] * x["n"] for x in origines) / n_tot
        couverture_num += couv
        couverture_den += 1

        O = []
        for x in origines:
            r, V, cib = x["r"], x["r"]["V"], x["cib"]
            k = -1
            if r["cle"]:
                k = cles.setdefault(r["cle"], len(cles))
            sel = indices_affiches(cib.size)
            dg = V["detecteur_genou"]
            O.append([
                x["o"], r["voie"], k, r["jum_n"], int(V["n_cu"]),
                round(float(V["s_star"]), 3), round(float(V["e_star"]), 2), round(float(V["r0"]), 5),
                None if not np.isfinite(dg) else round(float(dg), 3), r["w"],
                round(x["mae"], 3), round(x["mae_ref"], 3), x["n"],
                [int(t) for t in cib[sel]],
                [round(float(v), 2) for v in r["final"][sel]],
                [round(float(v), 2) for v in r["ref"][sel]],
                [round(float(v), 2) for v in r["lgb"][sel]],
                [round(float(v), 2) for v in r["mlp"][sel]],
            ])
        derniere = origines[-1]["r"]
        sortie_cellules.append(dict(
            id=cell, court=cell[-6:], dom=dom, mae=round(mae, 3), mae_ref=round(mae_ref, 3),
            couverture=round(couv, 3), n_lignes=len(g),
            condition=nom_condition(derniere["cle"]),
            groupe=("B et C" if dom != "A" else
                    "A sans jumelle" if derniere["voie"] == 1 else "A avec jumelles"),
            efc=[round(float(v), 2) for v in efc], soh=[round(float(v), 3) for v in soh],
            cu=cu, origines=O))
        print(f"{cell} ({dom}) : {len(O)} origines, MAE {mae:.3f} (référence {mae_ref:.3f}), "
              f"bande {couv:.0%} — {time.time() - debut:.0f} s", flush=True)

    # jumelles : trajectoires du train (cellules d'entraînement du modèle) par clé utilisée
    jumelles = []
    for cle, k in sorted(cles.items(), key=lambda kv: kv[1]):
        liste = []
        for nom, e, s, p in sub.JUMEAUX.par_cle.get(cle, []):
            sel = indices_affiches(len(e), N_JUMELLE)
            liste.append(dict(id=nom[-6:], e=[round(float(v), 2) for v in e[sel]],
                              s=[round(float(v), 3) for v in s[sel]], p=round(float(p), 5)))
        jumelles.append(dict(cle=cle, nom=nom_condition(cle), cellules=liste))

    maes = [c["mae"] for c in sortie_cellules]
    meta = dict(
        mae_macro=round(float(np.mean(maes)), 4),
        mae_ref=round(float(np.mean([c["mae_ref"] for c in sortie_cellules])), 4),
        mae_dom={d: round(float(np.mean([c["mae"] for c in sortie_cellules if c["dom"] == d])), 3)
                 for d in "ABC"},
        n_cellules=len(sortie_cellules),
        n_dom={d: sum(c["dom"] == d for c in sortie_cellules) for d in "ABC"},
        couverture=round(couverture_num / couverture_den, 3),
        noms_cu=NOMS_CU, bornes_cu=[b if np.isfinite(b) else None for b in BORNES_CU],
        noms_h=NOMS_H, bornes_h=[b if np.isfinite(b) else None for b in BORNES_H], centres_h=CENTRES_H,
        groupes=GROUPES, min_cellules=MIN_CELLULES,
        colonnes_origine=["o", "voie", "cle", "jum_n", "n_cu", "s_star", "e_star", "r0",
                          "detecteur_genou", "w", "mae", "mae_ref", "n_cibles", "cibles",
                          "pred", "ref", "lgb", "mlp"],
        pas=PAS, controles=controles,
    )
    donnees = dict(meta=meta, fiabilite=table, jumelles=jumelles, cellules=sortie_cellules)
    texte = json.dumps(donnees, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (ICI / "donnees.js").write_text(
        "/* Généré par explorateur/preparer.py : données du challenge, ne pas diffuser. */\n"
        "window.DONNEES = " + texte + ";\n", encoding="utf-8")
    print(f"MAE macro {meta['mae_macro']} (référence {meta['mae_ref']}), "
          f"couverture moyenne de la bande {meta['couverture']:.1%}, {controles} contrôles, "
          f"{len(texte) / 1e6:.1f} Mo, {time.time() - debut:.0f} s")


if __name__ == "__main__":
    main()
