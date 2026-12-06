"""Audit de la soumission : entraînement et inférence calculent-ils la même chose ?

1. Cas limites : historique d'une ligne, check-up manquant, colonnes de type objet,
   domaine inconnu, cibles désordonnées ou antérieures au dernier check-up, cellule qui
   cycle très peu (vieillissement calendaire), horizon très long, capteurs manquants.
2. Équivalence : pour des cellules mises de côté, on rejoue le protocole du serveur
   (lignes passées en JSON, historique cumulé, deepcopy du modèle) avec une soumission
   entraînée sans ces cellules, et on compare chaque prédiction à celle du pipeline
   d'entraînement (table des origines, couples, arbres). Elles doivent être identiques.

Le rapport JSON est réécrit après chaque étape (rien n'est perdu si une étape échoue).

Usage (depuis gradient_boosting/) :
    python amelioration_genou/audit.py --soumission essai_local/final \
        --test validation_locale/test.parquet --sortie amelioration_genou/audit.json
"""
import argparse
import copy
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ICI = Path(__file__).resolve().parent
GB = ICI.parent
sys.path.insert(0, str(GB))
import paires as pr  # noqa: E402


def charger_soumission(dossier):
    """Charge submission.py comme le worker du serveur (dossier en tête de sys.path)."""
    dossier = Path(dossier).resolve()
    for nom in ("submission", "variables", "arbres", "reseau"):
        sys.modules.pop(nom, None)
    sys.path.insert(0, str(dossier))
    spec = importlib.util.spec_from_file_location("submission", dossier / "submission.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["submission"] = module
    spec.loader.exec_module(module)
    return module


def rejouer_serveur(sub, modele, groupe, features, pas=8):
    """Prédictions d'une cellule, exactement comme evaluate_future_soh.py."""
    groupe = groupe.sort_values("point_index")
    efc = groupe["EFC"].to_numpy(float)
    lignes = json.loads(groupe[features].to_json(orient="values", double_precision=15))
    m = copy.deepcopy(modele)
    historique, envoye, sortie = None, 0, []
    for origine in range(0, len(groupe), pas):
        cibles = np.arange(origine + pas, len(groupe), pas)
        cibles = cibles[efc[cibles] > efc[origine]]
        if not cibles.size:
            continue
        bloc = pd.DataFrame(lignes[envoye:origine + 1], columns=features)
        historique = bloc if historique is None else pd.concat([historique, bloc],
                                                               ignore_index=True)
        envoye = origine + 1
        p = np.asarray(sub.predict(m, historique.copy(), efc[cibles]), dtype=float)
        sortie.append(pd.DataFrame({"origine": origine, "cible": cibles, "pred": p}))
    return pd.concat(sortie, ignore_index=True)


def predictions_entrainement(sub, O, cellule, pente_pop, bib, melange=None):
    """Mêmes prédictions par le pipeline d'entraînement (Couples + arbres, et réseaux si la
    soumission mélange LightGBM et MLP : `melange` = parts du MLP de modele.json)."""
    var = sub.var
    Oc = O[O["cell_id"] == cellule].reset_index(drop=True)
    c = pr.Couples(Oc, [cellule], pente_pop, None, None, bib)
    if sub.FORET_SEUL is not None and bib is not None:
        jum_n = np.nan_to_num(c.X[:, var.COLONNES.index("jum_n")])
        seul = (Oc["cle"].to_numpy()[c.I] != "") & (jum_n == 0)
    else:
        seul = np.zeros(len(c), bool)
    sortie = sub.FORET.predict(c.X)
    if seul.any():
        sortie[seul] = sub.FORET_SEUL.predict(var.masquer_jumeaux(c.X[seul]))
    if melange:                                            # comme submission.predict
        reconnue = Oc["cle"].to_numpy()[c.I] != ""
        w = np.where(seul, melange["sans_jumelle"],
                     np.where(reconnue, melange["jumelles"], melange["autres"]))
        mlp = sub.RESEAU.predict(c.X)
        if seul.any():
            mlp[seul] = sub.RESEAU_SEUL.predict(var.masquer_jumeaux(c.X[seul]))
        sortie = (1 - w) * sortie + w * mlp
    soh = var.soh_depuis_sortie(sortie, c.s_star, c.chute, "residu")
    soh = var.bornes(soh, c.s_star, c.e_t, plancher=30.0, monotone=False)
    if getattr(sub, "MONOTONE", False) == "isotone":      # comme submission.predict
        soh = pr.isotone_par_origine(c, soh)
    return pd.DataFrame({"origine": Oc["o"].to_numpy()[c.I], "cible": Oc["o"].to_numpy()[c.J],
                         "pred_train": soh, "seul": seul})


def cas_limites(sub, modele, groupe, features):
    """Chaque cas doit renvoyer des prédictions finies, de la bonne taille."""
    base = groupe.sort_values("point_index")[features].reset_index(drop=True)
    e = base["EFC"].to_numpy(float)
    n = len(base)
    k = min(199, n - 1)                 # origine « milieu de vie »
    q = min(39, n - 1)                  # origine « début de vie »
    res = {"lignes_cellule": int(n)}

    def essai(nom, hist, cibles):
        try:
            cibles = np.asarray(cibles, dtype=float)
            p = np.asarray(sub.predict(copy.deepcopy(modele), hist.copy(), cibles), dtype=float)
            ok = p.shape == cibles.shape and bool(np.isfinite(p).all())
            res[nom] = {"ok": bool(ok), "min": float(p.min()) if p.size else None,
                        "max": float(p.max()) if p.size else None,
                        # prédictions non croissantes avec l'EFC cible (projection isotone)
                        "non_croissant": bool(np.all(np.diff(
                            p[np.argsort(cibles, kind="stable")]) <= 1e-12))}
        except Exception as exc:   # noqa: BLE001 : on veut tout voir
            res[nom] = {"ok": False, "erreur": f"{type(exc).__name__}: {exc}",
                        "trace": traceback.format_exc(limit=3)}

    essai("une seule ligne", base.iloc[:1], [e[0] + 5, e[0] + 50, e[0] + 500])
    essai("aucune cible", base.iloc[:50], np.zeros(0))
    h = base.iloc[:q + 1].copy()
    h["soh_last_cu"], h["EFC_last_cu"], h["has_cu"] = np.nan, np.nan, False
    essai("aucun check-up connu", h, [e[q] + 10, e[q] + 100])
    h = base.iloc[:q + 1].astype(object)
    h.loc[:5, "soh_last_cu"] = None
    h.loc[:5, "EFC_last_cu"] = None
    essai("colonnes objet et None", h, [e[q] + 10, e[q] + 100])
    h = base.iloc[:k + 1].copy()
    for c in ("charge_Ah", "discharge_Ah"):
        h[c] = h[c] * 4.0 / 3.0                        # capacité implicite ~4 Ah
    essai("domaine inconnu (4 Ah)", h, [e[k] + 10, e[k] + 300])
    essai("cibles désordonnées", base.iloc[:k + 1], [e[k] + 300, e[k] + 10, e[k] + 100])
    essai("cible avant le dernier CU", base.iloc[:k + 1], [e[k // 2], e[k] + 1e-3])
    essai("horizon très long", base.iloc[:k + 1], [e[k] + 5000, e[k] + 20000])
    h = base.iloc[:k + 1].copy()
    for c in ("age_days", "duration_hours", "max_rest_hours"):
        h[c] = h[c] * 50.0                             # 50 fois moins d'EFC par jour
    h["rest_fraction"] = 0.98
    essai("cellule calendaire simulée", h, [e[k] + 2, e[k] + 20])
    h = base.copy()
    h.loc[n // 2:, "EFC_last_cu"] = np.nan             # check-up qui disparaît
    essai("check-up qui disparaît", h, [e[-1] + 10])
    h = base.iloc[:k + 1].copy()
    h.loc[::3, ["t_min", "t_mean", "i_rms", "soc_std"]] = np.nan   # capteurs manquants
    essai("capteurs manquants", h, [e[k] + 10, e[k] + 100])
    h = base.iloc[:k + 1].copy()
    h = h[list(reversed(features))]                    # colonnes dans un autre ordre
    essai("colonnes dans un autre ordre", h, [e[k] + 10, e[k] + 100])
    h = base.iloc[:k + 1].copy()
    h["has_cu"] = h["has_cu"].astype(bool)
    essai("has_cu booléen", h, [e[k] + 10])
    # temps d'une prédiction sur l'historique complet
    t0 = time.perf_counter()
    for _ in range(5):
        sub.predict(copy.deepcopy(modele), base.copy(), e[-1] + np.arange(1, 200, 8.0))
    res["temps_historique_complet_ms"] = 1000 * (time.perf_counter() - t0) / 5
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soumission", default=str(GB / "essai_local" / "final"))
    ap.add_argument("--test", default=str(GB / "validation_locale" / "test.parquet"))
    ap.add_argument("--cellules", type=int, default=26, help="cellules comparées")
    ap.add_argument("--partie", default="tout", choices=["tout", "limites", "equivalence"])
    ap.add_argument("--sortie", default=str(ICI / "audit.json"))
    args = ap.parse_args()

    sub = charger_soumission(args.soumission)
    modele = sub.load_model()
    meta = json.loads((Path(args.soumission) / "modele.json").read_text(encoding="utf-8"))
    schema = json.loads((GB.parent / "schema.json").read_text(encoding="utf-8-sig"))
    features = schema["features"]
    test = pd.read_parquet(args.test)
    tailles = test.groupby("cell_id").size().sort_values()
    rapport = {"soumission": str(args.soumission), "numpy": np.__version__,
               "pandas": pd.__version__}

    def ecrire():
        Path(args.sortie).write_text(json.dumps(rapport, indent=1, ensure_ascii=False),
                                     encoding="utf-8")

    if args.partie in ("tout", "limites"):
        longue = tailles.index[-1]                     # cellule la plus longue
        rapport["cas_limites"] = cas_limites(sub, modele, test[test["cell_id"] == longue],
                                             features)
        rapport["cas_limites_cellule"] = str(longue)
        courte = tailles.index[0]
        rapport["cas_limites_courte"] = cas_limites(
            sub, modele, test[test["cell_id"] == courte], features)
        ecrire()
        print(json.dumps({k: v for k, v in rapport.items()}, indent=1, ensure_ascii=False),
              flush=True)
    if args.partie == "limites":
        return

    exclues = test["cell_id"].unique()
    df = pr.charger()
    O = pr.table_origines(df)
    entrainement = np.setdiff1d(np.sort(O["cell_id"].unique()), exclues)
    bib = pr.bibliotheque(O, entrainement) if meta.get("jumeaux") else None
    detail, t_serveur = {}, 0.0
    for cellule in exclues[: args.cellules]:
        g = test[test["cell_id"] == cellule]
        t0 = time.perf_counter()
        a = rejouer_serveur(sub, modele, g, features)
        t_serveur += time.perf_counter() - t0
        b = predictions_entrainement(sub, O, cellule, meta["pente_population"], bib,
                                     meta.get("melange"))
        m = a.merge(b, on=["origine", "cible"], how="outer", indicator=True)
        manquants = int((m["_merge"] != "both").sum())
        commun = m[m["_merge"] == "both"]
        detail[str(cellule)] = {
            "couples": int(len(m)), "couples_differents": manquants,
            "ecart_max": float(np.max(np.abs(commun["pred"] - commun["pred_train"]))),
            "part_seul": float(commun["seul"].mean())}
        print(cellule, detail[str(cellule)], flush=True)
        rapport["equivalence"] = {
            "cellules": len(detail), "couples": sum(d["couples"] for d in detail.values()),
            "couples_differents": sum(d["couples_differents"] for d in detail.values()),
            "ecart_max_serveur_entrainement": max(d["ecart_max"] for d in detail.values()),
            "temps_serveur_s": t_serveur, "detail": detail}
        ecrire()
    print(json.dumps(rapport["equivalence"] | {"detail": "..."}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
