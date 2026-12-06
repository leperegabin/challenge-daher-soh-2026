"""Validation croisée du modèle LightGBM, avec la métrique du serveur.

Chaque cellule de validation est notée sur ses couples (origine, cible), construits
comme sur le serveur (au plus --max-val tirés au hasard) ; la MAE est moyennée par
cellule puis sur les cellules.

Usage :
    python valider.py --decoupe cellule            # nouvelles cellules (5 blocs)
    python valider.py --decoupe condition          # conditions du domaine A absentes
    python valider.py --cibles ratio,residu --arbres 1000
    python valider.py --aiguillage --sacs 3 --part-cellules 0.8   # configuration finale
"""
import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

import paires as pr
import variables as var

PARAMS = dict(
    objective="l1", learning_rate=0.03, num_leaves=31, min_data_in_leaf=200,
    feature_fraction=0.7, bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0,
    max_bin=255, num_threads=8, verbose=-1, seed=0,
)
CONDITION = ["bain_cls", "c_charge", "c_decharge", "soc_bas", "soc_haut", "est_profil"]
MASQUE = []   # colonnes mises à NaN partout (ablation : --masquer)
IMPORTANCE = []   # gain de chaque variable, par modèle principal entraîné
DECALAGE = {"alpha": 0.0, "col": "jum_genou_surplus_jum", "base": 0.0}


def decaler(c):
    """Autre référence pour le modèle principal (le modèle « seul » garde chute_ref) :
      --decalage-genou a : chute_ref + a * surplus de genou des jumelles (0 si absent) ;
      --base-jumelles b  : chute_ref + b * (chute des jumelles - chute_ref), là où elle existe.
    Le modèle apprend alors l'écart à cette nouvelle référence."""
    c.chute0 = c.chute
    if DECALAGE["alpha"]:
        k = var.COLONNES.index(DECALAGE["col"])
        c.chute = c.chute + DECALAGE["alpha"] * np.nan_to_num(c.X[:, k].astype(float))
    if DECALAGE["base"]:
        j = c.X[:, var.COLONNES.index("jum_chute_soh")].astype(float)
        c.chute = np.where(np.isfinite(j), c.chute + DECALAGE["base"] * (j - c.chute), c.chute)
    return c


def appliquer_masque(X):
    """Copie de X où les colonnes de MASQUE valent NaN (variable retirée)."""
    if not MASQUE:
        return X
    X = np.array(X, copy=True)
    X[:, MASQUE] = np.nan
    return X


def blocs_validation(O, decoupe, n_blocs=5):
    """Découpe des cellules en blocs (train, validation)."""
    fin = O.groupby("cell_id").tail(1).set_index("cell_id")
    cellules = fin.index.to_numpy()
    dom = fin["domain_id"].to_numpy()
    if decoupe == "cellule":
        kf = StratifiedGroupKFold(n_splits=n_blocs, shuffle=True, random_state=0)
        return cellules, list(kf.split(cellules, dom, groups=cellules))
    if decoupe == "condition":
        cle = fin["cle"].to_numpy().astype(str)   # condition reconnue (domaine A) ou ''
        groupes = np.where(cle != "", np.char.add("A|", cle), cellules.astype(str))
        kf = GroupKFold(n_splits=n_blocs, shuffle=True, random_state=0)
        return cellules, list(kf.split(cellules, groups=groupes))
    if decoupe == "domaine":
        return cellules, [(np.flatnonzero(dom != d), np.flatnonzero(dom == d))
                          for d in np.unique(dom)]
    raise ValueError(decoupe)


def entrainer(train, cible, params, n_arbres, seul=False):
    chute = getattr(train, "chute0", train.chute) if seul else train.chute
    y = var.cible_depuis_soh(train.s_t, train.s_star, chute, cible)
    w = var.poids_cible(chute, cible) * train.poids_cellule
    w = w / w.mean()
    p = dict(params)
    if cible == "log":
        p["objective"] = "l2"
    X = appliquer_masque(var.masquer_jumeaux(train.X) if seul else train.X)
    ds = lgb.Dataset(X, label=y, weight=w, feature_name=var.COLONNES, free_raw_data=True)
    return lgb.train(p, ds, num_boost_round=n_arbres)


COLS_OOF = ["n_cu", "e_star", "efc_origine", "age_origine", "h", "h_origine", "phi", "capacite",
            "bain_cls", "c_charge", "c_decharge", "soc_bas", "soc_haut", "est_profil", "jum_n",
            "detecteur_genou", "acceleration", "pente_recente", "n_normales", "anciennete_cu",
            "indice_depot", "t_bain", "jum_genou_part", "jum_genou_ecart", "jum_genou_reste",
            "jum_genou_apres", "jum_genou_apres_propre", "jum_genou_surplus", "jum_chute_soh",
            "jum_genou_surplus_jum", "jum_log_kappa", "jum_chute_efc", "jum_couverture"]


def table_oof(O, val, principal, seul, sans_jumelle, bloc):
    """Prédictions hors bloc d'un bloc de validation, avec de quoi les découper."""
    bornes = lambda soh: var.bornes(np.asarray(soh, float), val.s_star, val.e_t, monotone=False)
    d = pd.DataFrame({c: val.X[:, var.COLONNES.index(c)] for c in COLS_OOF
                      if c in var.COLONNES})
    d.insert(0, "cellule", val.cellules[val.cellule])
    d.insert(1, "domaine", O["domain_id"].to_numpy()[val.I])
    d["cle_origine"] = O["cle"].to_numpy()[val.I]
    d["bloc"], d["I"], d["J"] = bloc, val.I, val.J
    d["e_t"], d["s_t"], d["s_star"] = val.e_t, val.s_t, val.s_star
    d["chute_ref"], d["r0"], d["poids"] = val.chute, val.r0, val.poids_cellule
    d["pred_principal"] = bornes(principal)
    d["pred_seul"] = np.nan if seul is None else bornes(seul)
    d["seul_utilise"] = False if sans_jumelle is None else sans_jumelle
    d["pred_final"] = np.where(d["seul_utilise"], d["pred_seul"], d["pred_principal"])
    d["pred_ref"] = bornes(val.s_star - val.chute)
    d["pred_lin"] = bornes(val.s_star - val.r0 * val.h)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoupe", default="cellule")
    ap.add_argument("--cibles", default="ratio")
    ap.add_argument("--arbres", type=int, default=1500)
    ap.add_argument("--max-couples", type=int, default=4000)
    ap.add_argument("--max-val", type=int, default=30000,
                    help="couples tirés par cellule de validation (estimation de sa MAE)")
    ap.add_argument("--params", default="{}", help="JSON qui complète PARAMS")
    ap.add_argument("--sortie", default="")
    ap.add_argument("--sans-jumeaux", action="store_true")
    ap.add_argument("--sacs", type=int, default=1, help="modèles moyennés par bloc")
    ap.add_argument("--aiguillage", action="store_true",
                    help="ajoute un modèle sans jumelles pour les cellules qui n'en ont pas")
    ap.add_argument("--params-seul", default="{}", help="JSON qui complète PARAMS (modèle seul)")
    ap.add_argument("--sacs-seul", type=int, default=None)
    ap.add_argument("--sacs-partiels", default="",
                    help="nombres de modèles principaux dont on note aussi la moyenne (ex. 3,5)")
    ap.add_argument("--oof", default="", help="parquet des prédictions hors bloc (analyse)")
    ap.add_argument("--part-seul", type=float, default=None)
    ap.add_argument("--part-cellules", type=float, default=1.0,
                    help="part des cellules d'entraînement vue par chaque modèle")
    ap.add_argument("--masquer", default="",
                    help="variables retirées (mises à NaN), séparées par des virgules")
    ap.add_argument("--graine", type=int, default=0,
                    help="décale tous les tirages (cellules, couples, LightGBM)")
    ap.add_argument("--decalage-genou", type=float, default=0.0,
                    help="ajoute alpha * surplus de genou des jumelles à la chute de référence")
    ap.add_argument("--col-decalage", default="jum_genou_surplus_jum")
    ap.add_argument("--base-jumelles", type=float, default=0.0,
                    help="référence = chute_ref + b * (chute des jumelles - chute_ref)")
    ap.add_argument("--jumelles-domaine", action="store_true",
                    help="cellules B et C : jumelles = autres cellules du même domaine")
    ap.add_argument("--monotone", default="",
                    help="contraintes de monotonie du modèle principal, ex. jum_chute_soh:-1")
    args = ap.parse_args()
    MASQUE[:] = [var.COLONNES.index(c) for c in args.masquer.split(",") if c]
    DECALAGE.update(alpha=args.decalage_genou, col=args.col_decalage, base=args.base_jumelles)
    params = {**PARAMS, **json.loads(args.params)}
    if args.monotone:
        sens = dict(x.split(":") for x in args.monotone.split(","))
        params["monotone_constraints"] = [int(sens.get(c, 0)) for c in var.COLONNES]
    params_seul = {**params, **json.loads(args.params_seul)}
    args.sacs_seul = args.sacs if args.sacs_seul is None else args.sacs_seul
    args.part_seul = args.part_cellules if args.part_seul is None else args.part_seul
    cibles = args.cibles.split(",")
    etapes = sorted({k for k in (100, 200, 300, 500, 750, 1000, 1500, 2000, 3000)
                     if k <= args.arbres} | {args.arbres})

    df = pr.charger()
    O = pr.table_origines(df)
    if args.jumelles_domaine:      # pseudo-jumelles : cellules du même domaine (hors A)
        cap_o = O["capacite"].to_numpy()
        cle_dom = np.where(cap_o < 2.75, "dom:2.5Ah", np.where(cap_o > 4.0, "dom:5Ah", ""))
        O["cle"] = np.where(O["cle"].to_numpy() == "", cle_dom, O["cle"].to_numpy())
    domaines = O.groupby("cell_id")["domain_id"].first()
    cap = O.groupby("domain_id")["capacite"].median()
    noms = {d: f"{cap[d]:.1f}Ah" for d in cap.index}
    cellules, blocs = blocs_validation(O, args.decoupe)

    erreurs = {}            # méthode -> liste de Series (MAE par cellule)
    partiels_voulus = {int(x) for x in args.sacs_partiels.split(",") if x}
    oof = []
    debut = time.time()
    for b, (i_tr, i_va) in enumerate(blocs):
        pente_pop = pr.pente_population(O, cellules[i_tr])
        rng = np.random.default_rng(b + 1000 * args.graine)
        bib = None if args.sans_jumeaux else pr.bibliotheque(O, cellules[i_tr])
        train = decaler(pr.Couples(O, cellules[i_tr], pente_pop, args.max_couples, rng, bib))
        val = decaler(pr.Couples(O, cellules[i_va], pente_pop, args.max_val, rng, bib))
        val.X = appliquer_masque(val.X)

        def noter(nom, soh):
            soh = var.bornes(soh, val.s_star, val.e_t, monotone=False)
            erreurs.setdefault(nom, []).append(pr.mae_macro(val, soh)[1])

        noter("ref_lineaire", val.s_star - val.r0 * val.h)
        noter("ref_racine", val.s_star - val.chute)
        partiels = {}         # nombre de modèles principaux -> moyenne de ces modèles
        def ensemble(cible, p, seul):
            """Moyenne de plusieurs modèles : {nombre d'arbres: sortie}."""
            sacs = args.sacs_seul if seul else args.sacs
            part = args.part_seul if seul else args.part_cellules
            cumul = {k: np.zeros(len(val)) for k in etapes}
            Xv = var.masquer_jumeaux(val.X) if seul else val.X
            for s in range(sacs):             # ensachage : chaque modèle voit une part des cellules A
                tr = train
                if sacs > 1 or part < 1:
                    cel = pr.tirer_cellules(O, cellules[i_tr], part, rng)
                    tr = decaler(pr.Couples(O, cel, pente_pop, args.max_couples, rng, bib))
                modele = entrainer(tr, cible, {**p, "seed": s + 100 * args.graine},
                                   args.arbres, seul)
                if not seul:          # importance (gain) des variables du modèle principal
                    IMPORTANCE.append(modele.feature_importance("gain"))
                sortie, fait = np.zeros(len(val)), 0
                for k in etapes:      # prédiction par tranches d'arbres, cumulée
                    sortie += modele.predict(Xv, start_iteration=fait, num_iteration=k - fait)
                    fait = k
                    cumul[k] += sortie
                if not seul and s + 1 in partiels_voulus:
                    partiels[s + 1] = cumul[etapes[-1]] / (s + 1)
            return {k: v / sacs for k, v in cumul.items()}

        # modèle « seul » : condition reconnue (domaine A) mais aucune jumelle dans le train
        sans_jumelle = ((O["cle"].to_numpy()[val.I] != "")
                        & ~(np.nan_to_num(val.X[:, var.COLONNES.index("jum_n")]) > 0))
        finales, dernieres = [], {}
        for cible in cibles:
            soh = lambda sortie: var.soh_depuis_sortie(sortie, val.s_star, val.chute, cible)
            S = ensemble(cible, params, seul=False)
            for k in etapes:
                noter(f"{cible}@{k}", soh(S[k]))
            S2 = None
            if args.aiguillage:       # modèle « seul » pour les cellules A sans jumelle
                S2 = ensemble(cible, params_seul, seul=True)
                for k in etapes:
                    noter(f"{cible}_seul@{k}", soh(S2[k]))
                    noter(f"{cible}_aig@{k}", soh(np.where(sans_jumelle, S2[k], S[k])))
                k = etapes[-1]
                # même prédiction rendue non croissante par origine (comme submission.predict)
                noter(f"{cible}_aig_iso@{k}", pr.isotone_par_origine(val, var.bornes(
                    soh(np.where(sans_jumelle, S2[k], S[k])), val.s_star, val.e_t,
                    monotone=False)))
                for n, P in sorted(partiels.items()):
                    noter(f"{cible}_aig_{n}sacs@{k}", soh(np.where(sans_jumelle, S2[k], P)))
            finales.append(soh(S[etapes[-1]]))
            dernieres[cible] = (soh(S[etapes[-1]]),
                                None if S2 is None else soh(S2[etapes[-1]]))
        if args.oof:                  # prédictions hors bloc, couple par couple
            t = table_oof(O, val, *dernieres[cibles[0]],
                          sans_jumelle if args.aiguillage else None, b)
            for n, P in sorted(partiels.items()):
                t[f"pred_principal_{n}sacs"] = var.bornes(
                    var.soh_depuis_sortie(P, val.s_star, val.chute, cibles[0]),
                    val.s_star, val.e_t, monotone=False)
            oof.append(t)
        if len(finales) > 1:          # moyenne des cibles, en points de SoH
            noter("moyenne_cibles", np.mean(finales, axis=0))
        print(f"bloc {b} : {len(train)} couples d'entraînement, {len(val)} de validation, "
              f"{time.time() - debut:.0f} s", flush=True)

    lignes = []
    for nom, series in erreurs.items():
        par_cellule = pd.concat(series)
        ligne = {"methode": nom, "macro": par_cellule.mean()}
        for d, x in par_cellule.groupby(domaines.reindex(par_cellule.index)):
            ligne[noms[d]] = x.mean()
        lignes.append(ligne)
    res = pd.DataFrame(lignes).set_index("methode")
    pd.set_option("display.width", 200)
    print(f"\nDécoupe : {args.decoupe} ; paramètres : {json.dumps(json.loads(args.params))}"
          f" ; masquées : {args.masquer or '-'} ; graine {args.graine}")
    print(res.round(3).to_string())
    if args.oof:
        pd.concat(oof, ignore_index=True).to_parquet(args.oof, index=False)
        print(f"prédictions hors bloc écrites dans {args.oof}")
    if args.sortie:
        res.to_csv(args.sortie)
        detail = pd.DataFrame({nom: pd.concat(series) for nom, series in erreurs.items()})
        detail.insert(0, "domaine", domaines.reindex(detail.index).map(noms))
        detail.to_csv(args.sortie.replace(".csv", "_par_cellule.csv"))
        imp = pd.Series(np.mean(IMPORTANCE, axis=0), index=var.COLONNES)
        (imp / imp.sum()).sort_values(ascending=False).to_csv(
            args.sortie.replace(".csv", "_importance.csv"), header=["part_du_gain"])


if __name__ == "__main__":
    main()
