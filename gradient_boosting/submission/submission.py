"""Soumission hybride LightGBM + MLP (challenge Daher 2026).

SoH(e_t) = s* - chute_ref + correction : ancrage au dernier check-up, chute de référence
en racine de l'EFC, correction apprise (voir variables.py). La correction est un mélange
de deux modèles entraînés sur la même cible :
    correction = (1 - w) * LightGBM + w * MLP
Les arbres (arbres.py) et les réseaux (reseau.py) sont évalués en numpy : aucune
dépendance à lightgbm ni à torch.
"""
import json
from pathlib import Path

import numpy as np

import variables as var
from arbres import Foret
from reseau import Reseau

DOSSIER = Path(__file__).resolve().parent
FORET = None        # globales : le serveur copie le modèle à chaque cellule,
FORET_SEUL = None   # on garde donc les gros objets hors du dictionnaire renvoyé
RESEAU = None
RESEAU_SEUL = None
JUMEAUX = None
# prédictions d'une origine rendues non croissantes avec l'EFC cible, par projection
# isotone (variables.isotone_decroissante) : gain de 0,01 point en validation croisée
MONOTONE = "isotone"


def charger_jumeaux(fichier):
    with np.load(fichier, allow_pickle=False) as d:
        bornes = d["debuts"]
        efc = [d["efc"][a:b] for a, b in zip(bornes[:-1], bornes[1:])]
        soh = [d["soh"][a:b] for a, b in zip(bornes[:-1], bornes[1:])]
        return var.Jumeaux(d["cellules"], d["cles"], efc, soh)


def load_model():
    global FORET, FORET_SEUL, RESEAU, RESEAU_SEUL, JUMEAUX
    meta = json.loads((DOSSIER / "modele.json").read_text(encoding="utf-8"))
    if meta["colonnes"] != var.COLONNES:
        raise RuntimeError("variables.py ne correspond pas au modèle entraîné")
    FORET = Foret.charger(DOSSIER / "foret.npz")
    if meta.get("aiguillage"):
        FORET_SEUL = Foret.charger(DOSSIER / "foret_seul.npz")
    if meta.get("jumeaux"):
        JUMEAUX = charger_jumeaux(DOSSIER / "jumeaux.npz")
    melange = meta.get("melange")       # part du MLP selon le cas, ou None (LightGBM seul)
    if melange:
        RESEAU = Reseau.charger(DOSSIER / "reseau.npz")
        RESEAU_SEUL = Reseau.charger(DOSSIER / "reseau_seul.npz")
    return {"pente_population": meta["pente_population"], "cible": meta["cible"],
            "plancher": meta.get("plancher", 30.0), "melange": melange}


def melanger(sortie, reseaux, X, w):
    """(1 - w) * LightGBM + w * moyenne des MLP donnés ; LightGBM seul si le MLP échoue."""
    if w <= 0 or any(r is None for r in reseaux):
        return sortie
    mlp = np.mean([r.predict(X) for r in reseaux], axis=0)
    return np.where(np.isfinite(mlp), (1 - w) * sortie + w * mlp, sortie)


def predict(model, history_df, target_efc):
    e_t = np.asarray(target_efc, dtype=float).ravel()
    if e_t.size == 0:
        return np.zeros(0)
    T = var.tableau(history_df)
    L = var.preparer_lignes(T)
    V = var.variables_origine(T, L, len(history_df) - 1, model["pente_population"])
    cle, J = var.cle_condition(V), None
    if JUMEAUX is not None:
        J = JUMEAUX.colonnes(cle, V["s_star"], V["e_star"], e_t)
    X, s_star, chute = var.matrice(V, e_t, J)
    w = model.get("melange") or {}
    if FORET_SEUL is not None and J is not None and cle and J["jum_n"][0] == 0:
        # condition d'essai reconnue (domaine A) mais absente du train : modèles sans jumelles
        Xs = var.masquer_jumeaux(X)
        sortie = melanger(FORET_SEUL.predict(Xs), [RESEAU_SEUL], Xs, w.get("sans_jumelle", 0))
    elif cle:                             # domaine A, jumelles disponibles
        sortie = melanger(FORET.predict(X), [RESEAU], X, w.get("jumelles", 0))
    else:                                 # autres domaines
        sortie = melanger(FORET.predict(X), [RESEAU], X, w.get("autres", 0))
    soh = var.soh_depuis_sortie(sortie, s_star, chute, model["cible"])
    secours = s_star - chute                      # référence physique, si besoin
    soh = np.where(np.isfinite(soh), soh, secours)
    soh = np.where(np.isfinite(soh), soh, s_star)
    return var.bornes(soh, s_star, e_t, plancher=model["plancher"], monotone=MONOTONE)
