"""Soumission LightGBM hybride (challenge Daher 2026).

SoH(e_t) = s* - chute_ref * q : ancrage au dernier check-up, chute de référence
en racine de l'EFC, correction q apprise par LightGBM (voir variables.py).
Les arbres sont évalués en numpy (arbres.py) : aucune dépendance à lightgbm.
"""
import json
from pathlib import Path

import numpy as np

import variables as var
from arbres import Foret

DOSSIER = Path(__file__).resolve().parent
FORET = None        # globales : le serveur copie le modèle à chaque cellule,
FORET_SEUL = None   # on garde donc les gros objets hors du dictionnaire renvoyé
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
    global FORET, FORET_SEUL, JUMEAUX
    meta = json.loads((DOSSIER / "modele.json").read_text(encoding="utf-8"))
    if meta["colonnes"] != var.COLONNES:
        raise RuntimeError("variables.py ne correspond pas au modèle entraîné")
    FORET = Foret.charger(DOSSIER / "foret.npz")
    if meta.get("aiguillage"):
        FORET_SEUL = Foret.charger(DOSSIER / "foret_seul.npz")
    if meta.get("jumeaux"):
        JUMEAUX = charger_jumeaux(DOSSIER / "jumeaux.npz")
    return {"pente_population": meta["pente_population"], "cible": meta["cible"],
            "plancher": meta.get("plancher", 30.0)}


def predict(model, history_df, target_efc):
    e_t = np.asarray(target_efc, dtype=float).ravel()
    if e_t.size == 0:
        return np.zeros(0)
    T = var.tableau(history_df)
    L = var.preparer_lignes(T)
    V = var.variables_origine(T, L, len(history_df) - 1, model["pente_population"])
    cle, J = var.cle_condition(V), None
    if JUMEAUX is not None:
        J = JUMEAUX.colonnes(cle, V["s_star"], V["e_star"], e_t,
                             vitesse=var.vitesse_cellule(V))
    X, s_star, chute = var.matrice(V, e_t, J)
    if FORET_SEUL is not None and J is not None and cle and J["jum_n"][0] == 0:
        # condition d'essai reconnue (domaine A) mais absente du train : modèle sans jumelles
        sortie = FORET_SEUL.predict(var.masquer_jumeaux(X))
    else:
        sortie = FORET.predict(X)
    soh = var.soh_depuis_sortie(sortie, s_star, chute, model["cible"])
    secours = s_star - chute                      # référence physique, si besoin
    soh = np.where(np.isfinite(soh), soh, secours)
    soh = np.where(np.isfinite(soh), soh, s_star)
    return var.bornes(soh, s_star, e_t, plancher=model["plancher"], monotone=MONOTONE)
