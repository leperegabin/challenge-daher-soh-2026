"""Construction des couples (origine, cible), comme le protocole du serveur.

Le serveur place une origine toutes les 8 lignes (0, 8, 16...) et des cibles
toutes les 8 lignes après l'origine : les cibles sont donc aussi des lignes
d'origine. On calcule une fois les variables de chaque origine (table O), puis
un couple (i, j) d'une même cellule, avec i < j et EFC_j > EFC_i, donne une
ligne d'apprentissage.
"""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI / "submission"))
import variables as var  # noqa: E402

RACINE = ICI.parent            # le dossier ia_pau (train.parquet, schema.json)
CACHE = ICI / "cache"
PAS = 8


def charger(fichier=RACINE / "train.parquet"):
    """Lit les données, triées par cellule puis dans l'ordre chronologique."""
    df = pd.read_parquet(fichier)
    return df.sort_values(["cell_id", "point_index"]).reset_index(drop=True)


def origines_cellule(cellule):
    """Variables de chaque origine o = 0, 8, 16... d'une cellule (lignes 0..o)."""
    T = var.tableau(cellule)
    L = var.preparer_lignes(T)      # causal : identique sur l'historique tronqué
    lignes = []
    for o in range(0, len(cellule), PAS):
        V = var.variables_origine(T, L, o)
        V["o"] = o
        lignes.append(V)
    O = pd.DataFrame(lignes)
    O["cle"] = [var.cle_condition(V) for V in lignes]
    O["efc"] = T["EFC"][O["o"].to_numpy()]
    O["soh"] = cellule["soh_pct"].to_numpy(dtype=float)[O["o"].to_numpy()]
    return O


def table_origines(df):
    """Table O de toutes les origines (mise en cache selon le code de variables.py)."""
    code = (ICI / "submission" / "variables.py").read_bytes() + Path(__file__).read_bytes()
    empreinte = hashlib.sha1(code + str(len(df)).encode()).hexdigest()[:10]
    fichier = CACHE / f"origines_{empreinte}.parquet"
    if fichier.exists():
        return pd.read_parquet(fichier)
    debut = time.time()
    blocs = []
    for cell, cellule in df.groupby("cell_id", sort=True):
        O = origines_cellule(cellule)
        O.insert(0, "cell_id", cell)
        if "domain_id" in cellule:
            O.insert(1, "domain_id", cellule["domain_id"].iloc[0])
        blocs.append(O)
    O = pd.concat(blocs, ignore_index=True)
    print(f"variables d'origine : {len(O)} origines en {time.time() - debut:.0f} s")
    CACHE.mkdir(exist_ok=True)
    O.to_parquet(fichier, index=False)
    return O


def pente_population(O, cellules):
    """Pente médiane des cellules (points par EFC), pour les origines à moins de 3 CU."""
    sel = O[O["cell_id"].isin(cellules)]
    g = sel.groupby("cell_id")
    perte = g["soh"].first() - g["soh"].last()
    duree = g["efc"].max() - g["efc"].min()
    return float((perte / duree.where(duree > 0)).median())


def bibliotheque(O, cellules):
    """Jumelles disponibles : trajectoires des cellules données, rangées par condition
    (condition reconnue sur toute la série de la cellule)."""
    sel = O[O["cell_id"].isin(cellules)]
    g = sel.groupby("cell_id", sort=False)
    cles = g["cle"].last()
    return var.Jumeaux(cles.index.to_numpy(), cles.to_numpy(),
                       [x.to_numpy() for _, x in g["efc"]], [x.to_numpy() for _, x in g["soh"]])


def tirer_cellules(O, cellules, part, rng):
    """Ensachage stratifié : une part des cellules du domaine A (condition reconnue),
    toutes les cellules des autres domaines (trop peu nombreuses pour en retirer)."""
    if part >= 1:
        return np.sort(np.asarray(cellules))
    cles = O.groupby("cell_id")["cle"].last().reindex(cellules).to_numpy().astype(str)
    est_a = (cles != "") & ~np.char.startswith(cles, "dom:")   # "dom:" : pseudo-jumelles B, C
    a = np.asarray(cellules)[est_a]
    autres = np.asarray(cellules)[~est_a]
    choix = rng.choice(a, max(2, round(part * len(a))), replace=False)
    return np.sort(np.concatenate([choix, autres]))


def couples_cellule(efc):
    """Couples (i, j) d'une cellule : i < j et EFC_j > EFC_i (protocole du serveur)."""
    i, j = np.triu_indices(len(efc), k=1)
    garde = efc[j] > efc[i]
    return i[garde], j[garde]


class Couples:
    """Couples d'un ensemble de cellules, avec la matrice du modèle."""

    def __init__(self, O, cellules, pente_pop, max_couples=None, rng=None, jumeaux=None):
        debuts = O.groupby("cell_id", sort=False).indices
        efc = O["efc"].to_numpy()
        I, J, C, W = [], [], [], []
        for c, cell in enumerate(cellules):
            pos = debuts[cell]
            i, j = couples_cellule(efc[pos])
            if i.size == 0:
                continue
            if max_couples is not None and i.size > max_couples:
                choix = np.sort(rng.choice(i.size, max_couples, replace=False))
                i, j = i[choix], j[choix]
            I.append(pos[i])
            J.append(pos[j])
            C.append(np.full(i.size, c))
            W.append(np.full(i.size, 1.0 / i.size))   # chaque cellule pèse autant
        self.I, self.J = np.concatenate(I), np.concatenate(J)
        self.cellule = np.concatenate(C)                 # indice dans `cellules`
        self.poids_cellule = np.concatenate(W)
        self.cellules = np.asarray(cellules)

        V = {c: O[c].to_numpy(dtype=float)[self.I] for c in var.VAR_ORIGINE if c != "r0"}
        V["r0"] = var.pente_reference(V["n_cu"], V["pente_recente"], pente_pop)
        self.e_t = efc[self.J]
        self.s_t = O["soh"].to_numpy()[self.J]
        J = None if jumeaux is None else self._jumeaux(O, jumeaux, V)
        self.X, self.s_star, self.chute = var.matrice(V, self.e_t, J)
        self.r0, self.h = V["r0"], np.maximum(self.e_t - V["e_star"], var.H_MIN)

    def _jumeaux(self, O, jumeaux, V):
        """Variables des jumelles, origine par origine (la cellule elle-même est exclue).

        Marche avec les deux versions de variables.py : celle de la soumission et la version
        expérimentale (amelioration_genou/experimental/, variables de genou et « vitesse »)."""
        # variables lues dans les jumelles ; les autres sont calculées par var.matrice
        noms = getattr(var, "JUM_BRUTES", [c for c in var.VAR_JUMEAUX if "_ratio_" not in c])
        J = {c: np.full(len(self), np.nan) for c in noms}
        cles, cell_ids = O["cle"].to_numpy(), O["cell_id"].to_numpy()
        debuts = np.flatnonzero(np.r_[True, self.I[1:] != self.I[:-1]])
        fins = np.r_[debuts[1:], len(self)]
        vitesse = getattr(var, "vitesse_cellule", None)      # version expérimentale seulement
        if vitesse is not None:
            r_cell, fenetre = vitesse(V)
        for a, b in zip(debuts, fins):
            o = self.I[a]
            options = {} if vitesse is None else {"vitesse": (r_cell[a], fenetre[a])}
            bloc = jumeaux.colonnes(cles[o], V["s_star"][a], V["e_star"][a], self.e_t[a:b],
                                    exclure=cell_ids[o], **options)
            for c in noms:
                J[c][a:b] = bloc[c]
        return J

    def __len__(self):
        return self.I.size


def mae_macro(couples, soh, domaines=None):
    """MAE par cellule puis moyenne des cellules (et par domaine si fourni)."""
    err = np.abs(soh - couples.s_t)
    par_cellule = pd.Series(err).groupby(couples.cellule).mean()
    par_cellule.index = couples.cellules[par_cellule.index]
    res = {"macro": float(par_cellule.mean())}
    if domaines is not None:
        dom = domaines.reindex(par_cellule.index)
        for d, x in par_cellule.groupby(dom):
            res[d] = float(x.mean())
    return res, par_cellule


def cummin_par_origine(couples, soh):
    """Prédictions non croissantes avec l'EFC cible, pour chaque origine.

    Les couples d'une origine sont contigus et rangés par EFC cible croissant."""
    return pd.Series(soh).groupby(couples.I).cummin().to_numpy()


def isotone_par_origine(couples, soh):
    """Projection isotone des prédictions de chaque origine (comme submission.predict).

    Les couples d'une origine sont contigus ; on les range par EFC cible avant la projection."""
    soh = np.array(soh, dtype=float, copy=True)
    debuts = np.flatnonzero(np.r_[True, couples.I[1:] != couples.I[:-1]])
    fins = np.r_[debuts[1:], len(soh)]
    for a, b in zip(debuts, fins):
        if b - a > 1:
            ordre = a + np.argsort(couples.e_t[a:b], kind="stable")
            soh[ordre] = var.isotone_decroissante(soh[ordre])
    return soh
