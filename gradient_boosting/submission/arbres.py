"""Évaluation en numpy des arbres d'un modèle LightGBM.

La soumission n'importe pas lightgbm : les arbres sont exportés à l'entraînement
(dump_model) puis aplatis dans des tableaux numpy. Les règles de décision sont
celles de LightGBM pour les variables numériques (y compris les valeurs manquantes) :
    - valeur manquante (NaN) et type de manquant différent de NaN : la valeur vaut 0 ;
    - type "Zero" et valeur nulle, ou type "NaN" et valeur NaN : direction par défaut ;
    - sinon : à gauche si valeur <= seuil.
"""
import numpy as np

_TYPES_MANQUANTS = {"None": 0, "Zero": 1, "NaN": 2}


def aplatir(modeles, poids=None):
    """Liste de modèles LightGBM (dict de dump_model) -> dict de tableaux.

    Les modèles sont moyennés (poids égaux par défaut) : chaque feuille est
    multipliée par le poids de son modèle."""
    poids = np.full(len(modeles), 1.0 / len(modeles)) if poids is None else poids
    attribut, seuil, gauche, droite, defaut_g, manquant = [], [], [], [], [], []
    valeurs, racines = [], []

    def noeud(d, w):
        if "leaf_value" in d:
            valeurs.append(w * d["leaf_value"])
            return ~(len(valeurs) - 1)
        if d["decision_type"] != "<=":
            raise ValueError("seules les coupures numériques sont prises en charge")
        k = len(attribut)
        attribut.append(d["split_feature"])
        seuil.append(d["threshold"])
        defaut_g.append(bool(d["default_left"]))
        manquant.append(_TYPES_MANQUANTS[d["missing_type"]])
        gauche.append(0)
        droite.append(0)
        gauche[k] = noeud(d["left_child"], w)
        droite[k] = noeud(d["right_child"], w)
        return k

    for modele, w in zip(modeles, poids):
        for arbre in modele["tree_info"]:
            racines.append(noeud(arbre["tree_structure"], w))
    return dict(attribut=np.array(attribut, np.int32), seuil=np.array(seuil, np.float64),
                gauche=np.array(gauche, np.int64), droite=np.array(droite, np.int64),
                defaut_gauche=np.array(defaut_g, bool), manquant=np.array(manquant, np.int8),
                valeurs=np.array(valeurs, np.float64), racines=np.array(racines, np.int64))


class Foret:
    """Somme des arbres, évaluée en numpy (mêmes sorties que LightGBM)."""

    def __init__(self, tableaux):
        for nom, valeur in tableaux.items():
            setattr(self, nom, np.asarray(valeur))
        # direction d'une valeur NaN à chaque noeud :
        #   type NaN -> direction par défaut ; type None -> NaN vaut 0, comparé au seuil
        self.nan_gauche = np.where(self.manquant == 0, 0.0 <= self.seuil, self.defaut_gauche)
        self.enfants = np.stack([self.gauche, self.droite], axis=1).ravel()   # [g0, d0, g1, ...]
        self.zero_manquant = bool((self.manquant == 1).any())

    @classmethod
    def charger(cls, fichier):
        with np.load(fichier) as d:
            return cls({k: d[k] for k in d.files})

    def predict(self, X, bloc=2000):
        """Somme des arbres pour chaque ligne de X, par blocs de lignes (mémoire bornée)."""
        X = np.asarray(X, dtype=np.float32)
        if X.shape[0] > bloc:
            return np.concatenate([self.predict(X[a:a + bloc], bloc)
                                   for a in range(0, X.shape[0], bloc)])
        if self.zero_manquant:              # cas général (zéro traité comme manquant)
            return self._predict_general(X)
        X = X.astype(np.float64)
        n, nf = X.shape
        Xf = X.ravel()
        n_arbres = self.racines.size
        courant = np.repeat(self.racines, n)                 # indice arbre * n + ligne
        decalage = np.tile(np.arange(n, dtype=np.int64) * nf, n_arbres)
        actifs = np.flatnonzero(courant >= 0)
        while actifs.size:
            k = courant[actifs]
            v = Xf[decalage[actifs] + self.attribut[k]]
            a_droite = ~(v <= self.seuil[k])                 # NaN : à droite, corrigé ensuite
            nan = np.isnan(v)
            if nan.any():
                a_droite[nan] = ~self.nan_gauche[k[nan]]
            suivant = self.enfants[2 * k + a_droite]
            courant[actifs] = suivant
            actifs = actifs[suivant >= 0]
        return self.valeurs[~courant].reshape(n_arbres, n).sum(axis=0)

    def _predict_general(self, X):
        X = np.asarray(X, dtype=np.float32).astype(np.float64)
        n, n_arbres = X.shape[0], self.racines.size
        courant = np.repeat(self.racines[:, None], n, axis=1).ravel()   # (arbre, ligne)
        ligne = np.tile(np.arange(n), n_arbres)
        actifs = np.flatnonzero(courant >= 0)
        while actifs.size:
            k = courant[actifs]
            v = X[ligne[actifs], self.attribut[k]]
            mt = self.manquant[k]
            est_nan = np.isnan(v)
            v = np.where(est_nan & (mt != 2), 0.0, v)
            manque = ((mt == 1) & (np.abs(v) <= 1e-35)) | ((mt == 2) & est_nan)
            a_gauche = np.where(manque, self.defaut_gauche[k], v <= self.seuil[k])
            suivant = np.where(a_gauche, self.gauche[k], self.droite[k])
            courant[actifs] = suivant
            actifs = actifs[suivant >= 0]
        return self.valeurs[~courant].reshape(n_arbres, n).sum(axis=0)
