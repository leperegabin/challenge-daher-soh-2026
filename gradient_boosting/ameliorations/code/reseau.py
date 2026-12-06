"""Évaluation en numpy d'un ensemble de petits réseaux de neurones (MLP).

La soumission n'importe pas torch : les réseaux sont entraînés ailleurs, puis leurs poids
sont rangés dans un fichier .npz. Trois étapes :
    1. chaque variable est ramenée dans [-1, 1] par sa fonction de répartition mesurée sur
       le train (linéaire par morceaux, bornée : une valeur hors du train reste à -1 ou 1) ;
    2. une variable manquante vaut 0 et allume une entrée « manquant » ;
    3. couches denses avec l'activation SiLU, x * sigmoïde(x) ; la sortie est la moyenne
       des réseaux.
"""
import numpy as np


def ajuster_echelle(X, n=64):
    """Grilles de quantiles de chaque colonne de X (train) -> dict de tableaux."""
    q = np.linspace(0.0, 1.0, n)
    grilles, rangs = [], []
    for j in range(X.shape[1]):
        x = X[:, j]
        x = x[np.isfinite(x)]
        if x.size == 0:
            grilles.append(np.zeros(1))
            rangs.append(np.full(1, 0.5))
            continue
        g, inv = np.unique(np.quantile(x, q), return_inverse=True)
        grilles.append(g)
        rangs.append(np.bincount(inv, weights=q) / np.bincount(inv))
    return {"grille": np.concatenate(grilles).astype(np.float64),
            "rang": np.concatenate(rangs).astype(np.float64),
            "debuts": np.r_[0, np.cumsum([len(g) for g in grilles])].astype(np.int64),
            "manque": np.flatnonzero(~np.isfinite(X).all(axis=0)).astype(np.int64)}


def entrees(echelle, X):
    """Matrice des variables -> entrées du réseau (float32)."""
    X = np.asarray(X, dtype=np.float32)
    n = X.shape[1]
    manque, debuts = echelle["manque"], echelle["debuts"]
    Z = np.zeros((len(X), n + len(manque)), dtype=np.float32)
    for j in range(n):
        a, b = debuts[j], debuts[j + 1]
        if b - a > 1:
            x = X[:, j]
            ok = np.isfinite(x)
            Z[ok, j] = 2.0 * np.interp(x[ok], echelle["grille"][a:b], echelle["rang"][a:b]) - 1.0
    Z[:, n:] = ~np.isfinite(X[:, manque])
    return Z


class Reseau:
    """Moyenne de plusieurs MLP de même forme."""

    def __init__(self, tableaux):
        self.echelle = {k: tableaux[k] for k in ("grille", "rang", "debuts", "manque")}
        n_modeles, n_couches = int(tableaux["n_modeles"]), int(tableaux["n_couches"])
        self.modeles = [[(tableaux[f"W{m}_{k}"].astype(np.float64),
                          tableaux[f"b{m}_{k}"].astype(np.float64))
                         for k in range(n_couches)] for m in range(n_modeles)]

    @classmethod
    def charger(cls, fichier):
        with np.load(fichier, allow_pickle=False) as d:
            return cls({k: d[k] for k in d.files})

    def predict(self, X):
        Z = entrees(self.echelle, X).astype(np.float64)
        total = np.zeros(len(Z))
        for couches in self.modeles:
            A = Z
            for k, (W, b) in enumerate(couches):
                A = A @ W + b
                if k < len(couches) - 1:
                    A = A * (0.5 + 0.5 * np.tanh(0.5 * A))      # SiLU, sans dépassement
            total += A[:, 0]
        return total / len(self.modeles)
