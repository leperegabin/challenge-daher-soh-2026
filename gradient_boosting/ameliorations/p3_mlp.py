"""Piste 3 : réseau de neurones (MLP) à mélanger avec LightGBM.

Pour chaque bloc de validation, on reconstruit exactement les couples de valider.py (même
générateur aléatoire), puis on entraîne deux MLP sur la même cible « résidu » :
  - « principal » : toutes les variables ;
  - « seul »      : variables des jumelles masquées.
Entrées : chaque variable est ramenée dans [-1, 1] par sa fonction de répartition empirique
(linéaire par morceaux, bornée : pas d'extrapolation hors du train) ; une variable manquante
vaut 0 et allume un indicateur. Tout cela se réécrit en numpy pur pour l'inférence.

Usage : python ameliorations/p3_mlp.py --decoupe cellule --graine 0 --sortie cache/mlp_cellule_g0.parquet
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

GB = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(GB))
import paires as pr  # noqa: E402
import valider as va  # noqa: E402

var = pr.var


class Echelle:
    """Variable -> [-1, 1] par quantiles du train ; manquant -> 0 + indicateur."""

    def __init__(self, X, n=64):
        q = np.linspace(0.0, 1.0, n)
        self.grilles = []
        for j in range(X.shape[1]):
            x = X[:, j]
            x = x[np.isfinite(x)]
            if x.size == 0:
                self.grilles.append((np.zeros(1), np.full(1, 0.5)))
                continue
            g, inv = np.unique(np.quantile(x, q), return_inverse=True)
            self.grilles.append((g, np.bincount(inv, weights=q) / np.bincount(inv)))
        self.manque = np.flatnonzero(~np.isfinite(X).all(axis=0))

    def __call__(self, X):
        Z = np.zeros((len(X), X.shape[1] + len(self.manque)), dtype=np.float32)
        for j, (g, q) in enumerate(self.grilles):
            x = X[:, j]
            ok = np.isfinite(x)
            Z[ok, j] = 2.0 * np.interp(x[ok], g, q) - 1.0 if len(g) > 1 else 0.0
        Z[:, X.shape[1]:] = ~np.isfinite(X[:, self.manque])
        return Z


def reseau(n_entrees, couches, abandon):
    blocs, n = [], n_entrees
    for k in couches:
        blocs += [torch.nn.Linear(n, k), torch.nn.SiLU(), torch.nn.Dropout(abandon)]
        n = k
    return torch.nn.Sequential(*blocs, torch.nn.Linear(n, 1))


def entrainer_mlp(Z, y, poids, graine, a):
    """MLP entraîné en L1 ; les couples sont tirés selon leur poids (chaque cellule pèse autant)."""
    torch.manual_seed(graine)
    rng = np.random.default_rng(graine)
    net = reseau(Z.shape[1], a.couches, a.abandon)
    opt = torch.optim.AdamW(net.parameters(), lr=a.taux, weight_decay=a.decroissance)
    n_lots = int(np.ceil(len(Z) / a.lot))
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.taux, total_steps=a.epoques * n_lots)
    Zt, yt = torch.from_numpy(Z), torch.from_numpy(y.astype(np.float32))
    p = poids / poids.sum()
    for _ in range(a.epoques):
        net.train()
        ordre = torch.from_numpy(rng.choice(len(Z), n_lots * a.lot, p=p))
        for k in range(n_lots):
            i = ordre[k * a.lot:(k + 1) * a.lot]
            perte = (net(Zt[i]).squeeze(1) - yt[i]).abs().mean()
            opt.zero_grad()
            perte.backward()
            opt.step()
            plan.step()
    net.eval()
    return net


def predire(net, Z):
    with torch.no_grad():
        return net(torch.from_numpy(Z)).squeeze(1).numpy().astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decoupe", default="cellule")
    ap.add_argument("--graine", type=int, default=0)
    ap.add_argument("--sortie", required=True)
    ap.add_argument("--modeles", type=int, default=2, help="MLP moyennés par variante")
    ap.add_argument("--epoques", type=int, default=20)
    ap.add_argument("--lot", type=int, default=2048)
    ap.add_argument("--taux", type=float, default=3e-3)
    ap.add_argument("--decroissance", type=float, default=1e-3)
    ap.add_argument("--abandon", type=float, default=0.1)
    ap.add_argument("--couches", default="256,128,64")
    a = ap.parse_args()
    a.couches = [int(x) for x in a.couches.split(",")]

    O = pr.table_origines(pr.charger())
    cellules, blocs = va.blocs_validation(O, a.decoupe)
    tables, debut = [], time.time()
    for b, (i_tr, i_va) in enumerate(blocs):
        pente_pop = pr.pente_population(O, cellules[i_tr])
        rng = np.random.default_rng(b + 1000 * a.graine)       # comme valider.py
        bib = pr.bibliotheque(O, cellules[i_tr])
        train = pr.Couples(O, cellules[i_tr], pente_pop, 4000, rng, bib)
        val = pr.Couples(O, cellules[i_va], pente_pop, 30000, rng, bib)
        y = var.cible_depuis_soh(train.s_t, train.s_star, train.chute, "residu")
        t = pd.DataFrame({"bloc": b, "cellule": val.cellules[val.cellule], "I": val.I,
                          "J": val.J, "s_t": val.s_t})
        for nom, masque in (("principal", False), ("seul", True)):
            Xt = var.masquer_jumeaux(train.X) if masque else np.asarray(train.X, np.float32)
            Xv = var.masquer_jumeaux(val.X) if masque else np.asarray(val.X, np.float32)
            ech = Echelle(Xt)
            Zt, Zv = ech(Xt), ech(Xv)
            sortie = np.zeros(len(val))
            for s in range(a.modeles):
                net = entrainer_mlp(Zt, y, train.poids_cellule, s + 100 * a.graine + 10 * b, a)
                sortie += predire(net, Zv) / a.modeles
            t[f"mlp_{nom}"] = var.soh_depuis_sortie(sortie, val.s_star, val.chute, "residu")
            err = pr.mae_macro(val, var.bornes(t[f"mlp_{nom}"].to_numpy().copy(), val.s_star,
                                               val.e_t, monotone=False))[0]["macro"]
            print(f"bloc {b} {nom} : MAE macro {err:.3f} ({time.time() - debut:.0f} s)", flush=True)
        tables.append(t)
    pd.concat(tables, ignore_index=True).to_parquet(a.sortie, index=False)
    print("écrit", a.sortie)


if __name__ == "__main__":
    main()
