"""Met de côté 20 % des cellules du train, au format du serveur (test de bout en bout).

Usage : python creer_validation.py
Puis :  python entrainer.py --exclure validation_locale/test.parquet --sortie essai_local/lgbm
        python ../evaluate_submissions.py --data-dir validation_locale --submissions essai_local
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ICI = Path(__file__).resolve().parent
RACINE = ICI.parent
SORTIE = ICI / "validation_locale"
PART = 0.2

df = pd.read_parquet(RACINE / "train.parquet")
dom = df.groupby("cell_id")["domain_id"].first()
rng = np.random.default_rng(1)
choisies = []
for d, cellules in dom.groupby(dom):          # 20 % de chaque domaine
    n = max(1, round(PART * len(cellules)))
    choisies += list(rng.choice(cellules.index.to_numpy(), n, replace=False))

SORTIE.mkdir(exist_ok=True)
df[df["cell_id"].isin(choisies)].to_parquet(SORTIE / "test.parquet", index=False)
shutil.copy(RACINE / "schema.json", SORTIE / "schema.json")
print(f"{len(choisies)} cellules mises de côté dans {SORTIE}")
