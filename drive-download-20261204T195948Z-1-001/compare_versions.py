"""
Compare les versions V1 -> V4 de random_forest.py dans les mêmes conditions :
mêmes variables construites une seule fois, même forêt, mêmes 5 folds.
Seules les familles de variables changent d'une version à l'autre.

Sortie : tableau F1 macro (métrique Kaggle) par version, aussi enregistré
dans outputs/resultats_versions.csv.
"""

import time

import geopandas as gpd
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from random_forest import (
    CHANGE_TYPE_MAP,
    DATA_DIR,
    N_ESTIMATORS,
    OOF_FOLDS,
    OUT_DIR,
    RANDOM_STATE,
    VERSIONS,
    build_features,
    select_version,
)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(exist_ok=True)
    train_gdf = gpd.read_file(DATA_DIR / "train.geojson")
    y = train_gdf["change_type"].map(CHANGE_TYPE_MAP).astype(int)
    X_all = build_features(train_gdf)
    print(f"Variables construites : {X_all.shape} en {time.time() - t0:.0f}s\n")

    cv = StratifiedKFold(n_splits=OOF_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for v, (label, _) in VERSIONS.items():
        t = time.time()
        X = select_version(X_all, v)
        rf = RandomForestClassifier(
            n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced"
        )
        oof = cross_val_predict(rf, X, y, cv=cv)
        per_class = f1_score(y, oof, average=None)
        row = {
            "version": f"V{v}",
            "description": label,
            "n_variables": X.shape[1],
            "f1_macro": f1_score(y, oof, average="macro"),
            **{f"f1_{name}": s for name, s in zip(CHANGE_TYPE_MAP, per_class)},
        }
        rows.append(row)
        print(f"V{v} {label:<26} {X.shape[1]:>3} variables  F1 macro = {row['f1_macro']:.4f}  ({time.time() - t:.0f}s)")

    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "resultats_versions.csv", index=False, float_format="%.4f")
    print("\n" + res.round(3).to_string(index=False))
    print(f"\nTotal : {time.time() - t0:.0f}s — résultats dans outputs/resultats_versions.csv")


if __name__ == "__main__":
    main()
