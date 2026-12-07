import geopandas as gpd
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold, cross_val_score

change_type_map = {'Demolition': 0, 'Road': 1, 'Residential': 2, 'Commercial': 3, 'Industrial': 4,
       'Mega Projects': 5}

## Read csvs

train_df = gpd.read_file('train.geojson', index_col=0)
test_df = gpd.read_file('test.geojson', index_col=0)

## Features

train_x = pd.DataFrame({"area": train_df.geometry.area, "perimeter": train_df.geometry.length, "compacity": 4 * np.pi * train_df.geometry.area / (train_df.geometry.length ** 2 + 1e-6)})
train_y = train_df['change_type'].apply(lambda x: change_type_map[x])

test_x = pd.DataFrame({"area": test_df.geometry.area, "perimeter": test_df.geometry.length, "compacity": 4 * np.pi * test_df.geometry.area / (test_df.geometry.length ** 2 + 1e-6)})

print (train_x.shape, train_y.shape, test_x.shape)

## One-hot encoding for urban_type

# Fill missing values and ensure consistent columns between train and test
train_urban = train_df["urban_type"].fillna("Unknown")
test_urban  = test_df["urban_type"].fillna("Unknown")

train_urban_ohe = pd.get_dummies(train_urban, prefix="urban")
test_urban_ohe  = pd.get_dummies(test_urban, prefix="urban")

# Align columns (important: make train and test have the exact same one-hot columns)
train_urban_ohe, test_urban_ohe = train_urban_ohe.align(test_urban_ohe, join="outer", axis=1, fill_value=0)

# Concatenate with existing numeric features
train_x = pd.concat([train_x, train_urban_ohe], axis=1)
test_x  = pd.concat([test_x, test_urban_ohe], axis=1)

## Multi-hot encoding for geography_type (comma-separated labels)

train_geo = train_df["geography_type"].fillna("Unknown").astype(str)
test_geo  = test_df["geography_type"].fillna("Unknown").astype(str)

# Split "A,B,C" -> ["A","B","C"] and strip spaces
train_geo_list = train_geo.apply(lambda s: [x.strip() for x in s.split(",") if x.strip() != ""])
test_geo_list  = test_geo.apply(lambda s: [x.strip() for x in s.split(",") if x.strip() != ""])

# Create multi-hot columns manually via get_dummies on exploded lists
train_geo_ohe = pd.get_dummies(train_geo_list.explode()).groupby(level=0).sum()
test_geo_ohe  = pd.get_dummies(test_geo_list.explode()).groupby(level=0).sum()

# Prefix columns
train_geo_ohe = train_geo_ohe.add_prefix("geo_")
test_geo_ohe  = test_geo_ohe.add_prefix("geo_")

# Align train/test columns
train_geo_ohe, test_geo_ohe = train_geo_ohe.align(test_geo_ohe, join="outer", axis=1, fill_value=0)

# Concatenate
train_x = pd.concat([train_x, train_geo_ohe], axis=1)
test_x  = pd.concat([test_x, test_geo_ohe], axis=1)


## (Partie Chat) Status trajectory features (order inferred from dates)

date_cols = [f"date{i}" for i in range(5)]
status_cols = [f"change_status_date{i}" for i in range(5)]

# Parse dates (once)
for c in date_cols:
    train_df[c] = pd.to_datetime(train_df[c], format="%d-%m-%Y", errors="coerce")
    test_df[c]  = pd.to_datetime(test_df[c],  format="%d-%m-%Y", errors="coerce")

def build_status_features(df):
    # Build a DataFrame with trajectory-derived features
    out = pd.DataFrame(index=df.index)

    # Per row: sort (date_i, status_i) by date_i
    def sorted_status_row(row):
        pairs = [(row[f"date{i}"], row[f"change_status_date{i}"]) for i in range(5)]
        pairs = [(d, s if pd.notna(s) else "Unknown") for d, s in pairs if pd.notna(d)]
        pairs.sort(key=lambda x: x[0])
        # return list of statuses in chronological order
        return [s for _, s in pairs]

    traj = df.apply(sorted_status_row, axis=1)

    # First / last status
    out["status_first"] = traj.apply(lambda L: L[0] if len(L) > 0 else "Unknown")
    out["status_last"]  = traj.apply(lambda L: L[-1] if len(L) > 0 else "Unknown")

    # Number of changes in the sequence
    def count_changes(L):
        if len(L) <= 1:
            return 0
        return sum(L[i] != L[i-1] for i in range(1, len(L)))

    out["status_change_count"] = traj.apply(count_changes)

    # Discrete time spent in key states (counts among the 5 observations)
    key_states = ["Greenland", "Land Cleared", "Construction Started", "Construction Midway", "Construction Done"]
    for s in key_states:
        out[f"time_in_{s}"] = traj.apply(lambda L: sum(x == s for x in L))

    return out

train_status_feat = build_status_features(train_df)
test_status_feat  = build_status_features(test_df)

# One-hot encode status_first and status_last (and align train/test)
first_ohe_train = pd.get_dummies(train_status_feat["status_first"], prefix="status_first")
first_ohe_test  = pd.get_dummies(test_status_feat["status_first"],  prefix="status_first")
first_ohe_train, first_ohe_test = first_ohe_train.align(first_ohe_test, join="outer", axis=1, fill_value=0)

last_ohe_train = pd.get_dummies(train_status_feat["status_last"], prefix="status_last")
last_ohe_test  = pd.get_dummies(test_status_feat["status_last"],  prefix="status_last")
last_ohe_train, last_ohe_test = last_ohe_train.align(last_ohe_test, join="outer", axis=1, fill_value=0)

# Concatenate everything
train_x = pd.concat([train_x, train_status_feat.drop(columns=["status_first","status_last"]), first_ohe_train, last_ohe_train], axis=1)
test_x  = pd.concat([test_x,  test_status_feat.drop(columns=["status_first","status_last"]),  first_ohe_test,  last_ohe_test], axis=1)



## Cross-validation grid (max_features / min_samples_leaf / max_depth)

from sklearn.metrics import f1_score
from itertools import product
import time

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
N_ESTIMATORS_CV = 150  # used during CV to keep it fast

param_grid = {
    "n_estimators": [600],                 # (optional) for final model
    "max_features": ["sqrt", 0.3, 0.5],
    "min_samples_leaf": [1, 2, 5],
    "max_depth": [None, 30],
    "class_weight": ["balanced_subsample"]
}

best_score = -1.0
best_params = None

combos = list(product(
    param_grid["max_features"],
    param_grid["min_samples_leaf"],
    param_grid["max_depth"],
))

t0_all = time.perf_counter()
print(f"\n[CV] Starting grid search on {len(combos)} combos with {cv.get_n_splits()} folds each...\n")

labels_all = np.unique(train_y)  # stable ordering for macro-F1

for j, (max_features, min_leaf, max_depth) in enumerate(combos, start=1):
    combo_start = time.perf_counter()

    print(f"\n[{j:02d}/{len(combos)}] max_features={max_features}, min_leaf={min_leaf}, max_depth={max_depth}")
    fold_scores = []
    fold_times = []

    for k, (tr_idx, va_idx) in enumerate(cv.split(train_x, train_y), start=1):
        fold_start = time.perf_counter()

        X_tr = train_x.iloc[tr_idx]
        y_tr = train_y.iloc[tr_idx]
        X_va = train_x.iloc[va_idx]
        y_va = train_y.iloc[va_idx]

        rf = RandomForestClassifier(
            n_estimators=N_ESTIMATORS_CV,
            random_state=42,
            n_jobs=1,  # keep 1 to avoid oversubscribing inside outer loop
            max_features=max_features,
            min_samples_leaf=min_leaf,
            max_depth=max_depth,
            class_weight=param_grid["class_weight"][0],
        )

        try:
            rf.fit(X_tr, y_tr)
            y_pred = rf.predict(X_va)
            score = f1_score(y_va, y_pred, average="macro", labels=labels_all)
        except Exception as e:
            score = np.nan
            print(f"  Fold {k}: ERROR -> {type(e).__name__}: {e}")

        fold_time = time.perf_counter() - fold_start
        fold_scores.append(score)
        fold_times.append(fold_time)

        print(f"  Fold {k}: F1_macro={score:.5f} | time={fold_time:.1f}s")

    mean_score = np.nanmean(fold_scores)
    std_score = np.nanstd(fold_scores)
    combo_time = time.perf_counter() - combo_start

    print(f"  => Combo CV macro-F1: {mean_score:.5f} (+/- {std_score:.5f}) | combo_time={combo_time:.1f}s")

    if mean_score > best_score:
        best_score = mean_score
        best_params = (max_features, min_leaf, max_depth)
        print("  !! NEW BEST")

t_all = time.perf_counter() - t0_all
print("\nBEST:")
print(f"CV macro-F1 = {best_score:.5f}")
print(f"params: max_features={best_params[0]}, min_samples_leaf={best_params[1]}, max_depth={best_params[2]}")
print(f"[CV] Total time: {t_all/60:.1f} min | avg per combo: {t_all/len(combos):.1f} s")


## Train final RandomForest with best params
# You can keep n_estimators high for stability in final training
N_ESTIMATORS_FINAL = param_grid["n_estimators"][0]

rf_final = RandomForestClassifier(
    n_estimators=N_ESTIMATORS_FINAL,
    random_state=42,
    n_jobs=-1,
    max_features=best_params[0],
    min_samples_leaf=best_params[1],
    max_depth=best_params[2],
    class_weight=param_grid["class_weight"][0],
)

rf_final.fit(train_x, train_y)
pred_y = rf_final.predict(test_x)
print(pred_y.shape)

## Save results
pred_df = pd.DataFrame(pred_y, columns=['change_type'])
pred_df.to_csv("rf_eighth_submission.csv", index=True, index_label='Id')

