import geopandas as gpd
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import numpy as np
import time
from sklearn.metrics import f1_score

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold, cross_val_score
from itertools import product


change_type_map = {'Demolition': 0, 'Road': 1, 'Residential': 2, 'Commercial': 3, 'Industrial': 4,
       'Mega Projects': 5}

## Read csvs

train_df = gpd.read_file('train.geojson')
test_df = gpd.read_file('test.geojson')

## Features

# Reproject geometries to a projected CRS (meters)

train_m = train_df.to_crs(train_df.estimate_utm_crs())
test_m  = test_df.to_crs(train_m.crs)  # same CRS for consistency


# Geometric features in meters
train_x = pd.DataFrame({
    "area": train_m.geometry.area,
    "perimeter": train_m.geometry.length,
})
train_x["compacity"] = 4 * np.pi * train_x["area"] / (train_x["perimeter"]**2 + 1e-6)

train_y = train_df["change_type"].map(change_type_map)

test_x = pd.DataFrame({
    "area": test_m.geometry.area,
    "perimeter": test_m.geometry.length,
})
test_x["compacity"] = 4 * np.pi * test_x["area"] / (test_x["perimeter"]**2 + 1e-6)

print(train_x.shape, train_y.shape, test_x.shape)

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

## RGB image features
def build_rgb_features(df, eps=1e-6):
    out = pd.DataFrame(index=df.index)
    for i in range(1,6):
        r = df[f"img_red_mean_date{i}"]
        g = df[f"img_green_mean_date{i}"]
        b = df[f"img_blue_mean_date{i}"]
        rs = df[f"img_red_std_date{i}"]
        gs = df[f"img_green_std_date{i}"]
        bs = df[f"img_blue_std_date{i}"]

        out[f"brightness_mean_{i}"] = (r + g + b) / 3.0
        out[f"brightness_std_{i}"]  = (rs + gs + bs) / 3.0
        out[f"green_red_ratio_{i}"] = (g - r) / (g + r + eps)

    out["bright_delta_51"] = out["brightness_mean_5"] - out["brightness_mean_1"]
    out["bright_amp"] = out[[f"brightness_mean_{i}" for i in range(1,6)]].max(axis=1) - out[[f"brightness_mean_{i}" for i in range(1,6)]].min(axis=1)

    x = np.arange(5)
    y = out[[f"brightness_mean_{i}" for i in range(1,6)]].to_numpy()
    out["bright_slope"] = ((x - x.mean()) @ (y - y.mean(axis=1, keepdims=True)).T) / ((x - x.mean())**2).sum()

    return out

train_rgb = build_rgb_features(train_df)
test_rgb  = build_rgb_features(test_df)

train_x = pd.concat([train_x, train_rgb], axis=1)
test_x  = pd.concat([test_x,  test_rgb], axis=1)

assert train_x.shape[0] == train_y.shape[0]
assert train_x.shape[1] == test_x.shape[1]
assert train_x.columns.equals(test_x.columns)


train_x = train_x.fillna(0)
test_x  = test_x.fillna(0)

# MUST: replace inf/-inf and NaN
train_x = train_x.replace([np.inf, -np.inf], np.nan).fillna(0)
test_x  = test_x.replace([np.inf, -np.inf], np.nan).fillna(0)

# # Optional but very effective: clip extreme outliers to avoid float32 overflow
# num_cols = train_x.select_dtypes(include=[np.number]).columns
# for c in num_cols:
#     hi = np.nanpercentile(train_x[c], 99.9)
#     lo = np.nanpercentile(train_x[c], 0.1)
#     train_x[c] = train_x[c].clip(lo, hi)
#     test_x[c]  = test_x[c].clip(lo, hi)


## Cross-validation for n estimators

# cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
# N_ESTIMATORS_CV = 150

# param_grid = {
#     "n_estimators": [600],                 # fix high; stable results
#     "max_features": ["sqrt", 0.3, 0.5],
#     "min_samples_leaf": [1, 2, 5],
#     "max_depth": [None, 30],
#     "class_weight": ["balanced_subsample"]
# }

# best_score = -1.0
# best_params = None

# combos = list(product(
#     param_grid["max_features"],
#     param_grid["min_samples_leaf"],
#     param_grid["max_depth"],
# ))

# t0_all = time.perf_counter()
# print(f"\n[CV] Starting grid search on {len(combos)} combos with {cv.get_n_splits()} folds each...\n")

# for j, (max_features, min_leaf, max_depth) in enumerate(combos, start=1):
#     combo_start = time.perf_counter()

#     print(f"\n[{j:02d}/{len(combos)}] max_features={max_features}, min_leaf={min_leaf}, max_depth={max_depth}")
#     fold_scores = []
#     fold_times = []

#     # manual CV to see progress
#     for k, (tr_idx, va_idx) in enumerate(cv.split(train_x, train_y), start=1):
#         fold_start = time.perf_counter()

#         X_tr = train_x.iloc[tr_idx]
#         y_tr = train_y.iloc[tr_idx]
#         X_va = train_x.iloc[va_idx]
#         y_va = train_y.iloc[va_idx]

#         rf = RandomForestClassifier(
#             n_estimators=N_ESTIMATORS_CV,
#             random_state=42,
#             n_jobs=1,
#             max_features=max_features,
#             min_samples_leaf=min_leaf,
#             max_depth=max_depth,
#             class_weight=param_grid["class_weight"][0],
#         )

#         try:
#             rf.fit(X_tr, y_tr)
#             y_pred = rf.predict(X_va)

#             # macro-F1
#             # (labels ensures stable ordering even if a class is absent in a fold)
#             score = f1_score(y_va, y_pred, average="macro", labels=np.unique(train_y))
#         except Exception as e:
#             score = np.nan
#             print(f"  Fold {k}: ERROR -> {type(e).__name__}: {e}")

#         fold_time = time.perf_counter() - fold_start
#         fold_scores.append(score)
#         fold_times.append(fold_time)

#         print(f"  Fold {k}: F1_macro={score:.5f} | time={fold_time:.1f}s")

#     mean_score = np.nanmean(fold_scores)
#     std_score = np.nanstd(fold_scores)
#     combo_time = time.perf_counter() - combo_start

#     print(f"  => Combo CV macro-F1: {mean_score:.5f} (+/- {std_score:.5f}) | combo_time={combo_time:.1f}s")

#     if mean_score > best_score:
#         best_score = mean_score
#         best_params = (max_features, min_leaf, max_depth)
#         print("  !! NEW BEST")

# t_all = time.perf_counter() - t0_all
# print("\nBEST:")
# print(f"CV macro-F1 = {best_score:.5f}")
# print(f"params: max_features={best_params[0]}, min_samples_leaf={best_params[1]}, max_depth={best_params[2]}")
# print(f"[CV] Total time: {t_all/60:.1f} min | avg per combo: {t_all/len(combos):.1f} s")

## Train final model on full data with best params
best_params = {
    "max_features": 0.3,
    "min_samples_leaf": 2,
    "max_depth": 30
}

rf_final = RandomForestClassifier(
    n_estimators=150,              
    random_state=42,
    n_jobs=-1,
    max_features=best_params["max_features"],
    min_samples_leaf=best_params["min_samples_leaf"],
    max_depth=best_params["max_depth"],
    class_weight="balanced_subsample",
)

rf_final.fit(train_x, train_y)
pred_y = rf_final.predict(test_x)

print(pred_y.shape)


## Save results to submission file
pred_df = pd.DataFrame(pred_y, columns=['change_type'])
pred_df.to_csv("rf_seventh_bis_submission.csv", index=True, index_label='Id')
