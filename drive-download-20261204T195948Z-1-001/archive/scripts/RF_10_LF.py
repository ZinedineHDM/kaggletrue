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


##  Status trajectory features (order inferred from dates)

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

## Cross-validation for n estimators

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

best_n = None
best_score = -1.0

for n in [50, 100, 200, 300]:
    rf = RandomForestClassifier(
        n_estimators=n,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )
    scores = cross_val_score(rf, train_x, train_y, scoring="f1_macro", cv=cv, n_jobs=-1)
    mean_score = scores.mean()
    print(f"n_estimators={n} -> CV macro-F1: {mean_score:.5f} (+/- {scores.std():.5f})")

    if mean_score > best_score:
        best_score = mean_score
        best_n = n

print(f"\nBest n_estimators = {best_n} with CV macro-F1 = {best_score:.5f}")


## Train RandomForestClassifier

rf_final = RandomForestClassifier(n_estimators=best_n, random_state=42, n_jobs=-1, class_weight="balanced")
rf_final.fit(train_x, train_y)
pred_y = rf_final.predict(test_x)
print (pred_y.shape)

## Save results to submission file
pred_df = pd.DataFrame(pred_y, columns=['change_type'])
pred_df.to_csv("rf_tenth_submission.csv", index=True, index_label='Id')
