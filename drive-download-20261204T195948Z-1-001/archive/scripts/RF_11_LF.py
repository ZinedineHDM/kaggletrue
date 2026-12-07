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

# cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# best_n = None
# best_score = -1.0

# for n in [50, 100, 200, 300]:
#     rf = RandomForestClassifier(
#         n_estimators=n,
#         random_state=42,
#         n_jobs=-1,
#         class_weight="balanced"
#     )
#     scores = cross_val_score(rf, train_x, train_y, scoring="f1_macro", cv=cv, n_jobs=-1)
#     mean_score = scores.mean()
#     print(f"n_estimators={n} -> CV macro-F1: {mean_score:.5f} (+/- {scores.std():.5f})")

#     if mean_score > best_score:
#         best_score = mean_score
#         best_n = n

# print(f"\nBest n_estimators = {best_n} with CV macro-F1 = {best_score:.5f}")


## Train RandomForestClassifier

rf_final = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1, class_weight="balanced")
rf_final.fit(train_x, train_y)
pred_y = rf_final.predict(test_x)
print (pred_y.shape)

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score
import matplotlib.pyplot as plt

# =========================
# 1) CV F1 scores (macro/micro/weighted)
# =========================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Out-of-fold predictions to estimate "platform-like" score on train
oof_pred = cross_val_predict(
    rf_final, train_x, train_y,
    cv=cv,
    n_jobs=-1,
    method="predict"
)

f1_macro = f1_score(train_y, oof_pred, average="macro")
f1_micro = f1_score(train_y, oof_pred, average="micro")
f1_weighted = f1_score(train_y, oof_pred, average="weighted")

print("\n=== OOF F1 on TRAIN (5-fold CV) ===")
print(f"F1 macro    : {f1_macro:.5f}")
print(f"F1 micro    : {f1_micro:.5f}")
print(f"F1 weighted : {f1_weighted:.5f}")

# If you want a single "platform score" printed:
# (Kaggle 'Mean F1' is often micro or weighted; choose the one matching your LB.)
platform_f1 = f1_micro  # change to f1_weighted if that's what matches Kaggle
print(f"\nPlatform-like F1 (chosen) : {platform_f1:.5f}")


# =========================
# 2) Feature importance (RF impurity importance)
# =========================
feature_names = train_x.columns.to_list()
importances = rf_final.feature_importances_

feat_imp = pd.DataFrame({
    "Variable": feature_names,
    "Importance": importances
}).sort_values("Importance", ascending=False)

# =========================
# 3) Grouping by "family" (better than regex ^([A-Za-z0-9_]+))
# =========================
def feature_group(name: str) -> str:
    # Geometry base
    if name in {"area", "perimeter", "compacity"}:
        return "geometry"

    # One-hot groups you created
    if name.startswith("urban_"):
        return "urban_type"
    if name.startswith("geo_"):
        return "geography_type"

    # Status / trajectory engineered
    if name.startswith("status_first_"):
        return "status_first (OHE)"
    if name.startswith("status_last_"):
        return "status_last (OHE)"
    if name == "status_change_count":
        return "status_change_count"
    if name.startswith("time_in_"):
        return "time_in_states"

    # RGB engineered features
    if name.startswith("brightness_mean_"):
        return "brightness_mean"
    if name.startswith("brightness_std_"):
        return "brightness_std"
    if name.startswith("green_red_ratio_"):
        return "green_red_ratio"
    if name in {"bright_delta_51", "bright_amp", "bright_slope"}:
        return "brightness_dynamics"

    # Fallback: first token before "_" (keeps it readable)
    return name.split("_")[0]

feat_imp["Group"] = feat_imp["Variable"].apply(feature_group)

group_imp = (
    feat_imp.groupby("Group")["Importance"]
    .sum()
    .sort_values(ascending=False)
)

print("\n=== Top feature groups ===")
print(group_imp.head(30))

# =========================
# 4) Plot top 20 groups
# =========================
plt.figure(figsize=(10, 6))
group_imp.head(20).sort_values().plot(kind="barh")  # no forced colors
plt.title("Top 20 groupes de variables (Random Forest)")
plt.xlabel("Importance cumulée")
plt.tight_layout()
plt.show()

# Optional: also plot top 30 individual features
plt.figure(figsize=(10, 8))
feat_imp.head(30).sort_values("Importance").set_index("Variable")["Importance"].plot(kind="barh")
plt.title("Top 30 variables individuelles (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()


## Save results to submission file
pred_df = pd.DataFrame(pred_y, columns=['change_type'])
pred_df.to_csv("rf_eleventh_submission.csv", index=True, index_label='Id')
