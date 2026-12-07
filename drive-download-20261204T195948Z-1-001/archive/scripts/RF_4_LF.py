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

train_x = pd.DataFrame({"area": train_df.geometry.area, "perimeter": train_df.geometry.length, "compacity": 4 * np.pi * train_df.area / (train_df.length ** 2 + 1e-6)})
train_y = train_df['change_type'].apply(lambda x: change_type_map[x])

test_x = pd.DataFrame({"area": test_df.geometry.area, "perimeter": test_df.geometry.length, "compacity": 4 * np.pi * test_df.area / (test_df.length ** 2 + 1e-6)})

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


## Time features (we work with durations, because we don't care about dates)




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
pred_df.to_csv("rf_fourth_submission.csv", index=True, index_label='Id')
