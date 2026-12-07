"""
Feature groups:
  1. Geometry:   area (m²), perimeter (m), and compactness (dimensionless).
  2. Context:    multi-hot encoding of urban_type and geography_type.
  3. Trajectory: statuses sorted by date, first and last status, number of
                 status changes, observation count per status, and gaps
                 between consecutive dates in days.
  4. RGB images: brightness and green-to-red ratio at each date, plus
                 changes in these features over time.

Usage :
  python3 random_forest.py --version 1          # V1 geometry only
  python3 random_forest.py --version 2          # V2 + surrounding context
  python3 random_forest.py --version 3          # V3 + temporal trajectory
  python3 random_forest.py --version 4          # V4 + images RGB
  python3 random_forest.py --version 3 --fast   # sans F1 out-of-fold (démo rapide)
"""

import argparse
import time
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")  # pas de fenêtre bloquante : les graphiques sont sauvegardés en PNG
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score

# =========================
# Config
# =========================

# Types of change of terrains 

CHANGE_TYPE_MAP = {
    "Demolition": 0,
    "Road": 1,
    "Residential": 2,
    "Commercial": 3,
    "Industrial": 4,
    "Mega Projects": 5,
}

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"

RANDOM_STATE = 42
N_ESTIMATORS = 300           # value obtained by CV
TUNE_N_ESTIMATORS = False     # False : skips the CV for n_estimators (faster)
N_ESTIMATORS_GRID = [50, 100, 200, 300] # Grid of n_estimators to test if TUNE_N_ESTIMATORS is True
RUN_OOF_EVAL = True                  # Compute macro F1 from out-of-fold predictions
OOF_FOLDS = 5                        # Five stratified folds, each with about 20% of the data

STATUS_IDX = range(0, 5) # range of indices for status/date pairs in the dataset
IMG_IDX = range(1, 6) # range of indices for RGB images in the dataset

# Counts the amount of time a polygon has been observed in each of the key states, which are used to compute features related to the temporal trajectory of the polygon.
KEY_STATES = [
    "Greenland",
    "Land Cleared",
    "Construction Started",
    "Construction Midway",
    "Construction Done",
]

# Versions of the RF
VERSIONS = {
    1: ("Géométrie seule", ["geometry"]),
    2: ("+ Contexte environnant", ["geometry", "context"]),
    3: ("+ Trajectoire temporelle", ["geometry", "context", "temporal"]),
    4: ("+ Images RGB", ["geometry", "context", "temporal", "rgb"]),
}

# V3 as a final version. Adding RGB features in V4 slightly improves F1 for the four largest classes
# but lowers it for Industrial and Mega Projects. Macro F1 drops from 0.5117 to 0.5074.

FINAL_VERSION = 3

# Map feature groups to families so each version (V1–V4) automatically selects its Random Forest input columns.
FAMILY_OF_GROUP = {
    "geometry": "geometry",
    "urban_type": "context",
    "geography_type": "context",
    "status_first": "temporal",
    "status_last": "temporal",
    "status_change_count": "temporal",
    "time_in_states": "temporal",
    "gap_days": "temporal",
    "brightness_mean": "rgb",
    "brightness_std": "rgb",
    "green_red_ratio": "rgb",
    "brightness_dynamics": "rgb",
}


# =========================
# Features
# =========================

# V1
# Extract three geometric features per polygon:
# area, perimeter, and compactness



def build_geometry_features(gdf: gpd.GeoDataFrame, eps: float = 1e-6) -> pd.DataFrame:

    b = gdf.geometry.bounds # Get each polygon's bounding box: minx, miny, maxx, and maxy
    valid = b.miny.ge(-90) & b.maxy.le(90) & b.minx.ge(-180) & b.maxx.le(180) # valid bounding zone ?

    # Project polygons onto a flat map to compute area (m²) and perimeter (m)
    metric = gdf.loc[valid].to_crs(epsg=3857)
    area = metric.geometry.area.reindex(gdf.index).fillna(0)
    perim = metric.geometry.length.reindex(gdf.index).fillna(0)


    return pd.DataFrame(
        {"area": area, "perimeter": perim, "compacity": 4.0 * np.pi * area / (perim ** 2 + eps)},
        index=gdf.index,
    )
# Compacity is a dimensionless measure of how closely the shape of a polygon 
# approaches that of a perfect circle. It is calculated as 4π * area / perimeter²: value of 1 indicates a perfect circle and values approaching 0 indicate increasingly elongated or irregular shapes.



# V2
# Multi-hot encode urban_type and geography_type to capture
# the urban and geographical context of each polygon (18 features).

# Contextual features: one-hot encoding of urban_type and geography_type
def multi_hot(s: pd.Series, prefix: str) -> pd.DataFrame:
    # Fill missing values and protect "N,A"
    s = s.fillna("Unknown").astype(str).replace({"N,A": "NA"})
    # Split each cell into labels
    lists = s.apply(lambda x: [t.strip() for t in x.split(",") if t.strip()])

    # Encode each label, then sum the encoded rows for each original polygon => multi-hot encoding
    dummies = pd.get_dummies(lists.explode()).groupby(level=0).sum()
    # Restore the original index, fill missing counts, and prefix the column names
    return dummies.reindex(s.index).fillna(0).astype(int).add_prefix(prefix)



# V3
# Summarise the temporal trajectory of each polygon:
# - One-hot encoded first and last observed statuses
# - Number of status transitions
# - Number of observations in each of the five key states
# - Mean, minimum and maximum gaps between consecutive dates
# Total: 31 features.

# Summarise each polygon's dated observations into trajectory features
def build_status_features(gdf: pd.DataFrame) -> pd.DataFrame:

    # Collect and sort the observations for one polygon
    def sorted_pairs(row):
        # Keep the observation date and Use "Unknown" when the date exists but the status is missing
        pairs = [
            (row[f"date{i}"], row[f"change_status_date{i}"] if pd.notna(row[f"change_status_date{i}"]) else "Unknown")
            for i in STATUS_IDX
            if pd.notna(row[f"date{i}"])
        ]
        # Sort the pairs by date, so that the first and last status can be easily extracted
        return sorted(pairs, key=lambda p: p[0])

    # Apply sorted_pairs to each polygon (row) to obtain a list
    # of (date, status) pairs sorted chronologically
    pairs = gdf.apply(sorted_pairs, axis=1)

    # Extract the ordered list of statuses for each polygon,
    # using ["Unknown"] if no observation is available
    statuses = pairs.apply(lambda P: [s for _, s in P] or ["Unknown"])

    # Extract the ordered list of observation dates for each polygon
    dates = pairs.apply(lambda P: [d for d, _ in P])


    out = pd.DataFrame(index=gdf.index)
    out["status_first"] = statuses.str[0]
    out["status_last"] = statuses.str[-1]

    # Count the number of times the status changes from one observation to the next
    out["status_change_count"] = statuses.apply(lambda L: sum(a != b for a, b in zip(L, L[1:])))
    for s in KEY_STATES:
        out[f"time_in_{s}"] = statuses.apply(lambda L, s=s: L.count(s))

    # Subtract consecutive dates and express the differences in days.
    def gap_stats(D):
        if len(D) <= 1:
            return (0.0, 0.0, 0.0)
        gaps = np.diff(pd.to_datetime(D)).astype("timedelta64[D]").astype(float)
        # Compute the mean, shortest, and longest gap for one polygon
        return (gaps.mean(), gaps.min(), gaps.max())

    # Apply the function to compute the mean, shortest, and longest gap for each polygon
    gaps = dates.apply(gap_stats)
    out["gap_days_mean"] = gaps.str[0]
    out["gap_days_min"] = gaps.str[1]
    out["gap_days_max"] = gaps.str[2]
    return out


# V4
# Extract colour and brightness information from the five satellite observations:
# - Mean brightness at each observation
# - Average RGB standard deviation at each observation
# - Normalised green-red contrast at each observation
# - Brightness change, amplitude and trend across observations
# Total: 18 features.

# Build colour and brightness features from the image summary statistics
def build_rgb_features(df: pd.DataFrame, eps: float = 1e-6) -> pd.DataFrame:
    
    out = pd.DataFrame(index=df.index)
    for i in IMG_IDX:
        r, g, b = (df[f"img_{c}_mean_date{i}"] for c in ("red", "green", "blue"))
        rs, gs, bs = (df[f"img_{c}_std_date{i}"] for c in ("red", "green", "blue"))

        # Terrain bright or light ?
        out[f"brightness_mean_{i}"] = (r + g + b) / 3.0
        # Strong variation of the colours inside a polygon ?
        out[f"brightness_std_{i}"] = (rs + gs + bs) / 3.0
        # Red dominates over green or vice versa ? (normalized difference vegetation index)
        out[f"green_red_ratio_{i}"] = (g - r) / (g + r + eps)

    bright = out[[f"brightness_mean_{i}" for i in IMG_IDX]]
    # Variation of brightness over time
    out["bright_delta_last_first"] = bright.iloc[:, -1] - bright.iloc[:, 0]
    # Measure the full brightness range across the five images (ie all observations)
    out["bright_amp"] = bright.max(axis=1) - bright.min(axis=1)
    # Use image order as the time axis. For five images, the middle image is at 0.
    x = np.arange(bright.shape[1], dtype=float) - (bright.shape[1] - 1) / 2

    # For each polygon, subtract its average brightness to see how much
    # brighter or darker each image is than that polygon's average.
    Y = bright.to_numpy() - bright.to_numpy().mean(axis=1, keepdims=True)

    # Fit a straight line to each polygon's five brightness values.
    # Its slope is the estimated change per image: positive = brighter, negative = darker.
    out["bright_slope"] = (Y @ x) / (x ** 2).sum()

    # Return all RGB features, with one row per polygon.
    return out


# Build and combine the feature families requested for the version we consider
def build_features(gdf: gpd.GeoDataFrame, families=("geometry", "context", "temporal", "rgb")) -> pd.DataFrame:
    
    parts = []

    # Add area, perimeter, and compactness when geometry is requested
    if "geometry" in families:
        parts.append(build_geometry_features(gdf))

    # Encode urban and geographic labels in two separate feature tables
    if "context" in families:
        parts += [multi_hot(gdf["urban_type"], "urban_"), multi_hot(gdf["geography_type"], "geo_")]

    
    if "temporal" in families:
        # Parse day-month-year strings and mark invalid dates as missing
        for i in STATUS_IDX:
            gdf[f"date{i}"] = pd.to_datetime(gdf[f"date{i}"], format="%d-%m-%Y", errors="coerce")
        
        # Build one trajectory summary per polygon
        status = build_status_features(gdf)
        # One-hot encode the first and last status, and keep the trajectory features
        parts += [
            status.drop(columns=["status_first", "status_last"]),
            pd.get_dummies(status["status_first"], prefix="status_first").astype(int),
            pd.get_dummies(status["status_last"], prefix="status_last").astype(int),
        ]

    
    if "rgb" in families:
        parts.append(build_rgb_features(gdf))

    # Concatenate all requested feature families into a single DataFrame
    # replacing infinite values with NaN and filling them with 0.
    X = pd.concat(parts, axis=1)
    return X.replace([np.inf, -np.inf], np.nan).fillna(0)


# =========================
# Évaluation
# =========================
def feature_group(name: str) -> str:
    if name in {"area", "perimeter", "compacity"}:
        return "geometry"

    # Use the column prefix to find its group
    for prefix, group in [
        ("urban_", "urban_type"),
        ("geo_", "geography_type"),
        ("status_first", "status_first"),
        ("status_last", "status_last"),
        ("time_in_", "time_in_states"),
        ("gap_days_", "gap_days"),
        ("brightness_mean_", "brightness_mean"),
        ("brightness_std_", "brightness_std"),
        ("green_red_ratio_", "green_red_ratio"),
        ("bright_", "brightness_dynamics"),
    ]:
        if name.startswith(prefix):
            return group
    return name

# Keep the feature columns used by the requested version
def select_version(X: pd.DataFrame, version: int) -> pd.DataFrame:

    families = VERSIONS[version][1]
    cols = [c for c in X.columns if FAMILY_OF_GROUP[feature_group(c)] in families]
    return X[cols]

# Match each feature name with its importance score from the trained Random Forest
def save_importance_plots(model, feature_names, suffix):
    imp = pd.DataFrame({"Variable": feature_names, "Importance": model.feature_importances_})
    imp["Group"] = imp["Variable"].apply(feature_group)
    group_imp = imp.groupby("Group")["Importance"].sum().sort_values(ascending=False)

    print("\n=== Importance par famille de variables ===")
    print(group_imp.round(4).to_string())

    plt.figure(figsize=(10, 6))
    group_imp.sort_values().plot(kind="barh")
    plt.title(f"Importance cumulée par famille de variables ({suffix})")
    plt.xlabel("Importance cumulée")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"importance_familles_{suffix}.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 8))
    imp.nlargest(30, "Importance").sort_values("Importance").set_index("Variable")["Importance"].plot(kind="barh")
    plt.title(f"Top 30 variables individuelles ({suffix})")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(OUT_DIR / f"importance_variables_{suffix}.png", dpi=150)
    plt.close()


# =========================
# Main : the models
# =========================
def main():
    # Read the command-line options
    parser = argparse.ArgumentParser(description="Random Forest — choix de la version")
    parser.add_argument("--version", type=int, choices=VERSIONS, default=FINAL_VERSION)
    parser.add_argument("--fast", action="store_true", help="saute le F1 out-of-fold (démo rapide)")
    args = parser.parse_args()

    # Show the selected version number and its description
    version = args.version
    print(f"=== V{version} — {VERSIONS[version][0]} ===")

    t0 = time.time()
    OUT_DIR.mkdir(exist_ok=True)

    # Train and test data
    train_gdf = gpd.read_file(DATA_DIR / "train.geojson")
    test_gdf = gpd.read_file(DATA_DIR / "test.geojson")
    print(f"Chargement : {time.time() - t0:.0f}s  | train {len(train_gdf)}  test {len(test_gdf)}")

    # Target variable: map change_type to integers
    y = train_gdf["change_type"].map(CHANGE_TYPE_MAP).astype(int)

    # Build the same feature families for training and test polygons
    families = VERSIONS[version][1]
    X_train = build_features(train_gdf, families)
    X_test = build_features(test_gdf, families)

    # A category may appear in only one dataset : Add its column to the other with zeros (for instance industrial)
    X_train, X_test = X_train.align(X_test, join="outer", axis=1, fill_value=0)
    X_train = select_version(X_train, version)
    X_test = X_test[X_train.columns]
    print(f"Features : {time.time() - t0:.0f}s  | X_train {X_train.shape}  X_test {X_test.shape}")


    # compare tree counts on the same three stratified folds
    n_estimators = N_ESTIMATORS
    if TUNE_N_ESTIMATORS:
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
        scores = {}
        for n in N_ESTIMATORS_GRID:
            rf = RandomForestClassifier(n_estimators=n, random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced")

            # Use macro F1 so rare classes count as much as common ones
            scores[n] = cross_val_score(rf, X_train, y, scoring="f1_macro", cv=cv).mean()
            print(f"n_estimators={n:<4} -> CV macro-F1 : {scores[n]:.4f}")
        n_estimators = max(scores, key=scores.get)

    rf_final = RandomForestClassifier(
        n_estimators=n_estimators, random_state=RANDOM_STATE, n_jobs=-1, class_weight="balanced"
    )

    # Run out-of-fold evaluation when enabled
    if RUN_OOF_EVAL and not args.fast:
        # Keep similar class proportions in each fold
        # Predict each training polygon using a forest trained on the other folds
        cv = StratifiedKFold(n_splits=OOF_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        oof = cross_val_predict(rf_final, X_train, y, cv=cv)

        # Score all out-of-fold predictions together, Macro F1 gives each class equal weight
        # Weighted F1 weights each class by its frequency, The report shows results per class
        print(f"\n=== F1 out-of-fold ({OOF_FOLDS} folds) — {time.time() - t0:.0f}s ===")
        print(f"F1 macro    : {f1_score(y, oof, average='macro'):.4f}   <- métrique Kaggle")
        print(f"F1 weighted : {f1_score(y, oof, average='weighted'):.4f}")
        print(classification_report(y, oof, target_names=list(CHANGE_TYPE_MAP), digits=3))

    # Train the final forest on all labelled polygons and save its feature importance plots
    rf_final.fit(X_train, y)
    save_importance_plots(rf_final, X_train.columns, suffix=f"V{version}")

    # Predict one change type per test polygon, keeping the original test row order
    preds = rf_final.predict(X_test)
    submission_file = OUT_DIR / f"submission_v{version}.csv"

    # Save the Kaggle submission with IDs starting at 0 and no extra pandas index column
    pd.DataFrame({"Id": np.arange(len(preds)), "change_type": preds}).to_csv(submission_file, index=False)
    print(f"\nSoumission : {submission_file.relative_to(ROOT)}  ({len(preds)} lignes) — total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
