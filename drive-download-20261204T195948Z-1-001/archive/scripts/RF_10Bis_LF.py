import geopandas as gpd
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score, make_scorer


# =========================
# Config
# =========================
CHANGE_TYPE_MAP = {
    "Demolition": 0,
    "Road": 1,
    "Residential": 2,
    "Commercial": 3,
    "Industrial": 4,
    "Mega Projects": 5,
}

RANDOM_STATE = 42
N_SPLITS = 3
N_ESTIMATORS_GRID = [50, 100, 200, 300]

# Kaggle "Mean F1-Score" (multiclass single-label) == macro F1
MEAN_F1_SCORER = make_scorer(f1_score, average="macro")


# =========================
# Helpers
# =========================
def pick_existing_column(df: pd.DataFrame, candidates: list[str]) -> str:
    """Return the first column name that exists in df among candidates."""
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of these columns were found: {candidates}")


def ensure_metric_crs(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Ensure geometries are in a metric CRS (meters) to compute area/perimeter.
    If CRS is geographic (degrees), reproject to EPSG:3857 as a safe default.
    """
    if gdf.crs is None:
        # If CRS unknown, we keep it as-is (best effort) but warn via print.
        print("[WARN] GeoDataFrame has no CRS. Area/perimeter may be wrong if CRS is geographic.")
        return gdf

    try:
        is_geographic = bool(getattr(gdf.crs, "is_geographic", False))
    except Exception:
        is_geographic = False

    if is_geographic:
        return gdf.to_crs(epsg=3857)
    return gdf


def safe_geometry(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Fix invalid geometries when possible (buffer(0) trick).
    """
    gdf = gdf.copy()
    try:
        invalid = ~gdf.geometry.is_valid
        if invalid.any():
            gdf.loc[invalid, "geometry"] = gdf.loc[invalid, "geometry"].buffer(0)
    except Exception:
        pass
    return gdf


def multi_hot_from_comma_series(s: pd.Series, prefix: str) -> pd.DataFrame:
    """
    Multi-hot encode a comma-separated string series.
    Example: "Dense Urban, Industrial" -> columns prefix_Dense Urban, prefix_Industrial
    """
    s = s.fillna("Unknown").astype(str)

    # Split and clean
    lists = s.apply(lambda x: [t.strip() for t in x.split(",") if t.strip() != ""])
    exploded = lists.explode()

    dummies = pd.get_dummies(exploded)
    multi_hot = dummies.groupby(level=0).sum()

    # Ensure same index order as input
    multi_hot = multi_hot.reindex(s.index).fillna(0).astype(int)

    multi_hot = multi_hot.add_prefix(prefix)
    return multi_hot


def build_geometry_features(gdf: gpd.GeoDataFrame, eps: float = 1e-6) -> pd.DataFrame:
    """
    area, perimeter, compacity = 4*pi*Area / Perimeter^2
    """
    area = gdf.geometry.area
    perim = gdf.geometry.length
    comp = 4.0 * np.pi * area / (perim ** 2 + eps)

    return pd.DataFrame(
        {
            "area": area,
            "perimeter": perim,
            "compacity": comp,
        },
        index=gdf.index,
    )


def build_status_features(gdf: pd.DataFrame) -> pd.DataFrame:
    """
    Build trajectory features from 5 dates + 5 status columns:
    - status_first, status_last (one-hot later)
    - status_change_count
    - counts of time in key states (discrete count over the observations)
    - optional: time gaps (days) summary
    """
    date_cols = [f"date{i}" for i in range(1, 6)]
    status_cols = [f"change_status_date{i}" for i in range(1, 6)]

    out = pd.DataFrame(index=gdf.index)

    # Per row: sort by date
    def sorted_pairs(row):
        pairs = []
        for i in range(1, 6):
            d = row.get(f"date{i}", pd.NaT)
            s = row.get(f"change_status_date{i}", "Unknown")
            if pd.notna(d):
                pairs.append((d, s if pd.notna(s) else "Unknown"))
        pairs.sort(key=lambda x: x[0])
        return pairs

    pairs_series = gdf.apply(sorted_pairs, axis=1)

    def statuses_only(pairs):
        return [s for _, s in pairs] if len(pairs) > 0 else ["Unknown"]

    def dates_only(pairs):
        return [d for d, _ in pairs] if len(pairs) > 0 else []

    traj_status = pairs_series.apply(statuses_only)
    traj_dates = pairs_series.apply(dates_only)

    out["status_first"] = traj_status.apply(lambda L: L[0] if len(L) else "Unknown")
    out["status_last"] = traj_status.apply(lambda L: L[-1] if len(L) else "Unknown")

    def count_changes(L):
        if len(L) <= 1:
            return 0
        return int(sum(L[i] != L[i - 1] for i in range(1, len(L))))

    out["status_change_count"] = traj_status.apply(count_changes)

    key_states = [
        "Greenland",
        "Land Cleared",
        "Construction Started",
        "Construction Midway",
        "Construction Done",
        "Unknown",
    ]
    for s in key_states:
        out[f"time_in_{s}"] = traj_status.apply(lambda L: int(sum(x == s for x in L)))

    # Simple time-gap features in days (robust to missing dates)
    def gap_stats(dates):
        if len(dates) <= 1:
            return (0.0, 0.0, 0.0)
        gaps = np.diff(pd.to_datetime(dates)).astype("timedelta64[D]").astype(float)
        return (float(np.mean(gaps)), float(np.min(gaps)), float(np.max(gaps)))

    gaps = traj_dates.apply(gap_stats)
    out["gap_days_mean"] = gaps.apply(lambda t: t[0])
    out["gap_days_min"] = gaps.apply(lambda t: t[1])
    out["gap_days_max"] = gaps.apply(lambda t: t[2])

    # One-hot later for status_first/status_last
    return out


def build_rgb_features(df: pd.DataFrame, eps: float = 1e-6) -> pd.DataFrame:
    """
    Build simple RGB-derived features per date i in 1..5:
    - brightness_mean_i = (R+G+B)/3
    - brightness_std_i  = (Rstd+Gstd+Bstd)/3
    - green_red_ratio_i = (G-R)/(G+R+eps)
    Plus temporal aggregates: delta, amplitude, slope.
    """
    out = pd.DataFrame(index=df.index)

    # Try to support potential column typos by checking existence.
    for i in range(1, 6):
        r_mean = f"img_red_mean_date{i}"
        g_mean = f"img_green_mean_date{i}"
        b_mean = f"img_blue_mean_date{i}"
        r_std = f"img_red_std_date{i}"
        g_std = f"img_green_std_date{i}"
        b_std = f"img_blue_std_date{i}"

        needed = [r_mean, g_mean, b_mean, r_std, g_std, b_std]
        if not all(col in df.columns for col in needed):
            # If any missing, skip this i
            continue

        r = df[r_mean]
        g = df[g_mean]
        b = df[b_mean]
        rs = df[r_std]
        gs = df[g_std]
        bs = df[b_std]

        out[f"brightness_mean_{i}"] = (r + g + b) / 3.0
        out[f"brightness_std_{i}"] = (rs + gs + bs) / 3.0
        out[f"green_red_ratio_{i}"] = (g - r) / (g + r + eps)

    # If we have at least two brightness_mean columns, build temporal aggregates
    bright_cols = [c for c in out.columns if c.startswith("brightness_mean_")]
    bright_cols_sorted = sorted(bright_cols, key=lambda x: int(x.split("_")[-1]))

    if len(bright_cols_sorted) >= 2:
        out["bright_delta_last_first"] = out[bright_cols_sorted[-1]] - out[bright_cols_sorted[0]]
        out["bright_amp"] = out[bright_cols_sorted].max(axis=1) - out[bright_cols_sorted].min(axis=1)

        # Slope over available points
        xs = np.array([int(c.split("_")[-1]) for c in bright_cols_sorted], dtype=float)
        xs = xs - xs.mean()

        Y = out[bright_cols_sorted].to_numpy()
        Y = Y - Y.mean(axis=1, keepdims=True)

        denom = (xs ** 2).sum()
        if denom > 0:
            out["bright_slope"] = (xs @ Y.T) / denom
        else:
            out["bright_slope"] = 0.0
    else:
        out["bright_delta_last_first"] = 0.0
        out["bright_amp"] = 0.0
        out["bright_slope"] = 0.0

    return out


def align_and_concat(train_parts: list[pd.DataFrame], test_parts: list[pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Concatenate parts (must be dataframes with matching row index) and align columns train/test.
    """
    train_x = pd.concat(train_parts, axis=1)
    test_x = pd.concat(test_parts, axis=1)

    train_x, test_x = train_x.align(test_x, join="outer", axis=1, fill_value=0)
    return train_x, test_x


def clean_matrix(X: pd.DataFrame) -> pd.DataFrame:
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    return X


def get_submission_ids(test_df: gpd.GeoDataFrame, n: int) -> pd.Series:
    """
    Determine the Id column for submission.
    Preference: an explicit 'Id' column; else use index if it looks like Id; else 1..n.
    """
    if "Id" in test_df.columns:
        return test_df["Id"]
    # Some geojson are saved with Id as index name or similar
    if test_df.index.name in ("Id", "id"):
        return pd.Series(test_df.index, index=test_df.index)
    # Fallback: Kaggle often expects 1..N
    return pd.Series(np.arange(1, n + 1), index=test_df.index)


# =========================
# Main
# =========================
def main():
    # ---- Load
    train_gdf = gpd.read_file("train.geojson")
    test_gdf = gpd.read_file("test.geojson")

    train_gdf = safe_geometry(train_gdf)
    test_gdf = safe_geometry(test_gdf)

    # ---- Target
    if "change_type" not in train_gdf.columns:
        raise KeyError("Training file must contain 'change_type' column.")

    y = train_gdf["change_type"].map(CHANGE_TYPE_MAP)
    if y.isna().any():
        missing = train_gdf.loc[y.isna(), "change_type"].unique()
        raise ValueError(f"Unknown labels found in change_type: {missing}")

    y = y.astype(int)

    # ---- Ensure metric CRS for geometry features
    train_metric = ensure_metric_crs(train_gdf)
    test_metric = ensure_metric_crs(test_gdf)

    geom_train = build_geometry_features(train_metric)
    geom_test = build_geometry_features(test_metric)

    # ---- Urban & Geography types (robust to column naming)
    urban_col = pick_existing_column(train_gdf, ["urban_types", "urban_type", "urban"])
    geo_col = pick_existing_column(train_gdf, ["geogprahy_types", "geography_types", "geography_type", "geo_types"])

    urban_train = multi_hot_from_comma_series(train_gdf[urban_col], prefix="urban_")
    urban_test = multi_hot_from_comma_series(test_gdf[urban_col], prefix="urban_")

    geo_train = multi_hot_from_comma_series(train_gdf[geo_col], prefix="geo_")
    geo_test = multi_hot_from_comma_series(test_gdf[geo_col], prefix="geo_")

    # ---- Dates parsing (date1..date5)
    for i in range(1, 6):
        dcol = f"date{i}"
        if dcol in train_gdf.columns:
            train_gdf[dcol] = pd.to_datetime(train_gdf[dcol], format="%d-%m-%Y", errors="coerce")
        if dcol in test_gdf.columns:
            test_gdf[dcol] = pd.to_datetime(test_gdf[dcol], format="%d-%m-%Y", errors="coerce")

    status_train = build_status_features(train_gdf)
    status_test = build_status_features(test_gdf)

    # One-hot status_first/status_last and align
    first_train = pd.get_dummies(status_train["status_first"], prefix="status_first_")
    first_test = pd.get_dummies(status_test["status_first"], prefix="status_first_")
    first_train, first_test = first_train.align(first_test, join="outer", axis=1, fill_value=0)

    last_train = pd.get_dummies(status_train["status_last"], prefix="status_last_")
    last_test = pd.get_dummies(status_test["status_last"], prefix="status_last_")
    last_train, last_test = last_train.align(last_test, join="outer", axis=1, fill_value=0)

    status_train_num = status_train.drop(columns=["status_first", "status_last"])
    status_test_num = status_test.drop(columns=["status_first", "status_last"])

    # ---- RGB features
    rgb_train = build_rgb_features(train_gdf)
    rgb_test = build_rgb_features(test_gdf)

    # ---- Combine + align
    X_train, X_test = align_and_concat(
        train_parts=[geom_train, urban_train, geo_train, status_train_num, first_train, last_train, rgb_train],
        test_parts=[geom_test, urban_test, geo_test, status_test_num, first_test, last_test, rgb_test],
    )

    X_train = clean_matrix(X_train)
    X_test = clean_matrix(X_test)

    print("Shapes:", X_train.shape, y.shape, X_test.shape)

    # ---- CV select n_estimators using Kaggle metric (macro F1 == mean F1 here)
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    best_n = None
    best_score = -1.0

    for n in N_ESTIMATORS_GRID:
        model = RandomForestClassifier(
            n_estimators=n,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced",
        )
        scores = cross_val_score(model, X_train, y, scoring=MEAN_F1_SCORER, cv=cv, n_jobs=-1)
        print(f"n_estimators={n:<4} -> CV mean-F1: {scores.mean():.5f} (+/- {scores.std():.5f})")

        if scores.mean() > best_score:
            best_score = scores.mean()
            best_n = n

    print(f"\nBest n_estimators = {best_n} with CV mean-F1 = {best_score:.5f}")

    # ---- Train final model
    rf_final = RandomForestClassifier(
        n_estimators=best_n,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )
    rf_final.fit(X_train, y)

    preds = rf_final.predict(X_test).astype(int)
    print("Pred shape:", preds.shape)

    # ---- Save submission
    sub_ids = get_submission_ids(test_gdf, n=len(preds))
    submission = pd.DataFrame({"Id": sub_ids.values, "change_type": preds})

    submission.to_csv("rf_submission_mean_f1.csv", index=False)
    print("Saved:", "rf_submission_mean_f1.csv")


if __name__ == "__main__":
    main()
