"""
Train XGBoost on the V3 features: geometry, context, and status history.

Use the same features and five stratified folds as the V3 Random Forest
to compare the two models on the same held-out polygons.

The Random Forest averages predictions from 300 trees trained independently.
XGBoost builds trees in successive rounds. Each round adjusts the class
scores learned so far to reduce the training loss.

Give rare classes more weight during training. For each fold, compute one
weight per training polygon from the class frequencies in that fold.

Usage:
    python3 xgboost_v3.py         # Run 5-fold evaluation and create the submission.
    python3 xgboost_v3.py --fast  # Skip evaluation and create the submission.
"""

import argparse
import time

import geopandas as gpd
import matplotlib

# Save plots as PNG files without opening a window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

# Reuse the Random Forest feature pipeline, class labels, and fold settings.
from random_forest import (
    CHANGE_TYPE_MAP,
    DATA_DIR,
    OOF_FOLDS,
    OUT_DIR,
    RANDOM_STATE,
    VERSIONS,
    build_features,
    feature_group,
    select_version,
)

VERSION = 3  # Geometry, context, and temporal features.

XGB_PARAMS = dict(
    n_estimators=500,           # Run 500 boosting rounds, with one tree per class per round.
    learning_rate=0.1,          # Apply 10% of each new tree's correction to the class scores.
    max_depth=8,                # Allow at most eight splits along a path in each tree.
    subsample=0.8,              # Sample about 80% of the available training rows per round.
    colsample_bytree=0.8,       # Sample about 80% of the feature columns for each tree.
    tree_method="hist",         # Group feature values into bins to test fewer split points.
    objective="multi:softprob", # Estimate a probability for each of the six classes.
    eval_metric="mlogloss",     # Multiclass log loss. The script computes macro F1 separately.
    n_jobs=-1,                  # Use all available CPU cores.
    random_state=RANDOM_STATE,  # Make the random sampling reproducible.
)


def make_model():
    """Create a fresh XGBoost classifier with the settings above."""
    return XGBClassifier(**XGB_PARAMS)


def per_class_report(y, pred):
    """Build one results row with macro F1 and a separate F1 for each class."""
    # average=None returns one score per class, ordered by numeric class ID.
    per_class = f1_score(y, pred, average=None)

    # The class names in CHANGE_TYPE_MAP are expected to follow the same order.
    return {
        "modele": "XGBoost",
        "version": f"V{VERSION}",
        "f1_macro": f1_score(y, pred, average="macro"),
        **{f"f1_{name}": s for name, s in zip(CHANGE_TYPE_MAP, per_class)},
    }


def save_importance(model, feature_names):
    """Save a chart showing feature importance by group."""
    # Get the average gain from splits that used each feature.
    gain = model.get_booster().get_score(importance_type="gain")

    # Match each feature to its gain. Features never used in a split receive zero.
    imp = pd.DataFrame({"Variable": feature_names})
    imp["Importance"] = imp["Variable"].map(gain).fillna(0.0)

    # Scale the feature scores to sum to one, then add them up within each group.
    imp["Importance"] /= imp["Importance"].sum()
    imp["Group"] = imp["Variable"].apply(feature_group)
    group_imp = imp.groupby("Group")["Importance"].sum().sort_values(ascending=False)

    # Print the most important groups first.
    print("\n=== Feature importance by group (average gain) ===")
    print(group_imp.round(4).to_string())

    # Draw a horizontal bar for each group, with the largest bar at the top.
    plt.figure(figsize=(10, 6))
    group_imp.sort_values().plot(kind="barh")
    plt.title("XGBoost V3 — feature importance by group")
    plt.xlabel("Share of summed feature average gains")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "importance_familles_XGB_V3.png", dpi=150)
    plt.close()


def main():
    # Read the optional --fast flag. The final model is trained in both modes.
    parser = argparse.ArgumentParser(description="XGBoost on V3 features")
    parser.add_argument("--fast", action="store_true", help="skip out-of-fold evaluation")
    args = parser.parse_args()
    print(f"=== XGBoost — V{VERSION} {VERSIONS[VERSION][0]} ===")

    # Start the timer, create the output folder, and load the polygon datasets.
    t0 = time.time()
    OUT_DIR.mkdir(exist_ok=True)
    train_gdf = gpd.read_file(DATA_DIR / "train.geojson")
    test_gdf = gpd.read_file(DATA_DIR / "test.geojson")
    print(f"Data loaded in {time.time() - t0:.0f}s")

    # Convert each training polygon's change type into its numeric class ID.
    y = train_gdf["change_type"].map(CHANGE_TYPE_MAP).astype(int).to_numpy()

    # Build the same V3 features for the training and test polygons.
    families = VERSIONS[VERSION][1]
    X_train = build_features(train_gdf, families)
    X_test = build_features(test_gdf, families)

    # If an encoded category appears in only one dataset, add it to the other with zeros.
    X_train, X_test = X_train.align(X_test, join="outer", axis=1, fill_value=0)

    # Keep the V3 columns and put them in the same order in both datasets.
    X_train = select_version(X_train, VERSION)
    X_test = X_test[X_train.columns]
    print(f"Features ready after {time.time() - t0:.0f}s | X_train {X_train.shape}")

    if not args.fast:
        # Use the same five stratified folds as in the Random Forest comparison.
        cv = StratifiedKFold(n_splits=OOF_FOLDS, shuffle=True, random_state=RANDOM_STATE)

        # Reserve one slot per training polygon for its out-of-fold prediction.
        oof = np.zeros_like(y)

        # tr contains the training row positions; va contains the held-out row positions.
        for k, (tr, va) in enumerate(cv.split(X_train, y), 1):
            t = time.time()
            model = make_model()

            # Fit on four folds. Compute class weights using only those training rows.
            model.fit(
                X_train.iloc[tr],
                y[tr],
                sample_weight=compute_sample_weight("balanced", y[tr]),
            )

            # Predict the held-out fold and store each result in its original row position.
            oof[va] = model.predict(X_train.iloc[va])

            # Report macro F1 for this fold alone.
            print(
                f"  Fold {k}/{OOF_FOLDS}: "
                f"macro F1 {f1_score(y[va], oof[va], average='macro'):.4f} "
                f"({time.time() - t:.0f}s)"
            )

        # Every training polygon now has one prediction from a model that held it out.
        # Pool those predictions to compute one overall macro F1 and one F1 per class.
        row = per_class_report(y, oof)
        print(f"\n=== Out-of-fold F1 ({OOF_FOLDS} folds) — {time.time() - t0:.0f}s ===")
        print(f"Macro F1: {row['f1_macro']:.4f} (Kaggle metric)")
        print(classification_report(y, oof, target_names=list(CHANGE_TYPE_MAP), digits=3))

        # Save the scores for comparison with the V3 Random Forest.
        pd.DataFrame([row]).to_csv(
            OUT_DIR / "resultats_xgboost_v3.csv", index=False, float_format="%.4f"
        )

    # Train a fresh model on all labelled polygons, using weights from the full training set.
    model = make_model()
    model.fit(X_train, y, sample_weight=compute_sample_weight("balanced", y))
    save_importance(model, X_train.columns)

    # Predict one change type per test polygon, preserving the original row order.
    preds = model.predict(X_test)

    # Write the Kaggle submission with IDs starting at zero.
    out = OUT_DIR / "submission_xgb_v3.csv"
    pd.DataFrame({"Id": np.arange(len(preds)), "change_type": preds}).to_csv(out, index=False)
    print(f"\nSubmission: outputs/{out.name} ({len(preds)} rows) — total {time.time() - t0:.0f}s")


# Run the pipeline when this file is executed directly.
if __name__ == "__main__":
    main()