"""
Tune XGBoost on the V3 features: geometry, context, and status history.

1. Hyperparameter search
   Split the labelled polygons into 80% training and 20% validation.
   Compare the baseline settings from xgboost_v3.py with 12 randomly sampled
   configurations. For every candidate, including the baseline, choose the
   number of boosting rounds by monitoring validation macro F1.

   Stop after 100 consecutive rounds without a new best validation macro F1,
   or after 1,500 rounds in total. Keep the configuration and round count
   that achieved the highest validation macro F1.

   In an earlier experiment, early stopping on weighted log loss selected
   about 40 rounds and gave a macro F1 of 0.497, compared with 0.541 for
   the 500-round baseline. Weighted log loss is sensitive to the probability
   assigned to each true class, while macro F1 uses the predicted classes.
   This script monitors macro F1 because it is the competition metric.

2. Five-fold evaluation
   Fix the selected hyperparameters and number of boosting rounds. Evaluate
   them on the same five stratified folds used for the Random Forest and
   the baseline XGBoost model. Each polygon receives one out-of-fold prediction.

   The tuning data are reused in this evaluation, so the final score may be
   optimistic. Nested cross-validation would repeat the search inside each
   training fold and keep its outer validation fold separate from tuning.

Outputs:
    outputs/xgb_tuning_essais.csv       Validation results for every candidate.
    outputs/xgb_meilleurs_params.json   Selected hyperparameters and round count.
    outputs/resultats_xgboost_tuned.csv Overall and per-class out-of-fold F1.
"""

import json
import time

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterSampler, StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from xgboost.callback import EarlyStopping

# Reuse the feature pipeline, class labels, and fold settings from the previous models.
from random_forest import (
    CHANGE_TYPE_MAP,
    DATA_DIR,
    OOF_FOLDS,
    OUT_DIR,
    RANDOM_STATE,
    VERSIONS,
    build_features,
    select_version,
)
from xgboost_v3 import XGB_PARAMS

VERSION = 3       # Use geometry, context, and temporal features.
N_ITER = 12       # Try 12 random configurations in addition to the baseline.
MAX_TREES = 1500  # Cap boosting rounds per trial. Each round builds one tree per class.
PATIENCE = 100    # Allow 100 rounds without a new best validation macro F1.

# Sample combinations of these five hyperparameters.
SEARCH_SPACE = {
    "max_depth": [4, 6, 8, 10],           # Maximum depth of each tree.
    "learning_rate": [0.05, 0.1, 0.2],    # How much each round adjusts the class scores.
    "min_child_weight": [1, 5, 10],       # Minimum sum of Hessians required in a child node.
    "subsample": [0.7, 0.8, 1.0],        # Fraction of training rows sampled per round.
    "colsample_bytree": [0.6, 0.8, 1.0], # Fraction of features sampled per tree.
}

# Keep the split method, multiclass objective, CPU settings, and seed fixed.
FIXED = dict(
    tree_method="hist",
    objective="multi:softprob",
    n_jobs=-1,
    random_state=RANDOM_STATE,
)


def f1_macro(y_true, y_score):
    """Return validation macro F1 for early stopping."""
    # Each row contains six class probabilities. Take the most likely class
    # for each polygon, then average the six class F1 scores equally.
    return f1_score(y_true, np.argmax(y_score, axis=1), average="macro")


def main():
    # Start the timer, create the output folder, and load the labelled polygons.
    t0 = time.time()
    OUT_DIR.mkdir(exist_ok=True)
    train_gdf = gpd.read_file(DATA_DIR / "train.geojson")

    # Convert the target classes to numeric IDs and build the V3 feature table once.
    y = train_gdf["change_type"].map(CHANGE_TYPE_MAP).astype(int).to_numpy()
    X = select_version(build_features(train_gdf, VERSIONS[VERSION][1]), VERSION)
    print(f"Features: {X.shape} in {time.time() - t0:.0f}s")

    # ---- 1. Compare hyperparameters on one fixed 80/20 split. ----

    # Train every candidate on the same 80% and score it on the same 20%.
    # Stratification keeps class proportions similar in both subsets.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # Give rare classes more weight during training. Use only the training
    # subset to calculate these weights. Validation macro F1 stays unweighted.
    w_fit = compute_sample_weight("balanced", y_fit)

    # Copy the five baseline settings. min_child_weight is omitted in
    # xgboost_v3.py, so use its default value of 1.
    baseline = {k: XGB_PARAMS.get(k, 1) for k in SEARCH_SPACE}

    # Trial 0 uses the baseline settings. Early stopping also tunes its round count.
    candidates = [baseline] + list(
        ParameterSampler(SEARCH_SPACE, n_iter=N_ITER, random_state=RANDOM_STATE)
    )

    trials = []
    print(f"\n=== Search: {len(candidates)} configurations (trial 0 uses baseline settings) ===")

    for i, params in enumerate(candidates):
        t = time.time()

        # Start a fresh model and a fresh early-stopping counter for this trial.
        model = XGBClassifier(
            **params,
            **FIXED,
            n_estimators=MAX_TREES,
            eval_metric=f1_macro,
            callbacks=[
                EarlyStopping(
                    rounds=PATIENCE,
                    metric_name="f1_macro",
                    maximize=True,    # A higher macro F1 is better.
                    save_best=False,  # Keep later trees too. predict() uses the best round.
                )
            ],
        )

        # Learn from X_fit. After each round, evaluate macro F1 on X_val.
        model.fit(
            X_fit,
            y_fit,
            sample_weight=w_fit,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        # Score the predictions at the best round reached by this candidate.
        f1 = f1_score(y_val, model.predict(X_val), average="macro")

        # best_iteration starts at zero, so add one to get the number of rounds.
        trials.append({
            "essai": i,
            **params,
            "n_arbres": model.best_iteration + 1,
            "f1_macro_val": f1,
            "duree_s": time.time() - t,
        })
        print(
            f"  [{i:>2}] {params} -> {model.best_iteration + 1:>4} rounds, "
            f"validation F1 {f1:.4f} ({time.time() - t:.0f}s)"
        )

    # Rank candidates by validation macro F1 and save the full comparison.
    trials = pd.DataFrame(trials).sort_values("f1_macro_val", ascending=False)
    trials.to_csv(OUT_DIR / "xgb_tuning_essais.csv", index=False, float_format="%.4f")
    best = trials.iloc[0]

    # Convert values from the pandas results row back to Python numbers.
    best_params = {
        k: int(best[k]) if k in ("max_depth", "min_child_weight") else float(best[k])
        for k in SEARCH_SPACE
    }

    # Fix the winning round count so every evaluation fold uses the same model settings.
    best_params["n_estimators"] = int(best["n_arbres"])
    (OUT_DIR / "xgb_meilleurs_params.json").write_text(json.dumps(best_params, indent=2))
    print(
        f"\nBest configuration (trial {int(best['essai'])}): {best_params}  "
        f"validation F1 {best['f1_macro_val']:.4f}"
    )

    # ---- 2. Evaluate the selected configuration on five folds. ----

    # Use the same split settings as the previous models so the folds match.
    cv = StratifiedKFold(n_splits=OOF_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # Reserve one prediction slot for every labelled polygon.
    oof = np.zeros_like(y)
    print(f"\n=== {OOF_FOLDS}-fold evaluation of the selected configuration ===")

    for k, (tr, va) in enumerate(cv.split(X, y), 1):
        t = time.time()

        # Train on four folds with the selected round count and no early stopping.
        # Recalculate class weights using only the polygons in those four folds.
        model = XGBClassifier(**best_params, **FIXED)
        model.fit(
            X.iloc[tr],
            y[tr],
            sample_weight=compute_sample_weight("balanced", y[tr]),
        )

        # Predict the held-out fold and write each prediction to its original position.
        oof[va] = model.predict(X.iloc[va])
        print(
            f"  Fold {k}/{OOF_FOLDS}: "
            f"macro F1 {f1_score(y[va], oof[va], average='macro'):.4f} "
            f"({time.time() - t:.0f}s)"
        )

    # Pool predictions from all five folds, then compute overall and per-class F1.
    per_class = f1_score(y, oof, average=None)
    row = {
        "modele": "XGBoost réglé",
        "version": f"V{VERSION}",
        "f1_macro": f1_score(y, oof, average="macro"),
        **{f"f1_{name}": s for name, s in zip(CHANGE_TYPE_MAP, per_class)},
    }

    # Save the scores for comparison with the baseline XGBoost and Random Forest.
    pd.DataFrame([row]).to_csv(
        OUT_DIR / "resultats_xgboost_tuned.csv", index=False, float_format="%.4f"
    )
    print(f"\nOut-of-fold macro F1: {row['f1_macro']:.4f}")
    print(pd.Series(per_class, index=list(CHANGE_TYPE_MAP)).round(3).to_string())
    print(f"\nTotal: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()