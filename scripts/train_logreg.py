"""Model 1: logistic regression on tabular features.

All tuning happens inside the training matches with 5-fold cross-validation
grouped by match, so test and La Liga are never looked at until the end.
What gets tuned:
    feature set   geometry / event / event+context  (see src/features.py)
    geometry      linear or spline-expanded distance and angle
    C             inverse L2 strength, 11 values from 1e-3 to 1e2

Writes
    results/preds_logreg.csv        test + La Liga predictions (shared format)
    results/logreg_cv.csv           CV log loss for every configuration
    results/logreg_ablation.csv     each feature set refit and scored on test,
                                    for the report only, not for choosing
    results/logreg_coefficients.csv coefficients of the chosen model

Run: python -m scripts.train_logreg
"""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline

from src.data import load_split
from src.evaluate import scores, write_predictions
from src.features import FEATURE_SETS, make_preprocessor, tabular_frame

C_GRID = np.logspace(-3, 2, 11)
N_FOLDS = 5


def make_model(feature_set, geometry, C=1.0):
    return Pipeline([
        ("prep", make_preprocessor(feature_set, geometry)),
        ("lr", LogisticRegression(C=C, max_iter=5000)),
    ])


def main():
    y = np.load("data/shots.npz")["y"].astype(int)
    with open("data/meta.json", encoding="utf-8") as fh:
        meta = json.load(fh)
    train, test, laliga = load_split(meta)
    features = tabular_frame(meta)
    groups = np.array([m["match_id"] for m in meta])

    Xtr, ytr, gtr = features[train], y[train], groups[train]
    cv = GroupKFold(n_splits=N_FOLDS)

    rows = []
    for fs, geo in product(FEATURE_SETS, ["linear", "spline"]):
        search = GridSearchCV(make_model(fs, geo), {"lr__C": C_GRID},
                              scoring="neg_log_loss", cv=cv, n_jobs=-1)
        search.fit(Xtr, ytr, groups=gtr)
        best = search.best_index_
        rows.append({
            "feature_set": fs,
            "geometry": geo,
            "C": search.best_params_["lr__C"],
            "cv_log_loss": -search.cv_results_["mean_test_score"][best],
            "cv_log_loss_sd": search.cv_results_["std_test_score"][best],
        })
        print(f"{fs:14s} {geo:6s}  C={rows[-1]['C']:<8.3g} "
              f"CV log loss {rows[-1]['cv_log_loss']:.4f} (sd {rows[-1]['cv_log_loss_sd']:.4f})")

    cv_table = pd.DataFrame(rows)
    out = Path("results")
    cv_table.to_csv(out / "logreg_cv.csv", index=False)

    chosen = cv_table.loc[cv_table["cv_log_loss"].idxmin()]
    print(f"\nchosen by CV: {chosen.feature_set} / {chosen.geometry} / C={chosen.C:.3g}")

    # Ablation for the report: the best geometry and C for each feature set,
    # refit on all training matches and scored on test. Chosen before this
    # by CV, so reading the test numbers here doesn't change any decision.
    ablation = []
    for fs in FEATURE_SETS:
        r = cv_table[cv_table.feature_set == fs].sort_values("cv_log_loss").iloc[0]
        m = make_model(fs, r.geometry, r.C).fit(Xtr, ytr)
        s = scores(y[test], m.predict_proba(features[test])[:, 1])
        ablation.append({"feature_set": fs, "geometry": r.geometry, "C": r.C,
                         "cv_log_loss": r.cv_log_loss, **{f"test_{k}": v for k, v in s.items()}})
    pd.DataFrame(ablation).to_csv(out / "logreg_ablation.csv", index=False)

    model = make_model(chosen.feature_set, chosen.geometry, chosen.C).fit(Xtr, ytr)

    held_out = np.where(test | laliga)[0]
    p = model.predict_proba(features.iloc[held_out])[:, 1]
    split_labels = np.where(test[held_out], "test", "laliga")
    write_predictions(out / "preds_logreg.csv", held_out, meta, split_labels, p)

    names = model.named_steps["prep"].get_feature_names_out()
    coefs = pd.DataFrame({"feature": names, "coef": model.named_steps["lr"].coef_[0]})
    coefs.to_csv(out / "logreg_coefficients.csv", index=False)

    for name, mask in [("test", test), ("laliga", laliga)]:
        s = scores(y[mask], model.predict_proba(features[mask])[:, 1])
        print(f"{name:7s} log loss {s['log_loss']:.4f}  Brier {s['brier']:.4f}  "
              f"ECE {s['ece']:.4f}  AUC {s['auc']:.3f}  (n={s['n']}, goals={s['goals']})")
    print(f"\nwrote {out/'preds_logreg.csv'}")


if __name__ == "__main__":
    main()
