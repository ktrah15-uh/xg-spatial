"""Does logistic regression with explicit relational features close the gap
to StatsBomb?

Selection is on grouped 5-fold CV within the training matches. Test is scored
once at the end, for the feature sets fixed before looking at it.

Run: python -m scripts.ablation_spatial
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import load_split
from src.evaluate import paired_bootstrap, scores
from src.features import make_preprocessor, tabular_frame

C_GRID = np.logspace(-3, 2, 11)
SPATIAL = ["n_in_cone", "d_nearest_def", "keeper_off_line",
           "keeper_lateral", "keeper_seen"]


def main():
    y = np.load("data/shots.npz")["y"].astype(int)
    meta = json.loads(Path("data/meta.json").read_text(encoding="utf-8"))
    train, test, laliga = load_split(meta)
    groups = np.array([m["match_id"] for m in meta])

    base = tabular_frame(meta)
    sp = pd.read_csv("results/spatial_features.csv").set_index("row").sort_index()
    assert len(sp) == len(base), "spatial features out of sync with meta"

    results, preds = [], {}
    for name, use_spatial in [("event+context", False),
                              ("event+context+relational", True)]:
        if use_spatial:
            X = pd.concat([base.reset_index(drop=True),
                           sp[SPATIAL].reset_index(drop=True)], axis=1)
            pre = make_preprocessor("event+context", "linear")
            # the new columns are numeric; impute the ~5% missing keeper values
            from sklearn.compose import ColumnTransformer
            pre = ColumnTransformer([
                ("base", make_preprocessor("event+context", "linear"),
                 list(base.columns)),
                ("spatial", Pipeline([("imp", SimpleImputer(strategy="median")),
                                      ("sc", StandardScaler())]), SPATIAL),
            ])
        else:
            X = base
            pre = make_preprocessor("event+context", "linear")

        pipe = Pipeline([("prep", pre), ("lr", LogisticRegression(max_iter=5000))])
        search = GridSearchCV(pipe, {"lr__C": C_GRID}, scoring="neg_log_loss",
                              cv=GroupKFold(n_splits=5), n_jobs=-1)
        search.fit(X[train], y[train], groups=groups[train])

        cv = -search.best_score_
        model = search.best_estimator_
        row = {"features": name, "C": search.best_params_["lr__C"], "cv_log_loss": cv}
        for split_name, mask in [("test", test), ("laliga", laliga)]:
            p = model.predict_proba(X[mask])[:, 1]
            s = scores(y[mask], p)
            row[f"{split_name}_log_loss"] = s["log_loss"]
            row[f"{split_name}_auc"] = s["auc"]
            preds[(name, split_name)] = p
        results.append(row)
        print(f"{name:28s} CV {cv:.4f}  test {row['test_log_loss']:.4f}  "
              f"AUC {row['test_auc']:.3f}", flush=True)

    tbl = pd.DataFrame(results)
    tbl.to_csv("results/spatial_ablation.csv", index=False)

    # how much of the StatsBomb gap does this close?
    sb = np.array([m["statsbomb_xg"] for m in meta])
    print("\n" + "=" * 62)
    for split_name, mask in [("test", test), ("laliga", laliga)]:
        idx = np.where(mask)[0]
        plain = tbl.loc[0, f"{split_name}_log_loss"]
        rel = tbl.loc[1, f"{split_name}_log_loss"]
        sb_ll = scores(y[mask], sb[mask])["log_loss"]
        gap = plain - sb_ll
        closed = (plain - rel) / gap * 100 if gap > 0 else float("nan")
        print(f"\n== {split_name} ==")
        print(f"  logreg (event+context)      {plain:.4f}")
        print(f"  + relational features       {rel:.4f}   "
              f"({100*(1-rel/plain):+.2f}% vs plain)")
        print(f"  StatsBomb xG                {sb_ll:.4f}")
        print(f"  share of the gap closed     {closed:.0f}%")
        b = paired_bootstrap(y[idx], preds[("event+context", split_name)],
                             preds[("event+context+relational", split_name)],
                             groups[idx])
        print(f"  bootstrap: {100*b['rel_reduction']:+.2f}% "
              f"[{100*b['ci_low']:+.2f}, {100*b['ci_high']:+.2f}], "
              f"p(worse) = {b['p_new_worse']:.3f}")


if __name__ == "__main__":
    main()