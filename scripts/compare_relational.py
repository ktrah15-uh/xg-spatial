"""Is the CNN finding the same structure as the hand-crafted features?

Refits logistic regression with the three relational features, writes its
predictions in the shared format, then compares them against the hybrid:
correlation, disagreement, and whether averaging the two beats either.

High correlation => the CNN learned what the features encode.
Low correlation  => they are complementary and a blend should win.

Run: python -m scripts.compare_relational
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import load_split
from src.evaluate import paired_bootstrap, scores, write_predictions
from src.features import make_preprocessor, tabular_frame

SPATIAL = ["n_in_cone", "d_nearest_def", "keeper_off_line",
           "keeper_lateral", "keeper_seen"]
BEST_C = None          # filled from results/spatial_ablation.csv


def main():
    y = np.load("data/shots.npz")["y"].astype(int)
    meta = json.loads(Path("data/meta.json").read_text(encoding="utf-8"))
    train, test, laliga = load_split(meta)
    groups = np.array([m["match_id"] for m in meta])

    base = tabular_frame(meta)
    sp = pd.read_csv("results/spatial_features.csv").set_index("row").sort_index()
    X = pd.concat([base.reset_index(drop=True),
                   sp[SPATIAL].reset_index(drop=True)], axis=1)

    abl = pd.read_csv("results/spatial_ablation.csv")
    C = float(abl.loc[abl.features.str.contains("relational"), "C"].iloc[0])
    print(f"using C = {C:.4g} from the CV search")

    pre = ColumnTransformer([
        ("base", make_preprocessor("event+context", "linear"), list(base.columns)),
        ("spatial", Pipeline([("imp", SimpleImputer(strategy="median")),
                              ("sc", StandardScaler())]), SPATIAL),
    ])
    model = Pipeline([("prep", pre),
                      ("lr", LogisticRegression(C=C, max_iter=5000))])
    model.fit(X[train], y[train])

    held = np.flatnonzero(test | laliga)
    p_rel = model.predict_proba(X.iloc[held])[:, 1]
    write_predictions("results/preds_logreg_relational.csv", held, meta,
                      np.where(test[held], "test", "laliga"), p_rel)
    print("wrote results/preds_logreg_relational.csv")

    hyb = pd.read_csv("results/preds_hybrid_janya.csv").set_index("row")["p"]
    p_hyb = hyb.loc[held].to_numpy()
    sb = np.array([m["statsbomb_xg"] for m in meta])[held]

    rel_s = pd.Series(p_rel, index=held)
    hyb_s = pd.Series(p_hyb, index=held)

    for name, mask in [("test", test), ("laliga", laliga)]:
        idx = np.flatnonzero(mask)
        a, b = rel_s.loc[idx].to_numpy(), hyb_s.loc[idx].to_numpy()
        blend = (a + b) / 2

        print(f"\n== {name} ==")
        print(f"  pearson(relational, hybrid)        {np.corrcoef(a, b)[0,1]:.3f}")
        print(f"  on the logit scale                 "
              f"{np.corrcoef(np.log(a/(1-a)), np.log(b/(1-b)))[0,1]:.3f}")
        print(f"  mean |difference| in xG            {np.abs(a-b).mean():.4f}")
        print(f"  logreg + relational   {scores(y[idx], a)['log_loss']:.4f}")
        print(f"  hybrid                {scores(y[idx], b)['log_loss']:.4f}")
        print(f"  50/50 blend           {scores(y[idx], blend)['log_loss']:.4f}")
        bb = paired_bootstrap(y[idx], b, blend, groups[idx])
        print(f"  blend vs hybrid: {100*bb['rel_reduction']:+.2f}% "
              f"[{100*bb['ci_low']:+.2f}, {100*bb['ci_high']:+.2f}], "
              f"p(worse) {bb['p_new_worse']:.3f}")


if __name__ == "__main__":
    main()