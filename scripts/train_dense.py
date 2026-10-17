"""Model 2: dense neural network on the same tabular features as the LR.

Uses whichever feature set the logistic regression's CV picked (read from
results/logreg_cv.csv), so the two baselines always see the same inputs.
Distance and angle go in standardised, not spline-expanded: the hidden
layers can learn the curvature themselves.

Tuning mirrors the LR: 5-fold CV inside the training matches, grouped by
match. For each configuration and fold the net trains with early stopping
on the held-out fold; the configuration with the lowest mean validation log
loss wins. The final net is then trained on all training matches for the
median best epoch count across that configuration's folds.

No class weights and no oversampling. Both push predicted probabilities
toward 50/50, which wrecks calibration, and log loss and Brier are scored
on the real ~10% goal rate. The output bias starts at logit(goal rate)
instead, which gets the same faster start without distorting anything.

Backends
    keras    (default) the model for the report. Needs TensorFlow, so run
             it in Colab:  !python -m scripts.train_dense
    sklearn  MLPClassifier fallback that runs anywhere. sklearn has no
             dropout, so it tunes the L2 penalty instead. Writes its own
             preds file so the two can be compared side by side.

Writes
    results/preds_dense.csv          (or preds_dense_sklearn.csv)
    results/dense_cv.csv             (or dense_sklearn_cv.csv)

Run: python -m scripts.train_dense [--backend sklearn]
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from src.data import load_split
from src.evaluate import write_predictions
from src.features import make_preprocessor, tabular_frame

SEED = 4337
N_FOLDS = 5
MAX_EPOCHS = 300
PATIENCE = 20
BATCH_SIZE = 256
LEARNING_RATE = 1e-3

CONFIGS = {
    "keras": [{"width": w, "dropout": d} for w in (16, 32, 64) for d in (0.0, 0.3)],
    "sklearn": [{"width": w, "alpha": a} for w in (16, 32, 64) for a in (1e-4, 1e-2)],
}


# ---------------------------------------------------------------- keras ----

def train_keras(Xtr, ytr, cfg, Xva=None, yva=None, epochs=MAX_EPOCHS):
    """Train one net. Returns (predict_fn, val loss per epoch or None)."""
    import tensorflow as tf
    from tensorflow import keras

    keras.utils.set_random_seed(SEED)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass

    ytr = np.asarray(ytr, dtype=np.float32)
    if yva is not None:
        yva = np.asarray(yva, dtype=np.float32)
    base_rate = float(ytr.mean())
    model = keras.Sequential([
        keras.Input(shape=(Xtr.shape[1],)),
        keras.layers.Dense(cfg["width"], activation="relu"),
        keras.layers.Dropout(cfg["dropout"]),
        keras.layers.Dense(cfg["width"] // 2, activation="relu"),
        keras.layers.Dropout(cfg["dropout"]),
        keras.layers.Dense(1, activation="sigmoid", bias_initializer=keras.initializers.Constant(
            np.log(base_rate / (1 - base_rate)))),
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
                  loss="binary_crossentropy")

    fit_kwargs = {}
    if Xva is not None:
        fit_kwargs["validation_data"] = (Xva, yva)
        fit_kwargs["callbacks"] = [keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE, restore_best_weights=True)]
    hist = model.fit(Xtr, ytr, epochs=epochs, batch_size=BATCH_SIZE,
                     shuffle=True, verbose=0, **fit_kwargs)

    # No regularisation terms in the model, so Keras's val_loss is plain
    # binary cross-entropy: the same log loss sklearn computes.
    val_curve = hist.history.get("val_loss")
    return (lambda X: model.predict(X, batch_size=4096, verbose=0).ravel()), val_curve


# -------------------------------------------------------------- sklearn ----

def train_sklearn(Xtr, ytr, cfg, Xva=None, yva=None, epochs=MAX_EPOCHS):
    """Same contract as train_keras, using MLPClassifier one epoch at a time."""
    from sklearn.neural_network import MLPClassifier

    clf = MLPClassifier(hidden_layer_sizes=(cfg["width"], cfg["width"] // 2),
                        alpha=cfg["alpha"], batch_size=BATCH_SIZE,
                        learning_rate_init=LEARNING_RATE, random_state=SEED)
    val_curve, best, best_loss, wait = [], None, np.inf, 0
    for _ in range(epochs):
        clf.partial_fit(Xtr, ytr, classes=[0, 1])
        if Xva is None:
            continue
        loss = log_loss(yva, clf.predict_proba(Xva)[:, 1], labels=[0, 1])
        val_curve.append(loss)
        if loss < best_loss:
            best, best_loss, wait = copy.deepcopy(clf), loss, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    final = best if best is not None else clf
    return (lambda X: final.predict_proba(X)[:, 1]), (val_curve or None)


TRAINERS = {"keras": train_keras, "sklearn": train_sklearn}


# ------------------------------------------------------------------ main ----

def chosen_feature_set(path="results/logreg_cv.csv"):
    cv = pd.read_csv(path)
    return cv.loc[cv["cv_log_loss"].idxmin(), "feature_set"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=list(TRAINERS), default="keras")
    args = ap.parse_args()
    train_fn = TRAINERS[args.backend]
    suffix = "" if args.backend == "keras" else f"_{args.backend}"

    y = np.load("data/shots.npz")["y"].astype(int)
    with open("data/meta.json", encoding="utf-8") as fh:
        meta = json.load(fh)
    train, test, laliga = load_split(meta)
    features = tabular_frame(meta)
    groups = np.array([m["match_id"] for m in meta])
    feature_set = chosen_feature_set()
    print(f"backend {args.backend}, feature set {feature_set}")

    tr_idx = np.where(train)[0]
    folds = list(GroupKFold(n_splits=N_FOLDS).split(tr_idx, groups=groups[tr_idx]))

    rows = []
    for i, cfg in enumerate(CONFIGS[args.backend]):
        losses, epochs = [], []
        for fit_rows, val_rows in folds:
            fit_rows, val_rows = tr_idx[fit_rows], tr_idx[val_rows]
            prep = make_preprocessor(feature_set, "linear").fit(features.iloc[fit_rows])
            Xf = prep.transform(features.iloc[fit_rows]).astype(np.float32)
            Xv = prep.transform(features.iloc[val_rows]).astype(np.float32)
            _, curve = train_fn(Xf, y[fit_rows], cfg, Xv, y[val_rows])
            losses.append(min(curve))
            epochs.append(int(np.argmin(curve)) + 1)
        rows.append({**cfg, "cv_log_loss": np.mean(losses), "cv_log_loss_sd": np.std(losses),
                     "median_best_epoch": int(np.median(epochs))})
        print(f"[{i + 1}/{len(CONFIGS[args.backend])}] {cfg}  CV log loss "
              f"{rows[-1]['cv_log_loss']:.4f}  best epochs {epochs}", flush=True)

    cv_table = pd.DataFrame(rows)
    out = Path("results")
    cv_table.to_csv(out / f"dense{suffix}_cv.csv", index=False)

    best = cv_table.loc[cv_table["cv_log_loss"].idxmin()]
    cfg = {k: float(best[k]) for k in CONFIGS[args.backend][0]}
    cfg["width"] = int(cfg["width"])
    n_epochs = int(best["median_best_epoch"])
    print(f"\nchosen: {cfg}, training on all {len(tr_idx)} training shots for {n_epochs} epochs")

    prep = make_preprocessor(feature_set, "linear").fit(features.iloc[tr_idx])
    Xtr = prep.transform(features.iloc[tr_idx]).astype(np.float32)
    predict, _ = train_fn(Xtr, y[tr_idx], cfg, epochs=n_epochs)

    held_out = np.where(test | laliga)[0]
    p = predict(prep.transform(features.iloc[held_out]).astype(np.float32))
    split_labels = np.where(test[held_out], "test", "laliga")
    path = out / f"preds_dense{suffix}.csv"
    write_predictions(path, held_out, meta, split_labels, p)
    print(f"wrote {path}. Run python -m scripts.compare to score it.")


if __name__ == "__main__":
    main()
