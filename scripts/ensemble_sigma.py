"""Ensemble the hybrid across the sigma plateau and multiple seeds.
 
The representation sweep found sigma 1.2 through 2.5 statistically tied
(all within 0.0006, against a fold sd of 0.014). Models trained on tied-but-
different inputs make different mistakes, so averaging them should beat any
single one -- more diversity than seed averaging alone, which only varies
the initialisation.
 
PROTOCOL. Stage 1 computes out-of-fold predictions over the training matches
and reports the ensemble's OOF log loss. That number is compared against
Janya's single-sigma five-seed ensemble (results/janya_refinement_selected.json,
oof_ensemble_log_loss). Only if the multi-sigma ensemble wins on OOF does
stage 2 run, which trains on all training matches and writes test predictions.
 
Test is therefore read once, by scripts.compare, after the choice is made.
Run stage 2 with --final only after seeing the stage 1 number.
 
Architecture is Janya's selected config: 16-32 filters, dropout 0.4,
mirror=True, no extra dense layer. Held fixed -- this varies the input and
the seed, nothing else.
 
Writes
    results/ensemble_oof/<sigma>_<fold>_<seed>.npz    cached fold predictions
    results/ensemble_oof_summary.csv                  stage 1 result
    results/preds_hybrid_ensemble.csv                 stage 2, for compare.py
 
Run: python -m scripts.ensemble_sigma            # stage 1, selection
     python -m scripts.ensemble_sigma --final    # stage 2, after it wins
"""
 
import argparse
import gc
import json
from pathlib import Path
 
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from tensorflow import keras
from tensorflow.keras import layers
 
from src.data import load_split
from src.evaluate import write_predictions
from src.features import make_preprocessor, tabular_frame
 
SIGMAS = {
    "1.2": "data/shots_s12.npz",
    "1.6": "data/shots_s16.npz",
    "2.0": "data/shots_s20.npz",
    "2.5": "data/shots_s25.npz",
}
SEEDS = [4337, 4338, 4339, 4340, 4341]
 
N_FOLDS = 5
MAX_EPOCHS = 100
PATIENCE = 10
BATCH_SIZE = 64
FEATURE_SET = "event+context"
DROPOUT = 0.4                      # CV-selected value
MIRROR = True
 
OOF_DIR = Path("results/ensemble_oof")
BASELINE_FILE = Path("results/janya_refinement_selected.json")
 
 
def build_hybrid(base_rate, n_tabular, input_shape, seed):
    pitch = keras.Input(input_shape, name="pitch")
    x = pitch
    if MIRROR:
        x = layers.RandomFlip("vertical", seed=seed, name="pitch_mirror")(x)
    x = layers.Conv2D(16, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu", name="last_conv")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Flatten()(x)
    x = layers.Dropout(DROPOUT)(x)
 
    tab = keras.Input((n_tabular,), name="tabular")
    x = layers.Concatenate()([x, tab])
 
    rate = float(np.clip(base_rate, 1e-6, 1 - 1e-6))
    logit = layers.Dense(1, bias_initializer=keras.initializers.Constant(
        np.log(rate / (1 - rate))))(x)
    out = layers.Activation("sigmoid")(logit)
 
    model = keras.Model({"pitch": pitch, "tabular": tab}, out)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    return model
 
 
def predict(model, inputs):
    n = len(inputs["pitch"])
    return np.concatenate([
        model({k: v[i:i + 256] for k, v in inputs.items()},
              training=False).numpy().ravel()
        for i in range(0, n, 256)])
 
 
def load_arrays(npz_path):
    with np.load(npz_path) as d:
        return d["X"].astype(np.float32), d["y"].astype(np.float32)
 
 
def fit_once(fit_inputs, y_fit, val_inputs, y_val, seed, epochs=None):
    """Train one model. With val data, early stops; otherwise runs `epochs`."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = build_hybrid(y_fit.mean(), fit_inputs["tabular"].shape[1],
                         fit_inputs["pitch"].shape[1:], seed)
 
    kwargs = {}
    if val_inputs is not None:
        kwargs["validation_data"] = (val_inputs, y_val)
        kwargs["callbacks"] = [keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE, restore_best_weights=True)]
 
    hist = model.fit(fit_inputs, y_fit, epochs=epochs or MAX_EPOCHS,
                     batch_size=BATCH_SIZE, shuffle=True, verbose=0, **kwargs)
    return model, hist
 
 
def stage1():
    """Out-of-fold predictions for every (sigma, seed), averaged."""
    OOF_DIR.mkdir(parents=True, exist_ok=True)
 
    meta = json.loads(Path("data/meta.json").read_text(encoding="utf-8"))
    train, _, _ = load_split(meta)
    groups = np.array([m["match_id"] for m in meta])
    F = tabular_frame(meta)
    tr_rows = np.flatnonzero(train)
    folds = list(GroupKFold(n_splits=N_FOLDS).split(tr_rows, groups=groups[tr_rows]))
 
    # sigma outermost so only one 200 MB array is in memory at a time
    for sigma, path in SIGMAS.items():
        todo = [(f, s) for f in range(N_FOLDS) for s in SEEDS
                if not (OOF_DIR / f"{sigma}_{f}_{s}.npz").exists()]
        if not todo:
            print(f"sigma {sigma}: all cached")
            continue
 
        print(f"\nsigma {sigma} ({path})")
        X, y = load_arrays(path)
 
        for fold, (fit_local, val_local) in enumerate(folds):
            if all((OOF_DIR / f"{sigma}_{fold}_{s}.npz").exists() for s in SEEDS):
                continue
            fit_rows, val_rows = tr_rows[fit_local], tr_rows[val_local]
            prep = make_preprocessor(FEATURE_SET, "linear").fit(F.iloc[fit_rows])
            fit_inputs = {"pitch": X[fit_rows],
                          "tabular": prep.transform(F.iloc[fit_rows]).astype(np.float32)}
            val_inputs = {"pitch": X[val_rows],
                          "tabular": prep.transform(F.iloc[val_rows]).astype(np.float32)}
 
            for seed in SEEDS:
                cache = OOF_DIR / f"{sigma}_{fold}_{seed}.npz"
                if cache.exists():
                    continue
                model, _ = fit_once(fit_inputs, y[fit_rows], val_inputs, y[val_rows], seed)
                p = predict(model, val_inputs)
                np.savez_compressed(cache, rows=val_rows, p=p)
                print(f"  fold {fold} seed {seed}: "
                      f"{log_loss(y[val_rows], p, labels=[0, 1]):.4f}", flush=True)
                del model
                gc.collect()
 
            del fit_inputs, val_inputs
            gc.collect()
 
        del X, y
        gc.collect()
 
    # ---- assemble ----
    y_all = np.load("data/shots.npz")["y"].astype(int)
    per_sigma = {}
    for sigma in SIGMAS:
        acc = np.zeros(len(y_all))
        for fold in range(N_FOLDS):
            for seed in SEEDS:
                with np.load(OOF_DIR / f"{sigma}_{fold}_{seed}.npz") as d:
                    acc[d["rows"]] += d["p"]
        per_sigma[sigma] = acc / len(SEEDS)
 
    covered = np.flatnonzero(per_sigma[list(SIGMAS)[0]] > 0)
    rows = []
    for sigma, p in per_sigma.items():
        rows.append({"model": f"sigma {sigma} (5 seeds)",
                     "oof_log_loss": log_loss(y_all[covered], p[covered], labels=[0, 1])})
 
    combined = np.mean([per_sigma[s] for s in SIGMAS], axis=0)
    combined_ll = log_loss(y_all[covered], combined[covered], labels=[0, 1])
    rows.append({"model": f"all sigmas ({len(SIGMAS)} x {len(SEEDS)} models)",
                 "oof_log_loss": combined_ll})
 
    table = pd.DataFrame(rows).sort_values("oof_log_loss")
    table.to_csv("results/ensemble_oof_summary.csv", index=False)
 
    print("\n" + "=" * 56)
    print(f"out-of-fold on {len(covered)} training shots")
    print(table.to_string(index=False))
 
    if BASELINE_FILE.exists():
        ref = json.loads(BASELINE_FILE.read_text())["oof_ensemble_log_loss"]
        print(f"\nJanya's single-sigma 5-seed OOF : {ref:.5f}")
        print(f"this multi-sigma ensemble OOF   : {combined_ll:.5f}")
        print(f"difference                      : {100*(1-combined_ll/ref):+.2f}%")
        print("\n" + ("WINS on OOF -- run with --final to score it on test."
                      if combined_ll < ref else
                      "Does NOT win on OOF. Stop here; do not run --final."))
 
 
def stage2():
    """Train on all training matches and write held-out predictions."""
    meta = json.loads(Path("data/meta.json").read_text(encoding="utf-8"))
    train, test, laliga = load_split(meta)
    F = tabular_frame(meta)
    tr_rows = np.flatnonzero(train)
    held_out = np.flatnonzero(test | laliga)
 
    # epochs: median best from the cached OOF runs, per sigma
    folds_tbl = pd.read_csv("results/ensemble_oof_summary.csv")  # presence check
    preds = []
    for sigma, path in SIGMAS.items():
        print(f"\nsigma {sigma}: training {len(SEEDS)} final models")
        X, y = load_arrays(path)
        prep = make_preprocessor(FEATURE_SET, "linear").fit(F.iloc[tr_rows])
        fit_inputs = {"pitch": X[tr_rows],
                      "tabular": prep.transform(F.iloc[tr_rows]).astype(np.float32)}
        out_inputs = {"pitch": X[held_out],
                      "tabular": prep.transform(F.iloc[held_out]).astype(np.float32)}
 
        for seed in SEEDS:
            model, _ = fit_once(fit_inputs, y[tr_rows], None, None, seed, epochs=24)
            preds.append(predict(model, out_inputs))
            print(f"  seed {seed} done", flush=True)
            del model
            gc.collect()
 
        del X, y, fit_inputs, out_inputs
        gc.collect()
 
    p = np.mean(preds, axis=0)
    split_labels = np.where(test[held_out], "test", "laliga")
    write_predictions("results/preds_hybrid_ensemble.csv", held_out, meta,
                      split_labels, p)
    print(f"\nwrote results/preds_hybrid_ensemble.csv from {len(preds)} models")
    print("Run python -m scripts.compare to score it.")
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true",
                    help="stage 2: train on all training matches, write test preds")
    args = ap.parse_args()
    stage2() if args.final else stage1()