"""Rank input representations with the architecture held fixed.
 
Runs Janya's hybrid (janya_spatial_v1, mirror=True, dropout=0.3) over the
same 5 match-grouped folds for every dataset variant, and reports mean CV
log loss. The architecture, folds, seeds, batch size and early stopping are
identical across variants, so the only thing that differs is the input.
 
This answers "which representation is best for a fixed model", not "which
representation is best". A variant that loses here might win once the
architecture is tuned for it -- we don't have time to search jointly, so
the two searches run in parallel and the winners get combined at the end.
 
Selection happens on CV inside the training matches only. Test and La Liga
are never touched here.
 
Per-fold results are cached in results/repr_cv/, so interrupting and
re-running is cheap.
 
Run: python -m scripts.compare_representations
"""
 
import gc
import json
from pathlib import Path
 
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from tensorflow import keras
from tensorflow.keras import layers
 
from src.data import load_split
from src.features import make_preprocessor, tabular_frame
 
SEED = 4337
N_FOLDS = 5
MAX_EPOCHS = 100
PATIENCE = 10
BATCH_SIZE = 64
FEATURE_SET = "event+context"
CFG = {"mirror": True, "dropout": 0.3}        # Janya's selected config
 
# The variants to rank. Keep the first one as the control: it is the current
# representation, rebuilt under the new rasterizer code. If it does not come
# out level with Janya's published 0.2714, something in the refactor moved.
VARIANTS = [
    ("counts (control)",   "data/shots.npz"),
    ("counts, clip 3",     "data/shots_clip3.npz"),
    ("blobs s=0.5",        "data/shots_s05.npz"),
    ("blobs s=0.8",        "data/shots_s08.npz"),
    ("blobs s=1.2",        "data/shots_s12.npz"),
    ("blobs s=1.6",        "data/shots_s16.npz"),
    ("blobs s=2.0",        "data/shots_s20.npz"),
    ("blobs s=2.5",        "data/shots_s25.npz"),
    ("blobs s=0.8, x>=70", "data/shots_s08_x70.npz"),
]
 
RUN_DIR = Path("results/repr_cv")
 
 
# --------------------------------------------------------------- model ----
# Lifted from notebooks/04_cnn_janya.ipynb, with the input shape made a
# parameter so crop variants work.
 
def build_spatial(cfg, base_rate, n_tabular, input_shape):
    pitch = keras.Input(input_shape, name="pitch")
    x = pitch
    if cfg["mirror"]:
        # Mirrors across the pitch width (the row axis is y), so a flipped
        # shot is still a valid shot with the same label.
        x = layers.RandomFlip("vertical", seed=SEED, name="pitch_mirror")(x)
    x = layers.Conv2D(16, 3, padding="same", activation="relu", name="conv1")(x)
    x = layers.MaxPooling2D(2, name="pool1")(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu", name="last_conv")(x)
    x = layers.MaxPooling2D(2, name="pool2")(x)
    x = layers.Flatten(name="spatial_features")(x)
    x = layers.Dropout(cfg["dropout"], name="dropout")(x)
 
    tab = keras.Input((n_tabular,), name="tabular")
    x = layers.Concatenate(name="combine")([x, tab])
 
    rate = float(np.clip(base_rate, 1e-6, 1 - 1e-6))
    logit = layers.Dense(1, name="goal_logit",
                         bias_initializer=keras.initializers.Constant(
                             np.log(rate / (1 - rate))))(x)
    out = layers.Activation("sigmoid", name="xg")(logit)
 
    model = keras.Model({"pitch": pitch, "tabular": tab}, out, name="hybrid")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    return model
 
 
def make_dataset(inputs, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((inputs, labels))
    if training:
        ds = ds.shuffle(len(labels), seed=SEED, reshuffle_each_iteration=True)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    return ds.batch(BATCH_SIZE).with_options(options).prefetch(1)
 
 
def predict_xg(model, inputs):
    n = len(inputs["pitch"])
    return np.concatenate([
        model({k: v[i:i + 256] for k, v in inputs.items()},
              training=False).numpy().ravel()
        for i in range(0, n, 256)])
 
 
# ---------------------------------------------------------------- data ----
 
def meta_path_for(npz_path):
    """build_dataset names meta after the dataset, except the default file."""
    stem = Path(npz_path).with_suffix("")
    sidecar = stem.with_name(stem.name + "_meta.json")
    return sidecar if sidecar.exists() else Path("data/meta.json")
 
 
def load_variant(npz_path):
    with np.load(npz_path) as d:
        X = d["X"].astype(np.float32)
        y = d["y"].astype(np.float32)
    meta = json.loads(meta_path_for(npz_path).read_text(encoding="utf-8"))
 
    assert len(X) == len(y) == len(meta), f"{npz_path}: lengths disagree"
    assert np.isfinite(X).all() and (X >= 0).all(), f"{npz_path}: bad values"
    # Every shot contributes exactly one shooter's worth of mass, whether
    # that is one cell or a normalised blob.
    assert np.allclose(X[..., 0].sum(axis=(1, 2)), 1.0, atol=1e-3), \
        f"{npz_path}: shooter channel does not sum to 1"
    return X, y, meta
 
 
# ---------------------------------------------------------------- main ----
 
def run_variant(label, npz_path):
    X, y, meta = load_variant(npz_path)
    train, _, _ = load_split(meta)
    groups = np.array([m["match_id"] for m in meta])
    F = tabular_frame(meta)
    tr_rows = np.flatnonzero(train)
 
    folds = list(GroupKFold(n_splits=N_FOLDS).split(tr_rows, groups=groups[tr_rows]))
    slug = Path(npz_path).stem
 
    records = []
    for fold, (fit_local, val_local) in enumerate(folds):
        cached = RUN_DIR / f"{slug}_{fold}.json"
        if cached.exists():
            records.append(json.loads(cached.read_text()))
            print(f"  fold {fold}: reused", flush=True)
            continue
 
        fit_rows, val_rows = tr_rows[fit_local], tr_rows[val_local]
        assert not set(groups[fit_rows]) & set(groups[val_rows])
 
        prep = make_preprocessor(FEATURE_SET, "linear").fit(F.iloc[fit_rows])
        fit_inputs = {"pitch": X[fit_rows],
                      "tabular": prep.transform(F.iloc[fit_rows]).astype(np.float32)}
        val_inputs = {"pitch": X[val_rows],
                      "tabular": prep.transform(F.iloc[val_rows]).astype(np.float32)}
 
        keras.backend.clear_session()
        keras.utils.set_random_seed(SEED + fold)
        model = build_spatial(CFG, y[fit_rows].mean(),
                              fit_inputs["tabular"].shape[1], X.shape[1:])
 
        history = model.fit(
            make_dataset(fit_inputs, y[fit_rows], training=True),
            validation_data=make_dataset(val_inputs, y[val_rows]),
            epochs=MAX_EPOCHS,
            callbacks=[keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=PATIENCE, restore_best_weights=True)],
            verbose=0, shuffle=False)
 
        p_val = predict_xg(model, val_inputs)
        record = dict(variant=label, dataset=npz_path, fold=fold,
                      shape=list(X.shape[1:]),
                      best_epoch=int(np.argmin(history.history["val_loss"])) + 1,
                      val_log_loss=float(log_loss(y[val_rows], p_val, labels=[0, 1])))
        cached.write_text(json.dumps(record, indent=2))
        records.append(record)
        print(f"  fold {fold}: {record['val_log_loss']:.4f} "
              f"(epoch {record['best_epoch']})", flush=True)
 
        del model, fit_inputs, val_inputs, history
        gc.collect()
 
    del X, y
    gc.collect()
    return records
 
 
def main():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
 
    all_records = []
    for label, npz_path in VARIANTS:
        if not Path(npz_path).exists():
            print(f"\n{label}: {npz_path} missing, skipping")
            continue
        print(f"\n{label}  ({npz_path})")
        all_records += run_variant(label, npz_path)
 
    if not all_records:
        raise SystemExit("No variants found. Build them first.")
 
    cv = pd.DataFrame(all_records)
    cv.to_csv("results/repr_cv_folds.csv", index=False)
 
    summary = (cv.groupby("variant", as_index=False)
                 .agg(cv_log_loss=("val_log_loss", "mean"),
                      cv_sd=("val_log_loss", "std"),
                      median_best_epoch=("best_epoch", "median"))
                 .sort_values("cv_log_loss"))
    summary.to_csv("results/repr_cv_summary.csv", index=False)
 
    print("\n" + "=" * 60)
    print(summary.to_string(index=False))
 
    # Both variants ran on the same folds, so compare them paired rather than
    # against the pooled sd -- that is far tighter and is what decides a winner.
    control = cv[cv.variant == VARIANTS[0][0]].set_index("fold")["val_log_loss"]
    print("\nPaired against the control, per fold:")
    for label, _ in VARIANTS[1:]:
        other = cv[cv.variant == label].set_index("fold")["val_log_loss"]
        if other.empty:
            continue
        diff = control - other                      # positive = variant better
        wins = int((diff > 0).sum())
        print(f"  {label:22s} mean {diff.mean():+.4f}  "
              f"wins {wins}/{len(diff)} folds")
 
 
if __name__ == "__main__":
    main()