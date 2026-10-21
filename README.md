# xg-spatial

## Baselines and evaluation

Needs `data/shots.npz` and `data/meta.json` from `python -m scripts.build_dataset`.

```
python -m scripts.train_logreg     # model 1, ~15 s
python -m scripts.train_dense      # model 2, Keras: run in Colab
python -m scripts.compare          # scores every results/preds_*.csv
```

`scripts.train_dense --backend sklearn` runs the dense net without TensorFlow.

**Adding a model to the comparison.** Write `results/preds_<name>.csv` with
columns `row, match_id, split, p`, covering every test and La Liga shot
(`src.evaluate.write_predictions` does this). `scripts.compare` picks it up,
scores it against a constant floor (the training goal rate for every shot),
the logistic regression and StatsBomb's xG, and adds it to
`figures/reliability.png`.

**Rules every model follows**

- Tune only inside the training matches, with CV grouped by `match_id`.
  Test and La Liga are scored once, at the end.
- No class weights or oversampling. They break calibration, and the
  metrics are scored at the real goal rate.
- Metrics live in `src/evaluate.py`: log loss (primary), Brier, ECE with
  10 equal-count bins, AUC. The bootstrap resamples matches, not shots.
