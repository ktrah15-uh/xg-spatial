# Janya's CNN and hybrid contribution

This folder contains additions to the existing `xg-spatial` repository. It is not a replacement for the repository. Keep Killian's notebook and the shared source code.

## What is included

- `notebooks/04_cnn_janya.ipynb`: shorter notebook with the completed run outputs, training code, and Grad-CAM.
- `scripts/plot_gradcam_janya.py`: checked post-run goal/no-goal Grad-CAM figures using saved models; no retraining.
- `results/preds_cnn_janya.csv` and `results/preds_hybrid_janya.csv`: files Dami's comparison picks up automatically, each covering all 2,700 held-out shots.
- Other `results/janya_*` files: CV results, fold histories, recorded versions and hashes, selected settings, example details, and this run's reference/comparison snapshots.
- `models/`: the two trained models and fitted hybrid preprocessor.
- `figures/`: training curves, calibration, original goal maps, and the new two-target maps.
- `reports/Janya_Model_Architecture_and_Results.md`: report text based on this run, plus the reference-model integration note.
- `requirements-janya-recorded.txt`: recorded main package versions, separate from the group's requirements file.

## What changed after the Colab run

Setup no longer embeds a ZIP or mounts Drive automatically. The long walkthrough and automatic generated-notes/download cell were removed. Explanations are shorter. Training code and original numerical outputs were retained. A separate no-retraining diagnostic was added for the blank Grad-CAM maps. The six original goal maps were blank because the raw values were nonpositive, despite nonzero gradients. New no-goal maps are labeled as such; they are not substituted as goal evidence. Saved weights and prediction CSVs are unchanged.

The notebook's training and original figures ran in the submitted Colab notebook. The added diagnostic was checked separately on five reconstructed matches using the saved models. The cleaned notebook has syntax checks but has not had another end-to-end training run. That is intentional: formatting cleanup does not require a new model-selection experiment.

## Add to GitHub through the website

1. Extract `Janya_GitHub_Files.zip` in Downloads.
2. Open the group repository. In the branch selector currently showing `main`, type `janya-cnn-hybrid` and create that branch from `main`. If that name already exists, use it only if it is your intended branch; otherwise choose a new name.
3. At the repository root, choose **Add file → Upload files**.
4. Drag the CONTENTS of the extracted `Janya_GitHub_Files` folder into the upload area: `notebooks`, `scripts`, `results`, `figures`, `models`, `reports`, and the two root text files. Do not upload the outer `Janya_GitHub_Files` folder or the ZIP itself. Existing folders merge by path; the files here have new names and do not replace shared scripts or Killian's notebook.
5. Confirm the paths start with `notebooks/04_cnn_janya.ipynb`, etc., rather than `Janya_GitHub_Files/notebooks/...`.
6. Commit to your branch with message: `Add CNN and hybrid models, predictions, and Grad-CAM`.
7. Open a pull request from your branch into `main`. Describe the models, mirroring experiment, prediction files, and results. Ask the group to review the baseline configuration before merging. Do not merge until the group agrees.

Do not upload the original guided setup notebook, the raw download cache, or the dataset. This package already preserves the real run outputs in the shorter notebook. Opening it in Colab may ask for the project path; no retraining is needed just to review it or upload it.

## Local Git alternative

From an up-to-date local clone, create your branch, copy these contents into the repository root, then stage the new files. Check `git status` and the diff before committing. The group's `.gitignore` may ignore prediction/model files. If the group wants those committed, explicitly stage only the named files using `git add -f`; do not force-add the raw data or cache. The website upload route above does not require installing Git.

## Baseline issue to tell Dami and Killian

The rerun selected `event+context`, spline geometry, C=0.3162, with test log loss 0.2751. The earlier table used a linear reference, C=1, with test log loss 0.2783. This package does not replace their shared reference/comparison files. It includes snapshots prefixed `janya_`. Agree on one reference, verify row order/data hashes, and recompute the final combined comparison with Dami's dense predictions. The fold-level CV differences behind the changed selection have not been explained.

## Understand the main results

- Mirroring helped average CV loss for both models, so it was selected before test evaluation.
- On test, CNN loss was 0.2900 and hybrid loss 0.2778 versus the rerun logistic reference's 0.2751. The 3% improvement target was not met.
- On La Liga, hybrid loss was 0.3199 versus 0.3220. The small advantage was uncertain because its bootstrap interval included zero.
- A low-xG goal is a useful example to inspect, but one goal does not make a small probability invalid by itself.
- Blank positive goal Grad-CAM maps are a method limitation here. Nonzero no-goal maps do not prove the network understands defensive blocking.
- Your report should credit Killian's starter architecture and Dami's shared tools, and follow your course's policy for recording coding assistance.

## Running the notebook again

Run it from a checkout containing `src/`, `scripts/`, and the committed `results/split.json`. Install the group's requirements and TensorFlow. For the saved hybrid preprocessor, scikit-learn 1.6.1 is important. If needed, use the recorded version file in a separate environment; do not replace the group's environment without agreement.

The dataset is not included. Reuse the group's `data/shots.npz` and `data/meta.json`, or let the dataset cell build them. Keep the training/test/La Liga split unchanged. The CV cell resumes matching cached folds. A new environment or dataset generates a new CV signature. Run the final test comparison only after fixing all model choices.

For just the additional Grad-CAM figures:

```bash
python -m scripts.plot_gradcam_janya
```

This downloads only the five example matches, checks their row ordering and predictions, and writes two figures plus check records. The exact original metrics and prediction files remain unchanged.
