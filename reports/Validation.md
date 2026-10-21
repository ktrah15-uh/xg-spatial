# Review checks

- All original notebook execution cells completed without a stored error; the optional dense rerun cell was skipped.
- The original CV included all 20 planned fits. Recorded best epochs and log losses matched their saved histories.
- Both spatial prediction files contained 2,700 unique held-out row IDs, finite probabilities in [0, 1], 1,878 test rows, and 822 La Liga rows.
- Their row IDs, match IDs, and split labels aligned with the saved reference predictions and committed split.
- Shared source scripts and the split in the uploaded run were unchanged from the supplied repository ZIP.
- The shorter notebook preserves the training, prediction, and original Grad-CAM code and numerical outputs. Only setup, documentation, and post-run diagnostics were changed.
- The six selected Grad-CAM examples were reconstructed from the public source matches using the original rasterizer. Their labels matched the saved example records, and their saved-model probabilities agreed with the CSVs within 0.00002.
- Gradients were nonzero; raw goal CAMs were nonpositive. The additional no-goal maps were generated from the negative raw maps, equivalent to targeting the negative goal logit.
- The post-run diagnostic ran successfully with TensorFlow 2.20.0 and scikit-learn 1.6.1. Original training used TensorFlow 2.21.0. Predictions were checked within tolerance rather than claimed bit-identical across runtimes.
- Training curves, calibration plot, original CAMs, and both additional CAM figures were visually inspected.
- Saved models and original prediction CSVs are byte-identical to those uploaded by Janya. No retraining or test-based tuning was done during review.

Limits: the full shot dataset was not included in the upload, so the complete test metric calculation was not independently rerun. Its saved comparison output is retained as the completed run's result. The cleaned notebook has not been trained end-to-end again. Dense-model integration and the group's choice of one reference configuration remain outstanding.
