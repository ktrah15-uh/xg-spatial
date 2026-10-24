# Model Architecture

The CNN used Killian's player-position grids as inputs. Each grid had 40 rows, 32 columns, and four channels for the shooter, teammates, opponents, and goalkeeper. Cell values were kept as player counts so crowded cells still represented multiple players.

The network had two 3 × 3 convolution layers with ReLU activation and 16 and 32 filters. Each convolution layer was followed by 2 × 2 max pooling. The resulting features were flattened, passed through dropout with a rate of 0.3, and connected to a sigmoid output giving the probability of a goal. The CNN had 7,793 trainable parameters.

The hybrid used the same convolution layers and concatenated the flattened spatial features, after dropout, with Dami's tabular features before the output layer. It had 7,821 parameters. Its 28 tabular inputs came from standardized distance and angle, encoded shot categories, and event/context flags. The selected feature set was `event+context`. StatsBomb xG was only a benchmark, not a model input. The context flags include one-on-one and open-goal annotations, so the baseline already contains some information about spatial context.

Both models used Adam with a learning rate of 0.001, binary cross-entropy, and batches of 64. The output bias started at the training goal-rate logit. No class weights or oversampling were used. The architectures built on Killian's initial CNN/hybrid experiments; the tabular preprocessing and evaluation functions came from Dami's code.

We compared each model with and without pitch mirroring using five-fold cross-validation grouped by match within the training set. Mirroring reflected positions across the pitch's lengthwise centerline. In the arrays this reversed rows, rather than columns, because rows represent pitch y. The selected tabular features were unchanged by this reflection. Augmentation was only active during training.

Early stopping monitored validation log loss with patience 10 and a maximum of 100 epochs. Mirroring was selected for both models. Each final model was then trained from scratch on all 7,533 training shots, using the median best epoch count across its selected CV folds: 15 epochs for the CNN and 12 for the hybrid. Preprocessing was fitted within each training fold and then refitted on the full training set for the final hybrid.

# Results

Mirroring reduced average CV log loss from 0.2821 to 0.2781 for the CNN and from 0.2751 to 0.2714 for the hybrid. These were training-set validation results, separate from the final test scores.

| Set | Model | Log loss | Brier | ECE | AUC |
|---|---|---:|---:|---:|---:|
| Test | Logistic regression (rerun) | 0.2751 | 0.0795 | 0.0156 | 0.8049 |
| Test | CNN | 0.2900 | 0.0833 | 0.0097 | 0.7777 |
| Test | Hybrid | 0.2778 | 0.0797 | 0.0225 | 0.7998 |
| Test | StatsBomb | 0.2599 | 0.0753 | 0.0197 | 0.8350 |
| La Liga | Logistic regression (rerun) | 0.3220 | 0.0944 | 0.0273 | 0.7662 |
| La Liga | CNN | 0.3306 | 0.0946 | 0.0379 | 0.7464 |
| La Liga | Hybrid | 0.3199 | 0.0917 | 0.0307 | 0.7606 |
| La Liga | StatsBomb | 0.2982 | 0.0876 | 0.0199 | 0.8074 |

Lower log loss, Brier, and ECE are better; higher AUC is better. Test included 1,878 shots with 200 goals. La Liga included 822 shots with 102 goals. Dense-network results still need to be added from the group's prediction files.

Neither spatial model met the proposal's 3% test log-loss improvement target. Relative to logistic regression, the CNN's reduction was −5.44% (95% match-bootstrap interval −9.29% to −2.05%), meaning it performed worse. The hybrid's reduction was −1.00% (−4.16% to 1.79%), so it was close to the baseline but did not show a clear improvement. Its test Brier score was also slightly worse. The CNN had a lower test ECE, but that did not translate into better log loss or ranking performance.

On the unseen La Liga competition, the hybrid's log loss was slightly lower than logistic regression's: a 0.64% relative reduction. Its interval, −3.26% to 4.90%, included zero, so the advantage was uncertain. Its Brier score improved, while ECE and AUC were worse. The CNN and hybrid predicted average La Liga xG of 0.0936 and 0.1003, below the observed goal rate of 0.1241. This shows underprediction in aggregate on the held-out competition.

The CV training curves showed training loss continuing to fall after validation loss had flattened or worsened. This was consistent with overfitting and supported using early stopping. Training loss included dropout, while validation loss did not, so a lower validation curve early in training was not itself an error.

Grad-CAM was applied to the last convolution layer using the pre-sigmoid goal score. The original positive goal-directed maps were blank for all six selected examples. Follow-up checks reproduced their saved probabilities within 0.00002 and found nonzero gradients but nonpositive raw CAM values; ReLU therefore removed the signal. Additional maps targeting the negative goal logit, labeled “toward no goal,” showed activity around occupied regions, including the shooter and nearby players. These maps do not establish that the model learned defensive blocking or causality. Global gradient averaging can lose spatial detail with a Flatten head, and each map was normalized independently. The blank goal maps remain an interpretation limitation rather than evidence that spatial inputs were unused.

Overall, the hybrid performed better than the image-only CNN, but this experiment did not establish an improvement over the tabular baseline. Limited sample size, sparse grids, incomplete player visibility, and the small architecture search are possible limitations, not proven explanations. StatsBomb remained a useful reference, but differences in its training data and model prevent treating its advantage as a controlled estimate of the value of spatial information.

# Group integration note

This run selected a spline logistic model with C=0.3162 using training CV. The earlier group table used a linear model with C=1 and test log loss 0.2783. The original and rerun geometry-only and event-only test scores match, but their CV scores differ. The cause of that CV difference has not been established. Do not silently combine the two reference configurations or reuse confidence intervals against a different reference.

For the final group table, verify data row alignment, combine Dami's dense and reference prediction CSVs with the two spatial prediction CSVs, and run the shared comparison once with the agreed reference. The table above describes the completed October 21 run; no models were retuned after seeing its test scores.
