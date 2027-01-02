# Conservative exchange of MARCO training matches

Use `bash tools/molab.sh all spair anchor-repair-01` in the pinned checkout on a BF16 CUDA GPU. The private file belongs at `/marimo/KLTN_DRIVE_PRIVATE.env`. The worker detaches and tails its log. Ctrl+C stops the viewer. Repeating the command reattaches or resumes from the latest verified epoch. Keep the session alive and run only one session for this ID.

## Motivation

The previous reliability model improved SPair-71k while losing accuracy on new landmarks in the same task. The following are historical test scores at PCK@0.05 in percent.

| Run | SPair-71k | SPair-U unseen |
| --- | ---: | ---: |
| Historical matched control | 76.67056 | 41.85539 |
| Released checkpoint, E0 evaluation | 77.11735 | 41.58826 |
| fields-paired-02 joint | 76.43818 | 42.20485 |
| anchor-quality-01 | 77.36064 | 40.75097 |

In epoch two of anchor-quality-01, 961,704 of 1,986,899 selected matches had failed the original filter on the masked bank. Rejection alone does not prove an error. Far points received 77.26% of the weight for 77.81% of the count. This motivates testing smaller changes to the supervision set while preserving the original training anchors and the number of near and far samples.

The archived validation audit has 11,508 withheld keypoints across 5,384 directions. The filter kept 5,336 and got 4,140 correct. Under the exchange rule below, 53 replacements are possible in 52 directions. The expected number of correct proposals removed is 7.5 and the expected number recovered is 41.5, giving 78.2234% vs 77.5862% precision on selected probes. This is an offline diagnostic with the old teacher. Sparse held-out locations differ from dense training pixels. Neither number predicts student test PCK.

## One fit

1. Start from DINOv2 ViT-L/14 reg4 with fresh MARCO task parameters and a fresh 1,025-parameter quality head. Check visual initialization against the seed-17 control. Use 7 epochs, the control's 8-epoch mining schedule, 12 directed pairs per step and 4,445 optimizer steps per epoch. Keep the [previous reliability features and replay](anchor-quality.md).
2. On a scheduled pair, compute EMA feature maps and mutual image matches once. Build a full flow with all train landmarks for student supervision. Use the original filter, minimum of 100 surviving matches and uniform draw of up to 300 matches. Retain these unchanged for the first 1,000 steps.
3. After warm-up, score the draw and a uniform sample of rejected proposals, up to 1,200 total. Split at 10% of the longer resized source-box side from the nearest source anchor. Within each band of this pair, exchange a randomly ordered accepted point scoring below 0.5 for a randomly ordered rejected point scoring at least 0.5. Exhaust the smaller pool. Keep all other points. This preserves both counts exactly. Use equal loss weights. Scores are estimates and may be miscalibrated.
4. Independently interpolate, cluster and filter using a subset of the landmarks, without access to the withheld targets. Share only the image-derived features and pre-annotation mutual matches. Label valid proposals at hidden source positions by target PCK@0.05. Jointly update the visual model with sparse CE and dense L2, and the head with BCE on detached evidence. The visual teacher tracks the student by EMA. The extra interpolation and clustering cost training time. The student uses the original visual inference path.
5. Select the best epoch by SPair validation PCK@0.05. Evaluate that student on SPair-71k and SPair-U. After testing, read archived summaries and per-pair prediction errors from two pinned manifests for the three trained references. A checksum failure stops comparison. The new test scores are already saved in `quality/summary.json` and can be reused on retry.

## Decision

Inspect `summary.json` under `KLTNRUNS/marco/runs/spair/anchor-repair-01`. Start with `comparisons.control.paired.new@0.05` and check `old@0.05` for a cost on SPair-71k. The old and new keys denote original and unseen landmark types. Also compare against `fields_joint` and `anchor_quality`. Confidence intervals resample unordered pairs 3,000 times. They omit seed uncertainty and dependency across pairs sharing images. This is exploratory work using a previously inspected test split.

Check `quality/history.json` for actual exchanges, far exchanges and changed pairs. The sparse diagnostic in `validation_probes.within_pair_exchange` computes the exact expectation for uniform swaps of the available masked probes in each direction and distance bin. The aggregate uses each bin's mean hit rate times the number exchanged. It does not simulate dense sampling or the minimum of 100 matches. A gain confined to the probe would be insufficient evidence of improved transfer.
