# Paired MARCO experiment on SPair

Use the pinned commit for each run. The command below runs two independent fits on a single CUDA GPU. The target machine has 96 GB of GPU memory and supports BF16. Place the private configuration at `/marimo/KLTN_DRIVE_PRIVATE.env` and run from the pinned checkout.

```bash
bash tools/molab.sh all spair fields-paired-02
```

The command starts a detached worker and follows its log. Ctrl+C stops the viewer. Repeating the command in the same live session reattaches. After a reset, restore the private file, clone the same commit and use the same run ID. The worker restores verified files, skips completed arms and resumes from the last backed-up epoch or test shard. A partially trained epoch can be lost. Keep one active session per run ID. To view an existing log only, use `bash tools/molab.sh tail spair fields-paired-02`.

## Research question

Does the learned positional field improve localization of landmarks absent from SPair training labels while preserving precision on familiar landmarks?

The earlier [fields-joint-01](fields.md) comparison disabled the branch after training. Its visual model had never optimized the visual score alone. An independently trained control is necessary to measure the effect of adding the branch during training.

In the saved epoch-five checkpoint, all 77 trainable tensors differed from their seed-17 initial values. All nine initially zero adapter up projections were nonzero. A CPU check of four training images at 630 px found identical DINO outputs with the split and direct paths in float32. On these two image pairs, the mean absolute field differences between 32 and 512 Jacobi iterations were 0.0132 and 0.0236. This checks numerical behavior on a small sample and cannot establish the cause of the PCK shortfall.

| Arm | Training | Evaluation |
| --- | --- | --- |
| joint | Fresh MARCO and positional fields optimized together from the first batch | Fused score and visual score with fusion disabled, at the same checkpoint |
| control | Fresh MARCO trained independently without a field network or field losses | Visual score at its own best validation checkpoint |

Both arms start from pretrained DINOv2 ViT-L/14 register weights. The runner verifies identical initial task-specific visual tensors by SHA-256. Each arm has independent optimizer state, an independent EMA teacher and a separate best checkpoint. The control reads only the joint initialization digest for the equality check. Neither arm loads a correspondence checkpoint from another experiment.

## Matched protocol

- Frozen backbone. Train all nine adapters and two upsampling blocks, totaling 17,882,624 parameters. The joint arm adds 246,201 parameters. No task parameter is cached. Only the first 15 frozen transformer blocks are cached.
- Seed 17. Eight epochs per arm. Each epoch covers 53,340 directed pairs and 371,616 annotated correspondences, shuffled across categories in 4,445 steps of 12 pairs. Both arms use the same order and the same IDs for dense mining.
- The visual EMA teacher attempts mining once per directed pair **over the eight epochs**. Every batch has one or two candidates. The teacher may retain different pseudo-labels as the two visual models evolve. The flow miner uses dataset masks, mutual matches, Delaunay interpolation, K-means, the anchor filter and 100–300 retained matches per successful pair. The upstream training loop attempts every pair each epoch. The paper used SAM masks. This is a matched experimental control with a reduced mining budget.
- Sparse supervision follows the upstream 15 × 15 Gaussian objective, including fractional sampling, probability floor and border mask. Sigma starts at 3.5, stays fixed for 1,000 steps and reaches 1 at step 12,000. Training uses 630 px. Evaluation uses 840 px to match E0.
- AdamW with zero weight decay. Constant learning rates of 1e-4 for MARCO, 3e-4 for the field network and 1e-3 for fusion strength. Gradient clipping at 0.1 per group. The log checks the optimizer parameter set, gradient connections and actual parameter motion. Adapter up projections are zero at initialization, so some downstream gradients only start after the first update.
- Each arm selects its own highest validation pair PCK@0.05 over 5,384 pairs. The earliest epoch wins ties. Test data never select weights. SPair-71k test has 12,234 directed pairs. SPair-U uses new landmarks on 8,254 of these pairs. PCK is averaged over directed pairs and reported in percent at 0.01, 0.05 and 0.10 of the target box's longer side.

## Joint objective

Eight fields use learned soft poles and positive symmetric conductances. Block elimination solves `(L + diag(a + b)) p = b` on the 28 × 28 grid. It eliminates one row at a time with 28 × 28 systems and back-substitutes, with gradients through each solve. A spatially constant bias on pole logits cancels under spatial softmax and is omitted.

The fused score subtracts the learned strength times mean squared field discrepancy from the MARCO dot product. For both sparse CE and dense L2, the joint model averages the visual-only and fused objectives. This preserves a direct gradient for visual matching. Auxiliary terms are field CE (0.25), appearance consistency (4), geometric equivariance (4) and field diversity (0.4). At inference, the model uses images and source queries. Training masks and target landmarks are unnecessary.

## Reading results

Results are under `KLTNRUNS/marco/runs/spair/fields-paired-02`. Each arm has `history.json`, `best.pt`, `latest.pt`, `metrics.json`, `summary.json`, test shards and a completion manifest. Checkpoint transfers run during the following epoch. The final root manifest is `DONE.json`. The live log is `/marimo/marco/logs/spair/fields-paired-02.log`.

Read the root `summary.json` after both arms finish.

| Key | Interpretation in percentage points |
| --- | --- |
| joint_minus_control_pp | Total effect of the joint method relative to the matched standalone visual baseline |
| joint.joint_minus_visual_pp | Effect of switching on fusion at inference on the joint weights |
| visual_only_minus_control_pp | Difference between the visual branch trained jointly and the independent visual model |
| joint_minus_E0_pp and control_minus_E0_pp | Distance from the published checkpoint evaluated under the E0 protocol |

Inspect `unseen`, `spair`, `shared_old` and `unseen_no_tv` together. A smaller seen-to-unseen gap alone could result from worse seen-keypoint localization. One seed is exploratory. The experiment measures the complete joint package, including auxiliary losses. It cannot isolate the individual contribution of each implementation change.

For local regression tests run `python -m unittest discover -s tests -v` and `python tests/test_launch.py` in a Linux environment with the dependencies in `tools/requirements.txt`, PyTorch, torchvision and rclone.
