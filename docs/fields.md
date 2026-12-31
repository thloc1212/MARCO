# MARCO with intrinsic positional fields

These historical instructions apply to commit `a4b32802a14bc57363d7d1cbae8df77b857ce2b5`. See [the paired training protocol](paired.md) for the current launcher.

`fields-joint-01` jointly trains all correspondence parameters from their initial values on SPair-71k. Only the general-purpose DINOv2 ViT-L/14 register backbone uses pretrained weights. The run manifest excludes all SPair checkpoints. The adapters, upsampler, field network and score strength start fresh in one optimizer at step one. The dataset and backbone archives are shared with [E0–E4](molab.md). Results are separate.

## Launch and recover

Select a CUDA GPU in Molab and place the private configuration at `/marimo/KLTN_DRIVE_PRIVATE.env`. From the pinned checkout run

```bash
bash tools/molab.sh all spair fields-joint-01
```

The detached worker runs while the session is alive. Ctrl+C closes the live viewer. Repeat the same command to reattach, restore verified epoch checkpoints or skip a completed run. A reset during an epoch can cost that epoch. A reset during test can cost an incomplete shard. Only use one live session per run ID. To view an existing log without launching any work, use `bash tools/molab.sh tail spair fields-joint-01`.

## Design

Each image supplies its own DINOv2 patch features. A shared network predicts eight pairs of soft spatial reference regions and symmetric positive edge conductances on a 28 × 28 four-neighbour grid. Each pole has fixed total mass. For each channel, 32 differentiable Jacobi iterations approximately solve

```text
(L + diag(a + b)) p = b
```

Here L is the graph Laplacian. The two regions a and b pull the field toward zero and one respectively. The graph has no class templates. Matching subtracts a learned positive multiplier times the mean squared field difference from the original MARCO descriptor dot product. The decoder uses MARCO's Gaussian window and soft argmax. The branch takes image features alone. Each prediction uses only the two images and an independent source query. Masks, target annotations, reference triangles and category IDs are unnecessary for inference.

The objective combines supervised Gaussian cross-entropy on the joint score, dense soft-argmax L2, field-only correspondence, appearance invariance under partial texture erasure and color changes, geometric equivariance under a known affine warp, and a variance and decorrelation penalty. The respective weights are 1, 1, 0.25, 4, 4 and 0.4. Sparse target smoothing decreases from 3.5 to 1 grid cell.

An online teacher starts as a copy of the student and follows the visual weights by exponential moving average after each optimizer step. For efficiency, each step uniformly samples one directed pair from its image group for MARCO flow mining. All pairs in the group contribute to sparse supervision. The teacher uses train masks, Delaunay interpolation, K-means with initial K of 7 and MARCO's anchor filter. It samples up to 300 dense targets if at least 100 survive. Dense targets supervise the joint score. The log shows mean sampled points per step in `dense_points`. This approximates the original per-pair mining budget. Differences from the released baseline can reflect changes in training as well as the new fields.

## Fixed protocol

| Setting | Value |
| --- | --- |
| Trainable | Nine AdaptFormer adapters, upsampler, field head and scalar fusion strength |
| Trainable parameters | 18,128,841 including 246,217 new parameters |
| Frozen | Original DINOv2 ViT-L/14 register weights |
| Training | 8 epochs, 630 px, all 53,340 directed training pairs per epoch |
| Optimizer | AdamW, 5% warmup, cosine decay, gradient norm cap 0.1 |
| Peak learning rates | 1e-4 visual, 3e-4 field, 1e-3 strength |
| Seed | 17, reseeded by epoch for resume |
| Validation | 5,384 SPair validation pairs at 840 px after every epoch |
| Selection | Maximum validation PCK@0.05, earliest epoch wins ties |
| Test | Best checkpoint at 840 px on SPair-71k and SPair-U, per-pair PCK at 0.01, 0.05 and 0.10 |

The first 15 frozen blocks are cached in session memory for 997 train images. Each optimizer step groups existing pairs between two image subsets to reuse computation while updating all trainable parameters. With at least 48 GiB of GPU memory, groups contain up to 8 distinct images and 32 directed pairs. Two transformed images for the intervention losses also pass through the encoder. BF16 is used for training on supported GPUs. The harmonic solver and evaluation use float32.

## Results

Drive folder `KLTNRUNS/marco/runs/spair/fields-joint-01`. The log is at `/marimo/marco/logs/spair/fields-joint-01.log`.

- `config.json`, `environment.json`, `history.json` and `run.log` record the protocol, runtime and per-epoch validation results.
- `best.pt` stores the trainable weights at the best epoch. `latest.pt` includes optimizer state, teacher and student weights, the best state and history for resumption. Both files use fixed names. Uploads run in a worker thread during subsequent training. The last upload is checked before test.
- `summary.json` compares the joint model to the fixed E0 measurements from `e0-e4-01` and to the same jointly trained weights with the field term disabled at inference. The latter isolates the effect of fusion at inference. An independent control training run would be needed to isolate the training effect.
- `joint.json` and `visual_only.json` include per-category results. Check SPair-U excluding TV alongside the overall scores, because the original exploratory probe showed a large effect on TV. Compressed test shards retain predictions and normalized errors.
- Wait for `Completed and verified on Google Drive.` or the verified `DONE.json` manifest before ending the session.

For custom inference after restoring the assets and run, set `SC_RUN_ID=fields-joint-01` and use the environment created by the launcher.

```python
import torch
from models.fields import JointFields
from tools.experiment import fresh_marco
from tools.storage import RUN

saved = torch.load(RUN / "best.pt", map_location="cpu", weights_only=True)
model = JointFields(fresh_marco("cuda"), **saved["branch"]).cuda().eval()
model.restore_trainable(saved["weights"])
# images = [B, 2, 3, 840, 840] with ImageNet normalization, queries = [B, N, 2] in resized pixels
with torch.inference_mode():
    prediction = model(images.cuda(), queries.cuda())
```
