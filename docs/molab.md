# MARCO and DIY-SC on SPair

The current one-stage experiment is [anchor-repair-01](anchor-repair.md). It keeps the original MARCO supervision budget and learns which matches to exchange. [anchor-quality-01](anchor-quality.md) describes the earlier ranking experiment.

For one-stage field training and the matched MARCO control, see [fields-paired-02](paired.md). The E0–E4 instructions below describe the earlier audit at commit `7d74951dd64cd52a4b2b2225396a8e52c692ea6e`.

The E0–E4 audit runs a diagnostic evaluation on one CUDA GPU. See [MARCO](https://github.com/visinf/MARCO), [DINOv2](https://github.com/facebookresearch/dinov2), and [DIY-SC](https://github.com/odunkel/DIY-SC-torchhub).

## Run

Select a GPU in Molab. Place the private Drive configuration at `/marimo/KLTN_DRIVE_PRIVATE.env` outside the checkout. Use the same commit for every attempt of this run. From the pinned checkout, run

```bash
bash tools/molab.sh all spair e0-e4-01
```

The launcher detaches a worker, then opens a live tail. Ctrl+C closes the viewer. Repeating the command reattaches to the running worker in this session or restores completed shards on a fresh session. The worker requires a live Molab session. Avoid concurrent sessions using the same run ID. To view the existing log without starting work, use `bash tools/molab.sh tail spair e0-e4-01`.

The worker checks Drive access and the CUDA environment. It reuses the host's torch and torchvision and installs pinned dependencies inside the checkout. Seven public artifacts (about 1.9 GB) are fetched on first use and verified against the SHA-256 digests in [storage.py](../tools/storage.py). Drive caches the archives and weights at `KLTNRUNS/marco/data/spair/v1`. The private environment file and rclone config stay outside both upload trees.

## Protocol

| Phase | Measurement |
| --- | --- |
| E0 | Evaluate released SPair-only `marco_spair.pth` with DINOv2 ViT-L/14 registers on 12,234 directed SPair-71k test pairs. Score the additional SPair-U landmarks on their 8,254 pairs. |
| E1 | Restrict the original landmarks to the same 8,254 pairs. Measure new minus old PCK in percentage points using identical image features. |
| E2 | For each new source landmark, find its nearest original source landmark. Normalize the distance by the longer side of the resized source bounding box. Near includes distances up to 0.10. Report separate groups and the within-pair difference on pairs with both near and far points. Break down results by category, viewpoint, scale, truncation and occlusion. |
| E3 | Use the 5,384 validation pairs at 630 px. Exclude the 136 single-landmark pairs. Hide max(1, floor(n/3)) landmarks by a seeded hash, consistently across directions. Exclude hidden coordinates from both flow interpolation and cluster filtering. Use the visible anchors, dataset object masks and frozen MARCO features. |
| E4 | Repeat E0–E2 with DIY-SC `0300_dino_spair` and DINOv2 ViT-B/14. Use the DINO-only variant with a local soft match window of radius 7 and temperature 0.02. Report shared successes, failures, and disagreements per landmark. |

PCK uses the longer side of the target box and thresholds 0.01, 0.05 and 0.10. Each directed image pair receives equal weight. MARCO uses 840 × 840 following the example in the upstream README. The YAML default is 770. DIY-SC uses aspect-preserving padding and transforms predictions to the same evaluation coordinates. Its native geometry is reported separately. The comparison does not isolate the effect of architecture because the backbones differ.

E3 probes the released checkpoint as a proxy for the training teacher. It measures pseudo-label accuracy at the exact rounded source pixels of hidden landmarks. Coverage uses all hidden points as the denominator, including missing predictions. Conditional accuracy uses the available predictions. Inspect both before filtering, after filtering and after the minimum of 100 matches per pair. Rejection reasons separate missing nearby source anchors from target inconsistency. This experiment cannot measure the evolution of the EMA teacher during training.

## Results and restart

- Local live log at `/marimo/marco/logs/spair/e0-e4-01.log`
- Drive folder at `KLTNRUNS/marco/runs/spair/e0-e4-01`
- `summary.json` updates after each phase. `marco.json`, `mining.json` and `diy.json` contain the full breakdowns. `config.json` and `environment.json` identify the run.
- The worker saves compressed rows for each block of 1,024 test pairs or 256 validation pairs, verifies backups, and checks the ordered pair IDs on resume. Interrupted blocks may be recomputed.
- Wait for `Completed and verified on Google Drive.` or check for `DONE.json` before ending a session. An intermediate summary alone does not certify completion.

## Local tests on Linux

With torch, torchvision, the pinned packages and rclone installed, run `python -m unittest discover -s tests -v` and `python tests/test_launch.py`. The tests use temporary folders and local rclone paths.
