# Training the CubeVision vision models on a GPU

This is a hand-off for whoever trains the full models on an NVIDIA GPU (written for an
RTX 3070, 8 GB). If you are a coding agent, follow the steps in order and report the
numbers from step 5.

You need:
- this `backend/` folder (code only, the `.venv` is not needed)
- `rubiks_synth_40k.zip` (the Blender renders, 7.3 GB; 40 000 images)
- about 15 GB of free disk space, Python 3.10–3.13, and an NVIDIA driver that supports CUDA 12

## What gets trained

| File | Model | Input | Learns |
|---|---|---|---|
| `det.pt` | YOLO11n detect | full 720×1280 frame | box around the cube |
| `pose.pt` | YOLO11s-pose, 16 keypoints | 320×320 crop of the cube | the 4×4 sticker-boundary grid of each visible face |
| `colour.pt` | small CNN (~60k params) | 32×32 sticker patch | W Y R O G B or occluded |

The pose model uses a custom loss (`cubevision/vision/symloss.py`) that ignores which
corner of a face is called "first". This is wired in automatically through
`SymPoseTrainer`. Don't train it with plain `yolo pose train`.

## Steps

All commands are run from inside `backend/`. On Windows use `python` instead of
`.venv/bin/python` and `.venv\Scripts\python`.

### 1. Environment

```bash
python -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -r requirements.txt -r requirements-vision.txt
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
The last line must print `True` and the GPU name.

### 2. Unpack the renders

```bash
mkdir -p ../data && unzip -q rubiks_synth_40k.zip -d ../data
# -> ../data/rubiks_synth_40k/renders/{images,labels,masks,meta}
```

### 3. Convert to training sets (~5 min, uses all CPU cores)

```bash
.venv/bin/python -m cubevision.vision.dataset \
    --renders ../data/rubiks_synth_40k/renders --out ../data/vision \
    --train 0:36000 --val 37000:38000 --test 38000:40000
```
Output is about 3.5 GB. On Windows without developer mode, the detector images are
hard-linked or copied instead of symlinked. That's handled automatically.

### 4. Train (a few hours)

```bash
.venv/bin/python -m cubevision.vision.train --data ../data/vision --preset gpu
```
- This trains det, then pose, then colour, and copies the best weights to `models/`.
- Ultralytics downloads `yolo11n.pt` and `yolo11s-pose.pt` on first use.
- Runs and plots go to `../data/vision/runs-gpu/{det,pose,colour}`.
- To run a single stage: `--stages pose`. To change a setting: `--set pose_epochs=80 pose_batch=32`.
- If you run out of GPU memory: `--set pose_batch=32 det_batch=16`.
- If data loading is the bottleneck on Windows: `--set workers=4`.
- Expected time on a 3070: det about 1.5 h (40 epochs), pose about 3 h (120 epochs), colour about 10 min. Plan for an overnight run.
  To stop early without losing anything, cut epochs (`--set pose_epochs=60`).

### 5. Evaluate

```bash
.venv/bin/python -m cubevision.vision.evaluate synth \
    --renders ../data/rubiks_synth_40k/renders --range 38000:40000 \
    --patches ../data/vision/patches/test --out ../data/reports/synth-gpu
.venv/bin/python -m pytest -q tests/test_vision.py
```
The first command prints a JSON summary and writes `report.json` plus 24 annotated test
images. Report these numbers:
- `stage1_box_recall@0.5`
- `stage2_face_recall@0.15` and `stage2_lattice_pck@0.1`
- `full.face_identity_acc`, `full.sticker_acc_answered`, `full.sticker_coverage(visible)`, `full.occluded_reported_?`, `full.rotation_acc`
- `colour_patches_gt_lattice.patch_acc`
- the median of `latency_ms.total`

### 6. Send back

- `models/det.pt`, `models/pose.pt`, `models/colour.pt` (about 30 MB in total)
- `../data/reports/synth-gpu/report.json`
- `../data/vision/runs-gpu/*/results.csv` (training curves)

To use the weights, drop the three files into `backend/models/` and run the server with
`CUBEVISION_VISION=cubevision.vision.plugin:CubeVisionPlugin`.
