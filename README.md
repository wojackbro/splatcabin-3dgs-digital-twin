# SplatCabin

**3DGS In-Cabin Digital Twins for Privacy-Preserving Driver Monitoring Data Generation**

SplatCabin creates photorealistic digital twins of car interiors using 3D Gaussian Splatting, inserts diverse animated human avatars via SMPL-X, and generates unlimited, privacy-safe synthetic training data for Driver Monitoring Systems (DMS). No real faces. No GDPR risk. Under 1 hour per car model.

---

## Motivation

Euro NCAP 2026 mandates driver monitoring for top safety ratings. Training DMS AI requires thousands of annotated images of drivers in diverse poses, appearances, and lighting conditions — but collecting real in-cabin data is expensive ($100K+ per capture campaign), privacy-restricted (GDPR, CCPA), and cannot cover rare events (extreme drowsiness, child left alone).

SplatCabin solves this by:
1. Reconstructing any car interior as a 3DGS digital twin from phone video (15-30 min)
2. Populating it with SMPL-X human avatars in driving-specific poses
3. Rendering unlimited synthetic images with perfect ground-truth annotations
4. Training DMS classifiers that transfer to real-world data

## Pipeline Overview

```
Phone Video / 3D Model ──> COLMAP ──> 3DGS Training ──> Cabin Digital Twin
                                                              │
SMPL-X Body Model ──> Pose Library ──> Appearance Sampler     │
         │                                    │               │
         └─────────── Avatar Renderer ────────┘               │
                           │                                  │
                    Depth-Aware Compositor <───────────────────┘
                           │
                   Augmentation Pipeline
                           │
                Synthetic Dataset + Labels
                           │
                 DMS Classifier Training
                           │
                Evaluation on Real Data
```

## Installation

### Requirements
- Python >= 3.9
- CUDA-capable GPU (for gsplat training and rendering)
- ~8 GB GPU memory minimum (T4 or better)

### Quick Install

```bash
git clone https://github.com/YOUR_USERNAME/splatcabin.git
cd splatcabin
pip install -e ".[all]"
```

### Step-by-Step Install

```bash
# Core dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3DGS
pip install gsplat

# Avatar system
pip install smplx
pip install pytorch3d  # see https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md

# Classification and evaluation
pip install timm lpips

# Utilities
pip install pycolmap opencv-python matplotlib tensorboard pyyaml tqdm
```

### External Models (Download Required)

**SMPL-X body model** (free academic license):
1. Register at https://smpl-x.is.tue.mpg.de/
2. Download the SMPL-X model files
3. Extract to `data/avatars/smplx_models/`

**COLMAP** (for real captures):
- macOS: `brew install colmap`
- Ubuntu: `apt install colmap`
- Or use `pycolmap` (installed via pip, no system install needed)

## Data Preparation

### Option A: Blender Renders (No Car Needed)

Download a free car interior 3D model from [BlendSwap](https://blendswap.com), [Sketchfab](https://sketchfab.com), or [TurboSquid](https://turbosquid.com).

```bash
# Render multi-view images (requires Blender installed)
blender car_interior.blend --background \
    --python scripts/01_render_blender.py -- --config configs/default.yaml

# Create COLMAP files from known cameras
python scripts/02_run_colmap.py \
    --image-dir data/raw/renders/rgb \
    --cameras-json data/raw/renders/cameras.json \
    --output-dir data/colmap
```

### Option B: Real Phone Capture

```bash
# Record a 1-2 min video of a car interior with your phone
# Move slowly, capture all surfaces from multiple angles

# Extract sharp frames
python -m splatcabin.data.video_extractor path/to/video.mp4 \
    --output data/raw/frames --num-frames 200

# Run COLMAP SfM
python scripts/02_run_colmap.py --image-dir data/raw/frames --output-dir data/colmap
```

### Evaluation Datasets

| Dataset | Classes | Access |
|---------|---------|--------|
| [State Farm](https://www.kaggle.com/c/state-farm-distracted-driver-detection) | 10 (distraction types) | Kaggle (free) |
| [NTHU-DDD](https://cv.cs.nthu.edu.tw/php/callforpaper/datasets/DDD/) | 2 (alert/drowsy) | Email registration |
| [DMD](https://dmd.vicomtech.org/) | Multi-action | Web registration |

Download and extract to `data/real_datasets/<name>/`.

## Running the Full Pipeline

```bash
# 1. Train 3DGS on car interior
python scripts/03_train_gsplat.py --data-dir data/colmap --config configs/default.yaml

# 2. Generate synthetic DMS dataset (10K images)
python scripts/04_generate_dataset.py --num-samples 10000

# 3. Train DMS classifier on synthetic data
python scripts/05_train_dms.py --train-data splatcabin --train-dir data/synthetic

# 4. Evaluate on real data
python scripts/06_evaluate.py \
    --model results/splatcabin/best_model.pt \
    --eval-data statefarm --eval-dir data/real_datasets/statefarm

# 5. Run ablation studies
python scripts/07_ablations.py
```

## Project Structure

```
splatcabin/
  splatcabin/
    data/              # Data loading, Blender rendering, COLMAP, video extraction
    reconstruction/    # 3DGS training (gsplat), novel-view rendering, metrics
    avatar/            # SMPL-X body model, driving pose library, appearance
    composition/       # Depth-aware compositing, augmentation, camera sampling
    generation/        # Synthetic dataset pipeline, annotations, visualization
    downstream/        # DMS classifier models, training loop, evaluation
    utils/             # I/O, transforms, visualization helpers
  configs/
    default.yaml       # All hyperparameters
  scripts/
    01-07_*.py         # Numbered pipeline scripts
  notebooks/
    demo.ipynb         # Colab-compatible end-to-end demo
```

## Key Configuration

All hyperparameters are in `configs/default.yaml`. Key sections:

| Section | Controls |
|---------|----------|
| `blender` | Multi-view render settings (resolution, camera placement, FOV) |
| `colmap` | SfM pipeline configuration |
| `gsplat` | 3DGS training (iterations, learning rates, densification) |
| `avatar` | SMPL-X model, pose counts, appearance diversity |
| `composition` | Augmentation parameters, DMS camera positions |
| `generation` | Dataset size, train/val/test splits |
| `downstream` | Model architecture, training epochs, evaluation datasets |

## Colab Demo

Open `notebooks/demo.ipynb` in Google Colab (GPU runtime) for an interactive walkthrough of the full pipeline with visualizations.

## Evaluation Plan

The paper evaluates four experiment categories:

1. **Reconstruction Quality** — PSNR/SSIM/LPIPS of 3DGS cabin novel views
2. **Synthetic Data Quality** — FID between generated and real driver images
3. **Downstream DMS Performance** — Train on synthetic, test on real:
   - Real-only (upper bound)
   - SplatCabin synthetic-only
   - Mixed (synthetic + real)
   - Random backgrounds (baseline)
4. **Ablation Studies** — Effect of dataset size, pose diversity, appearance diversity

## Citation

```bibtex
@article{splatcabin2026,
  title={SplatCabin: Photorealistic In-Cabin Digital Twins via 3D Gaussian
         Splatting for Privacy-Preserving Driver Monitoring Data Generation},
  author={},
  journal={arXiv preprint},
  year={2026}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.

SMPL-X model is subject to its own [academic license](https://smpl-x.is.tue.mpg.de/modellicense.html).
