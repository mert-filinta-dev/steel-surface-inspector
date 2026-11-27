# steel-surface-inspector

Lightweight computer vision and classical ML pipeline for classifying and localizing surface defects on cold-rolled steel plates (`clean`, `scratch`, `pit`, `patch`).

Built as a CPU-only alternative to heavy CNN baselines for low-latency inspection setups where training data is limited.

## Method

Instead of end-to-end deep feature extraction, each 200x200 grayscale patch is represented by a 41-dimensional handcrafted descriptor:

- **Intensity & sharpness:** mean, std, 5 percentiles, Laplacian variance.
- **Gradient orientation:** Sobel magnitude statistics and an 8-bin magnitude-weighted orientation histogram to separate directional scratches from isotropic pits.
- **Texture:** 8-neighbor vectorized Local Binary Pattern (LBP) histogram.
- **Candidate geometry:** background subtraction via Gaussian smoothing (`31x31`), adaptive residual thresholding, morphological cleanup, and contour shape statistics (count, area ratio, max aspect ratio, solidity).

Three classifiers (`SVC-RBF`, `RandomForest`, `HistGradientBoosting`) are evaluated using 5-fold stratified cross-validation and the top macro-F1 model is exported.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### 1. Train (with built-in synthetic data)

If you do not have the NEU-DET dataset downloaded yet, pass `--generate-if-missing` to create procedural brushed-metal samples under `data/raw/`:

```bash
python -m src.train --generate-if-missing --samples-per-class 160
```

To train on a real dataset (such as NEU-DET), place grayscale images in class-named folders under `data/raw/<class_name>/` and run:

```bash
python -m src.train --data-dir data/raw
```

Training outputs `model.joblib`, `metrics.json`, and `confusion_matrix.png` inside `outputs/`.

### 2. Inspect images

```bash
python -m src.inspect_image --input data/raw/scratch/scratch_0001.png --save-dir outputs/vis
```

You can also pass a directory to `--input` to inspect a batch of images and log per-image latency.

## Known Limitations

- The background-subtraction kernel (`31x31`) assumes defects are smaller than ~30 px across; very large uniform stains can partially blend into the background estimate.
- Overlapping defect types on a single tile are currently treated as single-label classification.
- Synthetic textures approximate brushed steel well for pipeline validation, but real-world thresholds should be calibrated on factory camera footage.
