# steel-surface-inspector

Lightweight computer vision and classical ML pipeline for classifying and localizing surface defects on cold-rolled steel plates (`clean`, `scratch`, `pit`, `patch`).

Built as a CPU-only alternative to heavy CNN baselines for low-latency inspection setups where training data is limited.

## Method

Instead of end-to-end deep feature extraction, each 200x200 grayscale patch is represented by an 84-dimensional handcrafted descriptor:

- **Intensity & sharpness:** mean, std, 5 percentiles, Laplacian variance.
- **Gradient orientation:** Sobel magnitude statistics and an 8-bin magnitude-weighted orientation histogram to separate directional scratches from isotropic pits.
- **Texture:** 8-neighbor uniform Local Binary Pattern (LBP) histogram (58 uniform patterns + 1 non-uniform bin).
- **Candidate geometry:** background subtraction via Gaussian smoothing (`31x31`), adaptive residual thresholding, morphological cleanup, and contour shape statistics (count, area ratio, max aspect ratio, solidity).

Three classifiers (`SVC-RBF`, `RandomForest`, `HistGradientBoosting`) are evaluated using 5-fold stratified cross-validation and the top macro-F1 model is exported.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### 1a. Train on synthetic data (pipeline check)

Pass `--generate-if-missing` to create procedural brushed-metal samples (`clean`, `scratch`, `pit`, `patch`) under `data/raw/`:

```bash
python -m src.train --generate-if-missing --samples-per-class 160
```

The generator and the features were designed together, so scores on synthetic data only show that the pipeline runs end to end. They say nothing about real-world accuracy.

### 1b. Train on real data (NEU-CLS)

The NEU surface defect database classification set (NEU-CLS) has 1,800 grayscale 200x200 images in six classes: `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`. It has no defect-free class. (NEU-DET is the detection version, with bounding boxes in XML, and is not used here.)

Download and extract NEU-CLS, then sort it into class folders and train:

```bash
python -m src.prepare_neu --src path/to/NEU-CLS --out-dir data/neu
python -m src.train --data-dir data/neu --out-dir outputs/neu
```

Any other dataset works the same way: put grayscale images in `data/<name>/<class_name>/` and pass that folder as `--data-dir`.

Training outputs `model.joblib`, `metrics.json`, and `confusion_matrix.png` inside `outputs/`.

### 2. Inspect images

```bash
python -m src.inspect_image --input data/raw/scratch/scratch_0001.png --save-dir outputs/vis
```

You can also pass a directory to `--input` to inspect a batch of images and log per-image latency.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Known Limitations

- The background-subtraction kernel (`31x31`) assumes defects are smaller than ~30 px across; very large uniform stains can partially blend into the background estimate.
- Overlapping defect types on a single tile are currently treated as single-label classification.
- Synthetic textures approximate brushed steel well for pipeline validation, but real-world thresholds should be calibrated on factory camera footage.

## License

MIT. See [LICENSE](LICENSE).
