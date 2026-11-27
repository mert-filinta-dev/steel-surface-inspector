# steel-surface-inspector

Lightweight computer vision and classical ML pipeline for classifying and localizing surface defects on hot-rolled steel strip.

Built as a CPU-only alternative to CNN baselines for low-latency inspection setups where training data is limited.

![Held-out NEU-CLS examples: ground-truth boxes in green, detected regions in red](docs/examples.png)

## Results on NEU-CLS

Evaluated on the NEU surface defect database (NEU-CLS: 1,800 grayscale 200x200 images, 300 per class, six classes). All numbers come from the scripts in this repo and can be reproduced with the commands under [Reproducing the results](#reproducing-the-results).

### Classification

Stratified 80/20 split (seed 42, 360 test images). Both models see exactly the same split. Latency is per image, batch size 1, on a laptop CPU.

| Model | Macro-F1 | Accuracy | Latency / image | Model size | Training (CPU) |
|---|---:|---:|---:|---:|---:|
| Handcrafted features + SVM (this repo) | 0.989 | 0.989 (356/360) | **6.1 ms** | **0.28 MB** | ~11 s features + seconds to fit |
| ResNet18, ImageNet weights, fine-tuned 5 epochs | **0.994** | **0.994** (358/360) | 20.5 ms | 11.2 M params (~45 MB) | 7 min |

The CNN is slightly more accurate (two more correct test images). The handcrafted model is 3.4x faster per image, about 160x smaller, needs no GPU or deep-learning stack, and trains in seconds. Where 0.5 points of F1 matter more than latency or footprint, use the CNN.

5-fold cross-validated macro-F1 on the training split: SVM 0.991, HistGradientBoosting 0.985, RandomForest 0.983.

![Confusion matrix of the SVM on the 360 test images](docs/confusion_matrix.png)

### Feature ablation

5-fold CV macro-F1 of the SVM when one descriptor group is removed ("drop") or used on its own ("only"). With all 84 features: **0.989**.

| Group | Dims | Drop | Only |
|---|---:|---:|---:|
| Intensity (mean, std, Laplacian var, percentiles) | 8 | 0.982 | 0.940 |
| Gradient magnitude stats | 4 | 0.989 | 0.822 |
| Orientation histogram | 8 | 0.988 | 0.868 |
| Uniform LBP texture | 59 | 0.985 | **0.967** |
| Region geometry | 5 | 0.990 | 0.436 |

Texture carries most of the signal: uniform LBP alone reaches 0.967. Intensity statistics are the group the model misses most when removed. The region-geometry features add nothing to classification; they exist for localization.

### Localization

NEU-CLS ships without boxes, but the [figshare copy](https://figshare.com/articles/dataset/NEU-CLS/28903550) includes YOLO-format box labels for every image. Detected regions are matched one-to-one to ground-truth boxes by IoU.

The detector's four parameters were tuned **only on the odd-numbered images**. The numbers below are on the **even-numbered images**, which were not used for tuning (2,105 ground-truth boxes).

| Detector | Precision | Recall | F1 @ IoU 0.3 | F1 @ IoU 0.5 |
|---|---:|---:|---:|---:|
| Original (31x31 blur, fixed threshold) | 0.054 | 0.022 | 0.032 | 0.013 |
| Current (wide background, robust z-score) | **0.540** | **0.304** | **0.389** | **0.173** |

Per class (F1 @ IoU 0.3): inclusion 0.51, rolled-in scale 0.51, scratches 0.46, patches 0.39, pitted surface 0.25, crazing 0.10.

This is a heuristic region proposer, not a trained detector. It works on compact, high-contrast defects and struggles with defects spread across the whole plate (crazing, pitted surface) and with the uniform interiors of large dark patches.

## Method

Each 200x200 grayscale image is represented by an 84-dimensional handcrafted descriptor:

- **Intensity & sharpness:** mean, std, 5 percentiles, Laplacian variance.
- **Gradient orientation:** Sobel magnitude statistics and an 8-bin magnitude-weighted orientation histogram to separate directional scratches from isotropic pits.
- **Texture:** 8-neighbor uniform Local Binary Pattern (LBP) histogram (58 uniform patterns + 1 non-uniform bin).
- **Region geometry:** count, area ratio, max aspect ratio and solidity of the detected regions.

Three classifiers (`SVC-RBF`, `RandomForest`, `HistGradientBoosting`) are compared with 5-fold stratified cross-validation, and the one with the best macro-F1 is exported.

**Region detector.** The plate background is estimated with a wide Gaussian blur (sigma 12), which follows uneven lighting but not defects. The smoothed absolute residual is converted to a robust z-score (median / MAD), so the threshold adapts to each plate's noise level. Pixels with z > 1.25 are kept, cleaned with morphological closing (5x5) and opening, and connected regions smaller than 2% of the image are dropped. Features and boxes are computed in a single pass (`src.features.analyze`).

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### Train on NEU-CLS

Download NEU-CLS (for example the 26 MB [figshare copy](https://figshare.com/articles/dataset/NEU-CLS/28903550), CC BY 4.0) and extract it. Then sort it into class folders and train:

```bash
python -m src.prepare_neu --src path/to/NEU-CLS --out-dir data/neu
python -m src.train --data-dir data/neu --out-dir outputs/neu
```

`prepare_neu` accepts the original `Cr_1.bmp` naming, full class names (`crazing_10.jpg`) and folder-per-class layouts. It also copies YOLO box labels when they exist.

Any other dataset works the same way: put grayscale images in `data/<name>/<class_name>/` and pass that folder as `--data-dir`. Training writes `model.joblib`, `metrics.json` and `confusion_matrix.png`.

### Inspect images

```bash
python -m src.inspect_image --model outputs/neu/model.joblib --input data/neu/scratches --save-dir outputs/vis
```

Pass a single file or a folder. Each image gets a predicted class, confidence, region count and latency; with `--save-dir`, annotated copies are written too.

### Synthetic data (pipeline check only)

```bash
python -m src.train --generate-if-missing --samples-per-class 160
```

This creates procedural brushed-metal samples (`clean`, `scratch`, `pit`, `patch`) under `data/raw/`. The generator and the features were designed together, so scores on this data are close to 1.0 and say nothing about real-world accuracy.

## Reproducing the results

```bash
python -m src.prepare_neu --src path/to/NEU-CLS --out-dir data/neu
python -m src.train --data-dir data/neu --out-dir outputs/neu
python -m src.ablation --data-dir data/neu
python -m src.eval_localization --data-dir data/neu --split even

pip install -r requirements-bench.txt   # PyTorch + torchvision (CPU is fine)
python -m src.benchmark_cnn --data-dir data/neu --classical-model outputs/neu/model.joblib
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Known Limitations

- NEU-CLS has no defect-free class, so the classifier always names a defect. A production line would need `clean` samples.
- Localization is heuristic (F1 0.39 at IoU 0.3) and weak on whole-surface defects such as crazing. A trained detector would be needed where precise boxes matter.
- The detector's minimum region size (2% of the image) is tuned to NEU's large defects; very small defects such as isolated pits are dropped.
- Each image gets a single label; overlapping defect types are not modeled.

## Data and License

Code: MIT. See [LICENSE](LICENSE).

NEU surface defect database by K. Song and Y. Yan, Northeastern University (China). The example images in `docs/` come from the NEU-CLS copy on figshare (CC BY 4.0). If you use the dataset, cite: K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects," *Applied Surface Science*, 285 (2013) 858–864.
