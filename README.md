# VRL-IQA: Visual Representation Learning for Image Quality Assessment

[![Paper](https://img.shields.io/badge/IEEE%20Access-Paper-blue)](https://doi.org/10.1109/ACCESS.2023.3340266)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/Framework-TensorFlow-orange)
![Task](https://img.shields.io/badge/Task-Blind%20IQA-green)

## Overview

VRL-IQA is a quality-aware visual representation learning framework for blind image quality assessment (BIQA). It addresses the limited availability of subjectively annotated training data by pretraining a deep convolutional neural network on synthetically degraded images with weak quality supervision. The learned representations are subsequently fine-tuned on benchmark datasets containing synthetic and authentic image distortions.

The published study employs NASNet-Large for regression, a large-scale distortion simulation pipeline, a weighted ensemble of ten full-reference image quality assessment (FR-IQA) methods, and a multi-objective quality-aware loss. The objective is to learn representations that correlate with human judgments of quality and improve downstream fine-tuning relative to conventional ImageNet pretraining.

**Paper:** [VRL-IQA: Visual Representation Learning for Image Quality Assessment](https://ieeexplore.ieee.org/document/10347227), *IEEE Access*, Volume 12, 2024, pp. 2458-2473.

> **Implementation status:** This repository contains a newly reconstructed Python implementation based on the published methodology. It is not the original MATLAB code used in the paper. Original training checkpoints and experiment-specific files are not included. The published results are provided for reference and have not yet been reproduced using this codebase. See [Reproducibility Notes](REPRODUCIBILITY.md).

## Methodology

1. **Distortion Simulation:** The study describes 33 distortion categories at five severity levels, corresponding to 165 scenarios and a reported 24.75 million degraded images generated from 150,000 pristine images.
2. **Weak Supervision:** Quality labels are derived from a weighted ensemble of ten FR-IQA methods: GMSD, FSIM, VIF, CW-SSIM, NLPD, MAE, MS-SSIM, MAD, DISTS and LPIPS.
3. **Upstream Pretraining:** NASNet-Large is adapted to output a continuous quality score and trained using the synthetic quality labels and scheduled path dropping.
4. **Downstream Fine-Tuning:** The model is fine-tuned on human-rated IQA datasets using native-resolution random image crops.
5. **Blind Quality Prediction:** The final model estimates quality without a reference image. At evaluation, predictions are averaged across ten random crops per image.

```mermaid
flowchart LR
    A["Pristine images"] --> B["33 distortions × 5 levels"]
    A --> C["Ten FR-IQA metrics"]
    B --> C --> D["Weak quality labels"]
    B --> E["NASNet-Large pretraining"]
    D --> E
    E --> F["Fine-tuning on MOS/DMOS"]
    F --> G["No-reference IQA"]
```

The published loss (Eq. 11) combines MSE, MAE and Spearman rank correlation:

$$\mathcal{L}=\mathrm{MSE}+\mathrm{MAE}+(1-\mathrm{SROCC})$$

This reconstruction uses differentiable soft ranks for the training loss, while evaluation uses conventional Spearman correlation. This distinction is important because hard ranks do not supply useful gradients.

## Datasets

The datasets used in the research are available from the respective providers for research purposes, subject to their usage conditions.

| Dataset | Purpose | Distortion Type | Link |
|---|---|---|---|
| KADIS-700K | Source of pristine images for pretraining | Synthetic generation | [KADIS/KADID](https://database.mmsp-kn.de/kadid-10k-database.html) |
| TID2013 | Downstream fine-tuning and evaluation | Synthetic | [Dataset](https://www.ponomarenko.info/tid2013.htm) |
| KADID-10K | FR-IQA ensemble calibration and downstream evaluation | Synthetic | [Dataset](https://database.mmsp-kn.de/kadid-10k-database.html) |
| KonIQ-10K | Downstream fine-tuning and evaluation | Authentic | [Dataset](https://database.mmsp-kn.de/koniq-10k-database.html) |
| BIQ2021 | Downstream fine-tuning and evaluation | Authentic | [Dataset](https://github.com/nisarahmedrana/BIQ2021) |

The public KADIS-700K distribution describes 140,000 reference images, rather than the 150,000 stated in the VRL-IQA article. The number of generated images depends on the available source collection; 140,000 references produce 23.1 million degraded images under all 165 scenarios. No datasets are redistributed here.

## Published Results

The following results are reported in Table 5 of the original publication. They are **not measurements obtained with this reconstructed repository**.

| Dataset | PLCC | SROCC |
|---|---:|---:|
| TID2013 | 0.913 | 0.921 |
| KADID-10K | 0.878 | 0.893 |
| KonIQ-10K | 0.887 | 0.884 |
| BIQ2021 | 0.786 | 0.793 |

Table 6 also reports fewer epochs to reach validation criteria with quality-aware pretraining than with the ImageNet-pretrained NASNet-Large baseline. The repository supports both initialization strategies.

## Installation

Clone the repository after creating it on GitHub:

```bash
git clone https://github.com/nisarahmedrana/VRL-IQA.git
cd VRL-IQA
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment using `.venv\Scripts\activate`. Python 3.11 is recommended. A CUDA-enabled environment is recommended for large-scale training. For GPU support with TensorFlow on Windows, use an appropriate WSL2/Linux setup.

Full-reference metric calculation uses a separate PyTorch environment to avoid conflicting GPU dependencies:

```bash
python -m venv .venv-score
source .venv-score/bin/activate
pip install -r requirements-scoring.txt
```

Install the appropriate PyTorch wheel for your hardware. PyIQA may download model weights for DISTS and LPIPS. The Pillow build must support JPEG2000 for distortion IDs 2 and 33. Core CSV and image-generation utilities only need `requirements-core.txt`.

## Usage

All commands are run from the repository root. Images are never downloaded automatically. Paths below are illustrative and can be adapted to your dataset layout.

### 1. Prepare Downstream Manifests

Every training, validation or testing manifest contains three columns: `image,score,group`. Scores must be mapped to [0,1] with higher values indicating better quality. The group is the pristine/reference image ID for synthetically degraded datasets, and the image/content ID for authentic distortions.

```bash
python -m vrliqa.prepare tid2013 --mos data/TID2013/mos_with_names.txt --images data/TID2013/distorted_images --out data/tid.csv
python -m vrliqa.prepare kadid --csv data/KADID/dmos.csv --images data/KADID/images --out data/kadid.csv
python -m vrliqa.prepare split --manifest data/kadid.csv --out data/kadid_split --seed 42
python -m vrliqa.prepare split --manifest data/tid.csv --out data/tid_split --seed 42
```

Adjust the `--images` directory to the actual folder name in your archive. For KonIQ-10K, use its raw MOS (scale 1 to 5) or explicitly specify the correct range for the score column you choose:

```bash
python -m vrliqa.prepare csv --csv data/KonIQ/koniq10k_scores_and_distributions.csv --images data/KonIQ/1024x768 --image-col image_name --score-col MOS --min 1 --max 5 --out data/koniq.csv
python -m vrliqa.prepare split --manifest data/koniq.csv --out data/koniq_split
```

For BIQ2021, retain its official 10,000-image training and 2,000-image test partition; convert the supplied metadata to CSV if necessary, then create separate manifests using the generic adapter (choose the actual image and MOS column names). Split only the official training portion into training and validation:

```bash
python -m vrliqa.prepare split --manifest data/biq_official_train.csv --out data/biq_split --test 0 --val 0.1
python -m vrliqa.prepare check data/biq_split/train.csv data/biq_split/val.csv data/biq_official_test.csv
```

The default generated split is approximately 70% training, 10% validation and 20% testing by content group, rather than the original 80/20 split without a specified separate validation partition. Use `--help` for alternative fractions and data adapters. Group disjointness is enforced during training; call `prepare check` with all three manifests before final evaluation.

### 2. Generate Synthetic Distortions

Train a replacement DnCNN for the five denoising distortion categories (or supply a compatible trained RGB DnCNN checkpoint):

```bash
python -m vrliqa.denoiser --pristine data/KADIS/ref_imgs --out runs/dncnn.keras
```

Generate distortions in manageable shards. Start with a few references and scale only after inspecting quality and storage requirements:

```bash
python -m vrliqa.generate --pristine data/KADIS/ref_imgs --out data/synthetic --limit 10 --denoiser runs/dncnn.keras --include-pristine --manifest data/synthetic/pairs_000.csv
```

Use `--start`, `--limit`, and distinct manifest paths for non-overlapping shards. For actual pretraining, generate enough references for nonempty training and validation splits. The source directory listing is sorted, so keep its contents fixed across shards. For a small trial without DnCNN, use `--ids 1 3 13 --levels 1 3 5`. The output is stored as lossless PNG to avoid additional compression artifacts. A complete run is computationally and storage intensive.

### 3. Generate Weak Quality Labels

In the scoring environment, first calculate raw FR-IQA scores for the KADID calibration subset, restricting it to the downstream training reference groups:

```bash
python -m vrliqa.scoring kadid-pairs --csv data/KADID/dmos.csv --images data/KADID/images --groups-from-manifest data/kadid_split/train.csv --out data/kadid_pairs.csv
python -m vrliqa.scoring compute --pairs data/kadid_pairs.csv --out data/kadid_fr.csv --device cpu
python -m vrliqa.scoring calibrate --raw data/kadid_fr.csv --out data/ensemble.json
```

This fits metric ranges on calibration data and applies the published Table 2 weight vector to oriented scores. Use `--refit` only for an alternative experiment that fits linear regression using calibration targets. Both normalization and refitting must exclude test/validation content.

Calculate the weak labels:

```bash
python -m vrliqa.scoring compute --pairs data/synthetic/pairs_000.csv --out data/synthetic/fr_000.csv --device cpu
python -m vrliqa.scoring label --raw data/synthetic/fr_000.csv --calibration data/ensemble.json --out data/synthetic/labels_000.csv
python -m vrliqa.prepare split --manifest data/synthetic/labels_000.csv --out data/upstream_split --test 0 --val 0.1
```

Use `--device cuda` if available. To merge labeled shards before splitting, use `python -m vrliqa.prepare merge --out data/all_labels.csv data/synthetic/labels_*.csv`. Calibration uses metric-specific training min/max and score direction because the paper does not specify the original normalization. See [Reproducibility Notes](REPRODUCIBILITY.md).

### 4. Upstream Pretraining

Return to the TensorFlow environment:

```bash
python -m vrliqa.train --config configs/pretrain.json --train data/upstream_split/train.csv --val data/upstream_split/val.csv --run runs/pretrain
```

The pretraining configuration follows Table 3: Adam, initial learning rate 0.005, batch size 16, maximum 100 epochs, 0.5 learning-rate decay every 20 epochs, and validation patience of three epochs. The input resolution is 331 x 331. Adjust `--batch` for available memory and use `--mixed-precision` if supported by your hardware.

### 5. Downstream Fine-Tuning

```bash
python -m vrliqa.train --config configs/finetune.json --train data/kadid_split/train.csv --val data/kadid_split/val.csv --checkpoint runs/pretrain/best.keras --run runs/kadid
```

The fine-tuning configuration uses an initial learning rate of 0.0003 with decay every ten epochs. For an ImageNet-pretrained baseline, replace `--checkpoint runs/pretrain/best.keras` with `--imagenet` and choose a different output directory.

Each run saves the best checkpoint, final checkpoint, configuration and history.

### 6. Evaluation and Inference

```bash
python -m vrliqa.evaluate --checkpoint runs/kadid/best.keras --manifest data/kadid_split/test.csv --out outputs/kadid --crops 10
python -m vrliqa.predict --checkpoint runs/kadid/best.keras --input example.png --out outputs/predictions.csv
```

Evaluation saves image-level predictions and dataset-level PLCC, SROCC, RMSE and MAE. Prediction accepts a single image or a directory and does not require a reference image. A model must first be trained; no original pretrained VRL-IQA checkpoint is provided.

## Repository Contents

```text
VRL-IQA/
├── README.md
├── REPRODUCIBILITY.md
├── CITATION.cff
├── requirements.txt
├── requirements-core.txt
├── requirements-scoring.txt
├── configs/                  # upstream, downstream and smoke-test settings
├── vrliqa/                   # simulation, scoring, training and evaluation
├── examples/                 # synthetic smoke-test fixtures
├── tests/                    # core and TensorFlow tests
└── .github/workflows/        # automated tests
```

## Testing

```bash
python -m unittest discover -s tests -v
python -m examples.make_smoke_data
python -m vrliqa.train --config configs/smoke.json --train data/smoke/train.csv --val data/smoke/val.csv --run runs/smoke
python -m vrliqa.evaluate --checkpoint runs/smoke/best.keras --manifest data/smoke/test.csv --out outputs/smoke
```

The smoke configuration uses a tiny network and artificial labels solely to test the software pipeline; it is not VRL-IQA and should not be used to benchmark image quality. Set `RUN_NASNET_TEST=1` before running the unit tests to include an optional full NASNet-Large forward pass. In the scoring environment, run `RUN_FR_TEST=1 python -m unittest discover -s tests -p test_scoring_backend.py -v` to test the ten FR metrics (model weight downloads may be required).

Test status and differences from the original study are documented in [Reproducibility Notes](REPRODUCIBILITY.md).

## Citation

If you use this implementation or build upon the published work, please cite:

```bibtex
@article{aslam2024vrliqa,
  title   = {VRL-IQA: Visual Representation Learning for Image Quality Assessment},
  author  = {Aslam, Muhammad Azeem and Xu Wei and Ahmed, Nisar
             and Saleem, Gulshan and Amin, Tuba and Hui Caixue},
  journal = {IEEE Access},
  volume  = {12},
  pages   = {2458--2473},
  year    = {2024},
  doi     = {10.1109/ACCESS.2023.3340266}
}
```

Published online on 7 December 2023; included in Volume 12 (2024). DOI: [10.1109/ACCESS.2023.3340266](https://doi.org/10.1109/ACCESS.2023.3340266).

## Contributors

Research article authors: Muhammad Azeem Aslam, Xu Wei, Nisar Ahmed, Gulshan Saleem, Tuba Amin, and Hui Caixue.

Contributions, suggestions and reproducibility reports are welcome through GitHub issues. Dataset access and use remain subject to the original providers' terms. A software license for the reconstructed code has not been selected; the repository owner should add one before distributing code for reuse.
