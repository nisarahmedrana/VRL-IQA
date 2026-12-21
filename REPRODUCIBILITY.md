# Reproducibility Notes

This Python codebase reconstructs the methodology of Aslam et al., *VRL-IQA: Visual Representation Learning for Image Quality Assessment*, IEEE Access 12 (2024), 2458-2473 ([DOI](https://doi.org/10.1109/ACCESS.2023.3340266)). It was written without access to the original MATLAB 2022b source, exact train-test files, trained weights or synthetic labels. It should not be described as the original implementation or an independently reproduced result.

## Documented Details and Reconstruction Choices

| Component | Paper | This repository |
|---|---|---|
| Backbone | NASNet-Large, 331 x 331 inputs, single regression output | Keras NASNet-Large, GAP, linear scalar head, standard NASNet input scaling to [-1,1] |
| Distortion simulation | 33 categories x 5 levels (Table 1) | New deterministic simulators; exact noise, compression, spatial and color severity parameters are not specified in the paper and are approximated. Pillow median-cut is used for color quantization rather than the original minimum-variance implementation. |
| Denoising distortions | DnCNN applied to five noise categories | A trainable replacement RGB DnCNN; original DnCNN weights and training settings are unavailable. A compatible new checkpoint must be supplied. |
| Source images | 150,000 pristine images reported in Abstract and Sec. III-B | Available local reference files; public KADIS-700K describes 140,000 references. The conclusion also contains a conflicting 0.7 million pristine-image statement; the pipeline uses actual file count. |
| Pseudo-labeling | Ten FR-IQA metrics, weights from Table 2 and Eq. 16-18, MLR trained on KADID-10K | Nine corresponding PyIQA metrics plus RGB MAE; calibration min/max and metric directions estimated on allowed training content. Fixed published weights by default; optional recalibrated OLS. |
| FR metric variants | Exact code/packages and metric normalization not specified | PyIQA defaults; LPIPS and other metric variants may differ from the original. No ad hoc metric substitution. Pristine rows receive explicit quality 1. |
| Quality-aware loss | MSE + MAE + (1 - SROCC), Eq. 11 | Smooth pairwise predicted ranks, exact tied target ranks, temperature 0.05; correlation computed within training batches. Constant ranks contribute zero correlation. |
| ScheduledDropPath | Increasing drop probability (Sec. III-A3) | Keras NASNet additive branch dropout per sample, inverted keep scaling, rate increases linearly from 0 to 0.2 across planned steps. The original maximum probability and exact path placement were not reported. |
| Optimizer / schedule | Adam; initial LR 0.005 (pretraining), 0.0003 (fine-tuning), halve every 20/10 epochs; batch 16; max 100 epochs; patience 3 | Same default settings; validation monitors reconstructed loss and restores best checkpoint. |
| Augmentation | Horizontal flips, translation, rotation, random crop | Horizontal flip; small translation (3%) and rotation (2% of full turn); exact parameters were unspecified. Images smaller than crop size use edge padding rather than resizing. |
| Evaluation | Average of ten random crops; PLCC/SROCC | Seeded ten-crop average and raw dataset-level correlations, plus RMSE/MAE. Validation uses center crop. No nonlinear score mapping. |
| Splits | 80/20 on TID2013, KADID, KonIQ; BIQ2021 official split | Reference/content-disjoint split with distinct validation subset and official BIQ2021 test retained; saved original indices unavailable. Ratios are approximate because groups are kept intact. |

## Full-Reference Scoring

The published vector (ordered as GMSD, FSIM, VIF, CW-SSIM, NLPD, MAE, MS-SSIM, MAD, DISTS, LPIPS) is:

`[0.0324, 0.0398, 0.0549, 0.0643, 0.0951, 0.1878, 0.1920, 0.1085, 0.1097, 0.1153]`

The rounded entries sum to 0.9998 and are retained as published. Metrics with lower-is-better semantics are inverted after min-max scaling; the resulting weighted sum is clipped to [0,1]. This normalization is a reconstruction choice, not a claim about the original MLR implementation. The optional refit performs least squares with an intercept on normalized calibration targets. Keep the saved calibration JSON and identify the protocol in any report.

PyIQA metric definitions and score directions: https://iqa-pytorch.readthedocs.io/en/stable/ModelCard.html

Some FR-IQA models require minimum image dimensions and may reject unusual images. The scorer raises an explicit error on invalid shapes or non-finite scores rather than silently substituting another metric. Pristine rows are excluded from FR scoring and assigned score 1 when labeling.

## Experimental Validity

- Keep distorted versions of the same pristine source in only one partition. For authentic datasets, use known scene/content IDs if duplicates exist, rather than filenames alone.
- KADID-10K is used both to calibrate the synthetic scoring scheme and as a downstream benchmark. Use only its downstream **training reference groups** for new calibration to avoid using held-out labels. The fixed paper weights were already derived using KADID data, so an independent evaluation should consider refitting on the new training groups and reporting any dependence.
- Preserve the official BIQ2021 test split. Never tune hyperparameters or early stopping against the final test set.
- Record dataset versions, pristine file lists, generated manifest files, calibration parameters, package versions, hardware and seeds. Seeded runs are not guaranteed to be bit-identical across accelerator types.
- The full corpus can require terabytes of disk space. Generate and score in shards, verify a small subset first, and combine only valid manifests. An interrupted CSV/image generation job may leave partial outputs; rerun that shard with a distinct manifest or replace it deliberately.
- Report results from this implementation separately from the published results. Do not claim replication until the training runs are completed and measured independently.

## Validation Status

Local engineering validation was performed with Python 3.12, TensorFlow CPU 2.18.1, Keras 3.8.0, NumPy 1.26.4, SciPy 1.17.1 and Pillow 12.3.0.

| Check | Result |
|---|---|
| Core tests: all 33 distortions x 5 levels, deterministic seeding, crop behavior, score calibration, correlations, manifest handling, content-disjoint splits and small generation job | Passed (8 tests; denoising transform tests use an identity callback to exercise plumbing) |
| TensorFlow tests: rank loss and finite gradients, drop-path evaluation behavior, checkpoint save/reload, streaming dataset and padding | Passed (3 tests) |
| Optional NASNet-Large test: build reconstructed backbone, verify path-dropping layers and scalar output on a 331 x 331 input | Passed (1 test) |
| Toy end-to-end train, best-checkpoint reload, ten-crop evaluation, single-image prediction | Passed on artificial fixtures using the tiny smoke model |
| Replacement DnCNN: one-step training, checkpoint loading, generation for all five denoise categories | Passed on artificial fixtures |
| Actual ten-metric PyIQA backend and model weight downloads | Not executed; opt-in integration test provided. The pinned package registry was checked for the nine named metrics. |
| Large-scale weakly supervised training, downstream benchmark experiments and replication of Tables 5/6 | Not executed |

The smoke-test scores and one-step DnCNN weights do **not** represent scientific results or trained VRL-IQA models, and are not distributed. No original datasets or weights are bundled. The CI configuration reruns the lightweight and TensorFlow tests; it does not claim that a GitHub Actions run has already taken place.

## Dependencies and Attribution

- NASNet implementation: https://keras.io/api/applications/nasnet/nasnet_models/
- PyIQA: https://github.com/chaofengc/IQA-PyTorch
- KADID/KADIS datasets and documentation: https://database.mmsp-kn.de/kadid-10k-database.html

The repository is a newly written implementation of published methods. Third-party dependencies and datasets are not included in the repository and retain their own licenses. The article's license does not itself specify a license for this reconstructed software.
