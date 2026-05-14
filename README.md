# Automated Ki-67 Proliferation Index Estimation

Source code accompanying the publication on automated estimation of the Ki-67 proliferation index in histopathological whole-slide images.

This repository publishes the source code, configs, and documentation that are suitable for release. It is intended as exemplary research code for the publication methods and experiments, not as a reproducible package. Datasets, trained model checkpoints, generated result artifacts, and some internal acquisition tooling are not distributed.

The publication studies a two-stage pipeline:

1. **Tissue area semantic segmentation** -- pixel-wise segmentation into *Background*, *Cancer tissue*, or *Other tissue*.
2. **Nuclei semantic segmentation** -- pixel-wise segmentation into *Background*, *Negative nuclei*, *Positive nuclei*, and *Boundary* classes.

The Ki-67 proliferation index for a region is then computed as the ratio of Ki-67-positive nuclei to the total nuclei count within the detected cancer tissue area.

In manuscript terms, the final tissue stage is a hard-overlay ensemble built from a PyTorch UNet generalist and a TensorFlow UNet specialist, followed by a nuclei UNet. This repository also contains benchmark and ablation code paths for SegFormer, UNI2-h + LoRA, StarDist, and related experiments; those scripts are included as experimental references and are not all members of the final deployed pipeline.

## Disclaimer

This repository contains the public subset of the publication codebase. It **does not include any proprietary code** from CancerCenter.ai, dataset download tooling, datasets, trained checkpoints, or generated evaluation artifacts. Commands and configs should therefore be read as reference entry points that may require local path adaptation when used with private assets.
The tracked code also preserves two original execution layouts: Docker-oriented training configs typically use `/app/...`, while some standalone evaluation and analysis scripts default to `~/projects/ki-67/...`. In the public release these should be understood as reference defaults from the original research environments rather than as canonical install locations.

## Repository Structure

```
ki-67/
├-- area_segmentation/          # Stage 1: tissue area segmentation
│   ├-- experiments/            # Training scripts + YAML configs
│   ├-- unified_evaluation.py   # Cross-framework ensemble evaluation
│   └-- ...
├-- nuclei_segmentation/        # Stage 2: nuclei segmentation
│   ├-- experiments/            # Training scripts + YAML configs
│   ├-- unified_evaluation.py   # Cross-framework ensemble evaluation
│   └-- ...
├-- environments/               # Dockerfiles and environment documentation
│   ├-- Dockerfile.tensorflow   # TF/Keras environment (UNet, StarDist)
│   ├-- Dockerfile.pytorch      # PyTorch environment (SegFormer, UNI2-h)
│   └-- README.md               # Environment comparison and build instructions
└-- requirements/               # Pinned dependency files
    ├-- requirements.txt             # Inference / development
    ├-- requirements-training-tf.txt # TF training environment
    ├-- requirements-training-torch.txt # PyTorch training environment
    └-- requirements-tf-torch.txt    # Mixed ensemble evaluation
```

> **Note:** The `datasets/` directory is excluded from this repository and is not published.

## Public Release Scope

This public repository documents model code structure and experiment implementations, but it is not a self-contained reproducibility package.

- Private datasets are not distributed.
- Trained model checkpoints and generated evaluation artifacts are not distributed.
- Some paths/config defaults reflect the original internal research environments.

The scripts are provided as reference implementations of the methods described in the manuscript.
