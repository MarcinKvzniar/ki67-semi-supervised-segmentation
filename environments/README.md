# Environments

This directory documents the environment split used in the original research codebase.

Because TensorFlow and PyTorch dependency stacks conflict, the project keeps separate environment definitions for TF/Keras-oriented and PyTorch-oriented experiments.

## Public Release Scope

This repository is not a self-contained reproducibility package.

- Private datasets are not distributed.
- Trained model checkpoints and generated evaluation artifacts are not distributed.
- Environment files should be read as reference context for the published scripts, not as guaranteed end-to-end public execution recipes.

## Environment Mapping

| Environment family | Definition file(s) | Primary usage in this repository |
|---|---|---|
| TensorFlow / Keras | `environments/Dockerfile.tensorflow`, `requirements/requirements-training-tf.txt` | TF/Keras U-Net and StarDist experiment code paths |
| PyTorch | `environments/Dockerfile.pytorch`, `requirements/requirements-training-torch.txt` | PyTorch U-Net, SegFormer, and UNI2-h + LoRA experiment code paths |
| Mixed TF + PyTorch deps | `requirements/requirements-tf-torch.txt` | Cross-framework utility scripts that import both stacks |
| Inference / development subset | `requirements/requirements.txt` | Lightweight local code browsing and partial script support |

## Notes

The tracked files preserve execution assumptions from the original environments (for example, `/app/...` paths in several configs). In the public release, these are reference defaults and may require local adaptation.
