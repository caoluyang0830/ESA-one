# ESAone: Training Medical Volumetric Super-Resolution Model in ONLY One Epoch

This repository provides the official **testing code** for ESAone, introduced in our ACM Multimedia 2026 paper:

> **Training Medical Volumetric Super-Resolution Model in ONLY One Epoch**  
> Luyang Cao, Jian Zhang, Zekun Li, Lei Qi, and Yinghuan Shi  
> ACM International Conference on Multimedia (ACM MM), 2026

## Overview

Existing medical volumetric super-resolution methods commonly require hundreds or even thousands of training epochs, limiting rapid adaptation in multi-center studies and time-critical medical scenarios. We identify slow shape reconstruction as a key bottleneck and use the strong shape representation capability of the Segment Anything Model (SAM) to guide early-stage reconstruction.

ESAone achieves competitive high-resolution reconstruction in only **one epoch** through:

- **Adaptive Shape Feature Extraction** for transferring anatomical shape priors from SAM.
- **Cross-Axis Frequency Reconstruction** for modeling complementary axial, coronal, and sagittal information.
- **Shape-Prior Distillation** for transferring shape-guided reconstruction knowledge.


## Dependencies

- Python 3.8+
- PyTorch
- torchvision
- CUDA-enabled NVIDIA GPU
- numpy
- scipy
- scikit-image
- einops
- matplotlib

Example environment:

```bash
conda create -n esaone python=3.8
conda activate esaone
pip install torch torchvision
pip install numpy scipy scikit-image einops matplotlib
```

ESAone uses the ViT-B version of SAM. Download the corresponding checkpoint and place it at:

```text
../pretrain_model/sam_vit_b.pth
```

If it is stored elsewhere, update `sam_checkpoint` in `model_zoo/ESA/basic_model.py`.

## Test Data

Each test sample should be a pickle file containing an `image` field. The volume is expected in `[H, W, S]` order, where `S` is the slice dimension.

Example layout:

```text
data/
└── test/
    ├── volume_001.pkl
    ├── volume_002.pkl
    └── ...
```

The current loader normalizes 12-bit intensity values and center-crops every volume to `256 × 256` in-plane resolution.


## Testing

Before running the test, configure:

- `gpu_id`: GPU index
- `testdata_path`: directory containing test volumes
- `ckpt_dir`: directory used for evaluation logs
- `upscale`: through-plane upscaling factor
- `lr_slice_patch`: number of low-resolution input slices
- checkpoint path passed to `main()` in `test.py`

Run:

```bash
python test.py
```

The script performs sliding-window reconstruction along the through-plane direction and reports:

- volumetric PSNR
- axial-plane SSIM (`x-y`)
- coronal-plane SSIM (`x-z`)
- sagittal-plane SSIM (`y-z`)

For an upscaling factor `r` and `N` low-resolution input slices, each reconstructed patch contains `(N - 1) × r + 1` high-resolution slices.

## Model Configuration

The default ESAone architecture is configured in `opt/ESA.json`:

```json
{
  "model": "i3net",
  "kernel_size": 3,
  "n_feats": 64,
  "num_blocks": 16,
  "res_scale": 1,
  "head_num": 1,
  "window_size": 16,
  "win_num_sqrt": 16
}
```

## Repository Structure

```text
.
├── data.py                         # Test-volume loader
├── model_zoo/
│   └── ESA/
│       ├── basic_model.py          # ESAone architecture
│       └── dct_util.py             # DCT/IDCT frequency operations
├── opt/
│   └── ESA.json                    # Model configuration
├── segment_anything/               # SAM modules used by ESAone
├── select_model.py                 # Model factory
├── test.py                         # Volumetric testing entry point
└── util_evaluation.py              # PSNR and SSIM metrics
```

## Citation

If this repository is useful for your research, please cite:

```bibtex
@inproceedings{cao2026esaone,
  title     = {Training Medical Volumetric Super-Resolution Model in ONLY One Epoch},
  author    = {Cao, Luyang and Zhang, Jian and Li, Zekun and Qi, Lei and Shi, Yinghuan},
  booktitle = {Proceedings of the ACM International Conference on Multimedia},
  year      = {2026}
}
```

## Acknowledgements

This project builds on the [Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything). We thank the authors for making their work publicly available.

