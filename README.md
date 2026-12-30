# ESA<sup>one</sup>

[**Training Medical Volumetric Super-Resolution Model in ONLY One Epoch**](https://doi.org/10.1145/3767308.3836085)  
Luyang Cao, Jian Zhang, Zekun Li, Lei Qi, and Yinghuan Shi  
**ACM Multimedia 2026**

[Setup](#setup) · [Data](#data) · [Testing](#testing) · [Training](#training) · [Results](#results) · [Citation](#citation)

ESA<sup>one</sup> reconstructs missing MRI slices from three consecutive low-resolution slices. During one epoch of training, a teacher guided by the Segment Anything Model (SAM) transfers shape information to the student. Only the student is needed at inference.

![Figure 3. Training architecture with the student, teacher and frozen SAM encoder](assets/paper-fig3.png)

## Setup

Run the commands from the repository root with a CUDA-enabled NVIDIA GPU.

```bash
conda create -n esaone python=3.10 -y
conda activate esaone
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1
```

## Data

Use the Hammersmith Hospital subset of the [IXI Dataset](https://brain-development.org/ixi-dataset/). Store each 3D volume as a single `.npy` file in native array order with intensities in [0, 4095]. Use the same 150 training subjects and 35 disjoint test subjects across all three modalities.

```text
data/IXI-HH/
├── T1/
│   ├── imagesTr/
│   └── imagesTs/
├── T2/
│   ├── imagesTr/
│   └── imagesTs/
└── PD/
    ├── imagesTr/
    └── imagesTs/
```

Both scripts accept `--data-root` for a different dataset location. Testing requires only `imagesTs/`.

## Testing

Place the student checkpoints in `weights/`, one per task (e.g. `weights/T2_x2.pth`). Each command evaluates one modality and scale.

```bash
python test.py --task T1_x2
python test.py --task T1_x4
python test.py --task T1_x6

python test.py --task T2_x2
python test.py --task T2_x4
python test.py --task T2_x6

python test.py --task PD_x2
python test.py --task PD_x4
python test.py --task PD_x6
```

Use `--weights` to select a different checkpoint and `--output` to save the metrics to a new JSON file.

## Training

Download the [SAM ViT-B checkpoint](https://github.com/facebookresearch/segment-anything#model-checkpoints) to `weights/sam_vit_b_01ec64.pth`. Each command trains a separate model for one epoch.

```bash
python train.py --task T1_x2 --sam weights/sam_vit_b_01ec64.pth
python train.py --task T1_x4 --sam weights/sam_vit_b_01ec64.pth
python train.py --task T1_x6 --sam weights/sam_vit_b_01ec64.pth

python train.py --task T2_x2 --sam weights/sam_vit_b_01ec64.pth
python train.py --task T2_x4 --sam weights/sam_vit_b_01ec64.pth
python train.py --task T2_x6 --sam weights/sam_vit_b_01ec64.pth

python train.py --task PD_x2 --sam weights/sam_vit_b_01ec64.pth
python train.py --task PD_x4 --sam weights/sam_vit_b_01ec64.pth
python train.py --task PD_x6 --sam weights/sam_vit_b_01ec64.pth
```

Training saves the student checkpoint in `runs/<task>/`. For example, evaluate a newly trained T2 ×2 model with `--weights runs/T2_x2/T2_x2.pth`. Use `--output` to choose a new training directory for a repeated run.

## Results

**IXI-HH after one epoch.** The values below are the ESA<sup>one</sup> results reported in Table 1 of the [paper](https://doi.org/10.1145/3767308.3836085).

| Modality | Scale | PSNR (dB) | SSIM<sub>a</sub> | SSIM<sub>c</sub> | SSIM<sub>s</sub> |
|:---|:---:|---:|---:|---:|---:|
| T1 | ×2 | 48.64 | 0.9928 | 0.9925 | 0.9928 |
| T1 | ×4 | 41.32 | 0.9671 | 0.9655 | 0.9656 |
| T1 | ×6 | 38.86 | 0.9453 | 0.9434 | 0.9427 |
| T2 | ×2 | 51.93 | 0.9962 | 0.9961 | 0.9962 |
| T2 | ×4 | 43.67 | 0.9794 | 0.9777 | 0.9780 |
| T2 | ×6 | 40.66 | 0.9634 | 0.9605 | 0.9608 |
| PD | ×2 | 48.97 | 0.9945 | 0.9945 | 0.9946 |
| PD | ×4 | 41.09 | 0.9744 | 0.9719 | 0.9724 |
| PD | ×6 | 38.31 | 0.9560 | 0.9521 | 0.9527 |

## Citation

```bibtex
@inproceedings{cao2026esaone,
  title     = {Training Medical Volumetric Super-Resolution Model in {ONLY} One Epoch},
  author    = {Cao, Luyang and Zhang, Jian and Li, Zekun and Qi, Lei and Shi, Yinghuan},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia},
  year      = {2026},
  publisher = {ACM},
  doi       = {10.1145/3767308.3836085}
}
```

## Acknowledgements

We thank the [IXI project](https://brain-development.org/ixi-dataset/) and the authors of [Segment Anything](https://github.com/facebookresearch/segment-anything). 
