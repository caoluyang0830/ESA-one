import random

import numpy as np
import torch
from torch.utils.data import Dataset


def subjects(root, modality, training=False):
    directory = root / modality / ("imagesTr" if training else "imagesTs")
    paths = sorted(directory.glob("*.npy"))
    return paths


def load_volume(path):
    volume = np.load(path, mmap_mode="r", allow_pickle=False)
    return volume


def center_crop(volume):
    h, w = volume.shape[:2]
    y, x = h // 2 - 128, w // 2 - 128
    return volume[y:y + 256, x:x + 256]


def axial(volume, modality):
    cropped = center_crop(volume)
    if modality == "T1":
        return cropped.transpose(2, 0, 1)[::-1, ::-1, :]
    return cropped


def sample_windows(volume, modality, scale):
    if modality == "T1":
        volume = axial(volume, modality)
    width = 2 * scale + 1
    count = scale + 1
    starts = volume.shape[-1] - width + 1
    windows = []
    for i in range(count):
        start = (i * starts + random.randrange(starts)) // count
        patch = volume[..., start:start + width].astype(np.float32) / 4095
        if random.random() >= 0.5:
            patch = patch[:, ::-1, :]
        if random.random() >= 0.5:
            patch = patch[::-1, :, :]
        if modality != "T1":
            patch = center_crop(patch)
        windows.append(torch.from_numpy(np.ascontiguousarray(patch)))
    return torch.stack(windows)


class TrainVolumes(Dataset):
    def __init__(self, args):
        self.args = args
        self.paths = subjects(args.data_root, args.modality, training=True)
        random.shuffle(self.paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        volume = load_volume(self.paths[index])
        return sample_windows(volume, self.args.modality, self.args.scale)
