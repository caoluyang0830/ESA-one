from functools import lru_cache

import numpy as np
import torch
from torch import nn


def get_dctMatrix(m, n):
    N = n
    C_temp = np.zeros([m, n])
    C_temp[0, :] = 1 * np.sqrt(1 / N)

    for i in range(1, m):
        for j in range(n):
            C_temp[i, j] = np.cos(np.pi * i * (2 * j + 1) / (2 * N)
                                  ) * np.sqrt(2 / N)
    return torch.tensor(C_temp, dtype=torch.float)


def dct1d(feature, dctMat):
    feature = feature @ dctMat.T
    return feature.contiguous()


def idct1d(feature, dctMat):
    feature = feature @ dctMat
    return feature.contiguous()


def dct2dx(feature, dctMat1, dctMat2):
    feature = dct1d(feature, dctMat1)
    feature = dct1d(feature.transpose(-1, -2), dctMat2)
    return feature.transpose(-1, -2).contiguous()


def idct2dx(feature, dctMat1, dctMat2):
    feature = idct1d(feature, dctMat1)
    feature = idct1d(feature.transpose(-1, -2), dctMat2)
    return feature.transpose(-1, -2).contiguous()


@lru_cache(maxsize=8)
def _dct_basis(size, device):
    with torch.inference_mode(False):
        return get_dctMatrix(size, size).to(device)


class DCT2x(nn.Module):
    transform = staticmethod(dct2dx)

    def __init__(self, norm='ortho'):
        super().__init__()
        self.norm = norm

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.transform(x, _dct_basis(w, x.device), _dct_basis(h, x.device))


class IDCT2x(DCT2x):
    transform = staticmethod(idct2dx)
