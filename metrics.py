from math import exp

import torch
import torch.nn.functional as F


def psnr(prediction, target):
    mse = (prediction - target).square().mean()
    return (10 * (1 / mse).log10()).item()


def _ssim(a, b, window):
    def blur(x):
        return F.conv2d(x, window, padding=5)

    x, y = blur(a), blur(b)
    xx, yy, xy = x.square(), y.square(), x * y
    vx, vy, cov = blur(a * a) - xx, blur(b * b) - yy, blur(a * b) - xy
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    score = ((2 * xy + c1) * (2 * cov + c2)) / ((xx + yy + c1) * (vx + vy + c2))
    return score.mean(1).mean(1).mean(1)


def volume_ssim(gt, sr):
    g = torch.tensor([exp(-i ** 2 / (2 * 1.5 ** 2)) for i in range(-5, 6)], dtype=torch.float32)
    g = (g / g.sum()).unsqueeze(1)
    window = (g @ g.T)[None, None].to(device=gt.device, dtype=torch.float64)
    result = {}
    for name, axis in (("ssim_a", 2), ("ssim_c", 1), ("ssim_s", 0)):
        x, y = gt.movedim(axis, 0), sr.movedim(axis, 0)
        planes = [_ssim(a.contiguous()[:, None].double(), b.contiguous()[:, None].double(), window)
                  for a, b in zip(x.split(16), y.split(16))]
        result[name] = torch.cat(planes).mean().item()
    return result
