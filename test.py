import json

import numpy as np
import torch
from tqdm import tqdm

from config import arguments
from data import axial, load_volume, subjects
from metrics import psnr, volume_ssim
from model import ESAone


def load_student(args):
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    net = ESAone(args.scale)
    net.student.load_state_dict(checkpoint["student_state_dict"])
    return net.cuda().eval()


@torch.inference_mode()
def reconstruct(net, lr, scale):
    count = lr.shape[-1] - 2
    sr = lr.new_zeros((*lr.shape[:2], (lr.shape[-1] - 1) * scale + 1))
    visits = torch.zeros_like(sr)
    for start in range(0, count, 8):
        batch = torch.stack([lr[..., i:i + 3] for i in range(start, min(start + 8, count))])
        with torch.autocast("cuda"):
            predictions = net(batch)
        for i, patch in enumerate(predictions.clamp(0, 1), start):
            region = slice(i * scale, (i + 2) * scale + 1)
            sr[..., region] += patch
            visits[..., region] += 1
    return sr / visits.clamp_min(1)


def main():
    args = arguments()
    if not torch.cuda.is_available():
        raise SystemExit(1)
    paths = subjects(args.data_root, args.modality)
    torch.backends.cudnn.benchmark = True
    net = load_student(args)
    r = args.scale
    scores = []
    for path in tqdm(paths, desc=args.task):
        volume = axial(load_volume(path), args.modality)
        gt = torch.from_numpy((volume / 4095).astype(np.float32)).cuda()
        gt = gt[..., :gt.shape[-1] - (gt.shape[-1] - 1) % r]
        sr = reconstruct(net, gt[..., ::r], r)
        gt, sr = gt[..., r:-r], sr[..., r:-r]
        missing = torch.arange(gt.shape[-1], device=gt.device) % r != 0
        scores.append(dict(psnr=psnr(sr, gt), **volume_ssim(gt, sr),
                           missing_psnr=psnr(sr[..., missing], gt[..., missing])))
    means = {k: sum(row[k] for row in scores) / len(scores) for k in scores[0]}
    report = json.dumps(dict(task=args.task, subjects=len(scores), **means), indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as handle:
            handle.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
