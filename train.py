import json
import random

import numpy as np
import torch
from torch.nn.functional import l1_loss
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import arguments
from data import TrainVolumes
from model import ESAone


def main():
    args = arguments(training=True)
    if not torch.cuda.is_available():
        raise SystemExit(1)
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    loader = DataLoader(TrainVolumes(args), batch_size=1, shuffle=False, num_workers=0)
    net = ESAone(args.scale, sam_checkpoint=args.sam_checkpoint).cuda().train()
    optimizer = torch.optim.AdamW(
        (p for p in net.parameters() if p.requires_grad),
        lr=0.001, weight_decay=0.0001, betas=(0.9, 0.999), eps=1e-7,
    )
    scaler = torch.amp.GradScaler("cuda")
    args.output.mkdir(parents=True, exist_ok=False)
    losses = []
    for batch in tqdm(loader, desc=args.task):
        hr = batch[0]
        lr = hr[..., ::args.scale].contiguous().cuda()
        hr = hr.cuda()
        optimizer.zero_grad()
        with torch.autocast("cuda"):
            student, teacher = net(lr)
            loss = l1_loss(student, hr) + l1_loss(teacher, hr) + l1_loss(student, teacher.detach())
        scaler.scale(loss).backward()
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < scale:
            raise SystemExit(1)
        losses.append(loss.item())
    if int(optimizer.state[net.student.tail_out.weight]["step"].item()) != 150:
        raise SystemExit(1)
    path = args.output / (args.task + ".pth")
    torch.save({"student_state_dict": net.student.state_dict(), "epoch": 1, "task": args.task}, path)
    settings = dict(feature_kernel=args.scale - 1, stratified=True, eps=optimizer.defaults["eps"])
    summary = dict(task=args.task, settings=settings, seed=1234, updates=len(losses),
                   mean_loss=sum(losses) / len(losses))
    (args.output / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
