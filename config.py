import argparse
from pathlib import Path

TASKS = [f"{m}_x{r}" for m in ("T1", "T2", "PD") for r in (2, 4, 6)]


def arguments(training=False):
    parser = argparse.ArgumentParser(description="Train ESAone" if training else "Evaluate an ESAone student")
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--data-root", type=Path, default=Path("data/IXI-HH"))
    if training:
        parser.add_argument("--sam", type=Path, required=True, dest="sam_checkpoint")
    else:
        parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.modality, scale = args.task.split("_x")
    args.scale = int(scale)
    if training:
        args.output = args.output or Path("runs") / args.task
    else:
        args.weights = args.weights or Path("weights") / (args.task + ".pth")
    return args
