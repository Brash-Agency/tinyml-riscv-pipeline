"""Train the FP32 ResNet-8 baseline on CIFAR-10.

Usage:  python scripts/train.py --config configs/resnet8_cifar10.yaml [--epochs N]

Writes:
  models/<run>.pt                  checkpoint (state_dict + config + metrics)
  results/<run>_metrics.json       accuracy, params, MACs, training time
  results/<run>_history.csv        per-epoch loss / accuracy / lr
  results/<run>_layers.csv         per-layer MACs (input for the profiler, P2)
  results/<run>_confusion.png      confusion matrix on the test set
"""
import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinyml.data import CLASSES, evaluate, get_loaders  # noqa: E402
from tinyml.model import ResNet8, count_macs, count_params  # noqa: E402


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_confusion(cm: torch.Tensor, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = (cm.float() / cm.sum(1, keepdim=True)).numpy()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "resnet8_cifar10.yaml"))
    ap.add_argument("--epochs", type=int, help="override train.epochs (e.g. 1 for a smoke test)")
    ap.add_argument("--run-name", help="override run_name")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    tc = cfg["train"]
    if args.epochs is not None:
        tc["epochs"] = args.epochs
    if args.run_name:
        cfg["run_name"] = args.run_name
    run = cfg["run_name"]

    set_seed(cfg["seed"])
    if tc.get("threads"):
        torch.set_num_threads(tc["threads"])
    device = torch.device(cfg.get("device", "cpu"))

    data_dir = ROOT / cfg["data_dir"]
    out_dir = ROOT / cfg["out_dir"]
    res_dir = ROOT / cfg["results_dir"]
    out_dir.mkdir(exist_ok=True)
    res_dir.mkdir(exist_ok=True)

    train_dl, test_dl = get_loaders(data_dir, tc["batch_size"], tc["num_workers"], download=True)

    model = ResNet8(cfg["model"]["num_classes"], tuple(cfg["model"]["widths"]))
    params = count_params(model)
    macs = count_macs(model)
    print(f"ResNet-8: {params:,} params, {macs['total'] / 1e6:.2f} M MACs/inference")
    model.to(device)

    opt = torch.optim.SGD(model.parameters(), lr=tc["lr"], momentum=tc["momentum"],
                          weight_decay=tc["weight_decay"], nesterov=True)
    steps = tc["epochs"] * len(train_dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], total_steps=steps,
                                                pct_start=0.15, anneal_strategy="cos")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=tc.get("label_smoothing", 0.0))

    history = []
    best_acc, t0 = 0.0, time.time()
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        te, run_loss, correct, seen = time.time(), 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            run_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            seen += y.size(0)
        test_acc, cm = evaluate(model, test_dl, device)
        row = dict(epoch=epoch, train_loss=run_loss / seen, train_acc=correct / seen,
                   test_acc=test_acc, lr=sched.get_last_lr()[0], seconds=time.time() - te)
        history.append(row)
        print(f"epoch {epoch:3d}/{tc['epochs']}  loss {row['train_loss']:.3f}  "
              f"train {row['train_acc'] * 100:5.2f}%  test {test_acc * 100:5.2f}%  "
              f"({row['seconds']:.0f}s)", flush=True)
        if test_acc >= best_acc:
            best_acc, best_cm = test_acc, cm
            torch.save({"state_dict": model.state_dict(), "config": cfg, "epoch": epoch,
                        "test_acc": test_acc}, out_dir / f"{run}.pt")

    metrics = {
        "run": run,
        "best_test_acc": best_acc,
        "final_test_acc": history[-1]["test_acc"],
        "params": params,
        "macs": macs["total"],
        "fp32_weight_bytes": params * 4,
        "epochs": tc["epochs"],
        "train_minutes": (time.time() - t0) / 60,
        "device": str(device),
        "torch": torch.__version__,
    }
    (res_dir / f"{run}_metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(res_dir / f"{run}_history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    with open(res_dir / f"{run}_layers.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["layer", "kind", "macs", "share"])
        for name, kind, m in macs["per_layer"]:
            w.writerow([name, kind, m, f"{m / macs['total']:.4f}"])
    save_confusion(best_cm, res_dir / f"{run}_confusion.png",
                   f"ResNet-8 FP32, CIFAR-10 test: {best_acc * 100:.2f}%")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":  # required on Windows for DataLoader workers
    main()
