"""Dump a trained PyTorch checkpoint to a framework-neutral .npz (Windows side, needs torch).

Usage:  python scripts/export_weights.py [--ckpt models/resnet8_fp32.pt]

Writes models/<run>_weights.npz (state_dict as numpy arrays) plus a few
reference logits so the TensorFlow side can prove its rebuild is identical.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinyml.data import get_datasets  # noqa: E402
from tinyml.model import ResNet8  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "models" / "resnet8_fp32.pt"))
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = ResNet8(cfg["model"]["num_classes"], tuple(cfg["model"]["widths"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()

    arrays = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()
              if not k.endswith("num_batches_tracked")}

    # Reference: logits for the first 64 test images (NCHW float in [0,1]).
    _, test = get_datasets(ROOT / cfg["data_dir"])
    x = torch.stack([test[i][0] for i in range(64)])
    with torch.no_grad():
        ref_logits = model(x).numpy()
    arrays["__ref_input_nchw"] = x.numpy()
    arrays["__ref_logits"] = ref_logits

    out = Path(args.ckpt).with_name(Path(args.ckpt).stem + "_weights.npz")
    np.savez(out, **arrays)
    print(f"wrote {out}  ({len(arrays) - 2} tensors, checkpoint test acc {ck['test_acc'] * 100:.2f}%)")


if __name__ == "__main__":
    main()
