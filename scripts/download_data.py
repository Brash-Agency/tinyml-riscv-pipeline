"""Download CIFAR-10 (~170 MB) into data/ using torchvision."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinyml.data import get_datasets  # noqa: E402

train, test = get_datasets(ROOT / "data", download=True)
print(f"CIFAR-10 ready: {len(train)} train / {len(test)} test images in {ROOT / 'data'}")
