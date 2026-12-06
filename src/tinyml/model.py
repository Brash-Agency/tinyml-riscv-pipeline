"""ResNet-8 for CIFAR-10, following the MLPerf Tiny image-classification reference.

Layout: conv3x3(16) -> 3 residual stacks (16, 32, 64 filters; strides 1, 2, 2)
-> global average pool -> linear(10). About 78k parameters, about 12.5M MACs.
Only ops that TFLite Micro supports well (Conv2D, Add, ReLU, AvgPool, FC) are used,
and BatchNorm folds into the convs at export time.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualStack(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = None
        if stride != 1 or in_ch != out_ch:
            # 1x1 projection when the shape changes, as in the MLPerf Tiny model.
            self.shortcut = nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=True)

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        s = x if self.shortcut is None else self.shortcut(x)
        return F.relu(y + s)


class ResNet8(nn.Module):
    def __init__(self, num_classes: int = 10, widths=(16, 32, 64)):
        super().__init__()
        w1, w2, w3 = widths
        self.stem = nn.Conv2d(3, w1, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(w1)
        self.stack1 = ResidualStack(w1, w1, stride=1)
        self.stack2 = ResidualStack(w1, w2, stride=2)
        self.stack3 = ResidualStack(w2, w3, stride=2)
        self.fc = nn.Linear(w3, num_classes)

    def forward(self, x):
        x = F.relu(self.bn(self.stem(x)))
        x = self.stack3(self.stack2(self.stack1(x)))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_macs(model: nn.Module, input_shape=(1, 3, 32, 32)) -> dict:
    """Count multiply-accumulates for Conv2d and Linear layers with forward hooks.

    Returns {"total": int, "per_layer": [(name, kind, macs), ...]}.
    BatchNorm, ReLU, Add and pooling are excluded: they are negligible and fold
    away or become cheap elementwise ops on the target.
    """
    per_layer = []

    def hook(name):
        def fn(mod, inp, out):
            if isinstance(mod, nn.Conv2d):
                k = mod.kernel_size[0] * mod.kernel_size[1]
                macs = out.numel() // out.shape[0] * k * (mod.in_channels // mod.groups)
                per_layer.append((name, "conv2d", int(macs)))
            elif isinstance(mod, nn.Linear):
                per_layer.append((name, "linear", int(mod.in_features * mod.out_features)))
        return fn

    handles = [m.register_forward_hook(hook(n)) for n, m in model.named_modules()
               if isinstance(m, (nn.Conv2d, nn.Linear))]
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_shape))
    model.train(was_training)
    for h in handles:
        h.remove()
    return {"total": sum(m for _, _, m in per_layer), "per_layer": per_layer}
