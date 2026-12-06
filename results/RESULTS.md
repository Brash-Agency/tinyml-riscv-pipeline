| Stage | Top-1 (%) | Model size (KB) | Instructions / inference | Est. latency @100 MHz, IPC 1 (ms) | Tensor arena (KB) |
| --- | --- | --- | --- | --- | --- |
| FP32, PyTorch (10,000 test images) | 85.63 | 304.5 | - | - | - |
| FP32, TFLite desktop (10,000) | 85.63 | 312.1 | - | - | - |
| INT8 PTQ, TFLite desktop (10,000) | 85.70 | 93.9 | - | - | - |
| INT8, TFLM on VexRiscv rv32im, Renode (100 images) | 89.00 | 93.9 | 128.6 M | 1286 | 55.3 |

- Model: ResNet-8, 77,946 parameters, 12.50 M MACs per inference.
- INT8 PTQ: 3.32x smaller, +0.07 pp accuracy vs FP32 (full-integer, per-channel weights, 1000 calibration images).
- On-target (100-image subset, so top-1 there is a sanity check, not the accuracy figure): 99.00% of outputs bit-exact with desktop TFLite reference kernels (max difference 1 LSB), predictions identical on 100.00%; 10.3 instructions per MAC overall.
- Cycle share by op: CONV_2D 96.1%, ADD 3.1%, MEAN 0.5%, PAD 0.3%, FULLY_CONNECTED 0.0%.
- Firmware ELF: .text 123.6 KB, .rodata 409.7 KB (includes the model and the embedded test images), .bss 176.6 KB.
- Renode is instruction-accurate, not cycle-accurate: mcycle = minstret there, so latency assumes IPC 1.
