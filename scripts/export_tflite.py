"""Rebuild ResNet-8 in Keras from the PyTorch weights, verify FP32 parity, then
export a full-integer INT8 TFLite model with post-training quantization.
(Linux/WSL side, needs tensorflow + numpy; no torch.)

Usage:  python scripts/export_tflite.py [--weights models/resnet8_fp32_weights.npz]

Writes:
  models/resnet8_int8.tflite          full-integer model (int8 in/out)
  models/resnet8_fp32.tflite          float reference model
  firmware/model/model_data.{h,cc}    the int8 model as a C array for TFLM
  firmware/model/test_data.{h,cc}     N quantized test images + labels + expected desktop outputs
  results/resnet8_int8_metrics.json   accuracy and size, FP32 vs INT8
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-5  # PyTorch BatchNorm default (Keras default is 1e-3)


# --------------------------------------------------------------------- data
def load_cifar(split: str):
    """Read the torchvision-downloaded CIFAR-10 pickles directly: NHWC float32 in [0,1]."""
    base = ROOT / "data" / "cifar-10-batches-py"
    files = [f"data_batch_{i}" for i in range(1, 6)] if split == "train" else ["test_batch"]
    xs, ys = [], []
    for f in files:
        with open(base / f, "rb") as fh:
            d = pickle.load(fh, encoding="bytes")
        xs.append(d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
        ys.append(np.array(d[b"labels"]))
    return np.concatenate(xs), np.concatenate(ys)  # uint8 NHWC, int labels


# ------------------------------------------------------------ keras model
def build_keras(w, widths=(16, 32, 64), num_classes=10):
    L = tf.keras.layers

    def conv(x, name, filters, k, stride, bias):
        if k == 3 and stride == 2:
            # PyTorch pads 1 on every side; TF 'same' with stride 2 pads (0, 1).
            # Pad explicitly so the two frameworks sample identical windows.
            x = L.ZeroPadding2D(1)(x)
            pad = "valid"
        else:
            pad = "same" if k == 3 else "valid"
        layer = L.Conv2D(filters, k, strides=stride, padding=pad, use_bias=bias, name=name.replace(".", "_"))
        y = layer(x)
        kernel = w[f"{name}.weight"].transpose(2, 3, 1, 0)  # OIHW -> HWIO
        layer.set_weights([kernel, w[f"{name}.bias"]] if bias else [kernel])
        return y

    def bn(x, name):
        layer = L.BatchNormalization(epsilon=EPS, name=name.replace(".", "_"))
        y = layer(x)
        layer.set_weights([w[f"{name}.weight"], w[f"{name}.bias"],
                           w[f"{name}.running_mean"], w[f"{name}.running_var"]])
        return y

    def stack(x, name, filters, stride, project):
        y = L.ReLU()(bn(conv(x, f"{name}.conv1", filters, 3, stride, False), f"{name}.bn1"))
        y = bn(conv(y, f"{name}.conv2", filters, 3, 1, False), f"{name}.bn2")
        s = conv(x, f"{name}.shortcut", filters, 1, stride, True) if project else x
        return L.ReLU()(L.Add()([y, s]))

    inp = tf.keras.Input((32, 32, 3), batch_size=1, name="image")
    x = L.ReLU()(bn(conv(inp, "stem", widths[0], 3, 1, False), "bn"))
    x = stack(x, "stack1", widths[0], 1, False)
    x = stack(x, "stack2", widths[1], 2, True)
    x = stack(x, "stack3", widths[2], 2, True)
    x = L.GlobalAveragePooling2D()(x)
    fc = L.Dense(num_classes, name="fc")
    out = fc(x)
    fc.set_weights([w["fc.weight"].T, w["fc.bias"]])
    return tf.keras.Model(inp, out, name="resnet8")


# ------------------------------------------------------------ tflite utils
def get_interpreter(model_bytes):
    # BUILTIN_REF = TFLite's reference kernels, the same integer arithmetic TFLM
    # uses. The default (XNNPACK) rounds slightly differently, which would make
    # the firmware's bit-exact check fail for reasons unrelated to the port.
    it = tf.lite.Interpreter(
        model_content=model_bytes,
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF)
    it.allocate_tensors()
    return it


def run_tflite(model_bytes, x_float, return_raw=False):
    """Run every image through the interpreter, quantizing inputs if the model is int8."""
    it = get_interpreter(model_bytes)
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    logits, raw = [], []
    for img in x_float:
        if inp["dtype"] == np.int8:
            s, z = inp["quantization"]
            q = np.clip(np.round(img / s) + z, -128, 127).astype(np.int8)
            it.set_tensor(inp["index"], q[None])
        else:
            it.set_tensor(inp["index"], img[None].astype(np.float32))
        it.invoke()
        o = it.get_tensor(out["index"])[0]
        raw.append(o.copy())
        if out["dtype"] == np.int8:
            s, z = out["quantization"]
            o = (o.astype(np.float32) - z) * s
        logits.append(o)
    logits = np.stack(logits)
    return (logits, np.stack(raw), inp, out) if return_raw else logits


def convert(model, saved_dir, rep_images=None):
    model.export(str(saved_dir), verbose=False)
    conv = tf.lite.TFLiteConverter.from_saved_model(str(saved_dir))
    if rep_images is not None:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = lambda: ([img[None]] for img in rep_images)
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()


def write_c_array(name, data: bytes, h_path: Path, cc_path: Path, align=16):
    h_path.parent.mkdir(parents=True, exist_ok=True)
    guard = h_path.name.upper().replace(".", "_")
    h_path.write_text(
        f"#ifndef {guard}\n#define {guard}\n\n"
        f"extern const unsigned char {name}[];\nextern const unsigned int {name}_len;\n\n#endif\n")
    body = ",\n".join("  " + ", ".join(f"0x{b:02x}" for b in data[i:i + 12]) for i in range(0, len(data), 12))
    cc_path.write_text(
        f'#include "{h_path.name}"\n\n'
        f"alignas({align}) const unsigned char {name}[] = {{\n{body}\n}};\n"
        f"const unsigned int {name}_len = {len(data)};\n")


def write_test_data(x_q, labels, expected_raw, h_path: Path, cc_path: Path):
    n = len(labels)
    h_path.write_text(
        "#ifndef TEST_DATA_H_\n#define TEST_DATA_H_\n\n#include <stdint.h>\n\n"
        f"#define TEST_N {n}\n#define TEST_IMG_BYTES {x_q[0].size}\n#define TEST_CLASSES {expected_raw.shape[1]}\n\n"
        "extern const int8_t test_images[TEST_N][TEST_IMG_BYTES];\n"
        "extern const uint8_t test_labels[TEST_N];\n"
        "/* int8 output logits from the desktop TFLite interpreter, for bit-exact checks */\n"
        "extern const int8_t test_expected[TEST_N][TEST_CLASSES];\n\n#endif\n")
    rows = lambda a: ",\n".join("  {" + ", ".join(str(int(v)) for v in r.ravel()) + "}" for r in a)  # noqa: E731
    cc_path.write_text(
        '#include "test_data.h"\n\n'
        f"const int8_t test_images[TEST_N][TEST_IMG_BYTES] = {{\n{rows(x_q)}\n}};\n"
        f"const uint8_t test_labels[TEST_N] = {{{', '.join(str(int(v)) for v in labels)}}};\n"
        f"const int8_t test_expected[TEST_N][TEST_CLASSES] = {{\n{rows(expected_raw)}\n}};\n")


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "models" / "resnet8_fp32_weights.npz"))
    ap.add_argument("--calib", type=int, default=1000, help="representative images for PTQ")
    ap.add_argument("--n-firmware", type=int, default=100, help="test images embedded in firmware")
    args = ap.parse_args()

    w = dict(np.load(args.weights))
    model = build_keras(w)

    # 1) FP32 parity with PyTorch on the reference batch.
    ref_x = w["__ref_input_nchw"].transpose(0, 2, 3, 1)
    keras_logits = np.concatenate([model(ref_x[i:i + 1], training=False).numpy() for i in range(len(ref_x))])
    max_err = float(np.abs(keras_logits - w["__ref_logits"]).max())
    print(f"Keras vs PyTorch FP32: max |logit diff| = {max_err:.2e}")
    assert max_err < 1e-3, "Keras rebuild does not match PyTorch; check padding/layout"

    x_train, _ = load_cifar("train")
    x_test, y_test = load_cifar("test")
    x_test_f = x_test.astype(np.float32) / 255.0
    rng = np.random.default_rng(0)
    calib = x_train[rng.choice(len(x_train), args.calib, replace=False)].astype(np.float32) / 255.0

    models_dir = ROOT / "models"
    tmp = models_dir / "_saved_model"

    # 2) Float TFLite (reference) and full-integer INT8 TFLite.
    fp32_bytes = convert(model, tmp)
    int8_bytes = convert(model, tmp, rep_images=calib)
    (models_dir / "resnet8_fp32.tflite").write_bytes(fp32_bytes)
    (models_dir / "resnet8_int8.tflite").write_bytes(int8_bytes)

    # 3) Accuracy on the full test set.
    print("Evaluating FP32 TFLite on 10,000 test images...")
    fp32_acc = float((run_tflite(fp32_bytes, x_test_f).argmax(1) == y_test).mean())
    print("Evaluating INT8 TFLite on 10,000 test images...")
    logits, raw, inp, _ = run_tflite(int8_bytes, x_test_f, return_raw=True)
    int8_acc = float((logits.argmax(1) == y_test).mean())

    # 4) Firmware artefacts: model array + N quantized test images with expected outputs.
    fw = ROOT / "firmware" / "model"
    write_c_array("g_model_data", int8_bytes, fw / "model_data.h", fw / "model_data.cc")
    s, z = inp["quantization"]
    n = args.n_firmware
    x_q = np.clip(np.round(x_test_f[:n] / s) + z, -128, 127).astype(np.int8)
    write_test_data(x_q, y_test[:n], raw[:n], fw / "test_data.h", fw / "test_data.cc")

    metrics = {
        "keras_vs_torch_max_logit_diff": max_err,
        "fp32_tflite_acc": fp32_acc,
        "int8_tflite_acc": int8_acc,
        "accuracy_drop_pp": (fp32_acc - int8_acc) * 100,
        "fp32_tflite_bytes": len(fp32_bytes),
        "int8_tflite_bytes": len(int8_bytes),
        "size_reduction_x": len(fp32_bytes) / len(int8_bytes),
        "input_scale": float(s),
        "input_zero_point": int(z),
        "calibration_images": args.calib,
        "tensorflow": tf.__version__,
    }
    (ROOT / "results" / "resnet8_int8_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
