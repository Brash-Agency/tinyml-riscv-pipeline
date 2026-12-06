"""Parse the firmware's UART log from Renode into metrics + a per-layer profile.

Usage:  python scripts/parse_sim_log.py results/sim_uart.log [--tflite models/resnet8_int8.tflite]

Writes:
  results/sim_metrics.json     accuracy, bit-exactness, instructions/cycles per inference, memory
  results/sim_layers.csv       per-op ticks (image 0), MACs from the .tflite, cycles/MAC
  results/sim_layers.png       per-layer cycle share chart

TFLM executes operators in subgraph order, so profiler event i == operator i.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_log(text: str):
    model, summary, results, layers = {}, {}, [], []
    in_layers = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("ERROR,"):
            sys.exit(f"firmware reported: {line}")
        if line.startswith("MODEL,"):
            model = {k: int(v) for k, v in (kv.split("=") for kv in line.split(",")[1:])}
        elif line.startswith("SUMMARY,"):
            summary = {k: int(v) for k, v in (kv.split("=") for kv in line.split(",")[1:])}
        elif line.startswith("RESULT,"):
            _, i, label, pred, exact, maxdiff, cyc, ins = line.split(",")
            results.append(dict(i=int(i), label=int(label), pred=int(pred), exact=int(exact),
                                maxdiff=int(maxdiff), cycles=int(cyc), instret=int(ins)))
        elif line == "LAYERS_BEGIN":
            in_layers = True
        elif line == "LAYERS_END":
            in_layers = False
        elif in_layers:
            m = re.match(r"^(\d+),([A-Z0-9_]+),(\d+)$", line)
            if m:
                layers.append(dict(index=int(m[1]), op=m[2], ticks=int(m[3])))
    return model, summary, results, layers


def tflite_op_macs(path: Path):
    """(op_name, MACs) per operator, in execution order, from tensor shapes."""
    import tensorflow as tf  # noqa: PLC0415

    it = tf.lite.Interpreter(model_path=str(path))
    it.allocate_tensors()
    shapes = {t["index"]: t["shape"] for t in it.get_tensor_details()}
    ops = []
    for op in it._get_ops_details():  # noqa: SLF001 (public API has no equivalent)
        name, ins, outs = op["op_name"], op["inputs"], op["outputs"]
        macs = 0
        if name == "CONV_2D":
            w, o = shapes[ins[1]], shapes[outs[0]]          # w: [Cout, kh, kw, Cin]
            macs = int(o[1] * o[2] * o[3] * w[1] * w[2] * w[3])
        elif name == "DEPTHWISE_CONV_2D":
            w, o = shapes[ins[1]], shapes[outs[0]]          # w: [1, kh, kw, C]
            macs = int(o[1] * o[2] * o[3] * w[1] * w[2])
        elif name == "FULLY_CONNECTED":
            w = shapes[ins[1]]                              # w: [out, in]
            macs = int(w[0] * w[1])
        ops.append((name, macs))
    return ops


def plot_layers(rows, path: Path, title: str):
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    labels = [f"{r['index']}:{r['op']}" for r in rows]
    share = [r["share"] * 100 for r in rows]
    colors = ["#2a6fdb" if r["op"] == "CONV_2D" else "#9aa4b2" for r in rows]
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(rows) + 1.2))
    ax.barh(range(len(rows)), share, color=colors)
    ax.set_yticks(range(len(rows)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("share of inference cycles (%)")
    ax.set_title(title, fontsize=10)
    for i, s in enumerate(share):
        ax.text(s + 0.3, i, f"{s:.1f}%", va="center", fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?", default=str(ROOT / "results" / "sim_uart.log"))
    ap.add_argument("--tflite", default=str(ROOT / "models" / "resnet8_int8.tflite"))
    args = ap.parse_args()

    model, summary, results, layers = parse_log(Path(args.log).read_text(errors="replace"))
    if not summary:
        sys.exit("no SUMMARY line: did the firmware finish? check the log")

    n = summary["n"]
    avg_cyc, avg_ins = summary["avg_cycles"], summary["avg_instret"]
    metrics = {
        "simulator": "Renode litex_vexriscv (VexRiscv rv32im), instruction-accurate",
        "images": n,
        "top1_acc": summary["correct"] / n,
        "bitexact_vs_desktop": summary["bitexact"] / n,
        "max_logit_diff_lsb": max((r["maxdiff"] for r in results), default=None),        "avg_instructions_per_inference": avg_ins,
        "avg_mcycle_per_inference": avg_cyc,
        "est_latency_ms_at_100MHz_ipc1": avg_ins / 100e6 * 1e3,
        "arena_used_bytes": summary["arena_used"],
        "model_bytes": model.get("model_bytes"),
    }

    # Desktop INT8 predictions = argmax of the expected logits embedded in the firmware.
    td = ROOT / "firmware" / "model" / "test_data.cc"
    if td.exists():
        block = re.search(r"test_expected\[TEST_N\]\[TEST_CLASSES\] = \{(.*?)\};", td.read_text(), re.S)
        if block:
            exp = [list(map(int, r.split(","))) for r in re.findall(r"\{([^{}]*)\}", block[1])]
            agree = sum(r["pred"] == max(range(len(exp[r["i"]])), key=exp[r["i"]].__getitem__)
                        for r in results)
            metrics["pred_agrees_with_desktop"] = agree / len(results)

    res_dir = ROOT / "results"
    size_txt = res_dir / "firmware_size.txt"
    if size_txt.exists():
        sec = {}
        for line in size_txt.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].startswith(".") and parts[1].isdigit():
                sec[parts[0]] = int(parts[1])
        metrics["elf_text_bytes"] = sec.get(".text", 0)
        metrics["elf_rodata_bytes"] = sec.get(".rodata", 0)
        metrics["elf_bss_bytes"] = sec.get(".bss", 0)

    if layers:
        total = sum(r["ticks"] for r in layers)
        macs = []
        tfl = Path(args.tflite)
        if tfl.exists():
            try:
                macs = tflite_op_macs(tfl)
            except Exception as e:  # noqa: BLE001
                print(f"(skipping MACs: {e})")
        for r in layers:
            r["share"] = r["ticks"] / total
            if macs and r["index"] < len(macs):
                assert macs[r["index"]][0] == r["op"], "op order mismatch between log and .tflite"
                r["macs"] = macs[r["index"]][1]
                r["cycles_per_mac"] = r["ticks"] / r["macs"] if r["macs"] else ""
        with open(res_dir / "sim_layers.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["index", "op", "ticks", "share", "macs", "cycles_per_mac"],
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(layers)
        by_op = {}
        for r in layers:
            by_op[r["op"]] = by_op.get(r["op"], 0) + r["ticks"]
        metrics["cycle_share_by_op"] = {k: round(v / total, 4) for k, v in
                                        sorted(by_op.items(), key=lambda kv: -kv[1])}
        if macs:
            total_macs = sum(m for _, m in macs)
            metrics["total_macs"] = total_macs
            metrics["cycles_per_mac_overall"] = total / total_macs
        plot_layers(layers, res_dir / "sim_layers.png",
                    f"ResNet-8 INT8 on VexRiscv (Renode): {total / 1e6:.1f}M cycles, per-op share")

    (res_dir / "sim_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
