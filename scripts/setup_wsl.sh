#!/usr/bin/env bash
# One-time WSL2 (Ubuntu) setup for weeks 2-3: TensorFlow for INT8 export,
# RISC-V GCC for bare-metal TFLM, and Renode for simulation.
# Run inside Ubuntu from the project folder:
#     bash scripts/setup_wsl.sh
set -euo pipefail

echo "== apt packages (asks for your Ubuntu password) =="
sudo apt-get update
sudo apt-get install -y build-essential git cmake unzip wget python3-venv python3-pip \
    gcc-riscv64-unknown-elf picolibc-riscv64-unknown-elf

echo "== Python venv for TensorFlow (in Linux home, not OneDrive) =="
VENV="$HOME/venvs/tinyml-tf"
[ -d "$VENV" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install numpy tensorflow-cpu ai-edge-litert

echo "== TFLite Micro source =="
mkdir -p "$HOME/src"
[ -d "$HOME/src/tflite-micro" ] || git clone --depth 1 https://github.com/tensorflow/tflite-micro "$HOME/src/tflite-micro"

echo "== Renode (portable) =="
if ! command -v renode >/dev/null 2>&1 && [ ! -d "$HOME/tools/renode" ]; then
    mkdir -p "$HOME/tools" && cd "$HOME/tools"
    wget -q https://builds.renode.io/renode-latest.linux-portable-dotnet.tar.gz
    mkdir renode && tar xf renode-latest.linux-portable-dotnet.tar.gz -C renode --strip-components=1
    rm renode-latest.linux-portable-dotnet.tar.gz
    cd - >/dev/null
fi

echo
"$VENV/bin/python" -c "import tensorflow as tf; print('tensorflow', tf.__version__)"
riscv64-unknown-elf-gcc --version | head -1
"$HOME/tools/renode/renode" --version 2>/dev/null | head -1 || true
echo "Done. Next: $VENV/bin/python scripts/export_tflite.py"
