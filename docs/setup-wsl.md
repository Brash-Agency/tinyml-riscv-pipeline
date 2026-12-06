# Optional: running the pipeline in WSL2 instead of native Windows

The default path is native Windows (see the README). Use WSL2 only if you want
to keep Windows Smart App Control on: it blocks TensorFlow's unsigned DLLs on
Windows but does not apply inside Linux.

1. PowerShell as Administrator: `wsl --install -d Ubuntu-24.04`, then reboot.
2. Inside Ubuntu, from the project folder: `bash scripts/setup_wsl.sh`
   (apt toolchain, TensorFlow venv, TFLite Micro, Renode).
3. Build the firmware with `-DRISCV_GCC_DIR=/usr/bin` and the
   `riscv64-unknown-elf-` prefix (edit `firmware/toolchain-riscv.cmake`).

Keep build trees in the Linux filesystem (`~/`), not under `/mnt/c/.../OneDrive`.
