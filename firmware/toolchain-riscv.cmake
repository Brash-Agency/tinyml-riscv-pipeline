# Cross toolchain: xPack riscv-none-elf-gcc (bare metal).
set(CMAKE_SYSTEM_NAME Generic)
set(CMAKE_SYSTEM_PROCESSOR riscv32)

if(NOT RISCV_GCC_DIR)
  file(TO_CMAKE_PATH "$ENV{LOCALAPPDATA}/tinyml-tools/xpack-riscv-none-elf-gcc-15.2.0-1/bin" RISCV_GCC_DIR)
endif()
set(RISCV_GCC_DIR "${RISCV_GCC_DIR}" CACHE PATH "Directory holding riscv-none-elf-gcc")

if(CMAKE_HOST_WIN32)
  set(_exe ".exe")
endif()
set(CMAKE_C_COMPILER   "${RISCV_GCC_DIR}/riscv-none-elf-gcc${_exe}")
set(CMAKE_CXX_COMPILER "${RISCV_GCC_DIR}/riscv-none-elf-g++${_exe}")
set(CMAKE_ASM_COMPILER "${RISCV_GCC_DIR}/riscv-none-elf-gcc${_exe}")
set(CMAKE_SIZE         "${RISCV_GCC_DIR}/riscv-none-elf-size${_exe}")

set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
