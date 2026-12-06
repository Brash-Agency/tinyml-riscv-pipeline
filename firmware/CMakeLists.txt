# Bare-metal TFLite Micro firmware for VexRiscv (rv32im), built on Windows or Linux.
#
#   cmake -S firmware -B firmware/build -G Ninja -DCMAKE_TOOLCHAIN_FILE=firmware/toolchain-riscv.cmake
#   cmake --build firmware/build
cmake_minimum_required(VERSION 3.20)
project(tinyml_fw C CXX ASM)

if(NOT TFLM_ROOT)
  file(TO_CMAKE_PATH "$ENV{LOCALAPPDATA}/tinyml-tools/tflite-micro" TFLM_ROOT)
endif()
set(TFLM_ROOT "${TFLM_ROOT}" CACHE PATH "tflite-micro checkout")
set(FW_NUM_IMAGES "" CACHE STRING "Limit the number of test images (empty = all embedded)")
set(RISCV_MARCH "rv32im_zicsr_zifencei" CACHE STRING "Must match the simulated core")

set(M  ${TFLM_ROOT}/tensorflow/lite/micro)
set(DL ${M}/tools/make/downloads)
if(NOT EXISTS ${DL}/flatbuffers)
  message(FATAL_ERROR "Run tflite-micro's download_dependencies.py first (see docs/).")
endif()

# ---------------------------------------------------------------- flags
set(ARCH_FLAGS -march=${RISCV_MARCH} -mabi=ilp32 -mcmodel=medany -mexplicit-relocs)
set(COMMON_FLAGS ${ARCH_FLAGS}
  -O2 -g
  -ffunction-sections -fdata-sections
  -fno-unwind-tables -fno-asynchronous-unwind-tables
  -funsigned-char -fno-delete-null-pointer-checks -fomit-frame-pointer
  -fno-builtin-printf -fmessage-length=0)
set(CXX_ONLY_FLAGS -std=c++17 -fno-rtti -fno-exceptions -fno-threadsafe-statics
  -fno-use-cxa-atexit -fpermissive -Wno-psabi)
set(TFLM_DEFINES
  NDEBUG
  TF_LITE_MCU_DEBUG_LOG
  TF_LITE_USE_GLOBAL_CMATH_FUNCTIONS
  TF_LITE_USE_GLOBAL_MIN
  TF_LITE_USE_GLOBAL_MAX
  TFLM_REMOVE_VIRTUAL_DELETE
  TF_LITE_DISABLE_X86_NEON
  FLATBUFFERS_LOCALE_INDEPENDENT=0
  FLATBUFFERS_PREFER_PRINTF=1)
set(TFLM_INCLUDES ${TFLM_ROOT} ${DL} ${DL}/flatbuffers/include ${DL}/kissfft ${DL}/eyalroz_printf/src)

function(apply_flags tgt)
  target_compile_options(${tgt} PRIVATE ${COMMON_FLAGS}
    $<$<COMPILE_LANGUAGE:CXX>:${CXX_ONLY_FLAGS}>
    $<$<COMPILE_LANGUAGE:C>:-std=c17>)
  target_compile_definitions(${tgt} PRIVATE ${TFLM_DEFINES})
  target_include_directories(${tgt} PRIVATE ${TFLM_INCLUDES})
endfunction()

# ---------------------------------------------------------------- TFLM library
# Same source set as TFLM's Makefile: the base wildcards plus the kernel list in
# tools/make/sources.inc, minus tests and the generic debug_log/micro_time (our
# platform provides those).
file(GLOB TFLM_SRCS
  ${M}/*.cc
  ${M}/arena_allocator/*.cc
  ${M}/memory_planner/*.cc
  ${M}/kernels/internal/*.cc
  ${M}/kernels/internal/reference/*.cc)
file(READ ${M}/tools/make/sources.inc SOURCES_INC)
string(REGEX MATCHALL "tensorflow/lite/micro/kernels/[A-Za-z0-9_]+\\.cc" KERNEL_SRCS "${SOURCES_INC}")
list(REMOVE_DUPLICATES KERNEL_SRCS)
list(TRANSFORM KERNEL_SRCS PREPEND ${TFLM_ROOT}/)
list(APPEND TFLM_SRCS ${KERNEL_SRCS} ${DL}/eyalroz_printf/src/printf/printf.c)
list(FILTER TFLM_SRCS EXCLUDE REGEX "_test\\.cc$|/debug_log\\.cc$|/micro_time\\.cc$|fake_micro_context|mock_micro_graph|test_helper")

add_library(tflm STATIC ${TFLM_SRCS})
apply_flags(tflm)

# ---------------------------------------------------------------- firmware
add_executable(tinyml_fw.elf
  platform/start.S
  platform/platform.c
  platform/tflm_platform.cc
  src/main.cc
  model/model_data.cc
  model/test_data.cc)
apply_flags(tinyml_fw.elf)
target_include_directories(tinyml_fw.elf PRIVATE platform model)
if(FW_NUM_IMAGES)
  target_compile_definitions(tinyml_fw.elf PRIVATE FW_NUM_IMAGES=${FW_NUM_IMAGES})
endif()
target_link_libraries(tinyml_fw.elf PRIVATE tflm)
target_link_options(tinyml_fw.elf PRIVATE ${ARCH_FLAGS}
  -nostartfiles --specs=nano.specs -mno-relax
  -T ${CMAKE_CURRENT_SOURCE_DIR}/platform/link.ld
  -Wl,--gc-sections -Wl,-Map=${CMAKE_CURRENT_BINARY_DIR}/tinyml_fw.map)
target_link_libraries(tinyml_fw.elf PRIVATE m c gcc)

add_custom_command(TARGET tinyml_fw.elf POST_BUILD
  COMMAND ${CMAKE_SIZE} -A $<TARGET_FILE:tinyml_fw.elf> > ${CMAKE_CURRENT_BINARY_DIR}/size.txt
  COMMAND ${CMAKE_SIZE} $<TARGET_FILE:tinyml_fw.elf>
  VERBATIM)
