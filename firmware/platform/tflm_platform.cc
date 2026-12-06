// TFLM platform hooks for bare-metal VexRiscv: logging over the LiteX UART and
// profiling ticks from the mcycle CSR. Replaces TFLM's generic debug_log.cc and
// micro_time.cc.
#include <cstdarg>
#include <cstddef>
#include <cstdint>

#include "printf/printf.h"
#include "platform.h"
#include "tensorflow/lite/micro/debug_log.h"
#include "tensorflow/lite/micro/micro_time.h"

extern "C" void DebugLog(const char* format, va_list args) {
#ifndef TF_LITE_STRIP_ERROR_STRINGS
  char buf[256];
  vsnprintf_(buf, sizeof(buf), format, args);
  uart_puts(buf);
#endif
}

#ifndef TF_LITE_STRIP_ERROR_STRINGS
extern "C" int DebugVsnprintf(char* buffer, size_t buf_size, const char* format,
                              va_list vlist) {
  return vsnprintf_(buffer, buf_size, format, vlist);
}
#endif

namespace tflite {
namespace micro {

uint32_t ticks_per_second() { return PLATFORM_CLOCK_HZ; }

// Low 32 bits of mcycle: fine for per-op deltas (wraps after ~43 s at 100 MHz).
uint32_t GetCurrentTimeTicks() { return static_cast<uint32_t>(read_mcycle()); }

}  // namespace micro
}  // namespace tflite
