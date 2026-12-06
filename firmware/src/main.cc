// ResNet-8 INT8 inference with TFLite Micro on a bare-metal VexRiscv core.
//
// For each embedded CIFAR-10 test image: run inference, time it with the
// mcycle/minstret CSRs, and compare the int8 output logits byte-for-byte with
// the desktop TFLite interpreter. Output is machine-readable CSV-ish lines on
// the UART, parsed by scripts/parse_sim_log.py:
//   MODEL,...     model + arena info
//   RESULT,...    one line per image
//   LAYERS_BEGIN / CSV from MicroProfiler / LAYERS_END   (image 0 only)
//   SUMMARY,...
//   ~~~DONE~~~    tells Renode to exit
#include <cstdint>
#include <cstring>

#include "model_data.h"
#include "platform.h"
#include "printf/printf.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_profiler.h"
#include "test_data.h"

#ifndef FW_NUM_IMAGES
#define FW_NUM_IMAGES TEST_N
#endif

namespace {
constexpr size_t kArenaSize = 96 * 1024;
alignas(16) uint8_t g_arena[kArenaSize];

void done() {
  printf_("~~~DONE~~~\r\n");
  for (;;) __asm__ volatile("wfi");
}
}  // namespace

int main() {
  printf_("\r\n=== tinyml-riscv-pipeline: ResNet-8 INT8 / TFLM / VexRiscv ===\r\n");

  const tflite::Model* model = tflite::GetModel(g_model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    printf_("ERROR,schema version %lu != %d\r\n", (unsigned long)model->version(), TFLITE_SCHEMA_VERSION);
    done();
  }

  // Only the ops ResNet-8 uses get linked in (the rest is garbage-collected).
  static tflite::MicroMutableOpResolver<9> resolver;
  resolver.AddConv2D();
  resolver.AddAdd();
  resolver.AddPad();
  resolver.AddMean();
  resolver.AddFullyConnected();
  resolver.AddReshape();
  resolver.AddAveragePool2D();
  resolver.AddQuantize();
  resolver.AddDequantize();

  static tflite::MicroProfiler profiler;
  static tflite::MicroInterpreter interpreter(model, resolver, g_arena, kArenaSize,
                                              nullptr, &profiler);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf_("ERROR,AllocateTensors failed (arena %u bytes)\r\n", (unsigned)kArenaSize);
    done();
  }

  TfLiteTensor* input = interpreter.input(0);
  TfLiteTensor* output = interpreter.output(0);
  if (input->type != kTfLiteInt8 || input->bytes != TEST_IMG_BYTES ||
      output->type != kTfLiteInt8 || output->bytes != TEST_CLASSES) {
    printf_("ERROR,unexpected tensor shapes/types\r\n");
    done();
  }
  printf_("MODEL,model_bytes=%u,arena_size=%u,arena_used=%u,clock_hz=%u\r\n",
          g_model_data_len, (unsigned)kArenaSize, (unsigned)interpreter.arena_used_bytes(),
          (unsigned)PLATFORM_CLOCK_HZ);

  int correct = 0, bitexact = 0;
  uint64_t sum_cycles = 0, sum_instr = 0;
  for (int i = 0; i < FW_NUM_IMAGES; ++i) {
    std::memcpy(input->data.int8, test_images[i], TEST_IMG_BYTES);
    profiler.ClearEvents();

    const uint64_t c0 = read_mcycle(), n0 = read_minstret();
    const TfLiteStatus st = interpreter.Invoke();
    const uint64_t c1 = read_mcycle(), n1 = read_minstret();
    if (st != kTfLiteOk) {
      printf_("ERROR,Invoke failed on image %d\r\n", i);
      done();
    }

    const int8_t* out = output->data.int8;
    int pred = 0;
    for (int k = 1; k < TEST_CLASSES; ++k)
      if (out[k] > out[pred]) pred = k;
    const int exact = std::memcmp(out, test_expected[i], TEST_CLASSES) == 0;
    int maxdiff = 0;
    for (int k = 0; k < TEST_CLASSES; ++k) {
      const int d = out[k] - test_expected[i][k];
      if (d > maxdiff) maxdiff = d;
      if (-d > maxdiff) maxdiff = -d;
    }
    correct += (pred == test_labels[i]);
    bitexact += exact;
    sum_cycles += c1 - c0;
    sum_instr += n1 - n0;

    printf_("RESULT,%d,%d,%d,%d,%d,%llu,%llu\r\n", i, test_labels[i], pred, exact, maxdiff,
            (unsigned long long)(c1 - c0), (unsigned long long)(n1 - n0));
    if (i == 0) {
      printf_("LAYERS_BEGIN\r\n");
      profiler.LogCsv();
      printf_("LAYERS_END\r\n");
    }
  }

  const int n = FW_NUM_IMAGES;
  printf_("SUMMARY,n=%d,correct=%d,bitexact=%d,avg_cycles=%llu,avg_instret=%llu,arena_used=%u\r\n",
          n, correct, bitexact, (unsigned long long)(sum_cycles / n),
          (unsigned long long)(sum_instr / n), (unsigned)interpreter.arena_used_bytes());
  done();
}
