// Instrument the repository's raw signature runner without forking its I/O or delegate setup.
#include <chrono>
#include <cstdio>
#include <sys/resource.h>
#include "litert/c/litert_compiled_model.h"

static LiteRtStatus timed_run(LiteRtCompiledModel model, LiteRtParamIndex index,
                              size_t ni, LiteRtTensorBuffer* in, size_t no, LiteRtTensorBuffer* out) {
  LiteRtDelegationMetricsConst metrics;
  int total = 0;
  LiteRtParamIndex count = 0;
  if (LiteRtCompiledModelGetDelegationMetrics(model, &metrics) == kLiteRtStatusOk &&
      LiteRtGetDelegationMetricsTotalNodeCount(metrics, &total) == kLiteRtStatusOk &&
      LiteRtGetNumDelegationMetricsAccelerators(metrics, &count) == kLiteRtStatusOk) {
    for (LiteRtParamIndex i = 0; i < count; ++i) {
      LiteRtAcceleratorDelegationMetricsConst entry;
      int nodes, partitions;
      const char* name;
      if (LiteRtGetDelegationMetricsAccelerator(metrics, i, &entry) == kLiteRtStatusOk &&
          LiteRtGetAcceleratorDelegationMetricsName(entry, &name) == kLiteRtStatusOk &&
          LiteRtGetAcceleratorDelegationMetricsDelegatedNodeCount(entry, &nodes) == kLiteRtStatusOk &&
          LiteRtGetAcceleratorDelegationMetricsPartitionCount(entry, &partitions) == kLiteRtStatusOk)
        std::fprintf(stderr, "CTC delegate %d %d %d %s\n", nodes, total, partitions, name);
    }
  }
  auto start = std::chrono::steady_clock::now();
  auto rc = LiteRtRunCompiledModel(model, index, ni, in, no, out);
  std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  struct rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  std::fprintf(stderr, "CTC invoke %.6f %ld\n", elapsed.count(), usage.ru_maxrss);
  return rc;
}

#define LiteRtRunCompiledModel timed_run
#include "../irodori_tts_work/phone/dit.cc"
