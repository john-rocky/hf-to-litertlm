// Shared CPU graph wrapper for the document runners.
#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"

namespace {
using Floats = std::vector<float>;
using Clock = std::chrono::steady_clock;

void Check(LiteRtStatus status) {
  if (status != kLiteRtStatusOk) throw std::runtime_error("LiteRT status " + std::to_string(status));
}

struct Graph {
  LiteRtModel model{};
  LiteRtOptions options{};
  LiteRtCompiledModel compiled{};
  std::vector<LiteRtTensorBuffer> inputs, outputs;
  std::vector<size_t> input_sizes, output_sizes;

  Graph(LiteRtEnvironment env, const std::string& file) {
    std::fprintf(stderr, "Loading %s\n", file.c_str());
    Check(LiteRtCreateModelFromFile(env, file.c_str(), &model));
    Check(LiteRtCreateOptions(&options));
    Check(LiteRtSetOptionsHardwareAccelerators(options, kLiteRtHwAcceleratorCpu));
    LiteRtOpaqueOptions cpu{};
    Check(LiteRtCreateOpaqueOptions("xnnpack", strdup("num_threads = 4\n"), std::free, &cpu));
    Check(LiteRtAddOpaqueOptions(options, cpu));
    Check(LiteRtCreateCompiledModel(env, model, options, &compiled));
    LiteRtSignature sig{};
    Check(LiteRtGetModelSignature(model, 0, &sig));
    for (bool in : {true, false}) {
      size_t count;
      Check((in ? LiteRtGetNumSignatureInputs : LiteRtGetNumSignatureOutputs)(sig, &count));
      for (size_t i = 0; i < count; ++i) {
        LiteRtTensor t{};
        LiteRtRankedTensorType type{};
        LiteRtTensorBufferRequirements req{};
        LiteRtTensorBuffer buffer{};
        size_t n;
        Check((in ? LiteRtGetSignatureInputTensorByIndex : LiteRtGetSignatureOutputTensorByIndex)(sig, i, &t));
        Check(LiteRtGetRankedTensorType(t, &type));
        n = 1;
        for (int d = 0; d < type.layout.rank; ++d) n *= type.layout.dimensions[d];
        Check((in ? LiteRtGetCompiledModelInputBufferRequirements :
                    LiteRtGetCompiledModelOutputBufferRequirements)(compiled, 0, i, &req));
        Check(LiteRtCreateManagedTensorBufferFromRequirements(env, &type, req, &buffer));
        (in ? inputs : outputs).push_back(buffer);
        (in ? input_sizes : output_sizes).push_back(n);
      }
    }
  }

  ~Graph() {
    for (auto b : inputs) LiteRtDestroyTensorBuffer(b);
    for (auto b : outputs) LiteRtDestroyTensorBuffer(b);
    LiteRtDestroyCompiledModel(compiled);
    LiteRtDestroyOptions(options);
    LiteRtDestroyModel(model);
  }

  void Write(size_t i, const void* data, size_t n) {
    if (input_sizes.at(i) != n) throw std::runtime_error("Unexpected input shape");
    void* dest;
    Check(LiteRtLockTensorBuffer(inputs[i], &dest, kLiteRtTensorBufferLockModeWrite));
    std::memcpy(dest, data, n * 4);
    Check(LiteRtUnlockTensorBuffer(inputs[i]));
  }

  Floats Read(size_t i) {
    Floats result(output_sizes.at(i));
    void* src;
    Check(LiteRtLockTensorBuffer(outputs[i], &src, kLiteRtTensorBufferLockModeRead));
    std::memcpy(result.data(), src, result.size() * 4);
    Check(LiteRtUnlockTensorBuffer(outputs[i]));
    return result;
  }

  void Invoke() {
    Check(LiteRtRunCompiledModel(compiled, 0, inputs.size(), inputs.data(), outputs.size(), outputs.data()));
  }
};

}  // namespace
