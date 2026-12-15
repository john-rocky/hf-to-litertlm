// Android arm64 / Linux smoke runner for the Nemotron Parse split graphs.
// Input is the exact normalized NCHW float32 page from run.py. Output is JSON.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/resource.h>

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

std::vector<int> Decode(LiteRtEnvironment env, const Floats& page) {
  std::vector<Floats> cache;
  {
    Graph cross(env, "cross.tflite");
    cross.Write(0, page.data(), page.size());
    cross.Invoke();
    for (int i = 0; i < 20; ++i) cache.push_back(cross.Read(i));
  }
  Graph step(env, "decode.tflite");
  const size_t capacity = step.input_sizes.at(1);
  Floats mask(capacity, -1e9f);
  mask.back() = 0;
  const size_t past = capacity - 1;
  Floats zero(past * 1024);
  for (int j = 0; j < 20; ++j) {
    int index = 2 + 4 * (j / 2) + j % 2;
    step.Write(index, zero.data(), zero.size());
    step.Write(index + 2, cache[j].data(), cache[j].size());
  }
  cache.clear();
  std::vector<int> ids{2, 0, 50004, 50008, 50001, 50010};
  const size_t prompt = ids.size();
  std::vector<bool> seen(72256);
  for (size_t pos = 0; pos < capacity; ++pos) {
    seen.at(ids.at(pos)) = true;
    step.Write(0, &ids[pos], 1);
    step.Write(1, mask.data(), capacity);
    step.Invoke();
    if (pos + 1 >= prompt) {
      auto scores = step.Read(0);
      for (size_t t = 0; t < scores.size(); ++t) {
        if (!std::isfinite(scores[t])) throw std::runtime_error("Non-finite logit");
        if (seen.at(t)) scores[t] = scores[t] < 0 ? scores[t] * 1.1f : scores[t] / 1.1f;
      }
      ids.push_back(std::max_element(scores.begin(), scores.end()) - scores.begin());
      if (ids.back() == 2 || pos == past) break;
    }
    for (int j = 0; j < 20; ++j) {
      const auto row = step.Read(1 + j);
      if (row.size() != 1024) throw std::runtime_error("Unexpected self KV shape");
      auto b = step.inputs.at(2 + 4 * (j / 2) + j % 2);
      void* dst;
      Check(LiteRtLockTensorBuffer(b, &dst, kLiteRtTensorBufferLockModeReadWrite));
      for (int h = 0; h < 16; ++h) {
        std::copy_n(row.data() + h * 64, 64, static_cast<float*>(dst) + (h * past + pos) * 64);
      }
      Check(LiteRtUnlockTensorBuffer(b));
    }
    mask[pos] = 0;
  }
  return ids;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 2) throw std::runtime_error("Usage from graph directory: ./parse page.f32");
  const auto start = Clock::now();
  Floats x(3 * 1280 * 1024);
  std::ifstream in(argv[1], std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(x.data()), x.size() * 4) || in.peek() != EOF)
    throw std::runtime_error("Expected a single normalized float32 page");
  LiteRtEnvironment env{};
  Check(LiteRtCreateEnvironment(0, nullptr, &env));
  for (int i = 0; i <= 32; i += 4) {
    char name[64];
    std::snprintf(name, sizeof(name), "vision_encoder_%02d.tflite", i);
    Graph vision(env, i == 32 ? "vision_adapter.tflite" : name);
    vision.Write(0, x.data(), x.size());
    vision.Invoke();
    x = vision.Read(0);
  }
  auto ids = Decode(env, x);
  LiteRtDestroyEnvironment(env);
  struct rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  std::printf("{\"seconds\":%.3f,\"peak_kib\":%ld,\"ids\":[",
              std::chrono::duration<double>(Clock::now() - start).count(), usage.ru_maxrss);
  for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
  std::puts("]}");
  return ids.back() == 2 ? 0 : 1;
} catch (const std::exception& error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 2;
}
