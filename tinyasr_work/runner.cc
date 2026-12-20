// TinyASR full-context RNN-T. LiteRT C API setup adapted from the converter's
// raw signature and Haas runners (Apache-2.0). GPL-3.0-or-later.
#include <sys/resource.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"

namespace {
constexpr int kWindow = 2151, kFrames = 536, kWidth = 512, kVocab = 4128;

void Require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

#define RT(call) Require((call) == kLiteRtStatusOk, #call)

struct Tensor {
  LiteRtElementType dtype;
  std::vector<int> dims;
};

struct Graph {
  LiteRtModel model{};
  LiteRtOptions options{};
  LiteRtCompiledModel compiled{};
  std::vector<LiteRtTensorBuffer> in, out;

  Graph(LiteRtEnvironment env, const std::string& name, bool gpu,
        const std::vector<Tensor>& inputs, const std::vector<Tensor>& outputs) {
    RT(LiteRtCreateModelFromFile(env, (name + ".tflite").c_str(), &model));
    LiteRtParamIndex count;
    RT(LiteRtGetNumModelSignatures(model, &count));
    Require(count == 1, "expected one signature");
    LiteRtSignature sig;
    RT(LiteRtGetModelSignature(model, 0, &sig));
    const char* key;
    RT(LiteRtGetSignatureKey(sig, &key));
    Require(key && std::string(key) == "serving_default", "unexpected signature");
    RT(LiteRtCreateOptions(&options));
    RT(LiteRtSetOptionsHardwareAccelerators(
        options, gpu ? kLiteRtHwAcceleratorGpu : kLiteRtHwAcceleratorCpu));
    static char precision[] = "precision = 2\n";
    static char threads[] = "num_threads = 4\n";
    LiteRtOpaqueOptions settings;
    RT(LiteRtCreateOpaqueOptions(gpu ? "gpu_options" : "xnnpack",
        gpu ? precision : threads, [](void*) {}, &settings));
    RT(LiteRtAddOpaqueOptions(options, settings));
    RT(LiteRtCreateCompiledModel(env, model, options, &compiled));
    if (gpu) {
      bool full = false;
      RT(LiteRtCompiledModelIsNonCpuFullyAccelerated(compiled, &full));
      Require(full, "incomplete GPU delegation for " + name);
    }
    Metrics(name, gpu);
    Bind(env, sig, inputs, true);
    Bind(env, sig, outputs, false);
  }

  void Bind(LiteRtEnvironment env, LiteRtSignature sig,
            const std::vector<Tensor>& spec, bool input) {
    LiteRtParamIndex count;
    RT(input ? LiteRtGetNumSignatureInputs(sig, &count)
             : LiteRtGetNumSignatureOutputs(sig, &count));
    Require(count == spec.size(), "wrong signature arity");
    auto& buffers = input ? in : out;
    buffers.resize(count);
    for (LiteRtParamIndex i = 0; i < count; ++i) {
      LiteRtTensor tensor;
      LiteRtRankedTensorType type;
      LiteRtTensorBufferRequirements req;
      const char* key;
      if (input) {
        RT(LiteRtGetSignatureInputName(sig, i, &key));
        RT(LiteRtGetSignatureInputTensorByIndex(sig, i, &tensor));
        RT(LiteRtGetCompiledModelInputBufferRequirements(compiled, 0, i, &req));
      } else {
        RT(LiteRtGetSignatureOutputName(sig, i, &key));
        RT(LiteRtGetSignatureOutputTensorByIndex(sig, i, &tensor));
        RT(LiteRtGetCompiledModelOutputBufferRequirements(compiled, 0, i, &req));
      }
      RT(LiteRtGetRankedTensorType(tensor, &type));
      auto expected = (input ? "args_" : "output_") + std::to_string(i);
      const auto& shape = spec[i].dims;
      Require(key && expected == key && type.element_type == spec[i].dtype &&
              type.layout.rank == shape.size() &&
              std::equal(shape.begin(), shape.end(), type.layout.dimensions),
              "wrong signature binding for " + expected);
      RT(LiteRtCreateManagedTensorBufferFromRequirements(env, &type, req, &buffers[i]));
    }
  }

  void Metrics(const std::string& name, bool gpu) {
    LiteRtDelegationMetricsConst metrics;
    RT(LiteRtCompiledModelGetDelegationMetrics(compiled, &metrics));
    int total = 0, delegated = 0, partitions = 0;
    LiteRtParamIndex count;
    RT(LiteRtGetDelegationMetricsTotalNodeCount(metrics, &total));
    RT(LiteRtGetNumDelegationMetricsAccelerators(metrics, &count));
    for (LiteRtParamIndex i = 0; i < count; ++i) {
      LiteRtAcceleratorDelegationMetricsConst entry;
      RT(LiteRtGetDelegationMetricsAccelerator(metrics, i, &entry));
      LiteRtHwAcceleratorSet type;
      RT(LiteRtGetAcceleratorDelegationMetricsHardwareType(entry, &type));
      if (!(type & (gpu ? kLiteRtHwAcceleratorGpu : kLiteRtHwAcceleratorCpu))) continue;
      int nodes, parts;
      RT(LiteRtGetAcceleratorDelegationMetricsDelegatedNodeCount(entry, &nodes));
      RT(LiteRtGetAcceleratorDelegationMetricsPartitionCount(entry, &parts));
      delegated += nodes;
      partitions += parts;
    }
    Require(delegated > 0 && partitions > 0, "no requested delegate for " + name);
    std::cout << "TinyASR delegate " << name << (gpu ? " gpu " : " cpu ")
              << delegated << " " << total << " " << partitions << std::endl;
  }

  void Invoke() {
    RT(LiteRtRunCompiledModel(compiled, 0, in.size(), in.data(), out.size(), out.data()));
  }

  ~Graph() {
    for (auto b : in) LiteRtDestroyTensorBuffer(b);
    for (auto b : out) LiteRtDestroyTensorBuffer(b);
    LiteRtDestroyCompiledModel(compiled);
    LiteRtDestroyOptions(options);
    LiteRtDestroyModel(model);
  }
};

template <class T>
void Write(LiteRtTensorBuffer b, const T* data, size_t count) {
  void* ptr;
  RT(LiteRtLockTensorBuffer(b, &ptr, kLiteRtTensorBufferLockModeWrite));
  std::memcpy(ptr, data, count * sizeof(T));
  RT(LiteRtUnlockTensorBuffer(b));
}

template <class T>
void Read(LiteRtTensorBuffer b, T* data, size_t count) {
  void* ptr;
  RT(LiteRtLockTensorBuffer(b, &ptr, kLiteRtTensorBufferLockModeRead));
  std::memcpy(data, ptr, count * sizeof(T));
  RT(LiteRtUnlockTensorBuffer(b));
  for (size_t i = 0; i < count; ++i) Require(std::isfinite(data[i]), "nonfinite output");
}

void Clip(int index, Graph& encoder, Graph& decoder, Graph& joiner) {
  auto base = "clip" + std::to_string(index);
  std::ifstream file(base + ".bin", std::ios::binary);
  int32_t n, lang;
  std::vector<float> x(kWindow * 80), frames(kFrames * kWidth);
  file.read(reinterpret_cast<char*>(&n), 4);
  file.read(reinterpret_cast<char*>(&lang), 4);
  file.read(reinterpret_cast<char*>(x.data()), x.size() * 4);
  Require(file && file.peek() == EOF && n >= 16 && n <= kWindow && lang >= 0 && lang < 4,
          "invalid input " + base);
  for (size_t i = 0; i < x.size(); ++i)
    Require(std::isfinite(x[i]) && (i < size_t(n) * 80 || x[i] == 0), "invalid features");

  auto start = std::chrono::steady_clock::now();
  Write(encoder.in[0], x.data(), x.size());
  Write(encoder.in[1], &n, 1);
  Write(encoder.in[2], &lang, 1);
  encoder.Invoke();
  int32_t valid;
  Read(encoder.out[0], frames.data(), frames.size());
  Read(encoder.out[1], &valid, 1);
  Require(valid == ((n - 7) / 2 + 1) / 2, "bad frame count");

  int32_t ctx[2] = {0, 0};
  float state[kWidth], logits[kVocab];
  auto predict = [&]() {
    Write(decoder.in[0], ctx, 2);
    decoder.Invoke();
    Read(decoder.out[0], state, kWidth);
  };
  predict();
  std::vector<int> ids;
  const int base_id = 32 + lang * 1024;
  for (int t = 0; t < valid; ++t) {
    for (int step = 0; step < 3; ++step) {
      Write(joiner.in[0], frames.data() + t * kWidth, kWidth);
      Write(joiner.in[1], state, kWidth);
      joiner.Invoke();
      Read(joiner.out[0], logits, kVocab);
      int token = std::max_element(logits, logits + 1056) - logits;
      if (lang) {
        int own = std::max_element(logits + base_id, logits + base_id + 1024) - logits;
        if (logits[own] > logits[token]) token = own;
      }
      if (!token) break;
      ids.push_back(token);
      ctx[0] = ctx[1];
      ctx[1] = token;
      predict();
    }
  }
  std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  std::ofstream output(base + ".json");
  output << "{\"clip\":" << index << ",\"length\":" << valid << ",\"ids\":[";
  for (size_t i = 0; i < ids.size(); ++i) output << (i ? "," : "") << ids[i];
  output << "]}\n";
  output.close();
  Require(bool(output), "failed to write " + base);
  struct rusage usage{};
  Require(!getrusage(RUSAGE_SELF, &usage), "missing resource usage");
  std::cout << "TinyASR invoke " << index << " " << std::fixed << elapsed.count()
            << " " << usage.ru_maxrss << std::endl;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 4 || (std::string(argv[1]) != "cpu" && std::string(argv[1]) != "gpu"))
    return 2;
  int count = std::stoi(argv[3]);
  Require(count > 0 && count <= 1000, "bad clip count");
  bool gpu = std::string(argv[1]) == "gpu";
  LiteRtEnvOption dir{};
  dir.tag = kLiteRtEnvOptionTagRuntimeLibraryDir;
  dir.value.type = kLiteRtAnyTypeString;
  dir.value.str_value = argv[2];
  LiteRtEnvironment env;
  RT(LiteRtCreateEnvironment(1, &dir, &env));
  {
    constexpr auto F = kLiteRtElementTypeFloat32, I = kLiteRtElementTypeInt32;
    Graph encoder(env, "encoder", gpu, {{F,{1,kWindow,80}}, {I,{1}}, {I,{1}}},
                  {{F,{1,kFrames,kWidth}}, {I,{1}}});
    Graph decoder(env, "decoder", gpu, {{I,{1,2}}}, {{F,{1,kWidth}}});
    Graph joiner(env, "joiner", gpu, {{F,{1,kWidth}}, {F,{1,kWidth}}}, {{F,{1,kVocab}}});
    for (int i = 0; i < count; ++i) Clip(i, encoder, decoder, joiner);
  }
  LiteRtDestroyEnvironment(env);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
