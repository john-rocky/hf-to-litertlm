// Derived from nemoparse_work/graph.h. Use fresh LSTM state per window.
#include <algorithm>
#include <fstream>
#include <iostream>
#include <memory>
#include <sys/resource.h>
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

  Graph(LiteRtEnvironment env, const std::string& file, bool gpu) {
    Check(LiteRtCreateModelFromFile(env, file.c_str(), &model));
    Check(LiteRtCreateOptions(&options));
    Check(LiteRtSetOptionsHardwareAccelerators(options, gpu ? kLiteRtHwAcceleratorGpu : kLiteRtHwAcceleratorCpu));
    LiteRtOpaqueOptions cpu{};
    Check(LiteRtCreateOpaqueOptions("xnnpack", strdup("num_threads = 6\n"), std::free, &cpu));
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

void Report(Graph& graph, bool gpu) {
  LiteRtDelegationMetricsConst metrics;
  Check(LiteRtCompiledModelGetDelegationMetrics(graph.compiled, &metrics));
  int total, delegated = 0;
  LiteRtParamIndex n;
  Check(LiteRtGetDelegationMetricsTotalNodeCount(metrics, &total));
  Check(LiteRtGetNumDelegationMetricsAccelerators(metrics, &n));
  for (LiteRtParamIndex i = 0; i < n; ++i) {
    LiteRtAcceleratorDelegationMetricsConst entry;
    LiteRtHwAcceleratorSet type;
    int count;
    const char* name;
    Check(LiteRtGetDelegationMetricsAccelerator(metrics, i, &entry));
    Check(LiteRtGetAcceleratorDelegationMetricsName(entry, &name));
    Check(LiteRtGetAcceleratorDelegationMetricsHardwareType(entry, &type));
    Check(LiteRtGetAcceleratorDelegationMetricsDelegatedNodeCount(entry, &count));
    if (type & (gpu ? kLiteRtHwAcceleratorGpu : kLiteRtHwAcceleratorCpu)) delegated += count;
    std::cerr << name << " nodes " << count << "/" << total << "\n";
  }
  std::cout << "nodes=" << total << " delegated=" << delegated << " ";
  if (gpu && !delegated) throw std::runtime_error("No GPU nodes");
}

#include "segment.h"

int main(int argc, char** argv) try {
  if (argc != 7) return 2;
  bool gpu = std::string(argv[1]) == "gpu";
  LiteRtEnvOption options[2]{};
  options[0].tag = kLiteRtEnvOptionTagRuntimeLibraryDir;
  options[0].value.type = kLiteRtAnyTypeString;
  options[0].value.str_value = argv[2];
  options[1].tag = kLiteRtEnvOptionTagAutoRegisterAccelerators;
  options[1].value.type = kLiteRtAnyTypeInt;
  options[1].value.int_value = kLiteRtHwAcceleratorCpu | (gpu ? kLiteRtHwAcceleratorGpu : 0);
  LiteRtEnvironment env;
  Check(LiteRtCreateEnvironment(2, options, &env));
  std::ifstream in(argv[4], std::ios::binary);
  std::ofstream out(argv[5], std::ios::binary);
  std::unique_ptr<Segment> seg;
  std::unique_ptr<Graph> graph;
  std::vector<size_t> sizes;
  int nodes = std::stoi(argv[6]);
  if (nodes > 0) {
    seg = std::make_unique<Segment>(argv[3]);
    sizes = {seg->Samples()};
    std::cout << "nodes=" << nodes << " cpu_nodes=" << nodes << " ";
  } else {
    graph = std::make_unique<Graph>(env, argv[3], gpu);
    Report(*graph, gpu);
    sizes = graph->input_sizes;
  }
  std::vector<double> times;
  while (in.peek() != EOF) {
    std::vector<Floats> data;
    for (auto size : sizes) {
      data.emplace_back(size);
      if (!in.read(reinterpret_cast<char*>(data.back().data()), size * 4))
        throw std::runtime_error("Truncated input");
    }
    for (int warm = times.empty() ? 1 : 0; warm >= 0; --warm) {
      auto start = Clock::now();
      Floats output;
      if (seg) {
        seg->Run(data[0], output);
      } else {
        for (size_t i = 0; i < data.size(); ++i) graph->Write(i, data[i].data(), data[i].size());
        graph->Invoke();
        output = graph->Read(0);
      }
      if (warm) continue;
      times.push_back(std::chrono::duration<double, std::milli>(Clock::now()-start).count());
      if (!out.write(reinterpret_cast<char*>(output.data()), output.size()*4))
        throw std::runtime_error("Output write failed");
    }
  }
  if (times.empty()) return 2;
  std::sort(times.begin(), times.end());
  size_t n = times.size();
  struct rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  std::cout << "calls=" << n << " median_ms=" << (times[n/2]+times[(n-1)/2])/2
            << " peak_kib=" << usage.ru_maxrss << "\n";
  graph.reset();
  LiteRtDestroyEnvironment(env);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
