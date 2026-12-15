// Named float32 buffers for the Phonon LiteRT 2.4.2 signatures.
#pragma once
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"

inline void check(LiteRtStatus status, const char* what) {
  if (status != kLiteRtStatusOk)
    throw std::runtime_error(std::string(what) + ": LiteRT status " +
                             std::to_string(status));
}
#define PHONON_RT(call) check((call), #call)

using Floats = std::vector<float>;

class Graph {
  LiteRtEnvironment env{};
  LiteRtModel model{};
  LiteRtOptions options{};
  LiteRtCompiledModel compiled{};
  struct Port {
    LiteRtTensorBuffer buffer;
    size_t elements;
  };
  std::map<std::string, Port> inputs, outputs;
  std::vector<LiteRtTensorBuffer> in, out;

  void ports(LiteRtSignature signature, bool input) {
    size_t count;
    PHONON_RT((input ? LiteRtGetNumSignatureInputs
                     : LiteRtGetNumSignatureOutputs)(signature, &count));
    for (size_t i = 0; i < count; ++i) {
      const char* name;
      LiteRtTensor tensor;
      LiteRtRankedTensorType type;
      LiteRtTensorBufferRequirements req;
      LiteRtTensorBuffer buffer;
      PHONON_RT((input ? LiteRtGetSignatureInputName
                       : LiteRtGetSignatureOutputName)(signature, i, &name));
      PHONON_RT((input ? LiteRtGetSignatureInputTensorByIndex
                       : LiteRtGetSignatureOutputTensorByIndex)(signature, i,
                                                                &tensor));
      PHONON_RT(LiteRtGetRankedTensorType(tensor, &type));
      if (type.element_type != kLiteRtElementTypeFloat32)
        throw std::runtime_error("Expected float signature");
      size_t elements = 1;
      for (unsigned j = 0; j < type.layout.rank; ++j)
        elements *= type.layout.dimensions[j];
      PHONON_RT((input ? LiteRtGetCompiledModelInputBufferRequirements
                       : LiteRtGetCompiledModelOutputBufferRequirements)(
          compiled, 0, i, &req));
      PHONON_RT(LiteRtCreateManagedTensorBufferFromRequirements(env, &type, req,
                                                                &buffer));
      (input ? in : out).push_back(buffer);
      (input ? inputs : outputs).emplace(name, Port{buffer, elements});
    }
  }

 public:
  Graph(const std::string& file, const char* libdir, bool gpu) {
    LiteRtEnvOption runtime{};
    runtime.tag = kLiteRtEnvOptionTagRuntimeLibraryDir;
    runtime.value.type = kLiteRtAnyTypeString;
    runtime.value.str_value = libdir;
    PHONON_RT(LiteRtCreateEnvironment(1, &runtime, &env));
    PHONON_RT(LiteRtCreateModelFromFile(env, file.c_str(), &model));
    PHONON_RT(LiteRtCreateOptions(&options));
    PHONON_RT(LiteRtSetOptionsHardwareAccelerators(
        options, gpu ? kLiteRtHwAcceleratorGpu : kLiteRtHwAcceleratorCpu));
    static char gpu_settings[] = "precision = 2\n";
    static char cpu_settings[] = "num_threads = 2\n";
    LiteRtOpaqueOptions opts;
    PHONON_RT(LiteRtCreateOpaqueOptions(
        gpu ? "gpu_options" : "xnnpack", gpu ? gpu_settings : cpu_settings,
        [](void*) {}, &opts));
    PHONON_RT(LiteRtAddOpaqueOptions(options, opts));
    PHONON_RT(LiteRtCreateCompiledModel(env, model, options, &compiled));
    if (gpu) {
      bool full = false;
      PHONON_RT(LiteRtCompiledModelIsNonCpuFullyAccelerated(compiled, &full));
      if (!full) throw std::runtime_error("Incomplete GPU delegation: " + file);
    }
    LiteRtSignature signature;
    PHONON_RT(LiteRtGetModelSignature(model, 0, &signature));
    ports(signature, true);
    ports(signature, false);
  }
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;
  ~Graph() {
    for (auto buffer : in) LiteRtDestroyTensorBuffer(buffer);
    for (auto buffer : out) LiteRtDestroyTensorBuffer(buffer);
    LiteRtDestroyCompiledModel(compiled);
    LiteRtDestroyOptions(options);
    LiteRtDestroyModel(model);
    LiteRtDestroyEnvironment(env);
  }
  void set(const char* name, const float* data, size_t count) {
    const auto& port = inputs.at(name);
    if (port.elements != count)
      throw std::runtime_error(std::string("Wrong input size: ") + name);
    void* address;
    PHONON_RT(LiteRtLockTensorBuffer(port.buffer, &address,
                                     kLiteRtTensorBufferLockModeWrite));
    std::memcpy(address, data, count * sizeof(float));
    PHONON_RT(LiteRtUnlockTensorBuffer(port.buffer));
  }
  void set(const char* name, const Floats& data) {
    set(name, data.data(), data.size());
  }
  Floats get(const char* name) const {
    const auto& port = outputs.at(name);
    Floats data(port.elements);
    void* address;
    PHONON_RT(LiteRtLockTensorBuffer(port.buffer, &address,
                                     kLiteRtTensorBufferLockModeRead));
    std::memcpy(data.data(), address, data.size() * sizeof(float));
    PHONON_RT(LiteRtUnlockTensorBuffer(port.buffer));
    return data;
  }
  void run() {
    PHONON_RT(LiteRtRunCompiledModel(compiled, 0, in.size(), in.data(),
                                     out.size(), out.data()));
  }
};
