// One synchronous evaluation of a single-output signature with named raw input files.
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"

static void check(LiteRtStatus status, const char* call) {
  if (status != kLiteRtStatusOk)
    throw std::runtime_error(std::string(call) + " status " + std::to_string(status));
}
#define RT(call) check((call), #call)

static size_t bytes(const LiteRtRankedTensorType& type) {
  size_t size = 1;
  switch (type.element_type) {
    case kLiteRtElementTypeBool: break;
    case kLiteRtElementTypeInt32:
    case kLiteRtElementTypeFloat32: size = 4; break;
    default: throw std::runtime_error("Unexpected element type");
  }
  for (unsigned i = 0; i < type.layout.rank; ++i) size *= type.layout.dimensions[i];
  return size;
}

int main(int argc, char** argv) try {
  if (argc != 6 && argc != 8) {
    std::cerr << "dit cpu|gpu LIBDIR MODEL INPUT_DIR OUTPUT [SIGNATURE SUFFIX]\n";
    return 2;
  }
  std::string wanted = argc == 8 ? argv[6] : "frames_250";
  std::string suffix = argc == 8 ? argv[7] : ".bin";
  bool gpu = std::string(argv[1]) == "gpu";
  if (!gpu && std::string(argv[1]) != "cpu") return 2;
  LiteRtEnvOption dir{};
  dir.tag = kLiteRtEnvOptionTagRuntimeLibraryDir;
  dir.value.type = kLiteRtAnyTypeString;
  dir.value.str_value = argv[2];
  LiteRtEnvironment env;
  LiteRtModel model;
  LiteRtOptions options;
  LiteRtCompiledModel compiled;
  RT(LiteRtCreateEnvironment(1, &dir, &env));
  RT(LiteRtCreateModelFromFile(env, argv[3], &model));
  LiteRtParamIndex count, index = 0;
  LiteRtSignature signature;
  RT(LiteRtGetNumModelSignatures(model, &count));
  for (; index < count; ++index) {
    const char* key;
    RT(LiteRtGetModelSignature(model, index, &signature));
    RT(LiteRtGetSignatureKey(signature, &key));
    if (std::string(key) == wanted) break;
  }
  if (index == count) throw std::runtime_error("Missing signature " + wanted);
  RT(LiteRtCreateOptions(&options));
  RT(LiteRtSetOptionsHardwareAccelerators(
      options, gpu ? kLiteRtHwAcceleratorGpu : kLiteRtHwAcceleratorCpu));
  static char precision[] = "precision = 2\n";
  static char threads[] = "num_threads = 4\n";
  LiteRtOpaqueOptions settings;
  RT(LiteRtCreateOpaqueOptions(gpu ? "gpu_options" : "xnnpack", gpu ? precision : threads,
                               [](void*) {}, &settings));
  RT(LiteRtAddOpaqueOptions(options, settings));
  RT(LiteRtCreateCompiledModel(env, model, options, &compiled));
  if (gpu) {
    bool full = false;
    RT(LiteRtCompiledModelIsNonCpuFullyAccelerated(compiled, &full));
    if (!full) throw std::runtime_error("Incomplete GPU delegation");
  }

  RT(LiteRtGetNumSignatureInputs(signature, &count));
  std::vector<LiteRtTensorBuffer> inputs(count);
  LiteRtRankedTensorType type;
  LiteRtTensor tensor;
  LiteRtTensorBufferRequirements req;
  void* data;
  for (size_t i = 0; i < count; ++i) {
    const char* name;
    RT(LiteRtGetSignatureInputName(signature, i, &name));
    RT(LiteRtGetSignatureInputTensorByIndex(signature, i, &tensor));
    RT(LiteRtGetRankedTensorType(tensor, &type));
    RT(LiteRtGetCompiledModelInputBufferRequirements(compiled, index, i, &req));
    RT(LiteRtCreateManagedTensorBufferFromRequirements(env, &type, req, &inputs[i]));
    std::ifstream stream(std::string(argv[4]) + "/" + name + suffix, std::ios::binary);
    RT(LiteRtLockTensorBuffer(inputs[i], &data, kLiteRtTensorBufferLockModeWrite));
    if (!stream.read(static_cast<char*>(data), bytes(type)) || stream.peek() != EOF)
      throw std::runtime_error(std::string("Missing or wrong-sized input ") + name);
    RT(LiteRtUnlockTensorBuffer(inputs[i]));
  }
  LiteRtTensorBuffer output;
  RT(LiteRtGetNumSignatureOutputs(signature, &count));
  if (count != 1) throw std::runtime_error("Expected one velocity output");
  RT(LiteRtGetSignatureOutputTensorByIndex(signature, 0, &tensor));
  RT(LiteRtGetRankedTensorType(tensor, &type));
  if (type.element_type != kLiteRtElementTypeFloat32) throw std::runtime_error("Expected float output");
  RT(LiteRtGetCompiledModelOutputBufferRequirements(compiled, index, 0, &req));
  RT(LiteRtCreateManagedTensorBufferFromRequirements(env, &type, req, &output));
  RT(LiteRtRunCompiledModel(compiled, index, inputs.size(), inputs.data(), 1, &output));
  RT(LiteRtLockTensorBuffer(output, &data, kLiteRtTensorBufferLockModeRead));
  std::ofstream file(argv[5], std::ios::binary);
  if (!file.write(static_cast<char*>(data), bytes(type)).flush()) throw std::runtime_error("Write failed");
  RT(LiteRtUnlockTensorBuffer(output));
  for (auto buffer : inputs) LiteRtDestroyTensorBuffer(buffer);
  LiteRtDestroyTensorBuffer(output);
  LiteRtDestroyCompiledModel(compiled);
  LiteRtDestroyOptions(options);
  LiteRtDestroyModel(model);
  LiteRtDestroyEnvironment(env);
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << "\n";
  return 1;
}
