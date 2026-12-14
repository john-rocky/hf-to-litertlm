// One invocation of the LiteRT CPU backend used by ftfl_bench.
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include "bench_common.h"

// Inputs use signature order and outputs use primary subgraph order. The
// manifest maps both ordinals to tensor names. Filenames are portable across
// Android shared storage and desktop filesystems.
static std::string file(const char* directory, size_t ordinal, int dtype) {
  return std::string(directory) + "/" + std::to_string(ordinal) + (dtype == 1 ? ".f32" : ".i32");
}

static std::string shape(const TensorInfo& tensor) {
  std::string dims = "[";
  for (int d : tensor.dims) {
    if (dims.size() > 1) dims += ",";
    dims += std::to_string(d);
  }
  return dims + "]";
}

int main(int argc, char** argv) {
  const bool warmup = argc == 6 && std::strcmp(argv[5], "--warmup") == 0;
  if (argc != 5 && !warmup) {
    std::fprintf(stderr, "usage: ftfl_once LIBDIR MODEL INPUTDIR OUTPUTDIR [--warmup]\n");
    return 2;
  }
  LoadOpts options;
  options.libdir = argv[1];
  options.model_path = argv[2];
  options.accel = "cpu";
  options.cpu_threads = 4;
  std::unique_ptr<Backend> backend(MakeLiteRtBackend());
  std::string error;
  if (!backend->Load(options, &error)) {
    std::fprintf(stderr, "load: %s\n", error.c_str());
    return 1;
  }
  std::vector<std::vector<uint8_t>> inputs;
  for (const auto& spec : backend->Inputs()) {
    if (spec.dtype != 1 && spec.dtype != 2) {
      std::fprintf(stderr, "unsupported input type %d for %s\n", spec.dtype, spec.name.c_str());
      return 1;
    }
    auto path = file(argv[3], inputs.size(), spec.dtype);
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
      std::fprintf(stderr, "cannot open %s (%s, shape %s, expected %zu bytes): %s\n",
                   path.c_str(), spec.name.c_str(), shape(spec).c_str(), spec.bytes, std::strerror(errno));
      return 1;
    }
    inputs.emplace_back(spec.bytes);
    stream.read(reinterpret_cast<char*>(inputs.back().data()), spec.bytes);
    const auto count = stream.gcount();
    if (stream.bad()) {
      std::fprintf(stderr, "read error: %s\n", path.c_str());
      return 1;
    }
    if (count != static_cast<std::streamsize>(spec.bytes) || stream.peek() != EOF) {
      std::fprintf(stderr, "%s (%s, shape %s): expected %zu bytes, read %lld%s\n",
                   path.c_str(), spec.name.c_str(), shape(spec).c_str(), spec.bytes,
                   static_cast<long long>(count), stream.eof() ? "" : " plus trailing data");
      return 1;
    }
  }
  // The step has explicit state. Replaying the same inputs warms the runtime
  // while leaving the measured fixture at the same point in its stream.
  if (warmup && (!backend->Write(inputs, &error) || !backend->Run(&error))) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  std::vector<std::vector<uint8_t>> outputs;
  if (!backend->Write(inputs, &error) || !backend->Run(&error) || !backend->Read(&outputs, &error)) {
    std::fprintf(stderr, "%s\n", error.c_str());
    return 1;
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto& spec = backend->Outputs()[i];
    if (spec.dtype != 1 && spec.dtype != 2) {
      std::fprintf(stderr, "unsupported output type %d for %s\n", spec.dtype, spec.name.c_str());
      return 1;
    }
    auto path = file(argv[4], i, spec.dtype);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(outputs[i].data()), outputs[i].size());
    out.close();
    if (!out) {
      std::fprintf(stderr, "could not write: %s\n", path.c_str());
      return 1;
    }
  }
  std::printf("%s: 1 CPU invocation, %zu inputs, %zu outputs\n",
              argv[2], inputs.size(), outputs.size());
  if (warmup) std::printf("One preceding warm-up invocation used the same inputs.\n");
  return 0;
}
