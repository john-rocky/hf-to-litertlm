// Run a single fixture or a greedy MRT3 generator rollout on the LiteRT CPU backend.
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include "bench_common.h"
#include "cache_file.h"
#include <sys/resource.h>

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

// The generator ABI uses signature order for inputs and subgraph order for outputs.
static bool generator_layout(const Backend& backend) {
  const auto& in = backend.Inputs();
  const auto& out = backend.Outputs();
  if (in.size() != 188 || out.size() != in.size()) return false;
  if (in[0].name != "condition" || in[0].dtype != 2 || in[0].bytes != 24 * sizeof(int32_t) ||
      in[1].name != "forced_tokens" || in[1].dtype != 2 || in[1].bytes != 12 * sizeof(int32_t) ||
      out[0].name != "unique_tokens" || out[0].dtype != 2 || out[0].bytes != in[1].bytes ||
      out[1].name != "logits") return false;
  for (size_t i = 2; i < in.size(); ++i) {
    if (in[i].name != "state_" + std::to_string(i - 2) || out[i].name != "next_" + in[i].name ||
        out[i].dims != in[i].dims || out[i].dtype != in[i].dtype) return false;
  }
  return true;
}

int main(int argc, char** argv) {
  const bool rollout = argc == 9 && std::strcmp(argv[6], "--rollout") == 0;
  int steps = 1;
  if (rollout) {
    const char* end = argv[7] + std::strlen(argv[7]);
    auto parsed = std::from_chars(argv[7], end, steps);
    if (parsed.ec != std::errc() || parsed.ptr != end || steps <= 0) {
      std::fprintf(stderr, "rollout steps must be a positive integer\n");
      return 2;
    }
  } else if (argc != 6) {
    std::fprintf(stderr, "usage: ftfl_paged LIBDIR MODEL INPUTDIR OUTPUTDIR CACHEFILE [--rollout STEPS CONDITIONS.i32]\n");
    return 2;
  }
  // Each condition is the checker's packed [1,1,24] int32 row for that frame.
  std::ifstream conditions;
  if (rollout) {
    conditions.open(argv[8], std::ios::binary | std::ios::ate);
    const std::streamoff row_bytes = 24 * sizeof(int32_t);
    const std::streamoff size = conditions.tellg();
    if (size < steps * row_bytes || size % row_bytes != 0) {
      std::fprintf(stderr, "expected at least %d complete conditioning rows in %s\n", steps, argv[8]);
      return 2;
    }
    conditions.seekg(0);
  }
  CacheFile cache;
  if (!cache.open_for_run(argv[5])) {
    std::fprintf(stderr, "cache %s: %s\n", argv[5], std::strerror(errno));
    return 1;
  }
  LoadOpts options;
  options.packed_cache = cache.path();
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
  std::ofstream ids;
  if (rollout) {
    if (!generator_layout(*backend)) {
      std::fprintf(stderr, "unexpected generator tensor layout\n");
      return 1;
    }
    // -1 in every forced-token slot selects the graph's per-codebook argmax.
    std::fill(inputs[1].begin(), inputs[1].end(), 0xff);
    ids.open(std::string(argv[4]) + "/ids.i32", std::ios::binary);
    if (!ids) { std::fprintf(stderr, "cannot open rollout IDs for writing\n"); return 1; }
  }
  std::vector<std::vector<uint8_t>> outputs;
  for (int step = 0; step < steps; ++step) {
    auto start = std::chrono::steady_clock::now();
    if (rollout) {
      std::vector<uint8_t> row(inputs[0].size());
      if (!conditions.read(reinterpret_cast<char*>(row.data()), row.size()) ||
          (step == 0 && row != inputs[0])) {
        std::fprintf(stderr, "invalid conditioning row at step %d\n", step + 1);
        return 1;
      }
      inputs[0].swap(row);
    }
    if (!backend->Write(inputs, &error) || !backend->Run(&error) || !backend->Read(&outputs, &error)) {
      std::fprintf(stderr, "%s\n", error.c_str());
      return 1;
    }
    if (rollout) {
      ids.write(reinterpret_cast<const char*>(outputs[0].data()), outputs[0].size());
      if (step + 1 < steps) {
        for (size_t i = 2; i < inputs.size(); ++i) inputs[i].swap(outputs[i]);
      }
      double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      std::printf("step=%d seconds=%.3f\n", step + 1, seconds);
    }
  }
  if (rollout) {
    ids.close();
    if (!ids) { std::fprintf(stderr, "could not write rollout IDs\n"); return 1; }
  }
  // In rollout mode the state files retain their manifest output ordinals.
  for (size_t i = rollout ? 2 : 0; i < outputs.size(); ++i) {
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
  std::printf("%s: %d CPU invocation(s), %zu inputs, %zu outputs\n",
              argv[2], steps, inputs.size(), outputs.size());
  backend.reset();
  if (!cache.publish()) {
    std::fprintf(stderr, "publish cache %s: %s\n", argv[5], std::strerror(errno));
    return 1;
  }
  struct rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) return 1;
  std::printf("peak_rss_kib=%ld\n", usage.ru_maxrss);
  return 0;
}
