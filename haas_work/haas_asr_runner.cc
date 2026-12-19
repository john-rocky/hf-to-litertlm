// Adapted from litert-community/Haas-ja-v1.0 haas_asr_runner.cc (Apache-2.0),
// revision aa03de73d559a54ffe525f9763faf473273630db. One 10 s bucket,
// optional mode and FiLM bindings, per-model delegation and per-clip timing.
#include <sys/resource.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/litert_tensor_buffer_types.h"
namespace {
using Clock = std::chrono::steady_clock;
#define LRT_CHECK(expr)                                     \
  do {                                                      \
    LiteRtStatus _st = (expr);                              \
    if (_st != kLiteRtStatusOk) {                           \
      std::printf("FATAL %s status=%d\n", #expr, (int)_st); \
      std::fflush(stdout);                                  \
      std::exit(2);                                         \
    }                                                       \
  } while (0)
void DeleteCStringPayload(void* p) { delete[] static_cast<char*>(p); }
double Ms(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}
bool ReadFile(const std::string& path, std::vector<uint8_t>& b) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  b.resize(sz > 0 ? (size_t)sz : 0);
  bool ok = b.empty() || std::fread(b.data(), 1, b.size(), f) == b.size();
  std::fclose(f);
  return ok;
}
void AddToml(LiteRtOptions options, const char* identifier,
             const std::string& toml) {
  char* payload = new char[toml.size() + 1];
  std::memcpy(payload, toml.data(), toml.size());
  payload[toml.size()] = '\0';
  LiteRtOpaqueOptions opaque = nullptr;
  LRT_CHECK(LiteRtCreateOpaqueOptions(identifier, payload, DeleteCStringPayload,
                                      &opaque));
  LRT_CHECK(LiteRtAddOpaqueOptions(options, opaque));
}
struct Sig {  // one signature of a compiled model: its tensors in signature
              // order and their managed buffers
  LiteRtParamIndex index = 0;
  std::string key;
  std::vector<std::string> in_names, out_names;
  std::vector<LiteRtRankedTensorType> in_types, out_types;
  std::vector<size_t> in_elems, out_elems;
  std::vector<LiteRtTensorBuffer> ins, outs;
  int In(const std::vector<std::string>& names) const {
    for (auto& n : names)
      for (size_t i = 0; i < in_names.size(); ++i)
        if (in_names[i] == n) return (int)i;
    return -1;
  }
  int Out(const std::vector<std::string>& names) const {
    for (auto& n : names)
      for (size_t i = 0; i < out_names.size(); ++i)
        if (out_names[i] == n) return (int)i;
    return -1;
  }
};
struct M {
  std::string path, role;
  LiteRtModel model = nullptr;
  LiteRtOptions opts = nullptr;
  LiteRtCompiledModel cm = nullptr;
  std::vector<Sig> sigs;
  double compile_ms = 0;
  bool fully = false, non_cpu_fully = false;
  Sig& S(const std::string& key) {
    for (auto& s : sigs)
      if (s.key == key) return s;
    if (key.empty() && sigs.size() == 1) return sigs[0];
    std::printf("FATAL %s: no signature '%s' (has", role.c_str(), key.c_str());
    for (auto& s : sigs) std::printf(" %s", s.key.c_str());
    std::printf(")\n");
    std::fflush(stdout);
    std::exit(2);
  }
};
void Write(LiteRtTensorBuffer b, const void* src, size_t bytes) {
  void* h = nullptr;
  LRT_CHECK(LiteRtLockTensorBuffer(b, &h, kLiteRtTensorBufferLockModeWrite));
  std::memcpy(h, src, bytes);
  LRT_CHECK(LiteRtUnlockTensorBuffer(b));
}
void Read(LiteRtTensorBuffer b, void* dst, size_t bytes) {
  void* h = nullptr;
  LRT_CHECK(LiteRtLockTensorBuffer(b, &h, kLiteRtTensorBufferLockModeRead));
  std::memcpy(dst, h, bytes);
  LRT_CHECK(LiteRtUnlockTensorBuffer(b));
}
double Run(M& m, Sig& s) {
  auto t = Clock::now();
  LRT_CHECK(LiteRtRunCompiledModel(m.cm, s.index, s.ins.size(), s.ins.data(),
                                   s.outs.size(), s.outs.data()));
  return Ms(t, Clock::now());
}
std::string JsonStr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') {
      o += '\\';
      o += c;
    } else if ((unsigned char)c < 0x20) {
      char b[8];
      std::snprintf(b, sizeof b, "\\u%04x", c);
      o += b;
    } else
      o += c;
  }
  return o + "\"";
}
template <class T>
std::string JsonArr(const std::vector<T>& v) {
  std::string o = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i) o += ",";
    o += std::to_string(v[i]);
  }
  return o + "]";
}

void Metrics(M& m, bool gpu) {
  LiteRtDelegationMetricsConst metrics;
  LRT_CHECK(LiteRtCompiledModelGetDelegationMetrics(m.cm, &metrics));
  int total = 0;
  LiteRtParamIndex count;
  LRT_CHECK(LiteRtGetDelegationMetricsTotalNodeCount(metrics, &total));
  LRT_CHECK(LiteRtGetNumDelegationMetricsAccelerators(metrics, &count));
  std::cout << "{\"model\":" << JsonStr(m.role) << ",\"total_nodes\":" << total
            << ",\"delegates\":[";
  int on_gpu = 0;
  for (LiteRtParamIndex i = 0; i < count; ++i) {
    LiteRtAcceleratorDelegationMetricsConst delegate;
    LRT_CHECK(LiteRtGetDelegationMetricsAccelerator(metrics, i, &delegate));
    const char* name;
    int nodes, partitions;
    LiteRtHwAcceleratorSet type;
    LRT_CHECK(LiteRtGetAcceleratorDelegationMetricsName(delegate, &name));
    LRT_CHECK(
        LiteRtGetAcceleratorDelegationMetricsHardwareType(delegate, &type));
    LRT_CHECK(LiteRtGetAcceleratorDelegationMetricsDelegatedNodeCount(delegate,
                                                                      &nodes));
    LRT_CHECK(LiteRtGetAcceleratorDelegationMetricsPartitionCount(delegate,
                                                                  &partitions));
    if (type & kLiteRtHwAcceleratorGpu) on_gpu += nodes;
    if (i) std::cout << ",";
    std::cout << "{\"name\":" << JsonStr(name) << ",\"nodes\":" << nodes
              << ",\"partitions\":" << partitions << "}";
  }
  std::cout << "]}" << std::endl;
  if (gpu && !on_gpu) throw std::runtime_error("no GPU delegation");
}

// The Linux wheel exposes ranked tensor layouts but omits the SDK size helper.
size_t Elements(const LiteRtLayout& layout) {
  size_t size = 1;
  for (unsigned i = 0; i < layout.rank; ++i) {
    auto dim = layout.dimensions[i];
    if (dim <= 0 || size > SIZE_MAX / dim)
      throw std::runtime_error("invalid layout");
    size *= dim;
  }
  return size;
}

void Compile(LiteRtEnvironment env, M& m, const char* role, bool gpu, int nt) {
  m.role = role;
  m.path = m.role + ".tflite";
  auto hw = gpu ? kLiteRtHwAcceleratorGpu : kLiteRtHwAcceleratorCpu;
  LRT_CHECK(LiteRtCreateModelFromFile(env, m.path.c_str(), &m.model));
  LiteRtParamIndex n_sig = 0;
  LRT_CHECK(LiteRtGetNumModelSignatures(m.model, &n_sig));
  for (LiteRtParamIndex si = 0; si < n_sig; ++si) {
    Sig s;
    s.index = si;
    LiteRtSignature sig = nullptr;
    LRT_CHECK(LiteRtGetModelSignature(m.model, si, &sig));
    const char* key = nullptr;
    LRT_CHECK(LiteRtGetSignatureKey(sig, &key));
    s.key = key ? key : "";
    LiteRtParamIndex n_in = 0, n_out = 0;
    LRT_CHECK(LiteRtGetNumSignatureInputs(sig, &n_in));
    LRT_CHECK(LiteRtGetNumSignatureOutputs(sig, &n_out));
    s.in_types.resize(n_in);
    s.out_types.resize(n_out);
    s.in_elems.assign(n_in, 0);
    s.out_elems.assign(n_out, 0);
    for (LiteRtParamIndex i = 0; i < n_in; ++i) {
      LiteRtTensor t = nullptr;
      LRT_CHECK(LiteRtGetSignatureInputTensorByIndex(sig, i, &t));
      LRT_CHECK(LiteRtGetRankedTensorType(t, &s.in_types[i]));
      s.in_elems[i] = Elements(s.in_types[i].layout);
      const char* nm = nullptr;
      LRT_CHECK(LiteRtGetSignatureInputName(sig, i, &nm));
      s.in_names.push_back(nm ? nm : "");
    }
    for (LiteRtParamIndex o = 0; o < n_out; ++o) {
      LiteRtTensor t = nullptr;
      LRT_CHECK(LiteRtGetSignatureOutputTensorByIndex(sig, o, &t));
      LRT_CHECK(LiteRtGetRankedTensorType(t, &s.out_types[o]));
      s.out_elems[o] = Elements(s.out_types[o].layout);
      const char* nm = nullptr;
      LRT_CHECK(LiteRtGetSignatureOutputName(sig, o, &nm));
      s.out_names.push_back(nm ? nm : "");
    }
    m.sigs.push_back(s);
  }
  LRT_CHECK(LiteRtCreateOptions(&m.opts));
  LRT_CHECK(LiteRtSetOptionsHardwareAccelerators(m.opts, hw));
  if (hw & kLiteRtHwAcceleratorCpu)
    AddToml(m.opts, "cpu_options", "num_threads = " + std::to_string(nt) + "\n");
  auto c0 = Clock::now();
  LRT_CHECK(LiteRtCreateCompiledModel(env, m.model, m.opts, &m.cm));
  m.compile_ms = Ms(c0, Clock::now());
  for (auto& s : m.sigs) {
    s.ins.assign(s.in_types.size(), nullptr);
    s.outs.assign(s.out_types.size(), nullptr);
    for (size_t i = 0; i < s.ins.size(); ++i) {
      LiteRtTensorBufferRequirements r = nullptr;
      LRT_CHECK(
          LiteRtGetCompiledModelInputBufferRequirements(m.cm, s.index, i, &r));
      LRT_CHECK(LiteRtCreateManagedTensorBufferFromRequirements(
          env, &s.in_types[i], r, &s.ins[i]));
    }
    for (size_t o = 0; o < s.outs.size(); ++o) {
      LiteRtTensorBufferRequirements r = nullptr;
      LRT_CHECK(
          LiteRtGetCompiledModelOutputBufferRequirements(m.cm, s.index, o, &r));
      LRT_CHECK(LiteRtCreateManagedTensorBufferFromRequirements(
          env, &s.out_types[o], r, &s.outs[o]));
    }
  }
  Metrics(m, gpu);
}

int Bind(const Sig& s, bool input, const std::string& name, size_t count,
         LiteRtElementType dtype = kLiteRtElementTypeFloat32) {
  int i = input ? s.In({name}) : s.Out({name});
  if (i < 0 || (input ? s.in_elems : s.out_elems)[i] != count ||
      (input ? s.in_types : s.out_types)[i].element_type != dtype)
    throw std::runtime_error("invalid binding " + name);
  return i;
}

std::vector<int> Decode(M& dec, const std::vector<float>& enc, int valid) {
  auto& sp = dec.S("predict");
  auto& sj = dec.S("joint");
  int token = Bind(sp, true, "token", 1, kLiteRtElementTypeInt32);
  int output = Bind(sp, false, "dec_out", 640);
  int mode = sp.In({"mode"});
  if (mode >= 0) Bind(sp, true, "mode", 640);
  int frame = Bind(sj, true, "enc_frame", 640);
  int prediction = Bind(sj, true, "dec_out", 640);
  int scores = Bind(sj, false, "logits", 3078);
  std::vector<float> style(640), g(640), logits(3078);
  struct State {
    int input, output;
    std::vector<float> data;
  };
  std::vector<State> state;
  for (int i = 0; i < (int)sp.ins.size(); ++i) {
    if (i == mode || i == token) continue;
    size_t size = sp.in_elems[i];
    Bind(sp, true, sp.in_names[i], size);
    state.push_back({i, Bind(sp, false, sp.in_names[i] + "_out", size),
                     std::vector<float>(size)});
  }
  if (state.size() != 4) throw std::runtime_error("expected four caches");
  auto predict = [&](int32_t id) {
    Write(sp.ins[token], &id, 4);
    if (mode >= 0) Write(sp.ins[mode], style.data(), 640 * 4);
    for (auto& s : state)
      Write(sp.ins[s.input], s.data.data(), s.data.size() * 4);
    Run(dec, sp);
    Read(sp.outs[output], g.data(), 640 * 4);
    for (auto& s : state)
      Read(sp.outs[s.output], s.data.data(), s.data.size() * 4);
  };
  predict(3072);
  std::vector<int> ids;
  int t = 0, repeated = 0;
  while (t < valid) {
    Write(sj.ins[frame], enc.data() + t * 640, 640 * 4);
    Write(sj.ins[prediction], g.data(), 640 * 4);
    Run(dec, sj);
    Read(sj.outs[scores], logits.data(), 3078 * 4);
    for (float z : logits)
      if (!std::isfinite(z)) throw std::runtime_error("nonfinite logits");
    auto first = logits.begin(), split = first + 3073;
    int id = std::max_element(first, split) - first;
    int step = std::max_element(split, logits.end()) - split;
    if (id != 3072) {
      ids.push_back(id);
      predict(id);
      ++repeated;
    }
    if (id == 3072 || repeated == 10) step = std::max(step, 1);
    if (step) repeated = 0;
    t += step;
  }
  return ids;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 3 ||
      (std::string(argv[1]) != "cpu" && std::string(argv[1]) != "gpu"))
    return 2;
  LiteRtEnvOption lib{};
  lib.tag = kLiteRtEnvOptionTagRuntimeLibraryDir;
  lib.value.type = kLiteRtAnyTypeString;
  lib.value.str_value = argv[2];
  LiteRtEnvironment env = nullptr;
  LRT_CHECK(LiteRtCreateEnvironment(1, &lib, &env));
  M enc, mel, dec;
  Compile(env, enc, "encoder", std::string(argv[1]) == "gpu", 4);
  Compile(env, mel, "mel", false, 1);
  Compile(env, dec, "decoder", false, 1);
  auto& sm = mel.S("serving_default");
  auto& se = enc.S("serving_default");
  int ei = se.Out({"enc"});
  if (ei < 0 || se.out_elems[ei] != 125 * 640) return 2;
  size_t frames = se.out_elems[ei] / 640;
  for (int clip = -1; clip < 10; ++clip) {
    std::vector<uint8_t> raw;
    if (!ReadFile(std::to_string(std::max(clip, 0)) + ".f32", raw) ||
        raw.size() % 4 || raw.size() < 1280 || raw.size() > 640000)
      return 2;
    int32_t n = raw.size() / 4;
    raw.resize(640000, 0);
    std::vector<float> feat(128000), mask(1000), valid(frames),
        projected(frames * 640), speaker(192);
    float gate = 0;
    auto start = Clock::now();
    Write(sm.ins[Bind(sm, true, "audio", 160000)], raw.data(), raw.size());
    Write(sm.ins[Bind(sm, true, "n_valid", 1, kLiteRtElementTypeInt32)], &n, 4);
    Run(mel, sm);
    Read(sm.outs[Bind(sm, false, "features", feat.size())], feat.data(),
         feat.size() * 4);
    Read(sm.outs[Bind(sm, false, "mel_mask", mask.size())], mask.data(),
         mask.size() * 4);
    Read(sm.outs[Bind(sm, false, "frame_mask", frames)], valid.data(),
         frames * 4);
    Write(se.ins[Bind(se, true, "features", feat.size())], feat.data(),
          feat.size() * 4);
    Write(se.ins[Bind(se, true, "mel_mask", mask.size())], mask.data(),
          mask.size() * 4);
    if (se.In({"speaker_embedding"}) >= 0) {
      Write(se.ins[Bind(se, true, "speaker_embedding", 192)], speaker.data(),
            192 * 4);
      Write(se.ins[Bind(se, true, "speaker_weight", 1)], &gate, 4);
    }
    Run(enc, se);
    Read(se.outs[Bind(se, false, "enc", projected.size())], projected.data(),
         projected.size() * 4);
    int length = std::count(valid.begin(), valid.end(), 1.f);
    if (length != (n / 160 + 7) / 8) return 2;
    auto ids = Decode(dec, projected, length);
    auto elapsed = Ms(start, Clock::now());
    if (clip >= 0)
      std::cout << "{\"clip\":" << clip << ",\"ms\":" << elapsed
                << ",\"ids\":" << JsonArr(ids) << "}" << std::endl;
  }
  struct rusage usage {};
  if (getrusage(RUSAGE_SELF, &usage)) return 1;
  std::cout << "{\"peak_kib\":" << usage.ru_maxrss << "}" << std::endl;
  for (auto m : {&enc, &mel, &dec}) {
    for (auto& s : m->sigs) {
      for (auto b : s.ins) LiteRtDestroyTensorBuffer(b);
      for (auto b : s.outs) LiteRtDestroyTensorBuffer(b);
    }
    LiteRtDestroyCompiledModel(m->cm);
    LiteRtDestroyOptions(m->opts);
    LiteRtDestroyModel(m->model);
  }
  LiteRtDestroyEnvironment(env);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
