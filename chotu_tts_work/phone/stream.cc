#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"

using namespace std;
static_assert(sizeof(float) == 4);

void require(bool ok, const string& why) {
  if (!ok) throw runtime_error(why);
}
void check(LiteRtStatus s, const char* call) {
  if (s != kLiteRtStatusOk)
    throw runtime_error(string(call) + " failed with LiteRT status " +
                        to_string(int(s)));
}
#define RT(call) check((call), #call)

string read_file(const string& path) {
  ifstream f(path, ios::binary);
  require(f.good(), "cannot open " + path);
  return string(istreambuf_iterator<char>(f), {});
}
// Same null-terminated TOML as SDK 2.4.1 litert/c/options/*.cc and
// litert/core/litert_options_encoder.cc. LiteRT takes ownership of the payload.
void option(LiteRtOptions opts, const char* id, const string& toml) {
  LiteRtOpaqueOptions opaque = nullptr;
  auto* payload = strdup(toml.c_str());
  require(payload, "option allocation");
  RT(LiteRtCreateOpaqueOptions(id, payload, free, &opaque));
  RT(LiteRtAddOpaqueOptions(opts, opaque));
}

using Buffer = LiteRtTensorBuffer;
size_t bytes(Buffer b) {
  size_t n;
  RT(LiteRtGetTensorBufferPackedSize(b, &n));
  return n;
}
void put(Buffer b, const void* src, size_t n) {
  require(bytes(b) == n, "wrong input size");
  void* p;
  RT(LiteRtLockTensorBuffer(b, &p, kLiteRtTensorBufferLockModeWrite));
  memcpy(p, src, n);
  RT(LiteRtUnlockTensorBuffer(b));
}
void get(Buffer b, void* dst, size_t n) {
  require(n <= bytes(b), "output too large");
  void* p;
  RT(LiteRtLockTensorBuffer(b, &p, kLiteRtTensorBufferLockModeRead));
  memcpy(dst, p, n);
  RT(LiteRtUnlockTensorBuffer(b));
}

struct Engine {
  LiteRtEnvironment env = nullptr;
  LiteRtModel model = nullptr;
  LiteRtOptions opts = nullptr;
  LiteRtCompiledModel cm = nullptr;
  LiteRtSignature sig = nullptr;
  vector<Buffer> in, out;
  int width = 0, max_audio = 0;
  vector<bool> float_output;
  void clear() {
    for (auto& v : {&in, &out}) {
      for (Buffer& b : *v)
        if (b) {
          LiteRtDestroyTensorBuffer(b);
          b = nullptr;
        }
    }
  }
  ~Engine() {
    clear();
    if (cm) LiteRtDestroyCompiledModel(cm);
    if (opts) LiteRtDestroyOptions(opts);
    if (model) LiteRtDestroyModel(model);
    if (env) LiteRtDestroyEnvironment(env);
  }
  void init(const string& file, int capacity) {
    max_audio = capacity;
    const int hw = kLiteRtHwAcceleratorCpu;
    LiteRtEnvOption reg{};
    reg.tag = kLiteRtEnvOptionTagAutoRegisterAccelerators;
    reg.value.type = kLiteRtAnyTypeInt;
    reg.value.int_value = hw;
    RT(LiteRtCreateEnvironment(1, &reg, &env));
    RT(LiteRtCreateModelFromFile(env, file.c_str(), &model));
    RT(LiteRtCreateOptions(&opts));
    RT(LiteRtSetOptionsHardwareAccelerators(opts, hw));
    option(opts, "cpu_options", "kernel_mode = \"delegate\"\nnum_threads = 1\n");
    RT(LiteRtCreateCompiledModel(env, model, opts, &cm));
    RT(LiteRtGetModelSignature(model, 0, &sig));
    LiteRtParamIndex ni, no;
    RT(LiteRtGetNumSignatureInputs(sig, &ni));
    RT(LiteRtGetNumSignatureOutputs(sig, &no));
    require(ni >= 3 && ni == no + 2, "wrong I/O count");
    in.resize(ni);
    out.resize(no);
    float_output.resize(no);
    for (size_t i = 1; i < no; ++i) {
      const char *a, *b;
      RT(LiteRtGetSignatureInputName(sig, i + 2, &a));
      RT(LiteRtGetSignatureOutputName(sig, i, &b));
      require("new_" + string(a) == b, "unpaired state");
    }
  }

  void allocate() {
    for (bool output : {false, true}) {
      auto& v = output ? out : in;
      for (size_t i = 0; i < v.size(); i++) {
        LiteRtTensor tensor;
        LiteRtTensorBufferRequirements req;
        if (output) {
          RT(LiteRtGetSignatureOutputTensorByIndex(sig, i, &tensor));
          RT(LiteRtGetCompiledModelOutputBufferRequirements(cm, 0, i, &req));
        } else {
          RT(LiteRtGetSignatureInputTensorByIndex(sig, i, &tensor));
          RT(LiteRtGetCompiledModelInputBufferRequirements(cm, 0, i, &req));
        }
        LiteRtRankedTensorType ty;
        RT(LiteRtGetRankedTensorType(tensor, &ty));
        require(ty.element_type == kLiteRtElementTypeFloat32 ||
                ty.element_type == kLiteRtElementTypeInt64, "wrong type");
        if (output) float_output[i] = ty.element_type == kLiteRtElementTypeFloat32;
        if (i == 0) {
          ty.layout.dimensions[1] = output ? max_audio : width;
          require(ty.layout.rank == 2 && ty.layout.dimensions[0] == 1,
                  "unexpected variable tensor");
          // The output requirement before invocation can be just one float.
          RT(LiteRtCreateManagedTensorBuffer(
              env, kLiteRtTensorBufferTypeHostMemory, &ty,
              output ? 4 * max_audio : 8 * width, &v[i]));
        } else {
          RT(LiteRtCreateManagedTensorBufferFromRequirements(env, &ty, req,
                                                             &v[i]));
        }
      }
    }
  }
  void resize(int n) {
    if (width == n) return;
    int dims[] = {1, n};
    RT(LiteRtCompiledModelResizeInputTensor(cm, 0, 0, dims, 2));
    width = n;
    vector<LiteRtLayout> shapes(out.size());
    RT(LiteRtGetCompiledModelOutputTensorLayouts(cm, 0, shapes.size(), shapes.data(), true));
    clear();
    allocate();
  }
  void invoke() {
    RT(LiteRtRunCompiledModel(cm, 0, in.size(), in.data(), out.size(),
                              out.data()));
  }
};

// One process per sentence. The fixture specifies each actual window including
// lookahead and a capacity derived from the longest reference chunk.
int main(int argc, char** argv) try {
  require(argc == 3, "usage: stream MODEL FIXTURE_PREFIX");
  string prefix = argv[2];
  ifstream calls(prefix + ".txt");
  int count, capacity;
  require(bool(calls >> count >> capacity) && count > 0 && capacity > 0,
          "invalid call header");
  string voice = read_file(prefix + ".voice");
  Engine e;
  e.init(argv[1], capacity);
  vector<string> state(e.in.size() - 3);
  vector<LiteRtLayout> shapes(e.out.size());
  ofstream lengths(prefix + ".lengths"), audio(prefix + ".f32", ios::binary);
  for (int step = 0; step < count; ++step) {
    int width;
    int64_t commit;
    require(bool(calls >> width >> commit) && commit > 0 && commit <= width,
            "invalid token window");
    vector<int64_t> ids(width);
    for (auto& id : ids) require(bool(calls >> id), "missing token");
    e.resize(width);
    put(e.in[0], ids.data(), ids.size() * sizeof(int64_t));
    put(e.in[1], voice.data(), voice.size());
    put(e.in[2], &commit, sizeof(commit));
    for (size_t i = 0; i < state.size(); ++i) {
      if (!step) state[i].resize(bytes(e.in[i + 3]), 0);
      put(e.in[i + 3], state[i].data(), state[i].size());
    }
    e.invoke();
    RT(LiteRtGetCompiledModelOutputTensorLayouts(
        e.cm, 0, shapes.size(), shapes.data(), false));
    int samples = shapes[0].dimensions[1];
    require(shapes[0].rank == 2 && shapes[0].dimensions[0] == 1 &&
            samples > 0 && samples <= capacity, "invalid audio length");
    lengths << samples << '\n';
    for (size_t i = 0; i < e.out.size(); ++i) {
      string pcm;
      if (!i) pcm.resize(samples * sizeof(float));
      string& data = i ? state[i - 1] : pcm;
      if (i) require(bytes(e.out[i]) == data.size(), "wrong state size");
      get(e.out[i], data.data(), data.size());
      if (e.float_output[i]) {
        for (size_t k = 0; k < data.size(); k += sizeof(float)) {
          float value;
          memcpy(&value, data.data() + k, sizeof(value));
          require(isfinite(value), "nonfinite output");
        }
      }
      if (!i) audio.write(pcm.data(), pcm.size());
    }
  }
  audio.close();
  lengths.close();
  require(audio.good() && lengths.good(), "write failed");
  return 0;
} catch (const exception& e) {
  cerr << "stream: " << e.what() << endl;
  return 1;
}
