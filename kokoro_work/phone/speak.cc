// Batch-one Android host. The encoder and prosody run at their actual lengths.
#include "tflite/core/c/c_api.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Floats = std::vector<float>;

void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}

struct Input {
  std::vector<int> shape;
  const void* data;
  size_t bytes;
};

template <typename T>
Input input(std::vector<int> shape, const std::vector<T>& values) {
  return {std::move(shape), values.data(), values.size() * sizeof(T)};
}

using Outputs = std::vector<Floats>;

Outputs run(const std::string& file, const std::vector<Input>& inputs) {
  std::unique_ptr<TfLiteModel, decltype(&TfLiteModelDelete)> model(
      TfLiteModelCreateFromFile(file.c_str()), TfLiteModelDelete);
  require(bool(model), "could not open " + file);
  std::unique_ptr<TfLiteInterpreterOptions, decltype(&TfLiteInterpreterOptionsDelete)> options(
      TfLiteInterpreterOptionsCreate(), TfLiteInterpreterOptionsDelete);
  TfLiteInterpreterOptionsSetNumThreads(options.get(), 4);
  std::unique_ptr<TfLiteInterpreter, decltype(&TfLiteInterpreterDelete)> vm(
      TfLiteInterpreterCreate(model.get(), options.get()), TfLiteInterpreterDelete);
  require(bool(vm), "could not create interpreter for " + file);
  require(TfLiteInterpreterGetInputTensorCount(vm.get()) == int(inputs.size()), "input count");
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& shape = inputs[i].shape;
    require(TfLiteInterpreterResizeInputTensor(vm.get(), i, shape.data(), shape.size()) == kTfLiteOk,
            "resize " + file);
  }
  require(TfLiteInterpreterAllocateTensors(vm.get()) == kTfLiteOk, "allocate " + file);
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto* t = TfLiteInterpreterGetInputTensor(vm.get(), i);
    require(TfLiteTensorCopyFromBuffer(t, inputs[i].data, inputs[i].bytes) == kTfLiteOk, "copy input");
  }
  require(TfLiteInterpreterInvoke(vm.get()) == kTfLiteOk, "invoke " + file);
  Outputs outputs;
  for (int i = 0; i < TfLiteInterpreterGetOutputTensorCount(vm.get()); ++i) {
    const auto* t = TfLiteInterpreterGetOutputTensor(vm.get(), i);
    size_t bytes = TfLiteTensorByteSize(t);
    require(TfLiteTensorType(t) == kTfLiteFloat32, "expected float32 output");
    outputs.emplace_back(bytes / sizeof(float));
    require(TfLiteTensorCopyToBuffer(t, outputs.back().data(), bytes) == kTfLiteOk, "copy output");
  }
  return outputs;
}

Floats read_floats(const std::string& file, size_t count, size_t offset = 0) {
  std::ifstream stream(file, std::ios::binary);
  Floats values(count);
  stream.seekg(offset * sizeof(float));
  require(bool(stream.read(reinterpret_cast<char*>(values.data()), count * sizeof(float))), "read " + file);
  return values;
}

Floats expand(const Floats& rows, int width, const std::vector<int>& counts) {
  require(rows.size() == counts.size() * width, "unexpected encoder dimensions");
  Floats result;
  result.reserve(std::accumulate(counts.begin(), counts.end(), size_t(0)) * width);
  for (size_t i = 0; i < counts.size(); ++i) {
    auto first = rows.begin() + i * width;
    for (int j = 0; j < counts[i]; ++j) result.insert(result.end(), first, first + width);
  }
  return result;
}

Floats harmonics(const Floats& pitch, const Floats& weights, const Floats& noise) {
  constexpr int scale = 300, bands = 9, fft = 20, hop = 5;
  constexpr double pi = 3.14159265358979323846;
  const int n = pitch.size() * scale;
  std::vector<std::array<float, bands>> phase(pitch.size());
  std::array<double, bands> cycles{};
  for (size_t t = 0; t < pitch.size(); ++t) {
    for (int k = 0; k < bands; ++k) {
      float rad = pitch[t] * (k + 1) / 24000.f;
      cycles[k] += rad - std::floor(rad);
      phase[t][k] = float(cycles[k]) * float(2*pi) * scale;
    }
  }
  std::mt19937 generator(42);
  std::normal_distribution<float> gaussian;
  Floats excitation(n);
  for (int i = 0; i < n; ++i) {
    float pos = std::max(0.f, (i + .5f) * (1.f / scale) - .5f);
    int left = int(pos), right = std::min(left + 1, int(pitch.size()) - 1);
    float frac = pos - left;
    bool voiced = pitch[i / scale] > 10;
    float sum = weights[bands];
    for (int k = 0; k < bands; ++k) {
      float angle = (1-frac) * phase[left][k] + frac * phase[right][k];
      float z = noise.empty() ? gaussian(generator) : noise[i*bands+k];
      float sample = (voiced ? .1f * std::sin(angle) : 0.f) + z * (voiced ? .003f : .1f/3);
      sum += weights[k] * sample;
    }
    excitation[i] = std::tanh(sum);
  }
  double re[11][fft], im[11][fft];
  for (int k = 0; k <= fft/2; ++k) {
    for (int j = 0; j < fft; ++j) {
      double window = .5 - .5 * std::cos(2*pi*j/fft);
      re[k][j] = window * std::cos(2*pi*k*j/fft);
      im[k][j] = window * -std::sin(2*pi*k*j/fft);
    }
  }
  Floats output((n/hop+1)*22);
  for (int t = 0; t <= n/hop; ++t) {
    for (int k = 0; k <= fft/2; ++k) {
      double r = 0, s = 0;
      for (int j = 0; j < fft; ++j) {
        int i = std::abs(t*hop + j - fft/2);
        if (i >= n) i = 2*n - 2 - i;
        r += re[k][j] * excitation[i];
        s += im[k][j] * excitation[i];
      }
      if (k == 0 || k == fft/2) s = 0.;
      output[t*22+k] = std::hypot(r, s);
      output[t*22+k+11] = std::atan2(s, r);
    }
  }
  return output;
}

void write_wav(const std::string& file, const Floats& audio) {
  std::ofstream stream(file, std::ios::binary);
  auto word = [&stream](uint32_t v, int bytes) {
    for (int i = 0; i < bytes; ++i) stream.put(char(v >> (8*i)));
  };
  stream.write("RIFF", 4);
  word(36 + 2*audio.size(), 4);
  stream.write("WAVEfmt ", 8);
  word(16, 4); word(1, 2); word(1, 2); word(24000, 4); word(48000, 4);
  word(2, 2); word(16, 2);
  stream.write("data", 4);
  word(2*audio.size(), 4);
  for (float sample : audio) {
    require(std::isfinite(sample), "nonfinite waveform");
    word(int16_t(std::nearbyint(std::clamp(sample, -1.f, 1.f)*32767)), 2);
  }
  stream.close();
  require(bool(stream), "write " + file);
}

int main(int argc, char** argv) {
  try {
    require(argc == 4 || argc == 5, "usage: kokoro MODEL_DIR SEGMENT.ids OUTPUT.wav [paired_noise.f32]");
    std::string dir = std::string(argv[1]) + "/";
    std::ifstream segment(argv[2]);
    int row, id;
    require(bool(segment >> row) && row >= 0 && row < 510, "invalid voice row");
    std::vector<int32_t> ids;
    while (segment >> id) {
      require(id >= 0 && id < 178 && ids.size() < 512, "invalid token sequence");
      ids.push_back(id);
    }
    require(segment.eof() && ids.size() >= 2 && ids.front() == 0 && ids.back() == 0, "invalid segment");
    const int tokens = ids.size();
    auto style = read_floats(dir+"voice.f32", 256, row*256);
    Floats acoustic(style.begin(), style.begin()+128), prosodic(style.begin()+128, style.end());
    std::vector<int32_t> positions(tokens);
    std::iota(positions.begin(), positions.end(), 0);
    auto styles = expand(prosodic, 128, {tokens});
    auto enc = run(dir+"text.tflite", {input({tokens}, ids), input({tokens}, positions),
                                      input({tokens, 128}, styles)});
    std::vector<int> durations;
    for (float d : enc.at(0)) {
      require(std::isfinite(d) && d >= 0 && d <= 50, "invalid duration");
      durations.push_back(std::max(1, int(std::nearbyint(d))));
    }
    int frames = std::accumulate(durations.begin(), durations.end(), 0);
    auto d = expand(enc.at(1), 640, durations);
    auto t = expand(enc.at(2), 512, durations);
    auto pros = run(dir+"prosody.tflite", {input({frames, 640}, d), input({1, 128}, prosodic)});
    auto noise = argc == 5 ? read_floats(argv[4], frames*600ULL*9) : Floats{};
    auto h = harmonics(pros.at(0), read_floats(dir+"source.f32", 10), noise);
    auto wave = run(dir+"decoder.tflite", {input({frames, 512}, t), input({2*frames, 1}, pros[0]),
                    input({2*frames, 1}, pros.at(1)), input({1, 128}, acoustic), input({120*frames+1, 22}, h)});
    require(wave.at(0).size() == size_t(600*frames), "invalid waveform length");
    write_wav(argv[3], wave[0]);
    std::cout << "24000 Hz, " << wave[0].size() << " samples, durations";
    for (int value : durations) std::cout << " " << value;
    std::cout << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
