// Android arm64 and Linux host loop for the pinned 31M English preset.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>

#include "graph.h"

extern "C" bool phonon_encode(const char*, const char*, uint32_t*, size_t,
                              size_t*, size_t*);
constexpr int width = 512, lm_capacity = 512, history = 250, dim = 64,
              subframes = 16;

Floats read_floats(const std::string& path, size_t count) {
  std::ifstream stream(path, std::ios::binary);
  Floats v(count);
  if (!stream.read(reinterpret_cast<char*>(v.data()), count * 4) ||
      stream.peek() != EOF)
    throw std::runtime_error("Wrong size or missing file: " + path);
  return v;
}

void positions(Graph& g, int start, int n) {
  Floats c(n * dim), s(n * dim);
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < dim; ++j) {
      float angle = (start + i) * (1.f / std::pow(10000.f, float(j % 32) / 32));
      c[i * dim + j] = std::cos(angle);
      s[i * dim + j] = std::sin(angle);
    }
  }
  g.set("cos", c);
  g.set("sin", s);
}

struct Backbone {
  Graph graph;
  Floats cache = Floats(12 * 8 * lm_capacity * dim);
  int pos = 0;
  Backbone(const std::string& path, const char* libs, bool gpu)
      : graph(path, libs, gpu) {}
  void step(const float* embedding) {
    if (pos >= lm_capacity) throw std::runtime_error("LM cache exhausted");
    Floats mask(lm_capacity + 1);
    std::fill(mask.begin() + pos, mask.end() - 1, -30000.f);
    graph.set("embedding", embedding, width);
    graph.set("kv", cache);
    graph.set("mask", mask);
    positions(graph, pos, 1);
    graph.run();
    const auto delta = graph.get("delta");
    for (int head = 0; head < 12 * 8; ++head)
      std::copy_n(delta.data() + head * dim, dim,
                  cache.data() + (head * lm_capacity + pos) * dim);
    ++pos;
  }
};

struct Decoder {
  Graph graph;
  Floats cache = Floats(4 * 8 * history * dim), state = Floats(14720);
  int offset = 0;
  Decoder(const std::string& path, const char* libs, bool gpu)
      : graph(path, libs, gpu) {}
  Floats step(const Floats& latent) {
    Floats mask(subframes * (history + subframes));
    for (int i = 0; i < subframes; ++i) {
      for (int j = 0; j < history + subframes; ++j) {
        int key = offset + j - history, age = offset + i - key;
        mask[i * (history + subframes) + j] =
            key >= 0 && age >= 0 && age <= history ? 0.f : -30000.f;
      }
    }
    graph.set("latent", latent);
    graph.set("kv", cache);
    graph.set("state", state);
    graph.set("mask", mask);
    positions(graph, offset, subframes);
    graph.run();
    const auto delta = graph.get("delta");
    for (int head = 0; head < 4 * 8; ++head) {
      float* base = cache.data() + head * history * dim;
      std::memmove(base, base + subframes * dim,
                   (history - subframes) * dim * sizeof(float));
      std::copy_n(delta.data() + head * subframes * dim, subframes * dim,
                  base + (history - subframes) * dim);
    }
    state = graph.get("next_state");
    offset += subframes;
    return graph.get("pcm");
  }
};

// Both targets are little-endian. IEEE float WAV preserves the signature
// output.
void save_wav(const char* path, const Floats& pcm) {
  std::ofstream out(path, std::ios::binary);
  auto u32 = [&](uint32_t n) { out.write(reinterpret_cast<char*>(&n), 4); };
  auto u16 = [&](uint16_t n) { out.write(reinterpret_cast<char*>(&n), 2); };
  uint32_t bytes = pcm.size() * 4;
  out.write("RIFF", 4);
  u32(36 + bytes);
  out.write("WAVEfmt ", 8);
  u32(16);
  u16(3);
  u16(1);
  u32(24000);
  u32(96000);
  u16(4);
  u16(32);
  out.write("data", 4);
  u32(bytes);
  out.write(reinterpret_cast<const char*>(pcm.data()), bytes);
  out.close();
  if (!out) throw std::runtime_error("Could not write WAV");
}

int main(int argc, char** argv) try {
  if (argc < 5 || argc > 7) {
    std::cerr << "usage: phonon LIBDIR MODEL_DIR 'English sentence' OUTPUT.wav "
                 "[cpu|gpu] [noise.f32]\n";
    return 2;
  }
  const char* libs = argv[1];
  std::string root = std::string(argv[2]) + "/";
  std::string backend = argc > 5 ? argv[5] : "cpu";
  if (backend != "cpu" && backend != "gpu")
    throw std::runtime_error("Unknown backend");
  bool gpu = backend == "gpu";
  uint32_t ids[lm_capacity];
  size_t tokens, tail;
  if (!phonon_encode((root + "tokenizer.json").c_str(), argv[3], ids,
                     lm_capacity, &tokens, &tail))
    return 1;
  int budget = std::ceil((tokens / 3.0 + 2) * 12.5);
  if (125 + tokens + budget > lm_capacity)
    throw std::runtime_error("Split the text into shorter sentences");
  auto voice = read_floats(root + "voice.f32", 125 * width);
  auto table = read_floats(root + "tokens.f32", 4001 * width);
  auto embedding = read_floats(root + "bos.f32", width);
  Backbone lm(root + "backbone.tflite", libs, gpu);
  Graph flow(root + "flow.tflite", libs, gpu);
  Decoder codec(root + "mimi.tflite", libs, gpu);
  for (int i = 0; i < 125; ++i) lm.step(voice.data() + i * width);
  for (size_t i = 0; i < tokens; ++i) {
    if (ids[i] >= 4001) throw std::runtime_error("Token ID outside vocabulary");
    lm.step(table.data() + ids[i] * width);
  }
  std::mt19937 rng(42);
  std::normal_distribution<float> normal;
  Floats draws = argc == 7 ? read_floats(argv[6], lm_capacity * 32) : Floats{};
  Floats audio;
  int last = budget - 1;
  for (int frame = 0; frame <= last; ++frame) {
    lm.step(embedding.data());
    Floats noise(32);
    for (int i = 0; i < 32; ++i)
      noise[i] = (draws.empty() ? normal(rng) : draws[32 * frame + i]) *
                 std::sqrt(0.3f);
    flow.set("condition", lm.graph.get("condition"));
    flow.set("noise", noise);
    flow.run();
    embedding = flow.get("embedding");
    auto block = codec.step(flow.get("latent"));
    audio.insert(audio.end(), block.begin(), block.end());
    if (lm.graph.get("eos").at(0) > 4) last = std::min(last, frame + int(tail));
  }
  save_wav(argv[4], audio);
  std::cout << audio.size() << " samples, 24000 Hz\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
