// Offline, batch-one English synthesis. Same signatures as speak.py.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>

#include "../../phonon_tts_work/phone/graph.h"

extern "C" bool phonon_encode(const char*, const char*, uint32_t*, size_t,
                              size_t*, size_t*);

constexpr int capacity = 256, width = 2048, patch = 256, head = 128;
constexpr int cache_rows = 16, state_size = 161856;
using Clock = std::chrono::steady_clock;

Floats table(const std::string& path, int count) {
  Floats data(count);
  std::ifstream file(path, std::ios::binary);
  if (!file.read(reinterpret_cast<char*>(data.data()), count * sizeof(float)))
    throw std::runtime_error("Cannot read " + path);
  return data;
}

void save(const char* path, const Floats& pcm) {
  std::ofstream out(path, std::ios::binary);
  auto word = [&](uint32_t value, int bytes = 4) {
    for (int i = 0; i < bytes; ++i) out.put((value >> (8 * i)) & 255);
  };
  out.write("RIFF", 4);
  word(36 + 2 * pcm.size());
  out.write("WAVEfmt ", 8);
  word(16);
  word(1, 2);
  word(1, 2);
  word(48000);
  word(96000);
  word(2, 2);
  word(16, 2);
  out.write("data", 4);
  word(2 * pcm.size());
  for (float x : pcm) {
    if (!std::isfinite(x)) throw std::runtime_error("Nonfinite sample");
    word(static_cast<int16_t>(std::round(32767 * std::clamp(x, -1.f, 1.f))), 2);
  }
  out.close();
  if (!out) throw std::runtime_error("WAV write failed");
}

std::vector<uint32_t> tokens(const std::string& root, const char* text) {
  std::vector<uint32_t> ids(capacity);
  size_t n = 0, unused = 0;
  if (!phonon_encode((root + "tokenizer.json").c_str(), text, ids.data(),
                     ids.size(), &n, &unused) ||
      n < 2 || ids[0] != 1)
    throw std::runtime_error("Expected an English prompt");
  ids.resize(n);
  ids.erase(ids.begin());  // The tokenizer's post-processor inserted BOS.
  ids.push_back(101);
  if (ids.size() + 3 > capacity) throw std::runtime_error("Prompt too long");
  return ids;
}

Floats embedding(std::ifstream& file, uint32_t token, bool f32) {
  if (f32) {
    Floats row(width);
    file.seekg(static_cast<std::streamoff>(token) * width * sizeof(float));
    if (!file.read(reinterpret_cast<char*>(row.data()), width * sizeof(float)))
      throw std::runtime_error("Embedding read failed");
    return row;
  }
  uint16_t values[width];
  file.seekg(static_cast<std::streamoff>(token) * sizeof(values));
  if (!file.read(reinterpret_cast<char*>(values), sizeof(values)))
    throw std::runtime_error("Embedding read failed");
  Floats data(width);
  for (int i = 0; i < width; ++i) {
    uint32_t bits = static_cast<uint32_t>(values[i]) << 16;
    std::memcpy(&data[i], &bits, sizeof(bits));
  }
  return data;
}

// Compile one shard and force a readback. Graph rejects partial delegation.
void probe(const char* libraries, const std::string& path) {
  std::string name = path.substr(path.find_last_of('/') + 1);
  Graph graph(path, libraries, true);
  auto fill = [&](const char* port, int n, float x = .01f) {
    graph.set(port, Floats(n, x));
  };
  std::string output;
  if (name == "diffusion.tflite") {
    fill("x", patch);
    fill("cond", patch);
    fill("mu", width);
    fill("time", 1024);
    fill("dt", 1, .1f);
    output = "next_x";
  } else if (name == "bridge.tflite") {
    fill("row", width);
    fill("hidden", width);
    fill("audio", 1, 1.f);
    output = "residual";
  } else if (name == "vae.tflite" || name == "encoder.tflite") {
    fill("frame", patch);
    if (name == "vae.tflite") {
      fill("state", state_size, 0.f);
      output = "pcm";
    } else {
      output = "row";
    }
  } else {
    fill("row", width);
    fill("cache", cache_rows * (capacity - 1) * head, 0.f);
    Floats mask(capacity, -10000.f);
    mask.back() = 0;
    graph.set("mask", mask);
    if (name.find("base_lm_") == 0) {
      fill("cos", 64, 1.f);
      fill("sin", 64, 0.f);
    }
    output = "hidden";
  }
  graph.run();
  auto result = graph.get(output.c_str());
  double norm = 0;
  for (double x : result) norm += x * x;
  if (!std::isfinite(norm) || norm == 0)
    throw std::runtime_error("Invalid probe output");
  std::cout << path << " fully delegated, output norm " << std::sqrt(norm)
            << std::endl;
}

int main(int argc, char** argv) try {
  if (argc != 4) {
    std::cerr << "usage: voxcpm2 KIT 'English text' OUTPUT.wav\n";
    return 2;
  }
  if (std::string(argv[1]) == "--probe-gpu") {
    probe(argv[2], argv[3]);
    return 0;
  }
  std::string root = std::string(argv[1]) + "/";
  auto ids = tokens(root, argv[2]);
  std::ifstream embed(root + "embedding.f32", std::ios::binary);
  bool f32 = embed.is_open();
  if (!f32) embed.open(root + "embedding.bf16", std::ios::binary);
  auto rope = table(root + "rope.bin", capacity * 128);
  auto noise = table(root + "noise.bin", capacity * patch);
  auto schedule = table(root + "schedule.bin", 9 * 1025);
  Graph bridge(root + "bridge.tflite", argv[1], false);
  Graph encoder(root + "encoder.tflite", argv[1], false);
  Graph diffusion(root + "diffusion.tflite", argv[1], false);
  Graph vae(root + "vae.tflite", argv[1], false);
  std::vector<std::unique_ptr<Graph>> lm;
  for (int i = 0; i < 9; ++i) {
    auto name = i < 7 ? "base_lm_" : "residual_lm_";
    auto file = root + name + std::to_string(4 * (i % 7)) + ".tflite";
    lm.push_back(std::make_unique<Graph>(file, argv[1], false));
  }

  auto start = Clock::now();
  Floats mask(capacity, -10000.f), mu, state(state_size), cond(patch), pcm;
  mask.back() = 0;
  std::vector<Floats> cache(9, Floats(cache_rows * (capacity - 1) * head));
  int pos = 0;
  bool stop = false;
  auto language = [&](const Floats& row, bool audio) {
    if (pos >= capacity) throw std::runtime_error("Speech exceeds cache");
    Floats hidden = row;
    for (int i = 0; i < 9; ++i) {
      auto& shard = *lm[i];
      if (i < 7) {
        shard.set("cos", &rope[pos * 128], 64);
        shard.set("sin", &rope[pos * 128 + 64], 64);
      }
      shard.set("row", hidden);
      shard.set("cache", cache[i]);
      shard.set("mask", mask);
      shard.run();
      auto kv = shard.get("kv");
      if (pos < capacity - 1) {
        for (int r = 0; r < cache_rows; ++r)
          std::copy_n(kv.data() + r * head, head,
                      cache[i].data() + (r * (capacity - 1) + pos) * head);
      }
      hidden = shard.get("hidden");
      if (i == 6) {
        bridge.set("hidden", hidden);
        bridge.set("row", row);
        bridge.set("audio", Floats{audio ? 1.f : 0.f});
        bridge.run();
        hidden = bridge.get("residual");
        mu = bridge.get("left");
        auto logits = bridge.get("stop");
        stop = logits[1] > logits[0];
      }
    }
    mu.insert(mu.end(), hidden.begin(), hidden.end());
    mask[pos++] = 0;
  };
  for (auto token : ids) language(embedding(embed, token, f32), false);
  for (size_t i = 0;; ++i) {
    if (i >= 6 * (ids.size() - 1) + 10)
      throw std::runtime_error("No stop before duration limit");
    Floats x(noise.begin() + patch * i, noise.begin() + patch * (i + 1));
    diffusion.set("cond", cond);
    diffusion.set("mu", mu);
    for (int step = 0; step < 9; ++step) {
      diffusion.set("x", x);
      diffusion.set("dt", &schedule[step * 1025], 1);
      diffusion.set("time", &schedule[step * 1025 + 1], 1024);
      diffusion.run();
      x = diffusion.get("next_x");
    }
    vae.set("state", state);
    vae.set("frame", x);
    vae.run();
    state = vae.get("next_state");
    auto chunk = vae.get("pcm");
    pcm.insert(pcm.end(), chunk.begin(), chunk.end());
    if (i > 2 && stop) break;
    cond = x;
    encoder.set("frame", x);
    encoder.run();
    language(encoder.get("row"), true);
  }
  double seconds = std::chrono::duration<double>(Clock::now() - start).count();
  save(argv[3], pcm);
  std::cout << "AI-generated speech, 48000 Hz, " << pcm.size()
            << " samples, RTF " << seconds * 48000 / pcm.size() << "\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
