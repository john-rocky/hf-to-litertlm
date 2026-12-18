// Replay one gate invocation through the synthesis runner's LiteRT wrapper.
#include <fstream>
#include <iostream>

#include "../../phonon_tts_work/phone/graph.h"

int main(int argc, char** argv) try {
  if (argc != 7 || (std::string(argv[1]) != "cpu" && std::string(argv[1]) != "gpu")) {
    std::cerr << "voxcpm2-check cpu|gpu LIBDIR MODEL GRAPH INPUT_DIR OUTPUT\n";
    return 2;
  }
  Graph graph(argv[3], argv[2], std::string(argv[1]) == "gpu");
  auto input = [&](const char* name, size_t count) {
    std::ifstream file(std::string(argv[5]) + "/" + name + ".raw", std::ios::binary);
    Floats data(count);
    if (!file.read(reinterpret_cast<char*>(data.data()), count * sizeof(float)) || file.peek() != EOF)
      throw std::runtime_error(std::string("Missing or wrong-sized input ") + name);
    graph.set(name, data);
  };
  std::string name = argv[4];
  if (name == "base_lm_0") {
    input("row", 2048);
    input("cache", 16 * 255 * 128);
    input("mask", 256);
    input("cos", 64);
    input("sin", 64);
  } else if (name == "diffusion") {
    input("x", 256);
    input("cond", 256);
    input("mu", 2048);
    input("time", 1024);
    input("dt", 1);
  } else {
    return 2;
  }
  graph.run();
  std::ofstream out(argv[6], std::ios::binary);
  auto output = [&](const char* port) {
    auto data = graph.get(port);
    out.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(float));
  };
  if (name == "base_lm_0") {
    output("hidden");
    output("kv");
  } else {
    output("next_x");
  }
  out.close();
  if (!out) throw std::runtime_error("Output write failed");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
