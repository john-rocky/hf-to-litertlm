// Android arm64 / Linux CPU runner for the Mirage document graphs.
// prepare.py supplies a letterboxed tensor plus original RGB for the CTC crops.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sys/resource.h>
#include "../nemoparse_work/graph.h"

namespace {
using Bytes = std::vector<uint8_t>;
using Box = std::array<double, 4>;
using Scaled = std::array<int, 4>;
struct Proposal {
  Box box;
  int cell;
  float score;
};

template <class T>
void Read(std::ifstream& in, T* dst, size_t n) {
  if (!in.read(reinterpret_cast<char*>(dst), sizeof(T) * n))
    throw std::runtime_error("Short input file");
}

struct Page {
  int width, height, w, h;
  Floats pixels;
  Bytes rgb;

  explicit Page(const char* path) {
    std::ifstream in(path, std::ios::binary);
    int dims[4];
    Read(in, dims, 4);
    width = dims[0]; height = dims[1]; w = dims[2]; h = dims[3];
    if (width <= 0 || height <= 0 || int64_t(width) * height > 100000000 ||
        std::max(w, h) != 512 || std::min(w, h) < 1)
      throw std::runtime_error("Invalid image dimensions");
    pixels.resize(512 * 512 * 3);
    rgb.resize(width * height * 3);
    Read(in, pixels.data(), pixels.size());
    Read(in, rgb.data(), rgb.size());
  }

  Scaled Scale(const Box& b) const {
    Scaled result;
    const double factor = 512 / (512. / std::max(width, height));
    for (int i = 0; i < 4; ++i)
      result[i] = std::nearbyint(b[i] * (factor / (i % 2 ? height : width) * 1000));
    return result;
  }

  Floats Mask(int stride) const {
    int n = 512 / stride;
    Floats result(n*n);
    for (int i = 0; i < n*n; ++i)
      result[i] = (i/n * stride < h && i%n * stride < w);
    return result;
  }
};

double Overlap(const Box& a, const Box& b) {
  double common = 1, aa = 1, bb = 1;
  for (int i = 0; i < 2; ++i) {
    common *= std::max(0., std::min(a[i+2], b[i+2]) - std::max(a[i], b[i]));
    aa *= a[i+2] - a[i];
    bb *= b[i+2] - b[i];
  }
  return common > 0 ? common / (aa + bb - common) : 0.;
}

using Boxes = std::vector<Proposal>;
Boxes Detect(const Page& page, const Floats& raw, int channel) {
  Boxes candidates, kept;
  Floats heat(4096);
  for (int i = 0; i < 4096; ++i)
    heat[i] = 1.f / (1.f + std::exp(-raw.at(10*i + channel)));
  for (int cell = 0; cell < 4096; ++cell) {
    int x = cell % 64, y = cell / 64;
    if (8*x >= page.w || 8*y >= page.h || heat[cell] < (channel ? .35f : .5f)) continue;
    bool peak = true;
    for (int j = std::max(0,y-1); j <= std::min(63,y+1); ++j)
      for (int i = std::max(0,x-1); i <= std::min(63,x+1); ++i)
        if (heat[64*j+i] > heat[cell]) peak = false;
    if (!peak) continue;
    auto v = &raw.at(10*cell + 2*channel);
    double cx = x + double(v[6]), cy = y + double(v[7]);
    double dx = std::abs(v[2]) / 2., dy = std::abs(v[3]) / 2.;
    Box box{cx-dx, cy-dy, cx+dx, cy+dy};
    for (int i = 0; i < 4; ++i)
      box[i] = std::clamp(box[i]/64, 0., (i%2 ? page.h : page.w)/512.);
    candidates.push_back({box, cell, heat[cell]});
  }
  std::stable_sort(candidates.begin(), candidates.end(),
                   [](auto& a, auto& b) { return a.score > b.score; });
  for (auto& a : candidates) {
    if (std::none_of(kept.begin(), kept.end(), [&](auto& b) { return Overlap(a.box, b.box) > .5; }))
      kept.push_back(a);
    if (kept.size() == (channel ? 32u : 64u)) break;
  }
  return kept;
}

// Separable bilinear resampling with antialiasing and uint8 rounding after
// each axis. Pixel centers and 22-bit coefficients match Pillow RGB resize.
Bytes ResizeAxis(const Bytes& pixels, int w, int h, int size, bool vertical) {
  const int length = vertical ? h : w, lines = vertical ? w : h;
  const double scale = double(length) / size, radius = std::max(1., scale);
  Bytes out(size_t(lines) * size * 3);
  for (int i = 0; i < size; ++i) {
    double center = (i+.5) * scale;
    int lo = std::max(0, int(center - radius + .5)), hi = std::min(length, int(center + radius + .5));
    auto weight = [&](int j) { return std::max(0., 1. - std::abs(j + .5 - center) / radius); };
    double sum = 0;
    for (int j = lo; j < hi; ++j) sum += weight(j);
    std::vector<int> coeff;
    for (int j = lo; j < hi; ++j) coeff.push_back(int(.5 + (1<<22)*weight(j)/sum));
    for (int k = 0; k < lines; ++k) {
      for (int c = 0; c < 3; ++c) {
        int acc = 1<<21;
        for (int j = lo; j < hi; ++j)
          acc += coeff[j-lo] * pixels[3*(vertical ? j*w+k : k*w+j)+c];
        out[3*(vertical ? i*w+k : k*size+i)+c] = std::min(acc>>22, 255);
      }
    }
  }
  return out;
}

std::string Recognize(const Page& page, const Scaled& b, Graph& reader,
                      const std::vector<std::string>& alphabet) {
  int x = std::floor(b[0]/1000. * page.width), y = std::floor(b[1]/1000. * page.height);
  int w = std::ceil(b[2]/1000. * page.width) - x, h = std::ceil(b[3]/1000. * page.height) - y;
  if (w <= 0 || h <= 0) return "";
  int width = std::max(1, int(std::nearbyint(48. * w / h)));
  if (width > 100000 || int64_t(width)*h > 100000000) throw std::runtime_error("Oversized crop");
  Bytes crop(size_t(w)*h*3);
  for (int i = 0; i < h && i+y < page.height; ++i) {
    if (x < page.width)
      std::copy_n(&page.rgb.at(3*((y+i)*page.width+x)), 3*std::min(w,page.width-x), &crop[3*w*i]);
  }
  auto strip = ResizeAxis(ResizeAxis(crop, w, h, width, false), width, h, 48, true);
  std::string result;
  int prev = 0;
  for (int s = 0; s < std::max(1, width-320+223); s += 224) {
    Floats window(48*320*3, 127.f/127.5f-1);
    for (int i = 0; i < 48; ++i)
      for (int j = 0; j < 3*std::min(width-s,320); ++j)
        window[i*320*3+j] = strip[(i*width+s)*3+j]/127.5f-1;
    reader.Write(0, window.data(), window.size());
    reader.Invoke();
    auto logits = reader.Read(0);
    int end = s+320 >= width ? (width-s+3)/4 : 68;
    for (int t = s ? 12 : 0; t < end; ++t) {
      auto begin = &logits.at(307*t);
      int id = std::max_element(begin, begin+307) - begin;
      if (id && id != prev) result += alphabet.at(id);
      prev = id;
    }
  }
  return result;
}

void Slots(const Boxes& boxes, int base, const Floats& dense, Floats& mask,
           Floats& pool, Floats& regions) {
  for (size_t n = 0; n < boxes.size(); ++n) {
    int row = base + n;
    mask[256 + row] = 0;
    auto b = boxes[n].box;
    auto dst = regions.begin() + row * 192;
    std::copy_n(dense.begin() + 128*boxes[n].cell, 128, dst);
    for (int c = 0; c < 4; ++c) {
      for (int k = 0; k < 8; ++k) {
        float angle = float(b[c]) * (3.141592653589793f * (1<<k));
        dst[128+16*c+k] = std::sin(angle);
        dst[136+16*c+k] = std::cos(angle);
      }
    }
    int center = std::min(15,int((b[1]+b[3])*8))*16 + std::min(15,int((b[0]+b[2])*8));
    auto weights = pool.begin() + row * 256;
    int count = 0;
    for (int i = 0; i < 256; ++i) {
      double x = (i%16 + .5)/16, y = (i/16 + .5)/16;
      if (mask[i] == 0 && (i == center || (x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]))) {
        weights[i] = 1;
        ++count;
      }
    }
    if (!count) weights[center] = 1;
    else for (int i = 0; i < 256; ++i) weights[i] /= count;
  }
}

// Both recipes use little-endian, C-order NumPy v1 tables.
std::string Header(std::ifstream& in) {
  char magic[8];
  Read(in, magic, 8);
  if (std::memcmp(magic, "\x93NUMPY\x01\0", 8)) throw std::runtime_error("Expected npy v1");
  uint16_t len;
  Read(in, &len, 1);
  std::string header(len, ' ');
  Read(in, header.data(), len);
  return header;
}

struct Tables {
  std::vector<int8_t> quant;
  Floats scale, full;
  Tables() {
    std::ifstream in("engrams.npy", std::ios::binary);
    auto header = Header(in);
    constexpr int size = 2*4*18432*128;
    if (header.find("|i1") != std::string::npos) {
      quant.resize(size);
      Read(in, quant.data(), size);
      std::ifstream scales("scales.npy", std::ios::binary);
      Header(scales);
      scale.resize(size/64);
      Read(scales, scale.data(), scale.size());
    } else {
      full.resize(size);
      Read(in, full.data(), size);
    }
  }

  Floats Lookup(int site, const std::vector<int>& tokens) const {
    Floats result(512);
    for (int j = 0; j < 4; ++j) {
      size_t order = 2 + j/2;
      if (tokens.size() < order) continue;
      uint32_t hash = 0x9E3779B9u * (j+1);
      for (size_t d = 0; d < order; ++d)
        hash = (hash ^ tokens[tokens.size()-1-d]) * 0x01000193u;
      int offset = ((site*4+j)*18432 + (hash ^ (hash>>15)) % 18432) * 128;
      for (int k = 0; k < 128; ++k) {
        int index = offset+k;
        result[j*128+k] = full.empty() ? quant[index]*scale[index/64] : full[index];
      }
    }
    return result;
  }
};

void Update(Graph& step, int input, const Floats& values, int pos) {
  auto buffer = step.inputs.at(input);
  void* data;
  Check(LiteRtLockTensorBuffer(buffer, &data, kLiteRtTensorBufferLockModeReadWrite));
  float* target = static_cast<float*>(data);
  if (pos < 0) {
    std::copy_n(target, values.size(), target+values.size());
    std::copy(values.begin(), values.end(), target);
  } else {
    int width = values.size()/2;
    for (int head = 0; head < 2; ++head)
      std::copy_n(values.data()+head*width, width, target+(head*511+pos)*width);
  }
  Check(LiteRtUnlockTensorBuffer(buffer));
}

std::vector<int> Decode(LiteRtEnvironment env, const Page& page, const Floats& cells,
                        const Floats& dense, const Boxes& objects, const Boxes& texts) {
  Floats memory(352,-1e9f), pool(96*256), regions(96*192);
  auto valid = page.Mask(32);
  for (int i = 0; i < 256; ++i) if (valid[i]) memory[i] = 0;
  Slots(objects, 0, dense, memory, pool, regions);
  Slots(texts, 64, dense, memory, pool, regions);
  Graph step(env, "decode.tflite");
  // Each block consumes three raw projections, two self and two cross
  // tensors. Blocks 3 and 7 also take a lookup vector and its history.
  std::array<int, 8> start{5, 12, 19, 28, 35, 42, 49, 58};
  {
    Graph cross(env, "cross.tflite");
    cross.Write(0, cells.data(), cells.size());
    cross.Write(1, pool.data(), pool.size());
    cross.Write(2, regions.data(), regions.size());
    cross.Invoke();
    for (int i = 0; i < 8; ++i) {
      for (int j = 0; j < 5; ++j) {
        Floats zero(step.input_sizes.at(start[i]+j));
        step.Write(start[i]+j, zero.data(), zero.size());
      }
      for (int j = 0; j < 2; ++j) {
        auto value = cross.Read(2*i+j);
        step.Write(start[i]+5+j, value.data(), value.size());
      }
    }
  }
  Tables tables;
  step.Write(2, memory.data(), memory.size());
  Floats mask(512,-1e9f);
  mask.back() = 0;
  std::vector<int> tokens{2};
  std::vector<Floats> history(20, Floats(512));
  for (int pos = 0; pos < 512; ++pos) {
    step.Write(0, &tokens.back(), 1);
    step.Write(1, mask.data(), mask.size());
    float c[24], s[24];
    for (int i = 0; i < 24; ++i) {
      float a = pos * std::pow(100000.f, -i/24.f);
      c[i] = std::cos(a);
      s[i] = std::sin(a);
    }
    step.Write(3, c, 24);
    step.Write(4, s, 24);
    for (int site = 0; site < 2; ++site) {
      auto row = tables.Lookup(site, tokens);
      Floats past;
      for (int d : {3,6,9}) {
        auto& old = history[site*10 + (pos+10-d)%10];
        past.insert(past.end(), old.begin(), old.end());
      }
      int input = start[site*4+3];
      step.Write(input-2, row.data(), row.size());
      step.Write(input-1, past.data(), past.size());
    }
    step.Invoke();
    auto logits = step.Read(0);
    int best = 0;
    for (int i = 0; i < 8299; ++i) {
      if (!std::isfinite(logits.at(i))) throw std::runtime_error("Non-finite logits");
      if (i >= 8192 && (i < 8203 || memory[256+i-8203])) continue;
      if (logits[i] > logits[best]) best = i;
    }
    tokens.push_back(pos ? best : 8192);
    if ((pos && best == 1) || pos == 511) break;
    int output = 1;
    for (int i = 0; i < 8; ++i) {
      if (i == 3 || i == 7) history[i/4*10 + pos%10] = step.Read(output++);
      for (int j = 0; j < 5; ++j)
        Update(step, start[i]+j, step.Read(output++), j < 3 ? -1 : pos);
    }
    mask[pos] = 0;
  }
  return tokens;
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc < 2 || argc > 3 || (argc == 3 && std::string(argv[2]) != "--ocr-only"))
    throw std::runtime_error("Usage: ./mirage file.page [--ocr-only]");
  auto begin = Clock::now();
  Page page(argv[1]);
  LiteRtEnvironment env{};
  Check(LiteRtCreateEnvironment(0, nullptr, &env));
  Floats raw, cells, dense;
  {
    Graph vision(env, "vision.tflite");
    vision.Write(0, page.pixels.data(), page.pixels.size());
    for (int i = 1; i <= 5; ++i) {
      auto m = page.Mask(1<<i);
      vision.Write(i, m.data(), m.size());
    }
    vision.Invoke();
    raw = vision.Read(0);
    cells = vision.Read(1);
    dense = vision.Read(2);
  }
  auto texts = Detect(page, raw, 1);
  std::cout << "{\"lines\":[";
  {
    Graph reader(env, "reader.tflite");
    std::vector<std::string> alphabet(307);
    std::ifstream chars("alphabet.txt");
    for (int i = 1; i <= 306; ++i)
      if (!std::getline(chars, alphabet[i])) throw std::runtime_error("Bad alphabet");
    bool first = true;
    for (auto& text : texts) {
      auto box = page.Scale(text.box);
      std::string line = Recognize(page, box, reader, alphabet);
      if (!first) std::cout << ',';
      first = false;
      std::cout << "{\"box\":[" << box[0] << ',' << box[1] << ',' << box[2] << ',' << box[3]
                << "],\"string\":\"";
      for (char c : line) {
        if (c == '"' || c == '\\') std::cout << '\\';
        std::cout << c;
      }
      std::cout << "\"}";
    }
  }
  std::cout << "],\"ocr_ms\":" << std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
  if (argc == 2) {
    auto ids = Decode(env, page, cells, dense, Detect(page, raw, 0), texts);
    bool eos = ids.back() == 1;
    if (eos) ids.pop_back();
    std::cout << ",\"eos\":" << (eos ? "true" : "false") << ",\"ids\":[";
    for (size_t i = 2; i < ids.size(); ++i) std::cout << (i == 2 ? "" : ",") << ids[i];
    std::cout << "]";
  }
  LiteRtDestroyEnvironment(env);
  struct rusage usage{};
  getrusage(RUSAGE_SELF, &usage);
  std::cout << ",\"peak_kib\":" << usage.ru_maxrss << ",\"total_ms\":"
            << std::chrono::duration<double,std::milli>(Clock::now()-begin).count() << "}\n";
  return 0;
} catch (const std::exception& error) {
  std::cerr << error.what() << "\n";
  return 2;
}
