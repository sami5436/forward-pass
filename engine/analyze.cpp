// Runs the trained model on all 1,000,000 sums: intact, with each head switched
// off, and with the weights rounded to fewer bits.
// Usage: analyze <data dir> <scratch dir>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <memory>
#include <thread>
#include "model.hpp"

using namespace fp;

constexpr int kSide = 1000, kPairs = kSide * kSide;

struct Report {
  std::array<long, kAnswer> digit{};        // correct predictions per answer digit
  long all = 0, heldRight = 0, held = 0;
  std::array<long, 4> carryTotal{}, carryRight{};  // by number of carries
  std::vector<std::uint8_t> wrong = std::vector<std::uint8_t>(kPairs);
};

int carries(int a, int b) {
  int n = 0, c = 0;
  for (int i = 0; i < 3; ++i, a /= 10, b /= 10) n += c = (a % 10 + b % 10 + c) >= 10;
  return n;
}

void on_rows(const std::function<void(int, int)>& f) {
  const int n = int(std::max(1u, std::thread::hardware_concurrency()));
  std::vector<std::thread> ts;
  for (int w = 0; w < n; ++w)
    ts.emplace_back([&, w] { for (int a = w; a < kSide; a += n) f(a, w); });
  for (auto& t : ts) t.join();
}

// Feeding the correct earlier digits is equivalent to letting the model write
// its own: the sum counts as right only when every digit is right, and then both
// runs see the same input.
Report evaluate(const std::vector<float>& p, const Means<float>* means, unsigned off) {
  const int n = int(std::max(1u, std::thread::hardware_concurrency()));
  std::vector<Report> part(n);
  Report r;
  on_rows([&](int a, int w) {
    auto c = std::make_unique<Cache<float>>();
    Report& q = part[w];
    for (int b = 0; b < kSide; ++b) {
      const Example e = make_example(a, b);
      forward(p.data(), e.tokens, *c, means, off);
      bool ok = true;
      for (int o = 0; o < kAnswer; ++o) {
        const bool right = predict(*c, o) == e.target[o];
        q.digit[o] += right;
        ok &= right;
      }
      const int k = carries(a, b);
      q.all += ok;
      q.carryTotal[k]++;
      q.carryRight[k] += ok;
      if (!in_training_set(a, b)) q.held++, q.heldRight += ok;
      r.wrong[a * kSide + b] = !ok;
    }
  });
  for (const auto& q : part) {
    r.all += q.all, r.held += q.held, r.heldRight += q.heldRight;
    for (int i = 0; i < 4; ++i)
      r.digit[i] += q.digit[i], r.carryTotal[i] += q.carryTotal[i], r.carryRight[i] += q.carryRight[i];
  }
  return r;
}

Means<float> head_means(const std::vector<float>& p) {
  const int n = int(std::max(1u, std::thread::hardware_concurrency()));
  std::vector<Means<double>> part(n);
  for (auto& m : part) for (auto& l : m) l.fill(0);
  on_rows([&](int a, int w) {
    auto c = std::make_unique<Cache<float>>();
    for (int b = 0; b < kSide; ++b) {
      if (!in_training_set(a, b)) continue;
      forward(p.data(), make_example(a, b).tokens, *c);
      for (int l = 0; l < kLayers; ++l)
        for (int i = 0; i < kSeq * kDim; ++i) part[w][l][i] += c->layer[l].z[i];
    }
  });
  long count = 0;
  for (int a = 0; a < kSide; ++a) for (int b = 0; b < kSide; ++b) count += in_training_set(a, b);
  Means<float> out;
  for (int l = 0; l < kLayers; ++l)
    for (int i = 0; i < kSeq * kDim; ++i) {
      double s = 0;
      for (const auto& m : part) s += m[l][i];
      out[l][i] = float(s / count);
    }
  return out;
}

// Symmetric rounding with one float scale per row of each weight matrix.
// Norm gains and biases stay in float32. Returns the packed size in bytes.
long quantize(std::vector<float>& p, int bits) {
  long size = 0;
  const float top = float((1 << (bits - 1)) - 1);
  for (const auto& t : layout().all) {
    if (t.rows == 1) {
      size += long(t.size()) * 4;
      continue;
    }
    for (int r = 0; r < t.rows; ++r) {
      float* w = &p[t.offset + std::size_t(r) * t.cols];
      float big = 0;
      for (int i = 0; i < t.cols; ++i) big = std::max(big, std::abs(w[i]));
      const float s = big / top;
      if (s > 0) for (int i = 0; i < t.cols; ++i) w[i] = std::round(w[i] / s) * s;
      size += 4 + (long(t.cols) * bits + 7) / 8;
    }
  }
  return size;
}

std::string counts(const Report& r) {
  auto arr = [](const auto& v) {
    std::string s = "[";
    for (std::size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s + "]";
  };
  return "\"right\":" + std::to_string(r.all) + ",\"digits\":" + arr(r.digit) +
         ",\"carryTotal\":" + arr(r.carryTotal) + ",\"carryRight\":" + arr(r.carryRight);
}

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "data", scratch = argc > 2 ? argv[2] : "build";
  std::vector<float> p(layout().total);
  std::ifstream in(dir + "/params.f32", std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(p.data()), long(p.size() * sizeof(float)))) {
    std::fprintf(stderr, "cannot read %s/params.f32\n", dir.c_str());
    return 1;
  }
  auto save_map = [&](const std::string& name, const Report& r) {
    std::ofstream(scratch + "/" + name + ".map", std::ios::binary)
        .write(reinterpret_cast<const char*>(r.wrong.data()), kPairs);
  };

  const auto means = head_means(p);
  std::ofstream(dir + "/means.f32", std::ios::binary)
      .write(reinterpret_cast<const char*>(means.data()), sizeof means);

  std::ofstream out(dir + "/eval.json");
  const Report base = evaluate(p, nullptr, 0);
  save_map("intact", base);
  std::printf("intact    %ld of 1000000 right, held out %ld of %ld\n", base.all, base.heldRight, base.held);
  out << "{\"params\":" << p.size() << ",\"held\":" << base.held << ",\"heldRight\":" << base.heldRight
      << ",\n\"intact\":{" << counts(base) << "},\n\"heads\":[";
  for (int h = 0; h < kLayers * kHeads; ++h) {
    const Report r = evaluate(p, &means, 1u << h);
    save_map("head" + std::to_string(h), r);
    std::printf("head %d.%d off  %ld right\n", h / kHeads + 1, h % kHeads + 1, r.all);
    std::fflush(stdout);
    out << (h ? "," : "") << "\n{" << counts(r) << "}";
  }
  out << "],\n\"bits\":[\n{\"bits\":32,\"bytes\":" << p.size() * 4 << "," << counts(base) << "}";
  for (int bits : {8, 6, 5, 4, 3, 2}) {
    auto q = p;
    const long bytes = quantize(q, bits);
    const Report r = evaluate(q, nullptr, 0);
    save_map("bits" + std::to_string(bits), r);
    std::printf("%d bits    %ld right, %ld bytes\n", bits, r.all, bytes);
    std::fflush(stdout);
    out << ",\n{\"bits\":" << bits << ",\"bytes\":" << bytes << "," << counts(r) << "}";
  }
  out << "]}\n";

  // Exact numbers for the TypeScript engine to reproduce.
  std::ofstream fix(dir + "/fixtures.json");
  fix << "[";
  bool first = true;
  for (auto [a, b] : {std::pair{348, 277}, {999, 1}, {0, 0}, {555, 444}, {907, 96}})
    for (unsigned off : {0u, 1u, 0x22u}) {
      Cache<float> c;
      forward(p.data(), make_example(a, b).tokens, c, &means, off);
      fix << (first ? "" : ",") << "\n{\"a\":" << a << ",\"b\":" << b << ",\"off\":" << off << ",\"logits\":[";
      first = false;
      for (int i = kFirstOut * kVocab; i < kSeq * kVocab; ++i) fix << (i > kFirstOut * kVocab ? "," : "") << c.logits[i];
      fix << "]}";
    }
  fix << "\n]\n";
}
