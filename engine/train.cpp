// Trains the adder and writes the weights and a training log.
// Usage: train <out dir> [steps]
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <thread>
#include "model.hpp"

using namespace fp;

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "data";
  const int steps = argc > 2 ? std::atoi(argv[2]) : 12000;
  // The shard count is fixed so the same seed gives the same model on any core count.
  constexpr int kShards = 8, kBatch = 512, kProbe = 4000;
  const std::size_t n = layout().total;
  auto p = init_params<float>(1);
  std::vector<float> m(n), v(n);
  std::vector<std::vector<float>> g(kShards, std::vector<float>(n));
  std::vector<std::pair<int, int>> train, held;
  for (int a = 0; a < 1000; ++a)
    for (int b = 0; b < 1000; ++b) (in_training_set(a, b) ? train : held).push_back({a, b});
  std::mt19937 rng(2);
  std::vector<Example> probe, batch(kBatch);
  for (int i = 0; i < kProbe; ++i) {
    auto [a, b] = held[rng() % held.size()];
    probe.push_back(make_example(a, b));
  }
  std::printf("%zu parameters, %zu training pairs, %zu held out\n", n, train.size(), held.size());
  std::ofstream log(dir + "/training.json");
  log << "[";
  for (int s = 0; s <= steps; ++s) {
    const bool record = s % 250 == 0 || (s <= 600 && s % 10 == 0);
    if (record) {
      std::array<std::array<int, kAnswer + 1>, kShards> right{};
      std::array<double, kShards> loss{};
      std::vector<std::thread> ts;
      for (int w = 0; w < kShards; ++w)
        ts.emplace_back([&, w] {
          Cache<float> c;
          for (int i = w; i < kProbe; i += kShards) {
            loss[w] += loss_and_grad<float>(p.data(), probe[i], c, nullptr);
            bool ok = true;
            for (int o = 0; o < kAnswer; ++o) {
              const bool r = predict(c, o) == probe[i].target[o];
              right[w][o] += r;
              ok &= r;
            }
            right[w][kAnswer] += ok;
          }
        });
      for (auto& t : ts) t.join();
      std::array<double, kAnswer + 1> acc{};
      double total = 0;
      for (int w = 0; w < kShards; ++w) {
        total += loss[w] / kProbe;
        for (int o = 0; o <= kAnswer; ++o) acc[o] += double(right[w][o]) / kProbe;
      }
      char line[256];
      std::snprintf(line, sizeof line, "%s\n{\"step\":%d,\"loss\":%.5f,\"digits\":[%.4f,%.4f,%.4f,%.4f],\"all\":%.4f}",
                    s ? "," : "", s, total, acc[0], acc[1], acc[2], acc[3], acc[4]);
      log << line;
      if (s % 1000 == 0) std::printf("step %5d  held-out loss %.5f  whole sum right %.4f\n", s, total, acc[4]), std::fflush(stdout);
    }
    if (s == steps) break;

    for (auto& e : batch) {
      auto [a, b] = train[rng() % train.size()];
      e = make_example(a, b);
    }
    std::vector<std::thread> ts;
    for (int w = 0; w < kShards; ++w)
      ts.emplace_back([&, w] {
        Cache<float> c;
        std::fill(g[w].begin(), g[w].end(), 0.f);
        for (int i = w; i < kBatch; i += kShards) loss_and_grad(p.data(), batch[i], c, g[w].data());
      });
    for (auto& t : ts) t.join();

    const float warm = std::min(1.f, (s + 1) / 200.f);
    const float lr = 2e-3f * warm * (0.01f + 0.99f * 0.5f * (1 + std::cos(3.14159265f * s / steps)));
    const float c1 = 1 - std::pow(0.9f, s + 1), c2 = 1 - std::pow(0.99f, s + 1);
    for (std::size_t i = 0; i < n; ++i) {
      float d = 0;
      for (int w = 0; w < kShards; ++w) d += g[w][i];
      d /= kBatch;
      m[i] = 0.9f * m[i] + 0.1f * d;
      v[i] = 0.99f * v[i] + 0.01f * d * d;
      p[i] -= lr * (m[i] / c1 / (std::sqrt(v[i] / c2) + 1e-8f) + 0.01f * p[i]);
    }
  }
  log << "\n]\n";
  std::ofstream(dir + "/params.f32", std::ios::binary).write(reinterpret_cast<char*>(p.data()), n * sizeof(float));
}
