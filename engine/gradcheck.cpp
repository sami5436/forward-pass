// Compares every kind of hand-written gradient to a central finite difference.
#include <cstdio>
#include "model.hpp"

int main() {
  using namespace fp;
  auto p = init_params<double>(7);
  const Example e = make_example(587, 436);
  Cache<double> c;
  std::vector<double> g(p.size());
  loss_and_grad(p.data(), e, c, g.data());
  std::mt19937 rng(1);
  double worst = 0;
  int checked = 0;
  for (const auto& t : layout().all)
    for (int k = 0; k < 25; ++k) {
      const std::size_t i = t.offset + rng() % t.size();
      const double keep = p[i], h = 1e-5;
      p[i] = keep + h;
      const double up = loss_and_grad<double>(p.data(), e, c, nullptr);
      p[i] = keep - h;
      const double down = loss_and_grad<double>(p.data(), e, c, nullptr);
      p[i] = keep;
      const double num = (up - down) / (2 * h);
      const double err = std::abs(num - g[i]) / std::max(1e-4, std::abs(num) + std::abs(g[i]));
      if (err > 1e-4) std::printf("%s[%zu] numeric %.3e analytic %.3e\n", t.name, i - t.offset, num, g[i]);
      worst = std::max(worst, err);
      ++checked;
    }
  std::printf("%d gradients checked, worst relative error %.2e\n", checked, worst);
  return worst < 1e-4 ? 0 : 1;
}
