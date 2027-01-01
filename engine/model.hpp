// A decoder-only transformer with a hand-written backward pass.
// Templated on the scalar type so the gradient check can run in double.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace fp {

constexpr int kVocab = 12;  // 0-9, '+', '='
constexpr int kPlus = 10, kEquals = 11;
constexpr int kDim = 64, kHeads = 4, kHeadDim = kDim / kHeads;
constexpr int kLayers = 2, kHidden = 256;
constexpr int kPrompt = 8;               // "abc+def="
constexpr int kAnswer = 4;               // sum digits, ones place first
constexpr int kSeq = kPrompt + kAnswer - 1;
constexpr int kFirstOut = kPrompt - 1;   // '=' predicts the ones digit

struct Tensor {
  const char* name;
  std::size_t offset;
  int rows, cols;
  std::size_t size() const { return std::size_t(rows) * cols; }
};

struct LayerLayout {
  Tensor norm1, wq, wk, wv, wo, norm2, w1, b1, w2;
};

struct Layout {
  Tensor tok, pos, normF, unembed;
  std::array<LayerLayout, kLayers> layer;
  std::vector<Tensor> all;
  std::size_t total = 0;

  Layout() {
    auto add = [&](const char* n, int r, int c) {
      Tensor t{n, total, r, c};
      total += t.size();
      all.push_back(t);
      return t;
    };
    tok = add("tok", kVocab, kDim);
    pos = add("pos", kSeq, kDim);
    for (auto& l : layer) {
      l.norm1 = add("norm1", 1, kDim);
      l.wq = add("wq", kDim, kDim);
      l.wk = add("wk", kDim, kDim);
      l.wv = add("wv", kDim, kDim);
      l.wo = add("wo", kDim, kDim);
      l.norm2 = add("norm2", 1, kDim);
      l.w1 = add("w1", kDim, kHidden);
      l.b1 = add("b1", 1, kHidden);
      l.w2 = add("w2", kHidden, kDim);
    }
    normF = add("normF", 1, kDim);
    unembed = add("unembed", kDim, kVocab);
  }
};

inline const Layout& layout() {
  static const Layout l;
  return l;
}

struct Example {
  std::array<int, kSeq> tokens;
  std::array<int, kAnswer> target;
};

inline Example make_example(int a, int b) {
  const int s = a + b;
  Example e{};
  e.target = {s % 10, s / 10 % 10, s / 100 % 10, s / 1000};
  e.tokens = {a / 100, a / 10 % 10, a % 10, kPlus, b / 100, b / 10 % 10, b % 10, kEquals,
              e.target[0], e.target[1], e.target[2]};
  return e;
}

template <class T> using Seq = std::array<T, kSeq * kDim>;

// out[t] = in[t] * W, W is m x n, row major.
template <class T>
void matmul(const T* in, const T* W, T* out, int m, int n) {
  std::fill(out, out + kSeq * n, T(0));
  for (int t = 0; t < kSeq; ++t)
    for (int i = 0; i < m; ++i) {
      const T x = in[t * m + i];
      if (x == T(0)) continue;
      const T* w = W + i * n;
      T* o = out + t * n;
      for (int j = 0; j < n; ++j) o[j] += x * w[j];
    }
}

// Adds to the weight gradient and overwrites the input gradient.
// A zero input is an inactive ReLU, whose gradient is zero too, so it is skipped.
template <class T>
void matmul_back(const T* in, const T* W, const T* dout, T* dW, T* din, int m, int n) {
  for (int t = 0; t < kSeq; ++t)
    for (int i = 0; i < m; ++i) {
      const T x = in[t * m + i];
      if (x == T(0)) {
        din[t * m + i] = 0;
        continue;
      }
      const T* w = W + i * n;
      const T* d = dout + t * n;
      T* g = dW + i * n;
      T acc = 0;
      for (int j = 0; j < n; ++j) {
        g[j] += x * d[j];
        acc += w[j] * d[j];
      }
      din[t * m + i] = acc;
    }
}

constexpr double kEps = 1e-5;

template <class T>
void rms_norm(const Seq<T>& x, const T* gain, Seq<T>& y, std::array<T, kSeq>& inv) {
  for (int t = 0; t < kSeq; ++t) {
    T ss = 0;
    for (int i = 0; i < kDim; ++i) ss += x[t * kDim + i] * x[t * kDim + i];
    inv[t] = T(1) / std::sqrt(ss / kDim + T(kEps));
    for (int i = 0; i < kDim; ++i) y[t * kDim + i] = x[t * kDim + i] * inv[t] * gain[i];
  }
}

// Adds the input gradient, because every norm reads from the residual stream.
template <class T>
void rms_norm_back(const Seq<T>& x, const T* gain, const std::array<T, kSeq>& inv,
                   const Seq<T>& dy, T* dgain, Seq<T>& dx) {
  for (int t = 0; t < kSeq; ++t) {
    T dot = 0;
    for (int i = 0; i < kDim; ++i) {
      const int k = t * kDim + i;
      dgain[i] += dy[k] * x[k] * inv[t];
      dot += dy[k] * gain[i] * x[k];
    }
    const T c = dot * inv[t] * inv[t] * inv[t] / kDim;
    for (int i = 0; i < kDim; ++i) {
      const int k = t * kDim + i;
      dx[k] += dy[k] * gain[i] * inv[t] - c * x[k];
    }
  }
}

template <class T>
struct LayerCache {
  Seq<T> x, n1, q, k, v, z, mid, n2;
  std::array<T, kSeq> inv1, inv2;
  std::array<T, kHeads * kSeq * kSeq> att;
  std::array<T, kSeq * kHidden> h;
};

template <class T>
struct Cache {
  std::array<LayerCache<T>, kLayers> layer;
  Seq<T> xf, nf;
  std::array<T, kSeq> invf;
  std::array<T, kSeq * kVocab> logits;
};

// Mean head output per layer, position and head. Used to switch a head off
// without pushing the network somewhere it has never been.
template <class T> using Means = std::array<Seq<T>, kLayers>;

template <class T>
void forward(const T* p, const std::array<int, kSeq>& tokens, Cache<T>& c,
             const Means<T>* means = nullptr, unsigned off = 0) {
  const Layout& L = layout();
  Seq<T> x;
  for (int t = 0; t < kSeq; ++t)
    for (int i = 0; i < kDim; ++i)
      x[t * kDim + i] = p[L.tok.offset + tokens[t] * kDim + i] + p[L.pos.offset + t * kDim + i];

  for (int l = 0; l < kLayers; ++l) {
    const auto& P = L.layer[l];
    auto& C = c.layer[l];
    C.x = x;
    rms_norm(x, p + P.norm1.offset, C.n1, C.inv1);
    matmul(C.n1.data(), p + P.wq.offset, C.q.data(), kDim, kDim);
    matmul(C.n1.data(), p + P.wk.offset, C.k.data(), kDim, kDim);
    matmul(C.n1.data(), p + P.wv.offset, C.v.data(), kDim, kDim);
    C.z.fill(T(0));
    C.att.fill(T(0));
    const T scale = T(1) / std::sqrt(T(kHeadDim));
    for (int h = 0; h < kHeads; ++h)
      for (int t = 0; t < kSeq; ++t) {
        T* a = &C.att[(h * kSeq + t) * kSeq];
        const T* q = &C.q[t * kDim + h * kHeadDim];
        T top = T(-1e30);
        for (int s = 0; s <= t; ++s) {
          const T* k = &C.k[s * kDim + h * kHeadDim];
          T dot = 0;
          for (int i = 0; i < kHeadDim; ++i) dot += q[i] * k[i];
          a[s] = dot * scale;
          top = std::max(top, a[s]);
        }
        T sum = 0;
        for (int s = 0; s <= t; ++s) sum += a[s] = std::exp(a[s] - top);
        T* z = &C.z[t * kDim + h * kHeadDim];
        for (int s = 0; s <= t; ++s) {
          a[s] /= sum;
          const T* v = &C.v[s * kDim + h * kHeadDim];
          for (int i = 0; i < kHeadDim; ++i) z[i] += a[s] * v[i];
        }
        if (means && (off >> (l * kHeads + h) & 1u))
          std::copy_n(&(*means)[l][t * kDim + h * kHeadDim], kHeadDim, z);
      }
    Seq<T> o;
    matmul(C.z.data(), p + P.wo.offset, o.data(), kDim, kDim);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += o[i];

    C.mid = x;
    rms_norm(x, p + P.norm2.offset, C.n2, C.inv2);
    matmul(C.n2.data(), p + P.w1.offset, C.h.data(), kDim, kHidden);
    for (int t = 0; t < kSeq; ++t)
      for (int i = 0; i < kHidden; ++i) {
        T& h = C.h[t * kHidden + i];
        h = std::max(T(0), h + p[P.b1.offset + i]);
      }
    matmul(C.h.data(), p + P.w2.offset, o.data(), kHidden, kDim);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] += o[i];
  }
  c.xf = x;
  rms_norm(x, p + L.normF.offset, c.nf, c.invf);
  matmul(c.nf.data(), p + L.unembed.offset, c.logits.data(), kDim, kVocab);
}

template <class T>
int predict(const Cache<T>& c, int out) {
  const T* l = &c.logits[(kFirstOut + out) * kVocab];
  return int(std::max_element(l, l + kVocab) - l);
}

// Cross entropy averaged over the four answer digits. Adds gradients into g.
template <class T>
T loss_and_grad(const T* p, const Example& e, Cache<T>& c, T* g) {
  const Layout& L = layout();
  forward(p, e.tokens, c);
  T loss = 0;
  std::array<T, kSeq * kVocab> dlog{};
  for (int o = 0; o < kAnswer; ++o) {
    const T* l = &c.logits[(kFirstOut + o) * kVocab];
    T* d = &dlog[(kFirstOut + o) * kVocab];
    const T top = *std::max_element(l, l + kVocab);
    T sum = 0;
    for (int i = 0; i < kVocab; ++i) sum += d[i] = std::exp(l[i] - top);
    loss -= (l[e.target[o]] - top - std::log(sum)) / kAnswer;
    for (int i = 0; i < kVocab; ++i) d[i] = (d[i] / sum - T(i == e.target[o])) / kAnswer;
  }
  if (!g) return loss;

  Seq<T> dx{}, dn;
  matmul_back(c.nf.data(), p + L.unembed.offset, dlog.data(), g + L.unembed.offset, dn.data(), kDim, kVocab);
  rms_norm_back(c.xf, p + L.normF.offset, c.invf, dn, g + L.normF.offset, dx);

  for (int l = kLayers - 1; l >= 0; --l) {
    const auto& P = L.layer[l];
    const auto& C = c.layer[l];
    std::array<T, kSeq * kHidden> dh;
    matmul_back(C.h.data(), p + P.w2.offset, dx.data(), g + P.w2.offset, dh.data(), kHidden, kDim);
    for (int t = 0; t < kSeq; ++t)
      for (int i = 0; i < kHidden; ++i) {
        T& d = dh[t * kHidden + i];
        if (C.h[t * kHidden + i] <= T(0)) d = 0;
        g[P.b1.offset + i] += d;
      }
    matmul_back(C.n2.data(), p + P.w1.offset, dh.data(), g + P.w1.offset, dn.data(), kDim, kHidden);
    rms_norm_back(C.mid, p + P.norm2.offset, C.inv2, dn, g + P.norm2.offset, dx);

    Seq<T> dz, dq{}, dk{}, dv{};
    matmul_back(C.z.data(), p + P.wo.offset, dx.data(), g + P.wo.offset, dz.data(), kDim, kDim);
    const T scale = T(1) / std::sqrt(T(kHeadDim));
    for (int h = 0; h < kHeads; ++h)
      for (int t = 0; t < kSeq; ++t) {
        const T* a = &C.att[(h * kSeq + t) * kSeq];
        const T* z = &dz[t * kDim + h * kHeadDim];
        std::array<T, kSeq> da{};
        T mean = 0;
        for (int s = 0; s <= t; ++s) {
          const T* v = &C.v[s * kDim + h * kHeadDim];
          T* gv = &dv[s * kDim + h * kHeadDim];
          for (int i = 0; i < kHeadDim; ++i) {
            da[s] += z[i] * v[i];
            gv[i] += a[s] * z[i];
          }
          mean += a[s] * da[s];
        }
        for (int s = 0; s <= t; ++s) {
          const T d = a[s] * (da[s] - mean) * scale;
          for (int i = 0; i < kHeadDim; ++i) {
            const int qi = t * kDim + h * kHeadDim + i, ki = s * kDim + h * kHeadDim + i;
            dq[qi] += d * C.k[ki];
            dk[ki] += d * C.q[qi];
          }
        }
      }
    Seq<T> dn1{};
    for (auto [W, d] : {std::tuple{P.wq, &dq}, std::tuple{P.wk, &dk}, std::tuple{P.wv, &dv}}) {
      matmul_back(C.n1.data(), p + W.offset, d->data(), g + W.offset, dn.data(), kDim, kDim);
      for (std::size_t i = 0; i < dn1.size(); ++i) dn1[i] += dn[i];
    }
    rms_norm_back(C.x, p + P.norm1.offset, C.inv1, dn1, g + P.norm1.offset, dx);
  }
  for (int t = 0; t < kSeq; ++t)
    for (int i = 0; i < kDim; ++i) {
      g[L.tok.offset + e.tokens[t] * kDim + i] += dx[t * kDim + i];
      g[L.pos.offset + t * kDim + i] += dx[t * kDim + i];
    }
  return loss;
}

template <class T>
std::vector<T> init_params(unsigned seed) {
  const Layout& L = layout();
  std::vector<T> p(L.total);
  std::mt19937 rng(seed);
  // Box-Muller, because std::normal_distribution differs between standard libraries.
  auto normal = [&] {
    const double u = (rng() + 1.0) / 4294967297.0, v = (rng() + 1.0) / 4294967297.0;
    return std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * v);
  };
  for (const auto& t : L.all) {
    const std::string n = t.name;
    if (n.rfind("norm", 0) == 0) std::fill_n(&p[t.offset], t.size(), T(1));
    else if (n != "b1") {
      double sd = n == "tok" || n == "pos" ? 0.5 : 1.0 / std::sqrt(double(t.rows));
      if (n == "wo" || n == "w2") sd *= 0.5;
      for (std::size_t i = 0; i < t.size(); ++i) p[t.offset + i] = T(normal() * sd);
    }
  }
  return p;
}

// One pair in ten is used for training. The other nine are never shown.
inline bool in_training_set(int a, int b) {
  unsigned h = unsigned(a * 1000 + b) * 2654435761u;
  h ^= h >> 15;
  h *= 2246822519u;
  h ^= h >> 13;
  return h % 10 == 0;
}

}  // namespace fp
