#include "pt_preference.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

using argo::pt::PairLoss;

struct Ref { double loss = 0, plus = 0, minus = 0, supervised = 0, preference = 0; };
struct Err { double abs = 0, rel = 0; };

double softplus(double x) { return x > 0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); }
double sigmoid(double x) { return x >= 0 ? 1 / (1 + std::exp(-x)) : std::exp(x) / (1 + std::exp(x)); }
double log1mexp(double u) { return u < -0.6931471805599453 ? std::log1p(-std::exp(u)) : std::log(-std::expm1(u)); }

// Independent oracle: DPO total-logp margin, ORPO/SimPO length-normalized mean logp.
Ref reference(const std::string& m, double pos, double neg, int np, int nn,
              double strength, double gamma, double rp, double rn) {
  Ref r;
  if (m == "dpo") {
    double z = -strength * ((pos - neg) - (rp - rn));
    r.loss = softplus(z);
    r.plus = -strength * sigmoid(z);
    r.minus = -r.plus;
    return r;
  }
  double up = pos / np, um = neg / nn;
  if (m == "simpo") {
    double z = gamma - strength * (up - um);
    r.loss = softplus(z);
    double g = sigmoid(z);
    r.plus = -strength * g / np;
    r.minus = strength * g / nn;
    return r;
  }
  // ORPO: o(u)=u-log(1-exp(u)); loss=-u+ + lambda*softplus(-(o+-o-)).
  double op = up - log1mexp(up), om = um - log1mexp(um), z = -(op - om);
  r.supervised = -up;
  r.preference = softplus(z);
  r.loss = r.supervised + strength * r.preference;
  double s = sigmoid(z), gp = 1 / (-std::expm1(up)), gm = 1 / (-std::expm1(um));
  r.plus = (-1 - strength * s * gp) / np;
  r.minus = strength * s * gm / nn;
  return r;
}

bool run(const char* name, const char* method, double pos, double neg, int np, int nn,
         double strength, Err& val, Err& fd, double gamma = 0, double rp = 0, double rn = 0) {
  std::string m(method);
  const PairLoss got = argo::pt::preference(m, pos, neg, np, nn, strength, gamma, rp, rn);
  const Ref want = reference(m, pos, neg, np, nn, strength, gamma, rp, rn);
  bool ok = true;
  auto chk = [&](double g, double w, double atol, double rtol, const char* field, Err& e) {
    double d = std::fabs(g - w), rel = d / std::max(std::fabs(w), 1e-300);
    if (!(d <= atol + rtol * std::fabs(w))) {
      std::printf("FAIL %s %s got=%.17g want=%.17g abs=%.3e rel=%.3e\n", name, field, g, w, d, rel);
      ok = false;
    }
    if (std::isfinite(d)) { e.abs = std::max(e.abs, d); e.rel = std::max(e.rel, rel); }
  };
  chk(got.loss, want.loss, 1e-10, 1e-9, "loss", val);
  chk(got.plus, want.plus, 1e-10, 1e-9, "plus", val);
  chk(got.minus, want.minus, 1e-10, 1e-9, "minus", val);
  if (m == "orpo") {
    chk(got.supervised, want.supervised, 1e-10, 1e-9, "supervised", val);
    chk(got.preference, want.preference, 1e-10, 1e-9, "preference", val);
  }
  double h = 1e-6 * std::max(1.0, std::max(std::fabs(pos), std::fabs(neg)));
  auto f = [&](double p, double n) { return reference(m, p, n, np, nn, strength, gamma, rp, rn).loss; };
  double fdp = (f(pos + h, neg) - f(pos - h, neg)) / (2 * h);
  double fdm = (f(pos, neg + h) - f(pos, neg - h)) / (2 * h);
  chk(got.plus, fdp, 2e-6, 2e-4, "fd:plus", fd);
  chk(got.minus, fdm, 2e-6, 2e-4, "fd:minus", fd);
  chk(want.plus, fdp, 2e-6, 2e-4, "fd:ref_plus", fd);
  chk(want.minus, fdm, 2e-6, 2e-4, "fd:ref_minus", fd);
  if (std::string(name) == "dpo_same_ref_log2")
    chk(got.loss, std::log(2.0), 1e-10, 1e-9, "exact_log2", val);
  if (std::string(name) == "orpo_equal_avg_unequal_len")
    chk(got.preference, std::log(2.0), 1e-10, 1e-9, "exact_pref_log2", val);
  if (std::string(name) == "simpo_equal_avg_unequal_len" || std::string(name) == "simpo_swap_pos_neg")
    chk(got.loss, softplus(gamma), 1e-10, 1e-9, "exact_simpo", val);
  return ok;
}

int main() {
  Err val, fd;
  bool ok = true;
  ok &= run("orpo_near_zero", "orpo", -1e-3, -2e-3, 1, 1, 0.1, val, fd);
  ok &= run("orpo_tiny_p_unequal_len", "orpo", -30, -50, 2, 4, 0.5, val, fd);
  ok &= run("orpo_equal_avg_unequal_len", "orpo", -4, -8, 1, 2, 0.1, val, fd);
  ok &= run("orpo_total_vs_avg", "orpo", -9, -4, 3, 1, 0.5, val, fd);
  ok &= run("orpo_swap_pos_neg", "orpo", -4, -9, 1, 3, 0.5, val, fd);
  ok &= run("dpo_same_ref_log2", "dpo", -7, -9, 2, 3, 0.1, val, fd, 0, -7, -9);
  ok &= run("dpo_diff_ref", "dpo", -7, -9, 2, 3, 0.1, val, fd, 0, -7.5, -10);
  ok &= run("dpo_swap_pos_neg_ref", "dpo", -9, -7, 3, 2, 0.1, val, fd, 0, -10, -7.5);
  ok &= run("simpo_equal_avg_unequal_len", "simpo", -4, -8, 1, 2, 2.0, val, fd, 0.5);
  ok &= run("simpo_swap_pos_neg", "simpo", -8, -4, 2, 1, 2.0, val, fd, 0.5);
  ok &= run("simpo_total_vs_avg", "simpo", -9, -4, 3, 1, 1.0, val, fd, 0.5);
  ok &= run("simpo_equal_len", "simpo", -6, -8, 2, 2, 1.5, val, fd, 0.25);
  std::printf("pt_preference_test: cases=12 value_max_abs=%.3e value_max_rel=%.3e fd_max_abs=%.3e fd_max_rel=%.3e %s\n",
              val.abs, val.rel, fd.abs, fd.rel, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
