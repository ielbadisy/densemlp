// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
using namespace Rcpp;
using namespace arma;

// Task codes: 0 = regression (linear output, MSE), 1 = binary (sigmoid
// output, BCE), 2 = multiclass (softmax output, categorical CE), 3 =
// survival (linear risk score, batch-wise Breslow-tie Cox partial
// likelihood), 4 = count (exp output, Poisson log-likelihood). Tasks 0, 1,
// 2 and 4 share the same sigmoid/softmax +
// cross-entropy gradient simplification dZ_out = (yhat - y) / n, so the
// backward pass only branches on the output activation, not the loss; task
// 3 uses its own closed-form Cox gradient (see cox_loss_and_grad below)
// wherever that simplification is used.
//
// Hidden layers are Linear -> (optional BatchNorm) -> ReLU -> optional gate
// -> optional inverted dropout -> optional residual projection. An optional
// linear input projection maps the raw inputs to a lower/other dimension
// before the first hidden layer (no activation, no BN); an optional O(p)
// cross layer models input interactions before the MLP (the two are
// mutually exclusive). Optional EMA parameters are used for validation /
// final output. The output layer is plain Linear -> task activation, no BN.
// Two optional additive terms enter the output pre-activation (the linear
// predictor): a fixed per-row offset, and learned per-level group
// intercepts (one row of output_dim values per level of each grouping
// factor, zero-initialised, optionally ridge-penalised). Neither changes
// the dZ_out simplification, and a group intercept's gradient is the sum
// of dZ_out over the rows in that level.
// Training supports a held-out validation split and early stopping on
// validation loss, restoring all best-epoch parameters.
//
// Task 3 (survival) trains a single linear risk score eta = f(x) against a
// two-column (time, event) target using a batch-wise Breslow-tie Cox
// partial log-likelihood -- the same "risk set = current mini-batch"
// approximation used by DeepSurv/pycox, which turns Cox regression into an
// ordinary per-batch loss compatible with the rest of this file's masked-free
// Adam training loop, BN, and early stopping unchanged. For a batch sorted
// by descending time, with risk sets R_i = {j : t_j >= t_i} approximated by
// the sorted prefix:
//   L = -(1/E) * sum_{i: event_i=1} [eta_i - log sum_{j in R_i} exp(eta_j)]
// computed via a single cumulative sum (see cox_loss_and_grad), where E is
// the number of events in the batch. Its gradient has the same closed form
// as ordinary Cox regression and is O(n) per batch.

static const double BN_EPS = 1e-5;
static const double BN_DECAY = 0.9; // running = DECAY*running + (1-DECAY)*batch

static inline mat relu(const mat &z) { return arma::clamp(z, 0.0, arma::datum::inf); }
static inline mat relu_grad(const mat &z) { return arma::conv_to<mat>::from(z > 0.0); }
static inline mat sigmoid(const mat &z) { return 1.0 / (1.0 + arma::exp(-z)); }

static mat softmax_rows(const mat &z) {
  mat shifted = z.each_col() - arma::max(z, 1);
  mat e = arma::exp(shifted);
  vec row_sums = arma::sum(e, 1);
  return e.each_col() / row_sums;
}

struct MLPParams {
  std::vector<mat> W;              // n_layers = n_hidden + 1 (last is output)
  std::vector<vec> B;
  std::vector<vec> gamma, beta;          // n_hidden BN affine params
  std::vector<vec> running_mean, running_var; // n_hidden BN running stats
  std::vector<mat> residual_W;      // empty for identity/no skip, projection otherwise
  std::vector<vec> residual_B;
  std::vector<mat> gate_W;          // empty when gating is disabled
  std::vector<vec> gate_B;
  vec interaction_W;                // one efficient cross-feature layer
  vec interaction_B;
  mat proj_W;                      // linear input projection (empty when disabled)
  vec proj_B;
  std::vector<mat> group_W;         // per grouping factor: n_levels x output_dim intercepts
};

// Additive output terms for one set of rows: a fixed offset (n x
// output_dim, empty when unused) and one 0-based level code vector per
// grouping factor (code -1 = level unseen in training, contributes zero).
struct OutputTerms {
  mat offset;
  std::vector<ivec> codes;
};

static OutputTerms subset_terms(const OutputTerms &t, const uvec &idx) {
  OutputTerms out;
  if (!t.offset.is_empty()) out.offset = t.offset.rows(idx);
  for (size_t k = 0; k < t.codes.size(); ++k) out.codes.push_back(t.codes[k].elem(idx));
  return out;
}

static void add_output_terms(mat &zout, const MLPParams &p, const OutputTerms &t) {
  if (!t.offset.is_empty()) zout += t.offset;
  for (size_t k = 0; k < t.codes.size(); ++k) {
    const ivec &code = t.codes[k];
    for (uword i = 0; i < code.n_elem; ++i) {
      if (code[i] >= 0) zout.row(i) += p.group_W[k].row((uword)code[i]);
    }
  }
}

static mat output_activation(const mat &zout, int task) {
  if (task == 0 || task == 3) return zout; // regression / survival: linear risk score
  if (task == 1) return sigmoid(zout);
  if (task == 4) return arma::exp(arma::clamp(zout, -50.0, 20.0));
  return softmax_rows(zout);
}

static void deep_copy(MLPParams &dst, const MLPParams &src) { dst = src; }

static MLPParams init_params(const std::vector<uword> &sizes, unsigned int seed,
                             bool residual, bool gated, bool interaction,
                             uword proj_in, const std::vector<uword> &group_levels) {
  arma::arma_rng::set_seed(seed);
  MLPParams p;
  size_t n_layers = sizes.size() - 1;
  if (proj_in > 0) {
    double scale = std::sqrt(2.0 / static_cast<double>(proj_in));
    p.proj_W = arma::randn(proj_in, sizes[0]) * scale;
    p.proj_B = arma::zeros(sizes[0]);
  }
  for (size_t l = 0; l < n_layers; ++l) {
    double fan_in = static_cast<double>(sizes[l]);
    double scale = std::sqrt(2.0 / fan_in);
    // A linear model (no hidden layer) starts from the null model, as in a
    // GLM fit; random weights there only slow convergence.
    if (n_layers == 1) {
      p.W.push_back(arma::zeros(sizes[l], sizes[l + 1]));
    } else {
      p.W.push_back(arma::randn(sizes[l], sizes[l + 1]) * scale);
    }
    p.B.push_back(arma::zeros(sizes[l + 1]));
    if (l + 1 < n_layers) { // hidden layer -> has BN affine slots
      p.gamma.push_back(arma::ones(sizes[l + 1]));
      p.beta.push_back(arma::zeros(sizes[l + 1]));
      p.running_mean.push_back(arma::zeros(sizes[l + 1]));
      p.running_var.push_back(arma::ones(sizes[l + 1]));
      if (residual && sizes[l] != sizes[l + 1]) {
        p.residual_W.push_back(arma::randn(sizes[l], sizes[l + 1]) * scale);
        p.residual_B.push_back(arma::zeros(sizes[l + 1]));
      } else {
        p.residual_W.push_back(mat());
        p.residual_B.push_back(vec());
      }
      if (gated) {
        double gate_scale = std::sqrt(2.0 / static_cast<double>(sizes[l + 1]));
        p.gate_W.push_back(arma::randn(sizes[l + 1], sizes[l + 1]) * gate_scale);
        p.gate_B.push_back(arma::zeros(sizes[l + 1]));
      } else {
        p.gate_W.push_back(mat());
        p.gate_B.push_back(vec());
      }
    }
  }
  if (interaction) {
    p.interaction_W = arma::zeros(sizes[0]);
    p.interaction_B = arma::zeros(sizes[0]);
  }
  for (size_t k = 0; k < group_levels.size(); ++k) {
    p.group_W.push_back(arma::zeros(group_levels[k], sizes.back()));
  }
  return p;
}

// Caches populated by forward_train(), consumed by backward().
struct ForwardCache {
  std::vector<mat> A;          // A[0] = (projected) input, A[l+1] = layer l's output
  std::vector<mat> Z;          // pre-BN linear output, hidden layers only
  std::vector<mat> Zbn;        // post-BN pre-ReLU (== Z when BN off), hidden layers only
  std::vector<rowvec> batch_mean, batch_var; // hidden layers only (empty when BN off)
  std::vector<mat> Xhat;       // normalized pre-affine, hidden layers only (empty when BN off)
  std::vector<mat> H;          // post-ReLU, before optional gate/dropout
  std::vector<mat> Gate;       // sigmoid gate, empty when disabled
  std::vector<mat> DropMask;   // inverted-dropout mask, empty when disabled
  mat proj_input;              // raw input, before the linear projection
  mat raw_input;               // input to the MLP proper (post-projection), pre-interaction
  vec interaction_scale;       // raw_input * interaction_W
  vec bn_a;                    // normalized case weights for weighted BN (empty: unweighted)
};

static mat apply_projection(const MLPParams &p, const mat &X, bool use_proj) {
  if (!use_proj) return X;
  mat out = X * p.proj_W;
  out.each_row() += p.proj_B.t();
  return out;
}

static mat apply_interaction(const MLPParams &p, const mat &X, bool interaction) {
  if (!interaction) return X;
  vec scale = X * p.interaction_W;
  mat out = X.each_col() % scale;
  out += X;
  out.each_row() += p.interaction_B.t();
  return out;
}

static void forward_train(MLPParams &p, const mat &X, int task, bool residual,
                          bool gated, const vec &dropout, bool interaction,
                          bool batch_norm, bool use_proj, const OutputTerms &terms,
                          ForwardCache &c, const vec &bn_a) {
  size_t n_layers = p.W.size();
  size_t n_hidden = n_layers - 1;
  c.A.clear(); c.Z.clear(); c.Zbn.clear(); c.batch_mean.clear(); c.batch_var.clear(); c.Xhat.clear();
  c.H.clear(); c.Gate.clear(); c.DropMask.clear();
  c.bn_a = bn_a;
  c.proj_input = X;
  mat Xin = apply_projection(p, X, use_proj);
  c.raw_input = Xin;
  if (interaction) c.interaction_scale = Xin * p.interaction_W;
  c.A.push_back(apply_interaction(p, Xin, interaction));

  for (size_t l = 0; l < n_hidden; ++l) {
    mat z = c.A.back() * p.W[l];
    z.each_row() += p.B[l].t();
    mat zbn;
    if (batch_norm) {
      rowvec bmean, bvar;
      if (bn_a.is_empty()) {
        bmean = arma::mean(z, 0);
        bvar = arma::var(z, 1, 0); // population variance (divide by n)
      } else {
        // Case-weighted batch statistics: bn_a sums to one over the batch.
        bmean = bn_a.t() * z;
        bvar = bn_a.t() * arma::square(z.each_row() - bmean);
      }
      rowvec bstd = arma::sqrt(bvar + BN_EPS);
      mat xhat = z.each_row() - bmean;
      xhat.each_row() /= bstd;
      zbn = xhat.each_row() % p.gamma[l].t();
      zbn.each_row() += p.beta[l].t();

      p.running_mean[l] = BN_DECAY * p.running_mean[l] + (1 - BN_DECAY) * bmean.t();
      p.running_var[l] = BN_DECAY * p.running_var[l] + (1 - BN_DECAY) * bvar.t();

      c.batch_mean.push_back(bmean);
      c.batch_var.push_back(bvar);
      c.Xhat.push_back(xhat);
    } else {
      zbn = z;
      c.batch_mean.push_back(rowvec());
      c.batch_var.push_back(rowvec());
      c.Xhat.push_back(mat());
    }

    c.Z.push_back(z);
    c.Zbn.push_back(zbn);
    mat h = relu(zbn);
    mat out = h;
    mat gate;
    if (gated) {
      mat gate_z = h * p.gate_W[l];
      gate_z.each_row() += p.gate_B[l].t();
      gate = sigmoid(gate_z);
      out %= gate;
    }
    mat drop_mask;
    if (dropout[l] > 0.0) {
      drop_mask = arma::conv_to<mat>::from(arma::randu<mat>(size(out)) >= dropout[l]);
      drop_mask /= (1.0 - dropout[l]);
      out %= drop_mask;
    }
    c.H.push_back(h);
    c.Gate.push_back(gate);
    c.DropMask.push_back(drop_mask);
    if (residual) {
      if (p.residual_W[l].is_empty()) {
        out += c.A.back();
      } else {
        mat skip = c.A.back() * p.residual_W[l];
        skip.each_row() += p.residual_B[l].t();
        out += skip;
      }
    }
    c.A.push_back(out);
  }

  mat zout = c.A.back() * p.W[n_hidden];
  zout.each_row() += p.B[n_hidden].t();
  add_output_terms(zout, p, terms);
  c.A.push_back(output_activation(zout, task));
}

// Inference-mode forward: uses running mean/var instead of batch statistics,
// no caching, no running-stat updates. Used for validation loss and predict().
static mat forward_eval(const MLPParams &p, const mat &X, int task, bool residual,
                        bool gated, bool interaction, bool batch_norm, bool use_proj,
                        const OutputTerms &terms) {
  size_t n_layers = p.W.size();
  size_t n_hidden = n_layers - 1;
  mat a = apply_interaction(p, apply_projection(p, X, use_proj), interaction);
  for (size_t l = 0; l < n_hidden; ++l) {
    mat input = a;
    mat z = input * p.W[l];
    z.each_row() += p.B[l].t();
    mat zbn;
    if (batch_norm) {
      mat xhat = z.each_row() - p.running_mean[l].t();
      xhat.each_row() /= arma::sqrt(p.running_var[l].t() + BN_EPS);
      zbn = xhat.each_row() % p.gamma[l].t();
      zbn.each_row() += p.beta[l].t();
    } else {
      zbn = z;
    }
    a = relu(zbn);
    if (gated) {
      mat gate_z = a * p.gate_W[l];
      gate_z.each_row() += p.gate_B[l].t();
      a %= sigmoid(gate_z);
    }
    if (residual) {
      if (p.residual_W[l].is_empty()) {
        a += input;
      } else {
        mat skip = input * p.residual_W[l];
        skip.each_row() += p.residual_B[l].t();
        a += skip;
      }
    }
  }
  mat zout = a * p.W[n_hidden];
  zout.each_row() += p.B[n_hidden].t();
  add_output_terms(zout, p, terms);
  return output_activation(zout, task);
}

// Batch-wise Breslow-tie Cox negative partial log-likelihood and its
// gradient with respect to the linear risk score eta (see the file-header
// comment for the derivation). Risk sets are approximated by the
// time-sorted batch. `time`/`event` are the two Y columns for task 3.
// Writes the per-observation gradient into `grad_eta` (original order) and
// returns the scalar loss. If the batch has no events, the loss and
// gradient are both zero (Cox contributes nothing to learn from).
static double cox_loss_and_grad_weighted(const vec &eta, const vec &time, const vec &event,
                                        const vec &w, vec &grad_eta);

static double cox_loss_and_grad(const vec &eta, const vec &time, const vec &event, vec &grad_eta,
                                const vec &w = vec()) {
  if (!w.is_empty()) return cox_loss_and_grad_weighted(eta, time, event, w, grad_eta);
  uword n = eta.n_elem;
  uvec order = arma::sort_index(time, "descend");
  vec eta_s = eta(order);
  vec ev_s = event(order);
  double n_events = arma::accu(ev_s);
  grad_eta = arma::zeros(n);
  if (n_events < 1.0) return 0.0;

  double eta_max = eta_s.max();
  vec exp_eta = arma::exp(eta_s - eta_max); // shift for numerical stability
  vec cumsum_exp = arma::cumsum(exp_eta);
  vec log_risk = arma::log(cumsum_exp) + eta_max;

  double loss = -arma::accu(ev_s % (eta_s - log_risk)) / n_events;

  vec term = ev_s / cumsum_exp;
  vec rev_cumsum(n);
  double running = 0.0;
  for (int i = (int)n - 1; i >= 0; --i) {
    running += term[(uword)i];
    rev_cumsum[(uword)i] = running;
  }
  vec grad_s = (exp_eta % rev_cumsum - ev_s) / n_events;
  grad_eta(order) = grad_s;
  return loss;
}

// Case-weighted version (weighted Breslow partial likelihood): each event
// term is multiplied by its weight w_i, risk-set sums become
// sum_j w_j exp(eta_j), and the loss is normalized by the weighted event
// count. Zero-weight rows contribute nothing.
static double cox_loss_and_grad_weighted(const vec &eta, const vec &time, const vec &event,
                                        const vec &w, vec &grad_eta) {
  uword n = eta.n_elem;
  uvec order = arma::sort_index(time, "descend");
  vec eta_s = eta(order);
  vec w_s = w(order);
  vec ev_w = event(order) % w_s;
  double total = arma::accu(ev_w);
  grad_eta = arma::zeros(n);
  if (!(total > 0.0)) return 0.0;

  double eta_max = eta_s.max();
  vec r = w_s % arma::exp(eta_s - eta_max);
  vec cumsum_r = arma::cumsum(r);

  double loss = 0.0;
  vec term(n, fill::zeros);
  for (uword i = 0; i < n; ++i) {
    if (ev_w[i] > 0.0) {
      loss -= ev_w[i] * (eta_s[i] - (std::log(cumsum_r[i]) + eta_max));
      term[i] = ev_w[i] / cumsum_r[i];
    }
  }
  vec rev_cumsum(n);
  double running = 0.0;
  for (int i = (int)n - 1; i >= 0; --i) {
    running += term[(uword)i];
    rev_cumsum[(uword)i] = running;
  }
  vec grad_s = (r % rev_cumsum - ev_w) / total;
  grad_eta(order) = grad_s;
  return loss / total;
}

// Losses on a single risk score, selected by survival_loss:
//   2 rank   : sum w_i w_j log(1 + exp(d_ij)) / sum w_i w_j, d_ij = eta_j - eta_i
//   3 cindex : sum w_i w_j sigmoid(d_ij) / sum w_i w_j (smooth 1 - Harrell C)
//              both over comparable pairs: i has the event and time_i < time_j,
//              or time_i == time_j with j censored
//   4 aft    : censored log-logistic likelihood of z = y + eta, y the
//              standardized log time (so eta = minus the location, higher = riskier)
static double score_loss_and_grad(const vec &eta, const vec &time, const vec &event, vec &grad_eta,
                                  const vec &w, int loss_code) {
  uword n = eta.n_elem;
  grad_eta = arma::zeros(n);
  double loss = 0.0, total = 0.0;
  auto softplus = [](double d) { return std::max(d, 0.0) + std::log1p(std::exp(-std::fabs(d))); };
  for (uword i = 0; i < n; ++i) {
    double wi = w.is_empty() ? 1.0 : w[i];
    if (loss_code == 4) {
      double z = time[i] + eta[i], p = 1.0 / (1.0 + std::exp(-z));
      loss += wi * (event[i] == 1.0 ? 2.0 * softplus(z) - z : softplus(z));
      grad_eta[i] = wi * (event[i] == 1.0 ? 2.0 * p - 1.0 : p);
      total += wi;
      continue;
    }
    if (event[i] != 1.0) continue;
    for (uword j = 0; j < n; ++j) {
      if (!(time[i] < time[j] || (time[i] == time[j] && event[j] == 0.0))) continue;
      double a = w.is_empty() ? 1.0 : wi * w[j];
      double d = eta[j] - eta[i], p = 1.0 / (1.0 + std::exp(-d));
      double g = a * (loss_code == 2 ? p : p * (1.0 - p));
      loss += a * (loss_code == 2 ? softplus(d) : p);
      grad_eta[j] += g;
      grad_eta[i] -= g;
      total += a;
    }
  }
  if (!(total > 0.0)) return 0.0;
  grad_eta /= total;
  return loss / total;
}

// IPCW (Graf et al.) integrated Brier score and its gradient with respect
// to the K per-bin hazard logits Z, for a discrete-time survival head:
//   h_k = sigmoid(Z_k)            per-bin conditional hazard
//   S_k = prod_{j<=k} (1 - h_j)   survival probability at breaks[k]
// At each bin k, subjects split into three (mutually exclusive) groups:
//   - had the event at or before breaks[k]: contributes S_k^2 / Ghat(T_i)
//   - known alive past breaks[k] (T_i > breaks[k]): contributes
//     (1-S_k)^2 / Ghat(breaks[k])
//   - censored at or before breaks[k] with no event yet: excluded (Graf's
//     IPCW correction -- their status at breaks[k] is unknown)
// where Ghat is the Kaplan-Meier estimate of the *censoring* distribution
// (fixed, precomputed once on the training set in R -- it does not depend
// on the network's parameters). `Y` here is (time, event, ghat_at_time):
// ghat_at_time[i] = Ghat(T_i), needed only for observations with event=1.
// `ghat_grid[k]` = Ghat(breaks[k]). IBS = mean_k BS(breaks[k]) (equally
// weighted bins). The gradient is exact and closed-form: bin k's Brier
// term depends on S_k, which depends on every h_m for m <= k, so
//   dS_k/dZ_m = -S_k * h_m   (m <= k, 0 otherwise)
// and dLoss/dZ_m accumulates that contribution across every k >= m.
// `spherical` replaces the squared error by the spherical loss of SurvAcc,
// with r = sqrt(S^2 + (1-S)^2): 1 - (1-S)/r for an event, 1 - S/r for a
// survivor; their derivatives in S are the Brier ones divided by 2 r^3.
static double brier_loss_and_grad(const mat &Z, const mat &Y, const vec &breaks,
                                  const vec &ghat_grid, mat &grad_Z,
                                  const vec &cw = vec(), double denom = 0.0,
                                  bool spherical = false) {
  uword n = Z.n_rows, K = Z.n_cols;
  // Case weights multiply each row's IPCW term; `denom` replaces n (the
  // training loop passes the batch size with weights of mean one, the
  // validation loss passes the weight total).
  bool weighted = !cw.is_empty();
  double dn = weighted ? denom : (double)n;
  const double eps = 1e-8;
  mat H = sigmoid(Z);
  mat S(n, K);
  for (uword i = 0; i < n; ++i) {
    double s = 1.0;
    for (uword k = 0; k < K; ++k) {
      s *= (1.0 - H(i, k));
      S(i, k) = s;
    }
  }

  vec time = Y.col(0), event = Y.col(1), ghat_time = Y.col(2);
  grad_Z.zeros(n, K);
  double total_loss = 0.0;

  for (uword k = 0; k < K; ++k) {
    double bs_k = 0.0;
    vec A(n, fill::zeros); // dBS_k/dS_k per observation
    for (uword i = 0; i < n; ++i) {
      double Ski = S(i, k);
      double r = std::sqrt(Ski * Ski + (1.0 - Ski) * (1.0 - Ski));
      double slope = spherical ? 0.5 / (r * r * r) : 1.0;
      if (time(i) <= breaks(k) && event(i) == 1.0) {
        double w = 1.0 / std::max(ghat_time(i), eps);
        if (weighted) w *= cw(i);
        bs_k += w * (spherical ? 1.0 - (1.0 - Ski) / r : Ski * Ski);
        A(i) = 2.0 * w * Ski * slope;
      } else if (time(i) > breaks(k)) {
        double w = 1.0 / std::max(ghat_grid(k), eps);
        if (weighted) w *= cw(i);
        bs_k += w * (spherical ? 1.0 - Ski / r : (1.0 - Ski) * (1.0 - Ski));
        A(i) = -2.0 * w * (1.0 - Ski) * slope;
      }
    }
    total_loss += bs_k / dn;

    for (uword i = 0; i < n; ++i) {
      double contrib = A(i) * S(i, k) / (dn * (double)K);
      for (uword m = 0; m <= k; ++m) {
        grad_Z(i, m) += -H(i, m) * contrib;
      }
    }
  }
  return total_loss / (double)K;
}

// Mean loss for the non-survival tasks: MSE (0), Bernoulli cross-entropy
// (1), categorical cross-entropy (2), Poisson negative log-likelihood up to
// a constant (4). Task 1 also accepts proportions in [0, 1]. The binary case needs both terms of
// the Bernoulli log-likelihood; the categorical form alone would only
// score the positive class.
static double task_loss(const mat &yhat, const mat &Y, int task,
                        const vec &w = vec(), double denom = 0.0) {
  if (!w.is_empty()) {
    // Case-weighted: sum_i w_i * loss_i / denom.
    mat per;
    if (task == 0) {
      per = arma::square(yhat - Y);
    } else if (task == 4) {
      per = yhat - Y % arma::log(arma::clamp(yhat, 1e-12, arma::datum::inf));
    } else {
      mat clipped = arma::clamp(yhat, 1e-9, 1.0 - 1e-9);
      if (task == 1) {
        per = -(Y % arma::log(clipped) + (1.0 - Y) % arma::log(1.0 - clipped));
      } else {
        per = -(Y % arma::log(clipped));
      }
    }
    return arma::dot(w, arma::sum(per, 1)) / denom;
  }
  double n = (double)Y.n_rows;
  if (task == 0) return arma::accu(arma::square(yhat - Y)) / n;
  if (task == 4) {
    return arma::accu(yhat - Y % arma::log(arma::clamp(yhat, 1e-12, arma::datum::inf))) / n;
  }
  mat clipped = arma::clamp(yhat, 1e-9, 1.0 - 1e-9);
  if (task == 1) {
    return -arma::accu(Y % arma::log(clipped) + (1.0 - Y) % arma::log(1.0 - clipped)) / n;
  }
  return -arma::accu(Y % arma::log(clipped)) / n;
}

static double eval_prediction_loss(const mat &yhat, const mat &Y, int task,
                                   int survival_loss, const vec &breaks,
                                   const vec &ghat_grid, const vec &w) {
  double denom = w.is_empty() ? 0.0 : arma::accu(w);
  if (task == 3) {
    if (survival_loss == 1 || survival_loss == 5) {
      mat grad_unused;
      return brier_loss_and_grad(yhat, Y, breaks, ghat_grid, grad_unused, w, denom, survival_loss == 5);
    }
    vec grad_unused;
    if (survival_loss >= 2) return score_loss_and_grad(yhat.col(0), Y.col(0), Y.col(1), grad_unused, w, survival_loss);
    else return cox_loss_and_grad(yhat.col(0), Y.col(0), Y.col(1), grad_unused, w);
  }
  return task_loss(yhat, Y, task, w, denom);
}

// Backpropagates dZ_out = w * (yhat - Y)/n (w = case weights, one when
// unweighted) through the whole network, applying
// Adam updates to every parameter tensor (W, B, BN gamma/beta for hidden
// layers when BN is on, the residual/gate/interaction params, and the
// linear input projection) in place.
struct AdamState {
  std::vector<mat> mW, vW;
  std::vector<vec> mB, vB, mGamma, vGamma, mBeta, vBeta;
  std::vector<mat> mResidualW, vResidualW;
  std::vector<vec> mResidualB, vResidualB;
  std::vector<mat> mGateW, vGateW;
  std::vector<vec> mGateB, vGateB;
  vec mInteractionW, vInteractionW, mInteractionB, vInteractionB;
  mat mProjW, vProjW;
  vec mProjB, vProjB;
  std::vector<mat> mGroupW, vGroupW;
  int t = 0;
};

static AdamState init_adam(const MLPParams &p) {
  AdamState s;
  for (size_t l = 0; l < p.W.size(); ++l) {
    s.mW.push_back(arma::zeros(size(p.W[l])));
    s.vW.push_back(arma::zeros(size(p.W[l])));
    s.mB.push_back(arma::zeros(size(p.B[l])));
    s.vB.push_back(arma::zeros(size(p.B[l])));
  }
  for (size_t l = 0; l < p.gamma.size(); ++l) {
    s.mGamma.push_back(arma::zeros(size(p.gamma[l])));
    s.vGamma.push_back(arma::zeros(size(p.gamma[l])));
    s.mBeta.push_back(arma::zeros(size(p.beta[l])));
    s.vBeta.push_back(arma::zeros(size(p.beta[l])));
    s.mResidualW.push_back(arma::zeros(size(p.residual_W[l])));
    s.vResidualW.push_back(arma::zeros(size(p.residual_W[l])));
    s.mResidualB.push_back(arma::zeros(size(p.residual_B[l])));
    s.vResidualB.push_back(arma::zeros(size(p.residual_B[l])));
    s.mGateW.push_back(arma::zeros(size(p.gate_W[l])));
    s.vGateW.push_back(arma::zeros(size(p.gate_W[l])));
    s.mGateB.push_back(arma::zeros(size(p.gate_B[l])));
    s.vGateB.push_back(arma::zeros(size(p.gate_B[l])));
  }
  s.mInteractionW = arma::zeros(size(p.interaction_W));
  s.vInteractionW = arma::zeros(size(p.interaction_W));
  s.mInteractionB = arma::zeros(size(p.interaction_B));
  s.vInteractionB = arma::zeros(size(p.interaction_B));
  s.mProjW = arma::zeros(size(p.proj_W));
  s.vProjW = arma::zeros(size(p.proj_W));
  s.mProjB = arma::zeros(size(p.proj_B));
  s.vProjB = arma::zeros(size(p.proj_B));
  for (size_t k = 0; k < p.group_W.size(); ++k) {
    s.mGroupW.push_back(arma::zeros(size(p.group_W[k])));
    s.vGroupW.push_back(arma::zeros(size(p.group_W[k])));
  }
  return s;
}

static void adam_step(mat &param, mat &m, mat &v, const mat &grad, double lr, double bc1, double bc2) {
  const double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
  m = beta1 * m + (1 - beta1) * grad;
  v = beta2 * v + (1 - beta2) * arma::square(grad);
  mat mhat = m / bc1, vhat = v / bc2;
  param -= lr * mhat / (arma::sqrt(vhat) + eps);
}
static void adam_step(vec &param, vec &m, vec &v, const vec &grad, double lr, double bc1, double bc2) {
  const double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
  m = beta1 * m + (1 - beta1) * grad;
  v = beta2 * v + (1 - beta2) * arma::square(grad);
  vec mhat = m / bc1, vhat = v / bc2;
  param -= lr * mhat / (arma::sqrt(vhat) + eps);
}

static void backward_and_update(MLPParams &p, AdamState &s, const ForwardCache &c,
                                 const mat &Y, double lr, int task, bool residual, bool gated,
                                 const vec &dropout, bool interaction, bool batch_norm,
                                 bool use_proj, int survival_loss,
                                 const vec &breaks, const vec &ghat_grid,
                                 const OutputTerms &terms, const vec &group_penalty,
                                 const vec &wb, double weight_decay = 0.0,
                                 std::vector<mat> *grad_capture = nullptr, int head_step = 0, mat *input_gradient = nullptr) {
  size_t n_hidden = p.gamma.size();
  double nb = (double)c.A[0].n_rows;

  s.t++;
  double bc1 = 1.0 - std::pow(0.9, s.t);
  double bc2 = 1.0 - std::pow(0.999, s.t);

  mat dZ;
  if (task == 3 && (survival_loss == 1 || survival_loss == 5)) {
    brier_loss_and_grad(c.A.back(), Y, breaks, ghat_grid, dZ, wb, nb, survival_loss == 5);
  } else if (task == 3) {
    vec grad_eta;
    if (survival_loss >= 2) score_loss_and_grad(c.A.back().col(0), Y.col(0), Y.col(1), grad_eta, wb, survival_loss);
    else cox_loss_and_grad(c.A.back().col(0), Y.col(0), Y.col(1), grad_eta, wb);
    dZ = grad_eta;
  } else {
    dZ = (c.A.back() - Y) / nb; // output layer gradient (shared simplification)
    if (!wb.is_empty()) dZ.each_col() %= wb; // case weights (mean one over training rows)
  }

  // Group intercepts: sum dZ_out over each level's rows, plus the gradient
  // of group_penalty[k] * mean(group_W^2).
  for (size_t k = 0; k < terms.codes.size(); ++k) {
    mat dG = arma::zeros(size(p.group_W[k]));
    const ivec &code = terms.codes[k];
    for (uword i = 0; i < code.n_elem; ++i) {
      if (code[i] >= 0) dG.row((uword)code[i]) += dZ.row(i);
    }
    if (group_penalty[k] > 0.0) {
      dG += (2.0 * group_penalty[k] / (double)p.group_W[k].n_elem) * p.group_W[k];
    }
    adam_step(p.group_W[k], s.mGroupW[k], s.vGroupW[k], dG, lr, bc1, bc2);
  }

  // Output layer (index n_hidden in W/B, no BN).
  {
    size_t l = n_hidden;
    mat dW = c.A[l].t() * dZ;
    vec dB = arma::sum(dZ, 0).t();
    mat dA_prev = dZ * p.W[l].t();
    if (weight_decay > 0.0) dW += weight_decay * p.W[l];
    if (grad_capture) (*grad_capture)[l] = dW;
    double head_bc1 = head_step > 0 ? 1.0 - std::pow(0.9, head_step) : bc1;
    double head_bc2 = head_step > 0 ? 1.0 - std::pow(0.999, head_step) : bc2;
    adam_step(p.W[l], s.mW[l], s.vW[l], dW, lr, head_bc1, head_bc2);
    adam_step(p.B[l], s.mB[l], s.vB[l], dB, lr, head_bc1, head_bc2);
    dZ = dA_prev; // becomes dA for the last hidden layer's output (pre-ReLU-grad)
  }

  for (int li = (int)n_hidden - 1; li >= 0; --li) {
    size_t l = (size_t)li;
    mat dA = dZ; // gradient wrt the block output
    mat dMain = dA;
    if (dropout[l] > 0.0) dMain %= c.DropMask[l];

    mat dGateW;
    vec dGateB;
    mat dH;
    if (gated) {
      mat dGateZ = dMain % c.H[l] % c.Gate[l] % (1.0 - c.Gate[l]);
      dGateW = c.H[l].t() * dGateZ;
      if (weight_decay > 0.0) dGateW += weight_decay * p.gate_W[l];
      dGateB = arma::sum(dGateZ, 0).t();
      dH = dMain % c.Gate[l] + dGateZ * p.gate_W[l].t();
    } else {
      dH = dMain;
    }
    mat dZbn = dH % relu_grad(c.Zbn[l]);

    vec dgamma, dbeta;
    mat dZlin;
    if (batch_norm) {
      dgamma = arma::sum(dZbn % c.Xhat[l], 0).t();
      dbeta = arma::sum(dZbn, 0).t();

      mat dxhat = dZbn.each_row() % p.gamma[l].t();
      rowvec std_l = arma::sqrt(c.batch_var[l] + BN_EPS);
      mat centered = c.Z[l].each_row() - c.batch_mean[l];

      rowvec inv_var_pow = arma::pow(c.batch_var[l] + BN_EPS, -1.5);
      rowvec dvar = (arma::sum(dxhat % centered, 0) * (-0.5)) % inv_var_pow;
      if (c.bn_a.is_empty()) {
        rowvec mean_neg2centered = arma::mean(centered, 0) * (-2.0);
        rowvec dmean = arma::sum(dxhat.each_row() / (-std_l), 0) + (dvar % mean_neg2centered);

        dZlin = dxhat.each_row() / std_l;
        dZlin += centered.each_row() % (2.0 / nb * dvar);
        dZlin.each_row() += dmean / nb;
      } else {
        // Weighted BN: mean = sum_i a_i z_i, var = sum_i a_i (z_i - mean)^2,
        // so the 1/nb factors of the unweighted case become a_i.
        rowvec mean_neg2centered = (c.bn_a.t() * centered) * (-2.0);
        rowvec dmean = arma::sum(dxhat.each_row() / (-std_l), 0) + (dvar % mean_neg2centered);
        mat dvar_term = centered.each_row() % (2.0 * dvar);
        dvar_term.each_col() %= c.bn_a;
        dZlin = dxhat.each_row() / std_l;
        dZlin += dvar_term;
        dZlin += c.bn_a * dmean;
      }
    } else {
      dZlin = dZbn;
    }

    mat dW = c.A[l].t() * dZlin;
    vec dB = arma::sum(dZlin, 0).t();
    mat dA_prev = dZlin * p.W[l].t();
    if (weight_decay > 0.0) dW += weight_decay * p.W[l];
    if (grad_capture) (*grad_capture)[l] = dW;

    mat dResidualW;
    vec dResidualB;
    if (residual) {
      if (p.residual_W[l].is_empty()) {
        dA_prev += dA;
      } else {
        dResidualW = c.A[l].t() * dA;
        if (weight_decay > 0.0) dResidualW += weight_decay * p.residual_W[l];
        dResidualB = arma::sum(dA, 0).t();
        dA_prev += dA * p.residual_W[l].t();
      }
    }

    adam_step(p.W[l], s.mW[l], s.vW[l], dW, lr, bc1, bc2);
    adam_step(p.B[l], s.mB[l], s.vB[l], dB, lr, bc1, bc2);
    if (batch_norm) {
      adam_step(p.gamma[l], s.mGamma[l], s.vGamma[l], dgamma, lr, bc1, bc2);
      adam_step(p.beta[l], s.mBeta[l], s.vBeta[l], dbeta, lr, bc1, bc2);
    }
    if (residual && !p.residual_W[l].is_empty()) {
      adam_step(p.residual_W[l], s.mResidualW[l], s.vResidualW[l], dResidualW, lr, bc1, bc2);
      adam_step(p.residual_B[l], s.mResidualB[l], s.vResidualB[l], dResidualB, lr, bc1, bc2);
    }
    if (gated) {
      adam_step(p.gate_W[l], s.mGateW[l], s.vGateW[l], dGateW, lr, bc1, bc2);
      adam_step(p.gate_B[l], s.mGateB[l], s.vGateB[l], dGateB, lr, bc1, bc2);
    }

    dZ = dA_prev;
  }

  if (input_gradient) {
    if (use_proj) *input_gradient = dZ * p.proj_W.t();
    else if (interaction) {
      *input_gradient = dZ;
      input_gradient->each_col() %= 1.0 + c.raw_input * p.interaction_W;
      *input_gradient += arma::sum(dZ % c.raw_input, 1) * p.interaction_W.t();
    } else *input_gradient = dZ;
  }

  if (interaction) {
    vec interaction_sum = arma::sum(dZ % c.raw_input, 1);
    vec dInteractionW = c.raw_input.t() * interaction_sum;
    vec dInteractionB = arma::sum(dZ, 0).t();
    adam_step(p.interaction_W, s.mInteractionW, s.vInteractionW,
              dInteractionW, lr, bc1, bc2);
    adam_step(p.interaction_B, s.mInteractionB, s.vInteractionB,
              dInteractionB, lr, bc1, bc2);
  }

  if (use_proj) {
    // `interaction` is disabled whenever `use_proj` is on (enforced in R),
    // so after the hidden loop dZ is exactly the gradient wrt the projected
    // input Xin = proj_input * proj_W + proj_B.
    mat dProjW = c.proj_input.t() * dZ;
    if (weight_decay > 0.0) dProjW += weight_decay * p.proj_W;
    vec dProjB = arma::sum(dZ, 0).t();
    adam_step(p.proj_W, s.mProjW, s.vProjW, dProjW, lr, bc1, bc2);
    adam_step(p.proj_B, s.mProjB, s.vProjB, dProjB, lr, bc1, bc2);
  }
}

static void ema_update_mat(mat &target, const mat &source, double decay) {
  if (!target.is_empty()) target = decay * target + (1.0 - decay) * source;
}

static void ema_update_vec(vec &target, const vec &source, double decay) {
  if (!target.is_empty()) target = decay * target + (1.0 - decay) * source;
}

static void update_ema(MLPParams &ema, const MLPParams &p, double decay) {
  for (size_t l = 0; l < p.W.size(); ++l) {
    ema_update_mat(ema.W[l], p.W[l], decay);
    ema_update_vec(ema.B[l], p.B[l], decay);
  }
  for (size_t l = 0; l < p.gamma.size(); ++l) {
    ema_update_vec(ema.gamma[l], p.gamma[l], decay);
    ema_update_vec(ema.beta[l], p.beta[l], decay);
    ema_update_vec(ema.running_mean[l], p.running_mean[l], decay);
    ema_update_vec(ema.running_var[l], p.running_var[l], decay);
    ema_update_mat(ema.residual_W[l], p.residual_W[l], decay);
    ema_update_vec(ema.residual_B[l], p.residual_B[l], decay);
    ema_update_mat(ema.gate_W[l], p.gate_W[l], decay);
    ema_update_vec(ema.gate_B[l], p.gate_B[l], decay);
  }
  ema_update_vec(ema.interaction_W, p.interaction_W, decay);
  ema_update_vec(ema.interaction_B, p.interaction_B, decay);
  ema_update_mat(ema.proj_W, p.proj_W, decay);
  ema_update_vec(ema.proj_B, p.proj_B, decay);
  for (size_t k = 0; k < p.group_W.size(); ++k) ema_update_mat(ema.group_W[k], p.group_W[k], decay);
}

static List params_to_list(const MLPParams &p) {
  List group_list(p.group_W.size());
  for (size_t k = 0; k < p.group_W.size(); ++k) group_list[k] = p.group_W[k];
  List weights(p.W.size()), biases(p.B.size()), gamma(p.gamma.size()), beta(p.beta.size()),
       running_mean(p.running_mean.size()), running_var(p.running_var.size()),
       residual_weights(p.residual_W.size()), residual_biases(p.residual_B.size()),
       gate_weights(p.gate_W.size()), gate_biases(p.gate_B.size());
  for (size_t l = 0; l < p.W.size(); ++l) { weights[l] = p.W[l]; biases[l] = p.B[l]; }
  for (size_t l = 0; l < p.gamma.size(); ++l) {
    gamma[l] = p.gamma[l]; beta[l] = p.beta[l];
    running_mean[l] = p.running_mean[l]; running_var[l] = p.running_var[l];
    residual_weights[l] = p.residual_W[l]; residual_biases[l] = p.residual_B[l];
    gate_weights[l] = p.gate_W[l]; gate_biases[l] = p.gate_B[l];
  }
  return List::create(
    Named("weights") = weights, Named("biases") = biases,
    Named("gamma") = gamma, Named("beta") = beta,
    Named("running_mean") = running_mean, Named("running_var") = running_var,
    Named("residual_weights") = residual_weights, Named("residual_biases") = residual_biases,
    Named("gate_weights") = gate_weights, Named("gate_biases") = gate_biases,
    Named("interaction_weights") = p.interaction_W,
    Named("interaction_biases") = p.interaction_B,
    Named("proj_weights") = p.proj_W,
    Named("proj_biases") = p.proj_B,
    Named("group_weights") = group_list
  );
}

static double epoch_learning_rate(double lr, int epoch, int epochs,
                                  const std::string &schedule) {
  if (schedule == "cosine") {
    return lr * 0.5 * (1.0 + std::cos(arma::datum::pi * epoch / std::max(2, epochs)));
  }
  if (schedule == "step") {
    int step_size = std::max(5, epochs / 3);
    return lr * std::pow(0.5, epoch / step_size);
  }
  return lr;
}

// [[Rcpp::export]]
Rcpp::IntegerVector densemlp_validation_rows(int n, double fraction) {
  uvec rows = arma::conv_to<uvec>::from(arma::shuffle(arma::regspace(0, n - 1)));
  int count = std::max(1, static_cast<int>(std::floor(n * fraction)));
  Rcpp::IntegerVector out(count);
  for (int i = 0; i < count; ++i) out[i] = rows[i] + 1;
  return out;
}

// [[Rcpp::export]]
List densemlp_train_cpp(const arma::mat &X, const arma::mat &Y,
                        Rcpp::IntegerVector hidden_units, int task, int output_dim,
                        int epochs, int batch_size, double lr,
                        double validation, bool early_stopping,
                        int patience, double min_delta, int min_epochs,
                        bool residual, bool gated, Rcpp::NumericVector dropout,
                        bool interaction, bool batch_norm, int input_projection,
                        double ema_decay, std::string lr_schedule,
                        unsigned int seed, bool verbose,
                        int survival_loss, Rcpp::NumericVector breaks_in, Rcpp::NumericVector ghat_grid_in,
                        const arma::mat &offset, Rcpp::List group_codes,
                        Rcpp::IntegerVector group_levels, arma::vec group_penalty,
                        Rcpp::IntegerVector valid_rows,
                        const arma::vec &case_weights, double weight_decay, int shared_members = 1) {
  vec breaks = as<vec>(breaks_in);
  vec ghat_grid = as<vec>(ghat_grid_in);
  bool use_proj = input_projection > 0;
  uword n = X.n_rows, p_in = X.n_cols, p_out = (uword)output_dim;
  uword net_in = use_proj ? (uword)input_projection : p_in;
  std::vector<uword> sizes;
  sizes.push_back(net_in);
  for (int i = 0; i < hidden_units.size(); ++i) sizes.push_back((uword)hidden_units[i]);
  sizes.push_back(p_out);

  vec dropout_vec = as<vec>(dropout);
  std::vector<uword> n_levels;
  OutputTerms terms;
  terms.offset = offset;
  for (int k = 0; k < group_codes.size(); ++k) {
    terms.codes.push_back(as<ivec>(group_codes[k]));
    n_levels.push_back((uword)group_levels[k]);
  }
  MLPParams params = init_params(sizes, seed, residual, gated, interaction,
                                 use_proj ? p_in : (uword)0, n_levels);
  MLPParams ema_params = params;
  AdamState adam = init_adam(params);
  cube heads(params.W.back().n_rows, p_out, shared_members);
  mat biases(p_out, shared_members, arma::fill::zeros);
  mat modulation(p_in, shared_members, arma::fill::ones);
  cube head_m = heads, head_v = heads;
  head_m.zeros(); head_v.zeros();
  mat bias_m = biases, bias_v = biases;
  for (int m = 0; m < shared_members; ++m) {
    heads.slice(m) = m == 0 ? params.W.back() : arma::randn<mat>(arma::size(params.W.back())) / std::sqrt(double(heads.n_rows));
    if (m > 0) modulation.col(m) += 0.25 * arma::randn<vec>(p_in);
  }
  cube ema_heads = heads, best_heads = heads;
  mat ema_biases = biases, best_biases = biases;
  mat ema_modulation = modulation, best_modulation = modulation;
  mat mod_m(p_in, shared_members, arma::fill::zeros), mod_v = mod_m;

  arma::arma_rng::set_seed(seed + 1u);

  uword valid_n = 0;
  uvec train_idx, valid_idx;
  bool has_validation = validation > 0.0 || valid_rows.size() > 0;
  if (valid_rows.size() > 0) {
    // Caller-supplied held-out rows (1-based), e.g. a grouped split.
    valid_idx = arma::conv_to<uvec>::from(as<ivec>(valid_rows) - 1);
    std::vector<bool> is_valid(n, false);
    for (uword i = 0; i < valid_idx.n_elem; ++i) is_valid[valid_idx[i]] = true;
    std::vector<uword> keep;
    for (uword i = 0; i < n; ++i) if (!is_valid[i]) keep.push_back(i);
    train_idx = arma::conv_to<uvec>::from(keep);
  } else if (has_validation) {
    valid_n = std::max((uword)1, (uword)std::floor((double)n * validation));
    if (valid_n >= n) valid_n = std::max((uword)1, n - 1);
    uvec perm0 = arma::conv_to<uvec>::from(arma::shuffle(arma::regspace(0, n - 1)));
    valid_idx = perm0.subvec(0, valid_n - 1);
    train_idx = perm0.subvec(valid_n, n - 1);
  } else {
    train_idx = arma::conv_to<uvec>::from(arma::regspace(0, n - 1));
  }
  mat X_train = X.rows(train_idx), Y_train = Y.rows(train_idx);
  // Case weights (empty: unweighted). Training weights are rescaled to mean
  // one so the learning rate keeps its unweighted meaning; the validation
  // loss is a weighted mean.
  bool use_weights = !case_weights.is_empty();
  vec w_train, w_valid;
  if (use_weights) {
    w_train = case_weights(train_idx);
    double w_total = arma::accu(w_train);
    if (!(w_total > 0.0)) Rcpp::stop("The training rows all have zero weight.");
    w_train *= (double)train_idx.n_elem / w_total;
    if (has_validation) {
      w_valid = case_weights(valid_idx);
      if (!(arma::accu(w_valid) > 0.0)) Rcpp::stop("The validation rows all have zero weight.");
    }
  }
  OutputTerms terms_train = subset_terms(terms, train_idx);
  OutputTerms terms_valid = has_validation ? subset_terms(terms, valid_idx) : OutputTerms();
  uword n_train = X_train.n_rows;

  NumericVector train_history(epochs), valid_history(epochs), lr_history(epochs);
  double best_loss = arma::datum::inf;
  int best_epoch = 0, wait = 0;
  MLPParams best_params = params;
  bool have_best = false;
  int epochs_run = 0;

  for (int epoch = 0; epoch < epochs; ++epoch) {
    epochs_run = epoch + 1;
    double current_lr = epoch_learning_rate(lr, epoch, epochs, lr_schedule);
    lr_history[epoch] = current_lr;
    uvec perm = arma::conv_to<uvec>::from(arma::shuffle(arma::regspace(0, n_train - 1)));
    double epoch_loss = 0.0;
    uword n_batches = 0;

    for (uword start = 0; start < n_train; start += batch_size) {
      uword end = std::min(start + (uword)batch_size, n_train) - 1;
      uvec idx = perm.subvec(start, end);
      mat Xb = X_train.rows(idx);
      mat Yb = Y_train.rows(idx);
      OutputTerms terms_b = subset_terms(terms_train, idx);
      vec wb, bn_a;
      if (use_weights) {
        wb = w_train(idx);
        double wb_total = arma::accu(wb);
        if (batch_norm && wb_total > 0.0) bn_a = wb / wb_total;
      }
      double nb = (double)idx.n_elem;

      for (int m = 0; m < shared_members; ++m) {
        mat Xm = Xb;
        if (shared_members > 1) {
          Xm.each_row() %= modulation.col(m).t();
          params.W.back() = heads.slice(m); params.B.back() = biases.col(m);
          adam.mW.back() = head_m.slice(m); adam.vW.back() = head_v.slice(m);
          adam.mB.back() = bias_m.col(m); adam.vB.back() = bias_v.col(m);
        }
        ForwardCache cache;
        forward_train(params, Xm, task, residual, gated, dropout_vec, interaction,
                      batch_norm, use_proj, terms_b, cache, bn_a);
        mat yhat = cache.A.back();
        if (task == 3 && (survival_loss == 1 || survival_loss == 5)) {
          mat grad_unused;
          epoch_loss += brier_loss_and_grad(yhat, Yb, breaks, ghat_grid, grad_unused, wb, nb,
                                            survival_loss == 5);
        } else if (task == 3) {
          vec grad_unused;
          if (survival_loss >= 2) epoch_loss += score_loss_and_grad(yhat.col(0), Yb.col(0), Yb.col(1), grad_unused, wb, survival_loss);
          else epoch_loss += cox_loss_and_grad(yhat.col(0), Yb.col(0), Yb.col(1), grad_unused, wb);
        } else {
          epoch_loss += task_loss(yhat, Yb, task, wb, nb);
        }
        n_batches++;
        mat input_gradient;
        int head_step = shared_members > 1 ? adam.t / shared_members + 1 : 0;
        backward_and_update(params, adam, cache, Yb, current_lr, task, residual, gated,
                            dropout_vec, interaction, batch_norm, use_proj,
                            survival_loss, breaks, ghat_grid, terms_b, group_penalty, wb,
                            weight_decay, nullptr, head_step,
                            shared_members > 1 ? &input_gradient : nullptr);
        if (shared_members > 1) {
          vec scale = modulation.col(m), first = mod_m.col(m), second = mod_v.col(m);
          vec gradient = arma::sum(input_gradient % Xb, 0).t();
          adam_step(scale, first, second, gradient, current_lr,
                    1.0 - std::pow(0.9, head_step), 1.0 - std::pow(0.999, head_step));
          modulation.col(m) = scale; mod_m.col(m) = first; mod_v.col(m) = second;
          heads.slice(m) = params.W.back(); biases.col(m) = params.B.back();
          head_m.slice(m) = adam.mW.back(); head_v.slice(m) = adam.vW.back();
          bias_m.col(m) = adam.mB.back(); bias_v.col(m) = adam.vB.back();
          if (ema_decay > 0.0) {
            ema_modulation.col(m) = ema_decay * ema_modulation.col(m) +
              (1.0 - ema_decay) * modulation.col(m);
            ema_heads.slice(m) = ema_decay * ema_heads.slice(m) + (1.0 - ema_decay) * heads.slice(m);
            ema_biases.col(m) = ema_decay * ema_biases.col(m) + (1.0 - ema_decay) * biases.col(m);
          }
        }
        if (ema_decay > 0.0) update_ema(ema_params, params, ema_decay);
      }
    }

    train_history[epoch] = epoch_loss / (double)n_batches;

    if (has_validation) {
      const MLPParams &eval_params = ema_decay > 0.0 ? ema_params : params;
      mat Xv = X.rows(valid_idx);
      mat prediction;
      if (shared_members == 1) {
        prediction = forward_eval(eval_params, Xv, task, residual, gated, interaction,
                                  batch_norm, use_proj, terms_valid);
      } else {
        MLPParams member = eval_params;
        prediction.zeros(Xv.n_rows, p_out);
        for (int m = 0; m < shared_members; ++m) {
          mat Xm = Xv;
          Xm.each_row() %= (ema_decay > 0.0 ? ema_modulation : modulation).col(m).t();
          member.W.back() = (ema_decay > 0.0 ? ema_heads : heads).slice(m);
          member.B.back() = (ema_decay > 0.0 ? ema_biases : biases).col(m);
          prediction += forward_eval(member, Xm, task, residual, gated, interaction,
                                     batch_norm, use_proj, terms_valid);
        }
        prediction /= shared_members;
      }
      double vloss = eval_prediction_loss(prediction, Y.rows(valid_idx), task, survival_loss,
                                          breaks, ghat_grid, w_valid);
      valid_history[epoch] = vloss;
      if (vloss < best_loss - min_delta) {
        best_loss = vloss; best_epoch = epoch + 1; wait = 0;
        deep_copy(best_params, eval_params);
        if (shared_members > 1) {
          best_modulation = ema_decay > 0.0 ? ema_modulation : modulation;
          best_heads = ema_decay > 0.0 ? ema_heads : heads;
          best_biases = ema_decay > 0.0 ? ema_biases : biases;
        }
        have_best = true;
      } else {
        wait++;
      }
      if (verbose && (epoch % 10 == 0)) {
        Rcpp::Rcout << "epoch " << epoch << " train " << train_history[epoch]
                    << " valid " << vloss << std::endl;
      }
      if (early_stopping && (epoch + 1) >= min_epochs && wait >= patience) break;
    } else {
      valid_history[epoch] = NA_REAL;
      if (verbose && (epoch % 10 == 0)) {
        Rcpp::Rcout << "epoch " << epoch << " train " << train_history[epoch] << std::endl;
      }
    }
  }

  MLPParams &final_params = (has_validation && have_best) ? best_params :
    (ema_decay > 0.0 ? ema_params : params);

  List out = params_to_list(final_params);
  if (shared_members > 1) {
    out["shared_heads"] = have_best ? best_heads : (ema_decay > 0.0 ? ema_heads : heads);
    out["shared_biases"] = have_best ? best_biases : (ema_decay > 0.0 ? ema_biases : biases);
    out["shared_modulation"] = have_best ? best_modulation : (ema_decay > 0.0 ? ema_modulation : modulation);
  }
  out["train_history"] = train_history[Rcpp::Range(0, epochs_run - 1)];
  out["valid_history"] = valid_history[Rcpp::Range(0, epochs_run - 1)];
  out["lr_history"] = lr_history[Rcpp::Range(0, epochs_run - 1)];
  out["best_epoch"] = (has_validation && have_best) ? best_epoch : epochs_run;
  out["epochs_run"] = epochs_run;
  return out;
}

// [[Rcpp::export]]
arma::mat densemlp_predict_cpp(const arma::mat &X, List weights, List biases,
                               List gamma, List beta, List running_mean, List running_var,
                               List residual_weights, List residual_biases,
                               List gate_weights, List gate_biases,
                               arma::vec interaction_weights, arma::vec interaction_biases,
                               arma::mat proj_weights, arma::vec proj_biases,
                               int task, bool residual, bool gated, bool interaction,
                               bool batch_norm, int input_projection,
                               const arma::mat &offset, List group_weights, List group_codes) {
  MLPParams p;
  for (int l = 0; l < weights.size(); ++l) {
    p.W.push_back(as<mat>(weights[l]));
    p.B.push_back(as<vec>(biases[l]));
  }
  for (int l = 0; l < gamma.size(); ++l) {
    p.gamma.push_back(as<vec>(gamma[l]));
    p.beta.push_back(as<vec>(beta[l]));
    p.running_mean.push_back(as<vec>(running_mean[l]));
    p.running_var.push_back(as<vec>(running_var[l]));
    p.residual_W.push_back(as<mat>(residual_weights[l]));
    p.residual_B.push_back(as<vec>(residual_biases[l]));
    p.gate_W.push_back(as<mat>(gate_weights[l]));
    p.gate_B.push_back(as<vec>(gate_biases[l]));
  }
  p.interaction_W = interaction_weights;
  p.interaction_B = interaction_biases;
  p.proj_W = proj_weights;
  p.proj_B = proj_biases;
  OutputTerms terms;
  terms.offset = offset;
  for (int k = 0; k < group_weights.size(); ++k) {
    p.group_W.push_back(as<mat>(group_weights[k]));
    terms.codes.push_back(as<ivec>(group_codes[k]));
  }
  return forward_eval(p, X, task, residual, gated, interaction, batch_norm,
                      input_projection > 0, terms);
}

// Finite-difference check of the analytic weight gradient (testing only).
// Plain network (no BN, dropout, residual, gate, projection, interaction,
// offset or groups), full batch, tasks 0, 1, 2 and 4. The objective whose
// gradient backward_and_update() computes is
//   J(W) = c * loss(W) + (weight_decay / 2) * sum_l ||W_l||_F^2,
// with c = 1/2 for the mean squared error (its gradient is (yhat - y)/n)
// and c = 1 otherwise. Returns the analytic and central-difference
// gradients of every weight matrix, stacked into two vectors.
// [[Rcpp::export]]
List densemlp_gradcheck_cpp(const arma::mat &X, const arma::mat &Y,
                            Rcpp::IntegerVector hidden_units, int task,
                            double weight_decay, unsigned int seed, double eps) {
  std::vector<uword> sizes;
  sizes.push_back(X.n_cols);
  for (int i = 0; i < hidden_units.size(); ++i) sizes.push_back((uword)hidden_units[i]);
  sizes.push_back(Y.n_cols);
  std::vector<uword> no_levels;
  MLPParams p = init_params(sizes, seed, false, false, false, 0, no_levels);
  // Random (non-zero) weights also for the linear model, so the penalty term
  // contributes to the gradient.
  arma::arma_rng::set_seed(seed + 7u);
  for (size_t l = 0; l < p.W.size(); ++l) p.W[l] = arma::randn(size(p.W[l])) * 0.5;
  vec dropout_vec = arma::zeros(p.gamma.size());
  OutputTerms terms;
  vec group_penalty, wb, bn_a, breaks, ghat_grid;
  double c = task == 0 ? 0.5 : 1.0;

  auto objective = [&](const MLPParams &q) {
    mat yhat = forward_eval(q, X, task, false, false, false, false, false, terms);
    double pen = 0.0;
    for (size_t l = 0; l < q.W.size(); ++l) pen += arma::accu(arma::square(q.W[l]));
    return c * task_loss(yhat, Y, task) + 0.5 * weight_decay * pen;
  };

  MLPParams work = p;
  AdamState adam = init_adam(work);
  ForwardCache cache;
  forward_train(work, X, task, false, false, dropout_vec, false, false, false,
                terms, cache, bn_a);
  std::vector<mat> grads(p.W.size());
  backward_and_update(work, adam, cache, Y, 0.0, task, false, false, dropout_vec,
                      false, false, false, 0, breaks, ghat_grid, terms,
                      group_penalty, wb, weight_decay, &grads);

  std::vector<double> analytic, numeric;
  for (size_t l = 0; l < p.W.size(); ++l) {
    for (uword j = 0; j < p.W[l].n_elem; ++j) {
      MLPParams up = p, dn = p;
      up.W[l][j] += eps;
      dn.W[l][j] -= eps;
      numeric.push_back((objective(up) - objective(dn)) / (2.0 * eps));
      analytic.push_back(grads[l][j]);
    }
  }
  return List::create(Named("analytic") = wrap(analytic),
                      Named("numeric") = wrap(numeric));
}

// Survival loss and its gradient in the network output Z (testing only).
// [[Rcpp::export]]
List densemlp_survloss_cpp(const arma::mat &Z, const arma::mat &Y, const arma::vec &w, int survival_loss,
                           const arma::vec &breaks, const arma::vec &ghat_grid) {
  mat G;
  double loss;
  if (survival_loss == 1 || survival_loss == 5) {
    loss = brier_loss_and_grad(Z, Y, breaks, ghat_grid, G, w, arma::accu(w), survival_loss == 5);
  } else {
    vec g;
    if (survival_loss >= 2) loss = score_loss_and_grad(Z.col(0), Y.col(0), Y.col(1), g, w, survival_loss);
    else loss = cox_loss_and_grad(Z.col(0), Y.col(0), Y.col(1), g, w);
    G = g;
  }
  return List::create(Named("loss") = loss, Named("grad") = G);
}
