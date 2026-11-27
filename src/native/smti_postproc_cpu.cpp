// Fast C++17 diagonal-covariance Gaussian Mixture Model with BIC selection.
//
// Matches sklearn.mixture.GaussianMixture(covariance_type="diag",
// reg_covar=1e-4, n_init=3, max_iter=100, tol=1e-3) semantics while avoiding
// Python/scipy per-iteration overhead on N ~ 8,000, D in {2, 4}, K in 1..6.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace {

constexpr double kLog2Pi = 1.8378770664093453;

// Fast k-means++ seeding + a few Lloyd steps for initial component centers/vars.
void kmeans_init(
    const double* X,
    int64_t N,
    int32_t D,
    int32_t K,
    double reg_covar,
    std::mt19937_64& rng,
    std::vector<double>& weights,
    std::vector<double>& means,
    std::vector<double>& vars,
    std::vector<double>& min_dist2,
    std::vector<int32_t>& labels) {
    std::uniform_int_distribution<int64_t> unif_idx(0, N - 1);
    std::uniform_real_distribution<double> unif01(0.0, 1.0);

    // Pick first center uniformly at random.
    int64_t first = unif_idx(rng);
    for (int32_t d = 0; d < D; ++d) {
        means[d] = X[first * D + d];
    }

    std::fill(min_dist2.begin(), min_dist2.end(), std::numeric_limits<double>::infinity());

    // k-means++ remaining centers.
    for (int32_t k = 1; k < K; ++k) {
        const double* prev_c = means.data() + static_cast<size_t>(k - 1) * D;
        double sum_d2 = 0.0;
        for (int64_t i = 0; i < N; ++i) {
            const double* xi = X + i * D;
            double d2 = 0.0;
            for (int32_t d = 0; d < D; ++d) {
                const double diff = xi[d] - prev_c[d];
                d2 += diff * diff;
            }
            if (d2 < min_dist2[i]) min_dist2[i] = d2;
            sum_d2 += min_dist2[i];
        }

        int64_t chosen = unif_idx(rng);
        if (sum_d2 > 0.0 && std::isfinite(sum_d2)) {
            const double target = unif01(rng) * sum_d2;
            double acc = 0.0;
            chosen = N - 1;
            for (int64_t i = 0; i < N; ++i) {
                acc += min_dist2[i];
                if (acc >= target) {
                    chosen = i;
                    break;
                }
            }
        }
        double* ck = means.data() + static_cast<size_t>(k) * D;
        const double* xc = X + chosen * D;
        for (int32_t d = 0; d < D; ++d) ck[d] = xc[d];
    }

    // Run 8 quick Lloyd iterations to stabilize cluster assignments.
    std::vector<int64_t> counts(K, 0);
    std::vector<double> new_means(static_cast<size_t>(K) * D, 0.0);

    for (int iter = 0; iter < 8; ++iter) {
        std::fill(counts.begin(), counts.end(), 0);
        std::fill(new_means.begin(), new_means.end(), 0.0);
        bool changed = false;

        for (int64_t i = 0; i < N; ++i) {
            const double* xi = X + i * D;
            int32_t best_k = 0;
            double best_d2 = std::numeric_limits<double>::infinity();
            for (int32_t k = 0; k < K; ++k) {
                const double* ck = means.data() + static_cast<size_t>(k) * D;
                double d2 = 0.0;
                for (int32_t d = 0; d < D; ++d) {
                    const double diff = xi[d] - ck[d];
                    d2 += diff * diff;
                }
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_k = k;
                }
            }
            if (iter == 0 || labels[i] != best_k) {
                labels[i] = best_k;
                changed = true;
            }
            counts[best_k] += 1;
            double* nm = new_means.data() + static_cast<size_t>(best_k) * D;
            for (int32_t d = 0; d < D; ++d) nm[d] += xi[d];
        }

        for (int32_t k = 0; k < K; ++k) {
            if (counts[k] > 0) {
                const double inv_c = 1.0 / static_cast<double>(counts[k]);
                double* ck = means.data() + static_cast<size_t>(k) * D;
                const double* nm = new_means.data() + static_cast<size_t>(k) * D;
                for (int32_t d = 0; d < D; ++d) ck[d] = nm[d] * inv_c;
            }
        }
        if (!changed && iter > 0) break;
    }

    // Compute initial weights and diagonal variances from hard labels.
    std::fill(counts.begin(), counts.end(), 0);
    std::fill(vars.begin(), vars.end(), 0.0);
    for (int64_t i = 0; i < N; ++i) {
        const int32_t k = labels[i];
        counts[k] += 1;
        const double* xi = X + i * D;
        const double* ck = means.data() + static_cast<size_t>(k) * D;
        double* vk = vars.data() + static_cast<size_t>(k) * D;
        for (int32_t d = 0; d < D; ++d) {
            const double diff = xi[d] - ck[d];
            vk[d] += diff * diff;
        }
    }

    const double eps_n = 10.0 * std::numeric_limits<double>::epsilon();
    const double inv_N = 1.0 / static_cast<double>(N);
    for (int32_t k = 0; k < K; ++k) {
        const double nk = static_cast<double>(counts[k]) + eps_n;
        weights[k] = nk * inv_N;
        double* vk = vars.data() + static_cast<size_t>(k) * D;
        for (int32_t d = 0; d < D; ++d) {
            vk[d] = vk[d] / nk + reg_covar;
        }
    }
}

// Run one diagonal EM fit and return total log-likelihood sum_i log p(x_i).
double run_diag_em_single(
    const double* X,
    int64_t N,
    int32_t D,
    int32_t K,
    int32_t max_iter,
    double tol,
    double reg_covar,
    std::vector<double>& weights,
    std::vector<double>& means,
    std::vector<double>& vars,
    std::vector<double>& resp) {
    const double eps_n = 10.0 * std::numeric_limits<double>::epsilon();
    const double inv_N = 1.0 / static_cast<double>(N);

    std::vector<double> inv_var(static_cast<size_t>(K) * D);
    std::vector<double> const_term(K);
    std::vector<double> nk(K);
    std::vector<double> new_means(static_cast<size_t>(K) * D);
    std::vector<double> new_m2(static_cast<size_t>(K) * D);
    std::vector<double> row_lp(K);

    double prev_mean_ll = -std::numeric_limits<double>::infinity();
    double total_ll = -std::numeric_limits<double>::infinity();

    for (int32_t iter = 0; iter < max_iter; ++iter) {
        // Precompute per-component inverse variances and log normalizers.
        for (int32_t k = 0; k < K; ++k) {
            const double w = std::max(weights[k], 1e-300);
            double log_det = 0.0;
            for (int32_t d = 0; d < D; ++d) {
                const double v = std::max(vars[static_cast<size_t>(k) * D + d], reg_covar);
                inv_var[static_cast<size_t>(k) * D + d] = 1.0 / v;
                log_det += std::log(v);
            }
            const_term[k] = std::log(w) - 0.5 * (static_cast<double>(D) * kLog2Pi + log_det);
        }

        // E-step fused with M-step sufficient statistics accumulation (no huge N*K*D temps!).
        std::fill(nk.begin(), nk.end(), 0.0);
        std::fill(new_means.begin(), new_means.end(), 0.0);
        std::fill(new_m2.begin(), new_m2.end(), 0.0);
        total_ll = 0.0;

        for (int64_t i = 0; i < N; ++i) {
            const double* xi = X + i * D;
            double max_lp = -std::numeric_limits<double>::infinity();
            for (int32_t k = 0; k < K; ++k) {
                const double* mk = means.data() + static_cast<size_t>(k) * D;
                const double* ivk = inv_var.data() + static_cast<size_t>(k) * D;
                double q = 0.0;
                for (int32_t d = 0; d < D; ++d) {
                    const double diff = xi[d] - mk[d];
                    q += diff * diff * ivk[d];
                }
                const double lp = const_term[k] - 0.5 * q;
                row_lp[k] = lp;
                if (lp > max_lp) max_lp = lp;
            }

            double sum_e = 0.0;
            for (int32_t k = 0; k < K; ++k) {
                const double e = std::exp(row_lp[k] - max_lp);
                row_lp[k] = e;
                sum_e += e;
            }
            total_ll += max_lp + std::log(sum_e);

            const double inv_sum = 1.0 / sum_e;
            double* ri = resp.data() + i * K;
            for (int32_t k = 0; k < K; ++k) {
                const double r = row_lp[k] * inv_sum;
                ri[k] = r;
                nk[k] += r;
                double* nm = new_means.data() + static_cast<size_t>(k) * D;
                double* m2 = new_m2.data() + static_cast<size_t>(k) * D;
                for (int32_t d = 0; d < D; ++d) {
                    const double xid = xi[d];
                    nm[d] += r * xid;
                    m2[d] += r * xid * xid;
                }
            }
        }

        // M-step update.
        for (int32_t k = 0; k < K; ++k) {
            const double nkk = nk[k] + eps_n;
            const double inv_nk = 1.0 / nkk;
            weights[k] = nkk * inv_N;
            double* mk = means.data() + static_cast<size_t>(k) * D;
            double* vk = vars.data() + static_cast<size_t>(k) * D;
            const double* nm = new_means.data() + static_cast<size_t>(k) * D;
            const double* m2 = new_m2.data() + static_cast<size_t>(k) * D;
            for (int32_t d = 0; d < D; ++d) {
                const double mu = nm[d] * inv_nk;
                mk[d] = mu;
                double v = m2[d] * inv_nk - mu * mu;
                if (v < 0.0) v = 0.0;
                vk[d] = v + reg_covar;
            }
        }

        const double mean_ll = total_ll * inv_N;
        if (std::fabs(mean_ll - prev_mean_ll) < tol) {
            break;
        }
        prev_mean_ll = mean_ll;
    }

    // Final E-step to compute exact log-likelihood and responsibilities for the final parameters.
    for (int32_t k = 0; k < K; ++k) {
        const double w = std::max(weights[k], 1e-300);
        double log_det = 0.0;
        for (int32_t d = 0; d < D; ++d) {
            const double v = std::max(vars[static_cast<size_t>(k) * D + d], reg_covar);
            inv_var[static_cast<size_t>(k) * D + d] = 1.0 / v;
            log_det += std::log(v);
        }
        const_term[k] = std::log(w) - 0.5 * (static_cast<double>(D) * kLog2Pi + log_det);
    }

    total_ll = 0.0;
    for (int64_t i = 0; i < N; ++i) {
        const double* xi = X + i * D;
        double max_lp = -std::numeric_limits<double>::infinity();
        for (int32_t k = 0; k < K; ++k) {
            const double* mk = means.data() + static_cast<size_t>(k) * D;
            const double* ivk = inv_var.data() + static_cast<size_t>(k) * D;
            double q = 0.0;
            for (int32_t d = 0; d < D; ++d) {
                const double diff = xi[d] - mk[d];
                q += diff * diff * ivk[d];
            }
            const double lp = const_term[k] - 0.5 * q;
            row_lp[k] = lp;
            if (lp > max_lp) max_lp = lp;
        }
        double sum_e = 0.0;
        for (int32_t k = 0; k < K; ++k) {
            const double e = std::exp(row_lp[k] - max_lp);
            row_lp[k] = e;
            sum_e += e;
        }
        total_ll += max_lp + std::log(sum_e);
        const double inv_sum = 1.0 / sum_e;
        double* ri = resp.data() + i * K;
        for (int32_t k = 0; k < K; ++k) {
            ri[k] = row_lp[k] * inv_sum;
        }
    }
    return total_ll;
}

}  // namespace

extern "C" {

// Fit diagonal GMMs for K = 1..k_max (each with n_init restarts), select best K by BIC,
// and write:
//   out_bics[0..k_max-1]: BIC for each K
//   *out_best_k: winning K in [1..k_max]
//   out_resp[0..N*(*out_best_k)-1]: row-major responsibilities of the winning model
//     (caller allocates out_resp of size N * k_max).
// Returns 0 on success, non-zero on invalid arguments or non-finite failure.
int smti_diag_gmm_bic_f64(
    const double* X,
    int64_t N,
    int32_t D,
    int32_t k_max,
    int32_t n_init,
    int32_t max_iter,
    double tol,
    double reg_covar,
    uint64_t seed,
    double* out_bics,
    int32_t* out_best_k,
    double* out_resp) {
    if (!X || !out_bics || !out_best_k || !out_resp) return 1;
    if (N <= 0 || D <= 0 || k_max <= 0 || n_init <= 0 || max_iter <= 0) return 2;
    if (k_max > N) k_max = static_cast<int32_t>(N);

    const double log_N = std::log(static_cast<double>(N));
    std::vector<double> min_dist2(static_cast<size_t>(N));
    std::vector<int32_t> labels(static_cast<size_t>(N), 0);

    double global_best_bic = std::numeric_limits<double>::infinity();
    int32_t global_best_k = 1;
    std::vector<double> best_global_resp;

    for (int32_t K = 1; K <= k_max; ++K) {
        double best_ll_k = -std::numeric_limits<double>::infinity();
        std::vector<double> best_resp_k(static_cast<size_t>(N) * K);

        if (K == 1) {
            // Closed-form exact 1-component diagonal Gaussian (no EM iterations needed).
            std::vector<double> mu(D, 0.0);
            std::vector<double> var(D, 0.0);
            const double inv_N = 1.0 / static_cast<double>(N);
            for (int64_t i = 0; i < N; ++i) {
                const double* xi = X + i * D;
                for (int32_t d = 0; d < D; ++d) mu[d] += xi[d];
            }
            for (int32_t d = 0; d < D; ++d) mu[d] *= inv_N;
            for (int64_t i = 0; i < N; ++i) {
                const double* xi = X + i * D;
                for (int32_t d = 0; d < D; ++d) {
                    const double diff = xi[d] - mu[d];
                    var[d] += diff * diff;
                }
            }
            double log_det = 0.0;
            std::vector<double> inv_v(D);
            for (int32_t d = 0; d < D; ++d) {
                const double v = var[d] * inv_N + reg_covar;
                inv_v[d] = 1.0 / v;
                log_det += std::log(v);
            }
            const double c = -0.5 * (static_cast<double>(D) * kLog2Pi + log_det);
            double sum_q = 0.0;
            for (int64_t i = 0; i < N; ++i) {
                const double* xi = X + i * D;
                for (int32_t d = 0; d < D; ++d) {
                    const double diff = xi[d] - mu[d];
                    sum_q += diff * diff * inv_v[d];
                }
            }
            best_ll_k = static_cast<double>(N) * c - 0.5 * sum_q;
            std::fill(best_resp_k.begin(), best_resp_k.end(), 1.0);
        } else {
            std::vector<double> weights(K);
            std::vector<double> means(static_cast<size_t>(K) * D);
            std::vector<double> vars(static_cast<size_t>(K) * D);
            std::vector<double> resp(static_cast<size_t>(N) * K);

            for (int32_t init = 0; init < n_init; ++init) {
                std::mt19937_64 rng(seed * 6364136223846793005ULL +
                                    static_cast<uint64_t>(K) * 1009ULL +
                                    static_cast<uint64_t>(init) * 37ULL + 1ULL);
                kmeans_init(X, N, D, K, reg_covar, rng, weights, means, vars, min_dist2, labels);
                const double ll = run_diag_em_single(
                    X, N, D, K, max_iter, tol, reg_covar, weights, means, vars, resp);
                if (std::isfinite(ll) && ll > best_ll_k) {
                    best_ll_k = ll;
                    best_resp_k.swap(resp);
                }
            }
        }

        if (!std::isfinite(best_ll_k)) {
            return 3;
        }
        const int64_t n_params = static_cast<int64_t>(K) * (2 * D + 1) - 1;
        const double bic = -2.0 * best_ll_k + static_cast<double>(n_params) * log_N;
        out_bics[K - 1] = bic;
        if (bic < global_best_bic) {
            global_best_bic = bic;
            global_best_k = K;
            best_global_resp = best_resp_k;
        }
    }

    *out_best_k = global_best_k;
    const size_t total_elems = static_cast<size_t>(N) * static_cast<size_t>(global_best_k);
    std::copy(best_global_resp.begin(), best_global_resp.begin() + total_elems, out_resp);
    return 0;
}

}  // extern "C"
