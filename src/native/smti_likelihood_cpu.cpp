#include <algorithm>
#include <cmath>
#include <cstdint>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "smti_likelihood_common.h"

namespace smti {

// Process a tile of up to VEC particles for one batch entry b so the station
// matrices (a_pol, a1_ar, a2_ar) stay hot in L1 cache and the inner dot6 +
// arithmetic loops auto-vectorize cleanly across particles with AVX2/AVX-512.
template <typename T, int VEC>
static void eval_particle_tile_cpu(
    int64_t b,
    int64_t p0,
    int count,
    const T* __restrict__ mt6,
    const T* __restrict__ sigma_ar,
    const T* __restrict__ a_pol_b,
    const T* __restrict__ pol_mask_b,
    const T* __restrict__ err_pol_b,
    const T* __restrict__ inc_b,
    const T* __restrict__ a1_b,
    const T* __restrict__ a2_b,
    const T* __restrict__ ar_mask_b,
    const T* __restrict__ obs_b,
    const T* __restrict__ lrs_b,
    T* __restrict__ out_b,
    int64_t P,
    int32_t n_pol_lim,
    int32_t n_loc_pol,
    int32_t n_ar_lim,
    int32_t n_loc_ar,
    int32_t has_pol,
    int32_t has_ar,
    int32_t sar_has_elem) {
    alignas(64) T m0[VEC], m1[VEC], m2[VEC], m3[VEC], m4[VEC], m5[VEC];
    alignas(64) T sar_sq[VEC];
    alignas(64) T ll[VEC];

    for (int v = 0; v < count; ++v) {
        const T* mp = mt6 + (b * P + p0 + v) * 6;
        m0[v] = mp[0];
        m1[v] = mp[1];
        m2[v] = mp[2];
        m3[v] = mp[3];
        m4[v] = mp[4];
        m5[v] = mp[5];
        if (has_ar) {
            const T s = sar_has_elem ? sigma_ar[b * P + p0 + v] : sigma_ar[0];
            sar_sq[v] = s * s;
        } else {
            sar_sq[v] = T(0);
        }
        ll[v] = T(0);
    }
    for (int v = count; v < VEC; ++v) {
        m0[v] = m1[v] = m2[v] = m3[v] = m4[v] = m5[v] = T(0);
        sar_sq[v] = T(1);
        ll[v] = T(0);
    }

    const T small_num = static_cast<T>(kSmallNumber);
    const T inv_sqrt2 = static_cast<T>(kInvSqrt2);
    const T half_log_2pi = static_cast<T>(kHalfLog2Pi);

    // ------------------------------------------------------------------
    // 1. Polarity log-likelihood
    // ------------------------------------------------------------------
    if (has_pol && n_pol_lim > 0) {
        const T inv_nloc = T(1) / static_cast<T>(n_loc_pol);
        for (int32_t i = 0; i < n_pol_lim; ++i) {
            const T mask_val = pol_mask_b[i];
            if (mask_val == T(0)) continue;

            const T err_raw = err_pol_b[i];
            const T sigma_pol = err_raw > small_num ? err_raw : small_num;
            const T inv_s = inv_sqrt2 / sigma_pol;
            const T inc = inc_b[i];
            const T one_minus_2inc = T(1) - T(2) * inc;
            const T* a_sta = a_pol_b + static_cast<int64_t>(i) * n_loc_pol * 6;

            alignas(64) T p_sum[VEC];
            for (int v = 0; v < VEC; ++v) p_sum[v] = T(0);

            if (inc == T(0)) {
                for (int32_t l = 0; l < n_loc_pol; ++l) {
                    const T* al = a_sta + static_cast<int64_t>(l) * 6;
                    const T a0 = al[0], a1 = al[1], a2 = al[2];
                    const T a3 = al[3], a4 = al[4], a5 = al[5];
                    for (int v = 0; v < VEC; ++v) {
                        const T x = (a0 * m0[v] + a1 * m1[v] + a2 * m2[v] +
                                     a3 * m3[v] + a4 * m4[v] + a5 * m5[v]) * inv_s;
                        p_sum[v] += T(0.5) * (T(1) + s_erf(x));
                    }
                }
            } else {
                for (int32_t l = 0; l < n_loc_pol; ++l) {
                    const T* al = a_sta + static_cast<int64_t>(l) * 6;
                    const T a0 = al[0], a1 = al[1], a2 = al[2];
                    const T a3 = al[3], a4 = al[4], a5 = al[5];
                    for (int v = 0; v < VEC; ++v) {
                        const T x = (a0 * m0[v] + a1 * m1[v] + a2 * m2[v] +
                                     a3 * m3[v] + a4 * m4[v] + a5 * m5[v]) * inv_s;
                        const T base_p = T(0.5) * (T(1) + s_erf(x));
                        p_sum[v] += inc + one_minus_2inc * base_p;
                    }
                }
            }

            for (int v = 0; v < VEC; ++v) {
                ll[v] += mask_val * s_log(p_sum[v] * inv_nloc + small_num);
            }
        }
    }

    // ------------------------------------------------------------------
    // 2. Amplitude-ratio log-likelihood
    // ------------------------------------------------------------------
    if (has_ar && n_ar_lim > 0) {
        const T log_nloc = s_log(static_cast<T>(n_loc_ar));
        for (int32_t i = 0; i < n_ar_lim; ++i) {
            const T mask_val = ar_mask_b[i];
            if (mask_val == T(0)) continue;

            const T obs = obs_b[i];
            const T obs_safe = obs > small_num ? obs : small_num;
            const T log_obs = s_log(obs_safe);
            const T log_obs_jac = s_log(obs);
            const T lrs_sq = lrs_b[i] * lrs_b[i];
            const T base_const = -half_log_2pi - log_obs_jac - log_nloc;

            alignas(64) T inv_2var[VEC];
            alignas(64) T station_const[VEC];
            alignas(64) T m_max[VEC];
            alignas(64) T sum_exp[VEC];
            for (int v = 0; v < VEC; ++v) {
                const T var = lrs_sq + sar_sq[v];
                inv_2var[v] = T(-0.5) / var;
                station_const[v] = T(-0.5) * s_log(var) + base_const;
                m_max[v] = T(0);
                sum_exp[v] = T(0);
            }

            const T* a1_sta = a1_b + static_cast<int64_t>(i) * n_loc_ar * 6;
            const T* a2_sta = a2_b + static_cast<int64_t>(i) * n_loc_ar * 6;

            for (int32_t l = 0; l < n_loc_ar; ++l) {
                const T* c1 = a1_sta + static_cast<int64_t>(l) * 6;
                const T* c2 = a2_sta + static_cast<int64_t>(l) * 6;
                const T u0 = c1[0], u1 = c1[1], u2 = c1[2], u3 = c1[3], u4 = c1[4], u5 = c1[5];
                const T w0 = c2[0], w1 = c2[1], w2 = c2[2], w3 = c2[3], w4 = c2[4], w5 = c2[5];
                if (l == 0) {
                    for (int v = 0; v < VEC; ++v) {
                        const T d1 = s_fabs(u0 * m0[v] + u1 * m1[v] + u2 * m2[v] +
                                            u3 * m3[v] + u4 * m4[v] + u5 * m5[v]) + small_num;
                        const T d2 = s_fabs(w0 * m0[v] + w1 * m1[v] + w2 * m2[v] +
                                            w3 * m3[v] + w4 * m4[v] + w5 * m5[v]) + small_num;
                        const T resid = log_obs - s_log(d1 / d2);
                        m_max[v] = inv_2var[v] * (resid * resid);
                        sum_exp[v] = T(1);
                    }
                } else {
                    for (int v = 0; v < VEC; ++v) {
                        const T d1 = s_fabs(u0 * m0[v] + u1 * m1[v] + u2 * m2[v] +
                                            u3 * m3[v] + u4 * m4[v] + u5 * m5[v]) + small_num;
                        const T d2 = s_fabs(w0 * m0[v] + w1 * m1[v] + w2 * m2[v] +
                                            w3 * m3[v] + w4 * m4[v] + w5 * m5[v]) + small_num;
                        const T resid = log_obs - s_log(d1 / d2);
                        const T q = inv_2var[v] * (resid * resid);
                        const bool gt = (q > m_max[v]);
                        const T diff = gt ? (m_max[v] - q) : (q - m_max[v]);
                        const T e = smti::s_exp(diff);
                        sum_exp[v] = gt ? (sum_exp[v] * e + T(1)) : (sum_exp[v] + e);
                        m_max[v] = gt ? q : m_max[v];
                    }
                }
            }

            for (int v = 0; v < VEC; ++v) {
                ll[v] += mask_val * (m_max[v] + s_log(sum_exp[v]) + station_const[v]);
            }
        }
    }

    for (int v = 0; v < count; ++v) {
        out_b[p0 + v] = finalize_loglik(ll[v]);
    }
}

template <typename T>
xla::ffi::Error run_cpu(
    const xla::ffi::AnyBuffer& mt6,
    const xla::ffi::AnyBuffer& sigma_ar,
    const xla::ffi::AnyBuffer& a_pol,
    const xla::ffi::AnyBuffer& pol_mask,
    const xla::ffi::AnyBuffer& error_pol,
    const xla::ffi::AnyBuffer& incorrect_prob,
    const xla::ffi::AnyBuffer& a1_ar,
    const xla::ffi::AnyBuffer& a2_ar,
    const xla::ffi::AnyBuffer& ar_mask,
    const xla::ffi::AnyBuffer& amp_ratio_obs,
    const xla::ffi::AnyBuffer& log_ratio_sigma,
    const xla::ffi::AnyBuffer& n_pol_actual,
    const xla::ffi::AnyBuffer& n_ar_actual,
    const xla::ffi::AnyBuffer& active,
    xla::ffi::Result<xla::ffi::AnyBuffer> out,
    const BatchLayout& layout) {
    if (layout.B == 0 || layout.P == 0) {
        return xla::ffi::Error::Success();
    }

    constexpr int VEC = (sizeof(T) == 4) ? 8 : 4;
    const T* mt6_p = mt6.typed_data<T>();
    const T* sar_p = sigma_ar.typed_data<T>();
    const T* a_pol_p = a_pol.typed_data<T>();
    const T* pol_mask_p = pol_mask.typed_data<T>();
    const T* err_pol_p = error_pol.typed_data<T>();
    const T* inc_p = incorrect_prob.typed_data<T>();
    const T* a1_p = a1_ar.typed_data<T>();
    const T* a2_p = a2_ar.typed_data<T>();
    const T* ar_mask_p = ar_mask.typed_data<T>();
    const T* obs_p = amp_ratio_obs.typed_data<T>();
    const T* lrs_p = log_ratio_sigma.typed_data<T>();
    const int32_t* n_pol_act = n_pol_actual.typed_data<int32_t>();
    const int32_t* n_ar_act = n_ar_actual.typed_data<int32_t>();
    const int32_t* act_p = active.typed_data<int32_t>();
    T* out_p = out->typed_data<T>();

    const int64_t B = layout.B;
    const int64_t P = layout.P;
    const int32_t n_pol_max = static_cast<int32_t>(layout.n_pol);
    const int32_t n_loc_pol = static_cast<int32_t>(layout.n_loc_pol);
    const int32_t n_ar_max = static_cast<int32_t>(layout.n_ar);
    const int32_t n_loc_ar = static_cast<int32_t>(layout.n_loc_ar);

    const int64_t tiles_per_b = (P + VEC - 1) / VEC;
    const int64_t total_tiles = B * tiles_per_b;
    const size_t B_u = static_cast<size_t>(B);
    const int64_t n_pol_act_stride = (n_pol_actual.element_count() >= B_u) ? 1 : 0;
    const int64_t n_ar_act_stride = (n_ar_actual.element_count() >= B_u) ? 1 : 0;
    const int64_t active_stride = (active.element_count() >= B_u) ? 1 : 0;
    const int64_t pol_b_stride =
        (pol_mask.element_count() >= B_u * static_cast<size_t>(n_pol_max)) ? 1 : 0;
    const int64_t ar_b_stride =
        (ar_mask.element_count() >= B_u * static_cast<size_t>(n_ar_max)) ? 1 : 0;
    const int32_t sar_has_elem =
        (sigma_ar.element_count() >= B_u * static_cast<size_t>(P)) ? 1 : 0;

#ifdef _OPENMP
    const int max_omp = omp_get_max_threads();
    const int tile_cap = static_cast<int>(std::max<int64_t>(1, total_tiles / 16));
    const int n_threads = std::min(max_omp, tile_cap);
#pragma omp parallel for schedule(static) num_threads(n_threads) if (B * P >= 64 && n_threads > 1)
#endif
    for (int64_t idx = 0; idx < total_tiles; ++idx) {
        const int64_t b = idx / tiles_per_b;
        const int64_t p0 = (idx % tiles_per_b) * VEC;
        const int count = static_cast<int>(std::min<int64_t>(VEC, P - p0));
        T* out_b = out_p + b * P;

        if (act_p[b * active_stride] == 0) {
            for (int v = 0; v < count; ++v) out_b[p0 + v] = T(0);
            continue;
        }

        int32_t n_pol_lim = n_pol_act[b * n_pol_act_stride];
        if (n_pol_lim < 0) n_pol_lim = 0;
        if (n_pol_lim > n_pol_max) n_pol_lim = n_pol_max;

        int32_t n_ar_lim = n_ar_act[b * n_ar_act_stride];
        if (n_ar_lim < 0) n_ar_lim = 0;
        if (n_ar_lim > n_ar_max) n_ar_lim = n_ar_max;

        const int64_t bp = b * pol_b_stride;
        const int64_t ba = b * ar_b_stride;
        const int32_t has_pol = (n_pol_lim > 0) ? 1 : 0;
        const int32_t has_ar = (n_ar_lim > 0) ? 1 : 0;

        eval_particle_tile_cpu<T, VEC>(
            b, p0, count,
            mt6_p, sar_p,
            a_pol_p + bp * static_cast<int64_t>(n_pol_max) * n_loc_pol * 6,
            pol_mask_p + bp * n_pol_max,
            err_pol_p + bp * n_pol_max,
            inc_p + bp * n_pol_max,
            a1_p + ba * static_cast<int64_t>(n_ar_max) * n_loc_ar * 6,
            a2_p + ba * static_cast<int64_t>(n_ar_max) * n_loc_ar * 6,
            ar_mask_p + ba * n_ar_max,
            obs_p + ba * n_ar_max,
            lrs_p + ba * n_ar_max,
            out_b,
            P, n_pol_lim, n_loc_pol, n_ar_lim, n_loc_ar, has_pol, has_ar, sar_has_elem);
    }

    return xla::ffi::Error::Success();
}

xla::ffi::Error SmtLoglikCpuImpl(
    xla::ffi::AnyBuffer mt6,
    xla::ffi::AnyBuffer sigma_ar,
    xla::ffi::AnyBuffer a_pol,
    xla::ffi::AnyBuffer pol_mask,
    xla::ffi::AnyBuffer error_pol,
    xla::ffi::AnyBuffer incorrect_prob,
    xla::ffi::AnyBuffer a1_ar,
    xla::ffi::AnyBuffer a2_ar,
    xla::ffi::AnyBuffer ar_mask,
    xla::ffi::AnyBuffer amp_ratio_obs,
    xla::ffi::AnyBuffer log_ratio_sigma,
    xla::ffi::AnyBuffer n_pol_actual,
    xla::ffi::AnyBuffer n_ar_actual,
    xla::ffi::AnyBuffer active,
    xla::ffi::Result<xla::ffi::AnyBuffer> out) {
    BatchLayout layout;
    if (auto err = decode_layout(mt6, a_pol, a1_ar, *out, &layout);
        err.failure()) {
        return err;
    }
    if (n_pol_actual.element_type() != xla::ffi::S32 ||
        n_ar_actual.element_type() != xla::ffi::S32 ||
        active.element_type() != xla::ffi::S32) {
        return xla::ffi::Error::InvalidArgument(
            "n_pol_actual, n_ar_actual, active must be int32");
    }

    const auto dtype = mt6.element_type();
    if (out->element_type() != dtype) {
        return xla::ffi::Error::InvalidArgument("output dtype must match mt6 dtype");
    }
    if (dtype == xla::ffi::F32) {
        return run_cpu<float>(
            mt6, sigma_ar, a_pol, pol_mask, error_pol, incorrect_prob,
            a1_ar, a2_ar, ar_mask, amp_ratio_obs, log_ratio_sigma,
            n_pol_actual, n_ar_actual, active, out, layout);
    }
    if (dtype == xla::ffi::F64) {
        return run_cpu<double>(
            mt6, sigma_ar, a_pol, pol_mask, error_pol, incorrect_prob,
            a1_ar, a2_ar, ar_mask, amp_ratio_obs, log_ratio_sigma,
            n_pol_actual, n_ar_actual, active, out, layout);
    }
    return xla::ffi::Error::InvalidArgument("smti_loglik_cpu supports float32 and float64 only");
}

}  // namespace smti

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    smti_loglik_cpu,
    smti::SmtLoglikCpuImpl,
    xla::ffi::Ffi::Bind()
        .Arg<xla::ffi::AnyBuffer>()  // mt6
        .Arg<xla::ffi::AnyBuffer>()  // sigma_ar
        .Arg<xla::ffi::AnyBuffer>()  // a_pol
        .Arg<xla::ffi::AnyBuffer>()  // pol_mask
        .Arg<xla::ffi::AnyBuffer>()  // error_pol
        .Arg<xla::ffi::AnyBuffer>()  // incorrect_prob
        .Arg<xla::ffi::AnyBuffer>()  // a1_ar
        .Arg<xla::ffi::AnyBuffer>()  // a2_ar
        .Arg<xla::ffi::AnyBuffer>()  // ar_mask
        .Arg<xla::ffi::AnyBuffer>()  // amp_ratio_obs
        .Arg<xla::ffi::AnyBuffer>()  // log_ratio_sigma
        .Arg<xla::ffi::AnyBuffer>()  // n_pol_actual
        .Arg<xla::ffi::AnyBuffer>()  // n_ar_actual
        .Arg<xla::ffi::AnyBuffer>()  // active
        .Ret<xla::ffi::AnyBuffer>());  // out
