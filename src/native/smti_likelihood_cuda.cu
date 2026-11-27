#include <cuda_runtime.h>

#include "smti_likelihood_common.h"

namespace smti {

template <typename T>
__global__ void smti_loglik_cuda_kernel(
    const T* __restrict__ mt6,              // (B, P, 6)
    const T* __restrict__ sigma_ar,         // (B, P)
    const T* __restrict__ a_pol,            // (B, n_pol_max, n_loc_pol, 6)
    const T* __restrict__ pol_mask,         // (B, n_pol_max)
    const T* __restrict__ error_pol,        // (B, n_pol_max)
    const T* __restrict__ incorrect_prob,   // (B, n_pol_max)
    const T* __restrict__ a1_ar,            // (B, n_ar_max, n_loc_ar, 6)
    const T* __restrict__ a2_ar,            // (B, n_ar_max, n_loc_ar, 6)
    const T* __restrict__ ar_mask,          // (B, n_ar_max)
    const T* __restrict__ amp_ratio_obs,    // (B, n_ar_max)
    const T* __restrict__ log_ratio_sigma,  // (B, n_ar_max)
    const int32_t* __restrict__ n_pol_actual,  // (B,) or (1,)
    const int32_t* __restrict__ n_ar_actual,   // (B,) or (1,)
    const int32_t* __restrict__ active,        // (B,) or (1,)
    T* __restrict__ out,                       // (B, P)
    int64_t P,
    int32_t n_pol_max,
    int32_t n_loc_pol,
    int32_t n_ar_max,
    int32_t n_loc_ar,
    int32_t n_pol_act_stride,
    int32_t n_ar_act_stride,
    int32_t active_stride,
    int32_t pol_b_stride,
    int32_t ar_b_stride,
    int32_t sar_has_elem) {
    const int64_t b = static_cast<int64_t>(blockIdx.y);
    const int64_t p = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int tid = static_cast<int>(threadIdx.x);
    const int bdim = static_cast<int>(blockDim.x);

    // Early exit for converged/inactive batch entries (all threads in block
    // share the same b, so this branch is 100% uniform across the block).
    if (active[b * active_stride] == 0) {
        if (p < P) {
            out[b * P + p] = T(0);
        }
        return;
    }

    int32_t n_pol_lim = n_pol_actual[b * n_pol_act_stride];
    if (n_pol_lim < 0) n_pol_lim = 0;
    if (n_pol_lim > n_pol_max) n_pol_lim = n_pol_max;

    int32_t n_ar_lim = n_ar_actual[b * n_ar_act_stride];
    if (n_ar_lim < 0) n_ar_lim = 0;
    if (n_ar_lim > n_ar_max) n_ar_lim = n_ar_max;

    const bool valid_p = (p < P);
    T m0 = T(0), m1 = T(0), m2 = T(0), m3 = T(0), m4 = T(0), m5 = T(0);
    T sar = T(1);
    if (valid_p) {
        const T* m_ptr = mt6 + (b * P + p) * 6;
        m0 = m_ptr[0];
        m1 = m_ptr[1];
        m2 = m_ptr[2];
        m3 = m_ptr[3];
        m4 = m_ptr[4];
        m5 = m_ptr[5];
        if (n_ar_lim > 0) {
            sar = sar_has_elem ? sigma_ar[b * P + p] : sigma_ar[0];
        }
    }

    const T small_num = static_cast<T>(kSmallNumber);
    const T inv_sqrt2 = static_cast<T>(kInvSqrt2);
    const T half_log_2pi = static_cast<T>(kHalfLog2Pi);

    T ll = T(0);

    // Shared memory tile for station coefficient vectors: up to 2 * kTileLoc * 6
    __shared__ T s_a1[kTileLoc * 6];
    __shared__ T s_a2[kTileLoc * 6];

    // ------------------------------------------------------------------
    // 1. Polarity log-likelihood
    // ------------------------------------------------------------------
    if (n_pol_lim > 0) {
        const int64_t bp = b * pol_b_stride;
        const T* a_pol_b = a_pol + bp * static_cast<int64_t>(n_pol_max) * n_loc_pol * 6;
        const T* pol_mask_b = pol_mask + bp * n_pol_max;
        const T* err_pol_b = error_pol + bp * n_pol_max;
        const T* inc_b = incorrect_prob + bp * n_pol_max;
        const T inv_nloc = T(1) / static_cast<T>(n_loc_pol);

        for (int32_t i = 0; i < n_pol_lim; ++i) {
            const T mask_val = pol_mask_b[i];
            if (mask_val == T(0)) {
                continue;
            }
            const T err_raw = err_pol_b[i];
            const T sigma_pol = err_raw > small_num ? err_raw : small_num;
            const T inv_s = inv_sqrt2 / sigma_pol;
            const T inc = inc_b[i];
            const T one_minus_2inc = T(1) - T(2) * inc;

            const T* a_sta = a_pol_b + static_cast<int64_t>(i) * n_loc_pol * 6;
            T p_sum = T(0);

            for (int32_t l0 = 0; l0 < n_loc_pol; l0 += kTileLoc) {
                const int32_t tile = (l0 + kTileLoc <= n_loc_pol) ? kTileLoc : (n_loc_pol - l0);
                const int32_t elems = tile * 6;
                const T* src = a_sta + static_cast<int64_t>(l0) * 6;
                for (int k = tid; k < elems; k += bdim) {
                    s_a1[k] = src[k];
                }
                __syncthreads();

                if (valid_p) {
                    if (inc == T(0)) {
                        for (int32_t l = 0; l < tile; ++l) {
                            const T x = dot6(s_a1 + l * 6, m0, m1, m2, m3, m4, m5);
                            const T base_p = T(0.5) * (T(1) + s_erf(x * inv_s));
                            p_sum += base_p;
                        }
                    } else {
                        for (int32_t l = 0; l < tile; ++l) {
                            const T x = dot6(s_a1 + l * 6, m0, m1, m2, m3, m4, m5);
                            const T base_p = T(0.5) * (T(1) + s_erf(x * inv_s));
                            p_sum += inc + one_minus_2inc * base_p;
                        }
                    }
                }
                __syncthreads();
            }

            if (valid_p) {
                const T p_avg = p_sum * inv_nloc;
                ll += mask_val * s_log(p_avg + small_num);
            }
        }
    }

    // ------------------------------------------------------------------
    // 2. Amplitude-ratio log-likelihood
    // ------------------------------------------------------------------
    if (n_ar_lim > 0) {
        const int64_t ba = b * ar_b_stride;
        const T* a1_b = a1_ar + ba * static_cast<int64_t>(n_ar_max) * n_loc_ar * 6;
        const T* a2_b = a2_ar + ba * static_cast<int64_t>(n_ar_max) * n_loc_ar * 6;
        const T* ar_mask_b = ar_mask + ba * n_ar_max;
        const T* obs_b = amp_ratio_obs + ba * n_ar_max;
        const T* lrs_b = log_ratio_sigma + ba * n_ar_max;
        const T log_nloc = s_log(static_cast<T>(n_loc_ar));
        const T sar_sq = sar * sar;

        for (int32_t i = 0; i < n_ar_lim; ++i) {
            const T mask_val = ar_mask_b[i];
            if (mask_val == T(0)) {
                continue;
            }
            const T obs = obs_b[i];
            const T obs_safe = obs > small_num ? obs : small_num;
            const T log_obs = s_log(obs_safe);
            const T log_obs_jac = s_log(obs);
            const T lrs = lrs_b[i];
            const T var = lrs * lrs + sar_sq;
            const T inv_2var = T(-0.5) / var;
            const T station_const =
                T(-0.5) * s_log(var) - half_log_2pi - log_obs_jac - log_nloc;

            const T* a1_sta = a1_b + static_cast<int64_t>(i) * n_loc_ar * 6;
            const T* a2_sta = a2_b + static_cast<int64_t>(i) * n_loc_ar * 6;

            T m_max = T(0);
            T sum_exp = T(0);

            for (int32_t l0 = 0; l0 < n_loc_ar; l0 += kTileLoc) {
                const int32_t tile = (l0 + kTileLoc <= n_loc_ar) ? kTileLoc : (n_loc_ar - l0);
                const int32_t elems = tile * 6;
                const T* src1 = a1_sta + static_cast<int64_t>(l0) * 6;
                const T* src2 = a2_sta + static_cast<int64_t>(l0) * 6;
                for (int k = tid; k < elems; k += bdim) {
                    s_a1[k] = src1[k];
                    s_a2[k] = src2[k];
                }
                __syncthreads();

                if (valid_p) {
                    for (int32_t l = 0; l < tile; ++l) {
                        const T amp1 = s_fabs(dot6(s_a1 + l * 6, m0, m1, m2, m3, m4, m5));
                        const T amp2 = s_fabs(dot6(s_a2 + l * 6, m0, m1, m2, m3, m4, m5));
                        const T lr_pred = s_log((amp1 + small_num) / (amp2 + small_num));
                        const T resid = log_obs - lr_pred;
                        const T q = inv_2var * (resid * resid);
                        if (l0 == 0 && l == 0) {
                            m_max = q;
                            sum_exp = T(1);
                        } else {
                            // Branchless single-exp online logsumexp (diff <= 0 always)
                            const bool gt = (q > m_max);
                            const T diff = gt ? (m_max - q) : (q - m_max);
                            const T e = smti::s_exp(diff);
                            sum_exp = gt ? (sum_exp * e + T(1)) : (sum_exp + e);
                            m_max = gt ? q : m_max;
                        }
                    }
                }
                __syncthreads();
            }

            if (valid_p) {
                const T lse = m_max + s_log(sum_exp) + station_const;
                ll += mask_val * lse;
            }
        }
    }

    if (valid_p) {
        out[b * P + p] = finalize_loglik(ll);
    }
}

template <typename T>
xla::ffi::Error launch_cuda(
    cudaStream_t stream,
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
    const int threads = 256;
    const unsigned int blocks_x = static_cast<unsigned int>((layout.P + threads - 1) / threads);
    const unsigned int blocks_y = static_cast<unsigned int>(layout.B);
    dim3 grid(blocks_x, blocks_y, 1);
    dim3 block(threads, 1, 1);

    const size_t B_u = static_cast<size_t>(layout.B);
    const int32_t n_pol_act_stride = (n_pol_actual.element_count() >= B_u) ? 1 : 0;
    const int32_t n_ar_act_stride = (n_ar_actual.element_count() >= B_u) ? 1 : 0;
    const int32_t active_stride = (active.element_count() >= B_u) ? 1 : 0;
    const int32_t pol_b_stride =
        (pol_mask.element_count() >= B_u * static_cast<size_t>(layout.n_pol)) ? 1 : 0;
    const int32_t ar_b_stride =
        (ar_mask.element_count() >= B_u * static_cast<size_t>(layout.n_ar)) ? 1 : 0;
    const int32_t sar_has_elem =
        (sigma_ar.element_count() >= B_u * static_cast<size_t>(layout.P)) ? 1 : 0;

    smti_loglik_cuda_kernel<T><<<grid, block, 0, stream>>>(
        mt6.typed_data<T>(),
        sigma_ar.typed_data<T>(),
        a_pol.typed_data<T>(),
        pol_mask.typed_data<T>(),
        error_pol.typed_data<T>(),
        incorrect_prob.typed_data<T>(),
        a1_ar.typed_data<T>(),
        a2_ar.typed_data<T>(),
        ar_mask.typed_data<T>(),
        amp_ratio_obs.typed_data<T>(),
        log_ratio_sigma.typed_data<T>(),
        n_pol_actual.typed_data<int32_t>(),
        n_ar_actual.typed_data<int32_t>(),
        active.typed_data<int32_t>(),
        out->typed_data<T>(),
        layout.P,
        static_cast<int32_t>(layout.n_pol),
        static_cast<int32_t>(layout.n_loc_pol),
        static_cast<int32_t>(layout.n_ar),
        static_cast<int32_t>(layout.n_loc_ar),
        n_pol_act_stride,
        n_ar_act_stride,
        active_stride,
        pol_b_stride,
        ar_b_stride,
        sar_has_elem);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return xla::ffi::Error::Internal(
            std::string("smti_loglik_cuda_kernel launch failed: ") + cudaGetErrorString(err));
    }
    return xla::ffi::Error::Success();
}

xla::ffi::Error SmtLoglikCudaImpl(
    cudaStream_t stream,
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
        return launch_cuda<float>(
            stream, mt6, sigma_ar, a_pol, pol_mask, error_pol, incorrect_prob,
            a1_ar, a2_ar, ar_mask, amp_ratio_obs, log_ratio_sigma,
            n_pol_actual, n_ar_actual, active, out, layout);
    }
    if (dtype == xla::ffi::F64) {
        return launch_cuda<double>(
            stream, mt6, sigma_ar, a_pol, pol_mask, error_pol, incorrect_prob,
            a1_ar, a2_ar, ar_mask, amp_ratio_obs, log_ratio_sigma,
            n_pol_actual, n_ar_actual, active, out, layout);
    }
    return xla::ffi::Error::InvalidArgument("smti_loglik_cuda supports float32 and float64 only");
}

}  // namespace smti

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    smti_loglik_cuda,
    smti::SmtLoglikCudaImpl,
    xla::ffi::Ffi::Bind()
        .Ctx<xla::ffi::PlatformStream<cudaStream_t>>()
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
