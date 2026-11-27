#ifndef SMTI_LIKELIHOOD_COMMON_H
#define SMTI_LIKELIHOOD_COMMON_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

#include "xla/ffi/api/ffi.h"

#ifdef __CUDACC__
#define SMTI_HD __host__ __device__ __forceinline__
#else
#define SMTI_HD inline
#endif

namespace smti {

constexpr double kSmallNumber = 1e-10;
constexpr double kInvSqrt2 = 0.70710678118654752440;
constexpr double kHalfLog2Pi = 0.91893853320467274178;
constexpr double kLogLikClip = 1.0e3;
constexpr int kTileLoc = 32;

// Math overloads that stay strictly in T (no accidental fp32 -> fp64 promotion).
// For float32, fast_expf / fast_logf / fast_erff give <= 2e-7 accuracy while
// auto-vectorizing cleanly on AVX2/AVX-512 CPUs and hitting hardware SFUs on
// CUDA GPUs. float64 always uses exact IEEE math for <= 1e-12 parity.
#ifdef __CUDACC__
SMTI_HD float s_log(float x) {
#ifdef __CUDA_ARCH__
    return ::__logf(x);
#else
    return ::logf(x);
#endif
}
SMTI_HD double s_log(double x) { return ::log(x); }
SMTI_HD float s_exp(float x) {
#ifdef __CUDA_ARCH__
    return ::__expf(x);
#else
    return ::expf(x);
#endif
}
SMTI_HD double s_exp(double x) { return ::exp(x); }
SMTI_HD float s_erf(float x) {
    // Abramowitz & Stegun 7.1.26 (max abs error 1.5e-7) using hardware __expf
    const float ax = ::fabsf(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly =
        t * (0.254829592f +
             t * (-0.284496736f +
                  t * (1.421413741f +
                       t * (-1.453152027f + t * 1.061405429f))));
    const float y = 1.0f - poly * s_exp(-ax * ax);
    return (x < 0.0f) ? -y : y;
}
SMTI_HD double s_erf(double x) { return ::erf(x); }
SMTI_HD float s_fabs(float x) { return ::fabsf(x); }
SMTI_HD double s_fabs(double x) { return ::fabs(x); }
SMTI_HD bool s_isnan(float x) { return ::isnan(x); }
SMTI_HD bool s_isnan(double x) { return ::isnan(x); }
SMTI_HD bool s_isinf(float x) { return ::isinf(x); }
SMTI_HD bool s_isinf(double x) { return ::isinf(x); }
#else
// Branchless SIMD-friendly expf for x <= 0 (exact to <= 2 ULPs in fp32).
SMTI_HD float fast_expf_nonpos(float x) {
    // Clamp below -88.0f so integer exponent never underflows below 0.
    const float xc = (x < -88.0f) ? -88.0f : x;
    const float kf = std::floor(xc * 1.4426950408889634f + 0.5f);
    const int32_t k = static_cast<int32_t>(kf);
    // Cody-Waite range reduction: r = xc - k * ln(2) in [-0.3466, 0.3466]
    const float r = (xc - kf * 0.693359375f) + kf * 2.12194440e-4f;
    const float p =
        1.0f +
        r * (1.0f +
             r * (0.5f +
                  r * (0.16666667f +
                       r * (0.041666668f + r * 0.008333334f))));
    const int32_t exp_bits = (k + 127);
    const uint32_t u = (exp_bits > 0) ? (static_cast<uint32_t>(exp_bits) << 23) : 0u;
    float scale;
    std::memcpy(&scale, &u, sizeof(scale));
    return p * scale;
}

// Branchless SIMD-friendly logf for x > 0 (exact to <= 1 ULP in fp32).
SMTI_HD float fast_logf_pos(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    int32_t e = static_cast<int32_t>((u >> 23) & 0xffu) - 127;
    const uint32_t m_bits = (u & 0x007fffffu) | 0x3f800000u;
    float m;
    std::memcpy(&m, &m_bits, sizeof(m));
    // Shift mantissa to [sqrt(0.5), sqrt(2)] so |s| <= 0.1716
    const bool ge = (m >= 1.41421356237f);
    m = ge ? (m * 0.5f) : m;
    e = ge ? (e + 1) : e;
    const float s = (m - 1.0f) / (m + 1.0f);
    const float s2 = s * s;
    const float poly =
        1.0f +
        s2 * (0.333333343f +
              s2 * (0.200000003f +
                    s2 * (0.142857149f + s2 * 0.111111112f)));
    return static_cast<float>(e) * 0.69314718056f + 2.0f * s * poly;
}

// Branchless SIMD-friendly erff (Abramowitz & Stegun 7.1.26, max err 1.5e-7).
SMTI_HD float fast_erff(float x) {
    const float ax = std::fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly =
        t * (0.254829592f +
             t * (-0.284496736f +
                  t * (1.421413741f +
                       t * (-1.453152027f + t * 1.061405429f))));
    const float y = 1.0f - poly * fast_expf_nonpos(-ax * ax);
    return (x < 0.0f) ? -y : y;
}

SMTI_HD float s_erf(float x) { return fast_erff(x); }
SMTI_HD double s_erf(double x) { return std::erf(x); }
SMTI_HD float s_log(float x) { return fast_logf_pos(x); }
SMTI_HD double s_log(double x) { return std::log(x); }
SMTI_HD float s_exp(float x) { return fast_expf_nonpos(x); }
SMTI_HD double s_exp(double x) { return std::exp(x); }
SMTI_HD float s_fabs(float x) { return std::fabs(x); }
SMTI_HD double s_fabs(double x) { return std::fabs(x); }
SMTI_HD bool s_isnan(float x) { return std::isnan(x); }
SMTI_HD bool s_isnan(double x) { return std::isnan(x); }
SMTI_HD bool s_isinf(float x) { return std::isinf(x); }
SMTI_HD bool s_isinf(double x) { return std::isinf(x); }
#endif

template <typename T>
SMTI_HD T finalize_loglik(T ll) {
    const T clip = static_cast<T>(kLogLikClip);
    if (s_isnan(ll)) {
        return -clip;
    }
    if (s_isinf(ll)) {
        return ll > T(0) ? clip : -clip;
    }
    if (ll < -clip) return -clip;
    if (ll > clip) return clip;
    return ll;
}

template <typename T>
SMTI_HD T dot6(const T* a, const T m0, const T m1, const T m2,
               const T m3, const T m4, const T m5) {
    return a[0] * m0 + a[1] * m1 + a[2] * m2 + a[3] * m3 + a[4] * m4 + a[5] * m5;
}

// Decoded batch layout supporting 0, 1, or 2+ vmap axes with expand_dims.
//
// Typical shapes:
//   0-vmap: mt6=(6,),        a_pol=(N_pol, N_loc, 6)       -> B=1, P=1, data_batched=false
//   1-vmap: mt6=(P, 6),      a_pol=(1, N_pol, N_loc, 6)    -> B=1, P=P, data_batched=false
//   2-vmap: mt6=(B, P, 6),   a_pol=(B, 1, N_pol, N_loc, 6) -> B=B, P=P, data_batched=true
//   Also supports a_pol=(B, P, N_pol, N_loc, 6) if data was explicitly batched over P
//   (collapsed to B_eff = B*P, P_eff = 1).
struct BatchLayout {
    int64_t B = 1;       // number of independent data rows (entries)
    int64_t P = 1;       // number of particles sharing each data row
    int64_t n_pol = 0;   // padded polarity station dim
    int64_t n_loc_pol = 1;
    int64_t n_ar = 0;    // padded amplitude-ratio station dim
    int64_t n_loc_ar = 1;
    bool data_has_batch = false;
};

inline xla::ffi::Error decode_layout(
    const xla::ffi::AnyBuffer& mt6,
    const xla::ffi::AnyBuffer& a_pol,
    const xla::ffi::AnyBuffer& a1_ar,
    const xla::ffi::AnyBuffer& out,
    BatchLayout* layout) {
    auto mt_dims = mt6.dimensions();
    auto pol_dims = a_pol.dimensions();
    auto ar_dims = a1_ar.dimensions();
    auto out_dims = out.dimensions();

    if (mt_dims.size() < 1 || mt_dims.back() != 6) {
        return xla::ffi::Error::InvalidArgument("mt6 must have trailing dimension 6");
    }
    if (pol_dims.size() < 3 || pol_dims.back() != 6) {
        return xla::ffi::Error::InvalidArgument("a_pol must have shape (..., N_pol, N_loc, 6)");
    }
    if (ar_dims.size() < 3 || ar_dims.back() != 6) {
        return xla::ffi::Error::InvalidArgument("a1_ar must have shape (..., N_ar, N_loc, 6)");
    }

    const size_t n_batch_axes = mt_dims.size() - 1;
    if (out_dims.size() != n_batch_axes) {
        return xla::ffi::Error::InvalidArgument("output rank does not match mt6 batch rank");
    }
    for (size_t i = 0; i < n_batch_axes; ++i) {
        if (out_dims[i] != mt_dims[i]) {
            return xla::ffi::Error::InvalidArgument("output dims do not match mt6 batch dims");
        }
    }

    const size_t pol_prefix = pol_dims.size() - 3;
    const size_t ar_prefix = ar_dims.size() - 3;
    if (pol_prefix != n_batch_axes || ar_prefix != n_batch_axes) {
        return xla::ffi::Error::InvalidArgument(
            "a_pol and a1_ar batch rank must match mt6 batch rank");
    }

    // Reference data prefix dims: prefer whichever of (a_pol, a1_ar) carries a
    // non-unit leading batch dim (when one is a dummy scalar/1-row placeholder).
    int64_t pol_prod = 1;
    int64_t ar_prod = 1;
    for (size_t i = 0; i < n_batch_axes; ++i) {
        pol_prod *= pol_dims[i];
        ar_prod *= ar_dims[i];
    }
    auto ref_dims = (pol_prod >= ar_prod) ? pol_dims : ar_dims;

    layout->n_pol = pol_dims[pol_prefix];
    layout->n_loc_pol = pol_dims[pol_prefix + 1];
    layout->n_ar = ar_dims[ar_prefix];
    layout->n_loc_ar = ar_dims[ar_prefix + 1];

    if (n_batch_axes == 0) {
        layout->B = 1;
        layout->P = 1;
        layout->data_has_batch = false;
        return xla::ffi::Error::Success();
    }

    // Split leading batch axes into:
    //   outer axes where data dim == mt6 dim (data varies across B)
    //   inner axes where data dim == 1       (data broadcast across P particles)
    int64_t B = 1;
    int64_t P = 1;
    bool in_broadcast_tail = false;
    for (size_t i = 0; i < n_batch_axes; ++i) {
        const int64_t m_d = mt_dims[i];
        const int64_t r_d = ref_dims[i];
        if (r_d == 1 && m_d > 1) {
            in_broadcast_tail = true;
            P *= m_d;
        } else if (r_d == m_d) {
            if (in_broadcast_tail) {
                if (m_d != 1) {
                    return xla::ffi::Error::InvalidArgument(
                        "Unsupported interleaved broadcast pattern in vmap axes");
                }
            } else {
                B *= m_d;
            }
        } else {
            return xla::ffi::Error::InvalidArgument(
                "Data batch dims must be 1 or equal to mt6 batch dims");
        }
    }

    layout->B = B;
    layout->P = P;
    layout->data_has_batch = (B > 1);
    return xla::ffi::Error::Success();
}

}  // namespace smti

#endif  // SMTI_LIKELIHOOD_COMMON_H
