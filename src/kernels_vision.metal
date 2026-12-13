// Metal kernels of the image encoder (GGUF projector type "inkling2v").
// Dimensions are injected as preprocessor macros by the host (see vision.mm):
//   VD (1024) width  VH (16) heads  VDH (64) head size  VF (4096) feed-forward width  VMG (2) patch merge
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define SW 32                      // threads per SIMD group

// C[n, m] = sum_k B[n, k] * A[m, k]
struct GemmArgs { uint N; uint M; uint K; uint ldb; uint ldc; uint lda; uint pad1; uint pad2; };

#define TILE 64
#define GEMM_KERNEL(NAME, TB, TA, TC) \
kernel void NAME(constant GemmArgs & a, device const TB * Bp, device const TA * Ap, device TC * Cp, \
                 uint3 tg [[threadgroup_position_in_grid]]) { \
    const int n0 = tg.y * TILE, m0 = tg.x * TILE; \
    const int tn = min((int) TILE, (int) a.N - n0), tm = min((int) TILE, (int) a.M - m0); \
    auto tB = tensor((device TB *) Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb})); \
    auto tA = tensor((device TA *) Ap + (ulong) m0 * a.lda, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.lda})); \
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TILE, TILE, static_cast<int>(dynamic_extent), false, true, false, \
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm; \
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), TC>(); \
    mm.run(tB, tA, cT); \
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc})); \
    cT.store(tD); \
}

GEMM_KERNEL(v_gemm_hh, half, half, float)

// layernorm(src[n] (+ add[n])) * w + b -> half dst[n], or with a.inPlace back into src[n] as floats.
// One SIMD group per row.
struct LnArgs { uint N; uint useAdd; uint inPlace; float eps; };

kernel void v_ln(constant LnArgs & a, device float * src, device const float * add, device const float * w, device const float * b,
                 device half * dst, uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    device float * x = src + (ulong) tg.x * VD;
    device const float * ad = add + (ulong) tg.x * VD;
    float s = 0;
    for (uint i = ti; i < VD; i += SW) s += x[i] + (a.useAdd ? ad[i] : 0.0f);
    const float mean = simd_sum(s) / VD;
    float ss = 0;
    for (uint i = ti; i < VD; i += SW) { const float v = x[i] + (a.useAdd ? ad[i] : 0.0f) - mean; ss += v * v; }
    const float inv = 1.0f / sqrt(simd_sum(ss) / VD + a.eps);
    device half * o = dst + (ulong) tg.x * VD;
    for (uint i = ti; i < VD; i += SW) {
        const float v = (x[i] + (a.useAdd ? ad[i] : 0.0f) - mean) * inv * w[i] + b[i];
        if (a.inPlace) x[i] = v; else o[i] = half(v);
    }
}

// Q / K / V of one layer from P[n] = [q | k | v] (before bias).  One thread per (4 dims of a head, position).
// Q and K get the 2-D rotary embedding: dims [0, VDH/2) rotate with the column, [VDH/2, VDH) with the row, in
// pairs (2i, 2i+1); rope[n] = 2 x VDH/4 x (cos, sin).  Q is stored pre-scaled.
//   Q[h][n][VDH], K[h][n][VDH], Vt[h][VDH][ldv] (transposed, for the second product)
struct QkvArgs { uint N; uint ldv; float qscale; uint pad; };

kernel void v_qkv(constant QkvArgs & a, device const float * P, device const float * bias, device const float * rope,
                  device half * Q, device half * K, device half * Vt, uint2 gid [[thread_position_in_grid]]) {
    const uint n = gid.y, h = gid.x / (VDH / 4), d = (gid.x % (VDH / 4)) * 4;
    if (n >= a.N) return;
    const uint col = h * VDH + d;
    device const float * p = P + (ulong) n * 3 * VD;
    const float4 q = float4(p[col], p[col + 1], p[col + 2], p[col + 3]) + float4(bias[col], bias[col + 1], bias[col + 2], bias[col + 3]);
    const float4 k = float4(p[VD + col], p[VD + col + 1], p[VD + col + 2], p[VD + col + 3]) +
                     float4(bias[VD + col], bias[VD + col + 1], bias[VD + col + 2], bias[VD + col + 3]);
    // pairs d/2 and d/2 + 1 of the head: axis = d / (VDH/2), frequency index = (d % (VDH/2)) / 2
    device const float * r = rope + (ulong) n * VDH + d;     // (cos, sin) of the two pairs
    const float4 cs = float4(r[0], r[1], r[2], r[3]);
    const float4 qr = float4(q.x * cs.x - q.y * cs.y, q.x * cs.y + q.y * cs.x, q.z * cs.z - q.w * cs.w, q.z * cs.w + q.w * cs.z);
    const float4 kr = float4(k.x * cs.x - k.y * cs.y, k.x * cs.y + k.y * cs.x, k.z * cs.z - k.w * cs.w, k.z * cs.w + k.w * cs.z);
    const ulong o = ((ulong) h * a.N + n) * VDH + d;
    *(device packed_half4 *) (Q + o) = half4(qr * a.qscale);
    *(device packed_half4 *) (K + o) = half4(kr);
    for (uint j = 0; j < 4; ++j)
        Vt[((ulong) h * VDH + d + j) * a.ldv + n] = half(p[2 * VD + col + j] + bias[2 * VD + col + j]);
}

struct CvtArgs { uint N; uint K; uint pad0; uint pad1; };

// Unnormalised softmax of a row of N scores: Pr[i] = half(exp(s[i] - max)), inv[a.head * N + row] = 1 / sum.  The
// division is left to v_attn_out, which saves a pass over the N x N scores.  One SIMD group per row.
struct SmArgs { uint N; uint ldS; uint head; uint pad1; };

kernel void v_softmax(constant SmArgs & a, device const float * S, device half * Pr, device float * inv,
                      uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    device const float * s = S + (ulong) tg.x * a.ldS;
    float mx = -INFINITY;
    for (uint i = ti; i < a.N; i += SW) mx = max(mx, s[i]);
    mx = simd_max(mx);
    device half * o = Pr + (ulong) tg.x * a.ldS;
    float sum = 0;
    for (uint i = ti; i < a.N; i += SW) {
        const half e = half(exp(s[i] - mx));
        o[i] = e;
        sum += float(e);
    }
    sum = simd_sum(sum);
    if (ti == 0) inv[(ulong) a.head * a.N + tg.x] = 1.0f / sum;
}

// attention output of all heads O[n][VD] (unnormalised) * inv[head][n] -> half.  One thread per 4 elements.
kernel void v_attn_out(constant CvtArgs & a, device const float * src, device const float * inv, device half * dst,
                       uint2 gid [[thread_position_in_grid]]) {
    if (gid.y >= a.N || gid.x * 4 >= a.K) return;
    const ulong o = (ulong) gid.y * a.K + gid.x * 4;
    const float sc = inv[(ulong) (gid.x * 4 / VDH) * a.N + gid.y];
    *(device packed_half4 *) (dst + o) = half4(*(device const packed_float4 *) (src + o) * sc);
}


// x[n] += (y[n] + b) * ls.  One thread per 4 elements.
kernel void v_res(constant CvtArgs & a, device const float * y, device const float * b, device const float * ls, device float * x,
                  uint2 gid [[thread_position_in_grid]]) {
    if (gid.y >= a.N || gid.x * 4 >= a.K) return;
    const uint i = gid.x * 4;
    const ulong o = (ulong) gid.y * a.K + i;
    const float4 v = *(device const packed_float4 *) (y + o) + *(device const packed_float4 *) (b + i);
    *(device packed_float4 *) (x + o) = *(device const packed_float4 *) (x + o) + v * *(device const packed_float4 *) (ls + i);
}

// erf to 1.5e-7 (Abramowitz & Stegun 7.1.26)
static inline float4 erf4(const float4 x) {
    const float4 ax = abs(x);
    const float4 t = 1.0f / (1.0f + 0.3275911f * ax);
    const float4 y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return sign(x) * y;
}

// dst[n] = half(gelu(y[n] + b)).  One thread per 4 elements.
kernel void v_gelu(constant CvtArgs & a, device const float * y, device const float * b, device half * dst,
                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.y >= a.N || gid.x * 4 >= a.K) return;
    const uint i = gid.x * 4;
    const ulong o = (ulong) gid.y * a.K + i;
    const float4 v = *(device const packed_float4 *) (y + o) + *(device const packed_float4 *) (b + i);
    const float4 g = 0.5f * v * (1.0f + erf4(v * 0.70710678f));
    *(device packed_half4 *) (dst + o) = half4(clamp(g, -65000.0f, 65000.0f));
}

// merge VMG x VMG patches (the class token, row 0 of x, is dropped):
//   G[ty * gw/VMG + tx] = [x(x0, y0) | x(x0 + 1, y0) | x(x0, y0 + 1) | x(x0 + 1, y0 + 1)]
struct MergeArgs { uint gw; uint gh; uint pad0; uint pad1; };

kernel void v_merge(constant MergeArgs & a, device const float * x, device half * G, uint2 gid [[thread_position_in_grid]]) {
    const uint tw = a.gw / VMG, t = gid.y;
    if (t >= tw * (a.gh / VMG) || gid.x * 4 >= VMG * VMG * VD) return;
    const uint c = gid.x * 4, part = c / VD, i = c % VD;
    const uint px = (t % tw) * VMG + part % VMG, py = (t / tw) * VMG + part / VMG;
    const ulong src = (ulong) (1 + py * a.gw + px) * VD + i;
    *(device packed_half4 *) (G + (ulong) t * VMG * VMG * VD + c) = half4(*(device const packed_float4 *) (x + src));
}
