// Metal kernels for the Inkling-2-Mini engine.
// Model dimensions are injected as preprocessor macros by the host (see engine.mm):
//   D (2304)  NH (24)  NKV (8)  DH (128)  NREL (16)  NEXP (128)  NUSED (8)  FF (1152)  NCONV (4)
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define SW 32                      // threads per SIMD group
#define DKV (NKV * DH)             // K / V width per position (1024)
#define DQ (NH * DH)               // Q width (3072)
#define GQA (NH / NKV)             // query heads per KV head

// ------------------------------------------------------------------------------------------------
// load-time conversion
// ------------------------------------------------------------------------------------------------

struct CountArgs { uint w; uint h; float f; uint pad; };

// BF16 -> FP16, in place (grid w x h covers the buffer)
kernel void k_bf16_to_f16(constant CountArgs & a, device ushort * buf, uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= a.w || gid.y >= a.h) return;
    const ulong i = (ulong) gid.y * a.w + gid.x;
    const float f = as_type<float>(uint(buf[i]) << 16);
    buf[i] = as_type<ushort>(half(f));
}

constant float kFP4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

struct NvArgs { uint rows; uint K; uint rowBytes; uint pad; };

// packed NVFP4 rows ([K/16 scale bytes][K/2 nibble bytes]) -> FP16 rows.  One thread per 16-weight sub-block.
kernel void k_nvfp4_to_f16(constant NvArgs & a, device const uchar * src, device const float * stab, device half * dst,
                           uint2 gid [[thread_position_in_grid]]) {
    const uint nsub = a.K / 16;
    if (gid.x >= nsub || gid.y >= a.rows) return;
    device const uchar * row = src + (ulong) gid.y * a.rowBytes;
    const float d = stab[row[gid.x]];
    device const uchar * q = row + nsub + gid.x * 8;
    device half * o = dst + (ulong) gid.y * a.K + gid.x * 16;
    for (uint j = 0; j < 8; ++j) {
        const uint b = q[j];
        o[j] = half(kFP4[b & 15u] * d);
        o[j + 8] = half(kFP4[b >> 4] * d);
    }
}

// ------------------------------------------------------------------------------------------------
// GEMM (prompt processing): C[n, m] = sum_k B[n, k] * A[m, k]
// ------------------------------------------------------------------------------------------------

struct GemmArgs { uint N; uint M; uint K; uint ldb; uint ldc; uint pad0; uint pad1; uint pad2; };

#define TILE 64
#define GEMM_KERNEL(NAME, TB, TA, TC, RELAX) \
kernel void NAME(constant GemmArgs & a, device const TB * Bp, device const TA * Ap, device TC * Cp, \
                 uint3 tg [[threadgroup_position_in_grid]]) { \
    const int n0 = tg.y * TILE, m0 = tg.x * TILE; \
    const int tn = min((int) TILE, (int) a.N - n0), tm = min((int) TILE, (int) a.M - m0); \
    auto tB = tensor((device TB *) Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb})); \
    auto tA = tensor((device TA *) Ap + (ulong) m0 * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K})); \
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TILE, TILE, static_cast<int>(dynamic_extent), false, true, RELAX, \
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm; \
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), TC>(); \
    mm.run(tB, tA, cT); \
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc})); \
    cT.store(tD); \
}

GEMM_KERNEL(k_gemm_hh_f, half, half, float, true)
GEMM_KERNEL(k_gemm_fh_f, float, half, float, true)
// float x float -> float (64x128 tile, 4 SG) for router logits (M=128: reads bXff32 once instead of twice)
kernel void k_gemm_ff_f(constant GemmArgs & a, device const float * Bp, device const float * Ap, device float * Cp,
                        uint3 tg [[threadgroup_position_in_grid]]) {
    const int n0 = tg.y * 64, m0 = tg.x * 128;
    const int tn = min(64, (int) a.N - n0), tm = min(128, (int) a.M - m0);
    auto tB = tensor((device float *) Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor((device float *) Ap + (ulong) m0 * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(64, 128, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    mm.run(tB, tA, cT);
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc}));
    cT.store(tD);
}

// half x half -> half (TNxTM tile, 4 SG) for loop-controller down/up projections (full FP16 Tensor Core rate)
kernel void k_gemm_hh_h(constant GemmArgs & a, device const half * Bp, device const half * Ap, device half * Cp,
                        uint3 tg [[threadgroup_position_in_grid]]) {
    const int n0 = tg.y * 64, m0 = tg.x * 64;
    const int tn = min(64, (int) a.N - n0), tm = min(64, (int) a.M - m0);
    auto tB = tensor((device half *) Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor((device half *) Ap + (ulong) m0 * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(64, 64, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    mm.run(tB, tA, cT);
    auto cH = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), half>();
    #pragma unroll
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cH[i] = half(clamp(cT[i], -65000.0f, 65000.0f));
    }
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc}));
    cH.store(tD);
}

// half x half -> half (64x128 tile, 4 SG) for loop-controller expansion bGF
kernel void k_gemm_hh_h_128(constant GemmArgs & a, device const half * Bp, device const half * Ap, device half * Cp,
                            uint3 tg [[threadgroup_position_in_grid]]) {
    const int n0 = tg.y * 64, m0 = tg.x * 128;
    const int tn = min(64, (int) a.N - n0), tm = min(128, (int) a.M - m0);
    auto tB = tensor((device half *) Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor((device half *) Ap + (ulong) m0 * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(64, 128, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    mm.run(tB, tA, cT);
    auto cH = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), half>();
    #pragma unroll
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cH[i] = half(clamp(cT[i], -65000.0f, 65000.0f));
    }
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc}));
    cH.store(tD);
}

// per-expert GEMM over rows sorted by expert.  tiles[3*t] = {expert, first row, row count (<= TILE)}
struct MoeArgs { uint M; uint K; uint nTiles; uint pad; };

kernel void k_gemm_moe(constant MoeArgs & a, device const half * Xg, device const half * W, device float * H,
                       device const uint * tiles, uint3 tg [[threadgroup_position_in_grid]]) {
    // x (fastest) walks the token tiles so that neighbouring threadgroups share a weight tile
    const uint e = tiles[3 * tg.x], r0 = tiles[3 * tg.x + 1];
    const int tn = (int) tiles[3 * tg.x + 2];
    const int m0 = tg.y * TILE;
    const int tm = min((int) TILE, (int) a.M - m0);
    auto tB = tensor((device half *) Xg + (ulong) r0 * a.K, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.K}));
    auto tA = tensor((device half *) W + ((ulong) e * a.M + m0) * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TILE, TILE, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    mm.run(tB, tA, cT);
    auto tD = tensor(H + (ulong) r0 * a.M + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.M}));
    cT.store(tD);
}

// ------------------------------------------------------------------------------------------------
// Metal 4.1 INT8 Neural Accelerator GEMMs (~120 TOPS) + 2-pass Orthogonal Hadamard
// ------------------------------------------------------------------------------------------------

static inline float4 rad4_sign(uint base_idx, uint salt) {
    uint4 idx = uint4(base_idx) + uint4(0, 1, 2, 3);
    uint4 h = (idx ^ salt) * 2654435761u;
    h ^= h >> 16;
    return select(float4(1.0f), float4(-1.0f), (h & 1u) != 0u);
}

static inline float4 fwht128_sg(float4 v, ushort lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y, a2 = v.z + v.w, a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    #pragma unroll
    for (ushort d = 1; d < 32; d <<= 1) {
        float4 o = simd_shuffle_xor(v, d);
        v = (lane & d) ? (o - v) : (v + o);
    }
    return v * 0.08838834764831845f; // 1 / sqrt(128)
}

// 1-pass orthogonal block-128 Hadamard + symmetric INT8 quantization (zero smem, 1 barrier, exact 3 blocks/SG).
// NSG = 6 (192 threads) for D=2304 (18 blocks); NSG = 8 (256 threads) for DQ=3072 (24 blocks).
template <uint NSG>
static inline void had1_quant_from_regs(thread float4 * vals, ushort sg, ushort lane,
                                        threadgroup float * smx, device int8_t * dstQ, device float * dstS) {
    float mx = 0.0f;
    #pragma unroll
    for (uint cnt = 0; cnt < 3u; ++cnt) {
        const uint b = sg + cnt * NSG;
        float4 v = fwht128_sg(vals[cnt] * rad4_sign(b * 128u + uint(lane) * 4u, 0u), lane);
        vals[cnt] = v;
        const float4 av = abs(v);
        mx = max(mx, max(max(av.x, av.y), max(av.z, av.w)));
    }
    mx = simd_max(mx);
    if (lane == 0) smx[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmx = max(max(smx[0], smx[1]), smx[2]);
    gmx = max(gmx, max(max(smx[3], smx[4]), smx[5]));
    if (NSG == 8u) gmx = max(gmx, max(smx[6], smx[7]));
    const float sc = gmx * (1.0f / 127.0f);
    const float inv = gmx > 0.0f ? (127.0f / gmx) : 0.0f;
    if (sg == 0 && lane == 0) *dstS = sc;
    device packed_char4 * dp = (device packed_char4 *) dstQ;
    #pragma unroll
    for (uint cnt = 0; cnt < 3u; ++cnt) {
        const uint b = sg + cnt * NSG;
        dp[b * 32u + uint(lane)] = char4(rint(clamp(vals[cnt] * inv, -127.0f, 127.0f)));
    }
}

struct HadQArgs { uint rows; uint K; uint lds; uint pad; };

// FP16 [rows x K] -> 1-pass Hadamard-INT8 [rows x K] + per-row float scales (192 thr for D=2304, 256 thr for DQ=3072)
kernel void k_had_quant_h(constant HadQArgs & a, device const half * src, device int8_t * dstQ, device float * dstS,
                          uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float smx[8];
    const uint r = tg.x;
    device const half4 * sp = (device const half4 *)(src + (ulong) r * a.lds);
    float4 vals[3];
    if (a.K == D) {
        #pragma unroll
        for (uint cnt = 0; cnt < 3u; ++cnt) vals[cnt] = float4(sp[(sg + cnt * 6u) * 32u + uint(lane)]);
        had1_quant_from_regs<6u>(vals, sg, lane, smx, dstQ + (ulong) r * a.K, dstS + r);
    } else {
        #pragma unroll
        for (uint cnt = 0; cnt < 3u; ++cnt) vals[cnt] = float4(sp[(sg + cnt * 8u) * 32u + uint(lane)]);
        had1_quant_from_regs<8u>(vals, sg, lane, smx, dstQ + (ulong) r * a.K, dstS + r);
    }
}

template <int TN, int NSG>
static inline void run_gemm_i8(constant GemmArgs & a, device int8_t * Bp, device const float * sx,
                               device int8_t * Ap, device const float * sw, device float * Cp,
                               uint3 tg, ushort tid, threadgroup float * tsw, threadgroup float * tsx) {
    const int n0 = tg.y * TN, m0 = tg.x * 128;
    const int tn = min(TN, (int) a.N - n0), tm = min(128, (int) a.M - m0);
    const int K = (int) a.K;
    if (tid < 128) tsw[tid] = ((int) tid < tm) ? sw[m0 + tid] : 0.0f;
    if (tid < TN)  tsx[tid] = ((int) tid < tn) ? sx[n0 + tid] : 0.0f;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TN, 128, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<NSG>> mm;
    auto tB = tensor(Bp + (ulong) n0 * a.ldb, dextents<int32_t, 2>(K, tn), array<int, 2>({1, (int) a.ldb}));
    auto tA = tensor(Ap + (ulong) m0 * K, dextents<int32_t, 2>(K, tm), array<int, 2>({1, K}));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), int32_t>();
    mm.run(tB, tA, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto cF = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();
    #pragma unroll
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        // the validity test has to stay: without it the result depends on how a batch is cut into tiles
        // (an extended prompt then differs from a fresh one, see --cachetest)
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            cF[i] = float(cT[i]) * (tsw[min((ushort) idx[0], (ushort) 127)] * tsx[min((ushort) idx[1], (ushort) (TN - 1))]);
        }
    }
    auto tD = tensor(Cp + (ulong) n0 * a.ldc + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.ldc}));
    cF.store(tD);
}

kernel void k_gemm_i8(constant GemmArgs & a, device int8_t * Bp, device const float * sx,
                      device int8_t * Ap, device const float * sw, device float * Cp,
                      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tsw[128], tsx[128];
    run_gemm_i8<128, 8>(a, Bp, sx, Ap, sw, Cp, tg, tid, tsw, tsx);
}

kernel void k_gemm_i8_64(constant GemmArgs & a, device int8_t * Bp, device const float * sx,
                         device int8_t * Ap, device const float * sw, device float * Cp,
                         uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tsw[128], tsx[64];
    run_gemm_i8<64, 4>(a, Bp, sx, Ap, sw, Cp, tg, tid, tsw, tsx);
}

// Per-expert INT8 GEMM (TNx128 tile) writing bfloat intermediates (halves MoE DRAM traffic with FP32 range).
template <int TN, int NSG>
static inline void run_gemm_moe_i8(constant MoeArgs & a, device int8_t * Xg, device const float * xSc,
                                   device int8_t * W, device const float * wSc, device bfloat * H, device const uint * tiles,
                                   uint3 tg, ushort tid, threadgroup float * tsw, threadgroup float * tsx) {
    // Strict floating point: the compiler may otherwise reorder the scale products below differently from one
    // element of a tile to the next.  A token's place in its tile varies between runs, so the same prompt then
    // rounds differently, and near-tied expert choices turn that into visibly different logits.
    #pragma METAL fp math_mode(safe)
    const uint e = tiles[3 * tg.x], r0 = tiles[3 * tg.x + 1];
    const int tn = (int) tiles[3 * tg.x + 2];
    const int m0 = tg.y * 128;
    const int tm = min(128, (int) a.M - m0);
    if (tid < 128) tsw[tid] = ((int) tid < tm) ? wSc[(ulong) e * a.M + m0 + tid] : 0.0f;
    if (tid < TN)  tsx[tid] = ((int) tid < tn) ? xSc[r0 + tid] : 0.0f;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TN, 128, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<NSG>> mm;
    auto tB = tensor(Xg + (ulong) r0 * a.K, dextents<int32_t, 2>((int) a.K, tn), array<int, 2>({1, (int) a.K}));
    auto tA = tensor(W + ((ulong) e * a.M + m0) * a.K, dextents<int32_t, 2>((int) a.K, tm), array<int, 2>({1, (int) a.K}));
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), int32_t>();
    mm.run(tB, tA, cT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto cB = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA), bfloat>();
    #pragma unroll
    for (ushort i = 0; i < cT.get_capacity(); ++i) {
        // the validity test has to stay: without it the result depends on how a batch is cut into tiles
        // (an extended prompt then differs from a fresh one, see --cachetest)
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            cB[i] = bfloat(float(cT[i]) * (tsw[min((ushort) idx[0], (ushort) 127)] * tsx[min((ushort) idx[1], (ushort) (TN - 1))]));
        }
    }
    auto tD = tensor(H + (ulong) r0 * a.M + m0, dextents<int32_t, 2>(tm, tn), array<int, 2>({1, (int) a.M}));
    cB.store(tD);
}

kernel void k_gemm_moe_i8(constant MoeArgs & a, device int8_t * Xg, device const float * xSc,
                          device int8_t * W, device const float * wSc, device bfloat * H, device const uint * tiles,
                          uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tsw[128], tsx[64];
    run_gemm_moe_i8<64, 4>(a, Xg, xSc, W, wSc, H, tiles, tg, tid, tsw, tsx);
}

// ------------------------------------------------------------------------------------------------
// per-token kernels (prompt processing): 288 threads (9 SIMD groups) per token, 2 x float4 per
// thread (288 * 8 = 2304 = D), keeping vectors in registers for a single global memory pass.
// ------------------------------------------------------------------------------------------------

#define KTGW 288
#define KTGSG 9
#define KRMAX 24

static inline void k_tg_reduce(thread float * v, const uint nv, threadgroup float * part, threadgroup float * tot,
                               const ushort sg, const ushort tis) {
    for (uint k = 0; k < nv; ++k) {
        const float s = simd_sum(v[k]);
        if (tis == 0) part[sg * KRMAX + k] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && tis < nv) {
        float t = 0;
        for (uint g = 0; g < KTGSG; ++g) t += part[g * KRMAX + tis];
        tot[tis] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < nv; ++k) v[k] = tot[k];
}

struct EmbedArgs { uint N; float eps; };

// a token id below zero is an image row: img[n] is its embedding, used as it is (no normalisation)
kernel void k_embed(constant EmbedArgs & a, device const int * tok, device const half * emb, device const float * w,
                    device const float * img, device float * cur,
                    uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[KTGSG * KRMAX];
    threadgroup float tot[KRMAX];
    const uint n = tg.x;
    const uint i0 = ti, i1 = ti + KTGW;
    device float4 * o = (device float4 *)(cur + (ulong) n * D);
    if (tok[n] < 0) {
        device const float4 * im = (device const float4 *)(img + (ulong) n * D);
        o[i0] = im[i0]; o[i1] = im[i1];
        return;
    }
    device const half4 * e = (device const half4 *)(emb + (ulong) tok[n] * D);
    const float4 e0 = float4(e[i0]), e1 = float4(e[i1]);
    float v[1] = {dot(e0, e0) + dot(e1, e1)};
    k_tg_reduce(v, 1, part, tot, sg, tis);
    const float inv = 1.0f / sqrt(v[0] / D + a.eps);
    device const float4 * wp = (device const float4 *) w;
    o[i0] = e0 * inv * wp[i0];
    o[i1] = e1 * inv * wp[i1];
}

// Loop counts of specialized kernels are function constants: the host builds one specialised
// pipeline per combination, so the compiler can fully unroll and keep everything in registers.
constant uint FC_S [[function_constant(0)]];      // number of mixed block states
constant uint FC_Q [[function_constant(1)]];      // number of queries
constant uint FC_MODE [[function_constant(2)]];   // mix mode / MoeFmt
constant uint FC_NJ [[function_constant(3)]];     // number of parallel inputs (d_norm, d_gate_in)

// rms-normalize rows of src into half dst (no weight) for FP16 bNB in prompt processing
struct NormArgs { uint N; float eps; };

kernel void k_norm_store(constant NormArgs & a, device const float * src, device half * dst,
                         uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[KTGSG * KRMAX];
    threadgroup float tot[KRMAX];
    const uint i0 = ti, i1 = ti + KTGW;
    device const float4 * x = (device const float4 *)(src + (ulong) tg.x * D);
    device half4 * o = (device half4 *)(dst + (ulong) tg.x * D);
    const float4 x0 = x[i0], x1 = x[i1];
    float v[1] = {dot(x0, x0) + dot(x1, x1)};
    k_tg_reduce(v, 1, part, tot, sg, tis);
    const float inv = 1.0f / sqrt(v[0] / D + a.eps);
    o[i0] = half4(x0 * inv);
    o[i1] = half4(x1 * inv);
}

// depth mix + norm (function-constant specialized on FC_S, FC_Q, FC_MODE; reads FP16 NB):
//   FC_MODE 0: out = rmsnorm(cur) * w                               (FC_Q == 1)
//   FC_MODE 1: out[q] = rmsnorm(mix_q(states, cur)) * w[q]
//   FC_MODE 2: outH[q] = half(mix_q(states, cur))                   (raw, half)
// mix_q = sum_s p[s] * state_s, p = softmax_s(<state_s, query_q> * qscale), states = normalized blocks + rmsnorm(cur)
struct MixArgs {
    uint N; uint nStates; uint nq; uint mode;
    uint slot0; uint slot1; uint slot2; uint slot3;
    uint nbStride;      // elements between NB slots
    uint outStride;     // elements between per-query outputs
    uint wantF32;       // also write the normalized result as f32 (query 0 only) to outF
    float eps; float mixEps; float qscale;
    uint wStride;       // elements between per-query norm weights (0 = shared)
    uint scStride;      // floats between per-query INT8 scale arrays (for k_mix_norm_i8)
};

kernel void k_mix_norm(constant MixArgs & a, device const float * cur, device const half * NB, device const float * queries,
                       device const float * normw, device half * outH, device float * outF,
                       uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[KTGSG * KRMAX];
    threadgroup float tot[KRMAX];
    const uint n = tg.x;
    const uint i0 = ti, i1 = ti + KTGW;
    device const float4 * cp = (device const float4 *)(cur + (ulong) n * D);
    const float4 c0 = cp[i0], c1 = cp[i1];
    if (FC_MODE == 0u) {
        float v[1] = {dot(c0, c0) + dot(c1, c1)};
        k_tg_reduce(v, 1, part, tot, sg, tis);
        const float inv = 1.0f / sqrt(v[0] / D + a.eps);
        device const float4 * wp = (device const float4 *) normw;
        const float4 y0 = c0 * inv * wp[i0], y1 = c1 * inv * wp[i1];
        device half4 * o = (device half4 *)(outH + (ulong) n * D);
        o[i0] = half4(y0); o[i1] = half4(y1);
        if (a.wantF32) {
            device float4 * of = (device float4 *)(outF + (ulong) n * D);
            of[i0] = y0; of[i1] = y1;
        }
        return;
    }
    const uint slots[4] = {a.slot0, a.slot1, a.slot2, a.slot3};
    half4 st0[4], st1[4];
    #pragma unroll
    for (uint s = 0; s < FC_S; ++s) {
        device const half4 * sp = (device const half4 *)(NB + (ulong) slots[s] * a.nbStride + (ulong) n * D);
        st0[s] = sp[i0]; st1[s] = sp[i1];
    }
    float v[KRMAX];
    v[0] = dot(c0, c0) + dot(c1, c1);
    #pragma unroll
    for (uint q = 0; q < FC_Q; ++q) {
        device const float4 * qp = (device const float4 *)(queries + q * D);
        const float4 q0 = qp[i0], q1 = qp[i1];
        v[1 + q] = dot(c0, q0) + dot(c1, q1);
        #pragma unroll
        for (uint s = 0; s < FC_S; ++s) v[1 + FC_Q + s * FC_Q + q] = dot(float4(st0[s]), q0) + dot(float4(st1[s]), q1);
    }
    k_tg_reduce(v, 1 + FC_Q + FC_S * FC_Q, part, tot, sg, tis);
    const float inv = 1.0f / sqrt(v[0] / D + a.mixEps);
    float pc[4];
    float ps[4][4];
    #pragma unroll
    for (uint q = 0; q < FC_Q; ++q) {
        const float lc = v[1 + q] * inv * a.qscale;
        float mx = lc;
        float ls[4];
        #pragma unroll
        for (uint s = 0; s < FC_S; ++s) { ls[s] = v[1 + FC_Q + s * FC_Q + q] * a.qscale; mx = max(mx, ls[s]); }
        float den = exp(lc - mx);
        pc[q] = den;
        #pragma unroll
        for (uint s = 0; s < FC_S; ++s) { ps[s][q] = exp(ls[s] - mx); den += ps[s][q]; }
        pc[q] = pc[q] / den * inv;
        #pragma unroll
        for (uint s = 0; s < FC_S; ++s) ps[s][q] /= den;
    }
    if (FC_MODE == 2u) {
        #pragma unroll
        for (uint q = 0; q < FC_Q; ++q) {
            float4 a0 = pc[q] * c0, a1 = pc[q] * c1;
            #pragma unroll
            for (uint s = 0; s < FC_S; ++s) { a0 += ps[s][q] * float4(st0[s]); a1 += ps[s][q] * float4(st1[s]); }
            device half4 * oh = (device half4 *)(outH + (ulong) q * a.outStride + (ulong) n * D);
            oh[i0] = half4(a0); oh[i1] = half4(a1);
        }
        return;
    }
    float4 m0[4], m1[4];
    float ss2[4];
    #pragma unroll
    for (uint q = 0; q < FC_Q; ++q) {
        float4 a0 = pc[q] * c0, a1 = pc[q] * c1;
        #pragma unroll
        for (uint s = 0; s < FC_S; ++s) { a0 += ps[s][q] * float4(st0[s]); a1 += ps[s][q] * float4(st1[s]); }
        m0[q] = a0; m1[q] = a1;
        ss2[q] = dot(a0, a0) + dot(a1, a1);
    }
    k_tg_reduce(ss2, FC_Q, part, tot, sg, tis);
    #pragma unroll
    for (uint q = 0; q < FC_Q; ++q) {
        const float inv2 = 1.0f / sqrt(ss2[q] / D + a.eps);
        device const float4 * wp = (device const float4 *)(normw + q * a.wStride);
        const float4 y0 = m0[q] * inv2 * wp[i0], y1 = m1[q] * inv2 * wp[i1];
        device half4 * oh = (device half4 *)(outH + (ulong) q * a.outStride + (ulong) n * D);
        oh[i0] = half4(y0); oh[i1] = half4(y1);
        if (a.wantF32 && q == 0) {
            device float4 * of = (device float4 *)(outF + (ulong) n * D);
            of[i0] = y0; of[i1] = y1;
        }
    }
}

// 6-SG (192-thread) reduction matching 1-pass Hadamard layout for D=2304 (18 blocks = 6 SG x 3 blocks)
static inline void tg_reduce6(thread float * v, const uint nv, threadgroup float * part, threadgroup float * tot,
                              const ushort sg, const ushort lane) {
    for (uint k = 0; k < nv; ++k) {
        const float s = simd_sum(v[k]);
        if (lane == 0) part[sg * KRMAX + k] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < nv) {
        float t = 0;
        for (uint g = 0; g < 6; ++g) t += part[g * KRMAX + lane];
        tot[lane] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < nv; ++k) v[k] = tot[k];
}

// Fused depth mix + RMSNorm + 1-pass Hadamard-INT8 quantization (192 threads/token = 6 SG x 3 blocks, zero smem).
// Function-constant specialized on FC_S, FC_Q, FC_MODE; reads FP16 NB (halves DRAM reads + register pressure).
kernel void k_mix_norm_i8(constant MixArgs & a, device const float * cur, device const half * NB, device const float * queries,
                          device const float * normw, device int8_t * dstQ, device float * dstS, device float * outF,
                          uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[6 * KRMAX];
    threadgroup float tot[KRMAX];
    threadgroup float smx[6];
    const uint n = tg.x;
    device const float4 * cp = (device const float4 *)(cur + (ulong) n * D);
    float4 c[3];
    float ss0 = 0;
    #pragma unroll
    for (uint cnt = 0; cnt < 3u; ++cnt) {
        const uint b = sg + cnt * 6u;
        const float4 v = cp[b * 32u + uint(lane)];
        c[cnt] = v;
        ss0 += dot(v, v);
    }
    if (FC_MODE == 0u) {
        float v[1] = {ss0};
        tg_reduce6(v, 1, part, tot, sg, lane);
        const float inv = 1.0f / sqrt(v[0] / D + a.eps);
        device const float4 * wp = (device const float4 *) normw;
        device float4 * of = a.wantF32 ? (device float4 *)(outF + (ulong) n * D) : nullptr;
        #pragma unroll
        for (uint cnt = 0; cnt < 3u; ++cnt) {
            const uint idx = (sg + cnt * 6u) * 32u + uint(lane);
            const float4 y = c[cnt] * inv * wp[idx];
            c[cnt] = y;
            if (a.wantF32) of[idx] = y;
        }
        had1_quant_from_regs<6u>(c, sg, lane, smx, dstQ + (ulong) n * D, dstS + n);
        return;
    }
    const uint slots[4] = {a.slot0, a.slot1, a.slot2, a.slot3};
    half4 st[4][3];
    #pragma unroll
    for (uint s = 0; s < FC_S; ++s) {
        device const half4 * sp = (device const half4 *)(NB + (ulong) slots[s] * a.nbStride + (ulong) n * D);
        #pragma unroll
        for (uint cnt = 0; cnt < 3u; ++cnt) st[s][cnt] = sp[(sg + cnt * 6u) * 32u + uint(lane)];
    }
    float v[KRMAX];
    v[0] = ss0;
    #pragma unroll
    for (uint q = 0; q < FC_Q; ++q) {
        device const float4 * qp = (device const float4 *)(queries + q * D);
        float dc = 0;
        float ds[4] = {0, 0, 0, 0};
        #pragma unroll
        for (uint cnt = 0; cnt < 3u; ++cnt) {
            const float4 qv = qp[(sg + cnt * 6u) * 32u + uint(lane)];
            dc += dot(c[cnt], qv);
            #pragma unroll
            for (uint s = 0; s < FC_S; ++s) ds[s] += dot(float4(st[s][cnt]), qv);
        }
        v[1 + q] = dc;
        #pragma unroll
        for (uint s = 0; s < FC_S; ++s) v[1 + FC_Q + s * FC_Q + q] = ds[s];
    }
    tg_reduce6(v, 1 + FC_Q + FC_S * FC_Q, part, tot, sg, lane);
    const float inv = 1.0f / sqrt(v[0] / D + a.mixEps);
    float pc[4];
    float ps[4][4];
    #pragma unroll
    for (uint q = 0; q < FC_Q; ++q) {
        const float lc = v[1 + q] * inv * a.qscale;
        float mx = lc;
        float ls[4];
        #pragma unroll
        for (uint s = 0; s < FC_S; ++s) { ls[s] = v[1 + FC_Q + s * FC_Q + q] * a.qscale; mx = max(mx, ls[s]); }
        float den = exp(lc - mx);
        pc[q] = den;
        #pragma unroll
        for (uint s = 0; s < FC_S; ++s) { ps[s][q] = exp(ls[s] - mx); den += ps[s][q]; }
        pc[q] = pc[q] / den * inv;
        #pragma unroll
        for (uint s = 0; s < FC_S; ++s) ps[s][q] /= den;
    }
    #pragma unroll
    for (uint q = 0; q < FC_Q; ++q) {
        if (q > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 m[3];
        float ss2[1] = {0};
        #pragma unroll
        for (uint cnt = 0; cnt < 3u; ++cnt) {
            float4 acc = pc[q] * c[cnt];
            #pragma unroll
            for (uint s = 0; s < FC_S; ++s) acc += ps[s][q] * float4(st[s][cnt]);
            m[cnt] = acc;
            ss2[0] += dot(acc, acc);
        }
        tg_reduce6(ss2, 1, part, tot, sg, lane);
        const float inv2 = 1.0f / sqrt(ss2[0] / D + a.eps);
        device const float4 * wp = (device const float4 *)(normw + q * a.wStride);
        device float4 * of = (a.wantF32 && q == 0) ? (device float4 *)(outF + (ulong) n * D) : nullptr;
        #pragma unroll
        for (uint cnt = 0; cnt < 3u; ++cnt) {
            const uint idx = (sg + cnt * 6u) * 32u + uint(lane);
            const float4 y = m[cnt] * inv2 * wp[idx];
            m[cnt] = y;
            if (a.wantF32 && q == 0) of[idx] = y;
        }
        had1_quant_from_regs<6u>(m, sg, lane, smx,
                                 dstQ + (ulong) q * a.outStride + (ulong) n * D,
                                 dstS + (ulong) q * a.scStride + n);
    }
}

// loop controller, step 1: gate input [rmsnorm(x) ; rmsnorm(msg)] (half, 2*D per token), reading half x/msg
kernel void k_ctrl_gate_in(constant NormArgs & a, device const half * x, device const half * msg, device half * out,
                           uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[KTGSG * KRMAX];
    threadgroup float tot[KRMAX];
    const uint n = tg.x;
    const uint i0 = ti, i1 = ti + KTGW;
    device const half4 * xp = (device const half4 *)(x + (ulong) n * D);
    device const half4 * mp = (device const half4 *)(msg + (ulong) n * D);
    const float4 x0 = float4(xp[i0]), x1 = float4(xp[i1]), m0 = float4(mp[i0]), m1 = float4(mp[i1]);
    float v[2] = {dot(x0, x0) + dot(x1, x1), dot(m0, m0) + dot(m1, m1)};
    k_tg_reduce(v, 2, part, tot, sg, tis);
    const float inv1 = 1.0f / sqrt(v[0] / D + a.eps), inv2 = 1.0f / sqrt(v[1] / D + a.eps);
    device half4 * o0 = (device half4 *)(out + (ulong) n * 2 * D);
    device half4 * o1 = (device half4 *)(out + (ulong) n * 2 * D + D);
    o0[i0] = half4(x0 * inv1); o0[i1] = half4(x1 * inv1);
    o1[i0] = half4(m0 * inv2); o1[i1] = half4(m1 * inv2);
}

// Batched loop controller gate_in for all 3 attention controllers (j=0,1,2), reading half x/msg.
struct CtrlGate3Args { uint N; uint xStride; uint msgStride; uint gateStride; float eps; uint pad0; uint pad1; uint pad2; };

kernel void k_ctrl_gate_in_3(constant CtrlGate3Args & a, device const half * x, device const half * msg, device half * out,
                             uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]], ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[KTGSG * KRMAX];
    threadgroup float tot[KRMAX];
    const uint n = tg.x;
    const uint i0 = ti, i1 = ti + KTGW;
    const bool sharedX = a.xStride == 0;
    float4 m0[3], m1[3];
    float v[6];
    for (uint j = 0; j < 3; ++j) {
        device const half4 * mp = (device const half4 *)(msg + (ulong) j * a.msgStride + (ulong) n * D);
        m0[j] = float4(mp[i0]); m1[j] = float4(mp[i1]);
        v[j] = dot(m0[j], m0[j]) + dot(m1[j], m1[j]);
    }
    if (sharedX) {
        device const half4 * xp = (device const half4 *)(x + (ulong) n * D);
        const float4 x0 = float4(xp[i0]), x1 = float4(xp[i1]);
        v[3] = dot(x0, x0) + dot(x1, x1);
        k_tg_reduce(v, 4, part, tot, sg, tis);
        const float invx = 1.0f / sqrt(v[3] / D + a.eps);
        const half4 hx0 = half4(x0 * invx), hx1 = half4(x1 * invx);
        for (uint j = 0; j < 3; ++j) {
            const float invm = 1.0f / sqrt(v[j] / D + a.eps);
            device half4 * o0 = (device half4 *)(out + (ulong) j * a.gateStride + (ulong) n * 2 * D);
            device half4 * o1 = o0 + D / 4;
            o0[i0] = hx0; o0[i1] = hx1;
            o1[i0] = half4(m0[j] * invm); o1[i1] = half4(m1[j] * invm);
        }
    } else {
        float4 x0[3], x1[3];
        for (uint j = 0; j < 3; ++j) {
            device const half4 * xp = (device const half4 *)(x + (ulong) j * a.xStride + (ulong) n * D);
            x0[j] = float4(xp[i0]); x1[j] = float4(xp[i1]);
            v[3 + j] = dot(x0[j], x0[j]) + dot(x1[j], x1[j]);
        }
        k_tg_reduce(v, 6, part, tot, sg, tis);
        for (uint j = 0; j < 3; ++j) {
            const float invx = 1.0f / sqrt(v[3 + j] / D + a.eps);
            const float invm = 1.0f / sqrt(v[j] / D + a.eps);
            device half4 * o0 = (device half4 *)(out + (ulong) j * a.gateStride + (ulong) n * 2 * D);
            device half4 * o1 = o0 + D / 4;
            o0[i0] = half4(x0[j] * invx); o0[i1] = half4(x1[j] * invx);
            o1[i0] = half4(m0[j] * invm); o1[i1] = half4(m1[j] * invm);
        }
    }
}

// loop controller, step 2: x' = x - tanh(forget) * x + tanh(gain) * msg, then rmsnorm(x') * w (reading half x/msg)
struct CtrlArgs { uint N; float eps; uint wantF32; uint pad; };

kernel void k_ctrl_apply_norm(constant CtrlArgs & a, device const half * x, device const half * msg, device const half * GF,
                              device const float * normw, device half * outH, device float * outF,
                              uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]], ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[KTGSG * KRMAX];
    threadgroup float tot[KRMAX];
    const uint n = tg.x;
    const uint i0 = ti, i1 = ti + KTGW;
    device const half4 * xp = (device const half4 *)(x + (ulong) n * D);
    device const half4 * mp = (device const half4 *)(msg + (ulong) n * D);
    device const half4 * gg = (device const half4 *)(GF + (ulong) n * 2 * D);
    device const half4 * gf = (device const half4 *)(GF + (ulong) n * 2 * D + D);
    const float4 x0 = float4(xp[i0]), x1 = float4(xp[i1]);
    const float4 y0 = x0 - tanh(float4(gf[i0])) * x0 + tanh(float4(gg[i0])) * float4(mp[i0]);
    const float4 y1 = x1 - tanh(float4(gf[i1])) * x1 + tanh(float4(gg[i1])) * float4(mp[i1]);
    float v[1] = {dot(y0, y0) + dot(y1, y1)};
    k_tg_reduce(v, 1, part, tot, sg, tis);
    const float inv = 1.0f / sqrt(v[0] / D + a.eps);
    device const float4 * wp = (device const float4 *) normw;
    const float4 r0 = y0 * inv * wp[i0], r1 = y1 * inv * wp[i1];
    device half4 * oh = (device half4 *)(outH + (ulong) n * D);
    oh[i0] = half4(r0); oh[i1] = half4(r1);
    if (a.wantF32) {
        device float4 * of = (device float4 *)(outF + (ulong) n * D);
        of[i0] = r0; of[i1] = r1;
    }
}

// Fused loop controller apply + RMSNorm + 1-pass Hadamard-INT8 quantization (192 threads = 6 SG x 3 blocks, zero smem).
kernel void k_ctrl_apply_norm_i8(constant CtrlArgs & a, device const half * x, device const half * msg, device const half * GF,
                                 device const float * normw, device int8_t * dstQ, device float * dstS, device float * outF,
                                 uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[6 * KRMAX];
    threadgroup float tot[KRMAX];
    threadgroup float smx[6];
    const uint n = tg.x;
    device const half4 * xp = (device const half4 *)(x + (ulong) n * D);
    device const half4 * mp = (device const half4 *)(msg + (ulong) n * D);
    device const half4 * gg = (device const half4 *)(GF + (ulong) n * 2 * D);
    device const half4 * gf = (device const half4 *)(GF + (ulong) n * 2 * D + D);
    float4 y[3];
    float ss = 0;
    #pragma unroll
    for (uint cnt = 0; cnt < 3u; ++cnt) {
        const uint idx = (sg + cnt * 6u) * 32u + uint(lane);
        const float4 xv = float4(xp[idx]);
        const float4 v = xv - tanh(float4(gf[idx])) * xv + tanh(float4(gg[idx])) * float4(mp[idx]);
        y[cnt] = v;
        ss += dot(v, v);
    }
    float vr[1] = {ss};
    tg_reduce6(vr, 1, part, tot, sg, lane);
    const float inv = 1.0f / sqrt(vr[0] / D + a.eps);
    device const float4 * wp = (device const float4 *) normw;
    device float4 * of = a.wantF32 ? (device float4 *)(outF + (ulong) n * D) : nullptr;
    #pragma unroll
    for (uint cnt = 0; cnt < 3u; ++cnt) {
        const uint idx = (sg + cnt * 6u) * 32u + uint(lane);
        const float4 r = y[cnt] * inv * wp[idx];
        y[cnt] = r;
        if (a.wantF32) of[idx] = r;
    }
    had1_quant_from_regs<6u>(y, sg, lane, smx, dstQ + (ulong) n * D, dstS + n);
}

// Q and R post-processing: per-head scale + L2 clip (+ log position scale on full-attention layers)
struct PrepQArgs {
    uint N; uint pos0; uint PW; uint qCol; uint rCol;
    float qThr; float rThr; float tauAlpha; float tauFloor; uint useTau;
    float qScale; uint pad0; uint pad1; uint pad2; uint pad3; uint pad4;
};

static inline float pos_tau(uint pos, float alpha, float floorv) {
    return 1.0f + alpha * log(max(1.0f, float(pos + 1) / floorv));
}

kernel void k_prep_q(constant PrepQArgs & a, device const float * P, device const float * qclip, device const float * rclip,
                     device half * Qh, device float * Rc,
                     uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const uint n = tg.x;
    const float tau = a.useTau ? pos_tau(a.pos0 + n, a.tauAlpha, a.tauFloor) : 1.0f;
    device const float * row = P + (ulong) n * a.PW;
    for (uint h = 0; h < NH; ++h) {
        const uint o = h * DH + ti * 4;
        float4 v = float4(row[a.qCol + o], row[a.qCol + o + 1], row[a.qCol + o + 2], row[a.qCol + o + 3]) *
                   float4(qclip[o], qclip[o + 1], qclip[o + 2], qclip[o + 3]);
        const float ss = simd_sum(dot(v, v));
        // stored pre-scaled and grouped by KV head: QG[hk][n][g][DH], so the query heads that share a
        // KV head form one contiguous (N*GQA) x DH matrix
        const float s = a.qThr / max(sqrt(ss), a.qThr) * tau * a.qScale;
        device half * q = Qh + ((ulong) (h / GQA) * a.N + n) * (GQA * DH) + (h % GQA) * DH + ti * 4;
        v *= s;
        q[0] = half(v.x); q[1] = half(v.y); q[2] = half(v.z); q[3] = half(v.w);
    }
    for (uint h = 0; h < NH; ++h) {
        float4 v = 0;
        const uint o = h * NREL + ti * 4;
        if (ti < NREL / 4) {
            v = float4(row[a.rCol + o], row[a.rCol + o + 1], row[a.rCol + o + 2], row[a.rCol + o + 3]) *
                float4(rclip[o], rclip[o + 1], rclip[o + 2], rclip[o + 3]);
        }
        const float ss = simd_sum(dot(v, v));
        const float s = a.rThr / max(sqrt(ss), a.rThr) * tau;
        if (ti < NREL / 4) {
            device float * r = Rc + (ulong) n * NH * NREL + o;
            v *= s;
            r[0] = v.x; r[1] = v.y; r[2] = v.z; r[3] = v.w;
        }
    }
}

// K / V post-processing: causal short convolution (+ optional input-dependent taps), then per-head
// L2 clip (K) or rms norm (V), stored as half into the cache at the token's slot.
struct PrepKVArgs {
    uint N; uint pos0; uint PW; uint col; uint dynCol; uint useDyn;
    uint goff;          // channel offset of this group in the conv state
    uint isV;
    float thr; float eps; float invs;
    uint slotMask;      // ring mask for SWA caches, 0xffffffff for linear caches
    uint stStride;      // conv state row length (channels)
    uint pad0; uint pad1; uint pad2;
};

kernel void k_prep_kv(constant PrepKVArgs & a, device const float * P, device const float * convw, device const float * state,
                      device half * cache, uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const uint n = tg.x;
    const uint slot = (a.pos0 + n) & a.slotMask;
    device const float * row = P + (ulong) n * a.PW;
    for (uint hk = 0; hk < NKV; ++hk) {
        const uint c = hk * DH + ti * 4;
        float4 x[NCONV];   // x[j] = input at time t - j
        for (uint j = 0; j < NCONV; ++j) {
            if (n >= j) {
                device const float * r = P + (ulong) (n - j) * a.PW + a.col + c;
                x[j] = float4(r[0], r[1], r[2], r[3]);
            } else {
                device const float * r = state + (ulong) (NCONV - 1 - j + n) * a.stStride + a.goff + c;
                x[j] = float4(r[0], r[1], r[2], r[3]);
            }
        }
        float4 conv = 0;
        for (uint k = 0; k < 4; ++k) {
            device const float * w = convw + (c + k) * NCONV;
            float s = 0;
            for (uint j = 0; j < NCONV; ++j) s += w[NCONV - 1 - j] * x[j][k];
            conv[k] = s;
        }
        if (a.useDyn) {
            for (uint j = 0; j < NCONV; ++j) conv += row[a.dynCol + hk * NCONV + j] * x[j];
        }
        float4 y = (x[0] + conv) * a.invs;
        const float ss = simd_sum(dot(y, y));
        const float s = a.isV ? 1.0f / sqrt(ss / DH + a.eps) : a.thr / max(sqrt(ss), a.thr);
        y *= s;
        device half * o = cache + (ulong) slot * DKV + c;
        o[0] = half(y.x); o[1] = half(y.y); o[2] = half(y.z); o[3] = half(y.w);
    }
}

// causal short convolution + residual for attention / FFN outputs: 8 consecutive tokens per thread with
// sliding register window + float4 vector loads (cuts DRAM reads of X by ~3x, bit-identical FP32 math).
struct ConvArgs { uint N; uint C; uint goff; uint mode; float invs; uint ldx; uint xcol; uint stStride; };

kernel void k_conv_residual(constant ConvArgs & a, device const float * X, device const float * convw, device const float * state,
                            device float * cur, uint2 gid [[thread_position_in_grid]]) {
    // strict floating point: the unrolled steps must all round alike, or a token's result depends on its place in the batch
    #pragma METAL fp math_mode(safe)
    const uint c = gid.x * 4, n0 = gid.y * 8;
    if (n0 >= a.N || c >= a.C) return;
    // Transpose 4x4 conv weights for channels c..c+3 into lag-indexed float4s (wc[j] = weight for lag j)
    const float4 cw0 = *(device const float4 *)(convw + (c + 0) * NCONV);
    const float4 cw1 = *(device const float4 *)(convw + (c + 1) * NCONV);
    const float4 cw2 = *(device const float4 *)(convw + (c + 2) * NCONV);
    const float4 cw3 = *(device const float4 *)(convw + (c + 3) * NCONV);
    const float4 wc0 = float4(cw0.w, cw1.w, cw2.w, cw3.w);   // j=0 (lag 0)
    const float4 wc1 = float4(cw0.z, cw1.z, cw2.z, cw3.z);   // j=1 (lag 1)
    const float4 wc2 = float4(cw0.y, cw1.y, cw2.y, cw3.y);   // j=2 (lag 2)
    const float4 wc3 = float4(cw0.x, cw1.x, cw2.x, cw3.x);   // j=3 (lag 3)
    auto load_lag = [&](uint t, uint lag) -> float4 {
        if (t >= lag) return *(device const float4 *)(X + (ulong) (t - lag) * a.ldx + a.xcol + c);
        return *(device const float4 *)(state + (ulong) (NCONV - 1 - lag + t) * a.stStride + a.goff + c);
    };
    float4 x1 = load_lag(n0, 1);
    float4 x2 = load_lag(n0, 2);
    float4 x3 = load_lag(n0, 3);
    const uint nEnd = min(a.N, n0 + 8u);
    for (uint n = n0; n < nEnd; ++n) {
        const float4 x0 = *(device const float4 *)(X + (ulong) n * a.ldx + a.xcol + c);
        const float4 conv = wc0 * x0 + wc1 * x1 + wc2 * x2 + wc3 * x3;
        const float4 y = (x0 + conv) * a.invs;
        device float4 * o = (device float4 *)(cur + (ulong) n * a.C + c);
        if (a.mode) *o += y;
        else        *o  = y;
        x3 = x2; x2 = x1; x1 = x0;
    }
}

// new conv state = last NCONV-1 inputs of the sequence (taken from the batch, or the old state when the batch is short)
kernel void k_conv_state(constant ConvArgs & a, device const float * X, device const float * stIn, device float * stOut,
                         uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.y, c = gid.x;
    if (i >= NCONV - 1 || c >= a.C) return;
    const int t = (int) a.N - (NCONV - 1) + (int) i;
    stOut[(ulong) i * a.stStride + a.goff + c] =
        t >= 0 ? X[(ulong) t * a.ldx + a.xcol + c] : stIn[(ulong) (i + a.N) * a.stStride + a.goff + c];
}

// ------------------------------------------------------------------------------------------------
// attention (prompt processing): flash attention on Metal Performance Primitives matmul.
// One threadgroup (8 SIMD groups) per (32-query tile, head).  Per key tile: S = Q*K^T into threadgroup
// memory, online softmax per row across one SIMD group, P*V accumulated in a cooperative tensor.
// Key tiles are aligned in position space so that they are contiguous in the (ring) cache.
// ------------------------------------------------------------------------------------------------

struct AttnArgs {
    uint N; uint pos0; uint swa; uint slotMask; uint window; uint extent;
    float scale; uint PW; uint sinkCol; uint gateCol; uint pad0; uint pad1;
};

#ifndef AQ
#define AQ 32
#endif
#ifndef AC
#define AC 128
#endif
#define ANSG 8
#define ANQ (AQ / ANSG)

// Prefill flash attention on MPP matmul (AQ=32, AC=128) with exact FP32 relative-position bias staged
// in threadgroup memory (eliminates the 1.6 GB bT table).  ss and sp share the same 16 KB union so
// exact FP32 sRel[160 x 16] fits in 28.8 KB total TG memory.  Grid is (NH, ceil(N/AQ)) so the 3 GQA
// heads of each query tile launch side-by-side and share K/V in L2.
// Prompt flash attention on Metal 4.1 MPP matmul (AC=128, AQ_T in {32, 64}):
// in-place half score/prob staging (3 barriers/tile on interior fast path), exact FP32 sRel, fast::exp2.
#define LOG2E 1.4426950408889634f

template <int AQ_T, int NREL_T>
static inline void run_attn_mpp(constant AttnArgs & a, device const half * QG, device const half * Kc, device const half * Vc,
                                device const float * Rc, device const float * relbias, device const float * P, device half * Out,
                                uint3 tg, ushort tiisg, ushort sgitg,
                                threadgroup half * sp, threadgroup half4 * sR, threadgroup half4 * sRel,
                                threadgroup float * sr, threadgroup int * sf) {
    // Which of the three softmax branches below handles a chunk depends on where the batch starts, so they have to round
    // alike: same positions per thread, same order of operations, strict floating point (see --cachetest).
    #pragma METAL fp math_mode(safe)
    constexpr int ANQ_T = AQ_T / ANSG;
    const uint h = tg.x, q0 = tg.y * AQ_T, hk = h / GQA;
    const ushort tiitg = sgitg * SW + tiisg;
    const uint nq = min((uint) AQ_T, a.N - q0);
    const uint pFirst = a.pos0 + q0, pLast = pFirst + nq - 1;

    if (tiitg < nq * (NREL / 4)) {
        const uint j = tiitg / (NREL / 4), k = tiitg % (NREL / 4);
        sR[tiitg] = half4(((device const float4 *) (Rc + ((ulong) (q0 + j) * NH + h) * NREL))[k]);
    }

    float M[ANQ_T], S[ANQ_T];
    for (uint jj = 0; jj < ANQ_T; ++jj) { M[jj] = -FLT_MAX / 2; S[jj] = 0; }

    auto tq = tensor((device half *) QG + ((ulong) hk * a.N + q0) * (GQA * DH) + (h % GQA) * DH,
                     dextents<int32_t, 2>(DH, (int) nq), array<int, 2>({1, GQA * DH}));
    auto tp = tensor(sp, dextents<int32_t, 2>(AC, (int) nq), array<int, 2>({1, AC}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ_T, AC, DH, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<ANSG>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ_T, DH, AC, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<ANSG>> mm_pv;

    auto tv0 = tensor((device half *) Vc, extents<int32_t, DH, AC>(), array<int, 2>({1, DKV}));
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) co[i] = 0.0f;
    }
    if (tiitg == 0) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint loFirst = (a.swa && pFirst >= a.window) ? pFirst - (a.window - 1) : 0;
    const uint loLast  = (a.swa && pLast  >= a.window) ? pLast  - (a.window - 1) : 0;
    int it = 0;
    for (uint kb = (loFirst / AC) * AC; kb <= pLast; kb += AC) {
        ++it;
        const ulong slot = kb & a.slotMask;
        {
            auto tk = tensor((device half *) Kc + slot * DKV + hk * DH, extents<int32_t, DH, AC>(), array<int, 2>({1, DKV}));
            mm_qk.run(tq, tk, tp);
        }
        const bool allValid = (!a.swa) && (kb + AC - 1 <= pFirst);
        const bool noRel = (pFirst >= a.extent) && (kb + AC - 1 <= pFirst - a.extent);
        const bool swaInterior = (kb >= loLast) && (kb + AC - 1 <= pFirst) && (pLast - kb < a.extent);
        const uint dBase = (pFirst > kb + AC - 1) ? (pFirst - (kb + AC - 1)) : 0u;
        if (!noRel && dBase < a.extent) {
            const uint nRel = min((uint) NREL_T, a.extent - dBase);
            device const float4 * rbSrc = (device const float4 *) (relbias + (ulong) dBase * NREL);
            for (uint idx = tiitg; idx < nRel * (NREL / 4); idx += ANSG * SW) sRel[idx] = half4(rbSrc[idx]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (allValid && noRel) {
            for (uint jj = 0; jj < ANQ_T; ++jj) {
                const uint j = jj * ANSG + sgitg;
                if (j >= nq) { if (tiisg == 0) sr[j] = 1.0f; continue; }
                const float4 s = float4(((threadgroup const half4 *)(sp + j * AC))[tiisg]);
                float m = max(M[jj], max(max(s.x, s.y), max(s.z, s.w)));
                m = simd_max(m);
                float ms = 1.0f;
                if (m > M[jj] + 8.0f) {
                    ms = fast::exp2((M[jj] - m) * LOG2E);
                    M[jj] = m;
                    if (tiisg == 0) sf[0] = it;
                }
                const float mj = M[jj];
                const half4 pr = half4(fast::exp2((s - mj) * LOG2E));
                ((threadgroup half4 *)(sp + j * AC))[tiisg] = pr;
                const float4 pf = float4(pr);
                S[jj] = S[jj] * ms + simd_sum((pf.x + pf.y) + (pf.z + pf.w));
                if (tiisg == 0) sr[j] = ms;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else if (swaInterior) {
            float msLoc[ANQ_T];
            for (uint jj = 0; jj < ANQ_T; ++jj) {
                const uint j = jj * ANSG + sgitg;
                if (j >= nq) { msLoc[jj] = 1.0f; continue; }
                const uint p = pFirst + j;
                const float4 r0 = float4(sR[j * 4 + 0]), r1 = float4(sR[j * 4 + 1]);
                const float4 r2 = float4(sR[j * 4 + 2]), r3 = float4(sR[j * 4 + 3]);
                float4 s = float4(((threadgroup const half4 *)(sp + j * AC))[tiisg]);
                const uint d0 = p - (kb + tiisg * 4u) - dBase;
                threadgroup const half4 * rb0 = sRel + (d0 - 0u) * 4u;
                threadgroup const half4 * rb1 = sRel + (d0 - 1u) * 4u;
                threadgroup const half4 * rb2 = sRel + (d0 - 2u) * 4u;
                threadgroup const half4 * rb3 = sRel + (d0 - 3u) * 4u;
                s.x += dot(r0, float4(rb0[0])) + dot(r1, float4(rb0[1])) + dot(r2, float4(rb0[2])) + dot(r3, float4(rb0[3]));
                s.y += dot(r0, float4(rb1[0])) + dot(r1, float4(rb1[1])) + dot(r2, float4(rb1[2])) + dot(r3, float4(rb1[3]));
                s.z += dot(r0, float4(rb2[0])) + dot(r1, float4(rb2[1])) + dot(r2, float4(rb2[2])) + dot(r3, float4(rb2[3]));
                s.w += dot(r0, float4(rb3[0])) + dot(r1, float4(rb3[1])) + dot(r2, float4(rb3[2])) + dot(r3, float4(rb3[3]));
                float m = max(M[jj], max(max(s.x, s.y), max(s.z, s.w)));
                m = simd_max(m);
                float ms = 1.0f;
                if (m > M[jj] + 8.0f) {
                    ms = fast::exp2((M[jj] - m) * LOG2E);
                    M[jj] = m;
                    if (tiisg == 0) sf[0] = it;
                }
                const float mj = M[jj];
                const half4 pr = half4(fast::exp2((s - mj) * LOG2E));
                ((threadgroup half4 *)(sp + j * AC))[tiisg] = pr;
                const float4 pf = float4(pr);
                S[jj] = S[jj] * ms + simd_sum((pf.x + pf.y) + (pf.z + pf.w));
                msLoc[jj] = ms;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sf[0] == it) {
                for (uint jj = 0; jj < ANQ_T; ++jj) {
                    const uint j = jj * ANSG + sgitg;
                    if (tiisg == 0) sr[j] = msLoc[jj];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            const bool anyRel = !noRel;
            float msLoc[ANQ_T];
            for (uint jj = 0; jj < ANQ_T; ++jj) {
                const uint j = jj * ANSG + sgitg;
                if (j >= nq) { msLoc[jj] = 1.0f; continue; }
                const uint p = pFirst + j;
                const uint lo = (a.swa && p >= a.window) ? p - (a.window - 1) : 0;
                float4 r0, r1, r2, r3;
                if (anyRel) {
                    r0 = float4(sR[j * 4 + 0]); r1 = float4(sR[j * 4 + 1]);
                    r2 = float4(sR[j * 4 + 2]); r3 = float4(sR[j * 4 + 3]);
                }
                float4 s = float4(((threadgroup const half4 *)(sp + j * AC))[tiisg]);
                bool4 ok;
                for (uint k = 0; k < 4; ++k) {
                    const uint kp = kb + tiisg * 4u + k;
                    ok[k] = kp <= p && kp >= lo;
                    if (ok[k] && anyRel && p - kp < a.extent) {
                        threadgroup const half4 * rb = sRel + (p - kp - dBase) * 4u;
                        s[k] += dot(r0, float4(rb[0])) + dot(r1, float4(rb[1])) + dot(r2, float4(rb[2])) + dot(r3, float4(rb[3]));
                    }
                }
                s = select(float4(-FLT_MAX / 2), s, ok);
                float m = max(M[jj], max(max(s.x, s.y), max(s.z, s.w)));
                m = simd_max(m);
                float ms = 1.0f;
                if (m > M[jj] + 8.0f) {
                    ms = fast::exp2((M[jj] - m) * LOG2E);
                    M[jj] = m;
                    if (tiisg == 0) sf[0] = it;
                }
                const float mj = M[jj];
                const half4 pr = select(half4(0), half4(fast::exp2((s - mj) * LOG2E)), ok);
                ((threadgroup half4 *)(sp + j * AC))[tiisg] = pr;
                const float4 pf = float4(pr);
                S[jj] = S[jj] * ms + simd_sum((pf.x + pf.y) + (pf.z + pf.w));
                msLoc[jj] = ms;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sf[0] == it) {
                for (uint jj = 0; jj < ANQ_T; ++jj) {
                    const uint j = jj * ANSG + sgitg;
                    if (tiisg == 0) sr[j] = msLoc[jj];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (sf[0] == it) {
            for (ushort i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) co[i] *= sr[co.get_multidimensional_index(i)[1]];
            }
        }
        {
            auto tv = tensor((device half *) Vc + slot * DKV + hk * DH, extents<int32_t, DH, AC>(), array<int, 2>({1, DKV}));
            mm_pv.run(tp, tv, co);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint jj = 0; jj < ANQ_T; ++jj) {
        const uint j = jj * ANSG + sgitg;
        float r = 0;
        if (j < nq) {
            const float sink = P[(ulong) (q0 + j) * a.PW + a.sinkCol + h];
            const float m = max(M[jj], sink);
            const float ms = exp(M[jj] - m);
            r = ms / (S[jj] * ms + exp(sink - m));
        }
        if (tiisg == 0) sr[j] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            const auto idx = co.get_multidimensional_index(i);
            const uint j = idx[1];
            if (j < nq) {
                const float g = P[(ulong) (q0 + j) * a.PW + a.gateCol + h * DH + idx[0]];
                Out[(ulong) (q0 + j) * DQ + h * DH + idx[0]] = half(co[i] * sr[j] / (1.0f + exp(-g)));
            }
        }
    }
}

kernel void k_attn_mpp(constant AttnArgs & a, device const half * QG, device const half * Kc, device const half * Vc,
                       device const float * Rc, device const float * relbias, device const float * P, device half * Out,
                       uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                       ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sp[64 * AC];
    threadgroup half4 sR[64 * (NREL / 4)];
    threadgroup union { half4 sRel[191 * (NREL / 4)]; float sr[64]; } u;
    threadgroup int sf[1];
    run_attn_mpp<64, 191>(a, QG, Kc, Vc, Rc, relbias, P, Out, tg, tiisg, sgitg, sp, sR, u.sRel, u.sr, sf);
}

kernel void k_attn_mpp_32(constant AttnArgs & a, device const half * QG, device const half * Kc, device const half * Vc,
                          device const float * Rc, device const float * relbias, device const float * P, device half * Out,
                          uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                          ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sp[32 * AC];
    threadgroup half4 sR[32 * (NREL / 4)];
    threadgroup union { half4 sRel[160 * (NREL / 4)]; float sr[32]; } u;
    threadgroup int sf[1];
    run_attn_mpp<32, 160>(a, QG, Kc, Vc, Rc, relbias, P, Out, tg, tiisg, sgitg, sp, sR, u.sRel, u.sr, sf);
}

// ------------------------------------------------------------------------------------------------
// MoE helpers
// ------------------------------------------------------------------------------------------------

struct RouteArgs { uint N; float wscale; float eps; uint pad; };

// one SIMD group (32 threads) per token: sigmoid gate, biased top-k selection, normalized weights (zero stack spill)
kernel void k_route(constant RouteArgs & a, device const float * logits, device const float * bias,
                    device uint * ids, device float * wts,
                    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint n = tg.x;
    device const float * l = logits + (ulong) n * NEXP;
    float pr[NEXP / SW], sel[NEXP / SW];
    #pragma unroll
    for (uint i = 0; i < NEXP / SW; ++i) {
        const uint e = i * SW + lane;
        const float p = 1.0f / (1.0f + exp(-l[e]));
        pr[i] = p;
        sel[i] = p + bias[e];
    }
    uint topI[NUSED];
    float topP[NUSED];
    float sum = 0.0f;
    for (uint k = 0; k < NUSED; ++k) {
        float lv = -1e30f;
        uint li = 0xffffffffu;
        #pragma unroll
        for (uint i = 0; i < NEXP / SW; ++i) {
            const uint e = i * SW + lane;
            if (sel[i] > lv || (sel[i] == lv && e < li)) { lv = sel[i]; li = e; }
        }
        const float mv = simd_max(lv);
        const uint mi = simd_min(lv == mv ? li : 0xffffffffu);
        float mp = 0.0f;
        #pragma unroll
        for (uint i = 0; i < NEXP / SW; ++i) {
            const uint e = i * SW + lane;
            if (e == mi) { mp = pr[i]; sel[i] = -1e30f; }
        }
        topI[k] = mi;
        topP[k] = simd_sum(mp);
        sum += topP[k];
    }
    if (lane < NUSED) {
        ids[(ulong) n * NUSED + lane] = topI[lane];
        wts[(ulong) n * NUSED + lane] = topP[lane] / (sum + a.eps) * a.wscale;
    }
}

struct RowsArgs { uint R; uint N; float beta; float lbeta; };

// GPU MoE routing sort + dual-tile / indirect-dispatch builder (eliminates 48 CPU syncs per batch)
struct MoeSortArgs { uint R; uint nChunks; uint chunkSz; uint mTilesGU; uint mTilesDN; uint use128; uint pad1; uint pad2; };

static inline uint tg_excl_scan128(uint v, ushort sg, ushort tis, threadgroup uint * sgTot) {
    const uint p = simd_prefix_exclusive_sum(v);
    if (tis == 31) sgTot[sg] = p + v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = 0;
    for (ushort g = 0; g < sg; ++g) off += sgTot[g];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return p + off;
}

kernel void k_moe_hist(constant MoeSortArgs & a, device const uint * ids, device uint * chunkHist,
                       uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint h[NEXP];
    atomic_store_explicit(&h[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint start = tg.x * a.chunkSz;
    const uint end = min(a.R, start + a.chunkSz);
    for (uint i = start + tid; i < end; i += NEXP) {
        atomic_fetch_add_explicit(&h[ids[i]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    chunkHist[tg.x * NEXP + tid] = atomic_load_explicit(&h[tid], memory_order_relaxed);
}

kernel void k_moe_scan(constant MoeSortArgs & a, device uint * chunkHist, device uint * tiles,
                       device uint * activeExps, device uint * indirect,
                       ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup uint sgTot[NEXP / SW];
    uint running = 0;
    for (uint c = 0; c < a.nChunks; ++c) {
        const uint v = chunkHist[c * NEXP + tid];
        chunkHist[c * NEXP + tid] = running;
        running += v;
    }
    const uint expStart = tg_excl_scan128(running, sg, tis, sgTot);
    for (uint c = 0; c < a.nChunks; ++c) chunkHist[c * NEXP + tid] += expStart;

    const uint step = a.use128 ? 128u : 64u;
    const uint nTilesE = a.use128 ? ((running + 127u) >> 7) : ((running + 63u) >> 6);
    const uint tileStart = tg_excl_scan128(nTilesE, sg, tis, sgTot);
    for (uint t = 0; t < nTilesE; ++t) {
        const uint base = (tileStart + t) * 3u;
        tiles[base] = tid;
        tiles[base + 1] = expStart + t * step;
        tiles[base + 2] = min(step, running - t * step);
    }
    const uint isAct = running > 0 ? 1u : 0u;
    const uint actIdx = tg_excl_scan128(isAct, sg, tis, sgTot);
    if (isAct) activeExps[actIdx] = tid;

    if (tid == NEXP - 1) {
        const uint totTiles = tileStart + nTilesE;
        const uint totAct = actIdx + isAct;
        indirect[0] = totTiles; indirect[1] = a.mTilesGU; indirect[2] = 1u;
        indirect[3] = totTiles; indirect[4] = a.mTilesDN; indirect[5] = 1u;
        indirect[6] = 2u * FF;  indirect[7] = totAct;     indirect[8] = 1u;
        indirect[9] = D;        indirect[10] = totAct;    indirect[11] = 1u;
    }
}

kernel void k_moe_scatter(constant MoeSortArgs & a, device const uint * ids, device const uint * chunkHist,
                          device const float * scaleGU, device const float * scaleDN,
                          device uint * pairTok, device uint * rowOfPair, device float * rowScale, device float * rw,
                          uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint localOff[NEXP];
    atomic_store_explicit(&localOff[tid], chunkHist[tg.x * NEXP + tid], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint start = tg.x * a.chunkSz;
    const uint end = min(a.R, start + a.chunkSz);
    for (uint i = start + tid; i < end; i += NEXP) {
        const uint e = ids[i];
        const uint r = atomic_fetch_add_explicit(&localOff[e], 1u, memory_order_relaxed);
        pairTok[r] = i / NUSED;
        rowOfPair[i] = r;
        rowScale[r] = scaleGU[e];
        rw[i] *= scaleDN[e];
    }
}

// Xg[r] = xff[pairTok[r]]
kernel void k_gather(constant RowsArgs & a, device const half * xff, device const uint * pairTok, device half * Xg,
                     uint2 gid [[thread_position_in_grid]]) {
    if (gid.y >= a.R || gid.x >= D / 4) return;
    device const half4 * s = (device const half4 *) (xff + (ulong) pairTok[gid.y] * D);
    device half4 * d = (device half4 *) (Xg + (ulong) gid.y * D);
    d[gid.x] = s[gid.x];
}

// INT8 gather: XgI8[r] = xinI8[pairTok[r]], XgSc[r] = xinSc[pairTok[r]] (128-bit ulong2 coalesced copy)
kernel void k_gather_i8(constant RowsArgs & a, device const int8_t * xinI8, device const float * xinSc,
                        device const uint * pairTok, device int8_t * XgI8, device float * XgSc,
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.y >= a.R || gid.x >= D / 16) return;
    const uint tok = pairTok[gid.y];
    if (gid.x == 0) XgSc[gid.y] = xinSc[tok];
    device const ulong2 * s = (device const ulong2 *)(xinI8 + (ulong) tok * D);
    device ulong2 * d = (device ulong2 *)(XgI8 + (ulong) gid.y * D);
    d[gid.x] = s[gid.x];
}

// situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb); H rows are [gate (FF) | up (FF)], scaled per row
kernel void k_act(constant RowsArgs & a, device const float * H, device const float * rowScale, device half * A,
                  uint2 gid [[thread_position_in_grid]]) {
    if (gid.y >= a.R || gid.x >= FF) return;
    const float s = rowScale[gid.y];
    device const float * h = H + (ulong) gid.y * 2 * FF;
    const float g = h[gid.x] * s, u = h[FF + gid.x] * s;
    const float act = a.beta * tanh(g / a.beta) / (1.0f + exp(-g)) * a.lbeta * tanh(u / a.lbeta);
    A[(ulong) gid.y * FF + gid.x] = half(act);
}

// Y[n] = sum_j w[n][j] * O[rowOfPair[n*NUSED + j]]
kernel void k_combine(constant RowsArgs & a, device const float * O, device const uint * rowOfPair, device const float * wts,
                      device float * Y, uint2 gid [[thread_position_in_grid]]) {
    if (gid.y >= a.N || gid.x >= D) return;
    float y = 0;
    for (uint j = 0; j < NUSED; ++j) {
        y += wts[(ulong) gid.y * NUSED + j] * O[(ulong) rowOfPair[(ulong) gid.y * NUSED + j] * D + gid.x];
    }
    Y[(ulong) gid.y * D + gid.x] = y;
}

// Vectorized bfloat4 combine: 1 TG of 288 threads/token (2 x bfloat4 per thread, shared rp/wp in TG mem)
kernel void k_combine_bf(constant RowsArgs & a, device const bfloat * O, device const uint * rowOfPair, device const float * wts,
                         device float * Y, uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    threadgroup uint rp[NUSED];
    threadgroup float wp[NUSED];
    const uint n = tg.x;
    if (ti < NUSED) {
        rp[ti] = rowOfPair[(ulong) n * NUSED + ti];
        wp[ti] = wts[(ulong) n * NUSED + ti];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 y0 = 0, y1 = 0;
    const uint i0 = ti, i1 = ti + 288u;
    #pragma unroll
    for (uint j = 0; j < NUSED; ++j) {
        const float w = wp[j];
        const device bfloat4 * ob = (const device bfloat4 *)(O + (ulong) rp[j] * D);
        y0 += w * float4(ob[i0]);
        y1 += w * float4(ob[i1]);
    }
    device float4 * yp = (device float4 *)(Y + (ulong) n * D);
    yp[i0] = y0;
    yp[i1] = y1;
}

// logits soft cap: cap * tanh(x / cap)
kernel void k_softcap(constant CountArgs & a, device float * x, uint gid [[thread_position_in_grid]]) {
    if (gid >= a.w) return;
    x[gid] = a.f * tanh(x[gid] / a.f);
}

// ================================================================================================
// decode path (single token).  Small kernels are wide and shallow: a GPU thread is slow at long
// sequential loops, so vector work is spread over many threads and reduced through SIMD-group
// sums plus one hop through threadgroup memory.
// ================================================================================================

#define TGW 768                 // threads in the single-threadgroup vector kernels
#define TGSG (TGW / SW)         // SIMD groups in such a threadgroup (24)
#define RMAX 24                 // max values per reduction

// Reduce nv per-thread partial values across the whole threadgroup; on return v[] holds the totals.
static inline void tg_reduce(thread float * v, const uint nv, threadgroup float * part, threadgroup float * tot,
                             const ushort sg, const ushort tis, const ushort nsg) {
    for (uint k = 0; k < nv; ++k) {
        const float s = simd_sum(v[k]);
        if (tis == 0) part[sg * RMAX + k] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && tis < nv) {
        float t = 0;
        for (uint g = 0; g < nsg; ++g) t += part[g * RMAX + tis];
        tot[tis] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < nv; ++k) v[k] = tot[k];
}

static inline float3 ld3(device const float * p) { return float3(p[0], p[1], p[2]); }
static inline void st3(device float * p, float3 v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; }

struct DEmbedArgs { uint tok; float eps; };

kernel void d_embed(constant DEmbedArgs & a, device const half * emb, device const float * w, device float * cur,
                    ushort ti [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[TGSG * RMAX];
    threadgroup float tot[RMAX];
    const uint i = ti * 3;
    device const half * e = emb + (ulong) a.tok * D + i;
    const float3 x = float3(e[0], e[1], e[2]);
    float v[1] = {dot(x, x)};
    tg_reduce(v, 1, part, tot, sg, tis, TGSG);
    const float inv = 1.0f / sqrt(v[0] / D + a.eps);
    st3(cur + i, x * inv * ld3(w + i));
}

// out_j = rmsnorm(src_j) [* w_j], j < nj
struct DNormArgs { uint nj; uint srcStride; uint dstStride; uint wOff0; uint wOff1; uint wOff2; uint useW; float eps; };

kernel void d_norm(constant DNormArgs & a, device const float * src, device const float * w, device float * dst,
                   ushort ti [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                   ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[TGSG * RMAX];
    threadgroup float tot[RMAX];
    const uint i = ti * 3;
    const uint wOff[3] = {a.wOff0, a.wOff1, a.wOff2};
    float3 x[3];
    float v[3];
    for (uint j = 0; j < FC_NJ; ++j) { x[j] = ld3(src + j * a.srcStride + i); v[j] = dot(x[j], x[j]); }
    tg_reduce(v, FC_NJ, part, tot, sg, tis, TGSG);
    for (uint j = 0; j < FC_NJ; ++j) {
        float3 y = x[j] * (1.0f / sqrt(v[j] / D + a.eps));
        if (a.useW) y *= ld3(w + wOff[j] + i);
        st3(dst + j * a.dstStride + i, y);
    }
}

// depth mix (see k_mix_norm): mode 1 -> rmsnorm(mix_q) * w_q, mode 2 -> raw mix_q; f32 outputs
struct DMixArgs {
    uint nStates; uint nq; uint mode; uint nbStride;
    uint slot0; uint slot1; uint slot2; uint slot3;
    uint outStride; uint wStride; float eps; float mixEps; float qscale; uint pad0; uint pad1; uint pad2;
};

kernel void d_mix(constant DMixArgs & a, device const float * cur, device const float * NB, device const float * queries,
                  device const float * normw, device float * out,
                  ushort ti [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[TGSG * RMAX];
    threadgroup float tot[RMAX];
    const uint i = ti * 3;
    const uint S = FC_S, Q = FC_Q;
    const uint slots[4] = {a.slot0, a.slot1, a.slot2, a.slot3};
    const float3 c = ld3(cur + i);
    float3 st[4];
    for (uint s = 0; s < S; ++s) st[s] = ld3(NB + (ulong) slots[s] * a.nbStride + i);
    float v[RMAX];
    v[0] = dot(c, c);
    for (uint q = 0; q < Q; ++q) {
        const float3 qv = ld3(queries + q * D + i);
        v[1 + q] = dot(c, qv);
        for (uint s = 0; s < S; ++s) v[5 + s * 4 + q] = dot(st[s], qv);
    }
    // compact the used values: [ss, dc[0..Q), ds[s][q]...]
    float r[RMAX];
    uint nv = 0;
    r[nv++] = v[0];
    for (uint q = 0; q < Q; ++q) r[nv++] = v[1 + q];
    for (uint s = 0; s < S; ++s) for (uint q = 0; q < Q; ++q) r[nv++] = v[5 + s * 4 + q];
    tg_reduce(r, nv, part, tot, sg, tis, TGSG);
    const float inv = 1.0f / sqrt(r[0] / D + a.mixEps);
    float3 m[4];
    float ss2[4];
    for (uint q = 0; q < Q; ++q) {
        const float lc = r[1 + q] * inv * a.qscale;
        float mx = lc;
        float ls[4];
        for (uint s = 0; s < S; ++s) { ls[s] = r[1 + Q + s * Q + q] * a.qscale; mx = max(mx, ls[s]); }
        float pc = exp(lc - mx);
        float den = pc;
        float ps[4];
        for (uint s = 0; s < S; ++s) { ps[s] = exp(ls[s] - mx); den += ps[s]; }
        float3 acc = c * (pc / den * inv);
        for (uint s = 0; s < S; ++s) acc += st[s] * (ps[s] / den);
        m[q] = acc;
        ss2[q] = dot(acc, acc);
    }
    if (FC_MODE == 2) {
        for (uint q = 0; q < Q; ++q) st3(out + q * a.outStride + i, m[q]);
        return;
    }
    tg_reduce(ss2, Q, part, tot, sg, tis, TGSG);
    for (uint q = 0; q < Q; ++q) {
        st3(out + q * a.outStride + i, m[q] * (1.0f / sqrt(ss2[q] / D + a.eps)) * ld3(normw + q * a.wStride + i));
    }
}

// gateIn_j = [rmsnorm(x_j) ; rmsnorm(msg_j)], j < nj
struct DGateArgs { uint nj; uint xStride; uint msgStride; float eps; };

kernel void d_gate_in(constant DGateArgs & a, device const float * x, device const float * msg, device float * out,
                      ushort ti [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                      ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[TGSG * RMAX];
    threadgroup float tot[RMAX];
    const uint i = ti * 3;
    float3 xv[3], mv[3];
    float v[6];
    for (uint j = 0; j < FC_NJ; ++j) {
        xv[j] = ld3(x + j * a.xStride + i);
        mv[j] = ld3(msg + j * a.msgStride + i);
        v[2 * j] = dot(xv[j], xv[j]);
        v[2 * j + 1] = dot(mv[j], mv[j]);
    }
    tg_reduce(v, 2 * FC_NJ, part, tot, sg, tis, TGSG);
    for (uint j = 0; j < FC_NJ; ++j) {
        st3(out + j * 2 * D + i, xv[j] * (1.0f / sqrt(v[2 * j] / D + a.eps)));
        st3(out + j * 2 * D + D + i, mv[j] * (1.0f / sqrt(v[2 * j + 1] / D + a.eps)));
    }
}

// g_j[r] = down_j[r] . gateIn_j   (grid: nj*rank threadgroups of 128 threads)
struct DCtrlArgs { uint nj; uint rank; uint ctrlBase; uint per; uint xStride; uint msgStride; uint pad0; uint pad1; };

kernel void d_ctrl_down(constant DCtrlArgs & a, device const half * W, device const float * gateIn, device float * g,
                        uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]], ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[4];
    const uint j = tg.x / a.rank, r = tg.x % a.rank;
    device const half4 * w = (device const half4 *) (W + (ulong) (a.ctrlBase + j) * a.per + (ulong) r * 2 * D);
    device const float4 * x = (device const float4 *) (gateIn + (ulong) j * 2 * D);
    float s = 0;
    for (uint i = ti; i < 2 * D / 4; i += 128) s += dot(float4(w[i]), x[i]);
    s = simd_sum(s);
    if (tis == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti == 0) g[j * a.rank + r] = part[0] + part[1] + part[2] + part[3];
}

// x'_j[i] = x_j[i] * (1 - tanh(forget_j[i] . g_j)) + tanh(gain_j[i] . g_j) * msg_j[i]   (one thread per (i, j))
kernel void d_ctrl_apply(constant DCtrlArgs & a, device const half * W, device const float * g, device const float * x,
                         device const float * msg, device float * out, uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, j = gid.y;
    if (i >= D || j >= a.nj) return;
    device const half4 * base = (device const half4 *) (W + (ulong) (a.ctrlBase + j) * a.per + (ulong) a.rank * 2 * D);
    device const half4 * wg = base + (ulong) i * a.rank / 4;
    device const half4 * wf = base + ((ulong) D * a.rank + (ulong) i * a.rank) / 4;
    device const float4 * gv = (device const float4 *) (g + j * a.rank);
    float sgain = 0, sforget = 0;
    for (uint k = 0; k < a.rank / 4; ++k) {
        const float4 gg = gv[k];
        sgain += dot(float4(wg[k]), gg);
        sforget += dot(float4(wf[k]), gg);
    }
    const float xv = x[j * a.xStride + i];
    out[j * D + i] = xv - tanh(sforget) * xv + tanh(sgain) * msg[j * a.msgStride + i];
}

// fused attention projections: P[r] = W[r] . xin[group(r)], two rows per SIMD group
struct DProjArgs { uint rows; uint kCol; uint vCol; uint xStride; };

kernel void d_proj(constant DProjArgs & a, device const half * W, device const float * xin, device float * P,
                   uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * 2;
    const uint sel = r0 < a.kCol ? 0 : (r0 < a.vCol ? 1 : 2);
    device const float4 * x = (device const float4 *) (xin + sel * a.xStride);
    device const half4 * w0 = (device const half4 *) (W + (ulong) r0 * D);
    device const half4 * w1 = w0 + D / 4;
    float s0 = 0, s1 = 0;
    for (uint i = tis; i < D / 4; i += SW) {
        const float4 xv = x[i];
        s0 += dot(float4(w0[i]), xv);
        s1 += dot(float4(w1[i]), xv);
    }
    s0 = simd_sum(s0);
    s1 = simd_sum(s1);
    if (tis == 0) { P[r0] = s0; P[r0 + 1] = s1; }
}

// Q / R / K / V post-processing for one token.  Grid: 2*NH + 2*NKV SIMD groups:
//   [0, NH) Q head, [NH, 2NH) R head, [2NH, 2NH+NKV) K head, [2NH+NKV, 2NH+2NKV) V head
struct DPrepArgs {
    uint slot; uint qCol; uint rCol; uint kCol; uint vCol; uint kDynCol; uint vDynCol; uint useDyn;
    float qThr; float rThr; float tau; float eps; float invs; uint stStride; uint pad0; uint pad1;
};

kernel void d_attn_prep(constant DPrepArgs & a, device const float * P, device const float * qclip, device const float * rclip,
                        device const float * kconv, device const float * vconv, device const float * stIn, device float * stOut,
                        device float * Q, device float * R, device half * Kc, device half * Vc,
                        uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint role = tg.x;
    if (role < NH) {
        const uint o = role * DH + tis * 4;
        float4 v = float4(P[a.qCol + o], P[a.qCol + o + 1], P[a.qCol + o + 2], P[a.qCol + o + 3]) *
                   float4(qclip[o], qclip[o + 1], qclip[o + 2], qclip[o + 3]);
        const float ss = simd_sum(dot(v, v));
        v *= a.qThr / max(sqrt(ss), a.qThr) * a.tau;
        Q[o] = v.x; Q[o + 1] = v.y; Q[o + 2] = v.z; Q[o + 3] = v.w;
    } else if (role < 2 * NH) {
        const uint o = (role - NH) * NREL + tis * 4;
        float4 v = 0;
        if (tis < NREL / 4) {
            v = float4(P[a.rCol + o], P[a.rCol + o + 1], P[a.rCol + o + 2], P[a.rCol + o + 3]) *
                float4(rclip[o], rclip[o + 1], rclip[o + 2], rclip[o + 3]);
        }
        const float ss = simd_sum(dot(v, v));
        v *= a.rThr / max(sqrt(ss), a.rThr) * a.tau;
        if (tis < NREL / 4) { R[o] = v.x; R[o + 1] = v.y; R[o + 2] = v.z; R[o + 3] = v.w; }
    } else {
        const bool isV = role >= 2 * NH + NKV;
        const uint hk = role - 2 * NH - (isV ? NKV : 0);
        const uint c = hk * DH + tis * 4;
        const uint col = isV ? a.vCol : a.kCol;
        const uint goff = isV ? DKV : 0;
        device const float * convw = isV ? vconv : kconv;
        float4 x[NCONV];
        x[0] = float4(P[col + c], P[col + c + 1], P[col + c + 2], P[col + c + 3]);
        for (uint j = 1; j < NCONV; ++j) {
            device const float * r = stIn + (ulong) (NCONV - 1 - j) * a.stStride + goff + c;
            x[j] = float4(r[0], r[1], r[2], r[3]);
        }
        float4 conv = 0;
        for (uint k = 0; k < 4; ++k) {
            device const float * w = convw + (c + k) * NCONV;
            float s = 0;
            for (uint j = 0; j < NCONV; ++j) s += w[NCONV - 1 - j] * x[j][k];
            conv[k] = s;
        }
        if (a.useDyn) {
            const uint dc = (isV ? a.vDynCol : a.kDynCol) + hk * NCONV;
            for (uint j = 0; j < NCONV; ++j) conv += P[dc + j] * x[j];
        }
        float4 y = (x[0] + conv) * a.invs;
        const float ss = simd_sum(dot(y, y));
        y *= isV ? 1.0f / sqrt(ss / DH + a.eps) : a.qThr / max(sqrt(ss), a.qThr);
        device half * o = (isV ? Vc : Kc) + (ulong) a.slot * DKV + c;
        o[0] = half(y.x); o[1] = half(y.y); o[2] = half(y.z); o[3] = half(y.w);
        // shift the conv state: [t-2, t-1, t]
        for (uint j = 0; j < NCONV - 1; ++j) {
            device float * so = stOut + (ulong) j * a.stStride + goff + c;
            const float4 nv = x[NCONV - 2 - j];
            so[0] = nv.x; so[1] = nv.y; so[2] = nv.z; so[3] = nv.w;
        }
    }
}

// attention partials: one SIMD group per (a.pad * 32-key chunk, KV head).  Zero-shuffle per-thread
// scoring over 32-key sub-chunks with online softmax reduces partial traffic 2x-4x at long context
// and skips relbias per sub-chunk when d >= extent.
// partial layout (PSZ floats): [0] max, [1] sum, [4..4+DH) weighted V
#define PSZ (DH + 4)
struct DAttnArgs { uint pos; uint lo; uint nk; uint slotMask; uint extent; float scale; uint nChunks; uint subChunks; };

kernel void d_attn(constant DAttnArgs & a, device const float * Q, device const float * R, device const float * relbias,
                   device const half * Kc, device const half * Vc, device float * part,
                   uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    threadgroup float pw[GQA * SW];
    const uint chunk = tg.x, hk = tg.y;
    const uint base0 = chunk * a.subChunks * SW;
    float M[GQA], S[GQA];
    float4 acc[GQA];
    for (uint g = 0; g < GQA; ++g) { M[g] = -1e30f; S[g] = 0.0f; acc[g] = 0; }

    for (uint sc = 0; sc < a.subChunks; ++sc) {
        const uint k0 = base0 + sc * SW;
        if (k0 >= a.nk) break;
        const uint cn = min((uint) SW, a.nk - k0);
        const uint j = k0 + tis;
        const bool valid = tis < cn;
        const bool hasRel = (a.pos - (a.lo + k0 + cn - 1)) < a.extent;
        float s[GQA];
        for (uint g = 0; g < GQA; ++g) s[g] = 0;
        if (valid) {
            const uint kp = a.lo + j;
            device const half4 * kr = (device const half4 *) (Kc + (ulong) (kp & a.slotMask) * DKV + hk * DH);
            device const float4 * q = (device const float4 *) (Q + hk * GQA * DH);
            for (uint i = 0; i < DH / 4; ++i) {
                const float4 kv = float4(kr[i]);
                for (uint g = 0; g < GQA; ++g) s[g] += dot(kv, q[g * (DH / 4) + i]);
            }
            if (hasRel) {
                const uint d = a.pos - kp;
                if (d < a.extent) {
                    device const float4 * rb = (device const float4 *) (relbias + d * NREL);
                    device const float4 * r = (device const float4 *) (R + hk * GQA * NREL);
                    for (uint g = 0; g < GQA; ++g) {
                        float b = 0;
                        for (uint i = 0; i < NREL / 4; ++i) b += dot(rb[i], r[g * (NREL / 4) + i]);
                        s[g] = s[g] * a.scale + b;
                    }
                } else {
                    for (uint g = 0; g < GQA; ++g) s[g] *= a.scale;
                }
            } else {
                for (uint g = 0; g < GQA; ++g) s[g] *= a.scale;
            }
        }
        for (uint g = 0; g < GQA; ++g) {
            const float mb = simd_max(valid ? s[g] : -1e30f);
            const float mn = max(M[g], mb);
            const float scaleOld = (S[g] > 0.0f) ? exp(M[g] - mn) : 0.0f;
            const float p = valid ? exp(s[g] - mn) : 0.0f;
            M[g] = mn;
            S[g] = S[g] * scaleOld + simd_sum(p);
            acc[g] *= scaleOld;
            pw[g * SW + tis] = p;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint jj = 0; jj < cn; ++jj) {
            const uint kp = a.lo + k0 + jj;
            device const half4 * vr = (device const half4 *) (Vc + (ulong) (kp & a.slotMask) * DKV + hk * DH);
            const float4 v = float4(vr[tis]);
            for (uint g = 0; g < GQA; ++g) acc[g] += pw[g * SW + jj] * v;
        }
    }
    for (uint g = 0; g < GQA; ++g) {
        device float * o = part + ((ulong) (hk * GQA + g) * a.nChunks + chunk) * PSZ;
        if (tis == 0) { o[0] = M[g]; o[1] = S[g]; }
        o[4 + tis * 4] = acc[g].x; o[5 + tis * 4] = acc[g].y; o[6 + tis * 4] = acc[g].z; o[7 + tis * 4] = acc[g].w;
    }
}

// merge up to 32 partials into one (grid: nOut x NH SIMD groups).  The final level folds in the
// attention sink, normalizes and applies the output gate.
struct DMergeArgs { uint nIn; uint nOut; uint final; uint sinkCol; uint gateCol; uint pad0; uint pad1; uint pad2; };

kernel void d_attn_merge(constant DMergeArgs & a, device const float * in, device float * out, device const float * P,
                         device float * O, uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    threadgroup float fw[SW];
    const uint co = tg.x, h = tg.y;
    const uint c0 = co * SW;
    const uint cnt = min((uint) SW, a.nIn - c0);
    device const float * src = in + ((ulong) h * a.nIn + c0) * PSZ;
    const bool valid = tis < cnt;
    const float mc = valid ? src[(ulong) tis * PSZ] : -1e30f;
    const float Sc = valid ? src[(ulong) tis * PSZ + 1] : 0.0f;
    float M = simd_max(mc);
    float sink = 0;
    if (a.final) { sink = P[a.sinkCol + h]; M = max(M, sink); }
    const float f = valid ? exp(mc - M) : 0.0f;
    float S = simd_sum(f * Sc);
    fw[tis] = f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 acc = 0;
    for (uint c = 0; c < cnt; ++c) {
        device const float * p = src + (ulong) c * PSZ + 4 + tis * 4;
        acc += fw[c] * float4(p[0], p[1], p[2], p[3]);
    }
    if (a.final) {
        S += exp(sink - M);
        const uint o = h * DH + tis * 4;
        const float4 g = float4(P[a.gateCol + o], P[a.gateCol + o + 1], P[a.gateCol + o + 2], P[a.gateCol + o + 3]);
        const float4 r = acc / S / (1.0f + exp(-g));
        O[o] = r.x; O[o + 1] = r.y; O[o + 2] = r.z; O[o + 3] = r.w;
    } else {
        device float * o = out + ((ulong) h * a.nOut + co) * PSZ;
        if (tis == 0) { o[0] = M; o[1] = S; }
        o[4 + tis * 4] = acc.x; o[5 + tis * 4] = acc.y; o[6 + tis * 4] = acc.z; o[7 + tis * 4] = acc.w;
    }
}

// Same final merge as d_attn_merge, writing half4 into bO for batched multi-slot wo mat-vec.
kernel void d_attn_merge_h(constant DMergeArgs & a, device const float * in, device const float * P,
                           device half * O, uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    threadgroup float fw[SW];
    const uint h = tg.y;
    const uint cnt = min((uint) SW, a.nIn);
    device const float * src = in + (ulong) h * a.nIn * PSZ;
    const bool valid = tis < cnt;
    const float mc = valid ? src[(ulong) tis * PSZ] : -1e30f;
    const float Sc = valid ? src[(ulong) tis * PSZ + 1] : 0.0f;
    const float sink = P[a.sinkCol + h];
    const float M = max(simd_max(mc), sink);
    const float f = valid ? exp(mc - M) : 0.0f;
    const float S = simd_sum(f * Sc) + exp(sink - M);
    fw[tis] = f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 acc = 0;
    for (uint c = 0; c < cnt; ++c) {
        device const float * p = src + (ulong) c * PSZ + 4 + tis * 4;
        acc += fw[c] * float4(p[0], p[1], p[2], p[3]);
    }
    const uint o = h * DH + tis * 4;
    const float4 g = float4(P[a.gateCol + o], P[a.gateCol + o + 1], P[a.gateCol + o + 2], P[a.gateCol + o + 3]);
    *(device half4 *) (O + o) = half4(acc / S / (1.0f + exp(-g)));
}

// shared epilogue: causal short conv with state shift + residual, for output channel r with value y
struct DOutArgs { uint goff; uint mode; float invs; uint stStride; };

static inline void conv_epilogue(const uint r, const float y, constant DOutArgs & a, device const float * convw,
                                 device const float * stIn, device float * stOut, device float * cur) {
    const float s0 = stIn[a.goff + r], s1 = stIn[a.stStride + a.goff + r], s2 = stIn[2 * a.stStride + a.goff + r];
    device const float * w = convw + r * NCONV;
    const float v = (y + w[3] * y + w[2] * s2 + w[1] * s1 + w[0] * s0) * a.invs;
    cur[r] = a.mode ? cur[r] + v : v;
    stOut[a.goff + r] = s1;
    stOut[a.stStride + a.goff + r] = s2;
    stOut[2 * a.stStride + a.goff + r] = y;
}

// Fused single-token conv + residual + state shift (used per slot in batched decode)
kernel void d_conv_res(constant DOutArgs & a, device const float * X, device const float * convw,
                       device const float * stIn, device float * stOut, device float * cur,
                       uint r [[thread_position_in_grid]]) {
    if (r >= D) return;
    conv_epilogue(r, X[r], a, convw, stIn, stOut, cur);
}

// attention output projection (FP16, K = DQ) + conv + residual; one SIMD group per row
kernel void d_wo(constant DOutArgs & a, device const half * W, device const float * O, device const float * convw,
                 device const float * stIn, device float * stOut, device float * cur,
                 uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r = tg.x;
    device const half4 * w = (device const half4 *) (W + (ulong) r * DQ);
    device const float4 * x = (device const float4 *) O;
    float s = 0;
    for (uint i = tis; i < DQ / 4; i += SW) s += dot(float4(w[i]), x[i]);
    s = simd_sum(s);
    if (tis == 0) conv_epilogue(r, s, a, convw, stIn, stOut, cur);
}

// router logits: one SIMD group per expert
kernel void d_route_mv(device const float * W, device const float * x, device float * logits,
                       uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    device const float4 * w = (device const float4 *) (W + (ulong) tg.x * D);
    device const float4 * xv = (device const float4 *) x;
    float s = 0;
    for (uint i = tis; i < D / 4; i += SW) s += dot(w[i], xv[i]);
    s = simd_sum(s);
    if (tis == 0) logits[tg.x] = s;
}

// top-k routing in one threadgroup of NEXP threads (one per expert): rank by counting larger scores.
// route[]: ids (NUSED uint) | weights * down scale (NUSED float) | gate_up scale (NUSED float)
struct DRouteArgs { float wscale; float eps; uint pad0; uint pad1; };

kernel void d_route_topk(constant DRouteArgs & a, device const float * logits, device const float * bias,
                         device const float * scaleGU, device const float * scaleDN, device uint * routeAll,
                         uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    // one threadgroup per token (generation: a single one)
    logits += (ulong) tg.x * NEXP;
    device uint * route = routeAll + (ulong) tg.x * 3 * NUSED;
    threadgroup float sel[NEXP];
    threadgroup float wsel[NUSED];
    threadgroup uint esel[NUSED];
    const uint e = ti;
    const float pr = 1.0f / (1.0f + exp(-logits[e]));
    const float mine = pr + bias[e];
    sel[e] = mine;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rank = 0;
    for (uint o = 0; o < NEXP; ++o) {
        const float other = sel[o];
        rank += (other > mine || (other == mine && o < e)) ? 1 : 0;
    }
    if (rank < NUSED) { wsel[rank] = pr; esel[rank] = e; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti < NUSED) {
        float sum = 0;
        for (uint k = 0; k < NUSED; ++k) sum += wsel[k];
        const uint ex = esel[ti];
        device float * rf = (device float *) route;
        route[ti] = ex;
        rf[NUSED + ti] = wsel[ti] / (sum + a.eps) * a.wscale * scaleDN[ex];
        rf[2 * NUSED + ti] = scaleGU[ex];
    }
}

static inline float situ(float g, float u, float beta, float lbeta) {
    return beta * tanh(g / beta) / (1.0f + exp(-g)) * lbeta * tanh(u / lbeta);
}

// e2m1 value pairs indexed by a packed byte: .x = low nibble, .y = high nibble
constant float2 kFP4B[256] = {
    float2(0, 0), float2(1, 0), float2(2, 0), float2(3, 0), float2(4, 0), float2(6, 0), float2(8, 0), float2(12, 0),
    float2(0, 0), float2(-1, 0), float2(-2, 0), float2(-3, 0), float2(-4, 0), float2(-6, 0), float2(-8, 0), float2(-12, 0),
    float2(0, 1), float2(1, 1), float2(2, 1), float2(3, 1), float2(4, 1), float2(6, 1), float2(8, 1), float2(12, 1),
    float2(0, 1), float2(-1, 1), float2(-2, 1), float2(-3, 1), float2(-4, 1), float2(-6, 1), float2(-8, 1), float2(-12, 1),
    float2(0, 2), float2(1, 2), float2(2, 2), float2(3, 2), float2(4, 2), float2(6, 2), float2(8, 2), float2(12, 2),
    float2(0, 2), float2(-1, 2), float2(-2, 2), float2(-3, 2), float2(-4, 2), float2(-6, 2), float2(-8, 2), float2(-12, 2),
    float2(0, 3), float2(1, 3), float2(2, 3), float2(3, 3), float2(4, 3), float2(6, 3), float2(8, 3), float2(12, 3),
    float2(0, 3), float2(-1, 3), float2(-2, 3), float2(-3, 3), float2(-4, 3), float2(-6, 3), float2(-8, 3), float2(-12, 3),
    float2(0, 4), float2(1, 4), float2(2, 4), float2(3, 4), float2(4, 4), float2(6, 4), float2(8, 4), float2(12, 4),
    float2(0, 4), float2(-1, 4), float2(-2, 4), float2(-3, 4), float2(-4, 4), float2(-6, 4), float2(-8, 4), float2(-12, 4),
    float2(0, 6), float2(1, 6), float2(2, 6), float2(3, 6), float2(4, 6), float2(6, 6), float2(8, 6), float2(12, 6),
    float2(0, 6), float2(-1, 6), float2(-2, 6), float2(-3, 6), float2(-4, 6), float2(-6, 6), float2(-8, 6), float2(-12, 6),
    float2(0, 8), float2(1, 8), float2(2, 8), float2(3, 8), float2(4, 8), float2(6, 8), float2(8, 8), float2(12, 8),
    float2(0, 8), float2(-1, 8), float2(-2, 8), float2(-3, 8), float2(-4, 8), float2(-6, 8), float2(-8, 8), float2(-12, 8),
    float2(0, 12), float2(1, 12), float2(2, 12), float2(3, 12), float2(4, 12), float2(6, 12), float2(8, 12), float2(12, 12),
    float2(0, 12), float2(-1, 12), float2(-2, 12), float2(-3, 12), float2(-4, 12), float2(-6, 12), float2(-8, 12), float2(-12, 12),
    float2(0, 0), float2(1, 0), float2(2, 0), float2(3, 0), float2(4, 0), float2(6, 0), float2(8, 0), float2(12, 0),
    float2(0, 0), float2(-1, 0), float2(-2, 0), float2(-3, 0), float2(-4, 0), float2(-6, 0), float2(-8, 0), float2(-12, 0),
    float2(0, -1), float2(1, -1), float2(2, -1), float2(3, -1), float2(4, -1), float2(6, -1), float2(8, -1), float2(12, -1),
    float2(0, -1), float2(-1, -1), float2(-2, -1), float2(-3, -1), float2(-4, -1), float2(-6, -1), float2(-8, -1), float2(-12, -1),
    float2(0, -2), float2(1, -2), float2(2, -2), float2(3, -2), float2(4, -2), float2(6, -2), float2(8, -2), float2(12, -2),
    float2(0, -2), float2(-1, -2), float2(-2, -2), float2(-3, -2), float2(-4, -2), float2(-6, -2), float2(-8, -2), float2(-12, -2),
    float2(0, -3), float2(1, -3), float2(2, -3), float2(3, -3), float2(4, -3), float2(6, -3), float2(8, -3), float2(12, -3),
    float2(0, -3), float2(-1, -3), float2(-2, -3), float2(-3, -3), float2(-4, -3), float2(-6, -3), float2(-8, -3), float2(-12, -3),
    float2(0, -4), float2(1, -4), float2(2, -4), float2(3, -4), float2(4, -4), float2(6, -4), float2(8, -4), float2(12, -4),
    float2(0, -4), float2(-1, -4), float2(-2, -4), float2(-3, -4), float2(-4, -4), float2(-6, -4), float2(-8, -4), float2(-12, -4),
    float2(0, -6), float2(1, -6), float2(2, -6), float2(3, -6), float2(4, -6), float2(6, -6), float2(8, -6), float2(12, -6),
    float2(0, -6), float2(-1, -6), float2(-2, -6), float2(-3, -6), float2(-4, -6), float2(-6, -6), float2(-8, -6), float2(-12, -6),
    float2(0, -8), float2(1, -8), float2(2, -8), float2(3, -8), float2(4, -8), float2(6, -8), float2(8, -8), float2(12, -8),
    float2(0, -8), float2(-1, -8), float2(-2, -8), float2(-3, -8), float2(-4, -8), float2(-6, -8), float2(-8, -8), float2(-12, -8),
    float2(0, -12), float2(1, -12), float2(2, -12), float2(3, -12), float2(4, -12), float2(6, -12), float2(8, -12), float2(12, -12),
    float2(0, -12), float2(-1, -12), float2(-2, -12), float2(-3, -12), float2(-4, -12), float2(-6, -12), float2(-8, -12), float2(-12, -12),
};

// dot of one 16-weight NVFP4 sub-block (two packed uints) with x[0..16)
static inline float nv_dot16(uint2 q, device const float4 * x) {
    const float2 p0 = kFP4B[q.x & 0xff], p1 = kFP4B[(q.x >> 8) & 0xff], p2 = kFP4B[(q.x >> 16) & 0xff], p3 = kFP4B[q.x >> 24];
    const float2 p4 = kFP4B[q.y & 0xff], p5 = kFP4B[(q.y >> 8) & 0xff], p6 = kFP4B[(q.y >> 16) & 0xff], p7 = kFP4B[q.y >> 24];
    return dot(float4(p0.x, p1.x, p2.x, p3.x), x[0]) + dot(float4(p4.x, p5.x, p6.x, p7.x), x[1]) +
           dot(float4(p0.y, p1.y, p2.y, p3.y), x[2]) + dot(float4(p4.y, p5.y, p6.y, p7.y), x[3]);
}

// xStride: elements between the input rows of consecutive tokens (multi-token passes; grid y = token * NUSED + slot)
struct DExpArgs { float beta; float lbeta; uint xStride; uint pad1; };

// expert gate/up projection + SiTU activation, NVFP4 weights.  Grid: FF x NUSED SIMD groups; each computes
// the gate row i and the up row FF+i of one selected expert.
kernel void d_gate_up_nv(constant DExpArgs & a, device const uchar * W, device const float * x, device const float * stab,
                         device const uint * route, device float * A,
                         uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint i = tg.x, k = tg.y;
    route += (k / NUSED) * 3 * NUSED;
    x += (ulong) (k / NUSED) * a.xStride;
    const uint e = route[k % NUSED];
    const uint nsub = D / 16, rowBytes = D / 16 + D / 2;
    device const uchar * rg = W + ((ulong) e * 2 * FF + i) * rowBytes;
    device const uchar * ru = rg + (ulong) FF * rowBytes;
    device const uint2 * ng = (device const uint2 *) (rg + nsub);
    device const uint2 * nu = (device const uint2 *) (ru + nsub);
    device const float4 * xv = (device const float4 *) x;
    float sg = 0, su = 0;
    for (uint b = tis; b < nsub; b += SW) {
        sg += nv_dot16(ng[b], xv + 4 * b) * stab[rg[b]];
        su += nv_dot16(nu[b], xv + 4 * b) * stab[ru[b]];
    }
    sg = simd_sum(sg);
    su = simd_sum(su);
    if (tis == 0) {
        const float s = ((device const float *) route)[2 * NUSED + k % NUSED];
        A[k * FF + i] = situ(sg * s, su * s, a.beta, a.lbeta);
    }
}

// same with FP16 weights
kernel void d_gate_up_h(constant DExpArgs & a, device const half * W, device const float * x,
                        device const uint * route, device float * A,
                        uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint i = tg.x, k = tg.y;
    route += (k / NUSED) * 3 * NUSED;
    x += (ulong) (k / NUSED) * a.xStride;
    const uint e = route[k % NUSED];
    device const half4 * wg = (device const half4 *) (W + ((ulong) e * 2 * FF + i) * D);
    device const half4 * wu = wg + (ulong) FF * D / 4;
    device const float4 * xv = (device const float4 *) x;
    float sg = 0, su = 0;
    for (uint b = tis; b < D / 4; b += SW) {
        const float4 v = xv[b];
        sg += dot(float4(wg[b]), v);
        su += dot(float4(wu[b]), v);
    }
    sg = simd_sum(sg);
    su = simd_sum(su);
    if (tis == 0) {
        const float s = ((device const float *) route)[2 * NUSED + k % NUSED];
        A[k * FF + i] = situ(sg * s, su * s, a.beta, a.lbeta);
    }
}

// expert down projection, stage 1: one SIMD group per (row pair, selected expert) -> unweighted partials [NUSED][D]
kernel void d_down_nv(constant DOutArgs & a, device const uchar * W, device const float * A, device const float * stab,
                      device const uint * route, device float * part,
                      uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * 2, k = tg.y;
    const uint nsub = FF / 16, rowBytes = FF / 16 + FF / 2;
    device const uchar * rowA = W + ((ulong) route[(k / NUSED) * 3 * NUSED + k % NUSED] * D + r0) * rowBytes;
    device const uchar * rowB = rowA + rowBytes;
    device const uint2 * na = (device const uint2 *) (rowA + nsub);
    device const uint2 * nb = (device const uint2 *) (rowB + nsub);
    device const float4 * av = (device const float4 *) (A + k * FF);
    float sa = 0, sb = 0;
    for (uint b = tis; b < nsub; b += SW) {
        sa += nv_dot16(na[b], av + 4 * b) * stab[rowA[b]];
        sb += nv_dot16(nb[b], av + 4 * b) * stab[rowB[b]];
    }
    sa = simd_sum(sa);
    sb = simd_sum(sb);
    if (tis == 0) { part[k * D + r0] = sa; part[k * D + r0 + 1] = sb; }
}

kernel void d_down_h(constant DOutArgs & a, device const half * W, device const float * A,
                     device const uint * route, device float * part,
                     uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * 2, k = tg.y;
    device const half4 * wa = (device const half4 *) (W + ((ulong) route[(k / NUSED) * 3 * NUSED + k % NUSED] * D + r0) * FF);
    device const half4 * wb = wa + FF / 4;
    device const float4 * av = (device const float4 *) (A + k * FF);
    float sa = 0, sb = 0;
    for (uint b = tis; b < FF / 4; b += SW) {
        const float4 v = av[b];
        sa += dot(float4(wa[b]), v);
        sb += dot(float4(wb[b]), v);
    }
    sa = simd_sum(sa);
    sb = simd_sum(sb);
    if (tis == 0) { part[k * D + r0] = sa; part[k * D + r0 + 1] = sb; }
}

// stage 2: weighted sum over the experts + conv + residual, one thread per output row
kernel void d_down_fin(constant DOutArgs & a, device const float * part, device const uint * route, device const float * convw,
                       device const float * stIn, device float * stOut, device float * cur, uint gid [[thread_position_in_grid]]) {
    if (gid >= D) return;
    device const float * w = (device const float *) route + NUSED;
    float y = 0;
    for (uint k = 0; k < NUSED; ++k) y += part[k * D + gid] * w[k];
    conv_epilogue(gid, y, a, convw, stIn, stOut, cur);
}

// output head (FP16) with soft cap; two vocabulary rows per SIMD group
struct DLogitArgs { uint rows; float cap; };

kernel void d_logits(constant DLogitArgs & a, device const half * W, device const float * x, device float * logits,
                     uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * 2;
    device const half4 * w0 = (device const half4 *) (W + (ulong) r0 * D);
    device const half4 * w1 = w0 + D / 4;
    device const float4 * xv = (device const float4 *) x;
    float s0 = 0, s1 = 0;
    for (uint i = tis; i < D / 4; i += SW) {
        const float4 v = xv[i];
        s0 += dot(float4(w0[i]), v);
        s1 += dot(float4(w1[i]), v);
    }
    s0 = simd_sum(s0);
    s1 = simd_sum(s1);
    if (tis == 0) {
        logits[r0] = a.cap > 0 ? a.cap * tanh(s0 / a.cap) : s0;
        logits[r0 + 1] = a.cap > 0 ? a.cap * tanh(s1 / a.cap) : s1;
    }
}

kernel void d_copy(constant CountArgs & a, device const float * src, device float * dst, uint gid [[thread_position_in_grid]]) {
    if (gid < a.w) dst[gid] = src[gid];
}

// ================================================================================================
// 8-bit decode weights ("q8"): rows of [K/32 half scales][K int8], one scale per 32 weights, i.e. GGUF
// Q8_0 blocks de-interleaved.  Q8_0 tensors of the file are used verbatim; 16-bit tensors are converted
// (Q8_0-level error).  Only the bandwidth-bound decode mat-vecs use them.
// ================================================================================================

kernel void k_f16_to_q8(constant NvArgs & a, device const half * src, device uchar * dst, uint2 gid [[thread_position_in_grid]]) {
    const uint nblk = a.K / 32;
    if (gid.x >= nblk || gid.y >= a.rows) return;
    device const half4 * w = (device const half4 *) (src + (ulong) gid.y * a.K + gid.x * 32);
    float4 m = 0;
    for (uint i = 0; i < 8; ++i) m = max(m, abs(float4(w[i])));
    const float mx = max(max(m.x, m.y), max(m.z, m.w));
    device uchar * row = dst + (ulong) gid.y * a.rowBytes;
    const half hs = half(mx / 127.0f);
    ((device half *) row)[gid.x] = hs;
    const float sc = float(hs);
    const float inv = sc > 0 ? 1.0f / sc : 0.0f;
    device packed_char4 * q = (device packed_char4 *) (row + nblk * 2 + gid.x * 32);
    for (uint i = 0; i < 8; ++i) q[i] = char4(clamp(round(float4(w[i]) * inv), -127.0f, 127.0f));
}

// FP16 rows -> tiled 8-bit F_Q8T: [M/64][K/32] tiles of [64 half scales (128B)][64 x 32 int8 (2048B)]
#define M8T 64u
#define Q8T_UNIT (M8T * 34u)
#define N4L_UNIT (M8T * 20u)

kernel void k_f16_to_q8t(constant NvArgs & a, device const half * src, device uchar * dst, uint2 gid [[thread_position_in_grid]]) {
    const uint nblk = a.K / 32;
    if (gid.x >= nblk || gid.y >= a.rows) return;
    device const half4 * w = (device const half4 *) (src + (ulong) gid.y * a.K + gid.x * 32);
    float4 m = 0;
    for (uint i = 0; i < 8; ++i) m = max(m, abs(float4(w[i])));
    const float mx = max(max(m.x, m.y), max(m.z, m.w));
    const half hs = half(mx / 127.0f);
    const float sc = float(hs);
    const float inv = sc > 0 ? 1.0f / sc : 0.0f;
    const uint tg = gid.y >> 6, rl = gid.y & 63u;
    device uchar * t = dst + (ulong) tg * (M8T * (a.K + a.K / 16)) + (ulong) gid.x * Q8T_UNIT;
    ((device half *) t)[rl] = hs;
    device packed_char4 * q = (device packed_char4 *) (t + M8T * 2 + rl * 32);
    for (uint i = 0; i < 8; ++i) q[i] = char4(clamp(round(float4(w[i]) * inv), -127.0f, 127.0f));
}

// FP16 rows -> tiled 4-bit affine F_N4L: [M/64][K/32] tiles of [64 half2 (a,b) (256B)][64 x 16 uint4b bytes (1024B)]
// value = a * q + b, q in [0..15], low nibble = even element, high nibble = odd element (Metal uint4b_format).
kernel void k_f16_to_n4l(constant NvArgs & a, device const half * src, device uchar * dst, uint2 gid [[thread_position_in_grid]]) {
    const uint nblk = a.K / 32;
    if (gid.x >= nblk || gid.y >= a.rows) return;
    device const half * w = src + (ulong) gid.y * a.K + gid.x * 32;
    float lo = float(w[0]), hi = lo;
    for (uint i = 1; i < 32; ++i) { const float v = float(w[i]); lo = min(lo, v); hi = max(hi, v); }
    const half ha = half((hi - lo) / 15.0f), hb = half(lo);
    const float fa = float(ha), fb = float(hb);
    const float inv = fa > 0 ? 1.0f / fa : 0.0f;
    const uint tg = gid.y >> 6, rl = gid.y & 63u;
    device uchar * t = dst + (ulong) tg * (M8T * (a.K / 2 + a.K / 8)) + (ulong) gid.x * N4L_UNIT;
    ((device half2 *) t)[rl] = half2(ha, hb);
    device uchar * q = t + M8T * 4 + rl * 16;
    for (uint i = 0; i < 16; ++i) {
        const uint q0 = (uint) clamp(round((float(w[2 * i]) - fb) * inv), 0.0f, 15.0f);
        const uint q1 = (uint) clamp(round((float(w[2 * i + 1]) - fb) * inv), 0.0f, 15.0f);
        q[i] = uchar(q0 | (q1 << 4));
    }
}

// dot of one tiled F_Q8T row with f32 x (single-token decode)
static inline float q8t_row_dot(device const uchar * W, const uint r, const uint K, device const float4 * x, const ushort tis) {
    const uint nb = K / 32;
    const uint rl = r & 63u;
    device const uchar * base = W + (ulong) (r >> 6) * (M8T * (K + K / 16));
    float acc = 0;
    for (uint u = tis; u < nb; u += SW) {
        device const uchar * t = base + (ulong) u * Q8T_UNIT;
        const float sc = float(((device const half *) t)[rl]);
        device const packed_char4 * q = (device const packed_char4 *) (t + M8T * 2 + rl * 32);
        float s = 0;
        for (uint i = 0; i < 8; ++i) s += dot(float4(char4(q[i])), x[u * 8 + i]);
        acc += s * sc;
    }
    return acc;
}

// dot of two consecutive tiled F_Q8T rows (r0, r0+1, r0 even so both live in the same 64-row tile)
// with f32 x: loads x once per 32-element block and shares it across both rows.
static inline float2 q8t_row_dot2(device const uchar * W, const uint r0, const uint K, device const float4 * x, const ushort tis) {
    const uint nb = K / 32;
    const uint rl = r0 & 63u;
    device const uchar * base = W + (ulong) (r0 >> 6) * (M8T * (K + K / 16));
    float acc0 = 0, acc1 = 0;
    for (uint u = tis; u < nb; u += SW) {
        device const uchar * t = base + (ulong) u * Q8T_UNIT;
        device const half * sc = (device const half *) t;
        device const packed_char4 * q0 = (device const packed_char4 *) (t + M8T * 2 + rl * 32);
        device const packed_char4 * q1 = q0 + 8;
        float s0 = 0, s1 = 0;
        for (uint i = 0; i < 8; ++i) {
            const float4 xv = x[u * 8 + i];
            s0 += dot(float4(char4(q0[i])), xv);
            s1 += dot(float4(char4(q1[i])), xv);
        }
        acc0 += s0 * float(sc[rl]);
        acc1 += s1 * float(sc[rl + 1]);
    }
    return float2(acc0, acc1);
}

// dot of four consecutive tiled F_Q8T rows (r0..r0+3, r0 multiple of 4 so all 4 live in the same 64-row tile)
static inline float4 q8t_row_dot4(device const uchar * W, const uint r0, const uint K, device const float4 * x, const ushort tis) {
    const uint nb = K / 32;
    const uint rl = r0 & 63u;
    device const uchar * base = W + (ulong) (r0 >> 6) * (M8T * (K + K / 16));
    float acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (uint u = tis; u < nb; u += SW) {
        device const uchar * t = base + (ulong) u * Q8T_UNIT;
        device const half * sc = (device const half *) t;
        device const packed_char4 * q0 = (device const packed_char4 *) (t + M8T * 2 + rl * 32);
        device const packed_char4 * q1 = q0 + 8;
        device const packed_char4 * q2 = q0 + 16;
        device const packed_char4 * q3 = q0 + 24;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            const float4 xv = x[u * 8 + i];
            s0 += dot(float4(char4(q0[i])), xv);
            s1 += dot(float4(char4(q1[i])), xv);
            s2 += dot(float4(char4(q2[i])), xv);
            s3 += dot(float4(char4(q3[i])), xv);
        }
        acc0 += s0 * float(sc[rl]);
        acc1 += s1 * float(sc[rl + 1]);
        acc2 += s2 * float(sc[rl + 2]);
        acc3 += s3 * float(sc[rl + 3]);
    }
    return float4(acc0, acc1, acc2, acc3);
}

// dot of one flat int8 row with x (K multiple of 32); used by MoE experts
static inline float q8_row_dot(device const uchar * row, const uint K, device const float4 * x, const ushort tis) {
    device const half * sc = (device const half *) row;
    device const packed_char4 * q = (device const packed_char4 *) (row + K / 16);
    float acc = 0;
    for (uint u = tis; u < K / 32; u += SW) {
        float s = 0;
        for (uint i = 0; i < 8; ++i) s += dot(float4(char4(q[u * 8 + i])), x[u * 8 + i]);
        acc += s * float(sc[u]);
    }
    return acc;
}

// dot of two consecutive flat Q8 rows (r0, r0+1) with x: loads x once per 32-element block
static inline float2 q8_row_dot2(device const uchar * row0, device const uchar * row1, const uint K, device const float4 * x, const ushort tis) {
    device const half * sc0 = (device const half *) row0;
    device const half * sc1 = (device const half *) row1;
    device const packed_char4 * q0 = (device const packed_char4 *) (row0 + K / 16);
    device const packed_char4 * q1 = (device const packed_char4 *) (row1 + K / 16);
    float acc0 = 0, acc1 = 0;
    for (uint u = tis; u < K / 32; u += SW) {
        float s0 = 0, s1 = 0;
        for (uint i = 0; i < 8; ++i) {
            const float4 xv = x[u * 8 + i];
            s0 += dot(float4(char4(q0[u * 8 + i])), xv);
            s1 += dot(float4(char4(q1[u * 8 + i])), xv);
        }
        acc0 += s0 * float(sc0[u]);
        acc1 += s1 * float(sc1[u]);
    }
    return float2(acc0, acc1);
}

kernel void d_proj_q8(constant DProjArgs & a, device const uchar * W, device const float * xin, device float * P,
                      uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * 2;
    const uint sel = r0 < a.kCol ? 0 : (r0 < a.vCol ? 1 : 2);
    device const float4 * x = (device const float4 *) (xin + sel * a.xStride);
    const uint rowBytes = D + D / 16;
    device const uchar * w0 = W + (ulong) r0 * rowBytes;
    const float2 s = q8_row_dot2(w0, w0 + rowBytes, D, x, tis);
    const float s0 = simd_sum(s.x), s1 = simd_sum(s.y);
    if (tis == 0) { P[r0] = s0; P[r0 + 1] = s1; }
}

kernel void d_wo_q8(constant DOutArgs & a, device const uchar * W, device const float * O, device const float * convw,
                    device const float * stIn, device float * stOut, device float * cur,
                    uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * 2;
    const uint rowBytes = DQ + DQ / 16;
    device const uchar * w0 = W + (ulong) r0 * rowBytes;
    const float2 s = q8_row_dot2(w0, w0 + rowBytes, DQ, (device const float4 *) O, tis);
    const float s0 = simd_sum(s.x), s1 = simd_sum(s.y);
    if (tis == 0) {
        conv_epilogue(r0, s0, a, convw, stIn, stOut, cur);
        conv_epilogue(r0 + 1, s1, a, convw, stIn, stOut, cur);
    }
}

// dot of two consecutive tiled F_N4L rows (r0, r0+1, r0 even) with f32 x: shares x and sum(x) across both rows
static inline float2 n4l_row_dot2(device const uchar * W, const uint r0, const uint K, device const float4 * x, const ushort tis) {
    const uint nb = K / 32;
    const uint rl = r0 & 63u;
    device const uchar * base = W + (ulong) (r0 >> 6) * (M8T * (K / 2 + K / 8));
    float acc0 = 0, acc1 = 0;
    for (uint u = tis; u < nb; u += SW) {
        device const uchar * t = base + (ulong) u * N4L_UNIT;
        const float2 ab0 = float2(((device const half2 *) t)[rl]);
        const float2 ab1 = float2(((device const half2 *) t)[rl + 1]);
        device const uint * q0 = (device const uint *) (t + M8T * 4 + rl * 16);
        device const uint * q1 = q0 + 4;
        float s0 = 0, s1 = 0, xs = 0;
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            const uint v0 = q0[c], v1 = q1[c];
            const float4 xa = x[u * 8 + 2 * c], xb = x[u * 8 + 2 * c + 1];
            const float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
            xs += (xe.x + xe.y + xe.z + xe.w) + (xo.x + xo.y + xo.z + xo.w);
            s0 += dot(float4(as_type<uchar4>(v0 & 0x0F0F0F0Fu)), xe) + dot(float4(as_type<uchar4>((v0 >> 4) & 0x0F0F0F0Fu)), xo);
            s1 += dot(float4(as_type<uchar4>(v1 & 0x0F0F0F0Fu)), xe) + dot(float4(as_type<uchar4>((v1 >> 4) & 0x0F0F0F0Fu)), xo);
        }
        acc0 += s0 * ab0.x + xs * ab0.y;
        acc1 += s1 * ab1.x + xs * ab1.y;
    }
    return float2(acc0, acc1);
}

// dot of four consecutive tiled F_N4L rows (r0..r0+3, r0 multiple of 4) with f32 x: shares x and sum(x) across 4 rows
static inline float4 n4l_row_dot4(device const uchar * W, const uint r0, const uint K, device const float4 * x, const ushort tis) {
    const uint nb = K / 32;
    const uint rl = r0 & 63u;
    device const uchar * base = W + (ulong) (r0 >> 6) * (M8T * (K / 2 + K / 8));
    float acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    for (uint u = tis; u < nb; u += SW) {
        device const uchar * t = base + (ulong) u * N4L_UNIT;
        device const half2 * ab = (device const half2 *) t + rl;
        const float2 ab0 = float2(ab[0]), ab1 = float2(ab[1]), ab2 = float2(ab[2]), ab3 = float2(ab[3]);
        device const uint * q0 = (device const uint *) (t + M8T * 4 + rl * 16);
        device const uint * q1 = q0 + 4, * q2 = q0 + 8, * q3 = q0 + 12;
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0, xs = 0;
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            const uint v0 = q0[c], v1 = q1[c], v2 = q2[c], v3 = q3[c];
            const float4 xa = x[u * 8 + 2 * c], xb = x[u * 8 + 2 * c + 1];
            const float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
            xs += (xe.x + xe.y + xe.z + xe.w) + (xo.x + xo.y + xo.z + xo.w);
            s0 += dot(float4(as_type<uchar4>(v0 & 0x0F0F0F0Fu)), xe) + dot(float4(as_type<uchar4>((v0 >> 4) & 0x0F0F0F0Fu)), xo);
            s1 += dot(float4(as_type<uchar4>(v1 & 0x0F0F0F0Fu)), xe) + dot(float4(as_type<uchar4>((v1 >> 4) & 0x0F0F0F0Fu)), xo);
            s2 += dot(float4(as_type<uchar4>(v2 & 0x0F0F0F0Fu)), xe) + dot(float4(as_type<uchar4>((v2 >> 4) & 0x0F0F0F0Fu)), xo);
            s3 += dot(float4(as_type<uchar4>(v3 & 0x0F0F0F0Fu)), xe) + dot(float4(as_type<uchar4>((v3 >> 4) & 0x0F0F0F0Fu)), xo);
        }
        acc0 += s0 * ab0.x + xs * ab0.y;
        acc1 += s1 * ab1.x + xs * ab1.y;
        acc2 += s2 * ab2.x + xs * ab2.y;
        acc3 += s3 * ab3.x + xs * ab3.y;
    }
    return float4(acc0, acc1, acc2, acc3);
}

kernel void d_proj_n4(constant DProjArgs & a, device const uchar * W, device const float * xin, device float * P,
                      uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * 4;
    const uint sel = r0 < a.kCol ? 0 : (r0 < a.vCol ? 1 : 2);
    device const float4 * x = (device const float4 *) (xin + sel * a.xStride);
    const float4 s = n4l_row_dot4(W, r0, D, x, tis);
    const float s0 = simd_sum(s.x), s1 = simd_sum(s.y), s2 = simd_sum(s.z), s3 = simd_sum(s.w);
    if (tis == 0) { P[r0] = s0; P[r0 + 1] = s1; P[r0 + 2] = s2; P[r0 + 3] = s3; }
}

kernel void d_wo_n4(constant DOutArgs & a, device const uchar * W, device const float * O, device const float * convw,
                    device const float * stIn, device float * stOut, device float * cur,
                    uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * 4;
    const float4 s = n4l_row_dot4(W, r0, DQ, (device const float4 *) O, tis);
    const float s0 = simd_sum(s.x), s1 = simd_sum(s.y), s2 = simd_sum(s.z), s3 = simd_sum(s.w);
    if (tis == 0) {
        conv_epilogue(r0, s0, a, convw, stIn, stOut, cur);
        conv_epilogue(r0 + 1, s1, a, convw, stIn, stOut, cur);
        conv_epilogue(r0 + 2, s2, a, convw, stIn, stOut, cur);
        conv_epilogue(r0 + 3, s3, a, convw, stIn, stOut, cur);
    }
}

kernel void d_logits_q8(constant DLogitArgs & a, device const uchar * W, device const float * x, device float * logits,
                        uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * 4;
    const float4 s = q8t_row_dot4(W, r0, D, (device const float4 *) x, tis);
    const float s0 = simd_sum(s.x), s1 = simd_sum(s.y), s2 = simd_sum(s.z), s3 = simd_sum(s.w);
    if (tis == 0) {
        logits[r0]     = a.cap > 0 ? a.cap * tanh(s0 / a.cap) : s0;
        logits[r0 + 1] = a.cap > 0 ? a.cap * tanh(s1 / a.cap) : s1;
        logits[r0 + 2] = a.cap > 0 ? a.cap * tanh(s2 / a.cap) : s2;
        logits[r0 + 3] = a.cap > 0 ? a.cap * tanh(s3 / a.cap) : s3;
    }
}

kernel void d_logits_n4(constant DLogitArgs & a, device const uchar * W, device const float * x, device float * logits,
                        uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * 4;
    const float4 s = n4l_row_dot4(W, r0, D, (device const float4 *) x, tis);
    const float s0 = simd_sum(s.x), s1 = simd_sum(s.y), s2 = simd_sum(s.z), s3 = simd_sum(s.w);
    if (tis == 0) {
        logits[r0]     = a.cap > 0 ? a.cap * tanh(s0 / a.cap) : s0;
        logits[r0 + 1] = a.cap > 0 ? a.cap * tanh(s1 / a.cap) : s1;
        logits[r0 + 2] = a.cap > 0 ? a.cap * tanh(s2 / a.cap) : s2;
        logits[r0 + 3] = a.cap > 0 ? a.cap * tanh(s3 / a.cap) : s3;
    }
}

// Hardware matmul2d decode kernels for multi-token passes (N <= 8) on tiled F_Q8T and F_N4L
struct DMmArgs { uint N; uint M; uint K; uint ldx; uint ldy; uint xsStride; float cap; uint pad; };

kernel void d_mm8_8(constant DMmArgs & a, device const uchar * W, device const half * x, device float * y,
                    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint m0 = tg.x * M8T;
    const uint tm = min((uint) M8T, a.M - m0);
    const uint nb = a.K / 32;
    device const uchar * base = W + (ulong) tg.x * (M8T * (a.K + a.K / 16));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(8, M8T, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<2>> mm;
    auto tX0 = tensor((device half *) x, extents<int32_t, 32, 8>(), array<int, 2>({1, (int) a.ldx}));
    auto tQ0 = tensor((device signed char *) (base + 2 * M8T), extents<int32_t, 32, M8T>(), array<int, 2>({1, 32}));
    auto co = mm.get_destination_cooperative_tensor<decltype(tX0), decltype(tQ0), float>();
    constexpr ushort CAP = (8 * M8T) / (32 * 2) * 2;
    float acc[CAP];
    ushort row[CAP];
    const ushort cap = min((ushort) co.get_capacity(), CAP);
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) {
        acc[i] = 0.0f;
        row[i] = min((ushort) co.get_multidimensional_index(i)[0], (ushort) (M8T - 1));
    }
    for (uint u = 0; u < nb; ++u) {
        device const uchar * t = base + (ulong) u * Q8T_UNIT;
        auto tX = tensor((device half *) x + u * 32, extents<int32_t, 32, 8>(), array<int, 2>({1, (int) a.ldx}));
        auto tQ = tensor((device signed char *) (t + 2 * M8T), extents<int32_t, 32, M8T>(), array<int, 2>({1, 32}));
        mm.run(tX, tQ, co);
        device const half * sc = (device const half *) t;
        #pragma unroll
        for (ushort i = 0; i < cap; ++i) acc[i] += float(sc[row[i]]) * co[i];
    }
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) {
        float v = acc[i];
        if (a.cap > 0) v = a.cap * tanh(v / a.cap);
        co[i] = v;
    }
    auto tD = tensor(y + m0, dextents<int32_t, 2>((int) tm, (int) a.N), array<int, 2>({1, (int) a.ldy}));
    co.store(tD);
}

// Per-32-element row sums of half x [N x K] for F_N4L affine term
kernel void k_row_sum32(constant DMmArgs & a, device const half * x, device float * xs,
                        uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint u = tg.x, n = tg.y;
    const float v = float(x[(ulong) n * a.ldx + u * 32 + tis]);
    const float s = simd_sum(v);
    if (tis == 0) xs[(ulong) n * a.xsStride + u] = s;
}

kernel void d_mm4_8(constant DMmArgs & a, device const uchar * W, device const half * x, device float * y, device const float * xs,
                    uint3 tg [[threadgroup_position_in_grid]]) {
    const uint m0 = tg.x * M8T;
    const uint tm = min((uint) M8T, a.M - m0);
    const uint nb = a.K / 32;
    device const uchar * base = W + (ulong) tg.x * (M8T * (a.K / 2 + a.K / 8));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(8, M8T, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply), execution_simdgroups<2>> mm;
    auto tX0 = tensor((device half *) x, extents<int32_t, 32, 8>(), array<int, 2>({1, (int) a.ldx}));
    auto tQ0 = tensor<device uint4b_format, extents<int32_t, 32, M8T>, tensor_inline>((device uchar *) (base + 4 * M8T), extents<int32_t, 32, M8T>(), array<int, 2>({1, 32}));
    auto co = mm.get_destination_cooperative_tensor<decltype(tX0), decltype(tQ0), float>();
    constexpr ushort CAP = (8 * M8T) / (32 * 2) * 2;
    float acc[CAP];
    ushort row[CAP], tok[CAP];
    const ushort cap = min((ushort) co.get_capacity(), CAP);
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) {
        acc[i] = 0.0f;
        row[i] = min((ushort) co.get_multidimensional_index(i)[0], (ushort) (M8T - 1));
        tok[i] = min((ushort) co.get_multidimensional_index(i)[1], (ushort) 7);
    }
    for (uint u = 0; u < nb; ++u) {
        device const uchar * t = base + (ulong) u * N4L_UNIT;
        auto tX = tensor((device half *) x + u * 32, extents<int32_t, 32, 8>(), array<int, 2>({1, (int) a.ldx}));
        auto tQ = tensor<device uint4b_format, extents<int32_t, 32, M8T>, tensor_inline>((device uchar *) (t + 4 * M8T), extents<int32_t, 32, M8T>(), array<int, 2>({1, 32}));
        mm.run(tX, tQ, co);
        device const half2 * ab = (device const half2 *) t;
        #pragma unroll
        for (ushort i = 0; i < cap; ++i) {
            const float2 s = float2(ab[row[i]]);
            acc[i] += s.x * co[i] + s.y * xs[(uint) tok[i] * a.xsStride + u];
        }
    }
    #pragma unroll
    for (ushort i = 0; i < cap; ++i) {
        float v = acc[i];
        if (a.cap > 0) v = a.cap * tanh(v / a.cap);
        co[i] = v;
    }
    auto tD = tensor(y + m0, dextents<int32_t, 2>((int) tm, (int) a.N), array<int, 2>({1, (int) a.ldy}));
    co.store(tD);
}

kernel void d_gate_up_q8(constant DExpArgs & a, device const uchar * W, device const float * x,
                         device const uint * route, device float * A,
                         uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint i = tg.x, k = tg.y;
    route += (k / NUSED) * 3 * NUSED;
    x += (ulong) (k / NUSED) * a.xStride;
    const uint rowBytes = D + D / 16;
    device const uchar * rg = W + ((ulong) route[k % NUSED] * 2 * FF + i) * rowBytes;
    device const float4 * xv = (device const float4 *) x;
    const float sg = simd_sum(q8_row_dot(rg, D, xv, tis));
    const float su = simd_sum(q8_row_dot(rg + (ulong) FF * rowBytes, D, xv, tis));
    if (tis == 0) {
        const float s = ((device const float *) route)[2 * NUSED + k % NUSED];
        A[k * FF + i] = situ(sg * s, su * s, a.beta, a.lbeta);
    }
}

kernel void d_down_q8(constant DOutArgs & a, device const uchar * W, device const float * A,
                      device const uint * route, device float * part,
                      uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = tg.x * 2, k = tg.y;
    const uint rowBytes = FF + FF / 16;
    device const uchar * rowA = W + ((ulong) route[(k / NUSED) * 3 * NUSED + k % NUSED] * D + r0) * rowBytes;
    device const float4 * av = (device const float4 *) (A + k * FF);
    const float sa = simd_sum(q8_row_dot(rowA, FF, av, tis));
    const float sb = simd_sum(q8_row_dot(rowA + rowBytes, FF, av, tis));
    if (tis == 0) { part[k * D + r0] = sa; part[k * D + r0 + 1] = sb; }
}


// ================================================================================================
// experts in GGUF Q4_K / Q5_0, read in place by the decode mat-vecs (no 8-bit copies needed).
// Both are repacked per row at load time into 32-weight units of 16 bytes: byte j holds weight j
// (low nibble) and weight 16 + j (high nibble).
//   Q4_K row: [K/256 x (d, dmin) halves][K/32 x (scale, min) bytes][K/2 nibble bytes];  w = d*scale*q - dmin*min
//   Q5_0 row: [K/32 halves d][K/32 uints of high bits][K/2 nibble bytes];                w = d*(q - 16)
// ================================================================================================

// sum of (a*q + b) * x over one 32-weight unit; `hi` carries a fifth bit per weight (0 for 4-bit data)
static inline float unit_dot32(device const uint * nib, const uint hi, const float a, const float b, device const float4 * x) {
    float s = 0;
    for (uint w = 0; w < 4; ++w) {
        const uint u = nib[w];
        const uint4 sh = uint4(0, 1, 2, 3) + 4 * w;
        const float4 lo = float4(as_type<uchar4>(u & 0x0F0F0F0Fu)) + float4((uint4(hi) >> sh) & 1u) * 16.0f;
        const float4 hh = float4(as_type<uchar4>((u >> 4) & 0x0F0F0F0Fu)) + float4((uint4(hi) >> (sh + 16)) & 1u) * 16.0f;
        s += dot(lo * a + b, x[w]) + dot(hh * a + b, x[4 + w]);
    }
    return s;
}

static inline float q4k_row_dot(device const uchar * row, const uint K, device const float4 * x, const ushort tis) {
    const uint nu = K / 32;
    device const half * dm = (device const half *) row;
    device const uchar * sm = row + K / 64;
    device const uint * nib = (device const uint *) (row + K / 64 + nu * 2);
    float acc = 0;
    for (uint u = tis; u < nu; u += SW) {
        const float a = float(dm[2 * (u / 8)]) * float(sm[2 * u]);
        const float b = -float(dm[2 * (u / 8) + 1]) * float(sm[2 * u + 1]);
        acc += unit_dot32(nib + u * 4, 0u, a, b, x + u * 8);
    }
    return acc;
}

static inline float q50_row_dot(device const uchar * row, const uint K, device const float4 * x, const ushort tis) {
    const uint nu = K / 32;
    device const half * d = (device const half *) row;
    device const uint * qh = (device const uint *) (row + nu * 2);
    device const uint * nib = qh + nu;
    float acc = 0;
    for (uint u = tis; u < nu; u += SW) {
        const float a = float(d[u]);
        acc += unit_dot32(nib + u * 4, qh[u], a, -16.0f * a, x + u * 8);
    }
    return acc;
}

static inline float q5k_row_dot(device const uchar * row, const uint K, device const float4 * x, const ushort tis) {
    const uint nu = K / 32;
    device const half * dm = (device const half *) row;
    device const uchar * sm = row + K / 64;
    device const uint * qh = (device const uint *) (row + K / 64 + nu * 2);
    device const uint * nib = qh + nu;
    float acc = 0;
    for (uint u = tis; u < nu; u += SW) {
        const float a = float(dm[2 * (u / 8)]) * float(sm[2 * u]);
        const float b = -float(dm[2 * (u / 8) + 1]) * float(sm[2 * u + 1]);
        acc += unit_dot32(nib + u * 4, qh[u], a, b, x + u * 8);
    }
    return acc;
}

#define Q4K_ROW(K) ((K) / 64 + (K) / 16 + (K) / 2)
#define Q5K_ROW(K) ((K) / 64 + (K) / 16 + (K) / 8 + (K) / 2)
#define Q50_ROW(K) ((K) / 16 + (K) / 8 + (K) / 2)

#define GATE_UP_KERNEL(NAME, DOT, ROWB) \
kernel void NAME(constant DExpArgs & a, device const uchar * W, device const float * x, \
                 device const uint * route, device float * A, \
                 uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) { \
    const uint i = tg.x, k = tg.y; \
    route += (k / NUSED) * 3 * NUSED; \
    x += (ulong) (k / NUSED) * a.xStride; \
    const uint rowBytes = ROWB(D); \
    device const uchar * rg = W + ((ulong) route[k % NUSED] * 2 * FF + i) * rowBytes; \
    device const float4 * xv = (device const float4 *) x; \
    const float sg = simd_sum(DOT(rg, D, xv, tis)); \
    const float su = simd_sum(DOT(rg + (ulong) FF * rowBytes, D, xv, tis)); \
    if (tis == 0) { \
        const float s = ((device const float *) route)[2 * NUSED + k % NUSED]; \
        A[k * FF + i] = situ(sg * s, su * s, a.beta, a.lbeta); \
    } \
}

#define DOWN_KERNEL(NAME, DOT, ROWB) \
kernel void NAME(constant DOutArgs & a, device const uchar * W, device const float * A, \
                 device const uint * route, device float * part, \
                 uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) { \
    const uint r0 = tg.x * 2, k = tg.y; \
    const uint rowBytes = ROWB(FF); \
    device const uchar * rowA = W + ((ulong) route[(k / NUSED) * 3 * NUSED + k % NUSED] * D + r0) * rowBytes; \
    device const float4 * av = (device const float4 *) (A + k * FF); \
    const float sa = simd_sum(DOT(rowA, FF, av, tis)); \
    const float sb = simd_sum(DOT(rowA + rowBytes, FF, av, tis)); \
    if (tis == 0) { part[k * D + r0] = sa; part[k * D + r0 + 1] = sb; } \
}

GATE_UP_KERNEL(d_gate_up_q4k, q4k_row_dot, Q4K_ROW)
GATE_UP_KERNEL(d_gate_up_q5k, q5k_row_dot, Q5K_ROW)
GATE_UP_KERNEL(d_gate_up_q50, q50_row_dot, Q50_ROW)
DOWN_KERNEL(d_down_q4k, q4k_row_dot, Q4K_ROW)
DOWN_KERNEL(d_down_q5k, q5k_row_dot, Q5K_ROW)
DOWN_KERNEL(d_down_q50, q50_row_dot, Q50_ROW)
