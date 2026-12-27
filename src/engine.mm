// Inkling-2-Mini inference engine for Apple M5 Max (Metal).
//
// Two execution paths share one set of weights and one recurrent state:
//   * prefill  - batched prompt processing built on Metal Performance Primitives GEMM: Hadamard-rotated INT8
//                weights by default (Metal 4.1, lossy), FP16 with --precise or --low-mem
//   * decode   - single-token generation with fused, bandwidth-bound mat-vec kernels (NVFP4 / FP16 weights)
//
// Architecture notes (matching the reference graph):
//   24 physical blocks; blocks [loopStart, loopEnd) are executed loopCount times ("visits": 48 in total),
//   each visit has its own KV cache and convolution state.  5 of 6 blocks use sliding-window attention.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>

#include "engine.h"
#include "gguf.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <unordered_map>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "quant_tables.h"
#include "kernels_metal.h"   // generated: kernels_metal_src[] / kernels_metal_src_len

namespace ink {

namespace {

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ---- argument structs (must match kernels.metal) -------------------------------------------------
struct CountArgs { uint32_t w, h; float f; uint32_t pad; };
struct NvArgs { uint32_t rows, K, rowBytes, pad; };
struct GemmArgs { uint32_t N, M, K, ldb, ldc, pad0, pad1, pad2; };
struct HadQArgs { uint32_t rows, K, lds, pad; };
struct DMmArgs { uint32_t N, M, K, ldx, ldy, xsStride; float cap; uint32_t pad; };
struct MoeArgs { uint32_t M, K, nTiles, pad; };
struct MoeQArgs { uint32_t M, K; float beta, lbeta; };
struct Quant128Args { uint32_t rows, K, nKB, pad; };
struct MoeSortArgs { uint32_t R, nChunks, chunkSz, mTilesGU, mTilesDN, use128, pad1, pad2; };
struct XHadArgs { uint32_t rowsPerExp, K, rowBytes, pad; };
struct EmbedArgs { uint32_t N; float eps; };
struct NormArgs { uint32_t N; float eps; };
struct MixArgs {
    uint32_t N, nStates, nq, mode;
    uint32_t slot0, slot1, slot2, slot3;
    uint32_t nbStride, outStride, wantF32;
    float eps, mixEps, qscale;
    uint32_t wStride, scStride;
};
struct CtrlArgs { uint32_t N; float eps; uint32_t wantF32, pad; };
struct CtrlGate3Args { uint32_t N, xStride, msgStride, gateStride; float eps; uint32_t pad0, pad1, pad2; };
struct PrepQArgs { uint32_t N, pos0, PW, qCol, rCol; float qThr, rThr, tauAlpha, tauFloor; uint32_t useTau; float qScale; uint32_t pad0, pad1, pad2, pad3, pad4; };
struct PrepKVArgs {
    uint32_t N, pos0, PW, col, dynCol, useDyn, goff, isV;
    float thr, eps, invs;
    uint32_t slotMask, stStride, pad0, pad1, pad2;
};
struct ConvArgs { uint32_t N, C, goff, mode; float invs; uint32_t ldx, xcol, stStride; };
struct AttnArgs { uint32_t N, pos0, swa, slotMask, window, extent; float scale; uint32_t PW, sinkCol, gateCol, pad0, pad1; };
struct RouteArgs { uint32_t N; float wscale, eps; uint32_t pad; };
struct RowsArgs { uint32_t R, N; float beta, lbeta; };

// decode kernels
struct DEmbedArgs { uint32_t tok; float eps; };
struct DNormArgs { uint32_t nj, srcStride, dstStride, wOff0, wOff1, wOff2, useW; float eps; };
struct DMixArgs {
    uint32_t nStates, nq, mode, nbStride;
    uint32_t slot0, slot1, slot2, slot3;
    uint32_t outStride, wStride; float eps, mixEps, qscale; uint32_t pad0, pad1, pad2;
};
struct DGateArgs { uint32_t nj, xStride, msgStride; float eps; };
struct DCtrlArgs { uint32_t nj, rank, ctrlBase, per, xStride, msgStride, pad0, pad1; };
struct DProjArgs { uint32_t rows, kCol, vCol, xStride; };
struct DPrepArgs {
    uint32_t slot, qCol, rCol, kCol, vCol, kDynCol, vDynCol, useDyn;
    float qThr, rThr, tau, eps, invs; uint32_t stStride, pad0, pad1;
};
struct DAttnArgs { uint32_t pos, lo, nk, slotMask, extent; float scale; uint32_t nChunks, subChunks; };
struct KV8Args { uint32_t pos0, N, pad0, pad1; };
struct MAttnArgs { uint32_t N, pos0, nChunks, chunkKeys, extent, PW, sinkCol, gateCol, window, slotMask, base0, flags, chunk0, pad0, pad1, pad2; };
struct MCtrlArgs { uint32_t N, nj, rank, ctrlBase, per, xStride, msgStride, outStride, wOff0, wOff1, wOff2, wantF32; float eps; uint32_t pad0, pad1, pad2; };
struct DsMixArgs { uint32_t N, tapStride, wantF; float eps, m0, m1, m2, m3; };
struct DsEmbedArgs { uint32_t tok; float eps; uint32_t pad0, pad1; };
struct DsPrepArgs { uint32_t N, ldp, qCol, kCol, vCol, u0, slot0; float qscale, eps; uint32_t pad0, pad1, pad2; };
struct DsStepArgs { uint32_t step, vocab, hStride; float cap, minJoint; uint32_t pad0, pad1, pad2; };
struct MMvArgs { uint32_t K, ldx, ldy; float cap; };
struct MMvN4Args { uint32_t K, ldx, ldy, row0; };
const int MINI_MAX = 8;          // tokens per multi-token generation pass
const int MINI_CHUNK = 1024;     // keys per threadgroup of the multi-token attention
struct DMergeArgs { uint32_t nIn, nOut, final, sinkCol, gateCol, pad0, pad1, pad2; };
struct DOutArgs { uint32_t goff, mode; float invs; uint32_t stStride; };
struct DRouteArgs { float wscale, eps; uint32_t pad0, pad1; };
struct DExpArgs { float beta, lbeta; uint32_t xStride, pad1; };
struct DLogitArgs { uint32_t rows; float cap; };

struct B {
    id<MTLBuffer> buf;
    size_t off = 0;
    B(id<MTLBuffer> b, size_t o = 0) : buf(b), off(o) {}
};

float ue4m3(int x) {
    if (x == 0 || x == 0x7f) return 0.0f;
    const int e = (x >> 3) & 15, m = x & 7;
    const float raw = e == 0 ? ldexpf((float) m, -9) : ldexpf(1.0f + (float) m / 8.0f, e - 7);
    return raw * 0.5f;
}

// ---- GGUF weight formats -> f32 (CPU).  Elements [i0, i1) of a tensor's data; for block formats both
// bounds must be multiples of the block size (32 or 256).
bool dequant_supported(uint32_t type) {
    switch (type) {
        case GG_F32: case GG_F16: case GG_BF16: case GG_Q8_0: case GG_Q4_0: case GG_Q5_0: case GG_Q4_K: case GG_Q5_K: case GG_Q6_K:
        case GG_IQ2_XXS: case GG_IQ2_XS: case GG_IQ2_S: case GG_IQ3_XXS: case GG_IQ1_S: case GG_IQ4_XS: case GG_MXFP4: case GG_NVFP4: case GG_Q2_0:
            return true;
        default: return false;
    }
}

size_t dequant_block(uint32_t type) {
    switch (type) {
        case GG_Q8_0: case GG_Q4_0: case GG_Q5_0: case GG_MXFP4: return 32;
        case GG_NVFP4: case GG_Q2_0: return 64;
        case GG_Q4_K: case GG_Q5_K: case GG_Q6_K:
        case GG_IQ2_XXS: case GG_IQ2_XS: case GG_IQ2_S: case GG_IQ3_XXS: case GG_IQ1_S: case GG_IQ4_XS: return 256;
        default: return 1;
    }
}

const int8_t kFP4c[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};   // doubled E2M1 values

float half_at(const uint8_t * p) {
    __fp16 h;
    memcpy(&h, p, 2);
    return (float) h;
}

// 6-bit scale / min number k of a K-quant super-block
void k4_scale_min(int k, const uint8_t * sc, uint8_t * s6, uint8_t * m6) {
    if (k < 4) { *s6 = sc[k] & 63; *m6 = sc[k + 4] & 63; }
    else { *s6 = (uint8_t) ((sc[k + 4] & 0xF) | ((sc[k - 4] >> 6) << 4)); *m6 = (uint8_t) ((sc[k + 4] >> 4) | ((sc[k] >> 6) << 4)); }
}

void dequant_range(uint32_t type, const uint8_t * src, size_t i0, size_t i1, float * y) {
    switch (type) {
        case GG_F32: memcpy(y, src + i0 * 4, (i1 - i0) * 4); break;
        case GG_F16: for (size_t i = i0; i < i1; ++i) *y++ = half_at(src + i * 2); break;
        case GG_BF16:
            for (size_t i = i0; i < i1; ++i) {
                uint16_t b; memcpy(&b, src + i * 2, 2);
                const uint32_t u = (uint32_t) b << 16;
                memcpy(y++, &u, 4);
            }
            break;
        case GG_Q8_0:
            for (size_t b = i0 / 32; b < i1 / 32; ++b) {
                const uint8_t * blk = src + b * 34;
                const float d = half_at(blk);
                const int8_t * q = (const int8_t *) (blk + 2);
                for (int k = 0; k < 32; ++k) *y++ = d * (float) q[k];
            }
            break;
        case GG_Q4_0:
            for (size_t b = i0 / 32; b < i1 / 32; ++b, y += 32) {
                const uint8_t * blk = src + b * 18;
                const float d = half_at(blk);
                for (int j = 0; j < 16; ++j) {
                    y[j] = (float) ((blk[2 + j] & 0x0F) - 8) * d;
                    y[j + 16] = (float) ((blk[2 + j] >> 4) - 8) * d;
                }
            }
            break;
        case GG_Q5_0:
            for (size_t b = i0 / 32; b < i1 / 32; ++b, y += 32) {
                const uint8_t * blk = src + b * 22;
                const float d = half_at(blk);
                uint32_t qh; memcpy(&qh, blk + 2, 4);
                const uint8_t * qs = blk + 6;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t h0 = (uint8_t) (((qh >> j) << 4) & 0x10), h1 = (uint8_t) ((qh >> (j + 12)) & 0x10);
                    y[j] = (float) (((qs[j] & 0x0F) | h0) - 16) * d;
                    y[j + 16] = (float) (((qs[j] >> 4) | h1) - 16) * d;
                }
            }
            break;
        case GG_Q4_K:   // {d, dmin, 12 bytes of 6-bit scales/mins, 128 bytes of nibbles}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 144;
                const float d = half_at(blk), mn = half_at(blk + 2);
                const uint8_t * sc = blk + 4, * q = blk + 16;
                for (int j = 0, is = 0; j < 4; ++j, is += 2, q += 32) {
                    uint8_t s6, m6;
                    k4_scale_min(is, sc, &s6, &m6);
                    const float d1 = d * s6, m1 = mn * m6;
                    k4_scale_min(is + 1, sc, &s6, &m6);
                    const float d2 = d * s6, m2 = mn * m6;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (float) (q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * (float) (q[l] >> 4) - m2;
                }
            }
            break;
        case GG_Q5_K:   // {d, dmin, 12 bytes of scales/mins, 32 bytes of high bits, 128 bytes of low nibbles}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 176;
                const float d = half_at(blk), mn = half_at(blk + 2);
                const uint8_t * sc = blk + 4, * qh = blk + 16, * ql = blk + 48;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0, is = 0; j < 4; ++j, is += 2, ql += 32, u1 <<= 2, u2 <<= 2) {
                    uint8_t s6, m6;
                    k4_scale_min(is, sc, &s6, &m6);
                    const float d1 = d * s6, m1 = mn * m6;
                    k4_scale_min(is + 1, sc, &s6, &m6);
                    const float d2 = d * s6, m2 = mn * m6;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (float) ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * (float) ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                }
            }
            break;
        case GG_Q6_K:   // {128 bytes low nibbles, 64 bytes high 2 bits, 16 int8 scales, d}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 210;
                const uint8_t * ql = blk, * qh = blk + 128;
                const int8_t * sc = (const int8_t *) (blk + 192);
                const float d = half_at(blk + 208);
                for (int n = 0; n < 256; n += 128, y += 128, ql += 64, qh += 32, sc += 8) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = (int) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l] = d * (float) sc[is] * (float) q1;
                        y[l + 32] = d * (float) sc[is + 2] * (float) q2;
                        y[l + 64] = d * (float) sc[is + 4] * (float) q3;
                        y[l + 96] = d * (float) sc[is + 6] * (float) q4;
                    }
                }
            }
            break;
        case GG_Q2_0:   // {d, 16 bytes of 2-bit codes}: 00 = -1, 01 = 0, 10 = +1, 11 = +2
            for (size_t b = i0 / 64; b < i1 / 64; ++b) {
                const uint8_t * blk = src + b * 18;
                const float d = half_at(blk);
                for (int j = 0; j < 64; ++j) *y++ = (float) ((int) ((blk[2 + j / 4] >> ((j % 4) * 2)) & 3) - 1) * d;
            }
            break;
        case GG_MXFP4:  // {E8M0 scale, 16 nibble bytes}
            for (size_t b = i0 / 32; b < i1 / 32; ++b, y += 32) {
                const uint8_t * blk = src + b * 17;
                const uint32_t bits = blk[0] < 2 ? (0x00200000u << blk[0]) : ((uint32_t) (blk[0] - 1) << 23);
                float d; memcpy(&d, &bits, 4);
                for (int j = 0; j < 16; ++j) {
                    y[j] = (float) kFP4c[blk[1 + j] & 0x0F] * d;
                    y[j + 16] = (float) kFP4c[blk[1 + j] >> 4] * d;
                }
            }
            break;
        case GG_NVFP4:  // {4 UE4M3 scales, 32 nibble bytes}: four 16-weight sub-blocks
            for (size_t b = i0 / 64; b < i1 / 64; ++b) {
                const uint8_t * blk = src + b * 36;
                for (int sb = 0; sb < 4; ++sb, y += 16) {
                    const float d = ue4m3(blk[sb]);
                    for (int j = 0; j < 8; ++j) {
                        y[j] = (float) kFP4c[blk[4 + sb * 8 + j] & 0x0F] * d;
                        y[j + 8] = (float) kFP4c[blk[4 + sb * 8 + j] >> 4] * d;
                    }
                }
            }
            break;
        case GG_IQ2_XXS:   // {d, 8 x (4 codebook bytes, 4 x 7-bit sign codes + 4-bit scale)}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 66;
                const float d = half_at(blk);
                for (int ib = 0; ib < 8; ++ib) {
                    uint32_t aux[2]; memcpy(aux, blk + 2 + 8 * ib, 8);
                    const float db = d * (0.5f + (float) (aux[1] >> 28)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const uint64_t grid = qt::iq2xxs_grid[(aux[0] >> (8 * l)) & 255];
                        const uint8_t signs = qt::ksigns_iq2xs[(aux[1] >> (7 * l)) & 127];
                        for (int j = 0; j < 8; ++j) *y++ = db * (float) ((grid >> (8 * j)) & 255) * ((signs >> j) & 1 ? -1.0f : 1.0f);
                    }
                }
            }
            break;
        case GG_IQ2_XS:    // {d, 32 x (9-bit codebook index + 7-bit sign code), 8 bytes of 4-bit scales}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 74;
                const float d = half_at(blk);
                const uint8_t * sc = blk + 66;
                for (int ib = 0; ib < 8; ++ib) {
                    const float db[2] = {d * (0.5f + (float) (sc[ib] & 0xF)) * 0.25f, d * (0.5f + (float) (sc[ib] >> 4)) * 0.25f};
                    for (int l = 0; l < 4; ++l) {
                        uint16_t q; memcpy(&q, blk + 2 + 2 * (4 * ib + l), 2);
                        const uint64_t grid = qt::iq2xs_grid[q & 511];
                        const uint8_t signs = qt::ksigns_iq2xs[q >> 9];
                        for (int j = 0; j < 8; ++j) *y++ = db[l / 2] * (float) ((grid >> (8 * j)) & 255) * ((signs >> j) & 1 ? -1.0f : 1.0f);
                    }
                }
            }
            break;
        case GG_IQ2_S:     // {d, 32 codebook bytes, 32 sign bytes, 8 bytes of high index bits, 8 bytes of scales}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 82;
                const float d = half_at(blk);
                const uint8_t * qs = blk + 2, * sg = blk + 34, * qh = blk + 66, * sc = blk + 74;
                for (int ib = 0; ib < 8; ++ib) {
                    const float db[2] = {d * (0.5f + (float) (sc[ib] & 0xF)) * 0.25f, d * (0.5f + (float) (sc[ib] >> 4)) * 0.25f};
                    for (int l = 0; l < 4; ++l) {
                        const uint64_t grid = qt::iq2s_grid[qs[4 * ib + l] | (((uint32_t) qh[ib] << (8 - 2 * l)) & 0x300)];
                        const uint8_t signs = sg[4 * ib + l];
                        for (int j = 0; j < 8; ++j) *y++ = db[l / 2] * (float) ((grid >> (8 * j)) & 255) * ((signs >> j) & 1 ? -1.0f : 1.0f);
                    }
                }
            }
            break;
        case GG_IQ3_XXS:   // {d, 64 codebook bytes (4 weights each), 8 x (4 x 7-bit sign codes + 4-bit scale)}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 98;
                const float d = half_at(blk);
                const uint8_t * qs = blk + 2;
                for (int ib = 0; ib < 8; ++ib, qs += 8) {
                    uint32_t aux; memcpy(&aux, blk + 66 + 4 * ib, 4);
                    const float db = d * (0.5f + (float) (aux >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t signs = qt::ksigns_iq2xs[(aux >> (7 * l)) & 127];
                        const uint32_t g1 = qt::iq3xxs_grid[qs[2 * l]], g2 = qt::iq3xxs_grid[qs[2 * l + 1]];
                        for (int j = 0; j < 4; ++j) y[j] = db * (float) ((g1 >> (8 * j)) & 255) * ((signs >> j) & 1 ? -1.0f : 1.0f);
                        for (int j = 0; j < 4; ++j) y[4 + j] = db * (float) ((g2 >> (8 * j)) & 255) * ((signs >> (4 + j)) & 1 ? -1.0f : 1.0f);
                        y += 8;
                    }
                }
            }
            break;
        case GG_IQ1_S:     // {d, 32 codebook bytes, 8 x uint16 (4 x 3 high index bits, 3-bit scale, sign of the offset)}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 50;
                const float d = half_at(blk);
                for (int ib = 0; ib < 8; ++ib) {
                    uint16_t qh; memcpy(&qh, blk + 34 + 2 * ib, 2);
                    const float dl = d * (float) (2 * ((qh >> 12) & 7) + 1);
                    const float delta = (qh & 0x8000) ? -0.125f : 0.125f;
                    for (int l = 0; l < 4; ++l) {
                        const uint64_t grid = qt::iq1s_grid[blk[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7) << 8)];
                        for (int j = 0; j < 8; ++j) *y++ = dl * ((float) (int8_t) ((grid >> (8 * j)) & 255) + delta);
                    }
                }
            }
            break;
        case GG_IQ4_XS:    // {d, 16 bits of high scale bits, 4 bytes of low scale nibbles, 128 nibble bytes}
            for (size_t b = i0 / 256; b < i1 / 256; ++b) {
                const uint8_t * blk = src + b * 136;
                const float d = half_at(blk);
                uint16_t sh; memcpy(&sh, blk + 2, 2);
                const uint8_t * sl = blk + 4, * qs = blk + 8;
                for (int ib = 0; ib < 8; ++ib, y += 32, qs += 16) {
                    const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                    const float dl = d * (float) (ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        y[j] = dl * (float) qt::kvalues_iq4nl[qs[j] & 0xF];
                        y[j + 16] = dl * (float) qt::kvalues_iq4nl[qs[j] >> 4];
                    }
                }
            }
            break;
        default: break;
    }
}

// bytes per row of the repacked ("native") layout of an expert format, 0 if it has none (see kernels_quant.metal)
size_t native_row_bytes(uint32_t type, size_t K) {
    const size_t nu = K / 32, ng = K / 8, hdr = ((K / 256) * 2 + 3) & ~(size_t) 3;
    switch (type) {
        case GG_Q4_K: return K / 64 + nu * 2 + K / 2;
        case GG_Q5_K: return K / 64 + nu * 2 + nu * 4 + K / 2;
        case GG_Q5_0: return nu * 2 + nu * 4 + K / 2;
        case GG_IQ2_XXS: return hdr + nu * 8;
        case GG_IQ2_XS: return hdr + nu + ng * 2;
        case GG_IQ2_S: return hdr + 2 * nu + 2 * ng;
        case GG_IQ1_S: return hdr + nu * 2 + ng;
        case GG_Q2_0: return ((K / 64 * 2 + 3) & ~(size_t) 3) + K / 4;
        default: return 0;
    }
}

// decode kernels that read a GGUF expert format in place (nullptr = none; 8-bit copies are used instead)
const char * native_kernel(bool gateUp, uint32_t type) {
    switch (type) {
        case GG_Q4_K: return gateUp ? "d_gate_up_q4k" : "d_down_q4k";
        case GG_Q5_K: return gateUp ? "d_gate_up_q5k" : "d_down_q5k";
        case GG_Q5_0: return gateUp ? "d_gate_up_q50" : "d_down_q50";
        case GG_Q2_0: return gateUp ? "d_gate_up_q20" : "d_down_q20";
        case GG_IQ2_XXS: return gateUp ? "d_gate_up_iq2xxs" : nullptr;
        case GG_IQ2_XS: return gateUp ? "d_gate_up_iq2xs" : nullptr;
        case GG_IQ2_S: return gateUp ? "d_gate_up_iq2s" : nullptr;
        case GG_IQ1_S: return gateUp ? "d_gate_up_iq1s" : nullptr;
        default: return nullptr;
    }
}

// ---- model description -----------------------------------------------------------------------------
struct HParams {
    int D = 0, NH = 0, NKV = 0, DH = 0, NREL = 0, NEXP = 0, NUSED = 0, FF = 0, NCONV = 0;
    int nLayers = 0, loopStart = 0, loopEnd = 0, loopCount = 1, gateRank = 0, blockSize = 6;
    int window = 0, extent = 0, vocab = 0, vocabPadded = 0;
    float eps = 1e-6f, qkClip = 0, relClip = 0, logFloor = 0, logAlpha = 0, wScale = 1, situBeta = 0, situLBeta = 0, softcap = 0;
    std::vector<bool> swa;
};

enum MoeFmt : uint32_t {
    MF_NVFP4 = 0, MF_Q8 = 1, MF_Q4K = 2, MF_Q5K = 3, MF_Q50 = 4,
    MF_Q20 = 5, MF_IQ2XXS = 6, MF_IQ2XS = 7, MF_IQ2S = 8, MF_IQ1S = 9, MF_F16 = 10,
};

uint32_t gguf_to_moe_fmt(uint32_t type) {
    switch (type) {
        case GG_Q4_K: return MF_Q4K;
        case GG_Q5_K: return MF_Q5K;
        case GG_Q5_0: return MF_Q50;
        case GG_Q2_0: return MF_Q20;
        case GG_IQ2_XXS: return MF_IQ2XXS;
        case GG_IQ2_XS: return MF_IQ2XS;
        case GG_IQ2_S: return MF_IQ2S;
        case GG_IQ1_S: return MF_IQ1S;
        default: return MF_Q8;
    }
}

struct LayerW {
    bool swa = true;
    bool nv = false;                 // experts stored as NVFP4 (decode path)
    id<MTLBuffer> guP, dnP;          // experts repacked from native low-bit formats, read in place
    uint32_t guFmt = 0, dnFmt = 0;   // GGUF type of guP / dnP (0 = none)
    uint32_t guMF = MF_F16, dnMF = MF_F16;   // MoeFmt for fused k_gemm_moe_q_*
    bool loop = false;
    id<MTLBuffer> attn;              // half [PW x D] (--precise / FP16 prefill only)
    id<MTLBuffer> wo;                // half [D x DQ]
    id<MTLBuffer> small;             // f32 parameters, element offsets below
    size_t oNormQ = 0, oNormK = 0, oNormV = 0, oQClip = 0, oRClip = 0, oRelBias = 0, oKConv = 0, oVConv = 0, oAConv = 0, oFConv = 0;
    size_t oAttnResQ = 0, oFfnResQ = 0, oFfnNorm = 0, oGateInp = 0, oProbsB = 0, oScaleGU = 0, oScaleDN = 0, oMsgQ = 0;
    bool hasAttnResQ = false;
    id<MTLBuffer> guH, dnH;          // half experts (--precise on 16-bit expert layers only)
    id<MTLBuffer> guI8, guSc, dnI8, dnSc;     // cached 1-pass Hadamard-INT8 experts for looped layers (off with --low-mem)
    id<MTLBuffer> attnI8, attnSc, woI8, woSc; // Hadamard-INT8 dense attn/wo for fast prefill
    id<MTLBuffer> guNV, dnNV;        // packed NVFP4 experts (rows of [K/16 scales][K/2 nibbles])
    id<MTLBuffer> attnQ8, woQ8, guQ8, dnQ8;   // 8-bit copies (flat Q8)
    id<MTLBuffer> attnN4, woN4;               // 4-bit F_N4L copies for --fast decode/mini
    id<MTLBuffer> loopW;             // half: 4 x { down [R x 2D], gain|forget [2D x R] }
    std::vector<float> scaleGU, scaleDN;
};

struct Visit { int layer; int pass; };

}  // namespace

// ====================================================================================================
class EngineImpl final : public Engine {
public:
    EngineImpl(const GGUF & gguf, const EngineOptions & opt);
    ~EngineImpl() override;

    int n_vocab() const override { return hp.vocab; }
    int n_embd() const override { return hp.D; }
    void set_image(int image, std::vector<float> rows) override;
    void drop_image(int image) override;
    int max_ctx() const override { return opt.max_ctx; }
    bool set_prompt(const std::vector<int32_t> & tokens, const std::function<bool(int, int)> & progress) override;
    void set_prompt_split_hint(int pos) override { promptSplitHint = pos > 0 ? pos : 0; }
    void append(int32_t token) override;
    void mark_finish(bool stop) override { activeFinishedStop = stop; }
    void expire_stash() override;
    int max_slots() const override { return maxBatchSlots; }
    int acquire_slot(const std::vector<int32_t> & tokens) override;
    void select_slot(int slot) override;
    void settle_slot(int slot) override;
    void release_slot(int slot, bool finished_stop) override;
    void step_batch(const int * slots, const int32_t * tokens, int n) override;
    const float * batch_logits(int batch_idx) override {
        return (const float *) bLogitsM.contents + (size_t) batch_idx * hp.vocabPadded;
    }
    const float * logits() override {
        return specN ? (const float *) bLogitsM.contents + (size_t) specRow * hp.vocabPadded : (const float *) bLogits.contents;
    }
    int n_ctx_used() const override { return (int) seq.size(); }
    const std::vector<int32_t> & tokens() const override { return seq; }
    void reset() override;
    EngineTimings timings() const override { return tm; }
    EngineMemoryStats memory_stats() const override;
    int slot_ctx_used(int slot) const override;

private:
    // ---- setup
    void load_hparams(const GGUF & g);
    void build_library();
    void load_weights(const GGUF & g);
    void alloc_state();
    id<MTLBuffer> new_buf(size_t bytes, bool touch = false) __attribute__((ns_returns_retained));
    id<MTLComputePipelineState> pipe(const char * name);
    // specialised pipeline: function constants {S, Q, MODE, NJ}
    id<MTLComputePipelineState> pipe_fc(const char * name, uint32_t S, uint32_t Q, uint32_t mode, uint32_t nj);
    uint32_t fc[4] = {0, 0, 0, 0};
    bool fcOn = false;

    // ---- dispatch helpers (concurrent compute encoder + CB pipelining)
    bool serialEnc = false;       // INK_SERIAL=1 forces serial compute encoder everywhere
    bool wantConcurrent = true;   // per-path mode: true for batch/mini/draft, false for single-token decode
    bool encConcurrent = false;   // dispatch mode of the currently open encoder
    bool noBarrier = true;        // true = next dispatch skips memoryBarrierWithScope
    int commitEvery = 4;          // INK_COMMIT=N commits CB every N visits (0 = single CB)
    std::vector<id<MTLCommandBuffer>> inflight;
    void par() { noBarrier = true; }
    void raw_barrier();
    void begin();
    id<MTLCommandBuffer> commit_cb();
    void wait_for(id<MTLCommandBuffer> c);
    void flush(bool wait);
    template <typename T>
    void enc_setup(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLComputePipelineState> * out);
    template <typename T>
    void groups(const char * name, const T & args, std::initializer_list<B> bufs, size_t gx, size_t gy, size_t threads);
    template <typename T>
    void groups_indirect(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLBuffer> indBuf, size_t indOff, size_t threads);
    template <typename T>
    void threads(const char * name, const T & args, std::initializer_list<B> bufs, size_t tx, size_t ty);
    void blit(id<MTLBuffer> src, size_t so, id<MTLBuffer> dst, size_t d_o, size_t n);
    void gemm(const char * name, B bB, B bA, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldb, uint32_t ldc);
    void gemm_i8(B bB, B sx, B bA, B sw, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldb, uint32_t ldc);
    void had_quant_h(B src, uint32_t rows, uint32_t K, uint32_t lds, B dstQ, B dstS);
    void mm8_tile(int N, B W, uint32_t rows, uint32_t K, B x, uint32_t ldx, B y, uint32_t ldy, float cap = 0);
    void mm4_tile(int N, B W, uint32_t rows, uint32_t K, B x, uint32_t ldx, B y, uint32_t ldy, float cap = 0, bool needSum = true);

    // ---- forward
    void ensure_kv(int upto, bool copyKv8 = true);
    void forward_batch(const int32_t * toks, int N, int pos0, bool wantLogits);
    void forward_slots_batch(const int * sids, const int32_t * toks, int Bn);
    void ds_inject_slots(const int * sids, const int * pos, int Bn);
    void decode_token(int32_t tok, int pos);
    void control(int N, const LayerW & L, int c, B x, B msg, size_t normOff, B outH, bool wantF32);
    void control_i8(int N, const LayerW & L, int c, B x, B msg, size_t normOff, B dstQ, B dstS, bool wantF32);
    void control_attn3_i8(int N, const LayerW & L, B x, uint32_t xStride, B msgs, size_t nbStride, const size_t normOff[3]);
    void moe(int N, const LayerW & L, bool haveXinI8 = false);
    void moe_mini(int N, const LayerW & L);
    void forward_mini(const int32_t * toks, int N, int pos0);
    void mmv(const char * kern, int N, B W, uint32_t rows, uint32_t K, B x, uint32_t ldx, B y, uint32_t ldy, float cap = 0);
    void mmv_n4(int N, B W, uint32_t row0, uint32_t rows, uint32_t K, B x, uint32_t ldx, B y, uint32_t ldy);
    // multi-token generation passes: the token to append plus drafts, verified by append()
    bool miniMode = false;           // forward_batch is running such a pass
    int specPos = 0, specN = 0, specRow = 0;
    int32_t specTok[MINI_MAX] = {0};
    bool convPending = false;        // the conv state of the accepted prefix is still in bConvVar
    void settle();
    id<MTLBuffer> bLogitsM, bConvVar, bMRoute, bMA, bMPart, bMAttn, bMGroup, bMIndirect;
    int mAttnChunks = 0;
    // multi-position n-gram recency rings over the sequence for drafting (3-gram + 6-gram for long codebases)
    struct NgRing { int pos[8]; int len = 0, head = 0; };
    std::unordered_map<uint64_t, NgRing> ngLast, ngLast6;
    int ngIndexed = 0, ngMin = 4;
    void ng_sync();
    int ng_draft(int32_t token, int32_t * out, int maxn, int minLen = 0);
    long statPasses = 0, statDrafted = 0, statAccepted = 0, statSingles = 0;

    // ---- DSpark draft model (see kernels_dspark.metal)
    struct DsMat { id<MTLBuffer> w; bool q8 = false; bool q8t = false; };
    struct DsLayer {
        DsMat wqkv, wo, wg, wu, wd;
        id<MTLBuffer> wkc, wvc;      // context K / V projections, FP16
        id<MTLBuffer> small;         // f32: attn_norm | ffn_norm | ctx_norm (D each) | q_norm | k_norm | k_ctx_norm (DH each)
        float mix[4] = {0, 0, 0, 0};
    };
    bool dsOn = false;
    bool fastPrefill = false;
    std::vector<DsLayer> dsL;
    std::vector<int> dsTapVisit;     // visit whose input is tap i; nVisits = the final normalized output
    std::vector<bool> dsSwa;
    int dsWindow = 0, dsBlock = 8;
    float dsMMix[4] = {0, 0, 0, 0}, dsRopeBase = 1e6f, dsCap = 0, dsEps = 1e-6f;
    id<MTLBuffer> dsJoint, dsW1, dsW2N4, dsOutN4, dsSmall, bDsXS;
    bool dsUseN4 = true;
    size_t dsoJB = 0, dsoW2B = 0, dsoMask = 0, dsoOutN = 0, dsoTokN = 0, dsoMCN = 0;
    std::vector<id<MTLBuffer>> dsK, dsV;   // injected context K / V per decoder layer [positions][DKV] half
    std::vector<id<MTLBuffer>> dsK8, dsV8; // --kv8: 8-bit copies of DSpark full-attention context caches
    id<MTLBuffer> bTaps, bDsX, bDsP, bDsRope, bDsFrnn;
    static const int FR_SLOTS = 24;
    int frnnPos[FR_SLOTS], frnnCur = 0;
    id<MTLBuffer> bDsCur, bDsXh, bDsQP, bDsQh, bDsBK, bDsBV, bDsO, bDsAO, bDsG, bDsU, bDsAct, bDsH, bDsBase, bDsU5, bDsJ, bDsState,
                  bDsMarkov, bDsBias, bDsCol, bDsArg, bDsTok, bDsProb, bDsRopeD;
    void ds_load(const std::string & path);
    void ds_alloc();
    bool ds_tap(int v, int N, B cur);                     // returns true if visit v was tapped
    void ds_inject(int N, int pos0);
    int ds_frnn_slot(int pos) const { for (int i = 0; i < FR_SLOTS; ++i) if (frnnPos[i] == pos) return i; return -1; }
    int ds_draft(int32_t token, int pos, int kmax, int32_t * out, float * prob);
    void ds_mv(int N, const DsMat & m, uint32_t rows, uint32_t K, B x, uint32_t ldx, B y, uint32_t ldy, bool needSum = true);
    float draftMin = 0.5f;          // drafts are kept while the joint probability of the block stays above this
    long statDraftCalls = 0;
    float dsEmaAcc = 1.5f;          // EMA of accepted tokens per DSpark draft call (adaptive backoff for sampled text)
    int dsSkipLeft = 0;
    int dsBackoff = 0;
    bool dsLastFromModel = false;

    // optional stage profiler (INK_PROF=1): forces a GPU sync after each stage
    int attnQ = 32, attnC = 128;   // multi-token attention tile & SWA chunk alignment
    bool useBatchDecode = false;   // debug: run generation through the batched path (INK_BATCH_DECODE=1)
    bool profOn = false;
    double profT = 0;
    std::map<std::string, double> profAcc;
    void prof(const char * label) {
        if (!profOn) return;
        flush(true);
        const double t = now_s();
        profAcc[label] += t - profT;
        profT = t;
    }
    void prof_report(const char * what, int n);

    // Residency set: without it macOS un-wires idle GPU buffers within a second or two and the next
    // large batch pays hundreds of milliseconds to map ~60 GB again.  A heartbeat keeps requesting
    // residency until the engine has been idle for opt.keep_wired_s.
    id<MTLResidencySet> rset;
    std::mutex rsetMu;
    bool rsetDirty = false;
    std::thread heartbeat;
    std::atomic<bool> hbStop{false};
    std::atomic<double> lastUse{0};
    void rset_commit();
    void drop_buf(id<MTLBuffer> b);
    void touch_use() { lastUse.store(now_s()); }

    EngineOptions opt;
    HParams hp;
    EngineTimings tm;

    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    std::map<std::string, id<MTLComputePipelineState>> pipes;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> enc;

    // weights
    std::vector<LayerW> layers;
    id<MTLBuffer> bEmb, bOut, bOutQ8, bOutN4, bGlobalSmall, bScaleTab;
    size_t oTokNorm = 0, oOutNorm = 0, oOutResQ = 0;
    std::vector<Visit> visits;

    // P (projection scratch) column layout
    uint32_t PW = 0, qCol = 0, gateCol = 0, rCol = 0, sinkCol = 0, kCol = 0, kDynCol = 0, vCol = 0, vDynCol = 0;
    uint32_t CH = 0;   // conv state channels per visit

    // state
    int NB_ = 0;       // batch capacity
    uint32_t swaCap = 0;
    int kvCap = 0;     // capacity (positions) of the active full-attention FP16 caches
    int kv8Cap = 0;    // capacity (positions) of the reusable active --kv8 buffers (kept across stash/restore)
    std::vector<id<MTLBuffer>> kvK, kvV;   // per visit
    id<MTLBuffer> convSt[2];
    int convCur = 0;
    std::vector<int32_t> seq;
    // image embeddings by id (engine.h); a batch copies the rows it needs into bImg, one per batch row
    std::mutex imgMu;
    std::map<int, std::shared_ptr<const std::vector<float>>> images;
    id<MTLBuffer> bImg;
    bool stage_images(const int32_t * toks, int N);

    // prompt-cache checkpoints.  A checkpoint restores the recurrent state at a position: the conv
    // state of every visit and (if "full") the sliding-window K/V of the last `window` positions.
    // A light checkpoint relies on the SWA rings still holding that window.
    struct Checkpoint {
        int pos = 0;
        bool full = false;
        bool promptEnd = false;
        bool pinned = false;         // shared prefix boundary: preserve across turns and stashes
        std::vector<float> conv;
        std::vector<uint8_t> swa;
        std::vector<float> logits;   // prompt-end checkpoints: the next-token logits
    };
    std::vector<Checkpoint> ckpts;   // sorted by pos
    int hiWater = 0;                 // highest sequence length reached since the last reset
    int lastFullPos = 0;
    void save_checkpoint(bool full, bool promptEnd, bool pinned = false, bool saveLogits = false);
    bool restore_checkpoint(int maxPos, bool needLogits = false);
    bool light_valid(int pos) const { return hiWater - (pos - (hp.window - 1)) <= (int) swaCap; }
    void reset_active();

    // Prompt-cache session stash: keeps up to 8 displaced conversations (full-attn KV + DSpark KV +
    // checkpoints, bounded by maxStashBytes) so parallel subagents and auxiliary calls don't thrash
    // each other's KV caches, and new subagents can non-destructively fork shared prefixes.
    struct SavedSession {
        std::vector<int32_t> seq;
        std::vector<Checkpoint> ckpts;
        int kvCap = 0, hiWater = 0, lastFullPos = 0;
        std::vector<id<MTLBuffer>> kvK, kvV;
        std::vector<id<MTLBuffer>> dsK, dsV;
        std::vector<float> conv, frnn;
        int frnnPos[FR_SLOTS];
        int frnnCur = 0;
        size_t bytes = 0;
        bool finishedStop = false;   // true when session ended with finish=stop (evict first, own TTL)
        double lastUsed = 0.0;       // monotonic timestamp when stashed / last touched
    };
    struct Slot {
        bool allocated = false;
        bool inUse = false;
        bool finishedStop = false;
        double lastUsed = 0.0;
        int kvCap = 0, kv8Cap = 0;
        std::vector<id<MTLBuffer>> kvK, kvV, kvK8, kvV8;
        std::vector<id<MTLBuffer>> dsK, dsV, dsK8, dsV8;
        id<MTLBuffer> convSt[2];
        int convCur = 0;
        id<MTLBuffer> bDsFrnn;
        int frnnPos[FR_SLOTS];
        int frnnCur = 0;
        std::vector<int32_t> seq;
        std::vector<Checkpoint> ckpts;
        int hiWater = 0, lastFullPos = 0;
        int specPos = 0, specN = 0, specRow = 0;
        int32_t specTok[MINI_MAX] = {0};
        bool convPending = false;
        std::unordered_map<uint64_t, NgRing> ngLast, ngLast6;
        int ngIndexed = 0;
        float dsEmaAcc = 1.5f;
        int dsSkipLeft = 0, dsBackoff = 0;
        bool dsLastFromModel = false;
    };
    std::vector<Slot> batchSlots;
    int maxBatchSlots = 8;
    int activeSlot = 0;
    int promptSplitHint = 0;
    int ckptMax = 6;
    size_t weightGpuBytes = 0;
    static const size_t MAX_STASH = 8;
    size_t maxStashBytes = 6ull << 30;   // set by stash_budget()
    double stashTtlS = 300.0;            // idle TTL for unfinished / tool_calls stashed sessions (5 min; 0 = none)
    double stashStopTtlS = 120.0;        // shorter TTL for completed (finish=stop) subagents/slots (2 min; 0 = none)
    bool activeFinishedStop = false;     // set by mark_finish() at end of request
    static size_t stash_budget(const EngineOptions & opt);
    std::vector<SavedSession> stash;
    void save_active_to_slot(int s);
    void load_active_from_slot(int s);
    void alloc_slot_buffers(int s);
    void free_slot_buffers(int s);
    void ensure_kv_slot(Slot & sl, int upto);
    bool fork_from_slot(const Slot & src, int maxPos, int targetLen, bool needLogits = false);
    void stash_drop(SavedSession & s);
    void stash_clear();
    bool stash_insert(SavedSession && s);
    size_t active_stash_bytes() const;
    void upgrade_checkpoint_to_full(int idx);
    void rebuild_kv8(int nPos);
    bool stash_current();
    void restore_stash(SavedSession && s, int targetLen = 0);
    bool fork_from_stash(const SavedSession & s, int maxPos, int targetLen, bool needLogits = false);
    void ensure_kv_scratch(int cap);

    // scratch
    id<MTLBuffer> bTok, bCur, bPrelude, bBankOut, bNB, bMixed, bMsgs, bXin, bXff32, bGateIn, bG64, bGF, bP, bQh, bRc, bO, bAO;
    id<MTLBuffer> bDX, bDMsg, bDMixed, bDGate, bDG, bDXp, bDQ, bDO, bDRoute, bDA, bDPart, bPart[2];
    int partCap = 0;    // chunks per head per slot in bPart[0]
    int partCap1 = 0;   // chunks per head per slot in bPart[1]
    std::vector<id<MTLBuffer>> kvK8, kvV8;   // --kv8: 8-bit copies of the full-attention caches (per visit)
    id<MTLBuffer> bRLog, bIds, bRW, bPairTok, bRowOfPair, bRowScale, bTiles, bChunkHist, bActiveExps, bIndirect, bXg, bH, bA, bOe, bY, bLogits;
    int ctrlSlices = 3;
    id<MTLBuffer> bXinI8, bXinSc, bOI8, bOSc, bXgQ, bXgSc, bAQ, bASc;
    id<MTLBuffer> bXguI8, bXguSc, bXdnI8, bXdnSc;
    bool useMoeI8 = false;
    int i8MinN = 1536;
};

// ----------------------------------------------------------------------------------------------------
id<MTLBuffer> EngineImpl::new_buf(size_t bytes, bool touch) {
    bytes = (bytes + 16383) & ~(size_t) 16383;
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!b) throw std::runtime_error("engine: failed to allocate a " + std::to_string(bytes >> 20) + " MiB Metal buffer");
    if (rset) {
        std::lock_guard<std::mutex> lk(rsetMu);
        [rset addAllocation:b];
        rsetDirty = true;
    }
    // fault the pages in from the CPU: first-touch faults taken by GPU writes are far slower
    if (touch) {
        char * p = (char *) b.contents;
        const size_t chunk = 16u << 20, nch = (bytes + chunk - 1) / chunk;
        dispatch_apply(nch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            memset(p + i * chunk, 0, std::min(chunk, bytes - i * chunk));
        });
    }
    return b;
}

void EngineImpl::rset_commit() {
    if (!rset) return;
    std::lock_guard<std::mutex> lk(rsetMu);
    if (rsetDirty) {
        [rset commit];
        [rset requestResidency];
        rsetDirty = false;
    }
}

void EngineImpl::drop_buf(id<MTLBuffer> b) {
    if (!rset || !b) return;
    std::lock_guard<std::mutex> lk(rsetMu);
    [rset removeAllocation:b];
    rsetDirty = true;
}

EngineImpl::~EngineImpl() {
    if (opt.verbose && statPasses + statSingles)
        fprintf(stderr, "engine: %ld single-token steps, %ld multi-token passes, %ld drafted, %ld accepted, %ld draft-model runs\n", statSingles, statPasses, statDrafted, statAccepted, statDraftCalls);
    hbStop.store(true);
    if (heartbeat.joinable()) heartbeat.join();
    flush(true);
    stash_clear();
    if (rset) [rset endResidency];
}

id<MTLComputePipelineState> EngineImpl::pipe(const char * name) {
    auto it = pipes.find(name);
    if (it != pipes.end()) return it->second;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) throw std::runtime_error(std::string("engine: missing kernel ") + name);
    NSError * err = nil;
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) throw std::runtime_error(std::string("engine: pipeline ") + name + ": " + err.localizedDescription.UTF8String);
    pipes[name] = ps;
    return ps;
}

id<MTLComputePipelineState> EngineImpl::pipe_fc(const char * name, uint32_t S, uint32_t Q, uint32_t mode, uint32_t nj) {
    char key[96];
    snprintf(key, sizeof key, "%s/%u/%u/%u/%u", name, S, Q, mode, nj);
    auto it = pipes.find(key);
    if (it != pipes.end()) return it->second;
    MTLFunctionConstantValues * cv = [MTLFunctionConstantValues new];
    const uint32_t vals[4] = {S, Q, mode, nj};
    for (int i = 0; i < 4; ++i) [cv setConstantValue:&vals[i] type:MTLDataTypeUInt atIndex:i];
    NSError * err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name] constantValues:cv error:&err];
    if (!fn) throw std::runtime_error(std::string("engine: missing kernel ") + name);
    id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!ps) throw std::runtime_error(std::string("engine: pipeline ") + name + ": " + err.localizedDescription.UTF8String);
    pipes[key] = ps;
    return ps;
}

void EngineImpl::begin() {
    if (!cb) {
        rset_commit();
        cb = [queue commandBuffer];
        encConcurrent = !serialEnc && wantConcurrent;
        enc = encConcurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                            : [cb computeCommandEncoder];
        noBarrier = true;
    }
}

void EngineImpl::raw_barrier() {
    begin();
    if (encConcurrent && !noBarrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    noBarrier = false;
}

id<MTLCommandBuffer> EngineImpl::commit_cb() {
    if (!cb) return nil;
    [enc endEncoding];
    [cb commit];
    id<MTLCommandBuffer> c = cb;
    inflight.push_back(c);
    cb = nil;
    enc = nil;
    noBarrier = true;
    return c;
}

void EngineImpl::wait_for(id<MTLCommandBuffer> c) {
    if (!c) return;
    auto pos = std::find(inflight.begin(), inflight.end(), c);
    if (pos == inflight.end()) {
        [c waitUntilCompleted];
        if (c.status == MTLCommandBufferStatusError) {
            std::string msg = c.error ? c.error.localizedDescription.UTF8String : "unknown";
            throw std::runtime_error("engine: GPU command buffer failed: " + msg);
        }
        return;
    }
    std::string err;
    for (auto it = inflight.begin(); it <= pos; ++it) {
        [*it waitUntilCompleted];
        if (err.empty() && (*it).status == MTLCommandBufferStatusError)
            err = (*it).error ? (*it).error.localizedDescription.UTF8String : "unknown";
    }
    inflight.erase(inflight.begin(), pos + 1);
    if (!err.empty()) throw std::runtime_error("engine: GPU command buffer failed: " + err);
}

void EngineImpl::flush(bool wait) {
    commit_cb();
    if (!wait || inflight.empty()) return;
    wait_for(inflight.back());
}

template <typename T>
void EngineImpl::enc_setup(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLComputePipelineState> * out) {
    raw_barrier();
    id<MTLComputePipelineState> ps = fcOn ? pipe_fc(name, fc[0], fc[1], fc[2], fc[3]) : pipe(name);
    fcOn = false;
    [enc setComputePipelineState:ps];
    [enc setBytes:&args length:sizeof(T) atIndex:0];
    int i = 1;
    for (const B & b : bufs) [enc setBuffer:b.buf offset:b.off atIndex:i++];
    *out = ps;
}

template <typename T>
void EngineImpl::groups(const char * name, const T & args, std::initializer_list<B> bufs, size_t gx, size_t gy, size_t nthreads) {
    if (gx == 0 || gy == 0) { noBarrier = false; return; }
    id<MTLComputePipelineState> ps;
    enc_setup(name, args, bufs, &ps);
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(nthreads, 1, 1)];
}

template <typename T>
void EngineImpl::groups_indirect(const char * name, const T & args, std::initializer_list<B> bufs, id<MTLBuffer> indBuf, size_t indOff, size_t nthreads) {
    id<MTLComputePipelineState> ps;
    enc_setup(name, args, bufs, &ps);
    [enc dispatchThreadgroupsWithIndirectBuffer:indBuf indirectBufferOffset:indOff threadsPerThreadgroup:MTLSizeMake(nthreads, 1, 1)];
}

template <typename T>
void EngineImpl::threads(const char * name, const T & args, std::initializer_list<B> bufs, size_t tx, size_t ty) {
    if (tx == 0 || ty == 0) { noBarrier = false; return; }
    id<MTLComputePipelineState> ps;
    enc_setup(name, args, bufs, &ps);
    const size_t w = ps.threadExecutionWidth;
    const size_t h = std::max<size_t>(1, ps.maxTotalThreadsPerThreadgroup / w);
    [enc dispatchThreads:MTLSizeMake(tx, ty, 1) threadsPerThreadgroup:MTLSizeMake(std::min(w, tx), std::min(h, ty), 1)];
}

void EngineImpl::blit(id<MTLBuffer> src, size_t so, id<MTLBuffer> dst, size_t d_o, size_t n) {
    // keep ordering with compute work: end the compute encoder, blit, resume
    begin();
    [enc endEncoding];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src sourceOffset:so toBuffer:dst destinationOffset:d_o size:n];
    [bl endEncoding];
    enc = encConcurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                        : [cb computeCommandEncoder];
    noBarrier = true;
}

void EngineImpl::gemm(const char * name, B bB, B bA, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldb, uint32_t ldc) {
    GemmArgs a{N, M, K, ldb, ldc, 0, 0, 0};
    groups(name, a, {bB, bA, bC}, (M + 63) / 64, (N + 63) / 64, 128);
}

void EngineImpl::gemm_i8(B bB, B sx, B bA, B sw, B bC, uint32_t N, uint32_t M, uint32_t K, uint32_t ldb, uint32_t ldc) {
    GemmArgs a{N, M, K, ldb, ldc, 0, 0, 0};
    if (N <= 64) {
        groups("k_gemm_i8_64", a, {bB, sx, bA, sw, bC}, (M + 127) / 128, (N + 63) / 64, 128);
    } else {
        groups("k_gemm_i8", a, {bB, sx, bA, sw, bC}, (M + 127) / 128, (N + 127) / 128, 256);
    }
}

void EngineImpl::had_quant_h(B src, uint32_t rows, uint32_t K, uint32_t lds, B dstQ, B dstS) {
    HadQArgs a{rows, K, lds, 0};
    groups("k_had_quant_h", a, {src, dstQ, dstS}, rows, 1, K == (uint32_t) hp.D ? 192 : 256);
}

void EngineImpl::mm8_tile(int N, B W, uint32_t rows, uint32_t K, B x, uint32_t ldx, B y, uint32_t ldy, float cap) {
    DMmArgs a{(uint32_t) N, rows, K, ldx, ldy, 0, cap, 0};
    groups("d_mm8_8", a, {W, x, y}, (rows + 63) / 64, 1, 64);
}

void EngineImpl::mm4_tile(int N, B W, uint32_t rows, uint32_t K, B x, uint32_t ldx, B y, uint32_t ldy, float cap, bool needSum) {
    const uint32_t nb = K / 32;
    DMmArgs a{(uint32_t) N, rows, K, ldx, ldy, nb, cap, 0};
    if (needSum) groups("k_row_sum32", a, {x, B(bDsXS)}, nb, (size_t) N, 32);
    groups("d_mm4_8", a, {W, x, y, B(bDsXS)}, (rows + 63) / 64, 1, 64);
}

// ----------------------------------------------------------------------------------------------------
void EngineImpl::load_hparams(const GGUF & g) {
    const std::string arch = g.str("general.architecture");
    if (arch != "inkling2" && arch != "inkling2_loop")
        throw std::runtime_error("engine: this server only runs Inkling 2 Mini (GGUF architecture inkling2 / inkling2_loop); the file is '" + arch + "'");
    auto key = [&](const char * k) { return arch + "." + k; };
    hp.D = (int) g.u64(key("embedding_length"));
    hp.NH = (int) g.int_array(key("attention.head_count"))[0];
    hp.NKV = (int) g.int_array(key("attention.head_count_kv"))[0];
    hp.DH = (int) g.u64(key("attention.key_length"));
    hp.NREL = (int) g.u64(key("attention.relative_length"));
    hp.NEXP = (int) g.u64(key("expert_count"));
    hp.NUSED = (int) g.u64(key("expert_used_count"));
    hp.FF = (int) g.u64(key("expert_feed_forward_length"));
    hp.NCONV = (int) g.u64(key("shortconv.l_cache"));
    hp.blockSize = (int) g.u64(key("attn_res.block_size"));
    hp.window = (int) g.u64(key("attention.sliding_window"));
    hp.extent = (int) g.u64(key("attention.relative_extent"));
    hp.vocab = (int) g.u64(key("vocab_size_unpadded"));
    hp.vocabPadded = (int) g.u64(key("vocab_size"));
    hp.eps = (float) g.f64(key("attention.layer_norm_rms_epsilon"));
    hp.qkClip = (float) g.f64(key("attention.qk_clip"));
    hp.relClip = (float) g.f64(key("attention.relative_clip"));
    hp.logFloor = (float) g.f64(key("attention.log_scale_floor"));
    hp.logAlpha = (float) g.f64(key("attention.log_scale_alpha"));
    hp.wScale = (float) g.f64(key("expert_weights_scale"), 1.0);
    hp.situBeta = (float) g.f64(key("activation.situ_beta"));
    hp.situLBeta = (float) g.f64(key("activation.situ_linear_beta"));
    hp.softcap = (float) g.f64(key("final_logit_softcapping"), 0.0);
    if (arch == "inkling2") {
        hp.loopStart = (int) g.u64(key("loop.core_start"));
        hp.loopEnd = (int) g.u64(key("loop.core_end"));
        hp.loopCount = (int) g.u64(key("num_loops"));
    } else {
        hp.loopStart = (int) g.u64(key("loop.start"));
        hp.loopEnd = (int) g.u64(key("loop.end"));
        hp.loopCount = (int) g.u64(key("loop.count"));
    }
    hp.gateRank = (int) g.u64(key("loop.gate_rank"));
    // physical layer count: count the blocks present in the file
    int n = 0;
    while (g.find("blk." + std::to_string(n) + ".attn_q.weight")) ++n;
    hp.nLayers = n;
    auto pat = g.int_array(key("attention.sliding_window_pattern"));
    hp.swa.resize(n);
    for (int i = 0; i < n; ++i) hp.swa[i] = pat[i] != 0;

    if (hp.D != 2304 || hp.NH != 24 || hp.NKV != 8 || hp.DH != 128 || hp.NREL != 16 || hp.NEXP != 128 || hp.NUSED != 8 ||
        hp.FF != 1152 || hp.NCONV != 4 || hp.window != hp.extent || hp.NH % hp.NKV || n != 24) {
        throw std::runtime_error("engine: this server only runs Inkling 2 Mini; the file is an Inkling model with other dimensions");
    }
    if (hp.loopStart % hp.blockSize || hp.loopEnd % hp.blockSize || hp.loopStart <= 0 || hp.loopEnd > n || hp.loopCount < 1) {
        throw std::runtime_error("engine: unsupported loop configuration");
    }

    for (int i = 0; i < hp.loopStart; ++i) visits.push_back({i, 0});
    for (int p = 0; p < hp.loopCount; ++p)
        for (int i = hp.loopStart; i < hp.loopEnd; ++i) visits.push_back({i, p});
    for (int i = hp.loopEnd; i < n; ++i) visits.push_back({i, 0});

    const uint32_t DQ = hp.NH * hp.DH, DKV = hp.NKV * hp.DH;
    qCol = 0;
    gateCol = DQ;
    rCol = 2 * DQ;
    sinkCol = rCol + hp.NH * hp.NREL;
    kCol = sinkCol + hp.NH;
    kDynCol = kCol + DKV;
    vCol = kDynCol + hp.NKV * hp.NCONV;
    vDynCol = vCol + DKV;
    PW = vDynCol + hp.NKV * hp.NCONV;
    CH = 2 * DKV + 2 * hp.D;
}

void EngineImpl::build_library() {
    NSString * src = [[NSString alloc] initWithBytes:kernels_metal_src length:kernels_metal_src_len encoding:NSUTF8StringEncoding];
    MTLCompileOptions * o = [MTLCompileOptions new];
    if (@available(macOS 27.0, *)) {
    } else {
        throw std::runtime_error("engine: this build needs macOS 27 or later (its kernels use Metal 4.1)");
    }
    o.languageVersion = MTLLanguageVersion4_1;
    o.preprocessorMacros = @{
        @"D": @(hp.D), @"NH": @(hp.NH), @"NKV": @(hp.NKV), @"DH": @(hp.DH), @"NREL": @(hp.NREL), @"NEXP": @(hp.NEXP),
        @"NUSED": @(hp.NUSED), @"FF": @(hp.FF), @"NCONV": @(hp.NCONV),
        @"AC": @(attnC), @"AQ": @(attnQ),
    };
    NSError * err = nil;
    lib = [dev newLibraryWithSource:src options:o error:&err];
    if (!lib) throw std::runtime_error(std::string("engine: GPU kernel compilation failed. This server needs Metal 4.1 (Apple silicon, macOS 27). Compiler output: ") + err.localizedDescription.UTF8String);
}

// ----------------------------------------------------------------------------------------------------
void EngineImpl::load_weights(const GGUF & g) {
    const double t0 = now_s();
    const size_t D = hp.D, DQ = hp.NH * hp.DH, DKV = hp.NKV * hp.DH, FF = hp.FF, NE = hp.NEXP;

    // parallel copy from the mmap'ed file
    auto pcopy = [](void * dst, const void * src, size_t n) {
        const size_t chunk = 32u << 20;
        const size_t nch = (n + chunk - 1) / chunk;
        dispatch_apply(nch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            const size_t o = i * chunk;
            memcpy((char *) dst + o, (const char *) src + o, std::min(chunk, n - o));
        });
    };
    // convert a BF16 region to FP16 in place on the GPU
    auto bf16_fix = [&](id<MTLBuffer> buf, size_t offBytes, size_t elems) {
        const uint32_t w = 16384;
        CountArgs a{w, (uint32_t) ((elems + w - 1) / w), 0, 0};
        // the grid may overshoot the tensor by < w elements: buffers are padded to cover that
        threads("k_bf16_to_f16", a, {B(buf, offBytes)}, w, a.h);
    };
    // small tensor of any supported type -> f32 values
    auto read_f32 = [&](const GGTensor & t, float * dst) {
        const size_t n = t.nelements();
        if (!dequant_supported(t.type) || n % dequant_block(t.type))
            throw std::runtime_error("engine: unsupported type " + std::to_string(t.type) + " for tensor " + t.name);
        dequant_range(t.type, t.data, 0, n, dst);
    };

    // FP16 rows -> flat 8-bit rows of [K/32 half scales][K int8] (used for MoE experts)
    auto make_q8 = [&](id<MTLBuffer> src, size_t rows, size_t K) {
        const size_t rowBytes = K + K / 16;
        id<MTLBuffer> out = new_buf(rows * rowBytes + 65536);
        NvArgs a{(uint32_t) rows, (uint32_t) K, (uint32_t) rowBytes, 0};
        threads("k_f16_to_q8", a, {B(src), B(out)}, K / 32, rows);
        return out;
    };
    // FP16 rows -> tiled F_Q8T ([rows/64][K/32] tiles of [64 half scales][64 x 32 int8]) for dense decode / mini
    auto make_q8t = [&](id<MTLBuffer> src, size_t rows, size_t K) {
        const size_t rowsPad = (rows + 63) & ~(size_t) 63;
        id<MTLBuffer> out = new_buf(rowsPad * (K + K / 16) + 65536);
        memset(out.contents, 0, out.length);
        NvArgs a{(uint32_t) rows, (uint32_t) K, (uint32_t) (K + K / 16), 0};
        threads("k_f16_to_q8t", a, {B(src), B(out)}, K / 32, rows);
        return out;
    };
    // Quantized variants of the file store the 16-bit tensors (and, in some, all experts) in GGUF block
    // formats.  Any supported tensor type -> FP16 values, on the CPU.
    auto to_f16 = [&](const GGTensor & t, void * dstv) {
        __fp16 * dst = (__fp16 *) dstv;
        const size_t n = t.nelements();
        const uint8_t * src = t.data;
        const uint32_t type = t.type;
        if (!dequant_supported(type) || n % dequant_block(type))
            throw std::runtime_error("engine: unsupported weight type " + std::to_string(type) + " for tensor " + t.name);
        const size_t chunk = 1u << 18;   // a multiple of every block size
        dispatch_apply((n + chunk - 1) / chunk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
            const size_t i0 = ci * chunk, i1 = std::min(n, i0 + chunk);
            if (type == GG_F16) { memcpy(dst + i0, src + i0 * 2, (i1 - i0) * 2); return; }
            std::vector<float> tmp(i1 - i0);
            dequant_range(type, src, i0, i1, tmp.data());
            for (size_t i = i0; i < i1; ++i) dst[i] = (__fp16) tmp[i - i0];
        });
    };
    // A tensor into an FP16 buffer region: BF16 stays on the fast GPU path when `gpuBF16` (the in-place
    // conversion kernel may run past the region, so it is only used when nothing else follows it).
    auto load_f16 = [&](const GGTensor & t, id<MTLBuffer> buf, size_t offBytes, bool gpuBF16) {
        if (t.type == GG_BF16 && gpuBF16) {
            pcopy((char *) buf.contents + offBytes, t.data, t.nbytes);
            bf16_fix(buf, offBytes, t.nelements());
        } else {
            to_f16(t, (char *) buf.contents + offBytes);
        }
    };
    // Q8_0 tensor rows -> flat 8-bit rows, verbatim.  Blocks never straddle rows (K is a multiple of 32).
    auto q8_exact = [&](const GGTensor & t, uint8_t * dst, size_t rows, size_t K) {
        const size_t nb = K / 32, rowB = K + K / 16;
        const uint8_t * src = t.data;
        const size_t per = 256;
        dispatch_apply((rows + per - 1) / per, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
            for (size_t r = ci * per; r < std::min(rows, (ci + 1) * per); ++r) {
                const uint8_t * s = src + r * nb * 34;
                uint8_t * d = dst + r * rowB;
                for (size_t u = 0; u < nb; ++u) {
                    memcpy(d + u * 2, s + u * 34, 2);
                    memcpy(d + nb * 2 + u * 32, s + u * 34 + 2, 32);
                }
            }
        });
    };
    // Q8_0 tensor rows -> tiled F_Q8T starting at destination row row0
    auto q8t_exact = [&](const GGTensor & t, uint8_t * dst, size_t row0, size_t rows, size_t K) {
        const size_t nb = K / 32, tgStride = 64 * (K + K / 16);
        const uint8_t * src = t.data;
        const size_t per = 256;
        dispatch_apply((rows + per - 1) / per, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
            for (size_t i = ci * per; i < std::min(rows, (ci + 1) * per); ++i) {
                const size_t r = row0 + i;
                const size_t tg = r >> 6, rl = r & 63;
                const uint8_t * s = src + i * nb * 34;
                uint8_t * base = dst + tg * tgStride;
                for (size_t u = 0; u < nb; ++u) {
                    uint8_t * tile = base + u * (64 * 34);
                    memcpy(tile + rl * 2, s + u * 34, 2);
                    memcpy(tile + 128 + rl * 32, s + u * 34 + 2, 32);
                }
            }
        });
    };
    // 8-bit copy of an FP16 buffer holding one tensor: verbatim for Q8_0 sources
    auto q8_of = [&](const GGTensor & t, id<MTLBuffer> f16, size_t rows, size_t K) {
        if (t.type != GG_Q8_0) return make_q8(f16, rows, K);
        id<MTLBuffer> out = new_buf(rows * (K + K / 16) + 65536);
        q8_exact(t, (uint8_t *) out.contents, rows, K);
        return out;
    };
    auto q8t_of = [&](const GGTensor & t, id<MTLBuffer> f16, size_t rows, size_t K) {
        if (t.type != GG_Q8_0) return make_q8t(f16, rows, K);
        const size_t rowsPad = (rows + 63) & ~(size_t) 63;
        id<MTLBuffer> out = new_buf(rowsPad * (K + K / 16) + 65536);
        memset(out.contents, 0, out.length);
        q8t_exact(t, (uint8_t *) out.contents, 0, rows, K);
        return out;
    };

    const bool useQ8 = !opt.precise;
    const bool useFast = opt.fast && !opt.precise;
    // 8-bit dense attention prefill unless exact 16-bit arithmetic was requested (--precise or INK_FP16_PREFILL=1)
    fastPrefill = !opt.precise && !getenv("INK_FP16_PREFILL");
    const bool cacheLoopI8 = fastPrefill && !opt.low_mem && !getenv("INK_MOE_FP16");

    auto make_n4l = [&](id<MTLBuffer> src, size_t rows, size_t K) {
        const size_t rowsPad = (rows + 63) & ~(size_t) 63;
        id<MTLBuffer> out = new_buf(rowsPad * (K / 2 + K / 8) + 65536);
        memset(out.contents, 0, out.length);
        NvArgs na{(uint32_t) rows, (uint32_t) K, (uint32_t) (K / 2 + K / 8), 0};
        threads("k_f16_to_n4l", na, {B(src), B(out)}, K / 32, rows);
        return out;
    };

    // ue4m3 scale table
    bScaleTab = new_buf(256 * 4);
    for (int i = 0; i < 256; ++i) ((float *) bScaleTab.contents)[i] = ue4m3(i);

    // embeddings / output head
    {
        const GGTensor & te = g.get("token_embd.weight");
        const GGTensor & to = g.get("output.weight");
        if (te.nelements() != (size_t) hp.vocabPadded * D || to.nelements() != (size_t) hp.vocabPadded * D)
            throw std::runtime_error("engine: unexpected embedding shape");
        bEmb = new_buf(te.nelements() * 2 + 65536);
        bOut = new_buf(to.nelements() * 2 + 65536);
        load_f16(te, bEmb, 0, true);
        load_f16(to, bOut, 0, true);
        if (useFast) bOutN4 = make_n4l(bOut, hp.vocab, D);
        else if (useQ8) bOutQ8 = q8t_of(to, bOut, hp.vocabPadded, D);
        bGlobalSmall = new_buf(3 * D * 4);
        float * s = (float *) bGlobalSmall.contents;
        oTokNorm = 0; oOutNorm = D; oOutResQ = 2 * D;
        read_f32(g.get("token_embd_norm.weight"), s + oTokNorm);
        read_f32(g.get("output_norm.weight"), s + oOutNorm);
        read_f32(g.get("output_res_query.weight"), s + oOutResQ);
    }

    const bool udNames = g.find("loop_res_query.weight") != nullptr;
    std::vector<float> loopQ, loopKVQ;
    if (udNames) {
        loopQ.resize(g.get("loop_res_query.weight").nelements());
        loopKVQ.resize(g.get("loop_kv_res_query.weight").nelements());
        read_f32(g.get("loop_res_query.weight"), loopQ.data());
        read_f32(g.get("loop_kv_res_query.weight"), loopKVQ.data());
    }

    // Reusable FP16 scratch for fastPrefill Hadamard-INT8 / Q8 conversion (allocated lazily if needed)
    id<MTLBuffer> tmpGu = nil, tmpDn = nil;
    auto get_tmp = [&](bool gateUp) {
        id<MTLBuffer> __strong & b = gateUp ? tmpGu : tmpDn;
        if (!b) b = new_buf((gateUp ? NE * 2 * FF * D : NE * D * FF) * 2 + 65536);
        return b;
    };

    layers.resize(hp.nLayers);
    for (int il = 0; il < hp.nLayers; ++il) {
        LayerW & L = layers[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        auto T = [&](const char * n) -> const GGTensor & { return g.get(p + n); };
        L.swa = hp.swa[il];
        L.loop = il >= hp.loopStart && il < hp.loopEnd && hp.loopCount > 1;

        // --- attention projections, packed in P-column order
        L.attn = new_buf((size_t) PW * D * 2 + 65536);
        memset(L.attn.contents, 0, L.attn.length);
        struct Part { const GGTensor * t; uint32_t row; size_t rows; };
        std::vector<Part> parts;
        bool allBF16 = true;
        auto put = [&](const char * name, uint32_t row, size_t rows) {
            const GGTensor & t = T(name);
            if (t.nelements() != rows * D) throw std::runtime_error("engine: unexpected shape for tensor " + t.name);
            parts.push_back({&t, row, rows});
            allBF16 = allBF16 && t.type == GG_BF16;
        };
        put("attn_q.weight", qCol, DQ);
        put("attn_gate.weight", gateCol, DQ);
        put("attn_rel.weight", rCol, hp.NH * hp.NREL);
        put("attn_sink_proj.weight", sinkCol, hp.NH);
        put("attn_k.weight", kCol, DKV);
        put("attn_v.weight", vCol, DKV);
        if (!L.swa) {
            put("attn_k_conv_proj.weight", kDynCol, hp.NKV * hp.NCONV);
            put("attn_v_conv_proj.weight", vDynCol, hp.NKV * hp.NCONV);
        }
        if (allBF16) {
            for (const Part & pt : parts) pcopy((char *) L.attn.contents + (size_t) pt.row * D * 2, pt.t->data, pt.t->nbytes);
            bf16_fix(L.attn, 0, (size_t) PW * D);
        } else {
            for (const Part & pt : parts) to_f16(*pt.t, (char *) L.attn.contents + (size_t) pt.row * D * 2);
        }

        const GGTensor & two = T("attn_output.weight");
        if (two.nelements() != D * DQ) throw std::runtime_error("engine: unexpected shape for tensor " + two.name);
        L.wo = new_buf(two.nelements() * 2 + 65536);
        load_f16(two, L.wo, 0, true);
        if (useQ8) {
            if (useFast) {
                L.attnN4 = make_n4l(L.attn, PW, D);
                L.woN4 = make_n4l(L.wo, D, DQ);
            } else {
                L.attnQ8 = make_q8(L.attn, PW, D);
                L.woQ8 = q8_of(two, L.wo, D, DQ);
                if (!allBF16) {
                    // the rows that are Q8_0 in the file are used verbatim
                    flush(true);
                    for (const Part & pt : parts)
                        if (pt.t->type == GG_Q8_0) q8_exact(*pt.t, (uint8_t *) L.attnQ8.contents + (size_t) pt.row * (D + D / 16), pt.rows, D);
                }
            }
        }
        if (fastPrefill) {
            L.attnI8 = new_buf((size_t) PW * D + 65536);
            L.attnSc = new_buf((size_t) PW * 4 + 4096);
            had_quant_h(B(L.attn), PW, (uint32_t) D, (uint32_t) D, B(L.attnI8), B(L.attnSc));
            L.woI8 = new_buf(D * DQ + 65536);
            L.woSc = new_buf(D * 4 + 4096);
            had_quant_h(B(L.wo), (uint32_t) D, (uint32_t) DQ, (uint32_t) DQ, B(L.woI8), B(L.woSc));
            if (useQ8) {
                flush(true);
                drop_buf(L.attn); L.attn = nil;
                drop_buf(L.wo); L.wo = nil;
            }
        }

        // --- small f32 parameters
        std::vector<float> sm;
        auto add = [&](const GGTensor & t, size_t elems) {
            if (t.nelements() != elems) throw std::runtime_error("engine: unexpected shape for " + t.name);
            const size_t o = sm.size();
            sm.resize(o + elems);
            read_f32(t, sm.data() + o);
            return o;
        };
        if (L.swa) {
            L.oNormQ = L.oNormK = L.oNormV = add(T("attn_norm.weight"), D);
        } else {
            L.oNormQ = add(T("attn_q_inp_norm.weight"), D);
            L.oNormK = add(T("attn_k_inp_norm.weight"), D);
            L.oNormV = add(T("attn_v_inp_norm.weight"), D);
        }
        L.oQClip = add(T("attn_q_clip.weight"), DQ);
        L.oRClip = add(T("attn_rel_clip.weight"), hp.NH * hp.NREL);
        L.oRelBias = add(T("attn_rel_bias.weight"), (size_t) hp.NREL * hp.extent);
        L.oKConv = add(T("attn_k_conv.weight"), DKV * hp.NCONV);
        L.oVConv = add(T("attn_v_conv.weight"), DKV * hp.NCONV);
        L.oAConv = add(T("attn_post_conv.weight"), D * hp.NCONV);
        L.oFConv = add(T("ffn_post_conv.weight"), D * hp.NCONV);
        if (il > 0) {
            L.hasAttnResQ = true;
            L.oAttnResQ = add(T("attn_res_query.weight"), L.swa ? D : 3 * D);
        }
        L.oFfnResQ = add(T("ffn_res_query.weight"), D);
        L.oFfnNorm = add(T("ffn_norm.weight"), D);
        L.oGateInp = add(T("ffn_gate_inp.weight"), NE * D);
        {
            const GGTensor * t = g.find(p + "exp_probs_b.bias");
            if (t) L.oProbsB = add(*t, NE);
            else { L.oProbsB = sm.size(); sm.resize(sm.size() + NE, 0.0f); }
        }
        L.scaleGU.assign(NE, 1.0f);
        L.scaleDN.assign(NE, 1.0f);
        if (const GGTensor * t = g.find(p + "ffn_gate_up_exps.scale")) read_f32(*t, L.scaleGU.data());
        if (const GGTensor * t = g.find(p + "ffn_down_exps.scale")) read_f32(*t, L.scaleDN.data());
        L.oScaleGU = sm.size(); sm.insert(sm.end(), L.scaleGU.begin(), L.scaleGU.end());
        L.oScaleDN = sm.size(); sm.insert(sm.end(), L.scaleDN.begin(), L.scaleDN.end());

        // --- loop controllers
        if (L.loop) {
            const size_t R = hp.gateRank;
            L.oMsgQ = sm.size();
            sm.resize(sm.size() + 4 * D);
            float * mq = sm.data() + L.oMsgQ;
            if (udNames) {
                const int i = il - hp.loopStart;
                memcpy(mq + 0 * D, loopQ.data() + (size_t) (2 * i) * D, D * 4);        // q
                memcpy(mq + 1 * D, loopKVQ.data() + (size_t) (2 * i) * D, D * 4);      // k
                memcpy(mq + 2 * D, loopKVQ.data() + (size_t) (2 * i + 1) * D, D * 4);  // v
                memcpy(mq + 3 * D, loopQ.data() + (size_t) (2 * i + 1) * D, D * 4);    // ffn
            } else {
                read_f32(T("loop_msg_query.weight"), mq);
            }
            static const char * ud[4] = {"loop_attn", "loop_k", "loop_v", "loop_mlp"};
            static const char * up[4] = {"loop_q_ctrl", "loop_k_ctrl", "loop_v_ctrl", "loop_ffn_ctrl"};
            const size_t per = R * 2 * D + 2 * D * R;   // elements per controller
            L.loopW = new_buf(4 * per * 2);
            std::vector<float> tmp(2 * D * R);
            for (int c = 0; c < 4; ++c) {
                const std::string base = p + (udNames ? ud[c] : up[c]);
                _Float16 * dst = (_Float16 *) L.loopW.contents + c * per;
                const GGTensor & td = g.get(base + "_down.weight");
                const GGTensor & tg = g.get(base + "_gain.weight");
                const GGTensor & tf = g.get(base + "_forget.weight");
                if (td.nelements() != R * 2 * D || tg.nelements() != D * R || tf.nelements() != D * R)
                    throw std::runtime_error("engine: unexpected loop tensor shape in " + base);
                read_f32(td, tmp.data());
                for (size_t i = 0; i < R * 2 * D; ++i) dst[i] = (_Float16) tmp[i];
                read_f32(tg, tmp.data());
                for (size_t i = 0; i < D * R; ++i) dst[R * 2 * D + i] = (_Float16) tmp[i];
                read_f32(tf, tmp.data());
                for (size_t i = 0; i < D * R; ++i) dst[R * 2 * D + D * R + i] = (_Float16) tmp[i];
            }
        }
        L.small = new_buf(sm.size() * 4);
        memcpy(L.small.contents, sm.data(), sm.size() * 4);

        // --- experts
        const GGTensor & tgu = T("ffn_gate_up_exps.weight");
        const GGTensor & tdn = T("ffn_down_exps.weight");
        if (tgu.nelements() != NE * 2 * FF * D || tdn.nelements() != NE * D * FF)
            throw std::runtime_error("engine: unexpected expert tensor shape in layer " + std::to_string(il));
        // Q4_K and Q5_0 are read in place by the decode kernels: rows of 32-weight units, 16 nibble bytes
        // each (byte j = weights j and 16 + j), see kernels.metal.  Blocks never straddle rows.
        auto pack_native = [&](const GGTensor & t, size_t K, size_t rows) -> id<MTLBuffer> {
            const uint32_t type = t.type;
            const size_t nu = K / 32, ng = K / 8, nsb = K / 256, hdr = (nsb * 2 + 3) & ~(size_t) 3;
            const size_t rowB = native_row_bytes(type, K);
            if (!rowB) return nil;
            // 256-weight formats need whole super-blocks per row (and 8 units per super-block alignment)
            if (type == GG_Q2_0 ? K % 64 != 0 : (type == GG_Q5_0 ? K % 32 != 0 : K % 256 != 0)) return nil;
            id<MTLBuffer> out = new_buf(rows * rowB + 65536);
            uint8_t * o = (uint8_t *) out.contents;
            const uint8_t * src = t.data;
            const size_t per = 256;
            dispatch_apply((rows + per - 1) / per, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
                for (size_t r = ci * per; r < std::min(rows, (ci + 1) * per); ++r) {
                    uint8_t * d = o + r * rowB;
                    if (type == GG_Q5_0) {
                        const uint8_t * s = src + r * nu * 22;
                        for (size_t u = 0; u < nu; ++u) {
                            memcpy(d + u * 2, s + u * 22, 2);
                            memcpy(d + nu * 2 + u * 4, s + u * 22 + 2, 4);
                            memcpy(d + nu * 6 + u * 16, s + u * 22 + 6, 16);
                        }
                    } else if (type == GG_Q2_0) {
                        const size_t nb = K / 64, h2 = (nb * 2 + 3) & ~(size_t) 3;
                        const uint8_t * s = src + r * nb * 18;
                        for (size_t b = 0; b < nb; ++b) {
                            memcpy(d + b * 2, s + b * 18, 2);
                            memcpy(d + h2 + b * 16, s + b * 18 + 2, 16);
                        }
                    } else if (type == GG_Q4_K || type == GG_Q5_K) {
                        const bool is5 = type == GG_Q5_K;
                        const size_t bs = is5 ? 176 : 144;
                        const uint8_t * s = src + r * nsb * bs;
                        uint8_t * sm = d + nsb * 4;
                        uint32_t * qhd = is5 ? (uint32_t *) (sm + nu * 2) : nullptr;
                        uint8_t * nib = sm + nu * 2 + (is5 ? nu * 4 : 0);
                        for (size_t b = 0; b < nsb; ++b) {
                            const uint8_t * blk = s + b * bs;
                            memcpy(d + b * 4, blk, 4);   // d, dmin
                            for (int j = 0; j < 8; ++j) k4_scale_min(j, blk + 4, &sm[(b * 8 + j) * 2], &sm[(b * 8 + j) * 2 + 1]);
                            const uint8_t * qh = is5 ? blk + 16 : nullptr;
                            const uint8_t * ql0 = blk + (is5 ? 48 : 16);
                            // source: byte l of pair p holds weight l of unit 2p (low) and of unit 2p + 1 (high)
                            for (int pr = 0; pr < 4; ++pr) {
                                const uint8_t * q = ql0 + pr * 32;
                                uint8_t * u0 = nib + (b * 8 + 2 * pr) * 16, * u1 = u0 + 16;
                                for (int j = 0; j < 16; ++j) {
                                    u0[j] = (uint8_t) ((q[j] & 0xF) | ((q[16 + j] & 0xF) << 4));
                                    u1[j] = (uint8_t) ((q[j] >> 4) | ((q[16 + j] >> 4) << 4));
                                }
                                if (is5) {
                                    uint32_t hi0 = 0, hi1 = 0;
                                    const uint8_t m0 = (uint8_t) (1u << (2 * pr)), m1 = (uint8_t) (1u << (2 * pr + 1));
                                    for (int j = 0; j < 32; ++j) {
                                        if (qh[j] & m0) hi0 |= (1u << j);
                                        if (qh[j] & m1) hi1 |= (1u << j);
                                    }
                                    qhd[b * 8 + 2 * pr] = hi0;
                                    qhd[b * 8 + 2 * pr + 1] = hi1;
                                }
                            }
                        }
                    } else {
                        // codebook formats: split the fields of every super-block into per-row arrays
                        const size_t bs = type == GG_IQ2_XXS ? 66 : type == GG_IQ2_XS ? 74 : type == GG_IQ2_S ? 82 : 50;
                        const uint8_t * s = src + r * nsb * bs;
                        uint8_t * body = d + hdr;
                        for (size_t b = 0; b < nsb; ++b) {
                            const uint8_t * blk = s + b * bs;
                            memcpy(d + b * 2, blk, 2);
                            if (type == GG_IQ2_XXS) {
                                memcpy(body + b * 64, blk + 2, 64);
                            } else if (type == GG_IQ2_XS) {
                                memcpy(body + b * 8, blk + 66, 8);                 // scales
                                memcpy(body + nu + b * 64, blk + 2, 64);            // 32 x ushort
                            } else if (type == GG_IQ2_S) {
                                memcpy(body + b * 8, blk + 74, 8);                 // scales
                                memcpy(body + nu + b * 8, blk + 66, 8);            // high index bits
                                memcpy(body + 2 * nu + b * 32, blk + 2, 32);       // codebook bytes
                                memcpy(body + 2 * nu + ng + b * 32, blk + 34, 32); // sign bytes
                            } else {
                                memcpy(body + b * 16, blk + 34, 16);               // 8 x ushort
                                memcpy(body + nu * 2 + b * 32, blk + 2, 32);       // codebook bytes
                            }
                        }
                    }
                }
            });
            return out;
        };
        // NVFP4 rows: 36-byte blocks {4 scales, 32 nibble bytes} -> [all scales of the row][all nibbles of the row]
        auto pack_nv = [&](const GGTensor & t, size_t K, size_t rows) {
            const size_t nblk = K / 64, rowBytes = K / 16 + K / 2;
            id<MTLBuffer> out = new_buf(rows * rowBytes + 65536);
            uint8_t * o = (uint8_t *) out.contents;
            const uint8_t * sp = t.data;
            dispatch_apply(rows / 256, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ch) {
                for (size_t r = ch * 256; r < (ch + 1) * 256; ++r) {
                    const uint8_t * sr = sp + r * nblk * 36;
                    uint8_t * dr = o + r * rowBytes;
                    for (size_t bb = 0; bb < nblk; ++bb) {
                        memcpy(dr + bb * 4, sr + bb * 36, 4);
                        memcpy(dr + K / 16 + bb * 32, sr + bb * 36 + 4, 32);
                    }
                }
            });
            return out;
        };
        // Each expert tensor is stored once in its compact native/Q8/NVFP4/FP16 form: both decode and
        // fused on-the-fly prefill (k_gemm_moe_q_*) read it directly with zero duplicate copies.
        auto load_expert = [&](const GGTensor & t, size_t K, size_t rows, id<MTLBuffer> __strong & H,
                               bool gateUp, id<MTLBuffer> __strong & NV,
                               id<MTLBuffer> __strong & P, uint32_t & fmt, id<MTLBuffer> __strong & Q8,
                               uint32_t & mf) {
            static const char * noNat = getenv("INK_NO_NATIVE");
            const bool skip = noNat && (strstr(noNat, "all") || strstr((std::string(",") + noNat + ",").c_str(), ("," + std::to_string(t.type) + ",").c_str()));
            if (t.type == GG_NVFP4) {
                NV = pack_nv(t, K, rows);
                mf = MF_NVFP4;
                return;
            }
            if (!skip && native_kernel(K == D, t.type)) {
                P = pack_native(t, K, rows);
                if (P) { fmt = t.type; mf = gguf_to_moe_fmt(t.type); return; }
            }
            if (t.type == GG_Q8_0) {
                Q8 = q8_of(t, nil, rows, K);
                mf = MF_Q8;
                return;
            }
            if (!opt.precise) {
                // Convert remaining formats (e.g. BF16 on UD-Q8_K_XL layers 20-23, MXFP4 on UD-Q2_K_XL) to compact Q8
                id<MTLBuffer> f16 = get_tmp(gateUp);
                load_f16(t, f16, 0, true);
                Q8 = q8_of(t, f16, rows, K);
                mf = MF_Q8;
                return;
            }
            H = new_buf(t.nelements() * 2 + 65536);
            load_f16(t, H, 0, true);
            mf = MF_F16;
        };
        load_expert(tgu, D, NE * 2 * FF, L.guH, true, L.guNV, L.guP, L.guFmt, L.guQ8, L.guMF);
        load_expert(tdn, FF, NE * D, L.dnH, false, L.dnNV, L.dnP, L.dnFmt, L.dnQ8, L.dnMF);
        L.nv = L.guNV && L.dnNV;
        if (cacheLoopI8 && L.loop) {
            // Cache 1-pass Hadamard-INT8 copies for the 12 looped layers (75% of all 48 visits)
            L.guI8 = new_buf(NE * 2 * FF * D + 65536);
            L.guSc = new_buf(NE * 2 * FF * 4 + 4096);
            L.dnI8 = new_buf(NE * D * FF + 65536);
            L.dnSc = new_buf(NE * D * 4 + 4096);
            id<MTLBuffer> guW = L.guNV ? L.guNV : (L.guP ? L.guP : (L.guQ8 ? L.guQ8 : L.guH));
            id<MTLBuffer> dnW = L.dnNV ? L.dnNV : (L.dnP ? L.dnP : (L.dnQ8 ? L.dnQ8 : L.dnH));
            XHadArgs xgu{(uint32_t) (2 * FF), (uint32_t) D, 0, 1u};
            fc[0] = fc[1] = fc[3] = 0; fc[2] = L.guMF; fcOn = true;
            groups("k_xhad1", xgu, {B(guW), B(bScaleTab), B(L.guI8), B(L.guSc)}, 2 * FF, NE, 192);
            XHadArgs xdn{(uint32_t) D, (uint32_t) FF, 0, 1u};
            fc[0] = fc[1] = fc[3] = 0; fc[2] = L.dnMF; fcOn = true;
            groups("k_xhad1", xdn, {B(dnW), B(bScaleTab), B(L.dnI8), B(L.dnSc)}, D, NE, 96);
        }
        flush(true);
        if (opt.verbose) fprintf(stderr, "engine: loaded layer %d (%s, %s experts%s) %.1fs\n", il, L.swa ? "swa" : "full",
                                 L.nv ? "nvfp4" : (L.guP ? "packed" : (L.guQ8 ? "q8" : "f16")),
                                 L.guI8 ? "+loop-i8" : "", now_s() - t0);
    }
    if (tmpGu) { drop_buf(tmpGu); tmpGu = nil; }
    if (tmpDn) { drop_buf(tmpDn); tmpDn = nil; }
    flush(true);
    if (opt.verbose) fprintf(stderr, "engine: weights ready in %.1fs (%s dense, %s moe)\n", now_s() - t0,
                             fastPrefill ? "int8-hadamard" : "fp16",
                             cacheLoopI8 ? "loop-cached-i8" : (fastPrefill ? "low-mem-i8" : "fused-fp16"));
}

// ----------------------------------------------------------------------------------------------------
void EngineImpl::alloc_state() {
    const size_t D = hp.D, DQ = hp.NH * hp.DH, DKV = hp.NKV * hp.DH, FF = hp.FF;
    NB_ = std::max(3 * MINI_MAX, opt.batch);
    const size_t N = NB_;
    swaCap = 8192;
    while (swaCap < (uint32_t) (hp.window + NB_)) swaCap <<= 1;

    kvK.resize(visits.size());
    kvV.resize(visits.size());
    kvCap = 0;
    for (size_t v = 0; v < visits.size(); ++v) {
        if (layers[visits[v].layer].swa) {
            kvK[v] = new_buf((size_t) swaCap * DKV * 2, true);
            kvV[v] = new_buf((size_t) swaCap * DKV * 2, true);
        }
    }
    convSt[0] = new_buf(visits.size() * (hp.NCONV - 1) * CH * 4, true);
    convSt[1] = new_buf(visits.size() * (hp.NCONV - 1) * CH * 4, true);

    bTok = new_buf(N * 4, true);
    bCur = new_buf(N * D * 4, true);
    bPrelude = new_buf(N * D * 4, true);
    bBankOut = new_buf(N * D * 4, true);
    bNB = new_buf(std::max<size_t>(5 * N * D * 2, 5 * (size_t) MINI_MAX * D * 4), true);
    bMixed = new_buf(3 * N * D * 2, true);
    bMsgs = new_buf(4 * N * D * 2, true);
    bXin = new_buf(3 * N * D * 2, true);
    bXff32 = new_buf(N * D * 4, true);
    ctrlSlices = 3;
    bGateIn = new_buf((size_t) ctrlSlices * N * 2 * D * 2, true);
    bG64 = new_buf((size_t) ctrlSlices * N * hp.gateRank * 2, true);
    bGF = new_buf((size_t) ctrlSlices * N * 2 * D * 2, true);
    bP = new_buf(N * PW * 4, true);
    bQh = new_buf(N * DQ * 2, true);
    bRc = new_buf(N * hp.NH * hp.NREL * 4, true);
    bO = new_buf(N * DQ * 2, true);
    bAO = new_buf(N * D * 4, true);
    bRLog = new_buf(N * hp.NEXP * 4, true);
    bIds = new_buf(N * hp.NUSED * 4, true);
    bRW = new_buf(N * hp.NUSED * 4, true);
    const size_t R = N * hp.NUSED;
    bPairTok = new_buf(R * 4, true);
    bRowOfPair = new_buf(R * 4, true);
    bRowScale = new_buf(R * 4, true);
    bTiles = new_buf((R / 64 + hp.NEXP + 1) * 3 * 4, true);
    bChunkHist = new_buf(64 * (size_t) hp.NEXP * 4, true);
    bActiveExps = new_buf((size_t) hp.NEXP * 4, true);
    bIndirect = new_buf(16 * 4, true);
    bXg = new_buf(R * D * 2, true);
    bA = new_buf(R * FF * 2, true);
    bOe = new_buf(R * D * 2, true);
    bY = new_buf(N * D * 4, true);
    if (fastPrefill) {
        bXinI8 = new_buf(3 * N * D + 65536, true);
        bXinSc = new_buf(3 * N * 4 + 4096, true);
        bOI8 = new_buf(N * DQ + 65536, true);
        bOSc = new_buf(N * 4 + 4096, true);
    }
    useMoeI8 = fastPrefill && !getenv("INK_MOE_FP16");
    if (useMoeI8) {
        bH = new_buf(R * 2 * FF * 2, true);
        bXgQ = new_buf(R * D + 65536, true);
        bXgSc = new_buf(R * 4 + 4096, true);
        bAQ = new_buf(R * FF + 65536, true);
        bASc = new_buf(R * 4 + 4096, true);
        bXguI8 = new_buf((size_t) hp.NEXP * 2 * FF * D + 65536, true);
        bXguSc = new_buf((size_t) hp.NEXP * 2 * FF * 4 + 4096, true);
        bXdnI8 = new_buf((size_t) hp.NEXP * D * FF + 65536, true);
        bXdnSc = new_buf((size_t) hp.NEXP * D * 4 + 4096, true);
    }
    if (bOutN4 && !dsOn) {
        bDsXS = new_buf((size_t) MINI_MAX * (4 * D / 32) * 4 + 4096, true);
    }
    bLogits = new_buf((size_t) hp.vocabPadded * 4, true);
    if (dsOn) ds_alloc();
    if (opt.draft > 0 || maxBatchSlots > 1) {
        bLogitsM = new_buf((size_t) MINI_MAX * hp.vocabPadded * 4, true);
        if (opt.draft > 0) bConvVar = new_buf((size_t) MINI_MAX * visits.size() * (hp.NCONV - 1) * CH * 4, true);
        bMRoute = new_buf((size_t) MINI_MAX * 3 * hp.NUSED * 4, true);
        bMA = new_buf((size_t) MINI_MAX * hp.NUSED * FF * 4, true);
        bMPart = new_buf((size_t) MINI_MAX * hp.NUSED * D * 4, true);
        bMGroup = new_buf((size_t) MINI_MAX * hp.NUSED * 12 * 4, true);
        bMIndirect = new_buf(8 * 4, true);
    }
    bDX = new_buf(3 * D * 4, true);
    bDMsg = new_buf(4 * D * 4, true);
    bDMixed = new_buf(3 * D * 4, true);
    bDGate = new_buf(3 * 2 * D * 4, true);
    bDG = new_buf(3 * hp.gateRank * 4, true);
    bDXp = new_buf(3 * D * 4, true);
    bDQ = new_buf((size_t) MINI_MAX * DQ * 4, true);
    bDO = new_buf((size_t) MINI_MAX * DQ * 4, true);
    bDRoute = new_buf(3 * hp.NUSED * 4, true);
    bDA = new_buf(hp.NUSED * FF * 4, true);
    bDPart = new_buf(hp.NUSED * D * 4, true);
    batchSlots.assign((size_t) maxBatchSlots, Slot{});
    batchSlots[0].allocated = true;
    activeSlot = 0;
    reset();
}

void EngineImpl::save_active_to_slot(int s) {
    Slot & sl = batchSlots[s];
    sl.allocated = true;
    sl.finishedStop = activeFinishedStop;
    sl.kvCap = kvCap; sl.kv8Cap = kv8Cap;
    sl.kvK = std::move(kvK); sl.kvV = std::move(kvV);
    sl.kvK8 = std::move(kvK8); sl.kvV8 = std::move(kvV8);
    sl.dsK = std::move(dsK); sl.dsV = std::move(dsV);
    sl.dsK8 = std::move(dsK8); sl.dsV8 = std::move(dsV8);
    sl.convSt[0] = convSt[0]; sl.convSt[1] = convSt[1];
    sl.convCur = convCur;
    sl.bDsFrnn = bDsFrnn;
    memcpy(sl.frnnPos, frnnPos, sizeof(frnnPos));
    sl.frnnCur = frnnCur;
    sl.seq = std::move(seq);
    sl.ckpts = std::move(ckpts);
    sl.hiWater = hiWater; sl.lastFullPos = lastFullPos;
    sl.specPos = specPos; sl.specN = specN; sl.specRow = specRow;
    memcpy(sl.specTok, specTok, sizeof(specTok));
    sl.convPending = convPending;
    sl.ngLast = std::move(ngLast); sl.ngLast6 = std::move(ngLast6);
    sl.ngIndexed = ngIndexed;
    sl.dsEmaAcc = dsEmaAcc; sl.dsSkipLeft = dsSkipLeft; sl.dsBackoff = dsBackoff; sl.dsLastFromModel = dsLastFromModel;
}

void EngineImpl::load_active_from_slot(int s) {
    Slot & sl = batchSlots[s];
    activeFinishedStop = sl.finishedStop;
    kvCap = sl.kvCap; kv8Cap = sl.kv8Cap;
    kvK = std::move(sl.kvK); kvV = std::move(sl.kvV);
    kvK8 = std::move(sl.kvK8); kvV8 = std::move(sl.kvV8);
    dsK = std::move(sl.dsK); dsV = std::move(sl.dsV);
    dsK8 = std::move(sl.dsK8); dsV8 = std::move(sl.dsV8);
    convSt[0] = sl.convSt[0]; convSt[1] = sl.convSt[1];
    convCur = sl.convCur;
    bDsFrnn = sl.bDsFrnn;
    memcpy(frnnPos, sl.frnnPos, sizeof(frnnPos));
    frnnCur = sl.frnnCur;
    seq = std::move(sl.seq);
    ckpts = std::move(sl.ckpts);
    hiWater = sl.hiWater; lastFullPos = sl.lastFullPos;
    specPos = sl.specPos; specN = sl.specN; specRow = sl.specRow;
    memcpy(specTok, sl.specTok, sizeof(specTok));
    convPending = sl.convPending;
    ngLast = std::move(sl.ngLast); ngLast6 = std::move(sl.ngLast6);
    ngIndexed = sl.ngIndexed;
    dsEmaAcc = sl.dsEmaAcc; dsSkipLeft = sl.dsSkipLeft; dsBackoff = sl.dsBackoff; dsLastFromModel = sl.dsLastFromModel;
}

void EngineImpl::alloc_slot_buffers(int s) {
    @autoreleasepool {
        Slot & sl = batchSlots[s];
        if (sl.allocated) return;
        const size_t DKV = hp.NKV * hp.DH;
        sl.kvK.assign(visits.size(), nil);
        sl.kvV.assign(visits.size(), nil);
        sl.kvK8.assign(visits.size(), nil);
        sl.kvV8.assign(visits.size(), nil);
        for (size_t v = 0; v < visits.size(); ++v) {
            if (layers[visits[v].layer].swa) {
                sl.kvK[v] = new_buf((size_t) swaCap * DKV * 2, true);
                sl.kvV[v] = new_buf((size_t) swaCap * DKV * 2, true);
            }
        }
        sl.convSt[0] = new_buf(visits.size() * (hp.NCONV - 1) * CH * 4, true);
        sl.convSt[1] = new_buf(visits.size() * (hp.NCONV - 1) * CH * 4, true);
        sl.convCur = 0;
        if (dsOn) {
            sl.dsK.assign(dsL.size(), nil);
            sl.dsV.assign(dsL.size(), nil);
            sl.dsK8.assign(dsL.size(), nil);
            sl.dsV8.assign(dsL.size(), nil);
            sl.bDsFrnn = new_buf((size_t) FR_SLOTS * hp.D * 4, true);
        }
        for (int i = 0; i < FR_SLOTS; ++i) sl.frnnPos[i] = -1;
        sl.frnnCur = 0;
        sl.kvCap = 0; sl.kv8Cap = 0;
        sl.hiWater = 0; sl.lastFullPos = 0;
        sl.specPos = 0; sl.specN = 0; sl.specRow = 0; sl.convPending = false;
        sl.ngIndexed = 0;
        sl.dsEmaAcc = 1.5f; sl.dsSkipLeft = 0; sl.dsBackoff = 0; sl.dsLastFromModel = false;
        sl.allocated = true;
        rset_commit();
    }
}

void EngineImpl::free_slot_buffers(int s) {
    @autoreleasepool {
        if (s <= 0 || s >= maxBatchSlots) return;
        if (activeSlot == s) select_slot(0);
        Slot & sl = batchSlots[s];
        if (!sl.allocated) return;
        flush(true);
        for (auto & b : sl.kvK) { if (b) drop_buf(b); }
        for (auto & b : sl.kvV) { if (b) drop_buf(b); }
        for (auto & b : sl.kvK8) { if (b) drop_buf(b); }
        for (auto & b : sl.kvV8) { if (b) drop_buf(b); }
        for (auto & b : sl.dsK) { if (b) drop_buf(b); }
        for (auto & b : sl.dsV) { if (b) drop_buf(b); }
        for (auto & b : sl.dsK8) { if (b) drop_buf(b); }
        for (auto & b : sl.dsV8) { if (b) drop_buf(b); }
        if (sl.convSt[0]) { drop_buf(sl.convSt[0]); sl.convSt[0] = nil; }
        if (sl.convSt[1]) { drop_buf(sl.convSt[1]); sl.convSt[1] = nil; }
        if (sl.bDsFrnn) { drop_buf(sl.bDsFrnn); sl.bDsFrnn = nil; }
        sl.kvK.clear(); sl.kvV.clear(); sl.kvK8.clear(); sl.kvV8.clear();
        sl.dsK.clear(); sl.dsV.clear(); sl.dsK8.clear(); sl.dsV8.clear();
        sl.seq.clear(); sl.ckpts.clear(); sl.ngLast.clear(); sl.ngLast6.clear();
        sl.kvCap = 0; sl.kv8Cap = 0; sl.convCur = 0; sl.hiWater = 0; sl.lastFullPos = 0;
        sl.specPos = 0; sl.specN = 0; sl.specRow = 0; sl.convPending = false;
        sl.ngIndexed = 0; sl.frnnCur = 0;
        for (int i = 0; i < FR_SLOTS; ++i) sl.frnnPos[i] = -1;
        sl.inUse = false; sl.finishedStop = false; sl.lastUsed = 0.0; sl.allocated = false;
        rset_commit();
    }
}

void EngineImpl::select_slot(int slot) {
    if (slot < 0 || slot >= maxBatchSlots || slot == activeSlot) return;
    @autoreleasepool {
        flush(true);
        settle();
        save_active_to_slot(activeSlot);
        if (!batchSlots[slot].allocated) alloc_slot_buffers(slot);
        load_active_from_slot(slot);
        activeSlot = slot;
    }
}

void EngineImpl::settle_slot(int slot) {
    @autoreleasepool {
        select_slot(slot);
        settle();
    }
}

void EngineImpl::release_slot(int slot, bool finished_stop) {
    if (slot < 0 || slot >= maxBatchSlots) return;
    @autoreleasepool {
        select_slot(slot);
        settle();
        // On finish=stop, immediately trim redundant intermediate full SWA checkpoints (~160 MB each)
        // while keeping pinned prefix boundaries, latest promptEnd, one pre-tail full checkpoint, and latest.
        if (finished_stop) {
            int nFull = 0, lastFullIdx = -1, lastPromptEndIdx = -1, prevFullIdx = -1;
            for (int i = 0; i < (int) ckpts.size(); ++i) {
                if (!ckpts[i].full) continue;
                ++nFull;
                lastFullIdx = i;
                if (ckpts[i].promptEnd) lastPromptEndIdx = i;
            }
            if (nFull > 3) {
                const int tailRef = lastPromptEndIdx >= 0 ? lastPromptEndIdx : lastFullIdx;
                for (int i = tailRef - 1; i >= 0; --i) {
                    if (ckpts[i].full) { prevFullIdx = i; break; }
                }
                std::vector<Checkpoint> kept;
                for (int i = 0; i < (int) ckpts.size(); ++i) {
                    if (!ckpts[i].full || i == lastFullIdx || i == lastPromptEndIdx || i == prevFullIdx || ckpts[i].pinned) {
                        kept.push_back(std::move(ckpts[i]));
                    }
                }
                ckpts.swap(kept);
            }
        }
        activeFinishedStop = finished_stop;
        batchSlots[slot].inUse = false;
        batchSlots[slot].finishedStop = finished_stop;
        batchSlots[slot].lastUsed = now_s();
    }
}

int EngineImpl::acquire_slot(const std::vector<int32_t> & tokens) {
    int result = 0;
    @autoreleasepool {
        expire_stash();
        auto eval_usable = [&](const std::vector<int32_t> & sq, const std::vector<Checkpoint> & cks, int hw, bool & beyond, bool & exact) -> size_t {
            beyond = false; exact = false;
            size_t cm = 0;
            while (cm < sq.size() && cm < tokens.size() && sq[cm] == tokens[cm]) ++cm;
            auto lv = [&](int pos) { return hw - (pos - (hp.window - 1)) <= (int) swaCap; };
            size_t usable = 0;
            int ckIdx = -1;
            if (cm == tokens.size()) {
                for (int i = (int) cks.size() - 1; i >= 0; --i) {
                    if (cks[i].pos == (int) cm && !cks[i].logits.empty() && (cks[i].full || lv(cks[i].pos))) {
                        usable = cm; ckIdx = i; exact = true; break;
                    }
                }
            }
            if (ckIdx < 0 && cm > 0) {
                const int lim = (int) std::min(cm, tokens.size() - 1);
                for (int i = (int) cks.size() - 1; i >= 0; --i) {
                    if (cks[i].pos <= lim && (cks[i].full || lv(cks[i].pos))) {
                        usable = (size_t) cks[i].pos; ckIdx = i; break;
                    }
                }
            }
            if (ckIdx >= 0) {
                for (const auto & ck : cks) {
                    if (ck.promptEnd && ck.pos > (int) usable) { beyond = true; break; }
                }
            }
            return usable;
        };

        // 1. Prefer an idle slot that directly continues this conversation (!beyond) for zero-copy 0 ms reuse
        int bestMatch = -1;
        size_t bestUsable = 0;
        bool bestExact = false;
        for (int s = 0; s < maxBatchSlots; ++s) {
            if (batchSlots[s].inUse) continue;
            const bool isAct = (s == activeSlot);
            if (!isAct && !batchSlots[s].allocated) continue;
            const auto & sq = isAct ? seq : batchSlots[s].seq;
            const auto & cks = isAct ? ckpts : batchSlots[s].ckpts;
            const int hw = isAct ? hiWater : batchSlots[s].hiWater;
            if (sq.empty()) continue;
            bool bey = false, ex = false;
            const size_t u = eval_usable(sq, cks, hw, bey, ex);
            if (u > 0 && !bey && (u > bestUsable || (u == bestUsable && ex && !bestExact))) {
                bestMatch = s; bestUsable = u; bestExact = ex;
            }
        }
        if (bestMatch >= 0) {
            batchSlots[bestMatch].inUse = true;
            batchSlots[bestMatch].lastUsed = now_s();
            select_slot(bestMatch);
            result = bestMatch;
        } else {
            // 2. Pick an idle empty allocated slot, or an unallocated slot
            int emptyAlloc = -1, unalloc = -1;
            for (int s = 0; s < maxBatchSlots; ++s) {
                if (batchSlots[s].inUse) continue;
                const bool isAct = (s == activeSlot);
                if (!isAct && !batchSlots[s].allocated) { if (unalloc < 0) unalloc = s; continue; }
                const auto & sq = isAct ? seq : batchSlots[s].seq;
                if (sq.empty() && emptyAlloc < 0) emptyAlloc = s;
            }
            int picked = emptyAlloc >= 0 ? emptyAlloc : unalloc;

            // 3. Otherwise evict an idle cached slot to stash (finish=stop first, then oldest LRU)
            if (picked < 0) {
                double oldestStop = 1e30, oldestAny = 1e30;
                int vStop = -1, vAny = -1;
                for (int s = 0; s < maxBatchSlots; ++s) {
                    if (batchSlots[s].inUse) continue;
                    const bool fin = (s == activeSlot) ? activeFinishedStop : batchSlots[s].finishedStop;
                    const double ts = batchSlots[s].lastUsed;
                    if (fin && ts < oldestStop) { oldestStop = ts; vStop = s; }
                    if (ts < oldestAny) { oldestAny = ts; vAny = s; }
                }
                picked = vStop >= 0 ? vStop : vAny;
                if (picked < 0) throw std::runtime_error("engine: no free batch slot available");
                select_slot(picked);
                stash_current();
            }

            batchSlots[picked].inUse = true;
            batchSlots[picked].lastUsed = now_s();
            select_slot(picked);
            result = picked;
        }
    }
    return result;
}

int EngineImpl::slot_ctx_used(int slot) const {
    if (slot < 0 || slot >= maxBatchSlots) return 0;
    if (slot == activeSlot) return (int) seq.size();
    return batchSlots[slot].allocated ? (int) batchSlots[slot].seq.size() : 0;
}

EngineMemoryStats EngineImpl::memory_stats() const {
    EngineMemoryStats st;
    @autoreleasepool {
        st.gpu_bytes = (size_t) [dev currentAllocatedSize];
        st.total_ram_bytes = (size_t) [NSProcessInfo processInfo].physicalMemory;
        {
            task_vm_info_data_t vm{};
            mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
            if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &vm, &count) == KERN_SUCCESS) {
                st.process_bytes = (size_t) vm.phys_footprint;
            }
        }
        {
            vm_statistics64_data_t vms{};
            mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
            if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vms, &count) == KERN_SUCCESS) {
                vm_size_t ps = 0;
                host_page_size(mach_host_self(), &ps);
                st.avail_ram_bytes = (size_t) (vms.free_count + vms.inactive_count + vms.speculative_count) * (size_t) ps;
            }
        }
        st.model_bytes = weightGpuBytes;
        auto add_buf = [](id<MTLBuffer> b) -> size_t { return b ? (size_t) b.length : 0; };
        auto sum_vec = [&](const std::vector<id<MTLBuffer>> & vec) -> size_t {
            size_t tot = 0;
            for (const auto & b : vec) tot += add_buf(b);
            return tot;
        };
        auto ck_bytes = [](const std::vector<Checkpoint> & cks) -> size_t {
            size_t tot = 0;
            for (const Checkpoint & c : cks) tot += c.swa.size() + c.conv.size() * 4 + c.logits.size() * 4;
            return tot;
        };
        for (int s = 0; s < maxBatchSlots; ++s) {
            const bool isAct = (s == activeSlot);
            if (!isAct && !batchSlots[s].allocated) continue;
            ++st.alloc_slots;
            if (batchSlots[s].inUse) ++st.active_slots;
            if (isAct) {
                st.total_ctx_tokens += (int) seq.size();
                st.ckpt_bytes += ck_bytes(ckpts);
                st.kv_bytes += sum_vec(kvK) + sum_vec(kvV) + sum_vec(kvK8) + sum_vec(kvV8)
                             + sum_vec(dsK) + sum_vec(dsV) + sum_vec(dsK8) + sum_vec(dsV8)
                             + add_buf(convSt[0]) + add_buf(convSt[1]) + add_buf(bDsFrnn);
            } else {
                const Slot & sl = batchSlots[s];
                st.total_ctx_tokens += (int) sl.seq.size();
                st.ckpt_bytes += ck_bytes(sl.ckpts);
                st.kv_bytes += sum_vec(sl.kvK) + sum_vec(sl.kvV) + sum_vec(sl.kvK8) + sum_vec(sl.kvV8)
                             + sum_vec(sl.dsK) + sum_vec(sl.dsV) + sum_vec(sl.dsK8) + sum_vec(sl.dsV8)
                             + add_buf(sl.convSt[0]) + add_buf(sl.convSt[1]) + add_buf(sl.bDsFrnn);
            }
        }
        st.stash_count = (int) stash.size();
        size_t stashGpuBytes = 0;
        for (const SavedSession & e : stash) {
            st.stash_bytes += e.bytes;
            stashGpuBytes += sum_vec(e.kvK) + sum_vec(e.kvV) + sum_vec(e.dsK) + sum_vec(e.dsV);
        }
        const size_t accounted = st.model_bytes + st.kv_bytes + stashGpuBytes;
        st.working_bytes = st.gpu_bytes > accounted ? (st.gpu_bytes - accounted) : 0;
    }
    return st;
}

void EngineImpl::save_checkpoint(bool full, bool promptEnd, bool pinned, bool saveLogits) {
    const int pos = (int) seq.size();
    if (pos == 0) return;
    bool keepPinned = pinned;
    for (size_t i = 0; i < ckpts.size();) {
        if (ckpts[i].pos == pos) {
            keepPinned = keepPinned || ckpts[i].pinned;
            ckpts.erase(ckpts.begin() + i);
        } else {
            ++i;
        }
    }
    Checkpoint c;
    c.pos = pos;
    c.full = full;
    c.promptEnd = promptEnd;
    c.pinned = keepPinned;
    if (promptEnd || saveLogits) c.logits.assign((const float *) bLogits.contents, (const float *) bLogits.contents + hp.vocab);
    const size_t nconv = visits.size() * (hp.NCONV - 1) * CH;
    c.conv.resize(nconv);
    memcpy(c.conv.data(), convSt[convCur].contents, nconv * 4);
    if (full) {
        const size_t DKV = hp.NKV * hp.DH, rowB = DKV * 2;
        const int w = std::min(pos, hp.window);
        size_t nswa = 0;
        for (auto & vv : visits) nswa += layers[vv.layer].swa ? 1 : 0;
        c.swa.resize(nswa * 2 * (size_t) w * rowB);
        uint8_t * dst = c.swa.data();
        for (size_t v = 0; v < visits.size(); ++v) {
            if (!layers[visits[v].layer].swa) continue;
            for (id<MTLBuffer> b : {kvK[v], kvV[v]}) {
                const uint8_t * src = (const uint8_t *) b.contents;
                for (int q = pos - w; q < pos; ++q, dst += rowB) memcpy(dst, src + (size_t) (q & (swaCap - 1)) * rowB, rowB);
            }
        }
        lastFullPos = pos;
    }
    ckpts.push_back(std::move(c));
    std::sort(ckpts.begin(), ckpts.end(), [](const Checkpoint & a, const Checkpoint & b) { return a.pos < b.pos; });
    // bound memory: at most 64 light and ckptMax full checkpoints; drop the oldest positions first, but keep
    // the newest prompt-end checkpoints
    auto count = [&](bool f) { int n = 0; for (auto & k : ckpts) n += k.full == f; return n; };
    while (count(false) > 64) {
        for (size_t i = 0; i < ckpts.size(); ++i) if (!ckpts[i].full) { ckpts.erase(ckpts.begin() + i); break; }
    }
    while (count(true) > ckptMax) {
        size_t victim = ckpts.size();
        // Prefer evicting non-pinned, non-promptEnd checkpoints first
        for (size_t i = 0; i < ckpts.size(); ++i) {
            if (ckpts[i].full && !ckpts[i].pinned && !ckpts[i].promptEnd) { victim = i; break; }
        }
        if (victim == ckpts.size()) {
            for (size_t i = 0; i < ckpts.size(); ++i) {
                if (ckpts[i].full && !ckpts[i].pinned) { victim = i; break; }
            }
        }
        if (victim == ckpts.size()) {
            for (size_t i = 0; i < ckpts.size(); ++i) if (ckpts[i].full) { victim = i; break; }
        }
        if (victim < ckpts.size()) ckpts.erase(ckpts.begin() + victim);
        else break;
    }
}

// restore the newest usable checkpoint at or below maxPos; false if there is none
bool EngineImpl::restore_checkpoint(int maxPos, bool needLogits) {
    int best = -1;
    for (int i = (int) ckpts.size() - 1; i >= 0; --i) {
        if (ckpts[i].pos > maxPos) continue;
        if (needLogits && (ckpts[i].pos != maxPos || ckpts[i].logits.empty())) break;
        if (ckpts[i].full || light_valid(ckpts[i].pos)) { best = i; break; }
    }
    if (best < 0) return false;
    const Checkpoint & c = ckpts[best];
    if (needLogits) memcpy(bLogits.contents, c.logits.data(), c.logits.size() * 4);
    memcpy(convSt[convCur].contents, c.conv.data(), c.conv.size() * 4);
    if (c.full) {
        const size_t DKV = hp.NKV * hp.DH, rowB = DKV * 2;
        const int w = std::min(c.pos, hp.window);
        const uint8_t * src = c.swa.data();
        for (size_t v = 0; v < visits.size(); ++v) {
            if (!layers[visits[v].layer].swa) continue;
            for (id<MTLBuffer> b : {kvK[v], kvV[v]}) {
                uint8_t * dst = (uint8_t *) b.contents;
                for (int q = c.pos - w; q < c.pos; ++q, src += rowB) memcpy(dst + (size_t) (q & (swaCap - 1)) * rowB, src, rowB);
            }
        }
        // the ring now only guarantees this window: light checkpoints below it must not be trusted
        hiWater = std::max(hiWater, c.pos + (int) swaCap);
    }
    seq.resize(c.pos);
    ckpts.erase(ckpts.begin() + best + 1, ckpts.end());
    ngLast.clear();
    ngLast6.clear();
    ngIndexed = 0;
    return true;
}

void EngineImpl::reset_active() {
    ckpts.clear();
    hiWater = 0;
    lastFullPos = 0;
    seq.clear();
    memset(convSt[0].contents, 0, convSt[0].length);
    memset(convSt[1].contents, 0, convSt[1].length);
    convCur = 0;
    specN = 0;
    convPending = false;
    dsEmaAcc = 1.5f; dsSkipLeft = 0; dsBackoff = 0; dsLastFromModel = false;
    ngLast.clear();
    ngLast6.clear();
    ngIndexed = 0;
    activeFinishedStop = false;
    for (int i = 0; i < FR_SLOTS; ++i) frnnPos[i] = -1;
}

void EngineImpl::reset() {
    @autoreleasepool {
        flush(true);
        select_slot(0);
        for (int s = 1; s < maxBatchSlots; ++s) free_slot_buffers(s);
        batchSlots[0].inUse = false;
        batchSlots[0].finishedStop = false;
        batchSlots[0].lastUsed = 0.0;
        stash_clear();
        reset_active();
    }
}

// Memory for conversations set aside (FP16 KV + checkpoints only; --kv8 is regenerated on GPU on restore,
// so a 100K-token session takes ~4.5-5.5 GB instead of ~8.8 GB).
size_t EngineImpl::stash_budget(const EngineOptions & opt) {
    if (opt.low_mem) return 3ull << 30;
    const uint64_t ram = [NSProcessInfo processInfo].physicalMemory;
    if (ram >= (128ull << 30)) return 32ull << 30;
    if (ram >= (96ull << 30))  return 20ull << 30;
    if (ram >= (64ull << 30))  return 12ull << 30;
    return 6ull << 30;
}

void EngineImpl::stash_drop(SavedSession & s) {
    for (auto & b : s.kvK) drop_buf(b);
    for (auto & b : s.kvV) drop_buf(b);
    for (auto & b : s.dsK) drop_buf(b);
    for (auto & b : s.dsV) drop_buf(b);
}

void EngineImpl::stash_clear() {
    for (auto & s : stash) stash_drop(s);
    stash.clear();
}

void EngineImpl::expire_stash() {
    @autoreleasepool {
        const double now = now_s();
        bool dropped = false;
        for (size_t i = 0; i < stash.size();) {
            const double ttl = stash[i].finishedStop ? stashStopTtlS : stashTtlS;
            const double age = now - stash[i].lastUsed;
            if (ttl > 0 && age >= ttl) {
                if (opt.verbose) fprintf(stderr, "engine: expired stashed session (%zu tokens, %.1f MB, idle %.0fs, %s)\n",
                                         stash[i].seq.size(), stash[i].bytes / (1024.0 * 1024.0), age,
                                         stash[i].finishedStop ? "finish=stop" : "ttl");
                stash_drop(stash[i]);
                stash.erase(stash.begin() + i);
                dropped = true;
            } else {
                ++i;
            }
        }
        // Reclaim idle GPU slots once they exceed their idle TTL (even while other slots are active).
        // Slot 0 keeps its fixed SWA rings / conv state but drops its full-attention KV, DSpark KV, and checkpoints;
        // Slots 1..N-1 free all GPU buffers including their 1.28 GB SWA rings.
        for (int s = 0; s < maxBatchSlots; ++s) {
            if (batchSlots[s].inUse || !batchSlots[s].allocated) continue;
            const bool isAct = (s == activeSlot);
            const bool fin = isAct ? activeFinishedStop : batchSlots[s].finishedStop;
            const double ttl = fin ? stashStopTtlS : stashTtlS;
            const double age = now - batchSlots[s].lastUsed;
            if (ttl <= 0 || batchSlots[s].lastUsed <= 0.0 || age < ttl) continue;
            const size_t nTok = isAct ? seq.size() : batchSlots[s].seq.size();
            const int cap = isAct ? kvCap : batchSlots[s].kvCap;
            if (s == 0) {
                if (nTok == 0 && cap == 0) { batchSlots[0].lastUsed = 0.0; continue; }
                if (opt.verbose) fprintf(stderr, "engine: freed idle GPU slot 0 KV (%zu tokens, idle %.0fs, %s)\n",
                                         nTok, age, fin ? "finish=stop" : "ttl");
                flush(true);
                auto drop_full_kv = [&](std::vector<id<MTLBuffer>> & kK, std::vector<id<MTLBuffer>> & kV,
                                        std::vector<id<MTLBuffer>> & kK8, std::vector<id<MTLBuffer>> & kV8,
                                        std::vector<id<MTLBuffer>> & dK, std::vector<id<MTLBuffer>> & dV,
                                        std::vector<id<MTLBuffer>> & dK8, std::vector<id<MTLBuffer>> & dV8) {
                    for (size_t v = 0; v < visits.size(); ++v) {
                        if (layers[visits[v].layer].swa) continue;
                        if (v < kK.size() && kK[v]) { drop_buf(kK[v]); kK[v] = nil; }
                        if (v < kV.size() && kV[v]) { drop_buf(kV[v]); kV[v] = nil; }
                        if (v < kK8.size() && kK8[v]) { drop_buf(kK8[v]); kK8[v] = nil; }
                        if (v < kV8.size() && kV8[v]) { drop_buf(kV8[v]); kV8[v] = nil; }
                    }
                    for (auto & b : dK) { if (b) { drop_buf(b); b = nil; } }
                    for (auto & b : dV) { if (b) { drop_buf(b); b = nil; } }
                    for (auto & b : dK8) { if (b) { drop_buf(b); b = nil; } }
                    for (auto & b : dV8) { if (b) { drop_buf(b); b = nil; } }
                };
                if (isAct) {
                    reset_active();
                    drop_full_kv(kvK, kvV, kvK8, kvV8, dsK, dsV, dsK8, dsV8);
                    kvCap = 0; kv8Cap = 0;
                } else {
                    Slot & sl = batchSlots[0];
                    sl.seq.clear(); sl.ckpts.clear(); sl.ngLast.clear(); sl.ngLast6.clear();
                    sl.hiWater = 0; sl.lastFullPos = 0; sl.specN = 0; sl.convPending = false;
                    sl.ngIndexed = 0; sl.finishedStop = false; sl.convCur = 0;
                    memset(sl.convSt[0].contents, 0, sl.convSt[0].length);
                    memset(sl.convSt[1].contents, 0, sl.convSt[1].length);
                    for (int i = 0; i < FR_SLOTS; ++i) sl.frnnPos[i] = -1;
                    drop_full_kv(sl.kvK, sl.kvV, sl.kvK8, sl.kvV8, sl.dsK, sl.dsV, sl.dsK8, sl.dsV8);
                    sl.kvCap = 0; sl.kv8Cap = 0;
                }
                batchSlots[0].lastUsed = 0.0;
                dropped = true;
            } else {
                if (opt.verbose) fprintf(stderr, "engine: freed idle GPU slot %d (%zu tokens, idle %.0fs, %s)\n",
                                         s, nTok, age, fin ? "finish=stop" : "ttl");
                free_slot_buffers(s);
            }
        }
        if (dropped) rset_commit();
    }
}

bool EngineImpl::stash_insert(SavedSession && s) {
    expire_stash();
    if (s.bytes > maxStashBytes) {   // does not fit: leave the other stashes alone
        if (opt.verbose) fprintf(stderr, "engine: session not stashed (%zu tokens, %.1f MB is over the limit)\n",
                                 s.seq.size(), s.bytes / (1024.0 * 1024.0));
        stash_drop(s);
        return false;
    }
    // Evict under count or memory budget: prioritize completed (finish=stop) sessions first, then LRU
    size_t totBytes = s.bytes;
    for (const auto & x : stash) totBytes += x.bytes;
    while (!stash.empty() && (stash.size() >= MAX_STASH || totBytes > maxStashBytes)) {
        size_t victim = 0;
        for (size_t i = 0; i < stash.size(); ++i) {
            if (stash[i].finishedStop) { victim = i; break; }
        }
        if (opt.verbose) fprintf(stderr, "engine: evicted stashed session (%zu tokens, %.1f MB, %s)\n",
                                 stash[victim].seq.size(), stash[victim].bytes / (1024.0 * 1024.0),
                                 stash[victim].finishedStop ? "finish=stop" : "lru");
        totBytes -= stash[victim].bytes;
        stash_drop(stash[victim]);
        stash.erase(stash.begin() + victim);
    }
    if (opt.verbose) fprintf(stderr, "engine: stashed session (%zu tokens, %.1f MB%s; %zu in stash)\n",
                             s.seq.size(), s.bytes / (1024.0 * 1024.0),
                             s.finishedStop ? ", finish=stop" : "", stash.size() + 1);
    stash.push_back(std::move(s));
    return true;
}

size_t EngineImpl::active_stash_bytes() const {
    if (seq.empty() || kvCap == 0) return 0;
    size_t bytes = 0;
    for (size_t v = 0; v < visits.size(); ++v) {
        if (layers[visits[v].layer].swa) continue;
        if (kvK[v]) bytes += kvK[v].length + kvV[v].length;
    }
    if (dsOn) {
        for (size_t l = 0; l < dsK.size(); ++l) {
            if (dsK[l]) bytes += dsK[l].length + dsV[l].length;
        }
    }
    for (const auto & c : ckpts) {
        if (c.full) bytes += c.swa.size() + c.conv.size() * 4 + c.logits.size() * 4;
    }
    if (ckpts.empty() || !ckpts.back().full || ckpts.back().pos != (int) seq.size()) {
        size_t nswa = 0;
        for (const auto & vv : visits) nswa += layers[vv.layer].swa ? 1 : 0;
        const size_t w = (size_t) std::min((int) seq.size(), hp.window);
        bytes += nswa * 2 * w * hp.NKV * hp.DH * 2 + visits.size() * (hp.NCONV - 1) * CH * 4;
    }
    return bytes;
}

void EngineImpl::rebuild_kv8(int nPos) {
    if (!opt.kv8 || kvCap <= 0) return;
    const size_t DKV = hp.NKV * hp.DH, rowB = hp.NKV * 2 + DKV;
    const bool grow = kvCap > kv8Cap;
    const int targetCap = grow ? kvCap : kv8Cap;
    kvK8.resize(visits.size());
    kvV8.resize(visits.size());
    wantConcurrent = true;
    bool any = false;
    for (size_t v = 0; v < visits.size(); ++v) {
        if (layers[visits[v].layer].swa) continue;
        if (grow || !kvK8[v]) {
            drop_buf(kvK8[v]); drop_buf(kvV8[v]);
            kvK8[v] = new_buf((size_t) targetCap * rowB, true);
            kvV8[v] = new_buf((size_t) targetCap * rowB, true);
        }
        if (nPos > 0) {
            KV8Args ka{0u, (uint32_t) nPos, 0, 0};
            if (any) par();
            groups("k_kv_q8", ka, {B(kvK[v]), B(kvK8[v])}, hp.NKV, (size_t) nPos, 32);
            par();
            groups("k_kv_q8", ka, {B(kvV[v]), B(kvV8[v])}, hp.NKV, (size_t) nPos, 32);
            any = true;
        }
    }
    if (dsOn) {
        dsK8.resize(dsK.size());
        dsV8.resize(dsK.size());
        for (size_t l = 0; l < dsK.size(); ++l) {
            if (dsSwa[l]) continue;
            if (grow || !dsK8[l]) {
                drop_buf(dsK8[l]); drop_buf(dsV8[l]);
                dsK8[l] = new_buf((size_t) targetCap * rowB, true);
                dsV8[l] = new_buf((size_t) targetCap * rowB, true);
            }
            if (nPos > 0) {
                KV8Args ka{0u, (uint32_t) nPos, 0, 0};
                if (any) par();
                groups("k_kv_q8", ka, {B(dsK[l]), B(dsK8[l])}, hp.NKV, (size_t) nPos, 32);
                par();
                groups("k_kv_q8", ka, {B(dsV[l]), B(dsV8[l])}, hp.NKV, (size_t) nPos, 32);
                any = true;
            }
        }
    }
    if (grow) kv8Cap = targetCap;
    if (any) flush(true);
}

void EngineImpl::upgrade_checkpoint_to_full(int idx) {
    if (idx < 0 || idx >= (int) ckpts.size()) return;
    Checkpoint & c = ckpts[idx];
    if (c.full || !light_valid(c.pos)) return;
    const size_t DKV = hp.NKV * hp.DH, rowB = DKV * 2;
    const int w = std::min(c.pos, hp.window);
    size_t nswa = 0;
    for (const auto & vv : visits) nswa += layers[vv.layer].swa ? 1 : 0;
    c.swa.resize(nswa * 2 * (size_t) w * rowB);
    uint8_t * dst = c.swa.data();
    for (size_t v = 0; v < visits.size(); ++v) {
        if (!layers[visits[v].layer].swa) continue;
        for (id<MTLBuffer> b : {kvK[v], kvV[v]}) {
            const uint8_t * src = (const uint8_t *) b.contents;
            for (int q = c.pos - w; q < c.pos; ++q, dst += rowB) memcpy(dst, src + (size_t) (q & (swaCap - 1)) * rowB, rowB);
        }
    }
    c.full = true;
}

bool EngineImpl::stash_current() {
    if (seq.empty() || kvCap == 0) { reset_active(); return false; }
    // Ensure a full checkpoint exists at the current position so SWA windows can be restored cleanly
    if (ckpts.empty() || !ckpts.back().full || ckpts.back().pos != (int) seq.size()) {
        save_checkpoint(true, false);
    }
    SavedSession s;
    s.seq = std::move(seq);
    s.finishedStop = activeFinishedStop;
    s.lastUsed = now_s();
    // Keep only usable full checkpoints when stashed (light checkpoints can't survive SWA ring reuse):
    // preserve pinned shared-prefix checkpoints, the newest prompt-end checkpoint (for <think>-stripped
    // continuations), one pre-tail full checkpoint (so small tail edits don't fall back to token 0),
    // and the final position checkpoint (for direct continuation).
    int lastFullIdx = -1, lastPromptEndIdx = -1, prevFullIdx = -1;
    for (int i = 0; i < (int) ckpts.size(); ++i) {
        if (!ckpts[i].full) continue;
        lastFullIdx = i;
        if (ckpts[i].promptEnd) lastPromptEndIdx = i;
    }
    const int tailRef = lastPromptEndIdx >= 0 ? lastPromptEndIdx : lastFullIdx;
    for (int i = tailRef - 1; i >= 0; --i) {
        if (ckpts[i].full) { prevFullIdx = i; break; }
    }
    for (int i = 0; i < (int) ckpts.size(); ++i) {
        if (!ckpts[i].full) continue;
        if (i == lastFullIdx || i == lastPromptEndIdx || i == prevFullIdx || ckpts[i].pinned) {
            s.ckpts.push_back(std::move(ckpts[i]));
        }
    }
    ckpts.clear();
    s.kvCap = kvCap;
    s.hiWater = hiWater;
    s.lastFullPos = lastFullPos;
    s.frnnCur = frnnCur;
    memcpy(s.frnnPos, frnnPos, sizeof(frnnPos));
    const size_t nconv = visits.size() * (hp.NCONV - 1) * CH;
    s.conv.resize(nconv);
    memcpy(s.conv.data(), convSt[convCur].contents, nconv * 4);
    if (dsOn && bDsFrnn) {
        s.frnn.resize((size_t) FR_SLOTS * hp.D);
        memcpy(s.frnn.data(), bDsFrnn.contents, s.frnn.size() * 4);
    }
    s.kvK.resize(visits.size());
    s.kvV.resize(visits.size());
    for (size_t v = 0; v < visits.size(); ++v) {
        if (layers[visits[v].layer].swa) continue;
        s.kvK[v] = kvK[v]; s.kvV[v] = kvV[v];
        if (kvK[v]) s.bytes += kvK[v].length + kvV[v].length;
        kvK[v] = nil; kvV[v] = nil;
    }
    if (dsOn) {
        s.dsK = dsK; s.dsV = dsV;
        for (size_t l = 0; l < dsK.size(); ++l) {
            if (dsK[l]) s.bytes += dsK[l].length + dsV[l].length;
            dsK[l] = nil; dsV[l] = nil;
        }
    }
    // Drop per-slot --kv8 copies when stashing so stashes stay compact (FP16 only; rebuilt on restore).
    for (auto & b : kvK8) { if (b) { drop_buf(b); b = nil; } }
    for (auto & b : kvV8) { if (b) { drop_buf(b); b = nil; } }
    for (auto & b : dsK8) { if (b) { drop_buf(b); b = nil; } }
    for (auto & b : dsV8) { if (b) { drop_buf(b); b = nil; } }
    kv8Cap = 0;
    for (const auto & c : s.ckpts) s.bytes += c.swa.size() + c.conv.size() * 4 + c.logits.size() * 4;
    kvCap = 0;
    reset_active();
    return stash_insert(std::move(s));
}

bool EngineImpl::fork_from_slot(const Slot & src, int maxPos, int targetLen, bool needLogits) {
    const double t0 = now_s();
    int best = -1;
    for (int i = (int) src.ckpts.size() - 1; i >= 0; --i) {
        const Checkpoint & c = src.ckpts[i];
        if (!c.full || c.pos > maxPos) continue;
        if (needLogits && (c.pos != maxPos || c.logits.empty())) break;
        best = i;
        break;
    }
    if (best < 0) return false;
    const int pos = src.ckpts[best].pos;
    flush(true);
    for (size_t v = 0; v < visits.size(); ++v) {
        if (layers[visits[v].layer].swa) continue;
        if (v < kvK.size() && kvK[v]) { drop_buf(kvK[v]); kvK[v] = nil; }
        if (v < kvV.size() && kvV[v]) { drop_buf(kvV[v]); kvV[v] = nil; }
        if (v < kvK8.size() && kvK8[v]) { drop_buf(kvK8[v]); kvK8[v] = nil; }
        if (v < kvV8.size() && kvV8[v]) { drop_buf(kvV8[v]); kvV8[v] = nil; }
    }
    if (dsOn) {
        for (size_t l = 0; l < dsK.size(); ++l) {
            if (dsK[l]) { drop_buf(dsK[l]); dsK[l] = nil; }
            if (dsV[l]) { drop_buf(dsV[l]); dsV[l] = nil; }
        }
        for (size_t l = 0; l < dsK8.size(); ++l) {
            if (dsK8[l]) { drop_buf(dsK8[l]); dsK8[l] = nil; }
            if (dsV8[l]) { drop_buf(dsV8[l]); dsV8[l] = nil; }
        }
    }
    kvCap = 0; kv8Cap = 0;
    reset_active();
    ensure_kv(std::max(targetLen, pos), false);

    const size_t DKV = hp.NKV * hp.DH, rowB = DKV * 2, rowB8 = hp.NKV * 2 + DKV;
    const size_t nBytes = (size_t) pos * rowB;
    const size_t nBytes8 = (size_t) pos * rowB8;
    const bool directKv8 = opt.kv8 && src.kv8Cap >= pos;
    struct CopyJob { void * dst; const void * src; size_t n; };
    std::vector<CopyJob> copies;
    copies.reserve(64);
    for (size_t v = 0; v < visits.size(); ++v) {
        if (layers[visits[v].layer].swa) continue;
        if (v < src.kvK.size() && src.kvK[v]) {
            copies.push_back({kvK[v].contents, src.kvK[v].contents, nBytes});
            copies.push_back({kvV[v].contents, src.kvV[v].contents, nBytes});
            if (directKv8 && v < src.kvK8.size() && src.kvK8[v] && v < kvK8.size() && kvK8[v]) {
                copies.push_back({kvK8[v].contents, src.kvK8[v].contents, nBytes8});
                copies.push_back({kvV8[v].contents, src.kvV8[v].contents, nBytes8});
            }
        }
    }
    if (dsOn) {
        for (size_t l = 0; l < dsK.size(); ++l) {
            if (l < src.dsK.size() && src.dsK[l] && dsK[l]) {
                copies.push_back({dsK[l].contents, src.dsK[l].contents, nBytes});
                copies.push_back({dsV[l].contents, src.dsV[l].contents, nBytes});
                if (directKv8 && !dsSwa[l] && l < src.dsK8.size() && src.dsK8[l] && l < dsK8.size() && dsK8[l]) {
                    copies.push_back({dsK8[l].contents, src.dsK8[l].contents, nBytes8});
                    copies.push_back({dsV8[l].contents, src.dsV8[l].contents, nBytes8});
                }
            }
        }
        if (bDsFrnn && src.bDsFrnn) {
            memcpy(bDsFrnn.contents, src.bDsFrnn.contents, (size_t) FR_SLOTS * hp.D * 4);
            for (int i = 0; i < FR_SLOTS; ++i) frnnPos[i] = (src.frnnPos[i] < pos) ? src.frnnPos[i] : -1;
            frnnCur = src.frnnCur;
        }
    }
    if (!copies.empty() && nBytes > 0) {
        auto * cp = copies.data();
        dispatch_apply(copies.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            memcpy(cp[i].dst, cp[i].src, cp[i].n);
        });
    }
    if (opt.kv8 && !directKv8) rebuild_kv8(pos);
    seq.assign(src.seq.begin(), src.seq.begin() + pos);
    ckpts.clear();
    for (int i = 0; i <= best; ++i) {
        if (src.ckpts[i].full) ckpts.push_back(src.ckpts[i]);
    }
    lastFullPos = pos;
    hiWater = pos + (int) swaCap + 1;
    convCur = 0;
    restore_checkpoint(pos, needLogits);
    if (opt.verbose) fprintf(stderr, "engine: forked prefix (%d / %zu tokens) from GPU slot in %.1f ms\n",
                             pos, src.seq.size(), (now_s() - t0) * 1e3);
    return true;
}

bool EngineImpl::fork_from_stash(const SavedSession & s, int maxPos, int targetLen, bool needLogits) {
    const double t0 = now_s();
    int best = -1;
    for (int i = (int) s.ckpts.size() - 1; i >= 0; --i) {
        const Checkpoint & c = s.ckpts[i];
        if (!c.full || c.pos > maxPos) continue;
        if (needLogits && (c.pos != maxPos || c.logits.empty())) break;
        best = i;
        break;
    }
    if (best < 0) return false;
    const int pos = s.ckpts[best].pos;
    // Drop any leftover active full-attn / DSpark FP16 buffers (keep reusable --kv8 buffers in place)
    for (size_t v = 0; v < visits.size(); ++v) {
        if (layers[visits[v].layer].swa) continue;
        drop_buf(kvK[v]); drop_buf(kvV[v]);
        kvK[v] = nil; kvV[v] = nil;
    }
    if (dsOn) {
        for (size_t l = 0; l < dsK.size(); ++l) {
            drop_buf(dsK[l]); drop_buf(dsV[l]); dsK[l] = nil; dsV[l] = nil;
        }
    }
    kvCap = 0;
    reset_active();
    ensure_kv(std::max(targetLen, pos), false);

    const size_t DKV = hp.NKV * hp.DH, rowB = DKV * 2;
    const size_t nBytes = (size_t) pos * rowB;
    std::vector<std::pair<void *, const void *>> copies;
    copies.reserve(32);
    for (size_t v = 0; v < visits.size(); ++v) {
        if (layers[visits[v].layer].swa) continue;
        if (v < s.kvK.size() && s.kvK[v]) {
            copies.push_back({kvK[v].contents, s.kvK[v].contents});
            copies.push_back({kvV[v].contents, s.kvV[v].contents});
        }
    }
    if (dsOn) {
        for (size_t l = 0; l < dsK.size(); ++l) {
            if (l < s.dsK.size() && s.dsK[l] && dsK[l]) {
                copies.push_back({dsK[l].contents, s.dsK[l].contents});
                copies.push_back({dsV[l].contents, s.dsV[l].contents});
            }
        }
        if (bDsFrnn && !s.frnn.empty()) {
            memcpy(bDsFrnn.contents, s.frnn.data(), s.frnn.size() * 4);
            for (int i = 0; i < FR_SLOTS; ++i) frnnPos[i] = (s.frnnPos[i] < pos) ? s.frnnPos[i] : -1;
            frnnCur = s.frnnCur;
        }
    }
    if (!copies.empty() && nBytes > 0) {
        auto * cp = copies.data();
        dispatch_apply(copies.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
            memcpy(cp[i].first, cp[i].second, nBytes);
        });
    }
    rebuild_kv8(pos);
    seq.assign(s.seq.begin(), s.seq.begin() + pos);
    ckpts.clear();
    for (int i = 0; i <= best; ++i) {
        if (s.ckpts[i].full) ckpts.push_back(s.ckpts[i]);
    }
    lastFullPos = pos;
    hiWater = pos + (int) swaCap + 1;
    convCur = 0;
    restore_checkpoint(pos, needLogits);
    if (opt.verbose) fprintf(stderr, "engine: forked prefix (%d / %zu tokens) from stashed session in %.1f ms\n",
                             pos, s.seq.size(), (now_s() - t0) * 1e3);
    return true;
}

void EngineImpl::restore_stash(SavedSession && s, int targetLen) {
    // Drop any leftover active full-attn FP16 buffers (keep reusable --kv8 buffers in place)
    for (size_t v = 0; v < visits.size(); ++v) {
        if (layers[visits[v].layer].swa) continue;
        drop_buf(kvK[v]); drop_buf(kvV[v]);
        kvK[v] = s.kvK[v]; kvV[v] = s.kvV[v];
    }
    if (dsOn) {
        for (size_t l = 0; l < dsK.size(); ++l) {
            drop_buf(dsK[l]); drop_buf(dsV[l]);
            dsK[l] = l < s.dsK.size() ? s.dsK[l] : nil;
            dsV[l] = l < s.dsV.size() ? s.dsV[l] : nil;
        }
        if (bDsFrnn && !s.frnn.empty()) memcpy(bDsFrnn.contents, s.frnn.data(), s.frnn.size() * 4);
        memcpy(frnnPos, s.frnnPos, sizeof(frnnPos));
        frnnCur = s.frnnCur;
    }
    seq = std::move(s.seq);
    ckpts = std::move(s.ckpts);
    kvCap = s.kvCap;
    lastFullPos = s.lastFullPos;
    // SWA rings were used by another session: mark light checkpoints invalid so restore_checkpoint reloads SWA
    hiWater = std::max(s.hiWater, s.lastFullPos + (int) swaCap + 1);
    convCur = 0;
    memcpy(convSt[0].contents, s.conv.data(), s.conv.size() * 4);
    specN = 0;
    convPending = false;
    dsEmaAcc = 1.5f; dsSkipLeft = 0; dsBackoff = 0; dsLastFromModel = false;
    ngLast.clear();
    ngLast6.clear();
    ngIndexed = 0;
    activeFinishedStop = false;
    if (targetLen > kvCap) {
        ensure_kv(targetLen, false);
    } else {
        ensure_kv_scratch(kvCap);
    }
    rebuild_kv8((int) seq.size());
    // Restore the SWA rings immediately from the newest full checkpoint
    restore_checkpoint((int) seq.size(), false);
    if (opt.verbose) fprintf(stderr, "engine: restored stashed session (%zu tokens)\n", seq.size());
}

void EngineImpl::ensure_kv_scratch(int cap) {
    if (cap <= 0) return;
    // Max d_attn chunks per slot: subChunks=1 for nk<2048 (<=64), 2 for nk<8192 (<=128), 4 for nk>=8192 (<=cap/128+1)
    const int needPart = std::max(128, (std::max(cap, hp.window) + 127) / 128 + 2);
    if (needPart > partCap) {
        partCap = needPart;
        partCap1 = (partCap + 31) / 32 + 2;
        const size_t nSlots = (size_t) std::max(1, maxBatchSlots);
        const size_t psz0 = nSlots * (size_t) hp.NH * (size_t) partCap * (hp.DH + 4) * 4;
        const size_t psz1 = nSlots * (size_t) hp.NH * (size_t) partCap1 * (hp.DH + 4) * 4;
        drop_buf(bPart[0]);
        drop_buf(bPart[1]);
        bPart[0] = new_buf(psz0, true);
        bPart[1] = new_buf(psz1, true);
    }
    if (opt.draft > 0) {
        const int needM = std::max(cap / MINI_CHUNK + 1, hp.window / attnC + 4) + 2;
        if (needM > mAttnChunks) {
            mAttnChunks = needM;
            drop_buf(bMAttn);
            bMAttn = new_buf((size_t) hp.NKV * mAttnChunks * attnQ * (hp.DH + 4) * 4, true);
        }
    }
}

void EngineImpl::ensure_kv_slot(Slot & sl, int upto) {
    if (upto <= sl.kvCap) return;
    const int need = upto + 256;
    int cap = std::max(sl.kvCap, 1024);
    while (cap < need) {
        if (cap < 16384) cap *= 2;
        else if (cap < 65536) cap += 8192;
        else cap += 16384;
    }
    const size_t DKV = hp.NKV * hp.DH;
    const size_t rowB8 = hp.NKV * 2 + DKV;
    const bool growKv8 = opt.kv8 && cap > sl.kv8Cap;
    const size_t oldBytes = (size_t) sl.kvCap * DKV * 2;
    const size_t oldBytes8 = (size_t) sl.kvCap * rowB8;
    flush(true);

    // Grow one visit / DSpark layer at a time (alloc -> parallel copy -> drop old -> commit rset) so
    // macOS immediately frees each layer's old buffers before allocating the next (~600 MB peak spike
    // instead of ~7-8 GB at 100K+ context).
    auto grow_pair = [&](__strong id<MTLBuffer> & bK, __strong id<MTLBuffer> & bV, size_t newB, size_t copyB) {
        @autoreleasepool {
            id<MTLBuffer> nK = new_buf(newB, true), nV = new_buf(newB, true);
            id<MTLBuffer> oK = bK, oV = bV;
            if (copyB > 0 && oK && oV) {
                void * d0 = nK.contents, * d1 = nV.contents;
                const void * s0 = oK.contents, * s1 = oV.contents;
                dispatch_apply(2, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
                    memcpy(i ? d1 : d0, i ? s1 : s0, copyB);
                });
            }
            bK = nK; bV = nV;
            if (oK) drop_buf(oK);
            if (oV) drop_buf(oV);
            if (oK || oV) rset_commit();
        }
    };

    if (sl.kvK.size() < visits.size()) { sl.kvK.resize(visits.size(), nil); sl.kvV.resize(visits.size(), nil); }
    if (growKv8) { sl.kvK8.resize(visits.size(), nil); sl.kvV8.resize(visits.size(), nil); }
    for (size_t v = 0; v < visits.size(); ++v) {
        if (layers[visits[v].layer].swa) continue;
        grow_pair(sl.kvK[v], sl.kvV[v], (size_t) cap * DKV * 2, sl.kvCap > 0 ? oldBytes : 0);
        if (growKv8) grow_pair(sl.kvK8[v], sl.kvV8[v], (size_t) cap * rowB8, sl.kvCap > 0 ? oldBytes8 : 0);
    }
    if (dsOn) {
        sl.dsK.resize(dsL.size(), nil); sl.dsV.resize(dsL.size(), nil);
        if (growKv8) { sl.dsK8.resize(dsL.size(), nil); sl.dsV8.resize(dsL.size(), nil); }
        for (size_t l = 0; l < dsL.size(); ++l) {
            grow_pair(sl.dsK[l], sl.dsV[l], (size_t) cap * DKV * 2, sl.kvCap > 0 ? oldBytes : 0);
            if (growKv8 && !dsSwa[l]) grow_pair(sl.dsK8[l], sl.dsV8[l], (size_t) cap * rowB8, sl.kvCap > 0 ? oldBytes8 : 0);
        }
    }
    sl.kvCap = cap;
    if (growKv8) sl.kv8Cap = cap;
    rset_commit();
}

void EngineImpl::ensure_kv(int upto, bool copyKv8) {
    if (upto <= kvCap) return;
    // Grow in powers of 2 up to 16K, then 8K steps up to 64K and 16K steps beyond 64K
    // (avoids doubling 64K -> 128K when a 70K session only needs 80K, saving ~40% KV RAM).
    const int need = upto + 256;   // slack: attention reads whole key tiles
    int cap = std::max(kvCap, 1024);
    while (cap < need) {
        if (cap < 16384) cap *= 2;
        else if (cap < 65536) cap += 8192;
        else cap += 16384;
    }
    const size_t DKV = hp.NKV * hp.DH;
    const size_t rowB8 = hp.NKV * 2 + DKV;
    const bool growKv8 = opt.kv8 && cap > kv8Cap;
    const size_t oldBytes = (size_t) kvCap * DKV * 2;
    const size_t oldBytes8 = (size_t) kvCap * rowB8;
    flush(true);

    auto grow_pair = [&](__strong id<MTLBuffer> & bK, __strong id<MTLBuffer> & bV, size_t newB, size_t copyB) {
        @autoreleasepool {
            id<MTLBuffer> nK = new_buf(newB, true), nV = new_buf(newB, true);
            id<MTLBuffer> oK = bK, oV = bV;
            if (copyB > 0 && oK && oV) {
                void * d0 = nK.contents, * d1 = nV.contents;
                const void * s0 = oK.contents, * s1 = oV.contents;
                dispatch_apply(2, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
                    memcpy(i ? d1 : d0, i ? s1 : s0, copyB);
                });
            }
            bK = nK; bV = nV;
            if (oK) drop_buf(oK);
            if (oV) drop_buf(oV);
            if (oK || oV) rset_commit();
        }
    };

    if (growKv8) { kvK8.resize(visits.size(), nil); kvV8.resize(visits.size(), nil); }
    for (size_t v = 0; v < visits.size(); ++v) {
        if (layers[visits[v].layer].swa) continue;
        grow_pair(kvK[v], kvV[v], (size_t) cap * DKV * 2, kvCap > 0 ? oldBytes : 0);
        if (growKv8) grow_pair(kvK8[v], kvV8[v], (size_t) cap * rowB8, (copyKv8 && kvCap > 0) ? oldBytes8 : 0);
    }
    if (growKv8 && !dsK.empty()) { dsK8.resize(dsK.size(), nil); dsV8.resize(dsK.size(), nil); }
    for (size_t l = 0; l < dsK.size(); ++l) {
        // the draft model's context caches grow with the target's
        grow_pair(dsK[l], dsV[l], (size_t) cap * DKV * 2, kvCap > 0 ? oldBytes : 0);
        if (growKv8 && !dsSwa[l]) grow_pair(dsK8[l], dsV8[l], (size_t) cap * rowB8, (copyKv8 && kvCap > 0) ? oldBytes8 : 0);
    }
    kvCap = cap;
    if (growKv8) kv8Cap = cap;
    rset_commit();
    ensure_kv_scratch(cap);
}

// ----------------------------------------------------------------------------------------------------
// single-token decode: one command buffer, no CPU round trips
void EngineImpl::decode_token(int32_t tok, int pos) {
    const uint32_t D = hp.D, DKV = hp.NKV * hp.DH, FF = hp.FF;
    const uint32_t nbStride = D;
    ensure_kv(pos + 1);
    wantConcurrent = false;   // serial encoder avoids ~780 explicit buffer barriers on dependent single-token chains
    if (profOn) { flush(true); profT = now_s(); }

    auto one = [&](const char * name, auto args, std::initializer_list<B> bufs, size_t nthreads) {
        groups(name, args, bufs, 1, 1, nthreads);
    };
    auto copy = [&](B src, B dst) {
        CountArgs a{D, 1, 0, 0};
        threads("d_copy", a, {src, dst}, D, 1);
    };
    const float qscale = 1.0f / sqrtf((float) D);
    auto mix = [&](B curB, const std::vector<uint32_t> & slots, B queries, int nq, int mode, B normw, uint32_t wStride, B out) {
        DMixArgs a{};
        a.nStates = (uint32_t) slots.size(); a.nq = nq; a.mode = mode; a.nbStride = nbStride;
        a.slot0 = slots.size() > 0 ? slots[0] : 0; a.slot1 = slots.size() > 1 ? slots[1] : 0;
        a.slot2 = slots.size() > 2 ? slots[2] : 0; a.slot3 = slots.size() > 3 ? slots[3] : 0;
        a.outStride = D; a.wStride = wStride; a.eps = hp.eps; a.mixEps = 1e-6f; a.qscale = qscale;
        fc[0] = a.nStates; fc[1] = a.nq; fc[2] = a.mode; fc[3] = 0; fcOn = true;
        one("d_mix", a, {curB, B(bNB), queries, normw, out}, 768);
    };

    DEmbedArgs ea{(uint32_t) tok, hp.eps};
    one("d_embed", ea, {B(bEmb), B(bGlobalSmall, oTokNorm * 4), B(bCur)}, 768);

    std::vector<uint32_t> blocks;
    const uint32_t bankSlot = 4;
    id<MTLBuffer> stIn = convSt[convCur], stOut = convSt[1 - convCur];
    const float invsStatic = 1.0f / sqrtf((float) hp.NCONV + 1.0f), invsDyn = 1.0f / sqrtf(2.0f * hp.NCONV + 1.0f);
    const uint32_t R = hp.gateRank, per = R * 2 * D + 2 * D * R;

    // loop controller chain: x_j (stride xStride in bDMixed) + msgs -> normalized inputs in bDX
    auto ctrl = [&](const LayerW & L, int nj, uint32_t ctrlBase, uint32_t xStride, size_t msgOff, const size_t * normOff) {
        DGateArgs ga{(uint32_t) nj, xStride, D, 1e-6f};
        fc[0] = fc[1] = fc[2] = 0; fc[3] = (uint32_t) nj; fcOn = true;
        one("d_gate_in", ga, {B(bDMixed), B(bDMsg, msgOff), B(bDGate)}, 768);
        DCtrlArgs ca{(uint32_t) nj, R, ctrlBase, per, xStride, D, 0, 0};
        groups("d_ctrl_down", ca, {B(L.loopW), B(bDGate), B(bDG)}, nj * R, 1, 128);
        threads("d_ctrl_apply", ca, {B(L.loopW), B(bDG), B(bDMixed), B(bDMsg, msgOff), B(bDXp)}, D, nj);
        DNormArgs na{(uint32_t) nj, D, D, (uint32_t) normOff[0], (uint32_t) (nj > 1 ? normOff[1] : 0),
                     (uint32_t) (nj > 2 ? normOff[2] : 0), 1, hp.eps};
        fc[0] = fc[1] = fc[2] = 0; fc[3] = (uint32_t) nj; fcOn = true;
        one("d_norm", na, {B(bDXp), B(L.small), B(bDX)}, 768);
    };

    for (size_t v = 0; v < visits.size(); ++v) {
        const int il = visits[v].layer, pass = visits[v].pass;
        const LayerW & L = layers[il];
        const bool looped = L.loop && pass > 0;
        const size_t stOff = v * (hp.NCONV - 1) * CH * 4;

        if (L.loop && il == hp.loopStart) {
            if (pass == 0) {
                copy(B(bCur), B(bPrelude));
            } else {
                copy(B(bNB, (size_t) 2 * nbStride * 4), B(bNB, (size_t) bankSlot * nbStride * 4));
                par();
                copy(B(bCur), B(bBankOut));
                copy(B(bPrelude), B(bCur));
                blocks.assign(1, 0u);
            }
        }
        const bool tapped = dsOn && ds_tap((int) v, 1, B(bCur));
        if (looped) {
            if (tapped) par();
            mix(B(bBankOut), {bankSlot}, B(L.small, L.oMsgQ * 4), 4, 2, B(L.small), 0, B(bDMsg));
        }

        // ---- attention inputs
        uint32_t xStride = 0;
        if (!L.hasAttnResQ) {
            if (tapped || looped) par();
            DNormArgs na{1, D, D, (uint32_t) L.oNormQ, 0, 0, 1, hp.eps};
            fc[0] = fc[1] = fc[2] = 0; fc[3] = 1; fcOn = true;
            one("d_norm", na, {B(bCur), B(L.small), B(bDX)}, 768);
        } else if (!looped) {
            if (tapped) par();
            mix(B(bCur), blocks, B(L.small, L.oAttnResQ * 4), L.swa ? 1 : 3, 1, B(L.small, L.oNormQ * 4), L.swa ? 0 : D, B(bDX));
            xStride = L.swa ? 0 : D;
        } else {
            par();
            mix(B(bCur), blocks, B(L.small, L.oAttnResQ * 4), L.swa ? 1 : 3, 2, B(L.small), 0, B(bDMixed));
            const size_t normOff[3] = {L.oNormQ, L.oNormK, L.oNormV};
            ctrl(L, 3, 0, L.swa ? 0 : D, 0, normOff);
            xStride = D;
        }
        prof("d_pre");

        DProjArgs pa{PW, kCol, vCol, xStride};
        if (L.attnN4) groups("d_proj_n4", pa, {B(L.attnN4), B(bDX), B(bP)}, PW / 4, 1, 32);
        else if (L.attnQ8) groups("d_proj_q8", pa, {B(L.attnQ8), B(bDX), B(bP)}, PW / 2, 1, 32);
        else groups("d_proj", pa, {B(L.attn), B(bDX), B(bP)}, PW / 2, 1, 32);
        prof("d_proj");

        const uint32_t slotMask = L.swa ? swaCap - 1 : 0xffffffffu;
        DPrepArgs pp{};
        pp.slot = (uint32_t) pos & slotMask; pp.qCol = qCol; pp.rCol = rCol; pp.kCol = kCol; pp.vCol = vCol;
        pp.kDynCol = kDynCol; pp.vDynCol = vDynCol; pp.useDyn = L.swa ? 0 : 1;
        pp.qThr = hp.qkClip; pp.rThr = hp.relClip;
        pp.tau = L.swa ? 1.0f : 1.0f + hp.logAlpha * logf(std::max(1.0f, (float) (pos + 1) / hp.logFloor));
        pp.eps = hp.eps; pp.invs = L.swa ? invsStatic : invsDyn; pp.stStride = CH;
        groups("d_attn_prep", pp, {B(bP), B(L.small, L.oQClip * 4), B(L.small, L.oRClip * 4), B(L.small, L.oKConv * 4),
                                    B(L.small, L.oVConv * 4), B(stIn, stOff), B(stOut, stOff), B(bDQ), B(bRc), B(kvK[v]), B(kvV[v])},
               2 * hp.NH + 2 * hp.NKV, 1, 32);

        const uint32_t lo = (L.swa && pos >= hp.window) ? (uint32_t) (pos - (hp.window - 1)) : 0;
        const uint32_t nk = (uint32_t) pos - lo + 1;
        const uint32_t subChunks = nk >= 8192 ? 4u : (nk >= 2048 ? 2u : 1u);
        uint32_t n = (nk + subChunks * 32u - 1) / (subChunks * 32u);
        DAttnArgs aa{(uint32_t) pos, lo, nk, slotMask, (uint32_t) hp.extent, 1.0f / sqrtf((float) hp.DH), n, subChunks};
        if (opt.kv8 && !L.swa) {
            KV8Args ka{(uint32_t) pos, 1, 0, 0};
            groups("k_kv_q8", ka, {B(kvK[v]), B(kvK8[v])}, hp.NKV, 1, 32);
            par();
            groups("k_kv_q8", ka, {B(kvV[v]), B(kvV8[v])}, hp.NKV, 1, 32);
            groups("d_attn8", aa, {B(bDQ), B(bRc), B(L.small, L.oRelBias * 4), B(kvK8[v]), B(kvV8[v]), B(bPart[0])}, n, hp.NKV, 32);
        } else {
            groups("d_attn", aa, {B(bDQ), B(bRc), B(L.small, L.oRelBias * 4), B(kvK[v]), B(kvV[v]), B(bPart[0])}, n, hp.NKV, 32);
        }
        int src = 0;
        while (n > 32) {
            const uint32_t nOut = (n + 31) / 32;
            DMergeArgs ma{n, nOut, 0, sinkCol, gateCol, 0, 0, 0};
            groups("d_attn_merge", ma, {B(bPart[src]), B(bPart[1 - src]), B(bP), B(bDO)}, nOut, hp.NH, 32);
            src = 1 - src;
            n = nOut;
        }
        DMergeArgs ma{n, 1, 1, sinkCol, gateCol, 0, 0, 0};
        groups("d_attn_merge", ma, {B(bPart[src]), B(bPart[1 - src]), B(bP), B(bDO)}, 1, hp.NH, 32);
        const bool blockStart = il % hp.blockSize == 0;
        if (blockStart) {
            // bCur is read-only until d_wo overwrites it: overlap saving bNB[slot] with d_attn_merge
            par();
            const uint32_t slot = (uint32_t) (il / hp.blockSize);
            DNormArgs na{1, D, D, 0, 0, 0, 0, 1e-6f};
            fc[0] = fc[1] = fc[2] = 0; fc[3] = 1; fcOn = true;
            one("d_norm", na, {B(bCur), B(L.small), B(bNB, (size_t) slot * nbStride * 4)}, 768);
            blocks.push_back(slot);
        }
        prof(L.swa ? "d_attn_swa" : "d_attn_full");

        DOutArgs oa{2 * DKV, blockStart ? 0u : 1u, invsStatic, CH};
        if (L.woN4) groups("d_wo_n4", oa, {B(L.woN4), B(bDO), B(L.small, L.oAConv * 4), B(stIn, stOff), B(stOut, stOff), B(bCur)}, D / 4, 1, 32);
        else if (L.woQ8) groups("d_wo_q8", oa, {B(L.woQ8), B(bDO), B(L.small, L.oAConv * 4), B(stIn, stOff), B(stOut, stOff), B(bCur)}, D / 2, 1, 32);
        else groups("d_wo", oa, {B(L.wo), B(bDO), B(L.small, L.oAConv * 4), B(stIn, stOff), B(stOut, stOff), B(bCur)}, D, 1, 32);
        prof("d_wo");

        // ---- MoE feed-forward
        if (!looped) {
            mix(B(bCur), blocks, B(L.small, L.oFfnResQ * 4), 1, 1, B(L.small, L.oFfnNorm * 4), 0, B(bDX));
        } else {
            mix(B(bCur), blocks, B(L.small, L.oFfnResQ * 4), 1, 2, B(L.small), 0, B(bDMixed));
            const size_t normOff[3] = {L.oFfnNorm, 0, 0};
            ctrl(L, 1, 3, 0, (size_t) 3 * D * 4, normOff);
        }
        prof("d_pre");
        {
            id<MTLComputePipelineState> ps;
            // d_route_mv has no args struct: bind buffers from index 0
            raw_barrier();
            ps = pipe("d_route_mv");
            [enc setComputePipelineState:ps];
            [enc setBuffer:L.small offset:L.oGateInp * 4 atIndex:0];
            [enc setBuffer:bDX offset:0 atIndex:1];
            [enc setBuffer:bRLog offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(hp.NEXP, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        DRouteArgs ra{hp.wScale, 1e-20f, 0, 0};
        one("d_route_topk", ra, {B(bRLog), B(L.small, L.oProbsB * 4), B(L.small, L.oScaleGU * 4), B(L.small, L.oScaleDN * 4), B(bDRoute)},
            hp.NEXP);
        prof("d_route");
        DExpArgs xa{hp.situBeta, hp.situLBeta, 0, 0};
        DOutArgs fa{2 * DKV + D, 1, invsStatic, CH};
        if (L.guNV) groups("d_gate_up_nv", xa, {B(L.guNV), B(bDX), B(bScaleTab), B(bDRoute), B(bDA)}, FF, hp.NUSED, 32);
        else if (L.guFmt) groups(native_kernel(true, L.guFmt), xa, {B(L.guP), B(bDX), B(bDRoute), B(bDA)}, FF, hp.NUSED, 32);
        else if (L.guQ8) groups("d_gate_up_q8", xa, {B(L.guQ8), B(bDX), B(bDRoute), B(bDA)}, FF, hp.NUSED, 32);
        else groups("d_gate_up_h", xa, {B(L.guH), B(bDX), B(bDRoute), B(bDA)}, FF, hp.NUSED, 32);
        prof("d_gate_up");
        if (L.dnNV) groups("d_down_nv", fa, {B(L.dnNV), B(bDA), B(bScaleTab), B(bDRoute), B(bDPart)}, D / 2, hp.NUSED, 32);
        else if (L.dnFmt) groups(native_kernel(false, L.dnFmt), fa, {B(L.dnP), B(bDA), B(bDRoute), B(bDPart)}, D / 2, hp.NUSED, 32);
        else if (L.dnQ8) groups("d_down_q8", fa, {B(L.dnQ8), B(bDA), B(bDRoute), B(bDPart)}, D / 2, hp.NUSED, 32);
        else groups("d_down_h", fa, {B(L.dnH), B(bDA), B(bDRoute), B(bDPart)}, D / 2, hp.NUSED, 32);
        threads("d_down_fin", fa, {B(bDPart), B(bDRoute), B(L.small, L.oFConv * 4), B(stIn, stOff), B(stOut, stOff), B(bCur)}, D, 1);
        prof("d_down");
        if (!profOn && commitEvery > 0 && (v + 1) % (size_t) commitEvery == 0 && v + 1 < visits.size()) commit_cb();
    }

    mix(B(bCur), blocks, B(bGlobalSmall, oOutResQ * 4), 1, 1, B(bGlobalSmall, oOutNorm * 4), 0, B(bDX));
    if (dsOn) {
        ds_tap((int) visits.size(), 1, B(bDX));
        ds_inject(1, pos);
        par();   // overlap final ds_mix_norm(frnn) with vocab logits
    }
    DLogitArgs la{(uint32_t) hp.vocab, hp.softcap};
    if (bOutN4) groups("d_logits_n4", la, {B(bOutN4), B(bDX), B(bLogits)}, (hp.vocab + 3) / 4, 1, 32);
    else if (bOutQ8) groups("d_logits_q8", la, {B(bOutQ8), B(bDX), B(bLogits)}, (hp.vocab + 3) / 4, 1, 32);
    else groups("d_logits", la, {B(bOut), B(bDX), B(bLogits)}, (hp.vocab + 1) / 2, 1, 32);
    flush(true);
    prof("d_logits");
    convCur = 1 - convCur;
}

// ----------------------------------------------------------------------------------------------------
// x' = control(x, msg) followed by rmsnorm * w  ->  outH (half) [+ bXff32]
void EngineImpl::control(int N, const LayerW & L, int c, B x, B msg, size_t normOff, B outH, bool wantF32) {
    const size_t D = hp.D, R = hp.gateRank;
    const size_t per = (R * 2 * D + 2 * D * R) * 2;   // bytes per controller
    NormArgs na{(uint32_t) N, 1e-6f};
    groups("k_ctrl_gate_in", na, {x, msg, B(bGateIn)}, N, 1, 288);
    gemm("k_gemm_hh_h", B(bGateIn), B(L.loopW, c * per), B(bG64), N, (uint32_t) R, (uint32_t) (2 * D), (uint32_t) (2 * D), (uint32_t) R);
    GemmArgs ga{(uint32_t) N, (uint32_t) (2 * D), (uint32_t) R, (uint32_t) R, (uint32_t) (2 * D), 0, 0, 0};
    groups("k_gemm_hh_h_128", ga, {B(bG64), B(L.loopW, c * per + R * 2 * D * 2), B(bGF)}, (2 * D + 127) / 128, (N + 63) / 64, 128);
    CtrlArgs ca{(uint32_t) N, hp.eps, wantF32 ? 1u : 0u, 0};
    groups("k_ctrl_apply_norm", ca, {x, msg, B(bGF), B(L.small, normOff * 4), outH, B(bXff32)}, N, 1, 288);
}

// Same as control(), fusing the final RMSNorm directly into 1-pass Hadamard-INT8 (192 threads = 6 SG x 3 blocks)
void EngineImpl::control_i8(int N, const LayerW & L, int c, B x, B msg, size_t normOff, B dstQ, B dstS, bool wantF32) {
    const size_t D = hp.D, R = hp.gateRank;
    const size_t per = (R * 2 * D + 2 * D * R) * 2;
    NormArgs na{(uint32_t) N, 1e-6f};
    groups("k_ctrl_gate_in", na, {x, msg, B(bGateIn)}, N, 1, 288);
    gemm("k_gemm_hh_h", B(bGateIn), B(L.loopW, c * per), B(bG64), N, (uint32_t) R, (uint32_t) (2 * D), (uint32_t) (2 * D), (uint32_t) R);
    GemmArgs ga{(uint32_t) N, (uint32_t) (2 * D), (uint32_t) R, (uint32_t) R, (uint32_t) (2 * D), 0, 0, 0};
    groups("k_gemm_hh_h_128", ga, {B(bG64), B(L.loopW, c * per + R * 2 * D * 2), B(bGF)}, (2 * D + 127) / 128, (N + 63) / 64, 128);
    CtrlArgs ca{(uint32_t) N, hp.eps, wantF32 ? 1u : 0u, 0};
    groups("k_ctrl_apply_norm_i8", ca, {x, msg, B(bGF), B(L.small, normOff * 4), dstQ, dstS, B(bXff32)}, N, 1, 192);
}

// Batched 3-controller attention chain (j=0,1,2) fused directly into bXinI8/bXinSc: shares x read on SWA
// layers and overlaps all 3 GEMMs & apply_norm_i8 dispatches.
void EngineImpl::control_attn3_i8(int N, const LayerW & L, B x, uint32_t xStride, B msgs, size_t nbStride, const size_t normOff[3]) {
    if (ctrlSlices < 3) {
        for (int j = 0; j < 3; ++j) {
            control_i8(N, L, j, B(x.buf, x.off + (size_t) j * xStride * 2), B(msgs.buf, msgs.off + (size_t) j * nbStride * 2),
                       normOff[j], B(bXinI8, (size_t) j * nbStride), B(bXinSc, (size_t) j * NB_ * 4), false);
        }
        return;
    }
    const size_t D = hp.D, R = hp.gateRank;
    const size_t per = (R * 2 * D + 2 * D * R) * 2;
    const size_t gateStrideEl = (size_t) NB_ * 2 * D;
    const size_t g64StrideB = (size_t) NB_ * R * 2;
    const size_t gfStrideB = (size_t) NB_ * 2 * D * 2;
    CtrlGate3Args g3{(uint32_t) N, xStride, (uint32_t) nbStride, (uint32_t) gateStrideEl, 1e-6f, 0, 0, 0};
    groups("k_ctrl_gate_in_3", g3, {x, msgs, B(bGateIn)}, N, 1, 288);
    for (int j = 0; j < 3; ++j) {
        if (j > 0) par();
        gemm("k_gemm_hh_h", B(bGateIn, (size_t) j * gateStrideEl * 2), B(L.loopW, (size_t) j * per),
             B(bG64, (size_t) j * g64StrideB), N, (uint32_t) R, (uint32_t) (2 * D), (uint32_t) (2 * D), (uint32_t) R);
    }
    GemmArgs ga{(uint32_t) N, (uint32_t) (2 * D), (uint32_t) R, (uint32_t) R, (uint32_t) (2 * D), 0, 0, 0};
    for (int j = 0; j < 3; ++j) {
        if (j > 0) par();
        groups("k_gemm_hh_h_128", ga, {B(bG64, (size_t) j * g64StrideB), B(L.loopW, (size_t) j * per + R * 2 * D * 2),
               B(bGF, (size_t) j * gfStrideB)}, (2 * D + 127) / 128, (N + 63) / 64, 128);
    }
    CtrlArgs ca{(uint32_t) N, hp.eps, 0u, 0};
    for (int j = 0; j < 3; ++j) {
        if (j > 0) par();
        groups("k_ctrl_apply_norm_i8", ca, {B(x.buf, x.off + (size_t) j * xStride * 2), B(msgs.buf, msgs.off + (size_t) j * nbStride * 2),
               B(bGF, (size_t) j * gfStrideB), B(L.small, normOff[j] * 4),
               B(bXinI8, (size_t) j * nbStride), B(bXinSc, (size_t) j * NB_ * 4), B(bXff32)}, N, 1, 192);
    }
}

// MoE feed-forward: bXin[0] (half) / bXinI8 (int8) / bXff32 (f32) -> bY.
// Large batches (N >= 768 with kept copies, else i8MinN): 1-pass SIMD Hadamard-INT8 expansion into 1 GB scratch (overlapped with routing/GEMM)
// feeding Metal 4.1 INT8 Neural Accelerator k_gemm_moe_i8 (~120 TOPS).
// Small batches / --precise: fused on-the-fly FP16 k_gemm_moe_q_* (zero scratch overhead).
void EngineImpl::moe(int N, const LayerW & L, bool haveXinI8) {
    const size_t D = hp.D, FF = hp.FF;
    const int U = hp.NUSED, NE = hp.NEXP;
    const uint32_t R = (uint32_t) (N * U);
    const bool i8 = useMoeI8 && (L.guI8 ? (N >= 768) : (N >= i8MinN));

    id<MTLBuffer> guW = L.guNV ? L.guNV : (L.guP ? L.guP : (L.guQ8 ? L.guQ8 : L.guH));
    id<MTLBuffer> dnW = L.dnNV ? L.dnNV : (L.dnP ? L.dnP : (L.dnQ8 ? L.dnQ8 : L.dnH));

    if (i8 && !haveXinI8) {
        HadQArgs ha{(uint32_t) N, (uint32_t) D, (uint32_t) D, 0};
        groups("k_had1_quant_h", ha, {B(bXin), B(bXinI8), B(bXinSc)}, (size_t) N, 1, 192);
        par();
    }
    {
        GemmArgs ga{(uint32_t) N, (uint32_t) NE, (uint32_t) D, (uint32_t) D, (uint32_t) NE, 0, 0, 0};
        groups("k_gemm_ff_f", ga, {B(bXff32), B(L.small, L.oGateInp * 4), B(bRLog)}, (NE + 127) / 128, (N + 63) / 64, 128);
    }
    RouteArgs ra{(uint32_t) N, hp.wScale, 1e-20f, 0};
    groups("k_route", ra, {B(bRLog), B(L.small, L.oProbsB * 4), B(bIds), B(bRW)}, (size_t) N, 1, 32);
    prof("route");

    // 100% GPU routing sort + tile / indirect-dispatch builder (zero CPU round trips)
    const uint32_t nChunks = std::min<uint32_t>(64u, (R + 255u) / 256u);
    const uint32_t chunkSz = (R + nChunks - 1) / nChunks;
    const uint32_t mTilesGU = i8 ? (uint32_t) ((2 * FF + 127) / 128) : (uint32_t) (FF / 64);
    const uint32_t mTilesDN = (uint32_t) (D / 128);
    MoeSortArgs sa{R, nChunks, chunkSz, mTilesGU, mTilesDN, 0, 0, 0};
    groups("k_moe_hist", sa, {B(bIds), B(bChunkHist)}, nChunks, 1, NE);
    groups("k_moe_scan", sa, {B(bChunkHist), B(bTiles), B(bActiveExps), B(bIndirect)}, 1, 1, NE);
    groups("k_moe_scatter", sa, {B(bIds), B(bChunkHist), B(L.small, L.oScaleGU * 4), B(L.small, L.oScaleDN * 4),
                                 B(bPairTok), B(bRowOfPair), B(bRowScale), B(bRW)}, nChunks, 1, NE);
    prof("moe_sort_gpu");

    RowsArgs rows{R, (uint32_t) N, hp.situBeta, hp.situLBeta};

    if (i8) {
        threads("k_gather_i8", rows, {B(bXinI8), B(bXinSc), B(bPairTok), B(bXgQ), B(bXgSc)}, D / 16, R);
        prof("moe_gather");

        id<MTLBuffer> guQ = L.guI8 ? L.guI8 : bXguI8;
        id<MTLBuffer> guSc = L.guI8 ? L.guSc : bXguSc;
        id<MTLBuffer> dnQ = L.dnI8 ? L.dnI8 : bXdnI8;
        id<MTLBuffer> dnSc = L.dnI8 ? L.dnSc : bXdnSc;

        if (!L.dnI8) {
            // Expand dnW in parallel with k_gemm_moe_i8(gu) (independent buffers!)
            XHadArgs xdn{(uint32_t) D, (uint32_t) FF, 0, 1u};
            fc[0] = fc[1] = fc[3] = 0; fc[2] = L.dnMF; fcOn = true;
            groups("k_xhad1", xdn, {B(dnW), B(bActiveExps), B(bXdnI8), B(bXdnSc)}, D, (size_t) NE, 96);
            par();
        }
        MoeArgs m1{(uint32_t) (2 * FF), (uint32_t) D, 0, 0};
        groups_indirect("k_gemm_moe_i8", m1, {B(bXgQ), B(bXgSc), B(guQ), B(guSc), B(bH), B(bTiles)}, bIndirect, 0, 128);
        prof("moe_gemm_gu");

        groups("k_act_i8_1", rows, {B(bH), B(bRowScale), B(bAQ), B(bASc)}, R, 1, 96);
        prof("moe_act");

        MoeArgs m2{(uint32_t) D, (uint32_t) FF, 0, 0};
        groups_indirect("k_gemm_moe_i8", m2, {B(bAQ), B(bASc), B(dnQ), B(dnSc), B(bOe), B(bTiles)}, bIndirect, 12, 128);
        prof("moe_gemm_dn");
    } else {
        threads("k_gather", rows, {B(bXin), B(bPairTok), B(bXg)}, D / 4, R);
        prof("moe_gather");

        MoeQArgs qgu{(uint32_t) (2 * FF), (uint32_t) D, hp.situBeta, hp.situLBeta};
        fc[0] = fc[1] = fc[3] = 0; fc[2] = L.guMF; fcOn = true;
        groups_indirect("k_gemm_moe_q_gu", qgu,
                        {B(bXg), B(guW), B(L.small, L.oScaleGU * 4), B(bA), B(bTiles)}, bIndirect, 0, 128);
        prof("moe_gemm_gu");

        MoeQArgs qdn{(uint32_t) D, (uint32_t) FF, 0.0f, 0.0f};
        fc[0] = fc[1] = fc[3] = 0; fc[2] = L.dnMF; fcOn = true;
        groups_indirect("k_gemm_moe_q_dn", qdn,
                        {B(bA), B(dnW), B(bOe), B(bTiles)}, bIndirect, 12, 128);
        prof("moe_gemm_dn");
    }

    groups("k_combine_bf", rows, {B(bOe), B(bRowOfPair), B(bRW), B(bY)}, (size_t) N, 1, 288);
    prof("moe_combine");
}

// MoE feed-forward of a multi-token pass: every (token, selected expert) pair runs through the generation
// kernels, which read the packed experts in place.  bXff32 (f32) -> bY
void EngineImpl::moe_mini(int N, const LayerW & L) {
    const uint32_t D = hp.D, NE = hp.NEXP, NP = (uint32_t) (N * hp.NUSED);
    mmv("m_mv_f_f", N, B(L.small, L.oGateInp * 4), NE, D, B(bXff32), D, B(bRLog), NE);
    DRouteArgs ra{hp.wScale, 1e-20f, 0, 0};
    groups("d_route_topk", ra, {B(bRLog), B(L.small, L.oProbsB * 4), B(L.small, L.oScaleGU * 4), B(L.small, L.oScaleDN * 4), B(bMRoute)},
           N, 1, hp.NEXP);
    // group the (token, expert) pairs by expert, then indirect-dispatch only over active distinct experts
    struct { uint32_t nPairs, pad0, pad1, pad2; } ga{NP, 0, 0, 0};
    groups("m_group", ga, {B(bMRoute), B(bMGroup), B(bMIndirect)}, 1, 1, 64);
    DExpArgs xa{hp.situBeta, hp.situLBeta, D, 0};
    auto gname = [&](bool gateUp, id<MTLBuffer> NV, uint32_t fmt, id<MTLBuffer> Q8) {
        std::string k = native_kernel(gateUp, fmt) ? native_kernel(gateUp, fmt) : (gateUp ? "d_gate_up_h" : "d_down_h");
        if (NV) k = gateUp ? "d_gate_up_nv" : "d_down_nv";
        else if (!fmt && Q8) k = gateUp ? "d_gate_up_q8" : "d_down_q8";
        k[0] = 'g';   // d_gate_up_x -> g_gate_up_x
        return k;
    };
    id<MTLBuffer> guW = L.guNV ? L.guNV : (L.guFmt ? L.guP : (L.guQ8 ? L.guQ8 : L.guH));
    id<MTLBuffer> dnW = L.dnNV ? L.dnNV : (L.dnFmt ? L.dnP : (L.dnQ8 ? L.dnQ8 : L.dnH));
    groups_indirect(gname(true, L.guNV, L.guFmt, L.guQ8).c_str(), xa, {B(guW), B(bXff32), B(bMRoute), B(bMGroup), B(bMA)}, bMIndirect, 0, 32);
    groups_indirect(gname(false, L.dnNV, L.dnFmt, L.dnQ8).c_str(), xa, {B(dnW), B(bMA), B(bMGroup), B(bMPart)}, bMIndirect, 12, 32);
    CountArgs ca{(uint32_t) N, 1, 0, 0};
    threads("k_combine_mini", ca, {B(bMPart), B(bMRoute), B(bY)}, D, N);
    prof("moe_mini");
}

// mat-vec with one right-hand side per token of the pass
void EngineImpl::mmv(const char * kern, int N, B W, uint32_t rows, uint32_t K, B x, uint32_t ldx, B y, uint32_t ldy, float cap) {
    MMvArgs a{K, ldx, ldy, cap};
    fc[0] = fc[1] = fc[2] = 0; fc[3] = (uint32_t) N; fcOn = true;
    groups(kern, a, {W, x, y}, rows / 2, 1, 32);
}

void EngineImpl::mmv_n4(int N, B W, uint32_t row0, uint32_t rows, uint32_t K, B x, uint32_t ldx, B y, uint32_t ldy) {
    MMvN4Args a{K, ldx, ldy, row0};
    fc[0] = fc[1] = fc[2] = 0; fc[3] = (uint32_t) N; fcOn = true;
    groups("m_mv_n4_h", a, {W, x, y}, rows / 2, 1, 32);
}

// Multi-token generation pass: N tokens (the one being appended plus drafts) at positions pos0.., logits of
// every row in bLogitsM.  Same computation as forward_batch, built for a low fixed cost at small N: wide
// per-token kernels, multi-right-hand-side mat-vecs on the generation weights instead of GEMMs, one cache
// read for all tokens, and the generation kernels for the experts.  The conv state is left to settle().
void EngineImpl::forward_mini(const int32_t * toks, int N, int pos0) {
    const uint32_t D = hp.D, DQ = hp.NH * hp.DH, DKV = hp.NKV * hp.DH;
    const size_t nbStride = (size_t) NB_ * D;
    ensure_kv(pos0 + N);
    wantConcurrent = true;
    memcpy(bTok.contents, toks, (size_t) N * 4);
    if (profOn) { flush(true); profT = now_s(); }

    const size_t TG = 768;
    EmbedArgs ea{(uint32_t) N, hp.eps};
    groups("m_embed", ea, {B(bTok), B(bEmb), B(bGlobalSmall, oTokNorm * 4), B(bCur)}, N, 1, TG);

    std::vector<uint32_t> blocks;
    const uint32_t bankSlot = 4;
    id<MTLBuffer> stIn = convSt[convCur];
    const float invsStatic = 1.0f / sqrtf((float) hp.NCONV + 1.0f), invsDyn = 1.0f / sqrtf(2.0f * hp.NCONV + 1.0f);
    const float qscale = 1.0f / sqrtf((float) D);
    const uint32_t R = (uint32_t) hp.gateRank, perEl = R * 2 * D + 2 * D * R;
    const uint32_t rbq = D + D / 16;   // bytes of an 8-bit row with K = D
    const uint32_t convVar = (uint32_t) (visits.size() * (hp.NCONV - 1) * CH);

    const size_t miniStride = (size_t) MINI_MAX * D;
    auto copy = [&](B src, B dst) {
        CountArgs a{(uint32_t) (N * D), 1, 0, 0};
        threads("d_copy", a, {src, dst}, (size_t) N * D, 1);
    };
    auto mix = [&](B curB, const std::vector<uint32_t> & slots, B queries, int nq, int mode, B normw, uint32_t wStride,
                   B outH, B outF, bool wantF32, uint32_t outStride = 0) {
        MixArgs a{};
        a.N = N; a.nStates = (uint32_t) slots.size(); a.nq = nq; a.mode = mode;
        a.slot0 = slots.size() > 0 ? slots[0] : 0; a.slot1 = slots.size() > 1 ? slots[1] : 0;
        a.slot2 = slots.size() > 2 ? slots[2] : 0; a.slot3 = slots.size() > 3 ? slots[3] : 0;
        a.nbStride = (uint32_t) miniStride; a.outStride = outStride ? outStride : (uint32_t) nbStride; a.wantF32 = wantF32;
        a.eps = hp.eps; a.mixEps = 1e-6f; a.qscale = qscale; a.wStride = wStride;
        groups("m_mix_norm", a, {curB, B(bNB), queries, normw, outH, outF}, N, 1, TG);
    };
    // High-occupancy batched loop controllers: 4 dispatches for all nj controllers (replaces 4 * nj dispatches
    // and the 93.75%-idle m_mv_h_f kernel) while saturating all GPU cores even at N=2, nj=1.
    auto ctrl_nj = [&](const LayerW & L, uint32_t nj, uint32_t ctrlBase, B x, uint32_t xStride, B msg, uint32_t msgStride,
                       uint32_t wOff0, uint32_t wOff1, uint32_t wOff2, B outH, uint32_t outStride, bool wantF32) {
        MCtrlArgs a{(uint32_t) N, nj, R, ctrlBase, perEl, xStride, msgStride, outStride,
                    wOff0, wOff1, wOff2, wantF32 ? 1u : 0u, 1e-6f, 0, 0, 0};
        groups("m_ctrl_gate_in_nj", a, {x, msg, B(bGateIn)}, N, nj, TG);
        fc[0] = fc[1] = fc[2] = 0; fc[3] = (uint32_t) N; fcOn = true;
        groups("m_ctrl_down", a, {B(L.loopW), B(bGateIn), B(bG64)}, nj * R, 1, 128);
        threads("m_ctrl_apply_nj", a, {B(L.loopW), B(bG64), x, msg, B(bGF)}, D, (size_t) N * nj);
        a.eps = hp.eps;
        groups("m_ctrl_norm_nj", a, {B(bGF), B(L.small), outH, B(bXff32)}, N, nj, TG);
    };

    for (size_t v = 0; v < visits.size(); ++v) {
        const int il = visits[v].layer, pass = visits[v].pass;
        const LayerW & L = layers[il];
        const bool looped = L.loop && pass > 0;
        const size_t stOff = v * (hp.NCONV - 1) * CH * 4;
        // conv state after every prefix of the pass (see settle())
        auto conv_state = [&](ConvArgs cv, B X, size_t C) {
            cv.mode = convVar;
            id<MTLComputePipelineState> ps;
            enc_setup("k_conv_state_var", cv, {X, B(stIn, stOff), B(bConvVar, stOff)}, &ps);
            [enc dispatchThreads:MTLSizeMake(C, hp.NCONV - 1, N) threadsPerThreadgroup:MTLSizeMake(std::min<size_t>(ps.threadExecutionWidth, C), 1, 1)];
        };

        if (L.loop && il == hp.loopStart) {
            if (pass == 0) {
                copy(B(bCur), B(bPrelude));
            } else {
                copy(B(bNB, 2 * miniStride * 4), B(bNB, bankSlot * miniStride * 4));
                par();
                copy(B(bCur), B(bBankOut));
                copy(B(bPrelude), B(bCur));
                blocks.assign(1, 0u);
            }
        }
        const bool tapped = dsOn && ds_tap((int) v, N, B(bCur));
        if (looped) {
            if (tapped) par();
            mix(B(bBankOut), {bankSlot}, B(L.small, L.oMsgQ * 4), 4, 2, B(L.small), 0, B(bXin), B(bMsgs), false, (uint32_t) miniStride);
        }

        // ---- attention inputs
        bool sameInputs = true;
        if (!L.hasAttnResQ) {
            if (tapped || looped) par();
            mix(B(bCur), {}, B(L.small), 1, 0, B(L.small, L.oNormQ * 4), 0, B(bXin), B(bXff32), false);
        } else if (!looped) {
            if (tapped) par();
            mix(B(bCur), blocks, B(L.small, L.oAttnResQ * 4), L.swa ? 1 : 3, 1, B(L.small, L.oNormQ * 4), L.swa ? 0 : D,
                B(bXin), B(bXff32), false);
            sameInputs = L.swa;
        } else {
            par();
            mix(B(bCur), blocks, B(L.small, L.oAttnResQ * 4), L.swa ? 1 : 3, 2, B(L.small), 0, B(bXin), B(bMixed), false, (uint32_t) miniStride);
            ctrl_nj(L, 3, 0, B(bMixed), L.swa ? 0u : (uint32_t) miniStride, B(bMsgs), (uint32_t) miniStride,
                    (uint32_t) L.oNormQ, (uint32_t) L.oNormK, (uint32_t) L.oNormV, B(bXin), (uint32_t) nbStride, false);
            sameInputs = false;
        }
        prof("m_pre");

        // ---- projections (4-bit F_N4L with --fast, flat Q8 default, FP16 with --precise; 3-way parallel when !sameInputs)
        if (L.attnN4) {
            if (sameInputs) {
                mmv_n4(N, B(L.attnN4), 0, PW, D, B(bXin), D, B(bP), PW);
            } else {
                const uint32_t dyn = L.swa ? 0 : hp.NKV * hp.NCONV;
                mmv_n4(N, B(L.attnN4), 0, kCol, D, B(bXin), D, B(bP), PW);
                par();
                mmv_n4(N, B(L.attnN4), kCol, DKV + dyn, D, B(bXin, nbStride * 2), D, B(bP, kCol * 4), PW);
                par();
                mmv_n4(N, B(L.attnN4), vCol, DKV + dyn, D, B(bXin, 2 * nbStride * 2), D, B(bP, vCol * 4), PW);
            }
        } else {
            const bool q8 = L.attnQ8 != nil;
            const char * kern = q8 ? "m_mv_q8_h" : "m_mv_h_h";
            id<MTLBuffer> W = q8 ? L.attnQ8 : L.attn;
            const size_t rowB = q8 ? rbq : (size_t) D * 2;
            if (sameInputs) {
                mmv(kern, N, B(W), PW, D, B(bXin), D, B(bP), PW);
            } else {
                const uint32_t dyn = L.swa ? 0 : hp.NKV * hp.NCONV;
                mmv(kern, N, B(W), kCol, D, B(bXin), D, B(bP), PW);
                par();
                mmv(kern, N, B(W, (size_t) kCol * rowB), DKV + dyn, D, B(bXin, nbStride * 2), D, B(bP, kCol * 4), PW);
                par();
                mmv(kern, N, B(W, (size_t) vCol * rowB), DKV + dyn, D, B(bXin, 2 * nbStride * 2), D, B(bP, vCol * 4), PW);
            }
        }
        prof("m_proj");

        // ---- Q / R / K / V post-processing, caches, conv state (5-way parallel)
        PrepQArgs pq{(uint32_t) N, (uint32_t) pos0, PW, qCol, rCol, hp.qkClip, hp.relClip, hp.logAlpha, hp.logFloor, L.swa ? 0u : 1u,
                     1.0f / sqrtf((float) hp.DH), 0, 0, 0, 0, 0};
        groups("m_prep_q", pq, {B(bP), B(L.small, L.oQClip * 4), B(L.small, L.oRClip * 4), B(bQh), B(bRc)}, hp.NH, N, 32);
        const uint32_t slotMask = L.swa ? swaCap - 1 : 0xffffffffu;
        PrepKVArgs pk{};
        pk.N = N; pk.pos0 = pos0; pk.PW = PW; pk.col = kCol; pk.dynCol = kDynCol; pk.useDyn = L.swa ? 0 : 1; pk.goff = 0; pk.isV = 0;
        pk.thr = hp.qkClip; pk.eps = hp.eps; pk.invs = L.swa ? invsStatic : invsDyn; pk.slotMask = slotMask; pk.stStride = CH;
        par();
        groups("m_prep_kv", pk, {B(bP), B(L.small, L.oKConv * 4), B(stIn, stOff), B(kvK[v])}, hp.NKV, N, 32);
        PrepKVArgs pv = pk;
        pv.col = vCol; pv.dynCol = vDynCol; pv.goff = DKV; pv.isV = 1;
        par();
        groups("m_prep_kv", pv, {B(bP), B(L.small, L.oVConv * 4), B(stIn, stOff), B(kvV[v])}, hp.NKV, N, 32);
        ConvArgs cs{(uint32_t) N, DKV, 0, 0, 0, PW, kCol, CH};
        par();
        conv_state(cs, B(bP), DKV);
        cs.goff = DKV; cs.xcol = vCol;
        par();
        conv_state(cs, B(bP), DKV);
        if (opt.kv8 && !L.swa) {
            KV8Args ka{(uint32_t) pos0, (uint32_t) N, 0, 0};
            groups("k_kv_q8", ka, {B(kvK[v]), B(kvK8[v])}, hp.NKV, N, 32);
            par();
            groups("k_kv_q8", ka, {B(kvV[v]), B(kvV8[v])}, hp.NKV, N, 32);
        }
        prof("m_prep");

        // ---- attention: one cache read for all tokens (8-bit cache when --kv8 on full-attention layers)
        {
            MAttnArgs ma{(uint32_t) N, (uint32_t) pos0, 0, 0, (uint32_t) hp.extent, PW, sinkCol, gateCol, 0, slotMask, 0, 0, 0, 0, 0, 0};
            if (L.swa) {
                const uint32_t lo0 = pos0 >= hp.window ? (uint32_t) (pos0 - (hp.window - 1)) : 0;
                ma.window = (uint32_t) hp.window;
                ma.base0 = (lo0 / attnC) * attnC;
                ma.chunkKeys = 512u;
            } else {
                ma.chunkKeys = MINI_CHUNK;
            }
            ma.nChunks = ((uint32_t) (pos0 + N) - ma.base0 + ma.chunkKeys - 1) / ma.chunkKeys;
            if (opt.kv8 && !L.swa) {
                groups("m_attn_chunk8", ma, {B(bQh), B(kvK8[v]), B(kvV8[v]), B(bRc), B(L.small, L.oRelBias * 4), B(bMAttn)}, ma.nChunks, hp.NKV, 256);
            } else {
                groups("m_attn_chunk", ma, {B(bQh), B(kvK[v]), B(kvV[v]), B(bRc), B(L.small, L.oRelBias * 4), B(bMAttn)}, ma.nChunks, hp.NKV, 256);
            }
            groups("m_attn_merge", ma, {B(bMAttn), B(bP), B(bO)}, hp.NH, N, 32);
        }
        prof(L.swa ? "m_attn_swa" : "m_attn_full");
        if (L.woN4) mmv_n4(N, B(L.woN4), 0, D, DQ, B(bO), DQ, B(bAO), D);
        else if (L.woQ8) mmv("m_mv_q8_h", N, B(L.woQ8), D, DQ, B(bO), DQ, B(bAO), D);
        else mmv("m_mv_h_h", N, B(L.wo), D, DQ, B(bO), DQ, B(bAO), D);

        const bool blockStart = il % hp.blockSize == 0;
        if (blockStart) {
            par();   // bCur is read-only until k_conv_residual overwrites it
            const uint32_t slot = (uint32_t) (il / hp.blockSize);
            NormArgs na{(uint32_t) N, 1e-6f};
            groups("m_norm_store", na, {B(bCur), B(bNB, slot * miniStride * 4)}, N, 1, TG);
            blocks.push_back(slot);
        }
        ConvArgs ca{(uint32_t) N, D, 2 * DKV, blockStart ? 0u : 1u, invsStatic, D, 0, CH};
        threads("k_conv_residual", ca, {B(bAO), B(L.small, L.oAConv * 4), B(stIn, stOff), B(bCur)}, D / 4, (N + 7) / 8);
        par();
        conv_state(ca, B(bAO), D);
        prof("m_wo");

        // ---- MoE feed-forward
        if (!looped) {
            mix(B(bCur), blocks, B(L.small, L.oFfnResQ * 4), 1, 1, B(L.small, L.oFfnNorm * 4), 0, B(bXin), B(bXff32), true);
        } else {
            mix(B(bCur), blocks, B(L.small, L.oFfnResQ * 4), 1, 2, B(L.small), 0, B(bXin), B(bMixed), false, (uint32_t) miniStride);
            ctrl_nj(L, 1, 3, B(bMixed), 0, B(bMsgs, 3 * miniStride * 4), (uint32_t) miniStride,
                    (uint32_t) L.oFfnNorm, 0, 0, B(bXin), (uint32_t) nbStride, true);
        }
        prof("m_pre");
        moe_mini(N, L);
        ConvArgs cf{(uint32_t) N, D, 2 * DKV + D, 1, invsStatic, D, 0, CH};
        threads("k_conv_residual", cf, {B(bY), B(L.small, L.oFConv * 4), B(stIn, stOff), B(bCur)}, D / 4, (N + 7) / 8);
        par();
        conv_state(cf, B(bY), D);
        prof("m_post");
        if (!profOn && commitEvery > 0 && (v + 1) % (size_t) commitEvery == 0 && v + 1 < visits.size()) commit_cb();
    }

    mix(B(bCur), blocks, B(bGlobalSmall, oOutResQ * 4), 1, 1, B(bGlobalSmall, oOutNorm * 4), 0, B(bXin), B(bXff32), dsOn);
    if (dsOn) {
        ds_tap((int) visits.size(), N, B(bXff32));
        ds_inject(N, pos0);
        par();   // overlap final ds_mix_norm(frnn) with vocab logits
    }
    if (bOutN4) mm4_tile(N, B(bOutN4), (uint32_t) hp.vocab, D, B(bXin), D, B(bLogitsM), (uint32_t) hp.vocabPadded, hp.softcap);
    else if (bOutQ8) mm8_tile(N, B(bOutQ8), (uint32_t) hp.vocab, D, B(bXin), D, B(bLogitsM), (uint32_t) hp.vocabPadded, hp.softcap);
    else mmv("m_mv_h_h", N, B(bOut), (uint32_t) hp.vocab, D, B(bXin), D, B(bLogitsM), (uint32_t) hp.vocabPadded, hp.softcap);
    flush(true);
    prof("m_logits");
}

// Multi-slot continuous batched decode: Bn independent requests (sids[0..Bn-1], 2 <= Bn <= MINI_MAX),
// each advancing by 1 token at its own sequence position pos[b].
// Dense projections, loop controllers, MoE router/grouped experts, and vocab output head read weights
// once for all Bn tokens; attention and short-conv updates run in parallel across all Bn slots.
void EngineImpl::forward_slots_batch(const int * sids, const int32_t * toks, int Bn) {
    const uint32_t D = hp.D, DQ = hp.NH * hp.DH, DKV = hp.NKV * hp.DH;
    const size_t nbStride = (size_t) NB_ * D;
    const size_t miniStride = (size_t) MINI_MAX * D;
    int pos[MINI_MAX];
    int maxCap = 0;
    for (int b = 0; b < Bn; ++b) {
        Slot & sl = batchSlots[sids[b]];
        pos[b] = (int) sl.seq.size();
        if (pos[b] >= opt.max_ctx) throw std::runtime_error("engine: context is full");
        if (toks[b] < 0 || toks[b] >= hp.vocab) throw std::runtime_error("engine: step_batch() takes vocabulary tokens only");
        ensure_kv_slot(sl, pos[b] + 1);
        maxCap = std::max(maxCap, sl.kvCap);
    }
    ensure_kv_scratch(maxCap);
    const size_t slotPart0 = (size_t) hp.NH * (size_t) partCap * (hp.DH + 4) * 4;
    const size_t slotPart1 = (size_t) hp.NH * (size_t) partCap1 * (hp.DH + 4) * 4;

    wantConcurrent = true;
    memcpy(bTok.contents, toks, (size_t) Bn * 4);
    if (profOn) { flush(true); profT = now_s(); }

    const size_t TG = 768;
    EmbedArgs ea{(uint32_t) Bn, hp.eps};
    groups("m_embed", ea, {B(bTok), B(bEmb), B(bGlobalSmall, oTokNorm * 4), B(bCur)}, Bn, 1, TG);

    std::vector<uint32_t> blocks;
    const uint32_t bankSlot = 4;
    const float invsStatic = 1.0f / sqrtf((float) hp.NCONV + 1.0f), invsDyn = 1.0f / sqrtf(2.0f * hp.NCONV + 1.0f);
    const float qscale = 1.0f / sqrtf((float) D);
    const uint32_t R = (uint32_t) hp.gateRank, perEl = R * 2 * D + 2 * D * R;
    const uint32_t rbq = D + D / 16;

    auto copy = [&](B src, B dst) {
        CountArgs a{(uint32_t) (Bn * D), 1, 0, 0};
        threads("d_copy", a, {src, dst}, (size_t) Bn * D, 1);
    };
    auto mix = [&](B curB, const std::vector<uint32_t> & slots, B queries, int nq, int mode, B normw, uint32_t wStride,
                   B outH, B outF, bool wantF32, uint32_t outStride = 0) {
        MixArgs a{};
        a.N = Bn; a.nStates = (uint32_t) slots.size(); a.nq = nq; a.mode = mode;
        a.slot0 = slots.size() > 0 ? slots[0] : 0; a.slot1 = slots.size() > 1 ? slots[1] : 0;
        a.slot2 = slots.size() > 2 ? slots[2] : 0; a.slot3 = slots.size() > 3 ? slots[3] : 0;
        a.nbStride = (uint32_t) miniStride; a.outStride = outStride ? outStride : (uint32_t) nbStride; a.wantF32 = wantF32;
        a.eps = hp.eps; a.mixEps = 1e-6f; a.qscale = qscale; a.wStride = wStride;
        groups("m_mix_norm", a, {curB, B(bNB), queries, normw, outH, outF}, Bn, 1, TG);
    };
    auto ctrl_nj = [&](const LayerW & L, uint32_t nj, uint32_t ctrlBase, B x, uint32_t xStride, B msg, uint32_t msgStride,
                       uint32_t wOff0, uint32_t wOff1, uint32_t wOff2, B outH, uint32_t outStride, bool wantF32) {
        MCtrlArgs a{(uint32_t) Bn, nj, R, ctrlBase, perEl, xStride, msgStride, outStride,
                    wOff0, wOff1, wOff2, wantF32 ? 1u : 0u, 1e-6f, 0, 0, 0};
        groups("m_ctrl_gate_in_nj", a, {x, msg, B(bGateIn)}, Bn, nj, TG);
        fc[0] = fc[1] = fc[2] = 0; fc[3] = (uint32_t) Bn; fcOn = true;
        groups("m_ctrl_down", a, {B(L.loopW), B(bGateIn), B(bG64)}, nj * R, 1, 128);
        threads("m_ctrl_apply_nj", a, {B(L.loopW), B(bG64), x, msg, B(bGF)}, D, (size_t) Bn * nj);
        a.eps = hp.eps;
        groups("m_ctrl_norm_nj", a, {B(bGF), B(L.small), outH, B(bXff32)}, Bn, nj, TG);
    };

    for (size_t v = 0; v < visits.size(); ++v) {
        const int il = visits[v].layer, pass = visits[v].pass;
        const LayerW & L = layers[il];
        const bool looped = L.loop && pass > 0;
        const size_t stOff = v * (hp.NCONV - 1) * CH * 4;

        if (L.loop && il == hp.loopStart) {
            if (pass == 0) {
                copy(B(bCur), B(bPrelude));
            } else {
                copy(B(bNB, 2 * miniStride * 4), B(bNB, bankSlot * miniStride * 4));
                par();
                copy(B(bCur), B(bBankOut));
                copy(B(bPrelude), B(bCur));
                blocks.assign(1, 0u);
            }
        }
        const bool tapped = dsOn && ds_tap((int) v, Bn, B(bCur));
        if (looped) {
            if (tapped) par();
            mix(B(bBankOut), {bankSlot}, B(L.small, L.oMsgQ * 4), 4, 2, B(L.small), 0, B(bXin), B(bMsgs), false, (uint32_t) miniStride);
        }

        // ---- attention inputs
        bool sameInputs = true;
        if (!L.hasAttnResQ) {
            if (tapped || looped) par();
            mix(B(bCur), {}, B(L.small), 1, 0, B(L.small, L.oNormQ * 4), 0, B(bXin), B(bXff32), false);
        } else if (!looped) {
            if (tapped) par();
            mix(B(bCur), blocks, B(L.small, L.oAttnResQ * 4), L.swa ? 1 : 3, 1, B(L.small, L.oNormQ * 4), L.swa ? 0 : D,
                B(bXin), B(bXff32), false);
            sameInputs = L.swa;
        } else {
            par();
            mix(B(bCur), blocks, B(L.small, L.oAttnResQ * 4), L.swa ? 1 : 3, 2, B(L.small), 0, B(bXin), B(bMixed), false, (uint32_t) miniStride);
            ctrl_nj(L, 3, 0, B(bMixed), L.swa ? 0u : (uint32_t) miniStride, B(bMsgs), (uint32_t) miniStride,
                    (uint32_t) L.oNormQ, (uint32_t) L.oNormK, (uint32_t) L.oNormV, B(bXin), (uint32_t) nbStride, false);
            sameInputs = false;
        }

        // ---- shared attention projections across all Bn tokens
        if (L.attnN4) {
            if (sameInputs) {
                mmv_n4(Bn, B(L.attnN4), 0, PW, D, B(bXin), D, B(bP), PW);
            } else {
                const uint32_t dyn = L.swa ? 0 : hp.NKV * hp.NCONV;
                mmv_n4(Bn, B(L.attnN4), 0, kCol, D, B(bXin), D, B(bP), PW);
                par();
                mmv_n4(Bn, B(L.attnN4), kCol, DKV + dyn, D, B(bXin, nbStride * 2), D, B(bP, kCol * 4), PW);
                par();
                mmv_n4(Bn, B(L.attnN4), vCol, DKV + dyn, D, B(bXin, 2 * nbStride * 2), D, B(bP, vCol * 4), PW);
            }
        } else {
            const bool q8 = L.attnQ8 != nil;
            const char * kern = q8 ? "m_mv_q8_h" : "m_mv_h_h";
            id<MTLBuffer> W = q8 ? L.attnQ8 : L.attn;
            const size_t rowB = q8 ? rbq : (size_t) D * 2;
            if (sameInputs) {
                mmv(kern, Bn, B(W), PW, D, B(bXin), D, B(bP), PW);
            } else {
                const uint32_t dyn = L.swa ? 0 : hp.NKV * hp.NCONV;
                mmv(kern, Bn, B(W), kCol, D, B(bXin), D, B(bP), PW);
                par();
                mmv(kern, Bn, B(W, (size_t) kCol * rowB), DKV + dyn, D, B(bXin, nbStride * 2), D, B(bP, kCol * 4), PW);
                par();
                mmv(kern, Bn, B(W, (size_t) vCol * rowB), DKV + dyn, D, B(bXin, 2 * nbStride * 2), D, B(bP, vCol * 4), PW);
            }
        }

        // ---- per-slot Q/R/K/V prep + K/V conv state shift (all Bn slots in parallel)
        const uint32_t slotMask = L.swa ? swaCap - 1 : 0xffffffffu;
        for (int b = 0; b < Bn; ++b) {
            Slot & sl = batchSlots[sids[b]];
            const int p = pos[b];
            DPrepArgs pp{};
            pp.slot = (uint32_t) p & slotMask; pp.qCol = qCol; pp.rCol = rCol; pp.kCol = kCol; pp.vCol = vCol;
            pp.kDynCol = kDynCol; pp.vDynCol = vDynCol; pp.useDyn = L.swa ? 0 : 1;
            pp.qThr = hp.qkClip; pp.rThr = hp.relClip;
            pp.tau = L.swa ? 1.0f : 1.0f + hp.logAlpha * logf(std::max(1.0f, (float) (p + 1) / hp.logFloor));
            pp.eps = hp.eps; pp.invs = L.swa ? invsStatic : invsDyn; pp.stStride = CH;
            if (b > 0) par();
            groups("d_attn_prep", pp,
                   {B(bP, (size_t) b * PW * 4), B(L.small, L.oQClip * 4), B(L.small, L.oRClip * 4),
                    B(L.small, L.oKConv * 4), B(L.small, L.oVConv * 4),
                    B(sl.convSt[sl.convCur], stOff), B(sl.convSt[1 - sl.convCur], stOff),
                    B(bDQ, (size_t) b * DQ * 4), B(bRc, (size_t) b * hp.NH * hp.NREL * 4),
                    B(sl.kvK[v]), B(sl.kvV[v])},
                   2 * hp.NH + 2 * hp.NKV, 1, 32);
        }
        if (opt.kv8 && !L.swa) {
            for (int b = 0; b < Bn; ++b) {
                Slot & sl = batchSlots[sids[b]];
                KV8Args ka{(uint32_t) pos[b], 1, 0, 0};
                if (b > 0) par();
                groups("k_kv_q8", ka, {B(sl.kvK[v]), B(sl.kvK8[v])}, hp.NKV, 1, 32);
                par();
                groups("k_kv_q8", ka, {B(sl.kvV[v]), B(sl.kvV8[v])}, hp.NKV, 1, 32);
            }
        }

        // ---- per-slot attention over independent KV caches (all Bn slots in parallel)
        uint32_t nCh[MINI_MAX];
        int srcBuf[MINI_MAX];
        for (int b = 0; b < Bn; ++b) {
            Slot & sl = batchSlots[sids[b]];
            const int p = pos[b];
            const uint32_t lo = (L.swa && p >= hp.window) ? (uint32_t) (p - (hp.window - 1)) : 0;
            const uint32_t nk = (uint32_t) p - lo + 1;
            const uint32_t subChunks = nk >= 8192 ? 4u : (nk >= 2048 ? 2u : 1u);
            const uint32_t n = (nk + subChunks * 32u - 1) / (subChunks * 32u);
            nCh[b] = n;
            srcBuf[b] = 0;
            DAttnArgs aa{(uint32_t) p, lo, nk, slotMask, (uint32_t) hp.extent, 1.0f / sqrtf((float) hp.DH), n, subChunks};
            if (b > 0) par();
            if (opt.kv8 && !L.swa) {
                groups("d_attn8", aa,
                       {B(bDQ, (size_t) b * DQ * 4), B(bRc, (size_t) b * hp.NH * hp.NREL * 4),
                        B(L.small, L.oRelBias * 4), B(sl.kvK8[v]), B(sl.kvV8[v]),
                        B(bPart[0], (size_t) b * slotPart0)},
                       n, hp.NKV, 32);
            } else {
                groups("d_attn", aa,
                       {B(bDQ, (size_t) b * DQ * 4), B(bRc, (size_t) b * hp.NH * hp.NREL * 4),
                        B(L.small, L.oRelBias * 4), B(sl.kvK[v]), B(sl.kvV[v]),
                        B(bPart[0], (size_t) b * slotPart0)},
                       n, hp.NKV, 32);
            }
        }
        while (true) {
            bool any = false;
            for (int b = 0; b < Bn; ++b) {
                if (nCh[b] <= 32) continue;
                const uint32_t nOut = (nCh[b] + 31) / 32;
                DMergeArgs ma{nCh[b], nOut, 0, sinkCol, gateCol, 0, 0, 0};
                if (any) par();
                const B inB = srcBuf[b] == 0 ? B(bPart[0], (size_t) b * slotPart0) : B(bPart[1], (size_t) b * slotPart1);
                const B outB = srcBuf[b] == 0 ? B(bPart[1], (size_t) b * slotPart1) : B(bPart[0], (size_t) b * slotPart0);
                groups("d_attn_merge", ma, {inB, outB, B(bP, (size_t) b * PW * 4), B(bDO, (size_t) b * DQ * 4)}, nOut, hp.NH, 32);
                srcBuf[b] = 1 - srcBuf[b];
                nCh[b] = nOut;
                any = true;
            }
            if (!any) break;
        }
        for (int b = 0; b < Bn; ++b) {
            DMergeArgs ma{nCh[b], 1, 1, sinkCol, gateCol, 0, 0, 0};
            const B inB = srcBuf[b] == 0 ? B(bPart[0], (size_t) b * slotPart0) : B(bPart[1], (size_t) b * slotPart1);
            if (b > 0) par();
            groups("d_attn_merge_h", ma, {inB, B(bP, (size_t) b * PW * 4), B(bO, (size_t) b * DQ * 2)}, 1, hp.NH, 32);
        }

        // ---- shared wo across all Bn tokens
        if (L.woN4) mmv_n4(Bn, B(L.woN4), 0, D, DQ, B(bO), DQ, B(bAO), D);
        else if (L.woQ8) mmv("m_mv_q8_h", Bn, B(L.woQ8), D, DQ, B(bO), DQ, B(bAO), D);
        else mmv("m_mv_h_h", Bn, B(L.wo), D, DQ, B(bO), DQ, B(bAO), D);

        const bool blockStart = il % hp.blockSize == 0;
        if (blockStart) {
            par();
            const uint32_t slot = (uint32_t) (il / hp.blockSize);
            NormArgs na{(uint32_t) Bn, 1e-6f};
            groups("m_norm_store", na, {B(bCur), B(bNB, slot * miniStride * 4)}, Bn, 1, TG);
            blocks.push_back(slot);
        }
        for (int b = 0; b < Bn; ++b) {
            Slot & sl = batchSlots[sids[b]];
            DOutArgs oa{2 * DKV, blockStart ? 0u : 1u, invsStatic, CH};
            if (b > 0) par();
            threads("d_conv_res", oa,
                    {B(bAO, (size_t) b * D * 4), B(L.small, L.oAConv * 4),
                     B(sl.convSt[sl.convCur], stOff), B(sl.convSt[1 - sl.convCur], stOff),
                     B(bCur, (size_t) b * D * 4)},
                    D, 1);
        }

        // ---- shared MoE feed-forward across all Bn tokens
        if (!looped) {
            mix(B(bCur), blocks, B(L.small, L.oFfnResQ * 4), 1, 1, B(L.small, L.oFfnNorm * 4), 0, B(bXin), B(bXff32), true);
        } else {
            mix(B(bCur), blocks, B(L.small, L.oFfnResQ * 4), 1, 2, B(L.small), 0, B(bXin), B(bMixed), false, (uint32_t) miniStride);
            ctrl_nj(L, 1, 3, B(bMixed), 0, B(bMsgs, 3 * miniStride * 4), (uint32_t) miniStride,
                    (uint32_t) L.oFfnNorm, 0, 0, B(bXin), (uint32_t) nbStride, true);
        }
        moe_mini(Bn, L);
        for (int b = 0; b < Bn; ++b) {
            Slot & sl = batchSlots[sids[b]];
            DOutArgs fa{2 * DKV + D, 1, invsStatic, CH};
            if (b > 0) par();
            threads("d_conv_res", fa,
                    {B(bY, (size_t) b * D * 4), B(L.small, L.oFConv * 4),
                     B(sl.convSt[sl.convCur], stOff), B(sl.convSt[1 - sl.convCur], stOff),
                     B(bCur, (size_t) b * D * 4)},
                    D, 1);
        }
        if (!profOn && commitEvery > 0 && (v + 1) % (size_t) commitEvery == 0 && v + 1 < visits.size()) commit_cb();
    }

    mix(B(bCur), blocks, B(bGlobalSmall, oOutResQ * 4), 1, 1, B(bGlobalSmall, oOutNorm * 4), 0, B(bXin), B(bXff32), dsOn);
    if (dsOn) {
        ds_tap((int) visits.size(), Bn, B(bXff32));
        ds_inject_slots(sids, pos, Bn);
        par();
    }
    if (bOutN4) mm4_tile(Bn, B(bOutN4), (uint32_t) hp.vocab, D, B(bXin), D, B(bLogitsM), (uint32_t) hp.vocabPadded, hp.softcap);
    else if (bOutQ8) mm8_tile(Bn, B(bOutQ8), (uint32_t) hp.vocab, D, B(bXin), D, B(bLogitsM), (uint32_t) hp.vocabPadded, hp.softcap);
    else mmv("m_mv_h_h", Bn, B(bOut), (uint32_t) hp.vocab, D, B(bXin), D, B(bLogitsM), (uint32_t) hp.vocabPadded, hp.softcap);
    flush(true);

    for (int b = 0; b < Bn; ++b) {
        Slot & sl = batchSlots[sids[b]];
        sl.convCur = 1 - sl.convCur;
        sl.seq.push_back(toks[b]);
        sl.hiWater = std::max(sl.hiWater, (int) sl.seq.size());
    }
}

void EngineImpl::step_batch(const int * sids, const int32_t * toks, int n) {
    if (n <= 0) return;
    if (n == 1) {
        select_slot(sids[0]);
        append(toks[0]);
        return;
    }
    if (n > MINI_MAX) throw std::runtime_error("engine: batch size exceeds MINI_MAX");
    @autoreleasepool {
        touch_use();
        for (int i = 0; i < n; ++i) {
            const int s = sids[i];
            const bool need = (s == activeSlot) ? (convPending || specN != 0)
                                                : (batchSlots[s].convPending || batchSlots[s].specN != 0);
            if (need) settle_slot(s);
        }
        save_active_to_slot(activeSlot);
        forward_slots_batch(sids, toks, n);
        load_active_from_slot(activeSlot);
    }
}

// ====================================================================================================
// DSpark draft model
// ====================================================================================================
void EngineImpl::ds_load(const std::string & path) {
    GGUF g(path);
    if (g.str("general.architecture") != "dflash") throw std::runtime_error("engine: the draft model is not a DSpark (dflash) model");
    const size_t D = hp.D, DQ = hp.NH * hp.DH, DKV = hp.NKV * hp.DH, DFF = 4 * D, R = 256;
    const int nl = (int) g.u64("dflash.block_count");
    if ((int) g.u64("dflash.embedding_length") != hp.D || (int) g.u64("dflash.attention.head_count") != hp.NH ||
        (int) g.u64("dflash.attention.head_count_kv") != hp.NKV || (int) g.u64("dflash.attention.key_length") != hp.DH ||
        g.u64("dflash.feed_forward_length") != DFF || nl != 3 || (int) g.u64("dflash.rope.dimension_count") != hp.DH ||
        !g.find("markov_w1.weight") || !g.find("joint_proj.weight") || !g.find("markov_ctx_mix.weight") || !g.find("blk.0.ctx_mix.weight") ||
        !g.find("mask_embd.weight") || g.boolean("dflash.sample_from_anchor", true) || g.boolean("dflash.attention.causal", false))
        throw std::runtime_error("engine: unsupported DSpark draft model layout");
    dsBlock = (int) g.u64("dflash.block_size");
    dsRopeBase = (float) g.f64("dflash.rope.freq_base");
    dsCap = (float) g.f64("dflash.final_logit_softcapping", 0.0);
    dsEps = (float) g.f64("dflash.attention.layer_norm_rms_epsilon");
    dsWindow = (int) g.u64("dflash.attention.sliding_window", 0);
    auto pat = g.int_array("dflash.attention.sliding_window_pattern");
    for (auto id : g.int_array("dflash.target_layers")) dsTapVisit.push_back((int) id);
    if (dsTapVisit.size() != 4 || dsBlock < 2 || dsBlock > MINI_MAX) throw std::runtime_error("engine: unsupported DSpark configuration");
    for (int id : dsTapVisit) if (id < 0 || id > (int) visits.size()) throw std::runtime_error("engine: DSpark target layer out of range");

    auto f32v = [&](const std::string & name, float * dst, size_t n) {
        const GGTensor & t = g.get(name);
        if (t.nelements() != n || !dequant_supported(t.type) || n % dequant_block(t.type)) throw std::runtime_error("engine: unexpected draft tensor " + name);
        dequant_range(t.type, t.data, 0, n, dst);
    };
    // Encode float rows into tiled F_Q8T ([rows/64][K/32] tiles of [64 half scales][64 x 32 int8])
    auto encode_q8t_row = [](const float * w, uint8_t * dst, size_t r, size_t K) {
        const size_t nb = K / 32, tg = r >> 6, rl = r & 63;
        uint8_t * base = dst + tg * (64 * (K + K / 16));
        for (size_t u = 0; u < nb; ++u) {
            const float * x = w + u * 32;
            float mx = 0.0f;
            for (int j = 0; j < 32; ++j) mx = std::max(mx, fabsf(x[j]));
            const __fp16 hs = (__fp16) (mx / 127.0f);
            const float sc = (float) hs, inv = sc > 0.0f ? 1.0f / sc : 0.0f;
            uint8_t * tile = base + u * (64 * 34);
            memcpy(tile + rl * 2, &hs, 2);
            int8_t * o = (int8_t *) (tile + 128 + rl * 32);
            for (int j = 0; j < 32; ++j) {
                int q = (int) lroundf(x[j] * inv);
                o[j] = (int8_t) (q < -127 ? -127 : (q > 127 ? 127 : q));
            }
        }
    };
    auto pack_q8t_tensor = [&](const GGTensor & t, uint8_t * dst, size_t row0, size_t rows, size_t K) {
        const uint8_t * src = t.data;
        const uint32_t type = t.type;
        const size_t nb = K / 32, tgStride = 64 * (K + K / 16);
        dispatch_apply(rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
            if (type == GG_Q8_0) {
                const size_t rr = row0 + r, tg = rr >> 6, rl = rr & 63;
                const uint8_t * sp = src + r * nb * 34;
                uint8_t * base = dst + tg * tgStride;
                for (size_t u = 0; u < nb; ++u) {
                    uint8_t * tile = base + u * (64 * 34);
                    memcpy(tile + rl * 2, sp + u * 34, 2);
                    memcpy(tile + 128 + rl * 32, sp + u * 34 + 2, 32);
                }
            } else {
                std::vector<float> tmp(K);
                dequant_range(type, src, r * K, (r + 1) * K, tmp.data());
                encode_q8t_row(tmp.data(), dst, row0 + r, K);
            }
        });
    };

    // matrix [rows][K]: mode 2 = tiled F_Q8T (for large M >= 4096), mode 1 = flat Q8 (verbatim Q8_0), mode 0 = FP16
    auto mat = [&](const std::string & name, size_t rows, size_t K, int mode) {
        const GGTensor & t = g.get(name);
        if (t.dims.size() != 2 || t.dims[0] != K || t.dims[1] != rows || !dequant_supported(t.type)) throw std::runtime_error("engine: unexpected draft tensor " + name);
        DsMat m;
        const uint8_t * src = t.data;
        const uint32_t type = t.type;
        if (mode == 2) {
            m.q8t = true;
            const size_t rowsPad = (rows + 63) & ~(size_t) 63;
            m.w = new_buf(rowsPad * (K + K / 16) + 65536);
            memset(m.w.contents, 0, m.w.length);
            pack_q8t_tensor(t, (uint8_t *) m.w.contents, 0, rows, K);
        } else if (mode == 1 && type == GG_Q8_0) {
            m.q8 = true;
            const size_t nb = K / 32, rowB = K + K / 16;
            m.w = new_buf(rows * rowB + 65536);
            uint8_t * dst = (uint8_t *) m.w.contents;
            dispatch_apply(rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
                const uint8_t * sp = src + r * nb * 34;
                uint8_t * d = dst + r * rowB;
                for (size_t u = 0; u < nb; ++u) { memcpy(d + u * 2, sp + u * 34, 2); memcpy(d + nb * 2 + u * 32, sp + u * 34 + 2, 32); }
            });
        } else {
            m.w = new_buf(rows * K * 2 + 65536);
            __fp16 * dst = (__fp16 *) m.w.contents;
            const size_t n = rows * K, chunk = 1u << 18;
            dispatch_apply((n + chunk - 1) / chunk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
                const size_t i0 = ci * chunk, i1 = std::min(n, i0 + chunk);
                std::vector<float> tmp(i1 - i0);
                dequant_range(type, src, i0, i1, tmp.data());
                for (size_t i = i0; i < i1; ++i) dst[i] = (__fp16) tmp[i - i0];
            });
        }
        return m;
    };

    dsL.resize(nl);
    dsSwa.resize(nl);
    for (int il = 0; il < nl; ++il) {
        DsLayer & L = dsL[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        dsSwa[il] = dsWindow > 0 && il < (int) pat.size() && pat[il] != 0;
        // Fuse wq [DQ x D], wk [DKV x D], wv [DKV x D] into one exact tiled F_Q8T [5120 x D] (80 TGs)
        {
            const GGTensor & tq = g.get(p + "attn_q.weight");
            const GGTensor & tk = g.get(p + "attn_k.weight");
            const GGTensor & tv = g.get(p + "attn_v.weight");
            const size_t totR = DQ + 2 * DKV;
            auto ok = [&](const GGTensor & t, size_t rows) {
                return t.dims.size() == 2 && t.dims[0] == (size_t) D && t.dims[1] == rows && dequant_supported(t.type);
            };
            if (!ok(tq, DQ) || !ok(tk, DKV) || !ok(tv, DKV))
                throw std::runtime_error("engine: unexpected draft tensor " + p + "attn_q/k/v.weight");
            L.wqkv.q8t = true;
            L.wqkv.w = new_buf(((totR + 63) & ~(size_t) 63) * (D + D / 16) + 65536);
            memset(L.wqkv.w.contents, 0, L.wqkv.w.length);
            pack_q8t_tensor(tq, (uint8_t *) L.wqkv.w.contents, 0, DQ, D);
            pack_q8t_tensor(tk, (uint8_t *) L.wqkv.w.contents, DQ, DKV, D);
            pack_q8t_tensor(tv, (uint8_t *) L.wqkv.w.contents, DQ + DKV, DKV, D);
        }
        L.wo = mat(p + "attn_output.weight", D, DQ, 1);
        L.wg = mat(p + "ffn_gate.weight", DFF, D, 2);
        L.wu = mat(p + "ffn_up.weight", DFF, D, 2);
        L.wd = mat(p + "ffn_down.weight", D, DFF, 1);
        L.wkc = mat(p + "attn_k_ctx.weight", DKV, D, 0).w;
        L.wvc = mat(p + "attn_v_ctx.weight", DKV, D, 0).w;
        L.small = new_buf((3 * D + 3 * hp.DH) * 4);
        float * sm = (float *) L.small.contents;
        f32v(p + "attn_norm.weight", sm, D);
        f32v(p + "ffn_norm.weight", sm + D, D);
        f32v(p + "ctx_norm.weight", sm + 2 * D, D);
        f32v(p + "attn_q_norm.weight", sm + 3 * D, hp.DH);
        f32v(p + "attn_k_norm.weight", sm + 3 * D + hp.DH, hp.DH);
        f32v(p + "attn_k_ctx_norm.weight", sm + 3 * D + 2 * hp.DH, hp.DH);
        f32v(p + "ctx_mix.weight", L.mix, 4);
    }
    f32v("markov_ctx_mix.weight", dsMMix, 4);
    const GGTensor & tm = g.get("mask_embd.weight");
    const size_t nMask = tm.nelements() / D;
    if (tm.nelements() % D || (int) nMask < dsBlock - 1) throw std::runtime_error("engine: unexpected draft tensor mask_embd.weight");
    dsJoint = mat("joint_proj.weight", 3 * R, 2 * R + 2 * D, 0).w;
    dsW1 = mat("markov_w1.weight", (size_t) hp.vocab, R, 0).w;
    // Encode markov_w2 [vocab x 256] as 4-bit affine (160 B/row = 32 MB vs 55 MB Q8) and build 4-bit F_N4L
    // copy of target bOut (250 MB vs 490 MB) for DSpark only — halves draft bandwidth with zero target quality loss.
    dsUseN4 = getenv("INK_DS_Q8") == nullptr;
    {
        const GGTensor & tw2 = g.get("markov_w2.weight");
        if (tw2.dims.size() != 2 || tw2.dims[0] != R || tw2.dims[1] != (size_t) hp.vocab || !dequant_supported(tw2.type))
            throw std::runtime_error("engine: unexpected draft tensor markov_w2.weight");
        const uint8_t * src = tw2.data;
        const uint32_t type = tw2.type;
        const size_t nv = (size_t) hp.vocab, per = 512;
        if (dsUseN4) {
            dsW2N4 = new_buf(nv * 160 + 65536);
            uint8_t * dst = (uint8_t *) dsW2N4.contents;
            dispatch_apply((nv + per - 1) / per, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
                float tmp[256];
                for (size_t r = ci * per; r < std::min(nv, (ci + 1) * per); ++r) {
                    uint8_t * row = dst + r * 160;
                    dequant_range(type, src, r * 256, (r + 1) * 256, tmp);
                    for (int u = 0; u < 8; ++u) {
                        const float * x = tmp + u * 32;
                        float lo = x[0], hi = lo;
                        for (int j = 1; j < 32; ++j) { lo = std::min(lo, x[j]); hi = std::max(hi, x[j]); }
                        const __fp16 ha = (__fp16) ((hi - lo) / 15.0f), hb = (__fp16) lo;
                        const float fa = (float) ha, fb = (float) hb;
                        const float inv = fa > 0.0f ? 1.0f / fa : 0.0f;
                        memcpy(row + u * 4, &ha, 2);
                        memcpy(row + u * 4 + 2, &hb, 2);
                        uint8_t * q = row + 32 + u * 16;
                        for (int j = 0; j < 16; ++j) {
                            int q0 = (int) lroundf((x[2 * j] - fb) * inv);
                            int q1 = (int) lroundf((x[2 * j + 1] - fb) * inv);
                            q0 = q0 < 0 ? 0 : (q0 > 15 ? 15 : q0);
                            q1 = q1 < 0 ? 0 : (q1 > 15 ? 15 : q1);
                            q[j] = (uint8_t) (q0 | (q1 << 4));
                        }
                    }
                }
            });
            if (bOutN4) {
                dsOutN4 = bOutN4;
            } else {
                const size_t vPad = ((size_t) hp.vocabPadded + 63) & ~(size_t) 63;
                dsOutN4 = new_buf(vPad * (D / 2 + D / 8) + 65536);
                memset(dsOutN4.contents, 0, dsOutN4.length);
                NvArgs na{(uint32_t) hp.vocab, (uint32_t) D, (uint32_t) (D / 2 + D / 8), 0};
                threads("k_f16_to_n4l", na, {B(bOut), B(dsOutN4)}, D / 32, hp.vocab);
                flush(true);
            }
        } else {
            dsW2N4 = new_buf(nv * 272 + 65536);
            uint8_t * dst = (uint8_t *) dsW2N4.contents;
            dispatch_apply((nv + per - 1) / per, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ci) {
                float tmp[256];
                for (size_t r = ci * per; r < std::min(nv, (ci + 1) * per); ++r) {
                    uint8_t * row = dst + r * 272;
                    if (type == GG_Q8_0) {
                        const uint8_t * s = src + r * 8 * 34;
                        for (int u = 0; u < 8; ++u) {
                            memcpy(row + u * 2, s + u * 34, 2);
                            memcpy(row + 16 + u * 32, s + u * 34 + 2, 32);
                        }
                    } else {
                        dequant_range(type, src, r * 256, (r + 1) * 256, tmp);
                        for (int u = 0; u < 8; ++u) {
                            const float * x = tmp + u * 32;
                            float mx = 0.0f;
                            for (int j = 0; j < 32; ++j) mx = std::max(mx, fabsf(x[j]));
                            const __fp16 hs = (__fp16) (mx / 127.0f);
                            const float sc = (float) hs, inv = sc > 0.0f ? 1.0f / sc : 0.0f;
                            memcpy(row + u * 2, &hs, 2);
                            int8_t * o = (int8_t *) (row + 16 + u * 32);
                            for (int j = 0; j < 32; ++j) {
                                int q = (int) lroundf(x[j] * inv);
                                o[j] = (int8_t) (q < -127 ? -127 : (q > 127 ? 127 : q));
                            }
                        }
                    }
                }
            });
        }
    }
    // markov_w2 encoded into dsW2N4 above; base logits use dsOutN4 (4-bit), or the target's bOutQ8 with INK_DS_Q8=1
    dsoJB = 0; dsoW2B = 3 * R; dsoMask = dsoW2B + (size_t) hp.vocabPadded; dsoOutN = dsoMask + nMask * D; dsoTokN = dsoOutN + D; dsoMCN = dsoTokN + D;
    dsSmall = new_buf((dsoMCN + D) * 4);
    float * sm = (float *) dsSmall.contents;
    memset(sm, 0, (dsoMCN + D) * 4);
    f32v("joint_proj.bias", sm + dsoJB, 3 * R);
    if (g.find("markov_w2.bias")) f32v("markov_w2.bias", sm + dsoW2B, (size_t) hp.vocab);
    f32v("mask_embd.weight", sm + dsoMask, nMask * D);
    f32v("output_norm.weight", sm + dsoOutN, D);
    if (g.find("token_embd_norm.weight")) f32v("token_embd_norm.weight", sm + dsoTokN, D);
    else for (size_t i = 0; i < D; ++i) sm[dsoTokN + i] = 1.0f;
    f32v("markov_ctx_norm.weight", sm + dsoMCN, D);
    dsK.resize(nl);
    dsV.resize(nl);
    dsOn = true;
    if (opt.verbose) fprintf(stderr, "engine: DSpark draft model loaded (%d blocks, block size %d)\n", nl, dsBlock);
}

void EngineImpl::ds_alloc() {
    const size_t D = hp.D, DQ = hp.NH * hp.DH, DKV = hp.NKV * hp.DH, DFF = 4 * D, N = NB_, T = MINI_MAX;
    bTaps = new_buf(4 * N * D * 4, true);
    bDsX = new_buf(N * D * 2, true);
    bDsP = new_buf(N * 2 * DKV * 4, true);
    bDsRope = new_buf(N * hp.DH * 4, true);
    bDsFrnn = new_buf((size_t) FR_SLOTS * D * 4, true);
    bDsCur = new_buf(T * D * 4, true);
    bDsXh = new_buf(T * D * 2, true);
    bDsQP = new_buf(T * (DQ + 2 * DKV) * 4, true);
    bDsQh = new_buf(T * DQ * 2, true);
    bDsBK = new_buf(256 * DKV * 2, true);
    bDsBV = new_buf(256 * DKV * 2, true);
    bDsO = new_buf(T * DQ * 2, true);
    bDsAO = new_buf(T * D * 4, true);
    bDsG = new_buf(T * DFF * 4, true);
    bDsU = new_buf(T * DFF * 4, true);
    bDsAct = new_buf(T * DFF * 2, true);
    bDsH = new_buf(T * D * 4, true);
    bDsBase = new_buf(T * (size_t) hp.vocabPadded * 4, true);
    bDsU5 = new_buf((2 * 256 + 2 * D) * 4, true);
    bDsJ = new_buf(3 * 256 * 4, true);
    bDsState = new_buf(256 * 4, true);
    bDsMarkov = new_buf(256 * 4, true);
    bDsBias = new_buf((size_t) hp.vocabPadded * 4, true);
    bDsCol = new_buf((size_t) hp.vocabPadded * 4, true);
    bDsArg = new_buf(((size_t) hp.vocabPadded / 1024 + 2) * 16, true);
    bDsTok = new_buf(64 * 4, true);
    bDsProb = new_buf(64 * 4, true);
    bDsRopeD = new_buf(T * hp.DH * 4, true);
    bDsXS = new_buf(T * (DFF / 32) * 4 + 4096, true);
    for (int i = 0; i < FR_SLOTS; ++i) frnnPos[i] = -1;
}

// remember the target's hidden state of N tokens at a tap point; returns true if visit v was tapped
bool EngineImpl::ds_tap(int v, int N, B cur) {
    bool hit = false;
    for (size_t i = 0; i < dsTapVisit.size(); ++i) {
        if (dsTapVisit[i] != v) continue;
        if (hit) par();
        CountArgs a{(uint32_t) (N * hp.D), 1, 0, 0};
        threads("d_copy", a, {cur, B(bTaps, i * (size_t) NB_ * hp.D * 4)}, (size_t) N * hp.D, 1);
        hit = true;
    }
    return hit;
}

void EngineImpl::ds_mv(int N, const DsMat & m, uint32_t rows, uint32_t K, B x, uint32_t ldx, B y, uint32_t ldy, bool needSum) {
    (void) needSum;
    if (m.q8t) mm8_tile(N, B(m.w), rows, K, x, ldx, y, ldy);
    else mmv(m.q8 ? "m_mv_q8_h" : "m_mv_h_h", N, B(m.w), rows, K, x, ldx, y, ldy);
}

static void ds_fill_rope(float * r, int pos0, int n, int dh, float base) {
    const int half = dh / 2;
    double inv[128];
    for (int i = 0; i < half; ++i) inv[i] = pow((double) base, -(double) i / half);
    for (int t = 0; t < n; ++t) {
        const double p = (double) (pos0 + t);
        for (int i = 0; i < half; ++i) {
            const double th = p * inv[i];
            r[(size_t) t * dh + 2 * i] = (float) cos(th);
            r[(size_t) t * dh + 2 * i + 1] = (float) sin(th);
        }
    }
}

// Inject the context K / V of N positions (taps already recorded) into the draft model's caches, and keep
// the Markov head's context state (f_rnn) of the last positions.
void EngineImpl::ds_inject(int N, int pos0) {
    const uint32_t D = hp.D, DKV = hp.NKV * hp.DH;
    const uint32_t tapStride = (uint32_t) NB_ * D;
    ds_fill_rope((float *) bDsRope.contents, pos0, N, hp.DH, dsRopeBase);
    for (size_t il = 0; il < dsL.size(); ++il) {
        const DsLayer & L = dsL[il];
        DsMixArgs ma{(uint32_t) N, tapStride, 0, dsEps, L.mix[0], L.mix[1], L.mix[2], L.mix[3]};
        groups("ds_mix_norm", ma, {B(bTaps), B(L.small, 2 * D * 4), B(bDsX), B(bDsX)}, N, 1, 768);
        if (N > MINI_MAX) {
            gemm("k_gemm_hh_f", B(bDsX), B(L.wkc), B(bDsP), N, DKV, D, D, 2 * DKV);
            par();
            gemm("k_gemm_hh_f", B(bDsX), B(L.wvc), B(bDsP, DKV * 4), N, DKV, D, D, 2 * DKV);
        } else {
            mmv("m_mv_h_h", N, B(L.wkc), DKV, D, B(bDsX), D, B(bDsP), 2 * DKV);
            par();
            mmv("m_mv_h_h", N, B(L.wvc), DKV, D, B(bDsX), D, B(bDsP, DKV * 4), 2 * DKV);
        }
        DsPrepArgs pa{(uint32_t) N, 2 * DKV, 0, 0, DKV, (uint32_t) hp.NH, (uint32_t) pos0, 1.0f, dsEps, 0, 0, 0};
        groups("ds_prep", pa, {B(bDsP), B(L.small), B(L.small, (3 * D + 2 * hp.DH) * 4), B(bDsRope), B(bDsX), B(dsK[il]), B(dsV[il])},
               2 * hp.NKV, N, 32);
        if (opt.kv8 && !dsSwa[il]) {
            KV8Args ka{(uint32_t) pos0, (uint32_t) N, 0, 0};
            groups("k_kv_q8", ka, {B(dsK[il]), B(dsK8[il])}, hp.NKV, N, 32);
            par();
            groups("k_kv_q8", ka, {B(dsV[il]), B(dsV8[il])}, hp.NKV, N, 32);
        }
    }
    // f_rnn of the last (up to MINI_MAX) positions of this batch
    const int nf = std::min(N, MINI_MAX), n0 = N - nf;
    if (frnnCur + nf > FR_SLOTS) frnnCur = 0;
    DsMixArgs fa{(uint32_t) nf, tapStride, 1, dsEps, dsMMix[0], dsMMix[1], dsMMix[2], dsMMix[3]};
    groups("ds_mix_norm", fa, {B(bTaps, (size_t) n0 * D * 4), B(dsSmall, dsoMCN * 4), B(bDsX), B(bDsFrnn, (size_t) frnnCur * D * 4)}, nf, 1, 768);
    for (int i = 0; i < nf; ++i) {
        for (int k = 0; k < FR_SLOTS; ++k) if (frnnPos[k] == pos0 + n0 + i) frnnPos[k] = -1;
        frnnPos[frnnCur + i] = pos0 + n0 + i;
    }
    frnnCur += nf;
}

// Keep every slot's DSpark context K/V (+ kv8) and Markov f_rnn in sync during batched decode so
// single-stream DSpark drafting resumes with zero cache invalidation when concurrency drops back to 1.
void EngineImpl::ds_inject_slots(const int * sids, const int * pos, int Bn) {
    const uint32_t D = hp.D, DKV = hp.NKV * hp.DH;
    const uint32_t tapStride = (uint32_t) NB_ * D;
    float * rp = (float *) bDsRope.contents;
    for (int b = 0; b < Bn; ++b) ds_fill_rope(rp + (size_t) b * hp.DH, pos[b], 1, hp.DH, dsRopeBase);
    for (size_t il = 0; il < dsL.size(); ++il) {
        const DsLayer & L = dsL[il];
        DsMixArgs ma{(uint32_t) Bn, tapStride, 0, dsEps, L.mix[0], L.mix[1], L.mix[2], L.mix[3]};
        groups("ds_mix_norm", ma, {B(bTaps), B(L.small, 2 * D * 4), B(bDsX), B(bDsX)}, Bn, 1, 768);
        mmv("m_mv_h_h", Bn, B(L.wkc), DKV, D, B(bDsX), D, B(bDsP), 2 * DKV);
        par();
        mmv("m_mv_h_h", Bn, B(L.wvc), DKV, D, B(bDsX), D, B(bDsP, DKV * 4), 2 * DKV);
        for (int b = 0; b < Bn; ++b) {
            Slot & sl = batchSlots[sids[b]];
            DsPrepArgs pa{1, 2 * DKV, 0, 0, DKV, (uint32_t) hp.NH, (uint32_t) pos[b], 1.0f, dsEps, 0, 0, 0};
            if (b > 0) par();
            groups("ds_prep", pa,
                   {B(bDsP, (size_t) b * 2 * DKV * 4), B(L.small), B(L.small, (3 * D + 2 * hp.DH) * 4),
                    B(bDsRope, (size_t) b * hp.DH * 4), B(bDsX), B(sl.dsK[il]), B(sl.dsV[il])},
                   2 * hp.NKV, 1, 32);
        }
        if (opt.kv8 && !dsSwa[il]) {
            for (int b = 0; b < Bn; ++b) {
                Slot & sl = batchSlots[sids[b]];
                KV8Args ka{(uint32_t) pos[b], 1, 0, 0};
                if (b > 0) par();
                groups("k_kv_q8", ka, {B(sl.dsK[il]), B(sl.dsK8[il])}, hp.NKV, 1, 32);
                par();
                groups("k_kv_q8", ka, {B(sl.dsV[il]), B(sl.dsV8[il])}, hp.NKV, 1, 32);
            }
        }
    }
    for (int b = 0; b < Bn; ++b) {
        Slot & sl = batchSlots[sids[b]];
        if (sl.frnnCur >= FR_SLOTS) sl.frnnCur = 0;
        DsMixArgs fa{1, tapStride, 1, dsEps, dsMMix[0], dsMMix[1], dsMMix[2], dsMMix[3]};
        if (b > 0) par();
        groups("ds_mix_norm", fa,
               {B(bTaps, (size_t) b * D * 4), B(dsSmall, dsoMCN * 4),
                B(bDsX, (size_t) b * D * 2), B(sl.bDsFrnn, (size_t) sl.frnnCur * D * 4)},
               1, 1, 768);
        for (int k = 0; k < FR_SLOTS; ++k) if (sl.frnnPos[k] == pos[b]) sl.frnnPos[k] = -1;
        sl.frnnPos[sl.frnnCur] = pos[b];
        sl.frnnCur++;
    }
}

// Draft up to kmax tokens that follow `token` (about to be appended at position pos).  Returns the number
// drafted, 0 if the Markov context of position pos - 1 is not available.
int EngineImpl::ds_draft(int32_t token, int pos, int kmax, int32_t * out, float * prob) {
    kmax = std::min(kmax, dsBlock - 1);
    const int fs = ds_frnn_slot(pos - 1);
    if (kmax <= 0 || fs < 0 || pos < 1) return 0;
    const uint32_t D = hp.D, DQ = hp.NH * hp.DH, DKV = hp.NKV * hp.DH, DFF = 4 * D, PWd = DQ + 2 * DKV;
    const int T = kmax + 1;
    ensure_kv(pos + T);
    wantConcurrent = true;
    ds_fill_rope((float *) bDsRopeD.contents, pos, T, hp.DH, dsRopeBase);
    memset(bDsState.contents, 0, 256 * 4);
    ((uint32_t *) bDsTok.contents)[0] = (uint32_t) token;
    ((float *) bDsProb.contents)[0] = 1.0f;

    DsEmbedArgs ea{(uint32_t) token, dsEps, 0, 0};
    groups("ds_embed", ea, {B(bEmb), B(dsSmall, dsoTokN * 4), B(dsSmall, dsoMask * 4), B(bDsCur)}, T, 1, 768);
    auto norm = [&](B w, bool wantF) {
        MixArgs a{};
        a.N = T; a.mode = 0; a.nq = 1; a.eps = dsEps; a.wantF32 = wantF ? 1 : 0;
        groups("m_mix_norm", a, {B(bDsCur), B(bDsCur), B(bDsCur), w, B(bDsXh), B(bDsH)}, T, 1, 768);
    };
    auto add = [&](B x) {
        CountArgs a{(uint32_t) (T * D), 1, 0, 0};
        threads("m_add", a, {x, B(bDsCur)}, (size_t) T * D, 1);
    };
    for (size_t il = 0; il < dsL.size(); ++il) {
        const DsLayer & L = dsL[il];
        norm(B(L.small), false);
        ds_mv(T, L.wqkv, PWd, D, B(bDsXh), D, B(bDsQP), PWd, true);
        DsPrepArgs pa{(uint32_t) T, PWd, 0, DQ, DQ + DKV, 0, 0, 1.0f / sqrtf((float) hp.DH), dsEps, 0, 0, 0};
        groups("ds_prep", pa, {B(bDsQP), B(L.small, 3 * D * 4), B(L.small, (3 * D + hp.DH) * 4), B(bDsRopeD), B(bDsQh), B(bDsBK), B(bDsBV)},
               hp.NH + 2 * hp.NKV, T, 32);
        // attention: the context cache (every row sees positions < pos, within the window on windowed layers),
        // then the block itself (non-causal) as one more chunk
        MAttnArgs ma{(uint32_t) T, (uint32_t) (pos - 1), 0, 0, 0, 0, 0, 0, 0, 0xffffffffu, 0, 3, 0, 0, 0, 0};
        if (dsSwa[il]) {
            const uint32_t w = (uint32_t) (dsWindow - 1);       // keys p1 with pos - p1 < dsWindow
            ma.window = w;
            const uint32_t lo = (uint32_t) pos > w ? (uint32_t) pos - w : 0;
            ma.base0 = (lo / attnC) * attnC;
            ma.chunkKeys = (uint32_t) attnC;
        } else {
            ma.chunkKeys = MINI_CHUNK;
        }
        const uint32_t nCtx = ((uint32_t) pos - ma.base0 + ma.chunkKeys - 1) / ma.chunkKeys;
        ma.nChunks = nCtx + 1;
        if (opt.kv8 && !dsSwa[il]) {
            groups("m_attn_chunk8", ma, {B(bDsQh), B(dsK8[il]), B(dsV8[il]), B(bRc), B(dsSmall), B(bMAttn)}, nCtx, hp.NKV, 256);
        } else {
            groups("m_attn_chunk", ma, {B(bDsQh), B(dsK[il]), B(dsV[il]), B(bRc), B(dsSmall), B(bMAttn)}, nCtx, hp.NKV, 256);
        }
        MAttnArgs mb = ma;
        mb.pos0 = (uint32_t) (T - 1); mb.window = 0; mb.base0 = 0; mb.chunkKeys = (uint32_t) attnC; mb.chunk0 = nCtx;
        par();
        groups("m_attn_chunk", mb, {B(bDsQh), B(bDsBK), B(bDsBV), B(bRc), B(dsSmall), B(bMAttn)}, 1, hp.NKV, 256);
        groups("m_attn_merge", ma, {B(bMAttn), B(bDsQP), B(bDsO)}, hp.NH, T, 32);
        ds_mv(T, L.wo, D, DQ, B(bDsO), DQ, B(bDsAO), D, true);
        add(B(bDsAO));
        norm(B(L.small, D * 4), false);
        ds_mv(T, L.wg, DFF, D, B(bDsXh), D, B(bDsG), DFF, true);
        par();
        ds_mv(T, L.wu, DFF, D, B(bDsXh), D, B(bDsU), DFF, false);
        CountArgs ca{(uint32_t) (T * DFF), 1, 0, 0};
        threads("ds_act", ca, {B(bDsG), B(bDsU), B(bDsAct)}, (size_t) T * DFF, 1);
        ds_mv(T, L.wd, D, DFF, B(bDsAct), DFF, B(bDsAO), D, true);
        add(B(bDsAO));
    }
    norm(B(dsSmall, dsoOutN * 4), true);
    if (dsOutN4) mm4_tile(T, B(dsOutN4), (uint32_t) hp.vocab, D, B(bDsXh), D, B(bDsBase), (uint32_t) hp.vocabPadded);
    else if (bOutQ8) mm8_tile(T, B(bOutQ8), (uint32_t) hp.vocab, D, B(bDsXh), D, B(bDsBase), (uint32_t) hp.vocabPadded);
    else mmv("m_mv_h_h", T, B(bOut), (uint32_t) hp.vocab, D, B(bDsXh), D, B(bDsBase), (uint32_t) hp.vocabPadded);
    // Markov head: one block position after the other, each conditioned on the token just chosen.
    // Once probs[0] (running joint probability) drops below draftMin, remaining steps exit early on GPU.
    const uint32_t nch = ((uint32_t) hp.vocab + 1023) / 1024;
    const char * w2Kern = dsUseN4 ? "ds_w2_col_n4" : "ds_w2_col_q8";
    for (int i = 1; i <= kmax; ++i) {
        DsStepArgs sa{(uint32_t) i, (uint32_t) hp.vocab, D, dsCap, draftMin, 0, 0, 0};
        threads("ds_joint_in", sa, {B(bDsState), B(dsW1), B(bDsTok), B(bDsH), B(bDsFrnn, (size_t) fs * D * 4), B(bDsProb), B(bDsU5)}, 2 * 256 + 2 * D, 1);
        groups("ds_joint_mv", sa, {B(dsJoint), B(bDsU5), B(bDsProb), B(bDsJ)}, (3 * 256) / 2, 1, 32);
        threads("ds_gate", sa, {B(bDsJ), B(dsSmall, dsoJB * 4), B(bDsProb), B(bDsState), B(bDsMarkov)}, 256, 1);
        DsStepArgs sc{(uint32_t) i, (uint32_t) hp.vocab, (uint32_t) hp.vocabPadded, dsCap, draftMin, 0, 0, 0};
        groups(w2Kern, sc, {B(dsW2N4), B(bDsMarkov), B(bDsBase), B(dsSmall, dsoW2B * 4), B(bDsProb), B(bDsArg)}, nch, 1, 128);
        groups("ds_pick", sc, {B(bDsArg), B(bDsTok), B(bDsProb)}, 1, 1, 32);
    }
    flush(true);
    const uint32_t * tk = (const uint32_t *) bDsTok.contents;
    const float * pr = (const float *) bDsProb.contents;
    for (int i = 0; i < kmax; ++i) { out[i] = (int32_t) tk[i + 1]; prob[i] = pr[i + 1]; }
    ++statDraftCalls;
    return kmax;
}

// End a multi-token pass: keep the conv state of the tokens that were accepted.
void EngineImpl::settle() {
    if (dsLastFromModel && specN > 1) {
        const int acc = specRow;
        dsEmaAcc = 0.7f * dsEmaAcc + 0.3f * (float) acc;
        const float minEma = (int) seq.size() >= 16384 ? 0.50f : 0.75f;
        if (acc >= 1) {
            dsBackoff = 0;
            dsSkipLeft = 0;
        } else if (dsEmaAcc < minEma) {
            dsBackoff = std::min(8, dsBackoff ? dsBackoff * 2 : 4);
            dsSkipLeft = dsBackoff;
        }
        dsLastFromModel = false;
    }
    if (convPending) {
        flush(true);
        const size_t bytes = visits.size() * (hp.NCONV - 1) * CH * 4;
        memcpy(convSt[convCur].contents, (const char *) bConvVar.contents + (size_t) specRow * bytes, bytes);
        convPending = false;
    }
    specN = 0;
}

static inline uint64_t ng_hash(const int32_t * t, int n) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; ++i) { h ^= (uint32_t) t[i]; h *= 1099511628211ull; h ^= h >> 29; }
    return h;
}

// index 3-gram and 6-gram windows of the sequence into 8-position recency rings (6-gram avoids collisions on long code)
void EngineImpl::ng_sync() {
    const int n = (int) seq.size();
    if (n < ngIndexed) { ngLast.clear(); ngLast6.clear(); ngIndexed = 0; }
    for (int e = std::max(ngIndexed, 3); e <= n; ++e) {
        if (e > ngIndexed) {
            NgRing & rg = ngLast[ng_hash(seq.data() + e - 3, 3)];
            rg.pos[rg.head] = e;
            rg.head = (rg.head + 1) & 7;
            if (rg.len < 8) ++rg.len;
            if (e >= 6) {
                NgRing & rg6 = ngLast6[ng_hash(seq.data() + e - 6, 6)];
                rg6.pos[rg6.head] = e;
                rg6.head = (rg6.head + 1) & 7;
                if (rg6.len < 8) ++rg6.len;
            }
        }
    }
    ngIndexed = n;
}

// Drafts for the tokens after `token` (about to be appended): check 6-gram ring first (immune to common
// 3-gram collisions in large codebases), then fall back to the 3-gram ring; pick longest backward match.
int EngineImpl::ng_draft(int32_t token, int32_t * out, int maxn, int minLen) {
    const int req = minLen > 0 ? minLen : ngMin;
    const int n = (int) seq.size();
    if (maxn <= 0 || n + 1 < req) return 0;
    ng_sync();
    auto search = [&](const std::unordered_map<uint64_t, NgRing> & tbl, int NG) -> int {
        if (n + 1 < NG) return -1;
        int32_t tail[6];
        for (int i = 0; i < NG - 1; ++i) tail[i] = seq[n - (NG - 1) + i];
        tail[NG - 1] = token;
        auto it = tbl.find(ng_hash(tail, NG));
        if (it == tbl.end()) return -1;
        const NgRing & rg = it->second;
        int bestE = -1, bestLen = req - 1;
        for (int slot = 0; slot < rg.len; ++slot) {
            const int e = rg.pos[(rg.head - 1 - slot) & 7];
            if (e >= n || e < NG) continue;
            int len = 0;
            while (len < 32 && e - 1 - len >= 0) {
                const int32_t a = seq[e - 1 - len];
                const int32_t b = len == 0 ? token : seq[n - len];
                if (a != b) break;
                ++len;
            }
            if (len > bestLen) { bestLen = len; bestE = e; }
        }
        return bestE;
    };
    int bestE = search(ngLast6, 6);
    if (bestE < 0 && req < 6) bestE = search(ngLast, 3);
    if (bestE < 0) return 0;
    int k = 0;
    while (k < maxn && bestE + k < n) { out[k] = seq[bestE + k]; ++k; }
    return k;
}

void EngineImpl::set_image(int image, std::vector<float> rows) {
    if (image < 0 || image >= kMaxImages || rows.empty() || rows.size() % (size_t) hp.D || rows.size() / (size_t) hp.D > (size_t) kMaxImageRows)
        throw std::runtime_error("engine: bad image embedding");
    std::lock_guard<std::mutex> lk(imgMu);
    images[image] = std::make_shared<const std::vector<float>>(std::move(rows));
}

void EngineImpl::drop_image(int image) {
    std::lock_guard<std::mutex> lk(imgMu);
    images.erase(image);
}

// Copies the embedding rows of the image tokens of a batch into bImg (row n of the batch -> row n).
// Returns false when the batch has none.
bool EngineImpl::stage_images(const int32_t * toks, int N) {
    bool any = false;
    for (int n = 0; n < N && !any; ++n) any = is_image_token(toks[n]);
    if (!any) return false;
    const size_t D = hp.D;
    if (!bImg) { flush(true); bImg = new_buf((size_t) NB_ * D * 4, true); }
    std::lock_guard<std::mutex> lk(imgMu);
    float * dst = (float *) bImg.contents;
    for (int n = 0; n < N; ++n) {
        if (!is_image_token(toks[n])) continue;
        const int64_t code = -(int64_t) toks[n] - 1;
        const int image = (int) (code / kMaxImageRows);
        const size_t row = (size_t) (code % kMaxImageRows);
        auto it = images.find(image);
        if (it == images.end() || (row + 1) * D > it->second->size()) throw std::runtime_error("engine: the prompt refers to an image that is not loaded");
        memcpy(dst + (size_t) n * D, it->second->data() + row * D, D * 4);
    }
    return true;
}

void EngineImpl::forward_batch(const int32_t * toks, int N, int pos0, bool wantLogits) {
    const size_t D = hp.D, DQ = hp.NH * hp.DH, DKV = hp.NKV * hp.DH;
    const size_t nbStride = (size_t) NB_ * D;
    ensure_kv(pos0 + N);
    wantConcurrent = true;
    const bool hasImg = stage_images(toks, N);
    memcpy(bTok.contents, toks, (size_t) N * 4);

    if (profOn) { flush(true); profT = now_s(); }
    EmbedArgs ea{(uint32_t) N, hp.eps};
    groups("k_embed", ea, {B(bTok), B(bEmb), B(bGlobalSmall, oTokNorm * 4), B(hasImg ? bImg : bCur), B(bCur)}, N, 1, 288);

    std::vector<uint32_t> blocks;   // NB slots of the mixed block inputs
    const uint32_t bankSlot = 4;
    id<MTLBuffer> stIn = convSt[convCur], stOut = convSt[1 - convCur];
    const float invsStatic = 1.0f / sqrtf((float) hp.NCONV + 1.0f), invsDyn = 1.0f / sqrtf(2.0f * hp.NCONV + 1.0f);
    const float qscale = 1.0f / sqrtf((float) D);

    auto mix = [&](B curB, const std::vector<uint32_t> & slots, B queries, int nq, int mode, B normw, uint32_t wStride,
                   B outH, B outF, bool wantF32) {
        MixArgs a{};
        a.N = N; a.nStates = (uint32_t) slots.size(); a.nq = nq; a.mode = mode;
        a.slot0 = slots.size() > 0 ? slots[0] : 0; a.slot1 = slots.size() > 1 ? slots[1] : 0;
        a.slot2 = slots.size() > 2 ? slots[2] : 0; a.slot3 = slots.size() > 3 ? slots[3] : 0;
        a.nbStride = (uint32_t) nbStride; a.outStride = (uint32_t) nbStride; a.wantF32 = wantF32;
        a.eps = hp.eps; a.mixEps = 1e-6f; a.qscale = qscale; a.wStride = wStride; a.scStride = (uint32_t) NB_;
        fc[0] = a.nStates; fc[1] = a.nq; fc[2] = a.mode; fc[3] = 0; fcOn = true;
        groups("k_mix_norm", a, {curB, B(bNB), queries, normw, outH, outF}, N, 1, 288);
    };
    auto mix_i8 = [&](B curB, const std::vector<uint32_t> & slots, B queries, int nq, int mode, B normw, uint32_t wStride,
                      B dstQ, B dstS, B outF, bool wantF32) {
        MixArgs a{};
        a.N = N; a.nStates = (uint32_t) slots.size(); a.nq = nq; a.mode = mode;
        a.slot0 = slots.size() > 0 ? slots[0] : 0; a.slot1 = slots.size() > 1 ? slots[1] : 0;
        a.slot2 = slots.size() > 2 ? slots[2] : 0; a.slot3 = slots.size() > 3 ? slots[3] : 0;
        a.nbStride = (uint32_t) nbStride; a.outStride = (uint32_t) nbStride; a.wantF32 = wantF32;
        a.eps = hp.eps; a.mixEps = 1e-6f; a.qscale = qscale; a.wStride = wStride; a.scStride = (uint32_t) NB_;
        fc[0] = a.nStates; fc[1] = a.nq; fc[2] = a.mode; fc[3] = 0; fcOn = true;
        groups("k_mix_norm_i8", a, {curB, B(bNB), queries, normw, dstQ, dstS, outF}, N, 1, 192);
    };

    auto copy_f32 = [&](B src, B dst) {
        CountArgs a{(uint32_t) (N * D), 1, 0, 0};
        threads("d_copy", a, {src, dst}, (size_t) N * D, 1);
    };
    auto copy_f16 = [&](B src, B dst) {
        CountArgs a{(uint32_t) ((size_t) N * D / 2), 1, 0, 0};
        threads("d_copy", a, {src, dst}, (size_t) N * D / 2, 1);
    };

    for (size_t v = 0; v < visits.size(); ++v) {
        const int il = visits[v].layer, pass = visits[v].pass;
        const LayerW & L = layers[il];
        const bool looped = L.loop && pass > 0;
        const size_t stOff = v * (hp.NCONV - 1) * CH * 4;

        if (L.loop && il == hp.loopStart) {
            if (pass == 0) {
                copy_f32(B(bCur), B(bPrelude));
            } else {
                // bank of the previous pass: its second core block (slot 2) and its output
                copy_f16(B(bNB, 2 * nbStride * 2), B(bNB, bankSlot * nbStride * 2));
                par();
                copy_f32(B(bCur), B(bBankOut));
                copy_f32(B(bPrelude), B(bCur));
                blocks.assign(1, 0u);
            }
        }
        const bool tapped = dsOn && ds_tap((int) v, N, B(bCur));
        if (looped) {
            if (tapped) par();
            mix(B(bBankOut), {bankSlot}, B(L.small, L.oMsgQ * 4), 4, 2, B(L.small), 0, B(bMsgs), B(bXff32), false);
        }

        // ---- attention inputs
        bool sameInputs = true;
        const bool attnI8 = fastPrefill && L.attnI8 != nil;
        if (!L.hasAttnResQ) {
            if (tapped || looped) par();
            if (attnI8) mix_i8(B(bCur), {}, B(L.small), 1, 0, B(L.small, L.oNormQ * 4), 0, B(bXinI8), B(bXinSc), B(bXff32), false);
            else mix(B(bCur), {}, B(L.small), 1, 0, B(L.small, L.oNormQ * 4), 0, B(bXin), B(bXff32), false);
        } else if (!looped) {
            if (tapped) par();
            const int nq = L.swa ? 1 : 3;
            if (attnI8) mix_i8(B(bCur), blocks, B(L.small, L.oAttnResQ * 4), nq, 1, B(L.small, L.oNormQ * 4), L.swa ? 0 : (uint32_t) D,
                               B(bXinI8), B(bXinSc), B(bXff32), false);
            else mix(B(bCur), blocks, B(L.small, L.oAttnResQ * 4), nq, 1, B(L.small, L.oNormQ * 4), L.swa ? 0 : (uint32_t) D,
                     B(bXin), B(bXff32), false);
            sameInputs = L.swa;
        } else {
            par();
            const int nq = L.swa ? 1 : 3;
            mix(B(bCur), blocks, B(L.small, L.oAttnResQ * 4), nq, 2, B(L.small), 0, B(bMixed), B(bXff32), false);
            const size_t normOff[3] = {L.oNormQ, L.oNormK, L.oNormV};
            if (attnI8) {
                control_attn3_i8(N, L, B(bMixed), L.swa ? 0u : (uint32_t) nbStride, B(bMsgs), nbStride, normOff);
            } else {
                for (int j = 0; j < 3; ++j) {
                    control(N, L, j, B(bMixed, (L.swa ? 0 : j) * nbStride * 2), B(bMsgs, j * nbStride * 2), normOff[j],
                            B(bXin, j * nbStride * 2), false);
                }
            }
            sameInputs = false;
        }

        prof("mix/ctrl");
        // ---- projections (bXinI8/bXinSc already populated by fused mix_i8/control_attn3_i8)
        if (attnI8) {
            if (sameInputs) {
                gemm_i8(B(bXinI8), B(bXinSc), B(L.attnI8), B(L.attnSc), B(bP), N, PW, (uint32_t) D, (uint32_t) D, PW);
            } else {
                const uint32_t dyn = L.swa ? 0 : hp.NKV * hp.NCONV;
                gemm_i8(B(bXinI8), B(bXinSc), B(L.attnI8), B(L.attnSc), B(bP), N, kCol, (uint32_t) D, (uint32_t) D, PW);
                par();
                gemm_i8(B(bXinI8, nbStride), B(bXinSc, (size_t) NB_ * 4), B(L.attnI8, (size_t) kCol * D), B(L.attnSc, (size_t) kCol * 4),
                        B(bP, kCol * 4), N, (uint32_t) DKV + dyn, (uint32_t) D, (uint32_t) D, PW);
                par();
                gemm_i8(B(bXinI8, 2 * nbStride), B(bXinSc, 2 * (size_t) NB_ * 4), B(L.attnI8, (size_t) vCol * D), B(L.attnSc, (size_t) vCol * 4),
                        B(bP, vCol * 4), N, (uint32_t) DKV + dyn, (uint32_t) D, (uint32_t) D, PW);
            }
        } else if (sameInputs) {
            gemm("k_gemm_hh_f", B(bXin), B(L.attn), B(bP), N, PW, (uint32_t) D, (uint32_t) D, PW);
        } else {
            const uint32_t dyn = L.swa ? 0 : hp.NKV * hp.NCONV;
            gemm("k_gemm_hh_f", B(bXin), B(L.attn), B(bP), N, kCol, (uint32_t) D, (uint32_t) D, PW);
            par();
            gemm("k_gemm_hh_f", B(bXin, nbStride * 2), B(L.attn, (size_t) kCol * D * 2), B(bP, kCol * 4), N,
                 (uint32_t) DKV + dyn, (uint32_t) D, (uint32_t) D, PW);
            par();
            gemm("k_gemm_hh_f", B(bXin, 2 * nbStride * 2), B(L.attn, (size_t) vCol * D * 2), B(bP, vCol * 4), N,
                 (uint32_t) DKV + dyn, (uint32_t) D, (uint32_t) D, PW);
        }

        prof("gemm_attn");
        // ---- Q / R / K / V post-processing, caches, conv state (5-way parallel)
        PrepQArgs pq{(uint32_t) N, (uint32_t) pos0, PW, qCol, rCol, hp.qkClip, hp.relClip, hp.logAlpha, hp.logFloor, L.swa ? 0u : 1u,
                     1.0f / sqrtf((float) hp.DH), 0, 0, 0, 0, 0};
        groups("m_prep_q", pq, {B(bP), B(L.small, L.oQClip * 4), B(L.small, L.oRClip * 4), B(bQh), B(bRc)}, hp.NH, N, 32);
        const uint32_t slotMask = L.swa ? swaCap - 1 : 0xffffffffu;
        PrepKVArgs pk{};
        pk.N = N; pk.pos0 = pos0; pk.PW = PW; pk.col = kCol; pk.dynCol = kDynCol; pk.useDyn = L.swa ? 0 : 1; pk.goff = 0; pk.isV = 0;
        pk.thr = hp.qkClip; pk.eps = hp.eps; pk.invs = L.swa ? invsStatic : invsDyn; pk.slotMask = slotMask; pk.stStride = CH;
        par();
        groups("m_prep_kv", pk, {B(bP), B(L.small, L.oKConv * 4), B(stIn, stOff), B(kvK[v])}, hp.NKV, N, 32);
        PrepKVArgs pv = pk;
        pv.col = vCol; pv.dynCol = vDynCol; pv.goff = (uint32_t) DKV; pv.isV = 1;
        par();
        groups("m_prep_kv", pv, {B(bP), B(L.small, L.oVConv * 4), B(stIn, stOff), B(kvV[v])}, hp.NKV, N, 32);
        // new conv state; a multi-token pass stores the state after every prefix instead (see settle())
        auto conv_state = [&](ConvArgs cv, B X, size_t C) {
            if (!miniMode) { threads("k_conv_state", cv, {X, B(stIn, stOff), B(stOut, stOff)}, C, hp.NCONV - 1); return; }
            cv.mode = (uint32_t) (visits.size() * (hp.NCONV - 1) * CH);
            id<MTLComputePipelineState> ps;
            enc_setup("k_conv_state_var", cv, {X, B(stIn, stOff), B(bConvVar, stOff)}, &ps);
            [enc dispatchThreads:MTLSizeMake(C, hp.NCONV - 1, N) threadsPerThreadgroup:MTLSizeMake(std::min<size_t>(ps.threadExecutionWidth, C), 1, 1)];
        };
        ConvArgs cs{(uint32_t) N, (uint32_t) DKV, 0, 0, 0, PW, kCol, CH};
        par();
        conv_state(cs, B(bP), DKV);
        cs.goff = (uint32_t) DKV; cs.xcol = vCol;
        par();
        conv_state(cs, B(bP), DKV);
        if (opt.kv8 && !L.swa) {
            KV8Args ka{(uint32_t) pos0, (uint32_t) N, 0, 0};
            groups("k_kv_q8", ka, {B(kvK[v]), B(kvK8[v])}, hp.NKV, N, 32);
            par();
            groups("k_kv_q8", ka, {B(kvV[v]), B(kvV8[v])}, hp.NKV, N, 32);
        }

        prof("prep_qkv");
        // ---- GQA-grouped attention with fused relative-position bias (no bT table)
        // Overlap expanding uncached guW into 1 GB INT8 scratch with attention when using the INT8 MoE path
        if (!miniMode && useMoeI8 && !L.guI8 && N >= i8MinN) {
            id<MTLBuffer> guW = L.guNV ? L.guNV : (L.guP ? L.guP : (L.guQ8 ? L.guQ8 : L.guH));
            XHadArgs xgu{(uint32_t) (2 * hp.FF), (uint32_t) D, 0, 1u};
            fc[0] = fc[1] = fc[3] = 0; fc[2] = L.guMF; fcOn = true;
            groups("k_xhad1", xgu, {B(guW), B(bActiveExps), B(bXguI8), B(bXguSc)}, 2 * hp.FF, (size_t) hp.NEXP, 192);
            par();
        }
        AttnArgs aa{(uint32_t) N, (uint32_t) pos0, L.swa ? 1u : 0u, slotMask, (uint32_t) hp.window, (uint32_t) hp.extent,
                    1.0f / sqrtf((float) hp.DH), PW, sinkCol, gateCol, 0, 0};
        if (miniMode && !L.swa) {
            // long linear cache: one read for all tokens of the pass
            const int nCh = (pos0 + N + MINI_CHUNK - 1) / MINI_CHUNK;
            MAttnArgs ma{(uint32_t) N, (uint32_t) pos0, (uint32_t) nCh, MINI_CHUNK, (uint32_t) hp.extent, PW, sinkCol, gateCol, 0, 0xffffffffu, 0, 0, 0, 0, 0, 0};
            groups("m_attn_chunk", ma, {B(bQh), B(kvK[v]), B(kvV[v]), B(bRc), B(L.small, L.oRelBias * 4), B(bMAttn)}, nCh, hp.NKV, 256);
            groups("m_attn_merge", ma, {B(bMAttn), B(bP), B(bO)}, hp.NH, N, 32);
        } else if (L.swa || N < 512) {
            // SWA / short batches: AQ=32 (20 KB TG mem, higher occupancy + 2x grid parallelism)
            groups("k_attn_mpp_32", aa, {B(bQh), B(kvK[v]), B(kvV[v]), B(bRc), B(L.small, L.oRelBias * 4), B(bP), B(bO)},
                   hp.NH, (N + 31) / 32, 256);
        } else {
            // Long-context full attention: AQ=64 halves K/V reads across all 18 heads
            groups("k_attn_mpp", aa, {B(bQh), B(kvK[v]), B(kvV[v]), B(bRc), B(L.small, L.oRelBias * 4), B(bP), B(bO)},
                   hp.NH, (N + 63) / 64, 256);
        }
        prof(L.swa ? "attn_swa" : "attn_full");
        if (fastPrefill && L.woI8) {
            had_quant_h(B(bO), (uint32_t) N, (uint32_t) DQ, (uint32_t) DQ, B(bOI8), B(bOSc));
            gemm_i8(B(bOI8), B(bOSc), B(L.woI8), B(L.woSc), B(bAO), N, (uint32_t) D, (uint32_t) DQ, (uint32_t) DQ, (uint32_t) D);
        } else {
            gemm("k_gemm_hh_f", B(bO), B(L.wo), B(bAO), N, (uint32_t) D, (uint32_t) DQ, (uint32_t) DQ, (uint32_t) D);
        }
        // ---- residual; the first layer of a block starts a new stream and stores the old one
        const bool blockStart = il % hp.blockSize == 0;
        if (blockStart) {
            par();   // overlap k_norm_store(bCur -> bNB) with wo GEMM
            const uint32_t slot = (uint32_t) (il / hp.blockSize);
            NormArgs na{(uint32_t) N, 1e-6f};
            groups("k_norm_store", na, {B(bCur), B(bNB, slot * nbStride * 2)}, N, 1, 288);
            blocks.push_back(slot);
        }
        prof("gemm_wo");
        ConvArgs ca{(uint32_t) N, (uint32_t) D, (uint32_t) (2 * DKV), blockStart ? 0u : 1u, invsStatic, (uint32_t) D, 0, CH};
        threads("k_conv_residual", ca, {B(bAO), B(L.small, L.oAConv * 4), B(stIn, stOff), B(bCur)}, D / 4, (N + 7) / 8);
        par();
        conv_state(ca, B(bAO), D);

        prof("post_attn");
        // ---- MoE feed-forward: fuse 1-pass Hadamard-INT8 directly into mix/ctrl when using the INT8 MoE path
        const bool moeI8 = !miniMode && useMoeI8 && (L.guI8 ? (N >= 768) : (N >= i8MinN));
        if (!looped) {
            if (moeI8) mix_i8(B(bCur), blocks, B(L.small, L.oFfnResQ * 4), 1, 1, B(L.small, L.oFfnNorm * 4), 0, B(bXinI8), B(bXinSc), B(bXff32), true);
            else mix(B(bCur), blocks, B(L.small, L.oFfnResQ * 4), 1, 1, B(L.small, L.oFfnNorm * 4), 0, B(bXin), B(bXff32), true);
        } else {
            mix(B(bCur), blocks, B(L.small, L.oFfnResQ * 4), 1, 2, B(L.small), 0, B(bMixed), B(bXff32), false);
            if (moeI8) control_i8(N, L, 3, B(bMixed), B(bMsgs, 3 * nbStride * 2), L.oFfnNorm, B(bXinI8), B(bXinSc), true);
            else control(N, L, 3, B(bMixed), B(bMsgs, 3 * nbStride * 2), L.oFfnNorm, B(bXin), true);
        }
        prof("mix/ctrl");
        if (miniMode) moe_mini(N, L);
        else moe(N, L, moeI8);
        ConvArgs cf{(uint32_t) N, (uint32_t) D, (uint32_t) (2 * DKV + D), 1, invsStatic, (uint32_t) D, 0, CH};
        threads("k_conv_residual", cf, {B(bY), B(L.small, L.oFConv * 4), B(stIn, stOff), B(bCur)}, D / 4, (N + 7) / 8);
        par();
        conv_state(cf, B(bY), D);
        prof("post_ffn");
        if (!profOn && commitEvery > 0 && (v + 1) % (size_t) commitEvery == 0 && v + 1 < visits.size()) commit_cb();
    }

    if (miniMode) {
        // logits of every row
        mix(B(bCur), blocks, B(bGlobalSmall, oOutResQ * 4), 1, 1, B(bGlobalSmall, oOutNorm * 4), 0, B(bXin), B(bXff32), false);
        gemm("k_gemm_hh_f", B(bXin), B(bOut), B(bLogitsM), N, (uint32_t) hp.vocab, (uint32_t) D, (uint32_t) D, (uint32_t) hp.vocabPadded);
        if (hp.softcap > 0) {
            CountArgs sc{(uint32_t) (N * hp.vocabPadded), 1, hp.softcap, 0};
            threads("k_softcap", sc, {B(bLogitsM)}, (size_t) N * hp.vocabPadded, 1);
        }
        flush(true);
        prof("logits");
        return;   // the conv state stays with the caller's choice of prefix
    }
    if (wantLogits || dsOn) {
        mix(B(bCur), blocks, B(bGlobalSmall, oOutResQ * 4), 1, 1, B(bGlobalSmall, oOutNorm * 4), 0, B(bXin), B(bXff32), true);
        if (dsOn) {
            ds_tap((int) visits.size(), N, B(bXff32));
            ds_inject(N, pos0);
        }
    }
    if (wantLogits) {
        DLogitArgs la{(uint32_t) hp.vocab, hp.softcap};
        if (bOutN4) {
            groups("d_logits_n4", la, {B(bOutN4), B(bXff32, (size_t) (N - 1) * D * 4), B(bLogits)}, (hp.vocab + 3) / 4, 1, 32);
        } else if (bOutQ8) {
            groups("d_logits_q8", la, {B(bOutQ8), B(bXff32, (size_t) (N - 1) * D * 4), B(bLogits)}, (hp.vocab + 3) / 4, 1, 32);
        } else {
            gemm("k_gemm_hh_f", B(bXin, (size_t) (N - 1) * D * 2), B(bOut), B(bLogits), 1, (uint32_t) hp.vocab, (uint32_t) D, (uint32_t) D,
                 (uint32_t) hp.vocabPadded);
            if (hp.softcap > 0) {
                CountArgs sc{(uint32_t) hp.vocab, 1, hp.softcap, 0};
                threads("k_softcap", sc, {B(bLogits)}, hp.vocab, 1);
            }
        }
    }
    flush(true);
    prof("logits");
    convCur = 1 - convCur;
}

void EngineImpl::prof_report(const char * what, int n) {
    if (!profOn) return;
    double tot = 0;
    for (auto & kv : profAcc) tot += kv.second;
    fprintf(stderr, "[prof] %s: %d tokens, %.1f ms\n", what, n, tot * 1e3);
    std::vector<std::pair<double, std::string>> v;
    for (auto & kv : profAcc) v.push_back({kv.second, kv.first});
    std::sort(v.rbegin(), v.rend());
    for (auto & e : v) fprintf(stderr, "[prof]   %-14s %8.2f ms  %5.1f%%\n", e.second.c_str(), e.first * 1e3, 100 * e.first / tot);
    profAcc.clear();
}

// ----------------------------------------------------------------------------------------------------
bool EngineImpl::set_prompt(const std::vector<int32_t> & tokens, const std::function<bool(int, int)> & progress) {
    if (tokens.empty()) throw std::runtime_error("engine: empty prompt");
    if ((int) tokens.size() > opt.max_ctx) throw std::runtime_error("engine: prompt exceeds the context limit");
    @autoreleasepool {
    touch_use();
    const double t0 = now_s();
    flush(true);
    settle();
    expire_stash();
    dsEmaAcc = 1.5f; dsSkipLeft = 0; dsBackoff = 0; dsLastFromModel = false;
    tm = EngineTimings{};
    struct MatchInfo {
        size_t common = 0;
        size_t usable = 0;
        int ckIdx = -1;
        bool exactLogits = false;
        bool beyond = false;   // session has checkpoints strictly past `usable` (live diverged branch)
    };
    auto eval_match = [&](const std::vector<int32_t> & sq, const std::vector<Checkpoint> & cks, bool allowLight) -> MatchInfo {
        MatchInfo m;
        while (m.common < sq.size() && m.common < tokens.size() && sq[m.common] == tokens[m.common]) ++m.common;
        if (m.common == tokens.size()) {
            for (int i = (int) cks.size() - 1; i >= 0; --i) {
                const auto & ck = cks[i];
                if (ck.pos == (int) m.common && !ck.logits.empty() && (ck.full || (allowLight && light_valid(ck.pos)))) {
                    m.usable = m.common;
                    m.ckIdx = i;
                    m.exactLogits = true;
                    break;
                }
            }
        }
        if (m.ckIdx < 0 && m.common > 0) {
            const int lim = (int) std::min(m.common, tokens.size() - 1);
            for (int i = (int) cks.size() - 1; i >= 0; --i) {
                const auto & ck = cks[i];
                if (ck.pos <= lim && (ck.full || (allowLight && light_valid(ck.pos)))) {
                    m.usable = (size_t) ck.pos;
                    m.ckIdx = i;
                    break;
                }
            }
        }
        if (m.ckIdx >= 0) {
            for (const auto & ck : cks) {
                if (ck.promptEnd && ck.pos > (int) m.usable) { m.beyond = true; break; }
            }
        }
        return m;
    };

    MatchInfo act = eval_match(seq, ckpts, true);
    size_t bestCommon = std::min(act.common, tokens.size() - 1);
    const int extSplitHint = promptSplitHint;
    promptSplitHint = 0;
    if (extSplitHint > 0 && (size_t) extSplitHint < tokens.size()) {
        bestCommon = std::max(bestCommon, (size_t) extSplitHint);
    }

    // Check other allocated GPU slots (read-only prefix fork — works even while another slot is active!)
    int bestSlot = -1;
    MatchInfo bestSl;
    for (int s = 0; s < maxBatchSlots; ++s) {
        if (s == activeSlot || !batchSlots[s].allocated || batchSlots[s].seq.empty()) continue;
        MatchInfo sm = eval_match(batchSlots[s].seq, batchSlots[s].ckpts, false);
        bestCommon = std::max(bestCommon, std::min(sm.common, tokens.size() - 1));
        const size_t curBest = bestSlot >= 0 ? bestSl.usable : act.usable;
        const bool curExact = bestSlot >= 0 ? bestSl.exactLogits : act.exactLogits;
        if (sm.usable > curBest || (sm.usable == curBest && sm.exactLogits && !curExact)) {
            bestSlot = s;
            bestSl = sm;
        }
    }

    // Check stashed sessions for an even better prefix match
    size_t bestIdx = stash.size();
    MatchInfo bestSt;
    for (size_t i = 0; i < stash.size(); ++i) {
        MatchInfo st = eval_match(stash[i].seq, stash[i].ckpts, false);
        bestCommon = std::max(bestCommon, std::min(st.common, tokens.size() - 1));
        const size_t curBest = bestIdx < stash.size() ? bestSt.usable : (bestSlot >= 0 ? bestSl.usable : act.usable);
        const bool curExact = bestIdx < stash.size() ? bestSt.exactLogits : (bestSlot >= 0 ? bestSl.exactLogits : act.exactLogits);
        if (st.usable > curBest || (st.usable == curBest && st.exactLogits && !curExact)) {
            bestIdx = i;
            bestSt = st;
        }
    }

    if (bestIdx < stash.size()) {
        SavedSession chosen = std::move(stash[bestIdx]);
        stash.erase(stash.begin() + bestIdx);
        if (!seq.empty()) stash_current();
        if (bestSt.beyond) {
            // Non-destructive fork: preserve `chosen` in stash while cloning its shared prefix [0..usable)
            fork_from_stash(chosen, (int) bestSt.usable, (int) tokens.size(), bestSt.exactLogits);
            chosen.lastUsed = now_s();
            stash_insert(std::move(chosen));
            if (bestSt.exactLogits && seq.size() == tokens.size()) {
                tm.prompt_cached = (int) seq.size();
                tm.prompt_ms = (now_s() - t0) * 1e3;
                return true;
            }
        } else {
            restore_stash(std::move(chosen), (int) tokens.size());
        }
        act = eval_match(seq, ckpts, true);
    } else if (bestSlot >= 0) {
        if (!seq.empty()) stash_current();
        if (fork_from_slot(batchSlots[bestSlot], (int) bestSl.usable, (int) tokens.size(), bestSl.exactLogits)) {
            if (bestSl.exactLogits && seq.size() == tokens.size()) {
                tm.prompt_cached = (int) seq.size();
                tm.prompt_ms = (now_s() - t0) * 1e3;
                return true;
            }
        }
        act = eval_match(seq, ckpts, true);
    }

    const size_t common = act.common;
    // the same prompt again (regenerate): the prompt-end checkpoint carries its logits
    if (common == tokens.size() && act.exactLogits) {
        if (act.beyond && active_stash_bytes() <= maxStashBytes) {
            upgrade_checkpoint_to_full(act.ckIdx);
            ckpts[act.ckIdx].pinned = true;
            if (stash_current()) {
                fork_from_stash(stash.back(), (int) common, (int) tokens.size(), true);
                tm.prompt_cached = (int) common;
                tm.prompt_ms = (now_s() - t0) * 1e3;
                return true;
            }
        }
        if (restore_checkpoint((int) common, true)) {
            tm.prompt_cached = (int) common;
            tm.prompt_ms = (now_s() - t0) * 1e3;
            return true;
        }
    }
    // otherwise at least the last prompt token must be evaluated to produce logits
    const size_t keep = std::min(common, tokens.size() - 1);
    if (keep < seq.size()) {
        const double tr = now_s();
        if (act.usable == 0) {
            stash_current();
        } else if (act.beyond && active_stash_bytes() <= maxStashBytes) {
            // Active session has diverged prompts beyond `usable`: stash it intact and fork the shared prefix
            upgrade_checkpoint_to_full(act.ckIdx);
            ckpts[act.ckIdx].pinned = true;
            if (stash_current()) {
                fork_from_stash(stash.back(), (int) act.usable, (int) tokens.size(), false);
            }
        } else if (!restore_checkpoint((int) keep)) {
            stash_current();
        }
        if (opt.verbose) fprintf(stderr, "engine: rollback %zu -> %zu tokens (common prefix %zu) in %.1f ms\n",
                                 (size_t) hiWater, seq.size(), common, (now_s() - tr) * 1e3);
    }
    const size_t start = seq.size();
    activeFinishedStop = false;
    const int total = (int) (tokens.size() - start);
    tm.prompt_cached = (int) start;
    // If this prompt shares a substantial un-checkpointed prefix (>= 512 tok) with an existing session
    // and has a real diverged suffix (>= 64 tok), split prefill at `bestCommon` to pin a full checkpoint
    // there so subsequent parallel subagents sharing the same prefix get a 100% prefix cache hit.
    const size_t minSuffix = extSplitHint > 0 ? 1 : 64;
    const int splitPos = (bestCommon > start && bestCommon - start >= 512 && tokens.size() - bestCommon >= minSuffix)
                       ? (int) bestCommon : 0;
    // Pre-size full-attention & DSpark KV caches once for the whole prompt (avoids 8K->16K->32K->64K reallocs)
    if (total > 0) ensure_kv((int) tokens.size());
    int done = 0;
    while (done < total) {
        const int curPos = (int) seq.size();
        int chunk = total - done;
        if (splitPos > 0 && curPos < splitPos) chunk = std::min(chunk, splitPos - curPos);
        // short prompt tails (<= 8 tokens, no images): use forward_mini (1 KV read) when allocated,
        // otherwise single-token decode
        bool noImg = chunk <= MINI_MAX;
        for (int i = 0; i < chunk && noImg; ++i) noImg = !is_image_token(tokens[start + done + i]);
        const bool viaMini = noImg && chunk >= 2 && bConvVar != nil;
        const bool viaDecode = noImg && !viaMini;
        const int n = viaMini ? chunk : (viaDecode ? 1 : std::min(NB_, chunk));
        const bool last = done + n == total;
        const double tb = now_s();
        if (viaMini) {
            forward_mini(tokens.data() + start + done, n, (int) seq.size());
            specRow = n - 1;
            convPending = true;
            settle();
            if (last) memcpy(bLogits.contents, (const float *) bLogitsM.contents + (size_t) (n - 1) * hp.vocabPadded, (size_t) hp.vocab * 4);
        } else if (viaDecode) {
            decode_token(tokens[start + done], (int) seq.size());
        } else {
            forward_batch(tokens.data() + start + done, n, (int) seq.size(), last);
        }
        seq.insert(seq.end(), tokens.begin() + start + done, tokens.begin() + start + done + n);
        hiWater = std::max(hiWater, (int) seq.size());
        done += n;
        prof_report(viaMini ? "mini (prompt tail)" : (viaDecode ? "decode (prompt tail)" : "prefill batch"), n);
        const double tc = now_s();
        if (last) {
            save_checkpoint(true, true);
        } else if (splitPos > 0 && (int) seq.size() == splitPos) {
            save_checkpoint(true, false, true);
        } else if (!viaDecode && !viaMini) {
            save_checkpoint((int) seq.size() - lastFullPos >= 8192, false);
        }
        if (opt.verbose) fprintf(stderr, "engine: %s %d tokens in %.1f ms, checkpoint %.1f ms\n",
                                 viaMini ? "mini-tail" : (viaDecode ? "decoded" : "batch of"), n,
                                 (tc - tb) * 1e3, (now_s() - tc) * 1e3);
        tm.prompt_tokens = done;
        tm.prompt_ms = (now_s() - t0) * 1e3;
        if (!last && progress && !progress(done, total)) return false;
    }
    tm.prompt_ms = (now_s() - t0) * 1e3;
    return true;
    }
}

void EngineImpl::append(int32_t token) {
    if ((int) seq.size() >= opt.max_ctx) throw std::runtime_error("engine: context is full");
    if (token < 0 || token >= hp.vocab) throw std::runtime_error("engine: append() takes vocabulary tokens only");
    touch_use();
    activeFinishedStop = false;
    const int pos = (int) seq.size();
    // a verified draft: its logits are already there
    if (specN && pos == specPos + specRow + 1 && specRow + 1 < specN && specTok[specRow + 1] == token) {
        ++specRow;
        ++statAccepted;
        seq.push_back(token);
        return;
    }
    settle();
    @autoreleasepool {
        int32_t toks[MINI_MAX];
        toks[0] = token;
        int n = 1;
        const int room = std::min({opt.draft, MINI_MAX - 1, opt.max_ctx - pos - 1});
        if (dsOn && room > 0) {
            // Hybrid n-gram burst: on strong verbatim context matches (>= 6 tokens), skip the DSpark GPU pass
            int ngK = 0;
            if (room >= 4) {
                ngK = ng_draft(token, toks + 1, room, 6);
                for (int i = 1; i <= ngK; ++i) if (is_image_token(toks[i])) { ngK = i - 1; break; }
            }
            if (ngK >= 4) {
                n += ngK;
            } else if (dsSkipLeft > 0) {
                --dsSkipLeft;
            } else {
                // DSpark drafts, kept while the block is likely to be accepted as a whole
                float pr[MINI_MAX];
                const int k = ds_draft(token, pos, room, toks + 1, pr);
                float joint = 1.0f;
                for (int i = 0; i < k; ++i) {
                    joint *= pr[i];
                    if (joint < draftMin) break;
                    ++n;
                }
                if (n > 1) {
                    dsLastFromModel = true;
                } else {
                    dsEmaAcc = 0.7f * dsEmaAcc;
                    const float minEma = pos >= 16384 ? 0.50f : 0.75f;
                    if (dsEmaAcc < minEma) {
                        dsBackoff = std::min(8, dsBackoff ? dsBackoff * 2 : 4);
                        dsSkipLeft = dsBackoff;
                    }
                }
                prof("draft");
            }
        } else if (opt.draft > 0) {
            n += ng_draft(token, toks + 1, room);
        }
        // INK_FORCE_MINI=n: timing aid, always run an n-token pass (drafts copied from earlier text)
        static const int forceMini = getenv("INK_FORCE_MINI") ? atoi(getenv("INK_FORCE_MINI")) : 0;
        if (forceMini > 0 && opt.draft > 0 && pos > 200) { n = forceMini; for (int i = 1; i < n; ++i) toks[i] = seq[pos - 150 + i]; }
        // drafts copied from the context stop at an image row
        for (int i = 1; i < n; ++i) if (is_image_token(toks[i])) { n = i; break; }
        if (n > 1) {
            forward_mini(toks, n, pos);
            specPos = pos; specN = n; specRow = 0;
            memcpy(specTok, toks, sizeof(int32_t) * n);
            convPending = true;
            ++statPasses;
            statDrafted += n - 1;
            hiWater = std::max(hiWater, pos + n);
            prof_report("multi-token pass", n);
        } else {
            if (useBatchDecode) forward_batch(&token, 1, pos, true);
            else decode_token(token, pos);
            ++statSingles;
            prof_report("decode", 1);
        }
    }
    seq.push_back(token);
    hiWater = std::max(hiWater, (int) seq.size());
}

EngineImpl::EngineImpl(const GGUF & gguf, const EngineOptions & o) : opt(o) {
    maxStashBytes = stash_budget(opt);
    {
        const uint64_t ram = [NSProcessInfo processInfo].physicalMemory;
        if (opt.low_mem) { maxBatchSlots = 4; ckptMax = 4; }
        else if (ram >= (96ull << 30)) { maxBatchSlots = 8; ckptMax = 6; }
        else if (ram >= (64ull << 30)) { maxBatchSlots = 6; ckptMax = 6; }
        else { maxBatchSlots = 4; ckptMax = 4; }
        static_assert(EngineOptions::kMaxParallel <= MINI_MAX, "a batched pass holds one token per slot");
        if (opt.parallel > 0) maxBatchSlots = std::min(opt.parallel, EngineOptions::kMaxParallel);
    }
    if (getenv("INK_STASH_TTL_S")) stashTtlS = std::max(0.0, atof(getenv("INK_STASH_TTL_S")));
    if (getenv("INK_STASH_STOP_TTL_S")) stashStopTtlS = std::max(0.0, atof(getenv("INK_STASH_STOP_TTL_S")));
    profOn = getenv("INK_PROF") != nullptr;
    serialEnc = getenv("INK_SERIAL") != nullptr;
    if (getenv("INK_COMMIT")) commitEvery = std::max(0, atoi(getenv("INK_COMMIT")));
    if (getenv("INK_NG_MIN")) ngMin = atoi(getenv("INK_NG_MIN"));
    if (getenv("INK_DRAFT_MIN")) draftMin = (float) atof(getenv("INK_DRAFT_MIN"));
    if (getenv("INK_I8_MIN_N")) i8MinN = atoi(getenv("INK_I8_MIN_N"));
    useBatchDecode = getenv("INK_BATCH_DECODE") != nullptr;
    dev = MTLCreateSystemDefaultDevice();
    if (!dev) throw std::runtime_error("engine: no Metal device (this server needs an Apple silicon Mac)");
    queue = [dev newCommandQueue];
    {
        MTLResidencySetDescriptor * d = [MTLResidencySetDescriptor new];
        d.label = @"inkling";
        d.initialCapacity = 512;
        NSError * err = nil;
        rset = [dev newResidencySetWithDescriptor:d error:&err];
        if (rset) [queue addResidencySet:rset];
        else if (opt.verbose) fprintf(stderr, "engine: no residency set (%s)\n", err.localizedDescription.UTF8String);
    }
    load_hparams(gguf);
    build_library();
    @autoreleasepool {
        load_weights(gguf);
        if (opt.draft > 0 && !opt.draft_model.empty()) ds_load(opt.draft_model);
        if (!opt.precise && bOut) { flush(true); drop_buf(bOut); bOut = nil; }
        rset_commit();
    }
    weightGpuBytes = (size_t) [dev currentAllocatedSize];
    alloc_state();
    // warm up: build every pipeline and fault in the scratch buffers so the first request is not slow
    {
        const double t0 = now_s();
        std::vector<int32_t> warm(96);
        for (size_t i = 0; i < warm.size(); ++i) warm[i] = (int32_t) (1000 + 37 * i);
        @autoreleasepool {
            // a batch of up to 64 tokens uses its own 8-bit matmul kernel: build it too, or the first short
            // follow-up turn pays for that
            if (fastPrefill) { forward_batch(warm.data(), 40, 0, true); reset(); }
            if (useMoeI8) {
                for (uint32_t s = 1; s <= 4; ++s) pipe_fc("k_mix_norm_i8", s, 1, 1, 0);
            }
            forward_batch(warm.data(), (int) warm.size(), 0, true);
            seq = warm;
            for (int i = 0; i < 3; ++i) { decode_token(warm[i], (int) seq.size()); seq.push_back(warm[i]); }
            const int maxN = std::min(std::max(opt.draft > 0 ? opt.draft + 1 : 0, maxBatchSlots), MINI_MAX);
            if (maxN >= 2) {
                // Pre-compile FC_NJ pipelines for every pass / batch length 2..maxN so generation never pays JIT stalls
                pipe("d_attn_merge_h");
                pipe("d_conv_res");
                pipe_fc("m_mv_h_h", 0, 0, 0, 1);
                for (int nj = 2; nj <= maxN; ++nj) {
                    if (opt.fast && !opt.precise) pipe_fc("m_mv_n4_h", 0, 0, 0, (uint32_t) nj);
                    else if (!opt.precise) pipe_fc("m_mv_q8_h", 0, 0, 0, (uint32_t) nj);
                    pipe_fc("m_mv_h_h", 0, 0, 0, (uint32_t) nj);
                    pipe_fc("m_mv_f_f", 0, 0, 0, (uint32_t) nj);
                    pipe_fc("m_ctrl_down", 0, 0, 0, (uint32_t) nj);
                }
                if (dsOn) {
                    int32_t dt[MINI_MAX]; float dp[MINI_MAX];
                    ds_draft(warm[0], (int) seq.size(), std::min(opt.draft, dsBlock - 1), dt, dp);
                }
                if (opt.draft > 0) forward_mini(warm.data(), std::min(opt.draft + 1, MINI_MAX), (int) seq.size());
            }
        }
        reset();
        if (opt.verbose) fprintf(stderr, "engine: warm-up %.2fs\n", now_s() - t0);
    }
    touch_use();
    if (rset) {
        // warm-keeping workload: a small GEMM on its own queue and buffers
        id<MTLCommandQueue> hbQueue = [dev newCommandQueue];
        id<MTLComputePipelineState> hbPipe = pipe("k_gemm_hh_f");
        static const uint32_t hn = 256, hm = 512, hk = 2304;
        id<MTLBuffer> hbB = [dev newBufferWithLength:hn * hk * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> hbA = [dev newBufferWithLength:hm * hk * 2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> hbC = [dev newBufferWithLength:hn * hm * 4 options:MTLResourceStorageModeShared];
        heartbeat = std::thread([this, hbQueue, hbPipe, hbB, hbA, hbC] {
            int tick = 0;
            while (!hbStop.load()) {
                const double idle = now_s() - lastUse.load();
                const bool active = opt.keep_wired_s <= 0 || idle < (double) opt.keep_wired_s;
                if (active && tick % 5 == 0) {
                    std::lock_guard<std::mutex> lk(rsetMu);
                    [rset requestResidency];
                }
                // after idling the GPU drops to a low power state and the next batch runs ~2x slower for a
                // few hundred milliseconds; a tiny periodic workload prevents that
                if (idle > 0.05 && idle < (double) opt.keep_warm_s) {
                    @autoreleasepool {
                        id<MTLCommandBuffer> c = [hbQueue commandBuffer];
                        id<MTLComputeCommandEncoder> e = [c computeCommandEncoder];
                        [e setComputePipelineState:hbPipe];
                        GemmArgs a{hn, hm, hk, hk, hm, 0, 0, 0};
                        [e setBytes:&a length:sizeof(a) atIndex:0];
                        [e setBuffer:hbB offset:0 atIndex:1];
                        [e setBuffer:hbA offset:0 atIndex:2];
                        [e setBuffer:hbC offset:0 atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(hm / 64, hn / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                        [c commit];
                    }
                }
                ++tick;
                usleep(100 * 1000);
            }
        });
    }
}

std::unique_ptr<Engine> Engine::create(const GGUF & gguf, const EngineOptions & opt) {
    @autoreleasepool {
        return std::make_unique<EngineImpl>(gguf, opt);
    }
}

}  // namespace ink
