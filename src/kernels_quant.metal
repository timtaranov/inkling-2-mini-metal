
// ================================================================================================
// experts in the low-bit GGUF formats IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S (codebook formats: 8 weights
// per codebook entry) and Q2_0, read in place by the decode mat-vecs.  Rows are repacked at load time
// into separate, aligned arrays (HDR = the row's super-block scales, K/256 halves padded to 4 bytes):
//   IQ2_XXS: [HDR][K/32 x (uint: 4 codebook bytes, uint: 4 x 7-bit sign codes | 4-bit scale)]
//   IQ2_XS:  [HDR][K/32 scale bytes][K/8 x ushort: 9-bit codebook index | 7-bit sign code]
//   IQ2_S:   [HDR][K/32 scale bytes][K/32 bytes of high index bits][K/8 codebook bytes][K/8 sign bytes]
//   IQ1_S:   [HDR][K/32 x ushort: 4 x 3 high index bits | 3-bit scale | offset sign][K/8 codebook bytes]
//   Q2_0:    [K/64 halves d, padded to 4 bytes][K/4 bytes of 2-bit codes];  w = (code - 1) * d
// Each thread walks 8-weight groups g = tis, tis + 32, ...
// ================================================================================================

#define QHDR(K) ((((K) / 256) * 2 + 3) & ~3u)

// a * sum of (+-grid byte) * x over one 8-weight group; bit j of `signs` negates weight j
static inline float grp_dot(const uint2 g, const uint signs, const float a, device const float4 * x) {
    const uint4 sh = uint4(0, 1, 2, 3);
    const float4 s0 = 1.0f - 2.0f * float4((uint4(signs) >> sh) & 1u);
    const float4 s1 = 1.0f - 2.0f * float4((uint4(signs) >> (sh + 4)) & 1u);
    return a * (dot(float4(as_type<uchar4>(g.x)) * s0, x[0]) + dot(float4(as_type<uchar4>(g.y)) * s1, x[1]));
}

static inline float iq2xxs_row_dot(device const uchar * row, const uint K, device const float4 * x, const ushort tis) {
    device const half * d = (device const half *) row;
    device const uint * q = (device const uint *) (row + QHDR(K));
    float acc = 0;
    for (uint g = tis; g < K / 8; g += SW) {
        const uint u = g / 4, l = g % 4;
        const uint a0 = q[2 * u], a1 = q[2 * u + 1];
        const float db = float(d[u / 8]) * (0.5f + float(a1 >> 28)) * 0.25f;
        acc += grp_dot(kIQ2XXS[(a0 >> (8 * l)) & 255u], kSigns[(a1 >> (7 * l)) & 127u], db, x + 2 * g);
    }
    return acc;
}

static inline float iq2xs_row_dot(device const uchar * row, const uint K, device const float4 * x, const ushort tis) {
    device const half * d = (device const half *) row;
    device const uchar * sc = row + QHDR(K);
    device const ushort * q = (device const ushort *) (sc + K / 32);
    float acc = 0;
    for (uint g = tis; g < K / 8; g += SW) {
        const uint u = g / 4, l = g % 4;
        const uint s = (uint(sc[u]) >> (4 * (l / 2))) & 15u;
        const float db = float(d[u / 8]) * (0.5f + float(s)) * 0.25f;
        const uint qq = q[g];
        acc += grp_dot(kIQ2XS[qq & 511u], kSigns[qq >> 9], db, x + 2 * g);
    }
    return acc;
}

static inline float iq2s_row_dot(device const uchar * row, const uint K, device const float4 * x, const ushort tis) {
    device const half * d = (device const half *) row;
    device const uchar * sc = row + QHDR(K);
    device const uchar * qh = sc + K / 32;
    device const uchar * qs = qh + K / 32;
    device const uchar * sg = qs + K / 8;
    float acc = 0;
    for (uint g = tis; g < K / 8; g += SW) {
        const uint u = g / 4, l = g % 4;
        const uint s = (uint(sc[u]) >> (4 * (l / 2))) & 15u;
        const float db = float(d[u / 8]) * (0.5f + float(s)) * 0.25f;
        const uint idx = uint(qs[g]) | ((uint(qh[u]) << (8 - 2 * l)) & 0x300u);
        acc += grp_dot(kIQ2S[idx], sg[g], db, x + 2 * g);
    }
    return acc;
}

static inline float iq1s_row_dot(device const uchar * row, const uint K, device const float4 * x, const ushort tis) {
    device const half * d = (device const half *) row;
    device const ushort * qh = (device const ushort *) (row + QHDR(K));
    device const uchar * qs = (device const uchar *) (qh + K / 32);
    float acc = 0;
    for (uint g = tis; g < K / 8; g += SW) {
        const uint u = g / 4, l = g % 4;
        const uint h = qh[u];
        const float dl = float(d[u / 8]) * float(2 * ((h >> 12) & 7u) + 1);
        const float delta = (h & 0x8000u) ? -0.125f : 0.125f;
        const uint2 gr = kIQ1S[uint(qs[g]) | (((h >> (3 * l)) & 7u) << 8)];
        acc += dl * (dot(float4(as_type<char4>(gr.x)) + delta, x[2 * g]) + dot(float4(as_type<char4>(gr.y)) + delta, x[2 * g + 1]));
    }
    return acc;
}

// Q2_0: each thread walks 16-weight pieces (one uint of codes)
static inline float q20_row_dot(device const uchar * row, const uint K, device const float4 * x, const ushort tis) {
    device const half * d = (device const half *) row;
    device const uint * q = (device const uint *) (row + ((K / 64 * 2 + 3) & ~3u));
    const uint4 sh = uint4(0, 2, 4, 6);
    float acc = 0;
    for (uint p = tis; p < K / 16; p += SW) {
        const uint c = q[p];
        float s = 0;
        for (uint k = 0; k < 4; ++k) s += dot(float4(((uint4(c) >> (sh + 8 * k)) & 3u)) - 1.0f, x[4 * p + k]);
        acc += s * float(d[p / 4]);
    }
    return acc;
}

#define IQ2XXS_ROW(K) (QHDR(K) + (K) / 4)
#define IQ2XS_ROW(K) (QHDR(K) + (K) / 32 + (K) / 4)
#define IQ2S_ROW(K) (QHDR(K) + (K) / 16 + (K) / 4)
#define IQ1S_ROW(K) (QHDR(K) + (K) / 16 + (K) / 8)
#define Q20_ROW(K) ((((K) / 64 * 2 + 3) & ~3u) + (K) / 4)

GATE_UP_KERNEL(d_gate_up_iq2xxs, iq2xxs_row_dot, IQ2XXS_ROW)
GATE_UP_KERNEL(d_gate_up_iq2xs, iq2xs_row_dot, IQ2XS_ROW)
GATE_UP_KERNEL(d_gate_up_iq2s, iq2s_row_dot, IQ2S_ROW)
GATE_UP_KERNEL(d_gate_up_iq1s, iq1s_row_dot, IQ1S_ROW)
GATE_UP_KERNEL(d_gate_up_q20, q20_row_dot, Q20_ROW)
DOWN_KERNEL(d_down_q20, q20_row_dot, Q20_ROW)

// ================================================================================================
// low-memory mode: prompt processing expands the packed experts of a layer to FP16 into a scratch
// buffer right before the layer's GEMMs, instead of keeping FP16 copies of every layer.  One kernel
// per packed row format (see above and kernels.metal); one thread per 32-weight unit unless noted.
// ================================================================================================

static inline void put4(device half * o, const float4 v) { *(device half4 *) o = half4(v); }

#define EXPAND_HEAD(NPER) \
    const uint u = gid.x, r = gid.y; \
    if (u >= a.K / (NPER) || r >= a.rows) return; \
    device const uchar * row = src + (ulong) r * a.rowBytes; \
    device half * o = dst + (ulong) r * a.K + u * (NPER);

kernel void k_x_q8(constant NvArgs & a, device const uchar * src, device half * dst, uint2 gid [[thread_position_in_grid]]) {
    EXPAND_HEAD(32)
    const float s = float(((device const half *) row)[u]);
    device const packed_char4 * q = (device const packed_char4 *) (row + a.K / 16 + u * 32);
    for (uint i = 0; i < 8; ++i) put4(o + 4 * i, float4(char4(q[i])) * s);
}

// 16 nibble bytes of a unit (+ optional fifth bits) -> a*q + b
static inline void put_nib32(device half * o, device const uint * nib, const uint hi, const float a, const float b) {
    for (uint w = 0; w < 4; ++w) {
        const uint v = nib[w];
        const uint4 sh = uint4(0, 1, 2, 3) + 4 * w;
        put4(o + 4 * w, (float4(as_type<uchar4>(v & 0x0F0F0F0Fu)) + float4((uint4(hi) >> sh) & 1u) * 16.0f) * a + b);
        put4(o + 16 + 4 * w, (float4(as_type<uchar4>((v >> 4) & 0x0F0F0F0Fu)) + float4((uint4(hi) >> (sh + 16)) & 1u) * 16.0f) * a + b);
    }
}

kernel void k_x_q4k(constant NvArgs & a, device const uchar * src, device half * dst, uint2 gid [[thread_position_in_grid]]) {
    EXPAND_HEAD(32)
    const uint nu = a.K / 32;
    device const half * dm = (device const half *) row;
    device const uchar * sm = row + a.K / 64;
    device const uint * nib = (device const uint *) (row + a.K / 64 + nu * 2);
    put_nib32(o, nib + u * 4, 0u, float(dm[2 * (u / 8)]) * float(sm[2 * u]), -float(dm[2 * (u / 8) + 1]) * float(sm[2 * u + 1]));
}

kernel void k_x_q5k(constant NvArgs & a, device const uchar * src, device half * dst, uint2 gid [[thread_position_in_grid]]) {
    EXPAND_HEAD(32)
    const uint nu = a.K / 32;
    device const half * dm = (device const half *) row;
    device const uchar * sm = row + a.K / 64;
    device const uint * qh = (device const uint *) (row + a.K / 64 + nu * 2);
    put_nib32(o, qh + nu + u * 4, qh[u], float(dm[2 * (u / 8)]) * float(sm[2 * u]), -float(dm[2 * (u / 8) + 1]) * float(sm[2 * u + 1]));
}

kernel void k_x_q50(constant NvArgs & a, device const uchar * src, device half * dst, uint2 gid [[thread_position_in_grid]]) {
    EXPAND_HEAD(32)
    const uint nu = a.K / 32;
    device const uint * qh = (device const uint *) (row + nu * 2);
    const float d = float(((device const half *) row)[u]);
    put_nib32(o, qh + nu + u * 4, qh[u], d, -16.0f * d);
}

static inline void put_grp(device half * o, const uint2 g, const uint signs, const float a) {
    const uint4 sh = uint4(0, 1, 2, 3);
    put4(o, float4(as_type<uchar4>(g.x)) * (1.0f - 2.0f * float4((uint4(signs) >> sh) & 1u)) * a);
    put4(o + 4, float4(as_type<uchar4>(g.y)) * (1.0f - 2.0f * float4((uint4(signs) >> (sh + 4)) & 1u)) * a);
}

kernel void k_x_iq2xxs(constant NvArgs & a, device const uchar * src, device half * dst, uint2 gid [[thread_position_in_grid]]) {
    EXPAND_HEAD(32)
    device const uint * q = (device const uint *) (row + QHDR(a.K));
    const uint a0 = q[2 * u], a1 = q[2 * u + 1];
    const float db = float(((device const half *) row)[u / 8]) * (0.5f + float(a1 >> 28)) * 0.25f;
    for (uint l = 0; l < 4; ++l) put_grp(o + 8 * l, kIQ2XXS[(a0 >> (8 * l)) & 255u], kSigns[(a1 >> (7 * l)) & 127u], db);
}

kernel void k_x_iq2xs(constant NvArgs & a, device const uchar * src, device half * dst, uint2 gid [[thread_position_in_grid]]) {
    EXPAND_HEAD(32)
    device const uchar * sc = row + QHDR(a.K);
    device const ushort * q = (device const ushort *) (sc + a.K / 32);
    const float d = float(((device const half *) row)[u / 8]);
    for (uint l = 0; l < 4; ++l) {
        const float db = d * (0.5f + float((uint(sc[u]) >> (4 * (l / 2))) & 15u)) * 0.25f;
        const uint qq = q[4 * u + l];
        put_grp(o + 8 * l, kIQ2XS[qq & 511u], kSigns[qq >> 9], db);
    }
}

kernel void k_x_iq2s(constant NvArgs & a, device const uchar * src, device half * dst, uint2 gid [[thread_position_in_grid]]) {
    EXPAND_HEAD(32)
    device const uchar * sc = row + QHDR(a.K);
    device const uchar * qh = sc + a.K / 32;
    device const uchar * qs = qh + a.K / 32;
    device const uchar * sg = qs + a.K / 8;
    const float d = float(((device const half *) row)[u / 8]);
    for (uint l = 0; l < 4; ++l) {
        const float db = d * (0.5f + float((uint(sc[u]) >> (4 * (l / 2))) & 15u)) * 0.25f;
        put_grp(o + 8 * l, kIQ2S[uint(qs[4 * u + l]) | ((uint(qh[u]) << (8 - 2 * l)) & 0x300u)], sg[4 * u + l], db);
    }
}

kernel void k_x_iq1s(constant NvArgs & a, device const uchar * src, device half * dst, uint2 gid [[thread_position_in_grid]]) {
    EXPAND_HEAD(32)
    device const ushort * qh = (device const ushort *) (row + QHDR(a.K));
    device const uchar * qs = (device const uchar *) (qh + a.K / 32);
    const uint h = qh[u];
    const float dl = float(((device const half *) row)[u / 8]) * float(2 * ((h >> 12) & 7u) + 1);
    const float delta = (h & 0x8000u) ? -0.125f : 0.125f;
    for (uint l = 0; l < 4; ++l) {
        const uint2 gr = kIQ1S[uint(qs[4 * u + l]) | (((h >> (3 * l)) & 7u) << 8)];
        put4(o + 8 * l, (float4(as_type<char4>(gr.x)) + delta) * dl);
        put4(o + 8 * l + 4, (float4(as_type<char4>(gr.y)) + delta) * dl);
    }
}

// Q2_0: one thread per 16 weights (one uint of 2-bit codes)
kernel void k_x_q20(constant NvArgs & a, device const uchar * src, device half * dst, uint2 gid [[thread_position_in_grid]]) {
    EXPAND_HEAD(16)
    const uint c = ((device const uint *) (row + ((a.K / 64 * 2 + 3) & ~3u)))[u];
    const float d = float(((device const half *) row)[u / 4]);
    const uint4 sh = uint4(0, 2, 4, 6);
    for (uint k = 0; k < 4; ++k) put4(o + 4 * k, (float4((uint4(c) >> (sh + 8 * k)) & 3u) - 1.0f) * d);
}

// ================================================================================================
// low-memory Hadamard-INT8 expansion: expand active experts directly from packed formats through
// the 2-pass Hadamard-INT8 transform into scratch buffers (1 GB instead of 2 GB FP16, ~2x faster).
// Indirect grid: (rowsPerExp, nActive), 1 TG of 256 threads per row.
// ================================================================================================

struct XHadArgs { uint rowsPerExp; uint K; uint rowBytes; uint pad; };

// ================================================================================================
// optional 8-bit copy of the full-attention K / V caches for generation (--kv8).  At long context most
// of a token's time is reading these caches; 8-bit rows halve that.  Row per position:
// [NKV half scales][DKV int8], one scale per KV head.  Prompt processing keeps using the FP16 caches.
// ================================================================================================

#define KV8_ROW (NKV * 2 + DKV)
struct KV8Args { uint pos0; uint N; uint pad0; uint pad1; };

// FP16 cache rows [pos0, pos0 + N) -> 8-bit rows.  One SIMD group per (KV head, position).
kernel void k_kv_q8(constant KV8Args & a, device const half * src, device uchar * dst,
                    uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint hk = tg.x;
    const ulong pos = a.pos0 + tg.y;
    const float4 f = float4(((device const half4 *) (src + pos * DKV + hk * DH))[tis]);
    const float4 af = abs(f);
    const float m = simd_max(max(max(af.x, af.y), max(af.z, af.w)));
    const half hs = half(m / 127.0f);
    const float sc = float(hs);
    const float inv = sc > 0 ? 1.0f / sc : 0.0f;
    device uchar * row = dst + pos * KV8_ROW;
    if (tis == 0) ((device half *) row)[hk] = hs;
    ((device packed_char4 *) (row + NKV * 2 + hk * DH))[tis] = char4(clamp(round(f * inv), -127.0f, 127.0f));
}

// d_attn on the 8-bit caches (multi-subchunk zero-shuffle; linear caches only)
kernel void d_attn8(constant DAttnArgs & a, device const float * Q, device const float * R, device const float * relbias,
                    device const uchar * Kc, device const uchar * Vc, device float * part,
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
            device const uchar * row = Kc + (ulong) kp * KV8_ROW;
            device const packed_char4 * kr = (device const packed_char4 *) (row + NKV * 2 + hk * DH);
            device const float4 * q = (device const float4 *) (Q + hk * GQA * DH);
            for (uint i = 0; i < DH / 4; ++i) {
                const float4 kv = float4(char4(kr[i]));
                for (uint g = 0; g < GQA; ++g) s[g] += dot(kv, q[g * (DH / 4) + i]);
            }
            const float ks = float(((device const half *) row)[hk]) * a.scale;
            if (hasRel) {
                const uint d = a.pos - kp;
                if (d < a.extent) {
                    device const float4 * rb = (device const float4 *) (relbias + d * NREL);
                    device const float4 * r = (device const float4 *) (R + hk * GQA * NREL);
                    for (uint g = 0; g < GQA; ++g) {
                        float b = 0;
                        for (uint i = 0; i < NREL / 4; ++i) b += dot(rb[i], r[g * (NREL / 4) + i]);
                        s[g] = s[g] * ks + b;
                    }
                } else {
                    for (uint g = 0; g < GQA; ++g) s[g] *= ks;
                }
            } else {
                for (uint g = 0; g < GQA; ++g) s[g] *= ks;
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
            device const uchar * row = Vc + (ulong) (a.lo + k0 + jj) * KV8_ROW;
            const float4 v = float4(char4(((device const packed_char4 *) (row + NKV * 2 + hk * DH))[tis])) * float(((device const half *) row)[hk]);
            for (uint g = 0; g < GQA; ++g) acc[g] += pw[g * SW + jj] * v;
        }
    }
    for (uint g = 0; g < GQA; ++g) {
        device float * o = part + ((ulong) (hk * GQA + g) * a.nChunks + chunk) * PSZ;
        if (tis == 0) { o[0] = M[g]; o[1] = S[g]; }
        o[4 + tis * 4] = acc[g].x; o[5 + tis * 4] = acc[g].y; o[6 + tis * 4] = acc[g].z; o[7 + tis * 4] = acc[g].w;
    }
}


// ================================================================================================
// multi-token generation passes ("mini-batch"): a few tokens (the sampled one plus drafts) go through the
// batch pipeline, but with the generation kernels for the experts (above, grid y = token * NUSED + slot)
// and with the attention below, which reads the long caches once for all tokens.
// ================================================================================================

// weighted sum of the expert outputs of each token: Y[t] = sum_k w[t][k] * part[t * NUSED + k]
kernel void k_combine_mini(constant CountArgs & a, device const float * part, device const uint * route, device float * Y,
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= D || gid.y >= a.w) return;
    device const float * w = (device const float *) (route + gid.y * 3 * NUSED) + NUSED;
    float y = 0;
    for (uint k = 0; k < NUSED; ++k) y += part[(ulong) (gid.y * NUSED + k) * D + gid.x] * w[k];
    Y[(ulong) gid.y * D + gid.x] = y;
}

// conv state after each prefix of the pass: variant z = state after z + 1 tokens (a.mode = floats per variant)
kernel void k_conv_state_var(constant ConvArgs & a, device const float * X, device const float * stIn, device float * stOut,
                             uint3 gid [[thread_position_in_grid]]) {
    const uint i = gid.y, c = gid.x, n = gid.z + 1;
    if (i >= NCONV - 1 || c >= a.C || n > a.N) return;
    const int t = (int) n - (NCONV - 1) + (int) i;
    stOut[(ulong) gid.z * a.mode + (ulong) i * a.stStride + a.goff + c] =
        t >= 0 ? X[(ulong) t * a.ldx + a.xcol + c] : stIn[(ulong) (i + n) * a.stStride + a.goff + c];
}

// attention of N tokens over a linear (full-attention) cache, split over key chunks.  One threadgroup per
// (chunk, KV head) handles the N * GQA query rows that share the KV head; row j = token j / GQA, which sees
// keys <= pos0 + j / GQA.  Partial per row: [max, sum, 0, 0, acc (DH)].
// window = 0: linear cache; otherwise a ring cache (slot = position & slotMask) holding a sliding window, and
// chunks start at position base0 (a multiple of the key tile)
struct MAttnArgs { uint N; uint pos0; uint nChunks; uint chunkKeys; uint extent; uint PW; uint sinkCol; uint gateCol;
                   uint window; uint slotMask; uint base0; uint flags;
                   uint chunk0; uint pad0; uint pad1; uint pad2; };   // flags: 1 = every row sees keys <= pos0, 2 = no sink / gate

kernel void m_attn_chunk(constant MAttnArgs & a, device const half * QG, device const half * Kc, device const half * Vc,
                         device const float * Rc, device const float * relbias, device float * part,
                         uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                         ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float ss[AQ * AC];
    threadgroup half sp[AQ * AC];
    threadgroup float sr[AQ];
    threadgroup int sf[1];

    const uint chunk = tg.x, hk = tg.y;
    const ushort tiitg = sgitg * SW + tiisg;
    const uint nq = a.N * GQA;
    const uint pLast = a.pos0 + a.N - 1;

    float M[ANQ], S[ANQ];
    for (uint jj = 0; jj < ANQ; ++jj) { M[jj] = -FLT_MAX / 2; S[jj] = 0; }

    auto tq = tensor((device half *) QG + (ulong) hk * a.N * (GQA * DH), dextents<int32_t, 2>(DH, (int) nq), array<int, 2>({1, DH}));
    auto ts = tensor(ss, dextents<int32_t, 2>(AC, (int) nq), array<int, 2>({1, AC}));
    auto tp = tensor(sp, dextents<int32_t, 2>(AC, (int) nq), array<int, 2>({1, AC}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ, AC, DH, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<ANSG>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ, DH, AC, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<ANSG>> mm_pv;

    auto tv0 = tensor((device half *) Vc, extents<int32_t, DH, AC>(), array<int, 2>({1, DKV}));
    auto co = mm_pv.get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) co[i] = 0.0f;
    }
    if (tiitg == 0) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kEnd = min(a.base0 + (chunk + 1) * a.chunkKeys, pLast + 1);
    const uint pFirst = a.pos0;
    int it = 0;
    for (uint kb = a.base0 + chunk * a.chunkKeys; kb < kEnd; kb += AC) {
        ++it;
        const ulong slot = kb & a.slotMask;
        {
            auto tk = tensor((device half *) Kc + slot * DKV + hk * DH, extents<int32_t, DH, AC>(), array<int, 2>({1, DKV}));
            mm_qk.run(tq, tk, ts);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool anyRel = (a.extent > 0) && (pFirst < kb + AC - 1 + a.extent);
        for (uint jj = 0; jj < ANQ; ++jj) {
            const uint j = jj * ANSG + sgitg;
            const uint n = j / GQA, h = hk * GQA + j % GQA;
            const uint p = (a.flags & 1u) ? a.pos0 : a.pos0 + n;
            const uint lo = (a.window && p >= a.window) ? p - (a.window - 1) : 0;
            float s[AC / SW];
            bool ok[AC / SW];
            float m = M[jj];
            for (uint ii = 0; ii < AC / SW; ++ii) {
                const uint c = ii * SW + tiisg;
                const uint kp = kb + c;
                ok[ii] = j < nq && kp <= p && kp >= lo;
                s[ii] = -FLT_MAX / 2;
                if (ok[ii]) {
                    float v = ss[j * AC + c];
                    if (anyRel) {
                        const uint d = p - kp;
                        if (d < a.extent) {
                            device const float4 * rb = (device const float4 *) (relbias + d * NREL);
                            device const float4 * r = (device const float4 *) (Rc + ((ulong) n * NH + h) * NREL);
                            for (uint i = 0; i < NREL / 4; ++i) v += dot(rb[i], r[i]);
                        }
                    }
                    s[ii] = v;
                    m = max(m, v);
                }
            }
            m = simd_max(m);
            float ms = 1.0f;
            if (m > M[jj] + 8.0f) {
                ms = exp(M[jj] - m);
                M[jj] = m;
                if (tiisg == 0) sf[0] = it;
            }
            float sum = 0;
            for (uint ii = 0; ii < AC / SW; ++ii) {
                const half pr = ok[ii] ? half(exp(s[ii] - M[jj])) : half(0);
                sp[j * AC + ii * SW + tiisg] = pr;
                sum += float(pr);
            }
            S[jj] = S[jj] * ms + simd_sum(sum);
            if (tiisg == 0) sr[j] = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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

    // chunk0: index of this dispatch's first chunk among the partials (a second dispatch can add chunks from another cache)
    device float * base = part + ((ulong) hk * a.nChunks + a.chunk0 + chunk) * AQ * PSZ;
    for (uint jj = 0; jj < ANQ; ++jj) {
        const uint j = jj * ANSG + sgitg;
        if (tiisg == 0 && j < nq) { base[(ulong) j * PSZ] = M[jj]; base[(ulong) j * PSZ + 1] = S[jj]; }
    }
    for (ushort i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            const auto idx = co.get_multidimensional_index(i);
            const uint j = idx[1];
            if (j < nq) base[(ulong) j * PSZ + 4 + idx[0]] = co[i];
        }
    }
}

// 8-bit KV cache version of m_attn_chunk (linear full-attention caches; lets --draft-model and --kv8 combine).
// Uses MPP half x int8_t matmul2d directly on the 8-bit K/V caches, folding per-key K scales into scores
// and normalized V scales into P before P*V.
kernel void m_attn_chunk8(constant MAttnArgs & a, device const half * QG, device const uchar * Kc8, device const uchar * Vc8,
                          device const float * Rc, device const float * relbias, device float * part,
                          uint3 tg [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]],
                          ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float ss[AQ * AC];
    threadgroup half sp[AQ * AC];
    threadgroup float sks[AC];
    threadgroup float svs[AC];
    threadgroup float svmax[4];
    threadgroup float sr[AQ];
    threadgroup int sf[1];

    const uint chunk = tg.x, hk = tg.y;
    const ushort tiitg = sgitg * SW + tiisg;
    const uint nq = a.N * GQA;
    const uint pFirst = a.pos0;
    const uint pLast = a.pos0 + a.N - 1;

    float M[ANQ], S[ANQ];
    for (uint jj = 0; jj < ANQ; ++jj) { M[jj] = -FLT_MAX / 2; S[jj] = 0; }

    auto tq = tensor((device half *) QG + (ulong) hk * a.N * (GQA * DH), dextents<int32_t, 2>(DH, (int) nq), array<int, 2>({1, DH}));
    auto ts = tensor(ss, dextents<int32_t, 2>(AC, (int) nq), array<int, 2>({1, AC}));
    auto tp = tensor(sp, dextents<int32_t, 2>(AC, (int) nq), array<int, 2>({1, AC}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ, AC, DH, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<ANSG>> mm_qk;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(AQ, DH, AC, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<ANSG>> mm_pv;

    auto tv0 = tensor((device signed char *) (Vc8 + NKV * 2 + hk * DH), extents<int32_t, DH, AC>(), array<int, 2>({1, KV8_ROW}));
    auto co = mm_pv.get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();
    constexpr ushort CAP = (AQ * DH) / (SW * ANSG) * 2;
    float acc[CAP];
    ushort row[CAP];
    const ushort cap = min((ushort) co.get_capacity(), CAP);
    for (ushort i = 0; i < cap; ++i) {
        acc[i] = 0.0f;
        row[i] = co.is_valid_element(i) ? (ushort) co.get_multidimensional_index(i)[1] : 0;
    }
    if (tiitg == 0) sf[0] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint kEnd = min(a.base0 + (chunk + 1) * a.chunkKeys, pLast + 1);
    int it = 0;
    for (uint kb = a.base0 + chunk * a.chunkKeys; kb < kEnd; kb += AC) {
        ++it;
        if (tiitg < AC) {
            const uint kp = kb + tiitg;
            const float ks = (kp < kEnd) ? float(((device const half *) (Kc8 + (ulong) kp * KV8_ROW))[hk]) : 0.0f;
            const float vs = (kp < kEnd) ? float(((device const half *) (Vc8 + (ulong) kp * KV8_ROW))[hk]) : 0.0f;
            sks[tiitg] = ks;
            svs[tiitg] = vs;
            const float vm = simd_max(vs);
            if (tiisg == 0) svmax[sgitg] = vm;
        }
        {
            auto tk = tensor((device signed char *) (Kc8 + (ulong) kb * KV8_ROW + NKV * 2 + hk * DH),
                             extents<int32_t, DH, AC>(), array<int, 2>({1, KV8_ROW}));
            mm_qk.run(tq, tk, ts);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float vMax = max(max(svmax[0], svmax[1]), max(svmax[2], svmax[3]));
        const float invVMax = vMax > 0.0f ? (1.0f / vMax) : 0.0f;
        const bool anyRel = (a.extent > 0) && (pFirst < kb + AC - 1 + a.extent);

        for (uint jj = 0; jj < ANQ; ++jj) {
            const uint j = jj * ANSG + sgitg;
            const uint n = j / GQA, h = hk * GQA + j % GQA;
            const uint p = (a.flags & 1u) ? a.pos0 : a.pos0 + n;
            const uint lo = (a.window && p >= a.window) ? p - (a.window - 1) : 0;
            float s[AC / SW];
            bool ok[AC / SW];
            float m = M[jj];
            for (uint ii = 0; ii < AC / SW; ++ii) {
                const uint c = ii * SW + tiisg;
                const uint kp = kb + c;
                ok[ii] = j < nq && kp <= p && kp >= lo;
                s[ii] = -FLT_MAX / 2;
                if (ok[ii]) {
                    float v = ss[j * AC + c] * sks[c];
                    if (anyRel) {
                        const uint d = p - kp;
                        if (d < a.extent) {
                            device const float4 * rb = (device const float4 *) (relbias + d * NREL);
                            device const float4 * r = (device const float4 *) (Rc + ((ulong) n * NH + h) * NREL);
                            for (uint i = 0; i < NREL / 4; ++i) v += dot(rb[i], r[i]);
                        }
                    }
                    s[ii] = v;
                    m = max(m, v);
                }
            }
            m = simd_max(m);
            float ms = 1.0f;
            if (m > M[jj] + 8.0f) {
                ms = exp(M[jj] - m);
                M[jj] = m;
                if (tiisg == 0) sf[0] = it;
            }
            float sum = 0;
            for (uint ii = 0; ii < AC / SW; ++ii) {
                const uint c = ii * SW + tiisg;
                const float pr = ok[ii] ? exp(s[ii] - M[jj]) : 0.0f;
                sp[j * AC + c] = half(pr * (svs[c] * invVMax));
                sum += pr;
            }
            S[jj] = S[jj] * ms + simd_sum(sum);
            if (tiisg == 0) sr[j] = ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sf[0] == it) {
            for (ushort i = 0; i < cap; ++i) {
                if (co.is_valid_element(i)) acc[i] *= sr[row[i]];
            }
        }
        {
            auto tv = tensor((device signed char *) (Vc8 + (ulong) kb * KV8_ROW + NKV * 2 + hk * DH),
                             extents<int32_t, DH, AC>(), array<int, 2>({1, KV8_ROW}));
            mm_pv.run(tp, tv, co);
        }
        for (ushort i = 0; i < cap; ++i) {
            if (co.is_valid_element(i)) acc[i] += co[i] * vMax;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float * base = part + ((ulong) hk * a.nChunks + a.chunk0 + chunk) * AQ * PSZ;
    for (uint jj = 0; jj < ANQ; ++jj) {
        const uint j = jj * ANSG + sgitg;
        if (tiisg == 0 && j < nq) { base[(ulong) j * PSZ] = M[jj]; base[(ulong) j * PSZ + 1] = S[jj]; }
    }
    for (ushort i = 0; i < cap; ++i) {
        if (co.is_valid_element(i)) {
            const auto idx = co.get_multidimensional_index(i);
            const uint j = idx[1];
            if (j < nq) base[(ulong) j * PSZ + 4 + idx[0]] = acc[i];
        }
    }
}

// merge the chunk partials of one (head, token) row, fold in the sink, normalize, apply the output gate
kernel void m_attn_merge(constant MAttnArgs & a, device const float * part, device const float * P, device half * O,
                         uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint h = tg.x, n = tg.y;
    const uint hk = h / GQA, j = n * GQA + (h % GQA);
    device const float * base = part + (ulong) hk * a.nChunks * AQ * PSZ + (ulong) j * PSZ;
    const ulong cs = (ulong) AQ * PSZ;
    const bool plain = (a.flags & 2u) != 0;
    const float sink = plain ? -1e30f : P[(ulong) n * a.PW + a.sinkCol + h];
    float M = sink;
    for (uint c = 0; c < a.nChunks; ++c) M = max(M, base[c * cs]);
    float S = exp(sink - M);
    float4 acc = 0;
    for (uint c = 0; c < a.nChunks; ++c) {
        device const float * p = base + c * cs;
        const float f = exp(p[0] - M);
        S += f * p[1];
        acc += f * float4(p[4 + tis * 4], p[5 + tis * 4], p[6 + tis * 4], p[7 + tis * 4]);
    }
    const uint o = h * DH + tis * 4;
    device const float * gp = P + (plain ? 0 : (ulong) n * a.PW + a.gateCol + o);
    const float4 r = plain ? acc / S : acc / S / (1.0f + exp(-float4(gp[0], gp[1], gp[2], gp[3])));
    *(device half4 *) (O + (ulong) n * DQ + o) = half4(r);
}


// ---- wide per-token kernels of the multi-token pass.  Same maths and buffer layouts as the batch kernels
// (k_embed, k_norm_store, k_mix_norm, k_ctrl_*, k_prep_*), but one threadgroup of TGW threads per token
// (3 elements per thread) instead of one SIMD group with long loops: a GPU thread is slow at long loops.

kernel void m_embed(constant EmbedArgs & a, device const int * tok, device const half * emb, device const float * w, device float * cur,
                    uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[TGSG * RMAX];
    threadgroup float tot[RMAX];
    const uint n = tg.x, i = ti * 3;
    device const half * e = emb + (ulong) tok[n] * D + i;
    const float3 x = float3(e[0], e[1], e[2]);
    float v[1] = {dot(x, x)};
    tg_reduce(v, 1, part, tot, sg, tis, TGSG);
    st3(cur + (ulong) n * D + i, x * (1.0f / sqrt(v[0] / D + a.eps)) * ld3(w + i));
}

kernel void m_norm_store(constant NormArgs & a, device const float * src, device float * dst,
                         uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[TGSG * RMAX];
    threadgroup float tot[RMAX];
    const uint n = tg.x, i = ti * 3;
    const float3 x = ld3(src + (ulong) n * D + i);
    float v[1] = {dot(x, x)};
    tg_reduce(v, 1, part, tot, sg, tis, TGSG);
    st3(dst + (ulong) n * D + i, x * (1.0f / sqrt(v[0] / D + a.eps)));
}

static inline void sth3(device half * p, float3 v) { p[0] = half(v.x); p[1] = half(v.y); p[2] = half(v.z); }

kernel void m_mix_norm(constant MixArgs & a, device const float * cur, device const float * NB, device const float * queries,
                       device const float * normw, device half * outH, device float * outF,
                       uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                       ushort sg [[simdgroup_index_in_threadgroup]], ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[TGSG * RMAX];
    threadgroup float tot[RMAX];
    const uint n = tg.x, i = ti * 3;
    const float3 c = ld3(cur + (ulong) n * D + i);
    if (a.mode == 0) {
        float v[1] = {dot(c, c)};
        tg_reduce(v, 1, part, tot, sg, tis, TGSG);
        const float3 y = c * (1.0f / sqrt(v[0] / D + a.eps)) * ld3(normw + i);
        sth3(outH + (ulong) n * D + i, y);
        if (a.wantF32) st3(outF + (ulong) n * D + i, y);
        return;
    }
    const uint slots[4] = {a.slot0, a.slot1, a.slot2, a.slot3};
    const uint S = a.nStates, Q = a.nq;
    float3 st[4];
    for (uint s = 0; s < 4; ++s) st[s] = s < S ? ld3(NB + (ulong) slots[s] * a.nbStride + (ulong) n * D + i) : float3(0);
    // v = [ss, dc[q], ds[s][q]]
    float v[RMAX];
    v[0] = dot(c, c);
    for (uint q = 0; q < Q; ++q) {
        const float3 qv = ld3(queries + q * D + i);
        v[1 + q] = dot(c, qv);
        for (uint s = 0; s < S; ++s) v[1 + Q + s * Q + q] = dot(st[s], qv);
    }
    tg_reduce(v, 1 + Q + S * Q, part, tot, sg, tis, TGSG);
    const float inv = 1.0f / sqrt(v[0] / D + a.mixEps);
    float pc[4];
    float ps[4][4];
    for (uint q = 0; q < Q; ++q) {
        const float lc = v[1 + q] * inv * a.qscale;
        float mx = lc;
        float ls[4];
        for (uint s = 0; s < S; ++s) { ls[s] = v[1 + Q + s * Q + q] * a.qscale; mx = max(mx, ls[s]); }
        float den = exp(lc - mx);
        pc[q] = den;
        for (uint s = 0; s < S; ++s) { ps[s][q] = exp(ls[s] - mx); den += ps[s][q]; }
        pc[q] = pc[q] / den * inv;
        for (uint s = 0; s < S; ++s) ps[s][q] /= den;
    }
    float3 m[4];
    float v2[4];
    for (uint q = 0; q < Q; ++q) {
        m[q] = pc[q] * c;
        for (uint s = 0; s < S; ++s) m[q] += ps[s][q] * st[s];
        v2[q] = dot(m[q], m[q]);
    }
    if (a.mode == 2) {
        for (uint q = 0; q < Q; ++q) st3(outF + (ulong) q * a.outStride + (ulong) n * D + i, m[q]);
        return;
    }
    tg_reduce(v2, Q, part, tot, sg, tis, TGSG);
    for (uint q = 0; q < Q; ++q) {
        const float3 y = m[q] * (1.0f / sqrt(v2[q] / D + a.eps)) * ld3(normw + q * a.wStride + i);
        sth3(outH + (ulong) q * a.outStride + (ulong) n * D + i, y);
        if (a.wantF32 && q == 0) st3(outF + (ulong) n * D + i, y);
    }
}

kernel void m_ctrl_gate_in(constant NormArgs & a, device const float * x, device const float * msg, device half * out,
                           uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[TGSG * RMAX];
    threadgroup float tot[RMAX];
    const uint n = tg.x, i = ti * 3;
    const float3 xv = ld3(x + (ulong) n * D + i), mv = ld3(msg + (ulong) n * D + i);
    float v[2] = {dot(xv, xv), dot(mv, mv)};
    tg_reduce(v, 2, part, tot, sg, tis, TGSG);
    device half * o = out + (ulong) n * 2 * D;
    sth3(o + i, xv * (1.0f / sqrt(v[0] / D + a.eps)));
    sth3(o + D + i, mv * (1.0f / sqrt(v[1] / D + a.eps)));
}

kernel void m_ctrl_apply_norm(constant CtrlArgs & a, device const float * x, device const float * msg, device const float * GF,
                              device const float * normw, device half * outH, device float * outF,
                              uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]], ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[TGSG * RMAX];
    threadgroup float tot[RMAX];
    const uint n = tg.x, i = ti * 3;
    const float3 xv = ld3(x + (ulong) n * D + i), mv = ld3(msg + (ulong) n * D + i);
    device const float * gf = GF + (ulong) n * 2 * D;
    const float3 y0 = xv - tanh(ld3(gf + D + i)) * xv + tanh(ld3(gf + i)) * mv;
    float v[1] = {dot(y0, y0)};
    tg_reduce(v, 1, part, tot, sg, tis, TGSG);
    const float3 y = y0 * (1.0f / sqrt(v[0] / D + a.eps)) * ld3(normw + i);
    sth3(outH + (ulong) n * D + i, y);
    if (a.wantF32) st3(outF + (ulong) n * D + i, y);
}

// Batched multi-token loop controllers: handles nj in {1, 3} controllers in 3 dispatches total
// instead of 4 * nj, reading down weights once across all N tokens and fusing gain/forget expansion
// directly into apply+norm (eliminating bGF DRAM traffic and the 93.75%-idle m_mv_h_f kernel).
struct MCtrlArgs {
    uint N; uint nj; uint rank; uint ctrlBase;
    uint per; uint xStride; uint msgStride; uint outStride;
    uint wOff0; uint wOff1; uint wOff2; uint wantF32;
    float eps; uint pad0; uint pad1; uint pad2;
};

// grid: (N, nj) TGs of 768 threads -> gateIn[(j * N + n) * 2D] = [rmsnorm(x) ; rmsnorm(msg)] (half)
kernel void m_ctrl_gate_in_nj(constant MCtrlArgs & a, device const float * x, device const float * msg, device half * out,
                              uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]], ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[TGSG * RMAX];
    threadgroup float tot[RMAX];
    const uint n = tg.x, j = tg.y, i = ti * 3;
    const float3 xv = ld3(x + (ulong) j * a.xStride + (ulong) n * D + i);
    const float3 mv = ld3(msg + (ulong) j * a.msgStride + (ulong) n * D + i);
    float v[2] = {dot(xv, xv), dot(mv, mv)};
    tg_reduce(v, 2, part, tot, sg, tis, TGSG);
    device half * o = out + ((ulong) j * a.N + n) * 2 * D;
    sth3(o + i, xv * (1.0f / sqrt(v[0] / D + a.eps)));
    sth3(o + D + i, mv * (1.0f / sqrt(v[1] / D + a.eps)));
}

// grid: (nj * rank, 1) TGs of 128 threads (4 SGs), FC_NJ = N: g[(j * N + t) * rank + r] = down_j[r] . gateIn[j, t]
kernel void m_ctrl_down(constant MCtrlArgs & a, device const half * W, device const half * gateIn, device float * g,
                        uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                        ushort sg [[simdgroup_index_in_threadgroup]], ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[4 * 8];
    const uint j = tg.x / a.rank, r = tg.x % a.rank;
    device const half4 * w = (device const half4 *) (W + (ulong) (a.ctrlBase + j) * a.per + (ulong) r * 2 * D);
    float acc[8];
    for (uint t = 0; t < FC_NJ; ++t) acc[t] = 0.0f;
    for (uint i = ti; i < 2 * D / 4; i += 128) {
        const float4 wv = float4(w[i]);
        for (uint t = 0; t < FC_NJ; ++t) {
            device const half4 * x = (device const half4 *) (gateIn + ((ulong) j * FC_NJ + t) * 2 * D);
            acc[t] += dot(wv, float4(x[i]));
        }
    }
    for (uint t = 0; t < FC_NJ; ++t) {
        const float s = simd_sum(acc[t]);
        if (tis == 0) part[sg * 8 + t] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ti < FC_NJ) {
        g[((ulong) j * FC_NJ + ti) * a.rank + r] = part[ti] + part[8 + ti] + part[16 + ti] + part[24 + ti];
    }
}

// High-occupancy gain/forget matvec + tanh gate across D x (N * nj) threads (saturates all cores even at N=2, nj=1).
// Writes raw gated y0 into yBuf[(j * N + n) * D + i] (half the DRAM traffic of separate bGF).
kernel void m_ctrl_apply_nj(constant MCtrlArgs & a, device const half * W, device const float * g,
                            device const float * x, device const float * msg, device float * yBuf,
                            uint2 gid [[thread_position_in_grid]]) {
    const uint i = gid.x, jn = gid.y;
    if (i >= D || jn >= a.N * a.nj) return;
    const uint j = jn / a.N, n = jn % a.N;
    const uint r4 = a.rank / 4;
    device const half4 * base = (device const half4 *) (W + (ulong) (a.ctrlBase + j) * a.per + (ulong) a.rank * 2 * D);
    device const half4 * wg = base + (ulong) i * r4;
    device const half4 * wf = base + ((ulong) D * r4 + (ulong) i * r4);
    device const float4 * gv = (device const float4 *) (g + (ulong) jn * a.rank);
    float sgain = 0, sforget = 0;
    for (uint k = 0; k < r4; ++k) {
        const float4 gg = gv[k];
        sgain += dot(float4(wg[k]), gg);
        sforget += dot(float4(wf[k]), gg);
    }
    const float xv = x[(ulong) j * a.xStride + (ulong) n * D + i];
    const float mv = msg[(ulong) j * a.msgStride + (ulong) n * D + i];
    yBuf[(ulong) jn * D + i] = xv - tanh(sforget) * xv + tanh(sgain) * mv;
}

// grid: (N, nj) TGs of 768 threads: rmsnorm(yBuf[j, n]) * normw[j] -> outH (+ outF if wantF32)
kernel void m_ctrl_norm_nj(constant MCtrlArgs & a, device const float * yBuf, device const float * small,
                           device half * outH, device float * outF,
                           uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]], ushort tis [[thread_index_in_simdgroup]]) {
    threadgroup float part[TGSG * RMAX];
    threadgroup float tot[RMAX];
    const uint n = tg.x, j = tg.y, i = ti * 3;
    const float3 y0 = ld3(yBuf + ((ulong) j * a.N + n) * D + i);
    float v[1] = {dot(y0, y0)};
    tg_reduce(v, 1, part, tot, sg, tis, TGSG);
    const uint wOff = j == 0 ? a.wOff0 : (j == 1 ? a.wOff1 : a.wOff2);
    const float3 y = y0 * (1.0f / sqrt(v[0] / D + a.eps)) * ld3(small + wOff + i);
    sth3(outH + (ulong) j * a.outStride + (ulong) n * D + i, y);
    if (a.wantF32 && j == 0) st3(outF + (ulong) n * D + i, y);
}

// Q and R post-processing, one SIMD group per (head, token)
kernel void m_prep_q(constant PrepQArgs & a, device const float * P, device const float * qclip, device const float * rclip,
                     device half * Qh, device float * Rc,
                     uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const uint h = tg.x, n = tg.y;
    const float tau = a.useTau ? pos_tau(a.pos0 + n, a.tauAlpha, a.tauFloor) : 1.0f;
    device const float * row = P + (ulong) n * a.PW;
    {
        const uint o = h * DH + ti * 4;
        float4 v = float4(row[a.qCol + o], row[a.qCol + o + 1], row[a.qCol + o + 2], row[a.qCol + o + 3]) *
                   float4(qclip[o], qclip[o + 1], qclip[o + 2], qclip[o + 3]);
        const float ss = simd_sum(dot(v, v));
        const float s = a.qThr / max(sqrt(ss), a.qThr) * tau * a.qScale;
        device half * q = Qh + ((ulong) (h / GQA) * a.N + n) * (GQA * DH) + (h % GQA) * DH + ti * 4;
        v *= s;
        q[0] = half(v.x); q[1] = half(v.y); q[2] = half(v.z); q[3] = half(v.w);
    }
    {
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

// K / V post-processing, one SIMD group per (KV head, token)
kernel void m_prep_kv(constant PrepKVArgs & a, device const float * P, device const float * convw, device const float * state,
                      device half * cache, uint3 tg [[threadgroup_position_in_grid]], ushort ti [[thread_index_in_threadgroup]]) {
    const uint hk = tg.x, n = tg.y;
    const uint slot = (a.pos0 + n) & a.slotMask;
    device const float * row = P + (ulong) n * a.PW;
    const uint c = hk * DH + ti * 4;
    float4 x[NCONV];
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
    y *= a.isV ? 1.0f / sqrt(ss / DH + a.eps) : a.thr / max(sqrt(ss), a.thr);
    device half * o = cache + (ulong) slot * DKV + c;
    o[0] = half(y.x); o[1] = half(y.y); o[2] = half(y.z); o[3] = half(y.w);
}

// ---- mat-vec with FC_NJ right-hand sides (the tokens of the pass): y[t * ldy + r] = <w_r, x_t>.
// One SIMD group per 2 weight rows, each thread walks 32-weight blocks.
struct MMvArgs { uint K; uint ldx; uint ldy; float cap; };

#define MMV_KERNEL(NAME, WDECL, XT, XV4, ROWSETUP, LOADW, SCALE) \
kernel void NAME(constant MMvArgs & a, WDECL, device const XT * x, device float * y, \
                 uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) { \
    const uint r0 = tg.x * 2; \
    const uint nb = a.K / 32; \
    float acc[2][8]; \
    for (uint r = 0; r < 2; ++r) { \
        ROWSETUP \
        for (uint t = 0; t < FC_NJ; ++t) acc[r][t] = 0; \
        for (uint u = tis; u < nb; u += SW) { \
            float4 w[8]; \
            for (uint i = 0; i < 8; ++i) w[i] = LOADW; \
            for (uint t = 0; t < FC_NJ; ++t) { \
                device const XV4 * xv = (device const XV4 *) (x + (ulong) t * a.ldx) + u * 8; \
                float4 s4 = 0; \
                for (uint i = 0; i < 8; ++i) s4 += w[i] * float4(xv[i]); \
                acc[r][t] += (s4.x + s4.y + s4.z + s4.w) SCALE; \
            } \
        } \
    } \
    for (uint t = 0; t < FC_NJ; ++t) { \
        float v0 = simd_sum(acc[0][t]), v1 = simd_sum(acc[1][t]); \
        if (a.cap > 0) { v0 = a.cap * tanh(v0 / a.cap); v1 = a.cap * tanh(v1 / a.cap); } \
        if (tis == 0) { y[(ulong) t * a.ldy + r0] = v0; y[(ulong) t * a.ldy + r0 + 1] = v1; } \
    } \
}

#define ROW_Q8 device const uchar * row = W + (ulong) (r0 + r) * (a.K + a.K / 16); device const half * sc = (device const half *) row; \
               device const packed_char4 * q = (device const packed_char4 *) (row + nb * 2);
#define ROW_H  device const half4 * q = (device const half4 *) (W + (ulong) (r0 + r) * a.K);
#define ROW_F  device const float4 * q = (device const float4 *) (W + (ulong) (r0 + r) * a.K);

MMV_KERNEL(m_mv_q8_h, device const uchar * W, half, half4, ROW_Q8, float4(char4(q[u * 8 + i])), * float(sc[u]))
MMV_KERNEL(m_mv_h_h, device const half * W, half, half4, ROW_H, float4(q[u * 8 + i]), )
MMV_KERNEL(m_mv_h_f, device const half * W, float, float4, ROW_H, float4(q[u * 8 + i]), )
MMV_KERNEL(m_mv_f_f, device const float * W, float, float4, ROW_F, q[u * 8 + i], )

// Multi-token mat-vec reading tiled 4-bit F_N4L (row0 offset passed in a.pad, 2 rows/SG -> full 40-core occupancy)
struct MMvN4Args { uint K; uint ldx; uint ldy; uint row0; };

kernel void m_mv_n4_h(constant MMvN4Args & a, device const uchar * W, device const half * x, device float * y,
                      uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) {
    const uint r0 = a.row0 + tg.x * 2;
    const uint nb = a.K / 32;
    const uint rl = r0 & 63u;
    device const uchar * base = W + (ulong) (r0 >> 6) * (M8T * (a.K / 2 + a.K / 8));
    float acc0[8], acc1[8];
    for (uint t = 0; t < FC_NJ; ++t) { acc0[t] = 0; acc1[t] = 0; }
    for (uint u = tis; u < nb; u += SW) {
        device const uchar * tile = base + (ulong) u * N4L_UNIT;
        const float2 ab0 = float2(((device const half2 *) tile)[rl]);
        const float2 ab1 = float2(((device const half2 *) tile)[rl + 1]);
        device const uint * q0 = (device const uint *) (tile + M8T * 4 + rl * 16);
        device const uint * q1 = q0 + 4;
        float4 w0e[4], w0o[4], w1e[4], w1o[4];
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            const uint v0 = q0[c], v1 = q1[c];
            w0e[c] = float4(as_type<uchar4>(v0 & 0x0F0F0F0Fu));
            w0o[c] = float4(as_type<uchar4>((v0 >> 4) & 0x0F0F0F0Fu));
            w1e[c] = float4(as_type<uchar4>(v1 & 0x0F0F0F0Fu));
            w1o[c] = float4(as_type<uchar4>((v1 >> 4) & 0x0F0F0F0Fu));
        }
        for (uint t = 0; t < FC_NJ; ++t) {
            device const half4 * xv = (device const half4 *) (x + (ulong) t * a.ldx) + u * 8;
            float s0 = 0, s1 = 0, xs = 0;
            #pragma unroll
            for (uint c = 0; c < 4; ++c) {
                const float4 xa = float4(xv[2 * c]), xb = float4(xv[2 * c + 1]);
                const float4 xe = float4(xa.x, xa.z, xb.x, xb.z), xo = float4(xa.y, xa.w, xb.y, xb.w);
                xs += (xe.x + xe.y + xe.z + xe.w) + (xo.x + xo.y + xo.z + xo.w);
                s0 += dot(w0e[c], xe) + dot(w0o[c], xo);
                s1 += dot(w1e[c], xe) + dot(w1o[c], xo);
            }
            acc0[t] += s0 * ab0.x + xs * ab0.y;
            acc1[t] += s1 * ab1.x + xs * ab1.y;
        }
    }
    const uint outR = tg.x * 2;
    for (uint t = 0; t < FC_NJ; ++t) {
        const float v0 = simd_sum(acc0[t]), v1 = simd_sum(acc1[t]);
        if (tis == 0) { y[(ulong) t * a.ldy + outR] = v0; y[(ulong) t * a.ldy + outR + 1] = v1; }
    }
}

// ---- experts of a multi-token pass, grouped: tokens of a pass share many experts, so each distinct expert
// is read once and applied to every token that selected it.  G entry (12 uints) = {expert, n, pair ids...},
// and indirect[0..5] stores exact active-expert dispatch grids {FF, total, 1, D/2, total, 1}.
#define GSTRIDE 12

struct GroupArgs { uint nPairs; uint pad0; uint pad1; uint pad2; };

kernel void m_group(constant GroupArgs & a, device const uint * route, device uint * G, device uint * indirect,
                    ushort p [[thread_index_in_threadgroup]]) {
    threadgroup uint ex[64];
    threadgroup uint lead[64];
    const bool live = p < a.nPairs;
    const uint e = live ? route[(p / NUSED) * 3 * NUSED + p % NUSED] : 0xffffffffu;
    ex[p] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool leader = live;
    for (uint q = 0; q < p; ++q) leader = leader && ex[q] != e;
    lead[p] = leader ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint gi = 0, total = 0;
    for (uint q = 0; q < 64; ++q) { if (q < p) gi += lead[q]; total += lead[q]; }
    if (leader) {
        device uint * g = G + gi * GSTRIDE;
        uint n = 0;
        for (uint q = p; q < a.nPairs; ++q) {
            if (ex[q] == e) { g[2 + n] = q; ++n; }
        }
        g[0] = e;
        g[1] = n;
    }
    if (p == 0) {
        indirect[0] = FF;    indirect[1] = total; indirect[2] = 1u;
        indirect[3] = D / 2; indirect[4] = total; indirect[5] = 1u;
    }
}

static inline float nv_row_dot(device const uchar * row, const uint K, device const float4 * x, const ushort tis) {
    const uint nsub = K / 16;
    device const uint2 * nib = (device const uint2 *) (row + nsub);
    float acc = 0;
    for (uint b = tis; b < nsub; b += SW) acc += nv_dot16(nib[b], x + 4 * b) * kUE4M3[row[b]];
    return acc;
}

static inline float half_row_dot(device const uchar * row, const uint K, device const float4 * x, const ushort tis) {
    device const half4 * w = (device const half4 *) row;
    float acc = 0;
    for (uint b = tis; b < K / 4; b += SW) acc += dot(float4(w[b]), x[b]);
    return acc;
}

#define NV_ROW(K) ((K) / 16 + (K) / 2)
#define Q8_ROW(K) ((K) + (K) / 16)
#define H_ROW(K) ((K) * 2)

// A row applied to the n tokens of a group with one decode: units of U float4 are decoded once and
// dotted with each token's input.  tk[j] = input row of token j (rows xs floats apart).
#define ROW_MULTI(NAME, UNITS, U, DECODE) \
static inline void NAME(device const uchar * row, const uint K, device const float * xb, const uint xs, thread uint * tk, \
                        const uint n, const ushort tis, thread float * acc) { \
    for (uint j = 0; j < n; ++j) acc[j] = 0; \
    for (uint u = tis; u < (UNITS); u += SW) { \
        float4 w[U]; \
        DECODE \
        for (uint j = 0; j < n; ++j) { \
            device const float4 * x = (device const float4 *) (xb + (ulong) tk[j] * xs) + u * (U); \
            float s = 0; \
            for (uint i = 0; i < (U); ++i) s += dot(w[i], x[i]); \
            acc[j] += s; \
        } \
    } \
}

ROW_MULTI(nv_row_multi, K / 16, 4,
    const uint2 q = ((device const uint2 *) (row + K / 16))[u];
    const float d = kUE4M3[row[u]];
    const float2 p0 = kFP4B[q.x & 0xff]; const float2 p1 = kFP4B[(q.x >> 8) & 0xff]; const float2 p2 = kFP4B[(q.x >> 16) & 0xff]; const float2 p3 = kFP4B[q.x >> 24];
    const float2 p4 = kFP4B[q.y & 0xff]; const float2 p5 = kFP4B[(q.y >> 8) & 0xff]; const float2 p6 = kFP4B[(q.y >> 16) & 0xff]; const float2 p7 = kFP4B[q.y >> 24];
    w[0] = float4(p0.x, p1.x, p2.x, p3.x) * d; w[1] = float4(p4.x, p5.x, p6.x, p7.x) * d;
    w[2] = float4(p0.y, p1.y, p2.y, p3.y) * d; w[3] = float4(p4.y, p5.y, p6.y, p7.y) * d;)

ROW_MULTI(half_row_multi, K / 32, 8,
    for (uint i = 0; i < 8; ++i) w[i] = float4(((device const half4 *) row)[u * 8 + i]);)

ROW_MULTI(q8_row_multi, K / 32, 8,
    const float sc = float(((device const half *) row)[u]);
    for (uint i = 0; i < 8; ++i) w[i] = float4(char4(((device const packed_char4 *) (row + K / 16))[u * 8 + i])) * sc;)

#define NIB32_DECODE(NIBP, HI, AV, BV) \
    for (uint k = 0; k < 4; ++k) { \
        const uint v = (NIBP)[k]; \
        const uint4 sh = uint4(0, 1, 2, 3) + 4 * k; \
        w[k] = (float4(as_type<uchar4>(v & 0x0F0F0F0Fu)) + float4((uint4(HI) >> sh) & 1u) * 16.0f) * (AV) + (BV); \
        w[4 + k] = (float4(as_type<uchar4>((v >> 4) & 0x0F0F0F0Fu)) + float4((uint4(HI) >> (sh + 16)) & 1u) * 16.0f) * (AV) + (BV); \
    }

ROW_MULTI(q4k_row_multi, K / 32, 8,
    device const half * dm = (device const half *) row;
    device const uchar * sm = row + K / 64;
    const float av = float(dm[2 * (u / 8)]) * float(sm[2 * u]);
    const float bv = -float(dm[2 * (u / 8) + 1]) * float(sm[2 * u + 1]);
    NIB32_DECODE((device const uint *) (row + K / 64 + K / 16) + u * 4, 0u, av, bv))

ROW_MULTI(q5k_row_multi, K / 32, 8,
    device const half * dm = (device const half *) row;
    device const uchar * sm = row + K / 64;
    device const uint * qh = (device const uint *) (row + K / 64 + K / 16);
    const float av = float(dm[2 * (u / 8)]) * float(sm[2 * u]);
    const float bv = -float(dm[2 * (u / 8) + 1]) * float(sm[2 * u + 1]);
    NIB32_DECODE(qh + K / 32 + u * 4, qh[u], av, bv))

ROW_MULTI(q50_row_multi, K / 32, 8,
    device const uint * qh = (device const uint *) (row + K / 16);
    const float av = float(((device const half *) row)[u]);
    NIB32_DECODE(qh + K / 32 + u * 4, qh[u], av, -16.0f * av))

ROW_MULTI(q20_row_multi, K / 16, 4,
    const uint c = ((device const uint *) (row + ((K / 64 * 2 + 3) & ~3u)))[u];
    const float d = float(((device const half *) row)[u / 4]);
    for (uint k = 0; k < 4; ++k) w[k] = (float4((uint4(c) >> (uint4(0, 2, 4, 6) + 8 * k)) & 3u) - 1.0f) * d;)

#define GRP_DECODE(GRID, SIGNS, AV) \
    { const uint2 gr = (GRID); const uint sgn = (SIGNS); const uint4 sh = uint4(0, 1, 2, 3); \
      w[0] = float4(as_type<uchar4>(gr.x)) * (1.0f - 2.0f * float4((uint4(sgn) >> sh) & 1u)) * (AV); \
      w[1] = float4(as_type<uchar4>(gr.y)) * (1.0f - 2.0f * float4((uint4(sgn) >> (sh + 4)) & 1u)) * (AV); }

ROW_MULTI(iq2xxs_row_multi, K / 8, 2,
    device const uint * q = (device const uint *) (row + QHDR(K));
    const uint a0 = q[2 * (u / 4)]; const uint a1 = q[2 * (u / 4) + 1]; const uint l = u % 4;
    GRP_DECODE(kIQ2XXS[(a0 >> (8 * l)) & 255u], kSigns[(a1 >> (7 * l)) & 127u],
               float(((device const half *) row)[u / 32]) * (0.5f + float(a1 >> 28)) * 0.25f))

ROW_MULTI(iq2xs_row_multi, K / 8, 2,
    device const uchar * sc = row + QHDR(K);
    const uint qq = ((device const ushort *) (sc + K / 32))[u]; const uint l = u % 4;
    GRP_DECODE(kIQ2XS[qq & 511u], kSigns[qq >> 9],
               float(((device const half *) row)[u / 32]) * (0.5f + float((uint(sc[u / 4]) >> (4 * (l / 2))) & 15u)) * 0.25f))

ROW_MULTI(iq2s_row_multi, K / 8, 2,
    device const uchar * sc = row + QHDR(K);
    device const uchar * qh = sc + K / 32; device const uchar * qs = qh + K / 32; const uint l = u % 4;
    GRP_DECODE(kIQ2S[uint(qs[u]) | ((uint(qh[u / 4]) << (8 - 2 * l)) & 0x300u)], (qs + K / 8)[u],
               float(((device const half *) row)[u / 32]) * (0.5f + float((uint(sc[u / 4]) >> (4 * (l / 2))) & 15u)) * 0.25f))

ROW_MULTI(iq1s_row_multi, K / 8, 2,
    device const ushort * qh = (device const ushort *) (row + QHDR(K));
    const uint h = qh[u / 4]; const uint l = u % 4;
    const float dl = float(((device const half *) row)[u / 32]) * float(2 * ((h >> 12) & 7u) + 1);
    const float delta = (h & 0x8000u) ? -0.125f : 0.125f;
    const uint2 gr = kIQ1S[uint(((device const uchar *) (qh + K / 32))[u]) | (((h >> (3 * l)) & 7u) << 8)];
    w[0] = (float4(as_type<char4>(gr.x)) + delta) * dl; w[1] = (float4(as_type<char4>(gr.y)) + delta) * dl;)

#define GATE_UP_G(NAME, DOT1, MULTI, ROWB) \
kernel void NAME(constant DExpArgs & a, device const uchar * W, device const float * x, device const uint * route, \
                 device const uint * G, device float * A, \
                 uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) { \
    const uint i = tg.x; \
    device const uint * g = G + tg.y * GSTRIDE; \
    const uint n = g[1]; \
    const uint rowBytes = ROWB(D); \
    device const uchar * rg = W + ((ulong) g[0] * 2 * FF + i) * rowBytes; \
    if (n == 1) { \
        const uint pair = g[2]; \
        device const float4 * xv = (device const float4 *) (x + (ulong) (pair / NUSED) * a.xStride); \
        const float sg = simd_sum(DOT1(rg, D, xv, tis)); \
        const float su = simd_sum(DOT1(rg + (ulong) FF * rowBytes, D, xv, tis)); \
        if (tis == 0) { \
            const float s = ((device const float *) (route + (pair / NUSED) * 3 * NUSED))[2 * NUSED + pair % NUSED]; \
            A[(ulong) pair * FF + i] = situ(sg * s, su * s, a.beta, a.lbeta); \
        } \
        return; \
    } \
    uint tk[8]; \
    float ag[8], au[8]; \
    for (uint j = 0; j < n; ++j) tk[j] = g[2 + j] / NUSED; \
    MULTI(rg, D, x, a.xStride, tk, n, tis, ag); \
    MULTI(rg + (ulong) FF * rowBytes, D, x, a.xStride, tk, n, tis, au); \
    for (uint j = 0; j < n; ++j) { \
        const float sg = simd_sum(ag[j]), su = simd_sum(au[j]); \
        if (tis == 0) { \
            const uint pair = g[2 + j]; \
            const float s = ((device const float *) (route + (pair / NUSED) * 3 * NUSED))[2 * NUSED + pair % NUSED]; \
            A[(ulong) pair * FF + i] = situ(sg * s, su * s, a.beta, a.lbeta); \
        } \
    } \
}

#define DOWN_G(NAME, DOT1, MULTI, ROWB) \
kernel void NAME(constant DExpArgs & a, device const uchar * W, device const float * A, device const uint * G, device float * part, \
                 uint3 tg [[threadgroup_position_in_grid]], ushort tis [[thread_index_in_threadgroup]]) { \
    const uint r0 = tg.x * 2; \
    device const uint * g = G + tg.y * GSTRIDE; \
    const uint n = g[1]; \
    const uint rowBytes = ROWB(FF); \
    device const uchar * rowA = W + ((ulong) g[0] * D + r0) * rowBytes; \
    if (n == 1) { \
        const uint pair = g[2]; \
        device const float4 * av = (device const float4 *) (A + (ulong) pair * FF); \
        const float va = simd_sum(DOT1(rowA, FF, av, tis)); \
        const float vb = simd_sum(DOT1(rowA + rowBytes, FF, av, tis)); \
        if (tis == 0) { part[(ulong) pair * D + r0] = va; part[(ulong) pair * D + r0 + 1] = vb; } \
        return; \
    } \
    uint tk[8]; \
    float sa[8], sb[8]; \
    for (uint j = 0; j < n; ++j) tk[j] = g[2 + j]; \
    MULTI(rowA, FF, A, FF, tk, n, tis, sa); \
    MULTI(rowA + rowBytes, FF, A, FF, tk, n, tis, sb); \
    for (uint j = 0; j < n; ++j) { \
        const float va = simd_sum(sa[j]), vb = simd_sum(sb[j]); \
        if (tis == 0) { part[(ulong) tk[j] * D + r0] = va; part[(ulong) tk[j] * D + r0 + 1] = vb; } \
    } \
}

GATE_UP_G(g_gate_up_nv, nv_row_dot, nv_row_multi, NV_ROW)
GATE_UP_G(g_gate_up_h, half_row_dot, half_row_multi, H_ROW)
GATE_UP_G(g_gate_up_q8, q8_row_dot, q8_row_multi, Q8_ROW)
GATE_UP_G(g_gate_up_q4k, q4k_row_dot, q4k_row_multi, Q4K_ROW)
GATE_UP_G(g_gate_up_q5k, q5k_row_dot, q5k_row_multi, Q5K_ROW)
GATE_UP_G(g_gate_up_q50, q50_row_dot, q50_row_multi, Q50_ROW)
GATE_UP_G(g_gate_up_q20, q20_row_dot, q20_row_multi, Q20_ROW)
GATE_UP_G(g_gate_up_iq2xxs, iq2xxs_row_dot, iq2xxs_row_multi, IQ2XXS_ROW)
GATE_UP_G(g_gate_up_iq2xs, iq2xs_row_dot, iq2xs_row_multi, IQ2XS_ROW)
GATE_UP_G(g_gate_up_iq2s, iq2s_row_dot, iq2s_row_multi, IQ2S_ROW)
GATE_UP_G(g_gate_up_iq1s, iq1s_row_dot, iq1s_row_multi, IQ1S_ROW)
DOWN_G(g_down_nv, nv_row_dot, nv_row_multi, NV_ROW)
DOWN_G(g_down_h, half_row_dot, half_row_multi, H_ROW)
DOWN_G(g_down_q8, q8_row_dot, q8_row_multi, Q8_ROW)
DOWN_G(g_down_q4k, q4k_row_dot, q4k_row_multi, Q4K_ROW)
DOWN_G(g_down_q5k, q5k_row_dot, q5k_row_multi, Q5K_ROW)
DOWN_G(g_down_q50, q50_row_dot, q50_row_multi, Q50_ROW)
DOWN_G(g_down_q20, q20_row_dot, q20_row_multi, Q20_ROW)

// ================================================================================================
// Fused on-the-fly quantized MoE GEMM for prefill (0 GiB persistent expert copies, exact FP16 math).
// FC_MODE selects the packed format at pipeline specialization time:
//   0=NVFP4, 1=Q8, 2=Q4_K, 3=Q5_K, 4=Q5_0, 5=Q2_0, 6=IQ2_XXS, 7=IQ2_XS, 8=IQ2_S, 9=IQ1_S, 10=F16
// Each group of 8 consecutive lanes (c8 = tid & 7) decodes 64 consecutive K-weights of one row
// (8 weights per lane) into threadgroup half sW[128 x 64] -> Metal 4.1 MPP FP16 matmul2d.
// ================================================================================================

struct MoeQArgs { uint M; uint K; float beta; float lbeta; };

static inline uint moe_q_row_bytes(uint K) {
    switch (FC_MODE) {
        case 0u:  return NV_ROW(K);
        case 1u:  return Q8_ROW(K);
        case 2u:  return Q4K_ROW(K);
        case 3u:  return Q5K_ROW(K);
        case 4u:  return Q50_ROW(K);
        case 5u:  return Q20_ROW(K);
        case 6u:  return IQ2XXS_ROW(K);
        case 7u:  return IQ2XS_ROW(K);
        case 8u:  return IQ2S_ROW(K);
        case 9u:  return IQ1S_ROW(K);
        default:  return H_ROW(K);
    }
}

static inline void moe_q_decode64_lane(device const uchar * row, uint K, uint k0, uint c8, threadgroup half4 * dst) {
    if (FC_MODE == 0u) {
        // NVFP4: 4 sub-blocks of 16 weights; 2 lanes per sub-block (1 uint = 4 bytes = 4 low + 4 high nibbles)
        const uint sb = (k0 >> 4) + (c8 >> 1);
        const uint w = c8 & 1u;
        const float d = kUE4M3[row[sb]];
        const uint q = ((device const uint *)(row + (K >> 4)))[sb * 2u + w];
        const float2 p0 = kFP4B[q & 0xffu], p1 = kFP4B[(q >> 8) & 0xffu];
        const float2 p2 = kFP4B[(q >> 16) & 0xffu], p3 = kFP4B[q >> 24];
        const uint base4 = (c8 >> 1) * 4u + w;
        dst[base4]      = half4(float4(p0.x, p1.x, p2.x, p3.x) * d);
        dst[base4 + 2u] = half4(float4(p0.y, p1.y, p2.y, p3.y) * d);
    } else if (FC_MODE == 1u) {
        // Flat Q8: [K/32 half scales][K int8]
        const uint u = (k0 >> 5) + (c8 >> 2);
        const float sc = float(((device const half *) row)[u]);
        device const packed_char4 * qp = (device const packed_char4 *)(row + (K >> 4)) + (k0 >> 2) + c8 * 2u;
        dst[c8 * 2u]      = half4(float4(char4(qp[0])) * sc);
        dst[c8 * 2u + 1u] = half4(float4(char4(qp[1])) * sc);
    } else if (FC_MODE == 2u) {
        // Q4_K repacked
        const uint nu = K >> 5;
        const uint uOff = c8 >> 2, w = c8 & 3u;
        const uint u = (k0 >> 5) + uOff;
        device const half * dm = (device const half *) row;
        device const uchar * sm = row + (K >> 6);
        const float av = float(dm[2u * (u >> 3)]) * float(sm[2u * u]);
        const float bv = -float(dm[2u * (u >> 3) + 1u]) * float(sm[2u * u + 1u]);
        const uint v = ((device const uint *)(row + (K >> 6) + nu * 2u))[u * 4u + w];
        dst[uOff * 8u + w]      = half4(float4(as_type<uchar4>(v & 0x0F0F0F0Fu)) * av + bv);
        dst[uOff * 8u + 4u + w] = half4(float4(as_type<uchar4>((v >> 4) & 0x0F0F0F0Fu)) * av + bv);
    } else if (FC_MODE == 3u) {
        // Q5_K repacked
        const uint nu = K >> 5;
        const uint uOff = c8 >> 2, w = c8 & 3u;
        const uint u = (k0 >> 5) + uOff;
        device const half * dm = (device const half *) row;
        device const uchar * sm = row + (K >> 6);
        const float av = float(dm[2u * (u >> 3)]) * float(sm[2u * u]);
        const float bv = -float(dm[2u * (u >> 3) + 1u]) * float(sm[2u * u + 1u]);
        device const uint * qh = (device const uint *)(row + (K >> 6) + nu * 2u);
        const uint hi = qh[u];
        const uint v = (qh + nu)[u * 4u + w];
        const uint4 sh = uint4(0, 1, 2, 3) + 4u * w;
        dst[uOff * 8u + w]      = half4((float4(as_type<uchar4>(v & 0x0F0F0F0Fu)) + float4((uint4(hi) >> sh) & 1u) * 16.0f) * av + bv);
        dst[uOff * 8u + 4u + w] = half4((float4(as_type<uchar4>((v >> 4) & 0x0F0F0F0Fu)) + float4((uint4(hi) >> (sh + 16u)) & 1u) * 16.0f) * av + bv);
    } else if (FC_MODE == 4u) {
        // Q5_0 repacked
        const uint nu = K >> 5;
        const uint uOff = c8 >> 2, w = c8 & 3u;
        const uint u = (k0 >> 5) + uOff;
        const float d = float(((device const half *) row)[u]);
        device const uint * qh = (device const uint *)(row + nu * 2u);
        const uint hi = qh[u];
        const uint v = (qh + nu)[u * 4u + w];
        const uint4 sh = uint4(0, 1, 2, 3) + 4u * w;
        dst[uOff * 8u + w]      = half4((float4(as_type<uchar4>(v & 0x0F0F0F0Fu)) + float4((uint4(hi) >> sh) & 1u) * 16.0f - 16.0f) * d);
        dst[uOff * 8u + 4u + w] = half4((float4(as_type<uchar4>((v >> 4) & 0x0F0F0F0Fu)) + float4((uint4(hi) >> (sh + 16u)) & 1u) * 16.0f - 16.0f) * d);
    } else if (FC_MODE == 5u) {
        // Q2_0 repacked
        const float d = float(((device const half *) row)[k0 >> 6]);
        const uint c = ((device const uint *)(row + ((K / 64u * 2u + 3u) & ~3u)))[(k0 >> 4) + (c8 >> 1)];
        const uint sh = (c8 & 1u) ? 16u : 0u;
        dst[c8 * 2u]      = half4((float4((uint4(c) >> (uint4(0, 2, 4, 6) + sh)) & 3u) - 1.0f) * d);
        dst[c8 * 2u + 1u] = half4((float4((uint4(c) >> (uint4(8, 10, 12, 14) + sh)) & 3u) - 1.0f) * d);
    } else if (FC_MODE == 6u) {
        // IQ2_XXS repacked (1 group of 8 weights per lane)
        const uint g = (k0 >> 3) + c8;
        const uint u = g >> 2, l = g & 3u;
        device const uint * q = (device const uint *)(row + QHDR(K));
        const uint a0 = q[2u * u], a1 = q[2u * u + 1u];
        const float db = float(((device const half *) row)[u >> 3]) * (0.5f + float(a1 >> 28)) * 0.25f;
        const uint2 gr = kIQ2XXS[(a0 >> (8u * l)) & 255u];
        const uint sgn = kSigns[(a1 >> (7u * l)) & 127u];
        const uint4 sh = uint4(0, 1, 2, 3);
        dst[c8 * 2u]      = half4(float4(as_type<uchar4>(gr.x)) * (1.0f - 2.0f * float4((uint4(sgn) >> sh) & 1u)) * db);
        dst[c8 * 2u + 1u] = half4(float4(as_type<uchar4>(gr.y)) * (1.0f - 2.0f * float4((uint4(sgn) >> (sh + 4u)) & 1u)) * db);
    } else if (FC_MODE == 7u) {
        // IQ2_XS repacked
        const uint g = (k0 >> 3) + c8;
        const uint u = g >> 2, l = g & 3u;
        device const uchar * sc = row + QHDR(K);
        const uint qq = ((device const ushort *)(sc + (K >> 5)))[g];
        const float db = float(((device const half *) row)[u >> 3]) * (0.5f + float((uint(sc[u]) >> (4u * (l >> 1))) & 15u)) * 0.25f;
        const uint2 gr = kIQ2XS[qq & 511u];
        const uint sgn = kSigns[qq >> 9];
        const uint4 sh = uint4(0, 1, 2, 3);
        dst[c8 * 2u]      = half4(float4(as_type<uchar4>(gr.x)) * (1.0f - 2.0f * float4((uint4(sgn) >> sh) & 1u)) * db);
        dst[c8 * 2u + 1u] = half4(float4(as_type<uchar4>(gr.y)) * (1.0f - 2.0f * float4((uint4(sgn) >> (sh + 4u)) & 1u)) * db);
    } else if (FC_MODE == 8u) {
        // IQ2_S repacked
        const uint g = (k0 >> 3) + c8;
        const uint u = g >> 2, l = g & 3u;
        device const uchar * sc = row + QHDR(K);
        device const uchar * qh = sc + (K >> 5);
        device const uchar * qs = qh + (K >> 5);
        const float db = float(((device const half *) row)[u >> 3]) * (0.5f + float((uint(sc[u]) >> (4u * (l >> 1))) & 15u)) * 0.25f;
        const uint2 gr = kIQ2S[uint(qs[g]) | ((uint(qh[u]) << (8u - 2u * l)) & 0x300u)];
        const uint sgn = (qs + (K >> 3))[g];
        const uint4 sh = uint4(0, 1, 2, 3);
        dst[c8 * 2u]      = half4(float4(as_type<uchar4>(gr.x)) * (1.0f - 2.0f * float4((uint4(sgn) >> sh) & 1u)) * db);
        dst[c8 * 2u + 1u] = half4(float4(as_type<uchar4>(gr.y)) * (1.0f - 2.0f * float4((uint4(sgn) >> (sh + 4u)) & 1u)) * db);
    } else if (FC_MODE == 9u) {
        // IQ1_S repacked
        const uint g = (k0 >> 3) + c8;
        const uint u = g >> 2, l = g & 3u;
        device const ushort * qh = (device const ushort *)(row + QHDR(K));
        const uint h = qh[u];
        const float dl = float(((device const half *) row)[u >> 3]) * float(2u * ((h >> 12) & 7u) + 1u);
        const float delta = (h & 0x8000u) ? -0.125f : 0.125f;
        const uint2 gr = kIQ1S[uint(((device const uchar *)(qh + (K >> 5)))[g]) | (((h >> (3u * l)) & 7u) << 8)];
        dst[c8 * 2u]      = half4((float4(as_type<char4>(gr.x)) + delta) * dl);
        dst[c8 * 2u + 1u] = half4((float4(as_type<char4>(gr.y)) + delta) * dl);
    } else {
        // FP16
        device const half4 * hp = (device const half4 *) row + (k0 >> 2) + c8 * 2u;
        dst[c8 * 2u]      = hp[0];
        dst[c8 * 2u + 1u] = hp[1];
    }
}

static inline float4 situ4(float4 g, float4 u, float beta, float lbeta) {
    return beta * tanh(g / beta) / (1.0f + exp(-g)) * lbeta * tanh(u / lbeta);
}

// Fused quantized MoE Gate + Up + situ() GEMM (64x128x64, 4 SG = 128 threads, 16 KB TG staging).
// Writes activated half directly to A[R x FF], eliminating bH and k_act.
kernel void k_gemm_moe_q_gu(constant MoeQArgs & a, device const half * Xg, device const uchar * W,
                            device const float * scaleGU, device half * A, device const uint * tiles,
                            uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sW[128 * 64];
    const uint e = tiles[3 * tg.x], r0 = tiles[3 * tg.x + 1];
    const int tn = (int) tiles[3 * tg.x + 2];
    const uint m0 = tg.y * 64u;
    const uint rowB = moe_q_row_bytes(a.K);
    device const uchar * gBase = W + ((ulong) e * (2u * FF) + m0) * rowB;
    device const uchar * uBase = gBase + (ulong) FF * rowB;

    const uint rBase = tid >> 3;  // 0..15
    const uint c8 = tid & 7u;     // 0..7

    auto tB0 = tensor((device half *) Xg + (ulong) r0 * a.K, dextents<int32_t, 2>(64, tn), array<int, 2>({1, (int) a.K}));
    auto tW  = tensor(sW, extents<int32_t, 64, 128>(), array<int, 2>({1, 64}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(64, 128, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto cGU = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tW), float>();
    #pragma unroll
    for (ushort i = 0; i < cGU.get_capacity(); ++i) if (cGU.is_valid_element(i)) cGU[i] = 0.0f;

    for (uint k0 = 0; k0 < a.K; k0 += 64u) {
        auto tBk = tensor((device half *) Xg + (ulong) r0 * a.K + k0, dextents<int32_t, 2>(64, tn), array<int, 2>({1, (int) a.K}));
        #pragma unroll
        for (uint rr = 0; rr < 4u; ++rr) {
            const uint r = rBase + rr * 16u;
            moe_q_decode64_lane(gBase + (ulong) r * rowB, a.K, k0, c8, (threadgroup half4 *)(sW + r * 64u));
            moe_q_decode64_lane(uBase + (ulong) r * rowB, a.K, k0, c8, (threadgroup half4 *)(sW + (r + 64u) * 64u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tBk, tW, cGU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse sW as [64 tokens x 128 cols] bfloat staging (FP32 exponent range) for fused situ(gate*s, up*s)
    const float sg = scaleGU[e];
    auto cB = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tW), bfloat>();
    #pragma unroll
    for (ushort i = 0; i < cGU.get_capacity(); ++i)
        if (cGU.is_valid_element(i)) cB[i] = bfloat(cGU[i] * sg);
    threadgroup bfloat * sB = (threadgroup bfloat *) sW;
    auto tOut = tensor(sB, dextents<int32_t, 2>(128, tn), array<int, 2>({1, 128}));
    cB.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col4 = tid & 15u;  // 16 x 4 = 64 cols
    for (uint row = tid >> 4; row < (uint) tn; row += 8u) {
        const float4 g = float4(((threadgroup bfloat4 *)(sB + row * 128u))[col4]);
        const float4 u = float4(((threadgroup bfloat4 *)(sB + row * 128u + 64u))[col4]);
        ((device half4 *)(A + (ulong) (r0 + row) * FF + m0))[col4] = half4(situ4(g, u, a.beta, a.lbeta));
    }
}

// Fused quantized MoE Down GEMM (64x128x64, 4 SG = 128 threads, 16 KB TG staging -> bfloat bOe).
kernel void k_gemm_moe_q_dn(constant MoeQArgs & a, device const half * A, device const uchar * W,
                            device bfloat * Oe, device const uint * tiles,
                            uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half sW[128 * 64];
    const uint e = tiles[3 * tg.x], r0 = tiles[3 * tg.x + 1];
    const int tn = (int) tiles[3 * tg.x + 2];
    const uint m0 = tg.y * 128u;
    const uint rowB = moe_q_row_bytes(a.K);
    device const uchar * dBase = W + ((ulong) e * a.M + m0) * rowB;

    const uint rBase = tid >> 3;  // 0..15
    const uint c8 = tid & 7u;

    auto tB0 = tensor((device half *) A + (ulong) r0 * a.K, dextents<int32_t, 2>(64, tn), array<int, 2>({1, (int) a.K}));
    auto tW  = tensor(sW, extents<int32_t, 64, 128>(), array<int, 2>({1, 64}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(64, 128, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto cT = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tW), float>();
    #pragma unroll
    for (ushort i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0.0f;

    for (uint k0 = 0; k0 < a.K; k0 += 64u) {
        auto tBk = tensor((device half *) A + (ulong) r0 * a.K + k0, dextents<int32_t, 2>(64, tn), array<int, 2>({1, (int) a.K}));
        #pragma unroll
        for (uint rr = 0; rr < 8u; ++rr) {
            const uint r = rBase + rr * 16u;
            moe_q_decode64_lane(dBase + (ulong) r * rowB, a.K, k0, c8, (threadgroup half4 *)(sW + r * 64u));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tBk, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto cB = mm.get_destination_cooperative_tensor<decltype(tB0), decltype(tW), bfloat>();
    #pragma unroll
    for (ushort i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cB[i] = bfloat(cT[i]);
    auto tD = tensor(Oe + (ulong) r0 * a.M + m0, dextents<int32_t, 2>(128, tn), array<int, 2>({1, (int) a.M}));
    cB.store(tD);
}

// ================================================================================================
// Fast 1-pass SIMD-only Hadamard-INT8 expansion into 1 GB scratch (0 GiB persistent expert copies)
// feeding Metal 4.1 INT8 Neural Accelerator k_gemm_moe_i8 (~120 TOPS).
// Zero smem for weights/activations (24 B TG mem total), 1 TG barrier, exact 3 blocks/SG.
// ================================================================================================

// 1-pass orthogonal block-128 Hadamard + per-row INT8 quantization for FP16 [rows x D] (192 threads = 6 SG)
kernel void k_had1_quant_h(constant HadQArgs & a, device const half * src, device int8_t * dstQ, device float * dstS,
                           uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float smx[6];
    const uint r = tg.x;
    device const half4 * sp = (device const half4 *)(src + (ulong) r * a.lds);
    float4 vals[3];
    float mx = 0.0f;
    #pragma unroll
    for (uint cnt = 0; cnt < 3u; ++cnt) {
        const uint b = sg + cnt * 6u;
        float4 v = float4(sp[b * 32u + uint(lane)]);
        v = fwht128_sg(v * rad4_sign(b * 128u + uint(lane) * 4u, 0u), lane);
        vals[cnt] = v;
        const float4 av = abs(v);
        mx = max(mx, max(max(av.x, av.y), max(av.z, av.w)));
    }
    mx = simd_max(mx);
    if (lane == 0) smx[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmx = max(max(max(smx[0], smx[1]), max(smx[2], smx[3])), max(smx[4], smx[5]));
    const float sc = gmx * (1.0f / 127.0f);
    const float inv = gmx > 0.0f ? (127.0f / gmx) : 0.0f;
    if (sg == 0 && lane == 0) dstS[r] = sc;
    device packed_char4 * dp = (device packed_char4 *)(dstQ + (ulong) r * a.K);
    #pragma unroll
    for (uint cnt = 0; cnt < 3u; ++cnt) {
        const uint b = sg + cnt * 6u;
        dp[b * 32u + uint(lane)] = char4(rint(clamp(vals[cnt] * inv, -127.0f, 127.0f)));
    }
}

// Fused situ(gate, up) + 1-pass Hadamard-INT8 quantization reading bfloat H [R x 2*FF] (96 threads = 3 SG)
kernel void k_act_i8_1(constant RowsArgs & a, device const bfloat * H, device const float * rowScale,
                       device int8_t * dstQ, device float * dstS,
                       uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float smx[3];
    const uint r = tg.x;
    const float s = rowScale[r];
    device const bfloat4 * hg = (device const bfloat4 *)(H + (ulong) r * 2 * FF);
    device const bfloat4 * hu = (device const bfloat4 *)(H + (ulong) r * 2 * FF + FF);
    float4 vals[3];
    float mx = 0.0f;
    #pragma unroll
    for (uint cnt = 0; cnt < 3u; ++cnt) {
        const uint b = sg + cnt * 3u;
        const uint idx = b * 32u + uint(lane);
        const float4 g = float4(hg[idx]) * s;
        const float4 u = float4(hu[idx]) * s;
        float4 v = a.beta * tanh(g / a.beta) / (1.0f + exp(-g)) * a.lbeta * tanh(u / a.lbeta);
        v = fwht128_sg(v * rad4_sign(b * 128u + uint(lane) * 4u, 0u), lane);
        vals[cnt] = v;
        const float4 av = abs(v);
        mx = max(mx, max(max(av.x, av.y), max(av.z, av.w)));
    }
    mx = simd_max(mx);
    if (lane == 0) smx[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmx = max(max(smx[0], smx[1]), smx[2]);
    const float sc = gmx * (1.0f / 127.0f);
    const float inv = gmx > 0.0f ? (127.0f / gmx) : 0.0f;
    if (sg == 0 && lane == 0) dstS[r] = sc;
    device packed_char4 * dp = (device packed_char4 *)(dstQ + (ulong) r * FF);
    #pragma unroll
    for (uint cnt = 0; cnt < 3u; ++cnt) {
        const uint b = sg + cnt * 3u;
        dp[b * 32u + uint(lane)] = char4(rint(clamp(vals[cnt] * inv, -127.0f, 127.0f)));
    }
}

// Unified 1-pass Hadamard-INT8 expert expansion across all 11 formats (FC_MODE = MoeFmt).
// Grid: (rowsPerExp, nActive); 192 threads (6 SG) for K=2304, 96 threads (3 SG) for K=1152 (always 3 blocks/SG).
// If a.pad != 0, e = tg.y directly (all NEXP experts, independent of routing!); else e = activeExps[tg.y].
kernel void k_xhad1(constant XHadArgs & a, device const uchar * src, device const uint * activeExps,
                    device int8_t * dstQ, device float * dstS,
                    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float smx[6];
    const uint e = a.pad ? tg.y : activeExps[tg.y];
    const uint r = e * a.rowsPerExp + tg.x;
    const uint nsg = (a.K == D) ? 6u : 3u;
    const uint rowB = moe_q_row_bytes(a.K);
    device const uchar * row = src + (ulong) r * rowB;
    float4 vals[3];
    float mx = 0.0f;
    #pragma unroll
    for (uint cnt = 0; cnt < 3u; ++cnt) {
        const uint b = sg + cnt * nsg;
        float4 v;
        if (FC_MODE == 0u) {
            const uint nsub = a.K >> 4;
            const uint sb = b * 8u + (uint(lane) >> 2);
            const uint sub = uint(lane) & 3u;
            const float d = kUE4M3[row[sb]];
            const uint word = ((device const uint *)(row + nsub))[sb * 2u + (sub & 1u)];
            const uint sh = (sub >= 2u) ? 4u : 0u;
            v = float4(kFP4[(word >> sh) & 15u], kFP4[(word >> (8u + sh)) & 15u],
                       kFP4[(word >> (16u + sh)) & 15u], kFP4[(word >> (24u + sh)) & 15u]) * d;
        } else if (FC_MODE == 1u) {
            const uint u = b * 4u + (uint(lane) >> 3);
            const float sc = float(((device const half *) row)[u]);
            v = float4(char4(((device const packed_char4 *)(row + (a.K >> 4)))[b * 32u + uint(lane)])) * sc;
        } else if (FC_MODE == 2u) {
            const uint nu = a.K >> 5;
            const uint u = b * 4u + (uint(lane) >> 3);
            const uint sub = uint(lane) & 7u;
            device const half * dm = (device const half *) row;
            device const uchar * sm = row + (a.K >> 6);
            const float av = float(dm[2u * (u >> 3)]) * float(sm[2u * u]);
            const float bv = -float(dm[2u * (u >> 3) + 1u]) * float(sm[2u * u + 1u]);
            const uint qv = ((device const uint *)(row + (a.K >> 6) + nu * 2u))[u * 4u + (sub & 3u)];
            const uint nib = (sub >= 4u) ? ((qv >> 4) & 0x0F0F0F0Fu) : (qv & 0x0F0F0F0Fu);
            v = float4(as_type<uchar4>(nib)) * av + bv;
        } else if (FC_MODE == 3u) {
            const uint nu = a.K >> 5;
            const uint u = b * 4u + (uint(lane) >> 3);
            const uint sub = uint(lane) & 7u;
            device const half * dm = (device const half *) row;
            device const uchar * sm = row + (a.K >> 6);
            const float av = float(dm[2u * (u >> 3)]) * float(sm[2u * u]);
            const float bv = -float(dm[2u * (u >> 3) + 1u]) * float(sm[2u * u + 1u]);
            device const uint * qh = (device const uint *)(row + (a.K >> 6) + nu * 2u);
            const uint hi = qh[u];
            const uint w = sub & 3u;
            const uint qv = (qh + nu)[u * 4u + w];
            const uint nib = (sub >= 4u) ? ((qv >> 4) & 0x0F0F0F0Fu) : (qv & 0x0F0F0F0Fu);
            const uint4 sh = uint4(0, 1, 2, 3) + 4u * w + ((sub >= 4u) ? 16u : 0u);
            v = (float4(as_type<uchar4>(nib)) + float4((uint4(hi) >> sh) & 1u) * 16.0f) * av + bv;
        } else if (FC_MODE == 4u) {
            const uint nu = a.K >> 5;
            const uint u = b * 4u + (uint(lane) >> 3);
            const uint sub = uint(lane) & 7u;
            const float d = float(((device const half *) row)[u]);
            device const uint * qh = (device const uint *)(row + nu * 2u);
            const uint hi = qh[u];
            const uint w = sub & 3u;
            const uint qv = (qh + nu)[u * 4u + w];
            const uint nib = (sub >= 4u) ? ((qv >> 4) & 0x0F0F0F0Fu) : (qv & 0x0F0F0F0Fu);
            const uint4 sh = uint4(0, 1, 2, 3) + 4u * w + ((sub >= 4u) ? 16u : 0u);
            v = (float4(as_type<uchar4>(nib)) + float4((uint4(hi) >> sh) & 1u) * 16.0f - 16.0f) * d;
        } else if (FC_MODE == 5u) {
            const uint u = b * 8u + (uint(lane) >> 2);
            const uint k = uint(lane) & 3u;
            const uint c = ((device const uint *)(row + ((a.K / 64u * 2u + 3u) & ~3u)))[u];
            const float d = float(((device const half *) row)[u >> 2]);
            v = (float4((uint4(c) >> (uint4(0, 2, 4, 6) + 8u * k)) & 3u) - 1.0f) * d;
        } else if (FC_MODE == 6u) {
            const uint g = b * 16u + (uint(lane) >> 1);
            const uint u = g >> 2, l = g & 3u;
            device const uint * q = (device const uint *)(row + QHDR(a.K));
            const uint a0 = q[2u * u], a1 = q[2u * u + 1u];
            const float db = float(((device const half *) row)[u >> 3]) * (0.5f + float(a1 >> 28)) * 0.25f;
            const uint2 gr = kIQ2XXS[(a0 >> (8u * l)) & 255u];
            const uint sgn = kSigns[(a1 >> (7u * l)) & 127u];
            const uint hi4 = uint(lane) & 1u;
            const uint4 sh = uint4(0, 1, 2, 3) + (hi4 ? 4u : 0u);
            v = float4(as_type<uchar4>(hi4 ? gr.y : gr.x)) * (1.0f - 2.0f * float4((uint4(sgn) >> sh) & 1u)) * db;
        } else if (FC_MODE == 7u) {
            const uint g = b * 16u + (uint(lane) >> 1);
            const uint u = g >> 2, l = g & 3u;
            device const uchar * sc = row + QHDR(a.K);
            const uint qq = ((device const ushort *)(sc + (a.K >> 5)))[g];
            const float db = float(((device const half *) row)[u >> 3]) * (0.5f + float((uint(sc[u]) >> (4u * (l >> 1))) & 15u)) * 0.25f;
            const uint2 gr = kIQ2XS[qq & 511u];
            const uint sgn = kSigns[qq >> 9];
            const uint hi4 = uint(lane) & 1u;
            const uint4 sh = uint4(0, 1, 2, 3) + (hi4 ? 4u : 0u);
            v = float4(as_type<uchar4>(hi4 ? gr.y : gr.x)) * (1.0f - 2.0f * float4((uint4(sgn) >> sh) & 1u)) * db;
        } else if (FC_MODE == 8u) {
            const uint g = b * 16u + (uint(lane) >> 1);
            const uint u = g >> 2, l = g & 3u;
            device const uchar * sc = row + QHDR(a.K);
            device const uchar * qh = sc + (a.K >> 5);
            device const uchar * qs = qh + (a.K >> 5);
            const float db = float(((device const half *) row)[u >> 3]) * (0.5f + float((uint(sc[u]) >> (4u * (l >> 1))) & 15u)) * 0.25f;
            const uint2 gr = kIQ2S[uint(qs[g]) | ((uint(qh[u]) << (8u - 2u * l)) & 0x300u)];
            const uint sgn = (qs + (a.K >> 3))[g];
            const uint hi4 = uint(lane) & 1u;
            const uint4 sh = uint4(0, 1, 2, 3) + (hi4 ? 4u : 0u);
            v = float4(as_type<uchar4>(hi4 ? gr.y : gr.x)) * (1.0f - 2.0f * float4((uint4(sgn) >> sh) & 1u)) * db;
        } else if (FC_MODE == 9u) {
            const uint g = b * 16u + (uint(lane) >> 1);
            const uint u = g >> 2, l = g & 3u;
            device const ushort * qh = (device const ushort *)(row + QHDR(a.K));
            const uint h = qh[u];
            const float dl = float(((device const half *) row)[u >> 3]) * float(2u * ((h >> 12) & 7u) + 1u);
            const float delta = (h & 0x8000u) ? -0.125f : 0.125f;
            const uint2 gr = kIQ1S[uint(((device const uchar *)(qh + (a.K >> 5)))[g]) | (((h >> (3u * l)) & 7u) << 8)];
            const uint hi4 = uint(lane) & 1u;
            v = (float4(as_type<char4>(hi4 ? gr.y : gr.x)) + delta) * dl;
        } else {
            v = float4(((device const half4 *) row)[b * 32u + uint(lane)]);
        }
        v = fwht128_sg(v * rad4_sign(b * 128u + uint(lane) * 4u, 0u), lane);
        vals[cnt] = v;
        const float4 av = abs(v);
        mx = max(mx, max(max(av.x, av.y), max(av.z, av.w)));
    }
    mx = simd_max(mx);
    if (lane == 0) smx[sg] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gmx = max(max(smx[0], smx[1]), smx[2]);
    if (nsg == 6u) gmx = max(gmx, max(max(smx[3], smx[4]), smx[5]));
    const float sc = gmx * (1.0f / 127.0f);
    const float inv = gmx > 0.0f ? (127.0f / gmx) : 0.0f;
    if (sg == 0 && lane == 0) dstS[r] = sc;
    device packed_char4 * dp = (device packed_char4 *)(dstQ + (ulong) r * a.K);
    #pragma unroll
    for (uint cnt = 0; cnt < 3u; ++cnt) {
        const uint b = sg + cnt * nsg;
        dp[b * 32u + uint(lane)] = char4(rint(clamp(vals[cnt] * inv, -127.0f, 127.0f)));
    }
}
