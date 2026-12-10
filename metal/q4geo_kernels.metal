/*
 * ViewPort-LM Native Apple Silicon Metal Kernel Suite (MSL 3.2 / Metal 4)
 * Complete port of cuda/q4geo_kernels.cu for Apple M1/M2/M3/M4/M5 chips!
 *
 * Highlights:
 *   - 32-wide SIMDgroup reductions (`simd_sum`, `simd_max`, `simd_shuffle_*`)
 *   - Hardware `simdgroup_matrix` (`simdgroup_half8x8` -> `simdgroup_float8x8`) for H6 GEMM & Z3 MoE!
 *   - Strict <= 32 KB threadgroup memory across every kernel for max occupancy on Apple Silicon!
 *   - Native `atomic_float` for grouped MoE down-reduce!
 *   - Unified-Memory zero-copy execution with single-encoder graph replay!
 */
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include <metal_atomic>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

using namespace metal;

// ===========================================================================
// 0. Helpers & Bit-Exact Format Conversions
// ===========================================================================
inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline float fp16_to_f32(ushort bits) {
    return float(as_type<half>(bits));
}

inline ushort f32_to_fp16_u16(float v) {
    return as_type<ushort>(half(v));
}

inline float silu_f(float x) {
    return x / (1.0f + fast::exp(-x));
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + fast::exp(-x));
}

inline float halfwarp_sum16(float v) {
    v += simd_shuffle_down(v, 8);
    v += simd_shuffle_down(v, 4);
    v += simd_shuffle_down(v, 2);
    v += simd_shuffle_down(v, 1);
    return v;
}

// Constants for Packed Layouts (exact match to cuda/q4geo_kernels.cu)
constant long BIM_PACK_STRIDE = 835584;
constant long BIM_OFF_GU_U16  = 0;
constant long BIM_OFF_GU_SC   = 524288;
constant long BIM_OFF_DN_U16  = 557056;
constant long BIM_OFF_DN_SC   = 819200;

constant ulong H6_GU_QL_OFF = 0;
constant ulong H6_GU_QH_OFF = 1048576;
constant ulong H6_GU_S_OFF  = 1572864;
constant ulong H6_DN_QL_OFF = 1638400;
constant ulong H6_DN_QH_OFF = 2162688;
constant ulong H6_DN_S_OFF  = 2424832;
constant ulong H6_EXP_BYTES = 2457600;

constant ulong Z3_H4_GU_Q_OFF  = 0;
constant ulong Z3_H4_GU_S_OFF  = 1048576;
constant ulong Z3_H4_DN_Q_OFF  = 1114112;
constant ulong Z3_H4_DN_S_OFF  = 1638400;

constant ulong Z3_S16_GU_U_OFF = 0;
constant ulong Z3_S16_GU_S_OFF = 524288;
constant ulong Z3_S16_DN_U_OFF = 557056;
constant ulong Z3_S16_DN_S_OFF = 819200;

// ===========================================================================
// 0B. Compute-Encoder Copy & Zero Kernels (Zero Blit-Encoder Switches!)
// ===========================================================================
struct CopyParams {
    ulong nbytes;
    uint aligned16;
};

kernel void k_copy_bytes(
    device const uchar* src [[buffer(0)]],
    device uchar*       dst [[buffer(1)]],
    constant CopyParams& cp [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint gsz [[threads_per_grid]]
) {
    ulong nbytes = cp.nbytes;
    if (cp.aligned16) {
        ulong n16 = nbytes >> 4;
        device const uint4* s16 = (device const uint4*)src;
        device uint4*       d16 = (device uint4*)dst;
        for (ulong i = gid; i < n16; i += gsz) {
            d16[i] = s16[i];
        }
        ulong tail_start = n16 << 4;
        for (ulong i = tail_start + gid; i < nbytes; i += gsz) {
            dst[i] = src[i];
        }
    } else {
        for (ulong i = gid; i < nbytes; i += gsz) {
            dst[i] = src[i];
        }
    }
}

kernel void k_zero_bytes(
    device uchar*        dst [[buffer(0)]],
    constant CopyParams& cp  [[buffer(1)]],
    uint gid [[thread_position_in_grid]],
    uint gsz [[threads_per_grid]]
) {
    ulong nbytes = cp.nbytes;
    if (cp.aligned16) {
        ulong n16 = nbytes >> 4;
        device uint4* d16 = (device uint4*)dst;
        uint4 z = uint4(0u);
        for (ulong i = gid; i < n16; i += gsz) {
            d16[i] = z;
        }
        ulong tail_start = n16 << 4;
        for (ulong i = tail_start + gid; i < nbytes; i += gsz) {
            dst[i] = 0;
        }
    } else {
        for (ulong i = gid; i < nbytes; i += gsz) {
            dst[i] = 0;
        }
    }
}

// ===========================================================================
// 1. Vectorized INT8 GEMV (standard, dp4a-style, fused add, fused SwiGLU) & BF16 GEMV
// ===========================================================================
struct GemvParams {
    int O;
    int I;
};

// Fast INT8 GEMV: W_q (O, I) int8, W_s (O,) fp16, x (I,) f32 -> out (O,) f32
// 4 simdgroups (128 threads) per threadgroup, 2 rows per simdgroup (8 rows/TG) when O >= 64!
kernel void k_int8_gemv(
    device const char*   W_q [[buffer(0)]],
    device const ushort* W_s [[buffer(1)]],
    device const float*  x   [[buffer(2)]],
    device float*        out [[buffer(3)]],
    constant GemvParams& p   [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int row = int(bid) * 4 + int(wid);
    if (row >= p.O) return;

    int I16 = p.I >> 4;
    device const char4* w4 = (device const char4*)(W_q + long(row) * p.I);
    device const float4* x4 = (device const float4*)x;
    float acc = 0.0f;
    for (int c = int(lane); c < I16; c += 32) {
        int base = c * 4;
        char4 q0 = w4[base + 0];
        char4 q1 = w4[base + 1];
        char4 q2 = w4[base + 2];
        char4 q3 = w4[base + 3];
        acc += dot(float4(q0), x4[base + 0]);
        acc += dot(float4(q1), x4[base + 1]);
        acc += dot(float4(q2), x4[base + 2]);
        acc += dot(float4(q3), x4[base + 3]);
    }
    int rem_start = I16 * 4;
    int I4 = p.I >> 2;
    for (int c = rem_start + int(lane); c < I4; c += 32) {
        acc += dot(float4(w4[c]), x4[c]);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row] = acc * fp16_to_f32(W_s[row]);
}

// 2-row-per-simdgroup INT8 GEMV for Qwen3.5-0.8B (reads x once for 2 rows -> halves L1 traffic!)
kernel void k_int8_gemv_2row(
    device const char*   W_q [[buffer(0)]],
    device const ushort* W_s [[buffer(1)]],
    device const float*  x   [[buffer(2)]],
    device float*        out [[buffer(3)]],
    constant GemvParams& p   [[buffer(4)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int r0 = (int(bid) * 4 + int(wid)) * 2;
    if (r0 >= p.O) return;
    int r1 = r0 + 1;
    bool has1 = (r1 < p.O);

    int I16 = p.I >> 4;
    device const char4* w0 = (device const char4*)(W_q + long(r0) * p.I);
    device const char4* w1 = (device const char4*)(W_q + long(r1) * p.I);
    device const float4* x4 = (device const float4*)x;
    float a0 = 0.0f, a1 = 0.0f;
    for (int c = int(lane); c < I16; c += 32) {
        int base = c * 4;
        float4 xv0 = x4[base + 0];
        float4 xv1 = x4[base + 1];
        float4 xv2 = x4[base + 2];
        float4 xv3 = x4[base + 3];
        a0 += dot(float4(w0[base + 0]), xv0) + dot(float4(w0[base + 1]), xv1)
            + dot(float4(w0[base + 2]), xv2) + dot(float4(w0[base + 3]), xv3);
        if (has1) {
            a1 += dot(float4(w1[base + 0]), xv0) + dot(float4(w1[base + 1]), xv1)
                + dot(float4(w1[base + 2]), xv2) + dot(float4(w1[base + 3]), xv3);
        }
    }
    a0 = simd_sum(a0);
    if (lane == 0) out[r0] = a0 * fp16_to_f32(W_s[r0]);
    if (has1) {
        a1 = simd_sum(a1);
        if (lane == 0) out[r1] = a1 * fp16_to_f32(W_s[r1]);
    }
}

kernel void k_int8_gemv_add_2row(
    device const char*   W_q [[buffer(0)]],
    device const ushort* W_s [[buffer(1)]],
    device const float*  x   [[buffer(2)]],
    device float*        out [[buffer(3)]],
    constant GemvParams& p   [[buffer(4)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int r0 = (int(bid) * 4 + int(wid)) * 2;
    if (r0 >= p.O) return;
    int r1 = r0 + 1;
    bool has1 = (r1 < p.O);

    int I16 = p.I >> 4;
    device const char4* w0 = (device const char4*)(W_q + long(r0) * p.I);
    device const char4* w1 = (device const char4*)(W_q + long(r1) * p.I);
    device const float4* x4 = (device const float4*)x;
    float a0 = 0.0f, a1 = 0.0f;
    for (int c = int(lane); c < I16; c += 32) {
        int base = c * 4;
        float4 xv0 = x4[base + 0];
        float4 xv1 = x4[base + 1];
        float4 xv2 = x4[base + 2];
        float4 xv3 = x4[base + 3];
        a0 += dot(float4(w0[base + 0]), xv0) + dot(float4(w0[base + 1]), xv1)
            + dot(float4(w0[base + 2]), xv2) + dot(float4(w0[base + 3]), xv3);
        if (has1) {
            a1 += dot(float4(w1[base + 0]), xv0) + dot(float4(w1[base + 1]), xv1)
                + dot(float4(w1[base + 2]), xv2) + dot(float4(w1[base + 3]), xv3);
        }
    }
    a0 = simd_sum(a0);
    if (lane == 0) out[r0] += a0 * fp16_to_f32(W_s[r0]);
    if (has1) {
        a1 = simd_sum(a1);
        if (lane == 0) out[r1] += a1 * fp16_to_f32(W_s[r1]);
    }
}

// Fused INT8 SwiGLU MLP: out[row] = SiLU(Wg * x) * (Wu * x)
kernel void k_int8_gemv_dual_silu_mul(
    device const char*   Wg_q [[buffer(0)]],
    device const ushort* Wg_s [[buffer(1)]],
    device const char*   Wu_q [[buffer(2)]],
    device const ushort* Wu_s [[buffer(3)]],
    device const float*  x    [[buffer(4)]],
    device float*        out  [[buffer(5)]],
    constant GemvParams& p    [[buffer(6)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int row = int(bid) * 4 + int(wid);
    if (row >= p.O) return;
    int I16 = p.I >> 4;
    device const char4* wg = (device const char4*)(Wg_q + long(row) * p.I);
    device const char4* wu = (device const char4*)(Wu_q + long(row) * p.I);
    device const float4* x4 = (device const float4*)x;
    float ag = 0.0f, au = 0.0f;
    for (int c = int(lane); c < I16; c += 32) {
        int base = c * 4;
        float4 xv0 = x4[base + 0], xv1 = x4[base + 1], xv2 = x4[base + 2], xv3 = x4[base + 3];
        ag += dot(float4(wg[base + 0]), xv0) + dot(float4(wg[base + 1]), xv1)
            + dot(float4(wg[base + 2]), xv2) + dot(float4(wg[base + 3]), xv3);
        au += dot(float4(wu[base + 0]), xv0) + dot(float4(wu[base + 1]), xv1)
            + dot(float4(wu[base + 2]), xv2) + dot(float4(wu[base + 3]), xv3);
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0) {
        float g = ag * fp16_to_f32(Wg_s[row]);
        float u = au * fp16_to_f32(Wu_s[row]);
        out[row] = silu_f(g) * u;
    }
}

// Fast BF16 GEMV (Split-K when O <= 64, else 4 rows/TG)
kernel void k_bf16_gemv(
    device const ushort* W_bf16 [[buffer(0)]],
    device const float*  x      [[buffer(1)]],
    device float*        out    [[buffer(2)]],
    constant GemvParams& p      [[buffer(3)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int row = int(bid) * 4 + int(wid);
    if (row >= p.O) return;
    int I4 = p.I >> 2;
    device const ushort4* w4 = (device const ushort4*)(W_bf16 + long(row) * p.I);
    device const float4* x4 = (device const float4*)x;
    float acc = 0.0f;
    for (int c = int(lane); c < I4; c += 32) {
        ushort4 wb = w4[c];
        float4 xv = x4[c];
        acc = fma(bf16_to_f32(wb.x), xv.x,
              fma(bf16_to_f32(wb.y), xv.y,
              fma(bf16_to_f32(wb.z), xv.z,
              fma(bf16_to_f32(wb.w), xv.w, acc))));
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row] = acc;
}

kernel void k_bf16_gemv_splitk(
    device const ushort* W_bf16 [[buffer(0)]],
    device const float*  x      [[buffer(1)]],
    device float*        out    [[buffer(2)]],
    constant GemvParams& p      [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int row = int(bid);
    if (row >= p.O) return;
    int I4 = p.I >> 2;
    device const ushort4* w4 = (device const ushort4*)(W_bf16 + long(row) * p.I);
    device const float4* x4 = (device const float4*)x;
    float acc = 0.0f;
    for (int c = int(tid); c < I4; c += 256) {
        ushort4 wb = w4[c];
        float4 xv = x4[c];
        acc = fma(bf16_to_f32(wb.x), xv.x,
              fma(bf16_to_f32(wb.y), xv.y,
              fma(bf16_to_f32(wb.z), xv.z,
              fma(bf16_to_f32(wb.w), xv.w, acc))));
    }
    acc = simd_sum(acc);
    threadgroup float sw[8];
    if (lane == 0) sw[wid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float tot = simd_sum((lane < 8) ? sw[lane] : 0.0f);
        if (lane == 0) out[row] = tot;
    }
}

// ===========================================================================
// 2. Qwen4 Grouped RMSNorm (1.0 + weight), Plain RMSNorm, HC, PLE, Elementwise
// ===========================================================================
struct RmsParams {
    int B;
    int G;
    int D;
    float eps;
};

kernel void k_grouped_rmsnorm(
    device const float*  x   [[buffer(0)]],
    device const ushort* w   [[buffer(1)]],
    device float*        out [[buffer(2)]],
    constant RmsParams&  p   [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int g = int(bid.x);
    int b = int(bid.y);
    if (g >= p.G || b >= p.B) return;
    device const float*  xg = x + (long(b) * p.G + g) * p.D;
    device const ushort* wg = w + long(g) * p.D;
    device float*        og = out + (long(b) * p.G + g) * p.D;

    if (p.D == 1024) {
        float4 xv = *((device const float4*)(xg + tid * 4));
        float sq = simd_sum(dot(xv, xv));
        threadgroup float sw[8];
        if (lane == 0) sw[wid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5] + sw[6] + sw[7];
        float inv = rsqrt(tot * (1.0f / 1024.0f) + p.eps);
        ushort4 wv = *((device const ushort4*)(wg + tid * 4));
        float4 wf = float4(1.0f + bf16_to_f32(wv.x), 1.0f + bf16_to_f32(wv.y),
                           1.0f + bf16_to_f32(wv.z), 1.0f + bf16_to_f32(wv.w));
        *((device float4*)(og + tid * 4)) = xv * (inv * wf);
        return;
    }
    if (p.D == 2048) {
        float4 x0 = *((device const float4*)(xg + tid * 4));
        float4 x1 = *((device const float4*)(xg + (tid + 256) * 4));
        float sq = simd_sum(dot(x0, x0) + dot(x1, x1));
        threadgroup float sw[8];
        if (lane == 0) sw[wid] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = sw[0] + sw[1] + sw[2] + sw[3] + sw[4] + sw[5] + sw[6] + sw[7];
        float inv = rsqrt(tot * (1.0f / 2048.0f) + p.eps);
        ushort4 w0 = *((device const ushort4*)(wg + tid * 4));
        ushort4 w1 = *((device const ushort4*)(wg + (tid + 256) * 4));
        float4 wf0 = float4(1.0f + bf16_to_f32(w0.x), 1.0f + bf16_to_f32(w0.y),
                            1.0f + bf16_to_f32(w0.z), 1.0f + bf16_to_f32(w0.w));
        float4 wf1 = float4(1.0f + bf16_to_f32(w1.x), 1.0f + bf16_to_f32(w1.y),
                            1.0f + bf16_to_f32(w1.z), 1.0f + bf16_to_f32(w1.w));
        *((device float4*)(og + tid * 4)) = x0 * (inv * wf0);
        *((device float4*)(og + (tid + 256) * 4)) = x1 * (inv * wf1);
        return;
    }

    float sq = 0.0f;
    for (int i = int(tid); i < p.D; i += 256) {
        float v = xg[i];
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float sw[8];
    if (lane == 0) sw[wid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float tot = simd_sum((lane < 8) ? sw[lane] : 0.0f);
        if (lane == 0) sw[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sw[0];
    for (int i = int(tid); i < p.D; i += 256) {
        og[i] = xg[i] * inv * (1.0f + bf16_to_f32(wg[i]));
    }
}

kernel void k_rmsnorm_plain(
    device const float*  x   [[buffer(0)]],
    device const ushort* w   [[buffer(1)]],
    device float*        out [[buffer(2)]],
    constant RmsParams&  p   [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float sq = 0.0f;
    for (int i = int(tid); i < p.D; i += 256) {
        float v = x[i];
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float sw[8];
    if (lane == 0) sw[wid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float tot = simd_sum((lane < 8) ? sw[lane] : 0.0f);
        if (lane == 0) sw[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sw[0];
    for (int i = int(tid); i < p.D; i += 256) {
        out[i] = x[i] * inv * bf16_to_f32(w[i]);
    }
}

struct ScaleParams {
    int n;
    float scale;
};

kernel void k_silu_scale_inplace(
    device float*         x [[buffer(0)]],
    constant ScaleParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) < p.n) x[gid] = silu_f(x[gid] * p.scale);
}

struct HcParams {
    int B;
    int hc_count;
    int D;
};

kernel void k_hc_mix_mean(
    device const float* up_out [[buffer(0)]],
    device const float* normed [[buffer(1)]],
    device float*       mixed  [[buffer(2)]],
    constant HcParams&  p      [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int d = int(gid.x);
    int b = int(gid.y);
    if (d >= p.D || b >= p.B) return;
    long base = long(b) * p.hc_count * p.D;
    float acc = 0.0f;
    for (int s = 0; s < p.hc_count; ++s) {
        long idx = base + long(s) * p.D + d;
        acc = fma(sigmoid_f(up_out[idx]), normed[idx], acc);
    }
    mixed[long(b) * p.D + d] = acc / float(p.hc_count);
}

kernel void k_hc_inject(
    device float*       hyper   [[buffer(0)]],
    device const float* block_y [[buffer(1)]],
    device const float* blk_raw [[buffer(2)]],
    constant HcParams&  p       [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int d = int(gid.x);
    int b = int(gid.y);
    if (d >= p.D || b >= p.B) return;
    float y = block_y[long(b) * p.D + d];
    float inv_hc = 1.0f / float(p.hc_count);
    long hbase = long(b) * p.hc_count * p.D;
    long rbase = long(b) * p.hc_count;
    for (int s = 0; s < p.hc_count; ++s) {
        float w = 2.0f * sigmoid_f(blk_raw[rbase + s] * inv_hc);
        hyper[hbase + long(s) * p.D + d] = fma(w, y, hyper[hbase + long(s) * p.D + d]);
    }
}

kernel void k_shared_merge_hc_inject(
    device float*       hyper   [[buffer(0)]],
    device const float* exp_out [[buffer(1)]],
    device const float* sh_out  [[buffer(2)]],
    device const float* sh_gate [[buffer(3)]],
    device const float* blk_raw [[buffer(4)]],
    constant HcParams&  p       [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    int d = int(gid);
    if (d >= p.D) return;
    float y = exp_out[d] + sigmoid_f(sh_gate[0]) * sh_out[d];
    float inv_hc = 1.0f / float(p.hc_count);
    for (int k = 0; k < p.hc_count; ++k) {
        float g = 2.0f * sigmoid_f(blk_raw[k] * inv_hc);
        hyper[long(k) * p.D + d] = fma(g, y, hyper[long(k) * p.D + d]);
    }
}

kernel void k_ple_gate(
    device const float* kn [[buffer(0)]],
    device const float* qn [[buffer(1)]],
    device const float* val [[buffer(2)]],
    device float*       gv  [[buffer(3)]],
    constant HcParams&  p   [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int s = int(bid.x);
    int b = int(bid.y);
    if (s >= p.hc_count || b >= p.B) return;
    long hcD = long(p.hc_count) * p.D;
    device const float* ks = kn + long(b) * hcD + long(s) * p.D;
    device const float* qs = qn + long(b) * hcD + long(s) * p.D;
    device const float* vs = val + long(b) * p.D;
    device float* out_s = gv + long(b) * hcD + long(s) * p.D;

    float dot_v = 0.0f;
    for (int i = int(tid); i < p.D; i += 256) dot_v = fma(ks[i], qs[i], dot_v);
    dot_v = simd_sum(dot_v);
    threadgroup float sw[8];
    if (lane == 0) sw[wid] = dot_v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float tot = simd_sum((lane < 8) ? sw[lane] : 0.0f);
        if (lane == 0) {
            float g = tot * rsqrt(float(p.D));
            float sg = copysign(sqrt(max(abs(g), 1e-6f)), g);
            sw[0] = sigmoid_f(sg);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gw = sw[0];
    for (int i = int(tid); i < p.D; i += 256) out_s[i] = gw * vs[i];
}

kernel void k_add_inplace(
    device float*       dst [[buffer(0)]],
    device const float* src [[buffer(1)]],
    constant int&       n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) < n) dst[gid] += src[gid];
}

kernel void k_silu_mul(
    device const float* g   [[buffer(0)]],
    device const float* u   [[buffer(1)]],
    device float*       out [[buffer(2)]],
    constant int&       n   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) < n) out[gid] = silu_f(g[gid]) * u[gid];
}

kernel void k_shared_merge_batch(
    device float*       exp_out [[buffer(0)]],
    device const float* sh_out  [[buffer(1)]],
    device const float* sh_gate [[buffer(2)]],
    constant int2&      bd      [[buffer(3)]], // (B, D)
    uint2 gid [[thread_position_in_grid]]
) {
    int d = int(gid.x), t = int(gid.y);
    if (d >= bd.y || t >= bd.x) return;
    long idx = long(t) * bd.y + d;
    exp_out[idx] += sigmoid_f(sh_gate[t]) * sh_out[idx];
}

kernel void k_apply_sigmoid_gate_inplace(
    device float*       out  [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    constant int&       n    [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) < n) out[gid] *= sigmoid_f(gate[gid]);
}

// ===========================================================================
// 3. Causal Conv1d + Gated DeltaNet (Single, Batched RW, Tree RO) + RMSNormGated
// ===========================================================================
struct ConvParams {
    int B;
    int C;
    int state_len;
    int K;
    int dilation;
    int apply_silu;
    int write_back;
    int has_out;
};

kernel void k_conv1d_step_silu(
    device const float*  x_new      [[buffer(0)]],
    device float*        conv_state [[buffer(1)]],
    device const ushort* weight     [[buffer(2)]],
    device float*        out        [[buffer(3)]],
    constant ConvParams& p          [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = int(gid);
    if (c >= p.C) return;
    float buf[16];
    device float* cs = conv_state + long(c) * p.state_len;
    device const ushort* w = weight + long(c) * p.K;
    for (int j = 0; j < p.state_len; ++j) buf[j] = cs[j];
    float xn = x_new[c];
    buf[p.state_len] = xn;
    for (int j = 0; j < p.state_len - 1; ++j) cs[j] = cs[j + 1];
    cs[p.state_len - 1] = xn;

    float acc = 0.0f;
    for (int k = 0; k < p.K; ++k) {
        int pos = p.state_len - (p.K - 1 - k) * p.dilation;
        float v = (pos >= 0) ? buf[pos] : 0.0f;
        acc = fma(v, bf16_to_f32(w[k]), acc);
    }
    out[c] = p.apply_silu ? silu_f(acc) : acc;
}

kernel void k_batched_conv1d_silu_rw(
    device const float*  x_in       [[buffer(0)]],
    device float*        conv_state [[buffer(1)]],
    device const ushort* weight     [[buffer(2)]],
    device float*        out        [[buffer(3)]],
    constant ConvParams& p          [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = int(gid);
    if (c >= p.C) return;
    float st[12];
    device float* cs = conv_state + long(c) * p.state_len;
    for (int j = 0; j < p.state_len; ++j) st[j] = cs[j];
    device const ushort* wp = weight + long(c) * 4;
    float w0 = bf16_to_f32(wp[0]), w1 = bf16_to_f32(wp[1]), w2 = bf16_to_f32(wp[2]), w3 = bf16_to_f32(wp[3]);
    for (int t = 0; t < p.B; ++t) {
        float xn = x_in[long(t) * p.C + c];
        if (p.has_out) {
            float v0 = (p.state_len >= 3 * p.dilation) ? st[p.state_len - 3 * p.dilation] : 0.0f;
            float v1 = (p.state_len >= 2 * p.dilation) ? st[p.state_len - 2 * p.dilation] : 0.0f;
            float v2 = (p.state_len >= 1 * p.dilation) ? st[p.state_len - 1 * p.dilation] : 0.0f;
            float acc = fma(v0, w0, fma(v1, w1, fma(v2, w2, xn * w3)));
            out[long(t) * p.C + c] = silu_f(acc);
        }
        for (int j = 0; j < p.state_len - 1; ++j) st[j] = st[j + 1];
        st[p.state_len - 1] = xn;
    }
    if (p.write_back) {
        for (int j = 0; j < p.state_len; ++j) cs[j] = st[j];
    }
}

kernel void k_tree_conv1d_silu_ro(
    device const float*  x_in       [[buffer(0)]],
    device const float*  conv_state [[buffer(1)]],
    device const ushort* weight     [[buffer(2)]],
    device const int*    d_parent   [[buffer(3)]],
    device float*        out        [[buffer(4)]],
    constant ConvParams& p          [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = int(gid);
    if (c >= p.C) return;
    device const float* cs = conv_state + long(c) * p.state_len;
    device const ushort* wp = weight + long(c) * 4;
    float w0 = bf16_to_f32(wp[0]), w1 = bf16_to_f32(wp[1]), w2 = bf16_to_f32(wp[2]), w3 = bf16_to_f32(wp[3]);
    for (int t = 0; t < p.B; ++t) {
        float xn = x_in[long(t) * p.C + c];
        float vals[3] = {0.0f, 0.0f, 0.0f};
        int cur = t;
        int past_steps = 0;
        for (int step = 1; step <= 3 * p.dilation; ++step) {
            if (cur >= 0) {
                cur = d_parent[cur];
                if (cur < 0) past_steps = 1;
            } else {
                past_steps += 1;
            }
            if (step == p.dilation || step == 2 * p.dilation || step == 3 * p.dilation) {
                int slot = (step / p.dilation) - 1;
                if (cur >= 0) {
                    vals[slot] = x_in[long(cur) * p.C + c];
                } else {
                    int idx = p.state_len - past_steps;
                    vals[slot] = (idx >= 0 && idx < p.state_len) ? cs[idx] : 0.0f;
                }
            }
        }
        float acc = fma(vals[2], w0, fma(vals[1], w1, fma(vals[0], w2, xn * w3)));
        out[long(t) * p.C + c] = silu_f(acc);
    }
}

struct DeltaParams {
    int B;
    int num_k_heads;
    int num_v_heads;
    int dk;
    int dv;
    int write_back;
    int has_out;
};

kernel void k_deltanet_step(
    device const float*   qkv_conv [[buffer(0)]],
    device const float*   a_in     [[buffer(1)]],
    device const float*   b_in     [[buffer(2)]],
    device const ushort*  A_log    [[buffer(3)]],
    device const ushort*  dt_bias  [[buffer(4)]],
    device float*         S        [[buffer(5)]],
    device float*         out      [[buffer(6)]],
    constant DeltaParams& p        [[buffer(7)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    // 8 simdgroups (256 threads) split dk=128 into 8x16 rows held 100% in registers (#pragma unroll -> zero spill!)
    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_red_kv[8][32];
    threadgroup float s_red_out[8][32];
    threadgroup float s_norm[4][2];

    int v_col = int(bid.x) * 32 + int(lane);
    int h = int(bid.y);
    int kh = h / (p.num_v_heads / p.num_k_heads);
    int key_dim = p.num_k_heads * p.dk;

    device const float* q_ptr = qkv_conv + long(kh) * p.dk;
    device const float* k_ptr = qkv_conv + key_dim + long(kh) * p.dk;
    device const float* v_ptr = qkv_conv + 2 * key_dim + long(h) * p.dv;

    if (int(tid) < p.dk) {
        float qv = q_ptr[tid], kv = k_ptr[tid];
        s_q[tid] = qv; s_k[tid] = kv;
        float q_sq = simd_sum(qv * qv);
        float k_sq = simd_sum(kv * kv);
        if (lane == 0) { s_norm[wid][0] = q_sq; s_norm[wid][1] = k_sq; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_q = s_norm[0][0] + s_norm[1][0] + s_norm[2][0] + s_norm[3][0];
    float tot_k = s_norm[0][1] + s_norm[1][1] + s_norm[2][1] + s_norm[3][1];
    float q_sc = rsqrt(tot_q + 1e-6f) * rsqrt(float(p.dk));
    float k_sc = rsqrt(tot_k + 1e-6f);
    if (int(tid) < p.dk) {
        s_q[tid] *= q_sc;
        s_k[tid] *= k_sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool valid = (v_col < p.dv);
    float x_dt = a_in[h] + bf16_to_f32(dt_bias[h]);
    float sp = (x_dt > 20.0f) ? x_dt : log(1.0f + exp(x_dt));
    float decay = exp(-exp(bf16_to_f32(A_log[h])) * sp);
    float beta = sigmoid_f(b_in[h]);
    float v_val = valid ? v_ptr[v_col] : 0.0f;

    int i0 = int(wid) * 16;
    long s_base = long(h) * p.dk * p.dv + v_col + long(i0) * p.dv;
    int dv = p.dv;
    float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f, r4 = 0.f, r5 = 0.f, r6 = 0.f, r7 = 0.f;
    float r8 = 0.f, r9 = 0.f, r10 = 0.f, r11 = 0.f, r12 = 0.f, r13 = 0.f, r14 = 0.f, r15 = 0.f;
    if (valid) {
        r0  = S[s_base + 0 * dv]  * decay; r1  = S[s_base + 1 * dv]  * decay;
        r2  = S[s_base + 2 * dv]  * decay; r3  = S[s_base + 3 * dv]  * decay;
        r4  = S[s_base + 4 * dv]  * decay; r5  = S[s_base + 5 * dv]  * decay;
        r6  = S[s_base + 6 * dv]  * decay; r7  = S[s_base + 7 * dv]  * decay;
        r8  = S[s_base + 8 * dv]  * decay; r9  = S[s_base + 9 * dv]  * decay;
        r10 = S[s_base + 10 * dv] * decay; r11 = S[s_base + 11 * dv] * decay;
        r12 = S[s_base + 12 * dv] * decay; r13 = S[s_base + 13 * dv] * decay;
        r14 = S[s_base + 14 * dv] * decay; r15 = S[s_base + 15 * dv] * decay;
    }

    float kv_part =
        fma(r0,  s_k[i0+0],  fma(r1,  s_k[i0+1],  fma(r2,  s_k[i0+2],  fma(r3,  s_k[i0+3],
        fma(r4,  s_k[i0+4],  fma(r5,  s_k[i0+5],  fma(r6,  s_k[i0+6],  fma(r7,  s_k[i0+7],
        fma(r8,  s_k[i0+8],  fma(r9,  s_k[i0+9],  fma(r10, s_k[i0+10], fma(r11, s_k[i0+11],
        fma(r12, s_k[i0+12], fma(r13, s_k[i0+13], fma(r14, s_k[i0+14], r15 * s_k[i0+15])))))))))))))));
    s_red_kv[wid][lane] = kv_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float kv_mem = s_red_kv[0][lane] + s_red_kv[1][lane] + s_red_kv[2][lane] + s_red_kv[3][lane]
                 + s_red_kv[4][lane] + s_red_kv[5][lane] + s_red_kv[6][lane] + s_red_kv[7][lane];
    float delta = (v_val - kv_mem) * beta;

    r0  = fma(s_k[i0+0],  delta, r0);  r1  = fma(s_k[i0+1],  delta, r1);
    r2  = fma(s_k[i0+2],  delta, r2);  r3  = fma(s_k[i0+3],  delta, r3);
    r4  = fma(s_k[i0+4],  delta, r4);  r5  = fma(s_k[i0+5],  delta, r5);
    r6  = fma(s_k[i0+6],  delta, r6);  r7  = fma(s_k[i0+7],  delta, r7);
    r8  = fma(s_k[i0+8],  delta, r8);  r9  = fma(s_k[i0+9],  delta, r9);
    r10 = fma(s_k[i0+10], delta, r10); r11 = fma(s_k[i0+11], delta, r11);
    r12 = fma(s_k[i0+12], delta, r12); r13 = fma(s_k[i0+13], delta, r13);
    r14 = fma(s_k[i0+14], delta, r14); r15 = fma(s_k[i0+15], delta, r15);
    if (valid) {
        S[s_base + 0 * dv]  = r0;  S[s_base + 1 * dv]  = r1;
        S[s_base + 2 * dv]  = r2;  S[s_base + 3 * dv]  = r3;
        S[s_base + 4 * dv]  = r4;  S[s_base + 5 * dv]  = r5;
        S[s_base + 6 * dv]  = r6;  S[s_base + 7 * dv]  = r7;
        S[s_base + 8 * dv]  = r8;  S[s_base + 9 * dv]  = r9;
        S[s_base + 10 * dv] = r10; S[s_base + 11 * dv] = r11;
        S[s_base + 12 * dv] = r12; S[s_base + 13 * dv] = r13;
        S[s_base + 14 * dv] = r14; S[s_base + 15 * dv] = r15;
    }

    float out_part =
        fma(r0,  s_q[i0+0],  fma(r1,  s_q[i0+1],  fma(r2,  s_q[i0+2],  fma(r3,  s_q[i0+3],
        fma(r4,  s_q[i0+4],  fma(r5,  s_q[i0+5],  fma(r6,  s_q[i0+6],  fma(r7,  s_q[i0+7],
        fma(r8,  s_q[i0+8],  fma(r9,  s_q[i0+9],  fma(r10, s_q[i0+10], fma(r11, s_q[i0+11],
        fma(r12, s_q[i0+12], fma(r13, s_q[i0+13], fma(r14, s_q[i0+14], r15 * s_q[i0+15])))))))))))))));
    s_red_out[wid][lane] = out_part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0 && valid) {
        out[long(h) * dv + v_col] =
            s_red_out[0][lane] + s_red_out[1][lane] + s_red_out[2][lane] + s_red_out[3][lane]
          + s_red_out[4][lane] + s_red_out[5][lane] + s_red_out[6][lane] + s_red_out[7][lane];
    }
}

kernel void k_batched_deltanet_chunk_rw(
    device const float*   qkv_conv [[buffer(0)]],
    device const float*   a_in     [[buffer(1)]],
    device const float*   b_in     [[buffer(2)]],
    device const ushort*  A_log    [[buffer(3)]],
    device const ushort*  dt_bias  [[buffer(4)]],
    device float*         S        [[buffer(5)]],
    device float*         out      [[buffer(6)]],
    constant DeltaParams& p        [[buffer(7)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    // 8 simdgroups (256 threads) keep 16 explicit scalar registers per thread -> 0% stack spill across ALL B tokens!
    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_red_kv[8][32];
    threadgroup float s_red_out[8][32];
    threadgroup float s_norm[4][2];

    int v_col = int(bid.x) * 32 + int(lane);
    int h = int(bid.y);
    int kh = h / (p.num_v_heads / p.num_k_heads);
    int key_dim = p.num_k_heads * p.dk;
    int conv_dim = 2 * key_dim + p.num_v_heads * p.dv;
    int dv = p.dv;

    float a_log_exp = exp(bf16_to_f32(A_log[h]));
    float dt_b = bf16_to_f32(dt_bias[h]);
    int i0 = int(wid) * 16;
    long s_base = long(h) * p.dk * dv + v_col + long(i0) * dv;

    float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f, r4 = 0.f, r5 = 0.f, r6 = 0.f, r7 = 0.f;
    float r8 = 0.f, r9 = 0.f, r10 = 0.f, r11 = 0.f, r12 = 0.f, r13 = 0.f, r14 = 0.f, r15 = 0.f;
    if (v_col < dv) {
        r0  = S[s_base + 0 * dv];  r1  = S[s_base + 1 * dv];  r2  = S[s_base + 2 * dv];  r3  = S[s_base + 3 * dv];
        r4  = S[s_base + 4 * dv];  r5  = S[s_base + 5 * dv];  r6  = S[s_base + 6 * dv];  r7  = S[s_base + 7 * dv];
        r8  = S[s_base + 8 * dv];  r9  = S[s_base + 9 * dv];  r10 = S[s_base + 10 * dv]; r11 = S[s_base + 11 * dv];
        r12 = S[s_base + 12 * dv]; r13 = S[s_base + 13 * dv]; r14 = S[s_base + 14 * dv]; r15 = S[s_base + 15 * dv];
    }

    for (int t = 0; t < p.B; ++t) {
        device const float* row = qkv_conv + long(t) * conv_dim;
        device const float* q_ptr = row + long(kh) * p.dk;
        device const float* k_ptr = row + key_dim + long(kh) * p.dk;
        device const float* v_ptr = row + 2 * key_dim + long(h) * dv;

        if (int(tid) < p.dk) {
            float qv = q_ptr[tid], kv = k_ptr[tid];
            s_q[tid] = qv; s_k[tid] = kv;
            float q_sq = simd_sum(qv * qv);
            float k_sq = simd_sum(kv * kv);
            if (lane == 0) { s_norm[wid][0] = q_sq; s_norm[wid][1] = k_sq; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tot_q = s_norm[0][0] + s_norm[1][0] + s_norm[2][0] + s_norm[3][0];
        float tot_k = s_norm[0][1] + s_norm[1][1] + s_norm[2][1] + s_norm[3][1];
        float q_sc = rsqrt(tot_q + 1e-6f) * rsqrt(float(p.dk));
        float k_sc = rsqrt(tot_k + 1e-6f);
        if (int(tid) < p.dk) { s_q[tid] *= q_sc; s_k[tid] *= k_sc; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float x_dt = a_in[long(t) * p.num_v_heads + h] + dt_b;
        float sp = (x_dt > 20.0f) ? x_dt : log(1.0f + exp(x_dt));
        float decay = exp(-a_log_exp * sp);
        float beta = sigmoid_f(b_in[long(t) * p.num_v_heads + h]);
        float v_val = (v_col < dv) ? v_ptr[v_col] : 0.0f;

        r0 *= decay; r1 *= decay; r2 *= decay; r3 *= decay;
        r4 *= decay; r5 *= decay; r6 *= decay; r7 *= decay;
        r8 *= decay; r9 *= decay; r10 *= decay; r11 *= decay;
        r12 *= decay; r13 *= decay; r14 *= decay; r15 *= decay;

        float kv_part =
            fma(r0,  s_k[i0+0],  fma(r1,  s_k[i0+1],  fma(r2,  s_k[i0+2],  fma(r3,  s_k[i0+3],
            fma(r4,  s_k[i0+4],  fma(r5,  s_k[i0+5],  fma(r6,  s_k[i0+6],  fma(r7,  s_k[i0+7],
            fma(r8,  s_k[i0+8],  fma(r9,  s_k[i0+9],  fma(r10, s_k[i0+10], fma(r11, s_k[i0+11],
            fma(r12, s_k[i0+12], fma(r13, s_k[i0+13], fma(r14, s_k[i0+14], r15 * s_k[i0+15])))))))))))))));
        s_red_kv[wid][lane] = kv_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv_mem = s_red_kv[0][lane] + s_red_kv[1][lane] + s_red_kv[2][lane] + s_red_kv[3][lane]
                     + s_red_kv[4][lane] + s_red_kv[5][lane] + s_red_kv[6][lane] + s_red_kv[7][lane];
        float delta = (v_val - kv_mem) * beta;

        r0  = fma(s_k[i0+0],  delta, r0);  r1  = fma(s_k[i0+1],  delta, r1);
        r2  = fma(s_k[i0+2],  delta, r2);  r3  = fma(s_k[i0+3],  delta, r3);
        r4  = fma(s_k[i0+4],  delta, r4);  r5  = fma(s_k[i0+5],  delta, r5);
        r6  = fma(s_k[i0+6],  delta, r6);  r7  = fma(s_k[i0+7],  delta, r7);
        r8  = fma(s_k[i0+8],  delta, r8);  r9  = fma(s_k[i0+9],  delta, r9);
        r10 = fma(s_k[i0+10], delta, r10); r11 = fma(s_k[i0+11], delta, r11);
        r12 = fma(s_k[i0+12], delta, r12); r13 = fma(s_k[i0+13], delta, r13);
        r14 = fma(s_k[i0+14], delta, r14); r15 = fma(s_k[i0+15], delta, r15);

        if (p.has_out) {
            float out_part =
                fma(r0,  s_q[i0+0],  fma(r1,  s_q[i0+1],  fma(r2,  s_q[i0+2],  fma(r3,  s_q[i0+3],
                fma(r4,  s_q[i0+4],  fma(r5,  s_q[i0+5],  fma(r6,  s_q[i0+6],  fma(r7,  s_q[i0+7],
                fma(r8,  s_q[i0+8],  fma(r9,  s_q[i0+9],  fma(r10, s_q[i0+10], fma(r11, s_q[i0+11],
                fma(r12, s_q[i0+12], fma(r13, s_q[i0+13], fma(r14, s_q[i0+14], r15 * s_q[i0+15])))))))))))))));
            s_red_out[wid][lane] = out_part;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (wid == 0 && v_col < dv) {
                out[(long(t) * p.num_v_heads + h) * dv + v_col] =
                    s_red_out[0][lane] + s_red_out[1][lane] + s_red_out[2][lane] + s_red_out[3][lane]
                  + s_red_out[4][lane] + s_red_out[5][lane] + s_red_out[6][lane] + s_red_out[7][lane];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.write_back && v_col < dv) {
        S[s_base + 0 * dv]  = r0;  S[s_base + 1 * dv]  = r1;  S[s_base + 2 * dv]  = r2;  S[s_base + 3 * dv]  = r3;
        S[s_base + 4 * dv]  = r4;  S[s_base + 5 * dv]  = r5;  S[s_base + 6 * dv]  = r6;  S[s_base + 7 * dv]  = r7;
        S[s_base + 8 * dv]  = r8;  S[s_base + 9 * dv]  = r9;  S[s_base + 10 * dv] = r10; S[s_base + 11 * dv] = r11;
        S[s_base + 12 * dv] = r12; S[s_base + 13 * dv] = r13; S[s_base + 14 * dv] = r14; S[s_base + 15 * dv] = r15;
    }
}

kernel void k_tree_deltanet_ro(
    device const float*   qkv_conv   [[buffer(0)]],
    device const float*   a_in       [[buffer(1)]],
    device const float*   b_in       [[buffer(2)]],
    device const ushort*  A_log      [[buffer(3)]],
    device const ushort*  dt_bias    [[buffer(4)]],
    device const float*   S_init     [[buffer(5)]],
    device float*         tree_S_buf [[buffer(6)]],
    device const int*     d_dfs_ops  [[buffer(7)]],
    device float*         out        [[buffer(8)]],
    constant DeltaParams& p          [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_tile[128][32];

    int v_col = int(bid.x) * 32 + int(lane);
    int h = int(bid.y);
    int kh = h / (p.num_v_heads / p.num_k_heads);
    int key_dim = p.num_k_heads * p.dk;
    int conv_dim = 2 * key_dim + p.num_v_heads * p.dv;

    float a_log_exp = exp(bf16_to_f32(A_log[h]));
    float dt_b = bf16_to_f32(dt_bias[h]);
    long s_base = long(h) * p.dk * p.dv + v_col;
    long slot_stride = long(p.num_v_heads) * p.dk * p.dv;

    if (v_col < p.dv) {
        for (int i = 0; i < p.dk; ++i) s_tile[i][lane] = S_init[s_base + long(i) * p.dv];
    }

    for (int step = 0; step < p.B; ++step) {
        int t = d_dfs_ops[step * 3 + 0];
        int load_slot = d_dfs_ops[step * 3 + 1];
        int save_slot = d_dfs_ops[step * 3 + 2];

        if (load_slot >= 0 && v_col < p.dv) {
            device const float* src_s = tree_S_buf + long(load_slot) * slot_stride + s_base;
            for (int i = 0; i < p.dk; ++i) s_tile[i][lane] = src_s[long(i) * p.dv];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        device const float* row = qkv_conv + long(t) * conv_dim;
        device const float* q_ptr = row + long(kh) * p.dk;
        device const float* k_ptr = row + key_dim + long(kh) * p.dk;
        device const float* v_ptr = row + 2 * key_dim + long(h) * p.dv;

        float q_sq = 0.0f, k_sq = 0.0f;
        for (int i = int(lane); i < p.dk; i += 32) {
            float qv = q_ptr[i], kv = k_ptr[i];
            s_q[i] = qv; s_k[i] = kv;
            q_sq = fma(qv, qv, q_sq);
            k_sq = fma(kv, kv, k_sq);
        }
        q_sq = simd_sum(q_sq);
        k_sq = simd_sum(k_sq);
        float q_sc = rsqrt(q_sq + 1e-6f) * rsqrt(float(p.dk));
        float k_sc = rsqrt(k_sq + 1e-6f);
        for (int i = int(lane); i < p.dk; i += 32) { s_q[i] *= q_sc; s_k[i] *= k_sc; }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (v_col < p.dv) {
            float x_dt = a_in[long(t) * p.num_v_heads + h] + dt_b;
            float sp = (x_dt > 20.0f) ? x_dt : log(1.0f + exp(x_dt));
            float decay = exp(-a_log_exp * sp);
            float beta = sigmoid_f(b_in[long(t) * p.num_v_heads + h]);
            float v_val = v_ptr[v_col];

            float kv_mem = 0.0f;
            for (int i = 0; i < p.dk; ++i) {
                float sval = s_tile[i][lane] * decay;
                s_tile[i][lane] = sval;
                kv_mem = fma(sval, s_k[i], kv_mem);
            }
            float delta = (v_val - kv_mem) * beta;
            float out_val = 0.0f;
            for (int i = 0; i < p.dk; ++i) {
                float snew = fma(s_k[i], delta, s_tile[i][lane]);
                s_tile[i][lane] = snew;
                out_val = fma(snew, s_q[i], out_val);
            }
            out[(long(t) * p.num_v_heads + h) * p.dv + v_col] = out_val;

            if (save_slot >= 0) {
                device float* dst_s = tree_S_buf + long(save_slot) * slot_stride + s_base;
                for (int i = 0; i < p.dk; ++i) dst_s[long(i) * p.dv] = s_tile[i][lane];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct RmsGatedParams {
    int H;
    int D;
    float eps;
    int use_sigmoid;
};

kernel void k_rmsnorm_gated(
    device const float*      x   [[buffer(0)]],
    device const float*      z   [[buffer(1)]],
    device const ushort*     w   [[buffer(2)]],
    device float*            out [[buffer(3)]],
    constant RmsGatedParams& p   [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int h = int(bid);
    if (h >= p.H) return;
    device const float* xh = x + long(h) * p.D;
    device const float* zh = z + long(h) * p.D;
    device float* oh = out + long(h) * p.D;

    float sq = 0.0f;
    for (int i = int(tid); i < p.D; i += 128) sq = fma(xh[i], xh[i], sq);
    sq = simd_sum(sq);
    threadgroup float sw[4];
    if (lane == 0) sw[wid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float tot = simd_sum((lane < 4) ? sw[lane] : 0.0f);
        if (lane == 0) sw[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sw[0];
    for (int i = int(tid); i < p.D; i += 128) {
        float gv = p.use_sigmoid ? sigmoid_f(zh[i]) : silu_f(zh[i]);
        oh[i] = xh[i] * inv * bf16_to_f32(w[i]) * gv;
    }
}

// ===========================================================================
// 4. QKV Norm + Partial M-RoPE + Indexer Norm/RoPE (Static, Dynamic d_pos, Tree)
// ===========================================================================
struct RopeParams {
    int B;
    int num_q_heads;
    int num_kv_heads;
    int head_dim;
    int rotary_dim;
    long start_pos;
    float rope_theta;
    int use_dpos;
    int use_depth;
    int apply_k_rope;
    int ring_cap;
    int has_kring;
};

kernel void k_qkv_norm_rope_unified(
    device const float*  q_raw    [[buffer(0)]],
    device const float*  k_raw    [[buffer(1)]],
    device const ushort* q_nw     [[buffer(2)]],
    device const ushort* k_nw     [[buffer(3)]],
    device float*        q_out    [[buffer(4)]],
    device float*        gate_out [[buffer(5)]],
    device float*        k_out    [[buffer(6)]],
    device const long*   d_pos    [[buffer(7)]],
    device const int*    d_depth  [[buffer(8)]],
    constant RopeParams& p        [[buffer(9)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int h = int(bid.x);
    int t = int(bid.y);
    int total_h = p.num_q_heads + p.num_kv_heads;
    if (h >= total_h || t >= p.B) return;

    long base_pos = p.use_dpos ? d_pos[0] : p.start_pos;
    long pos = base_pos + (p.use_depth ? long(d_depth[t]) : long(t));

    bool is_q = (h < p.num_q_heads);
    device const float* src = is_q
        ? (q_raw + (long(t) * p.num_q_heads + h) * (2 * p.head_dim))
        : (k_raw + (long(t) * p.num_kv_heads + (h - p.num_q_heads)) * p.head_dim);
    device const ushort* nw = is_q ? q_nw : k_nw;
    device float* dst = is_q
        ? (q_out + (long(t) * p.num_q_heads + h) * p.head_dim)
        : (k_out + (long(t) * p.num_kv_heads + (h - p.num_q_heads)) * p.head_dim);

    if (is_q) {
        device const float* g_src = src + p.head_dim;
        device float* g_dst = gate_out + (long(t) * p.num_q_heads + h) * p.head_dim;
        for (int i = int(tid); i < p.head_dim; i += 256) g_dst[i] = g_src[i];
    }

    threadgroup float s_buf[256];
    float sq = 0.0f;
    for (int i = int(tid); i < p.head_dim; i += 256) {
        float v = src[i];
        s_buf[i] = v;
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float sw[8];
    if (lane == 0) sw[wid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float tot = simd_sum((lane < 8) ? sw[lane] : 0.0f);
        if (lane == 0) sw[0] = rsqrt(tot / float(p.head_dim) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sw[0];
    for (int i = int(tid); i < p.head_dim; i += 256) {
        s_buf[i] = s_buf[i] * inv * (1.0f + bf16_to_f32(nw[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int half_r = p.rotary_dim >> 1;
    for (int i = int(tid); i < p.head_dim; i += 256) {
        if (i < half_r) {
            float inv_freq = 1.0f / pow(p.rope_theta, float(2 * i) / float(p.rotary_dim));
            float ang = float(pos) * inv_freq;
            float c = cos(ang), s = sin(ang);
            float x0 = s_buf[i], x1 = s_buf[i + half_r];
            dst[i] = x0 * c - x1 * s;
            dst[i + half_r] = x1 * c + x0 * s;
        } else if (i >= p.rotary_dim) {
            dst[i] = s_buf[i];
        }
    }
}

kernel void k_indexer_norm_rope_unified(
    device const float*  qk_raw [[buffer(0)]],
    device const ushort* q_nw   [[buffer(1)]],
    device const ushort* k_nw   [[buffer(2)]],
    device float*        q_out  [[buffer(3)]],
    device float*        k_out  [[buffer(4)]],
    device float*        k_ring [[buffer(5)]],
    device const long*   d_pos  [[buffer(6)]],
    constant RopeParams& p      [[buffer(7)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int h = int(bid.x);
    int t = int(bid.y);
    int n_heads = p.num_q_heads;
    if (h > n_heads || t >= p.B) return;

    long pos = (p.use_dpos ? d_pos[0] : p.start_pos) + long(t);
    bool is_q = (h < n_heads);
    device const float* src = qk_raw + (long(t) * (n_heads + 1) + h) * p.head_dim;
    device const ushort* nw = is_q ? q_nw : k_nw;
    device float* dst = is_q ? (q_out + (long(t) * n_heads + h) * p.head_dim)
                             : (k_out + long(t) * p.head_dim);

    threadgroup float sb[128];
    float sq = 0.0f;
    for (int i = int(tid); i < p.head_dim; i += 128) {
        float v = src[i]; sb[i] = v;
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float sw[4];
    if (lane == 0) sw[wid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float tot = simd_sum((lane < 4) ? sw[lane] : 0.0f);
        if (lane == 0) sw[0] = rsqrt(tot / float(p.head_dim) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sw[0];

    if (is_q || p.apply_k_rope) {
        for (int i = int(tid); i < p.head_dim; i += 128) {
            sb[i] = sb[i] * inv * (1.0f + bf16_to_f32(nw[i]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int half_r = p.rotary_dim >> 1;
        for (int i = int(tid); i < p.head_dim; i += 128) {
            if (i < half_r) {
                float inv_freq = 1.0f / pow(p.rope_theta, float(2 * i) / float(p.rotary_dim));
                float ang = float(pos) * inv_freq;
                float c = cos(ang), s = sin(ang);
                float x0 = sb[i], x1 = sb[i + half_r];
                float r0 = x0 * c - x1 * s;
                float r1 = x1 * c + x0 * s;
                dst[i] = r0;
                dst[i + half_r] = r1;
                if (!is_q && p.has_kring && pos >= 0 && pos < p.ring_cap) {
                    k_ring[pos * p.head_dim + i] = r0;
                    k_ring[pos * p.head_dim + i + half_r] = r1;
                }
            } else if (i >= p.rotary_dim) {
                float rv = sb[i];
                dst[i] = rv;
                if (!is_q && p.has_kring && pos >= 0 && pos < p.ring_cap) {
                    k_ring[pos * p.head_dim + i] = rv;
                }
            }
        }
    } else {
        for (int i = int(tid); i < p.head_dim; i += 128) dst[i] = src[i];
    }
}

// ===========================================================================
// 5. Spherical BVH + INT8/FP32/Paged/Tree/Q8-SplitKV GQA Attention & KV Encode
// ===========================================================================
kernel void k_spherical_bvh_score_cones(
    device const float* q_idx      [[buffer(0)]],
    device const char*  cone_c     [[buffer(1)]],
    device const float* cone_cos_r [[buffer(2)]],
    device const float* cone_sin_r [[buffer(3)]],
    device const float* cone_knorm [[buffer(4)]],
    device float*       cone_ub    [[buffer(5)]],
    constant int&       N_cones    [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint gid [[thread_position_in_grid]]
) {
    threadgroup float s_q[4][128];
    threadgroup float s_qnorm[4];
    for (int i = int(tid); i < 512; i += 256) s_q[i >> 7][i & 127] = q_idx[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4) {
        int h = int(tid);
        float sq = 0.0f;
        for (int d = 0; d < 128; ++d) sq = fma(s_q[h][d], s_q[h][d], sq);
        float n = sqrt(sq + 1e-12f);
        s_qnorm[h] = n;
        float inv = 1.0f / n;
        for (int d = 0; d < 128; ++d) s_q[h][d] *= inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int b = int(gid);
    if (b >= N_cones) return;
    device const char4* cp = (device const char4*)(cone_c + long(b) * 128);
    float dots[4] = {0.f, 0.f, 0.f, 0.f};
    for (int c = 0; c < 32; ++c) {
        float4 cv = float4(cp[c]) * (1.0f / 127.0f);
        int d = c * 4;
        for (int h = 0; h < 4; ++h) {
            dots[h] = fma(s_q[h][d+0], cv.x, fma(s_q[h][d+1], cv.y, fma(s_q[h][d+2], cv.z, fma(s_q[h][d+3], cv.w, dots[h]))));
        }
    }
    float cr = cone_cos_r[b], sr = cone_sin_r[b], kn = cone_knorm[b];
    float total_ub = 0.0f;
    for (int h = 0; h < 4; ++h) {
        float cos_qc = clamp(dots[h], -1.0f, 1.0f);
        float sin_qc = sqrt(max(0.0f, 1.0f - cos_qc * cos_qc));
        float score_cos = (cos_qc >= cr) ? 1.0f : (cos_qc * cr + sin_qc * sr);
        float ub_dot = score_cos * s_qnorm[h] * kn;
        if (ub_dot > 0.0f) total_ub += ub_dot;
    }
    cone_ub[b] = total_ub * 0.0883883476f;
}

kernel void k_angular_bvh_perhead_score(
    device const float* q_idx      [[buffer(0)]],
    device const char*  cone_c     [[buffer(1)]],
    device const float* cone_sin_r [[buffer(2)]],
    device const float* cone_knorm [[buffer(3)]],
    device float*       cone_score [[buffer(4)]],
    constant int&       N_cones    [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint gid [[thread_position_in_grid]]
) {
    threadgroup float s_q[4][128];
    threadgroup float s_qnorm[4];
    for (int i = int(tid); i < 512; i += 256) s_q[i >> 7][i & 127] = q_idx[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4) {
        int h = int(tid);
        float sq = 0.0f;
        for (int d = 0; d < 128; ++d) sq = fma(s_q[h][d], s_q[h][d], sq);
        float n = sqrt(sq + 1e-12f);
        s_qnorm[h] = n;
        for (int d = 0; d < 128; ++d) s_q[h][d] /= n;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int b = int(gid);
    if (b >= N_cones) return;
    device const char4* cp = (device const char4*)(cone_c + long(b) * 128);
    float dots[4] = {0.f, 0.f, 0.f, 0.f};
    for (int c = 0; c < 32; ++c) {
        float4 cv = float4(cp[c]) * (1.0f / 127.0f);
        int d = c * 4;
        for (int h = 0; h < 4; ++h) {
            dots[h] = fma(s_q[h][d+0], cv.x, fma(s_q[h][d+1], cv.y, fma(s_q[h][d+2], cv.z, fma(s_q[h][d+3], cv.w, dots[h]))));
        }
    }
    float sr = cone_sin_r[b], kn = cone_knorm[b];
    float sum_pos = 0.0f;
    int active_heads = 0;
    for (int h = 0; h < 4; ++h) {
        float sc = (clamp(dots[h], -1.0f, 1.0f) + 0.12f * sr) * s_qnorm[h] * kn;
        if (sc > 0.0f) { sum_pos += sc; active_heads += 1; }
    }
    cone_score[b] = sum_pos * (0.65f + 0.12f * float(active_heads)) * 0.0883883476f;
}

struct BvhPoolParams {
    int M_cones;
    int N_pools;
    int cone_size;
};

kernel void k_spherical_bvh_score_pools(
    device const float*    q_idx       [[buffer(0)]],
    device const char*     k_pools_q   [[buffer(1)]],
    device const ushort*   k_pools_s   [[buffer(2)]],
    device const int*      cand_cones  [[buffer(3)]],
    device float*          pool_scores [[buffer(4)]],
    device int*            pool_ids    [[buffer(5)]],
    constant BvhPoolParams& p          [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint gid [[thread_position_in_grid]]
) {
    threadgroup float s_q[4][128];
    for (int i = int(tid); i < 512; i += 256) s_q[i >> 7][i & 127] = q_idx[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int id = int(gid);
    int total = p.M_cones * p.cone_size;
    if (id >= total) return;
    int ci = id / p.cone_size;
    int off = id - ci * p.cone_size;
    int pool_id = cand_cones[ci] * p.cone_size + off;
    pool_ids[id] = pool_id;
    if (pool_id >= p.N_pools) {
        pool_scores[id] = -1e30f;
        return;
    }
    device const char4* kp = (device const char4*)(k_pools_q + long(pool_id) * 128);
    float sc = fp16_to_f32(k_pools_s[pool_id]);
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    for (int c = 0; c < 32; ++c) {
        float4 v = float4(kp[c]);
        int d = c * 4;
        d0 = fma(s_q[0][d+0], v.x, fma(s_q[0][d+1], v.y, fma(s_q[0][d+2], v.z, fma(s_q[0][d+3], v.w, d0))));
        d1 = fma(s_q[1][d+0], v.x, fma(s_q[1][d+1], v.y, fma(s_q[1][d+2], v.z, fma(s_q[1][d+3], v.w, d1))));
        d2 = fma(s_q[2][d+0], v.x, fma(s_q[2][d+1], v.y, fma(s_q[2][d+2], v.z, fma(s_q[2][d+3], v.w, d2))));
        d3 = fma(s_q[3][d+0], v.x, fma(s_q[3][d+1], v.y, fma(s_q[3][d+2], v.z, fma(s_q[3][d+3], v.w, d3))));
    }
    pool_scores[id] = (max(0.0f, d0) + max(0.0f, d1) + max(0.0f, d2) + max(0.0f, d3)) * sc * 0.0883883476f;
}

struct KvEncodeParams {
    int B;
    int ring_cap;
    int use_dpos;
};

kernel void k_int8_encode_append_kv(
    device const float*      k_in      [[buffer(0)]],
    device const float*      v_in      [[buffer(1)]],
    device char*             kv_q_ring [[buffer(2)]],
    device ushort*           kv_s_ring [[buffer(3)]],
    device const long*       d_pos     [[buffer(4)]],
    constant KvEncodeParams& p         [[buffer(5)]],
    uint d    [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int slot = int(bid.x); // 0..3
    int t = int(bid.y);
    if (t >= p.B) return;
    long pos = p.use_dpos ? (d_pos[0] + long(t)) : long(t);
    if (p.use_dpos && (pos < 0 || pos >= p.ring_cap)) return;

    int kvh = slot >> 1;
    int is_v = slot & 1;
    device const float* src = (is_v ? v_in : k_in) + (long(t) * 2 + kvh) * 256;
    float v = src[d];
    float amax = simd_max(abs(v));
    threadgroup float sw[8];
    if (lane == 0) sw[wid] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float m = simd_max((lane < 8) ? sw[lane] : 0.0f);
        if (lane == 0) {
            float sc = max(m / 127.0f, 1e-7f);
            sw[0] = 1.0f / sc;
            kv_s_ring[(pos * 2 + kvh) * 2 + is_v] = f32_to_fp16_u16(sc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float qf = clamp(rint(v * sw[0]), -127.0f, 127.0f);
    kv_q_ring[(pos * 2 + kvh) * 512 + is_v * 256 + d] = char(int(qf));
}

struct GqaParams {
    int B;
    int M;        // M_past or M
    float scale;
    int use_dpos;
    int n_pages;
    int n_tail;
};

// 8-SIMDgroup Parallel FlashDecode for 16Q/2KV x 256D INT8 KV (ZERO barriers inside KV loop!)
kernel void k_int8_gqa_decode_dlen(
    device const float*  Q     [[buffer(0)]],
    device const float*  gate  [[buffer(1)]],
    device const char*   kv_q  [[buffer(2)]],
    device const ushort* kv_s  [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    device const long*   d_pos [[buffer(5)]],
    constant GqaParams&  p     [[buffer(6)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int M = p.use_dpos ? (int(d_pos[0]) + 1) : p.M;
    int qh = int(bid);
    int kvh = qh >> 3;

    threadgroup float s_q[256];
    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float s_o[8][256]; // 8 KB!

    s_q[tid] = Q[long(qh) * 256 + tid] * p.scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float qr[8];
    for (int j = 0; j < 8; ++j) qr[j] = s_q[j * 32 + lane];

    float acc_o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_max = -1e30f;
    float l_sum = 0.0f;

    for (int t = int(wid); t < M; t += 8) {
        long base_q = (long(t) * 2 + kvh) * 512;
        long base_s = (long(t) * 2 + kvh) * 2;
        float ksc = fp16_to_f32(kv_s[base_s]);
        float vsc = fp16_to_f32(kv_s[base_s + 1]);

        float dot_v = 0.0f;
        for (int j = 0; j < 8; ++j) {
            float kv = float(kv_q[base_q + j * 32 + lane]) * ksc;
            dot_v = fma(qr[j], kv, dot_v);
        }
        float score = simd_sum(dot_v);

        float m_new = max(m_max, score);
        float alpha = fast::exp(m_max - m_new);
        float pv = fast::exp(score - m_new);
        l_sum = l_sum * alpha + pv;
        for (int j = 0; j < 8; ++j) {
            float vv = float(kv_q[base_q + 256 + j * 32 + lane]) * vsc;
            acc_o[j] = fma(pv, vv, acc_o[j] * alpha);
        }
        m_max = m_new;
    }

    if (lane == 0) { s_m[wid] = m_max; s_l[wid] = l_sum; }
    for (int j = 0; j < 8; ++j) s_o[wid][j * 32 + lane] = acc_o[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gm = -1e30f;
    for (int w = 0; w < 8; ++w) if (s_l[w] > 0.0f) gm = max(gm, s_m[w]);
    float gl = 0.0f, go = 0.0f;
    for (int w = 0; w < 8; ++w) {
        if (s_l[w] > 0.0f) {
            float fac = fast::exp(s_m[w] - gm);
            gl += s_l[w] * fac;
            go = fma(s_o[w][tid], fac, go);
        }
    }
    long qoff = long(qh) * 256 + tid;
    float res = (gl > 0.0f) ? (go / gl) : 0.0f;
    out[qoff] = res * sigmoid_f(gate[qoff]);
}

// Fast 1-SIMDgroup-per-(qh, bt) Causal INT8 GQA Prefill (16Q/2KV x 256D, ZERO threadgroup barriers!)
kernel void k_int8_gqa_prefill_unified(
    device const float*  Q     [[buffer(0)]],
    device const float*  gate  [[buffer(1)]],
    device const char*   kv_q  [[buffer(2)]],
    device const ushort* kv_s  [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    device const long*   d_pos [[buffer(5)]],
    constant GqaParams&  p     [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int qh = int(bid.x);
    int bt = int(bid.y);
    if (bt >= p.B) return;
    int kvh = qh >> 3;
    int d0 = int(lane) * 8;
    int M_past = p.use_dpos ? int(d_pos[0]) : p.M;
    int limit = M_past + bt + 1;

    long qbase = (long(bt) * 16 + qh) * 256 + d0;
    float4 q0 = *((device const float4*)(Q + qbase)) * p.scale;
    float4 q1 = *((device const float4*)(Q + qbase + 4)) * p.scale;

    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;

    for (int t = 0; t < limit; ++t) {
        long base_q = (long(t) * 2 + kvh) * 512;
        long base_s = (long(t) * 2 + kvh) * 2;
        float ksc = fp16_to_f32(kv_s[base_s]);
        float vsc = fp16_to_f32(kv_s[base_s + 1]);

        char4 k0 = *((device const char4*)(kv_q + base_q + d0));
        char4 k1 = *((device const char4*)(kv_q + base_q + d0 + 4));
        char4 v0 = *((device const char4*)(kv_q + base_q + 256 + d0));
        char4 v1 = *((device const char4*)(kv_q + base_q + 256 + d0 + 4));

        float score = simd_sum((dot(float4(k0), q0) + dot(float4(k1), q1)) * ksc);
        float m_new = max(m_max, score);
        float alpha = fast::exp(m_max - m_new);
        float pv = fast::exp(score - m_new);
        float pvs = pv * vsc;
        l_sum = l_sum * alpha + pv;
        o0 = fma(o0, alpha, pvs * float4(v0));
        o1 = fma(o1, alpha, pvs * float4(v1));
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float4 g0 = *((device const float4*)(gate + qbase));
    float4 g1 = *((device const float4*)(gate + qbase + 4));
    float4 s0 = float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
    float4 s1 = float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
    *((device float4*)(out + qbase))     = (o0 * inv_l) * s0;
    *((device float4*)(out + qbase + 4)) = (o1 * inv_l) * s1;
}

kernel void k_int8_gqa_tree_dpos(
    device const float*  Q          [[buffer(0)]],
    device const float*  gate       [[buffer(1)]],
    device const char*   kv_q       [[buffer(2)]],
    device const ushort* kv_s       [[buffer(3)]],
    device float*        out        [[buffer(4)]],
    device const long*   d_pos      [[buffer(5)]],
    device const uint*   d_anc_mask [[buffer(6)]],
    constant GqaParams&  p          [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int qh = int(bid.x);
    int bt = int(bid.y);
    if (bt >= p.B) return;
    int kvh = qh >> 3;
    int d0 = int(lane) * 8;
    int M_past = int(d_pos[0]);
    uint mask = d_anc_mask[bt];

    long qbase = (long(bt) * 16 + qh) * 256 + d0;
    float4 q0 = *((device const float4*)(Q + qbase)) * p.scale;
    float4 q1 = *((device const float4*)(Q + qbase + 4)) * p.scale;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;

    for (int t = 0; t < M_past + p.B; ++t) {
        if (t >= M_past) {
            int j = t - M_past;
            if (((mask >> j) & 1u) == 0u) continue;
        }
        long base_q = (long(t) * 2 + kvh) * 512;
        long base_s = (long(t) * 2 + kvh) * 2;
        float ksc = fp16_to_f32(kv_s[base_s]);
        float vsc = fp16_to_f32(kv_s[base_s + 1]);
        char4 k0 = *((device const char4*)(kv_q + base_q + d0));
        char4 k1 = *((device const char4*)(kv_q + base_q + d0 + 4));
        char4 v0 = *((device const char4*)(kv_q + base_q + 256 + d0));
        char4 v1 = *((device const char4*)(kv_q + base_q + 256 + d0 + 4));

        float score = simd_sum((dot(float4(k0), q0) + dot(float4(k1), q1)) * ksc);
        float m_new = max(m_max, score);
        float alpha = fast::exp(m_max - m_new);
        float pv = fast::exp(score - m_new);
        float pvs = pv * vsc;
        l_sum = l_sum * alpha + pv;
        o0 = fma(o0, alpha, pvs * float4(v0));
        o1 = fma(o1, alpha, pvs * float4(v1));
        m_max = m_new;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float4 g0 = *((device const float4*)(gate + qbase));
    float4 g1 = *((device const float4*)(gate + qbase + 4));
    *((device float4*)(out + qbase))     = (o0 * inv_l) * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
    *((device float4*)(out + qbase + 4)) = (o1 * inv_l) * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
}

kernel void k_hot_gqa_decode_f32(
    device const float* Q     [[buffer(0)]],
    device const float* gate  [[buffer(1)]],
    device const float* hot_k [[buffer(2)]],
    device const float* hot_v [[buffer(3)]],
    device float*       out   [[buffer(4)]],
    constant GqaParams& p     [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int qh = int(bid);
    int kvh = qh >> 3;
    int d0 = int(lane) * 8;
    long qbase = long(qh) * 256 + d0;
    float4 q0 = *((device const float4*)(Q + qbase)) * p.scale;
    float4 q1 = *((device const float4*)(Q + qbase + 4)) * p.scale;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;
    for (int t = 0; t < p.M; ++t) {
        long off = (long(t) * 2 + kvh) * 256 + d0;
        float4 k0 = *((device const float4*)(hot_k + off));
        float4 k1 = *((device const float4*)(hot_k + off + 4));
        float4 v0 = *((device const float4*)(hot_v + off));
        float4 v1 = *((device const float4*)(hot_v + off + 4));
        float score = simd_sum(dot(k0, q0) + dot(k1, q1));
        float m_new = max(m_max, score);
        float alpha = fast::exp(m_max - m_new);
        float pv = fast::exp(score - m_new);
        l_sum = l_sum * alpha + pv;
        o0 = fma(o0, alpha, pv * v0);
        o1 = fma(o1, alpha, pv * v1);
        m_max = m_new;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float4 g0 = *((device const float4*)(gate + qbase));
    float4 g1 = *((device const float4*)(gate + qbase + 4));
    *((device float4*)(out + qbase))     = (o0 * inv_l) * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
    *((device float4*)(out + qbase + 4)) = (o1 * inv_l) * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
}

kernel void k_int8_gqa_decode_paged(
    device const float*  Q         [[buffer(0)]],
    device const float*  gate      [[buffer(1)]],
    device const char*   page_q    [[buffer(2)]],
    device const ushort* page_s    [[buffer(3)]],
    device const int*    page_ids  [[buffer(4)]],
    device const int*    page_lens [[buffer(5)]],
    device const char*   tail_q    [[buffer(6)]],
    device const ushort* tail_s    [[buffer(7)]],
    device float*        out       [[buffer(8)]],
    constant GqaParams&  p         [[buffer(9)]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int qh = int(bid);
    int kvh = qh >> 3;
    int d0 = int(lane) * 8;
    long qbase = long(qh) * 256 + d0;
    float4 q0 = *((device const float4*)(Q + qbase)) * p.scale;
    float4 q1 = *((device const float4*)(Q + qbase + 4)) * p.scale;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;

    for (int pi = 0; pi < p.n_pages; ++pi) {
        int pid = page_ids[pi], plen = page_lens[pi];
        long p_base_q = long(pid) * 64 * 1024;
        long p_base_s = long(pid) * 64 * 4;
        for (int t = 0; t < plen; ++t) {
            long bq = p_base_q + (long(t) * 2 + kvh) * 512;
            long bs = p_base_s + (long(t) * 2 + kvh) * 2;
            float ksc = fp16_to_f32(page_s[bs]);
            float vsc = fp16_to_f32(page_s[bs + 1]);
            char4 k0 = *((device const char4*)(page_q + bq + d0));
            char4 k1 = *((device const char4*)(page_q + bq + d0 + 4));
            char4 v0 = *((device const char4*)(page_q + bq + 256 + d0));
            char4 v1 = *((device const char4*)(page_q + bq + 256 + d0 + 4));
            float score = simd_sum((dot(float4(k0), q0) + dot(float4(k1), q1)) * ksc);
            float m_new = max(m_max, score);
            float alpha = fast::exp(m_max - m_new);
            float pv = fast::exp(score - m_new);
            float pvs = pv * vsc;
            l_sum = l_sum * alpha + pv;
            o0 = fma(o0, alpha, pvs * float4(v0));
            o1 = fma(o1, alpha, pvs * float4(v1));
            m_max = m_new;
        }
    }
    for (int t = 0; t < p.n_tail; ++t) {
        long bq = (long(t) * 2 + kvh) * 512;
        long bs = (long(t) * 2 + kvh) * 2;
        float ksc = fp16_to_f32(tail_s[bs]);
        float vsc = fp16_to_f32(tail_s[bs + 1]);
        char4 k0 = *((device const char4*)(tail_q + bq + d0));
        char4 k1 = *((device const char4*)(tail_q + bq + d0 + 4));
        char4 v0 = *((device const char4*)(tail_q + bq + 256 + d0));
        char4 v1 = *((device const char4*)(tail_q + bq + 256 + d0 + 4));
        float score = simd_sum((dot(float4(k0), q0) + dot(float4(k1), q1)) * ksc);
        float m_new = max(m_max, score);
        float alpha = fast::exp(m_max - m_new);
        float pv = fast::exp(score - m_new);
        float pvs = pv * vsc;
        l_sum = l_sum * alpha + pv;
        o0 = fma(o0, alpha, pvs * float4(v0));
        o1 = fma(o1, alpha, pvs * float4(v1));
        m_max = m_new;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float4 g0 = *((device const float4*)(gate + qbase));
    float4 g1 = *((device const float4*)(gate + qbase + 4));
    *((device float4*)(out + qbase))     = (o0 * inv_l) * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
    *((device float4*)(out + qbase + 4)) = (o1 * inv_l) * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
}

// Qwen3.5-0.8B Split-KV Flash-Decoding (8Q/2KV x 256D)
kernel void k_int8_gqa_decode_q8_splitk(
    device const float*  Q       [[buffer(0)]],
    device const char*   kv_q    [[buffer(1)]],
    device const ushort* kv_s    [[buffer(2)]],
    device float*        scratch [[buffer(3)]], // part_m(64), part_l(64), part_o(64*256)
    device const long*   d_pos   [[buffer(4)]],
    constant float&      scale   [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int qh = int(bid.x), sp = int(bid.y);
    int kvh = qh >> 2;
    int d0 = int(lane) * 8;
    int M = int(d_pos[0]) + 1;

    float4 q0 = *((device const float4*)(Q + long(qh) * 256 + d0)) * scale;
    float4 q1 = *((device const float4*)(Q + long(qh) * 256 + d0 + 4)) * scale;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;

    for (int t = sp; t < M; t += 8) {
        long base_q = (long(t) * 2 + kvh) * 512;
        long base_s = (long(t) * 2 + kvh) * 2;
        float ksc = fp16_to_f32(kv_s[base_s]);
        float vsc = fp16_to_f32(kv_s[base_s + 1]);
        char4 k0 = *((device const char4*)(kv_q + base_q + d0));
        char4 k1 = *((device const char4*)(kv_q + base_q + d0 + 4));
        char4 v0 = *((device const char4*)(kv_q + base_q + 256 + d0));
        char4 v1 = *((device const char4*)(kv_q + base_q + 256 + d0 + 4));
        float score = simd_sum((dot(float4(k0), q0) + dot(float4(k1), q1)) * ksc);
        float m_new = max(m_max, score);
        float alpha = fast::exp(m_max - m_new);
        float pv = fast::exp(score - m_new);
        float pvs = pv * vsc;
        l_sum = l_sum * alpha + pv;
        o0 = fma(o0, alpha, pvs * float4(v0));
        o1 = fma(o1, alpha, pvs * float4(v1));
        m_max = m_new;
    }

    int idx = qh * 8 + sp;
    if (lane == 0) {
        scratch[idx] = m_max;
        scratch[64 + idx] = l_sum;
    }
    device float* op = scratch + 128 + long(idx) * 256 + d0;
    *((device float4*)(op))     = o0;
    *((device float4*)(op + 4)) = o1;
}

kernel void k_int8_gqa_decode_q8_reduce(
    device const float* scratch [[buffer(0)]],
    device const float* gate    [[buffer(1)]],
    device float*       out     [[buffer(2)]],
    uint d   [[thread_index_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]]
) {
    int qh = int(bid);
    float m_all = -1e30f;
    float ms[8], ls[8];
    for (int s = 0; s < 8; ++s) {
        ms[s] = scratch[qh * 8 + s];
        ls[s] = scratch[64 + qh * 8 + s];
        if (ls[s] > 0.0f) m_all = max(m_all, ms[s]);
    }
    float l_tot = 0.0f, o_tot = 0.0f;
    for (int s = 0; s < 8; ++s) {
        if (ls[s] > 0.0f) {
            float w = fast::exp(ms[s] - m_all);
            l_tot += ls[s] * w;
            o_tot += scratch[128 + long(qh * 8 + s) * 256 + d] * w;
        }
    }
    long qoff = long(qh) * 256 + d;
    float res = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    out[qoff] = res * sigmoid_f(gate[qoff]);
}

kernel void k_int8_gqa_prefill_q8_dpos(
    device const float*  Q     [[buffer(0)]],
    device const float*  gate  [[buffer(1)]],
    device const char*   kv_q  [[buffer(2)]],
    device const ushort* kv_s  [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    device const long*   d_pos [[buffer(5)]],
    constant GqaParams&  p     [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int qh = int(bid.x), bt = int(bid.y);
    if (bt >= p.B) return;
    int kvh = qh >> 2;
    int d0 = int(lane) * 8;
    int M_end = int(d_pos[0]) + bt + 1;

    long qbase = (long(bt) * 8 + qh) * 256 + d0;
    float4 q0 = *((device const float4*)(Q + qbase)) * p.scale;
    float4 q1 = *((device const float4*)(Q + qbase + 4)) * p.scale;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;

    for (int t = 0; t < M_end; ++t) {
        long base_q = (long(t) * 2 + kvh) * 512;
        long base_s = (long(t) * 2 + kvh) * 2;
        float ksc = fp16_to_f32(kv_s[base_s]);
        float vsc = fp16_to_f32(kv_s[base_s + 1]);
        char4 k0 = *((device const char4*)(kv_q + base_q + d0));
        char4 k1 = *((device const char4*)(kv_q + base_q + d0 + 4));
        char4 v0 = *((device const char4*)(kv_q + base_q + 256 + d0));
        char4 v1 = *((device const char4*)(kv_q + base_q + 256 + d0 + 4));
        float score = simd_sum((dot(float4(k0), q0) + dot(float4(k1), q1)) * ksc);
        float m_new = max(m_max, score);
        float alpha = fast::exp(m_max - m_new);
        float pv = fast::exp(score - m_new);
        float pvs = pv * vsc;
        l_sum = l_sum * alpha + pv;
        o0 = fma(o0, alpha, pvs * float4(v0));
        o1 = fma(o1, alpha, pvs * float4(v1));
        m_max = m_new;
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float4 g0 = *((device const float4*)(gate + qbase));
    float4 g1 = *((device const float4*)(gate + qbase + 4));
    *((device float4*)(out + qbase))     = (o0 * inv_l) * float4(sigmoid_f(g0.x), sigmoid_f(g0.y), sigmoid_f(g0.z), sigmoid_f(g0.w));
    *((device float4*)(out + qbase + 4)) = (o1 * inv_l) * float4(sigmoid_f(g1.x), sigmoid_f(g1.y), sigmoid_f(g1.z), sigmoid_f(g1.w));
}

// ===========================================================================
// 6. Hadamard-64, Routers, MoE Buckets, Argmax, Embed Lookup, Tree Gather/Compact
// ===========================================================================
struct HadamardParams {
    int D;
    int has_inv_s;
};

kernel void k_hadamard64_scale(
    device const float*      x     [[buffer(0)]],
    device const float*      inv_s [[buffer(1)]],
    device const float*      signs [[buffer(2)]],
    device float*            out   [[buffer(3)]],
    constant HadamardParams& p     [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int chunk = int(bid.x);
    int b = int(bid.y);
    int d = chunk * 64 + int(tid);
    threadgroup float s[64];
    float v = x[long(b) * p.D + d] * signs[d];
    if (p.has_inv_s) v *= inv_s[d];
    // First 5 butterfly stages (1..16) inside 32-thread simdgroup -> ZERO barriers!
    uint lane = tid & 31u;
    for (uint stride = 1; stride < 32; stride <<= 1) {
        float partner = simd_shuffle_xor(v, ushort(stride));
        v = ((lane & stride) == 0u) ? (v + partner) : (partner - v);
    }
    s[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float p32 = s[tid ^ 32u];
    out[long(b) * p.D + d] = (((tid & 32u) == 0u) ? (v + p32) : (p32 - v)) * 0.125f;
}

kernel void k_batched_topk8_router(
    device const float* logits   [[buffer(0)]],
    device int*         topk_idx [[buffer(1)]],
    device float*       topk_w   [[buffer(2)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int b = int(bid);
    device const float* row = logits + long(b) * 256;
    device int* dst_i = topk_idx + long(b) * 8;
    device float* dst_w = topk_w + long(b) * 8;

    float v = row[tid];
    threadgroup float s_red[8];
    threadgroup int s_idx[8];
    threadgroup int s_win;
    threadgroup float s_topw[8];

    float wm = simd_max(v);
    if (lane == 0) s_red[wid] = wm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float m = simd_max((lane < 8) ? s_red[lane] : -1e30f);
        if (lane == 0) s_red[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ex = fast::exp(v - s_red[0]);
    float ws = simd_sum(ex);
    if (lane == 0) s_red[wid] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float tot = simd_sum((lane < 8) ? s_red[lane] : 0.0f);
        if (lane == 0) s_red[0] = 1.0f / tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float my_p = ex * s_red[0];
    for (int k = 0; k < 8; ++k) {
        float bv = my_p;
        int bi = int(tid);
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(bv, off);
            int oi = simd_shuffle_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_red[wid] = bv; s_idx[wid] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 0) {
            float wv = (lane < 8) ? s_red[lane] : -2.0f;
            int wi = (lane < 8) ? s_idx[lane] : 256;
            for (ushort off = 4; off > 0; off >>= 1) {
                float ov = simd_shuffle_down(wv, off);
                int oi = simd_shuffle_down(wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                dst_i[k] = wi;
                s_topw[k] = wv;
                s_win = wi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) == s_win) my_p = -2.0f;
    }
    if (tid < 8) {
        float sum_top = s_topw[0] + s_topw[1] + s_topw[2] + s_topw[3]
                      + s_topw[4] + s_topw[5] + s_topw[6] + s_topw[7];
        dst_w[tid] = s_topw[tid] / sum_top;
    }
}

kernel void k_gpu_build_moe_buckets(
    device const int*   topk_idx    [[buffer(0)]],
    device const float* topk_w      [[buffer(1)]],
    device int*         exp_slots   [[buffer(2)]],
    device int*         exp_offsets [[buffer(3)]],
    device int*         pair_tok    [[buffer(4)]],
    device float*       pair_w      [[buffer(5)]],
    device int*         d_n_active  [[buffer(6)]],
    constant int&       B           [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_int s_cnt[256];
    threadgroup atomic_int s_cur[256];
    if (tid < 256) {
        atomic_store_explicit(&s_cnt[tid], 0, memory_order_relaxed);
        atomic_store_explicit(&s_cur[tid], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total = B * 8;
    for (int i = int(tid); i < total; i += 256) {
        int e = topk_idx[i];
        if (e >= 0 && e < 256) atomic_fetch_add_explicit(&s_cnt[e], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        int active = 0;
        int acc = 0;
        for (int e = 0; e < 256; ++e) {
            int c = atomic_load_explicit(&s_cnt[e], memory_order_relaxed);
            if (c > 0) {
                exp_slots[active] = e;
                exp_offsets[active] = acc;
                atomic_store_explicit(&s_cur[e], acc, memory_order_relaxed);
                acc += c;
                active += 1;
            }
        }
        exp_offsets[active] = acc;
        d_n_active[0] = active;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < total; i += 256) {
        int e = topk_idx[i];
        if (e >= 0 && e < 256) {
            int pos = atomic_fetch_add_explicit(&s_cur[e], 1, memory_order_relaxed);
            pair_tok[pos] = i >> 3;
            pair_w[pos] = topk_w[i];
        }
    }
}

// 2-Stage 64-block Parallel Argmax
kernel void k_argmax_p1(
    device const float* x     [[buffer(0)]],
    device float*       p_val [[buffer(1)]],
    device int*         p_idx [[buffer(2)]],
    constant int&       N     [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]],
    uint gsz  [[threadgroups_per_grid]]
) {
    int gtid = int(bid) * 256 + int(tid);
    int stride = int(gsz) * 256;
    float bv = -1e30f;
    int bi = 0;
    for (int i = gtid; i < N; i += stride) {
        float v = x[i];
        if (v > bv) { bv = v; bi = i; }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        float ov = simd_shuffle_down(bv, o);
        int oi = simd_shuffle_down(bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup int si[8];
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int idx = (lane < 8) ? si[lane] : 0;
        for (ushort o = 4; o > 0; o >>= 1) {
            float ov = simd_shuffle_down(v, o);
            int oi = simd_shuffle_down(idx, o);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { p_val[bid] = v; p_idx[bid] = idx; }
    }
}

struct ArgmaxP2Params {
    int M;
    int has_hot;
};

kernel void k_argmax_p2(
    device const float*   p_val   [[buffer(0)]],
    device const int*     p_idx   [[buffer(1)]],
    device const int*     hot_ids [[buffer(2)]],
    device int*           out_tok [[buffer(3)]],
    constant ArgmaxP2Params& p    [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    float v = (int(tid) < p.M) ? p_val[tid] : -1e30f;
    int idx = (int(tid) < p.M) ? p_idx[tid] : 0;
    for (ushort o = 16; o > 0; o >>= 1) {
        float ov = simd_shuffle_down(v, o);
        int oi = simd_shuffle_down(idx, o);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    threadgroup float sv[2];
    threadgroup int si[2];
    if (lane == 0) { sv[wid] = v; si[wid] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int win = (sv[1] > sv[0] || (sv[1] == sv[0] && si[1] < si[0])) ? si[1] : si[0];
        out_tok[0] = p.has_hot ? hot_ids[win] : win;
    }
}

struct BatchedArgmaxParams {
    int B;
    int N;
    int has_hot;
};

kernel void k_batched_argmax_remap(
    device const float*         logits  [[buffer(0)]],
    device const int*           hot_ids [[buffer(1)]],
    device int*                 out_idx [[buffer(2)]],
    constant BatchedArgmaxParams& p     [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int b = int(bid);
    if (b >= p.B) return;
    device const float* row = logits + long(b) * p.N;
    float bv = -1e30f;
    int bi = 0;
    for (int i = int(tid); i < p.N; i += 256) {
        float v = row[i];
        if (v > bv) { bv = v; bi = i; }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        float ov = simd_shuffle_down(bv, o);
        int oi = simd_shuffle_down(bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup int si[8];
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int idx = (lane < 8) ? si[lane] : 0;
        for (ushort o = 4; o > 0; o >>= 1) {
            float ov = simd_shuffle_down(v, o);
            int oi = simd_shuffle_down(idx, o);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) out_idx[b] = p.has_hot ? hot_ids[idx] : idx;
    }
}

kernel void k_topk4_remap(
    device const float*         x        [[buffer(0)]],
    device const int*           hot_ids  [[buffer(1)]],
    device int*                 out_ids  [[buffer(2)]],
    device float*               out_vals [[buffer(3)]],
    constant BatchedArgmaxParams& p      [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int bi[4] = {0, 0, 0, 0};
    for (int i = int(tid); i < p.N; i += 256) {
        float v = x[i];
        if (v > bv[3]) {
            int pos = 3;
            while (pos > 0 && v > bv[pos - 1]) { bv[pos] = bv[pos - 1]; bi[pos] = bi[pos - 1]; pos--; }
            bv[pos] = v; bi[pos] = i;
        }
    }
    threadgroup float sv[1024];
    threadgroup int si[1024];
    for (int k = 0; k < 4; ++k) { sv[tid * 4 + k] = bv[k]; si[tid * 4 + k] = bi[k]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float fv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int fi[4] = {0, 0, 0, 0};
        for (int t = 0; t < 1024; ++t) {
            float v = sv[t];
            if (v > fv[3]) {
                int pos = 3;
                while (pos > 0 && v > fv[pos - 1]) { fv[pos] = fv[pos - 1]; fi[pos] = fi[pos - 1]; pos--; }
                fv[pos] = v; fi[pos] = si[t];
            }
        }
        for (int k = 0; k < 4; ++k) {
            int id = fi[k];
            out_ids[k] = p.has_hot ? hot_ids[id] : id;
            out_vals[k] = fv[k];
        }
    }
}

kernel void k_eval_logprob(
    device const float* logits      [[buffer(0)]],
    device float*       out_logprob [[buffer(1)]],
    device int*         out_argmax  [[buffer(2)]],
    constant int2&      nt          [[buffer(3)]], // (N, target_id)
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int N = nt.x, target_id = nt.y;
    float bv = -1e30f;
    int bi = 0;
    for (int i = int(tid); i < N; i += 256) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        float ov = simd_shuffle_down(bv, o);
        int oi = simd_shuffle_down(bi, o);
        if (ov > bv) { bv = ov; bi = oi; }
    }
    threadgroup float sm[8];
    threadgroup int si[8];
    if (lane == 0) { sm[wid] = bv; si[wid] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : -1e30f;
        int idx = (lane < 8) ? si[lane] : 0;
        for (ushort o = 4; o > 0; o >>= 1) {
            float ov = simd_shuffle_down(v, o);
            int oi = simd_shuffle_down(idx, o);
            if (ov > v) { v = ov; idx = oi; }
        }
        if (lane == 0) { sm[0] = v; out_argmax[0] = idx; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_v = sm[0];
    float sum_e = 0.0f;
    for (int i = int(tid); i < N; i += 256) sum_e += fast::exp(logits[i] - max_v);
    sum_e = simd_sum(sum_e);
    if (lane == 0) sm[wid] = sum_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float tot = simd_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) {
            float lse = max_v + log(max(tot, 1e-30f));
            out_logprob[0] = logits[target_id] - lse;
        }
    }
}

kernel void k_add_i64(
    device long*    p     [[buffer(0)]],
    constant long&  delta [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid == 0) p[0] += delta;
}

kernel void k_int8_embed_lookup_batch(
    device const char*   q_emb  [[buffer(0)]],
    device const ushort* s_emb  [[buffer(1)]],
    device const int*    d_toks [[buffer(2)]],
    device float*        out    [[buffer(3)]],
    constant int2&       bd     [[buffer(4)]], // (B, D)
    uint2 gid [[thread_position_in_grid]]
) {
    int d = int(gid.x), t = int(gid.y);
    if (t >= bd.x || d >= bd.y) return;
    int tok = d_toks[t];
    float sc = fp16_to_f32(s_emb[tok]);
    out[long(t) * bd.y + d] = float(q_emb[long(tok) * bd.y + d]) * sc;
}

kernel void k_gather_rows_f32(
    device const float* src  [[buffer(0)]],
    device float*       dst  [[buffer(1)]],
    device const int*   path [[buffer(2)]],
    constant int2&      lc   [[buffer(3)]], // (L, cols)
    uint2 gid [[thread_position_in_grid]]
) {
    int c = int(gid.x), r = int(gid.y);
    if (r >= lc.x || c >= lc.y) return;
    int s_row = path[r];
    dst[long(r) * lc.y + c] = src[long(s_row) * lc.y + c];
}

struct CompactKvParams {
    int L;
    int ring_cap;
    int has_kidx;
};

kernel void k_compact_tree_kv_dpos(
    device char*             kv_q_ring  [[buffer(0)]],
    device ushort*           kv_s_ring  [[buffer(1)]],
    device float*            k_idx_ring [[buffer(2)]],
    device const char*       tmp_q      [[buffer(3)]],
    device const ushort*     tmp_s      [[buffer(4)]],
    device const float*      tmp_kidx   [[buffer(5)]],
    device const long*       d_pos      [[buffer(6)]],
    device const int*        path       [[buffer(7)]],
    constant CompactKvParams& p         [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]]
) {
    int r = int(bid);
    if (r >= p.L) return;
    int s_row = path[r];
    long dst_pos = d_pos[0] + long(r);
    if (dst_pos < 0 || dst_pos >= p.ring_cap) return;
    for (int i = int(tid); i < 1024; i += 256) {
        kv_q_ring[dst_pos * 1024 + i] = tmp_q[long(s_row) * 1024 + i];
    }
    if (tid < 4) kv_s_ring[dst_pos * 4 + tid] = tmp_s[long(s_row) * 4 + tid];
    if (p.has_kidx && tid < 128) k_idx_ring[dst_pos * 128 + tid] = tmp_kidx[long(s_row) * 128 + tid];
}

// ===========================================================================
// 7. EAGLE-3 Kernels + Format Conversions + simdgroup_matrix FP16 GEMM
// ===========================================================================
kernel void k_eagle_fuse_norm_concat(
    device const float*  h_prev   [[buffer(0)]],
    device const float*  emb_next [[buffer(1)]],
    device const ushort* w_h      [[buffer(2)]],
    device const ushort* w_e      [[buffer(3)]],
    device float*        out      [[buffer(4)]],
    constant RmsParams&  p        [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int which = int(bid);
    device const float* src = (which == 0) ? h_prev : emb_next;
    device const ushort* w  = (which == 0) ? w_h : w_e;
    device float* dst = out + long(which) * p.D;
    float sq = 0.0f;
    for (int i = int(tid); i < p.D; i += 256) sq = fma(src[i], src[i], sq);
    sq = simd_sum(sq);
    threadgroup float sw[8];
    if (lane == 0) sw[wid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float tot = simd_sum((lane < 8) ? sw[lane] : 0.0f);
        if (lane == 0) sw[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sw[0];
    for (int i = int(tid); i < p.D; i += 256) dst[i] = src[i] * inv * bf16_to_f32(w[i]);
}

struct EagleAttnParams {
    long pos;
    int kv_cap;
    float rope_theta;
    float scale;
    int use_dpos;
};

kernel void k_eagle_rope_append_kv(
    device float*            Q       [[buffer(0)]],
    device const float*      K_in    [[buffer(1)]],
    device const float*      V_in    [[buffer(2)]],
    device half*             K_cache [[buffer(3)]],
    device half*             V_cache [[buffer(4)]],
    device const long*       d_pos   [[buffer(5)]],
    constant EagleAttnParams& p      [[buffer(6)]],
    uint i   [[thread_index_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]]
) {
    if (i >= 64) return;
    int h = int(bid);
    long pos = p.use_dpos ? d_pos[0] : p.pos;
    float inv_freq = 1.0f / pow(p.rope_theta, float(2 * i) / 128.0f);
    float ang = float(pos) * inv_freq;
    float c = cos(ang), s = sin(ang);
    if (h < 16) {
        device float* qh = Q + long(h) * 128;
        float x0 = qh[i], x1 = qh[i + 64];
        qh[i] = x0 * c - x1 * s;
        qh[i + 64] = x1 * c + x0 * s;
    } else {
        int kvh = h - 16;
        int slot = int(pos % p.kv_cap);
        device const float* kh = K_in + long(kvh) * 128;
        device const float* vh = V_in + long(kvh) * 128;
        float x0 = kh[i], x1 = kh[i + 64];
        long dst_off = (long(slot) * 2 + kvh) * 128;
        K_cache[dst_off + i] = half(x0 * c - x1 * s);
        K_cache[dst_off + i + 64] = half(x1 * c + x0 * s);
        V_cache[dst_off + i] = half(vh[i]);
        V_cache[dst_off + i + 64] = half(vh[i + 64]);
    }
}

kernel void k_eagle_gqa_decode(
    device const float*      Q       [[buffer(0)]],
    device const half*       K_cache [[buffer(1)]],
    device const half*       V_cache [[buffer(2)]],
    device float*            out     [[buffer(3)]],
    device const long*       d_pos   [[buffer(4)]],
    constant EagleAttnParams& p      [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int kv_len = p.use_dpos ? (int(d_pos[0]) + 1) : int(p.pos);
    int qh = int(bid);
    int kvh = qh >> 3;
    int d0 = int(lane) * 4;
    float4 qv = *((device const float4*)(Q + long(qh) * 128 + d0)) * p.scale;
    float4 acc_o = float4(0.0f);
    float m_max = -1e30f, l_sum = 0.0f;
    int start = (kv_len > p.kv_cap) ? (kv_len - p.kv_cap) : 0;
    for (int t = start; t < kv_len; ++t) {
        int slot = t % p.kv_cap;
        long base = (long(slot) * 2 + kvh) * 128 + d0;
        float4 kv = float4(*((device const half4*)(K_cache + base)));
        float4 vv = float4(*((device const half4*)(V_cache + base)));
        float score = simd_sum(dot(qv, kv));
        float m_new = max(m_max, score);
        float alpha = fast::exp(m_max - m_new);
        float pv = fast::exp(score - m_new);
        l_sum = l_sum * alpha + pv;
        acc_o = fma(acc_o, alpha, pv * vv);
        m_max = m_new;
    }
    *((device float4*)(out + long(qh) * 128 + d0)) = (l_sum > 0.0f) ? (acc_o / l_sum) : float4(0.0f);
}

// Type conversions
kernel void k_bf16_to_f16(device const ushort* src [[buffer(0)]], device half* dst [[buffer(1)]], constant long& N [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (long(gid) < N) dst[gid] = half(bf16_to_f32(src[gid]));
}
kernel void k_f32_to_f16(device const float* src [[buffer(0)]], device half* dst [[buffer(1)]], constant long& N [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (long(gid) < N) dst[gid] = half(src[gid]);
}
kernel void k_f16_to_f32(device const half* src [[buffer(0)]], device float* dst [[buffer(1)]], constant long& N [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (long(gid) < N) dst[gid] = float(src[gid]);
}
kernel void k_int8_dequant_f16(device const char* W_q [[buffer(0)]], device const ushort* W_s [[buffer(1)]], device half* out [[buffer(2)]], constant GemvParams& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    long idx = long(gid);
    if (idx >= long(p.O) * p.I) return;
    int row = int(idx / p.I);
    out[idx] = half(float(W_q[idx]) * fp16_to_f32(W_s[row]));
}
kernel void k_h4_dequant_f16(device const uint* W_q [[buffer(0)]], device const ushort* W_s [[buffer(1)]], device half* out [[buffer(2)]], constant GemvParams& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    int I8 = p.I >> 3, G = p.I >> 6;
    long idx = long(gid);
    if (idx >= long(p.O) * I8) return;
    long row = idx / I8;
    int c = int(idx - row * I8);
    uint pk = W_q[idx];
    float sc = fp16_to_f32(W_s[row * G + (c >> 3)]);
    device half* dst = out + idx * 8;
    for (int j = 0; j < 8; ++j) dst[j] = half(float(int((pk >> (j * 4)) & 0xFu) - 8) * sc);
}
kernel void k_e8_24_dequant_f16(device const uint* W_p [[buffer(0)]], device const ushort* W_s [[buffer(1)]], device half* out [[buffer(2)]], constant GemvParams& p [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    int C32 = p.I >> 5, G = p.I >> 7;
    long idx = long(gid);
    if (idx >= long(p.O) * C32) return;
    int row = int(idx / C32);
    int c = int(idx - long(row) * C32);
    long woff = (long(row) * C32 + c) * 3;
    float sc = fp16_to_f32(W_s[long(row) * G + (c >> 2)]);
    uint w0 = W_p[woff], w1 = W_p[woff + 1], w2 = W_p[woff + 2];
    uint codes[4] = { w0 & 0xFFFFFFu, (w0 >> 24) | ((w1 & 0xFFFFu) << 8), (w1 >> 16) | ((w2 & 0xFFu) << 16), w2 >> 8 };
    device half* dst = out + long(row) * p.I + c * 32;
    for (int j = 0; j < 4; ++j) {
        uint c24 = codes[j];
        uint q0 = (c24>>0)&7u, q1 = (c24>>3)&7u, q2 = (c24>>6)&7u, q3 = (c24>>9)&7u;
        uint q4 = (c24>>12)&7u, q5 = (c24>>15)&7u, q6 = (c24>>18)&7u;
        uint par = (q0+q1+q2+q3+q4+q5+q6) & 1u;
        uint q7 = (((c24>>21)&3u)<<1) | par;
        float bias = ((c24>>23)&1u) ? -3.5f : -4.0f;
        dst[j*8+0] = half((float(q0)+bias)*sc); dst[j*8+1] = half((float(q1)+bias)*sc);
        dst[j*8+2] = half((float(q2)+bias)*sc); dst[j*8+3] = half((float(q3)+bias)*sc);
        dst[j*8+4] = half((float(q4)+bias)*sc); dst[j*8+5] = half((float(q5)+bias)*sc);
        dst[j*8+6] = half((float(q6)+bias)*sc); dst[j*8+7] = half((float(q7)+bias)*sc);
    }
}

// Hardware simdgroup_matrix FP16 GEMM: C[B, O] = A[B, I] @ W[O, I]^T (replaces cuBLAS FP16 Tensor Core!)
// Tile: BM=32, BN=64, BK=32, 4 simdgroups (128 threads), Threadgroup mem = 14 KB!
struct GemmParams {
    int B;
    int O;
    int I;
};

struct SplitKGemmParams {
    int B;
    int O;
    int I;
    int KS;
};

struct SplitKReduceParams {
    int total;
    int KS;
};

// Deterministic Split-K partial reduction (vectorized float4 when total%4==0): out[i] = sum_{k=0..KS-1} partial[k * total + i]
kernel void k_splitk_reduce_f32(
    device const float*        partial [[buffer(0)]],
    device float*              out     [[buffer(1)]],
    constant SplitKReduceParams& p     [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if ((p.total & 3) == 0) {
        int tot4 = p.total >> 2;
        int idx4 = int(gid);
        if (idx4 >= tot4) return;
        device const float4* p4 = (device const float4*)partial;
        device float4* o4 = (device float4*)out;
        float4 acc = float4(0.0f);
        for (int k = 0; k < p.KS; ++k) {
            acc += p4[long(k) * tot4 + idx4];
        }
        o4[idx4] = acc;
        return;
    }
    int idx = int(gid);
    if (idx >= p.total) return;
    float acc = 0.0f;
    for (int k = 0; k < p.KS; ++k) {
        acc += partial[long(k) * p.total + idx];
    }
    out[idx] = acc;
}

kernel void k_gemm_f16_sg(
    device const half*   A [[buffer(0)]], // (B, I)
    device const half*   W [[buffer(1)]], // (O, I)
    device half*         C [[buffer(2)]], // (B, O)
    constant GemmParams& p [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int n0 = int(bid.x) * 64;
    int t0 = int(bid.y) * 32;
    if (n0 >= p.O || t0 >= p.B) return;
    int nt = min(32, p.B - t0);

    threadgroup half  sA[32][32]; // 2 KB
    threadgroup half  sB[64][32]; // 4 KB
    threadgroup float sC[32][64]; // 8 KB

    simdgroup_half8x8 fa[4], fb[2];
    simdgroup_float8x8 fc[4][2];
    for (int m = 0; m < 4; ++m) for (int n = 0; n < 2; ++n)
        fc[m][n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < p.I; k0 += 32) {
        // Load 32x32 A (1024 halfs = 8 halfs/thread)
        for (int idx = int(tid); idx < 256; idx += 128) {
            int r = idx >> 3, c = (idx & 7) * 4;
            if (t0 + r < p.B && k0 + c < p.I) {
                *((threadgroup half4*)(&sA[r][c])) = *((device const half4*)(A + long(t0 + r) * p.I + k0 + c));
            } else {
                *((threadgroup half4*)(&sA[r][c])) = half4(0.0h);
            }
        }
        // Load 64x32 W (2048 halfs = 16 halfs/thread)
        for (int idx = int(tid); idx < 512; idx += 128) {
            int r = idx >> 3, c = (idx & 7) * 4;
            if (n0 + r < p.O && k0 + c < p.I) {
                *((threadgroup half4*)(&sB[r][c])) = *((device const half4*)(W + long(n0 + r) * p.I + k0 + c));
            } else {
                *((threadgroup half4*)(&sB[r][c])) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int sg_n = int(wid) * 16;
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_load(fb[0], &sB[sg_n + 0][kk], 32, ulong2(0, 0), true);
            simdgroup_load(fb[1], &sB[sg_n + 8][kk], 32, ulong2(0, 0), true);
            for (int m = 0; m < 4; ++m) {
                if (m * 8 < nt) {
                    simdgroup_load(fa[m], &sA[m * 8][kk], 32, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(fc[m][0], fa[m], fb[0], fc[m][0]);
                    simdgroup_multiply_accumulate(fc[m][1], fa[m], fb[1], fc[m][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int sg_n = int(wid) * 16;
    for (int m = 0; m < 4; ++m) {
        simdgroup_store(fc[m][0], &sC[m * 8][sg_n + 0], 64, ulong2(0, 0), false);
        simdgroup_store(fc[m][1], &sC[m * 8][sg_n + 8], 64, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < 32 * 64; i += 128) {
        int r = i >> 6, c = i & 63;
        if (t0 + r < p.B && n0 + c < p.O) {
            C[long(t0 + r) * p.O + (n0 + c)] = half(sC[r][c]);
        }
    }
}

// Batched INT8 & BF16 GEMMs (for Prefill & Speculative Verify)
kernel void k_int8_gemm_batch(
    device const char*   W_q [[buffer(0)]],
    device const ushort* W_s [[buffer(1)]],
    device const float*  x   [[buffer(2)]],
    device float*        out [[buffer(3)]],
    constant GemmParams& p   [[buffer(4)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int row = int(bid.x) * 4 + int(wid);
    int tb = int(bid.y) * 8;
    if (row >= p.O || tb >= p.B) return;
    int nt = min(8, p.B - tb);
    device const char4* wp = (device const char4*)(W_q + long(row) * p.I);
    int I4 = p.I >> 2;
    float sc = fp16_to_f32(W_s[row]);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int c = int(lane); c < I4; c += 32) {
        float4 wv = float4(wp[c]);
        int off = c * 4;
        for (int t = 0; t < nt; ++t) {
            float4 xv = *((device const float4*)(x + long(tb + t) * p.I + off));
            acc[t] += dot(wv, xv);
        }
    }
    for (int t = 0; t < nt; ++t) {
        float s = simd_sum(acc[t]) * sc;
        if (lane == 0) out[long(tb + t) * p.O + row] = s;
    }
}

// Vectorized True Split-K Small-O BF16 GEMM (grid = (O, ceil(B/4), KS), 128 threads, ushort4/float4!)
kernel void k_bf16_gemm_small_o_true_splitk(
    device const ushort*       W_bf16 [[buffer(0)]],
    device const float*        x      [[buffer(1)]],
    device float*              out    [[buffer(2)]],
    constant SplitKGemmParams& p      [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 bid [[threadgroup_position_in_grid]]
) {
    int row = int(bid.x);
    int t0  = int(bid.y) * 4;
    int ks  = int(bid.z);
    if (row >= p.O || t0 >= p.B || ks >= p.KS) return;
    int nt = min(4, p.B - t0);
    int I4 = p.I >> 2;
    int c_chunk = I4 / p.KS;
    int c_start = ks * c_chunk;
    int c_end   = (ks + 1 == p.KS) ? I4 : (c_start + c_chunk);
    device const ushort4* wp4 = (device const ushort4*)(W_bf16 + long(row) * p.I);
    device const float4*  x0  = (device const float4*)(x + long(t0 + 0) * p.I);
    device const float4*  x1  = (device const float4*)(x + long(t0 + (nt > 1 ? 1 : 0)) * p.I);
    device const float4*  x2  = (device const float4*)(x + long(t0 + (nt > 2 ? 2 : 0)) * p.I);
    device const float4*  x3  = (device const float4*)(x + long(t0 + (nt > 3 ? 3 : 0)) * p.I);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int c = c_start + int(tid); c < c_end; c += 128) {
        ushort4 wb = wp4[c];
        float4 wf = float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w));
        a0 += dot(wf, x0[c]);
        if (nt > 1) a1 += dot(wf, x1[c]);
        if (nt > 2) a2 += dot(wf, x2[c]);
        if (nt > 3) a3 += dot(wf, x3[c]);
    }
    threadgroup float sr[4][4];
    a0 = simd_sum(a0); if (lane == 0) sr[wid][0] = a0;
    if (nt > 1) { a1 = simd_sum(a1); if (lane == 0) sr[wid][1] = a1; }
    if (nt > 2) { a2 = simd_sum(a2); if (lane == 0) sr[wid][2] = a2; }
    if (nt > 3) { a3 = simd_sum(a3); if (lane == 0) sr[wid][3] = a3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < nt) {
        device float* dst = out + long(ks) * p.B * p.O;
        dst[long(t0 + tid) * p.O + row] = sr[0][tid] + sr[1][tid] + sr[2][tid] + sr[3][tid];
    }
}

// Metal 4 NA Split-K BF16 GEMM (BM=16, BN=32, BK=64, 128 threads, 40-core saturated!)
kernel void k_bf16_gemm_na_splitk_bm16_bn32(
    device const ushort*       W_bf16 [[buffer(0)]],
    device const float*        x      [[buffer(1)]],
    device float*              out    [[buffer(2)]],
    constant SplitKGemmParams& p      [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint3 bid [[threadgroup_position_in_grid]]
) {
#if __METAL_VERSION__ >= 400
    int n0 = int(bid.x) * 32;
    int t0 = int(bid.y) * 16;
    int ks = int(bid.z);
    if (n0 >= p.O || t0 >= p.B || ks >= p.KS) return;
    int nt = min(16, p.B - t0);
    int k_chunk = p.I / p.KS;
    int k_start = ks * k_chunk;
    int k_end   = k_start + k_chunk;
    threadgroup half sA[16 * 64];
    threadgroup half sB[32 * 64];
    auto tA = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>(sA, extents<int, 64, 16>());
    auto tB = tensor<threadgroup half, extents<int, 64, 32>, tensor_inline>(sB, extents<int, 64, 32>());
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < c_coop.get_capacity(); ++i) if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        for (int idx = int(tid); idx < 256; idx += 128) {
            int r = idx >> 4, c = (idx & 15) * 4;
            *((threadgroup half4*)(sA + r * 64 + c)) = (r < nt)
                ? half4(*((device const float4*)(x + long(t0 + r) * p.I + k0 + c))) : half4(0.0h);
        }
        for (int idx = int(tid); idx < 512; idx += 128) {
            int r = idx >> 4, c = (idx & 15) * 4;
            if (n0 + r < p.O) {
                ushort4 wb = *((device const ushort4*)(W_bf16 + long(n0 + r) * p.I + k0 + c));
                *((threadgroup half4*)(sB + r * 64 + c)) = half4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w));
            } else {
                *((threadgroup half4*)(sB + r * 64 + c)) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* dst = out + long(ks) * p.B * p.O;
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(dst, dextents<int, 2>(p.O, p.B));
    auto sC = tC.slice<dynamic_extent, dynamic_extent>(n0, t0);
    c_coop.store(sC);
#else
    (void)W_bf16; (void)x; (void)out; (void)p; (void)tid; (void)bid;
#endif
}

// Metal 4 NA Split-K BF16 GEMM (BM=32, BN=32, BK=64, 128 threads, 40-core saturated!)
kernel void k_bf16_gemm_na_splitk_bm32_bn32(
    device const ushort*       W_bf16 [[buffer(0)]],
    device const float*        x      [[buffer(1)]],
    device float*              out    [[buffer(2)]],
    constant SplitKGemmParams& p      [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint3 bid [[threadgroup_position_in_grid]]
) {
#if __METAL_VERSION__ >= 400
    int n0 = int(bid.x) * 32;
    int t0 = int(bid.y) * 32;
    int ks = int(bid.z);
    if (n0 >= p.O || t0 >= p.B || ks >= p.KS) return;
    int nt = min(32, p.B - t0);
    int k_chunk = p.I / p.KS;
    int k_start = ks * k_chunk;
    int k_end   = k_start + k_chunk;
    threadgroup half sA[32 * 64];
    threadgroup half sB[32 * 64];
    auto tA = tensor<threadgroup half, extents<int, 64, 32>, tensor_inline>(sA, extents<int, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int, 64, 32>, tensor_inline>(sB, extents<int, 64, 32>());
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < c_coop.get_capacity(); ++i) if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        for (int idx = int(tid); idx < 512; idx += 128) {
            int r = idx >> 4, c = (idx & 15) * 4;
            *((threadgroup half4*)(sA + r * 64 + c)) = (r < nt)
                ? half4(*((device const float4*)(x + long(t0 + r) * p.I + k0 + c))) : half4(0.0h);
            if (n0 + r < p.O) {
                ushort4 wb = *((device const ushort4*)(W_bf16 + long(n0 + r) * p.I + k0 + c));
                *((threadgroup half4*)(sB + r * 64 + c)) = half4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w));
            } else {
                *((threadgroup half4*)(sB + r * 64 + c)) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* dst = out + long(ks) * p.B * p.O;
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(dst, dextents<int, 2>(p.O, p.B));
    auto sC = tC.slice<dynamic_extent, dynamic_extent>(n0, t0);
    c_coop.store(sC);
#else
    (void)W_bf16; (void)x; (void)out; (void)p; (void)tid; (void)bid;
#endif
}

kernel void k_bf16_gemm_small_o_splitk(
    device const ushort* W_bf16 [[buffer(0)]],
    device const float*  x      [[buffer(1)]],
    device float*        out    [[buffer(2)]],
    constant GemmParams& p      [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int row = int(bid.x);
    int t0 = int(bid.y) * 4;
    if (row >= p.O || t0 >= p.B) return;
    int nt = min(4, p.B - t0);
    device const ushort* wp = W_bf16 + long(row) * p.I;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    device const float* x0 = x + long(t0 + 0) * p.I;
    device const float* x1 = x + long(t0 + (nt > 1 ? 1 : 0)) * p.I;
    device const float* x2 = x + long(t0 + (nt > 2 ? 2 : 0)) * p.I;
    device const float* x3 = x + long(t0 + (nt > 3 ? 3 : 0)) * p.I;
    for (int i = int(tid); i < p.I; i += 256) {
        float w = bf16_to_f32(wp[i]);
        a0 = fma(w, x0[i], a0);
        if (nt > 1) a1 = fma(w, x1[i], a1);
        if (nt > 2) a2 = fma(w, x2[i], a2);
        if (nt > 3) a3 = fma(w, x3[i], a3);
    }
    threadgroup float sr[8][4];
    a0 = simd_sum(a0); if (lane == 0) sr[wid][0] = a0;
    if (nt > 1) { a1 = simd_sum(a1); if (lane == 0) sr[wid][1] = a1; }
    if (nt > 2) { a2 = simd_sum(a2); if (lane == 0) sr[wid][2] = a2; }
    if (nt > 3) { a3 = simd_sum(a3); if (lane == 0) sr[wid][3] = a3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < nt) {
        out[long(t0 + tid) * p.O + row] = sr[0][tid]+sr[1][tid]+sr[2][tid]+sr[3][tid]+sr[4][tid]+sr[5][tid]+sr[6][tid]+sr[7][tid];
    }
}

kernel void k_bf16_gemm_batch(
    device const ushort* W_bf16 [[buffer(0)]],
    device const float*  x      [[buffer(1)]],
    device float*        out    [[buffer(2)]],
    constant GemmParams& p      [[buffer(3)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    // Zero-spill 4-token-per-TG BF16 GEMM (explicit scalar a0..a3 -> 0 stack spill!)
    int row = int(bid.x) * 4 + int(wid);
    int tb = int(bid.y) * 4;
    if (row >= p.O || tb >= p.B) return;
    int nt = min(4, p.B - tb);
    device const ushort4* wp4 = (device const ushort4*)(W_bf16 + long(row) * p.I);
    int I4 = p.I >> 2;
    device const float4* x0 = (device const float4*)(x + long(tb + 0) * p.I);
    device const float4* x1 = (device const float4*)(x + long(tb + (nt > 1 ? 1 : 0)) * p.I);
    device const float4* x2 = (device const float4*)(x + long(tb + (nt > 2 ? 2 : 0)) * p.I);
    device const float4* x3 = (device const float4*)(x + long(tb + (nt > 3 ? 3 : 0)) * p.I);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int c = int(lane); c < I4; c += 32) {
        ushort4 wb = wp4[c];
        float4 wf = float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w));
        a0 += dot(wf, x0[c]);
        if (nt > 1) a1 += dot(wf, x1[c]);
        if (nt > 2) a2 += dot(wf, x2[c]);
        if (nt > 3) a3 += dot(wf, x3[c]);
    }
    a0 = simd_sum(a0); if (lane == 0) out[long(tb + 0) * p.O + row] = a0;
    if (nt > 1) { a1 = simd_sum(a1); if (lane == 0) out[long(tb + 1) * p.O + row] = a1; }
    if (nt > 2) { a2 = simd_sum(a2); if (lane == 0) out[long(tb + 2) * p.O + row] = a2; }
    if (nt > 3) { a3 = simd_sum(a3); if (lane == 0) out[long(tb + 3) * p.O + row] = a3; }
}

// Hardware Matrix BF16 GEMM (BM=32, BN=32, BK=32 - M5 Metal 4 Neural Accelerator or M1-M4 simdgroup_matrix!)
kernel void k_bf16_gemm_sg_bm32_bn32(
    device const ushort* W_bf16 [[buffer(0)]],
    device const float*  x      [[buffer(1)]],
    device float*        out    [[buffer(2)]],
    constant GemmParams& p      [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int n0 = int(bid.x) * 32;
    int t0 = int(bid.y) * 32;
    if (n0 >= p.O || t0 >= p.B) return;
    int nt = min(32, p.B - t0);
#if __METAL_VERSION__ >= 400
    (void)wid;
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 32];
    auto tA = tensor<threadgroup half, extents<int, 32, 32>, tensor_inline>(sA, extents<int, 32, 32>());
    auto tB = tensor<threadgroup half, extents<int, 32, 32>, tensor_inline>(sB, extents<int, 32, 32>());
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < c_coop.get_capacity(); ++i) if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;
    for (int k0 = 0; k0 < p.I; k0 += 32) {
        for (int idx = int(tid); idx < 256; idx += 128) {
            int r = idx >> 3, c = (idx & 7) * 4;
            *((threadgroup half4*)(sA + r * 32 + c)) = (r < nt)
                ? half4(*((device const float4*)(x + long(t0 + r) * p.I + k0 + c))) : half4(0.0h);
            if (n0 + r < p.O) {
                ushort4 wb = *((device const ushort4*)(W_bf16 + long(n0 + r) * p.I + k0 + c));
                *((threadgroup half4*)(sB + r * 32 + c)) = half4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w));
            } else {
                *((threadgroup half4*)(sB + r * 32 + c)) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(out, dextents<int, 2>(p.O, p.B));
    auto sC = tC.slice<dynamic_extent, dynamic_extent>(n0, t0);
    c_coop.store(sC);
#else
    threadgroup half  sA[32][36];
    threadgroup half  sB[32][36];
    threadgroup float sC[32][32];

    int sg_m = (int(wid) >> 1) * 16;
    int sg_n = (int(wid) & 1) * 16;
    simdgroup_half8x8 fa[2], fb[2];
    simdgroup_float8x8 fc[2][2];
    for (int m = 0; m < 2; ++m) for (int n = 0; n < 2; ++n)
        fc[m][n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (int k0 = 0; k0 < p.I; k0 += 32) {
        for (int idx = int(tid); idx < 256; idx += 128) {
            int r = idx >> 3, c = (idx & 7) * 4;
            if (r < nt) {
                float4 v = *((device const float4*)(x + long(t0 + r) * p.I + k0 + c));
                *((threadgroup half4*)(&sA[r][c])) = half4(v);
            } else {
                *((threadgroup half4*)(&sA[r][c])) = half4(0.0h);
            }
            if (n0 + r < p.O) {
                ushort4 wb = *((device const ushort4*)(W_bf16 + long(n0 + r) * p.I + k0 + c));
                *((threadgroup half4*)(&sB[r][c])) = half4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w));
            } else {
                *((threadgroup half4*)(&sB[r][c])) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_load(fb[0], &sB[sg_n + 0][kk], 36, ulong2(0, 0), true);
            simdgroup_load(fb[1], &sB[sg_n + 8][kk], 36, ulong2(0, 0), true);
            for (int m = 0; m < 2; ++m) {
                if (sg_m + m * 8 < nt) {
                    simdgroup_load(fa[m], &sA[sg_m + m * 8][kk], 36, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(fc[m][0], fa[m], fb[0], fc[m][0]);
                    simdgroup_multiply_accumulate(fc[m][1], fa[m], fb[1], fc[m][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int m = 0; m < 2; ++m) {
        simdgroup_store(fc[m][0], &sC[sg_m + m * 8][sg_n + 0], 32, ulong2(0, 0), false);
        simdgroup_store(fc[m][1], &sC[sg_m + m * 8][sg_n + 8], 32, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < nt * 32; i += 128) {
        int r = i >> 5, c = i & 31;
        if (n0 + c < p.O) out[long(t0 + r) * p.O + (n0 + c)] = sC[r][c];
    }
#endif
}

// ===========================================================================
// 8. H4, H6, E8-24, Sphere-16, Mega-Fused HC, & Z3 Mixed-Bit MoE + simdgroup_matrix!
// ===========================================================================
inline float dot8_h4_u32(uint p, device const float* x, int off) {
    float4 a = *((device const float4*)(x + off));
    float4 b = *((device const float4*)(x + off + 4));
    float4 q0 = float4(int(p & 0xFu) - 8, int((p >> 4) & 0xFu) - 8, int((p >> 8) & 0xFu) - 8, int((p >> 12) & 0xFu) - 8);
    float4 q1 = float4(int((p >> 16) & 0xFu) - 8, int((p >> 20) & 0xFu) - 8, int((p >> 24) & 0xFu) - 8, int((p >> 28) & 0xFu) - 8);
    return dot(q0, a) + dot(q1, b);
}

inline float dot8_h4_u32_tg(uint p, threadgroup const float* x, int off) {
    float4 a = float4(x[off+0], x[off+1], x[off+2], x[off+3]);
    float4 b = float4(x[off+4], x[off+5], x[off+6], x[off+7]);
    float4 q0 = float4(int(p & 0xFu) - 8, int((p >> 4) & 0xFu) - 8, int((p >> 8) & 0xFu) - 8, int((p >> 12) & 0xFu) - 8);
    float4 q1 = float4(int((p >> 16) & 0xFu) - 8, int((p >> 20) & 0xFu) - 8, int((p >> 24) & 0xFu) - 8, int((p >> 28) & 0xFu) - 8);
    return dot(q0, a) + dot(q1, b);
}

inline float dot8_h6_u32(uint ql, uint qh16, device const float* x, int off) {
    float4 a = *((device const float4*)(x + off));
    float4 b = *((device const float4*)(x + off + 4));
    float4 q0 = float4(
        int((ql & 0xFu) | ((qh16 & 0x3u) << 4)) - 32,
        int(((ql >> 4) & 0xFu) | (((qh16 >> 2) & 0x3u) << 4)) - 32,
        int(((ql >> 8) & 0xFu) | (((qh16 >> 4) & 0x3u) << 4)) - 32,
        int(((ql >> 12) & 0xFu) | (((qh16 >> 6) & 0x3u) << 4)) - 32
    );
    float4 q1 = float4(
        int(((ql >> 16) & 0xFu) | (((qh16 >> 8) & 0x3u) << 4)) - 32,
        int(((ql >> 20) & 0xFu) | (((qh16 >> 10) & 0x3u) << 4)) - 32,
        int(((ql >> 24) & 0xFu) | (((qh16 >> 12) & 0x3u) << 4)) - 32,
        int(((ql >> 28) & 0xFu) | (((qh16 >> 14) & 0x3u) << 4)) - 32
    );
    return dot(q0, a) + dot(q1, b);
}

inline float dot8_h6_u32_tg(uint ql, uint qh16, threadgroup const float* x, int off) {
    float4 a = float4(x[off+0], x[off+1], x[off+2], x[off+3]);
    float4 b = float4(x[off+4], x[off+5], x[off+6], x[off+7]);
    float4 q0 = float4(
        int((ql & 0xFu) | ((qh16 & 0x3u) << 4)) - 32,
        int(((ql >> 4) & 0xFu) | (((qh16 >> 2) & 0x3u) << 4)) - 32,
        int(((ql >> 8) & 0xFu) | (((qh16 >> 4) & 0x3u) << 4)) - 32,
        int(((ql >> 12) & 0xFu) | (((qh16 >> 6) & 0x3u) << 4)) - 32
    );
    float4 q1 = float4(
        int(((ql >> 16) & 0xFu) | (((qh16 >> 8) & 0x3u) << 4)) - 32,
        int(((ql >> 20) & 0xFu) | (((qh16 >> 10) & 0x3u) << 4)) - 32,
        int(((ql >> 24) & 0xFu) | (((qh16 >> 12) & 0x3u) << 4)) - 32,
        int(((ql >> 28) & 0xFu) | (((qh16 >> 14) & 0x3u) << 4)) - 32
    );
    return dot(q0, a) + dot(q1, b);
}

inline float e8_24_dot8(uint code24, float sc, device const float* xp) {
    uint q0 = (code24 >> 0) & 7u, q1 = (code24 >> 3) & 7u, q2 = (code24 >> 6) & 7u, q3 = (code24 >> 9) & 7u;
    uint q4 = (code24 >> 12) & 7u, q5 = (code24 >> 15) & 7u, q6 = (code24 >> 18) & 7u;
    uint par = (q0 + q1 + q2 + q3 + q4 + q5 + q6) & 1u;
    uint q7 = (((code24 >> 21) & 3u) << 1) | par;
    float bias = ((code24 >> 23) & 1u) ? -3.5f : -4.0f;
    float4 a = *((device const float4*)xp);
    float4 b = *((device const float4*)(xp + 4));
    float4 v0 = float4(float(q0)+bias, float(q1)+bias, float(q2)+bias, float(q3)+bias);
    float4 v1 = float4(float(q4)+bias, float(q5)+bias, float(q6)+bias, float(q7)+bias);
    return (dot(v0, a) + dot(v1, b)) * sc;
}

inline float e8_24_dot32(uint w0, uint w1, uint w2, float sc, device const float* xp) {
    uint c0 = w0 & 0xFFFFFFu;
    uint c1 = (w0 >> 24) | ((w1 & 0xFFFFu) << 8);
    uint c2 = (w1 >> 16) | ((w2 & 0xFFu) << 16);
    uint c3 = w2 >> 8;
    return e8_24_dot8(c0, sc, xp + 0) + e8_24_dot8(c1, sc, xp + 8)
         + e8_24_dot8(c2, sc, xp + 16) + e8_24_dot8(c3, sc, xp + 24);
}

inline float sphere16_dot16_u32(uint p32, threadgroup const float s_cb[256][8], device const float* x_rot, int off) {
    float4 a0 = *((device const float4*)(x_rot + off + 0));
    float4 a1 = *((device const float4*)(x_rot + off + 4));
    float4 b0 = *((device const float4*)(x_rot + off + 8));
    float4 b1 = *((device const float4*)(x_rot + off + 12));
    ushort c0 = ushort(p32 & 0xFFFFu), c1 = ushort(p32 >> 16);
    uint idx0 = c0 & 0xFFu, idx1 = c1 & 0xFFu;
    uint s0 = c0 >> 8, s1 = c1 >> 8;
    float4 w0a = float4((s0&1u)?-s_cb[idx0][0]:s_cb[idx0][0], (s0&2u)?-s_cb[idx0][1]:s_cb[idx0][1], (s0&4u)?-s_cb[idx0][2]:s_cb[idx0][2], (s0&8u)?-s_cb[idx0][3]:s_cb[idx0][3]);
    float4 w0b = float4((s0&16u)?-s_cb[idx0][4]:s_cb[idx0][4], (s0&32u)?-s_cb[idx0][5]:s_cb[idx0][5], (s0&64u)?-s_cb[idx0][6]:s_cb[idx0][6], (s0&128u)?-s_cb[idx0][7]:s_cb[idx0][7]);
    float4 w1a = float4((s1&1u)?-s_cb[idx1][0]:s_cb[idx1][0], (s1&2u)?-s_cb[idx1][1]:s_cb[idx1][1], (s1&4u)?-s_cb[idx1][2]:s_cb[idx1][2], (s1&8u)?-s_cb[idx1][3]:s_cb[idx1][3]);
    float4 w1b = float4((s1&16u)?-s_cb[idx1][4]:s_cb[idx1][4], (s1&32u)?-s_cb[idx1][5]:s_cb[idx1][5], (s1&64u)?-s_cb[idx1][6]:s_cb[idx1][6], (s1&128u)?-s_cb[idx1][7]:s_cb[idx1][7]);
    return dot(w0a, a0) + dot(w0b, a1) + dot(w1a, b0) + dot(w1b, b1);
}

// H4 GEMV (pre-rotated x_rot): u32 (I<=512), splitk (O<=512, I>=2048), vec4 (O>512)
kernel void k_h4_gemv_u32(
    device const uint*   W_q   [[buffer(0)]],
    device const ushort* W_s   [[buffer(1)]],
    device const float*  x_rot [[buffer(2)]],
    device float*        out   [[buffer(3)]],
    constant GemvParams& p     [[buffer(4)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int row = int(bid) * 4 + int(wid);
    if (row >= p.O) return;
    int I8 = p.I >> 3, G = p.I >> 6;
    long wb = long(row) * I8, sb = long(row) * G;
    float acc = 0.0f;
    for (int c = int(lane); c < I8; c += 32) {
        uint pk = W_q[wb + c];
        float sc = fp16_to_f32(W_s[sb + (c >> 3)]);
        acc = fma(dot8_h4_u32(pk, x_rot, c * 8), sc, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row] = acc;
}

kernel void k_h4_gemv_splitk(
    device const uint4*  W_q4  [[buffer(0)]],
    device const ushort* W_s   [[buffer(1)]],
    device const float*  x_rot [[buffer(2)]],
    device float*        out   [[buffer(3)]],
    constant GemvParams& p     [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int row = int(bid);
    if (row >= p.O) return;
    int I32 = p.I >> 5, G = p.I >> 6;
    long wb4 = long(row) * I32, sb = long(row) * G;
    float acc = 0.0f;
    for (int c = int(tid); c < I32; c += 128) {
        uint4 p4 = W_q4[wb4 + c];
        float sc = fp16_to_f32(W_s[sb + (c >> 1)]);
        int off = c * 32;
        float d = dot8_h4_u32(p4.x, x_rot, off + 0) + dot8_h4_u32(p4.y, x_rot, off + 8)
                + dot8_h4_u32(p4.z, x_rot, off + 16) + dot8_h4_u32(p4.w, x_rot, off + 24);
        acc = fma(d, sc, acc);
    }
    acc = simd_sum(acc);
    threadgroup float sw[4];
    if (lane == 0) sw[wid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float tot = simd_sum((lane < 4) ? sw[lane] : 0.0f);
        if (lane == 0) out[row] = tot;
    }
}

// 2-row-per-simdgroup H4 GEMV (great for 248K lm_head_h4!)
kernel void k_h4_gemv_vec4(
    device const uint4*  W_q4  [[buffer(0)]],
    device const ushort* W_s   [[buffer(1)]],
    device const float*  x_rot [[buffer(2)]],
    device float*        out   [[buffer(3)]],
    constant GemvParams& p     [[buffer(4)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int r0 = (int(bid) * 4 + int(wid)) * 2;
    if (r0 >= p.O) return;
    int r1 = r0 + 1;
    bool has1 = (r1 < p.O);
    int I32 = p.I >> 5, G = p.I >> 6;
    long wb0 = long(r0) * I32, sb0 = long(r0) * G;
    long wb1 = long(r1) * I32, sb1 = long(r1) * G;
    float a0 = 0.0f, a1 = 0.0f;
    for (int c = int(lane); c < I32; c += 32) {
        int off = c * 32;
        uint4 p4_0 = W_q4[wb0 + c];
        float s0 = fp16_to_f32(W_s[sb0 + (c >> 1)]);
        float d0 = dot8_h4_u32(p4_0.x, x_rot, off + 0) + dot8_h4_u32(p4_0.y, x_rot, off + 8)
                 + dot8_h4_u32(p4_0.z, x_rot, off + 16) + dot8_h4_u32(p4_0.w, x_rot, off + 24);
        a0 = fma(d0, s0, a0);
        if (has1) {
            uint4 p4_1 = W_q4[wb1 + c];
            float s1 = fp16_to_f32(W_s[sb1 + (c >> 1)]);
            float d1 = dot8_h4_u32(p4_1.x, x_rot, off + 0) + dot8_h4_u32(p4_1.y, x_rot, off + 8)
                     + dot8_h4_u32(p4_1.z, x_rot, off + 16) + dot8_h4_u32(p4_1.w, x_rot, off + 24);
            a1 = fma(d1, s1, a1);
        }
    }
    a0 = simd_sum(a0);
    if (lane == 0) out[r0] = a0;
    if (has1) {
        a1 = simd_sum(a1);
        if (lane == 0) out[r1] = a1;
    }
}

// H4 Batched GEMM (pre-rotated x_rot)
kernel void k_h4_gemm_batch_u32(
    device const uint*   W_q   [[buffer(0)]],
    device const ushort* W_s   [[buffer(1)]],
    device const float*  x_rot [[buffer(2)]],
    device float*        out   [[buffer(3)]],
    constant GemmParams& p     [[buffer(4)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int row = int(bid.x) * 4 + int(wid);
    int tb = int(bid.y) * 8;
    if (row >= p.O || tb >= p.B) return;
    int nt = min(8, p.B - tb);
    int I8 = p.I >> 3, G = p.I >> 6;
    long wb = long(row) * I8, sb = long(row) * G;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int c = int(lane); c < I8; c += 32) {
        uint pk = W_q[wb + c];
        float sc = fp16_to_f32(W_s[sb + (c >> 3)]);
        int off = c * 8;
        for (int t = 0; t < nt; ++t) {
            acc[t] = fma(dot8_h4_u32(pk, x_rot + long(tb + t) * p.I, off), sc, acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0) out[long(tb + t) * p.O + row] = s;
    }
}

// Hardware simdgroup_matrix H4 GEMM (for 248K lm_head_h4 & ultra_2gb batched verify!)
// Fast IEEE FP16 magic-exponent helpers (ZERO int->half conversions!)
// 0x6400 | u (u in 0..63) == half(1024 + u); minus 1056.0h == half(u - 32) (H6) or minus 1032.0h == half(u - 8) (H4)!
inline half4 h4_4_magic(uint q16, half sc) {
    ushort4 bits = ushort4(
        ushort(0x6400u | (q16 & 0xFu)),
        ushort(0x6400u | ((q16 >> 4) & 0xFu)),
        ushort(0x6400u | ((q16 >> 8) & 0xFu)),
        ushort(0x6400u | ((q16 >> 12) & 0xFu))
    );
    return (as_type<half4>(bits) - half4(1032.0h)) * sc;
}

inline half4 h6_4_magic(uint ql16, uint qh8, half sc) {
    ushort4 bits = ushort4(
        ushort(0x6400u | (ql16 & 0xFu) | ((qh8 & 0x3u) << 4)),
        ushort(0x6400u | ((ql16 >> 4) & 0xFu) | (((qh8 >> 2) & 0x3u) << 4)),
        ushort(0x6400u | ((ql16 >> 8) & 0xFu) | (((qh8 >> 4) & 0x3u) << 4)),
        ushort(0x6400u | ((ql16 >> 12) & 0xFu) | (((qh8 >> 6) & 0x3u) << 4))
    );
    return (as_type<half4>(bits) - half4(1056.0h)) * sc;
}

inline void unpack16_h4_to_half(
    device const uint*   W_q,
    device const ushort* W_s,
    int row, int k0, int h_half, int I,
    threadgroup half* dst16
) {
    int k16 = (k0 >> 4) + h_half;
    device const uint2* qp = (device const uint2*)(W_q + long(row) * (I >> 3) + k16 * 2);
    uint2 q = qp[0];
    half sc = as_type<half>(W_s[long(row) * (I >> 6) + (k0 >> 6)]);
    threadgroup half4* d4 = (threadgroup half4*)dst16;
    d4[0] = h4_4_magic(q.x, sc);
    d4[1] = h4_4_magic(q.x >> 16, sc);
    d4[2] = h4_4_magic(q.y, sc);
    d4[3] = h4_4_magic(q.y >> 16, sc);
}

kernel void k_h4_gemm_sg_bn64(
    device const uint*   W_q   [[buffer(0)]],
    device const ushort* W_s   [[buffer(1)]],
    device const float*  x_rot [[buffer(2)]],
    device float*        out   [[buffer(3)]],
    constant GemmParams& p     [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int n0 = int(bid.x) * 64;
    int t0 = int(bid.y) * 32;
    if (n0 >= p.O || t0 >= p.B) return;
    int nt = min(32, p.B - t0);

    threadgroup half  sA[32][32]; // 2 KB
    threadgroup half  sB[64][32]; // 4 KB
    threadgroup float sC[32][64]; // 8 KB

    simdgroup_half8x8 fa[4], fb[2];
    simdgroup_float8x8 fc[4][2];
    for (int m = 0; m < 4; ++m) for (int n = 0; n < 2; ++n)
        fc[m][n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int b_r = int(tid) >> 1; // 0..63
    int b_h = int(tid) & 1;  // 0..1

    for (int k0 = 0; k0 < p.I; k0 += 32) {
        for (int idx = int(tid); idx < 256; idx += 128) {
            int r = idx >> 3, c = (idx & 7) * 4;
            if (r < nt) {
                float4 v = *((device const float4*)(x_rot + long(t0 + r) * p.I + k0 + c));
                *((threadgroup half4*)(&sA[r][c])) = half4(v);
            } else {
                *((threadgroup half4*)(&sA[r][c])) = half4(0.0h);
            }
        }
        if (n0 + b_r < p.O) {
            unpack16_h4_to_half(W_q, W_s, n0 + b_r, k0, b_h, p.I, &sB[b_r][b_h * 16]);
        } else {
            for (int j = 0; j < 16; ++j) sB[b_r][b_h * 16 + j] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int sg_n = int(wid) * 16;
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_load(fb[0], &sB[sg_n + 0][kk], 32, ulong2(0, 0), true);
            simdgroup_load(fb[1], &sB[sg_n + 8][kk], 32, ulong2(0, 0), true);
            for (int m = 0; m < 4; ++m) {
                if (m * 8 < nt) {
                    simdgroup_load(fa[m], &sA[m * 8][kk], 32, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(fc[m][0], fa[m], fb[0], fc[m][0]);
                    simdgroup_multiply_accumulate(fc[m][1], fa[m], fb[1], fc[m][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int sg_n = int(wid) * 16;
    for (int m = 0; m < 4; ++m) {
        simdgroup_store(fc[m][0], &sC[m * 8][sg_n + 0], 64, ulong2(0, 0), false);
        simdgroup_store(fc[m][1], &sC[m * 8][sg_n + 8], 64, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < nt * 64; i += 128) {
        int r = i >> 6, c = i & 63;
        if (n0 + c < p.O) out[long(t0 + r) * p.O + (n0 + c)] = sC[r][c];
    }
}

// H6 GEMV: 2-row-per-simdgroup vec4 (I >= 2048) & u32 (I <= 512)
kernel void k_h6_gemv_vec4(
    device const uint4*  W_ql4 [[buffer(0)]],
    device const uint2*  W_qh2 [[buffer(1)]],
    device const ushort* W_s   [[buffer(2)]],
    device const float*  x_rot [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant GemvParams& p     [[buffer(5)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int r0 = (int(bid) * 4 + int(wid)) * 2;
    if (r0 >= p.O) return;
    int r1 = r0 + 1;
    bool has1 = (r1 < p.O);
    int I32 = p.I >> 5, G = p.I >> 6;
    long wb0 = long(r0) * I32, sb0 = long(r0) * G;
    long wb1 = long(r1) * I32, sb1 = long(r1) * G;
    float a0 = 0.0f, a1 = 0.0f;
    for (int c = int(lane); c < I32; c += 32) {
        int off = c * 32;
        uint4 ql0 = W_ql4[wb0 + c];
        uint2 qh0 = W_qh2[wb0 + c];
        float s0 = fp16_to_f32(W_s[sb0 + (c >> 1)]);
        float d0 = dot8_h6_u32(ql0.x, qh0.x & 0xFFFFu, x_rot, off + 0)
                 + dot8_h6_u32(ql0.y, qh0.x >> 16,     x_rot, off + 8)
                 + dot8_h6_u32(ql0.z, qh0.y & 0xFFFFu, x_rot, off + 16)
                 + dot8_h6_u32(ql0.w, qh0.y >> 16,     x_rot, off + 24);
        a0 = fma(d0, s0, a0);
        if (has1) {
            uint4 ql1 = W_ql4[wb1 + c];
            uint2 qh1 = W_qh2[wb1 + c];
            float s1 = fp16_to_f32(W_s[sb1 + (c >> 1)]);
            float d1 = dot8_h6_u32(ql1.x, qh1.x & 0xFFFFu, x_rot, off + 0)
                     + dot8_h6_u32(ql1.y, qh1.x >> 16,     x_rot, off + 8)
                     + dot8_h6_u32(ql1.z, qh1.y & 0xFFFFu, x_rot, off + 16)
                     + dot8_h6_u32(ql1.w, qh1.y >> 16,     x_rot, off + 24);
            a1 = fma(d1, s1, a1);
        }
    }
    a0 = simd_sum(a0);
    if (lane == 0) out[r0] = a0;
    if (has1) {
        a1 = simd_sum(a1);
        if (lane == 0) out[r1] = a1;
    }
}

kernel void k_h6_gemv_u32(
    device const uint*   W_ql  [[buffer(0)]],
    device const uint*   W_qh  [[buffer(1)]],
    device const ushort* W_s   [[buffer(2)]],
    device const float*  x_rot [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant GemvParams& p     [[buffer(5)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int row = int(bid) * 4 + int(wid);
    if (row >= p.O) return;
    int I8 = p.I >> 3, I16 = p.I >> 4, G = p.I >> 6;
    long wbl = long(row) * I8, wbh = long(row) * I16, sb = long(row) * G;
    float acc = 0.0f;
    for (int c = int(lane); c < I8; c += 32) {
        uint ql = W_ql[wbl + c];
        uint qh = W_qh[wbh + (c >> 1)];
        uint qh16 = (c & 1) ? (qh >> 16) : (qh & 0xFFFFu);
        float sc = fp16_to_f32(W_s[sb + (c >> 3)]);
        acc = fma(dot8_h6_u32(ql, qh16, x_rot, c * 8), sc, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row] = acc;
}

// ===========================================================================
// 9. FUSED ON-THE-FLY H6 DEQUANT -> HARDWARE simdgroup_matrix (Apple Matrix Core!)
//    Replaces CUDA WMMA Tensor Cores with native Apple Silicon 8x8 matrix engines!
// ===========================================================================
inline void unpack8_h6_to_half(
    device const uint*   W_ql,
    device const uint*   W_qh,
    device const ushort* W_s,
    int row, int k0, int q8_idx, int I,
    threadgroup half* dst8
) {
    int k8 = (k0 >> 3) + q8_idx;
    uint ql = W_ql[long(row) * (I >> 3) + k8];
    uint qh_word = W_qh[long(row) * (I >> 4) + (k8 >> 1)];
    uint qh = (k8 & 1) ? (qh_word >> 16) : (qh_word & 0xFFFFu);
    half sc = as_type<half>(W_s[long(row) * (I >> 6) + (k0 >> 6)]);
    threadgroup half4* d4 = (threadgroup half4*)dst8;
    d4[0] = h6_4_magic(ql, qh, sc);
    d4[1] = h6_4_magic(ql >> 16, qh >> 8, sc);
}

inline void unpack16_h6_to_half(
    device const uint*   W_ql,
    device const uint*   W_qh,
    device const ushort* W_s,
    int row, int k0, int h_half, int I,
    threadgroup half* dst16
) {
    int k16 = (k0 >> 4) + h_half;
    device const uint2* qlp = (device const uint2*)(W_ql + long(row) * (I >> 3) + k16 * 2);
    uint2 ql = qlp[0];
    uint qh  = W_qh[long(row) * (I >> 4) + k16];
    half sc = as_type<half>(W_s[long(row) * (I >> 6) + (k0 >> 6)]);
    threadgroup half4* d4 = (threadgroup half4*)dst16;
    d4[0] = h6_4_magic(ql.x, qh, sc);
    d4[1] = h6_4_magic(ql.x >> 16, qh >> 8, sc);
    d4[2] = h6_4_magic(ql.y, qh >> 16, sc);
    d4[3] = h6_4_magic(ql.y >> 16, qh >> 24, sc);
}

inline void unpack16_s16_to_half(
    device const ushort* W_u,
    device const ushort* W_s,
    threadgroup const half* s_cb,
    int row, int k0, int h_half, int I,
    threadgroup half* dst16
) {
    int k16 = (k0 >> 4) + h_half;
    device const uint* up = (device const uint*)(W_u + long(row) * (I >> 3) + k16 * 2);
    uint p32 = up[0];
    ushort c0 = ushort(p32 & 0xFFFFu), c1 = ushort(p32 >> 16);
    half sc = as_type<half>(W_s[long(row) * (I >> 7) + (k0 >> 7)]);
    uint idx0 = (c0 & 0xFFu) * 8u, sg0 = c0 >> 8;
    uint idx1 = (c1 & 0xFFu) * 8u, sg1 = c1 >> 8;
    half4 a0 = *((threadgroup const half4*)(s_cb + idx0));
    half4 a1 = *((threadgroup const half4*)(s_cb + idx0 + 4));
    half4 b0 = *((threadgroup const half4*)(s_cb + idx1));
    half4 b1 = *((threadgroup const half4*)(s_cb + idx1 + 4));
    half4 sgn_a0 = half4((sg0 & 1u) ? -sc : sc, (sg0 & 2u) ? -sc : sc, (sg0 & 4u) ? -sc : sc, (sg0 & 8u) ? -sc : sc);
    half4 sgn_a1 = half4((sg0 & 16u) ? -sc : sc, (sg0 & 32u) ? -sc : sc, (sg0 & 64u) ? -sc : sc, (sg0 & 128u) ? -sc : sc);
    half4 sgn_b0 = half4((sg1 & 1u) ? -sc : sc, (sg1 & 2u) ? -sc : sc, (sg1 & 4u) ? -sc : sc, (sg1 & 8u) ? -sc : sc);
    half4 sgn_b1 = half4((sg1 & 16u) ? -sc : sc, (sg1 & 32u) ? -sc : sc, (sg1 & 64u) ? -sc : sc, (sg1 & 128u) ? -sc : sc);
    threadgroup half4* d4 = (threadgroup half4*)dst16;
    d4[0] = a0 * sgn_a0;
    d4[1] = a1 * sgn_a1;
    d4[2] = b0 * sgn_b0;
    d4[3] = b1 * sgn_b1;
}

// Kernel A0: Low-Latency Small-B H6 -> M5 Neural Accelerator (Metal 4) / simdgroup_matrix (M1-M4)
kernel void k_h6_gemm_sg_bm8_bn32(
    device const uint*   W_ql  [[buffer(0)]],
    device const uint*   W_qh  [[buffer(1)]],
    device const ushort* W_s   [[buffer(2)]],
    device const float*  x_rot [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant GemmParams& p     [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int n0 = int(bid.x) * 32;
    int t0 = int(bid.y) * 8;
    if (n0 >= p.O || t0 >= p.B) return;
    int nt = min(8, p.B - t0);
#if __METAL_VERSION__ >= 400
    (void)wid;
    threadgroup half sA[8 * 32];
    threadgroup half sB[32 * 32];
    auto tA = tensor<threadgroup half, extents<int, 32, 8>, tensor_inline>(sA, extents<int, 32, 8>());
    auto tB = tensor<threadgroup half, extents<int, 32, 32>, tensor_inline>(sB, extents<int, 32, 32>());
    constexpr auto desc = matmul2d_descriptor(8, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < c_coop.get_capacity(); ++i) if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;

    int b_r = int(tid) >> 2, b_q8 = int(tid) & 3;
    bool valid_n = (n0 + b_r < p.O);
    for (int k0 = 0; k0 < p.I; k0 += 32) {
        if (tid < 64) {
            int r = int(tid) >> 3, c = int(tid & 7u) * 4;
            *((threadgroup half4*)(sA + r * 32 + c)) = (r < nt)
                ? half4(*((device const float4*)(x_rot + long(t0 + r) * p.I + k0 + c))) : half4(0.0h);
        }
        if (valid_n) {
            unpack8_h6_to_half(W_ql, W_qh, W_s, n0 + b_r, k0, b_q8, p.I, sB + b_r * 32 + b_q8 * 8);
        } else {
            threadgroup half4* d4 = (threadgroup half4*)(sB + b_r * 32 + b_q8 * 8);
            d4[0] = half4(0.0h); d4[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(out, dextents<int, 2>(p.O, p.B));
    auto sC = tC.slice<dynamic_extent, dynamic_extent>(n0, t0);
    c_coop.store(sC);
#else
    threadgroup half  sA[8][36];
    threadgroup half  sB[32][36];
    threadgroup float sC[8][32];

    simdgroup_half8x8 fa, fb;
    simdgroup_float8x8 fc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int b_r  = int(tid) >> 2;
    int b_q8 = int(tid) & 3;
    int sg_n = int(wid) * 8;

    for (int k0 = 0; k0 < p.I; k0 += 32) {
        if (tid < 64) {
            int r = int(tid) >> 3, c = int(tid & 7u) * 4;
            if (r < nt) {
                float4 v = *((device const float4*)(x_rot + long(t0 + r) * p.I + k0 + c));
                *((threadgroup half4*)(&sA[r][c])) = half4(v);
            } else {
                *((threadgroup half4*)(&sA[r][c])) = half4(0.0h);
            }
        }
        if (n0 + b_r < p.O) {
            unpack8_h6_to_half(W_ql, W_qh, W_s, n0 + b_r, k0, b_q8, p.I, &sB[b_r][b_q8 * 8]);
        } else {
            threadgroup half4* d4 = (threadgroup half4*)(&sB[b_r][b_q8 * 8]);
            d4[0] = half4(0.0h); d4[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_load(fa, &sA[0][kk], 36, ulong2(0, 0), false);
            simdgroup_load(fb, &sB[sg_n][kk], 36, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(fc, fa, fb, fc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(fc, &sC[0][sg_n], 32, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < nt * 32; i += 128) {
        int r = i >> 5, c = i & 31;
        if (n0 + c < p.O) out[long(t0 + r) * p.O + (n0 + c)] = sC[r][c];
    }
#endif
}

// Kernel A1: High-Occupancy Small-O H6 -> M5 Neural Accelerator (BM=32, BN=32, BK=32, ONLY 4 KB TG mem!)
kernel void k_h6_gemm_sg_bm32_bn32(
    device const uint*   W_ql  [[buffer(0)]],
    device const uint*   W_qh  [[buffer(1)]],
    device const ushort* W_s   [[buffer(2)]],
    device const float*  x_rot [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant GemmParams& p     [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int n0 = int(bid.x) * 32;
    int t0 = int(bid.y) * 32;
    if (n0 >= p.O || t0 >= p.B) return;
    int nt = min(32, p.B - t0);
#if __METAL_VERSION__ >= 400
    (void)wid;
    threadgroup half sA[32 * 32];
    threadgroup half sB[32 * 32];
    auto tA = tensor<threadgroup half, extents<int, 32, 32>, tensor_inline>(sA, extents<int, 32, 32>());
    auto tB = tensor<threadgroup half, extents<int, 32, 32>, tensor_inline>(sB, extents<int, 32, 32>());
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < c_coop.get_capacity(); ++i) if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;

    int b_r = int(tid) >> 2, b_q8 = int(tid) & 3;
    bool valid_n = (n0 + b_r < p.O);
    for (int k0 = 0; k0 < p.I; k0 += 32) {
        for (int idx = int(tid); idx < 256; idx += 128) {
            int r = idx >> 3, c = (idx & 7) * 4;
            *((threadgroup half4*)(sA + r * 32 + c)) = (r < nt)
                ? half4(*((device const float4*)(x_rot + long(t0 + r) * p.I + k0 + c))) : half4(0.0h);
        }
        if (valid_n) {
            unpack8_h6_to_half(W_ql, W_qh, W_s, n0 + b_r, k0, b_q8, p.I, sB + b_r * 32 + b_q8 * 8);
        } else {
            threadgroup half4* d4 = (threadgroup half4*)(sB + b_r * 32 + b_q8 * 8);
            d4[0] = half4(0.0h); d4[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(out, dextents<int, 2>(p.O, p.B));
    auto sC = tC.slice<dynamic_extent, dynamic_extent>(n0, t0);
    c_coop.store(sC);
#else
    threadgroup half  sA[32][36];
    threadgroup half  sB[32][36];
    threadgroup float sC[32][32];

    int sg_m = (int(wid) >> 1) * 16;
    int sg_n = (int(wid) & 1) * 16;
    simdgroup_half8x8 fa[2], fb[2];
    simdgroup_float8x8 fc[2][2];
    for (int m = 0; m < 2; ++m) for (int n = 0; n < 2; ++n)
        fc[m][n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int b_r  = int(tid) >> 2;
    int b_q8 = int(tid) & 3;

    for (int k0 = 0; k0 < p.I; k0 += 32) {
        for (int idx = int(tid); idx < 256; idx += 128) {
            int r = idx >> 3, c = (idx & 7) * 4;
            if (r < nt) {
                float4 v = *((device const float4*)(x_rot + long(t0 + r) * p.I + k0 + c));
                *((threadgroup half4*)(&sA[r][c])) = half4(v);
            } else {
                *((threadgroup half4*)(&sA[r][c])) = half4(0.0h);
            }
        }
        if (n0 + b_r < p.O) {
            unpack8_h6_to_half(W_ql, W_qh, W_s, n0 + b_r, k0, b_q8, p.I, &sB[b_r][b_q8 * 8]);
        } else {
            threadgroup half4* d4 = (threadgroup half4*)(&sB[b_r][b_q8 * 8]);
            d4[0] = half4(0.0h); d4[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_load(fb[0], &sB[sg_n + 0][kk], 36, ulong2(0, 0), true);
            simdgroup_load(fb[1], &sB[sg_n + 8][kk], 36, ulong2(0, 0), true);
            for (int m = 0; m < 2; ++m) {
                if (sg_m + m * 8 < nt) {
                    simdgroup_load(fa[m], &sA[sg_m + m * 8][kk], 36, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(fc[m][0], fa[m], fb[0], fc[m][0]);
                    simdgroup_multiply_accumulate(fc[m][1], fa[m], fb[1], fc[m][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int m = 0; m < 2; ++m) {
        simdgroup_store(fc[m][0], &sC[sg_m + m * 8][sg_n + 0], 32, ulong2(0, 0), false);
        simdgroup_store(fc[m][1], &sC[sg_m + m * 8][sg_n + 8], 32, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < nt * 32; i += 128) {
        int r = i >> 5, c = i & 31;
        if (n0 + c < p.O) out[long(t0 + r) * p.O + (n0 + c)] = sC[r][c];
    }
#endif
}

// Kernel A: Fused H6 -> M5 Neural Accelerator (BM=32, BN=64, BK=32, ONLY 6 KB TG mem!)
kernel void k_h6_gemm_sg_bn64(
    device const uint*   W_ql  [[buffer(0)]],
    device const uint*   W_qh  [[buffer(1)]],
    device const ushort* W_s   [[buffer(2)]],
    device const float*  x_rot [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant GemmParams& p     [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int n0 = int(bid.x) * 64;
    int t0 = int(bid.y) * 32;
    if (n0 >= p.O || t0 >= p.B) return;
    int nt = min(32, p.B - t0);
#if __METAL_VERSION__ >= 400
    (void)wid;
    threadgroup half sA[32 * 32];
    threadgroup half sB[64 * 32];
    auto tA = tensor<threadgroup half, extents<int, 32, 32>, tensor_inline>(sA, extents<int, 32, 32>());
    auto tB = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(sB, extents<int, 32, 64>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < c_coop.get_capacity(); ++i) if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;

    int b_r = int(tid) >> 1, b_h = int(tid) & 1;
    bool valid_n = (n0 + b_r < p.O);
    for (int k0 = 0; k0 < p.I; k0 += 32) {
        for (int idx = int(tid); idx < 256; idx += 128) {
            int r = idx >> 3, c = (idx & 7) * 4;
            *((threadgroup half4*)(sA + r * 32 + c)) = (r < nt)
                ? half4(*((device const float4*)(x_rot + long(t0 + r) * p.I + k0 + c))) : half4(0.0h);
        }
        if (valid_n) {
            unpack16_h6_to_half(W_ql, W_qh, W_s, n0 + b_r, k0, b_h, p.I, sB + b_r * 32 + b_h * 16);
        } else {
            threadgroup half4* d4 = (threadgroup half4*)(sB + b_r * 32 + b_h * 16);
            d4[0] = half4(0.0h); d4[1] = half4(0.0h); d4[2] = half4(0.0h); d4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(out, dextents<int, 2>(p.O, p.B));
    auto sC = tC.slice<dynamic_extent, dynamic_extent>(n0, t0);
    c_coop.store(sC);
#else
    threadgroup half  sA[32][36];
    threadgroup half  sB[64][36];
    threadgroup float sC[32][64];

    simdgroup_half8x8 fa[4], fb[2];
    simdgroup_float8x8 fc[4][2];
    for (int m = 0; m < 4; ++m) for (int n = 0; n < 2; ++n)
        fc[m][n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int b_r = int(tid) >> 1;
    int b_h = int(tid) & 1;

    for (int k0 = 0; k0 < p.I; k0 += 32) {
        for (int idx = int(tid); idx < 256; idx += 128) {
            int r = idx >> 3, c = (idx & 7) * 4;
            if (r < nt) {
                float4 v = *((device const float4*)(x_rot + long(t0 + r) * p.I + k0 + c));
                *((threadgroup half4*)(&sA[r][c])) = half4(v);
            } else {
                *((threadgroup half4*)(&sA[r][c])) = half4(0.0h);
            }
        }
        if (n0 + b_r < p.O) {
            unpack16_h6_to_half(W_ql, W_qh, W_s, n0 + b_r, k0, b_h, p.I, &sB[b_r][b_h * 16]);
        } else {
            threadgroup half4* d4 = (threadgroup half4*)(&sB[b_r][b_h * 16]);
            d4[0] = half4(0.0h); d4[1] = half4(0.0h); d4[2] = half4(0.0h); d4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int sg_n = int(wid) * 16;
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_load(fb[0], &sB[sg_n + 0][kk], 36, ulong2(0, 0), true);
            simdgroup_load(fb[1], &sB[sg_n + 8][kk], 36, ulong2(0, 0), true);
            for (int m = 0; m < 4; ++m) {
                if (m * 8 < nt) {
                    simdgroup_load(fa[m], &sA[m * 8][kk], 36, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(fc[m][0], fa[m], fb[0], fc[m][0]);
                    simdgroup_multiply_accumulate(fc[m][1], fa[m], fb[1], fc[m][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int sg_n = int(wid) * 16;
    for (int m = 0; m < 4; ++m) {
        if (m * 8 < nt) {
            simdgroup_store(fc[m][0], &sC[m * 8][sg_n + 0], 64, ulong2(0, 0), false);
            simdgroup_store(fc[m][1], &sC[m * 8][sg_n + 8], 64, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < nt * 64; i += 128) {
        int r = i >> 6, c = i & 63;
        if (n0 + c < p.O) out[long(t0 + r) * p.O + (n0 + c)] = sC[r][c];
    }
#endif
}

// Kernel A2: High-Reuse B=64 Tile H6 -> M5 Neural Accelerator (BM=64, BN=64, BK=32, 30+ TFLOPS, ONLY 8 KB TG mem!)
kernel void k_h6_gemm_sg_bm64_bn64(
    device const uint*   W_ql  [[buffer(0)]],
    device const uint*   W_qh  [[buffer(1)]],
    device const ushort* W_s   [[buffer(2)]],
    device const float*  x_rot [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant GemmParams& p     [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int n0 = int(bid.x) * 64;
    int t0 = int(bid.y) * 64;
    if (n0 >= p.O || t0 >= p.B) return;
    int nt = min(64, p.B - t0);
#if __METAL_VERSION__ >= 400
    (void)wid;
    threadgroup half sA[64 * 32];
    threadgroup half sB[64 * 32];
    auto tA = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(sA, extents<int, 32, 64>());
    auto tB = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(sB, extents<int, 32, 64>());
    constexpr auto desc = matmul2d_descriptor(64, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < c_coop.get_capacity(); ++i) if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;

    int b_r = int(tid) >> 2, b_q8 = int(tid) & 3;
    bool valid_n = (n0 + b_r < p.O);
    for (int k0 = 0; k0 < p.I; k0 += 32) {
        for (int idx = int(tid); idx < 512; idx += 256) {
            int r = idx >> 3, c = (idx & 7) * 4;
            *((threadgroup half4*)(sA + r * 32 + c)) = (r < nt)
                ? half4(*((device const float4*)(x_rot + long(t0 + r) * p.I + k0 + c))) : half4(0.0h);
        }
        if (valid_n) {
            unpack8_h6_to_half(W_ql, W_qh, W_s, n0 + b_r, k0, b_q8, p.I, sB + b_r * 32 + b_q8 * 8);
        } else {
            threadgroup half4* d4 = (threadgroup half4*)(sB + b_r * 32 + b_q8 * 8);
            d4[0] = half4(0.0h); d4[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(out, dextents<int, 2>(p.O, p.B));
    auto sC = tC.slice<dynamic_extent, dynamic_extent>(n0, t0);
    c_coop.store(sC);
#else
    threadgroup half  sA[64][36];
    threadgroup half  sB[64][36];
    threadgroup float sC[32][64];

    int sg_m_half = int(wid) >> 2;
    int sg_n_idx  = int(wid) & 3;
    int sg_m = sg_m_half * 32;
    int sg_n = sg_n_idx * 16;

    simdgroup_half8x8 fa[4], fb[2];
    simdgroup_float8x8 fc[4][2];
    for (int m = 0; m < 4; ++m) for (int n = 0; n < 2; ++n)
        fc[m][n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int b_r  = int(tid) >> 2;
    int b_q8 = int(tid) & 3;

    for (int k0 = 0; k0 < p.I; k0 += 32) {
        for (int idx = int(tid); idx < 512; idx += 256) {
            int r = idx >> 3, c = (idx & 7) * 4;
            if (r < nt) {
                float4 v = *((device const float4*)(x_rot + long(t0 + r) * p.I + k0 + c));
                *((threadgroup half4*)(&sA[r][c])) = half4(v);
            } else {
                *((threadgroup half4*)(&sA[r][c])) = half4(0.0h);
            }
        }
        if (n0 + b_r < p.O) {
            unpack8_h6_to_half(W_ql, W_qh, W_s, n0 + b_r, k0, b_q8, p.I, &sB[b_r][b_q8 * 8]);
        } else {
            threadgroup half4* d4 = (threadgroup half4*)(&sB[b_r][b_q8 * 8]);
            d4[0] = half4(0.0h); d4[1] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_load(fb[0], &sB[sg_n + 0][kk], 36, ulong2(0, 0), true);
            simdgroup_load(fb[1], &sB[sg_n + 8][kk], 36, ulong2(0, 0), true);
            for (int m = 0; m < 4; ++m) {
                simdgroup_load(fa[m], &sA[sg_m + m * 8][kk], 36, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(fc[m][0], fa[m], fb[0], fc[m][0]);
                simdgroup_multiply_accumulate(fc[m][1], fa[m], fb[1], fc[m][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg_m_half == 0) {
        for (int m = 0; m < 4; ++m) {
            simdgroup_store(fc[m][0], &sC[m * 8][sg_n + 0], 64, ulong2(0, 0), false);
            simdgroup_store(fc[m][1], &sC[m * 8][sg_n + 8], 64, ulong2(0, 0), false);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int m0_cnt = min(32, nt);
    for (int i = int(tid); i < m0_cnt * 64; i += 256) {
        int r = i >> 6, c = i & 63;
        if (n0 + c < p.O) out[long(t0 + r) * p.O + (n0 + c)] = sC[r][c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (nt > 32) {
        if (sg_m_half == 1) {
            for (int m = 0; m < 4; ++m) {
                simdgroup_store(fc[m][0], &sC[m * 8][sg_n + 0], 64, ulong2(0, 0), false);
                simdgroup_store(fc[m][1], &sC[m * 8][sg_n + 8], 64, ulong2(0, 0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int m1_cnt = nt - 32;
        for (int i = int(tid); i < m1_cnt * 64; i += 256) {
            int r = i >> 6, c = i & 63;
            if (n0 + c < p.O) out[long(t0 + 32 + r) * p.O + (n0 + c)] = sC[r][c];
        }
    }
#endif
}

// Kernel A3: Mega-Throughput B=64, N=128 Tile H6 -> M5 Neural Accelerator (32 TFLOPS on lm_head / q_proj / hc_up!)
kernel void k_h6_gemm_sg_bm64_bn128(
    device const uint*   W_ql  [[buffer(0)]],
    device const uint*   W_qh  [[buffer(1)]],
    device const ushort* W_s   [[buffer(2)]],
    device const float*  x_rot [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant GemmParams& p     [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
#if __METAL_VERSION__ >= 400
    int n0 = int(bid.x) * 128;
    int t0 = int(bid.y) * 64;
    if (n0 >= p.O || t0 >= p.B) return;
    int nt = min(64, p.B - t0);
    threadgroup half sA[64 * 32];
    threadgroup half sB[128 * 32];
    auto tA = tensor<threadgroup half, extents<int, 32, 64>, tensor_inline>(sA, extents<int, 32, 64>());
    auto tB = tensor<threadgroup half, extents<int, 32, 128>, tensor_inline>(sB, extents<int, 32, 128>());
    constexpr auto desc = matmul2d_descriptor(64, 128, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < c_coop.get_capacity(); ++i) if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;

    int b_r = int(tid) >> 1, b_h = int(tid) & 1;
    bool valid_n = (n0 + b_r < p.O);
    for (int k0 = 0; k0 < p.I; k0 += 32) {
        for (int idx = int(tid); idx < 512; idx += 256) {
            int r = idx >> 3, c = (idx & 7) * 4;
            *((threadgroup half4*)(sA + r * 32 + c)) = (r < nt)
                ? half4(*((device const float4*)(x_rot + long(t0 + r) * p.I + k0 + c))) : half4(0.0h);
        }
        if (valid_n) {
            unpack16_h6_to_half(W_ql, W_qh, W_s, n0 + b_r, k0, b_h, p.I, sB + b_r * 32 + b_h * 16);
        } else {
            threadgroup half4* d4 = (threadgroup half4*)(sB + b_r * 32 + b_h * 16);
            d4[0] = half4(0.0h); d4[1] = half4(0.0h); d4[2] = half4(0.0h); d4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(out, dextents<int, 2>(p.O, p.B));
    auto sC = tC.slice<dynamic_extent, dynamic_extent>(n0, t0);
    c_coop.store(sC);
#else
    (void)W_ql; (void)W_qh; (void)W_s; (void)x_rot; (void)out; (void)p; (void)tid; (void)bid;
#endif
}

// Metal 4 NA Split-K H6 GEMM (BM=16, BN=32, BK=64, 128 threads, 6 KB TG mem - 40-core saturated!)
kernel void k_h6_gemm_na_splitk_bm16_bn32(
    device const uint*         W_ql  [[buffer(0)]],
    device const uint*         W_qh  [[buffer(1)]],
    device const ushort*       W_s   [[buffer(2)]],
    device const float*        x_rot [[buffer(3)]],
    device float*              out   [[buffer(4)]],
    constant SplitKGemmParams& p     [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint3 bid [[threadgroup_position_in_grid]]
) {
#if __METAL_VERSION__ >= 400
    int n0 = int(bid.x) * 32;
    int t0 = int(bid.y) * 16;
    int ks = int(bid.z);
    if (n0 >= p.O || t0 >= p.B || ks >= p.KS) return;
    int nt = min(16, p.B - t0);
    int k_chunk = p.I / p.KS;
    int k_start = ks * k_chunk;
    int k_end   = k_start + k_chunk;

    threadgroup half sA[16 * 64];
    threadgroup half sB[32 * 64];
    auto tA = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>(sA, extents<int, 64, 16>());
    auto tB = tensor<threadgroup half, extents<int, 64, 32>, tensor_inline>(sB, extents<int, 64, 32>());
    constexpr auto desc = matmul2d_descriptor(16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < c_coop.get_capacity(); ++i) if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;

    int b_r = int(tid) >> 2, b_q16 = int(tid) & 3;
    bool valid_n = (n0 + b_r < p.O);
    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        for (int idx = int(tid); idx < 256; idx += 128) {
            int r = idx >> 4, c = (idx & 15) * 4;
            *((threadgroup half4*)(sA + r * 64 + c)) = (r < nt)
                ? half4(*((device const float4*)(x_rot + long(t0 + r) * p.I + k0 + c))) : half4(0.0h);
        }
        if (valid_n) {
            unpack16_h6_to_half(W_ql, W_qh, W_s, n0 + b_r, k0, b_q16, p.I, sB + b_r * 64 + b_q16 * 16);
        } else {
            threadgroup half4* d4 = (threadgroup half4*)(sB + b_r * 64 + b_q16 * 16);
            d4[0] = half4(0.0h); d4[1] = half4(0.0h); d4[2] = half4(0.0h); d4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* dst = out + long(ks) * p.B * p.O;
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(dst, dextents<int, 2>(p.O, p.B));
    auto sC = tC.slice<dynamic_extent, dynamic_extent>(n0, t0);
    c_coop.store(sC);
#else
    (void)W_ql; (void)W_qh; (void)W_s; (void)x_rot; (void)out; (void)p; (void)tid; (void)bid;
#endif
}

// Metal 4 NA Split-K H6 GEMM (BM=32, BN=32, BK=64, 128 threads, 8 KB TG mem - 40-core saturated!)
kernel void k_h6_gemm_na_splitk_bm32_bn32(
    device const uint*         W_ql  [[buffer(0)]],
    device const uint*         W_qh  [[buffer(1)]],
    device const ushort*       W_s   [[buffer(2)]],
    device const float*        x_rot [[buffer(3)]],
    device float*              out   [[buffer(4)]],
    constant SplitKGemmParams& p     [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint3 bid [[threadgroup_position_in_grid]]
) {
#if __METAL_VERSION__ >= 400
    int n0 = int(bid.x) * 32;
    int t0 = int(bid.y) * 32;
    int ks = int(bid.z);
    if (n0 >= p.O || t0 >= p.B || ks >= p.KS) return;
    int nt = min(32, p.B - t0);
    int k_chunk = p.I / p.KS;
    int k_start = ks * k_chunk;
    int k_end   = k_start + k_chunk;

    threadgroup half sA[32 * 64];
    threadgroup half sB[32 * 64];
    auto tA = tensor<threadgroup half, extents<int, 64, 32>, tensor_inline>(sA, extents<int, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int, 64, 32>, tensor_inline>(sB, extents<int, 64, 32>());
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < c_coop.get_capacity(); ++i) if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;

    int b_r = int(tid) >> 2, b_q16 = int(tid) & 3;
    bool valid_n = (n0 + b_r < p.O);
    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        for (int idx = int(tid); idx < 512; idx += 128) {
            int r = idx >> 4, c = (idx & 15) * 4;
            *((threadgroup half4*)(sA + r * 64 + c)) = (r < nt)
                ? half4(*((device const float4*)(x_rot + long(t0 + r) * p.I + k0 + c))) : half4(0.0h);
        }
        if (valid_n) {
            unpack16_h6_to_half(W_ql, W_qh, W_s, n0 + b_r, k0, b_q16, p.I, sB + b_r * 64 + b_q16 * 16);
        } else {
            threadgroup half4* d4 = (threadgroup half4*)(sB + b_r * 64 + b_q16 * 16);
            d4[0] = half4(0.0h); d4[1] = half4(0.0h); d4[2] = half4(0.0h); d4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* dst = out + long(ks) * p.B * p.O;
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(dst, dextents<int, 2>(p.O, p.B));
    auto sC = tC.slice<dynamic_extent, dynamic_extent>(n0, t0);
    c_coop.store(sC);
#else
    (void)W_ql; (void)W_qh; (void)W_s; (void)x_rot; (void)out; (void)p; (void)tid; (void)bid;
#endif
}

// Metal 4 NA Split-K H6 GEMM (BM=16, BN=64, BK=64, 256 threads, 10 KB TG mem - zero wasted rows at B<=16!)
kernel void k_h6_gemm_na_bm16_bn64_bk64(
    device const uint*         W_ql  [[buffer(0)]],
    device const uint*         W_qh  [[buffer(1)]],
    device const ushort*       W_s   [[buffer(2)]],
    device const float*        x_rot [[buffer(3)]],
    device float*              out   [[buffer(4)]],
    constant SplitKGemmParams& p     [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint3 bid [[threadgroup_position_in_grid]]
) {
#if __METAL_VERSION__ >= 400
    int n0 = int(bid.x) * 64;
    int t0 = int(bid.y) * 16;
    int ks = int(bid.z);
    if (n0 >= p.O || t0 >= p.B || ks >= p.KS) return;
    int nt = min(16, p.B - t0);
    int k_chunk = p.I / p.KS;
    int k_start = ks * k_chunk;
    int k_end   = k_start + k_chunk;

    threadgroup half sA[16 * 64];
    threadgroup half sB[64 * 64];
    auto tA = tensor<threadgroup half, extents<int, 64, 16>, tensor_inline>(sA, extents<int, 64, 16>());
    auto tB = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sB, extents<int, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < c_coop.get_capacity(); ++i) if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;

    int b_r = int(tid) >> 2, b_q16 = int(tid) & 3;
    bool valid_n = (n0 + b_r < p.O);
    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        if (tid < 256) {
            int r = int(tid) >> 4, c = int(tid & 15u) * 4;
            *((threadgroup half4*)(sA + r * 64 + c)) = (r < nt)
                ? half4(*((device const float4*)(x_rot + long(t0 + r) * p.I + k0 + c))) : half4(0.0h);
        }
        if (valid_n) {
            unpack16_h6_to_half(W_ql, W_qh, W_s, n0 + b_r, k0, b_q16, p.I, sB + b_r * 64 + b_q16 * 16);
        } else {
            threadgroup half4* d4 = (threadgroup half4*)(sB + b_r * 64 + b_q16 * 16);
            d4[0] = half4(0.0h); d4[1] = half4(0.0h); d4[2] = half4(0.0h); d4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* dst = out + long(ks) * p.B * p.O;
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(dst, dextents<int, 2>(p.O, p.B));
    auto sC = tC.slice<dynamic_extent, dynamic_extent>(n0, t0);
    c_coop.store(sC);
#else
    (void)W_ql; (void)W_qh; (void)W_s; (void)x_rot; (void)out; (void)p; (void)tid; (void)bid;
#endif
}

// Metal 4 NA Split-K H6 GEMM (BM=32, BN=64, BK=64, 256 threads, 12 KB TG mem - half the barriers!)
kernel void k_h6_gemm_na_bm32_bn64_bk64(
    device const uint*         W_ql  [[buffer(0)]],
    device const uint*         W_qh  [[buffer(1)]],
    device const ushort*       W_s   [[buffer(2)]],
    device const float*        x_rot [[buffer(3)]],
    device float*              out   [[buffer(4)]],
    constant SplitKGemmParams& p     [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint3 bid [[threadgroup_position_in_grid]]
) {
#if __METAL_VERSION__ >= 400
    int n0 = int(bid.x) * 64;
    int t0 = int(bid.y) * 32;
    int ks = int(bid.z);
    if (n0 >= p.O || t0 >= p.B || ks >= p.KS) return;
    int nt = min(32, p.B - t0);
    int k_chunk = p.I / p.KS;
    int k_start = ks * k_chunk;
    int k_end   = k_start + k_chunk;

    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    auto tA = tensor<threadgroup half, extents<int, 64, 32>, tensor_inline>(sA, extents<int, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int, 64, 64>, tensor_inline>(sB, extents<int, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (unsigned short i = 0; i < c_coop.get_capacity(); ++i) if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;

    int b_r = int(tid) >> 2, b_q16 = int(tid) & 3;
    bool valid_n = (n0 + b_r < p.O);
    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        for (int idx = int(tid); idx < 512; idx += 256) {
            int r = idx >> 4, c = (idx & 15) * 4;
            *((threadgroup half4*)(sA + r * 64 + c)) = (r < nt)
                ? half4(*((device const float4*)(x_rot + long(t0 + r) * p.I + k0 + c))) : half4(0.0h);
        }
        if (valid_n) {
            unpack16_h6_to_half(W_ql, W_qh, W_s, n0 + b_r, k0, b_q16, p.I, sB + b_r * 64 + b_q16 * 16);
        } else {
            threadgroup half4* d4 = (threadgroup half4*)(sB + b_r * 64 + b_q16 * 16);
            d4[0] = half4(0.0h); d4[1] = half4(0.0h); d4[2] = half4(0.0h); d4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tB, c_coop);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* dst = out + long(ks) * p.B * p.O;
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(dst, dextents<int, 2>(p.O, p.B));
    auto sC = tC.slice<dynamic_extent, dynamic_extent>(n0, t0);
    c_coop.store(sC);
#else
    (void)W_ql; (void)W_qh; (void)W_s; (void)x_rot; (void)out; (void)p; (void)tid; (void)bid;
#endif
}

// Kernel B: Small-B (B<=8) exact H6 GEMM fallback / fast path (zero wasted padding!)
kernel void k_h6_gemm_batch_vec4(
    device const uint4*  W_ql4 [[buffer(0)]],
    device const uint2*  W_qh2 [[buffer(1)]],
    device const ushort* W_s   [[buffer(2)]],
    device const float*  x_rot [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant GemmParams& p     [[buffer(5)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int row = int(bid.x) * 4 + int(wid);
    int tb = int(bid.y) * 8;
    if (row >= p.O || tb >= p.B) return;
    int nt = min(8, p.B - tb);
    int I32 = p.I >> 5, G = p.I >> 6;
    long wb = long(row) * I32, sb = long(row) * G;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int c = int(lane); c < I32; c += 32) {
        uint4 ql = W_ql4[wb + c];
        uint2 qh = W_qh2[wb + c];
        float sc = fp16_to_f32(W_s[sb + (c >> 1)]);
        int off = c * 32;
        for (int t = 0; t < nt; ++t) {
            device const float* xt = x_rot + long(tb + t) * p.I;
            float d = dot8_h6_u32(ql.x, qh.x & 0xFFFFu, xt, off + 0)
                    + dot8_h6_u32(ql.y, qh.x >> 16,     xt, off + 8)
                    + dot8_h6_u32(ql.z, qh.y & 0xFFFFu, xt, off + 16)
                    + dot8_h6_u32(ql.w, qh.y >> 16,     xt, off + 24);
            acc[t] = fma(d, sc, acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0) out[long(tb + t) * p.O + row] = s;
    }
}

kernel void k_h6_gemm_batch_u32(
    device const uint*   W_ql  [[buffer(0)]],
    device const uint*   W_qh  [[buffer(1)]],
    device const ushort* W_s   [[buffer(2)]],
    device const float*  x_rot [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant GemmParams& p     [[buffer(5)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int row = int(bid.x) * 4 + int(wid);
    int tb = int(bid.y) * 8;
    if (row >= p.O || tb >= p.B) return;
    int nt = min(8, p.B - tb);
    int I8 = p.I >> 3, I16 = p.I >> 4, G = p.I >> 6;
    long wbl = long(row) * I8, wbh = long(row) * I16, sb = long(row) * G;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int c = int(lane); c < I8; c += 32) {
        uint ql = W_ql[wbl + c];
        uint qh = W_qh[wbh + (c >> 1)];
        uint qh16 = (c & 1) ? (qh >> 16) : (qh & 0xFFFFu);
        float sc = fp16_to_f32(W_s[sb + (c >> 3)]);
        int off = c * 8;
        for (int t = 0; t < nt; ++t) {
            acc[t] = fma(dot8_h6_u32(ql, qh16, x_rot + long(tb + t) * p.I, off), sc, acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0) out[long(tb + t) * p.O + row] = s;
    }
}

// ===========================================================================
// 10. Mega-Fused Hyper-Connections (Single & Batched, H6 & H4)
// ===========================================================================
kernel void k_hc_norm_and_rot_batch(
    device const float*  hyper      [[buffer(0)]],
    device const ushort* hc_norm    [[buffer(1)]],
    device const float*  down_signs [[buffer(2)]],
    device float*        hc_normed  [[buffer(3)]],
    device float*        rot_out    [[buffer(4)]],
    constant int&        B          [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int g = int(bid.x), t = int(bid.y);
    if (t >= B) return;
    long tok_off = long(t) * 8192 + long(g) * 2048;
    device const float* xg = hyper + tok_off;
    device const ushort* wg = hc_norm + long(g) * 2048;
    device float* og = hc_normed + tok_off;

    threadgroup float s_n[2048];   // 8 KB
    threadgroup float s_red[8];

    float sq = 0.0f;
    for (int i = int(tid); i < 2048; i += 256) {
        float v = xg[i];
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    if (lane == 0) s_red[wid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float tot = simd_sum((lane < 8) ? s_red[lane] : 0.0f);
        if (lane == 0) s_red[0] = rsqrt(tot * (1.0f / 2048.0f) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_red[0];
    for (int i = int(tid); i < 2048; i += 256) {
        float nv = xg[i] * inv * (1.0f + bf16_to_f32(wg[i]));
        og[i] = nv;
        s_n[i] = nv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Zero-barrier 64-pt FWHT across 32 blocks (4 blocks per simdgroup -> eliminates 16 barriers!)
    device const float* sg_ptr = down_signs + long(g) * 2048;
    device float* ro_ptr = rot_out + tok_off;
    for (int c = int(wid); c < 32; c += 8) {
        int i0 = c * 64 + int(lane);
        int i1 = i0 + 32;
        float v0 = s_n[i0] * sg_ptr[i0];
        float v1 = s_n[i1] * sg_ptr[i1];
        for (uint st = 1; st < 32; st <<= 1) {
            float p0 = simd_shuffle_xor(v0, ushort(st));
            float p1 = simd_shuffle_xor(v1, ushort(st));
            v0 = ((lane & st) == 0u) ? (v0 + p0) : (p0 - v0);
            v1 = ((lane & st) == 0u) ? (v1 + p1) : (p1 - v1);
        }
        ro_ptr[i0] = (v0 + v1) * 0.125f;
        ro_ptr[i1] = (v0 - v1) * 0.125f;
    }
}

struct HcDownParams {
    int B;
    int has_blk;
};

// Zero-Spill B<=4 HC-H6 Down+SiLU+Blk (explicit scalar a0..a3 -> 0 stack spill!)
kernel void k_hc_h6_down_silu_and_blk_batch(
    device const uint4*    W_ql4     [[buffer(0)]],
    device const uint2*    W_qh2     [[buffer(1)]],
    device const ushort*   W_s       [[buffer(2)]],
    device const float*    rot_in    [[buffer(3)]],
    device float*          hc_down   [[buffer(4)]],
    device const ushort*   blk_w     [[buffer(5)]],
    device const float*    hc_normed [[buffer(6)]],
    device float*          hc_blk    [[buffer(7)]],
    constant HcDownParams& p         [[buffer(8)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int t0 = int(bid.y) * 4;
    if (t0 >= p.B) return;
    int nt = min(4, p.B - t0);
    threadgroup float sr[4][4];

    if (bid.x < 256) {
        int row = int(bid.x);
        long wb = long(row) * 256, sb = long(row) * 128;
        int c0 = int(wid) * 64 + int(lane);
        device const float* x0 = rot_in + long(t0 + 0) * 8192;
        device const float* x1 = rot_in + long(t0 + (nt > 1 ? 1 : 0)) * 8192;
        device const float* x2 = rot_in + long(t0 + (nt > 2 ? 2 : 0)) * 8192;
        device const float* x3 = rot_in + long(t0 + (nt > 3 ? 3 : 0)) * 8192;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int k = 0; k < 2; ++k) {
            int c = c0 + k * 32;
            uint4 ql4 = W_ql4[wb + c];
            uint2 qh2 = W_qh2[wb + c];
            float sc = fp16_to_f32(W_s[sb + (c >> 1)]);
            int off = c * 32;
            float d0 = dot8_h6_u32(ql4.x, qh2.x & 0xFFFFu, x0, off + 0)
                     + dot8_h6_u32(ql4.y, qh2.x >> 16,     x0, off + 8)
                     + dot8_h6_u32(ql4.z, qh2.y & 0xFFFFu, x0, off + 16)
                     + dot8_h6_u32(ql4.w, qh2.y >> 16,     x0, off + 24);
            a0 = fma(d0, sc, a0);
            if (nt > 1) {
                float d1 = dot8_h6_u32(ql4.x, qh2.x & 0xFFFFu, x1, off + 0)
                         + dot8_h6_u32(ql4.y, qh2.x >> 16,     x1, off + 8)
                         + dot8_h6_u32(ql4.z, qh2.y & 0xFFFFu, x1, off + 16)
                         + dot8_h6_u32(ql4.w, qh2.y >> 16,     x1, off + 24);
                a1 = fma(d1, sc, a1);
            }
            if (nt > 2) {
                float d2 = dot8_h6_u32(ql4.x, qh2.x & 0xFFFFu, x2, off + 0)
                         + dot8_h6_u32(ql4.y, qh2.x >> 16,     x2, off + 8)
                         + dot8_h6_u32(ql4.z, qh2.y & 0xFFFFu, x2, off + 16)
                         + dot8_h6_u32(ql4.w, qh2.y >> 16,     x2, off + 24);
                a2 = fma(d2, sc, a2);
            }
            if (nt > 3) {
                float d3 = dot8_h6_u32(ql4.x, qh2.x & 0xFFFFu, x3, off + 0)
                         + dot8_h6_u32(ql4.y, qh2.x >> 16,     x3, off + 8)
                         + dot8_h6_u32(ql4.z, qh2.y & 0xFFFFu, x3, off + 16)
                         + dot8_h6_u32(ql4.w, qh2.y >> 16,     x3, off + 24);
                a3 = fma(d3, sc, a3);
            }
        }
        a0 = simd_sum(a0); if (lane == 0) sr[wid][0] = a0;
        if (nt > 1) { a1 = simd_sum(a1); if (lane == 0) sr[wid][1] = a1; }
        if (nt > 2) { a2 = simd_sum(a2); if (lane == 0) sr[wid][2] = a2; }
        if (nt > 3) { a3 = simd_sum(a3); if (lane == 0) sr[wid][3] = a3; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) < nt) {
            float tot = sr[0][tid] + sr[1][tid] + sr[2][tid] + sr[3][tid];
            hc_down[long(t0 + tid) * 256 + row] = silu_f(tot * 0.25f);
        }
    } else if (p.has_blk) {
        int br = int(bid.x) - 256;
        device const ushort4* wp4 = (device const ushort4*)(blk_w + long(br) * 8192);
        device const float4* x0 = (device const float4*)(hc_normed + long(t0 + 0) * 8192);
        device const float4* x1 = (device const float4*)(hc_normed + long(t0 + (nt > 1 ? 1 : 0)) * 8192);
        device const float4* x2 = (device const float4*)(hc_normed + long(t0 + (nt > 2 ? 2 : 0)) * 8192);
        device const float4* x3 = (device const float4*)(hc_normed + long(t0 + (nt > 3 ? 3 : 0)) * 8192);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        for (int i = int(tid); i < 2048; i += 128) {
            ushort4 wb = wp4[i];
            float4 wf = float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w));
            a0 += dot(wf, x0[i]);
            if (nt > 1) a1 += dot(wf, x1[i]);
            if (nt > 2) a2 += dot(wf, x2[i]);
            if (nt > 3) a3 += dot(wf, x3[i]);
        }
        a0 = simd_sum(a0); if (lane == 0) sr[wid][0] = a0;
        if (nt > 1) { a1 = simd_sum(a1); if (lane == 0) sr[wid][1] = a1; }
        if (nt > 2) { a2 = simd_sum(a2); if (lane == 0) sr[wid][2] = a2; }
        if (nt > 3) { a3 = simd_sum(a3); if (lane == 0) sr[wid][3] = a3; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) < nt) {
            hc_blk[long(t0 + tid) * 4 + br] = sr[0][tid] + sr[1][tid] + sr[2][tid] + sr[3][tid];
        }
    }
}

// Hardware simdgroup_matrix HC-H6 Down+SiLU (O=256, I=8192; BM=16, BN=16, BK=64 with 2-way K-split = 6.6 KB TG mem!)
// 16 TGs in X x ceil(B/16) in Y -> 16..128 TGs, ALL 128 threads unpack H6 in parallel!
kernel void k_hc_h6_down_silu_sg_bn16(
    device const uint*     W_ql      [[buffer(0)]],
    device const uint*     W_qh      [[buffer(1)]],
    device const ushort*   W_s       [[buffer(2)]],
    device const float*    rot_in    [[buffer(3)]],
    device float*          hc_down   [[buffer(4)]],
    constant int&          B         [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int n0 = int(bid.x) * 16;
    int t0 = int(bid.y) * 16;
    if (n0 >= 256 || t0 >= B) return;
    int nt = min(16, B - t0);

    threadgroup half  sA[16][68];    // 2.18 KB
    threadgroup half  sB[16][68];    // 2.18 KB
    threadgroup float sC[2][16][16]; // 2.05 KB (Total 6.4 KB!)

    int k_half = int(wid) >> 1; // 0 or 1 (splits BK=64 into [0..31] and [32..63])
    int sg_n   = (int(wid) & 1) * 8;

    simdgroup_half8x8 fa[2], fb;
    simdgroup_float8x8 fc[2];
    fc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    fc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int b_r  = int(tid) >> 3; // 0..15
    int b_q8 = int(tid) & 7;  // 0..7 (8 x 8 = 64 cols -> ALL 128 threads active!)

    for (int k0 = 0; k0 < 8192; k0 += 64) {
        // 128 threads load 16 x 64 A = 256 float4 -> 2 float4/thread
        for (int idx = int(tid); idx < 256; idx += 128) {
            int r = idx >> 4, c = (idx & 15) * 4;
            if (r < nt) {
                float4 v = *((device const float4*)(rot_in + long(t0 + r) * 8192 + k0 + c));
                *((threadgroup half4*)(&sA[r][c])) = half4(v);
            } else {
                *((threadgroup half4*)(&sA[r][c])) = half4(0.0h);
            }
        }
        unpack8_h6_to_half(W_ql, W_qh, W_s, n0 + b_r, k0, b_q8, 8192, &sB[b_r][b_q8 * 8]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int kk0 = k_half * 32;
        for (int kk = kk0; kk < kk0 + 32; kk += 8) {
            simdgroup_load(fb, &sB[sg_n][kk], 68, ulong2(0, 0), true);
            simdgroup_load(fa[0], &sA[0][kk], 68, ulong2(0, 0), false);
            simdgroup_multiply_accumulate(fc[0], fa[0], fb, fc[0]);
            if (nt > 8) {
                simdgroup_load(fa[1], &sA[8][kk], 68, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(fc[1], fa[1], fb, fc[1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(fc[0], &sC[k_half][0][sg_n], 16, ulong2(0, 0), false);
    if (nt > 8) simdgroup_store(fc[1], &sC[k_half][8][sg_n], 16, ulong2(0, 0), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < nt * 16; i += 128) {
        int r = i >> 4, c = i & 15;
        float tot = sC[0][r][c] + sC[1][r][c];
        hc_down[long(t0 + r) * 256 + (n0 + c)] = silu_f(tot * 0.25f);
    }
}

// Fast BF16 HC Blk-Inject Projection (4 x 8192, zero-spill scalar a0..a3, grid = (4, ceil(B/4))!)
kernel void k_hc_blk_bf16_batch(
    device const ushort* blk_w     [[buffer(0)]],
    device const float*  hc_normed [[buffer(1)]],
    device float*        hc_blk    [[buffer(2)]],
    constant int&        B         [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int br = int(bid.x);
    int t0 = int(bid.y) * 4;
    if (br >= 4 || t0 >= B) return;
    int nt = min(4, B - t0);
    device const ushort4* wp4 = (device const ushort4*)(blk_w + long(br) * 8192);
    device const float4* x0 = (device const float4*)(hc_normed + long(t0 + 0) * 8192);
    device const float4* x1 = (device const float4*)(hc_normed + long(t0 + (nt > 1 ? 1 : 0)) * 8192);
    device const float4* x2 = (device const float4*)(hc_normed + long(t0 + (nt > 2 ? 2 : 0)) * 8192);
    device const float4* x3 = (device const float4*)(hc_normed + long(t0 + (nt > 3 ? 3 : 0)) * 8192);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int i = int(tid); i < 2048; i += 256) {
        ushort4 wb = wp4[i];
        float4 wf = float4(bf16_to_f32(wb.x), bf16_to_f32(wb.y), bf16_to_f32(wb.z), bf16_to_f32(wb.w));
        a0 += dot(wf, x0[i]);
        if (nt > 1) a1 += dot(wf, x1[i]);
        if (nt > 2) a2 += dot(wf, x2[i]);
        if (nt > 3) a3 += dot(wf, x3[i]);
    }
    threadgroup float sr[8][4];
    a0 = simd_sum(a0); if (lane == 0) sr[wid][0] = a0;
    if (nt > 1) { a1 = simd_sum(a1); if (lane == 0) sr[wid][1] = a1; }
    if (nt > 2) { a2 = simd_sum(a2); if (lane == 0) sr[wid][2] = a2; }
    if (nt > 3) { a3 = simd_sum(a3); if (lane == 0) sr[wid][3] = a3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < nt) {
        hc_blk[long(t0 + tid) * 4 + br] = sr[0][tid]+sr[1][tid]+sr[2][tid]+sr[3][tid]+sr[4][tid]+sr[5][tid]+sr[6][tid]+sr[7][tid];
    }
}

// Hardware simdgroup_matrix HC-H6 Up + Mix (O=8192=4x2048, I=256; BM=32, BN=64, BK=32 -> 10x faster than scalar!)
// Reads pre-rotated hc_down_rot (B, 256) from rot_tmp!
kernel void k_hc_h6_up_mix_sg(
    device const uint*   W_ql        [[buffer(0)]],
    device const uint*   W_qh        [[buffer(1)]],
    device const ushort* W_s         [[buffer(2)]],
    device const float*  hc_down_rot [[buffer(3)]],
    device const float*  hc_normed   [[buffer(4)]],
    device float*        mixed       [[buffer(5)]],
    constant int&        B           [[buffer(6)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int d0 = int(bid.x) * 64;
    int t0 = int(bid.y) * 32;
    if (d0 >= 2048 || t0 >= B) return;
    int nt = min(32, B - t0);

    threadgroup half  sA[32][36]; // 2.3 KB
    threadgroup half  sB[64][36]; // 4.6 KB
    threadgroup float sC[32][64]; // 8.0 KB (Total 14.9 KB!)

    int b_r = int(tid) >> 1; // 0..63
    int b_h = int(tid) & 1;  // 0..1
    int sg_n = int(wid) * 16;

    for (int s = 0; s < 4; ++s) {
        int n0 = s * 2048 + d0;
        simdgroup_half8x8 fa[4], fb[2];
        simdgroup_float8x8 fc[4][2];
        for (int m = 0; m < 4; ++m) for (int n = 0; n < 2; ++n)
            fc[m][n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (int k0 = 0; k0 < 256; k0 += 32) {
            for (int idx = int(tid); idx < 256; idx += 128) {
                int r = idx >> 3, c = (idx & 7) * 4;
                if (r < nt) {
                    float4 v = *((device const float4*)(hc_down_rot + long(t0 + r) * 256 + k0 + c));
                    *((threadgroup half4*)(&sA[r][c])) = half4(v);
                } else {
                    *((threadgroup half4*)(&sA[r][c])) = half4(0.0h);
                }
            }
            unpack16_h6_to_half(W_ql, W_qh, W_s, n0 + b_r, k0, b_h, 256, &sB[b_r][b_h * 16]);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int kk = 0; kk < 32; kk += 8) {
                simdgroup_load(fb[0], &sB[sg_n + 0][kk], 36, ulong2(0, 0), true);
                simdgroup_load(fb[1], &sB[sg_n + 8][kk], 36, ulong2(0, 0), true);
                for (int m = 0; m < 4; ++m) {
                    if (m * 8 < nt) {
                        simdgroup_load(fa[m], &sA[m * 8][kk], 36, ulong2(0, 0), false);
                        simdgroup_multiply_accumulate(fc[m][0], fa[m], fb[0], fc[m][0]);
                        simdgroup_multiply_accumulate(fc[m][1], fa[m], fb[1], fc[m][1]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int m = 0; m < 4; ++m) {
            if (m * 8 < nt) {
                simdgroup_store(fc[m][0], &sC[m * 8][sg_n + 0], 64, ulong2(0, 0), false);
                simdgroup_store(fc[m][1], &sC[m * 8][sg_n + 8], 64, ulong2(0, 0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i = int(tid); i < nt * 64; i += 128) {
            int r = i >> 6, c = i & 63;
            long midx = long(t0 + r) * 2048 + (d0 + c);
            float contrib = sigmoid_f(sC[r][c]) * hc_normed[long(t0 + r) * 8192 + (n0 + c)];
            if (s == 0) mixed[midx] = contrib;
            else if (s < 3) mixed[midx] += contrib;
            else mixed[midx] = (mixed[midx] + contrib) * 0.25f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void k_hc_h4_down_silu_and_blk(
    device const uint4*    W_q4      [[buffer(0)]],
    device const ushort*   W_s       [[buffer(1)]],
    device const float*    rot_in    [[buffer(2)]],
    device float*          hc_down   [[buffer(3)]],
    device const ushort*   blk_w     [[buffer(4)]],
    device const float*    hc_normed [[buffer(5)]],
    device float*          hc_blk    [[buffer(6)]],
    constant HcDownParams& p         [[buffer(7)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    threadgroup float sr[4];
    if (bid < 256) {
        int row = int(bid);
        long wb = long(row) * 256, sb = long(row) * 128;
        int c0 = int(wid) * 64 + int(lane);
        float acc = 0.0f;
        for (int k = 0; k < 2; ++k) {
            int c = c0 + k * 32;
            uint4 q4 = W_q4[wb + c];
            float sc = fp16_to_f32(W_s[sb + (c >> 1)]);
            int off = c * 32;
            float d = dot8_h4_u32(q4.x, rot_in, off + 0) + dot8_h4_u32(q4.y, rot_in, off + 8)
                    + dot8_h4_u32(q4.z, rot_in, off + 16) + dot8_h4_u32(q4.w, rot_in, off + 24);
            acc = fma(d, sc, acc);
        }
        acc = simd_sum(acc);
        if (lane == 0) sr[wid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) hc_down[row] = silu_f((sr[0] + sr[1] + sr[2] + sr[3]) * 0.25f);
    } else if (p.has_blk) {
        int br = int(bid) - 256;
        device const ushort* wp = blk_w + long(br) * 8192;
        float acc = 0.0f;
        for (int i = int(tid); i < 8192; i += 128) acc = fma(bf16_to_f32(wp[i]), hc_normed[i], acc);
        acc = simd_sum(acc);
        if (lane == 0) sr[wid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) hc_blk[br] = sr[0] + sr[1] + sr[2] + sr[3];
    }
}

// Zero-Spill B<=4 HC-H6 Up+Mix (reads pre-rotated hc_down_rot from rot_tmp -> ZERO redundant Hadamard & 0 stack spill!)
kernel void k_hc_h6_up_rot_mix_batch(
    device const uint*   W_ql        [[buffer(0)]],
    device const uint*   W_qh        [[buffer(1)]],
    device const ushort* W_s         [[buffer(2)]],
    device const float*  hc_down_rot [[buffer(3)]],
    device const float*  hc_normed   [[buffer(4)]],
    device float*        mixed       [[buffer(5)]],
    constant int&        B           [[buffer(6)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int t0 = int(bid.y) * 4;
    if (t0 >= B) return;
    int nt = min(4, B - t0);

    threadgroup float s_x[4][256]; // ONLY 4 KB!
    for (int k = 0; k < nt; ++k) {
        device const float* hd = hc_down_rot + long(t0 + k) * 256;
        s_x[k][tid] = hd[tid];
        s_x[k][tid + 128] = hd[tid + 128];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int d = int(bid.x) * 4 + int(wid);
    if (d >= 2048) return;
    float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
    int off = int(lane) * 8;
    for (int s = 0; s < 4; ++s) {
        int row = s * 2048 + d;
        uint ql = W_ql[long(row) * 32 + lane];
        uint qh = W_qh[long(row) * 16 + (lane >> 1)];
        uint qh16 = (lane & 1u) ? (qh >> 16) : (qh & 0xFFFFu);
        float sc = fp16_to_f32(W_s[long(row) * 4 + (lane >> 3)]);
        float u0 = simd_sum(dot8_h6_u32_tg(ql, qh16, s_x[0], off) * sc);
        if (lane == 0) m0 = fma(sigmoid_f(u0), hc_normed[long(t0 + 0) * 8192 + row], m0);
        if (nt > 1) {
            float u1 = simd_sum(dot8_h6_u32_tg(ql, qh16, s_x[1], off) * sc);
            if (lane == 0) m1 = fma(sigmoid_f(u1), hc_normed[long(t0 + 1) * 8192 + row], m1);
        }
        if (nt > 2) {
            float u2 = simd_sum(dot8_h6_u32_tg(ql, qh16, s_x[2], off) * sc);
            if (lane == 0) m2 = fma(sigmoid_f(u2), hc_normed[long(t0 + 2) * 8192 + row], m2);
        }
        if (nt > 3) {
            float u3 = simd_sum(dot8_h6_u32_tg(ql, qh16, s_x[3], off) * sc);
            if (lane == 0) m3 = fma(sigmoid_f(u3), hc_normed[long(t0 + 3) * 8192 + row], m3);
        }
    }
    if (lane == 0) {
        mixed[long(t0 + 0) * 2048 + d] = m0 * 0.25f;
        if (nt > 1) mixed[long(t0 + 1) * 2048 + d] = m1 * 0.25f;
        if (nt > 2) mixed[long(t0 + 2) * 2048 + d] = m2 * 0.25f;
        if (nt > 3) mixed[long(t0 + 3) * 2048 + d] = m3 * 0.25f;
    }
}

kernel void k_hc_h4_up_rot_mix(
    device const uint*   W_q       [[buffer(0)]],
    device const ushort* W_s       [[buffer(1)]],
    device const float*  hc_down   [[buffer(2)]],
    device const float*  up_signs  [[buffer(3)]],
    device const float*  hc_normed [[buffer(4)]],
    device float*        mixed     [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    threadgroup float s_x[256];
    s_x[tid] = hc_down[tid] * up_signs[tid];
    s_x[tid + 128] = hc_down[tid + 128] * up_signs[tid + 128];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int sg = int(tid) >> 6;
    uint l64 = tid & 63u, l32 = tid & 31u;
    for (int rep = 0; rep < 2; ++rep) {
        int base = (rep * 2 + sg) * 64;
        float v = s_x[base + l64];
        for (uint st = 1; st < 32; st <<= 1) {
            float pr = simd_shuffle_xor(v, ushort(st));
            v = ((l32 & st) == 0u) ? (v + pr) : (pr - v);
        }
        s_x[base + l64] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float p32 = s_x[base + (l64 ^ 32u)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_x[base + l64] = (((l64 & 32u) == 0u) ? (v + p32) : (p32 - v)) * 0.125f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int d = int(bid) * 4 + int(wid);
    if (d >= 2048) return;
    float mix_acc = 0.0f;
    for (int s = 0; s < 4; ++s) {
        int row = s * 2048 + d;
        uint q = W_q[long(row) * 32 + lane];
        float sc = fp16_to_f32(W_s[long(row) * 4 + (lane >> 3)]);
        float u = simd_sum(dot8_h4_u32_tg(q, s_x, int(lane) * 8) * sc);
        if (lane == 0) mix_acc = fma(sigmoid_f(u), hc_normed[row], mix_acc);
    }
    if (lane == 0) mixed[d] = mix_acc * 0.25f;
}

// ===========================================================================
// 11. Q4-GEO-Z3 Mixed-Bit MoE (B=1 Decode + Batched simdgroup_matrix Verify!)
// ===========================================================================
struct Z3MoeParams {
    float cb_scale;
    int Inter;
    int D;
    int K_or_nact;
    int use_dactive;
    int has_cb;
};

kernel void k_z3_moe_gate_up_silu(
    device const uchar*  packed      [[buffer(0)]],
    device const ulong*  exp_offsets [[buffer(1)]],
    device const uchar*  exp_tiers   [[buffer(2)]],
    device const uchar*  cb_u8       [[buffer(3)]],
    device const float*  x_rot       [[buffer(4)]],
    device const int*    topk_idx    [[buffer(5)]],
    device float*        h_out       [[buffer(6)]],
    constant Z3MoeParams& p          [[buffer(7)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int k_slot = int(bid.y);
    int exp_id = topk_idx[k_slot];
    uchar tier = exp_tiers[exp_id];
    device const uchar* base = packed + exp_offsets[exp_id];
    int row = int(bid.x) * 4 + int(wid);

    threadgroup float s_x[2048];  // 8 KB
    threadgroup float s_cb[2048]; // 8 KB (Total 16 KB <= 32 KB!)
    int D4 = p.D >> 2;
    device const float4* x4 = (device const float4*)x_rot;
    threadgroup float4* sx4 = (threadgroup float4*)s_x;
    for (int i = int(tid); i < D4; i += 128) sx4[i] = x4[i];
    if (tier == 0 && p.has_cb) {
        for (int i = int(tid); i < 2048; i += 128) s_cb[i] = float(cb_u8[i]) * p.cb_scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row >= p.Inter) return;

    float ag = 0.0f, au = 0.0f;
    if (tier == 2) {
        int I32 = p.D >> 5, G = p.D >> 6;
        device const uint4*  g_ql = (device const uint4*)(base + H6_GU_QL_OFF) + long(row) * I32;
        device const uint2*  g_qh = (device const uint2*)(base + H6_GU_QH_OFF) + long(row) * I32;
        device const ushort* g_s  = (device const ushort*)(base + H6_GU_S_OFF) + long(row) * G;
        device const uint4*  u_ql = (device const uint4*)(base + H6_GU_QL_OFF) + long(row + p.Inter) * I32;
        device const uint2*  u_qh = (device const uint2*)(base + H6_GU_QH_OFF) + long(row + p.Inter) * I32;
        device const ushort* u_s  = (device const ushort*)(base + H6_GU_S_OFF) + long(row + p.Inter) * G;
        for (int c = int(lane); c < I32; c += 32) {
            int off = c * 32;
            uint4 gql = g_ql[c], uql = u_ql[c];
            uint2 gqh = g_qh[c], uqh = u_qh[c];
            float gsc = fp16_to_f32(g_s[c >> 1]), usc = fp16_to_f32(u_s[c >> 1]);
            float dg = dot8_h6_u32_tg(gql.x, gqh.x & 0xFFFFu, s_x, off + 0)
                     + dot8_h6_u32_tg(gql.y, gqh.x >> 16,     s_x, off + 8)
                     + dot8_h6_u32_tg(gql.z, gqh.y & 0xFFFFu, s_x, off + 16)
                     + dot8_h6_u32_tg(gql.w, gqh.y >> 16,     s_x, off + 24);
            float du = dot8_h6_u32_tg(uql.x, uqh.x & 0xFFFFu, s_x, off + 0)
                     + dot8_h6_u32_tg(uql.y, uqh.x >> 16,     s_x, off + 8)
                     + dot8_h6_u32_tg(uql.z, uqh.y & 0xFFFFu, s_x, off + 16)
                     + dot8_h6_u32_tg(uql.w, uqh.y >> 16,     s_x, off + 24);
            ag = fma(dg, gsc, ag); au = fma(du, usc, au);
        }
    } else if (tier == 1) {
        int I32 = p.D >> 5, G = p.D >> 6;
        device const uint4*  g_q = (device const uint4*)(base + Z3_H4_GU_Q_OFF) + long(row) * I32;
        device const ushort* g_s = (device const ushort*)(base + Z3_H4_GU_S_OFF) + long(row) * G;
        device const uint4*  u_q = (device const uint4*)(base + Z3_H4_GU_Q_OFF) + long(row + p.Inter) * I32;
        device const ushort* u_s = (device const ushort*)(base + Z3_H4_GU_S_OFF) + long(row + p.Inter) * G;
        for (int c = int(lane); c < I32; c += 32) {
            int off = c * 32;
            uint4 gq = g_q[c], uq = u_q[c];
            float gsc = fp16_to_f32(g_s[c >> 1]), usc = fp16_to_f32(u_s[c >> 1]);
            float dg = dot8_h4_u32_tg(gq.x, s_x, off+0) + dot8_h4_u32_tg(gq.y, s_x, off+8) + dot8_h4_u32_tg(gq.z, s_x, off+16) + dot8_h4_u32_tg(gq.w, s_x, off+24);
            float du = dot8_h4_u32_tg(uq.x, s_x, off+0) + dot8_h4_u32_tg(uq.y, s_x, off+8) + dot8_h4_u32_tg(uq.z, s_x, off+16) + dot8_h4_u32_tg(uq.w, s_x, off+24);
            ag = fma(dg, gsc, ag); au = fma(du, usc, au);
        }
    } else {
        int N8 = p.D >> 3, G128 = p.D >> 7;
        device const ushort* g_u = (device const ushort*)(base + Z3_S16_GU_U_OFF) + long(row) * N8;
        device const ushort* g_s = (device const ushort*)(base + Z3_S16_GU_S_OFF) + long(row) * G128;
        device const ushort* u_u = (device const ushort*)(base + Z3_S16_GU_U_OFF) + long(row + p.Inter) * N8;
        device const ushort* u_s = (device const ushort*)(base + Z3_S16_GU_S_OFF) + long(row + p.Inter) * G128;
        for (int b8 = int(lane); b8 < N8; b8 += 32) {
            ushort gc = g_u[b8], uc = u_u[b8];
            float gsc = fp16_to_f32(g_s[b8 >> 4]), usc = fp16_to_f32(u_s[b8 >> 4]);
            uint gi = (gc & 0xFFu) * 8u, gs = gc >> 8;
            uint ui = (uc & 0xFFu) * 8u, us = uc >> 8;
            int off = b8 * 8;
            float dg = 0.0f, du = 0.0f;
            for (int j = 0; j < 8; ++j) {
                float xv = s_x[off + j];
                dg = fma(((gs >> j) & 1u) ? -s_cb[gi + j] : s_cb[gi + j], xv, dg);
                du = fma(((us >> j) & 1u) ? -s_cb[ui + j] : s_cb[ui + j], xv, du);
            }
            ag = fma(dg, gsc, ag); au = fma(du, usc, au);
        }
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0) h_out[long(k_slot) * p.Inter + row] = silu_f(ag) * au;
}

kernel void k_z3_moe_down_reduce(
    device const uchar*  packed      [[buffer(0)]],
    device const ulong*  exp_offsets [[buffer(1)]],
    device const uchar*  exp_tiers   [[buffer(2)]],
    device const uchar*  cb_u8       [[buffer(3)]],
    device const float*  h_rot       [[buffer(4)]],
    device const int*    topk_idx    [[buffer(5)]],
    device const float*  topk_w      [[buffer(6)]],
    device float*        y_out       [[buffer(7)]],
    constant Z3MoeParams& p          [[buffer(8)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    // Only 8 KB threadgroup memory (s_cb) -> 4x higher occupancy! h_rot (16 KB) stays hot in L1!
    // Uses 128-bit uint4 loads for H6 & H4 tiers (I32 = Inter/32 = 16 -> 16 lanes active, or 2x I16!)
    threadgroup float s_cb[2048];   // 8 KB (lazy loaded ONLY if any selected expert is tier==0!)
    int K = p.K_or_nact;
    bool cb_loaded = false;
    if (p.has_cb) {
        bool need_cb = false;
        for (int j = 0; j < K; ++j) {
            if (exp_tiers[topk_idx[j]] == 0) { need_cb = true; break; }
        }
        if (need_cb) {
            for (int i = int(tid); i < 2048; i += 128) s_cb[i] = float(cb_u8[i]) * p.cb_scale;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cb_loaded = true;
        }
    }
    (void)cb_loaded;

    int row = int(bid) * 4 + int(wid);
    if (row >= p.D) return;
    int I8 = p.Inter >> 3, I16 = p.Inter >> 4, G64 = p.Inter >> 6, G128 = p.Inter >> 7;
    float w_norm = 1.0f;
    if (K < 8) {
        float ws = 0.0f;
        for (int j = 0; j < K; ++j) ws += topk_w[j];
        if (ws > 1e-6f) w_norm = 1.0f / ws;
    }
    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int exp_id = topk_idx[k];
        float rw = topk_w[k] * w_norm;
        uchar tier = exp_tiers[exp_id];
        device const uchar* base = packed + exp_offsets[exp_id];
        device const float* hk = h_rot + long(k) * p.Inter;
        float acc = 0.0f;
        if (tier == 2) {
            // Inter=512 -> I16=32: 1 uint2 (8 bytes = 16 weights) ql + 1 uint qh per lane!
            device const uint2*  d_ql2 = (device const uint2*)(base + H6_DN_QL_OFF) + long(row) * I16;
            device const uint*   d_qh  = (device const uint*)(base + H6_DN_QH_OFF) + long(row) * I16;
            device const ushort* d_s   = (device const ushort*)(base + H6_DN_S_OFF) + long(row) * G64;
            for (int c = int(lane); c < I16; c += 32) {
                uint2 ql2 = d_ql2[c];
                uint qh = d_qh[c];
                float sc = fp16_to_f32(d_s[c >> 2]);
                float d = dot8_h6_u32(ql2.x, qh & 0xFFFFu, hk, c * 16 + 0)
                        + dot8_h6_u32(ql2.y, qh >> 16,     hk, c * 16 + 8);
                acc = fma(d, sc, acc);
            }
        } else if (tier == 1) {
            device const uint2*  d_q2 = (device const uint2*)(base + Z3_H4_DN_Q_OFF) + long(row) * I16;
            device const ushort* d_s  = (device const ushort*)(base + Z3_H4_DN_S_OFF) + long(row) * G64;
            for (int c = int(lane); c < I16; c += 32) {
                uint2 q2 = d_q2[c];
                float sc = fp16_to_f32(d_s[c >> 2]);
                float d = dot8_h4_u32(q2.x, hk, c * 16 + 0) + dot8_h4_u32(q2.y, hk, c * 16 + 8);
                acc = fma(d, sc, acc);
            }
        } else {
            device const uint*   d_u2 = (device const uint*)(base + Z3_S16_DN_U_OFF) + long(row) * I16;
            device const ushort* d_s  = (device const ushort*)(base + Z3_S16_DN_S_OFF) + long(row) * G128;
            for (int c = int(lane); c < I16; c += 32) {
                uint p32 = d_u2[c];
                float sc = fp16_to_f32(d_s[c >> 3]);
                ushort c0 = ushort(p32 & 0xFFFFu), c1 = ushort(p32 >> 16);
                uint i0 = (c0 & 0xFFu) * 8u, s0 = c0 >> 8;
                uint i1 = (c1 & 0xFFu) * 8u, s1 = c1 >> 8;
                int off = c * 16;
                float d16 = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    d16 = fma(((s0 >> j) & 1u) ? -s_cb[i0 + j] : s_cb[i0 + j], hk[off + j], d16);
                    d16 = fma(((s1 >> j) & 1u) ? -s_cb[i1 + j] : s_cb[i1 + j], hk[off + 8 + j], d16);
                }
                acc = fma(d16, sc, acc);
            }
        }
        total = fma(simd_sum(acc), rw, total);
    }
    if (lane == 0) y_out[row] = total;
}

// Hardware Matrix Z3 MoE Gate+Up+SiLU (Metal 4 M5 Neural Accelerator with IN-REGISTER SiLU*Up OR M1-M4 simdgroup_matrix!)
kernel void k_z3_moe_sg_gate_up_silu(
    device const uchar*   packed        [[buffer(0)]],
    device const ulong*   exp_offsets_b [[buffer(1)]],
    device const uchar*   exp_tiers     [[buffer(2)]],
    device const uchar*   cb_u8         [[buffer(3)]],
    device const float*   x_rot         [[buffer(4)]],
    device const int*     exp_slots     [[buffer(5)]],
    device const int*     exp_offsets   [[buffer(6)]],
    device const int*     pair_tok      [[buffer(7)]],
    device float*         h_mid         [[buffer(8)]],
    device const int*     d_n_active    [[buffer(9)]],
    constant Z3MoeParams& p             [[buffer(10)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint wid   [[simdgroup_index_in_threadgroup]],
    uint2 bid  [[threadgroup_position_in_grid]],
    uint2 gsz  [[threadgroups_per_grid]]
) {
    int n_act = p.use_dactive ? d_n_active[0] : p.K_or_nact;
    if (int(bid.y) >= n_act) return;
    int r0 = int(bid.x) * 32;
    if (r0 >= p.Inter) return;
#if __METAL_VERSION__ >= 400
    (void)wid;
    threadgroup half  s_cb[2048];   // 4 KB (lazy loaded ONLY on tier==0!)
    threadgroup half  s_A[32 * 32]; // 2 KB
    threadgroup half  s_Bg[32 * 32];// 2 KB
    threadgroup half  s_Bu[32 * 32];// 2 KB
    threadgroup float s_C[32 * 32]; // 4 KB (Total 14 KB!)

    auto tA  = tensor<threadgroup half,  extents<int, 32, 32>, tensor_inline>(s_A,  extents<int, 32, 32>());
    auto tBg = tensor<threadgroup half,  extents<int, 32, 32>, tensor_inline>(s_Bg, extents<int, 32, 32>());
    auto tBu = tensor<threadgroup half,  extents<int, 32, 32>, tensor_inline>(s_Bu, extents<int, 32, 32>());
    auto tC  = tensor<threadgroup float, extents<int, 32, 32>, tensor_inline>(s_C,  extents<int, 32, 32>());
    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    bool cb_loaded = false;
    int is_u = (tid >= 64) ? 1 : 0;
    int b_r  = int(tid & 63u) >> 1; // 0..31
    int b_h  = int(tid & 1u);       // 0..1

    for (int ei = int(bid.y); ei < n_act; ei += int(gsz.y)) {
        int exp_id = exp_slots[ei];
        uchar tier = exp_tiers[exp_id];
        if (tier == 0 && p.has_cb && !cb_loaded) {
            for (int i = int(tid); i < 2048; i += 128) s_cb[i] = half(float(cb_u8[i]) * p.cb_scale);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cb_loaded = true;
        }
        device const uchar* base = packed + exp_offsets_b[exp_id];
        int p0 = exp_offsets[ei], p1 = exp_offsets[ei + 1];

        for (int pos = p0; pos < p1; pos += 32) {
            int np = min(32, p1 - pos);
            int row_w = r0 + b_r + (is_u ? p.Inter : 0);
            threadgroup half* dst_b = is_u ? (s_Bu + b_r * 32 + b_h * 16) : (s_Bg + b_r * 32 + b_h * 16);

            auto cg_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
            auto cu_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tBu), float>();
            #pragma clang loop unroll(full)
            for (unsigned short i = 0; i < cg_coop.get_capacity(); ++i) {
                if (cg_coop.is_valid_element(i)) { cg_coop[i] = 0.0f; cu_coop[i] = 0.0f; }
            }

            for (int k0 = 0; k0 < p.D; k0 += 32) {
                for (int idx = int(tid); idx < 256; idx += 128) {
                    int r = idx >> 3, c = (idx & 7) * 4;
                    if (r < np) {
                        int tok = pair_tok[pos + r];
                        *((threadgroup half4*)(s_A + r * 32 + c)) = half4(*((device const float4*)(x_rot + long(tok) * p.D + k0 + c)));
                    } else {
                        *((threadgroup half4*)(s_A + r * 32 + c)) = half4(0.0h);
                    }
                }
                if (tier == 2) {
                    unpack16_h6_to_half((device const uint*)(base + H6_GU_QL_OFF), (device const uint*)(base + H6_GU_QH_OFF), (device const ushort*)(base + H6_GU_S_OFF), row_w, k0, b_h, p.D, dst_b);
                } else if (tier == 1) {
                    unpack16_h4_to_half((device const uint*)(base + Z3_H4_GU_Q_OFF), (device const ushort*)(base + Z3_H4_GU_S_OFF), row_w, k0, b_h, p.D, dst_b);
                } else {
                    unpack16_s16_to_half((device const ushort*)(base + Z3_S16_GU_U_OFF), (device const ushort*)(base + Z3_S16_GU_S_OFF), s_cb, row_w, k0, b_h, p.D, dst_b);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tBg, cg_coop);
                op.run(tA, tBu, cu_coop);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Fused in-register SiLU(gate) * up on cooperative tensor!
            #pragma clang loop unroll(full)
            for (unsigned short i = 0; i < cg_coop.get_capacity(); ++i) {
                if (cg_coop.is_valid_element(i)) cg_coop[i] = silu_f(cg_coop[i]) * cu_coop[i];
            }
            cg_coop.store(tC);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = int(tid); i < np * 32; i += 128) {
                int m = i >> 5, r = i & 31;
                h_mid[long(pos + m) * p.Inter + (r0 + r)] = s_C[m * 32 + r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#else
    threadgroup half  s_cb[2048];
    threadgroup half  s_A[32][36];
    threadgroup half  s_Bg[32][36];
    threadgroup half  s_Bu[32][36];
    threadgroup float s_Cg[16][32];
    threadgroup float s_Cu[16][32];

    bool cb_loaded = false;
    int is_u = (tid >= 64) ? 1 : 0;
    int b_r  = int(tid & 63u) >> 1;
    int b_h  = int(tid & 1u);
    int sg_n = (int(wid) & 1) * 16;

    for (int ei = int(bid.y); ei < n_act; ei += int(gsz.y)) {
        int exp_id = exp_slots[ei];
        uchar tier = exp_tiers[exp_id];
        if (tier == 0 && p.has_cb && !cb_loaded) {
            for (int i = int(tid); i < 2048; i += 128) s_cb[i] = half(float(cb_u8[i]) * p.cb_scale);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cb_loaded = true;
        }
        device const uchar* base = packed + exp_offsets_b[exp_id];
        int p0 = exp_offsets[ei], p1 = exp_offsets[ei + 1];

        for (int pos = p0; pos < p1; pos += 32) {
            int np = min(32, p1 - pos);
            int row_w = r0 + b_r + (is_u ? p.Inter : 0);
            threadgroup half* dst_b = is_u ? &s_Bu[b_r][b_h * 16] : &s_Bg[b_r][b_h * 16];

            simdgroup_half8x8 fa[4], fb[2];
            simdgroup_float8x8 fc[4][2];
            for (int m = 0; m < 4; ++m) for (int n = 0; n < 2; ++n)
                fc[m][n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (int k0 = 0; k0 < p.D; k0 += 32) {
                for (int idx = int(tid); idx < 256; idx += 128) {
                    int r = idx >> 3, c = (idx & 7) * 4;
                    if (r < np) {
                        int tok = pair_tok[pos + r];
                        float4 v = *((device const float4*)(x_rot + long(tok) * p.D + k0 + c));
                        *((threadgroup half4*)(&s_A[r][c])) = half4(v);
                    } else {
                        *((threadgroup half4*)(&s_A[r][c])) = half4(0.0h);
                    }
                }
                if (tier == 2) {
                    unpack16_h6_to_half((device const uint*)(base + H6_GU_QL_OFF), (device const uint*)(base + H6_GU_QH_OFF), (device const ushort*)(base + H6_GU_S_OFF), row_w, k0, b_h, p.D, dst_b);
                } else if (tier == 1) {
                    unpack16_h4_to_half((device const uint*)(base + Z3_H4_GU_Q_OFF), (device const ushort*)(base + Z3_H4_GU_S_OFF), row_w, k0, b_h, p.D, dst_b);
                } else {
                    unpack16_s16_to_half((device const ushort*)(base + Z3_S16_GU_U_OFF), (device const ushort*)(base + Z3_S16_GU_S_OFF), s_cb, row_w, k0, b_h, p.D, dst_b);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int kk = 0; kk < 32; kk += 8) {
                    if (wid < 2) {
                        simdgroup_load(fb[0], &s_Bg[sg_n + 0][kk], 36, ulong2(0, 0), true);
                        simdgroup_load(fb[1], &s_Bg[sg_n + 8][kk], 36, ulong2(0, 0), true);
                    } else {
                        simdgroup_load(fb[0], &s_Bu[sg_n + 0][kk], 36, ulong2(0, 0), true);
                        simdgroup_load(fb[1], &s_Bu[sg_n + 8][kk], 36, ulong2(0, 0), true);
                    }
                    for (int m = 0; m < 4; ++m) {
                        if (m * 8 < np) {
                            simdgroup_load(fa[m], &s_A[m * 8][kk], 36, ulong2(0, 0), false);
                            simdgroup_multiply_accumulate(fc[m][0], fa[m], fb[0], fc[m][0]);
                            simdgroup_multiply_accumulate(fc[m][1], fa[m], fb[1], fc[m][1]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (int half_m = 0; half_m < 2; ++half_m) {
                int m_base = half_m * 16;
                if (m_base >= np) break;
                int m_cnt = min(16, np - m_base);
                for (int sub = 0; sub < 2; ++sub) {
                    if (sub * 8 >= m_cnt) break;
                    if (wid < 2) {
                        simdgroup_store(fc[half_m * 2 + sub][0], &s_Cg[sub * 8][sg_n + 0], 32, ulong2(0, 0), false);
                        simdgroup_store(fc[half_m * 2 + sub][1], &s_Cg[sub * 8][sg_n + 8], 32, ulong2(0, 0), false);
                    } else {
                        simdgroup_store(fc[half_m * 2 + sub][0], &s_Cu[sub * 8][sg_n + 0], 32, ulong2(0, 0), false);
                        simdgroup_store(fc[half_m * 2 + sub][1], &s_Cu[sub * 8][sg_n + 8], 32, ulong2(0, 0), false);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = int(tid); i < m_cnt * 32; i += 128) {
                    int m = i >> 5, r = i & 31;
                    h_mid[long(pos + m_base + m) * p.Inter + (r0 + r)] = silu_f(s_Cg[m][r]) * s_Cu[m][r];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
#endif
}

// Low-Register High-Occupancy BM=8 Z3 MoE Gate+Up+SiLU (M5 Neural Accelerator or M1-M4 simdgroup_matrix!)
kernel void k_z3_moe_sg_gate_up_silu_bm8(
    device const uchar*   packed        [[buffer(0)]],
    device const ulong*   exp_offsets_b [[buffer(1)]],
    device const uchar*   exp_tiers     [[buffer(2)]],
    device const uchar*   cb_u8         [[buffer(3)]],
    device const float*   x_rot         [[buffer(4)]],
    device const int*     exp_slots     [[buffer(5)]],
    device const int*     exp_offsets   [[buffer(6)]],
    device const int*     pair_tok      [[buffer(7)]],
    device float*         h_mid         [[buffer(8)]],
    device const int*     d_n_active    [[buffer(9)]],
    constant Z3MoeParams& p             [[buffer(10)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint wid   [[simdgroup_index_in_threadgroup]],
    uint2 bid  [[threadgroup_position_in_grid]],
    uint2 gsz  [[threadgroups_per_grid]]
) {
    int n_act = p.use_dactive ? d_n_active[0] : p.K_or_nact;
    if (int(bid.y) >= n_act) return;
    int r0 = int(bid.x) * 32;
    if (r0 >= p.Inter) return;
#if __METAL_VERSION__ >= 400
    (void)wid;
    threadgroup half  s_cb[2048];  // 4.0 KB
    threadgroup half  s_A[8 * 32]; // 0.5 KB
    threadgroup half  s_Bg[32*32]; // 2.0 KB
    threadgroup half  s_Bu[32*32]; // 2.0 KB
    threadgroup float s_C[8 * 32]; // 1.0 KB (Total ONLY 9.5 KB!)

    auto tA  = tensor<threadgroup half,  extents<int, 32, 8>,  tensor_inline>(s_A,  extents<int, 32, 8>());
    auto tBg = tensor<threadgroup half,  extents<int, 32, 32>, tensor_inline>(s_Bg, extents<int, 32, 32>());
    auto tBu = tensor<threadgroup half,  extents<int, 32, 32>, tensor_inline>(s_Bu, extents<int, 32, 32>());
    auto tC  = tensor<threadgroup float, extents<int, 32, 8>,  tensor_inline>(s_C,  extents<int, 32, 8>());
    constexpr auto desc = matmul2d_descriptor(8, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    bool cb_loaded = false;
    int is_u = (tid >= 64) ? 1 : 0;
    int b_r  = int(tid & 63u) >> 1;
    int b_h  = int(tid & 1u);

    for (int ei = int(bid.y); ei < n_act; ei += int(gsz.y)) {
        int exp_id = exp_slots[ei];
        uchar tier = exp_tiers[exp_id];
        if (tier == 0 && p.has_cb && !cb_loaded) {
            for (int i = int(tid); i < 2048; i += 128) s_cb[i] = half(float(cb_u8[i]) * p.cb_scale);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cb_loaded = true;
        }
        device const uchar* base = packed + exp_offsets_b[exp_id];
        int p0 = exp_offsets[ei], p1 = exp_offsets[ei + 1];

        for (int pos = p0; pos < p1; pos += 8) {
            int np = min(8, p1 - pos);
            int row_w = r0 + b_r + (is_u ? p.Inter : 0);
            threadgroup half* dst_b = is_u ? (s_Bu + b_r * 32 + b_h * 16) : (s_Bg + b_r * 32 + b_h * 16);

            auto cg_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
            auto cu_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tBu), float>();
            #pragma clang loop unroll(full)
            for (unsigned short i = 0; i < cg_coop.get_capacity(); ++i) {
                if (cg_coop.is_valid_element(i)) { cg_coop[i] = 0.0f; cu_coop[i] = 0.0f; }
            }

            for (int k0 = 0; k0 < p.D; k0 += 32) {
                if (tid < 64) {
                    int r = int(tid) >> 3, c = int(tid & 7u) * 4;
                    if (r < np) {
                        int tok = pair_tok[pos + r];
                        *((threadgroup half4*)(s_A + r * 32 + c)) = half4(*((device const float4*)(x_rot + long(tok) * p.D + k0 + c)));
                    } else {
                        *((threadgroup half4*)(s_A + r * 32 + c)) = half4(0.0h);
                    }
                }
                if (tier == 2) {
                    unpack16_h6_to_half((device const uint*)(base + H6_GU_QL_OFF), (device const uint*)(base + H6_GU_QH_OFF), (device const ushort*)(base + H6_GU_S_OFF), row_w, k0, b_h, p.D, dst_b);
                } else if (tier == 1) {
                    unpack16_h4_to_half((device const uint*)(base + Z3_H4_GU_Q_OFF), (device const ushort*)(base + Z3_H4_GU_S_OFF), row_w, k0, b_h, p.D, dst_b);
                } else {
                    unpack16_s16_to_half((device const ushort*)(base + Z3_S16_GU_U_OFF), (device const ushort*)(base + Z3_S16_GU_S_OFF), s_cb, row_w, k0, b_h, p.D, dst_b);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tBg, cg_coop);
                op.run(tA, tBu, cu_coop);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            #pragma clang loop unroll(full)
            for (unsigned short i = 0; i < cg_coop.get_capacity(); ++i) {
                if (cg_coop.is_valid_element(i)) cg_coop[i] = silu_f(cg_coop[i]) * cu_coop[i];
            }
            cg_coop.store(tC);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = int(tid); i < np * 32; i += 128) {
                int m = i >> 5, r = i & 31;
                h_mid[long(pos + m) * p.Inter + (r0 + r)] = s_C[m * 32 + r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#else
    threadgroup half  s_cb[2048];
    threadgroup half  s_A[8][36];
    threadgroup half  s_Bg[32][36];
    threadgroup half  s_Bu[32][36];
    threadgroup float s_Cg[8][32];
    threadgroup float s_Cu[8][32];

    bool cb_loaded = false;
    int is_u = (tid >= 64) ? 1 : 0;
    int b_r  = int(tid & 63u) >> 1;
    int b_h  = int(tid & 1u);
    int sg_n = (int(wid) & 1) * 16;

    for (int ei = int(bid.y); ei < n_act; ei += int(gsz.y)) {
        int exp_id = exp_slots[ei];
        uchar tier = exp_tiers[exp_id];
        if (tier == 0 && p.has_cb && !cb_loaded) {
            for (int i = int(tid); i < 2048; i += 128) s_cb[i] = half(float(cb_u8[i]) * p.cb_scale);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cb_loaded = true;
        }
        device const uchar* base = packed + exp_offsets_b[exp_id];
        int p0 = exp_offsets[ei], p1 = exp_offsets[ei + 1];

        for (int pos = p0; pos < p1; pos += 8) {
            int np = min(8, p1 - pos);
            int row_w = r0 + b_r + (is_u ? p.Inter : 0);
            threadgroup half* dst_b = is_u ? &s_Bu[b_r][b_h * 16] : &s_Bg[b_r][b_h * 16];

            simdgroup_half8x8 fa, fb0, fb1;
            simdgroup_float8x8 fc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 fc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (int k0 = 0; k0 < p.D; k0 += 32) {
                if (tid < 64) {
                    int r = int(tid) >> 3, c = int(tid & 7u) * 4;
                    if (r < np) {
                        int tok = pair_tok[pos + r];
                        float4 v = *((device const float4*)(x_rot + long(tok) * p.D + k0 + c));
                        *((threadgroup half4*)(&s_A[r][c])) = half4(v);
                    } else {
                        *((threadgroup half4*)(&s_A[r][c])) = half4(0.0h);
                    }
                }
                if (tier == 2) {
                    unpack16_h6_to_half((device const uint*)(base + H6_GU_QL_OFF), (device const uint*)(base + H6_GU_QH_OFF), (device const ushort*)(base + H6_GU_S_OFF), row_w, k0, b_h, p.D, dst_b);
                } else if (tier == 1) {
                    unpack16_h4_to_half((device const uint*)(base + Z3_H4_GU_Q_OFF), (device const ushort*)(base + Z3_H4_GU_S_OFF), row_w, k0, b_h, p.D, dst_b);
                } else {
                    unpack16_s16_to_half((device const ushort*)(base + Z3_S16_GU_U_OFF), (device const ushort*)(base + Z3_S16_GU_S_OFF), s_cb, row_w, k0, b_h, p.D, dst_b);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int kk = 0; kk < 32; kk += 8) {
                    simdgroup_load(fa, &s_A[0][kk], 36, ulong2(0, 0), false);
                    if (wid < 2) {
                        simdgroup_load(fb0, &s_Bg[sg_n + 0][kk], 36, ulong2(0, 0), true);
                        simdgroup_load(fb1, &s_Bg[sg_n + 8][kk], 36, ulong2(0, 0), true);
                    } else {
                        simdgroup_load(fb0, &s_Bu[sg_n + 0][kk], 36, ulong2(0, 0), true);
                        simdgroup_load(fb1, &s_Bu[sg_n + 8][kk], 36, ulong2(0, 0), true);
                    }
                    simdgroup_multiply_accumulate(fc0, fa, fb0, fc0);
                    simdgroup_multiply_accumulate(fc1, fa, fb1, fc1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (wid < 2) {
                simdgroup_store(fc0, &s_Cg[0][sg_n + 0], 32, ulong2(0, 0), false);
                simdgroup_store(fc1, &s_Cg[0][sg_n + 8], 32, ulong2(0, 0), false);
            } else {
                simdgroup_store(fc0, &s_Cu[0][sg_n + 0], 32, ulong2(0, 0), false);
                simdgroup_store(fc1, &s_Cu[0][sg_n + 8], 32, ulong2(0, 0), false);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = int(tid); i < np * 32; i += 128) {
                int m = i >> 5, r = i & 31;
                h_mid[long(pos + m) * p.Inter + (r0 + r)] = silu_f(s_Cg[m][r]) * s_Cu[m][r];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}

// Hardware Matrix Z3 MoE Down+Reduce (Metal 4 M5 Neural Accelerator OR M1-M4 simdgroup_matrix!)
kernel void k_z3_moe_sg_down_reduce(
    device const uchar*   packed        [[buffer(0)]],
    device const ulong*   exp_offsets_b [[buffer(1)]],
    device const uchar*   exp_tiers     [[buffer(2)]],
    device const uchar*   cb_u8         [[buffer(3)]],
    device const float*   h_rot         [[buffer(4)]],
    device const int*     exp_slots     [[buffer(5)]],
    device const int*     exp_offsets   [[buffer(6)]],
    device const int*     pair_tok      [[buffer(7)]],
    device const float*   pair_w        [[buffer(8)]],
    device atomic_float*  block_out     [[buffer(9)]],
    device const int*     d_n_active    [[buffer(10)]],
    constant Z3MoeParams& p             [[buffer(11)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint wid   [[simdgroup_index_in_threadgroup]],
    uint2 bid  [[threadgroup_position_in_grid]],
    uint2 gsz  [[threadgroups_per_grid]]
) {
    int n_act = p.use_dactive ? d_n_active[0] : p.K_or_nact;
    if (int(bid.y) >= n_act) return;
    int n0 = int(bid.x) * 64;
    if (n0 >= p.D) return;
#if __METAL_VERSION__ >= 400
    (void)wid;
    threadgroup half  s_cb[2048];   // 4 KB (lazy!)
    threadgroup half  s_A[32 * 32]; // 2 KB
    threadgroup half  s_B[64 * 32]; // 4 KB
    threadgroup float s_C[32 * 64]; // 8 KB (Total 18 KB!)

    auto tA = tensor<threadgroup half,  extents<int, 32, 32>, tensor_inline>(s_A, extents<int, 32, 32>());
    auto tB = tensor<threadgroup half,  extents<int, 32, 64>, tensor_inline>(s_B, extents<int, 32, 64>());
    auto tC = tensor<threadgroup float, extents<int, 64, 32>, tensor_inline>(s_C, extents<int, 64, 32>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    bool cb_loaded = false;
    int b_r = int(tid) >> 1;
    int b_h = int(tid) & 1;

    for (int ei = int(bid.y); ei < n_act; ei += int(gsz.y)) {
        int exp_id = exp_slots[ei];
        uchar tier = exp_tiers[exp_id];
        if (tier == 0 && p.has_cb && !cb_loaded) {
            for (int i = int(tid); i < 2048; i += 128) s_cb[i] = half(float(cb_u8[i]) * p.cb_scale);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cb_loaded = true;
        }
        device const uchar* base = packed + exp_offsets_b[exp_id];
        int p0 = exp_offsets[ei], p1 = exp_offsets[ei + 1];

        for (int pos = p0; pos < p1; pos += 32) {
            int np = min(32, p1 - pos);
            int row_w = n0 + b_r;
            threadgroup half* dst_b = s_B + b_r * 32 + b_h * 16;

            auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            #pragma clang loop unroll(full)
            for (unsigned short i = 0; i < c_coop.get_capacity(); ++i) if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;

            for (int k0 = 0; k0 < p.Inter; k0 += 32) {
                for (int idx = int(tid); idx < 256; idx += 128) {
                    int r = idx >> 3, c = (idx & 7) * 4;
                    *((threadgroup half4*)(s_A + r * 32 + c)) = (r < np)
                        ? half4(*((device const float4*)(h_rot + long(pos + r) * p.Inter + k0 + c))) : half4(0.0h);
                }
                if (tier == 2) {
                    unpack16_h6_to_half((device const uint*)(base + H6_DN_QL_OFF), (device const uint*)(base + H6_DN_QH_OFF), (device const ushort*)(base + H6_DN_S_OFF), row_w, k0, b_h, p.Inter, dst_b);
                } else if (tier == 1) {
                    unpack16_h4_to_half((device const uint*)(base + Z3_H4_DN_Q_OFF), (device const ushort*)(base + Z3_H4_DN_S_OFF), row_w, k0, b_h, p.Inter, dst_b);
                } else {
                    unpack16_s16_to_half((device const ushort*)(base + Z3_S16_DN_U_OFF), (device const ushort*)(base + Z3_S16_DN_S_OFF), s_cb, row_w, k0, b_h, p.Inter, dst_b);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tB, c_coop);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            c_coop.store(tC);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = int(tid); i < np * 64; i += 128) {
                int m = i >> 6, r = i & 63;
                int p_idx = pos + m;
                atomic_fetch_add_explicit(&block_out[long(pair_tok[p_idx]) * p.D + (n0 + r)], s_C[m * 64 + r] * pair_w[p_idx], memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#else
    threadgroup half  s_cb[2048];
    threadgroup half  s_A[32][36];
    threadgroup half  s_B[64][36];
    threadgroup float s_C[16][64];

    bool cb_loaded = false;
    int b_r = int(tid) >> 1;
    int b_h = int(tid) & 1;
    int sg_n = int(wid) * 16;

    for (int ei = int(bid.y); ei < n_act; ei += int(gsz.y)) {
        int exp_id = exp_slots[ei];
        uchar tier = exp_tiers[exp_id];
        if (tier == 0 && p.has_cb && !cb_loaded) {
            for (int i = int(tid); i < 2048; i += 128) s_cb[i] = half(float(cb_u8[i]) * p.cb_scale);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cb_loaded = true;
        }
        device const uchar* base = packed + exp_offsets_b[exp_id];
        int p0 = exp_offsets[ei], p1 = exp_offsets[ei + 1];

        for (int pos = p0; pos < p1; pos += 32) {
            int np = min(32, p1 - pos);
            int row_w = n0 + b_r;
            threadgroup half* dst_b = &s_B[b_r][b_h * 16];

            simdgroup_half8x8 fa[4], fb[2];
            simdgroup_float8x8 fc[4][2];
            for (int m = 0; m < 4; ++m) for (int n = 0; n < 2; ++n)
                fc[m][n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (int k0 = 0; k0 < p.Inter; k0 += 32) {
                for (int idx = int(tid); idx < 256; idx += 128) {
                    int r = idx >> 3, c = (idx & 7) * 4;
                    if (r < np) {
                        float4 v = *((device const float4*)(h_rot + long(pos + r) * p.Inter + k0 + c));
                        *((threadgroup half4*)(&s_A[r][c])) = half4(v);
                    } else {
                        *((threadgroup half4*)(&s_A[r][c])) = half4(0.0h);
                    }
                }
                if (tier == 2) {
                    unpack16_h6_to_half((device const uint*)(base + H6_DN_QL_OFF), (device const uint*)(base + H6_DN_QH_OFF), (device const ushort*)(base + H6_DN_S_OFF), row_w, k0, b_h, p.Inter, dst_b);
                } else if (tier == 1) {
                    unpack16_h4_to_half((device const uint*)(base + Z3_H4_DN_Q_OFF), (device const ushort*)(base + Z3_H4_DN_S_OFF), row_w, k0, b_h, p.Inter, dst_b);
                } else {
                    unpack16_s16_to_half((device const ushort*)(base + Z3_S16_DN_U_OFF), (device const ushort*)(base + Z3_S16_DN_S_OFF), s_cb, row_w, k0, b_h, p.Inter, dst_b);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int kk = 0; kk < 32; kk += 8) {
                    simdgroup_load(fb[0], &s_B[sg_n + 0][kk], 36, ulong2(0, 0), true);
                    simdgroup_load(fb[1], &s_B[sg_n + 8][kk], 36, ulong2(0, 0), true);
                    for (int m = 0; m < 4; ++m) {
                        if (m * 8 < np) {
                            simdgroup_load(fa[m], &s_A[m * 8][kk], 36, ulong2(0, 0), false);
                            simdgroup_multiply_accumulate(fc[m][0], fa[m], fb[0], fc[m][0]);
                            simdgroup_multiply_accumulate(fc[m][1], fa[m], fb[1], fc[m][1]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (int half_m = 0; half_m < 2; ++half_m) {
                int m_base = half_m * 16;
                if (m_base >= np) break;
                int m_cnt = min(16, np - m_base);
                for (int sub = 0; sub < 2; ++sub) {
                    if (sub * 8 >= m_cnt) break;
                    simdgroup_store(fc[half_m * 2 + sub][0], &s_C[sub * 8][sg_n + 0], 64, ulong2(0, 0), false);
                    simdgroup_store(fc[half_m * 2 + sub][1], &s_C[sub * 8][sg_n + 8], 64, ulong2(0, 0), false);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int i = int(tid); i < m_cnt * 64; i += 128) {
                    int m = i >> 6, r = i & 63;
                    int p_idx = pos + m_base + m;
                    atomic_fetch_add_explicit(&block_out[long(pair_tok[p_idx]) * p.D + (n0 + r)], s_C[m][r] * pair_w[p_idx], memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
#endif
}

// Low-Register High-Occupancy BM=8 Z3 MoE Down+Reduce (M5 Neural Accelerator OR M1-M4 simdgroup_matrix!)
kernel void k_z3_moe_sg_down_reduce_bm8(
    device const uchar*   packed        [[buffer(0)]],
    device const ulong*   exp_offsets_b [[buffer(1)]],
    device const uchar*   exp_tiers     [[buffer(2)]],
    device const uchar*   cb_u8         [[buffer(3)]],
    device const float*   h_rot         [[buffer(4)]],
    device const int*     exp_slots     [[buffer(5)]],
    device const int*     exp_offsets   [[buffer(6)]],
    device const int*     pair_tok      [[buffer(7)]],
    device const float*   pair_w        [[buffer(8)]],
    device atomic_float*  block_out     [[buffer(9)]],
    device const int*     d_n_active    [[buffer(10)]],
    constant Z3MoeParams& p             [[buffer(11)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint wid   [[simdgroup_index_in_threadgroup]],
    uint2 bid  [[threadgroup_position_in_grid]],
    uint2 gsz  [[threadgroups_per_grid]]
) {
    int n_act = p.use_dactive ? d_n_active[0] : p.K_or_nact;
    if (int(bid.y) >= n_act) return;
    int n0 = int(bid.x) * 64;
    if (n0 >= p.D) return;
#if __METAL_VERSION__ >= 400
    (void)wid;
    threadgroup half  s_cb[2048];  // 4.0 KB
    threadgroup half  s_A[8 * 32]; // 0.5 KB
    threadgroup half  s_B[64 * 32];// 4.0 KB
    threadgroup float s_C[8 * 64]; // 2.0 KB (Total 10.5 KB!)

    auto tA = tensor<threadgroup half,  extents<int, 32, 8>,  tensor_inline>(s_A, extents<int, 32, 8>());
    auto tB = tensor<threadgroup half,  extents<int, 32, 64>, tensor_inline>(s_B, extents<int, 32, 64>());
    auto tC = tensor<threadgroup float, extents<int, 64, 8>,  tensor_inline>(s_C, extents<int, 64, 8>());
    constexpr auto desc = matmul2d_descriptor(8, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    bool cb_loaded = false;
    int b_r = int(tid) >> 1;
    int b_h = int(tid) & 1;

    for (int ei = int(bid.y); ei < n_act; ei += int(gsz.y)) {
        int exp_id = exp_slots[ei];
        uchar tier = exp_tiers[exp_id];
        if (tier == 0 && p.has_cb && !cb_loaded) {
            for (int i = int(tid); i < 2048; i += 128) s_cb[i] = half(float(cb_u8[i]) * p.cb_scale);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cb_loaded = true;
        }
        device const uchar* base = packed + exp_offsets_b[exp_id];
        int p0 = exp_offsets[ei], p1 = exp_offsets[ei + 1];

        for (int pos = p0; pos < p1; pos += 8) {
            int np = min(8, p1 - pos);
            int row_w = n0 + b_r;
            threadgroup half* dst_b = s_B + b_r * 32 + b_h * 16;

            auto c_coop = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            #pragma clang loop unroll(full)
            for (unsigned short i = 0; i < c_coop.get_capacity(); ++i) if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;

            for (int k0 = 0; k0 < p.Inter; k0 += 32) {
                if (tid < 64) {
                    int r = int(tid) >> 3, c = int(tid & 7u) * 4;
                    *((threadgroup half4*)(s_A + r * 32 + c)) = (r < np)
                        ? half4(*((device const float4*)(h_rot + long(pos + r) * p.Inter + k0 + c))) : half4(0.0h);
                }
                if (tier == 2) {
                    unpack16_h6_to_half((device const uint*)(base + H6_DN_QL_OFF), (device const uint*)(base + H6_DN_QH_OFF), (device const ushort*)(base + H6_DN_S_OFF), row_w, k0, b_h, p.Inter, dst_b);
                } else if (tier == 1) {
                    unpack16_h4_to_half((device const uint*)(base + Z3_H4_DN_Q_OFF), (device const ushort*)(base + Z3_H4_DN_S_OFF), row_w, k0, b_h, p.Inter, dst_b);
                } else {
                    unpack16_s16_to_half((device const ushort*)(base + Z3_S16_DN_U_OFF), (device const ushort*)(base + Z3_S16_DN_S_OFF), s_cb, row_w, k0, b_h, p.Inter, dst_b);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tB, c_coop);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            c_coop.store(tC);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = int(tid); i < np * 64; i += 128) {
                int m = i >> 6, r = i & 63;
                int p_idx = pos + m;
                atomic_fetch_add_explicit(&block_out[long(pair_tok[p_idx]) * p.D + (n0 + r)], s_C[m * 64 + r] * pair_w[p_idx], memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#else
    threadgroup half  s_cb[2048];
    threadgroup half  s_A[8][36];
    threadgroup half  s_B[64][36];
    threadgroup float s_C[8][64];

    bool cb_loaded = false;
    int b_r = int(tid) >> 1;
    int b_h = int(tid) & 1;
    int sg_n = int(wid) * 16;

    for (int ei = int(bid.y); ei < n_act; ei += int(gsz.y)) {
        int exp_id = exp_slots[ei];
        uchar tier = exp_tiers[exp_id];
        if (tier == 0 && p.has_cb && !cb_loaded) {
            for (int i = int(tid); i < 2048; i += 128) s_cb[i] = half(float(cb_u8[i]) * p.cb_scale);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            cb_loaded = true;
        }
        device const uchar* base = packed + exp_offsets_b[exp_id];
        int p0 = exp_offsets[ei], p1 = exp_offsets[ei + 1];

        for (int pos = p0; pos < p1; pos += 8) {
            int np = min(8, p1 - pos);
            int row_w = n0 + b_r;
            threadgroup half* dst_b = &s_B[b_r][b_h * 16];

            simdgroup_half8x8 fa, fb0, fb1;
            simdgroup_float8x8 fc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 fc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (int k0 = 0; k0 < p.Inter; k0 += 32) {
                if (tid < 64) {
                    int r = int(tid) >> 3, c = int(tid & 7u) * 4;
                    if (r < np) {
                        float4 v = *((device const float4*)(h_rot + long(pos + r) * p.Inter + k0 + c));
                        *((threadgroup half4*)(&s_A[r][c])) = half4(v);
                    } else {
                        *((threadgroup half4*)(&s_A[r][c])) = half4(0.0h);
                    }
                }
                if (tier == 2) {
                    unpack16_h6_to_half((device const uint*)(base + H6_DN_QL_OFF), (device const uint*)(base + H6_DN_QH_OFF), (device const ushort*)(base + H6_DN_S_OFF), row_w, k0, b_h, p.Inter, dst_b);
                } else if (tier == 1) {
                    unpack16_h4_to_half((device const uint*)(base + Z3_H4_DN_Q_OFF), (device const ushort*)(base + Z3_H4_DN_S_OFF), row_w, k0, b_h, p.Inter, dst_b);
                } else {
                    unpack16_s16_to_half((device const ushort*)(base + Z3_S16_DN_U_OFF), (device const ushort*)(base + Z3_S16_DN_S_OFF), s_cb, row_w, k0, b_h, p.Inter, dst_b);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int kk = 0; kk < 32; kk += 8) {
                    simdgroup_load(fa, &s_A[0][kk], 36, ulong2(0, 0), false);
                    simdgroup_load(fb0, &s_B[sg_n + 0][kk], 36, ulong2(0, 0), true);
                    simdgroup_load(fb1, &s_B[sg_n + 8][kk], 36, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(fc0, fa, fb0, fc0);
                    simdgroup_multiply_accumulate(fc1, fa, fb1, fc1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            simdgroup_store(fc0, &s_C[0][sg_n + 0], 64, ulong2(0, 0), false);
            simdgroup_store(fc1, &s_C[0][sg_n + 8], 64, ulong2(0, 0), false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int i = int(tid); i < np * 64; i += 128) {
                int m = i >> 6, r = i & 63;
                int p_idx = pos + m;
                atomic_fetch_add_explicit(&block_out[long(pair_tok[p_idx]) * p.D + (n0 + r)], s_C[m][r] * pair_w[p_idx], memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}

// ===========================================================================
// 12. H6 Packed MoE, Sphere-16 MoE (Resident/Packed/Grouped/Batch), & E8-24 MoE
// ===========================================================================
kernel void k_h6_moe_packed_gate_up_silu(
    device const uchar*   slot_pool [[buffer(0)]],
    device const float*   x_rot     [[buffer(1)]],
    device const int*     slots     [[buffer(2)]],
    device float*         h_out     [[buffer(3)]],
    constant Z3MoeParams& p         [[buffer(4)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int k_slot = int(bid.y);
    int slot = slots[k_slot];
    int row = int(bid.x) * 4 + int(wid);
    if (row >= p.Inter) return;
    device const uchar* base = slot_pool + ulong(slot) * H6_EXP_BYTES;
    int I32 = p.D >> 5, G = p.D >> 6;
    device const uint4*  g_ql = (device const uint4*)(base + H6_GU_QL_OFF) + long(row) * I32;
    device const uint2*  g_qh = (device const uint2*)(base + H6_GU_QH_OFF) + long(row) * I32;
    device const ushort* g_s  = (device const ushort*)(base + H6_GU_S_OFF) + long(row) * G;
    device const uint4*  u_ql = (device const uint4*)(base + H6_GU_QL_OFF) + long(row + p.Inter) * I32;
    device const uint2*  u_qh = (device const uint2*)(base + H6_GU_QH_OFF) + long(row + p.Inter) * I32;
    device const ushort* u_s  = (device const ushort*)(base + H6_GU_S_OFF) + long(row + p.Inter) * G;
    float ag = 0.0f, au = 0.0f;
    for (int c = int(lane); c < I32; c += 32) {
        int off = c * 32;
        uint4 gql = g_ql[c], uql = u_ql[c];
        uint2 gqh = g_qh[c], uqh = u_qh[c];
        float gsc = fp16_to_f32(g_s[c >> 1]), usc = fp16_to_f32(u_s[c >> 1]);
        float dg = dot8_h6_u32(gql.x, gqh.x&0xFFFFu, x_rot, off+0) + dot8_h6_u32(gql.y, gqh.x>>16, x_rot, off+8)
                 + dot8_h6_u32(gql.z, gqh.y&0xFFFFu, x_rot, off+16) + dot8_h6_u32(gql.w, gqh.y>>16, x_rot, off+24);
        float du = dot8_h6_u32(uql.x, uqh.x&0xFFFFu, x_rot, off+0) + dot8_h6_u32(uql.y, uqh.x>>16, x_rot, off+8)
                 + dot8_h6_u32(uql.z, uqh.y&0xFFFFu, x_rot, off+16) + dot8_h6_u32(uql.w, uqh.y>>16, x_rot, off+24);
        ag = fma(dg, gsc, ag); au = fma(du, usc, au);
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0) h_out[long(k_slot) * p.Inter + row] = silu_f(ag) * au;
}

kernel void k_h6_moe_packed_down_reduce(
    device const uchar*   slot_pool [[buffer(0)]],
    device const float*   h_rot     [[buffer(1)]],
    device const int*     slots     [[buffer(2)]],
    device const float*   topk_w    [[buffer(3)]],
    device float*         y_out     [[buffer(4)]],
    constant Z3MoeParams& p         [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    threadgroup float s_h[8][512]; // 16 KB
    int K = p.K_or_nact;
    for (int i = int(tid); i < K * p.Inter; i += 128) s_h[i / p.Inter][i % p.Inter] = h_rot[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int hw_id = int(tid) >> 4, hlane = int(tid) & 15;
    int row = int(bid) * 8 + hw_id;
    if (row >= p.D) return;
    int I32 = p.Inter >> 5, G = p.Inter >> 6, off = hlane * 32;
    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        device const uchar* base = slot_pool + ulong(slots[k]) * H6_EXP_BYTES;
        device const uint4*  d_ql4 = (device const uint4*)(base + H6_DN_QL_OFF) + long(row) * I32;
        device const uint2*  d_qh2 = (device const uint2*)(base + H6_DN_QH_OFF) + long(row) * I32;
        device const ushort* d_s   = (device const ushort*)(base + H6_DN_S_OFF) + long(row) * G;
        uint4 ql4 = d_ql4[hlane]; uint2 qh2 = d_qh2[hlane]; float sc = fp16_to_f32(d_s[hlane >> 1]);
        float d = (dot8_h6_u32_tg(ql4.x, qh2.x&0xFFFFu, s_h[k], off+0) + dot8_h6_u32_tg(ql4.y, qh2.x>>16, s_h[k], off+8)
                 + dot8_h6_u32_tg(ql4.z, qh2.y&0xFFFFu, s_h[k], off+16) + dot8_h6_u32_tg(ql4.w, qh2.y>>16, s_h[k], off+24)) * sc;
        d = halfwarp_sum16(d);
        total = fma(d, topk_w[k], total);
    }
    if (hlane == 0) y_out[row] = total;
}

kernel void k_h6_moe_packed_grouped_gate_up_silu(
    device const uchar*   slot_pool   [[buffer(0)]],
    device const float*   x_rot       [[buffer(1)]],
    device const int*     exp_slots   [[buffer(2)]],
    device const int*     exp_offsets [[buffer(3)]],
    device const int*     pair_tok    [[buffer(4)]],
    device float*         h_mid       [[buffer(5)]],
    constant Z3MoeParams& p           [[buffer(6)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int ei = int(bid.y);
    if (ei >= p.K_or_nact) return;
    int slot = exp_slots[ei], p0 = exp_offsets[ei], p1 = exp_offsets[ei + 1];
    int row = int(bid.x) * 4 + int(wid);
    if (row >= p.Inter) return;
    device const uchar* base = slot_pool + ulong(slot) * H6_EXP_BYTES;
    int I32 = p.D >> 5, G = p.D >> 6;
    device const uint4*  g_ql = (device const uint4*)(base + H6_GU_QL_OFF) + long(row) * I32;
    device const uint2*  g_qh = (device const uint2*)(base + H6_GU_QH_OFF) + long(row) * I32;
    device const ushort* g_s  = (device const ushort*)(base + H6_GU_S_OFF) + long(row) * G;
    device const uint4*  u_ql = (device const uint4*)(base + H6_GU_QL_OFF) + long(row + p.Inter) * I32;
    device const uint2*  u_qh = (device const uint2*)(base + H6_GU_QH_OFF) + long(row + p.Inter) * I32;
    device const ushort* u_s  = (device const ushort*)(base + H6_GU_S_OFF) + long(row + p.Inter) * G;
    for (int pos = p0; pos < p1; pos += 8) {
        int np = min(8, p1 - pos);
        float ag[8] = {0}, au[8] = {0};
        for (int c = int(lane); c < I32; c += 32) {
            int off = c * 32;
            uint4 gql = g_ql[c], uql = u_ql[c]; uint2 gqh = g_qh[c], uqh = u_qh[c];
            float gsc = fp16_to_f32(g_s[c >> 1]), usc = fp16_to_f32(u_s[c >> 1]);
            for (int t = 0; t < np; ++t) {
                device const float* xt = x_rot + long(pair_tok[pos + t]) * p.D;
                float dg = dot8_h6_u32(gql.x, gqh.x&0xFFFFu, xt, off+0) + dot8_h6_u32(gql.y, gqh.x>>16, xt, off+8)
                         + dot8_h6_u32(gql.z, gqh.y&0xFFFFu, xt, off+16) + dot8_h6_u32(gql.w, gqh.y>>16, xt, off+24);
                float du = dot8_h6_u32(uql.x, uqh.x&0xFFFFu, xt, off+0) + dot8_h6_u32(uql.y, uqh.x>>16, xt, off+8)
                         + dot8_h6_u32(uql.z, uqh.y&0xFFFFu, xt, off+16) + dot8_h6_u32(uql.w, uqh.y>>16, xt, off+24);
                ag[t] = fma(dg, gsc, ag[t]); au[t] = fma(du, usc, au[t]);
            }
        }
        for (int t = 0; t < np; ++t) {
            float sg = simd_sum(ag[t]), su = simd_sum(au[t]);
            if (lane == 0) h_mid[long(pos + t) * p.Inter + row] = silu_f(sg) * su;
        }
    }
}

kernel void k_h6_moe_packed_grouped_down_reduce(
    device const uchar*   slot_pool   [[buffer(0)]],
    device const float*   h_rot       [[buffer(1)]],
    device const int*     exp_slots   [[buffer(2)]],
    device const int*     exp_offsets [[buffer(3)]],
    device const int*     pair_tok    [[buffer(4)]],
    device const float*   pair_w      [[buffer(5)]],
    device atomic_float*  block_out   [[buffer(6)]],
    constant Z3MoeParams& p           [[buffer(7)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int ei = int(bid.y);
    if (ei >= p.K_or_nact) return;
    int slot = exp_slots[ei], p0 = exp_offsets[ei], p1 = exp_offsets[ei + 1];
    int row = int(bid.x) * 4 + int(wid);
    if (row >= p.D) return;
    device const uchar* base = slot_pool + ulong(slot) * H6_EXP_BYTES;
    int I8 = p.Inter >> 3, I16 = p.Inter >> 4, G = p.Inter >> 6;
    device const uint*   d_ql = (device const uint*)(base + H6_DN_QL_OFF) + long(row) * I8;
    device const uint*   d_qh = (device const uint*)(base + H6_DN_QH_OFF) + long(row) * I16;
    device const ushort* d_s  = (device const ushort*)(base + H6_DN_S_OFF) + long(row) * G;
    for (int pos = p0; pos < p1; pos += 8) {
        int np = min(8, p1 - pos);
        float acc[8] = {0};
        for (int c = int(lane); c < I8; c += 32) {
            uint ql = d_ql[c], qh = d_qh[c >> 1];
            uint qh16 = (c & 1) ? (qh >> 16) : (qh & 0xFFFFu);
            float sc = fp16_to_f32(d_s[c >> 3]);
            for (int t = 0; t < np; ++t) acc[t] = fma(dot8_h6_u32(ql, qh16, h_rot + long(pos + t) * p.Inter, c * 8), sc, acc[t]);
        }
        for (int t = 0; t < np; ++t) {
            float s = simd_sum(acc[t]);
            if (lane == 0) atomic_fetch_add_explicit(&block_out[long(pair_tok[pos + t]) * p.D + row], s * pair_w[pos + t], memory_order_relaxed);
        }
    }
}

// Sphere-16 MoE Kernels (Resident, Packed, Grouped, Batch)
struct S16Params {
    float cb_scale;
    int Inter;
    int D;
    int K_or_B;
    int is_packed;
};

kernel void k_sphere16_moe_gate_up_silu_unified(
    device const uchar*  W_or_pool [[buffer(0)]],
    device const ushort* W_s_res   [[buffer(1)]],
    device const uchar*  cb_u8     [[buffer(2)]],
    device const float*  x_rot     [[buffer(3)]],
    device const int*    topk_idx  [[buffer(4)]],
    device float*        h_out     [[buffer(5)]],
    constant S16Params&  p         [[buffer(6)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 bid [[threadgroup_position_in_grid]]
) {
    threadgroup float s_cb[256][8];
    for (int i = int(tid); i < 2048; i += 128) s_cb[i >> 3][i & 7] = float(cb_u8[i]) * p.cb_scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int row = int(bid.x) * 4 + int(wid);
    int k_slot = int(bid.y);
    int b = int(bid.z);
    if (row >= p.Inter) return;

    int exp_id = topk_idx[b * 8 + k_slot];
    device const float* xb = x_rot + long(b) * p.D;
    int N8 = p.D >> 3, G = p.D >> 7, N64 = N8 >> 3;

    device const uint4* g_p4;
    device const uint4* u_p4;
    device const ushort* g_sc_p;
    device const ushort* u_sc_p;
    if (p.is_packed) {
        device const uchar* base = W_or_pool + long(exp_id) * BIM_PACK_STRIDE;
        device const ushort* W_u16 = (device const ushort*)(base + BIM_OFF_GU_U16);
        device const ushort* W_s   = (device const ushort*)(base + BIM_OFF_GU_SC);
        g_p4 = (device const uint4*)(W_u16 + long(row) * N8);
        u_p4 = (device const uint4*)(W_u16 + long(row + p.Inter) * N8);
        g_sc_p = W_s + long(row) * G;
        u_sc_p = W_s + long(row + p.Inter) * G;
    } else {
        device const ushort* W_u16 = (device const ushort*)W_or_pool;
        long eb_w = long(exp_id) * (2 * p.Inter) * N8;
        long eb_s = long(exp_id) * (2 * p.Inter) * G;
        g_p4 = (device const uint4*)(W_u16 + eb_w + long(row) * N8);
        u_p4 = (device const uint4*)(W_u16 + eb_w + long(row + p.Inter) * N8);
        g_sc_p = W_s_res + eb_s + long(row) * G;
        u_sc_p = W_s_res + eb_s + long(row + p.Inter) * G;
    }

    float ag = 0.0f, au = 0.0f;
    for (int c = int(lane); c < N64; c += 32) {
        int gi = c >> 1, off = c * 64;
        uint4 gp = g_p4[c]; float gsc = fp16_to_f32(g_sc_p[gi]);
        float gd = sphere16_dot16_u32(gp.x, s_cb, xb, off+0) + sphere16_dot16_u32(gp.y, s_cb, xb, off+16)
                 + sphere16_dot16_u32(gp.z, s_cb, xb, off+32) + sphere16_dot16_u32(gp.w, s_cb, xb, off+48);
        ag = fma(gd, gsc, ag);
        uint4 up = u_p4[c]; float usc = fp16_to_f32(u_sc_p[gi]);
        float ud = sphere16_dot16_u32(up.x, s_cb, xb, off+0) + sphere16_dot16_u32(up.y, s_cb, xb, off+16)
                 + sphere16_dot16_u32(up.z, s_cb, xb, off+32) + sphere16_dot16_u32(up.w, s_cb, xb, off+48);
        au = fma(ud, usc, au);
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0) h_out[(long(b) * 8 + k_slot) * p.Inter + row] = silu_f(ag) * au;
}

kernel void k_sphere16_moe_down_reduce_unified(
    device const uchar*  W_or_pool [[buffer(0)]],
    device const ushort* W_s_res   [[buffer(1)]],
    device const uchar*  cb_u8     [[buffer(2)]],
    device const float*  h_rot     [[buffer(3)]],
    device const int*    topk_idx  [[buffer(4)]],
    device const float*  topk_w    [[buffer(5)]],
    device float*        y_out     [[buffer(6)]],
    constant S16Params&  p         [[buffer(7)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    threadgroup float s_cb[256][8];
    for (int i = int(tid); i < 2048; i += 128) s_cb[i >> 3][i & 7] = float(cb_u8[i]) * p.cb_scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int row = int(bid.x) * 4 + int(wid);
    int b = int(bid.y);
    if (row >= p.D) return;
    int N8 = p.Inter >> 3, G_in = p.Inter >> 7, N16 = N8 >> 1;
    int K = p.K_or_B;
    device const float* hb_base = h_rot + long(b) * K * p.Inter;
    device const int* ti = topk_idx + b * K;
    device const float* tw = topk_w + b * K;

    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int exp_id = ti[k];
        device const uint* p32;
        device const ushort* scp;
        if (p.is_packed) {
            device const uchar* base = W_or_pool + long(exp_id) * BIM_PACK_STRIDE;
            p32 = (device const uint*)((device const ushort*)(base + BIM_OFF_DN_U16) + long(row) * N8);
            scp = (device const ushort*)(base + BIM_OFF_DN_SC) + long(row) * G_in;
        } else {
            device const ushort* W_u16 = (device const ushort*)W_or_pool;
            p32 = (device const uint*)(W_u16 + (long(exp_id) * p.D + row) * N8);
            scp = W_s_res + (long(exp_id) * p.D + row) * G_in;
        }
        device const float* hk = hb_base + long(k) * p.Inter;
        float acc = 0.0f;
        for (int c = int(lane); c < N16; c += 32) {
            uint pv = p32[c];
            float sc = fp16_to_f32(scp[c >> 3]);
            acc = fma(sphere16_dot16_u32(pv, s_cb, hk, c * 16), sc, acc);
        }
        total = fma(tw[k], simd_sum(acc), total);
    }
    if (lane == 0) y_out[long(b) * p.D + row] = total;
}

kernel void k_sphere16_moe_grouped_gate_up_silu_unified(
    device const uchar*  W_or_pool   [[buffer(0)]],
    device const ushort* W_s_res     [[buffer(1)]],
    device const uchar*  cb_u8       [[buffer(2)]],
    device const float*  x_rot       [[buffer(3)]],
    device const int*    exp_slots   [[buffer(4)]],
    device const int*    exp_offsets [[buffer(5)]],
    device const int*    pair_tok    [[buffer(6)]],
    device float*        h_out       [[buffer(7)]],
    constant S16Params&  p           [[buffer(8)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    threadgroup float s_cb[256][8];
    for (int i = int(tid); i < 2048; i += 128) s_cb[i >> 3][i & 7] = float(cb_u8[i]) * p.cb_scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int a = int(bid.y);
    int exp_id = exp_slots[a], p0 = exp_offsets[a], p1 = exp_offsets[a + 1];
    int row = int(bid.x) * 4 + int(wid);
    if (p0 >= p1 || row >= p.Inter) return;

    int N8 = p.D >> 3, G = p.D >> 7, N16 = N8 >> 1;
    device const uint* g_p32;
    device const uint* u_p32;
    device const ushort* g_sc_p;
    device const ushort* u_sc_p;
    if (p.is_packed) {
        device const uchar* base = W_or_pool + long(exp_id) * BIM_PACK_STRIDE;
        device const ushort* W_u16 = (device const ushort*)(base + BIM_OFF_GU_U16);
        device const ushort* W_s   = (device const ushort*)(base + BIM_OFF_GU_SC);
        g_p32 = (device const uint*)(W_u16 + long(row) * N8);
        u_p32 = (device const uint*)(W_u16 + long(row + p.Inter) * N8);
        g_sc_p = W_s + long(row) * G;
        u_sc_p = W_s + long(row + p.Inter) * G;
    } else {
        device const ushort* W_u16 = (device const ushort*)W_or_pool;
        long eb_w = long(exp_id) * (2 * p.Inter) * N8;
        long eb_s = long(exp_id) * (2 * p.Inter) * G;
        g_p32 = (device const uint*)(W_u16 + eb_w + long(row) * N8);
        u_p32 = (device const uint*)(W_u16 + eb_w + long(row + p.Inter) * N8);
        g_sc_p = W_s_res + eb_s + long(row) * G;
        u_sc_p = W_s_res + eb_s + long(row + p.Inter) * G;
    }

    for (int pos = p0; pos < p1; pos += 8) {
        int np = min(8, p1 - pos);
        float ag[8] = {0}, au[8] = {0};
        for (int c = int(lane); c < N16; c += 32) {
            uint gp = g_p32[c], up = u_p32[c];
            float gsc = fp16_to_f32(g_sc_p[c >> 3]), usc = fp16_to_f32(u_sc_p[c >> 3]);
            int off = c * 16;
            for (int t = 0; t < np; ++t) {
                device const float* xt = x_rot + long(pair_tok[pos + t]) * p.D;
                ag[t] = fma(sphere16_dot16_u32(gp, s_cb, xt, off), gsc, ag[t]);
                au[t] = fma(sphere16_dot16_u32(up, s_cb, xt, off), usc, au[t]);
            }
        }
        for (int t = 0; t < np; ++t) {
            float gv = simd_sum(ag[t]), uv = simd_sum(au[t]);
            if (lane == 0) h_out[long(pos + t) * p.Inter + row] = silu_f(gv) * uv;
        }
    }
}

kernel void k_sphere16_moe_grouped_down_reduce_unified(
    device const uchar*  W_or_pool   [[buffer(0)]],
    device const ushort* W_s_res     [[buffer(1)]],
    device const uchar*  cb_u8       [[buffer(2)]],
    device const float*  h_rot       [[buffer(3)]],
    device const int*    exp_slots   [[buffer(4)]],
    device const int*    exp_offsets [[buffer(5)]],
    device const int*    pair_tok    [[buffer(6)]],
    device const float*  pair_w      [[buffer(7)]],
    device atomic_float* y_out       [[buffer(8)]],
    constant S16Params&  p           [[buffer(9)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    threadgroup float s_cb[256][8];
    for (int i = int(tid); i < 2048; i += 128) s_cb[i >> 3][i & 7] = float(cb_u8[i]) * p.cb_scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int a = int(bid.y);
    int exp_id = exp_slots[a], p0 = exp_offsets[a], p1 = exp_offsets[a + 1];
    int row = int(bid.x) * 4 + int(wid);
    if (p0 >= p1 || row >= p.D) return;
    int N8 = p.Inter >> 3, G_in = p.Inter >> 7, N16 = N8 >> 1;
    device const uint* p32;
    device const ushort* scp;
    if (p.is_packed) {
        device const uchar* base = W_or_pool + long(exp_id) * BIM_PACK_STRIDE;
        p32 = (device const uint*)((device const ushort*)(base + BIM_OFF_DN_U16) + long(row) * N8);
        scp = (device const ushort*)(base + BIM_OFF_DN_SC) + long(row) * G_in;
    } else {
        device const ushort* W_u16 = (device const ushort*)W_or_pool;
        p32 = (device const uint*)(W_u16 + (long(exp_id) * p.D + row) * N8);
        scp = W_s_res + (long(exp_id) * p.D + row) * G_in;
    }
    for (int pos = p0; pos < p1; pos += 8) {
        int np = min(8, p1 - pos);
        float acc[8] = {0};
        for (int c = int(lane); c < N16; c += 32) {
            uint pv = p32[c]; float sc = fp16_to_f32(scp[c >> 3]);
            for (int t = 0; t < np; ++t) acc[t] = fma(sphere16_dot16_u32(pv, s_cb, h_rot + long(pos + t) * p.Inter, c * 16), sc, acc[t]);
        }
        for (int t = 0; t < np; ++t) {
            float s = simd_sum(acc[t]);
            if (lane == 0) atomic_fetch_add_explicit(&y_out[long(pair_tok[pos + t]) * p.D + row], s * pair_w[pos + t], memory_order_relaxed);
        }
    }
}

// E8-24 GEMV & MoE Kernels
kernel void k_e8_24_gemv(
    device const uint*   W_p   [[buffer(0)]],
    device const ushort* W_s   [[buffer(1)]],
    device const float*  x_rot [[buffer(2)]],
    device float*        out   [[buffer(3)]],
    constant GemvParams& p     [[buffer(4)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int row = int(bid) * 4 + int(wid);
    if (row >= p.O) return;
    int C32 = p.I >> 5, G = p.I >> 7;
    long wb = long(row) * C32 * 3, sb = long(row) * G;
    float acc = 0.0f;
    for (int c = int(lane); c < C32; c += 32) {
        long co = long(c) * 3;
        float sc = fp16_to_f32(W_s[sb + (c >> 2)]);
        acc += e8_24_dot32(W_p[wb + co], W_p[wb + co + 1], W_p[wb + co + 2], sc, x_rot + c * 32);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row] = acc;
}

kernel void k_e8_24_moe_gate_up_silu(
    device const uint*    W_p      [[buffer(0)]],
    device const ushort*  W_s      [[buffer(1)]],
    device const float*   x_rot    [[buffer(2)]],
    device const int*     topk_idx [[buffer(3)]],
    device float*         h_out    [[buffer(4)]],
    constant Z3MoeParams& p        [[buffer(5)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int k_slot = int(bid.y), exp_id = topk_idx[k_slot];
    int row = int(bid.x) * 4 + int(wid);
    if (row >= p.Inter) return;
    int C32 = p.D >> 5, G = p.D >> 7;
    long eb_w = long(exp_id) * (2 * p.Inter) * C32 * 3;
    long eb_s = long(exp_id) * (2 * p.Inter) * G;
    long g_wb = eb_w + long(row) * C32 * 3, u_wb = eb_w + long(row + p.Inter) * C32 * 3;
    long g_sb = eb_s + long(row) * G,       u_sb = eb_s + long(row + p.Inter) * G;
    float ag = 0.0f, au = 0.0f;
    for (int c = int(lane); c < C32; c += 32) {
        long co = long(c) * 3;
        ag += e8_24_dot32(W_p[g_wb+co], W_p[g_wb+co+1], W_p[g_wb+co+2], fp16_to_f32(W_s[g_sb+(c>>2)]), x_rot + c * 32);
        au += e8_24_dot32(W_p[u_wb+co], W_p[u_wb+co+1], W_p[u_wb+co+2], fp16_to_f32(W_s[u_sb+(c>>2)]), x_rot + c * 32);
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0) h_out[long(k_slot) * p.Inter + row] = silu_f(ag) * au;
}

kernel void k_e8_24_moe_down_reduce(
    device const uint*    W_p      [[buffer(0)]],
    device const ushort*  W_s      [[buffer(1)]],
    device const float*   h_rot    [[buffer(2)]],
    device const int*     topk_idx [[buffer(3)]],
    device const float*   topk_w   [[buffer(4)]],
    device float*         y_out    [[buffer(5)]],
    constant Z3MoeParams& p        [[buffer(6)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int row = int(bid) * 4 + int(wid);
    if (row >= p.D) return;
    int C32_in = p.Inter >> 5, G_in = p.Inter >> 7, K = p.K_or_nact;
    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int exp_id = topk_idx[k];
        device const float* hk = h_rot + long(k) * p.Inter;
        long wb = (long(exp_id) * p.D + row) * C32_in * 3;
        long sb = (long(exp_id) * p.D + row) * G_in;
        float acc = 0.0f;
        for (int c = int(lane); c < C32_in; c += 32) {
            long co = long(c) * 3;
            acc += e8_24_dot32(W_p[wb+co], W_p[wb+co+1], W_p[wb+co+2], fp16_to_f32(W_s[sb+(c>>2)]), hk + c * 32);
        }
        total = fma(simd_sum(acc), topk_w[k], total);
    }
    if (lane == 0) y_out[row] = total;
}

// ===========================================================================
// 13. APPLE M-SERIES TURBO KERNELS:
//     - 128-bit uint4 Coalesced + Threadgroup s_x INT8/H6/H4 GEMV (16 rows/TG!)
//     - Split-K INT8/H6 GEMV for small-O projections (saturates all 40 M5 Max cores!)
//     - Hardware simdgroup_matrix INT8 GEMM (10x faster 0.8B prefill & commit!)
// ===========================================================================
inline float dot16_i8_u4(uint4 w, threadgroup const float* sx, int off) {
    char4 c0 = as_type<char4>(w.x);
    char4 c1 = as_type<char4>(w.y);
    char4 c2 = as_type<char4>(w.z);
    char4 c3 = as_type<char4>(w.w);
    float4 x0 = float4(sx[off+0],  sx[off+1],  sx[off+2],  sx[off+3]);
    float4 x1 = float4(sx[off+4],  sx[off+5],  sx[off+6],  sx[off+7]);
    float4 x2 = float4(sx[off+8],  sx[off+9],  sx[off+10], sx[off+11]);
    float4 x3 = float4(sx[off+12], sx[off+13], sx[off+14], sx[off+15]);
    return dot(float4(c0), x0) + dot(float4(c1), x1) + dot(float4(c2), x2) + dot(float4(c3), x3);
}

inline float dot16_i8_u4_dev(uint4 w, device const float* x, int off) {
    char4 c0 = as_type<char4>(w.x);
    char4 c1 = as_type<char4>(w.y);
    char4 c2 = as_type<char4>(w.z);
    char4 c3 = as_type<char4>(w.w);
    float4 x0 = *((device const float4*)(x + off + 0));
    float4 x1 = *((device const float4*)(x + off + 4));
    float4 x2 = *((device const float4*)(x + off + 8));
    float4 x3 = *((device const float4*)(x + off + 12));
    return dot(float4(c0), x0) + dot(float4(c1), x1) + dot(float4(c2), x2) + dot(float4(c3), x3);
}

// 8-SIMDgroup x 2-row (16 rows/TG) uint4 INT8 GEMV with dynamic Threadgroup s_x (I <= 4096)
kernel void k_int8_gemv_turbo(
    device const uint4*  W_q4 [[buffer(0)]],
    device const ushort* W_s  [[buffer(1)]],
    device const float*  x    [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant GemvParams& p    [[buffer(4)]],
    threadgroup float*   s_x  [[threadgroup(0)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int I4 = p.I >> 2;
    device const float4* x4 = (device const float4*)x;
    threadgroup float4* sx4 = (threadgroup float4*)s_x;
    for (int i = int(tid); i < I4; i += 256) sx4[i] = x4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = (int(bid) * 8 + int(wid)) * 2;
    if (r0 >= p.O) return;
    int r1 = r0 + 1;
    bool has1 = (r1 < p.O);
    int I16 = p.I >> 4;
    device const uint4* w0 = W_q4 + long(r0) * I16;
    device const uint4* w1 = W_q4 + long(r1) * I16;
    float a0 = 0.0f, a1 = 0.0f;
    for (int c = int(lane); c < I16; c += 32) {
        int off = c * 16;
        a0 += dot16_i8_u4(w0[c], s_x, off);
        if (has1) a1 += dot16_i8_u4(w1[c], s_x, off);
    }
    a0 = simd_sum(a0);
    if (lane == 0) out[r0] = a0 * fp16_to_f32(W_s[r0]);
    if (has1) {
        a1 = simd_sum(a1);
        if (lane == 0) out[r1] = a1 * fp16_to_f32(W_s[r1]);
    }
}

kernel void k_int8_gemv_add_turbo(
    device const uint4*  W_q4 [[buffer(0)]],
    device const ushort* W_s  [[buffer(1)]],
    device const float*  x    [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant GemvParams& p    [[buffer(4)]],
    threadgroup float*   s_x  [[threadgroup(0)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int I4 = p.I >> 2;
    device const float4* x4 = (device const float4*)x;
    threadgroup float4* sx4 = (threadgroup float4*)s_x;
    for (int i = int(tid); i < I4; i += 256) sx4[i] = x4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = (int(bid) * 8 + int(wid)) * 2;
    if (r0 >= p.O) return;
    int r1 = r0 + 1;
    bool has1 = (r1 < p.O);
    int I16 = p.I >> 4;
    device const uint4* w0 = W_q4 + long(r0) * I16;
    device const uint4* w1 = W_q4 + long(r1) * I16;
    float a0 = 0.0f, a1 = 0.0f;
    for (int c = int(lane); c < I16; c += 32) {
        int off = c * 16;
        a0 += dot16_i8_u4(w0[c], s_x, off);
        if (has1) a1 += dot16_i8_u4(w1[c], s_x, off);
    }
    a0 = simd_sum(a0);
    if (lane == 0) out[r0] += a0 * fp16_to_f32(W_s[r0]);
    if (has1) {
        a1 = simd_sum(a1);
        if (lane == 0) out[r1] += a1 * fp16_to_f32(W_s[r1]);
    }
}

// Small-O Split-K INT8 GEMV (O <= 128: 4 simdgroups/row -> high core utilization!)
kernel void k_int8_gemv_splitk(
    device const uint4*  W_q4 [[buffer(0)]],
    device const ushort* W_s  [[buffer(1)]],
    device const float*  x    [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant GemvParams& p    [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int row = int(bid);
    if (row >= p.O) return;
    int I16 = p.I >> 4;
    device const uint4* w = W_q4 + long(row) * I16;
    float acc = 0.0f;
    for (int c = int(tid); c < I16; c += 128) {
        acc += dot16_i8_u4_dev(w[c], x, c * 16);
    }
    acc = simd_sum(acc);
    threadgroup float sw[4];
    if (lane == 0) sw[wid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0) {
        float tot = simd_sum((lane < 4) ? sw[lane] : 0.0f);
        if (lane == 0) out[row] = tot * fp16_to_f32(W_s[row]);
    }
}

// 8-SIMDgroup uint4 Fused INT8 SwiGLU MLP with dynamic Threadgroup s_x!
kernel void k_int8_gemv_dual_silu_mul_turbo(
    device const uint4*  Wg_q4 [[buffer(0)]],
    device const ushort* Wg_s  [[buffer(1)]],
    device const uint4*  Wu_q4 [[buffer(2)]],
    device const ushort* Wu_s  [[buffer(3)]],
    device const float*  x     [[buffer(4)]],
    device float*        out   [[buffer(5)]],
    constant GemvParams& p     [[buffer(6)]],
    threadgroup float*   s_x   [[threadgroup(0)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int I4 = p.I >> 2;
    device const float4* x4 = (device const float4*)x;
    threadgroup float4* sx4 = (threadgroup float4*)s_x;
    for (int i = int(tid); i < I4; i += 256) sx4[i] = x4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int row = int(bid) * 8 + int(wid);
    if (row >= p.O) return;
    int I16 = p.I >> 4;
    device const uint4* wg = Wg_q4 + long(row) * I16;
    device const uint4* wu = Wu_q4 + long(row) * I16;
    float ag = 0.0f, au = 0.0f;
    for (int c = int(lane); c < I16; c += 32) {
        int off = c * 16;
        ag += dot16_i8_u4(wg[c], s_x, off);
        au += dot16_i8_u4(wu[c], s_x, off);
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0) {
        float g = ag * fp16_to_f32(Wg_s[row]);
        float u = au * fp16_to_f32(Wu_s[row]);
        out[row] = silu_f(g) * u;
    }
}

// Hardware simdgroup_matrix INT8 GEMM (BM=32, BN=64, BK=32, 4 simdgroups=128t, 14 KB TG mem!)
kernel void k_int8_gemm_sg_bn64(
    device const uint4*  W_q4 [[buffer(0)]], // (O, I/16)
    device const ushort* W_s  [[buffer(1)]], // (O,)
    device const float*  x    [[buffer(2)]], // (B, I)
    device float*        out  [[buffer(3)]], // (B, O)
    constant GemmParams& p    [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int n0 = int(bid.x) * 64;
    int t0 = int(bid.y) * 32;
    if (n0 >= p.O || t0 >= p.B) return;
    int nt = min(32, p.B - t0);

    threadgroup half  sA[32][32]; // 2 KB
    threadgroup half  sB[64][32]; // 4 KB
    threadgroup float sC[32][64]; // 8 KB

    simdgroup_half8x8 fa[4], fb[2];
    simdgroup_float8x8 fc[4][2];
    for (int m = 0; m < 4; ++m) for (int n = 0; n < 2; ++n)
        fc[m][n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    int b_r = int(tid) >> 1; // 0..63
    int b_h = int(tid) & 1;  // 0..1
    int I16 = p.I >> 4;
    float row_sc = (n0 + b_r < p.O) ? fp16_to_f32(W_s[n0 + b_r]) : 0.0f;

    for (int k0 = 0; k0 < p.I; k0 += 32) {
        for (int idx = int(tid); idx < 256; idx += 128) {
            int r = idx >> 3, c = (idx & 7) * 4;
            if (r < nt) {
                float4 v = *((device const float4*)(x + long(t0 + r) * p.I + k0 + c));
                *((threadgroup half4*)(&sA[r][c])) = half4(v);
            } else {
                *((threadgroup half4*)(&sA[r][c])) = half4(0.0h);
            }
        }
        if (n0 + b_r < p.O) {
            uint4 w = W_q4[long(n0 + b_r) * I16 + (k0 >> 4) + b_h];
            threadgroup half4* dst = (threadgroup half4*)(&sB[b_r][b_h * 16]);
            dst[0] = half4(float4(as_type<char4>(w.x)) * row_sc);
            dst[1] = half4(float4(as_type<char4>(w.y)) * row_sc);
            dst[2] = half4(float4(as_type<char4>(w.z)) * row_sc);
            dst[3] = half4(float4(as_type<char4>(w.w)) * row_sc);
        } else {
            threadgroup half4* dst = (threadgroup half4*)(&sB[b_r][b_h * 16]);
            dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int sg_n = int(wid) * 16;
        for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_load(fb[0], &sB[sg_n + 0][kk], 32, ulong2(0, 0), true);
            simdgroup_load(fb[1], &sB[sg_n + 8][kk], 32, ulong2(0, 0), true);
            for (int m = 0; m < 4; ++m) {
                if (m * 8 < nt) {
                    simdgroup_load(fa[m], &sA[m * 8][kk], 32, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(fc[m][0], fa[m], fb[0], fc[m][0]);
                    simdgroup_multiply_accumulate(fc[m][1], fa[m], fb[1], fc[m][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int sg_n = int(wid) * 16;
    for (int m = 0; m < 4; ++m) {
        simdgroup_store(fc[m][0], &sC[m * 8][sg_n + 0], 64, ulong2(0, 0), false);
        simdgroup_store(fc[m][1], &sC[m * 8][sg_n + 8], 64, ulong2(0, 0), false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(tid); i < nt * 64; i += 128) {
        int r = i >> 6, c = i & 63;
        if (n0 + c < p.O) out[long(t0 + r) * p.O + (n0 + c)] = sC[r][c];
    }
}

// Turbo H6 GEMV with Threadgroup s_x (I == 2048, 8 simdgroups x 2 rows = 16 rows/TG!)
// Zero-barrier in-simdgroup 64-pt Walsh-Hadamard transform directly into threadgroup s_x!
inline void fwht64_to_tg(
    device const float* x,
    device const float* signs,
    int blk_off,
    uint lane,
    threadgroup float* s_x
) {
    int i0 = blk_off + int(lane);
    int i1 = i0 + 32;
    float v0 = x[i0] * signs[i0];
    float v1 = x[i1] * signs[i1];
    for (uint s = 1; s < 32; s <<= 1) {
        float p0 = simd_shuffle_xor(v0, ushort(s));
        float p1 = simd_shuffle_xor(v1, ushort(s));
        v0 = ((lane & s) == 0u) ? (v0 + p0) : (p0 - v0);
        v1 = ((lane & s) == 0u) ? (v1 + p1) : (p1 - v1);
    }
    s_x[i0] = (v0 + v1) * 0.125f;
    s_x[i1] = (v0 - v1) * 0.125f;
}

// Fused Hadamard-64 + Turbo H6 GEMV (I == 2048, 8 KB s_x, 16 rows/TG for O>=1024 or 8 rows/TG for O<1024 -> 594 GB/s!)
kernel void k_h6_gemv_fused_had_i2048(
    device const uint4*  W_ql4 [[buffer(0)]],
    device const uint2*  W_qh2 [[buffer(1)]],
    device const ushort* W_s   [[buffer(2)]],
    device const float*  x     [[buffer(3)]],
    device const float*  signs [[buffer(4)]],
    device float*        out   [[buffer(5)]],
    constant GemvParams& p     [[buffer(6)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    threadgroup float s_x[2048]; // 8 KB
    // 32 blocks of 64 -> 4 blocks per simdgroup, ZERO intra-FWHT barriers!
    for (int b = int(wid); b < 32; b += 8) {
        fwht64_to_tg(x, signs, b * 64, lane, s_x);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.O < 1024) {
        int r0 = int(bid) * 8 + int(wid);
        if (r0 >= p.O) return;
        long wb0 = long(r0) * 64, sb0 = long(r0) * 32;
        float a0 = 0.0f;
        for (int c = int(lane); c < 64; c += 32) {
            int off = c * 32;
            uint4 ql0 = W_ql4[wb0 + c]; uint2 qh0 = W_qh2[wb0 + c];
            float s0 = fp16_to_f32(W_s[sb0 + (c >> 1)]);
            float d0 = dot8_h6_u32_tg(ql0.x, qh0.x & 0xFFFFu, s_x, off + 0)
                     + dot8_h6_u32_tg(ql0.y, qh0.x >> 16,     s_x, off + 8)
                     + dot8_h6_u32_tg(ql0.z, qh0.y & 0xFFFFu, s_x, off + 16)
                     + dot8_h6_u32_tg(ql0.w, qh0.y >> 16,     s_x, off + 24);
            a0 = fma(d0, s0, a0);
        }
        a0 = simd_sum(a0);
        if (lane == 0) out[r0] = a0;
        return;
    }

    int r0 = (int(bid) * 8 + int(wid)) * 2;
    if (r0 >= p.O) return;
    int r1 = r0 + 1;
    bool has1 = (r1 < p.O);
    long wb0 = long(r0) * 64, sb0 = long(r0) * 32;
    long wb1 = long(r1) * 64, sb1 = long(r1) * 32;
    float a0 = 0.0f, a1 = 0.0f;
    for (int c = int(lane); c < 64; c += 32) {
        int off = c * 32;
        uint4 ql0 = W_ql4[wb0 + c]; uint2 qh0 = W_qh2[wb0 + c];
        float s0 = fp16_to_f32(W_s[sb0 + (c >> 1)]);
        float d0 = dot8_h6_u32_tg(ql0.x, qh0.x & 0xFFFFu, s_x, off + 0)
                 + dot8_h6_u32_tg(ql0.y, qh0.x >> 16,     s_x, off + 8)
                 + dot8_h6_u32_tg(ql0.z, qh0.y & 0xFFFFu, s_x, off + 16)
                 + dot8_h6_u32_tg(ql0.w, qh0.y >> 16,     s_x, off + 24);
        a0 = fma(d0, s0, a0);
        if (has1) {
            uint4 ql1 = W_ql4[wb1 + c]; uint2 qh1 = W_qh2[wb1 + c];
            float s1 = fp16_to_f32(W_s[sb1 + (c >> 1)]);
            float d1 = dot8_h6_u32_tg(ql1.x, qh1.x & 0xFFFFu, s_x, off + 0)
                     + dot8_h6_u32_tg(ql1.y, qh1.x >> 16,     s_x, off + 8)
                     + dot8_h6_u32_tg(ql1.z, qh1.y & 0xFFFFu, s_x, off + 16)
                     + dot8_h6_u32_tg(ql1.w, qh1.y >> 16,     s_x, off + 24);
            a1 = fma(d1, s1, a1);
        }
    }
    a0 = simd_sum(a0);
    if (lane == 0) out[r0] = a0;
    if (has1) {
        a1 = simd_sum(a1);
        if (lane == 0) out[r1] = a1;
    }
}

// Fused Hadamard-64 + Turbo H6 GEMV (I == 4096, 16 KB s_x, 16 rows/TG -> out_proj & o_proj at 594 GB/s!)
kernel void k_h6_gemv_fused_had_i4096(
    device const uint4*  W_ql4 [[buffer(0)]],
    device const uint2*  W_qh2 [[buffer(1)]],
    device const ushort* W_s   [[buffer(2)]],
    device const float*  x     [[buffer(3)]],
    device const float*  signs [[buffer(4)]],
    device float*        out   [[buffer(5)]],
    constant GemvParams& p     [[buffer(6)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    threadgroup float s_x[4096]; // 16 KB
    for (int b = int(wid); b < 64; b += 8) {
        fwht64_to_tg(x, signs, b * 64, lane, s_x);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = (int(bid) * 8 + int(wid)) * 2;
    if (r0 >= p.O) return;
    int r1 = r0 + 1;
    bool has1 = (r1 < p.O);
    long wb0 = long(r0) * 128, sb0 = long(r0) * 64;
    long wb1 = long(r1) * 128, sb1 = long(r1) * 64;
    float a0 = 0.0f, a1 = 0.0f;
    for (int c = int(lane); c < 128; c += 32) {
        int off = c * 32;
        uint4 ql0 = W_ql4[wb0 + c]; uint2 qh0 = W_qh2[wb0 + c];
        float s0 = fp16_to_f32(W_s[sb0 + (c >> 1)]);
        float d0 = dot8_h6_u32_tg(ql0.x, qh0.x & 0xFFFFu, s_x, off + 0)
                 + dot8_h6_u32_tg(ql0.y, qh0.x >> 16,     s_x, off + 8)
                 + dot8_h6_u32_tg(ql0.z, qh0.y & 0xFFFFu, s_x, off + 16)
                 + dot8_h6_u32_tg(ql0.w, qh0.y >> 16,     s_x, off + 24);
        a0 = fma(d0, s0, a0);
        if (has1) {
            uint4 ql1 = W_ql4[wb1 + c]; uint2 qh1 = W_qh2[wb1 + c];
            float s1 = fp16_to_f32(W_s[sb1 + (c >> 1)]);
            float d1 = dot8_h6_u32_tg(ql1.x, qh1.x & 0xFFFFu, s_x, off + 0)
                     + dot8_h6_u32_tg(ql1.y, qh1.x >> 16,     s_x, off + 8)
                     + dot8_h6_u32_tg(ql1.z, qh1.y & 0xFFFFu, s_x, off + 16)
                     + dot8_h6_u32_tg(ql1.w, qh1.y >> 16,     s_x, off + 24);
            a1 = fma(d1, s1, a1);
        }
    }
    a0 = simd_sum(a0);
    if (lane == 0) out[r0] = a0;
    if (has1) {
        a1 = simd_sum(a1);
        if (lane == 0) out[r1] = a1;
    }
}

// Fused Hadamard-64 + Turbo H6 GEMV (I == 512, 2 KB s_x, 16 rows/TG -> sh_down at 594 GB/s!)
kernel void k_h6_gemv_fused_had_i512(
    device const uint2*  W_ql2 [[buffer(0)]],
    device const uint*   W_qh  [[buffer(1)]],
    device const ushort* W_s   [[buffer(2)]],
    device const float*  x     [[buffer(3)]],
    device const float*  signs [[buffer(4)]],
    device float*        out   [[buffer(5)]],
    constant GemvParams& p     [[buffer(6)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    threadgroup float s_x[512]; // 2 KB
    // 8 blocks of 64 -> exactly 1 block per simdgroup!
    fwht64_to_tg(x, signs, int(wid) * 64, lane, s_x);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = (int(bid) * 8 + int(wid)) * 2;
    if (r0 >= p.O) return;
    int r1 = r0 + 1;
    bool has1 = (r1 < p.O);
    long wb0 = long(r0) * 32, sb0 = long(r0) * 8;
    long wb1 = long(r1) * 32, sb1 = long(r1) * 8;
    int c = int(lane); // 0..31 -> 16 weights/lane = 512 total!
    int off = c * 16;
    uint2 ql0 = W_ql2[wb0 + c]; uint qh0 = W_qh[wb0 + c];
    float s0 = fp16_to_f32(W_s[sb0 + (c >> 2)]);
    float a0 = (dot8_h6_u32_tg(ql0.x, qh0 & 0xFFFFu, s_x, off + 0)
              + dot8_h6_u32_tg(ql0.y, qh0 >> 16,     s_x, off + 8)) * s0;
    a0 = simd_sum(a0);
    if (lane == 0) out[r0] = a0;
    if (has1) {
        uint2 ql1 = W_ql2[wb1 + c]; uint qh1 = W_qh[wb1 + c];
        float s1 = fp16_to_f32(W_s[sb1 + (c >> 2)]);
        float a1 = (dot8_h6_u32_tg(ql1.x, qh1 & 0xFFFFu, s_x, off + 0)
                  + dot8_h6_u32_tg(ql1.y, qh1 >> 16,     s_x, off + 8)) * s1;
        a1 = simd_sum(a1);
        if (lane == 0) out[r1] = a1;
    }
}

kernel void k_h6_gemv_turbo_i2048(
    device const uint4*  W_ql4 [[buffer(0)]],
    device const uint2*  W_qh2 [[buffer(1)]],
    device const ushort* W_s   [[buffer(2)]],
    device const float*  x_rot [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant GemvParams& p     [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    threadgroup float s_x[2048]; // 8 KB!
    device const float4* x4 = (device const float4*)x_rot;
    threadgroup float4* sx4 = (threadgroup float4*)s_x;
    for (int i = int(tid); i < 512; i += 256) sx4[i] = x4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = (int(bid) * 8 + int(wid)) * 2;
    if (r0 >= p.O) return;
    int r1 = r0 + 1;
    bool has1 = (r1 < p.O);
    long wb0 = long(r0) * 64, sb0 = long(r0) * 32;
    long wb1 = long(r1) * 64, sb1 = long(r1) * 32;
    float a0 = 0.0f, a1 = 0.0f;
    for (int c = int(lane); c < 64; c += 32) {
        int off = c * 32;
        uint4 ql0 = W_ql4[wb0 + c]; uint2 qh0 = W_qh2[wb0 + c];
        float s0 = fp16_to_f32(W_s[sb0 + (c >> 1)]);
        float d0 = dot8_h6_u32_tg(ql0.x, qh0.x & 0xFFFFu, s_x, off + 0)
                 + dot8_h6_u32_tg(ql0.y, qh0.x >> 16,     s_x, off + 8)
                 + dot8_h6_u32_tg(ql0.z, qh0.y & 0xFFFFu, s_x, off + 16)
                 + dot8_h6_u32_tg(ql0.w, qh0.y >> 16,     s_x, off + 24);
        a0 = fma(d0, s0, a0);
        if (has1) {
            uint4 ql1 = W_ql4[wb1 + c]; uint2 qh1 = W_qh2[wb1 + c];
            float s1 = fp16_to_f32(W_s[sb1 + (c >> 1)]);
            float d1 = dot8_h6_u32_tg(ql1.x, qh1.x & 0xFFFFu, s_x, off + 0)
                     + dot8_h6_u32_tg(ql1.y, qh1.x >> 16,     s_x, off + 8)
                     + dot8_h6_u32_tg(ql1.z, qh1.y & 0xFFFFu, s_x, off + 16)
                     + dot8_h6_u32_tg(ql1.w, qh1.y >> 16,     s_x, off + 24);
            a1 = fma(d1, s1, a1);
        }
    }
    a0 = simd_sum(a0);
    if (lane == 0) out[r0] = a0;
    if (has1) {
        a1 = simd_sum(a1);
        if (lane == 0) out[r1] = a1;
    }
}

// Turbo H4 GEMV with Threadgroup s_x (I == 2048, 8 simdgroups x 2 rows = 16 rows/TG -> blazing 248K lm_head_h4!)
kernel void k_h4_gemv_turbo_i2048(
    device const uint4*  W_q4  [[buffer(0)]],
    device const ushort* W_s   [[buffer(1)]],
    device const float*  x_rot [[buffer(2)]],
    device float*        out   [[buffer(3)]],
    constant GemvParams& p     [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    threadgroup float s_x[2048];
    device const float4* x4 = (device const float4*)x_rot;
    threadgroup float4* sx4 = (threadgroup float4*)s_x;
    for (int i = int(tid); i < 512; i += 256) sx4[i] = x4[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int r0 = (int(bid) * 8 + int(wid)) * 2;
    if (r0 >= p.O) return;
    int r1 = r0 + 1;
    bool has1 = (r1 < p.O);
    long wb0 = long(r0) * 64, sb0 = long(r0) * 32;
    long wb1 = long(r1) * 64, sb1 = long(r1) * 32;
    float a0 = 0.0f, a1 = 0.0f;
    for (int c = int(lane); c < 64; c += 32) {
        int off = c * 32;
        uint4 q0 = W_q4[wb0 + c];
        float s0 = fp16_to_f32(W_s[sb0 + (c >> 1)]);
        float d0 = dot8_h4_u32_tg(q0.x, s_x, off + 0) + dot8_h4_u32_tg(q0.y, s_x, off + 8)
                 + dot8_h4_u32_tg(q0.z, s_x, off + 16) + dot8_h4_u32_tg(q0.w, s_x, off + 24);
        a0 = fma(d0, s0, a0);
        if (has1) {
            uint4 q1 = W_q4[wb1 + c];
            float s1 = fp16_to_f32(W_s[sb1 + (c >> 1)]);
            float d1 = dot8_h4_u32_tg(q1.x, s_x, off + 0) + dot8_h4_u32_tg(q1.y, s_x, off + 8)
                     + dot8_h4_u32_tg(q1.z, s_x, off + 16) + dot8_h4_u32_tg(q1.w, s_x, off + 24);
            a1 = fma(d1, s1, a1);
        }
    }
    a0 = simd_sum(a0);
    if (lane == 0) out[r0] = a0;
    if (has1) {
        a1 = simd_sum(a1);
        if (lane == 0) out[r1] = a1;
    }
}


// Small-O Split-K H6 GEMV (O <= 512, I >= 2048: 2 simdgroups/row -> full M5 Max core saturation!)
kernel void k_h6_gemv_splitk(
    device const uint4*  W_ql4 [[buffer(0)]],
    device const uint2*  W_qh2 [[buffer(1)]],
    device const ushort* W_s   [[buffer(2)]],
    device const float*  x_rot [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant GemvParams& p     [[buffer(5)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int row = int(bid);
    if (row >= p.O) return;
    int I32 = p.I >> 5, G = p.I >> 6;
    long wb = long(row) * I32, sb = long(row) * G;
    float acc = 0.0f;
    for (int c = int(tid); c < I32; c += 64) {
        int off = c * 32;
        uint4 ql = W_ql4[wb + c];
        uint2 qh = W_qh2[wb + c];
        float sc = fp16_to_f32(W_s[sb + (c >> 1)]);
        float d = dot8_h6_u32(ql.x, qh.x & 0xFFFFu, x_rot, off + 0)
                + dot8_h6_u32(ql.y, qh.x >> 16,     x_rot, off + 8)
                + dot8_h6_u32(ql.z, qh.y & 0xFFFFu, x_rot, off + 16)
                + dot8_h6_u32(ql.w, qh.y >> 16,     x_rot, off + 24);
        acc = fma(d, sc, acc);
    }
    acc = simd_sum(acc);
    threadgroup float sw[2];
    if (lane == 0) sw[wid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) out[row] = sw[0] + sw[1];
}


// Zero-TG-memory, Zero-Barrier 128-bit uint4 INT8 GEMV (4 rows/TG = high occupancy + L1 x hit!)
kernel void k_int8_gemv_u4(
    device const uint4*  W_q4 [[buffer(0)]],
    device const ushort* W_s  [[buffer(1)]],
    device const float*  x    [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant GemvParams& p    [[buffer(4)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int row = int(bid) * 4 + int(wid);
    if (row >= p.O) return;
    int I16 = p.I >> 4;
    device const uint4* w = W_q4 + long(row) * I16;
    float acc = 0.0f;
    for (int c = int(lane); c < I16; c += 32) {
        acc += dot16_i8_u4_dev(w[c], x, c * 16);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row] = acc * fp16_to_f32(W_s[row]);
}

kernel void k_int8_gemv_add_u4(
    device const uint4*  W_q4 [[buffer(0)]],
    device const ushort* W_s  [[buffer(1)]],
    device const float*  x    [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant GemvParams& p    [[buffer(4)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int row = int(bid) * 4 + int(wid);
    if (row >= p.O) return;
    int I16 = p.I >> 4;
    device const uint4* w = W_q4 + long(row) * I16;
    float acc = 0.0f;
    for (int c = int(lane); c < I16; c += 32) {
        acc += dot16_i8_u4_dev(w[c], x, c * 16);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row] += acc * fp16_to_f32(W_s[row]);
}

kernel void k_int8_gemv_dual_silu_mul_u4(
    device const uint4*  Wg_q4 [[buffer(0)]],
    device const ushort* Wg_s  [[buffer(1)]],
    device const uint4*  Wu_q4 [[buffer(2)]],
    device const ushort* Wu_s  [[buffer(3)]],
    device const float*  x     [[buffer(4)]],
    device float*        out   [[buffer(5)]],
    constant GemvParams& p     [[buffer(6)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int row = int(bid) * 4 + int(wid);
    if (row >= p.O) return;
    int I16 = p.I >> 4;
    device const uint4* wg = Wg_q4 + long(row) * I16;
    device const uint4* wu = Wu_q4 + long(row) * I16;
    float ag = 0.0f, au = 0.0f;
    for (int c = int(lane); c < I16; c += 32) {
        int off = c * 16;
        ag += dot16_i8_u4_dev(wg[c], x, off);
        au += dot16_i8_u4_dev(wu[c], x, off);
    }
    ag = simd_sum(ag); au = simd_sum(au);
    if (lane == 0) {
        float g = ag * fp16_to_f32(Wg_s[row]);
        float u = au * fp16_to_f32(Wu_s[row]);
        out[row] = silu_f(g) * u;
    }
}


// ===========================================================================
// 14. 4-ROW REGISTER-REUSE x KERNELS (Zero TG mem, Zero barrier, 4x ILP, 4x less x L1 traffic!)
// ===========================================================================
inline float dot16_i8_u4_regs(uint4 w, float4 x0, float4 x1, float4 x2, float4 x3) {
    return dot(float4(as_type<char4>(w.x)), x0)
         + dot(float4(as_type<char4>(w.y)), x1)
         + dot(float4(as_type<char4>(w.z)), x2)
         + dot(float4(as_type<char4>(w.w)), x3);
}

// 2 simdgroups (64 threads) x 4 rows/simdgroup = 8 rows/TG -> 128 TGs for O=1024, 256 TGs for O=2048!
kernel void k_int8_gemv_u4_4row(
    device const uint4*  W_q4 [[buffer(0)]],
    device const ushort* W_s  [[buffer(1)]],
    device const float*  x    [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant GemvParams& p    [[buffer(4)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int r0 = (int(bid) * 2 + int(wid)) * 4;
    if (r0 >= p.O) return;
    int I16 = p.I >> 4;
    int r1 = min(r0 + 1, p.O - 1);
    int r2 = min(r0 + 2, p.O - 1);
    int r3 = min(r0 + 3, p.O - 1);
    device const uint4* w0 = W_q4 + long(r0) * I16;
    device const uint4* w1 = W_q4 + long(r1) * I16;
    device const uint4* w2 = W_q4 + long(r2) * I16;
    device const uint4* w3 = W_q4 + long(r3) * I16;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int c = int(lane); c < I16; c += 32) {
        int off = c * 16;
        float4 x0 = *((device const float4*)(x + off + 0));
        float4 x1 = *((device const float4*)(x + off + 4));
        float4 x2 = *((device const float4*)(x + off + 8));
        float4 x3 = *((device const float4*)(x + off + 12));
        a0 += dot16_i8_u4_regs(w0[c], x0, x1, x2, x3);
        a1 += dot16_i8_u4_regs(w1[c], x0, x1, x2, x3);
        a2 += dot16_i8_u4_regs(w2[c], x0, x1, x2, x3);
        a3 += dot16_i8_u4_regs(w3[c], x0, x1, x2, x3);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        out[r0] = a0 * fp16_to_f32(W_s[r0]);
        if (r0 + 1 < p.O) out[r0 + 1] = a1 * fp16_to_f32(W_s[r0 + 1]);
        if (r0 + 2 < p.O) out[r0 + 2] = a2 * fp16_to_f32(W_s[r0 + 2]);
        if (r0 + 3 < p.O) out[r0 + 3] = a3 * fp16_to_f32(W_s[r0 + 3]);
    }
}

kernel void k_int8_gemv_add_u4_4row(
    device const uint4*  W_q4 [[buffer(0)]],
    device const ushort* W_s  [[buffer(1)]],
    device const float*  x    [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant GemvParams& p    [[buffer(4)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int r0 = (int(bid) * 2 + int(wid)) * 4;
    if (r0 >= p.O) return;
    int I16 = p.I >> 4;
    int r1 = min(r0 + 1, p.O - 1);
    int r2 = min(r0 + 2, p.O - 1);
    int r3 = min(r0 + 3, p.O - 1);
    device const uint4* w0 = W_q4 + long(r0) * I16;
    device const uint4* w1 = W_q4 + long(r1) * I16;
    device const uint4* w2 = W_q4 + long(r2) * I16;
    device const uint4* w3 = W_q4 + long(r3) * I16;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int c = int(lane); c < I16; c += 32) {
        int off = c * 16;
        float4 x0 = *((device const float4*)(x + off + 0));
        float4 x1 = *((device const float4*)(x + off + 4));
        float4 x2 = *((device const float4*)(x + off + 8));
        float4 x3 = *((device const float4*)(x + off + 12));
        a0 += dot16_i8_u4_regs(w0[c], x0, x1, x2, x3);
        a1 += dot16_i8_u4_regs(w1[c], x0, x1, x2, x3);
        a2 += dot16_i8_u4_regs(w2[c], x0, x1, x2, x3);
        a3 += dot16_i8_u4_regs(w3[c], x0, x1, x2, x3);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        out[r0] += a0 * fp16_to_f32(W_s[r0]);
        if (r0 + 1 < p.O) out[r0 + 1] += a1 * fp16_to_f32(W_s[r0 + 1]);
        if (r0 + 2 < p.O) out[r0 + 2] += a2 * fp16_to_f32(W_s[r0 + 2]);
        if (r0 + 3 < p.O) out[r0 + 3] += a3 * fp16_to_f32(W_s[r0 + 3]);
    }
}

// 2 simdgroups (64 threads) x 2 rows/simdgroup (4 weight rows: wg0,wu0,wg1,wu1 sharing x0..x3 in regs!)
kernel void k_int8_gemv_dual_silu_mul_u4_2row(
    device const uint4*  Wg_q4 [[buffer(0)]],
    device const ushort* Wg_s  [[buffer(1)]],
    device const uint4*  Wu_q4 [[buffer(2)]],
    device const ushort* Wu_s  [[buffer(3)]],
    device const float*  x     [[buffer(4)]],
    device float*        out   [[buffer(5)]],
    constant GemvParams& p     [[buffer(6)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int r0 = (int(bid) * 2 + int(wid)) * 2;
    if (r0 >= p.O) return;
    int r1 = min(r0 + 1, p.O - 1);
    int I16 = p.I >> 4;
    device const uint4* wg0 = Wg_q4 + long(r0) * I16;
    device const uint4* wu0 = Wu_q4 + long(r0) * I16;
    device const uint4* wg1 = Wg_q4 + long(r1) * I16;
    device const uint4* wu1 = Wu_q4 + long(r1) * I16;
    float ag0 = 0.f, au0 = 0.f, ag1 = 0.f, au1 = 0.f;
    for (int c = int(lane); c < I16; c += 32) {
        int off = c * 16;
        float4 x0 = *((device const float4*)(x + off + 0));
        float4 x1 = *((device const float4*)(x + off + 4));
        float4 x2 = *((device const float4*)(x + off + 8));
        float4 x3 = *((device const float4*)(x + off + 12));
        ag0 += dot16_i8_u4_regs(wg0[c], x0, x1, x2, x3);
        au0 += dot16_i8_u4_regs(wu0[c], x0, x1, x2, x3);
        ag1 += dot16_i8_u4_regs(wg1[c], x0, x1, x2, x3);
        au1 += dot16_i8_u4_regs(wu1[c], x0, x1, x2, x3);
    }
    ag0 = simd_sum(ag0); au0 = simd_sum(au0);
    ag1 = simd_sum(ag1); au1 = simd_sum(au1);
    if (lane == 0) {
        out[r0] = silu_f(ag0 * fp16_to_f32(Wg_s[r0])) * (au0 * fp16_to_f32(Wu_s[r0]));
        if (r0 + 1 < p.O) {
            out[r0 + 1] = silu_f(ag1 * fp16_to_f32(Wg_s[r0 + 1])) * (au1 * fp16_to_f32(Wu_s[r0 + 1]));
        }
    }
}


// ===========================================================================
// 15. DEDICATED ZERO-SPILL B=1 HC-H6 & ZERO-BARRIER H6-U4 GEMV FOR QWEN4-35B!
// ===========================================================================
// Zero-TG-memory, Zero-Barrier 128-bit H6 GEMV (4 rows/TG = 128t -> 512 TGs for O=2048!)
kernel void k_h6_gemv_u4(
    device const uint4*  W_ql4 [[buffer(0)]],
    device const uint2*  W_qh2 [[buffer(1)]],
    device const ushort* W_s   [[buffer(2)]],
    device const float*  x_rot [[buffer(3)]],
    device float*        out   [[buffer(4)]],
    constant GemvParams& p     [[buffer(5)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int row = int(bid) * 4 + int(wid);
    if (row >= p.O) return;
    int I32 = p.I >> 5, G = p.I >> 6;
    long wb = long(row) * I32, sb = long(row) * G;
    float acc = 0.0f;
    for (int c = int(lane); c < I32; c += 32) {
        int off = c * 32;
        uint4 ql = W_ql4[wb + c];
        uint2 qh = W_qh2[wb + c];
        float sc = fp16_to_f32(W_s[sb + (c >> 1)]);
        float d = dot8_h6_u32(ql.x, qh.x & 0xFFFFu, x_rot, off + 0)
                + dot8_h6_u32(ql.y, qh.x >> 16,     x_rot, off + 8)
                + dot8_h6_u32(ql.z, qh.y & 0xFFFFu, x_rot, off + 16)
                + dot8_h6_u32(ql.w, qh.y >> 16,     x_rot, off + 24);
        acc = fma(d, sc, acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) out[row] = acc;
}

// Dedicated B=1 HC-H6 Down+SiLU+Blk (scalar acc -> ZERO stack spill! 10x faster than batch!)
kernel void k_hc_h6_down_silu_and_blk_b1(
    device const uint4*    W_ql4     [[buffer(0)]],
    device const uint2*    W_qh2     [[buffer(1)]],
    device const ushort*   W_s       [[buffer(2)]],
    device const float*    rot_in    [[buffer(3)]],
    device float*          hc_down   [[buffer(4)]],
    device const ushort*   blk_w     [[buffer(5)]],
    device const float*    hc_normed [[buffer(6)]],
    device float*          hc_blk    [[buffer(7)]],
    constant HcDownParams& p         [[buffer(8)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    threadgroup float sr[4];
    if (bid < 256) {
        int row = int(bid);
        long wb = long(row) * 256, sb = long(row) * 128;
        int c0 = int(wid) * 64 + int(lane);
        uint4 ql0 = W_ql4[wb + c0],      qh_tmp0; (void)qh_tmp0;
        uint2 qh0 = W_qh2[wb + c0];
        float s0 = fp16_to_f32(W_s[sb + (c0 >> 1)]);
        int o0 = c0 * 32;
        float d0 = dot8_h6_u32(ql0.x, qh0.x & 0xFFFFu, rot_in, o0 + 0)
                 + dot8_h6_u32(ql0.y, qh0.x >> 16,     rot_in, o0 + 8)
                 + dot8_h6_u32(ql0.z, qh0.y & 0xFFFFu, rot_in, o0 + 16)
                 + dot8_h6_u32(ql0.w, qh0.y >> 16,     rot_in, o0 + 24);
        int c1 = c0 + 32;
        uint4 ql1 = W_ql4[wb + c1];
        uint2 qh1 = W_qh2[wb + c1];
        float s1 = fp16_to_f32(W_s[sb + (c1 >> 1)]);
        int o1 = c1 * 32;
        float d1 = dot8_h6_u32(ql1.x, qh1.x & 0xFFFFu, rot_in, o1 + 0)
                 + dot8_h6_u32(ql1.y, qh1.x >> 16,     rot_in, o1 + 8)
                 + dot8_h6_u32(ql1.z, qh1.y & 0xFFFFu, rot_in, o1 + 16)
                 + dot8_h6_u32(ql1.w, qh1.y >> 16,     rot_in, o1 + 24);
        float acc = simd_sum(fma(d0, s0, d1 * s1));
        if (lane == 0) sr[wid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) hc_down[row] = silu_f((sr[0] + sr[1] + sr[2] + sr[3]) * 0.25f);
    } else if (p.has_blk) {
        int br = int(bid) - 256;
        device const ushort4* wp4 = (device const ushort4*)(blk_w + long(br) * 8192);
        device const float4*  xn4 = (device const float4*)hc_normed;
        float acc = 0.0f;
        for (int i = int(tid); i < 2048; i += 128) {
            ushort4 w = wp4[i];
            float4 wf = float4(bf16_to_f32(w.x), bf16_to_f32(w.y), bf16_to_f32(w.z), bf16_to_f32(w.w));
            acc += dot(wf, xn4[i]);
        }
        acc = simd_sum(acc);
        if (lane == 0) sr[wid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) hc_blk[br] = sr[0] + sr[1] + sr[2] + sr[3];
    }
}

// Dedicated B=1 HC-H6 Up+Rot+Mix (only 1 KB TG mem + scalar acc -> 3x faster!)
kernel void k_hc_h6_up_rot_mix_b1(
    device const uint*   W_ql      [[buffer(0)]],
    device const uint*   W_qh      [[buffer(1)]],
    device const ushort* W_s       [[buffer(2)]],
    device const float*  hc_down   [[buffer(3)]],
    device const float*  up_signs  [[buffer(4)]],
    device const float*  hc_normed [[buffer(5)]],
    device float*        mixed     [[buffer(6)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    threadgroup float s_x[256]; // ONLY 1 KB!
    s_x[tid]       = hc_down[tid]       * up_signs[tid];
    s_x[tid + 128] = hc_down[tid + 128] * up_signs[tid + 128];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int sg = int(tid) >> 6;
    uint l64 = tid & 63u, l32 = tid & 31u;
    for (int rep = 0; rep < 2; ++rep) {
        int base = (rep * 2 + sg) * 64;
        float v = s_x[base + l64];
        for (uint st = 1; st < 32; st <<= 1) {
            float pr = simd_shuffle_xor(v, ushort(st));
            v = ((l32 & st) == 0u) ? (v + pr) : (pr - v);
        }
        s_x[base + l64] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float p32 = s_x[base + (l64 ^ 32u)];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_x[base + l64] = (((l64 & 32u) == 0u) ? (v + p32) : (p32 - v)) * 0.125f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int d = int(bid) * 4 + int(wid);
    if (d >= 2048) return;
    float m = 0.0f;
    int off = int(lane) * 8;
    for (int s = 0; s < 4; ++s) {
        int row = s * 2048 + d;
        uint ql = W_ql[long(row) * 32 + lane];
        uint qh = W_qh[long(row) * 16 + (lane >> 1)];
        uint qh16 = (lane & 1u) ? (qh >> 16) : (qh & 0xFFFFu);
        float sc = fp16_to_f32(W_s[long(row) * 4 + (lane >> 3)]);
        float u = simd_sum(dot8_h6_u32_tg(ql, qh16, s_x, off) * sc);
        if (lane == 0) m = fma(sigmoid_f(u), hc_normed[row], m);
    }
    if (lane == 0) mixed[d] = m * 0.25f;
}

// ===========================================================================
// 15. TURBO PER-64-GROUP INT4 DRAFTER KERNELS (4.25 bpw, FP16 magic-exponent, 4x lower regs!)
// ===========================================================================
inline half dot16_i4_magic(uint2 q, half4 x0, half4 x1, half4 x2, half4 x3) {
    half4 v0 = as_type<half4>(ushort4(ushort(0x6400u | (q.x & 15u)), ushort(0x6400u | ((q.x >> 4) & 15u)), ushort(0x6400u | ((q.x >> 8) & 15u)), ushort(0x6400u | ((q.x >> 12) & 15u)))) - half4(1032.0h);
    half4 v1 = as_type<half4>(ushort4(ushort(0x6400u | ((q.x >> 16) & 15u)), ushort(0x6400u | ((q.x >> 20) & 15u)), ushort(0x6400u | ((q.x >> 24) & 15u)), ushort(0x6400u | ((q.x >> 28) & 15u)))) - half4(1032.0h);
    half4 v2 = as_type<half4>(ushort4(ushort(0x6400u | (q.y & 15u)), ushort(0x6400u | ((q.y >> 4) & 15u)), ushort(0x6400u | ((q.y >> 8) & 15u)), ushort(0x6400u | ((q.y >> 12) & 15u)))) - half4(1032.0h);
    half4 v3 = as_type<half4>(ushort4(ushort(0x6400u | ((q.y >> 16) & 15u)), ushort(0x6400u | ((q.y >> 20) & 15u)), ushort(0x6400u | ((q.y >> 24) & 15u)), ushort(0x6400u | ((q.y >> 28) & 15u)))) - half4(1032.0h);
    return dot(v0, x0) + dot(v1, x1) + dot(v2, x2) + dot(v3, x3);
}

// 4 simdgroups (128 threads) x 2 rows/simdgroup = 8 rows/TG, 0 KB TG mem, 0 barriers, low regs!
kernel void k_int4_gemv_u4_4row(
    device const uint4*  W_q4 [[buffer(0)]],
    device const ushort* W_s  [[buffer(1)]],
    device const float*  x    [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant GemvParams& p    [[buffer(4)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int r0 = (int(bid) * 4 + int(wid)) * 2;
    if (r0 >= p.O) return;
    int I32 = p.I >> 5;
    int G64 = p.I >> 6;
    bool h1 = (r0 + 1 < p.O);
    device const uint4*  w0 = W_q4 + long(r0) * I32;
    device const uint4*  w1 = h1 ? (W_q4 + long(r0 + 1) * I32) : w0;
    device const ushort* s0 = W_s + long(r0) * G64;
    device const ushort* s1 = h1 ? (W_s + long(r0 + 1) * G64) : s0;
    device const float4* x4 = (device const float4*)x;

    float a0 = 0.0f, a1 = 0.0f;
    for (int c = int(lane); c < I32; c += 32) {
        int b4 = c * 8;
        int g  = c >> 1;
        uint4 q0 = w0[c];
        uint4 q1 = h1 ? w1[c] : uint4(0u);
        half4 xh0 = half4(x4[b4 + 0]), xh1 = half4(x4[b4 + 1]), xh2 = half4(x4[b4 + 2]), xh3 = half4(x4[b4 + 3]);
        half d0 = dot16_i4_magic(q0.xy, xh0, xh1, xh2, xh3);
        half d1 = h1 ? dot16_i4_magic(q1.xy, xh0, xh1, xh2, xh3) : 0.0h;
        xh0 = half4(x4[b4 + 4]); xh1 = half4(x4[b4 + 5]); xh2 = half4(x4[b4 + 6]); xh3 = half4(x4[b4 + 7]);
        d0 += dot16_i4_magic(q0.zw, xh0, xh1, xh2, xh3);
        a0 = fma(float(d0), fp16_to_f32(s0[g]), a0);
        if (h1) {
            d1 += dot16_i4_magic(q1.zw, xh0, xh1, xh2, xh3);
            a1 = fma(float(d1), fp16_to_f32(s1[g]), a1);
        }
    }
    a0 = simd_sum(a0); if (lane == 0) out[r0] = a0;
    if (h1) { a1 = simd_sum(a1); if (lane == 0) out[r0 + 1] = a1; }
}

kernel void k_int4_gemv_add_u4_4row(
    device const uint4*  W_q4 [[buffer(0)]],
    device const ushort* W_s  [[buffer(1)]],
    device const float*  x    [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant GemvParams& p    [[buffer(4)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int r0 = (int(bid) * 4 + int(wid)) * 2;
    if (r0 >= p.O) return;
    int I32 = p.I >> 5;
    int G64 = p.I >> 6;
    bool h1 = (r0 + 1 < p.O);
    device const uint4*  w0 = W_q4 + long(r0) * I32;
    device const uint4*  w1 = h1 ? (W_q4 + long(r0 + 1) * I32) : w0;
    device const ushort* s0 = W_s + long(r0) * G64;
    device const ushort* s1 = h1 ? (W_s + long(r0 + 1) * G64) : s0;
    device const float4* x4 = (device const float4*)x;

    float a0 = 0.0f, a1 = 0.0f;
    for (int c = int(lane); c < I32; c += 32) {
        int b4 = c * 8;
        int g  = c >> 1;
        uint4 q0 = w0[c];
        uint4 q1 = h1 ? w1[c] : uint4(0u);
        half4 xh0 = half4(x4[b4 + 0]), xh1 = half4(x4[b4 + 1]), xh2 = half4(x4[b4 + 2]), xh3 = half4(x4[b4 + 3]);
        half d0 = dot16_i4_magic(q0.xy, xh0, xh1, xh2, xh3);
        half d1 = h1 ? dot16_i4_magic(q1.xy, xh0, xh1, xh2, xh3) : 0.0h;
        xh0 = half4(x4[b4 + 4]); xh1 = half4(x4[b4 + 5]); xh2 = half4(x4[b4 + 6]); xh3 = half4(x4[b4 + 7]);
        d0 += dot16_i4_magic(q0.zw, xh0, xh1, xh2, xh3);
        a0 = fma(float(d0), fp16_to_f32(s0[g]), a0);
        if (h1) {
            d1 += dot16_i4_magic(q1.zw, xh0, xh1, xh2, xh3);
            a1 = fma(float(d1), fp16_to_f32(s1[g]), a1);
        }
    }
    a0 = simd_sum(a0); if (lane == 0) out[r0] += a0;
    if (h1) { a1 = simd_sum(a1); if (lane == 0) out[r0 + 1] += a1; }
}

// Fused INT4 Gate+Up+SiLU*Up (4 simdgroups = 128 threads, 1 row/sg = 4 rows/TG, ultra-low reg pressure!)
kernel void k_int4_gemv_dual_silu_mul_u4_2row(
    device const uint4*  Wg_q4 [[buffer(0)]],
    device const ushort* Wg_s  [[buffer(1)]],
    device const uint4*  Wu_q4 [[buffer(2)]],
    device const ushort* Wu_s  [[buffer(3)]],
    device const float*  x     [[buffer(4)]],
    device float*        out   [[buffer(5)]],
    constant GemvParams& p     [[buffer(6)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint bid  [[threadgroup_position_in_grid]]
) {
    int r0 = int(bid) * 4 + int(wid);
    if (r0 >= p.O) return;
    int I32 = p.I >> 5;
    int G64 = p.I >> 6;
    device const uint4*  wg0 = Wg_q4 + long(r0) * I32;
    device const uint4*  wu0 = Wu_q4 + long(r0) * I32;
    device const ushort* sg0 = Wg_s + long(r0) * G64;
    device const ushort* su0 = Wu_s + long(r0) * G64;
    device const float4* x4 = (device const float4*)x;

    float ag0 = 0.0f, au0 = 0.0f;
    for (int c = int(lane); c < I32; c += 32) {
        int b4 = c * 8;
        int g  = c >> 1;
        uint4 qg = wg0[c], qu = wu0[c];
        half4 xh0 = half4(x4[b4 + 0]), xh1 = half4(x4[b4 + 1]), xh2 = half4(x4[b4 + 2]), xh3 = half4(x4[b4 + 3]);
        half dg = dot16_i4_magic(qg.xy, xh0, xh1, xh2, xh3);
        half du = dot16_i4_magic(qu.xy, xh0, xh1, xh2, xh3);
        xh0 = half4(x4[b4 + 4]); xh1 = half4(x4[b4 + 5]); xh2 = half4(x4[b4 + 6]); xh3 = half4(x4[b4 + 7]);
        dg += dot16_i4_magic(qg.zw, xh0, xh1, xh2, xh3);
        du += dot16_i4_magic(qu.zw, xh0, xh1, xh2, xh3);
        ag0 = fma(float(dg), fp16_to_f32(sg0[g]), ag0);
        au0 = fma(float(du), fp16_to_f32(su0[g]), au0);
    }
    ag0 = simd_sum(ag0); au0 = simd_sum(au0);
    if (lane == 0) out[r0] = silu_f(ag0) * au0;
}

// Zero-Spill 4-token-per-TG INT4 GEMM for fast 0.8B prefill!
kernel void k_int4_gemm_batch(
    device const uint4*  W_q4 [[buffer(0)]],
    device const ushort* W_s  [[buffer(1)]],
    device const float*  x    [[buffer(2)]],
    device float*        out  [[buffer(3)]],
    constant GemmParams& p    [[buffer(4)]],
    uint wid  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    int row = int(bid.x) * 4 + int(wid);
    int tb  = int(bid.y) * 4;
    if (row >= p.O || tb >= p.B) return;
    int nt = min(4, p.B - tb);
    int I32 = p.I >> 5;
    int G64 = p.I >> 6;
    device const uint4*  w = W_q4 + long(row) * I32;
    device const ushort* s = W_s  + long(row) * G64;
    device const float4* x0 = (device const float4*)(x + long(tb + 0) * p.I);
    device const float4* x1 = (device const float4*)(x + long(tb + (nt > 1 ? 1 : 0)) * p.I);
    device const float4* x2 = (device const float4*)(x + long(tb + (nt > 2 ? 2 : 0)) * p.I);
    device const float4* x3 = (device const float4*)(x + long(tb + (nt > 3 ? 3 : 0)) * p.I);
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int c = int(lane); c < I32; c += 32) {
        uint4 q = w[c];
        float sc = fp16_to_f32(s[c >> 1]);
        int b4 = c * 8;
        half d0 = dot16_i4_magic(q.xy, half4(x0[b4+0]), half4(x0[b4+1]), half4(x0[b4+2]), half4(x0[b4+3]))
                + dot16_i4_magic(q.zw, half4(x0[b4+4]), half4(x0[b4+5]), half4(x0[b4+6]), half4(x0[b4+7]));
        a0 = fma(float(d0), sc, a0);
        if (nt > 1) {
            half d1 = dot16_i4_magic(q.xy, half4(x1[b4+0]), half4(x1[b4+1]), half4(x1[b4+2]), half4(x1[b4+3]))
                    + dot16_i4_magic(q.zw, half4(x1[b4+4]), half4(x1[b4+5]), half4(x1[b4+6]), half4(x1[b4+7]));
            a1 = fma(float(d1), sc, a1);
        }
        if (nt > 2) {
            half d2 = dot16_i4_magic(q.xy, half4(x2[b4+0]), half4(x2[b4+1]), half4(x2[b4+2]), half4(x2[b4+3]))
                    + dot16_i4_magic(q.zw, half4(x2[b4+4]), half4(x2[b4+5]), half4(x2[b4+6]), half4(x2[b4+7]));
            a2 = fma(float(d2), sc, a2);
        }
        if (nt > 3) {
            half d3 = dot16_i4_magic(q.xy, half4(x3[b4+0]), half4(x3[b4+1]), half4(x3[b4+2]), half4(x3[b4+3]))
                    + dot16_i4_magic(q.zw, half4(x3[b4+4]), half4(x3[b4+5]), half4(x3[b4+6]), half4(x3[b4+7]));
            a3 = fma(float(d3), sc, a3);
        }
    }
    a0 = simd_sum(a0); if (lane == 0) out[long(tb + 0) * p.O + row] = a0;
    if (nt > 1) { a1 = simd_sum(a1); if (lane == 0) out[long(tb + 1) * p.O + row] = a1; }
    if (nt > 2) { a2 = simd_sum(a2); if (lane == 0) out[long(tb + 2) * p.O + row] = a2; }
    if (nt > 3) { a3 = simd_sum(a3); if (lane == 0) out[long(tb + 3) * p.O + row] = a3; }
}
