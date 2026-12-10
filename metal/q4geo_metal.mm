/*
 * ViewPort-LM Native Apple Silicon Metal Host Runtime & C-ABI FFI Bridge
 * Implements 100% of src/cuda_ffi.rs on Apple M1/M2/M3/M4/M5 chips via Metal 3.2+!
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "q4geo_metal_src.h"

namespace {

// ===========================================================================
// Parameter Structs (Exact ABI Match with metal/q4geo_kernels.metal)
// ===========================================================================
struct GemvParams { int32_t O, I; };
struct RmsParams { int32_t B, G, D; float eps; };
struct ScaleParams { int32_t n; float scale; };
struct HcParams { int32_t B, hc_count, D; };
struct ConvParams { int32_t B, C, state_len, K, dilation, apply_silu, write_back, has_out; };
struct DeltaParams { int32_t B, num_k_heads, num_v_heads, dk, dv, write_back, has_out; };
struct RmsGatedParams { int32_t H, D; float eps; int32_t use_sigmoid; };
struct RopeParams {
    int32_t B, num_q_heads, num_kv_heads, head_dim, rotary_dim;
    int64_t start_pos;
    float rope_theta;
    int32_t use_dpos, use_depth, apply_k_rope, ring_cap, has_kring;
};
struct BvhPoolParams { int32_t M_cones, N_pools, cone_size; };
struct KvEncodeParams { int32_t B, ring_cap, use_dpos; };
struct GqaParams { int32_t B, M; float scale; int32_t use_dpos, n_pages, n_tail; };
struct HadamardParams { int32_t D, has_inv_s; };
struct ArgmaxP2Params { int32_t M, has_hot; };
struct BatchedArgmaxParams { int32_t B, N, has_hot; };
struct CompactKvParams { int32_t L, ring_cap, has_kidx; };
struct EagleAttnParams { int64_t pos; int32_t kv_cap; float rope_theta, scale; int32_t use_dpos; };
struct GemmParams { int32_t B, O, I; };
struct SplitKGemmParams { int32_t B, O, I, KS; };
struct SplitKReduceParams { int32_t total, KS; };
struct HcDownParams { int32_t B, has_blk; };
struct Z3MoeParams { float cb_scale; int32_t Inter, D, K_or_nact, use_dactive, has_cb; };
struct S16Params { float cb_scale; int32_t Inter, D, K_or_B, is_packed; };

// ===========================================================================
// Global Metal Device, Pipeline Cache & Unified-Memory Buffer Registry
// ===========================================================================
struct BufBinding {
    __unsafe_unretained id<MTLBuffer> buf;
    NSUInteger offset;
};

struct BufRec {
    uintptr_t base;
    uintptr_t end;
    id<MTLBuffer> buf; // ARC-retained!
    bool is_slab;
};

struct MetalOp {
    __unsafe_unretained id<MTLComputePipelineState> pso;
    MTLSize grid;
    MTLSize threads;
    int num_bufs;
    BufBinding bufs[12];
    uint32_t write_mask;
    uint32_t tg_mem_bytes;
    bool needs_barrier_before;
    int param_idx;
    uint32_t param_len;
    uint8_t param_bytes[80];
};

struct MetalGraph {
    std::vector<MetalOp> ops;
};

struct Slab {
    uint8_t* base = nullptr;
    size_t cap = 0;
    size_t used = 0;
};

struct DevState {
    id<MTLCommandQueue> queue = nil;
    id<MTLCommandBuffer> cmd = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    id<MTLCommandBuffer> last_submitted = nil;

    // Staging ring for zero-stall q4_h2d_exec_async
    id<MTLBuffer> staging_buf = nil;
    uint8_t* staging_ptr = nullptr;
    size_t staging_cap = 0;
    size_t staging_cur = 0;

    // Internal scratch buffers (argmax + 4 independent rot_scratch buffers)
    void* argmax_vals = nullptr;
    void* argmax_idxs = nullptr;
    void* rot_scratch[4] = {nullptr, nullptr, nullptr, nullptr};
    void* splitk_buf = nullptr;
    int rot_ring = 0;

    // 16 MB slab allocator per logical device -> minimal MTLBuffer residency count!
    std::vector<Slab> slabs;
    size_t total_alloc_bytes = 0;

    // Graph capture & DAG branch state
    bool capturing = false;
    MetalGraph* cap_graph = nullptr;
    int active_branch = 0;
    int dispatches_in_cmd = 0;
};

static std::once_flag g_init_once;
static id<MTLDevice> g_dev = nil;
static id<MTLLibrary> g_lib = nil;
static id<MTLBuffer> g_null_buf = nil;
static std::unordered_map<std::string, id<MTLComputePipelineState>> g_psos;
static std::unordered_map<const void*, std::string> g_pso_names;
static std::shared_mutex g_reg_mu;
static std::vector<BufRec> g_reg; // sorted by base!
static DevState g_devs[8];

// Fast direct pointers to all compiled PSOs (resolved once at init!)
struct PsoTable {
    id<MTLComputePipelineState> copy_bytes, zero_bytes;
    id<MTLComputePipelineState> int8_gemv, int8_gemv_2row, int8_gemv_add_2row, int8_gemv_dual_silu_mul;
    id<MTLComputePipelineState> int8_gemv_u4, int8_gemv_add_u4, int8_gemv_dual_silu_mul_u4;
    id<MTLComputePipelineState> int8_gemv_u4_4row, int8_gemv_add_u4_4row, int8_gemv_dual_silu_mul_u4_2row;
    id<MTLComputePipelineState> int8_gemv_turbo, int8_gemv_add_turbo, int8_gemv_splitk, int8_gemv_dual_silu_mul_turbo;
    id<MTLComputePipelineState> int8_gemm_sg_bn64;
    id<MTLComputePipelineState> bf16_gemv, bf16_gemv_splitk;
    id<MTLComputePipelineState> grouped_rmsnorm, rmsnorm_plain, silu_scale_inplace;
    id<MTLComputePipelineState> hc_mix_mean, hc_inject, shared_merge_hc_inject, ple_gate;
    id<MTLComputePipelineState> add_inplace, silu_mul, shared_merge_batch, apply_sigmoid_gate_inplace;
    id<MTLComputePipelineState> conv1d_step_silu, batched_conv1d_silu_rw, tree_conv1d_silu_ro;
    id<MTLComputePipelineState> deltanet_step, batched_deltanet_chunk_rw, tree_deltanet_ro;
    id<MTLComputePipelineState> rmsnorm_gated, qkv_norm_rope_unified, indexer_norm_rope_unified;
    id<MTLComputePipelineState> spherical_bvh_score_cones, angular_bvh_perhead_score, spherical_bvh_score_pools;
    id<MTLComputePipelineState> int8_encode_append_kv, int8_gqa_decode_dlen, int8_gqa_prefill_unified;
    id<MTLComputePipelineState> int8_gqa_tree_dpos, hot_gqa_decode_f32, int8_gqa_decode_paged;
    id<MTLComputePipelineState> int8_gqa_decode_q8_splitk, int8_gqa_decode_q8_reduce, int8_gqa_prefill_q8_dpos;
    id<MTLComputePipelineState> hadamard64_scale, batched_topk8_router, gpu_build_moe_buckets;
    id<MTLComputePipelineState> argmax_p1, argmax_p2, batched_argmax_remap, topk4_remap, eval_logprob;
    id<MTLComputePipelineState> add_i64, int8_embed_lookup_batch, gather_rows_f32, compact_tree_kv_dpos;
    id<MTLComputePipelineState> eagle_fuse_norm_concat, eagle_rope_append_kv, eagle_gqa_decode;
    id<MTLComputePipelineState> bf16_to_f16, f32_to_f16, f16_to_f32;
    id<MTLComputePipelineState> int8_dequant_f16, h4_dequant_f16, e8_24_dequant_f16;
    id<MTLComputePipelineState> gemm_f16_sg, int8_gemm_batch, bf16_gemm_small_o_splitk, bf16_gemm_batch, bf16_gemm_sg_bm32_bn32;
    id<MTLComputePipelineState> h4_gemv_u32, h4_gemv_splitk, h4_gemv_vec4, h4_gemv_turbo_i2048, h4_gemm_batch_u32, h4_gemm_sg_bn64;
    id<MTLComputePipelineState> h6_gemv_vec4, h6_gemv_u32, h6_gemv_u4, h6_gemv_splitk, h6_gemv_turbo_i2048;
    id<MTLComputePipelineState> h6_gemm_sg_bm8_bn32, h6_gemm_sg_bm32_bn32, h6_gemm_sg_bn64, h6_gemm_sg_bm64_bn64, h6_gemm_sg_bm64_bn128;
    id<MTLComputePipelineState> splitk_reduce_f32, bf16_gemm_small_o_true_splitk;
    id<MTLComputePipelineState> bf16_gemm_na_splitk_bm16_bn32, bf16_gemm_na_splitk_bm32_bn32;
    id<MTLComputePipelineState> h6_gemm_na_splitk_bm16_bn32, h6_gemm_na_splitk_bm32_bn32;
    id<MTLComputePipelineState> h6_gemm_na_bm16_bn64_bk64, h6_gemm_na_bm32_bn64_bk64;
    id<MTLComputePipelineState> h6_gemv_fused_had_i2048, h6_gemv_fused_had_i4096, h6_gemv_fused_had_i512;
    id<MTLComputePipelineState> int4_gemv_u4_4row, int4_gemv_add_u4_4row, int4_gemv_dual_silu_mul_u4_2row, int4_gemm_batch;
    id<MTLComputePipelineState> h6_gemm_batch_vec4, h6_gemm_batch_u32;
    id<MTLComputePipelineState> hc_norm_and_rot_batch, hc_h6_down_silu_and_blk_batch, hc_h6_down_silu_and_blk_b1, hc_h4_down_silu_and_blk;
    id<MTLComputePipelineState> hc_h6_down_silu_sg_bn16, hc_blk_bf16_batch, hc_h6_up_mix_sg;
    id<MTLComputePipelineState> hc_h6_up_rot_mix_batch, hc_h6_up_rot_mix_b1, hc_h4_up_rot_mix;
    id<MTLComputePipelineState> z3_moe_gate_up_silu, z3_moe_down_reduce;
    id<MTLComputePipelineState> z3_moe_sg_gate_up_silu, z3_moe_sg_gate_up_silu_bm8;
    id<MTLComputePipelineState> z3_moe_sg_down_reduce, z3_moe_sg_down_reduce_bm8;
    id<MTLComputePipelineState> h6_moe_packed_gate_up_silu, h6_moe_packed_down_reduce;
    id<MTLComputePipelineState> h6_moe_packed_grouped_gate_up_silu, h6_moe_packed_grouped_down_reduce;
    id<MTLComputePipelineState> sphere16_moe_gate_up_silu_unified, sphere16_moe_down_reduce_unified;
    id<MTLComputePipelineState> sphere16_moe_grouped_gate_up_silu_unified, sphere16_moe_grouped_down_reduce_unified;
    id<MTLComputePipelineState> e8_24_gemv, e8_24_moe_gate_up_silu, e8_24_moe_down_reduce;
} g_p;

static id<MTLComputePipelineState> load_pso(const char* name) {
    NSString* ns = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [g_lib newFunctionWithName:ns];
    if (!fn) {
        fprintf(stderr, "[q4geo_metal] FATAL: missing Metal kernel '%s'\n", name);
        abort();
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [g_dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[q4geo_metal] FATAL: PSO build failed for '%s': %s\n", name, [[err localizedDescription] UTF8String]);
        abort();
    }
    g_psos[name] = pso;
    g_pso_names[(__bridge const void*)pso] = name;
    return pso;
}

static bool g_has_metal4 = false;

static void init_metal() {
    std::call_once(g_init_once, []() {
        @autoreleasepool {
            g_dev = MTLCreateSystemDefaultDevice();
            if (!g_dev) {
                fprintf(stderr, "[q4geo_metal] FATAL: No Metal GPU device available!\n");
                abort();
            }
            NSError* err = nil;
            NSString* src = [[NSString alloc] initWithBytes:Q4GEO_METAL_KERNEL_SRC
                                                     length:Q4GEO_METAL_KERNEL_SRC_LEN
                                                   encoding:NSUTF8StringEncoding];
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {
                opts.mathMode = MTLMathModeFast;
            }
            // Prefer Metal 4 (M5 Neural Accelerators via mpp::tensor_ops::matmul2d), fallback to MSL 3.2 (M1-M4)!
            opts.languageVersion = static_cast<MTLLanguageVersion>((4 << 16) | 0);
            g_lib = [g_dev newLibraryWithSource:src options:opts error:&err];
            if (g_lib) {
                g_has_metal4 = true;
            } else {
                err = nil;
                opts.languageVersion = MTLLanguageVersion3_2;
                g_lib = [g_dev newLibraryWithSource:src options:opts error:&err];
                g_has_metal4 = false;
            }
            if (!g_lib) {
                fprintf(stderr, "[q4geo_metal] FATAL: MSL compile failed:\n%s\n", [[err localizedDescription] UTF8String]);
                abort();
            }
            g_null_buf = [g_dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
            memset([g_null_buf contents], 0, 256);

            #define LP(field, kname) g_p.field = load_pso(kname)
            LP(copy_bytes, "k_copy_bytes");
            LP(zero_bytes, "k_zero_bytes");
            LP(int8_gemv, "k_int8_gemv");
            LP(int8_gemv_2row, "k_int8_gemv_2row");
            LP(int8_gemv_add_2row, "k_int8_gemv_add_2row");
            LP(int8_gemv_dual_silu_mul, "k_int8_gemv_dual_silu_mul");
            LP(int8_gemv_u4, "k_int8_gemv_u4");
            LP(int8_gemv_add_u4, "k_int8_gemv_add_u4");
            LP(int8_gemv_dual_silu_mul_u4, "k_int8_gemv_dual_silu_mul_u4");
            LP(int8_gemv_u4_4row, "k_int8_gemv_u4_4row");
            LP(int8_gemv_add_u4_4row, "k_int8_gemv_add_u4_4row");
            LP(int8_gemv_dual_silu_mul_u4_2row, "k_int8_gemv_dual_silu_mul_u4_2row");
            LP(int8_gemv_turbo, "k_int8_gemv_turbo");
            LP(int8_gemv_add_turbo, "k_int8_gemv_add_turbo");
            LP(int8_gemv_splitk, "k_int8_gemv_splitk");
            LP(int8_gemv_dual_silu_mul_turbo, "k_int8_gemv_dual_silu_mul_turbo");
            LP(int8_gemm_sg_bn64, "k_int8_gemm_sg_bn64");
            LP(bf16_gemv, "k_bf16_gemv");
            LP(bf16_gemv_splitk, "k_bf16_gemv_splitk");
            LP(grouped_rmsnorm, "k_grouped_rmsnorm");
            LP(rmsnorm_plain, "k_rmsnorm_plain");
            LP(silu_scale_inplace, "k_silu_scale_inplace");
            LP(hc_mix_mean, "k_hc_mix_mean");
            LP(hc_inject, "k_hc_inject");
            LP(shared_merge_hc_inject, "k_shared_merge_hc_inject");
            LP(ple_gate, "k_ple_gate");
            LP(add_inplace, "k_add_inplace");
            LP(silu_mul, "k_silu_mul");
            LP(shared_merge_batch, "k_shared_merge_batch");
            LP(apply_sigmoid_gate_inplace, "k_apply_sigmoid_gate_inplace");
            LP(conv1d_step_silu, "k_conv1d_step_silu");
            LP(batched_conv1d_silu_rw, "k_batched_conv1d_silu_rw");
            LP(tree_conv1d_silu_ro, "k_tree_conv1d_silu_ro");
            LP(deltanet_step, "k_deltanet_step");
            LP(batched_deltanet_chunk_rw, "k_batched_deltanet_chunk_rw");
            LP(tree_deltanet_ro, "k_tree_deltanet_ro");
            LP(rmsnorm_gated, "k_rmsnorm_gated");
            LP(qkv_norm_rope_unified, "k_qkv_norm_rope_unified");
            LP(indexer_norm_rope_unified, "k_indexer_norm_rope_unified");
            LP(spherical_bvh_score_cones, "k_spherical_bvh_score_cones");
            LP(angular_bvh_perhead_score, "k_angular_bvh_perhead_score");
            LP(spherical_bvh_score_pools, "k_spherical_bvh_score_pools");
            LP(int8_encode_append_kv, "k_int8_encode_append_kv");
            LP(int8_gqa_decode_dlen, "k_int8_gqa_decode_dlen");
            LP(int8_gqa_prefill_unified, "k_int8_gqa_prefill_unified");
            LP(int8_gqa_tree_dpos, "k_int8_gqa_tree_dpos");
            LP(hot_gqa_decode_f32, "k_hot_gqa_decode_f32");
            LP(int8_gqa_decode_paged, "k_int8_gqa_decode_paged");
            LP(int8_gqa_decode_q8_splitk, "k_int8_gqa_decode_q8_splitk");
            LP(int8_gqa_decode_q8_reduce, "k_int8_gqa_decode_q8_reduce");
            LP(int8_gqa_prefill_q8_dpos, "k_int8_gqa_prefill_q8_dpos");
            LP(hadamard64_scale, "k_hadamard64_scale");
            LP(batched_topk8_router, "k_batched_topk8_router");
            LP(gpu_build_moe_buckets, "k_gpu_build_moe_buckets");
            LP(argmax_p1, "k_argmax_p1");
            LP(argmax_p2, "k_argmax_p2");
            LP(batched_argmax_remap, "k_batched_argmax_remap");
            LP(topk4_remap, "k_topk4_remap");
            LP(eval_logprob, "k_eval_logprob");
            LP(add_i64, "k_add_i64");
            LP(int8_embed_lookup_batch, "k_int8_embed_lookup_batch");
            LP(gather_rows_f32, "k_gather_rows_f32");
            LP(compact_tree_kv_dpos, "k_compact_tree_kv_dpos");
            LP(eagle_fuse_norm_concat, "k_eagle_fuse_norm_concat");
            LP(eagle_rope_append_kv, "k_eagle_rope_append_kv");
            LP(eagle_gqa_decode, "k_eagle_gqa_decode");
            LP(bf16_to_f16, "k_bf16_to_f16");
            LP(f32_to_f16, "k_f32_to_f16");
            LP(f16_to_f32, "k_f16_to_f32");
            LP(int8_dequant_f16, "k_int8_dequant_f16");
            LP(h4_dequant_f16, "k_h4_dequant_f16");
            LP(e8_24_dequant_f16, "k_e8_24_dequant_f16");
            LP(gemm_f16_sg, "k_gemm_f16_sg");
            LP(int8_gemm_batch, "k_int8_gemm_batch");
            LP(bf16_gemm_small_o_splitk, "k_bf16_gemm_small_o_splitk");
            LP(bf16_gemm_small_o_true_splitk, "k_bf16_gemm_small_o_true_splitk");
            LP(bf16_gemm_batch, "k_bf16_gemm_batch");
            LP(bf16_gemm_sg_bm32_bn32, "k_bf16_gemm_sg_bm32_bn32");
            LP(bf16_gemm_na_splitk_bm16_bn32, "k_bf16_gemm_na_splitk_bm16_bn32");
            LP(bf16_gemm_na_splitk_bm32_bn32, "k_bf16_gemm_na_splitk_bm32_bn32");
            LP(splitk_reduce_f32, "k_splitk_reduce_f32");
            LP(h4_gemv_u32, "k_h4_gemv_u32");
            LP(h4_gemv_splitk, "k_h4_gemv_splitk");
            LP(h4_gemv_vec4, "k_h4_gemv_vec4");
            LP(h4_gemv_turbo_i2048, "k_h4_gemv_turbo_i2048");
            LP(h4_gemm_batch_u32, "k_h4_gemm_batch_u32");
            LP(h4_gemm_sg_bn64, "k_h4_gemm_sg_bn64");
            LP(h6_gemv_vec4, "k_h6_gemv_vec4");
            LP(h6_gemv_u32, "k_h6_gemv_u32");
            LP(h6_gemv_u4, "k_h6_gemv_u4");
            LP(h6_gemv_splitk, "k_h6_gemv_splitk");
            LP(h6_gemv_turbo_i2048, "k_h6_gemv_turbo_i2048");
            LP(h6_gemv_fused_had_i2048, "k_h6_gemv_fused_had_i2048");
            LP(h6_gemv_fused_had_i4096, "k_h6_gemv_fused_had_i4096");
            LP(h6_gemv_fused_had_i512, "k_h6_gemv_fused_had_i512");
            LP(int4_gemv_u4_4row, "k_int4_gemv_u4_4row");
            LP(int4_gemv_add_u4_4row, "k_int4_gemv_add_u4_4row");
            LP(int4_gemv_dual_silu_mul_u4_2row, "k_int4_gemv_dual_silu_mul_u4_2row");
            LP(int4_gemm_batch, "k_int4_gemm_batch");
            LP(h6_gemm_sg_bm8_bn32, "k_h6_gemm_sg_bm8_bn32");
            LP(h6_gemm_sg_bm32_bn32, "k_h6_gemm_sg_bm32_bn32");
            LP(h6_gemm_sg_bn64, "k_h6_gemm_sg_bn64");
            LP(h6_gemm_sg_bm64_bn64, "k_h6_gemm_sg_bm64_bn64");
            LP(h6_gemm_sg_bm64_bn128, "k_h6_gemm_sg_bm64_bn128");
            LP(h6_gemm_na_splitk_bm16_bn32, "k_h6_gemm_na_splitk_bm16_bn32");
            LP(h6_gemm_na_splitk_bm32_bn32, "k_h6_gemm_na_splitk_bm32_bn32");
            LP(h6_gemm_na_bm16_bn64_bk64, "k_h6_gemm_na_bm16_bn64_bk64");
            LP(h6_gemm_na_bm32_bn64_bk64, "k_h6_gemm_na_bm32_bn64_bk64");
            LP(h6_gemm_batch_vec4, "k_h6_gemm_batch_vec4");
            LP(h6_gemm_batch_u32, "k_h6_gemm_batch_u32");
            LP(hc_norm_and_rot_batch, "k_hc_norm_and_rot_batch");
            LP(hc_h6_down_silu_and_blk_batch, "k_hc_h6_down_silu_and_blk_batch");
            LP(hc_h6_down_silu_and_blk_b1, "k_hc_h6_down_silu_and_blk_b1");
            LP(hc_h6_down_silu_sg_bn16, "k_hc_h6_down_silu_sg_bn16");
            LP(hc_blk_bf16_batch, "k_hc_blk_bf16_batch");
            LP(hc_h6_up_mix_sg, "k_hc_h6_up_mix_sg");
            LP(hc_h4_down_silu_and_blk, "k_hc_h4_down_silu_and_blk");
            LP(hc_h6_up_rot_mix_batch, "k_hc_h6_up_rot_mix_batch");
            LP(hc_h6_up_rot_mix_b1, "k_hc_h6_up_rot_mix_b1");
            LP(hc_h4_up_rot_mix, "k_hc_h4_up_rot_mix");
            LP(z3_moe_gate_up_silu, "k_z3_moe_gate_up_silu");
            LP(z3_moe_down_reduce, "k_z3_moe_down_reduce");
            LP(z3_moe_sg_gate_up_silu, "k_z3_moe_sg_gate_up_silu");
            LP(z3_moe_sg_gate_up_silu_bm8, "k_z3_moe_sg_gate_up_silu_bm8");
            LP(z3_moe_sg_down_reduce, "k_z3_moe_sg_down_reduce");
            LP(z3_moe_sg_down_reduce_bm8, "k_z3_moe_sg_down_reduce_bm8");
            LP(h6_moe_packed_gate_up_silu, "k_h6_moe_packed_gate_up_silu");
            LP(h6_moe_packed_down_reduce, "k_h6_moe_packed_down_reduce");
            LP(h6_moe_packed_grouped_gate_up_silu, "k_h6_moe_packed_grouped_gate_up_silu");
            LP(h6_moe_packed_grouped_down_reduce, "k_h6_moe_packed_grouped_down_reduce");
            LP(sphere16_moe_gate_up_silu_unified, "k_sphere16_moe_gate_up_silu_unified");
            LP(sphere16_moe_down_reduce_unified, "k_sphere16_moe_down_reduce_unified");
            LP(sphere16_moe_grouped_gate_up_silu_unified, "k_sphere16_moe_grouped_gate_up_silu_unified");
            LP(sphere16_moe_grouped_down_reduce_unified, "k_sphere16_moe_grouped_down_reduce_unified");
            LP(e8_24_gemv, "k_e8_24_gemv");
            LP(e8_24_moe_gate_up_silu, "k_e8_24_moe_gate_up_silu");
            LP(e8_24_moe_down_reduce, "k_e8_24_moe_down_reduce");
            #undef LP
        }
    });
}

static inline int clamp_dev(int dev) {
    return (dev >= 0 && dev < 8) ? dev : 0;
}

static void* raw_alloc_mtl(size_t bytes, bool is_slab) {
    init_metal();
    size_t sz = (bytes + 255ULL) & ~255ULL;
    if (sz == 0) sz = 256;
    id<MTLBuffer> buf = [g_dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (!buf) {
        fprintf(stderr, "[q4geo_metal] Metal OOM allocating %zu bytes!\n", sz);
        return nullptr;
    }
    void* ptr = [buf contents];
    uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
    BufRec rec{base, base + sz, buf, is_slab};
    std::unique_lock<std::shared_mutex> lk(g_reg_mu);
    auto it = std::lower_bound(g_reg.begin(), g_reg.end(), base,
        [](const BufRec& r, uintptr_t b) { return r.base < b; });
    g_reg.insert(it, rec);
    return ptr;
}

static inline BufBinding resolve_ptr(const void* ptr) {
    if (!ptr) return {g_null_buf, 0};
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    std::shared_lock<std::shared_mutex> lk(g_reg_mu);
    auto it = std::upper_bound(g_reg.begin(), g_reg.end(), addr,
        [](uintptr_t a, const BufRec& r) { return a < r.base; });
    if (it != g_reg.begin()) {
        --it;
        if (addr >= it->base && addr < it->end) {
            return {it->buf, static_cast<NSUInteger>(addr - it->base)};
        }
    }
    fprintf(stderr, "[q4geo_metal] FATAL: unregistered GPU pointer %p!\n", ptr);
    abort();
}

static DevState& get_dev(int dev_in) {
    init_metal();
    int d = clamp_dev(dev_in);
    DevState& ds = g_devs[d];
    if (!ds.queue) {
        ds.queue = [g_dev newCommandQueue];
        ds.staging_cap = 16ULL << 20; // 16 MB circular async staging buffer
        ds.staging_buf = [g_dev newBufferWithLength:ds.staging_cap options:MTLResourceStorageModeShared];
        ds.staging_ptr = reinterpret_cast<uint8_t*>([ds.staging_buf contents]);
        ds.staging_cur = 0;
        ds.argmax_vals = raw_alloc_mtl(64 * sizeof(float), true);
        ds.argmax_idxs = raw_alloc_mtl(64 * sizeof(int32_t), true);
        for (int i = 0; i < 4; ++i) {
            ds.rot_scratch[i] = raw_alloc_mtl(32768 * sizeof(float), true);
        }
        ds.splitk_buf = raw_alloc_mtl(4194304 * sizeof(float), true); // 16 MB deterministic Split-K scratch
    }
    return ds;
}

static inline id<MTLComputeCommandEncoder> ensure_encoder(DevState& ds) {
    if (!ds.cmd) {
        ds.cmd = [ds.queue commandBufferWithUnretainedReferences];
        ds.enc = [ds.cmd computeCommandEncoder];
        ds.dispatches_in_cmd = 0;
    } else if (!ds.enc) {
        ds.enc = [ds.cmd computeCommandEncoder];
    }
    return ds.enc;
}

static void flush_async(DevState& ds) {
    if (ds.enc) {
        [ds.enc endEncoding];
        ds.enc = nil;
    }
    if (ds.cmd) {
        [ds.cmd commit];
        ds.last_submitted = ds.cmd;
        ds.cmd = nil;
        ds.dispatches_in_cmd = 0;
    }
}

static void sync_dev(DevState& ds) {
    flush_async(ds);
    if (ds.last_submitted) {
        [ds.last_submitted waitUntilCompleted];
        if ([ds.last_submitted status] == MTLCommandBufferStatusError) {
            NSError* err = [ds.last_submitted error];
            fprintf(stderr, "[q4geo_metal] CommandBuffer ERROR: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown");
        }
        ds.last_submitted = nil;
    }
    ds.staging_cur = 0;
}

static inline void emit_op(
    int dev, id<MTLComputePipelineState> pso,
    MTLSize grid, MTLSize threads,
    std::initializer_list<const void*> ptrs,
    const void* param_data = nullptr, uint32_t param_len = 0,
    uint32_t write_mask = 0xFFFFFFFFu,
    uint32_t tg_mem_bytes = 0
) {
    DevState& ds = get_dev(dev);
    if (ds.capturing && ds.cap_graph) {
        MetalOp op{};
        op.pso = pso;
        op.grid = grid;
        op.threads = threads;
        op.num_bufs = 0;
        for (const void* p : ptrs) {
            op.bufs[op.num_bufs++] = resolve_ptr(p);
        }
        op.write_mask = write_mask;
        op.tg_mem_bytes = tg_mem_bytes;
        op.needs_barrier_before = false;
        op.param_idx = op.num_bufs;
        op.param_len = param_len;
        if (param_data && param_len > 0) {
            memcpy(op.param_bytes, param_data, param_len);
        }
        ds.cap_graph->ops.push_back(op);
        return;
    }
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = ensure_encoder(ds);
        [enc setComputePipelineState:pso];
        int idx = 0;
        for (const void* p : ptrs) {
            BufBinding b = resolve_ptr(p);
            [enc setBuffer:b.buf offset:b.offset atIndex:idx++];
        }
        if (param_data && param_len > 0) {
            [enc setBytes:param_data length:param_len atIndex:idx];
        }
        if (tg_mem_bytes > 0) {
            [enc setThreadgroupMemoryLength:tg_mem_bytes atIndex:0];
        }
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:threads];
        ds.dispatches_in_cmd++;
        if (ds.dispatches_in_cmd >= 2048) {
            flush_async(ds);
        }
    }
}

struct CopyParams { uint64_t nbytes; uint32_t aligned16; };

static inline void emit_d2d_compute(int dev, void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return;
    uint32_t a16 = ((((uintptr_t)dst | (uintptr_t)src) & 15ULL) == 0ULL) ? 1u : 0u;
    CopyParams cp{static_cast<uint64_t>(bytes), a16};
    uint64_t nwork = a16 ? ((cp.nbytes + 15) >> 4) : cp.nbytes;
    NSUInteger nblocks = static_cast<NSUInteger>((nwork + 255) / 256);
    if (nblocks < 1) nblocks = 1;
    if (nblocks > 4096) nblocks = 4096;
    emit_op(dev, g_p.copy_bytes, MTLSizeMake(nblocks, 1, 1), MTLSizeMake(256, 1, 1),
            {src, dst}, &cp, sizeof(cp), (1u << 1));
}

static inline void emit_zero_compute(int dev, void* dst, size_t bytes) {
    if (bytes == 0) return;
    uint32_t a16 = (((uintptr_t)dst & 15ULL) == 0ULL) ? 1u : 0u;
    CopyParams cp{static_cast<uint64_t>(bytes), a16};
    uint64_t nwork = a16 ? ((cp.nbytes + 15) >> 4) : cp.nbytes;
    NSUInteger nblocks = static_cast<NSUInteger>((nwork + 255) / 256);
    if (nblocks < 1) nblocks = 1;
    if (nblocks > 4096) nblocks = 4096;
    emit_op(dev, g_p.zero_bytes, MTLSizeMake(nblocks, 1, 1), MTLSizeMake(256, 1, 1),
            {dst}, &cp, sizeof(cp), (1u << 0));
}

static inline void run_hadamard64(int dev, const float* x, const float* inv_s, const float* signs, float* out, int B, int D) {
    HadamardParams hp{D, inv_s ? 1 : 0};
    emit_op(dev, g_p.hadamard64_scale, MTLSizeMake(D / 64, B, 1), MTLSizeMake(64, 1, 1),
            {x, inv_s, signs, out}, &hp, sizeof(hp), (1u << 3));
}

} // anonymous namespace

// ===========================================================================
// C-ABI Entry Points (100% Match with src/cuda_ffi.rs!)
// ===========================================================================
extern "C" {

int q4_device_count() {
    init_metal();
    return g_dev ? 1 : 0;
}

int q4_device_vram_info(int dev, char* name_buf, int name_len, size_t* total_bytes, size_t* free_bytes) {
    init_metal();
    if (!g_dev) return -1;
    const char* name = [[g_dev name] UTF8String];
    if (name_buf && name_len > 0) {
        int i = 0;
        for (; i < name_len - 1 && name[i] != '\0'; ++i) name_buf[i] = name[i];
        name_buf[i] = '\0';
    }
    size_t total = static_cast<size_t>([g_dev recommendedMaxWorkingSetSize]);
    size_t used = 0;
    for (int d = 0; d < 8; ++d) used += g_devs[d].total_alloc_bytes;
    if (total_bytes) *total_bytes = total;
    if (free_bytes) *free_bytes = (total > used) ? (total - used) : 0;
    return 0;
}

int q4_set_device(int dev) {
    (void)get_dev(dev);
    return 0;
}

size_t q4_alloc_total_bytes(int dev) {
    return g_devs[clamp_dev(dev)].total_alloc_bytes;
}

size_t q4_mem_used_bytes(int dev) {
    size_t used = 0;
    for (int d = 0; d < 8; ++d) used += g_devs[d].total_alloc_bytes;
    return used;
}

void* q4_malloc(int dev, size_t bytes) {
    DevState& ds = get_dev(dev);
    size_t aligned = (bytes + 255ULL) & ~255ULL;
    if (aligned == 0) aligned = 256;
    if (aligned <= (16ULL << 20)) {
        for (int s = static_cast<int>(ds.slabs.size()) - 1; s >= 0; --s) {
            Slab& sl = ds.slabs[s];
            if (sl.used + aligned <= sl.cap) {
                void* ret = sl.base + sl.used;
                sl.used += aligned;
                return ret;
            }
        }
        size_t slab_cap = 16ULL << 20;
        void* base = raw_alloc_mtl(slab_cap, true);
        if (base) {
            ds.slabs.push_back(Slab{reinterpret_cast<uint8_t*>(base), slab_cap, aligned});
            ds.total_alloc_bytes += slab_cap;
            return base;
        }
    }
    void* p = raw_alloc_mtl(aligned, false);
    if (p) ds.total_alloc_bytes += aligned;
    return p;
}

void q4_free(int dev, void* ptr) {
    if (!ptr) return;
    DevState& ds = get_dev(dev);
    sync_dev(ds);
    uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    std::unique_lock<std::shared_mutex> lk(g_reg_mu);
    auto it = std::lower_bound(g_reg.begin(), g_reg.end(), addr,
        [](const BufRec& r, uintptr_t a) { return r.base < a; });
    if (it != g_reg.end() && it->base == addr) {
        if (it->is_slab) return;
        size_t sz = it->end - it->base;
        if (ds.total_alloc_bytes >= sz) ds.total_alloc_bytes -= sz;
        g_reg.erase(it);
    }
}

int q4_memset_zero(int dev, void* ptr, size_t bytes) {
    DevState& ds = get_dev(dev);
    if (!ds.capturing && !ds.cmd && !ds.last_submitted) {
        memset(ptr, 0, bytes);
        return 0;
    }
    emit_zero_compute(dev, ptr, bytes);
    return 0;
}

int q4_h2d(int dev, void* dst, const void* src, size_t bytes) {
    DevState& ds = get_dev(dev);
    sync_dev(ds);
    if (bytes > 0) memcpy(dst, src, bytes);
    return 0;
}

int q4_d2h(int dev, void* dst, const void* src, size_t bytes) {
    DevState& ds = get_dev(dev);
    sync_dev(ds);
    if (bytes > 0) memcpy(dst, src, bytes);
    return 0;
}

int q4_d2d(int dev, void* dst, const void* src, size_t bytes) {
    emit_d2d_compute(dev, dst, src, bytes);
    return 0;
}

int q4_peer_copy(int dst_dev, void* dst, int src_dev, const void* src, size_t bytes) {
    DevState& s_src = get_dev(src_dev);
    DevState& s_dst = get_dev(dst_dev);
    sync_dev(s_src);
    if (clamp_dev(dst_dev) != clamp_dev(src_dev)) sync_dev(s_dst);
    if (bytes > 0) memcpy(dst, src, bytes);
    return 0;
}

int q4_sync(int dev) {
    sync_dev(get_dev(dev));
    return 0;
}

int q4_h2d_exec_async(int dev, void* dst, const void* src, size_t bytes) {
    if (bytes == 0) return 0;
    DevState& ds = get_dev(dev);
    // If idle, direct unified-memory memcpy!
    if (!ds.capturing && !ds.cmd && !ds.last_submitted) {
        memcpy(dst, src, bytes);
        return 0;
    }
    // Otherwise copy into staging ring + GPU copy kernel to preserve stream ordering without stalling!
    size_t aligned = (bytes + 255ULL) & ~255ULL;
    if (!ds.capturing && aligned <= (4ULL << 20)) {
        if (ds.staging_cur + aligned > ds.staging_cap) {
            sync_dev(ds);
            memcpy(dst, src, bytes);
            return 0;
        }
        size_t off = ds.staging_cur;
        ds.staging_cur += aligned;
        memcpy(ds.staging_ptr + off, src, bytes);
        @autoreleasepool {
            id<MTLComputeCommandEncoder> enc = ensure_encoder(ds);
            BufBinding dst_b = resolve_ptr(dst);
            uint32_t a16 = (((uintptr_t)dst & 15ULL) == 0ULL) ? 1u : 0u;
            CopyParams cp{static_cast<uint64_t>(bytes), a16};
            uint64_t nwork = a16 ? ((cp.nbytes + 15) >> 4) : cp.nbytes;
            NSUInteger nblocks = static_cast<NSUInteger>((nwork + 255) / 256);
            if (nblocks < 1) nblocks = 1;
            if (nblocks > 4096) nblocks = 4096;
            [enc setComputePipelineState:g_p.copy_bytes];
            [enc setBuffer:ds.staging_buf offset:off atIndex:0];
            [enc setBuffer:dst_b.buf offset:dst_b.offset atIndex:1];
            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(nblocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds.dispatches_in_cmd++;
        }
        return 0;
    }
    sync_dev(ds);
    memcpy(dst, src, bytes);
    return 0;
}

int q4_graph_begin(int dev) {
    DevState& ds = get_dev(dev);
    sync_dev(ds);
    ds.capturing = true;
    ds.cap_graph = new MetalGraph();
    ds.cap_graph->ops.reserve(512);
    return 0;
}

void* q4_graph_end(int dev) {
    DevState& ds = get_dev(dev);
    ds.capturing = false;
    MetalGraph* g = ds.cap_graph;
    ds.cap_graph = nullptr;
    return reinterpret_cast<void*>(g);
}

int q4_graph_launch(int dev, void* exec) {
    if (!exec) return -1;
    MetalGraph* g = reinterpret_cast<MetalGraph*>(exec);
    DevState& ds = get_dev(dev);
    if (ds.capturing && ds.cap_graph) {
        ds.cap_graph->ops.insert(ds.cap_graph->ops.end(), g->ops.begin(), g->ops.end());
        return 0;
    }
    static int s_prof = -1;
    if (s_prof < 0) s_prof = getenv("Q4_METAL_PROF") ? atoi(getenv("Q4_METAL_PROF")) : 0;
    static int s_prof_idx = 0;
    if (s_prof > 0 && g->ops.size() > 200) {
        s_prof_idx++;
    }
    if (s_prof > 0 && g->ops.size() > 200 && s_prof_idx == s_prof) {
        sync_dev(ds);
        std::unordered_map<std::string, double> gpu_ms;
        std::unordered_map<std::string, int> counts;
        double sum_gpu = 0.0;
        @autoreleasepool {
            for (const MetalOp& op : g->ops) {
                id<MTLCommandBuffer> cb = [ds.queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:op.pso];
                for (int i = 0; i < op.num_bufs; ++i) {
                    [e setBuffer:op.bufs[i].buf offset:op.bufs[i].offset atIndex:i];
                }
                if (op.param_len > 0) {
                    [e setBytes:op.param_bytes length:op.param_len atIndex:op.param_idx];
                }
                if (op.tg_mem_bytes > 0) {
                    [e setThreadgroupMemoryLength:op.tg_mem_bytes atIndex:0];
                }
                [e dispatchThreadgroups:op.grid threadsPerThreadgroup:op.threads];
                [e endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                const std::string& nm = g_pso_names[(__bridge const void*)op.pso];
                gpu_ms[nm] += ms;
                counts[nm] += 1;
                sum_gpu += ms;
            }
        }
        // Also measure batched GPU time of the full graph in ONE command buffer!
        auto t_cpu0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cb = [ds.queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        id<MTLComputePipelineState> cur = nil;
        for (const MetalOp& op : g->ops) {
            if (op.pso != cur) { [e setComputePipelineState:op.pso]; cur = op.pso; }
            for (int i = 0; i < op.num_bufs; ++i) [e setBuffer:op.bufs[i].buf offset:op.bufs[i].offset atIndex:i];
            if (op.param_len > 0) [e setBytes:op.param_bytes length:op.param_len atIndex:op.param_idx];
            if (op.tg_mem_bytes > 0) [e setThreadgroupMemoryLength:op.tg_mem_bytes atIndex:0];
            [e dispatchThreadgroups:op.grid threadsPerThreadgroup:op.threads];
        }
        [e endEncoding];
        double t_enc = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();
        [cb commit];
        [cb waitUntilCompleted];
        double batch_gpu = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
        double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();
        fprintf(stderr, "\n[Q4_METAL_PROF #%d] ops=%zu | sum_iso_gpu=%.3fms | batched_gpu=%.3fms | cpu_enc=%.3fms | wall=%.3fms\n",
                s_prof_idx, g->ops.size(), sum_gpu, batch_gpu, t_enc, wall_ms);
        std::vector<std::pair<double, std::string>> rows;
        for (auto& kv : gpu_ms) rows.push_back({kv.second, kv.first});
        std::sort(rows.begin(), rows.end(), [](auto& a, auto& b){ return a.first > b.first; });
        for (auto& r : rows) {
            fprintf(stderr, "  %-36s : %4d ops | %7.3f ms (%5.1f%%)\n",
                    r.second.c_str(), counts[r.second], r.first, 100.0 * r.first / (sum_gpu + 1e-9));
        }
        return 0;
    }
    @autoreleasepool {
        id<MTLComputeCommandEncoder> enc = ensure_encoder(ds);
        id<MTLComputePipelineState> cur_pso = nil;
        for (const MetalOp& op : g->ops) {
            if (op.pso != cur_pso) {
                [enc setComputePipelineState:op.pso];
                cur_pso = op.pso;
            }
            for (int i = 0; i < op.num_bufs; ++i) {
                [enc setBuffer:op.bufs[i].buf offset:op.bufs[i].offset atIndex:i];
            }
            if (op.param_len > 0) {
                [enc setBytes:op.param_bytes length:op.param_len atIndex:op.param_idx];
            }
            if (op.tg_mem_bytes > 0) {
                [enc setThreadgroupMemoryLength:op.tg_mem_bytes atIndex:0];
            }
            [enc dispatchThreadgroups:op.grid threadsPerThreadgroup:op.threads];
        }
        ds.dispatches_in_cmd += static_cast<int>(g->ops.size());
        if (ds.dispatches_in_cmd >= 256) {
            flush_async(ds);
        }
    }
    return 0;
}

void q4_graph_destroy(void* exec) {
    if (exec) delete reinterpret_cast<MetalGraph*>(exec);
}

void q4_dag_fork(int dev, int br) {
    if (br >= 0 && br < 4) g_devs[clamp_dev(dev)].active_branch = br;
}
void q4_dag_select(int dev, int br) {
    if (br >= 0 && br < 4) g_devs[clamp_dev(dev)].active_branch = br;
}
void q4_dag_join(int dev, int br) {
    (void)br;
    g_devs[clamp_dev(dev)].active_branch = 0;
}

void* q4_host_alloc(size_t bytes) {
    void* p = nullptr;
    if (posix_memalign(&p, 4096, bytes > 0 ? bytes : 4096) != 0) return nullptr;
    return p;
}
void q4_host_free(void* ptr) { free(ptr); }
void q4_h2d_async(int dev, void* dst, const void* src, size_t bytes) {
    q4_h2d_exec_async(dev, dst, src, bytes);
}
void q4_copy_stream_sync(int dev) { (void)dev; }
void q4_copy_event_wait(int dev) { (void)dev; }

// ---- GEMV ----
static inline bool is_aligned16(const void* a, const void* b) {
    return ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 15ULL) == 0;
}

void q4_int8_gemv(int dev, const int8_t* W_q, const uint16_t* W_s, const float* x, float* out, int O, int I) {
    GemvParams p{O, I};
    if ((I & 15) == 0 && is_aligned16(W_q, x)) {
        if (O <= 128 && I >= 512) {
            emit_op(dev, g_p.int8_gemv_splitk, MTLSizeMake(O, 1, 1), MTLSizeMake(128, 1, 1),
                    {W_q, W_s, x, out}, &p, sizeof(p), (1u << 3));
            return;
        }
        if (O >= 16384 && I <= 4096) {
            uint32_t tg_mem = ((uint32_t(I) * sizeof(float) + 15u) & ~15u);
            emit_op(dev, g_p.int8_gemv_turbo, MTLSizeMake((O + 15) / 16, 1, 1), MTLSizeMake(256, 1, 1),
                    {W_q, W_s, x, out}, &p, sizeof(p), (1u << 3), tg_mem);
            return;
        }
        emit_op(dev, g_p.int8_gemv_u4, MTLSizeMake((O + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1),
                {W_q, W_s, x, out}, &p, sizeof(p), (1u << 3));
        return;
    }
    emit_op(dev, g_p.int8_gemv, MTLSizeMake((O + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1),
            {W_q, W_s, x, out}, &p, sizeof(p), (1u << 3));
}

void q4_int8_gemv_dp4a(int dev, const int8_t* W_q, const uint16_t* W_s, const float* x, float* out, int O, int I) {
    q4_int8_gemv(dev, W_q, W_s, x, out, O, I);
}

void q4_int8_gemv_dp4a_add(int dev, const int8_t* W_q, const uint16_t* W_s, const float* x, float* out, int O, int I) {
    GemvParams p{O, I};
    if ((I & 15) == 0 && is_aligned16(W_q, x)) {
        emit_op(dev, g_p.int8_gemv_add_u4, MTLSizeMake((O + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1),
                {W_q, W_s, x, out}, &p, sizeof(p), (1u << 3));
        return;
    }
    emit_op(dev, g_p.int8_gemv_add_2row, MTLSizeMake((O + 7) / 8, 1, 1), MTLSizeMake(128, 1, 1),
            {W_q, W_s, x, out}, &p, sizeof(p), (1u << 3));
}

void q4_int8_gemv_dp4a_dual_silu_mul(
    int dev, const int8_t* Wg_q, const uint16_t* Wg_s,
    const int8_t* Wu_q, const uint16_t* Wu_s,
    const float* x, float* out, int O, int I
) {
    GemvParams p{O, I};
    if ((I & 15) == 0 && is_aligned16(Wg_q, x) && is_aligned16(Wu_q, x)) {
        emit_op(dev, g_p.int8_gemv_dual_silu_mul_u4, MTLSizeMake((O + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1),
                {Wg_q, Wg_s, Wu_q, Wu_s, x, out}, &p, sizeof(p), (1u << 5));
        return;
    }
    emit_op(dev, g_p.int8_gemv_dual_silu_mul, MTLSizeMake((O + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1),
            {Wg_q, Wg_s, Wu_q, Wu_s, x, out}, &p, sizeof(p), (1u << 5));
}

void q4_bf16_gemv(int dev, const uint16_t* W_bf16, const float* x, float* out, int O, int I) {
    GemvParams p{O, I};
    if (O <= 64) {
        emit_op(dev, g_p.bf16_gemv_splitk, MTLSizeMake(O, 1, 1), MTLSizeMake(256, 1, 1),
                {W_bf16, x, out}, &p, sizeof(p), (1u << 2));
    } else {
        emit_op(dev, g_p.bf16_gemv, MTLSizeMake((O + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1),
                {W_bf16, x, out}, &p, sizeof(p), (1u << 2));
    }
}

// ---- Norms, HC, PLE, Elementwise ----
void q4_grouped_rmsnorm(int dev, const float* x, const uint16_t* w, float* out, int G, int D, float eps) {
    RmsParams p{1, G, D, eps};
    emit_op(dev, g_p.grouped_rmsnorm, MTLSizeMake(G, 1, 1), MTLSizeMake(256, 1, 1), {x, w, out}, &p, sizeof(p), (1u << 2));
}
void q4_batched_grouped_rmsnorm(int dev, const float* x, const uint16_t* w, float* out, int B, int G, int D, float eps) {
    RmsParams p{B, G, D, eps};
    emit_op(dev, g_p.grouped_rmsnorm, MTLSizeMake(G, B, 1), MTLSizeMake(256, 1, 1), {x, w, out}, &p, sizeof(p), (1u << 2));
}
void q4_rmsnorm_plain(int dev, const float* x, const uint16_t* w, float* out, int D, float eps) {
    RmsParams p{1, 1, D, eps};
    emit_op(dev, g_p.rmsnorm_plain, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1), {x, w, out}, &p, sizeof(p), (1u << 2));
}
void q4_silu_scale_inplace(int dev, float* x, int n, float scale) {
    ScaleParams p{n, scale};
    emit_op(dev, g_p.silu_scale_inplace, MTLSizeMake((n + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), {x}, &p, sizeof(p), (1u << 0));
}
void q4_hc_mix_mean(int dev, const float* up_out, const float* normed, float* mixed, int hc_count, int D) {
    HcParams p{1, hc_count, D};
    emit_op(dev, g_p.hc_mix_mean, MTLSizeMake((D + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), {up_out, normed, mixed}, &p, sizeof(p), (1u << 2));
}
void q4_batched_hc_mix_mean(int dev, const float* up_out, const float* normed, float* mixed, int B, int hc_count, int D) {
    HcParams p{B, hc_count, D};
    emit_op(dev, g_p.hc_mix_mean, MTLSizeMake((D + 255) / 256, B, 1), MTLSizeMake(256, 1, 1), {up_out, normed, mixed}, &p, sizeof(p), (1u << 2));
}
void q4_hc_inject(int dev, float* hyper, const float* block_y, const float* blk_raw, int hc_count, int D) {
    HcParams p{1, hc_count, D};
    emit_op(dev, g_p.hc_inject, MTLSizeMake((D + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), {hyper, block_y, blk_raw}, &p, sizeof(p), (1u << 0));
}
void q4_batched_hc_inject(int dev, float* hyper, const float* block_y, const float* blk_raw, int B, int hc_count, int D) {
    HcParams p{B, hc_count, D};
    emit_op(dev, g_p.hc_inject, MTLSizeMake((D + 255) / 256, B, 1), MTLSizeMake(256, 1, 1), {hyper, block_y, blk_raw}, &p, sizeof(p), (1u << 0));
}
void q4_shared_merge_hc_inject(int dev, float* hyper, const float* exp_out, const float* sh_out, const float* sh_gate, const float* blk_raw, int hc_count, int D) {
    HcParams p{1, hc_count, D};
    emit_op(dev, g_p.shared_merge_hc_inject, MTLSizeMake((D + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1),
            {hyper, exp_out, sh_out, sh_gate, blk_raw}, &p, sizeof(p), (1u << 0));
}
void q4_ple_gate(int dev, const float* kn, const float* qn, const float* val, float* gv, int hc_count, int D) {
    HcParams p{1, hc_count, D};
    emit_op(dev, g_p.ple_gate, MTLSizeMake(hc_count, 1, 1), MTLSizeMake(256, 1, 1), {kn, qn, val, gv}, &p, sizeof(p), (1u << 3));
}
void q4_batched_ple_gate(int dev, const float* kn, const float* qn, const float* val, float* gv, int B, int hc_count, int D) {
    HcParams p{B, hc_count, D};
    emit_op(dev, g_p.ple_gate, MTLSizeMake(hc_count, B, 1), MTLSizeMake(256, 1, 1), {kn, qn, val, gv}, &p, sizeof(p), (1u << 3));
}
void q4_add_inplace(int dev, float* dst, const float* src, int n) {
    emit_op(dev, g_p.add_inplace, MTLSizeMake((n + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), {dst, src}, &n, sizeof(n), (1u << 0));
}
void q4_silu_mul(int dev, const float* g, const float* u, float* out, int n) {
    emit_op(dev, g_p.silu_mul, MTLSizeMake((n + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), {g, u, out}, &n, sizeof(n), (1u << 2));
}
void q4_shared_merge(int dev, float* exp_out, const float* sh_out, const float* sh_gate, int D) {
    int32_t bd[2] = {1, D};
    emit_op(dev, g_p.shared_merge_batch, MTLSizeMake((D + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), {exp_out, sh_out, sh_gate}, bd, sizeof(bd), (1u << 0));
}
void q4_shared_merge_batch(int dev, float* exp_out, const float* sh_out, const float* sh_gate, int B, int D) {
    int32_t bd[2] = {B, D};
    emit_op(dev, g_p.shared_merge_batch, MTLSizeMake((D + 255) / 256, B, 1), MTLSizeMake(256, 1, 1), {exp_out, sh_out, sh_gate}, bd, sizeof(bd), (1u << 0));
}
void q4_apply_sigmoid_gate_inplace(int dev, float* out, const float* gate, int N) {
    emit_op(dev, g_p.apply_sigmoid_gate_inplace, MTLSizeMake((N + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), {out, gate}, &N, sizeof(N), (1u << 0));
}

// ---- Conv1d & DeltaNet ----
void q4_conv1d_step_silu(int dev, const float* x_new, float* conv_state, const uint16_t* weight, float* out, int C, int state_len, int K, int dilation, int apply_silu) {
    ConvParams p{1, C, state_len, K, dilation, apply_silu, 1, 1};
    emit_op(dev, g_p.conv1d_step_silu, MTLSizeMake((C + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), {x_new, conv_state, weight, out}, &p, sizeof(p), (1u << 1) | (1u << 3));
}
void q4_batched_conv1d_silu(int dev, const float* x_in, float* conv_state, const uint16_t* weight, float* out, int B, int C, int state_len, int dilation) {
    ConvParams p{B, C, state_len, 4, dilation, 1, 1, out ? 1 : 0};
    emit_op(dev, g_p.batched_conv1d_silu_rw, MTLSizeMake((C + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), {x_in, conv_state, weight, out}, &p, sizeof(p), (1u << 1) | (1u << 3));
}
void q4_batched_conv1d_silu_rw(int dev, const float* x_in, float* conv_state, const uint16_t* weight, float* out, int B, int C, int state_len, int dilation, int write_back) {
    ConvParams p{B, C, state_len, 4, dilation, 1, write_back, out ? 1 : 0};
    uint32_t wm = (write_back ? (1u << 1) : 0u) | (out ? (1u << 3) : 0u);
    emit_op(dev, g_p.batched_conv1d_silu_rw, MTLSizeMake((C + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), {x_in, conv_state, weight, out}, &p, sizeof(p), wm);
}
void q4_tree_conv1d_silu_ro(int dev, const float* x_in, const float* conv_state, const uint16_t* weight, const int32_t* d_parent, float* out, int B, int C, int state_len, int dilation) {
    ConvParams p{B, C, state_len, 4, dilation, 1, 0, 1};
    emit_op(dev, g_p.tree_conv1d_silu_ro, MTLSizeMake((C + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), {x_in, conv_state, weight, d_parent, out}, &p, sizeof(p), (1u << 4));
}
void q4_deltanet_step(int dev, const float* qkv_conv, const float* a_in, const float* b_in, const uint16_t* A_log, const uint16_t* dt_bias, float* S, float* out, int num_k_heads, int num_v_heads, int dk, int dv) {
    DeltaParams p{1, num_k_heads, num_v_heads, dk, dv, 1, 1};
    emit_op(dev, g_p.deltanet_step, MTLSizeMake((dv + 31) / 32, num_v_heads, 1), MTLSizeMake(256, 1, 1),
            {qkv_conv, a_in, b_in, A_log, dt_bias, S, out}, &p, sizeof(p), (1u << 5) | (1u << 6));
}
void q4_batched_deltanet_chunk(int dev, const float* qkv_conv, const float* a_in, const float* b_in, const uint16_t* A_log, const uint16_t* dt_bias, float* S, float* out, int B, int num_k_heads, int num_v_heads, int dk, int dv) {
    DeltaParams p{B, num_k_heads, num_v_heads, dk, dv, 1, out ? 1 : 0};
    emit_op(dev, g_p.batched_deltanet_chunk_rw, MTLSizeMake((dv + 31) / 32, num_v_heads, 1), MTLSizeMake(256, 1, 1),
            {qkv_conv, a_in, b_in, A_log, dt_bias, S, out}, &p, sizeof(p), (1u << 5) | (out ? (1u << 6) : 0u));
}
void q4_batched_deltanet_chunk_rw(int dev, const float* qkv_conv, const float* a_in, const float* b_in, const uint16_t* A_log, const uint16_t* dt_bias, float* S, float* out, int B, int num_k_heads, int num_v_heads, int dk, int dv, int write_back) {
    DeltaParams p{B, num_k_heads, num_v_heads, dk, dv, write_back, out ? 1 : 0};
    uint32_t wm = (write_back ? (1u << 5) : 0u) | (out ? (1u << 6) : 0u);
    emit_op(dev, g_p.batched_deltanet_chunk_rw, MTLSizeMake((dv + 31) / 32, num_v_heads, 1), MTLSizeMake(256, 1, 1),
            {qkv_conv, a_in, b_in, A_log, dt_bias, S, out}, &p, sizeof(p), wm);
}
void q4_tree_deltanet_ro(int dev, const float* qkv_conv, const float* a_in, const float* b_in, const uint16_t* A_log, const uint16_t* dt_bias, const float* S_init, float* tree_S_buf, const int32_t* d_dfs_ops, float* out, int B, int num_k_heads, int num_v_heads, int dk, int dv) {
    DeltaParams p{B, num_k_heads, num_v_heads, dk, dv, 0, 1};
    emit_op(dev, g_p.tree_deltanet_ro, MTLSizeMake((dv + 31) / 32, num_v_heads, 1), MTLSizeMake(32, 1, 1),
            {qkv_conv, a_in, b_in, A_log, dt_bias, S_init, tree_S_buf, d_dfs_ops, out}, &p, sizeof(p), (1u << 6) | (1u << 8));
}
void q4_rmsnorm_gated(int dev, const float* x, const float* z, const uint16_t* w, float* out, int H, int D, float eps, int use_sigmoid) {
    RmsGatedParams p{H, D, eps, use_sigmoid};
    emit_op(dev, g_p.rmsnorm_gated, MTLSizeMake(H, 1, 1), MTLSizeMake(128, 1, 1), {x, z, w, out}, &p, sizeof(p), (1u << 3));
}

// ---- QKV & Indexer Norm+RoPE ----
void q4_qkv_norm_rope(int dev, const float* q_raw, const float* k_raw, const uint16_t* q_nw, const uint16_t* k_nw, float* q_out, float* gate_out, float* k_out, int num_q_heads, int num_kv_heads, int head_dim, int rotary_dim, int64_t pos, float rope_theta) {
    RopeParams p{1, num_q_heads, num_kv_heads, head_dim, rotary_dim, pos, rope_theta, 0, 0, 1, 0, 0};
    emit_op(dev, g_p.qkv_norm_rope_unified, MTLSizeMake(num_q_heads + num_kv_heads, 1, 1), MTLSizeMake(256, 1, 1),
            {q_raw, k_raw, q_nw, k_nw, q_out, gate_out, k_out, nullptr, nullptr}, &p, sizeof(p), (1u << 4) | (1u << 5) | (1u << 6));
}
void q4_qkv_norm_rope_dpos(int dev, const float* q_raw, const float* k_raw, const uint16_t* q_nw, const uint16_t* k_nw, float* q_out, float* gate_out, float* k_out, int num_q_heads, int num_kv_heads, int head_dim, int rotary_dim, const int64_t* d_pos, float rope_theta) {
    RopeParams p{1, num_q_heads, num_kv_heads, head_dim, rotary_dim, 0, rope_theta, 1, 0, 1, 0, 0};
    emit_op(dev, g_p.qkv_norm_rope_unified, MTLSizeMake(num_q_heads + num_kv_heads, 1, 1), MTLSizeMake(256, 1, 1),
            {q_raw, k_raw, q_nw, k_nw, q_out, gate_out, k_out, d_pos, nullptr}, &p, sizeof(p), (1u << 4) | (1u << 5) | (1u << 6));
}
void q4_batched_qkv_norm_rope(int dev, const float* q_raw, const float* k_raw, const uint16_t* q_nw, const uint16_t* k_nw, float* q_out, float* gate_out, float* k_out, int B, int num_q_heads, int num_kv_heads, int head_dim, int rotary_dim, int64_t start_pos, float rope_theta) {
    RopeParams p{B, num_q_heads, num_kv_heads, head_dim, rotary_dim, start_pos, rope_theta, 0, 0, 1, 0, 0};
    emit_op(dev, g_p.qkv_norm_rope_unified, MTLSizeMake(num_q_heads + num_kv_heads, B, 1), MTLSizeMake(256, 1, 1),
            {q_raw, k_raw, q_nw, k_nw, q_out, gate_out, k_out, nullptr, nullptr}, &p, sizeof(p), (1u << 4) | (1u << 5) | (1u << 6));
}
void q4_batched_qkv_norm_rope_dpos(int dev, const float* q_raw, const float* k_raw, const uint16_t* q_nw, const uint16_t* k_nw, float* q_out, float* gate_out, float* k_out, int B, int num_q_heads, int num_kv_heads, int head_dim, int rotary_dim, const int64_t* d_pos, float rope_theta) {
    RopeParams p{B, num_q_heads, num_kv_heads, head_dim, rotary_dim, 0, rope_theta, 1, 0, 1, 0, 0};
    emit_op(dev, g_p.qkv_norm_rope_unified, MTLSizeMake(num_q_heads + num_kv_heads, B, 1), MTLSizeMake(256, 1, 1),
            {q_raw, k_raw, q_nw, k_nw, q_out, gate_out, k_out, d_pos, nullptr}, &p, sizeof(p), (1u << 4) | (1u << 5) | (1u << 6));
}
void q4_tree_qkv_norm_rope_dpos(int dev, const float* q_raw, const float* k_raw, const uint16_t* q_nw, const uint16_t* k_nw, float* q_out, float* gate_out, float* k_out, int B, int num_q_heads, int num_kv_heads, int head_dim, int rotary_dim, const int64_t* d_pos, const int32_t* d_depth, float rope_theta) {
    RopeParams p{B, num_q_heads, num_kv_heads, head_dim, rotary_dim, 0, rope_theta, 1, 1, 1, 0, 0};
    emit_op(dev, g_p.qkv_norm_rope_unified, MTLSizeMake(num_q_heads + num_kv_heads, B, 1), MTLSizeMake(256, 1, 1),
            {q_raw, k_raw, q_nw, k_nw, q_out, gate_out, k_out, d_pos, d_depth}, &p, sizeof(p), (1u << 4) | (1u << 5) | (1u << 6));
}
void q4_indexer_norm_rope(int dev, const float* qk_raw, const uint16_t* q_nw, const uint16_t* k_nw, float* q_out, float* k_out, int n_heads, int head_dim, int rotary_dim, int64_t pos, float rope_theta, int apply_k_rope) {
    RopeParams p{1, n_heads, 1, head_dim, rotary_dim, pos, rope_theta, 0, 0, apply_k_rope, 0, 0};
    emit_op(dev, g_p.indexer_norm_rope_unified, MTLSizeMake(n_heads + 1, 1, 1), MTLSizeMake(128, 1, 1),
            {qk_raw, q_nw, k_nw, q_out, k_out, nullptr, nullptr}, &p, sizeof(p), (1u << 3) | (1u << 4));
}
void q4_indexer_norm_rope_dpos(int dev, const float* qk_raw, const uint16_t* q_nw, const uint16_t* k_nw, float* q_out, float* k_out, float* k_ring, int ring_cap, int n_heads, int head_dim, int rotary_dim, const int64_t* d_pos, float rope_theta, int apply_k_rope) {
    RopeParams p{1, n_heads, 1, head_dim, rotary_dim, 0, rope_theta, 1, 0, apply_k_rope, ring_cap, k_ring ? 1 : 0};
    emit_op(dev, g_p.indexer_norm_rope_unified, MTLSizeMake(n_heads + 1, 1, 1), MTLSizeMake(128, 1, 1),
            {qk_raw, q_nw, k_nw, q_out, k_out, k_ring, d_pos}, &p, sizeof(p), (1u << 3) | (1u << 4) | (k_ring ? (1u << 5) : 0u));
}
void q4_batched_indexer_norm_rope(int dev, const float* qk_raw, const uint16_t* q_nw, const uint16_t* k_nw, float* q_out, float* k_out, int B, int n_heads, int head_dim, int rotary_dim, int64_t start_pos, float rope_theta, int apply_k_rope) {
    RopeParams p{B, n_heads, 1, head_dim, rotary_dim, start_pos, rope_theta, 0, 0, apply_k_rope, 0, 0};
    emit_op(dev, g_p.indexer_norm_rope_unified, MTLSizeMake(n_heads + 1, B, 1), MTLSizeMake(128, 1, 1),
            {qk_raw, q_nw, k_nw, q_out, k_out, nullptr, nullptr}, &p, sizeof(p), (1u << 3) | (1u << 4));
}
void q4_batched_indexer_norm_rope_dpos(int dev, const float* qk_raw, const uint16_t* q_nw, const uint16_t* k_nw, float* q_out, float* k_out, float* k_ring, int ring_cap, int B, int n_heads, int head_dim, int rotary_dim, const int64_t* d_pos, float rope_theta) {
    RopeParams p{B, n_heads, 1, head_dim, rotary_dim, 0, rope_theta, 1, 0, 1, ring_cap, k_ring ? 1 : 0};
    emit_op(dev, g_p.indexer_norm_rope_unified, MTLSizeMake(n_heads + 1, B, 1), MTLSizeMake(128, 1, 1),
            {qk_raw, q_nw, k_nw, q_out, k_out, k_ring, d_pos}, &p, sizeof(p), (1u << 3) | (1u << 4) | (k_ring ? (1u << 5) : 0u));
}

// ---- BVH & GQA Attention ----
void q4_spherical_bvh_score_cones(int dev, const float* q_idx, const int8_t* cone_c, const float* cone_cos_r, const float* cone_sin_r, const float* cone_knorm, float* cone_ub, int N_cones) {
    emit_op(dev, g_p.spherical_bvh_score_cones, MTLSizeMake((N_cones + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1),
            {q_idx, cone_c, cone_cos_r, cone_sin_r, cone_knorm, cone_ub}, &N_cones, sizeof(N_cones), (1u << 5));
}
void q4_angular_bvh_perhead_score(int dev, const float* q_idx, const int8_t* cone_c, const float* cone_sin_r, const float* cone_knorm, float* cone_score, int N_cones) {
    emit_op(dev, g_p.angular_bvh_perhead_score, MTLSizeMake((N_cones + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1),
            {q_idx, cone_c, cone_sin_r, cone_knorm, cone_score}, &N_cones, sizeof(N_cones), (1u << 4));
}
void q4_spherical_bvh_score_pools(int dev, const float* q_idx, const int8_t* k_pools_q, const uint16_t* k_pools_s, const int32_t* cand_cones, float* pool_scores, int32_t* pool_ids, int M_cones, int N_pools, int cone_size) {
    BvhPoolParams p{M_cones, N_pools, cone_size};
    int tot = M_cones * cone_size;
    emit_op(dev, g_p.spherical_bvh_score_pools, MTLSizeMake((tot + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1),
            {q_idx, k_pools_q, k_pools_s, cand_cones, pool_scores, pool_ids}, &p, sizeof(p), (1u << 4) | (1u << 5));
}
void q4_int8_encode_kv_batch(int dev, const float* k_in, const float* v_in, int8_t* out_q, uint16_t* out_s, int B) {
    KvEncodeParams p{B, B, 0};
    emit_op(dev, g_p.int8_encode_append_kv, MTLSizeMake(4, B, 1), MTLSizeMake(256, 1, 1),
            {k_in, v_in, out_q, out_s, nullptr}, &p, sizeof(p), (1u << 2) | (1u << 3));
}
void q4_int8_append_kv_dpos(int dev, const float* k_in, const float* v_in, int8_t* kv_q_ring, uint16_t* kv_s_ring, const int64_t* d_pos, int ring_cap) {
    KvEncodeParams p{1, ring_cap, 1};
    emit_op(dev, g_p.int8_encode_append_kv, MTLSizeMake(4, 1, 1), MTLSizeMake(256, 1, 1),
            {k_in, v_in, kv_q_ring, kv_s_ring, d_pos}, &p, sizeof(p), (1u << 2) | (1u << 3));
}
void q4_int8_append_kv_batch_dpos(int dev, const float* k_in, const float* v_in, int8_t* kv_q_ring, uint16_t* kv_s_ring, const int64_t* d_pos, int B, int ring_cap) {
    KvEncodeParams p{B, ring_cap, 1};
    emit_op(dev, g_p.int8_encode_append_kv, MTLSizeMake(4, B, 1), MTLSizeMake(256, 1, 1),
            {k_in, v_in, kv_q_ring, kv_s_ring, d_pos}, &p, sizeof(p), (1u << 2) | (1u << 3));
}
void q4_sparse_gqa_decode_i8(int dev, const float* Q, const float* gate, const int8_t* kv_q, const uint16_t* kv_s, float* out, int M, float scale) {
    GqaParams p{1, M, scale, 0, 0, 0};
    emit_op(dev, g_p.int8_gqa_decode_dlen, MTLSizeMake(16, 1, 1), MTLSizeMake(256, 1, 1),
            {Q, gate, kv_q, kv_s, out, nullptr}, &p, sizeof(p), (1u << 4));
}
void q4_int8_gqa_decode(int dev, const float* Q, const float* gate, const int8_t* kv_q, const uint16_t* kv_s, float* out, int M, float scale) {
    q4_sparse_gqa_decode_i8(dev, Q, gate, kv_q, kv_s, out, M, scale);
}
void q4_int8_gqa_decode_dlen(int dev, const float* Q, const float* gate, const int8_t* kv_q, const uint16_t* kv_s, float* out, const int64_t* d_pos, float scale) {
    GqaParams p{1, 0, scale, 1, 0, 0};
    emit_op(dev, g_p.int8_gqa_decode_dlen, MTLSizeMake(16, 1, 1), MTLSizeMake(256, 1, 1),
            {Q, gate, kv_q, kv_s, out, d_pos}, &p, sizeof(p), (1u << 4));
}
void q4_int8_gqa_prefill(int dev, const float* Q, const float* gate, const int8_t* kv_q, const uint16_t* kv_s, float* out, int B, int M_past, float scale) {
    GqaParams p{B, M_past, scale, 0, 0, 0};
    emit_op(dev, g_p.int8_gqa_prefill_unified, MTLSizeMake(16, B, 1), MTLSizeMake(32, 1, 1),
            {Q, gate, kv_q, kv_s, out, nullptr}, &p, sizeof(p), (1u << 4));
}
void q4_int8_gqa_prefill_dpos(int dev, const float* Q, const float* gate, const int8_t* kv_q, const uint16_t* kv_s, float* out, int B, const int64_t* d_pos, float scale) {
    GqaParams p{B, 0, scale, 1, 0, 0};
    emit_op(dev, g_p.int8_gqa_prefill_unified, MTLSizeMake(16, B, 1), MTLSizeMake(32, 1, 1),
            {Q, gate, kv_q, kv_s, out, d_pos}, &p, sizeof(p), (1u << 4));
}
void q4_int8_gqa_tree_dpos(int dev, const float* Q, const float* gate, const int8_t* kv_q, const uint16_t* kv_s, float* out, int B, const int64_t* d_pos, const uint32_t* d_anc_mask, float scale) {
    GqaParams p{B, 0, scale, 1, 0, 0};
    emit_op(dev, g_p.int8_gqa_tree_dpos, MTLSizeMake(16, B, 1), MTLSizeMake(32, 1, 1),
            {Q, gate, kv_q, kv_s, out, d_pos, d_anc_mask}, &p, sizeof(p), (1u << 4));
}
void q4_hot_gqa_decode_f32(int dev, const float* Q, const float* gate, const float* hot_k, const float* hot_v, float* out, int M, float scale) {
    GqaParams p{1, M, scale, 0, 0, 0};
    emit_op(dev, g_p.hot_gqa_decode_f32, MTLSizeMake(16, 1, 1), MTLSizeMake(32, 1, 1),
            {Q, gate, hot_k, hot_v, out}, &p, sizeof(p), (1u << 4));
}
void q4_int8_gqa_decode_paged(int dev, const float* Q, const float* gate, const int8_t* page_q, const uint16_t* page_s, const int32_t* page_ids, const int32_t* page_lens, int n_pages, const int8_t* tail_q, const uint16_t* tail_s, int n_tail, float* out, float scale) {
    GqaParams p{1, 0, scale, 0, n_pages, n_tail};
    emit_op(dev, g_p.int8_gqa_decode_paged, MTLSizeMake(16, 1, 1), MTLSizeMake(32, 1, 1),
            {Q, gate, page_q, page_s, page_ids, page_lens, tail_q, tail_s, out}, &p, sizeof(p), (1u << 8));
}
void q4_int8_gqa_decode_q8_dpos(int dev, const float* Q, const float* gate, const int8_t* kv_q, const uint16_t* kv_s, float* out, float* scratch, const int64_t* d_pos, float scale) {
    emit_op(dev, g_p.int8_gqa_decode_q8_splitk, MTLSizeMake(8, 8, 1), MTLSizeMake(32, 1, 1),
            {Q, kv_q, kv_s, scratch, d_pos}, &scale, sizeof(scale), (1u << 3));
    emit_op(dev, g_p.int8_gqa_decode_q8_reduce, MTLSizeMake(8, 1, 1), MTLSizeMake(256, 1, 1),
            {scratch, gate, out}, nullptr, 0, (1u << 2));
}
void q4_int8_gqa_prefill_q8_dpos(int dev, const float* Q, const float* gate, const int8_t* kv_q, const uint16_t* kv_s, float* out, int B, const int64_t* d_pos, float scale) {
    GqaParams p{B, 0, scale, 1, 0, 0};
    emit_op(dev, g_p.int8_gqa_prefill_q8_dpos, MTLSizeMake(8, B, 1), MTLSizeMake(32, 1, 1),
            {Q, gate, kv_q, kv_s, out, d_pos}, &p, sizeof(p), (1u << 4));
}

// ---- Hadamard, Routers, Buckets, Argmax, Eval, Counters, Embed ----
void q4_hadamard64_scale(int dev, const float* x, const float* inv_s, const float* signs, float* out, int B, int D) {
    run_hadamard64(dev, x, inv_s, signs, out, B, D);
}
void q4_topk8_router(int dev, const float* logits, int32_t* topk_idx, float* topk_w) {
    emit_op(dev, g_p.batched_topk8_router, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1), {logits, topk_idx, topk_w}, nullptr, 0, (1u << 1) | (1u << 2));
}
void q4_batched_topk8_router(int dev, const float* logits, int32_t* topk_idx, float* topk_w, int B) {
    emit_op(dev, g_p.batched_topk8_router, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1), {logits, topk_idx, topk_w}, nullptr, 0, (1u << 1) | (1u << 2));
}
void q4_gpu_build_moe_buckets(int dev, const int32_t* topk_idx, const float* topk_w, int32_t* exp_slots, int32_t* exp_offsets, int32_t* pair_tok, float* pair_w, int32_t* d_n_active, int B) {
    emit_op(dev, g_p.gpu_build_moe_buckets, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1),
            {topk_idx, topk_w, exp_slots, exp_offsets, pair_tok, pair_w, d_n_active}, &B, sizeof(B), (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6));
}
void q4_argmax_f32_gpu(int dev, const float* x, int32_t* d_tmp_idx, int N) {
    DevState& ds = get_dev(dev);
    emit_op(dev, g_p.argmax_p1, MTLSizeMake(64, 1, 1), MTLSizeMake(256, 1, 1), {x, ds.argmax_vals, ds.argmax_idxs}, &N, sizeof(N));
    ArgmaxP2Params p2{64, 0};
    emit_op(dev, g_p.argmax_p2, MTLSizeMake(1, 1, 1), MTLSizeMake(64, 1, 1), {ds.argmax_vals, ds.argmax_idxs, nullptr, d_tmp_idx}, &p2, sizeof(p2));
}
int32_t q4_argmax_f32(int dev, const float* x, int32_t* d_tmp_idx, int N) {
    q4_argmax_f32_gpu(dev, x, d_tmp_idx, N);
    int32_t out = 0;
    q4_d2h(dev, &out, d_tmp_idx, sizeof(int32_t));
    return out;
}
void q4_argmax_fast_gpu(int dev, const float* x, float* scratch_128f, int32_t* out_tok, int N) {
    float* p_val = scratch_128f;
    int32_t* p_idx = reinterpret_cast<int32_t*>(scratch_128f + 64);
    emit_op(dev, g_p.argmax_p1, MTLSizeMake(64, 1, 1), MTLSizeMake(256, 1, 1), {x, p_val, p_idx}, &N, sizeof(N));
    ArgmaxP2Params p2{64, 0};
    emit_op(dev, g_p.argmax_p2, MTLSizeMake(1, 1, 1), MTLSizeMake(64, 1, 1), {p_val, p_idx, nullptr, out_tok}, &p2, sizeof(p2));
}
void q4_argmax_remap_f32_gpu(int dev, const float* x, const int32_t* hot_ids, int32_t* d_out_id, int N) {
    DevState& ds = get_dev(dev);
    emit_op(dev, g_p.argmax_p1, MTLSizeMake(64, 1, 1), MTLSizeMake(256, 1, 1), {x, ds.argmax_vals, ds.argmax_idxs}, &N, sizeof(N));
    ArgmaxP2Params p2{64, hot_ids ? 1 : 0};
    emit_op(dev, g_p.argmax_p2, MTLSizeMake(1, 1, 1), MTLSizeMake(64, 1, 1), {ds.argmax_vals, ds.argmax_idxs, hot_ids, d_out_id}, &p2, sizeof(p2));
}
void q4_batched_argmax_f32(int dev, const float* logits, int32_t* out_idx, int B, int N) {
    BatchedArgmaxParams p{B, N, 0};
    emit_op(dev, g_p.batched_argmax_remap, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1), {logits, nullptr, out_idx}, &p, sizeof(p));
}
void q4_batched_argmax_remap_f32(int dev, const float* logits, const int32_t* hot_ids, int32_t* out_idx, int B, int N) {
    BatchedArgmaxParams p{B, N, hot_ids ? 1 : 0};
    emit_op(dev, g_p.batched_argmax_remap, MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1), {logits, hot_ids, out_idx}, &p, sizeof(p));
}
void q4_topk4_remap_f32_gpu(int dev, const float* x, const int32_t* hot_ids, int32_t* out_ids, float* out_vals, int N) {
    BatchedArgmaxParams p{1, N, hot_ids ? 1 : 0};
    emit_op(dev, g_p.topk4_remap, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1), {x, hot_ids, out_ids, out_vals}, &p, sizeof(p));
}
void q4_eval_logprob(int dev, const float* logits, int N, int target_id, float* d_lp, int32_t* d_am, float* h_lp, int32_t* h_am) {
    int32_t nt[2] = {N, target_id};
    emit_op(dev, g_p.eval_logprob, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1), {logits, d_lp, d_am}, nt, sizeof(nt));
    sync_dev(get_dev(dev));
    *h_lp = *d_lp;
    *h_am = *d_am;
}
void q4_inc_i64(int dev, int64_t* d_pos) {
    int64_t one = 1;
    emit_op(dev, g_p.add_i64, MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1), {d_pos}, &one, sizeof(one));
}
void q4_add_i64(int dev, int64_t* d_pos, int64_t delta) {
    emit_op(dev, g_p.add_i64, MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1), {d_pos}, &delta, sizeof(delta));
}
void q4_int8_embed_lookup_dtok(int dev, const int8_t* q_emb, const uint16_t* s_emb, const int32_t* d_tok, float* out, int D) {
    int32_t bd[2] = {1, D};
    emit_op(dev, g_p.int8_embed_lookup_batch, MTLSizeMake((D + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1),
            {q_emb, s_emb, d_tok, out}, bd, sizeof(bd));
}
void q4_int8_embed_lookup_batch(int dev, const int8_t* q_emb, const uint16_t* s_emb, const int32_t* d_toks, float* out, int B, int D) {
    int32_t bd[2] = {B, D};
    emit_op(dev, g_p.int8_embed_lookup_batch, MTLSizeMake((D + 255) / 256, B, 1), MTLSizeMake(256, 1, 1),
            {q_emb, s_emb, d_toks, out}, bd, sizeof(bd));
}
void q4_gather_rows_f32(int dev, const float* src, float* dst, const int32_t* path, int L, int cols) {
    int32_t lc[2] = {L, cols};
    emit_op(dev, g_p.gather_rows_f32, MTLSizeMake((cols + 255) / 256, L, 1), MTLSizeMake(256, 1, 1),
            {src, dst, path}, lc, sizeof(lc));
}
void q4_compact_tree_kv_dpos(int dev, int8_t* kv_q_ring, uint16_t* kv_s_ring, float* k_idx_ring, const int8_t* tmp_q, const uint16_t* tmp_s, const float* tmp_kidx, const int64_t* d_pos, const int32_t* path, int L, int ring_cap) {
    CompactKvParams p{L, ring_cap, (k_idx_ring && tmp_kidx) ? 1 : 0};
    emit_op(dev, g_p.compact_tree_kv_dpos, MTLSizeMake(L, 1, 1), MTLSizeMake(256, 1, 1),
            {kv_q_ring, kv_s_ring, k_idx_ring, tmp_q, tmp_s, tmp_kidx, d_pos, path}, &p, sizeof(p));
}

// ---- EAGLE-3 ----
void q4_eagle_fuse_norm_concat(int dev, const float* h_prev, const float* emb_next, const uint16_t* w_h, const uint16_t* w_e, float* out, int D, float eps) {
    RmsParams p{1, 2, D, eps};
    emit_op(dev, g_p.eagle_fuse_norm_concat, MTLSizeMake(2, 1, 1), MTLSizeMake(256, 1, 1),
            {h_prev, emb_next, w_h, w_e, out}, &p, sizeof(p));
}
void q4_eagle_rope_append_kv(int dev, float* Q, const float* K_in, const float* V_in, void* K_cache, void* V_cache, int64_t pos, int kv_cap, float rope_theta) {
    EagleAttnParams p{pos, kv_cap, rope_theta, 0.f, 0};
    emit_op(dev, g_p.eagle_rope_append_kv, MTLSizeMake(18, 1, 1), MTLSizeMake(64, 1, 1),
            {Q, K_in, V_in, K_cache, V_cache, nullptr}, &p, sizeof(p));
}
void q4_eagle_rope_append_kv_dpos(int dev, float* Q, const float* K_in, const float* V_in, void* K_cache, void* V_cache, int64_t* d_pos, int kv_cap, float rope_theta) {
    EagleAttnParams p{0, kv_cap, rope_theta, 0.f, 1};
    emit_op(dev, g_p.eagle_rope_append_kv, MTLSizeMake(18, 1, 1), MTLSizeMake(64, 1, 1),
            {Q, K_in, V_in, K_cache, V_cache, d_pos}, &p, sizeof(p));
}
void q4_eagle_gqa_decode(int dev, const float* Q, const void* K_cache, const void* V_cache, float* out, int kv_len, int kv_cap, float scale) {
    EagleAttnParams p{kv_len, kv_cap, 0.f, scale, 0};
    emit_op(dev, g_p.eagle_gqa_decode, MTLSizeMake(16, 1, 1), MTLSizeMake(32, 1, 1),
            {Q, K_cache, V_cache, out, nullptr}, &p, sizeof(p));
}
void q4_eagle_gqa_decode_dlen(int dev, const float* Q, const void* K_cache, const void* V_cache, float* out, const int64_t* d_pos, int kv_cap, float scale) {
    EagleAttnParams p{0, kv_cap, 0.f, scale, 1};
    emit_op(dev, g_p.eagle_gqa_decode, MTLSizeMake(16, 1, 1), MTLSizeMake(32, 1, 1),
            {Q, K_cache, V_cache, out, d_pos}, &p, sizeof(p));
}

// ---- Conversions & cuBLAS-Equivalent simdgroup_matrix FP16 GEMM ----
void q4_cublas_init(int dev) { (void)get_dev(dev); }
void q4_cublas_gemm_f16(int dev, const void* A_f16, const void* W_f16, void* C_f16, int B, int O, int I) {
    GemmParams p{B, O, I};
    emit_op(dev, g_p.gemm_f16_sg, MTLSizeMake((O + 63) / 64, (B + 31) / 32, 1), MTLSizeMake(128, 1, 1),
            {A_f16, W_f16, C_f16}, &p, sizeof(p));
}
void q4_bf16_to_f16(int dev, const uint16_t* src, void* dst_f16, int64_t N) {
    emit_op(dev, g_p.bf16_to_f16, MTLSizeMake((N + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), {src, dst_f16}, &N, sizeof(N));
}
void q4_f32_to_f16(int dev, const float* src, void* dst_f16, int64_t N) {
    emit_op(dev, g_p.f32_to_f16, MTLSizeMake((N + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), {src, dst_f16}, &N, sizeof(N));
}
void q4_f16_to_f32(int dev, const void* src_f16, float* dst, int64_t N) {
    emit_op(dev, g_p.f16_to_f32, MTLSizeMake((N + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), {src_f16, dst}, &N, sizeof(N));
}
void q4_int8_dequant_f16(int dev, const int8_t* W_q, const uint16_t* W_s, void* out_f16, int O, int I) {
    GemvParams p{O, I};
    int64_t tot = int64_t(O) * I;
    emit_op(dev, g_p.int8_dequant_f16, MTLSizeMake((tot + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), {W_q, W_s, out_f16}, &p, sizeof(p));
}
void q4_h4_dequant_f16(int dev, const int32_t* W_q, const uint16_t* W_s, void* out_f16, int O, int I) {
    GemvParams p{O, I};
    int64_t tot = int64_t(O) * (I / 8);
    emit_op(dev, g_p.h4_dequant_f16, MTLSizeMake((tot + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), {W_q, W_s, out_f16}, &p, sizeof(p));
}
void q4_e8_24_dequant_f16(int dev, const int32_t* W_p, const uint16_t* W_s, void* out_f16, int O, int I) {
    GemvParams p{O, I};
    int64_t tot = int64_t(O) * (I / 32);
    emit_op(dev, g_p.e8_24_dequant_f16, MTLSizeMake((tot + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1), {W_p, W_s, out_f16}, &p, sizeof(p));
}
void q4_int8_gemm_batch(int dev, const int8_t* W_q, const uint16_t* W_s, const float* x, float* out, int B, int O, int I) {
    GemmParams p{B, O, I};
    if (B >= 4 && (I % 32) == 0 && is_aligned16(W_q, x)) {
        emit_op(dev, g_p.int8_gemm_sg_bn64, MTLSizeMake((O + 63) / 64, (B + 31) / 32, 1), MTLSizeMake(128, 1, 1),
                {W_q, W_s, x, out}, &p, sizeof(p), (1u << 3));
        return;
    }
    emit_op(dev, g_p.int8_gemm_batch, MTLSizeMake((O + 3) / 4, (B + 7) / 8, 1), MTLSizeMake(128, 1, 1),
            {W_q, W_s, x, out}, &p, sizeof(p), (1u << 3));
}
void q4_int4_gemv(int dev, const uint32_t* W_q, const uint16_t* W_s, const float* x, float* out, int O, int I) {
    GemvParams p{O, I};
    emit_op(dev, g_p.int4_gemv_u4_4row, MTLSizeMake((O + 7) / 8, 1, 1), MTLSizeMake(128, 1, 1),
            {W_q, W_s, x, out}, &p, sizeof(p), (1u << 3));
}
void q4_int4_gemv_add(int dev, const uint32_t* W_q, const uint16_t* W_s, const float* x, float* out, int O, int I) {
    GemvParams p{O, I};
    emit_op(dev, g_p.int4_gemv_add_u4_4row, MTLSizeMake((O + 7) / 8, 1, 1), MTLSizeMake(128, 1, 1),
            {W_q, W_s, x, out}, &p, sizeof(p), (1u << 3));
}
void q4_int4_gemv_dual_silu_mul(int dev, const uint32_t* Wg_q, const uint16_t* Wg_s, const uint32_t* Wu_q, const uint16_t* Wu_s, const float* x, float* out, int O, int I) {
    GemvParams p{O, I};
    emit_op(dev, g_p.int4_gemv_dual_silu_mul_u4_2row, MTLSizeMake((O + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1),
            {Wg_q, Wg_s, Wu_q, Wu_s, x, out}, &p, sizeof(p), (1u << 5));
}
void q4_int4_gemm_batch(int dev, const uint32_t* W_q, const uint16_t* W_s, const float* x, float* out, int B, int O, int I) {
    GemmParams p{B, O, I};
    emit_op(dev, g_p.int4_gemm_batch, MTLSizeMake((O + 3) / 4, (B + 3) / 4, 1), MTLSizeMake(128, 1, 1),
            {W_q, W_s, x, out}, &p, sizeof(p), (1u << 3));
}
static inline int choose_split_k(int n_tiles_xy, int B, int O, int I, int k_gran) {
    if (n_tiles_xy >= 80 || I < k_gran * 2) return 1;
    int ks = 1;
    while (ks < 16 && n_tiles_xy * ks < 80) {
        int next_ks = ks * 2;
        if ((I % (next_ks * k_gran)) != 0) break;
        if (int64_t(next_ks) * B * O > 4194304LL) break;
        ks = next_ks;
    }
    return ks;
}

static inline void emit_splitk_reduce(int dev, const void* partial, float* out, int B, int O, int KS) {
    int total = B * O;
    SplitKReduceParams rp{total, KS};
    int n_work = ((total & 3) == 0) ? (total >> 2) : total;
    emit_op(dev, g_p.splitk_reduce_f32, MTLSizeMake((n_work + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1),
            {partial, out}, &rp, sizeof(rp), (1u << 1));
}

void q4_bf16_gemm_batch(int dev, const uint16_t* W_bf16, const float* x, float* out, int B, int O, int I) {
    if (O <= 64 && (I % 512) == 0) {
        int ny = (B + 3) / 4;
        int ks = choose_split_k(O * ny, B, O, I, 512);
        DevState& ds = get_dev(dev);
        void* dst = (ks > 1) ? ds.splitk_buf : reinterpret_cast<void*>(out);
        SplitKGemmParams sp{B, O, I, ks};
        emit_op(dev, g_p.bf16_gemm_small_o_true_splitk, MTLSizeMake(O, ny, ks), MTLSizeMake(128, 1, 1),
                {W_bf16, x, dst}, &sp, sizeof(sp), (1u << 2));
        if (ks > 1) emit_splitk_reduce(dev, ds.splitk_buf, out, B, O, ks);
        return;
    }
    if (g_has_metal4 && B >= 4 && O > 64 && (I % 64) == 0) {
        if (B <= 16) {
            int nx = (O + 31) / 32;
            int ks = choose_split_k(nx, B, O, I, 64);
            DevState& ds = get_dev(dev);
            void* dst = (ks > 1) ? ds.splitk_buf : reinterpret_cast<void*>(out);
            SplitKGemmParams sp{B, O, I, ks};
            emit_op(dev, g_p.bf16_gemm_na_splitk_bm16_bn32, MTLSizeMake(nx, 1, ks), MTLSizeMake(128, 1, 1),
                    {W_bf16, x, dst}, &sp, sizeof(sp), (1u << 2));
            if (ks > 1) emit_splitk_reduce(dev, ds.splitk_buf, out, B, O, ks);
            return;
        } else {
            int nx = (O + 31) / 32, ny = (B + 31) / 32;
            int ks = choose_split_k(nx * ny, B, O, I, 64);
            DevState& ds = get_dev(dev);
            void* dst = (ks > 1) ? ds.splitk_buf : reinterpret_cast<void*>(out);
            SplitKGemmParams sp{B, O, I, ks};
            emit_op(dev, g_p.bf16_gemm_na_splitk_bm32_bn32, MTLSizeMake(nx, ny, ks), MTLSizeMake(128, 1, 1),
                    {W_bf16, x, dst}, &sp, sizeof(sp), (1u << 2));
            if (ks > 1) emit_splitk_reduce(dev, ds.splitk_buf, out, B, O, ks);
            return;
        }
    }
    GemmParams p{B, O, I};
    if (O <= 64) {
        emit_op(dev, g_p.bf16_gemm_small_o_splitk, MTLSizeMake(O, (B + 3) / 4, 1), MTLSizeMake(256, 1, 1),
                {W_bf16, x, out}, &p, sizeof(p), (1u << 2));
    } else if (B >= 8 && (I % 32) == 0) {
        emit_op(dev, g_p.bf16_gemm_sg_bm32_bn32, MTLSizeMake((O + 31) / 32, (B + 31) / 32, 1), MTLSizeMake(128, 1, 1),
                {W_bf16, x, out}, &p, sizeof(p), (1u << 2));
    } else {
        emit_op(dev, g_p.bf16_gemm_batch, MTLSizeMake((O + 3) / 4, (B + 3) / 4, 1), MTLSizeMake(128, 1, 1),
                {W_bf16, x, out}, &p, sizeof(p), (1u << 2));
    }
}

// ---- H4, H6, E8-24 GEMV & simdgroup_matrix GEMM ----
static inline float* pick_rot_buf(DevState& ds, float* rot_tmp, int I) {
    if (I <= 32768) {
        int slot = ds.rot_ring;
        ds.rot_ring = (ds.rot_ring + 1) & 3;
        return reinterpret_cast<float*>(ds.rot_scratch[slot]);
    }
    return rot_tmp ? (rot_tmp + int64_t(ds.active_branch) * 8192) : reinterpret_cast<float*>(ds.rot_scratch[0]);
}

void q4_h4_gemv_fast(int dev, const int32_t* W_q, const uint16_t* W_s, const float* x, const float* signs, float* rot_tmp, float* out, int O, int I) {
    DevState& ds = get_dev(dev);
    float* rbuf = pick_rot_buf(ds, rot_tmp, I);
    run_hadamard64(dev, x, nullptr, signs, rbuf, 1, I);
    GemvParams p{O, I};
    if (I == 2048 && O >= 512 && is_aligned16(W_q, rbuf)) {
        emit_op(dev, g_p.h4_gemv_turbo_i2048, MTLSizeMake((O + 15) / 16, 1, 1), MTLSizeMake(256, 1, 1),
                {W_q, W_s, rbuf, out}, &p, sizeof(p), (1u << 3));
    } else if (I <= 512) {
        emit_op(dev, g_p.h4_gemv_u32, MTLSizeMake((O + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1),
                {W_q, W_s, rbuf, out}, &p, sizeof(p), (1u << 3));
    } else if (O <= 512) {
        emit_op(dev, g_p.h4_gemv_splitk, MTLSizeMake(O, 1, 1), MTLSizeMake(128, 1, 1),
                {W_q, W_s, rbuf, out}, &p, sizeof(p), (1u << 3));
    } else {
        emit_op(dev, g_p.h4_gemv_vec4, MTLSizeMake((O + 7) / 8, 1, 1), MTLSizeMake(128, 1, 1),
                {W_q, W_s, rbuf, out}, &p, sizeof(p), (1u << 3));
    }
}
void q4_h4_gemv(int dev, const int32_t* W_q, const uint16_t* W_s, const float* x, const float* signs, float* out, int O, int I) {
    q4_h4_gemv_fast(dev, W_q, W_s, x, signs, nullptr, out, O, I);
}
void q4_h4_gemm_batch(int dev, const int32_t* W_q, const uint16_t* W_s, const float* x, const float* signs, float* rot_tmp, float* out, int B, int O, int I) {
    run_hadamard64(dev, x, nullptr, signs, rot_tmp, B, I);
    GemmParams p{B, O, I};
    if (B >= 4 && (I % 64) == 0) {
        emit_op(dev, g_p.h4_gemm_sg_bn64, MTLSizeMake((O + 63) / 64, (B + 31) / 32, 1), MTLSizeMake(128, 1, 1),
                {W_q, W_s, rot_tmp, out}, &p, sizeof(p), (1u << 3));
    } else {
        emit_op(dev, g_p.h4_gemm_batch_u32, MTLSizeMake((O + 3) / 4, (B + 7) / 8, 1), MTLSizeMake(128, 1, 1),
                {W_q, W_s, rot_tmp, out}, &p, sizeof(p), (1u << 3));
    }
}
void q4_h6_gemv_vec4(int dev, const int32_t* W_ql, const int32_t* W_qh, const uint16_t* W_s, const float* x, const float* signs, float* rot_tmp, float* out, int O, int I) {
    DevState& ds = get_dev(dev);
    float* rbuf = pick_rot_buf(ds, rot_tmp, I);
    run_hadamard64(dev, x, nullptr, signs, rbuf, 1, I);
    GemvParams p{O, I};
    if (I == 2048 && O >= 16384 && is_aligned16(W_ql, rbuf)) {
        emit_op(dev, g_p.h6_gemv_turbo_i2048, MTLSizeMake((O + 15) / 16, 1, 1), MTLSizeMake(256, 1, 1),
                {W_ql, W_qh, W_s, rbuf, out}, &p, sizeof(p), (1u << 4));
    } else if (I >= 2048 && O <= 256 && is_aligned16(W_ql, rbuf)) {
        emit_op(dev, g_p.h6_gemv_splitk, MTLSizeMake(O, 1, 1), MTLSizeMake(64, 1, 1),
                {W_ql, W_qh, W_s, rbuf, out}, &p, sizeof(p), (1u << 4));
    } else if ((I & 31) == 0 && I >= 1024 && is_aligned16(W_ql, rbuf)) {
        emit_op(dev, g_p.h6_gemv_u4, MTLSizeMake((O + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1),
                {W_ql, W_qh, W_s, rbuf, out}, &p, sizeof(p), (1u << 4));
    } else if (I <= 512) {
        emit_op(dev, g_p.h6_gemv_u32, MTLSizeMake((O + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1),
                {W_ql, W_qh, W_s, rbuf, out}, &p, sizeof(p), (1u << 4));
    } else {
        emit_op(dev, g_p.h6_gemv_vec4, MTLSizeMake((O + 7) / 8, 1, 1), MTLSizeMake(128, 1, 1),
                {W_ql, W_qh, W_s, rbuf, out}, &p, sizeof(p), (1u << 4));
    }
}
void q4_h6_gemm_wmma(int dev, const int32_t* W_ql, const int32_t* W_qh, const uint16_t* W_s, const float* x, const float* signs, float* rot_tmp, float* out, int B, int O, int I) {
    run_hadamard64(dev, x, nullptr, signs, rot_tmp, B, I);
    if (g_has_metal4 && B >= 4 && (I % 64) == 0) {
        if (B >= 48 && O >= 4096) {
            GemmParams p{B, O, I};
            emit_op(dev, g_p.h6_gemm_sg_bm64_bn128, MTLSizeMake((O + 127) / 128, (B + 63) / 64, 1), MTLSizeMake(256, 1, 1),
                    {W_ql, W_qh, W_s, rot_tmp, out}, &p, sizeof(p), (1u << 4));
            return;
        }
        if (O <= 1024) {
            if (B <= 16) {
                int nx = (O + 31) / 32;
                int ks = choose_split_k(nx, B, O, I, 64);
                DevState& ds = get_dev(dev);
                void* dst = (ks > 1) ? ds.splitk_buf : reinterpret_cast<void*>(out);
                SplitKGemmParams sp{B, O, I, ks};
                emit_op(dev, g_p.h6_gemm_na_splitk_bm16_bn32, MTLSizeMake(nx, 1, ks), MTLSizeMake(128, 1, 1),
                        {W_ql, W_qh, W_s, rot_tmp, dst}, &sp, sizeof(sp), (1u << 4));
                if (ks > 1) emit_splitk_reduce(dev, ds.splitk_buf, out, B, O, ks);
                return;
            } else {
                int nx = (O + 31) / 32, ny = (B + 31) / 32;
                int ks = choose_split_k(nx * ny, B, O, I, 64);
                DevState& ds = get_dev(dev);
                void* dst = (ks > 1) ? ds.splitk_buf : reinterpret_cast<void*>(out);
                SplitKGemmParams sp{B, O, I, ks};
                emit_op(dev, g_p.h6_gemm_na_splitk_bm32_bn32, MTLSizeMake(nx, ny, ks), MTLSizeMake(128, 1, 1),
                        {W_ql, W_qh, W_s, rot_tmp, dst}, &sp, sizeof(sp), (1u << 4));
                if (ks > 1) emit_splitk_reduce(dev, ds.splitk_buf, out, B, O, ks);
                return;
            }
        }
        if (B >= 48) {
            GemmParams p{B, O, I};
            emit_op(dev, g_p.h6_gemm_sg_bm64_bn64, MTLSizeMake((O + 63) / 64, (B + 63) / 64, 1), MTLSizeMake(256, 1, 1),
                    {W_ql, W_qh, W_s, rot_tmp, out}, &p, sizeof(p), (1u << 4));
            return;
        }
        if (B <= 16) {
            int nx = (O + 63) / 64;
            int ks = choose_split_k(nx, B, O, I, 64);
            DevState& ds = get_dev(dev);
            void* dst = (ks > 1) ? ds.splitk_buf : reinterpret_cast<void*>(out);
            SplitKGemmParams sp{B, O, I, ks};
            emit_op(dev, g_p.h6_gemm_na_bm16_bn64_bk64, MTLSizeMake(nx, 1, ks), MTLSizeMake(256, 1, 1),
                    {W_ql, W_qh, W_s, rot_tmp, dst}, &sp, sizeof(sp), (1u << 4));
            if (ks > 1) emit_splitk_reduce(dev, ds.splitk_buf, out, B, O, ks);
            return;
        }
        {
            int nx = (O + 63) / 64, ny = (B + 31) / 32;
            int ks = choose_split_k(nx * ny, B, O, I, 64);
            DevState& ds = get_dev(dev);
            void* dst = (ks > 1) ? ds.splitk_buf : reinterpret_cast<void*>(out);
            SplitKGemmParams sp{B, O, I, ks};
            emit_op(dev, g_p.h6_gemm_na_bm32_bn64_bk64, MTLSizeMake(nx, ny, ks), MTLSizeMake(256, 1, 1),
                    {W_ql, W_qh, W_s, rot_tmp, dst}, &sp, sizeof(sp), (1u << 4));
            if (ks > 1) emit_splitk_reduce(dev, ds.splitk_buf, out, B, O, ks);
            return;
        }
    }
    GemmParams p{B, O, I};
    if (B >= 48 && O >= 1024 && (I % 64) == 0) {
        emit_op(dev, g_p.h6_gemm_sg_bm64_bn64, MTLSizeMake((O + 63) / 64, (B + 63) / 64, 1), MTLSizeMake(256, 1, 1),
                {W_ql, W_qh, W_s, rot_tmp, out}, &p, sizeof(p), (1u << 4));
    } else if (B >= 16 && O <= 1024 && (I % 64) == 0) {
        emit_op(dev, g_p.h6_gemm_sg_bm32_bn32, MTLSizeMake((O + 31) / 32, (B + 31) / 32, 1), MTLSizeMake(128, 1, 1),
                {W_ql, W_qh, W_s, rot_tmp, out}, &p, sizeof(p), (1u << 4));
    } else if (B >= 16 && (I % 64) == 0) {
        emit_op(dev, g_p.h6_gemm_sg_bn64, MTLSizeMake((O + 63) / 64, (B + 31) / 32, 1), MTLSizeMake(128, 1, 1),
                {W_ql, W_qh, W_s, rot_tmp, out}, &p, sizeof(p), (1u << 4));
    } else if (B >= 4 && (I % 64) == 0) {
        emit_op(dev, g_p.h6_gemm_sg_bm8_bn32, MTLSizeMake((O + 31) / 32, (B + 7) / 8, 1), MTLSizeMake(128, 1, 1),
                {W_ql, W_qh, W_s, rot_tmp, out}, &p, sizeof(p), (1u << 4));
    } else if (I <= 512) {
        emit_op(dev, g_p.h6_gemm_batch_u32, MTLSizeMake((O + 3) / 4, (B + 7) / 8, 1), MTLSizeMake(128, 1, 1),
                {W_ql, W_qh, W_s, rot_tmp, out}, &p, sizeof(p), (1u << 4));
    } else {
        emit_op(dev, g_p.h6_gemm_batch_vec4, MTLSizeMake((O + 3) / 4, (B + 7) / 8, 1), MTLSizeMake(128, 1, 1),
                {W_ql, W_qh, W_s, rot_tmp, out}, &p, sizeof(p), (1u << 4));
    }
}
void q4_h6_gemm_batch(int dev, const int32_t* W_ql, const int32_t* W_qh, const uint16_t* W_s, const float* x, const float* signs, float* rot_tmp, float* out, int B, int O, int I) {
    q4_h6_gemm_wmma(dev, W_ql, W_qh, W_s, x, signs, rot_tmp, out, B, O, I);
}
void q4_h6_gemm_smem_tm8(int dev, const int32_t* W_ql, const int32_t* W_qh, const uint16_t* W_s, const float* x, const float* signs, float* rot_tmp, float* out, int B, int O, int I) {
    q4_h6_gemm_wmma(dev, W_ql, W_qh, W_s, x, signs, rot_tmp, out, B, O, I);
}
void q4_h6_gemm_tensorcore(int dev, const int32_t* W_ql, const int32_t* W_qh, const uint16_t* W_s, const float* x, const float* signs, float* rot_tmp, void* w_f16, void* a_f16, void* c_f16, float* out, int B, int O, int I) {
    (void)w_f16; (void)a_f16; (void)c_f16;
    q4_h6_gemm_wmma(dev, W_ql, W_qh, W_s, x, signs, rot_tmp, out, B, O, I);
}
void q4_e8_24_gemv(int dev, const int32_t* W_p, const uint16_t* W_s, const float* x, const float* signs, float* out, int O, int I) {
    DevState& ds = get_dev(dev);
    float* rbuf = pick_rot_buf(ds, nullptr, I);
    run_hadamard64(dev, x, nullptr, signs, rbuf, 1, I);
    GemvParams p{O, I};
    emit_op(dev, g_p.e8_24_gemv, MTLSizeMake((O + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1), {W_p, W_s, rbuf, out}, &p, sizeof(p), (1u << 3));
}

// ---- Mega-Fused Hyper-Connections ----
void q4_hc_h6_fused_batch(int dev, const float* hyper, const uint16_t* hc_norm, const int32_t* down_ql, const int32_t* down_qh, const uint16_t* down_s, const float* down_signs, const int32_t* up_ql, const int32_t* up_qh, const uint16_t* up_s, const float* up_signs, const uint16_t* blk_w, float* hc_normed, float* rot_tmp, float* hc_down, float* hc_blk, float* mixed, int B) {
    emit_op(dev, g_p.hc_norm_and_rot_batch, MTLSizeMake(4, B, 1), MTLSizeMake(256, 1, 1),
            {hyper, hc_norm, down_signs, hc_normed, rot_tmp}, &B, sizeof(B), (1u << 3) | (1u << 4));
    if (B == 1) {
        HcDownParams dp{1, blk_w ? 1 : 0};
        int n_blk = blk_w ? 260 : 256;
        emit_op(dev, g_p.hc_h6_down_silu_and_blk_b1, MTLSizeMake(n_blk, 1, 1), MTLSizeMake(128, 1, 1),
                {down_ql, down_qh, down_s, rot_tmp, hc_down, blk_w, hc_normed, hc_blk}, &dp, sizeof(dp), (1u << 4) | (blk_w ? (1u << 7) : 0u));
        emit_op(dev, g_p.hc_h6_up_rot_mix_b1, MTLSizeMake(512, 1, 1), MTLSizeMake(128, 1, 1),
                {up_ql, up_qh, up_s, hc_down, up_signs, hc_normed, mixed}, nullptr, 0, (1u << 6));
        return;
    }
    if (B >= 8) {
        emit_op(dev, g_p.hc_h6_down_silu_sg_bn16, MTLSizeMake(16, (B + 15) / 16, 1), MTLSizeMake(128, 1, 1),
                {down_ql, down_qh, down_s, rot_tmp, hc_down}, &B, sizeof(B), (1u << 4));
        if (blk_w) {
            emit_op(dev, g_p.hc_blk_bf16_batch, MTLSizeMake(4, (B + 3) / 4, 1), MTLSizeMake(256, 1, 1),
                    {blk_w, hc_normed, hc_blk}, &B, sizeof(B), (1u << 2));
        }
        // Reuse rot_tmp (B x 256 <= B x 8192) for Hadamard-64 rotated hc_down!
        run_hadamard64(dev, hc_down, nullptr, up_signs, rot_tmp, B, 256);
        emit_op(dev, g_p.hc_h6_up_mix_sg, MTLSizeMake(32, (B + 31) / 32, 1), MTLSizeMake(128, 1, 1),
                {up_ql, up_qh, up_s, rot_tmp, hc_normed, mixed}, &B, sizeof(B), (1u << 5));
        return;
    }
    // B in 2..7: zero-spill scalar a0..a3 + shared Hadamard-64!
    HcDownParams dp{B, blk_w ? 1 : 0};
    int n_blk = blk_w ? 260 : 256;
    int ntiles = (B + 3) / 4;
    emit_op(dev, g_p.hc_h6_down_silu_and_blk_batch, MTLSizeMake(n_blk, ntiles, 1), MTLSizeMake(128, 1, 1),
            {down_ql, down_qh, down_s, rot_tmp, hc_down, blk_w, hc_normed, hc_blk}, &dp, sizeof(dp), (1u << 4) | (blk_w ? (1u << 7) : 0u));
    run_hadamard64(dev, hc_down, nullptr, up_signs, rot_tmp, B, 256);
    emit_op(dev, g_p.hc_h6_up_rot_mix_batch, MTLSizeMake(512, ntiles, 1), MTLSizeMake(128, 1, 1),
            {up_ql, up_qh, up_s, rot_tmp, hc_normed, mixed}, &B, sizeof(B), (1u << 5));
}
void q4_hc_h6_fused(int dev, const float* hyper, const uint16_t* hc_norm, const int32_t* down_ql, const int32_t* down_qh, const uint16_t* down_s, const float* down_signs, const int32_t* up_ql, const int32_t* up_qh, const uint16_t* up_s, const float* up_signs, const uint16_t* blk_w, float* hc_normed, float* rot_tmp, float* hc_down, float* hc_blk, float* mixed) {
    q4_hc_h6_fused_batch(dev, hyper, hc_norm, down_ql, down_qh, down_s, down_signs, up_ql, up_qh, up_s, up_signs, blk_w, hc_normed, rot_tmp, hc_down, hc_blk, mixed, 1);
}
void q4_hc_h4_fused(int dev, const float* hyper, const uint16_t* hc_norm, const int32_t* down_q, const uint16_t* down_s, const float* down_signs, const int32_t* up_q, const uint16_t* up_s, const float* up_signs, const uint16_t* blk_w, float* hc_normed, float* rot_tmp, float* hc_down, float* hc_blk, float* mixed) {
    int B = 1;
    emit_op(dev, g_p.hc_norm_and_rot_batch, MTLSizeMake(4, 1, 1), MTLSizeMake(256, 1, 1),
            {hyper, hc_norm, down_signs, hc_normed, rot_tmp}, &B, sizeof(B), (1u << 3) | (1u << 4));
    HcDownParams dp{1, blk_w ? 1 : 0};
    int n_blk = blk_w ? 260 : 256;
    emit_op(dev, g_p.hc_h4_down_silu_and_blk, MTLSizeMake(n_blk, 1, 1), MTLSizeMake(128, 1, 1),
            {down_q, down_s, rot_tmp, hc_down, blk_w, hc_normed, hc_blk}, &dp, sizeof(dp), (1u << 3) | (blk_w ? (1u << 6) : 0u));
    emit_op(dev, g_p.hc_h4_up_rot_mix, MTLSizeMake(512, 1, 1), MTLSizeMake(128, 1, 1),
            {up_q, up_s, hc_down, up_signs, hc_normed, mixed}, nullptr, 0, (1u << 5));
}

// ---- Z3 Mixed-Bit MoE ----
void q4_z3_moe_gate_up_silu(int dev, const uint8_t* packed, const uint64_t* exp_offsets, const uint8_t* exp_tiers, const uint8_t* cb_u8, float cb_scale, const float* x_rot, const int32_t* topk_idx, float* h_out, int Inter, int D, int K) {
    Z3MoeParams p{cb_scale, Inter, D, K, 0, cb_u8 ? 1 : 0};
    emit_op(dev, g_p.z3_moe_gate_up_silu, MTLSizeMake((Inter + 3) / 4, K, 1), MTLSizeMake(128, 1, 1),
            {packed, exp_offsets, exp_tiers, cb_u8, x_rot, topk_idx, h_out}, &p, sizeof(p), (1u << 6));
}
void q4_z3_moe_down_reduce(int dev, const uint8_t* packed, const uint64_t* exp_offsets, const uint8_t* exp_tiers, const uint8_t* cb_u8, float cb_scale, const float* h_rot, const int32_t* topk_idx, const float* topk_w, float* y_out, int D, int Inter, int K) {
    Z3MoeParams p{cb_scale, Inter, D, K, 0, cb_u8 ? 1 : 0};
    emit_op(dev, g_p.z3_moe_down_reduce, MTLSizeMake((D + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1),
            {packed, exp_offsets, exp_tiers, cb_u8, h_rot, topk_idx, topk_w, y_out}, &p, sizeof(p), (1u << 7));
}
void q4_z3_moe_wmma_gate_up_silu_dactive(int dev, const uint8_t* packed, const uint64_t* exp_offsets_b, const uint8_t* exp_tiers, const uint8_t* cb_u8, float cb_scale, const float* x_rot, const int32_t* exp_slots, const int32_t* exp_offsets, const int32_t* pair_tok, float* h_mid, const int32_t* d_n_active, int max_active, int Inter, int D) {
    Z3MoeParams p{cb_scale, Inter, D, max_active, 1, cb_u8 ? 1 : 0};
    int gy = max_active < 96 ? max_active : 96;
    if (gy < 1) gy = 1;
    id<MTLComputePipelineState> pso = (max_active <= 128) ? g_p.z3_moe_sg_gate_up_silu_bm8 : g_p.z3_moe_sg_gate_up_silu;
    emit_op(dev, pso, MTLSizeMake((Inter + 31) / 32, gy, 1), MTLSizeMake(128, 1, 1),
            {packed, exp_offsets_b, exp_tiers, cb_u8, x_rot, exp_slots, exp_offsets, pair_tok, h_mid, d_n_active}, &p, sizeof(p), (1u << 8));
}
void q4_z3_moe_wmma_down_reduce_dactive(int dev, const uint8_t* packed, const uint64_t* exp_offsets_b, const uint8_t* exp_tiers, const uint8_t* cb_u8, float cb_scale, const float* h_rot, const int32_t* exp_slots, const int32_t* exp_offsets, const int32_t* pair_tok, const float* pair_w, float* block_out, const int32_t* d_n_active, int max_active, int B, int D, int Inter, int zero_first) {
    if (zero_first) emit_zero_compute(dev, block_out, size_t(B) * D * sizeof(float));
    Z3MoeParams p{cb_scale, Inter, D, max_active, 1, cb_u8 ? 1 : 0};
    int gy = max_active < 96 ? max_active : 96;
    if (gy < 1) gy = 1;
    id<MTLComputePipelineState> pso = (B <= 16) ? g_p.z3_moe_sg_down_reduce_bm8 : g_p.z3_moe_sg_down_reduce;
    emit_op(dev, pso, MTLSizeMake((D + 63) / 64, gy, 1), MTLSizeMake(128, 1, 1),
            {packed, exp_offsets_b, exp_tiers, cb_u8, h_rot, exp_slots, exp_offsets, pair_tok, pair_w, block_out, d_n_active}, &p, sizeof(p), (1u << 9));
}
void q4_z3_moe_grouped_gate_up_silu_dactive(int dev, const uint8_t* packed, const uint64_t* exp_offsets_b, const uint8_t* exp_tiers, const uint8_t* cb_u8, float cb_scale, const float* x_rot, const int32_t* exp_slots, const int32_t* exp_offsets, const int32_t* pair_tok, float* h_mid, const int32_t* d_n_active, int max_active, int Inter, int D) {
    q4_z3_moe_wmma_gate_up_silu_dactive(dev, packed, exp_offsets_b, exp_tiers, cb_u8, cb_scale, x_rot, exp_slots, exp_offsets, pair_tok, h_mid, d_n_active, max_active, Inter, D);
}
void q4_z3_moe_grouped_down_reduce_dactive(int dev, const uint8_t* packed, const uint64_t* exp_offsets_b, const uint8_t* exp_tiers, const uint8_t* cb_u8, float cb_scale, const float* h_rot, const int32_t* exp_slots, const int32_t* exp_offsets, const int32_t* pair_tok, const float* pair_w, float* block_out, const int32_t* d_n_active, int max_active, int B, int D, int Inter, int zero_first) {
    q4_z3_moe_wmma_down_reduce_dactive(dev, packed, exp_offsets_b, exp_tiers, cb_u8, cb_scale, h_rot, exp_slots, exp_offsets, pair_tok, pair_w, block_out, d_n_active, max_active, B, D, Inter, zero_first);
}
void q4_z3_moe_grouped_gate_up_silu(int dev, const uint8_t* packed, const uint64_t* exp_offsets_b, const uint8_t* exp_tiers, const uint8_t* cb_u8, float cb_scale, const float* x_rot, const int32_t* exp_slots, const int32_t* exp_offsets, const int32_t* pair_tok, float* h_mid, int n_active, int Inter, int D) {
    if (n_active <= 0) return;
    Z3MoeParams p{cb_scale, Inter, D, n_active, 0, cb_u8 ? 1 : 0};
    int gy = n_active < 256 ? n_active : 256;
    emit_op(dev, g_p.z3_moe_sg_gate_up_silu, MTLSizeMake((Inter + 31) / 32, gy, 1), MTLSizeMake(128, 1, 1),
            {packed, exp_offsets_b, exp_tiers, cb_u8, x_rot, exp_slots, exp_offsets, pair_tok, h_mid, nullptr}, &p, sizeof(p), (1u << 8));
}
void q4_z3_moe_grouped_down_reduce(int dev, const uint8_t* packed, const uint64_t* exp_offsets_b, const uint8_t* exp_tiers, const uint8_t* cb_u8, float cb_scale, const float* h_rot, const int32_t* exp_slots, const int32_t* exp_offsets, const int32_t* pair_tok, const float* pair_w, float* block_out, int n_active, int B, int D, int Inter, int zero_first) {
    if (zero_first) emit_zero_compute(dev, block_out, size_t(B) * D * sizeof(float));
    if (n_active <= 0) return;
    Z3MoeParams p{cb_scale, Inter, D, n_active, 0, cb_u8 ? 1 : 0};
    int gy = n_active < 256 ? n_active : 256;
    emit_op(dev, g_p.z3_moe_sg_down_reduce, MTLSizeMake((D + 63) / 64, gy, 1), MTLSizeMake(128, 1, 1),
            {packed, exp_offsets_b, exp_tiers, cb_u8, h_rot, exp_slots, exp_offsets, pair_tok, pair_w, block_out, nullptr}, &p, sizeof(p), (1u << 9));
}

// ---- H6 Packed MoE, Sphere-16 MoE, E8-24 MoE ----
void q4_h6_moe_packed_gate_up_silu(int dev, const uint8_t* slot_pool, const float* x_rot, const int32_t* slots, float* h_out, int Inter, int D, int K) {
    Z3MoeParams p{0.f, Inter, D, K, 0, 0};
    emit_op(dev, g_p.h6_moe_packed_gate_up_silu, MTLSizeMake((Inter + 3) / 4, K, 1), MTLSizeMake(128, 1, 1),
            {slot_pool, x_rot, slots, h_out}, &p, sizeof(p));
}
void q4_h6_moe_packed_down_reduce(int dev, const uint8_t* slot_pool, const float* h_rot, const int32_t* slots, const float* topk_w, float* y_out, int D, int Inter, int K) {
    Z3MoeParams p{0.f, Inter, D, K, 0, 0};
    emit_op(dev, g_p.h6_moe_packed_down_reduce, MTLSizeMake((D + 7) / 8, 1, 1), MTLSizeMake(128, 1, 1),
            {slot_pool, h_rot, slots, topk_w, y_out}, &p, sizeof(p));
}
void q4_h6_moe_packed_grouped_gate_up_silu(int dev, const uint8_t* slot_pool, const float* x_rot, const int32_t* exp_slots, const int32_t* exp_offsets, const int32_t* pair_tok, float* h_mid, int n_active, int Inter, int D) {
    if (n_active <= 0) return;
    Z3MoeParams p{0.f, Inter, D, n_active, 0, 0};
    emit_op(dev, g_p.h6_moe_packed_grouped_gate_up_silu, MTLSizeMake((Inter + 3) / 4, n_active, 1), MTLSizeMake(128, 1, 1),
            {slot_pool, x_rot, exp_slots, exp_offsets, pair_tok, h_mid}, &p, sizeof(p));
}
void q4_h6_moe_packed_grouped_down_reduce(int dev, const uint8_t* slot_pool, const float* h_rot, const int32_t* exp_slots, const int32_t* exp_offsets, const int32_t* pair_tok, const float* pair_w, float* block_out, int n_active, int B, int D, int Inter, int zero_first) {
    if (zero_first) emit_zero_compute(dev, block_out, size_t(B) * D * sizeof(float));
    if (n_active <= 0) return;
    Z3MoeParams p{0.f, Inter, D, n_active, 0, 0};
    emit_op(dev, g_p.h6_moe_packed_grouped_down_reduce, MTLSizeMake((D + 3) / 4, n_active, 1), MTLSizeMake(128, 1, 1),
            {slot_pool, h_rot, exp_slots, exp_offsets, pair_tok, pair_w, block_out}, &p, sizeof(p));
}

void q4_sphere16_moe_gate_up_silu(int dev, const uint16_t* W_u16, const uint16_t* W_s, const uint8_t* cb_u8, float cb_scale, const float* x_rot, const int32_t* topk_idx, float* h_out, int Inter, int D, int K) {
    S16Params p{cb_scale, Inter, D, K, 0};
    emit_op(dev, g_p.sphere16_moe_gate_up_silu_unified, MTLSizeMake((Inter + 3) / 4, K, 1), MTLSizeMake(128, 1, 1),
            {W_u16, W_s, cb_u8, x_rot, topk_idx, h_out}, &p, sizeof(p));
}
void q4_sphere16_moe_down_reduce(int dev, const uint16_t* W_u16, const uint16_t* W_s, const uint8_t* cb_u8, float cb_scale, const float* h_rot, const int32_t* topk_idx, const float* topk_w, float* y_out, int D, int Inter, int K) {
    S16Params p{cb_scale, Inter, D, K, 0};
    emit_op(dev, g_p.sphere16_moe_down_reduce_unified, MTLSizeMake((D + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1),
            {W_u16, W_s, cb_u8, h_rot, topk_idx, topk_w, y_out}, &p, sizeof(p));
}
void q4_sphere16_moe_batch_gate_up_silu(int dev, const uint16_t* W_u16, const uint16_t* W_s, const uint8_t* cb_u8, float cb_scale, const float* x_rot, const int32_t* topk_idx, float* h_out, int B, int Inter, int D) {
    S16Params p{cb_scale, Inter, D, 8, 0};
    emit_op(dev, g_p.sphere16_moe_gate_up_silu_unified, MTLSizeMake((Inter + 3) / 4, 8, B), MTLSizeMake(128, 1, 1),
            {W_u16, W_s, cb_u8, x_rot, topk_idx, h_out}, &p, sizeof(p));
}
void q4_sphere16_moe_batch_down_reduce(int dev, const uint16_t* W_u16, const uint16_t* W_s, const uint8_t* cb_u8, float cb_scale, const float* h_rot, const int32_t* topk_idx, const float* topk_w, float* y_out, int B, int D, int Inter) {
    S16Params p{cb_scale, Inter, D, 8, 0};
    emit_op(dev, g_p.sphere16_moe_down_reduce_unified, MTLSizeMake((D + 3) / 4, B, 1), MTLSizeMake(128, 1, 1),
            {W_u16, W_s, cb_u8, h_rot, topk_idx, topk_w, y_out}, &p, sizeof(p));
}
void q4_sphere16_moe_packed_gate_up_silu(int dev, const uint8_t* slot_pool, const uint8_t* cb_u8, float cb_scale, const float* x_rot, const int32_t* topk_slots, float* h_out, int Inter, int D, int K) {
    S16Params p{cb_scale, Inter, D, K, 1};
    emit_op(dev, g_p.sphere16_moe_gate_up_silu_unified, MTLSizeMake((Inter + 3) / 4, K, 1), MTLSizeMake(128, 1, 1),
            {slot_pool, nullptr, cb_u8, x_rot, topk_slots, h_out}, &p, sizeof(p));
}
void q4_sphere16_moe_packed_down_reduce(int dev, const uint8_t* slot_pool, const uint8_t* cb_u8, float cb_scale, const float* h_rot, const int32_t* topk_slots, const float* topk_w, float* y_out, int D, int Inter, int K) {
    S16Params p{cb_scale, Inter, D, K, 1};
    emit_op(dev, g_p.sphere16_moe_down_reduce_unified, MTLSizeMake((D + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1),
            {slot_pool, nullptr, cb_u8, h_rot, topk_slots, topk_w, y_out}, &p, sizeof(p));
}
void q4_sphere16_moe_grouped_gate_up_silu(int dev, const uint16_t* W_u16, const uint16_t* W_s, const uint8_t* cb_u8, float cb_scale, const float* x_rot, const int32_t* exp_slots, const int32_t* exp_offsets, const int32_t* pair_tok, float* h_out, int n_active, int Inter, int D) {
    if (n_active <= 0) return;
    S16Params p{cb_scale, Inter, D, n_active, 0};
    emit_op(dev, g_p.sphere16_moe_grouped_gate_up_silu_unified, MTLSizeMake((Inter + 3) / 4, n_active, 1), MTLSizeMake(128, 1, 1),
            {W_u16, W_s, cb_u8, x_rot, exp_slots, exp_offsets, pair_tok, h_out}, &p, sizeof(p));
}
void q4_sphere16_moe_grouped_down_reduce(int dev, const uint16_t* W_u16, const uint16_t* W_s, const uint8_t* cb_u8, float cb_scale, const float* h_rot, const int32_t* exp_slots, const int32_t* exp_offsets, const int32_t* pair_tok, const float* pair_w, float* y_out, int n_active, int B, int D, int Inter, int zero_out) {
    if (zero_out) emit_zero_compute(dev, y_out, size_t(B) * D * sizeof(float));
    if (n_active <= 0) return;
    S16Params p{cb_scale, Inter, D, n_active, 0};
    emit_op(dev, g_p.sphere16_moe_grouped_down_reduce_unified, MTLSizeMake((D + 3) / 4, n_active, 1), MTLSizeMake(128, 1, 1),
            {W_u16, W_s, cb_u8, h_rot, exp_slots, exp_offsets, pair_tok, pair_w, y_out}, &p, sizeof(p));
}
void q4_sphere16_moe_packed_grouped_gate_up_silu(int dev, const uint8_t* slot_pool, const uint8_t* cb_u8, float cb_scale, const float* x_rot, const int32_t* exp_slots, const int32_t* exp_offsets, const int32_t* pair_tok, float* h_out, int n_active, int Inter, int D) {
    if (n_active <= 0) return;
    S16Params p{cb_scale, Inter, D, n_active, 1};
    emit_op(dev, g_p.sphere16_moe_grouped_gate_up_silu_unified, MTLSizeMake((Inter + 3) / 4, n_active, 1), MTLSizeMake(128, 1, 1),
            {slot_pool, nullptr, cb_u8, x_rot, exp_slots, exp_offsets, pair_tok, h_out}, &p, sizeof(p));
}
void q4_sphere16_moe_packed_grouped_down_reduce(int dev, const uint8_t* slot_pool, const uint8_t* cb_u8, float cb_scale, const float* h_rot, const int32_t* exp_slots, const int32_t* exp_offsets, const int32_t* pair_tok, const float* pair_w, float* y_out, int n_active, int B, int D, int Inter, int zero_out) {
    if (zero_out) emit_zero_compute(dev, y_out, size_t(B) * D * sizeof(float));
    if (n_active <= 0) return;
    S16Params p{cb_scale, Inter, D, n_active, 1};
    emit_op(dev, g_p.sphere16_moe_grouped_down_reduce_unified, MTLSizeMake((D + 3) / 4, n_active, 1), MTLSizeMake(128, 1, 1),
            {slot_pool, nullptr, cb_u8, h_rot, exp_slots, exp_offsets, pair_tok, pair_w, y_out}, &p, sizeof(p));
}
void q4_e8_24_moe_gate_up_silu(int dev, const int32_t* W_p, const uint16_t* W_s, const float* x_rot, const int32_t* topk_idx, float* h_out, int Inter, int D, int K) {
    Z3MoeParams p{0.f, Inter, D, K, 0, 0};
    emit_op(dev, g_p.e8_24_moe_gate_up_silu, MTLSizeMake((Inter + 3) / 4, K, 1), MTLSizeMake(128, 1, 1),
            {W_p, W_s, x_rot, topk_idx, h_out}, &p, sizeof(p));
}
void q4_e8_24_moe_down_reduce(int dev, const int32_t* W_p, const uint16_t* W_s, const float* h_rot, const int32_t* topk_idx, const float* topk_w, float* y_out, int D, int Inter, int K) {
    Z3MoeParams p{0.f, Inter, D, K, 0, 0};
    emit_op(dev, g_p.e8_24_moe_down_reduce, MTLSizeMake((D + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1),
            {W_p, W_s, h_rot, topk_idx, topk_w, y_out}, &p, sizeof(p));
}

// Legacy unused Sphere-16 KV stubs (only needed if symbol-referenced; never called in INT8-KV v0.4+)
void q4_sphere16_encode_kv_batch(int dev, const float*, const float*, const uint8_t*, float, uint16_t*, uint16_t*, int) { (void)dev; }
void q4_sphere16_gqa_prefill(int dev, const float*, const uint16_t*, const uint16_t*, const uint8_t*, float, float*, int, int, float) { (void)dev; }
void q4_sphere16_dequant_mat_f16(int dev, const uint16_t*, const uint16_t*, const uint8_t*, float, void*, int, int) { (void)dev; }
void q4_sphere16_gqa_decode(int dev, const float*, const float*, const uint16_t*, const uint16_t*, const uint8_t*, float, float*, int, float) { (void)dev; }

} // extern "C"
