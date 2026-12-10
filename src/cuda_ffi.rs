//! Safe Rust FFI bindings to our zero-PyTorch CUDA kernel library (`cuda/q4geo_kernels.cu`).
use std::ffi::c_void;

#[cfg_attr(target_os = "macos", link(name = "q4geo_metal", kind = "static"))]
#[cfg_attr(not(target_os = "macos"), link(name = "q4geo_cuda", kind = "static"))]
extern "C" {
    pub fn q4_device_count() -> i32;
    pub fn q4_device_vram_info(
        dev: i32,
        name_buf: *mut u8,
        name_len: i32,
        total_bytes: *mut usize,
        free_bytes: *mut usize,
    ) -> i32;
    pub fn q4_set_device(dev: i32) -> i32;
    pub fn q4_malloc(dev: i32, bytes: usize) -> *mut c_void;
    pub fn q4_free(dev: i32, ptr: *mut c_void);
    pub fn q4_memset_zero(dev: i32, ptr: *mut c_void, bytes: usize) -> i32;
    pub fn q4_h2d(dev: i32, dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn q4_d2h(dev: i32, dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn q4_d2d(dev: i32, dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn q4_peer_copy(dst_dev: i32, dst: *mut c_void, src_dev: i32, src: *const c_void, bytes: usize) -> i32;
    pub fn q4_sync(dev: i32) -> i32;
    pub fn q4_mem_used_bytes(dev: i32) -> usize;
    pub fn q4_alloc_total_bytes(dev: i32) -> usize;

    pub fn q4_int8_gemv(dev: i32, w_q: *const i8, w_s: *const u16, x: *const f32, out: *mut f32, o: i32, i: i32);
    pub fn q4_int8_gemv_dp4a(dev: i32, w_q: *const i8, w_s: *const u16, x: *const f32, out: *mut f32, o: i32, i: i32);
    pub fn q4_int8_gemv_dp4a_add(dev: i32, w_q: *const i8, w_s: *const u16, x: *const f32, out: *mut f32, o: i32, i: i32);
    pub fn q4_int8_gemv_dp4a_dual_silu_mul(
        dev: i32, wg_q: *const i8, wg_s: *const u16, wu_q: *const i8, wu_s: *const u16,
        x: *const f32, out: *mut f32, o: i32, i: i32,
    );
    pub fn q4_bf16_gemv(dev: i32, w_bf16: *const u16, x: *const f32, out: *mut f32, o: i32, i: i32);
    pub fn q4_grouped_rmsnorm(dev: i32, x: *const f32, w: *const u16, out: *mut f32, g: i32, d: i32, eps: f32);
    pub fn q4_silu_scale_inplace(dev: i32, x: *mut f32, n: i32, scale: f32);
    pub fn q4_hc_mix_mean(dev: i32, up_out: *const f32, normed: *const f32, mixed: *mut f32, hc_count: i32, d: i32);
    pub fn q4_hc_inject(dev: i32, hyper: *mut f32, block_y: *const f32, blk_raw: *const f32, hc_count: i32, d: i32);
    pub fn q4_ple_gate(dev: i32, kn: *const f32, qn: *const f32, val: *const f32, gv: *mut f32, hc_count: i32, d: i32);
    pub fn q4_add_inplace(dev: i32, dst: *mut f32, src: *const f32, n: i32);

    pub fn q4_conv1d_step_silu(
        dev: i32, x_new: *const f32, conv_state: *mut f32, weight: *const u16,
        out: *mut f32, c: i32, state_len: i32, k: i32, dilation: i32, apply_silu: i32,
    );
    pub fn q4_deltanet_step(
        dev: i32, qkv_conv: *const f32, a_in: *const f32, b_in: *const f32,
        a_log: *const u16, dt_bias: *const u16, s: *mut f32, out: *mut f32,
        num_k_heads: i32, num_v_heads: i32, dk: i32, dv: i32,
    );
    pub fn q4_rmsnorm_gated(
        dev: i32, x: *const f32, z: *const f32, w: *const u16, out: *mut f32,
        h: i32, d: i32, eps: f32, use_sigmoid: i32,
    );
    pub fn q4_qkv_norm_rope(
        dev: i32, q_raw: *const f32, k_raw: *const f32, q_nw: *const u16, k_nw: *const u16,
        q_out: *mut f32, gate_out: *mut f32, k_out: *mut f32,
        num_q_heads: i32, num_kv_heads: i32, head_dim: i32, rotary_dim: i32, pos: i64, rope_theta: f32,
    );
    pub fn q4_indexer_norm_rope(
        dev: i32, qk_raw: *const f32, q_nw: *const u16, k_nw: *const u16,
        q_out: *mut f32, k_out: *mut f32, n_heads: i32, head_dim: i32, rotary_dim: i32,
        pos: i64, rope_theta: f32, apply_k_rope: i32,
    );

    pub fn q4_spherical_bvh_score_cones(
        dev: i32, q_idx: *const f32, cone_c: *const i8, cone_cos_r: *const f32,
        cone_sin_r: *const f32, cone_knorm: *const f32, cone_ub: *mut f32, n_cones: i32,
    );
    pub fn q4_spherical_bvh_score_pools(
        dev: i32, q_idx: *const f32, k_pools_q: *const i8, k_pools_s: *const u16,
        cand_cones: *const i32, pool_scores: *mut f32, pool_ids: *mut i32,
        m_cones: i32, n_pools: i32, cone_size: i32,
    );
    pub fn q4_sparse_gqa_decode_i8(
        dev: i32, q: *const f32, gate: *const f32, kv_q: *const i8, kv_s: *const u16,
        out: *mut f32, m: i32, scale: f32,
    );
    pub fn q4_hot_gqa_decode_f32(
        dev: i32, q: *const f32, gate: *const f32, hot_k: *const f32, hot_v: *const f32,
        out: *mut f32, m: i32, scale: f32,
    );

    pub fn q4_hadamard64_scale(
        dev: i32, x: *const f32, inv_s: *const f32, signs: *const f32, out: *mut f32, b: i32, d: i32,
    );
    pub fn q4_topk8_router(dev: i32, logits: *const f32, topk_idx: *mut i32, topk_w: *mut f32);
    pub fn q4_silu_mul(dev: i32, g: *const f32, u: *const f32, out: *mut f32, n: i32);
    pub fn q4_shared_merge(dev: i32, exp_out: *mut f32, sh_out: *const f32, sh_gate: *const f32, d: i32);

    pub fn q4_e8_24_moe_gate_up_silu(
        dev: i32, w_p: *const i32, w_s: *const u16, x_rot: *const f32,
        topk_idx: *const i32, h_out: *mut f32, inter: i32, d: i32, k: i32,
    );
    pub fn q4_e8_24_moe_down_reduce(
        dev: i32, w_p: *const i32, w_s: *const u16, h_rot: *const f32,
        topk_idx: *const i32, topk_w: *const f32, y_out: *mut f32, d: i32, inter: i32, k: i32,
    );
    pub fn q4_sphere16_moe_gate_up_silu(
        dev: i32, w_u16: *const u16, w_s: *const u16, cb_u8: *const u8, cb_scale: f32,
        x_rot: *const f32, topk_idx: *const i32, h_out: *mut f32, inter: i32, d: i32, k: i32,
    );
    pub fn q4_sphere16_moe_down_reduce(
        dev: i32, w_u16: *const u16, w_s: *const u16, cb_u8: *const u8, cb_scale: f32,
        h_rot: *const f32, topk_idx: *const i32, topk_w: *const f32, y_out: *mut f32, d: i32, inter: i32, k: i32,
    );
    pub fn q4_argmax_f32(dev: i32, x: *const f32, d_tmp_idx: *mut i32, n: i32) -> i32;

    // v0.3 BIM-4GB + Tensor-Core Batched Prefill + Sphere-16 KV + Per-Head Angular BVH
    pub fn q4_e8_24_gemv(dev: i32, w_p: *const i32, w_s: *const u16, x: *const f32, signs: *const f32, out: *mut f32, o: i32, i: i32);
    pub fn q4_batched_qkv_norm_rope(
        dev: i32, q_raw: *const f32, k_raw: *const f32, q_nw: *const u16, k_nw: *const u16,
        q_out: *mut f32, gate_out: *mut f32, k_out: *mut f32,
        b: i32, num_q_heads: i32, num_kv_heads: i32, head_dim: i32, rotary_dim: i32, start_pos: i64, rope_theta: f32,
    );
    pub fn q4_batched_indexer_norm_rope(
        dev: i32, qk_raw: *const f32, q_nw: *const u16, k_nw: *const u16,
        q_out: *mut f32, k_out: *mut f32,
        b: i32, n_heads: i32, head_dim: i32, rotary_dim: i32, start_pos: i64, rope_theta: f32, apply_k_rope: i32,
    );
    pub fn q4_sphere16_encode_kv_batch(
        dev: i32, k_in: *const f32, v_in: *const f32, cb_u8: *const u8, cb_scale: f32,
        out_u16: *mut u16, out_sc: *mut u16, b: i32,
    );
    pub fn q4_sphere16_gqa_prefill(
        dev: i32, q_rot: *const f32, kv_u16: *const u16, kv_sc: *const u16,
        cb_u8: *const u8, cb_scale: f32, out_rot: *mut f32, b: i32, m_past: i32, scale: f32,
    );
    pub fn q4_cublas_init(dev: i32);
    pub fn q4_cublas_gemm_f16(dev: i32, a_f16: *const c_void, w_f16: *const c_void, c_f16: *mut c_void, b: i32, o: i32, i: i32);
    pub fn q4_e8_24_dequant_f16(dev: i32, w_p: *const i32, w_s: *const u16, out_f16: *mut c_void, o: i32, i: i32);
    pub fn q4_int8_dequant_f16(dev: i32, w_q: *const i8, w_s: *const u16, out_f16: *mut c_void, o: i32, i: i32);
    pub fn q4_bf16_to_f16(dev: i32, src: *const u16, dst_f16: *mut c_void, n: i64);
    pub fn q4_f32_to_f16(dev: i32, src: *const f32, dst_f16: *mut c_void, n: i64);
    pub fn q4_f16_to_f32(dev: i32, src_f16: *const c_void, dst: *mut f32, n: i64);
    pub fn q4_sphere16_dequant_mat_f16(
        dev: i32, w_u16: *const u16, w_s: *const u16, cb_u8: *const u8, cb_scale: f32,
        out_f16: *mut c_void, o: i32, i: i32,
    );
    pub fn q4_batched_grouped_rmsnorm(dev: i32, x: *const f32, w: *const u16, out: *mut f32, b: i32, g: i32, d: i32, eps: f32);
    pub fn q4_batched_hc_mix_mean(dev: i32, up_out: *const f32, normed: *const f32, mixed: *mut f32, b: i32, hc_count: i32, d: i32);
    pub fn q4_batched_hc_inject(dev: i32, hyper: *mut f32, block_y: *const f32, blk_raw: *const f32, b: i32, hc_count: i32, d: i32);
    pub fn q4_batched_conv1d_silu(dev: i32, x_in: *const f32, conv_state: *mut f32, weight: *const u16, out: *mut f32, b: i32, c: i32, state_len: i32, dilation: i32);
    pub fn q4_batched_deltanet_chunk(
        dev: i32, qkv_conv: *const f32, a_in: *const f32, b_in: *const f32,
        a_log: *const u16, dt_bias: *const u16, s: *mut f32, out: *mut f32,
        b: i32, num_k_heads: i32, num_v_heads: i32, dk: i32, dv: i32,
    );
    pub fn q4_sphere16_gqa_decode(
        dev: i32, q_rot: *const f32, gate: *const f32, kv_u16: *const u16, kv_sc: *const u16,
        cb_u8: *const u8, cb_scale: f32, out_rot: *mut f32, m: i32, scale: f32,
    );
    pub fn q4_apply_sigmoid_gate_inplace(dev: i32, out: *mut f32, gate: *const f32, n: i32);
    pub fn q4_angular_bvh_perhead_score(
        dev: i32, q_idx: *const f32, cone_c: *const i8, cone_sin_r: *const f32,
        cone_knorm: *const f32, cone_score: *mut f32, n_cones: i32,
    );

    // v0.4 Ultra-Speed + Zero-Loss Kernels (H4 Core + V-Ray Grouped MoE + Exact INT8 KV + Pinned Async DMA!)
    pub fn q4_h4_gemv(dev: i32, w_q: *const i32, w_s: *const u16, x: *const f32, signs: *const f32, out: *mut f32, o: i32, i: i32);
    pub fn q4_h4_dequant_f16(dev: i32, w_q: *const i32, w_s: *const u16, out_f16: *mut c_void, o: i32, i: i32);
    pub fn q4_sphere16_moe_grouped_gate_up_silu(
        dev: i32, w_u16: *const u16, w_s: *const u16, cb_u8: *const u8, cb_scale: f32,
        x_rot: *const f32, exp_slots: *const i32, exp_offsets: *const i32, pair_tok: *const i32,
        h_out: *mut f32, n_active: i32, inter: i32, d: i32,
    );
    pub fn q4_sphere16_moe_grouped_down_reduce(
        dev: i32, w_u16: *const u16, w_s: *const u16, cb_u8: *const u8, cb_scale: f32,
        h_rot: *const f32, exp_slots: *const i32, exp_offsets: *const i32, pair_tok: *const i32,
        pair_w: *const f32, y_out: *mut f32, n_active: i32, b: i32, d: i32, inter: i32, zero_out: i32,
    );
    pub fn q4_shared_merge_batch(dev: i32, exp_out: *mut f32, sh_out: *const f32, sh_gate: *const f32, b: i32, d: i32);
    pub fn q4_int8_encode_kv_batch(dev: i32, k_in: *const f32, v_in: *const f32, out_q: *mut i8, out_s: *mut u16, b: i32);
    pub fn q4_int8_gqa_prefill(
        dev: i32, q: *const f32, gate: *const f32, kv_q: *const i8, kv_s: *const u16,
        out: *mut f32, b: i32, m_past: i32, scale: f32,
    );
    pub fn q4_int8_gqa_decode(
        dev: i32, q: *const f32, gate: *const f32, kv_q: *const i8, kv_s: *const u16,
        out: *mut f32, m: i32, scale: f32,
    );
    pub fn q4_host_alloc(bytes: usize) -> *mut c_void;
    pub fn q4_host_free(ptr: *mut c_void);
    pub fn q4_h2d_async(dev: i32, dst: *mut c_void, src: *const c_void, bytes: usize);
    pub fn q4_copy_stream_sync(dev: i32);
    pub fn q4_eval_logprob(
        dev: i32, logits: *const f32, n: i32, target_id: i32,
        d_lp: *mut f32, d_am: *mut i32, h_lp: *mut f32, h_am: *mut i32,
    );

    // v0.5 Graphics-Driven Ultra-Speed: CUDA Graphs + uint4 H4 + Packed BIM + GPU Hot-Ring!
    pub fn q4_graph_begin(dev: i32) -> i32;
    pub fn q4_graph_end(dev: i32) -> *mut c_void;
    pub fn q4_graph_launch(dev: i32, exec: *mut c_void) -> i32;
    pub fn q4_graph_destroy(exec: *mut c_void);
    pub fn q4_dag_fork(dev: i32, br: i32);
    pub fn q4_dag_select(dev: i32, br: i32);
    pub fn q4_dag_join(dev: i32, br: i32);
    pub fn q4_shared_merge_hc_inject(
        dev: i32, hyper: *mut f32, exp_out: *const f32, sh_out: *const f32,
        sh_gate: *const f32, blk_raw: *const f32, hc_count: i32, d: i32,
    );
    pub fn q4_h2d_exec_async(dev: i32, dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn q4_argmax_f32_gpu(dev: i32, x: *const f32, d_tmp_idx: *mut i32, n: i32);

    pub fn q4_h4_gemv_fast(
        dev: i32, w_q: *const i32, w_s: *const u16, x: *const f32, signs: *const f32,
        rot_tmp: *mut f32, out: *mut f32, o: i32, i: i32,
    );
    pub fn q4_sphere16_moe_packed_gate_up_silu(
        dev: i32, slot_pool: *const u8, cb_u8: *const u8, cb_scale: f32,
        x_rot: *const f32, topk_slots: *const i32, h_out: *mut f32, inter: i32, d: i32, k: i32,
    );
    pub fn q4_sphere16_moe_packed_down_reduce(
        dev: i32, slot_pool: *const u8, cb_u8: *const u8, cb_scale: f32,
        h_rot: *const f32, topk_slots: *const i32, topk_w: *const f32, y_out: *mut f32, d: i32, inter: i32, k: i32,
    );
    pub fn q4_sphere16_moe_packed_grouped_gate_up_silu(
        dev: i32, slot_pool: *const u8, cb_u8: *const u8, cb_scale: f32,
        x_rot: *const f32, exp_slots: *const i32, exp_offsets: *const i32, pair_tok: *const i32,
        h_out: *mut f32, n_active: i32, inter: i32, d: i32,
    );
    pub fn q4_sphere16_moe_packed_grouped_down_reduce(
        dev: i32, slot_pool: *const u8, cb_u8: *const u8, cb_scale: f32,
        h_rot: *const f32, exp_slots: *const i32, exp_offsets: *const i32, pair_tok: *const i32,
        pair_w: *const f32, y_out: *mut f32, n_active: i32, b: i32, d: i32, inter: i32, zero_out: i32,
    );
    pub fn q4_qkv_norm_rope_dpos(
        dev: i32, q_raw: *const f32, k_raw: *const f32, q_nw: *const u16, k_nw: *const u16,
        q_out: *mut f32, gate_out: *mut f32, k_out: *mut f32,
        num_q_heads: i32, num_kv_heads: i32, head_dim: i32, rotary_dim: i32, d_pos: *const i64, rope_theta: f32,
    );
    pub fn q4_indexer_norm_rope_dpos(
        dev: i32, qk_raw: *const f32, q_nw: *const u16, k_nw: *const u16,
        q_out: *mut f32, k_out: *mut f32, k_ring: *mut f32, ring_cap: i32,
        n_heads: i32, head_dim: i32, rotary_dim: i32, d_pos: *const i64, rope_theta: f32, apply_k_rope: i32,
    );
    pub fn q4_int8_append_kv_dpos(
        dev: i32, k_in: *const f32, v_in: *const f32, kv_q_ring: *mut i8, kv_s_ring: *mut u16,
        d_pos: *const i64, ring_cap: i32,
    );
    pub fn q4_int8_gqa_decode_dlen(
        dev: i32, q: *const f32, gate: *const f32, kv_q: *const i8, kv_s: *const u16,
        out: *mut f32, d_pos: *const i64, scale: f32,
    );
    pub fn q4_int8_gqa_decode_paged(
        dev: i32, q: *const f32, gate: *const f32,
        page_q: *const i8, page_s: *const u16, page_ids: *const i32, page_lens: *const i32, n_pages: i32,
        tail_q: *const i8, tail_s: *const u16, n_tail: i32,
        out: *mut f32, scale: f32,
    );
    pub fn q4_inc_i64(dev: i32, d_pos: *mut i64);

    // v0.6 Ultra-2GB: Zero-cuBLAS Fused Small-B GEMMs + Zero-Rollback DeltaNet/Conv + Native EAGLE-3!
    pub fn q4_h4_gemm_batch(
        dev: i32, w_q: *const i32, w_s: *const u16, x: *const f32, signs: *const f32,
        rot_tmp: *mut f32, out: *mut f32, b: i32, o: i32, i: i32,
    );
    pub fn q4_int8_gemm_batch(
        dev: i32, w_q: *const i8, w_s: *const u16, x: *const f32, out: *mut f32, b: i32, o: i32, i: i32,
    );
    #[cfg(target_os = "macos")]
    pub fn q4_int4_gemv(
        dev: i32, w_q: *const u32, w_s: *const u16, x: *const f32, out: *mut f32, o: i32, i: i32,
    );
    #[cfg(target_os = "macos")]
    pub fn q4_int4_gemv_add(
        dev: i32, w_q: *const u32, w_s: *const u16, x: *const f32, out: *mut f32, o: i32, i: i32,
    );
    #[cfg(target_os = "macos")]
    pub fn q4_int4_gemv_dual_silu_mul(
        dev: i32, wg_q: *const u32, wg_s: *const u16, wu_q: *const u32, wu_s: *const u16,
        x: *const f32, out: *mut f32, o: i32, i: i32,
    );
    #[cfg(target_os = "macos")]
    pub fn q4_int4_gemm_batch(
        dev: i32, w_q: *const u32, w_s: *const u16, x: *const f32, out: *mut f32, b: i32, o: i32, i: i32,
    );
    pub fn q4_bf16_gemm_batch(
        dev: i32, w_bf16: *const u16, x: *const f32, out: *mut f32, b: i32, o: i32, i: i32,
    );
    pub fn q4_batched_argmax_f32(dev: i32, logits: *const f32, out_idx: *mut i32, b: i32, n: i32);
    pub fn q4_batched_deltanet_chunk_rw(
        dev: i32, qkv_conv: *const f32, a_in: *const f32, b_in: *const f32,
        a_log: *const u16, dt_bias: *const u16, s: *mut f32, out: *mut f32,
        b: i32, num_k_heads: i32, num_v_heads: i32, dk: i32, dv: i32, write_back: i32,
    );
    pub fn q4_batched_conv1d_silu_rw(
        dev: i32, x_in: *const f32, conv_state: *mut f32, weight: *const u16, out: *mut f32,
        b: i32, c: i32, state_len: i32, dilation: i32, write_back: i32,
    );
    pub fn q4_rmsnorm_plain(dev: i32, x: *const f32, w: *const u16, out: *mut f32, d: i32, eps: f32);
    pub fn q4_eagle_fuse_norm_concat(
        dev: i32, h_prev: *const f32, emb_next: *const f32,
        w_h: *const u16, w_e: *const u16, out: *mut f32, d: i32, eps: f32,
    );
    pub fn q4_eagle_rope_append_kv(
        dev: i32, q: *mut f32, k_in: *const f32, v_in: *const f32,
        k_cache: *mut c_void, v_cache: *mut c_void, pos: i64, kv_cap: i32, rope_theta: f32,
    );
    pub fn q4_eagle_gqa_decode(
        dev: i32, q: *const f32, k_cache: *const c_void, v_cache: *const c_void,
        out: *mut f32, kv_len: i32, kv_cap: i32, scale: f32,
    );

    // v0.7: GPU-Event DMA Sync + Hot-48K lm_head + 1-Launch Graphed B=4 Speculative Verify!
    pub fn q4_copy_event_wait(dev: i32);
    pub fn q4_argmax_remap_f32_gpu(dev: i32, x: *const f32, hot_ids: *const i32, d_out_id: *mut i32, n: i32);
    pub fn q4_batched_argmax_remap_f32(dev: i32, logits: *const f32, hot_ids: *const i32, out_idx: *mut i32, b: i32, n: i32);
    pub fn q4_batched_topk8_router(dev: i32, logits: *const f32, topk_idx: *mut i32, topk_w: *mut f32, b: i32);
    pub fn q4_batched_ple_gate(dev: i32, kn: *const f32, qn: *const f32, val: *const f32, gv: *mut f32, b: i32, hc_count: i32, d: i32);
    pub fn q4_sphere16_moe_batch_gate_up_silu(
        dev: i32, w_u16: *const u16, w_s: *const u16, cb_u8: *const u8, cb_scale: f32,
        x_rot: *const f32, topk_idx: *const i32, h_out: *mut f32, b: i32, inter: i32, d: i32,
    );
    pub fn q4_sphere16_moe_batch_down_reduce(
        dev: i32, w_u16: *const u16, w_s: *const u16, cb_u8: *const u8, cb_scale: f32,
        h_rot: *const f32, topk_idx: *const i32, topk_w: *const f32, y_out: *mut f32, b: i32, d: i32, inter: i32,
    );
    pub fn q4_batched_qkv_norm_rope_dpos(
        dev: i32, q_raw: *const f32, k_raw: *const f32, q_nw: *const u16, k_nw: *const u16,
        q_out: *mut f32, gate_out: *mut f32, k_out: *mut f32,
        b: i32, num_q_heads: i32, num_kv_heads: i32, head_dim: i32, rotary_dim: i32, d_pos: *const i64, rope_theta: f32,
    );
    pub fn q4_batched_indexer_norm_rope_dpos(
        dev: i32, qk_raw: *const f32, q_nw: *const u16, k_nw: *const u16,
        q_out: *mut f32, k_out: *mut f32, k_ring: *mut f32, ring_cap: i32,
        b: i32, n_heads: i32, head_dim: i32, rotary_dim: i32, d_pos: *const i64, rope_theta: f32,
    );
    pub fn q4_int8_append_kv_batch_dpos(
        dev: i32, k_in: *const f32, v_in: *const f32, kv_q_ring: *mut i8, kv_s_ring: *mut u16,
        d_pos: *const i64, b: i32, ring_cap: i32,
    );
    pub fn q4_int8_gqa_prefill_dpos(
        dev: i32, q: *const f32, gate: *const f32, kv_q: *const i8, kv_s: *const u16,
        out: *mut f32, b: i32, d_pos: *const i64, scale: f32,
    );
    pub fn q4_eagle_rope_append_kv_dpos(
        dev: i32, q: *mut f32, k_in: *const f32, v_in: *const f32,
        k_cache: *mut c_void, v_cache: *mut c_void, d_pos: *mut i64, kv_cap: i32, rope_theta: f32,
    );
    pub fn q4_eagle_gqa_decode_dlen(
        dev: i32, q: *const f32, k_cache: *const c_void, v_cache: *const c_void,
        out: *mut f32, d_pos: *const i64, kv_cap: i32, scale: f32,
    );
    pub fn q4_add_i64(dev: i32, d_pos: *mut i64, delta: i64);

    // v0.8: Q4-GEO-H6 (6.25 bpw 4+2 Bit-Plane, 32.5 dB SQNR — 99.38% of 111 GB BF16!)
    pub fn q4_h6_gemv_vec4(
        dev: i32, w_ql: *const i32, w_qh: *const i32, w_s: *const u16,
        x: *const f32, signs: *const f32, rot_tmp: *mut f32, out: *mut f32, o: i32, i: i32,
    );
    pub fn q4_h6_gemm_batch(
        dev: i32, w_ql: *const i32, w_qh: *const i32, w_s: *const u16,
        x: *const f32, signs: *const f32, rot_tmp: *mut f32, out: *mut f32, b: i32, o: i32, i: i32,
    );
    pub fn q4_h6_gemm_tensorcore(
        dev: i32, w_ql: *const i32, w_qh: *const i32, w_s: *const u16,
        x: *const f32, signs: *const f32, rot_tmp: *mut f32,
        w_f16: *mut c_void, a_f16: *mut c_void, c_f16: *mut c_void, out: *mut f32, b: i32, o: i32, i: i32,
    );
    pub fn q4_h6_moe_packed_gate_up_silu(
        dev: i32, slot_pool: *const u8, x_rot: *const f32, slots: *const i32,
        h_out: *mut f32, inter: i32, d: i32, k: i32,
    );
    pub fn q4_h6_moe_packed_down_reduce(
        dev: i32, slot_pool: *const u8, h_rot: *const f32, slots: *const i32,
        topk_w: *const f32, y_out: *mut f32, d: i32, inter: i32, k: i32,
    );
    pub fn q4_h6_moe_packed_grouped_gate_up_silu(
        dev: i32, slot_pool: *const u8, x_rot: *const f32, exp_slots: *const i32,
        exp_offsets: *const i32, pair_tok: *const i32, h_mid: *mut f32, n_active: i32, inter: i32, d: i32,
    );
    pub fn q4_h6_moe_packed_grouped_down_reduce(
        dev: i32, slot_pool: *const u8, h_rot: *const f32, exp_slots: *const i32,
        exp_offsets: *const i32, pair_tok: *const i32, pair_w: *const f32,
        block_out: *mut f32, n_active: i32, b: i32, d: i32, inter: i32, zero_first: i32,
    );

    // v0.9: Mega-Fused Hyper-Connections (-400 launches/tok!) & Q4-GEO-Z3 Mixed-Bit MoE!
    pub fn q4_hc_h6_fused(
        dev: i32, hyper: *const f32, hc_norm: *const u16,
        down_ql: *const i32, down_qh: *const i32, down_s: *const u16, down_signs: *const f32,
        up_ql: *const i32, up_qh: *const i32, up_s: *const u16, up_signs: *const f32,
        blk_w: *const u16,
        hc_normed: *mut f32, rot_tmp: *mut f32, hc_down: *mut f32, hc_blk: *mut f32, mixed: *mut f32,
    );
    pub fn q4_hc_h6_fused_batch(
        dev: i32, hyper: *const f32, hc_norm: *const u16,
        down_ql: *const i32, down_qh: *const i32, down_s: *const u16, down_signs: *const f32,
        up_ql: *const i32, up_qh: *const i32, up_s: *const u16, up_signs: *const f32,
        blk_w: *const u16,
        hc_normed: *mut f32, rot_tmp: *mut f32, hc_down: *mut f32, hc_blk: *mut f32, mixed: *mut f32, b: i32,
    );
    pub fn q4_h6_gemm_smem_tm8(
        dev: i32, w_ql: *const i32, w_qh: *const i32, w_s: *const u16,
        x: *const f32, signs: *const f32, rot_tmp: *mut f32, out: *mut f32, b: i32, o: i32, i: i32,
    );
    pub fn q4_h6_gemm_wmma(
        dev: i32, w_ql: *const i32, w_qh: *const i32, w_s: *const u16,
        x: *const f32, signs: *const f32, rot_tmp: *mut f32, out: *mut f32, b: i32, o: i32, i: i32,
    );
    pub fn q4_z3_moe_wmma_gate_up_silu_dactive(
        dev: i32, packed: *const u8, exp_offsets_b: *const u64, exp_tiers: *const u8,
        cb_u8: *const u8, cb_scale: f32, x_rot: *const f32, exp_slots: *const i32,
        exp_offsets: *const i32, pair_tok: *const i32, h_mid: *mut f32,
        d_n_active: *const i32, max_active: i32, inter: i32, d: i32,
    );
    pub fn q4_z3_moe_wmma_down_reduce_dactive(
        dev: i32, packed: *const u8, exp_offsets_b: *const u64, exp_tiers: *const u8,
        cb_u8: *const u8, cb_scale: f32, h_rot: *const f32, exp_slots: *const i32,
        exp_offsets: *const i32, pair_tok: *const i32, pair_w: *const f32,
        block_out: *mut f32, d_n_active: *const i32, max_active: i32, b: i32, d: i32, inter: i32, zero_first: i32,
    );
    pub fn q4_int8_embed_lookup_dtok(
        dev: i32, q_emb: *const i8, s_emb: *const u16, d_tok: *const i32, out: *mut f32, d: i32,
    );
    pub fn q4_int8_embed_lookup_batch(
        dev: i32, q_emb: *const i8, s_emb: *const u16, d_toks: *const i32, out: *mut f32, b: i32, d: i32,
    );
    pub fn q4_int8_gqa_decode_q8_dpos(
        dev: i32, q: *const f32, gate: *const f32, kv_q: *const i8, kv_s: *const u16,
        out: *mut f32, scratch: *mut f32, d_pos: *const i64, scale: f32,
    );
    pub fn q4_int8_gqa_prefill_q8_dpos(
        dev: i32, q: *const f32, gate: *const f32, kv_q: *const i8, kv_s: *const u16,
        out: *mut f32, b: i32, d_pos: *const i64, scale: f32,
    );
    pub fn q4_argmax_fast_gpu(dev: i32, x: *const f32, scratch_128f: *mut f32, out_tok: *mut i32, n: i32);
    pub fn q4_hc_h4_fused(
        dev: i32, hyper: *const f32, hc_norm: *const u16,
        down_q: *const i32, down_s: *const u16, down_signs: *const f32,
        up_q: *const i32, up_s: *const u16, up_signs: *const f32,
        blk_w: *const u16,
        hc_normed: *mut f32, rot_tmp: *mut f32, hc_down: *mut f32, hc_blk: *mut f32, mixed: *mut f32,
    );
    pub fn q4_z3_moe_gate_up_silu(
        dev: i32, packed: *const u8, exp_offsets: *const u64, exp_tiers: *const u8,
        cb_u8: *const u8, cb_scale: f32, x_rot: *const f32, topk_idx: *const i32,
        h_out: *mut f32, inter: i32, d: i32, k: i32,
    );
    pub fn q4_z3_moe_down_reduce(
        dev: i32, packed: *const u8, exp_offsets: *const u64, exp_tiers: *const u8,
        cb_u8: *const u8, cb_scale: f32, h_rot: *const f32, topk_idx: *const i32,
        topk_w: *const f32, y_out: *mut f32, d: i32, inter: i32, k: i32,
    );
    pub fn q4_z3_moe_grouped_gate_up_silu(
        dev: i32, packed: *const u8, exp_offsets_b: *const u64, exp_tiers: *const u8,
        cb_u8: *const u8, cb_scale: f32, x_rot: *const f32, exp_slots: *const i32,
        exp_offsets: *const i32, pair_tok: *const i32, h_mid: *mut f32, n_active: i32, inter: i32, d: i32,
    );
    pub fn q4_z3_moe_grouped_down_reduce(
        dev: i32, packed: *const u8, exp_offsets_b: *const u64, exp_tiers: *const u8,
        cb_u8: *const u8, cb_scale: f32, h_rot: *const f32, exp_slots: *const i32,
        exp_offsets: *const i32, pair_tok: *const i32, pair_w: *const f32,
        block_out: *mut f32, n_active: i32, b: i32, d: i32, inter: i32, zero_first: i32,
    );

    // Secret Speed Lab: GPU-Grouped Z3 MoE + Hybrid Tree-DeltaNet + TopK-4 Drafter!
    pub fn q4_gpu_build_moe_buckets(
        dev: i32, topk_idx: *const i32, topk_w: *const f32,
        exp_slots: *mut i32, exp_offsets: *mut i32, pair_tok: *mut i32, pair_w: *mut f32,
        d_n_active: *mut i32, b: i32,
    );
    pub fn q4_z3_moe_grouped_gate_up_silu_dactive(
        dev: i32, packed: *const u8, exp_offsets_b: *const u64, exp_tiers: *const u8,
        cb_u8: *const u8, cb_scale: f32, x_rot: *const f32, exp_slots: *const i32,
        exp_offsets: *const i32, pair_tok: *const i32, h_mid: *mut f32,
        d_n_active: *const i32, max_active: i32, inter: i32, d: i32,
    );
    pub fn q4_z3_moe_grouped_down_reduce_dactive(
        dev: i32, packed: *const u8, exp_offsets_b: *const u64, exp_tiers: *const u8,
        cb_u8: *const u8, cb_scale: f32, h_rot: *const f32, exp_slots: *const i32,
        exp_offsets: *const i32, pair_tok: *const i32, pair_w: *const f32,
        block_out: *mut f32, d_n_active: *const i32, max_active: i32, b: i32, d: i32, inter: i32, zero_first: i32,
    );
    pub fn q4_tree_conv1d_silu_ro(
        dev: i32, x_in: *const f32, conv_state: *const f32, weight: *const u16,
        d_parent: *const i32, out: *mut f32, b: i32, c: i32, state_len: i32, dilation: i32,
    );
    pub fn q4_tree_deltanet_ro(
        dev: i32, qkv_conv: *const f32, a_in: *const f32, b_in: *const f32,
        a_log: *const u16, dt_bias: *const u16, s_init: *const f32,
        tree_s_buf: *mut f32, d_dfs_ops: *const i32, out: *mut f32,
        b: i32, num_k_heads: i32, num_v_heads: i32, dk: i32, dv: i32,
    );
    pub fn q4_tree_qkv_norm_rope_dpos(
        dev: i32, q_raw: *const f32, k_raw: *const f32, q_nw: *const u16, k_nw: *const u16,
        q_out: *mut f32, gate_out: *mut f32, k_out: *mut f32,
        b: i32, num_q_heads: i32, num_kv_heads: i32, head_dim: i32, rotary_dim: i32,
        d_pos: *const i64, d_depth: *const i32, rope_theta: f32,
    );
    pub fn q4_int8_gqa_tree_dpos(
        dev: i32, q: *const f32, gate: *const f32, kv_q: *const i8, kv_s: *const u16,
        out: *mut f32, b: i32, d_pos: *const i64, d_anc_mask: *const u32, scale: f32,
    );
    pub fn q4_gather_rows_f32(dev: i32, src: *const f32, dst: *mut f32, path: *const i32, l: i32, cols: i32);
    pub fn q4_compact_tree_kv_dpos(
        dev: i32, kv_q_ring: *mut i8, kv_s_ring: *mut u16, k_idx_ring: *mut f32,
        tmp_q: *const i8, tmp_s: *const u16, tmp_kidx: *const f32,
        d_pos: *const i64, path: *const i32, l: i32, ring_cap: i32,
    );
    pub fn q4_topk4_remap_f32_gpu(
        dev: i32, x: *const f32, hot_ids: *const i32, out_ids: *mut i32, out_vals: *mut f32, n: i32,
    );
}

/// Owned CUDA Graph Executable (`VkCommandBuffer` equivalent: replays 100s–1000s of kernels in 1 launch!)
pub struct CudaGraphExec {
    pub dev: i32,
    pub ptr: *mut c_void,
}

impl CudaGraphExec {
    #[inline]
    pub fn launch(&self) {
        unsafe {
            let err = q4_graph_launch(self.dev, self.ptr);
            debug_assert_eq!(err, 0, "q4_graph_launch failed with {}", err);
        }
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { q4_graph_destroy(self.ptr); }
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Owned GPU memory buffer with RAII drop on the exact CUDA device.
pub struct GpuBuf {
    pub dev: i32,
    pub ptr: *mut c_void,
    pub bytes: usize,
}

impl GpuBuf {
    pub fn alloc(dev: i32, bytes: usize) -> Self {
        let ptr = unsafe { q4_malloc(dev, bytes.max(4)) };
        assert!(!ptr.is_null(), "CUDA OOM allocating {} bytes on dev {}", bytes, dev);
        Self { dev, ptr, bytes }
    }

    pub fn alloc_zeroed(dev: i32, bytes: usize) -> Self {
        let b = Self::alloc(dev, bytes);
        unsafe { q4_memset_zero(dev, b.ptr, bytes.max(4)); }
        b
    }

    pub fn from_bytes(dev: i32, data: &[u8]) -> Self {
        let b = Self::alloc(dev, data.len());
        unsafe { q4_h2d(dev, b.ptr, data.as_ptr() as *const c_void, data.len()); }
        b
    }

    pub fn upload_slice<T>(&self, data: &[T]) {
        let nbytes = std::mem::size_of_val(data);
        assert!(nbytes <= self.bytes);
        unsafe { q4_h2d(self.dev, self.ptr, data.as_ptr() as *const c_void, nbytes); }
    }

    pub fn upload_slice_async<T>(&self, data: &[T]) {
        let nbytes = std::mem::size_of_val(data);
        assert!(nbytes <= self.bytes);
        unsafe { q4_h2d_exec_async(self.dev, self.ptr, data.as_ptr() as *const c_void, nbytes); }
    }

    pub fn download_slice<T>(&self, dst: &mut [T]) {
        let nbytes = std::mem::size_of_val(dst);
        assert!(nbytes <= self.bytes);
        unsafe { q4_d2h(self.dev, dst.as_mut_ptr() as *mut c_void, self.ptr, nbytes); }
    }

    pub fn as_f32(&self) -> *const f32 { self.ptr as *const f32 }
    pub fn as_f32_mut(&self) -> *mut f32 { self.ptr as *mut f32 }
    pub fn as_i8(&self) -> *const i8 { self.ptr as *const i8 }
    pub fn as_i8_mut(&self) -> *mut i8 { self.ptr as *mut i8 }
    pub fn as_u8(&self) -> *const u8 { self.ptr as *const u8 }
    pub fn as_u16(&self) -> *const u16 { self.ptr as *const u16 }
    pub fn as_u16_mut(&self) -> *mut u16 { self.ptr as *mut u16 }
    pub fn as_i32(&self) -> *const i32 { self.ptr as *const i32 }
    pub fn as_i32_mut(&self) -> *mut i32 { self.ptr as *mut i32 }
    pub fn as_u32(&self) -> *const u32 { self.ptr as *const u32 }
    pub fn as_u32_mut(&self) -> *mut u32 { self.ptr as *mut u32 }
    pub fn as_i64(&self) -> *const i64 { self.ptr as *const i64 }
    pub fn as_i64_mut(&self) -> *mut i64 { self.ptr as *mut i64 }
    pub fn as_u64(&self) -> *const u64 { self.ptr as *const u64 }
}

impl Drop for GpuBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { q4_free(self.dev, self.ptr); }
            self.ptr = std::ptr::null_mut();
        }
    }
}
