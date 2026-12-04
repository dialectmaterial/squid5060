// TigerStyle Inference Engine: single-arena runtime VRAM, 48-visit Blackwell forward pass,
// CUDA Graphs (B=1 decode, speculative B=2..8, prefill B=8), aux_stream DSpark overlap,
// zero-allocation streaming token generation, and long-context benchmark.

const std = @import("std");
const constants = @import("constants.zig");
const cuda = @import("cuda.zig");
const expert_cache_mod = @import("expert_cache.zig");
const tiger = @import("tiger.zig");
const vision_mod = @import("vision.zig");
const vram_arena = @import("vram_arena.zig");
const weights_mod = @import("weights.zig");

pub const TokenCallbackFn = *const fn (context: *anyopaque, token_id: i32) bool;

pub const CpuMoeMode = enum(u8) {
    auto = 0,
    on = 1,
    off = 2,
};

pub const SampleParams = struct {
    temperature: f32 = 0.0,
    top_p: f32 = 0.95,
    top_k: i32 = 0,
    seed: u64 = 0,
    loopcd_omega: f32 = 0.0,
    loopcd_ref: i32 = 1,
};

pub const GenerateStats = struct {
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    generated_tokens: u32 = 0,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    vision_ms: f64 = 0.0,
    images_encoded: u32 = 0,
    image_tokens: u32 = 0,
    spec_steps: u32 = 0,
    lookup_steps: u32 = 0,
    total_drafts: u32 = 0,
    total_accepted: u32 = 0,
    last_token_id: i32 = -1,
};

/// Zero-malloc O(1) n-gram prompt-lookup drafter (inspired by Atomic Engine's hybrid lookup + DSpark fallback).
/// Keeps a recent 8,192-token ring and a 16,384-slot two-entry hash index (~320 KiB host RAM, 0 VRAM).
/// On a >=16-token exact suffix match, proposes the next 7 tokens directly to the B=8 verify graph,
/// bypassing the DSpark neural pass completely (~5 ns CPU lookup vs ~400 us GPU draft).
const PromptLookupIndex = struct {
    const hist_cap: usize = 65_536;
    const hist_mask: usize = hist_cap - 1;
    const table_cap: usize = 65_536;
    const table_mask: usize = table_cap - 1;
    const min_match_len: u32 = 16;

    hist: [hist_cap]i32 = @splat(0),
    count: u32 = 0,
    gen: u16 = 0,
    table_hash: [table_cap]u64 = @splat(0),
    table_pos0: [table_cap]u32 = @splat(0),
    table_pos1: [table_cap]u32 = @splat(0),
    table_gen: [table_cap]u16 = @splat(0),

    fn reset(self: *PromptLookupIndex) void {
        self.count = 0;
        self.gen +%= 1;
        if (self.gen == 0) {
            @memset(&self.table_gen, 0);
            self.gen = 1;
        }
    }

    inline fn hash4(a: i32, b: i32, c: i32, d: i32) u64 {
        var h: u64 = @as(u64, @bitCast(@as(i64, a))) *% 0x9E3779B97F4A7C15;
        h = (h ^ @as(u64, @bitCast(@as(i64, b)))) *% 0xBF58476D1CE4E5B9;
        h = (h ^ @as(u64, @bitCast(@as(i64, c)))) *% 0x94D049BB133111EB;
        h = (h ^ @as(u64, @bitCast(@as(i64, d)))) *% 0x9E3779B97F4A7C15;
        return h ^ (h >> 31);
    }

    inline fn at(self: *const PromptLookupIndex, abs_idx: u32) i32 {
        return self.hist[abs_idx & hist_mask];
    }

    fn push(self: *PromptLookupIndex, tok: i32) void {
        const idx = self.count;
        self.hist[idx & hist_mask] = tok;
        self.count = idx + 1;
        if (self.count >= 4) {
            const h = hash4(self.at(self.count - 4), self.at(self.count - 3), self.at(self.count - 2), self.at(self.count - 1));
            const slot: usize = @intCast(h & table_mask);
            if (self.table_gen[slot] == self.gen and self.table_hash[slot] == h) {
                self.table_pos1[slot] = self.table_pos0[slot];
                self.table_pos0[slot] = self.count;
            } else {
                self.table_hash[slot] = h;
                self.table_pos0[slot] = self.count;
                self.table_pos1[slot] = 0;
                self.table_gen[slot] = self.gen;
            }
        }
    }

    fn match(self: *const PromptLookupIndex, out_drafts: *[constants.mtp_draft_count_max]i32) bool {
        const n = self.count;
        if (n < min_match_len + constants.mtp_draft_count_max + 1) return false;
        const h = hash4(self.at(n - 4), self.at(n - 3), self.at(n - 2), self.at(n - 1));
        const slot: usize = @intCast(h & table_mask);
        if (self.table_gen[slot] != self.gen or self.table_hash[slot] != h) return false;

        const cand: u32 = if (self.table_pos0[slot] == n) self.table_pos1[slot] else self.table_pos0[slot];
        if (cand < min_match_len) return false;
        if (cand + constants.mtp_draft_count_max >= n) return false;
        const win_lo: u32 = if (n > hist_cap) (n - @as(u32, @intCast(hist_cap))) else 0;
        if (cand - min_match_len < win_lo) return false;

        var k: u32 = 1;
        while (k <= min_match_len) : (k += 1) {
            if (self.at(cand - k) != self.at(n - k)) return false;
        }
        var j: u32 = 0;
        while (j < constants.mtp_draft_count_max) : (j += 1) {
            const t = self.at(cand + j);
            if (t < 0) return false;
            out_drafts[j] = t;
        }
        return true;
    }
};

const prefix_checkpoint_count: usize = 8; // 0=system, 1=rolling 512/2K grid, 2=prefill_end, 3=post_decode, 4..7=turn boundaries
const turn_checkpoint_first: usize = 4;
const turn_checkpoint_count: usize = 4;
const parked_slots_max: usize = 8;
const side_shield_max_tokens: u32 = 4096;
const prefill_batch_max: u32 = 2048;
const prefill_local_attn_sub: u32 = 256;
const prefill_sub_chunks_max: u32 = prefill_batch_max / constants.mtp_block_size_max; // 256

inline fn offset_f16_ptr(base: *anyopaque, elem_offset: usize) *anyopaque {
    const bytes: [*]u8 = @ptrCast(base);
    return @ptrCast(bytes + elem_offset * 2);
}

const lazy_kv_base_cap: u32 = 32_768;
const dspark_global_kv_cap_8gb: u32 = 32_768;
const lazy_global_visits = [4]u32{ 5, 35, 41, 47 };

const LocalStateCheckpoint = struct {
    pos: u32 = 0,
    valid: bool = false,
    data: []u8 = &.{},
};

const ParkedSlot = struct {
    valid: bool = false,
    len: u32 = 0,
    prefill_len: u32 = 0,
    cap_tokens: u32 = 0,
    use_mtp: bool = false,
    loopcd_omega: f32 = 0.0,
    loopcd_ref: i32 = 1,
    last_used_tick: u64 = 0,
    tokens: []i32 = &.{},
    local_state: []u8 = &.{},
    prefill_local_state: []u8 = &.{},
    global_kv: []u8 = &.{},
};

const PrefixCache = struct {
    enabled: bool = false,
    local_state_bytes: usize = 0,
    session_tokens: []i32 = &.{},
    session_len: u32 = 0,
    session_use_mtp: bool = false,
    session_loopcd_omega: f32 = 0.0,
    session_loopcd_ref: i32 = 1,
    gpu_global_kv_valid: bool = false,
    gpu_live_at_pos: i32 = -1,
    checkpoints: [prefix_checkpoint_count]LocalStateCheckpoint = @splat(.{}),
    side_shield_buf: []u8 = &.{},
    parked_max: u32 = 4,
    parked_tick: u64 = 0,
    parked: [parked_slots_max]ParkedSlot = @splat(.{}),
};

pub const Engine = struct {
    weights: ?*weights_mod.ModelWeights = null,
    sleeping: bool = false,
    context_tokens_max: u32 = 0,
    use_graphs: bool = true,
    kv_format: constants.KVFormat = .fp8,
    local_kv_format: constants.KVFormat = .bf16,
    current_position: i32 = 0,
    schedule: [constants.visit_count]constants.VisitInfo = undefined,

    arena: vram_arena.VRAMArena = .{},
    stream: ?*anyopaque = null,
    aux_stream: ?*anyopaque = null,
    fork_event: ?*anyopaque = null,
    join_event: ?*anyopaque = null,
    done_event: ?*anyopaque = null,

    // Cached CUDA Graphs
    b1_graph_exec: ?*anyopaque = null,
    spec_graph_exec: [constants.mtp_draft_count_max + 1]?*anyopaque = @splat(null),
    draft_graph_exec: ?*anyopaque = null,
    verify_b8_graph_exec: ?*anyopaque = null,
    adaptive_graph: ?*anyopaque = null,
    adaptive_graph_threshold: f32 = -1.0,
    spec_threshold: f32 = 0.80,
    use_prompt_lookup: bool = true,
    prefill_b8_graph_exec: [2]?*anyopaque = .{ null, null },

    // Pinned host readback/upload buffers (zero-malloc decode loop)
    h_accepted: ?[*]i32 = null,
    h_num_accepted: ?*i32 = null,
    h_chosen_width: ?*i32 = null,
    h_lookup_drafts: ?[*]i32 = null,

    // Multi-checkpoint host-RAM prefix KV cache (zero extra VRAM!)
    prefix_cache: PrefixCache = .{},
    prompt_lookup: PromptLookupIndex = .{},
    expert_cache: expert_cache_mod.ExpertCache = .{},
    cpu_moe_mode: CpuMoeMode = .auto,
    cpu_moe_cfg: cuda.CCpuMoeDevState = .{},
    h_cpu_bell: ?*anyopaque = null,
    d_cpu_bell: ?*anyopaque = null,
    d_cpu_state: ?*anyopaque = null,
    cpu_moe_pool: ?*anyopaque = null,
    prefill_batch_cap: u32 = prefill_batch_max,
    prefill_tail_slots: u32 = 0,
    prefill_bound_cap: u32 = 0,
    prefill_dyn_tail: bool = true,
    prefill_aliased: bool = false,
    share_loop_kv: bool = false,
    lazy_kv_enabled: bool = false,
    active_global_cap: u32 = 0,
    base_global_k: [4]?*anyopaque = @splat(null),
    base_global_v: [4]?*anyopaque = @splat(null),
    base_global_ks: [4]?*anyopaque = @splat(null),
    base_global_vs: [4]?*anyopaque = @splat(null),
    active_images: []vision_mod.ImageSpan = &.{},
    prefill_cur_prompt_pos: u32 = std.math.maxInt(u32),
    pending_post_decode_ckpt: bool = false,
    pending_post_decode_has_images: bool = false,

    // Per-visit KV caches and sconv rings
    kv_cap: [constants.visit_count]i32 = @splat(0),
    k_cache: [constants.visit_count]?*anyopaque = @splat(null),
    v_cache: [constants.visit_count]?*anyopaque = @splat(null),
    k_scale: [constants.visit_count]?*anyopaque = @splat(null),
    v_scale: [constants.visit_count]?*anyopaque = @splat(null),
    k_ring: [constants.visit_count][*]f32 = undefined,
    v_ring: [constants.visit_count][*]f32 = undefined,
    attn_ring: [constants.visit_count][*]f32 = undefined,
    mlp_ring: [constants.visit_count][*]f32 = undefined,

    // DFlash2 drafter (replaces DSpark when set; owns its own VRAM, see cuda/kernels_dflash.cu)
    dflash_dir: []const u8 = "",
    dflash_quant: u8 = 0,
    dflash: ?*anyopaque = null,

    // DSpark KV caches and f_ring
    ds_kv_cap: [constants.mtp_layer_count]i32 = .{ 0, 0, 0 },
    ds_k_cache: [constants.mtp_layer_count]?*anyopaque = .{ null, null, null },
    ds_v_cache: [constants.mtp_layer_count]?*anyopaque = .{ null, null, null },
    ds_k_scale: [constants.mtp_layer_count]?*anyopaque = .{ null, null, null },
    ds_v_scale: [constants.mtp_layer_count]?*anyopaque = .{ null, null, null },
    ds_f_ring: ?[*]f32 = null,

    // Activation scratch arena (sized for B = mtp_block_size_max = 8)
    split_buf: [*]f32 = undefined,
    d_pos: *i32 = undefined,
    d_tokens: [*]i32 = undefined,
    d_next_tokens: [*]i32 = undefined,
    d_anchor: *i32 = undefined,
    d_drafts: [*]i32 = undefined,
    d_draft_conf: [*]f32 = undefined,
    d_chosen_width: *i32 = undefined,
    d_accepted: [*]i32 = undefined,
    d_num_acc: *i32 = undefined,

    hidden: [*]f32 = undefined,
    prelude: [*]f32 = undefined,
    partial: [*]f32 = undefined,
    blocks: [*]f32 = undefined,
    saved: [*]f32 = undefined,
    prior_last: [*]f32 = undefined,
    attn_in: [3][*]f32 = undefined,
    attn_in_h: [3]*anyopaque = undefined,

    qrgs: [*]f32 = undefined,
    k_proj: [*]f32 = undefined,
    v_proj: [*]f32 = undefined,
    attn_gated: [*]f32 = undefined,
    attn_gated_h: *anyopaque = undefined,
    o_proj: [*]f32 = undefined,
    residual: [*]f32 = undefined,
    mlp_in: [*]f32 = undefined,
    mlp_normed: [*]f32 = undefined,
    mlp_normed_h: *anyopaque = undefined,
    ctrl_msg: [*]f32 = undefined,
    ctrl_cat: [*]f32 = undefined,
    ctrl_d: [*]f32 = undefined,
    router_logits: [*]f32 = undefined,
    route_ids: [*]i32 = undefined,
    route_w: [*]f32 = undefined,
    exp_groups: *anyopaque = undefined,
    moe_act_h: *anyopaque = undefined,
    moe_down: [*]f32 = undefined,
    moe_slot_out: [*]f32 = undefined,
    taps: [*]f32 = undefined,
    ds_mix: [*]f32 = undefined,
    ds_kv: [*]f32 = undefined,
    ds_ws: [*]f32 = undefined,
    lm_blk_val: [*]f32 = undefined,
    lm_blk_idx: [*]i32 = undefined,
    lm_logits: [*]f32 = undefined,
    d_draft_probs: [*]f32 = undefined,
    d_draft_q_sel: [*]f32 = undefined,
    d_draft_is_delta: *i32 = undefined,
    d_sample_cfg: *cuda.CSampleConfig = undefined,
    d_loopcd_cfg: *cuda.CLoopCDConfig = undefined,
    loopcd_h1: [*]f32 = undefined,
    loopcd_h2: [*]f32 = undefined,
    sample_params: SampleParams = .{},

    // Fast batched prefill scratch (B <= 256, ~119 MiB total inside same VRAMArena)
    p_tokens: [*]i32 = undefined,
    p_pos_vec: [*]i32 = undefined,
    p_hidden: [*]f32 = undefined,
    p_prelude: [*]f32 = undefined,
    p_loopcd_ref: [*]f32 = undefined,
    p_partial: [*]f32 = undefined,
    p_blocks: [*]f32 = undefined,
    p_saved: [*]f32 = undefined,
    p_prior_last: [*]f32 = undefined,
    p_attn_in: [3][*]f32 = undefined,
    p_attn_in_h: [3]*anyopaque = undefined,
    p_qrgs: [*]f32 = undefined,
    p_k_proj: [*]f32 = undefined,
    p_v_proj: [*]f32 = undefined,
    p_attn_gated_h: *anyopaque = undefined,
    p_o_proj: [*]f32 = undefined,
    p_residual: [*]f32 = undefined,
    p_mlp_in: [*]f32 = undefined,
    p_mlp_normed: [*]f32 = undefined,
    p_mlp_normed_h: *anyopaque = undefined,
    p_router_logits: [*]f32 = undefined,
    p_route_ids: [*]i32 = undefined,
    p_route_w: [*]f32 = undefined,
    p_exp_offsets: [*]i32 = undefined,
    p_sorted_tok: [*]i32 = undefined,
    p_sorted_slot: [*]i32 = undefined,
    p_sorted_w: [*]f32 = undefined,
    p_moe_act_h: *anyopaque = undefined,
    p_moe_slot_out: [*]f32 = undefined,
    p_taps: [*]f32 = undefined,
    p_w_f16: *anyopaque = undefined,
    p_ctrl_msg: [*]f32 = undefined,
    p_ctrl_cat_h: *anyopaque = undefined,
    p_ctrl_d: [*]f32 = undefined,
    p_ctrl_d_h: *anyopaque = undefined,
    p_ctrl_f: [*]f32 = undefined,
    p_ctrl_g: [*]f32 = undefined,

    pub fn init(
        self: *Engine,
        weights: *weights_mod.ModelWeights,
        context_tokens_max: u32,
        use_graphs: bool,
        kv_format: constants.KVFormat,
    ) void {
        tiger.assert(context_tokens_max >= 64);
        tiger.assert(self.arena.base_ptr == null);

        self.weights = weights;
        self.sleeping = false;
        self.context_tokens_max = context_tokens_max;
        self.use_graphs = use_graphs;
        self.kv_format = kv_format;
        const force_local_bf16: bool = (tiger.getenv("SQUID_LOCAL_KV_BF16") != null);
        self.local_kv_format = if (weights.use_expert_cache and kv_format != .bf16 and !force_local_bf16) .fp8 else .bf16;
        var share_loop_kv: bool = weights.use_expert_cache and (context_tokens_max > constants.swa_window_tokens + 64);
        if (tiger.getenv("SQUID_SHARE_LOOP_KV")) |skv| {
            const s = std.mem.span(skv);
            if (std.mem.eql(u8, s, "0")) share_loop_kv = false else if (std.mem.eql(u8, s, "1")) share_loop_kv = (context_tokens_max > constants.swa_window_tokens + 64);
        }
        self.share_loop_kv = share_loop_kv;
        var lazy_kv: bool = weights.use_expert_cache and share_loop_kv and (context_tokens_max > lazy_kv_base_cap);
        if (tiger.getenv("SQUID_LAZY_KV")) |lkv| {
            const s = std.mem.span(lkv);
            if (std.mem.eql(u8, s, "0")) lazy_kv = false;
        }
        self.lazy_kv_enabled = lazy_kv;
        self.active_global_cap = if (lazy_kv) lazy_kv_base_cap else context_tokens_max;
        self.schedule = constants.build_visit_schedule();

        tiger.assert_cuda(cuda.squid_cuda_stream_create(&self.stream));
        tiger.assert_cuda(cuda.squid_cuda_stream_create(&self.aux_stream));
        tiger.assert_cuda(cuda.squid_cuda_event_create(&self.fork_event, 1));
        tiger.assert_cuda(cuda.squid_cuda_event_create(&self.join_event, 1));
        tiger.assert_cuda(cuda.squid_cuda_event_create(&self.done_event, 1));

        const b_max: u64 = constants.mtp_block_size_max;
        var h_acc_raw: ?*anyopaque = null;
        tiger.assert_cuda(cuda.squid_cuda_malloc_host_pinned(&h_acc_raw, @intCast(b_max * @sizeOf(i32)), 0));
        self.h_accepted = @ptrCast(@alignCast(h_acc_raw.?));

        var h_nacc_raw: ?*anyopaque = null;
        tiger.assert_cuda(cuda.squid_cuda_malloc_host_pinned(&h_nacc_raw, @sizeOf(i32), 0));
        self.h_num_accepted = @ptrCast(@alignCast(h_nacc_raw.?));

        var h_cw_raw: ?*anyopaque = null;
        tiger.assert_cuda(cuda.squid_cuda_malloc_host_pinned(&h_cw_raw, @sizeOf(i32), 0));
        self.h_chosen_width = @ptrCast(@alignCast(h_cw_raw.?));
        var h_ld_raw: ?*anyopaque = null;
        tiger.assert_cuda(cuda.squid_cuda_malloc_host_pinned(&h_ld_raw, constants.mtp_draft_count_max * @sizeOf(i32), 0));
        self.h_lookup_drafts = @ptrCast(@alignCast(h_ld_raw.?));

        const alias_prefill: bool = weights.use_expert_cache;
        self.prefill_aliased = alias_prefill;
        self.prefill_batch_cap = if (alias_prefill) 1024 else prefill_batch_max;

        if (self.dflash_dir.len > 0) {
            var dir_buf: [1024]u8 = @splat(0);
            tiger.assert(self.dflash_dir.len < dir_buf.len);
            @memcpy(dir_buf[0..self.dflash_dir.len], self.dflash_dir);
            const dir_z: [*:0]const u8 = @ptrCast(dir_buf[0..self.dflash_dir.len :0]);
            const env_en = tiger.getenv("SQUID_DFLASH_EMBED_NORM");
            // The draft was trained on the target's normalized input embeddings (embed_norm applied).
            const embed_norm: u8 = if (env_en != null and env_en.?[0] == '0') 0 else 1;
            const env_cb = tiger.getenv("SQUID_DFLASH_CODEBOOK_VRAM");
            const cb_vram: u8 = if (env_cb != null and env_cb.?[0] == '1') 1 else 0;
            self.dflash = cuda.squid_dflash_create(dir_z, self.dflash_quant, embed_norm, cb_vram);
            if (self.dflash == null) {
                tiger.print_stderr("[dflash2] Failed to load drafter from {s}\n", .{self.dflash_dir});
                std.process.exit(1);
            }
        }

        self.alloc_and_bind_runtime_arena();

        // Pre-initialize cuBLAS handle during startup so Chunk 0 prefill pays 0ms cold handle creation.
        cuda.squid_launch_prefill_warmup_cublas(self.stream);

        const rt_gib: f64 = @as(f64, @floatFromInt(self.arena.capacity_bytes)) / (1024.0 * 1024.0 * 1024.0);
        tiger.print_stdout(
            "[engine] Initialized max_ctx={d} (active_kv={d}, lazy_kv={d}) | kv={s} | runtime VRAM={d:.2} GiB (1 arena, {d} slices, prefill_alias={d}) | graphs={s}\n",
            .{ context_tokens_max, self.active_global_cap, @as(u8, if (self.lazy_kv_enabled) 1 else 0), kv_format.name(), rt_gib, self.arena.allocation_count, @as(u8, if (alias_prefill) 1 else 0), if (use_graphs) "on" else "off" },
        );
        self.reset();
    }

    fn alloc_and_bind_runtime_arena(self: *Engine) void {
        tiger.assert(self.arena.base_ptr == null);
        const weights = self.weights.?;
        const context_tokens_max = self.context_tokens_max;
        const init_global_cap: u32 = if (self.lazy_kv_enabled) lazy_kv_base_cap else context_tokens_max;
        const dspark_global_cap: u32 = compute_dspark_global_kv_cap(context_tokens_max, weights.use_expert_cache);
        self.active_global_cap = init_global_cap;
        const kv_format = self.kv_format;
        const alias_prefill = self.prefill_aliased;

        const expert_groups_bytes: u64 = cuda.squid_sizeof_expert_groups();
        tiger.assert(expert_groups_bytes > 0);
        const cpu_moe_state_bytes: u64 = cuda.squid_sizeof_cpu_moe_dev_state();
        tiger.assert(cpu_moe_state_bytes == @sizeOf(cuda.CCpuMoeDevState));
        const has_dspark: bool = (weights.dspark.loaded != 0);
        const has_taps: bool = has_dspark or self.dflash != null;
        const draft_vocab_size: u32 = if (has_dspark and weights.dspark.draft_vocab_size > 0)
            @intCast(weights.dspark.draft_vocab_size)
        else
            constants.vocab_unpadded_count;

        // Pass 1: compute exact aligned runtime VRAM requirement -> 1 single cudaMalloc!
        const runtime_bytes: u64 = compute_runtime_vram_bytes(
            &self.schedule,
            init_global_cap,
            dspark_global_cap,
            kv_format,
            self.local_kv_format,
            self.share_loop_kv,
            has_dspark,
            has_taps,
            draft_vocab_size,
            alias_prefill,
            expert_groups_bytes,
            cpu_moe_state_bytes,
        );
        self.arena = vram_arena.VRAMArena.init(runtime_bytes);

        // Pass 2: carve every runtime buffer from the single contiguous VRAMArena
        var vi: u32 = 0;
        while (vi < constants.visit_count) : (vi += 1) {
            const is_glob: bool = self.schedule[vi].is_global;
            const cap: u32 = visit_kv_cap(&self.schedule, vi, init_global_cap, self.share_loop_kv);
            const vfmt: constants.KVFormat = if (is_glob) kv_format else self.local_kv_format;
            self.kv_cap[vi] = @intCast(cap);
            self.alloc_kv_pair(cap, vfmt, &self.k_cache[vi], &self.v_cache[vi], &self.k_scale[vi], &self.v_scale[vi]);
            self.k_ring[vi] = self.arena.alloc_many(f32, constants.sconv_ring_slots * constants.kv_dim);
            self.v_ring[vi] = self.arena.alloc_many(f32, constants.sconv_ring_slots * constants.kv_dim);
            self.attn_ring[vi] = self.arena.alloc_many(f32, constants.sconv_ring_slots * constants.hidden_dim);
            self.mlp_ring[vi] = self.arena.alloc_many(f32, constants.sconv_ring_slots * constants.hidden_dim);
        }
        for (lazy_global_visits, 0..) |gvi, gi| {
            self.base_global_k[gi] = self.k_cache[gvi];
            self.base_global_v[gi] = self.v_cache[gvi];
            self.base_global_ks[gi] = self.k_scale[gvi];
            self.base_global_vs[gi] = self.v_scale[gvi];
        }

        if (has_dspark) {
            var ml: u32 = 0;
            while (ml < constants.mtp_layer_count) : (ml += 1) {
                const is_loc: bool = constants.is_mtp_local_layer(ml);
                const cap: u32 = if (is_loc)
                    (constants.swa_window_tokens + constants.mtp_block_size_max)
                else
                    dspark_global_cap;
                const lfmt: constants.KVFormat = if (is_loc) .bf16 else kv_format;
                self.ds_kv_cap[ml] = @intCast(cap);
                self.alloc_kv_pair(cap, lfmt, &self.ds_k_cache[ml], &self.ds_v_cache[ml], &self.ds_k_scale[ml], &self.ds_v_scale[ml]);
            }
            self.ds_f_ring = self.arena.alloc_many(f32, constants.sconv_ring_slots * constants.hidden_dim);
        }

        self.split_buf = self.arena.alloc_many(f32, constants.split_buffer_floats);

        const b_max: u64 = constants.mtp_block_size_max;
        self.d_pos = self.arena.alloc_one(i32);
        self.d_tokens = self.arena.alloc_many(i32, b_max);
        self.d_next_tokens = self.arena.alloc_many(i32, b_max);
        self.d_anchor = self.arena.alloc_one(i32);
        self.d_drafts = self.arena.alloc_many(i32, constants.mtp_draft_count_max);
        self.d_draft_conf = self.arena.alloc_many(f32, constants.mtp_draft_count_max);
        self.d_chosen_width = self.arena.alloc_one(i32);
        self.d_accepted = self.arena.alloc_many(i32, b_max);
        self.d_num_acc = self.arena.alloc_one(i32);

        self.hidden = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.prelude = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.partial = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.blocks = self.arena.alloc_many(f32, b_max * 4 * constants.hidden_dim);
        self.saved = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.prior_last = self.arena.alloc_many(f32, b_max * constants.hidden_dim);

        var s_idx: u32 = 0;
        while (s_idx < 3) : (s_idx += 1) {
            self.attn_in[s_idx] = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
            self.attn_in_h[s_idx] = self.arena.alloc_raw(b_max * constants.hidden_dim * 2);
        }

        self.qrgs = self.arena.alloc_many(f32, b_max * constants.qrgs_out_dim);
        self.k_proj = self.arena.alloc_many(f32, b_max * constants.kv_dim);
        self.v_proj = self.arena.alloc_many(f32, b_max * constants.kv_dim);
        self.attn_gated = self.arena.alloc_many(f32, b_max * constants.query_dim);
        self.attn_gated_h = self.arena.alloc_raw(b_max * constants.query_dim * 2);
        self.o_proj = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.residual = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.mlp_in = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.mlp_normed = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.mlp_normed_h = self.arena.alloc_raw(b_max * constants.hidden_dim * 2);
        self.ctrl_msg = self.arena.alloc_many(f32, 3 * b_max * constants.hidden_dim);
        self.ctrl_cat = self.arena.alloc_many(f32, 3 * b_max * 2 * constants.hidden_dim);
        self.ctrl_d = self.arena.alloc_many(f32, 3 * b_max * constants.gate_rank);
        self.router_logits = self.arena.alloc_many(f32, b_max * constants.expert_count);
        self.route_ids = self.arena.alloc_many(i32, b_max * constants.top_k_experts);
        self.route_w = self.arena.alloc_many(f32, b_max * constants.top_k_experts);
        self.exp_groups = self.arena.alloc_raw(expert_groups_bytes);
        self.moe_act_h = self.arena.alloc_raw(b_max * constants.top_k_experts * constants.intermediate_dim * 2);
        self.moe_down = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.moe_slot_out = self.arena.alloc_many(f32, b_max * constants.top_k_experts * constants.hidden_dim);
        if (has_taps) self.taps = self.arena.alloc_many(f32, 4 * b_max * constants.hidden_dim);
        if (has_dspark) {
            self.ds_mix = self.arena.alloc_many(f32, 3 * b_max * constants.hidden_dim);
            self.ds_kv = self.arena.alloc_many(f32, b_max * 2 * constants.kv_dim);
            self.ds_ws = self.arena.alloc_many(f32, constants.dspark_workspace_floats);
        }
        self.lm_blk_val = self.arena.alloc_many(f32, b_max * 1024);
        self.lm_blk_idx = self.arena.alloc_many(i32, b_max * 1024);
        self.lm_logits = self.arena.alloc_many(f32, b_max * constants.vocab_unpadded_count);
        if (has_dspark) {
            self.d_draft_probs = self.arena.alloc_many(f32, @as(u64, constants.mtp_draft_count_max) * draft_vocab_size);
        } else {
            self.d_draft_probs = self.arena.alloc_many(f32, 1);
        }
        self.d_draft_q_sel = self.arena.alloc_many(f32, constants.mtp_draft_count_max);
        self.d_draft_is_delta = self.arena.alloc_one(i32);
        self.d_sample_cfg = self.arena.alloc_one(cuda.CSampleConfig);
        self.d_loopcd_cfg = self.arena.alloc_one(cuda.CLoopCDConfig);
        self.loopcd_h1 = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.loopcd_h2 = self.arena.alloc_many(f32, b_max * constants.hidden_dim);
        self.d_cpu_state = self.arena.alloc_raw(cpu_moe_state_bytes);
        const zero_cfg: cuda.CSampleConfig = .{};
        const zero_loopcd: cuda.CLoopCDConfig = .{};
        const zero_i32: i32 = 0;
        const cpu_cfg_upload: cuda.CCpuMoeDevState = self.cpu_moe_cfg;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_sample_cfg), @ptrCast(&zero_cfg), @sizeOf(cuda.CSampleConfig), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_loopcd_cfg), @ptrCast(&zero_loopcd), @sizeOf(cuda.CLoopCDConfig), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_draft_is_delta), @ptrCast(&zero_i32), @sizeOf(i32), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.d_cpu_state.?, @ptrCast(&cpu_cfg_upload), @sizeOf(cuda.CCpuMoeDevState), self.stream));

        if (!alias_prefill) {
            const p_bytes: u64 = compute_prefill_scratch_bytes(prefill_batch_max);
            const p_base: [*]u8 = @ptrCast(self.arena.alloc_raw(p_bytes));
            self.bind_prefill_scratch_from_base(p_base, prefill_batch_max);
        }

        // Paired TigerStyle invariant: Pass 1 == Pass 2!
        self.arena.assert_exact_fill();
        // DFlash2 writes dense q rows [7, VOCAB_UNPADDED] into its own buffer.
        if (self.dflash) |d| self.d_draft_probs = cuda.squid_dflash_probs(d);
    }

    pub fn init_expert_cache(
        self: *Engine,
        weights: *weights_mod.ModelWeights,
        requested_cache_mib: u32,
        headroom_mib: u32,
        cache_file_path: []const u8,
    ) void {
        if (!weights.use_expert_cache) return;
        self.expert_cache.init(weights, requested_cache_mib, headroom_mib, cache_file_path, self.stream);
        if (self.prefill_aliased) {
            // Choose largest prefill batch size (default 1024 -> TM=128 wgemm, overridable via SQUID_PREFILL_BATCH)
            // that cleanly fits in the tail of d_cache_pool while keeping >= 64 active slots during prefill.
            var desired_pb: u32 = 1024;
            if (tiger.getenv("SQUID_PREFILL_BATCH")) |pb_env| {
                const parsed = std.fmt.parseInt(u32, std.mem.span(pb_env), 10) catch 1024;
                if (parsed == 256 or parsed == 512 or parsed == 1024 or parsed == 2048) desired_pb = parsed;
            }
            if (self.share_loop_kv and desired_pb > 1024) desired_pb = 1024;
            const slot_bytes: u64 = constants.expert_slot_bytes;
            const candidates = [_]u32{ desired_pb, 1024, 512, 256, 128, 64 };
            var chosen_pb: u32 = 0;
            var chosen_slots: u32 = 0;
            for (candidates) |cand_pb| {
                if (cand_pb > desired_pb) continue;
                const need_bytes: u64 = compute_prefill_scratch_bytes(cand_pb);
                const need_slots: u32 = @intCast((need_bytes + slot_bytes - 1) / slot_bytes);
                const min_active: u32 = if (cand_pb <= 64) 16 else 32;
                if (need_slots + min_active < self.expert_cache.num_slots) {
                    chosen_pb = cand_pb;
                    chosen_slots = need_slots;
                    break;
                }
            }
            if (chosen_pb == 0) {
                const min_slots_needed: u32 = @as(u32, @intCast((compute_prefill_scratch_bytes(64) + slot_bytes - 1) / slot_bytes)) + 17;
                tiger.print_stderr(
                    "[engine] ERROR: expert cache has only {d} slots ({d:.1} MiB), need >= {d} slots ({d:.1} MiB) for prefill tail aliasing; increase --cache-mib or free VRAM.\n",
                    .{
                        self.expert_cache.num_slots,
                        @as(f64, @floatFromInt(@as(u64, self.expert_cache.num_slots) * slot_bytes)) / (1024.0 * 1024.0),
                        min_slots_needed,
                        @as(f64, @floatFromInt(@as(u64, min_slots_needed) * slot_bytes)) / (1024.0 * 1024.0),
                    },
                );
                std.process.exit(1);
            }
            self.prefill_batch_cap = chosen_pb;
            self.prefill_tail_slots = chosen_slots;
            self.prefill_bound_cap = 0;
            if (tiger.getenv("SQUID_PREFILL_DYN_TAIL")) |ev| {
                self.prefill_dyn_tail = !(ev[0] == '0');
            }
            tiger.print_stdout(
                "[engine] Prefill-scratch tail aliasing: pb={d} borrows {d} tail slots ({d:.1} MiB) during prefill -> 0.0 MiB permanent overhead in decode!\n",
                .{ chosen_pb, chosen_slots, @as(f64, @floatFromInt(@as(u64, chosen_slots) * slot_bytes)) / (1024.0 * 1024.0) },
            );
        }
    }

    pub fn init_cpu_moe(self: *Engine, weights: *const weights_mod.ModelWeights) void {
        if (!weights.use_expert_cache or self.cpu_moe_mode == .off) return;
        if (self.cpu_moe_pool != null) return;

        const bell_bytes: usize = cuda.squid_sizeof_cpu_moe_bell();
        tiger.assert(bell_bytes > 0);
        tiger.assert_cuda(cuda.squid_cuda_malloc_host_pinned(&self.h_cpu_bell, bell_bytes, 1));
        tiger.assert(self.h_cpu_bell != null);
        @memset(@as([*]u8, @ptrCast(self.h_cpu_bell.?))[0..bell_bytes], 0);
        tiger.assert_cuda(cuda.squid_cuda_host_get_device_pointer(&self.d_cpu_bell, self.h_cpu_bell.?));
        tiger.assert(self.d_cpu_bell != null);

        var num_threads: i32 = 0; // auto (up to 12 ring-resident P/E cores)
        if (tiger.getenv("SQUID_CPU_MOE_THREADS")) |env_t| {
            num_threads = std.fmt.parseInt(i32, std.mem.span(env_t), 10) catch 0;
        }
        var split_num: u32 = 2;
        var split_round: u32 = 1;
        var split_den: u32 = 3;
        var hit_w1_q8: u32 = 24; // ~0.094 VRAM-hit weight for B=1 cost-balanced split
        var hit_wn_q8: u32 = 32; // ~0.125 VRAM-hit weight for B>=2 cost-balanced split (re-tuned for Phase 2 TC MoE)
        if (tiger.getenv("SQUID_CPU_MOE_SPLIT")) |env_s| {
            const s = std.mem.span(env_s);
            if (std.mem.eql(u8, s, "all") or std.mem.eql(u8, s, "1/1")) {
                split_num = 1;
                split_round = 0;
                split_den = 1;
                hit_w1_q8 = 0;
                hit_wn_q8 = 0;
            } else if (std.mem.eql(u8, s, "4/5")) {
                split_num = 4;
                split_round = 2;
                split_den = 5;
                hit_w1_q8 = 0;
                hit_wn_q8 = 0;
            } else if (std.mem.eql(u8, s, "3/4")) {
                split_num = 3;
                split_round = 2;
                split_den = 4;
                hit_w1_q8 = 0;
                hit_wn_q8 = 0;
            } else if (std.mem.eql(u8, s, "2/3")) {
                split_num = 2;
                split_round = 1;
                split_den = 3;
                hit_w1_q8 = 0;
                hit_wn_q8 = 0;
            } else if (std.mem.eql(u8, s, "1/2")) {
                split_num = 1;
                split_round = 1;
                split_den = 2;
                hit_w1_q8 = 0;
                hit_wn_q8 = 0;
            } else if (std.mem.eql(u8, s, "1/3")) {
                split_num = 1;
                split_round = 1;
                split_den = 3;
                hit_w1_q8 = 0;
                hit_wn_q8 = 0;
            }
        }
        if (tiger.getenv("SQUID_CPU_MOE_HIT_W1")) |env_w1| {
            hit_w1_q8 = std.fmt.parseInt(u32, std.mem.span(env_w1), 10) catch hit_w1_q8;
        }
        if (tiger.getenv("SQUID_CPU_MOE_HIT_WN")) |env_wn| {
            hit_wn_q8 = std.fmt.parseInt(u32, std.mem.span(env_wn), 10) catch hit_wn_q8;
        }
        var max_batch: u32 = 8;
        if (tiger.getenv("SQUID_CPU_MOE_MAX_B")) |env_b| {
            const parsed = std.fmt.parseInt(u32, std.mem.span(env_b), 10) catch 8;
            if (parsed >= 1 and parsed <= 8) max_batch = parsed;
        }

        self.cpu_moe_cfg = .{
            .seq = 0,
            .n_tasks = 0,
            .n_outs = 0,
            .enabled = 1,
            .split_num = split_num,
            .split_round = split_round,
            .split_den = split_den,
            .max_batch = max_batch,
            .skip_mask = 0,
            .hit_weight_b1_q8 = hit_w1_q8,
            .hit_weight_bn_q8 = hit_wn_q8,
        };
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d(self.d_cpu_state.?, @ptrCast(&self.cpu_moe_cfg), @sizeOf(cuda.CCpuMoeDevState)));

        var host_ptrs: [constants.layer_count]?[*]const u8 = @splat(null);
        for (0..constants.layer_count) |li| {
            host_ptrs[li] = weights.host_experts_h[li];
        }
        self.cpu_moe_pool = cuda.squid_cpu_moe_create(
            self.h_cpu_bell.?,
            &host_ptrs,
            &weights.host_scale_w13,
            &weights.host_scale_w2,
            num_threads,
        );
        tiger.assert(self.cpu_moe_pool != null);
        tiger.print_stdout(
            "[cpu-moe] Hybrid AVX-VNNI/FP32-NVFP4 miss executor enabled (threads={d}, split={d}/{d}, hit_w={d}/{d}, max_B={d}, bell={d:.1} KiB)\n",
            .{ num_threads, split_num, split_den, hit_w1_q8, hit_wn_q8, max_batch, @as(f64, @floatFromInt(bell_bytes)) / 1024.0 },
        );
    }

    fn bind_prefill_scratch_from_base(self: *Engine, base: [*]u8, pb_u32: u32) void {
        const pb: u64 = pb_u32;
        const a: u64 = constants.vram_alignment_bytes;
        var off: u64 = 0;

        const next_raw = struct {
            fn take(b: [*]u8, cursor: *u64, bytes: u64, align_bytes: u64) *anyopaque {
                const ptr: *anyopaque = @ptrCast(b + @as(usize, @intCast(cursor.*)));
                cursor.* += tiger.align_up_u64(bytes, align_bytes);
                return ptr;
            }
        }.take;

        self.p_tokens = @ptrCast(@alignCast(next_raw(base, &off, pb * 4, a)));
        self.p_pos_vec = @ptrCast(@alignCast(next_raw(base, &off, prefill_sub_chunks_max * 4, a)));
        self.p_hidden = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.hidden_dim * 4, a)));
        self.p_prelude = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.hidden_dim * 4, a)));
        self.p_loopcd_ref = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.hidden_dim * 4, a)));
        self.p_partial = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.hidden_dim * 4, a)));
        self.p_blocks = @ptrCast(@alignCast(next_raw(base, &off, pb * 4 * constants.hidden_dim * 4, a)));
        self.p_saved = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.hidden_dim * 4, a)));
        self.p_prior_last = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.hidden_dim * 4, a)));
        var s_idx: u32 = 0;
        while (s_idx < 3) : (s_idx += 1) {
            self.p_attn_in[s_idx] = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.hidden_dim * 4, a)));
            self.p_attn_in_h[s_idx] = next_raw(base, &off, pb * constants.hidden_dim * 2, a);
        }
        self.p_qrgs = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.qrgs_out_dim * 4, a)));
        self.p_k_proj = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.kv_dim * 4, a)));
        self.p_v_proj = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.kv_dim * 4, a)));
        self.p_attn_gated_h = next_raw(base, &off, pb * constants.query_dim * 2, a);
        self.p_o_proj = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.hidden_dim * 4, a)));
        self.p_residual = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.hidden_dim * 4, a)));
        self.p_mlp_in = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.hidden_dim * 4, a)));
        self.p_mlp_normed = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.hidden_dim * 4, a)));
        self.p_mlp_normed_h = next_raw(base, &off, pb * constants.hidden_dim * 2, a);
        self.p_router_logits = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.expert_count * 4, a)));
        self.p_route_ids = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.top_k_experts * 4, a)));
        self.p_route_w = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.top_k_experts * 4, a)));
        self.p_exp_offsets = @ptrCast(@alignCast(next_raw(base, &off, 1024 * 4, a)));
        self.p_sorted_tok = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.top_k_experts * 4, a)));
        self.p_sorted_slot = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.top_k_experts * 4, a)));
        self.p_sorted_w = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.top_k_experts * 4, a)));
        self.p_moe_act_h = next_raw(base, &off, pb * constants.top_k_experts * constants.intermediate_dim * 2, a);
        self.p_moe_slot_out = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.top_k_experts * constants.hidden_dim * 4, a)));
        self.p_taps = @ptrCast(@alignCast(next_raw(base, &off, 4 * pb * constants.hidden_dim * 4, a)));
        self.p_w_f16 = next_raw(base, &off, @as(u64, constants.qrgs_out_dim) * constants.hidden_dim * 2, a);
        self.p_ctrl_msg = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.hidden_dim * 4, a)));
        self.p_ctrl_cat_h = next_raw(base, &off, pb * 2 * constants.hidden_dim * 2, a);
        self.p_ctrl_d = @ptrCast(@alignCast(next_raw(base, &off, pb * constants.gate_rank * 4, a)));
        self.p_ctrl_d_h = next_raw(base, &off, pb * constants.gate_rank * 2, a);
        self.p_ctrl_f = self.p_qrgs;
        self.p_ctrl_g = self.p_qrgs + pb * constants.hidden_dim;

        tiger.assert(off == compute_prefill_scratch_bytes(pb_u32));
    }

    fn lazy_kv_tier_for(self: *const Engine, required_tokens: u32) u32 {
        if (required_tokens <= lazy_kv_base_cap) return lazy_kv_base_cap;
        if (required_tokens <= 65_536) return @min(self.context_tokens_max, 65_536);
        if (required_tokens <= 131_072) return @min(self.context_tokens_max, 131_072);
        return self.context_tokens_max;
    }

    /// Grow or shrink the 4 target global KV visits lazily using tail slots of `d_cache_pool`.
    /// When `preserve_tokens > 0`, never shrinks and losslessly preserves existing global KV contents!
    pub fn ensure_global_kv_cap(self: *Engine, required_tokens: u32, preserve_tokens: u32) void {
        if (!self.lazy_kv_enabled or !self.expert_cache.enabled) return;
        const clamped_req: u32 = @min(required_tokens, self.context_tokens_max);
        var target: u32 = self.lazy_kv_tier_for(clamped_req);
        if (preserve_tokens > 0 and target < self.active_global_cap) return;
        if (target == self.active_global_cap) return;

        const w = self.weights.?;
        const a: u64 = constants.vram_alignment_bytes;
        const slot_bytes: u64 = constants.expert_slot_bytes;
        const pair_bytes: u64 = constants.kv_cache_pair_vram_bytes(target, self.kv_format);
        const need_kv_slots: u32 = if (target <= lazy_kv_base_cap)
            0
        else
            @intCast((4 * pair_bytes + slot_bytes - 1) / slot_bytes);

        // Guard: ensure enough VRAM slots exist for both KV tail and minimum prefill/decode headroom.
        if (need_kv_slots + 48 >= self.expert_cache.num_slots) {
            tiger.print_stderr(
                "[kv-lazy] ERROR: cannot grow global KV to {d} ({d} slots needed, only {d} total cache slots)\n",
                .{ target, need_kv_slots, self.expert_cache.num_slots },
            );
            return;
        }

        // Release any borrowed prefill scratch before resizing the KV tail.
        if (self.prefill_aliased and self.expert_cache.prefill_reserved_tail > 0) {
            self.expert_cache.release_prefill_scratch(self.stream, false);
            self.prefill_bound_cap = 0;
        }

        // Preserve existing live target global KV across pointer rebind (host bounce avoids any overlap!).
        var saved_buf: []u8 = &.{};
        defer if (saved_buf.len > 0) tiger.free_host_slice(u8, saved_buf);
        const keep_toks: u32 = @min(preserve_tokens, self.active_global_cap);
        if (keep_toks > 0) {
            const sz = global_kv_bytes_for_tokens(self.kv_format, keep_toks);
            const per_visit: usize = 2 * sz.data + 2 * sz.scale;
            saved_buf = tiger.alloc_host_zeroed(u8, 4 * per_visit);
            var off: usize = 0;
            for (lazy_global_visits) |gvi| {
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(saved_buf[off..].ptr), self.k_cache[gvi].?, sz.data, self.stream));
                off += sz.data;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(saved_buf[off..].ptr), self.v_cache[gvi].?, sz.data, self.stream));
                off += sz.data;
                if (sz.scale > 0) {
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(saved_buf[off..].ptr), self.k_scale[gvi].?, sz.scale, self.stream));
                    off += sz.scale;
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(saved_buf[off..].ptr), self.v_scale[gvi].?, sz.scale, self.stream));
                    off += sz.scale;
                }
            }
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
        }

        const old_cap = self.active_global_cap;
        const tail_ptr_opt = self.expert_cache.set_kv_reserved_tail(need_kv_slots, w, self.stream);
        if (target <= lazy_kv_base_cap) {
            for (lazy_global_visits, 0..) |gvi, gi| {
                self.k_cache[gvi] = self.base_global_k[gi];
                self.v_cache[gvi] = self.base_global_v[gi];
                self.k_scale[gvi] = self.base_global_ks[gi];
                self.v_scale[gvi] = self.base_global_vs[gi];
                self.kv_cap[gvi] = @intCast(lazy_kv_base_cap);
            }
            target = lazy_kv_base_cap;
        } else {
            const base: [*]u8 = tail_ptr_opt.?;
            const sz_t = global_kv_bytes_for_tokens(self.kv_format, target);
            var off: u64 = 0;
            for (lazy_global_visits) |gvi| {
                self.k_cache[gvi] = @ptrCast(base + @as(usize, @intCast(off)));
                off += tiger.align_up_u64(sz_t.data, a);
                self.v_cache[gvi] = @ptrCast(base + @as(usize, @intCast(off)));
                off += tiger.align_up_u64(sz_t.data, a);
                if (sz_t.scale > 0) {
                    self.k_scale[gvi] = @ptrCast(base + @as(usize, @intCast(off)));
                    off += tiger.align_up_u64(sz_t.scale, a);
                    self.v_scale[gvi] = @ptrCast(base + @as(usize, @intCast(off)));
                    off += tiger.align_up_u64(sz_t.scale, a);
                } else {
                    self.k_scale[gvi] = null;
                    self.v_scale[gvi] = null;
                }
                self.kv_cap[gvi] = @intCast(target);
            }
            tiger.assert(off == 4 * pair_bytes);
        }
        self.active_global_cap = target;

        if (keep_toks > 0) {
            const sz = global_kv_bytes_for_tokens(self.kv_format, keep_toks);
            var off: usize = 0;
            for (lazy_global_visits) |gvi| {
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.k_cache[gvi].?, @ptrCast(saved_buf[off..].ptr), sz.data, self.stream));
                off += sz.data;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.v_cache[gvi].?, @ptrCast(saved_buf[off..].ptr), sz.data, self.stream));
                off += sz.data;
                if (sz.scale > 0) {
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.k_scale[gvi].?, @ptrCast(saved_buf[off..].ptr), sz.scale, self.stream));
                    off += sz.scale;
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.v_scale[gvi].?, @ptrCast(saved_buf[off..].ptr), sz.scale, self.stream));
                    off += sz.scale;
                }
            }
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
        }

        // Global KV pointers & kv_cap changed: invalidate cached CUDA Graphs (they lazily recapture!).
        self.destroy_graphs();
        tiger.print_stdout(
            "[kv-lazy] Global KV resized {d}K -> {d}K (kv_tail_slots={d}, active_experts={d}, preserved={d} tok)\n",
            .{ old_cap / 1024, target / 1024, need_kv_slots, self.expert_cache.usable_slots(), keep_toks },
        );
    }

    fn destroy_graphs(self: *Engine) void {
        if (self.b1_graph_exec) |g| {
            tiger.assert_cuda(cuda.squid_cuda_graph_destroy(g));
            self.b1_graph_exec = null;
        }
        for (&self.spec_graph_exec) |*g| {
            if (g.*) |exec| tiger.assert_cuda(cuda.squid_cuda_graph_destroy(exec));
            g.* = null;
        }
        if (self.draft_graph_exec) |g| {
            tiger.assert_cuda(cuda.squid_cuda_graph_destroy(g));
            self.draft_graph_exec = null;
        }
        if (self.verify_b8_graph_exec) |g| {
            tiger.assert_cuda(cuda.squid_cuda_graph_destroy(g));
            self.verify_b8_graph_exec = null;
        }
        if (self.adaptive_graph) |g| {
            tiger.assert_cuda(cuda.squid_adaptive_graph_destroy(g));
            self.adaptive_graph = null;
            self.adaptive_graph_threshold = -1.0;
        }
        for (&self.prefill_b8_graph_exec) |*g| {
            if (g.*) |exec| tiger.assert_cuda(cuda.squid_cuda_graph_destroy(exec));
            g.* = null;
        }
    }

    /// Release nearly all VRAM (~7.4 GiB -> CUDA context overhead only) while keeping host RAM mirrors
    /// and parking the active conversation so the next request wakes in < 0.5 s with zero re-prefill!
    pub fn sleep_vram(self: *Engine) void {
        if (self.sleeping) return;
        const t0 = tiger.clock_monotonic_ns();
        const w = self.weights.?;

        if (self.prefix_cache.enabled and self.prefix_cache.gpu_global_kv_valid and self.prefix_cache.session_len >= 128) {
            self.park_live_session(null);
        }
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
        if (self.cpu_moe_pool != null and self.d_cpu_state != null) {
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h(@ptrCast(&self.cpu_moe_cfg), self.d_cpu_state.?, @sizeOf(cuda.CCpuMoeDevState)));
            self.cpu_moe_cfg.n_tasks = 0;
            self.cpu_moe_cfg.n_outs = 0;
            self.cpu_moe_cfg.skip_mask = 0;
            cuda.squid_cpu_moe_nap(self.cpu_moe_pool);
        }
        self.destroy_graphs();
        self.expert_cache.sleep_vram(w, self.stream);
        self.arena.deinit();
        w.sleep_vram();
        self.prefix_cache.gpu_global_kv_valid = false;
        self.prefix_cache.gpu_live_at_pos = -1;
        for (&self.prefix_cache.checkpoints) |*ckpt| ckpt.valid = false;
        self.sleeping = true;

        var free_b: usize = 0;
        var total_b: usize = 0;
        _ = cuda.squid_cuda_mem_get_info(&free_b, &total_b);
        const used_mib: f64 = @as(f64, @floatFromInt(if (total_b > free_b) total_b - free_b else 0)) / (1024.0 * 1024.0);
        const ms: f64 = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1_000_000.0;
        tiger.print_stdout("[vram] Entered idle sleep in {d:.1}ms (GPU used={d:.0} MiB, parked_slots={d})\n", .{ ms, used_mib, self.parked_slot_count() });
    }

    /// Re-allocate VRAM arenas and H2D-restore packed weights + hottest experts from host RAM (< 0.5 s).
    pub fn wake_vram(self: *Engine) void {
        if (!self.sleeping) return;
        const t0 = tiger.clock_monotonic_ns();
        const w = self.weights.?;

        w.wake_vram();
        self.alloc_and_bind_runtime_arena();
        self.expert_cache.wake_vram(w, self.stream);
        self.reset();
        self.prefix_cache.gpu_global_kv_valid = false;
        self.prefix_cache.gpu_live_at_pos = -1;
        self.sleeping = false;

        var free_b: usize = 0;
        var total_b: usize = 0;
        _ = cuda.squid_cuda_mem_get_info(&free_b, &total_b);
        const used_mib: f64 = @as(f64, @floatFromInt(if (total_b > free_b) total_b - free_b else 0)) / (1024.0 * 1024.0);
        const ms: f64 = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1_000_000.0;
        tiger.print_stdout("[vram] Woke up in {d:.1}ms (GPU used={d:.0} MiB)\n", .{ ms, used_mib });
    }

    pub const VramStatus = struct {
        used_mib: f64,
        free_mib: f64,
        total_mib: f64,
    };

    pub fn vram_status(self: *const Engine) VramStatus {
        _ = self;
        var free_b: usize = 0;
        var total_b: usize = 0;
        _ = cuda.squid_cuda_mem_get_info(&free_b, &total_b);
        const used_b: usize = if (total_b > free_b) total_b - free_b else 0;
        const inv_mib: f64 = 1.0 / (1024.0 * 1024.0);
        return .{
            .used_mib = @as(f64, @floatFromInt(used_b)) * inv_mib,
            .free_mib = @as(f64, @floatFromInt(free_b)) * inv_mib,
            .total_mib = @as(f64, @floatFromInt(total_b)) * inv_mib,
        };
    }

    pub fn parked_slot_count(self: *const Engine) u32 {
        var n: u32 = 0;
        for (self.prefix_cache.parked) |sl| {
            if (sl.valid) n += 1;
        }
        return n;
    }

    /// On-demand image encoder (0 MiB permanent VRAM): borrows prefill tail scratch on 8 GB GPUs,
    /// runs the 23-layer BF16 Tensor Core ViT + 2x2 merge projector, and returns slots immediately.
    pub fn encode_image(self: *Engine, img_bytes: []const u8, out_embeds: []f32) ?vision_mod.EncodeResult {
        if (self.sleeping) self.wake_vram();
        const w = self.weights.?;
        var scratch_dev: ?*anyopaque = null;
        var scratch_bytes: usize = 0;
        var borrowed: bool = false;
        if (self.prefill_aliased and self.expert_cache.enabled and self.expert_cache.prefill_reserved_tail == 0 and self.prefill_tail_slots > 0) {
            scratch_dev = @ptrCast(self.expert_cache.acquire_prefill_scratch(self.prefill_tail_slots, self.stream));
            scratch_bytes = @as(usize, self.prefill_tail_slots) * constants.expert_slot_bytes;
            borrowed = true;
        }
        defer if (borrowed) {
            self.expert_cache.release_prefill_scratch_and_refill(w, self.stream, true);
            self.prefill_bound_cap = 0;
        };
        return vision_mod.encode_image_bytes(
            w.model_dir(),
            img_bytes,
            scratch_dev,
            scratch_bytes,
            vision_mod.max_image_tokens,
            out_embeds,
            self.stream,
        );
    }

    fn inject_active_images(self: *Engine, hidden_buf: [*]f32, chunk_start: u32, batch_len: u32) void {
        if (self.active_images.len == 0 or chunk_start == std.math.maxInt(u32)) return;
        const chunk_end: u32 = chunk_start + batch_len;
        for (self.active_images) |img| {
            if (!img.encoded or img.embeds.len == 0) continue;
            const img_start: u32 = img.prompt_pos;
            const img_end: u32 = img.prompt_pos + img.num_tokens;
            const ov_lo: u32 = @max(chunk_start, img_start);
            const ov_hi: u32 = @min(chunk_end, img_end);
            if (ov_lo >= ov_hi) continue;
            const cnt: u32 = ov_hi - ov_lo;
            const src_row: usize = ov_lo - img_start;
            const dst_row: usize = ov_lo - chunk_start;
            const dst_ptr: [*]f32 = hidden_buf + dst_row * constants.hidden_dim;
            const src_ptr: [*]const f32 = img.embeds.ptr + src_row * constants.hidden_dim;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(
                @ptrCast(dst_ptr),
                @ptrCast(src_ptr),
                @as(usize, cnt) * constants.hidden_dim * @sizeOf(f32),
                self.stream,
            ));
        }
    }

    pub fn save_post_decode_checkpoint(self: *Engine) void {
        if (!self.pending_post_decode_ckpt) return;
        const had_imgs = self.pending_post_decode_has_images;
        self.pending_post_decode_ckpt = false;
        self.pending_post_decode_has_images = false;
        if (self.prefix_cache.enabled and (self.prefix_cache.session_len >= 128 or had_imgs)) {
            self.save_local_state_checkpoint(3, self.prefix_cache.session_len);
        }
    }

    pub fn deinit(self: *Engine) void {
        self.destroy_graphs();
        if (self.dflash) |d| {
            cuda.squid_dflash_destroy(d);
            self.dflash = null;
        }
        if (self.cpu_moe_pool) |p| {
            cuda.squid_cpu_moe_destroy(p);
            self.cpu_moe_pool = null;
        }
        if (self.h_cpu_bell) |p| {
            tiger.assert_cuda(cuda.squid_cuda_free_host(p));
            self.h_cpu_bell = null;
            self.d_cpu_bell = null;
        }
        if (self.h_accepted) |p| tiger.assert_cuda(cuda.squid_cuda_free_host(@ptrCast(p)));
        if (self.h_num_accepted) |p| tiger.assert_cuda(cuda.squid_cuda_free_host(@ptrCast(p)));
        if (self.h_chosen_width) |p| tiger.assert_cuda(cuda.squid_cuda_free_host(@ptrCast(p)));
        if (self.h_lookup_drafts) |p| tiger.assert_cuda(cuda.squid_cuda_free_host(@ptrCast(p)));
        self.expert_cache.deinit();
        self.deinit_prefix_cache();
        self.arena.deinit();
        if (self.done_event) |e| tiger.assert_cuda(cuda.squid_cuda_event_destroy(e));
        if (self.fork_event) |e| tiger.assert_cuda(cuda.squid_cuda_event_destroy(e));
        if (self.join_event) |e| tiger.assert_cuda(cuda.squid_cuda_event_destroy(e));
        if (self.aux_stream) |s| tiger.assert_cuda(cuda.squid_cuda_stream_destroy(s));
        if (self.stream) |s| tiger.assert_cuda(cuda.squid_cuda_stream_destroy(s));
        self.* = .{};
    }

    pub fn reset(self: *Engine) void {
        tiger.assert(self.stream != null);
        self.expert_cache.flush_async(self.stream);
        self.current_position = 0;
        tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.d_pos), 0, @sizeOf(i32), self.stream));
        var vi: u32 = 0;
        while (vi < constants.visit_count) : (vi += 1) {
            tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.k_ring[vi]), 0, constants.sconv_ring_slots * constants.kv_dim * 4, self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.v_ring[vi]), 0, constants.sconv_ring_slots * constants.kv_dim * 4, self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.attn_ring[vi]), 0, constants.sconv_ring_slots * constants.hidden_dim * 4, self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(self.mlp_ring[vi]), 0, constants.sconv_ring_slots * constants.hidden_dim * 4, self.stream));
        }
        if (self.ds_f_ring) |fr| {
            tiger.assert_cuda(cuda.squid_cuda_memset_async(@ptrCast(fr), 0, constants.sconv_ring_slots * constants.hidden_dim * 4, self.stream));
        }
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
    }

    /// Allocate static host-RAM prefix KV cache (zero extra VRAM, zero malloc per request).
    /// Stores 4 local-state+ring checkpoints + side-request shield + up to `slot_keep` LRU parked sessions.
    pub fn enable_prefix_cache(self: *Engine) void {
        self.enable_prefix_cache_with_slots(4);
    }

    pub fn enable_prefix_cache_with_slots(self: *Engine, slot_keep_in: u32) void {
        tiger.assert(self.weights != null);
        const clamped_slots: u32 = @min(slot_keep_in, @as(u32, @intCast(parked_slots_max)));
        if (self.prefix_cache.enabled) {
            self.prefix_cache.parked_max = clamped_slots;
            return;
        }

        const local_bytes: usize = self.compute_local_state_bytes();
        const shield_bytes: usize = self.compute_global_kv_prefix_bytes(side_shield_max_tokens);
        tiger.assert(local_bytes > 0 and shield_bytes > 0);

        self.prefix_cache.local_state_bytes = local_bytes;
        self.prefix_cache.session_tokens = tiger.alloc_host_zeroed(i32, self.context_tokens_max);
        for (&self.prefix_cache.checkpoints) |*ckpt| {
            ckpt.data = tiger.alloc_host_zeroed(u8, local_bytes);
            ckpt.pos = 0;
            ckpt.valid = false;
        }
        self.prefix_cache.side_shield_buf = tiger.alloc_host_zeroed(u8, shield_bytes);
        self.prefix_cache.session_len = 0;
        self.prefix_cache.gpu_global_kv_valid = false;
        self.prefix_cache.gpu_live_at_pos = -1;
        self.prefix_cache.parked_max = clamped_slots;
        self.prefix_cache.parked_tick = 0;
        self.prefix_cache.enabled = true;

        const host_mib: f64 = @as(f64, @floatFromInt(local_bytes * prefix_checkpoint_count + shield_bytes + self.context_tokens_max * 4)) / (1024.0 * 1024.0);
        tiger.print_stdout(
            "[cache] Prefix KV cache enabled ({d} checkpoints + {d}-tok shield + {d} host-RAM parked slots, base RAM={d:.1} MiB, extra VRAM=0.0 MiB)\n",
            .{ prefix_checkpoint_count, side_shield_max_tokens, clamped_slots, host_mib },
        );
    }

    fn deinit_prefix_cache(self: *Engine) void {
        if (!self.prefix_cache.enabled) return;
        if (self.prefix_cache.session_tokens.len > 0) tiger.free_host_slice(i32, self.prefix_cache.session_tokens);
        for (&self.prefix_cache.checkpoints) |*ckpt| {
            if (ckpt.data.len > 0) tiger.free_host_slice(u8, ckpt.data);
        }
        if (self.prefix_cache.side_shield_buf.len > 0) tiger.free_host_slice(u8, self.prefix_cache.side_shield_buf);
        for (&self.prefix_cache.parked) |*sl| {
            if (sl.tokens.len > 0) tiger.free_host_slice(i32, sl.tokens);
            if (sl.local_state.len > 0) tiger.free_host_slice(u8, sl.local_state);
            if (sl.prefill_local_state.len > 0) tiger.free_host_slice(u8, sl.prefill_local_state);
            if (sl.global_kv.len > 0) tiger.free_host_slice(u8, sl.global_kv);
        }
        self.prefix_cache = .{};
    }

    fn compute_local_state_bytes(self: *const Engine) usize {
        var total: usize = 0;
        var vi: u32 = 0;
        while (vi < constants.visit_count) : (vi += 1) {
            const is_shared_tail = self.share_loop_kv and is_shared_loop_global_visit(vi);
            if (!self.schedule[vi].is_global or is_shared_tail) {
                const vfmt = if (is_shared_tail) self.kv_format else self.local_kv_format;
                const sz = global_kv_bytes_for_tokens(vfmt, @intCast(self.kv_cap[vi]));
                total += 2 * sz.data + 2 * sz.scale;
            }
            total += 2 * constants.sconv_ring_slots * constants.kv_dim * 4;
            total += 2 * constants.sconv_ring_slots * constants.hidden_dim * 4;
        }
        if (self.ds_f_ring != null) {
            var ml: u32 = 0;
            while (ml < constants.mtp_layer_count) : (ml += 1) {
                if (constants.is_mtp_local_layer(ml)) {
                    total += 2 * @as(usize, @intCast(self.ds_kv_cap[ml])) * constants.kv_dim * 2;
                }
            }
            total += constants.sconv_ring_slots * constants.hidden_dim * 4;
        }
        if (self.dflash) |d| total += cuda.squid_dflash_ring_bytes(d);
        return total;
    }

    fn global_kv_bytes_for_tokens(kv_format: constants.KVFormat, token_count: u32) struct { data: usize, scale: usize } {
        const tc: usize = token_count;
        return switch (kv_format) {
            .bf16 => .{ .data = tc * constants.kv_dim * 2, .scale = 0 },
            .fp8 => .{ .data = tc * constants.kv_dim, .scale = tc * constants.kv_head_count * 2 },
            .q4 => .{ .data = tc * (constants.kv_dim / 2), .scale = tc * constants.kv_q4_scales_per_token * 2 },
        };
    }

    fn compute_global_kv_prefix_bytes(self: *const Engine, token_count: u32) usize {
        const sz = global_kv_bytes_for_tokens(self.kv_format, token_count);
        var total: usize = 0;
        var vi: u32 = 0;
        while (vi < constants.visit_count) : (vi += 1) {
            if (self.schedule[vi].is_global and !(self.share_loop_kv and is_shared_loop_global_visit(vi))) {
                total += 2 * sz.data + 2 * sz.scale;
            }
        }
        if (self.ds_f_ring != null) {
            const ds_tokens: u32 = @min(token_count, @as(u32, @intCast(self.ds_kv_cap[1])));
            const dsz = global_kv_bytes_for_tokens(self.kv_format, ds_tokens);
            total += 2 * dsz.data + 2 * dsz.scale; // DSpark layer 1 (global)
        }
        return total;
    }

    fn save_local_state_buf(self: *Engine, dst: []u8) void {
        tiger.assert(dst.len == self.prefix_cache.local_state_bytes);
        var off: usize = 0;

        var vi: u32 = 0;
        while (vi < constants.visit_count) : (vi += 1) {
            const is_shared_tail = self.share_loop_kv and is_shared_loop_global_visit(vi);
            if (!self.schedule[vi].is_global or is_shared_tail) {
                const vfmt = if (is_shared_tail) self.kv_format else self.local_kv_format;
                const sz = global_kv_bytes_for_tokens(vfmt, @intCast(self.kv_cap[vi]));
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), self.k_cache[vi].?, sz.data, self.stream));
                off += sz.data;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), self.v_cache[vi].?, sz.data, self.stream));
                off += sz.data;
                if (sz.scale > 0) {
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), self.k_scale[vi].?, sz.scale, self.stream));
                    off += sz.scale;
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), self.v_scale[vi].?, sz.scale, self.stream));
                    off += sz.scale;
                }
            }
            const kv_ring_bytes: usize = constants.sconv_ring_slots * constants.kv_dim * 4;
            const h_ring_bytes: usize = constants.sconv_ring_slots * constants.hidden_dim * 4;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), @ptrCast(self.k_ring[vi]), kv_ring_bytes, self.stream));
            off += kv_ring_bytes;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), @ptrCast(self.v_ring[vi]), kv_ring_bytes, self.stream));
            off += kv_ring_bytes;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), @ptrCast(self.attn_ring[vi]), h_ring_bytes, self.stream));
            off += h_ring_bytes;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), @ptrCast(self.mlp_ring[vi]), h_ring_bytes, self.stream));
            off += h_ring_bytes;
        }
        if (self.ds_f_ring) |fr| {
            var ml: u32 = 0;
            while (ml < constants.mtp_layer_count) : (ml += 1) {
                if (constants.is_mtp_local_layer(ml)) {
                    const kv_bytes: usize = @as(usize, @intCast(self.ds_kv_cap[ml])) * constants.kv_dim * 2;
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), self.ds_k_cache[ml].?, kv_bytes, self.stream));
                    off += kv_bytes;
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), self.ds_v_cache[ml].?, kv_bytes, self.stream));
                    off += kv_bytes;
                }
            }
            const fr_bytes: usize = constants.sconv_ring_slots * constants.hidden_dim * 4;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), @ptrCast(fr), fr_bytes, self.stream));
            off += fr_bytes;
        }
        if (self.dflash) |d| {
            const rb = cuda.squid_dflash_ring_bytes(d);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(dst[off..].ptr), cuda.squid_dflash_ring(d), rb, self.stream));
            off += rb;
        }
        tiger.assert(off == self.prefix_cache.local_state_bytes);
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
    }

    fn restore_local_state_buf(self: *Engine, src: []const u8) void {
        tiger.assert(src.len == self.prefix_cache.local_state_bytes);
        var off: usize = 0;

        var vi: u32 = 0;
        while (vi < constants.visit_count) : (vi += 1) {
            const is_shared_tail = self.share_loop_kv and is_shared_loop_global_visit(vi);
            if (!self.schedule[vi].is_global or is_shared_tail) {
                const vfmt = if (is_shared_tail) self.kv_format else self.local_kv_format;
                const sz = global_kv_bytes_for_tokens(vfmt, @intCast(self.kv_cap[vi]));
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.k_cache[vi].?, @ptrCast(src[off..].ptr), sz.data, self.stream));
                off += sz.data;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.v_cache[vi].?, @ptrCast(src[off..].ptr), sz.data, self.stream));
                off += sz.data;
                if (sz.scale > 0) {
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.k_scale[vi].?, @ptrCast(src[off..].ptr), sz.scale, self.stream));
                    off += sz.scale;
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.v_scale[vi].?, @ptrCast(src[off..].ptr), sz.scale, self.stream));
                    off += sz.scale;
                }
            }
            const kv_ring_bytes: usize = constants.sconv_ring_slots * constants.kv_dim * 4;
            const h_ring_bytes: usize = constants.sconv_ring_slots * constants.hidden_dim * 4;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.k_ring[vi]), @ptrCast(src[off..].ptr), kv_ring_bytes, self.stream));
            off += kv_ring_bytes;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.v_ring[vi]), @ptrCast(src[off..].ptr), kv_ring_bytes, self.stream));
            off += kv_ring_bytes;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.attn_ring[vi]), @ptrCast(src[off..].ptr), h_ring_bytes, self.stream));
            off += h_ring_bytes;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.mlp_ring[vi]), @ptrCast(src[off..].ptr), h_ring_bytes, self.stream));
            off += h_ring_bytes;
        }
        if (self.ds_f_ring) |fr| {
            var ml: u32 = 0;
            while (ml < constants.mtp_layer_count) : (ml += 1) {
                if (constants.is_mtp_local_layer(ml)) {
                    const kv_bytes: usize = @as(usize, @intCast(self.ds_kv_cap[ml])) * constants.kv_dim * 2;
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.ds_k_cache[ml].?, @ptrCast(src[off..].ptr), kv_bytes, self.stream));
                    off += kv_bytes;
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.ds_v_cache[ml].?, @ptrCast(src[off..].ptr), kv_bytes, self.stream));
                    off += kv_bytes;
                }
            }
            const fr_bytes: usize = constants.sconv_ring_slots * constants.hidden_dim * 4;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(fr), @ptrCast(src[off..].ptr), fr_bytes, self.stream));
            off += fr_bytes;
        }
        if (self.dflash) |d| {
            const rb = cuda.squid_dflash_ring_bytes(d);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(cuda.squid_dflash_ring(d), @ptrCast(src[off..].ptr), rb, self.stream));
            off += rb;
        }
        tiger.assert(off == self.prefix_cache.local_state_bytes);
    }

    fn save_local_state_checkpoint(self: *Engine, slot_idx: usize, pos: u32) void {
        tiger.assert(self.prefix_cache.enabled and slot_idx < prefix_checkpoint_count);
        const ckpt = &self.prefix_cache.checkpoints[slot_idx];
        self.save_local_state_buf(ckpt.data);
        ckpt.pos = pos;
        ckpt.valid = true;
    }

    fn restore_local_state_checkpoint(self: *Engine, slot_idx: usize) void {
        tiger.assert(self.prefix_cache.enabled and slot_idx < prefix_checkpoint_count);
        const ckpt = &self.prefix_cache.checkpoints[slot_idx];
        tiger.assert(ckpt.valid);
        self.restore_local_state_buf(ckpt.data);
    }

    fn copy_global_kv_buf(self: *Engine, buf: []u8, saved_tokens: u32, copy_tokens: u32, save_d2h: bool) void {
        tiger.assert(self.prefix_cache.enabled and copy_tokens > 0 and copy_tokens <= saved_tokens and saved_tokens <= self.context_tokens_max);
        const saved_sz = global_kv_bytes_for_tokens(self.kv_format, saved_tokens);
        const copy_sz = global_kv_bytes_for_tokens(self.kv_format, copy_tokens);
        var off: usize = 0;

        var vi: u32 = 0;
        while (vi < constants.visit_count) : (vi += 1) {
            if (!self.schedule[vi].is_global or (self.share_loop_kv and is_shared_loop_global_visit(vi))) continue;
            if (save_d2h) {
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(buf[off..].ptr), self.k_cache[vi].?, copy_sz.data, self.stream));
                off += saved_sz.data;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(buf[off..].ptr), self.v_cache[vi].?, copy_sz.data, self.stream));
                off += saved_sz.data;
                if (saved_sz.scale > 0) {
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(buf[off..].ptr), self.k_scale[vi].?, copy_sz.scale, self.stream));
                    off += saved_sz.scale;
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(buf[off..].ptr), self.v_scale[vi].?, copy_sz.scale, self.stream));
                    off += saved_sz.scale;
                }
            } else {
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.k_cache[vi].?, @ptrCast(buf[off..].ptr), copy_sz.data, self.stream));
                off += saved_sz.data;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.v_cache[vi].?, @ptrCast(buf[off..].ptr), copy_sz.data, self.stream));
                off += saved_sz.data;
                if (saved_sz.scale > 0) {
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.k_scale[vi].?, @ptrCast(buf[off..].ptr), copy_sz.scale, self.stream));
                    off += saved_sz.scale;
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.v_scale[vi].?, @ptrCast(buf[off..].ptr), copy_sz.scale, self.stream));
                    off += saved_sz.scale;
                }
            }
        }
        if (self.ds_f_ring != null) {
            const ds_cap: u32 = @intCast(self.ds_kv_cap[1]);
            const saved_ds_tokens: u32 = @min(saved_tokens, ds_cap);
            const copy_ds_tokens: u32 = @min(copy_tokens, ds_cap);
            const saved_dsz = global_kv_bytes_for_tokens(self.kv_format, saved_ds_tokens);
            const copy_dsz = global_kv_bytes_for_tokens(self.kv_format, copy_ds_tokens);
            if (save_d2h) {
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(buf[off..].ptr), self.ds_k_cache[1].?, copy_dsz.data, self.stream));
                off += saved_dsz.data;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(buf[off..].ptr), self.ds_v_cache[1].?, copy_dsz.data, self.stream));
                off += saved_dsz.data;
                if (saved_dsz.scale > 0) {
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(buf[off..].ptr), self.ds_k_scale[1].?, copy_dsz.scale, self.stream));
                    off += saved_dsz.scale;
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(buf[off..].ptr), self.ds_v_scale[1].?, copy_dsz.scale, self.stream));
                    off += saved_dsz.scale;
                }
            } else {
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.ds_k_cache[1].?, @ptrCast(buf[off..].ptr), copy_dsz.data, self.stream));
                off += saved_dsz.data;
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.ds_v_cache[1].?, @ptrCast(buf[off..].ptr), copy_dsz.data, self.stream));
                off += saved_dsz.data;
                if (saved_dsz.scale > 0) {
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.ds_k_scale[1].?, @ptrCast(buf[off..].ptr), copy_dsz.scale, self.stream));
                    off += saved_dsz.scale;
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(self.ds_v_scale[1].?, @ptrCast(buf[off..].ptr), copy_dsz.scale, self.stream));
                    off += saved_dsz.scale;
                }
            }
        }
        tiger.assert(off <= buf.len);
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
    }

    fn copy_global_kv_shield(self: *Engine, token_count: u32, save_d2h: bool) void {
        tiger.assert(token_count <= side_shield_max_tokens);
        self.copy_global_kv_buf(self.prefix_cache.side_shield_buf, token_count, token_count, save_d2h);
    }

    /// Snapshot the current live conversation (tokens + local state + optional prefill_end local state + full global KV)
    /// into an LRU host-RAM parked slot so switching back later or waking from idle-sleep restores in ~15-50 ms!
    fn park_live_session(self: *Engine, protect_slot: ?usize) void {
        const pc = &self.prefix_cache;
        if (!pc.enabled or pc.parked_max == 0 or !pc.gpu_global_kv_valid or pc.session_len < 128) return;

        const max_slots: usize = @min(@as(usize, pc.parked_max), parked_slots_max);
        var park_len: u32 = 0;
        var ckpt_src_idx: ?usize = null;
        if (pc.gpu_live_at_pos > 0 and @as(u32, @intCast(pc.gpu_live_at_pos)) <= pc.session_len) {
            park_len = @intCast(pc.gpu_live_at_pos);
        } else {
            // After a shielded side request, global KV is still live while local state lives in checkpoints[2..3].
            for (pc.checkpoints, 0..) |ckpt, ci| {
                if (ckpt.valid and ckpt.pos >= 128 and ckpt.pos <= pc.session_len and ckpt.pos > park_len) {
                    park_len = ckpt.pos;
                    ckpt_src_idx = ci;
                }
            }
        }
        if (park_len < 128) return;

        // Deduplicate: if an existing slot is an ancestor/continuation of the same conversation, update it in place.
        var dst_idx: ?usize = null;
        var si: usize = 0;
        while (si < max_slots) : (si += 1) {
            if (protect_slot != null and protect_slot.? == si) continue;
            const sl = &pc.parked[si];
            if (!sl.valid) continue;
            const cmp_len: u32 = @min(sl.len, park_len);
            var common: u32 = 0;
            while (common < cmp_len and sl.tokens[common] == pc.session_tokens[common]) : (common += 1) {}
            if (common >= 128 and (common == sl.len or common * 4 >= cmp_len * 3)) {
                dst_idx = si;
                break;
            }
        }
        if (dst_idx == null) {
            // Pick first empty slot, else LRU slot (excluding protect_slot).
            var best_tick: u64 = std.math.maxInt(u64);
            si = 0;
            while (si < max_slots) : (si += 1) {
                if (protect_slot != null and protect_slot.? == si) continue;
                if (!pc.parked[si].valid) {
                    dst_idx = si;
                    break;
                }
                if (pc.parked[si].last_used_tick < best_tick) {
                    best_tick = pc.parked[si].last_used_tick;
                    dst_idx = si;
                }
            }
        }
        const slot_i = dst_idx orelse return;
        const sl = &pc.parked[slot_i];
        const t0 = tiger.clock_monotonic_ns();

        if (sl.local_state.len != pc.local_state_bytes) {
            if (sl.local_state.len > 0) tiger.free_host_slice(u8, sl.local_state);
            sl.local_state = tiger.alloc_host_zeroed(u8, pc.local_state_bytes);
        }
        const aligned: u32 = @intCast(@min(@as(u64, self.context_tokens_max), tiger.align_up_u64(park_len, 2048)));
        const should_shrink: bool = (sl.cap_tokens > 32_768 and aligned * 2 < sl.cap_tokens);
        if (sl.cap_tokens < park_len or should_shrink) {
            if (sl.tokens.len > 0) tiger.free_host_slice(i32, sl.tokens);
            if (sl.global_kv.len > 0) tiger.free_host_slice(u8, sl.global_kv);
            sl.tokens = tiger.alloc_host_zeroed(i32, aligned);
            sl.global_kv = tiger.alloc_host_zeroed(u8, self.compute_global_kv_prefix_bytes(aligned));
            sl.cap_tokens = aligned;
        }

        @memcpy(sl.tokens[0..park_len], pc.session_tokens[0..park_len]);
        if (ckpt_src_idx) |ci| {
            @memcpy(sl.local_state, pc.checkpoints[ci].data);
        } else if (pc.checkpoints[3].valid and pc.checkpoints[3].pos == park_len) {
            @memcpy(sl.local_state, pc.checkpoints[3].data);
        } else {
            self.save_local_state_buf(sl.local_state);
        }

        // Also preserve prefill_end checkpoint (slot 2) so thinking-stripped multi-turn continuations hit 100%!
        if (pc.checkpoints[2].valid and pc.checkpoints[2].pos >= 128 and pc.checkpoints[2].pos < park_len) {
            if (sl.prefill_local_state.len != pc.local_state_bytes) {
                if (sl.prefill_local_state.len > 0) tiger.free_host_slice(u8, sl.prefill_local_state);
                sl.prefill_local_state = tiger.alloc_host_zeroed(u8, pc.local_state_bytes);
            }
            @memcpy(sl.prefill_local_state, pc.checkpoints[2].data);
            sl.prefill_len = pc.checkpoints[2].pos;
        } else {
            sl.prefill_len = 0;
        }

        self.copy_global_kv_buf(sl.global_kv, park_len, park_len, true);
        pc.parked_tick += 1;
        sl.len = park_len;
        sl.use_mtp = pc.session_use_mtp;
        sl.loopcd_omega = pc.session_loopcd_omega;
        sl.loopcd_ref = pc.session_loopcd_ref;
        sl.last_used_tick = pc.parked_tick;
        sl.valid = true;

        const ms: f64 = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1_000_000.0;
        tiger.print_stdout("[cache] Parked session into host slot {d} ({d} tok, prefill_ckpt={d}, {d:.1}ms)\n", .{ slot_i, park_len, sl.prefill_len, ms });
    }

    /// Restore a host-RAM parked conversation back into GPU VRAM (local state + global KV) in ~15-50 ms.
    fn restore_parked_session(self: *Engine, slot_i: usize, use_prefill_ckpt: bool) u32 {
        const pc = &self.prefix_cache;
        const sl = &pc.parked[slot_i];
        tiger.assert(sl.valid);
        const t0 = tiger.clock_monotonic_ns();

        const restore_len: u32 = if (use_prefill_ckpt) sl.prefill_len else sl.len;
        const local_src: []const u8 = if (use_prefill_ckpt) sl.prefill_local_state else sl.local_state;
        tiger.assert(restore_len >= 128 and local_src.len == pc.local_state_bytes);

        self.ensure_global_kv_cap(restore_len + 2048, 0);
        self.restore_local_state_buf(local_src);
        self.copy_global_kv_buf(sl.global_kv, sl.len, restore_len, false);

        @memcpy(pc.session_tokens[0..restore_len], sl.tokens[0..restore_len]);
        pc.session_len = restore_len;
        pc.session_use_mtp = sl.use_mtp;
        pc.session_loopcd_omega = sl.loopcd_omega;
        pc.session_loopcd_ref = sl.loopcd_ref;
        pc.gpu_global_kv_valid = true;
        pc.gpu_live_at_pos = @intCast(restore_len);
        for (&pc.checkpoints) |*ckpt| ckpt.valid = false;
        @memcpy(pc.checkpoints[2].data, local_src);
        pc.checkpoints[2].pos = restore_len;
        pc.checkpoints[2].valid = true;

        pc.parked_tick += 1;
        sl.last_used_tick = pc.parked_tick;

        const ms: f64 = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - t0)) / 1_000_000.0;
        tiger.print_stdout("[cache] Restored parked slot {d} ({d} tok in {d:.1}ms)\n", .{ slot_i, restore_len, ms });
        return restore_len;
    }

    /// Generate up to `max_new_tokens` into `out_tokens` (and optionally invoke `on_token`).
    /// ZERO heap allocations occur during the entire prefill + decode execution!
    pub fn generate(
        self: *Engine,
        prompt: []const i32,
        max_new_tokens_in: u32,
        num_drafts_in: u32,
        out_tokens: []i32,
        on_token: ?TokenCallbackFn,
        callback_context: ?*anyopaque,
    ) GenerateStats {
        return self.generate_with_hint(prompt, 0, max_new_tokens_in, num_drafts_in, out_tokens, on_token, callback_context);
    }

    pub fn generate_with_hint(
        self: *Engine,
        prompt: []const i32,
        system_prefix_hint: u32,
        max_new_tokens_in: u32,
        num_drafts_in: u32,
        out_tokens: []i32,
        on_token: ?TokenCallbackFn,
        callback_context: ?*anyopaque,
    ) GenerateStats {
        return self.generate_with_hints(prompt, system_prefix_hint, &.{}, max_new_tokens_in, num_drafts_in, out_tokens, on_token, callback_context);
    }

    pub fn generate_with_hints(
        self: *Engine,
        prompt: []const i32,
        system_prefix_hint: u32,
        turn_hints: []const u32,
        max_new_tokens_in: u32,
        num_drafts_in: u32,
        out_tokens: []i32,
        on_token: ?TokenCallbackFn,
        callback_context: ?*anyopaque,
    ) GenerateStats {
        tiger.assert(self.weights != null);
        self.pending_post_decode_ckpt = false;
        self.pending_post_decode_has_images = false;
        var stats: GenerateStats = .{ .prompt_tokens = @intCast(prompt.len) };
        if (prompt.len == 0 or max_new_tokens_in == 0) return stats;
        if (prompt.len >= self.context_tokens_max) return stats;

        var max_new_tokens: u32 = max_new_tokens_in;
        const room: u32 = self.context_tokens_max - @as(u32, @intCast(prompt.len));
        if (max_new_tokens > room) max_new_tokens = room;
        if (out_tokens.len > 0 and max_new_tokens > out_tokens.len) {
            max_new_tokens = @intCast(out_tokens.len);
        }

        const w = self.weights.?;
        const num_drafts: u32 = if (num_drafts_in > constants.mtp_draft_count_max) constants.mtp_draft_count_max else num_drafts_in;
        const use_mtp: bool = (num_drafts > 0 and self.has_drafter());
        const prompt_len: u32 = @intCast(prompt.len);

        // Upload per-request sampling + LoopCD-Hidden config to device (zero CUDA graph rebuild!).
        const cfg_h: cuda.CSampleConfig = .{
            .inv_temp = if (self.sample_params.temperature >= 1e-4) (1.0 / self.sample_params.temperature) else 0.0,
            .top_p = self.sample_params.top_p,
            .top_k = self.sample_params.top_k,
            .pad = 0,
            .seed = self.sample_params.seed,
        };
        const loopcd_omega: f32 = if (std.math.isFinite(self.sample_params.loopcd_omega)) self.sample_params.loopcd_omega else 0.0;
        const loopcd_ref: i32 = if (self.sample_params.loopcd_ref == 2) 2 else 1;
        const loopcd_h: cuda.CLoopCDConfig = .{
            .omega = loopcd_omega,
            .ref_pass = loopcd_ref,
        };
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_sample_cfg), @ptrCast(&cfg_h), @sizeOf(cuda.CSampleConfig), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_loopcd_cfg), @ptrCast(&loopcd_h), @sizeOf(cuda.CLoopCDConfig), self.stream));

        // --- PREFIX KV CACHE MATCHING, HOST-RAM SESSION PARKING & SIDE-REQUEST SHIELDING ---
        const prefill_start_ns: u64 = tiger.clock_monotonic_ns();
        var start_pos: u32 = 0;
        var shield_tokens: u32 = 0;

        if (self.prefix_cache.enabled) {
            const prompt_match_cap: u32 = if (prompt_len > 1) prompt_len - 1 else 0;
            const live_max_match: u32 = if (self.prefix_cache.gpu_global_kv_valid)
                @min(self.prefix_cache.session_len, prompt_match_cap)
            else
                0;
            var common: u32 = 0;
            while (common < live_max_match and self.prefix_cache.session_tokens[common] == prompt[common]) : (common += 1) {}
            const live_loopcd_match: bool = (loopcd_omega == self.prefix_cache.session_loopcd_omega) and
                (loopcd_omega == 0.0 or loopcd_ref == self.prefix_cache.session_loopcd_ref);

            // Evaluate best restorable position in the live GPU session.
            var live_pos: u32 = 0;
            var live_best_slot: ?usize = null;
            var live_matched_gpu: bool = false;
            if (self.prefix_cache.gpu_global_kv_valid and common > 0 and use_mtp == self.prefix_cache.session_use_mtp and live_loopcd_match) {
                if (self.prefix_cache.gpu_live_at_pos > 0 and @as(u32, @intCast(self.prefix_cache.gpu_live_at_pos)) <= common) {
                    live_pos = @intCast(self.prefix_cache.gpu_live_at_pos);
                    live_matched_gpu = true;
                }
                for (self.prefix_cache.checkpoints, 0..) |ckpt, sidx| {
                    if (ckpt.valid and ckpt.pos <= common and ckpt.pos > live_pos) {
                        live_pos = ckpt.pos;
                        live_best_slot = sidx;
                        live_matched_gpu = false;
                    }
                }
            }

            // Evaluate best restorable position across host-RAM parked conversations.
            var parked_pos: u32 = 0;
            var parked_best_idx: ?usize = null;
            var parked_use_prefill: bool = false;
            const max_parked: usize = @min(@as(usize, self.prefix_cache.parked_max), parked_slots_max);
            var pi: usize = 0;
            while (pi < max_parked) : (pi += 1) {
                const sl = &self.prefix_cache.parked[pi];
                const sl_loopcd_match: bool = (loopcd_omega == sl.loopcd_omega) and (loopcd_omega == 0.0 or loopcd_ref == sl.loopcd_ref);
                if (!sl.valid or sl.use_mtp != use_mtp or !sl_loopcd_match) continue;
                const p_cap: u32 = @min(sl.len, prompt_match_cap);
                if (p_cap < 128) continue;
                var p_common: u32 = 0;
                while (p_common < p_cap and sl.tokens[p_common] == prompt[p_common]) : (p_common += 1) {}
                if (sl.len <= p_common and sl.len > parked_pos) {
                    parked_pos = sl.len;
                    parked_best_idx = pi;
                    parked_use_prefill = false;
                } else if (sl.prefill_len >= 128 and sl.prefill_len <= p_common and sl.prefill_local_state.len == self.prefix_cache.local_state_bytes and sl.prefill_len > parked_pos) {
                    parked_pos = sl.prefill_len;
                    parked_best_idx = pi;
                    parked_use_prefill = true;
                }
            }

            const side_need: u32 = prompt_len + max_new_tokens + 16;
            const is_tiny_side: bool = (self.active_images.len == 0) and (if (max_parked > 0)
                (self.prefix_cache.gpu_global_kv_valid and self.prefix_cache.session_len >= 2048 and common < 128 and prompt_len < 512 and side_need <= 1024)
            else
                (self.prefix_cache.gpu_global_kv_valid and self.prefix_cache.session_len >= 1024 and common < 512 and side_need <= side_shield_max_tokens));

            if (parked_pos > live_pos and parked_pos >= 128) {
                if (self.prefix_cache.gpu_global_kv_valid and self.prefix_cache.session_len >= 128) {
                    self.park_live_session(parked_best_idx);
                }
                start_pos = self.restore_parked_session(parked_best_idx.?, parked_use_prefill);
                self.current_position = @intCast(start_pos);
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&self.current_position), @sizeOf(i32), self.stream));
                stats.cached_tokens = start_pos;
            } else if (is_tiny_side) {
                shield_tokens = @min(self.prefix_cache.session_len, side_need);
                self.copy_global_kv_shield(shield_tokens, true);
                self.reset();
            } else if (live_pos > 0) {
                start_pos = live_pos;
                if (!live_matched_gpu) {
                    self.restore_local_state_checkpoint(live_best_slot.?);
                }
                self.current_position = @intCast(start_pos);
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&self.current_position), @sizeOf(i32), self.stream));
                stats.cached_tokens = start_pos;
            } else {
                if (self.prefix_cache.gpu_global_kv_valid and self.prefix_cache.session_len >= 128) {
                    self.park_live_session(null);
                }
                self.reset();
                self.prefix_cache.gpu_global_kv_valid = false;
                self.prefix_cache.gpu_live_at_pos = -1;
                for (&self.prefix_cache.checkpoints) |*ckpt| ckpt.valid = false;
            }
        } else {
            self.reset();
        }
        defer if (shield_tokens > 0) {
            self.copy_global_kv_shield(shield_tokens, false);
            self.prefix_cache.gpu_live_at_pos = -1;
        };

        // --- LAZY 0-VRAM VISION ENCODE (skip any image fully inside cached prefix `start_pos`!) ---
        const had_prompt_images: bool = self.active_images.len > 0;
        const saved_active_images = self.active_images;
        defer self.active_images = saved_active_images;
        if (self.active_images.len > 0) {
            const vis_start_ns: u64 = tiger.clock_monotonic_ns();
            var any_unseen: bool = false;
            for (self.active_images) |*img| {
                stats.image_tokens += img.num_tokens;
                if (img.prompt_pos + img.num_tokens <= start_pos) continue; // Already in prefix KV cache (0 ms)!
                any_unseen = true;
                if (!img.encoded and img.raw_bytes.len > 0 and img.embed_slot.len >= @as(usize, img.num_tokens) * constants.hidden_dim) {
                    const enc_res = self.encode_image(img.raw_bytes, img.embed_slot) orelse return stats;
                    const actual_n: u32 = @min(enc_res.num_tokens, img.num_tokens);
                    img.embeds = img.embed_slot[0 .. @as(usize, actual_n) * constants.hidden_dim];
                    img.encoded = true;
                    stats.images_encoded += 1;
                }
            }
            if (stats.images_encoded > 0) {
                stats.vision_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - vis_start_ns)) / 1_000_000.0;
            }
            if (!any_unseen) {
                self.active_images = &.{};
            }
        }

        // Ensure lazy global KV tier fits this request (shrink back to 32K on fresh short sessions!).
        if (self.lazy_kv_enabled and shield_tokens == 0) {
            const need_kv: u32 = @min(self.context_tokens_max, prompt_len + @min(max_new_tokens, 2048));
            self.ensure_global_kv_cap(need_kv, start_pos);
        }

        // --- PREFILL (ONLY prompt[start_pos .. prompt_len]) ---
        // Invalidate any stale checkpoints past the branch point `start_pos` BEFORE prefill writes new KV!
        if (self.prefix_cache.enabled and shield_tokens == 0) {
            for (&self.prefix_cache.checkpoints) |*ckpt| {
                if (ckpt.valid and ckpt.pos > start_pos) ckpt.valid = false;
            }
        }
        const rem_tokens: u32 = prompt_len - start_pos;
        if (self.use_graphs and rem_tokens > constants.mtp_block_size_max) {
            self.ensure_prefill_b8_graph(use_mtp);
        }

        // Intermediate checkpoint targets (system + rolling 512/2K grid + up to 4 recent turn boundaries)
        const CkptTarget = struct { pos: u32 = 0, slot: usize = 0 };
        var targets: [6]CkptTarget = @splat(.{});
        var n_targets: usize = 0;

        if (self.prefix_cache.enabled and shield_tokens == 0) {
            // Preserve prior prefill_end (slot 2) into a rolling turn slot (4..7) if it sits at/before start_pos!
            if (self.prefix_cache.checkpoints[2].valid and self.prefix_cache.checkpoints[2].pos >= 128 and self.prefix_cache.checkpoints[2].pos <= start_pos) {
                const p2_pos = self.prefix_cache.checkpoints[2].pos;
                var already_saved: bool = false;
                var ts: usize = turn_checkpoint_first;
                while (ts < prefix_checkpoint_count) : (ts += 1) {
                    if (self.prefix_cache.checkpoints[ts].valid and self.prefix_cache.checkpoints[ts].pos == p2_pos) {
                        already_saved = true;
                        break;
                    }
                }
                if (!already_saved) {
                    // Pick an invalid slot in 4..7, else the slot with the smallest (oldest) pos
                    var dst_ts: usize = turn_checkpoint_first;
                    var min_pos: u32 = std.math.maxInt(u32);
                    ts = turn_checkpoint_first;
                    while (ts < prefix_checkpoint_count) : (ts += 1) {
                        if (!self.prefix_cache.checkpoints[ts].valid) {
                            dst_ts = ts;
                            break;
                        }
                        if (self.prefix_cache.checkpoints[ts].pos < min_pos) {
                            min_pos = self.prefix_cache.checkpoints[ts].pos;
                            dst_ts = ts;
                        }
                    }
                    @memcpy(self.prefix_cache.checkpoints[dst_ts].data, self.prefix_cache.checkpoints[2].data);
                    self.prefix_cache.checkpoints[dst_ts].pos = p2_pos;
                    self.prefix_cache.checkpoints[dst_ts].valid = true;
                }
            }

            if (system_prefix_hint >= 128 and system_prefix_hint > start_pos and system_prefix_hint < prompt_len) {
                targets[n_targets] = .{ .pos = system_prefix_hint, .slot = 0 };
                n_targets += 1;
            }
            // Rolling sub-2K (512-tok grid for <4K prompts) or 2K grid for >=4K prompts!
            const grid_step: u32 = if (prompt_len < 4096) 512 else 2048;
            const pgrid: u32 = ((prompt_len - 1) / grid_step) * grid_step;
            if (pgrid >= grid_step and pgrid > start_pos and pgrid < prompt_len and pgrid != system_prefix_hint) {
                targets[n_targets] = .{ .pos = pgrid, .slot = 1 };
                n_targets += 1;
            }
            // Up to 4 turn-boundary checkpoints (last 4 messages inside (start_pos .. prompt_len))
            var next_turn_slot: usize = turn_checkpoint_first;
            for (turn_hints) |th| {
                if (n_targets >= targets.len) break;
                if (th < 128 or th <= start_pos or th >= prompt_len) continue;
                var dup: bool = false;
                for (targets[0..n_targets]) |ex| {
                    if (ex.pos == th) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                // Choose an invalid or oldest turn slot (4..7)
                var chosen: usize = next_turn_slot;
                var min_p: u32 = std.math.maxInt(u32);
                var ts: usize = turn_checkpoint_first;
                while (ts < prefix_checkpoint_count) : (ts += 1) {
                    if (!self.prefix_cache.checkpoints[ts].valid) {
                        chosen = ts;
                        break;
                    }
                    if (self.prefix_cache.checkpoints[ts].pos < min_p) {
                        min_p = self.prefix_cache.checkpoints[ts].pos;
                        chosen = ts;
                    }
                }
                // Avoid colliding with another pending target in this batch
                var bump: usize = 0;
                while (bump < turn_checkpoint_count) : (bump += 1) {
                    var in_use: bool = false;
                    for (targets[0..n_targets]) |ex| {
                        if (ex.slot == chosen) in_use = true;
                    }
                    if (!in_use) break;
                    chosen = turn_checkpoint_first + ((chosen - turn_checkpoint_first + 1) % turn_checkpoint_count);
                }
                targets[n_targets] = .{ .pos = th, .slot = chosen };
                n_targets += 1;
                next_turn_slot = turn_checkpoint_first + ((chosen - turn_checkpoint_first + 1) % turn_checkpoint_count);
            }
            // Insertion sort targets ascending by pos
            var ti: usize = 1;
            while (ti < n_targets) : (ti += 1) {
                const key = targets[ti];
                var tj: usize = ti;
                while (tj > 0 and targets[tj - 1].pos > key.pos) : (tj -= 1) {
                    targets[tj] = targets[tj - 1];
                }
                targets[tj] = key;
            }
        }

        // Run prefill segment helper up to each intermediate checkpoint in ascending order
        var i: u32 = start_pos;
        for (targets[0..n_targets]) |tgt| {
            if (tgt.pos > i and tgt.pos < prompt_len) {
                i = self.prefill_range(prompt, i, tgt.pos, use_mtp, false);
                self.save_local_state_checkpoint(tgt.slot, i);
            }
        }

        // Final prefill segment up to prompt_len (computing lm_head on the final chunk)
        const last_batch: u32 = self.prefill_final_range(prompt, i, prompt_len, use_mtp);

        var first_tok: i32 = 0;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(&first_tok), @ptrCast(self.d_next_tokens + (last_batch - 1)), @sizeOf(i32), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&self.current_position), @sizeOf(i32), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));

        // Phase 3: immediately return borrowed prefill-scratch tail slots AND bulk-DMA-refill hottest LRFU experts!
        if (self.prefill_aliased and self.expert_cache.prefill_reserved_tail > 0) {
            self.expert_cache.release_prefill_scratch_and_refill(self.weights.?, self.stream, true);
            self.prefill_bound_cap = 0;
        }

        // Update session tokens & save prefill_end checkpoint (Slot 2) BEFORE decode overwrites rings/local KV!
        if (self.prefix_cache.enabled and shield_tokens == 0) {
            @memcpy(self.prefix_cache.session_tokens[start_pos..prompt_len], prompt[start_pos..prompt_len]);
            self.prefix_cache.session_len = prompt_len;
            self.prefix_cache.session_use_mtp = use_mtp;
            self.prefix_cache.session_loopcd_omega = loopcd_omega;
            self.prefix_cache.session_loopcd_ref = loopcd_ref;
            self.prefix_cache.gpu_global_kv_valid = true;
            self.prefix_cache.gpu_live_at_pos = @intCast(prompt_len);
            for (&self.prefix_cache.checkpoints) |*ckpt| {
                if (ckpt.valid and ckpt.pos > prompt_len) ckpt.valid = false;
            }
            if (prompt_len >= 128 or had_prompt_images) {
                self.save_local_state_checkpoint(2, prompt_len);
            }
        }
        stats.prefill_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - prefill_start_ns)) / 1_000_000.0;

        if (out_tokens.len > 0) out_tokens[0] = first_tok;
        stats.generated_tokens = 1;
        stats.last_token_id = first_tok;
        if (on_token) |cb| {
            if (!cb(callback_context.?, first_tok)) return stats;
        }
        if (first_tok == constants.eos_token_id or stats.generated_tokens >= max_new_tokens) return stats;

        // Prepare decode CUDA Graph before starting decode timer
        const use_adaptive: bool = use_mtp and self.use_graphs and num_drafts == constants.mtp_draft_count_max and self.spec_threshold > 0.0;
        if (!use_mtp) {
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(&first_tok), @sizeOf(i32), self.stream));
            self.ensure_b1_graph();
        } else if (use_adaptive) {
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_anchor), @ptrCast(&first_tok), @sizeOf(i32), self.stream));
            self.ensure_adaptive_graphs();
        } else {
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_anchor), @ptrCast(&first_tok), @sizeOf(i32), self.stream));
            self.ensure_spec_graph(num_drafts);
        }
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));

        // --- DECODE ---
        if (self.cpu_moe_pool != null) cuda.squid_cpu_moe_wake(self.cpu_moe_pool);
        defer if (self.cpu_moe_pool != null) cuda.squid_cpu_moe_nap(self.cpu_moe_pool);
        var prev_fed_tok: i32 = first_tok;
        var decode_stop_now: bool = false;
        const decode_start_ns: u64 = tiger.clock_monotonic_ns();
        if (!use_mtp) {
            while (stats.generated_tokens < max_new_tokens and @as(u32, @intCast(self.current_position)) < self.context_tokens_max) {
                if (self.lazy_kv_enabled and @as(u32, @intCast(self.current_position)) + 16 >= self.active_global_cap and self.active_global_cap < self.context_tokens_max) {
                    self.ensure_global_kv_cap(self.active_global_cap + 1, @intCast(self.current_position));
                    if (self.use_graphs) self.ensure_b1_graph();
                }
                if (self.use_graphs) {
                    tiger.assert_cuda(cuda.squid_cuda_graph_launch(self.b1_graph_exec.?, self.stream));
                } else {
                    self.expert_cache.record_zero_touches(self.stream);
                    self.record_target_forward(1, false, true, false, true);
                    cuda.squid_launch_inc_pos_and_copy_tok(self.d_pos, &self.d_tokens[0], &self.d_next_tokens[0], self.stream);
                }
                self.expert_cache.copy_touches_d2h_async(self.stream);
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.h_accepted.?), @ptrCast(self.d_next_tokens), @sizeOf(i32), self.stream));
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                self.expert_cache.process_decode_step(w, 1, self.stream);

                if (self.prefix_cache.enabled and shield_tokens == 0 and self.prefix_cache.session_len < self.context_tokens_max) {
                    self.prefix_cache.session_tokens[self.prefix_cache.session_len] = prev_fed_tok;
                    self.prefix_cache.session_len += 1;
                }
                const tok: i32 = self.h_accepted.?[0];
                prev_fed_tok = tok;
                if (out_tokens.len > 0) out_tokens[stats.generated_tokens] = tok;
                stats.generated_tokens += 1;
                stats.last_token_id = tok;
                self.current_position += 1;
                if (on_token) |cb| {
                    if (!cb(callback_context.?, tok)) {
                        decode_stop_now = true;
                        break;
                    }
                }
                if (tok == constants.eos_token_id) {
                    decode_stop_now = true;
                    break;
                }
            }
        } else if (use_adaptive) {
            // Hybrid O(1) Prompt-Lookup + Overlapped Adaptive {1, 2, 3, 4, 8} DSpark Speculative Decode!
            // At T=0 (greedy): always active. At T>0 (stochastic, e.g. pi T=1.0): enabled for long contexts
            // (>= 8192 tok, matching knapcio's DFLASH_PCOPY_MIN_CTX) with exact point-mass q=1 verification
            // and 16-token match gating so verbatim code/doc edits accelerate with zero distribution bias!
            const is_stochastic: bool = (self.sample_params.temperature >= 1e-4 and self.sample_params.top_k != 1);
            var pcopy_min_ctx: usize = 8_192;
            if (tiger.getenv("SQUID_PCOPY_MIN_CTX")) |ev| {
                const parsed = std.fmt.parseInt(usize, std.mem.span(ev), 10) catch 8_192;
                pcopy_min_ctx = parsed;
            }
            const lookup_active: bool = self.use_prompt_lookup and (!is_stochastic or (pcopy_min_ctx > 0 and prompt.len >= pcopy_min_ctx));
            if (lookup_active) {
                self.prompt_lookup.reset();
                const seed_start: usize = if (prompt.len > PromptLookupIndex.hist_cap) (prompt.len - PromptLookupIndex.hist_cap) else 0;
                for (prompt[seed_start..]) |ptok| self.prompt_lookup.push(ptok);
                self.prompt_lookup.push(first_tok);
            }

            var draft_in_flight: bool = false;
            while (stats.generated_tokens < max_new_tokens and @as(u32, @intCast(self.current_position)) + constants.mtp_block_size_max <= self.context_tokens_max) {
                if (self.lazy_kv_enabled and @as(u32, @intCast(self.current_position)) + 32 >= self.active_global_cap and self.active_global_cap < self.context_tokens_max) {
                    if (draft_in_flight) {
                        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                        draft_in_flight = false;
                    }
                    self.ensure_global_kv_cap(self.active_global_cap + 1, @intCast(self.current_position));
                    self.ensure_adaptive_graphs();
                }
                var lookup_hit: bool = false;
                if (lookup_active) {
                    const out_ptr: *[constants.mtp_draft_count_max]i32 = @ptrCast(self.h_lookup_drafts.?);
                    if (self.prompt_lookup.match(out_ptr)) {
                        lookup_hit = true;
                        const one_i32: i32 = 1;
                        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(
                            @ptrCast(self.d_draft_is_delta),
                            @ptrCast(&one_i32),
                            @sizeOf(i32),
                            self.stream,
                        ));
                        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(
                            @ptrCast(self.d_drafts),
                            @ptrCast(self.h_lookup_drafts.?),
                            constants.mtp_draft_count_max * @sizeOf(i32),
                            self.stream,
                        ));
                        tiger.assert_cuda(cuda.squid_cuda_graph_launch(self.verify_b8_graph_exec.?, self.stream));
                        self.expert_cache.copy_touches_d2h_async(self.stream);
                        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                        draft_in_flight = false;
                        stats.lookup_steps += 1;
                    }
                }
                if (!lookup_hit) {
                    if (!draft_in_flight) {
                        tiger.assert_cuda(cuda.squid_cuda_graph_launch(self.draft_graph_exec.?, self.stream));
                    }
                    tiger.assert_cuda(cuda.squid_adaptive_graph_launch(self.adaptive_graph.?, self.stream));
                    self.expert_cache.copy_touches_d2h_async(self.stream);
                    tiger.assert_cuda(cuda.squid_cuda_event_record(self.done_event, self.stream));
                    // Overlap next round's DSpark draft while host reads verified tokens & emits SSE!
                    tiger.assert_cuda(cuda.squid_cuda_graph_launch(self.draft_graph_exec.?, self.stream));
                    draft_in_flight = true;
                    tiger.assert_cuda(cuda.squid_cuda_event_sync(self.done_event));
                }

                const n_acc_i32: i32 = self.h_num_accepted.?.*;
                const chosen_w_i32: i32 = if (lookup_hit) constants.mtp_block_size_max else self.h_chosen_width.?.*;
                tiger.assert(chosen_w_i32 == 1 or chosen_w_i32 == 2 or chosen_w_i32 == 3 or chosen_w_i32 == 4 or chosen_w_i32 == 8);
                tiger.assert(n_acc_i32 >= 1 and n_acc_i32 <= chosen_w_i32);
                const n_acc: u32 = @intCast(n_acc_i32);
                self.expert_cache.process_decode_step(w, n_acc, self.stream);

                if (self.prefix_cache.enabled and shield_tokens == 0) {
                    var ci: u32 = 0;
                    while (ci < n_acc and self.prefix_cache.session_len < self.context_tokens_max) : (ci += 1) {
                        const fed: i32 = if (ci == 0) prev_fed_tok else self.h_accepted.?[ci - 1];
                        self.prefix_cache.session_tokens[self.prefix_cache.session_len] = fed;
                        self.prefix_cache.session_len += 1;
                    }
                }
                prev_fed_tok = self.h_accepted.?[n_acc - 1];

                stats.spec_steps += 1;
                stats.total_drafts += @intCast(chosen_w_i32 - 1);
                stats.total_accepted += (n_acc - 1);
                self.current_position += n_acc_i32;

                var idx: u32 = 0;
                while (idx < n_acc and stats.generated_tokens < max_new_tokens) : (idx += 1) {
                    const tok: i32 = self.h_accepted.?[idx];
                    if (self.use_prompt_lookup) self.prompt_lookup.push(tok);
                    if (out_tokens.len > 0) out_tokens[stats.generated_tokens] = tok;
                    stats.generated_tokens += 1;
                    stats.last_token_id = tok;
                    if (on_token) |cb| {
                        if (!cb(callback_context.?, tok)) {
                            decode_stop_now = true;
                            break;
                        }
                    }
                    if (tok == constants.eos_token_id) {
                        decode_stop_now = true;
                        break;
                    }
                }
                if (decode_stop_now) break;
            }
            // Drain any trailing overlapped draft cleanly before returning or falling back to B=1 tail
            if (draft_in_flight) {
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
            }
        } else {
            const batch: i32 = @intCast(num_drafts + 1);
            while (stats.generated_tokens < max_new_tokens and @as(u32, @intCast(self.current_position)) + @as(u32, @intCast(batch)) <= self.context_tokens_max) {
                if (self.lazy_kv_enabled and @as(u32, @intCast(self.current_position)) + 32 >= self.active_global_cap and self.active_global_cap < self.context_tokens_max) {
                    self.ensure_global_kv_cap(self.active_global_cap + 1, @intCast(self.current_position));
                    if (self.use_graphs) self.ensure_spec_graph(num_drafts);
                }
                if (self.use_graphs) {
                    tiger.assert_cuda(cuda.squid_cuda_graph_launch(self.spec_graph_exec[num_drafts].?, self.stream));
                } else {
                    const prof_draft: bool = (tiger.getenv("SQUID_PROF_DECODE") != null);
                    const t_d0: u64 = if (prof_draft) blk: {
                        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                        break :blk tiger.clock_monotonic_ns();
                    } else 0;
                    self.launch_drafter(num_drafts, null, self.stream);
                    if (prof_draft) {
                        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                        const t_d1 = tiger.clock_monotonic_ns();
                        tiger.print_stdout("[prof-draft] K={d} pos={d} | draft={d:.2}ms\n", .{ num_drafts, self.current_position, @as(f64, @floatFromInt(t_d1 - t_d0)) / 1e6 });
                    }
                    cuda.squid_launch_assemble_verify_tokens(self.d_anchor, self.d_drafts, self.d_tokens, @intCast(num_drafts), self.stream);
                    self.expert_cache.record_zero_touches(self.stream);
                    self.record_target_forward(batch, true, true, true, true);
                    cuda.squid_launch_spec_verify(self.d_next_tokens, self.d_drafts, batch, self.d_accepted, self.d_num_acc, self.d_pos, self.d_anchor, self.stream);
                }

                self.expert_cache.copy_touches_d2h_async(self.stream);
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.h_num_accepted.?), @ptrCast(self.d_num_acc), @sizeOf(i32), self.stream));
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.h_accepted.?), @ptrCast(self.d_accepted), @as(usize, @intCast(batch)) * @sizeOf(i32), self.stream));
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));

                const n_acc_i32: i32 = self.h_num_accepted.?.*;
                tiger.assert(n_acc_i32 >= 1 and n_acc_i32 <= batch);
                const n_acc: u32 = @intCast(n_acc_i32);
                self.expert_cache.process_decode_step(w, n_acc, self.stream);

                // The n_acc tokens that were actually fed into the KV cache are [prev_fed_tok, h_accepted[0..n_acc-1]]!
                if (self.prefix_cache.enabled and shield_tokens == 0) {
                    var ci: u32 = 0;
                    while (ci < n_acc and self.prefix_cache.session_len < self.context_tokens_max) : (ci += 1) {
                        const fed: i32 = if (ci == 0) prev_fed_tok else self.h_accepted.?[ci - 1];
                        self.prefix_cache.session_tokens[self.prefix_cache.session_len] = fed;
                        self.prefix_cache.session_len += 1;
                    }
                }
                prev_fed_tok = self.h_accepted.?[n_acc - 1];

                stats.spec_steps += 1;
                stats.total_drafts += num_drafts;
                stats.total_accepted += (n_acc - 1);
                self.current_position += n_acc_i32;

                var idx: u32 = 0;
                while (idx < n_acc and stats.generated_tokens < max_new_tokens) : (idx += 1) {
                    const tok: i32 = self.h_accepted.?[idx];
                    if (out_tokens.len > 0) out_tokens[stats.generated_tokens] = tok;
                    stats.generated_tokens += 1;
                    stats.last_token_id = tok;
                    if (on_token) |cb| {
                        if (!cb(callback_context.?, tok)) {
                            decode_stop_now = true;
                            break;
                        }
                    }
                    if (tok == constants.eos_token_id) {
                        decode_stop_now = true;
                        break;
                    }
                }
                if (decode_stop_now) break;
            }
        }
        // Safe B=1 tail when within <mtp_block_size_max tokens of context_tokens_max:
        // prevents speculative verify from wrapping global KV indices onto slots 0..6!
        if (use_mtp and !decode_stop_now and stats.generated_tokens < max_new_tokens and @as(u32, @intCast(self.current_position)) < self.context_tokens_max) {
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(&prev_fed_tok), @sizeOf(i32), self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&self.current_position), @sizeOf(i32), self.stream));
            while (stats.generated_tokens < max_new_tokens and @as(u32, @intCast(self.current_position)) < self.context_tokens_max) {
                self.expert_cache.record_zero_touches(self.stream);
                self.record_target_forward(1, true, true, false, true);
                cuda.squid_launch_inc_pos_and_copy_tok(self.d_pos, &self.d_tokens[0], &self.d_next_tokens[0], self.stream);
                self.expert_cache.copy_touches_d2h_async(self.stream);
                tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.h_accepted.?), @ptrCast(self.d_next_tokens), @sizeOf(i32), self.stream));
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                self.expert_cache.process_decode_step(w, 1, self.stream);

                if (self.prefix_cache.enabled and shield_tokens == 0 and self.prefix_cache.session_len < self.context_tokens_max) {
                    self.prefix_cache.session_tokens[self.prefix_cache.session_len] = prev_fed_tok;
                    self.prefix_cache.session_len += 1;
                }
                const tok: i32 = self.h_accepted.?[0];
                prev_fed_tok = tok;
                if (out_tokens.len > 0) out_tokens[stats.generated_tokens] = tok;
                stats.generated_tokens += 1;
                stats.last_token_id = tok;
                self.current_position += 1;
                if (on_token) |cb| {
                    if (!cb(callback_context.?, tok)) break;
                }
                if (tok == constants.eos_token_id) break;
            }
        }
        stats.decode_ms = @as(f64, @floatFromInt(tiger.clock_monotonic_ns() - decode_start_ns)) / 1_000_000.0;

        if (self.prefix_cache.enabled and shield_tokens == 0) {
            self.prefix_cache.gpu_live_at_pos = self.current_position;
            if (self.prefix_cache.session_len >= 128 or had_prompt_images) {
                // Defer D2H checkpoint copy until AFTER the HTTP server flushes [DONE] / JSON to the client!
                self.pending_post_decode_ckpt = true;
                self.pending_post_decode_has_images = had_prompt_images;
            }
        }
        return stats;
    }

    fn prefill_range(self: *Engine, prompt: []const i32, start_i: u32, end_i: u32, use_mtp: bool, compute_last_lm: bool) u32 {
        tiger.assert(end_i >= start_i);
        var i: u32 = start_i;
        // Fast batched Tensor Core + native sm_120a block-scaled MoE prefill.
        // In 8 GB expert-cache mode, keep short prompts (<64 tok) on the B=8 hybrid AVX2+GPU
        // decode graph to avoid borrowing 90 tail cache slots and streaming cold experts over PCIe.
        const min_batched: u32 = if (self.expert_cache.enabled) 64 else 16;
        while (end_i - i >= min_batched) {
            const chunk: u32 = @min(self.prefill_batch_cap, end_i - i);
            const is_last: bool = compute_last_lm and (i + chunk == end_i);
            self.prefill_chunk_batched(prompt, i, chunk, use_mtp, is_last);
            i += chunk;
        }
        if (self.use_graphs and self.active_images.len == 0 and end_i - i >= constants.mtp_block_size_max) {
            self.ensure_prefill_b8_graph(use_mtp);
            const pgraph = self.prefill_b8_graph_exec[if (use_mtp) 1 else 0].?;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&self.current_position), @sizeOf(i32), self.stream));
            while (i + constants.mtp_block_size_max <= end_i and (!compute_last_lm or i + constants.mtp_block_size_max < end_i)) {
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(
                    @ptrCast(self.d_tokens),
                    @ptrCast(prompt[i..].ptr),
                    constants.mtp_block_size_max * @sizeOf(i32),
                    self.stream,
                ));
                tiger.assert_cuda(cuda.squid_cuda_graph_launch(pgraph, self.stream));
                self.current_position += constants.mtp_block_size_max;
                i += constants.mtp_block_size_max;
            }
        }
        while (i < end_i) {
            const batch: u32 = @intCast(tiger.min_u64(constants.mtp_block_size_max, end_i - i));
            const is_last: bool = compute_last_lm and (i + batch == end_i);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(prompt[i..].ptr), batch * @sizeOf(i32), self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&self.current_position), @sizeOf(i32), self.stream));
            self.prefill_cur_prompt_pos = i;
            self.record_target_forward(@intCast(batch), use_mtp, is_last, false, false);
            self.prefill_cur_prompt_pos = std.math.maxInt(u32);
            self.current_position += @intCast(batch);
            i += batch;
        }
        return i;
    }

    fn prefill_final_range(self: *Engine, prompt: []const i32, start_i: u32, prompt_len: u32, use_mtp: bool) u32 {
        tiger.assert(start_i < prompt_len);
        var i: u32 = start_i;
        // Fast batched Tensor Core + native sm_120a block-scaled MoE prefill (including final lm_head!).
        // In 8 GB expert-cache mode, keep short prompts (<64 tok) on the B=8 hybrid AVX2+GPU
        // decode graph to preserve the hot VRAM expert cache and minimize short-prompt TTFT.
        const min_batched: u32 = if (self.expert_cache.enabled) 64 else 16;
        while (prompt_len - i >= min_batched) {
            const chunk: u32 = @min(self.prefill_batch_cap, prompt_len - i);
            const is_last: bool = (i + chunk == prompt_len);
            self.prefill_chunk_batched(prompt, i, chunk, use_mtp, is_last);
            i += chunk;
            if (is_last) return 1;
        }
        if (self.use_graphs and self.active_images.len == 0 and prompt_len - i > constants.mtp_block_size_max) {
            self.ensure_prefill_b8_graph(use_mtp);
            const pgraph = self.prefill_b8_graph_exec[if (use_mtp) 1 else 0].?;
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&self.current_position), @sizeOf(i32), self.stream));
            while (i + constants.mtp_block_size_max < prompt_len) {
                tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(
                    @ptrCast(self.d_tokens),
                    @ptrCast(prompt[i..].ptr),
                    constants.mtp_block_size_max * @sizeOf(i32),
                    self.stream,
                ));
                tiger.assert_cuda(cuda.squid_cuda_graph_launch(pgraph, self.stream));
                self.current_position += constants.mtp_block_size_max;
                i += constants.mtp_block_size_max;
            }
        }
        var last_batch: u32 = 1;
        while (i < prompt_len) {
            const batch: u32 = @intCast(tiger.min_u64(constants.mtp_block_size_max, prompt_len - i));
            const is_last: bool = (i + batch == prompt_len);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(prompt[i..].ptr), batch * @sizeOf(i32), self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&self.current_position), @sizeOf(i32), self.stream));
            self.prefill_cur_prompt_pos = i;
            self.record_target_forward(@intCast(batch), use_mtp, is_last, false, false);
            self.prefill_cur_prompt_pos = std.math.maxInt(u32);
            self.current_position += @intCast(batch);
            i += batch;
            last_batch = batch;
        }
        return last_batch;
    }

    /// Execute one batched prefill chunk of `chunk_len` tokens (1..prefill_batch_cap, arbitrary length!).
    fn prefill_chunk_batched(self: *Engine, prompt: []const i32, start_i: u32, chunk_len: u32, commit_dspark: bool, compute_last_lm: bool) void {
        tiger.assert(chunk_len >= 1 and chunk_len <= self.prefill_batch_cap);
        const w = self.weights.?;
        if (self.prefill_aliased) {
            var eff_pb: u32 = self.prefill_batch_cap;
            if (self.prefill_dyn_tail) {
                if (chunk_len <= 128 and 128 <= self.prefill_batch_cap) {
                    eff_pb = 128;
                } else if (chunk_len <= 256 and 256 <= self.prefill_batch_cap) {
                    eff_pb = 256;
                } else if (chunk_len <= 512 and 512 <= self.prefill_batch_cap) {
                    eff_pb = 512;
                }
            }
            if (self.expert_cache.prefill_reserved_tail > 0 and chunk_len > self.prefill_bound_cap) {
                self.expert_cache.release_prefill_scratch(self.stream, false);
                self.prefill_bound_cap = 0;
            }
            if (self.expert_cache.prefill_reserved_tail == 0) {
                const slot_bytes: u64 = constants.expert_slot_bytes;
                const avail_for_pf: u32 = if (self.expert_cache.num_slots > self.expert_cache.kv_reserved_tail + 24)
                    (self.expert_cache.num_slots - self.expert_cache.kv_reserved_tail - 24)
                else
                    16;
                var need_bytes: u64 = compute_prefill_scratch_bytes(eff_pb);
                var need_slots: u32 = @min(self.prefill_tail_slots, @as(u32, @intCast((need_bytes + slot_bytes - 1) / slot_bytes)));
                while (need_slots > avail_for_pf and eff_pb > chunk_len and eff_pb > 64) {
                    eff_pb = @max(chunk_len, eff_pb / 2);
                    need_bytes = compute_prefill_scratch_bytes(eff_pb);
                    need_slots = @min(self.prefill_tail_slots, @as(u32, @intCast((need_bytes + slot_bytes - 1) / slot_bytes)));
                }
                const tail_base = self.expert_cache.acquire_prefill_scratch(need_slots, self.stream);
                self.bind_prefill_scratch_from_base(tail_base, eff_pb);
                self.prefill_bound_cap = eff_pb;
            } else {
                self.expert_cache.flush_async(self.stream);
            }
        } else {
            self.expert_cache.flush_async(self.stream);
        }
        self.expert_cache.record_zero_touches(self.stream);
        const b_i32: i32 = @intCast(chunk_len);
        const b_usize: usize = chunk_len;
        const moe_scratch: ?*anyopaque = if (w.mode == .exact) null else self.p_w_f16;
        const moe_is_slotted: i32 = if (w.mode == .exact) 1 else 0;

        // 8 local sub-chunk positions (0..7 * 256) + last token position at slot 8 for compute_last_lm
        var h_pos_vec: [9]i32 = undefined;
        var s: usize = 0;
        while (s < 8) : (s += 1) {
            h_pos_vec[s] = self.current_position + @as(i32, @intCast(s * prefill_local_attn_sub));
        }
        h_pos_vec[8] = self.current_position + b_i32 - 1;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.p_pos_vec), @ptrCast(&h_pos_vec), @sizeOf(@TypeOf(h_pos_vec)), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.p_tokens), @ptrCast(prompt[start_i..].ptr), b_usize * @sizeOf(i32), self.stream));

        cuda.squid_launch_embed_norm(w.embed.?, w.embed_norm.?, self.p_tokens, self.p_hidden, b_i32, self.stream);
        self.inject_active_images(self.p_hidden, start_i, chunk_len);

        var block_count: i32 = 0;
        var has_prior: bool = false;
        var prev_mlp_pending: bool = false;

        const prof_on: bool = (tiger.getenv("SQUID_PROF_PREFILL") != null and start_i == 0);
        var t_pre: u64 = 0;
        var t_dense: u64 = 0;
        var t_attn: u64 = 0;
        var t_post: u64 = 0;
        var t_moe: u64 = 0;
        var t_commit: u64 = 0;
        var t_mark: u64 = if (prof_on) blk: {
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
            break :blk tiger.clock_monotonic_ns();
        } else 0;

        var vi: u32 = 0;
        while (vi < constants.visit_count) : (vi += 1) {
            const v = self.schedule[vi];
            const l: u32 = v.physical_layer;
            const lw: *const weights_mod.LayerWeights = &w.layers[l];

            var capture_prelude: bool = false;
            if (v.is_loop and l == constants.loop_start_layer) {
                if (v.pass_index == 0) {
                    capture_prelude = true;
                } else {
                    cuda.squid_launch_extract_block(self.p_blocks, 4, 2, self.p_saved, b_i32, self.stream);
                    cuda.squid_launch_rmsnorm(self.p_hidden, null, self.p_prior_last, b_i32, constants.hidden_dim, constants.hidden_dim, constants.rms_eps, self.stream);
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2d_async(@ptrCast(self.p_hidden), @ptrCast(self.p_prelude), b_usize * constants.hidden_dim * 4, self.stream));
                    block_count = 1;
                    has_prior = true;
                }
            }
            const use_prior: bool = v.is_loop and has_prior;
            const tap_slot: i32 = if (!commit_dspark) -1 else if (vi == constants.mtp_target_visits[0]) 0 else if (vi == constants.mtp_target_visits[1]) 1 else if (vi == constants.mtp_target_visits[2]) 2 else -1;

            const distinct_inputs: bool = v.is_global or use_prior;
            const is_block_start: bool = (l % constants.block_layer_count == 0);

            // 1. BATCHED Pre-attention sconv + depth-norm + optional cross-pass controller (B = chunk_len!)
            if (prev_mlp_pending) {
                const prev_lw: *const weights_mod.LayerWeights = &w.layers[self.schedule[vi - 1].physical_layer];
                const abl = ablation_slice(w, true, vi - 1);
                cuda.squid_launch_prefill_sconv_post_res(
                    self.p_moe_slot_out,
                    moe_is_slotted,
                    prev_lw.mlp_sconv_w.?,
                    self.mlp_ring[vi - 1],
                    self.p_residual,
                    self.p_hidden,
                    if (capture_prelude) self.p_prelude else null,
                    null,
                    null,
                    0,
                    0,
                    b_i32,
                    &self.p_pos_vec[0],
                    abl.r,
                    abl.d,
                    abl.p,
                    self.stream,
                );
                if (tap_slot >= 0) {
                    cuda.squid_launch_prefill_copy_taps(self.p_hidden, self.p_taps, tap_slot, b_i32, self.stream);
                }
                if (vi == 42 and std.math.isFinite(self.sample_params.loopcd_omega) and self.sample_params.loopcd_omega != 0.0) {
                    cuda.squid_launch_loopcd_hidden_apply(
                        self.p_hidden,
                        self.p_loopcd_ref,
                        self.sample_params.loopcd_omega,
                        b_i32,
                        self.stream,
                    );
                }
            }
            prev_mlp_pending = false;

            var n0: ?*const anyopaque = null;
            var n1: ?*const anyopaque = null;
            var n2: ?*const anyopaque = null;
            var o0: ?[*]f32 = null;
            var o1: ?[*]f32 = null;
            var o2: ?[*]f32 = null;
            var oh0: ?*anyopaque = null;
            var oh1: ?*anyopaque = null;
            var oh2: ?*anyopaque = null;
            var n_out: i32 = 1;

            if (!distinct_inputs) {
                n0 = lw.attn_norm;
                o0 = self.p_attn_in[0];
                oh0 = self.p_attn_in_h[0];
                n_out = 1;
            } else if (v.is_global and !use_prior) {
                n0 = lw.q_in_norm;
                n1 = lw.k_in_norm;
                n2 = lw.v_in_norm;
                o0 = self.p_attn_in[0];
                o1 = self.p_attn_in[1];
                o2 = self.p_attn_in[2];
                oh0 = self.p_attn_in_h[0];
                oh1 = self.p_attn_in_h[1];
                oh2 = self.p_attn_in_h[2];
                n_out = 3;
            } else if (v.is_global) {
                o0 = self.p_attn_in[0];
                o1 = self.p_attn_in[1];
                o2 = self.p_attn_in[2];
                n_out = 3;
            } else {
                o0 = self.p_mlp_in;
                n_out = 1;
            }

            cuda.squid_launch_fused_depth_norm(
                self.p_hidden,
                if (is_block_start) self.p_partial else null,
                self.p_blocks,
                block_count,
                if (l > 0) w.attn_queries[l - 1] else null,
                n0,
                n1,
                n2,
                o0,
                o1,
                o2,
                oh0,
                oh1,
                oh2,
                n_out,
                b_i32,
                self.stream,
            );

            if (use_prior) {
                const loc: usize = l - constants.loop_start_layer;
                const cp_q: [3][*]const f32 = .{
                    w.cross_pass_queries.? + (2 * loc) * constants.hidden_dim,
                    w.cross_pass_kv_queries.? + (2 * loc) * constants.hidden_dim,
                    w.cross_pass_kv_queries.? + (2 * loc + 1) * constants.hidden_dim,
                };
                const pnorms: [3]*const anyopaque = .{
                    (if (v.is_global) lw.q_in_norm else lw.attn_norm).?,
                    (if (v.is_global) lw.k_in_norm else lw.attn_norm).?,
                    (if (v.is_global) lw.v_in_norm else lw.attn_norm).?,
                };
                var cs: usize = 0;
                while (cs < 3) : (cs += 1) {
                    const x_in = if (v.is_global) self.p_attn_in[cs] else self.p_mlp_in;
                    cuda.squid_launch_prefill_controller_one(
                        x_in,
                        self.p_saved,
                        self.p_prior_last,
                        cp_q[cs],
                        &lw.ctrl[cs],
                        pnorms[cs],
                        self.p_attn_in[cs],
                        self.p_attn_in_h[cs],
                        self.p_ctrl_msg,
                        self.p_ctrl_cat_h,
                        self.p_ctrl_d,
                        self.p_ctrl_d_h,
                        self.p_ctrl_f,
                        self.p_ctrl_g,
                        self.p_w_f16,
                        b_i32,
                        self.stream,
                    );
                }
            }
            if (prof_on) {
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                const now = tiger.clock_monotonic_ns();
                t_pre += now - t_mark;
                t_mark = now;
            }

            // 2. BATCHED cuBLAS FP16 Tensor Core Attention Projections (B = chunk_len!)
            const in_qh = self.p_attn_in_h[0];
            const in_kh = if (distinct_inputs) self.p_attn_in_h[1] else self.p_attn_in_h[0];
            const in_vh = if (distinct_inputs) self.p_attn_in_h[2] else self.p_attn_in_h[0];
            cuda.squid_launch_prefill_gemm_h(&lw.w_qrgs, in_qh, self.p_qrgs, self.p_w_f16, b_i32, self.stream);
            cuda.squid_launch_prefill_gemm_h(&lw.w_k, in_kh, self.p_k_proj, self.p_w_f16, b_i32, self.stream);
            cuda.squid_launch_prefill_gemm_h(&lw.w_v, in_vh, self.p_v_proj, self.p_w_f16, b_i32, self.stream);
            if (prof_on) {
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                const now = tiger.clock_monotonic_ns();
                t_dense += now - t_mark;
                t_mark = now;
            }

            // 3. BATCHED Causal sconv + KV store + Blackwell Tensor Core FlashAttention!
            // Global layers: 1-shot batched B<=512 (Q_TOK=32 -> 96 queries/CTA, 128 CTAs = 1 wave!).
            // Local layers: B_sub<=256 (Q_TOK=16 -> 48 queries/CTA, 128 CTAs = 1 wave, 100% ring-safe with kv_cap=1280!).
            if (v.is_global) {
                cuda.squid_launch_prefill_global_sconv_prep_store(
                    self.p_qrgs,
                    self.p_k_proj,
                    self.p_v_proj,
                    in_kh,
                    in_vh,
                    lw.k_sconv_w.?,
                    lw.v_sconv_w.?,
                    lw.k_sconv_proj.?,
                    lw.v_sconv_proj.?,
                    self.k_ring[vi],
                    self.v_ring[vi],
                    lw.q_clip_scale.?,
                    lw.rel_clip_scale.?,
                    self.k_cache[vi].?,
                    self.v_cache[vi].?,
                    self.k_scale[vi],
                    self.v_scale[vi],
                    @intFromEnum(self.kv_format),
                    self.kv_cap[vi],
                    self.p_ctrl_d,
                    self.p_w_f16,
                    b_i32,
                    &self.p_pos_vec[0],
                    self.stream,
                );
                const share_bulk: bool = self.share_loop_kv and is_shared_loop_global_visit(vi);
                const bulk_vi: u32 = shared_bulk_visit_idx(vi);
                cuda.squid_launch_prefill_flash_attn_tc(
                    self.p_qrgs,
                    lw.rel_logits_proj.?,
                    self.k_cache[vi].?,
                    self.v_cache[vi].?,
                    self.k_scale[vi],
                    self.v_scale[vi],
                    if (share_bulk) self.k_cache[bulk_vi] else null,
                    if (share_bulk) self.v_cache[bulk_vi] else null,
                    if (share_bulk) self.k_scale[bulk_vi] else null,
                    if (share_bulk) self.v_scale[bulk_vi] else null,
                    if (share_bulk) self.kv_cap[bulk_vi] else 0,
                    @intFromEnum(self.kv_format),
                    self.p_attn_gated_h,
                    self.kv_cap[vi],
                    0,
                    b_i32,
                    &self.p_pos_vec[0],
                    self.stream,
                );
            } else {
                var off_u32: u32 = 0;
                while (off_u32 < chunk_len) {
                    const sub_b: u32 = @min(prefill_local_attn_sub, chunk_len - off_u32);
                    const off: usize = off_u32;
                    const d_pos_sub: *const i32 = &self.p_pos_vec[off / prefill_local_attn_sub];
                    const qrgs_sub = self.p_qrgs + off * constants.qrgs_out_dim;
                    const k_sub = self.p_k_proj + off * constants.kv_dim;
                    const v_sub = self.p_v_proj + off * constants.kv_dim;

                    cuda.squid_launch_prefill_local_sconv_prep_store(
                        qrgs_sub,
                        k_sub,
                        v_sub,
                        lw.k_sconv_w.?,
                        lw.v_sconv_w.?,
                        self.k_ring[vi],
                        self.v_ring[vi],
                        lw.q_clip_scale.?,
                        lw.rel_clip_scale.?,
                        self.k_cache[vi].?,
                        self.v_cache[vi].?,
                        self.k_scale[vi],
                        self.v_scale[vi],
                        @intFromEnum(self.local_kv_format),
                        self.kv_cap[vi],
                        @intCast(sub_b),
                        d_pos_sub,
                        self.stream,
                    );

                    cuda.squid_launch_prefill_flash_attn_tc(
                        qrgs_sub,
                        lw.rel_logits_proj.?,
                        self.k_cache[vi].?,
                        self.v_cache[vi].?,
                        self.k_scale[vi],
                        self.v_scale[vi],
                        null,
                        null,
                        null,
                        null,
                        0,
                        @intFromEnum(self.local_kv_format),
                        offset_f16_ptr(self.p_attn_gated_h, off * constants.query_dim),
                        self.kv_cap[vi],
                        constants.swa_window_tokens,
                        @intCast(sub_b),
                        d_pos_sub,
                        self.stream,
                    );
                    off_u32 += sub_b;
                }
            }
            if (prof_on) {
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                const now = tiger.clock_monotonic_ns();
                t_attn += now - t_mark;
                t_mark = now;
            }

            // 4. BATCHED cuBLAS FP16 Tensor Core O Projection (B = chunk_len!)
            cuda.squid_launch_prefill_gemm_h(&lw.w_o, self.p_attn_gated_h, self.p_o_proj, self.p_w_f16, b_i32, self.stream);
            if (prof_on) {
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                const now = tiger.clock_monotonic_ns();
                t_dense += now - t_mark;
                t_mark = now;
            }

            // 5. BATCHED Attn post sconv + residual + MLP depth-norm (+ optional MLP controller) (B = chunk_len!)
            const is_boundary: bool = (l % constants.block_layer_count == 0);
            const attn_abl = ablation_slice(w, false, vi);
            cuda.squid_launch_prefill_sconv_post_res(
                self.p_o_proj,
                0,
                lw.attn_sconv_w.?,
                self.attn_ring[vi],
                self.p_hidden,
                self.p_residual,
                null,
                self.p_blocks,
                self.p_partial,
                block_count,
                if (is_boundary) 1 else 0,
                b_i32,
                &self.p_pos_vec[0],
                attn_abl.r,
                attn_abl.d,
                attn_abl.p,
                self.stream,
            );
            if (is_boundary) block_count += 1;

            cuda.squid_launch_fused_depth_norm(
                self.p_residual,
                null,
                self.p_blocks,
                block_count,
                w.mlp_queries[l],
                if (use_prior) null else lw.mlp_norm,
                null,
                null,
                if (use_prior) self.p_mlp_in else self.p_mlp_normed,
                null,
                null,
                if (use_prior) null else self.p_mlp_normed_h,
                null,
                null,
                1,
                b_i32,
                self.stream,
            );

            if (use_prior) {
                const loc: usize = l - constants.loop_start_layer;
                cuda.squid_launch_prefill_controller_one(
                    self.p_mlp_in,
                    self.p_saved,
                    self.p_prior_last,
                    w.cross_pass_queries.? + (2 * loc + 1) * constants.hidden_dim,
                    &lw.ctrl[3],
                    lw.mlp_norm.?,
                    self.p_mlp_normed,
                    self.p_mlp_normed_h,
                    self.p_ctrl_msg,
                    self.p_ctrl_cat_h,
                    self.p_ctrl_d,
                    self.p_ctrl_d_h,
                    self.p_ctrl_f,
                    self.p_ctrl_g,
                    self.p_w_f16,
                    b_i32,
                    self.stream,
                );
            }
            if (prof_on) {
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                const now = tiger.clock_monotonic_ns();
                t_post += now - t_mark;
                t_mark = now;
            }

            // 6. BATCHED MoE Router (cuBLAS TC) + Counting Sort + Multi-Token MoE w13 & w2 (B = chunk_len!)
            const router_lw: cuda.CLinearWeight = if (w.mode == .nvfp4)
                lw.router_nvfp4
            else
                .{
                    .kind = @intFromEnum(constants.WeightKind.bf16),
                    .rows = constants.expert_count,
                    .cols = constants.hidden_dim,
                    .data = lw.router_w,
                };
            cuda.squid_launch_prefill_gemm_h(&router_lw, self.p_mlp_normed_h, self.p_router_logits, self.p_w_f16, b_i32, self.stream);
            cuda.squid_launch_prefill_route_and_sort(
                self.p_router_logits,
                lw.router_bias.?,
                self.p_route_ids,
                self.p_route_w,
                self.p_exp_offsets,
                self.p_sorted_tok,
                self.p_sorted_slot,
                self.p_sorted_w,
                b_i32,
                self.stream,
            );
            cuda.squid_launch_prefill_moe_gate_up_h(
                &lw.w13,
                self.p_mlp_normed_h,
                self.p_exp_offsets,
                self.p_sorted_tok,
                self.p_sorted_slot,
                self.p_moe_act_h,
                moe_scratch,
                b_i32,
                self.stream,
            );
            cuda.squid_launch_prefill_moe_down_h(
                &lw.w2,
                self.p_moe_act_h,
                self.p_exp_offsets,
                self.p_sorted_tok,
                self.p_sorted_slot,
                self.p_sorted_w,
                self.p_moe_slot_out,
                moe_scratch,
                b_i32,
                self.stream,
            );
            if (prof_on) {
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
                const now = tiger.clock_monotonic_ns();
                t_moe += now - t_mark;
                t_mark = now;
            }

            if (vi == 17 or vi == 29) {
                const mlp_abl = ablation_slice(w, true, vi);
                cuda.squid_launch_prefill_sconv_post_res(
                    self.p_moe_slot_out,
                    moe_is_slotted,
                    lw.mlp_sconv_w.?,
                    self.mlp_ring[vi],
                    self.p_residual,
                    self.p_hidden,
                    null,
                    null,
                    null,
                    0,
                    0,
                    b_i32,
                    &self.p_pos_vec[0],
                    mlp_abl.r,
                    mlp_abl.d,
                    mlp_abl.p,
                    self.stream,
                );
                const ref_pass: i32 = if (self.sample_params.loopcd_ref == 2) 2 else 1;
                if (std.math.isFinite(self.sample_params.loopcd_omega) and self.sample_params.loopcd_omega != 0.0 and ((vi == 17 and ref_pass == 1) or (vi == 29 and ref_pass == 2))) {
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2d_async(
                        @ptrCast(self.p_loopcd_ref),
                        @ptrCast(self.p_hidden),
                        b_usize * constants.hidden_dim * 4,
                        self.stream,
                    ));
                }
                prev_mlp_pending = false;
            } else {
                prev_mlp_pending = true;
            }
        }

        // Visit 47 final MLP post + DSpark commit
        const last_lw = &w.layers[self.schedule[constants.visit_count - 1].physical_layer];
        const last_mlp_abl = ablation_slice(w, true, constants.visit_count - 1);
        cuda.squid_launch_prefill_sconv_post_res(
            self.p_moe_slot_out,
            moe_is_slotted,
            last_lw.mlp_sconv_w.?,
            self.mlp_ring[constants.visit_count - 1],
            self.p_residual,
            self.p_hidden,
            null,
            null,
            null,
            0,
            0,
            b_i32,
            &self.p_pos_vec[0],
            last_mlp_abl.r,
            last_mlp_abl.d,
            last_mlp_abl.p,
            self.stream,
        );
        cuda.squid_launch_fused_depth_norm(
            self.p_hidden,
            null,
            self.p_blocks,
            block_count,
            w.output_query,
            w.final_norm,
            null,
            null,
            self.p_mlp_normed,
            null,
            null,
            null,
            null,
            null,
            1,
            b_i32,
            self.stream,
        );
        if (commit_dspark) {
            cuda.squid_launch_prefill_copy_taps(self.p_mlp_normed, self.p_taps, 3, b_i32, self.stream);
            self.launch_draft_commit_prefill(b_i32);
        }
        if (compute_last_lm) {
            cuda.squid_launch_lm_head_argmax(
                &w.unembed,
                self.p_mlp_normed + (b_usize - 1) * constants.hidden_dim,
                self.d_next_tokens,
                self.lm_logits,
                self.lm_blk_val,
                self.lm_blk_idx,
                self.d_sample_cfg,
                &self.p_pos_vec[8],
                null,
                null,
                null,
                null,
                null,
                constants.vocab_unpadded_count,
                1,
                self.stream,
            );
        }
        if (prof_on) {
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
            t_commit = tiger.clock_monotonic_ns() - t_mark;
            const tot_ms = @as(f64, @floatFromInt(t_pre + t_dense + t_attn + t_post + t_moe + t_commit)) / 1e6;
            tiger.print_stdout(
                "[prof-prefill B={d}] total={d:.2}ms ({d:.0} tok/s) | pre_sub={d:.2}ms dense_tc={d:.2}ms attn_sub={d:.2}ms post_sub={d:.2}ms moe={d:.2}ms commit={d:.2}ms\n",
                .{
                    chunk_len,
                    tot_ms,
                    @as(f64, @floatFromInt(chunk_len)) * 1000.0 / tot_ms,
                    @as(f64, @floatFromInt(t_pre)) / 1e6,
                    @as(f64, @floatFromInt(t_dense)) / 1e6,
                    @as(f64, @floatFromInt(t_attn)) / 1e6,
                    @as(f64, @floatFromInt(t_post)) / 1e6,
                    @as(f64, @floatFromInt(t_moe)) / 1e6,
                    @as(f64, @floatFromInt(t_commit)) / 1e6,
                },
            );
        }
        self.current_position += b_i32;
        if (self.expert_cache.enabled) {
            self.expert_cache.copy_touches_d2h_async(self.stream);
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
            self.expert_cache.process_prefill_chunk(w, chunk_len, self.stream);
        }
    }

    /// Long-context latency microbenchmark at simulated KV position `sim_pos`.
    pub fn bench_step_at_pos(self: *Engine, sim_pos_in: i32, num_drafts: u32, iterations: u32) f64 {
        tiger.assert(iterations > 0 and iterations <= 256);
        const w = self.weights.?;
        const use_mtp: bool = (num_drafts > 0 and self.has_drafter());
        const max_allowed: i32 = @as(i32, @intCast(self.context_tokens_max)) - @as(i32, @intCast(iterations * constants.mtp_block_size_max)) - 32;
        var sim_pos: i32 = sim_pos_in;
        if (sim_pos > max_allowed) sim_pos = tiger.max_i32(0, max_allowed);

        self.reset();
        if (self.lazy_kv_enabled) {
            self.ensure_global_kv_cap(@as(u32, @intCast(sim_pos)) + 256, 0);
        }

        // Zero-init all KV caches (global + local) so synthetic longctx reads are strictly finite (zero NaN)
        var vi: u32 = 0;
        while (vi < constants.visit_count) : (vi += 1) {
            const vfmt: constants.KVFormat = if (self.schedule[vi].is_global) self.kv_format else self.local_kv_format;
            const cap: u64 = @intCast(self.kv_cap[vi]);
            const data_bytes: usize = @intCast(switch (vfmt) {
                .bf16 => cap * constants.kv_dim * 2,
                .fp8 => cap * constants.kv_dim,
                .q4 => cap * (constants.kv_dim / 2),
            });
            tiger.assert_cuda(cuda.squid_cuda_memset_async(self.k_cache[vi].?, 0, data_bytes, self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memset_async(self.v_cache[vi].?, 0, data_bytes, self.stream));
            if (self.k_scale[vi]) |ks| {
                const scale_bytes: usize = @intCast(if (vfmt == .fp8)
                    cap * constants.kv_head_count * 2
                else
                    cap * constants.kv_q4_scales_per_token * 2);
                tiger.assert_cuda(cuda.squid_cuda_memset_async(ks, 0, scale_bytes, self.stream));
                tiger.assert_cuda(cuda.squid_cuda_memset_async(self.v_scale[vi].?, 0, scale_bytes, self.stream));
            }
        }
        if (use_mtp and w.dspark.loaded != 0) {
            const cap: u64 = @intCast(self.ds_kv_cap[1]);
            const data_bytes: usize = @intCast(switch (self.kv_format) {
                .bf16 => cap * constants.kv_dim * 2,
                .fp8 => cap * constants.kv_dim,
                .q4 => cap * (constants.kv_dim / 2),
            });
            tiger.assert_cuda(cuda.squid_cuda_memset_async(self.ds_k_cache[1].?, 0, data_bytes, self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memset_async(self.ds_v_cache[1].?, 0, data_bytes, self.stream));
            if (self.ds_k_scale[1]) |ks| {
                const scale_bytes: usize = @intCast(if (self.kv_format == .fp8)
                    cap * constants.kv_head_count * 2
                else
                    cap * constants.kv_q4_scales_per_token * 2);
                tiger.assert_cuda(cuda.squid_cuda_memset_async(ks, 0, scale_bytes, self.stream));
                tiger.assert_cuda(cuda.squid_cuda_memset_async(self.ds_v_scale[1].?, 0, scale_bytes, self.stream));
            }
        }

        const seed_tok: i32 = 150_000;
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(&seed_tok), @sizeOf(i32), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_anchor), @ptrCast(&seed_tok), @sizeOf(i32), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&sim_pos), @sizeOf(i32), self.stream));

        if (!use_mtp) self.ensure_b1_graph() else self.ensure_spec_graph(num_drafts);
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));

        if (self.cpu_moe_pool != null) cuda.squid_cpu_moe_wake(self.cpu_moe_pool);
        defer if (self.cpu_moe_pool != null) cuda.squid_cpu_moe_nap(self.cpu_moe_pool);

        const graph_exec = if (use_mtp) self.spec_graph_exec[num_drafts].? else self.b1_graph_exec.?;
        var warmup: u32 = 0;
        while (warmup < 4) : (warmup += 1) {
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&sim_pos), @sizeOf(i32), self.stream));
            tiger.assert_cuda(cuda.squid_cuda_graph_launch(graph_exec, self.stream));
        }
        tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));

        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&sim_pos), @sizeOf(i32), self.stream));
        var ev0: ?*anyopaque = null;
        var ev1: ?*anyopaque = null;
        tiger.assert_cuda(cuda.squid_cuda_event_create(&ev0, 0));
        tiger.assert_cuda(cuda.squid_cuda_event_create(&ev1, 0));
        defer tiger.assert_cuda(cuda.squid_cuda_event_destroy(ev0));
        defer tiger.assert_cuda(cuda.squid_cuda_event_destroy(ev1));

        tiger.assert_cuda(cuda.squid_cuda_event_record(ev0, self.stream));
        var it: u32 = 0;
        while (it < iterations) : (it += 1) {
            tiger.assert_cuda(cuda.squid_cuda_graph_launch(graph_exec, self.stream));
        }
        tiger.assert_cuda(cuda.squid_cuda_event_record(ev1, self.stream));
        tiger.assert_cuda(cuda.squid_cuda_event_sync(ev1));

        var elapsed_ms: f32 = 0.0;
        tiger.assert_cuda(cuda.squid_cuda_event_elapsed_ms(&elapsed_ms, ev0, ev1));
        return @as(f64, @floatCast(elapsed_ms)) / @as(f64, @floatFromInt(iterations));
    }

    fn alloc_kv_pair(
        self: *Engine,
        cap_tokens: u32,
        kv_format: constants.KVFormat,
        k_out: *?*anyopaque,
        v_out: *?*anyopaque,
        ks_out: *?*anyopaque,
        vs_out: *?*anyopaque,
    ) void {
        const cap: u64 = cap_tokens;
        switch (kv_format) {
            .bf16 => {
                const bytes = cap * constants.kv_dim * 2;
                k_out.* = self.arena.alloc_raw(bytes);
                v_out.* = self.arena.alloc_raw(bytes);
                ks_out.* = null;
                vs_out.* = null;
            },
            .fp8 => {
                const data_bytes = cap * constants.kv_dim;
                const scale_bytes = cap * constants.kv_head_count * 2;
                k_out.* = self.arena.alloc_raw(data_bytes);
                v_out.* = self.arena.alloc_raw(data_bytes);
                ks_out.* = self.arena.alloc_raw(scale_bytes);
                vs_out.* = self.arena.alloc_raw(scale_bytes);
            },
            .q4 => {
                const data_bytes = cap * (constants.kv_dim / 2);
                const scale_bytes = cap * constants.kv_q4_scales_per_token * 2;
                k_out.* = self.arena.alloc_raw(data_bytes);
                v_out.* = self.arena.alloc_raw(data_bytes);
                ks_out.* = self.arena.alloc_raw(scale_bytes);
                vs_out.* = self.arena.alloc_raw(scale_bytes);
            },
        }
    }

    pub const LogitsChunkCallbackFn = *const fn (context: *anyopaque, pos_offset: usize, chunk_logits: []const f32, count: usize) bool;

    /// Stream exact post-softcap FP32 logits in 8-token chunks (6.2 MiB host RAM regardless of context length!).
    pub fn eval_logits_streaming(
        self: *Engine,
        tokens: []const i32,
        chunk_buf: []f32,
        on_chunk: LogitsChunkCallbackFn,
        callback_context: *anyopaque,
    ) bool {
        const vocab: usize = constants.vocab_unpadded_count;
        tiger.assert(tokens.len > 0 and tokens.len < self.context_tokens_max);
        tiger.assert(chunk_buf.len >= constants.mtp_block_size_max * vocab);
        self.reset();

        const dump_cfg: cuda.CSampleConfig = .{ .inv_temp = -1.0, .top_p = 1.0, .top_k = 0, .pad = 0, .seed = 0 };
        const loopcd_h: cuda.CLoopCDConfig = .{
            .omega = if (std.math.isFinite(self.sample_params.loopcd_omega)) self.sample_params.loopcd_omega else 0.0,
            .ref_pass = if (self.sample_params.loopcd_ref == 2) 2 else 1,
        };
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_sample_cfg), @ptrCast(&dump_cfg), @sizeOf(cuda.CSampleConfig), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_loopcd_cfg), @ptrCast(&loopcd_h), @sizeOf(cuda.CLoopCDConfig), self.stream));
        defer {
            const zero_cfg: cuda.CSampleConfig = .{ .inv_temp = 0.0, .top_p = 1.0, .top_k = 0, .pad = 0, .seed = 0 };
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_sample_cfg), @ptrCast(&zero_cfg), @sizeOf(cuda.CSampleConfig), self.stream));
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
        }

        if (self.cpu_moe_pool != null) cuda.squid_cpu_moe_wake(self.cpu_moe_pool);
        defer if (self.cpu_moe_pool != null) cuda.squid_cpu_moe_nap(self.cpu_moe_pool);

        var i: usize = 0;
        while (i < tokens.len) {
            const batch: usize = @min(@as(usize, constants.mtp_block_size_max), tokens.len - i);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(tokens[i..].ptr), batch * @sizeOf(i32), self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&self.current_position), @sizeOf(i32), self.stream));
            self.record_target_forward(@intCast(batch), false, true, false, true);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(
                @ptrCast(chunk_buf.ptr),
                @ptrCast(self.lm_logits),
                batch * vocab * @sizeOf(f32),
                self.stream,
            ));
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
            self.current_position += @intCast(batch);
            if (!on_chunk(callback_context, i, chunk_buf[0 .. batch * vocab], batch)) return false;
            i += batch;
        }
        return true;
    }

    /// Evaluate exact post-softcap FP32 logits [tokens.len, VOCAB_UNPADDED] for KLD / PPL quality eval.
    pub fn eval_logits_chunked(self: *Engine, tokens: []const i32, out_logits_host: []f32) void {
        const vocab: usize = constants.vocab_unpadded_count;
        tiger.assert(tokens.len > 0 and tokens.len < self.context_tokens_max);
        tiger.assert(out_logits_host.len >= tokens.len * vocab);
        self.reset();

        const dump_cfg: cuda.CSampleConfig = .{ .inv_temp = -1.0, .top_p = 1.0, .top_k = 0, .pad = 0, .seed = 0 };
        const loopcd_h: cuda.CLoopCDConfig = .{
            .omega = if (std.math.isFinite(self.sample_params.loopcd_omega)) self.sample_params.loopcd_omega else 0.0,
            .ref_pass = if (self.sample_params.loopcd_ref == 2) 2 else 1,
        };
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_sample_cfg), @ptrCast(&dump_cfg), @sizeOf(cuda.CSampleConfig), self.stream));
        tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_loopcd_cfg), @ptrCast(&loopcd_h), @sizeOf(cuda.CLoopCDConfig), self.stream));
        defer {
            const zero_cfg: cuda.CSampleConfig = .{ .inv_temp = 0.0, .top_p = 1.0, .top_k = 0, .pad = 0, .seed = 0 };
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_sample_cfg), @ptrCast(&zero_cfg), @sizeOf(cuda.CSampleConfig), self.stream));
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
        }

        if (self.cpu_moe_pool != null) cuda.squid_cpu_moe_wake(self.cpu_moe_pool);
        defer if (self.cpu_moe_pool != null) cuda.squid_cpu_moe_nap(self.cpu_moe_pool);

        var i: usize = 0;
        while (i < tokens.len) {
            const batch: usize = @min(@as(usize, constants.mtp_block_size_max), tokens.len - i);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_tokens), @ptrCast(tokens[i..].ptr), batch * @sizeOf(i32), self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_h2d_async(@ptrCast(self.d_pos), @ptrCast(&self.current_position), @sizeOf(i32), self.stream));
            self.record_target_forward(@intCast(batch), false, true, false, true);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(
                @ptrCast(out_logits_host[i * vocab ..].ptr),
                @ptrCast(self.lm_logits),
                batch * vocab * @sizeOf(f32),
                self.stream,
            ));
            tiger.assert_cuda(cuda.squid_cuda_stream_sync(self.stream));
            self.current_position += @intCast(batch);
            i += batch;
        }
    }

    fn record_target_forward(self: *Engine, batch_size: i32, commit_dspark: bool, compute_lm_head: bool, is_verify: bool, use_cpu_moe: bool) void {
        tiger.assert(batch_size >= 1 and batch_size <= constants.mtp_block_size_max);
        const w = self.weights.?;
        const b_usize: usize = @intCast(batch_size);
        // Cached dual-path MoE kernels write slotted [B, TOP_K, HIDDEN] into self.moe_slot_out;
        // upstream TC moe_down_tc_kernel sums all 8 expert slots in registers into self.moe_down.
        const moe_slotted: u8 = if (self.expert_cache.enabled) 1 else 0;
        const moe_out_ptr: [*]f32 = if (moe_slotted != 0) self.moe_slot_out else self.moe_down;

        const prof_dec: bool = (!self.use_graphs and compute_lm_head and tiger.getenv("SQUID_PROF_DECODE") != null);
        // Zero-host-sync GPU hardware event profiler (preserves full PDL & CPU-GPU overlap!)
        const ProfEvents = struct {
            ev: [512]?*anyopaque = @splat(null),
            tag: [512]u8 = @splat(0),
            n: usize = 0,
            fn start(p: *@This(), stream: ?*anyopaque) void {
                var e: ?*anyopaque = null;
                tiger.assert_cuda(cuda.squid_cuda_event_create(&e, 0));
                tiger.assert_cuda(cuda.squid_cuda_event_record(e, stream));
                p.ev[0] = e;
                p.n = 1;
            }
            fn mark(p: *@This(), stream: ?*anyopaque, stage: u8) void {
                if (p.n >= p.ev.len) return;
                var e: ?*anyopaque = null;
                tiger.assert_cuda(cuda.squid_cuda_event_create(&e, 0));
                tiger.assert_cuda(cuda.squid_cuda_event_record(e, stream));
                p.ev[p.n] = e;
                p.tag[p.n] = stage;
                p.n += 1;
            }
            fn finish(p: *@This(), stream: ?*anyopaque, b_sz: i32, pos: i32) void {
                tiger.assert_cuda(cuda.squid_cuda_stream_sync(stream));
                var ms: [12]f64 = @splat(0.0);
                var i: usize = 1;
                while (i < p.n) : (i += 1) {
                    var dt: f32 = 0.0;
                    tiger.assert_cuda(cuda.squid_cuda_event_elapsed_ms(&dt, p.ev[i - 1], p.ev[i]));
                    if (dt > 0.0) ms[p.tag[i]] += @floatCast(dt);
                }
                var tot: f32 = 0.0;
                if (p.n >= 2) {
                    tiger.assert_cuda(cuda.squid_cuda_event_elapsed_ms(&tot, p.ev[0], p.ev[p.n - 1]));
                }
                i = 0;
                while (i < p.n) : (i += 1) {
                    if (p.ev[i]) |e| tiger.assert_cuda(cuda.squid_cuda_event_destroy(e));
                }
                tiger.print_stdout(
                    "[prof-dec] B={d} pos={d} | tot={d:.2}ms | emb={d:.2} ctrl={d:.2} dense={d:.2} aloc={d:.2} aglob={d:.2} rtr={d:.2} cdisp={d:.2} mgu={d:.2} mdn={d:.2} cmerge={d:.2} dscmt={d:.2} lm={d:.2}\n",
                    .{ b_sz, pos, tot, ms[0], ms[1], ms[2], ms[3], ms[4], ms[5], ms[6], ms[7], ms[8], ms[9], ms[10], ms[11] },
                );
            }
        };
        var pe: ProfEvents = .{};
        if (prof_dec) pe.start(self.stream);

        cuda.squid_launch_embed_norm(w.embed.?, w.embed_norm.?, self.d_tokens, self.hidden, batch_size, self.stream);
        if (self.active_images.len > 0 and self.prefill_cur_prompt_pos != std.math.maxInt(u32)) {
            self.inject_active_images(self.hidden, self.prefill_cur_prompt_pos, @intCast(batch_size));
        }
        if (prof_dec) pe.mark(self.stream, 0);

        var block_count: i32 = 0;
        var has_prior: bool = false;
        var prev_mlp_pending: bool = false;

        var vi: u32 = 0;
        while (vi < constants.visit_count) : (vi += 1) {
            const v = self.schedule[vi];
            const l: u32 = v.physical_layer;
            const lw: *const weights_mod.LayerWeights = &w.layers[l];

            var pre_tap_out: ?[*]f32 = null;
            if (v.is_loop and l == constants.loop_start_layer) {
                if (v.pass_index == 0) {
                    pre_tap_out = self.prelude;
                } else {
                    cuda.squid_launch_extract_block(self.blocks, 4, 2, self.saved, batch_size, self.stream);
                    cuda.squid_launch_rmsnorm(self.hidden, null, self.prior_last, batch_size, constants.hidden_dim, constants.hidden_dim, constants.rms_eps, self.stream);
                    tiger.assert_cuda(cuda.squid_cuda_memcpy_d2d_async(@ptrCast(self.hidden), @ptrCast(self.prelude), b_usize * constants.hidden_dim * 4, self.stream));
                    block_count = 1;
                    has_prior = true;
                }
            }
            const use_prior: bool = v.is_loop and has_prior;

            if (commit_dspark) {
                if (vi == constants.mtp_target_visits[0]) {
                    pre_tap_out = self.taps;
                } else if (vi == constants.mtp_target_visits[1]) {
                    pre_tap_out = self.taps + b_usize * constants.hidden_dim;
                } else if (vi == constants.mtp_target_visits[2]) {
                    pre_tap_out = self.taps + 2 * b_usize * constants.hidden_dim;
                }
            }

            const distinct_inputs: bool = v.is_global or use_prior;
            const partial_dst: ?[*]f32 = if (l % constants.block_layer_count == 0) self.partial else null;
            const use_half_dense: bool = (lw.w_qrgs.kind != @intFromEnum(constants.WeightKind.bf16));

            var n0: ?*const anyopaque = null;
            var n1: ?*const anyopaque = null;
            var n2: ?*const anyopaque = null;
            var o0: ?[*]f32 = null;
            var o1: ?[*]f32 = null;
            var o2: ?[*]f32 = null;
            var oh0: ?*anyopaque = null;
            var oh1: ?*anyopaque = null;
            var oh2: ?*anyopaque = null;
            var n_out: i32 = 1;

            if (!distinct_inputs) {
                n0 = lw.attn_norm;
                o0 = self.attn_in[0];
                oh0 = if (use_half_dense) self.attn_in_h[0] else null;
                n_out = 1;
            } else if (v.is_global and !use_prior) {
                n0 = lw.q_in_norm;
                n1 = lw.k_in_norm;
                n2 = lw.v_in_norm;
                o0 = self.attn_in[0];
                o1 = self.attn_in[1];
                o2 = self.attn_in[2];
                oh0 = if (use_half_dense) self.attn_in_h[0] else null;
                oh1 = if (use_half_dense) self.attn_in_h[1] else null;
                oh2 = if (use_half_dense) self.attn_in_h[2] else null;
                n_out = 3;
            } else if (v.is_global) {
                o0 = self.attn_in[0];
                o1 = self.attn_in[1];
                o2 = self.attn_in[2];
                n_out = 3;
            } else {
                o0 = self.mlp_in;
                n_out = 1;
            }

            if (prev_mlp_pending) {
                const prev_lw: *const weights_mod.LayerWeights = &w.layers[self.schedule[vi - 1].physical_layer];
                const prev_abl = ablation_slice(w, true, vi - 1);
                cuda.squid_launch_mega_mlp_post_next_depth_norm(
                    moe_out_ptr,
                    moe_slotted,
                    prev_lw.mlp_sconv_w.?,
                    self.mlp_ring[vi - 1],
                    self.residual,
                    self.hidden,
                    pre_tap_out,
                    null,
                    partial_dst,
                    self.blocks,
                    block_count,
                    w.attn_queries[l - 1].?,
                    n0,
                    n1,
                    n2,
                    o0,
                    o1,
                    o2,
                    oh0,
                    oh1,
                    oh2,
                    n_out,
                    batch_size,
                    self.d_pos,
                    prev_abl.r,
                    prev_abl.d,
                    prev_abl.p,
                    if (vi == 42) self.loopcd_h1 else null,
                    if (vi == 42) self.loopcd_h2 else null,
                    if (vi == 42) self.d_loopcd_cfg else null,
                    self.stream,
                );
                prev_mlp_pending = false;
            } else {
                cuda.squid_launch_fused_depth_norm(
                    self.hidden,
                    partial_dst,
                    self.blocks,
                    block_count,
                    if (l > 0) w.attn_queries[l - 1] else null,
                    n0,
                    n1,
                    n2,
                    o0,
                    o1,
                    o2,
                    oh0,
                    oh1,
                    oh2,
                    n_out,
                    batch_size,
                    self.stream,
                );
            }

            if (use_prior) {
                const loc: usize = l - constants.loop_start_layer;
                const xs: [3][*]f32 = .{
                    if (v.is_global) self.attn_in[0] else self.mlp_in,
                    if (v.is_global) self.attn_in[1] else self.mlp_in,
                    if (v.is_global) self.attn_in[2] else self.mlp_in,
                };
                const outs: [3][*]f32 = .{ self.attn_in[0], self.attn_in[1], self.attn_in[2] };
                const outs_h: [3]?*anyopaque = .{ self.attn_in_h[0], self.attn_in_h[1], self.attn_in_h[2] };
                const cp_q: [3]?[*]const f32 = .{
                    w.cross_pass_queries.? + (2 * loc) * constants.hidden_dim,
                    w.cross_pass_kv_queries.? + (2 * loc) * constants.hidden_dim,
                    w.cross_pass_kv_queries.? + (2 * loc + 1) * constants.hidden_dim,
                };
                const cws: [3]?*const cuda.CControllerWeights = .{ &lw.ctrl[0], &lw.ctrl[1], &lw.ctrl[2] };
                const pnorms: [3]?*const anyopaque = .{
                    if (v.is_global) lw.q_in_norm else lw.attn_norm,
                    if (v.is_global) lw.k_in_norm else lw.attn_norm,
                    if (v.is_global) lw.v_in_norm else lw.attn_norm,
                };
                if (w.mode == .nvfp4) {
                    cuda.squid_launch_controller_mega_nvfp4(
                        &xs,
                        self.saved,
                        self.prior_last,
                        &cp_q,
                        &cws,
                        &pnorms,
                        &outs,
                        if (use_half_dense) &outs_h else null,
                        3,
                        batch_size,
                        self.stream,
                    );
                } else {
                    cuda.squid_launch_controller_merge_batched(
                        &xs,
                        self.saved,
                        self.prior_last,
                        &cp_q,
                        &cws,
                        &pnorms,
                        &outs,
                        if (use_half_dense) &outs_h else null,
                        3,
                        self.ctrl_msg,
                        self.ctrl_cat,
                        self.ctrl_d,
                        batch_size,
                        self.stream,
                    );
                }
            }

            const in_q = self.attn_in[0];
            const in_k = if (distinct_inputs) self.attn_in[1] else self.attn_in[0];
            const in_v = if (distinct_inputs) self.attn_in[2] else self.attn_in[0];
            const in_qh = self.attn_in_h[0];
            const in_kh = if (distinct_inputs) self.attn_in_h[1] else self.attn_in_h[0];
            const in_vh = if (distinct_inputs) self.attn_in_h[2] else self.attn_in_h[0];

            if (prof_dec) pe.mark(self.stream, 1);
            if (lw.w_qrgs.kind != @intFromEnum(constants.WeightKind.bf16)) {
                cuda.squid_launch_qkvrg_fused(&lw.w_qrgs, &lw.w_k, &lw.w_v, in_qh, in_kh, in_vh, self.qrgs, self.k_proj, self.v_proj, batch_size, self.stream);
            } else {
                cuda.squid_launch_linear(&lw.w_qrgs, in_q, self.qrgs, batch_size, 0, self.stream);
                cuda.squid_launch_linear(&lw.w_k, in_k, self.k_proj, batch_size, 0, self.stream);
                cuda.squid_launch_linear(&lw.w_v, in_v, self.v_proj, batch_size, 0, self.stream);
            }
            if (prof_dec) pe.mark(self.stream, 2);

            const share_bulk: bool = v.is_global and self.share_loop_kv and is_shared_loop_global_visit(vi);
            const bulk_vi: u32 = shared_bulk_visit_idx(vi);
            cuda.squid_launch_attn_cluster_decode(
                self.qrgs,
                self.k_proj,
                self.v_proj,
                in_k,
                in_v,
                lw.k_sconv_w.?,
                lw.v_sconv_w.?,
                if (v.is_global) lw.k_sconv_proj else null,
                if (v.is_global) lw.v_sconv_proj else null,
                self.k_ring[vi],
                self.v_ring[vi],
                lw.q_clip_scale.?,
                lw.rel_clip_scale.?,
                lw.rel_logits_proj.?,
                self.k_cache[vi].?,
                self.v_cache[vi].?,
                self.k_scale[vi],
                self.v_scale[vi],
                if (share_bulk) self.k_cache[bulk_vi] else null,
                if (share_bulk) self.v_cache[bulk_vi] else null,
                if (share_bulk) self.k_scale[bulk_vi] else null,
                if (share_bulk) self.v_scale[bulk_vi] else null,
                if (share_bulk) self.kv_cap[bulk_vi] else 0,
                if (v.is_global) @intFromEnum(self.kv_format) else @intFromEnum(self.local_kv_format),
                self.split_buf,
                if (use_half_dense) null else self.attn_gated,
                if (use_half_dense) self.attn_gated_h else null,
                self.kv_cap[vi],
                if (v.is_global) 1 else 0,
                batch_size,
                self.d_pos,
                self.stream,
            );
            if (prof_dec) pe.mark(self.stream, if (v.is_global) 4 else 3);

            if (use_half_dense) {
                cuda.squid_launch_linear_h(&lw.w_o, self.attn_gated_h, self.o_proj, batch_size, 0, self.stream);
            } else {
                cuda.squid_launch_linear(&lw.w_o, self.attn_gated, self.o_proj, batch_size, 0, self.stream);
            }
            if (prof_dec) pe.mark(self.stream, 2);

            const is_boundary: bool = (l % constants.block_layer_count == 0);
            const attn_abl = ablation_slice(w, false, vi);
            cuda.squid_launch_mega_attn_post_mlp_in(
                self.o_proj,
                lw.attn_sconv_w.?,
                self.attn_ring[vi],
                self.hidden,
                self.partial,
                self.blocks,
                block_count,
                if (is_boundary) 1 else 0,
                self.residual,
                w.mlp_queries[l].?,
                if (use_prior) null else lw.mlp_norm,
                if (use_prior) self.mlp_in else self.mlp_normed,
                if (use_prior) null else self.mlp_normed_h,
                batch_size,
                self.d_pos,
                attn_abl.r,
                attn_abl.d,
                attn_abl.p,
                self.stream,
            );
            if (is_boundary) block_count += 1;

            if (use_prior) {
                const loc: usize = l - constants.loop_start_layer;
                const xs1: [1][*]f32 = .{self.mlp_in};
                const outs1: [1][*]f32 = .{self.mlp_normed};
                const outs_h1: [1]?*anyopaque = .{self.mlp_normed_h};
                const cp_q1: [3]?[*]const f32 = .{ w.cross_pass_queries.? + (2 * loc + 1) * constants.hidden_dim, null, null };
                const cws1: [3]?*const cuda.CControllerWeights = .{ &lw.ctrl[3], null, null };
                const pnorms1: [3]?*const anyopaque = .{ lw.mlp_norm, null, null };
                if (w.mode == .nvfp4) {
                    cuda.squid_launch_controller_mega_nvfp4(&xs1, self.saved, self.prior_last, &cp_q1, &cws1, &pnorms1, &outs1, &outs_h1, 1, batch_size, self.stream);
                } else {
                    cuda.squid_launch_controller_merge_batched(&xs1, self.saved, self.prior_last, &cp_q1, &cws1, &pnorms1, &outs1, &outs_h1, 1, self.ctrl_msg, self.ctrl_cat, self.ctrl_d, batch_size, self.stream);
                }
            }

            if (prof_dec) pe.mark(self.stream, 1);
            const route_groups: ?*anyopaque = if (self.expert_cache.enabled and batch_size > 1) self.exp_groups else null;
            const active_cpu_state: ?*anyopaque = if (use_cpu_moe and self.cpu_moe_pool != null and self.expert_cache.enabled) self.d_cpu_state else null;
            const fused_slot_map: ?[*]const i32 = if (active_cpu_state != null) lw.w13.slot_map else null;
            const fused_bell: ?*anyopaque = if (active_cpu_state != null) self.d_cpu_bell else null;
            if (w.mode == .nvfp4) {
                cuda.squid_launch_route_topk_nvfp4(
                    self.mlp_normed_h,
                    &lw.router_nvfp4,
                    lw.router_bias.?,
                    self.router_logits,
                    self.route_ids,
                    self.route_w,
                    route_groups,
                    fused_slot_map,
                    @intCast(l),
                    fused_bell,
                    active_cpu_state,
                    batch_size,
                    self.stream,
                );
            } else {
                cuda.squid_launch_route_topk(
                    self.mlp_normed,
                    lw.router_w.?,
                    lw.router_bias.?,
                    self.router_logits,
                    self.route_ids,
                    self.route_w,
                    route_groups,
                    fused_slot_map,
                    @intCast(l),
                    self.mlp_normed_h,
                    fused_bell,
                    active_cpu_state,
                    batch_size,
                    self.stream,
                );
            }
            if (prof_dec) pe.mark(self.stream, 5);
            const is_loop_u8: u8 = if (v.is_loop) 1 else 0;
            cuda.squid_launch_moe_gate_up_h(&lw.w13, self.mlp_normed_h, self.route_ids, self.exp_groups, active_cpu_state, self.moe_act_h, batch_size, is_loop_u8, self.stream);
            if (prof_dec) pe.mark(self.stream, 7);
            cuda.squid_launch_moe_down_h(&lw.w2, self.moe_act_h, self.route_ids, self.route_w, self.exp_groups, active_cpu_state, moe_out_ptr, batch_size, is_loop_u8, self.stream);
            if (prof_dec) pe.mark(self.stream, 8);
            if (active_cpu_state != null) {
                cuda.squid_launch_moe_cpu_merge(self.d_cpu_bell, active_cpu_state, moe_out_ptr, self.stream);
                if (prof_dec) pe.mark(self.stream, 9);
            }

            if (vi == 17 or vi == 29) {
                const mlp_abl = ablation_slice(w, true, vi);
                cuda.squid_launch_mega_mlp_post_res(
                    moe_out_ptr,
                    moe_slotted,
                    lw.mlp_sconv_w.?,
                    self.mlp_ring[vi],
                    self.residual,
                    self.hidden,
                    if (vi == 17) self.loopcd_h1 else self.loopcd_h2,
                    batch_size,
                    self.d_pos,
                    mlp_abl.r,
                    mlp_abl.d,
                    mlp_abl.p,
                    self.stream,
                );
                prev_mlp_pending = false;
            } else {
                prev_mlp_pending = true;
            }
        }

        // Visit 47 final MLP post + output depth attention + final norm (+ tap 3)
        const last_mlp_abl = ablation_slice(w, true, constants.visit_count - 1);
        cuda.squid_launch_mega_mlp_post_next_depth_norm(
            moe_out_ptr,
            moe_slotted,
            w.layers[self.schedule[constants.visit_count - 1].physical_layer].mlp_sconv_w.?,
            self.mlp_ring[constants.visit_count - 1],
            self.residual,
            self.hidden,
            null,
            if (commit_dspark) (self.taps + 3 * b_usize * constants.hidden_dim) else null,
            null,
            self.blocks,
            block_count,
            w.output_query.?,
            w.final_norm,
            null,
            null,
            self.mlp_normed,
            null,
            null,
            null,
            null,
            null,
            1,
            batch_size,
            self.d_pos,
            last_mlp_abl.r,
            last_mlp_abl.d,
            last_mlp_abl.p,
            null,
            null,
            null,
            self.stream,
        );

        // Overlap dspark_commit on aux_stream concurrently with lm_head_argmax on stream!
        if (prof_dec) pe.mark(self.stream, 1);
        if (compute_lm_head) {
            if (commit_dspark) {
                if (prof_dec) {
                    self.launch_draft_commit(batch_size, self.stream);
                    pe.mark(self.stream, 10);
                } else {
                    tiger.assert_cuda(cuda.squid_cuda_event_record(self.fork_event, self.stream));
                    tiger.assert_cuda(cuda.squid_cuda_stream_wait_event(self.aux_stream, self.fork_event));
                    self.launch_draft_commit(batch_size, self.aux_stream);
                    tiger.assert_cuda(cuda.squid_cuda_event_record(self.join_event, self.aux_stream));
                }
            }
            cuda.squid_launch_lm_head_argmax(
                &w.unembed,
                self.mlp_normed,
                self.d_next_tokens,
                self.lm_logits,
                self.lm_blk_val,
                self.lm_blk_idx,
                self.d_sample_cfg,
                self.d_pos,
                if (is_verify) self.d_drafts else null,
                if (is_verify) self.d_draft_probs else null,
                if (is_verify) self.d_draft_q_sel else null,
                if (is_verify) self.d_draft_is_delta else null,
                if (is_verify) w.dspark.inv_draft_vocab_ids else null,
                self.verify_q_vocab(),
                batch_size,
                self.stream,
            );
            if (commit_dspark and !prof_dec) {
                tiger.assert_cuda(cuda.squid_cuda_stream_wait_event(self.stream, self.join_event));
            }
            if (prof_dec) {
                pe.mark(self.stream, 11);
                pe.finish(self.stream, batch_size, self.current_position);
            }
        } else if (commit_dspark) {
            self.launch_draft_commit(batch_size, self.stream);
        }
    }

    fn has_drafter(self: *const Engine) bool {
        return self.weights.?.dspark.loaded != 0 or self.dflash != null;
    }

    /// Width of the dense q rows the verifier reads (inv vocab is null for DFlash2: identity).
    fn verify_q_vocab(self: *const Engine) i32 {
        return if (self.dflash != null) cuda.squid_dflash_q_vocab() else self.weights.?.dspark.draft_vocab_size;
    }

    /// Draft up to 7 tokens after d_anchor at d_pos into d_drafts (DSpark or DFlash2).
    fn launch_drafter(self: *Engine, num_drafts: u32, conf: ?[*]f32, stream: ?*anyopaque) void {
        const w = self.weights.?;
        if (self.dflash) |d| {
            // DFlash2 always drafts the full block of 7; shorter verify widths use the prefix.
            cuda.squid_dflash_draft(d, w.embed.?, w.embed_norm.?, &w.unembed, self.d_anchor, self.d_pos, self.d_sample_cfg, self.d_drafts, conf, self.d_draft_q_sel, self.d_draft_is_delta, stream);
            return;
        }
        const ds_ks_const: [constants.mtp_layer_count]?*const anyopaque = .{ self.ds_k_scale[0], self.ds_k_scale[1], self.ds_k_scale[2] };
        const ds_vs_const: [constants.mtp_layer_count]?*const anyopaque = .{ self.ds_v_scale[0], self.ds_v_scale[1], self.ds_v_scale[2] };
        cuda.squid_launch_dspark_draft(
            w.embed.?,
            w.embed_norm.?,
            &w.dspark,
            self.d_anchor,
            self.d_pos,
            @intCast(num_drafts),
            &self.ds_k_cache,
            &self.ds_v_cache,
            &ds_ks_const,
            &ds_vs_const,
            &self.ds_kv_cap,
            @intFromEnum(self.kv_format),
            self.split_buf,
            self.ds_f_ring.?,
            self.ds_ws,
            self.d_drafts,
            conf,
            self.d_sample_cfg,
            self.d_draft_probs,
            self.d_draft_q_sel,
            self.d_draft_is_delta,
            stream,
        );
    }

    /// Commit the target taps of `batch_size` rows at d_pos into the drafter context.
    fn launch_draft_commit(self: *Engine, batch_size: i32, stream: ?*anyopaque) void {
        if (self.dflash) |d| {
            cuda.squid_dflash_commit(d, self.taps, batch_size, self.d_pos, stream);
            return;
        }
        const w = self.weights.?;
        cuda.squid_launch_dspark_commit(
            &w.dspark,
            self.taps,
            &self.ds_k_cache,
            &self.ds_v_cache,
            &self.ds_k_scale,
            &self.ds_v_scale,
            &self.ds_kv_cap,
            @intFromEnum(self.kv_format),
            self.ds_f_ring.?,
            self.ds_mix,
            self.ds_kv,
            batch_size,
            self.d_pos,
            stream,
        );
    }

    fn launch_draft_commit_prefill(self: *Engine, b_i32: i32) void {
        if (self.dflash) |d| {
            cuda.squid_dflash_commit_prefill(d, self.p_taps, b_i32, &self.p_pos_vec[0], self.stream);
            return;
        }
        const w = self.weights.?;
        cuda.squid_launch_prefill_dspark_commit(
            &w.dspark,
            self.p_taps,
            &self.ds_k_cache,
            &self.ds_v_cache,
            &self.ds_k_scale,
            &self.ds_v_scale,
            &self.ds_kv_cap,
            @intFromEnum(self.kv_format),
            self.ds_f_ring.?,
            self.p_attn_in_h[0],
            self.p_attn_in_h[1],
            self.p_attn_in_h[2],
            self.p_qrgs,
            self.p_w_f16,
            b_i32,
            &self.p_pos_vec[0],
            self.stream,
        );
    }

    fn ensure_b1_graph(self: *Engine) void {
        if (self.b1_graph_exec != null or !self.use_graphs) return;
        tiger.assert_cuda(cuda.squid_cuda_graph_begin(self.stream));
        self.expert_cache.record_zero_touches(self.stream);
        self.record_target_forward(1, false, true, false, true);
        cuda.squid_launch_inc_pos_and_copy_tok(self.d_pos, &self.d_tokens[0], &self.d_next_tokens[0], self.stream);
        tiger.assert_cuda(cuda.squid_cuda_graph_end_instantiate(self.stream, &self.b1_graph_exec));
        tiger.assert(self.b1_graph_exec != null);
    }

    fn ensure_prefill_b8_graph(self: *Engine, commit_dspark: bool) void {
        const slot: usize = if (commit_dspark) 1 else 0;
        if (self.prefill_b8_graph_exec[slot] != null or !self.use_graphs) return;
        tiger.assert_cuda(cuda.squid_cuda_graph_begin(self.stream));
        self.record_target_forward(constants.mtp_block_size_max, commit_dspark, false, false, false);
        cuda.squid_launch_inc_pos_by(self.d_pos, constants.mtp_block_size_max, self.stream);
        tiger.assert_cuda(cuda.squid_cuda_graph_end_instantiate(self.stream, &self.prefill_b8_graph_exec[slot]));
        tiger.assert(self.prefill_b8_graph_exec[slot] != null);
    }

    fn ensure_spec_graph(self: *Engine, num_drafts: u32) void {
        tiger.assert(num_drafts >= 1 and num_drafts <= constants.mtp_draft_count_max);
        if (self.spec_graph_exec[num_drafts] != null or !self.use_graphs) return;
        const batch: i32 = @intCast(num_drafts + 1);

        tiger.assert_cuda(cuda.squid_cuda_graph_begin(self.stream));
        self.launch_drafter(num_drafts, null, self.stream);
        cuda.squid_launch_assemble_verify_tokens(self.d_anchor, self.d_drafts, self.d_tokens, @intCast(num_drafts), self.stream);
        self.expert_cache.record_zero_touches(self.stream);
        self.record_target_forward(batch, true, true, true, true);
        cuda.squid_launch_spec_verify(self.d_next_tokens, self.d_drafts, batch, self.d_accepted, self.d_num_acc, self.d_pos, self.d_anchor, self.stream);
        tiger.assert_cuda(cuda.squid_cuda_graph_end_instantiate(self.stream, &self.spec_graph_exec[num_drafts]));
        tiger.assert(self.spec_graph_exec[num_drafts] != null);
    }

    fn ensure_adaptive_graphs(self: *Engine) void {
        if (!self.use_graphs) return;
        const w = self.weights.?;

        if (self.draft_graph_exec == null) {
            tiger.assert_cuda(cuda.squid_cuda_graph_begin(self.stream));
            self.launch_drafter(constants.mtp_draft_count_max, self.d_draft_conf, self.stream);
            tiger.assert_cuda(cuda.squid_cuda_graph_end_instantiate(self.stream, &self.draft_graph_exec));
            tiger.assert(self.draft_graph_exec != null);
        }

        if (self.verify_b8_graph_exec == null) {
            tiger.assert_cuda(cuda.squid_cuda_graph_begin(self.stream));
            cuda.squid_launch_assemble_verify_tokens(self.d_anchor, self.d_drafts, self.d_tokens, constants.mtp_draft_count_max, self.stream);
            self.expert_cache.record_zero_touches(self.stream);
            self.record_target_forward(constants.mtp_block_size_max, true, true, true, true);
            cuda.squid_launch_spec_verify(self.d_next_tokens, self.d_drafts, constants.mtp_block_size_max, self.d_accepted, self.d_num_acc, self.d_pos, self.d_anchor, self.stream);
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.h_num_accepted.?), @ptrCast(self.d_num_acc), @sizeOf(i32), self.stream));
            tiger.assert_cuda(cuda.squid_cuda_memcpy_d2h_async(@ptrCast(self.h_accepted.?), @ptrCast(self.d_accepted), constants.mtp_block_size_max * @sizeOf(i32), self.stream));
            tiger.assert_cuda(cuda.squid_cuda_graph_end_instantiate(self.stream, &self.verify_b8_graph_exec));
            tiger.assert(self.verify_b8_graph_exec != null);
        }

        if (self.adaptive_graph != null and self.adaptive_graph_threshold == self.spec_threshold) return;
        if (self.adaptive_graph) |old| {
            tiger.assert_cuda(cuda.squid_adaptive_graph_destroy(old));
            self.adaptive_graph = null;
        }

        tiger.assert_cuda(cuda.squid_adaptive_graph_create(
            self.d_anchor,
            self.d_drafts,
            self.d_draft_conf,
            self.d_sample_cfg,
            self.spec_threshold,
            if (w.use_expert_cache) 1 else 0,
            self.d_tokens,
            self.d_chosen_width,
            self.d_accepted,
            self.h_accepted.?,
            self.d_num_acc,
            self.h_num_accepted.?,
            self.h_chosen_width.?,
            self.stream,
            &self.adaptive_graph,
        ));
        const widths = [_]i32{ 1, 2, 3, 4, 8 };
        for (widths, 0..) |width, bidx| {
            tiger.assert_cuda(cuda.squid_adaptive_graph_branch_begin(self.adaptive_graph, @intCast(bidx), self.stream));
            self.expert_cache.record_zero_touches(self.stream);
            self.record_target_forward(width, true, true, width > 1, true);
            cuda.squid_launch_spec_verify(self.d_next_tokens, self.d_drafts, width, self.d_accepted, self.d_num_acc, self.d_pos, self.d_anchor, self.stream);
            tiger.assert_cuda(cuda.squid_adaptive_graph_branch_end(self.stream));
        }
        tiger.assert_cuda(cuda.squid_adaptive_graph_instantiate(self.adaptive_graph));
        self.adaptive_graph_threshold = self.spec_threshold;
    }
};

fn compute_prefill_scratch_bytes(pb_u32: u32) u64 {
    const a = constants.vram_alignment_bytes;
    const pb: u64 = pb_u32;
    var total: u64 = 0;
    total += tiger.align_up_u64(pb * 4, a); // p_tokens
    total += tiger.align_up_u64(prefill_sub_chunks_max * 4, a); // p_pos_vec
    total += 4 * tiger.align_up_u64(pb * constants.hidden_dim * 4, a); // p_hidden, p_prelude, p_loopcd_ref, p_partial
    total += tiger.align_up_u64(pb * 4 * constants.hidden_dim * 4, a); // p_blocks
    total += 2 * tiger.align_up_u64(pb * constants.hidden_dim * 4, a); // p_saved, p_prior_last
    total += 3 * (tiger.align_up_u64(pb * constants.hidden_dim * 4, a) + tiger.align_up_u64(pb * constants.hidden_dim * 2, a));
    total += tiger.align_up_u64(pb * constants.qrgs_out_dim * 4, a);
    total += 2 * tiger.align_up_u64(pb * constants.kv_dim * 4, a);
    total += tiger.align_up_u64(pb * constants.query_dim * 2, a);
    total += 4 * tiger.align_up_u64(pb * constants.hidden_dim * 4, a); // p_o_proj, p_residual, p_mlp_in, p_mlp_normed
    total += tiger.align_up_u64(pb * constants.hidden_dim * 2, a); // p_mlp_normed_h
    total += tiger.align_up_u64(pb * constants.expert_count * 4, a); // p_router_logits
    total += 2 * tiger.align_up_u64(pb * constants.top_k_experts * 4, a); // p_route_ids, p_route_w
    total += tiger.align_up_u64(1024 * 4, a); // p_exp_offsets + flat MoE tile table
    total += 3 * tiger.align_up_u64(pb * constants.top_k_experts * 4, a); // p_sorted_tok, p_sorted_slot, p_sorted_w
    total += tiger.align_up_u64(pb * constants.top_k_experts * constants.intermediate_dim * 2, a); // p_moe_act_h
    total += tiger.align_up_u64(pb * constants.top_k_experts * constants.hidden_dim * 4, a); // p_moe_slot_out
    total += tiger.align_up_u64(4 * pb * constants.hidden_dim * 4, a); // p_taps
    total += tiger.align_up_u64(@as(u64, constants.qrgs_out_dim) * constants.hidden_dim * 2, a); // p_w_f16
    total += tiger.align_up_u64(pb * constants.hidden_dim * 4, a); // p_ctrl_msg
    total += tiger.align_up_u64(pb * 2 * constants.hidden_dim * 2, a); // p_ctrl_cat_h
    total += tiger.align_up_u64(pb * constants.gate_rank * 4, a); // p_ctrl_d
    total += tiger.align_up_u64(pb * constants.gate_rank * 2, a); // p_ctrl_d_h
    return total;
}

fn is_shared_loop_global_visit(vi: u32) bool {
    return vi == 11 or vi == 23 or vi == 17 or vi == 29;
}

fn shared_bulk_visit_idx(vi: u32) u32 {
    return switch (vi) {
        11, 23 => 35,
        17, 29 => 41,
        else => vi,
    };
}

fn visit_kv_cap(
    schedule: *const [constants.visit_count]constants.VisitInfo,
    vi: u32,
    context_tokens_max: u32,
    share_loop_kv: bool,
) u32 {
    if (!schedule[vi].is_global) return constants.swa_window_tokens + prefill_local_attn_sub;
    if (share_loop_kv and is_shared_loop_global_visit(vi)) return @min(context_tokens_max, constants.swa_window_tokens + 64);
    return context_tokens_max;
}

fn compute_dspark_global_kv_cap(context_tokens_max: u32, use_expert_cache: bool) u32 {
    if (tiger.getenv("SQUID_DSPARK_KV_CAP")) |ev| {
        const parsed = std.fmt.parseInt(u32, std.mem.span(ev), 10) catch 0;
        if (parsed >= 1024) return @min(context_tokens_max, parsed);
    }
    if (use_expert_cache) return @min(context_tokens_max, dspark_global_kv_cap_8gb);
    if (context_tokens_max > 524_288) return 65_536;
    return context_tokens_max;
}

fn compute_runtime_vram_bytes(
    schedule: *const [constants.visit_count]constants.VisitInfo,
    init_global_cap: u32,
    dspark_global_cap: u32,
    kv_format: constants.KVFormat,
    local_kv_format: constants.KVFormat,
    share_loop_kv: bool,
    has_dspark: bool,
    has_taps: bool,
    draft_vocab_size: u32,
    alias_prefill: bool,
    expert_groups_bytes: u64,
    cpu_moe_state_bytes: u64,
) u64 {
    const a = constants.vram_alignment_bytes;
    var total: u64 = 0;

    var vi: u32 = 0;
    while (vi < constants.visit_count) : (vi += 1) {
        const is_glob = schedule[vi].is_global;
        const cap: u32 = visit_kv_cap(schedule, vi, init_global_cap, share_loop_kv);
        const vfmt: constants.KVFormat = if (is_glob) kv_format else local_kv_format;
        total += constants.kv_cache_pair_vram_bytes(cap, vfmt);
        total += 2 * tiger.align_up_u64(constants.sconv_ring_slots * constants.kv_dim * 4, a);
        total += 2 * tiger.align_up_u64(constants.sconv_ring_slots * constants.hidden_dim * 4, a);
    }

    if (has_dspark) {
        var ml: u32 = 0;
        while (ml < constants.mtp_layer_count) : (ml += 1) {
            const is_loc = constants.is_mtp_local_layer(ml);
            const cap: u32 = if (is_loc)
                (constants.swa_window_tokens + constants.mtp_block_size_max)
            else
                dspark_global_cap;
            const lfmt: constants.KVFormat = if (is_loc) .bf16 else kv_format;
            total += constants.kv_cache_pair_vram_bytes(cap, lfmt);
        }
        total += tiger.align_up_u64(constants.sconv_ring_slots * constants.hidden_dim * 4, a);
    }

    total += tiger.align_up_u64(constants.split_buffer_floats * 4, a);

    const b: u64 = constants.mtp_block_size_max;
    total += tiger.align_up_u64(4, a); // d_pos
    total += tiger.align_up_u64(b * 4, a); // d_tokens
    total += tiger.align_up_u64(b * 4, a); // d_next_tokens
    total += tiger.align_up_u64(4, a); // d_anchor
    total += tiger.align_up_u64(constants.mtp_draft_count_max * 4, a); // d_drafts
    total += tiger.align_up_u64(constants.mtp_draft_count_max * 4, a); // d_draft_conf
    total += tiger.align_up_u64(4, a); // d_chosen_width
    total += tiger.align_up_u64(b * 4, a); // d_accepted
    total += tiger.align_up_u64(4, a); // d_num_acc

    total += 3 * tiger.align_up_u64(b * constants.hidden_dim * 4, a); // hidden, prelude, partial
    total += tiger.align_up_u64(b * 4 * constants.hidden_dim * 4, a); // blocks
    total += 2 * tiger.align_up_u64(b * constants.hidden_dim * 4, a); // saved, prior_last
    total += 3 * (tiger.align_up_u64(b * constants.hidden_dim * 4, a) + tiger.align_up_u64(b * constants.hidden_dim * 2, a));

    total += tiger.align_up_u64(b * constants.qrgs_out_dim * 4, a);
    total += 2 * tiger.align_up_u64(b * constants.kv_dim * 4, a);
    total += tiger.align_up_u64(b * constants.query_dim * 4, a);
    total += tiger.align_up_u64(b * constants.query_dim * 2, a);
    total += 4 * tiger.align_up_u64(b * constants.hidden_dim * 4, a); // o_proj, residual, mlp_in, mlp_normed
    total += tiger.align_up_u64(b * constants.hidden_dim * 2, a); // mlp_normed_h
    total += tiger.align_up_u64(3 * b * constants.hidden_dim * 4, a); // ctrl_msg
    total += tiger.align_up_u64(3 * b * 2 * constants.hidden_dim * 4, a); // ctrl_cat
    total += tiger.align_up_u64(3 * b * constants.gate_rank * 4, a); // ctrl_d
    total += tiger.align_up_u64(b * constants.expert_count * 4, a); // router_logits
    total += 2 * tiger.align_up_u64(b * constants.top_k_experts * 4, a); // route_ids, route_w
    total += tiger.align_up_u64(expert_groups_bytes, a);
    total += tiger.align_up_u64(b * constants.top_k_experts * constants.intermediate_dim * 2, a); // moe_act_h
    total += tiger.align_up_u64(b * constants.hidden_dim * 4, a); // moe_down
    total += tiger.align_up_u64(b * constants.top_k_experts * constants.hidden_dim * 4, a); // moe_slot_out
    if (has_taps) total += tiger.align_up_u64(4 * b * constants.hidden_dim * 4, a); // taps
    if (has_dspark) {
        total += tiger.align_up_u64(3 * b * constants.hidden_dim * 4, a); // ds_mix
        total += tiger.align_up_u64(b * 2 * constants.kv_dim * 4, a); // ds_kv
        total += tiger.align_up_u64(constants.dspark_workspace_floats * 4, a); // ds_ws
    }
    total += 2 * tiger.align_up_u64(b * 1024 * 4, a); // lm_blk_val, lm_blk_idx
    total += tiger.align_up_u64(b * constants.vocab_unpadded_count * 4, a); // lm_logits
    if (has_dspark) {
        total += tiger.align_up_u64(@as(u64, constants.mtp_draft_count_max) * draft_vocab_size * 4, a); // d_draft_probs
    } else {
        total += tiger.align_up_u64(4, a); // placeholder d_draft_probs
    }
    total += tiger.align_up_u64(constants.mtp_draft_count_max * 4, a); // d_draft_q_sel
    total += tiger.align_up_u64(4, a); // d_draft_is_delta
    total += tiger.align_up_u64(@sizeOf(cuda.CSampleConfig), a); // d_sample_cfg
    total += tiger.align_up_u64(@sizeOf(cuda.CLoopCDConfig), a); // d_loopcd_cfg
    total += 2 * tiger.align_up_u64(b * constants.hidden_dim * 4, a); // loopcd_h1, loopcd_h2
    total += tiger.align_up_u64(cpu_moe_state_bytes, a); // d_cpu_state

    if (!alias_prefill) {
        total += tiger.align_up_u64(compute_prefill_scratch_bytes(prefill_batch_max), a);
    }

    return total;
}

const AblationSlice = struct {
    r: ?[*]const f32 = null,
    d: ?[*]const f32 = null,
    p: ?[*]const f32 = null,
};

fn ablation_slice(w: *const weights_mod.ModelWeights, is_mlp: bool, visit_idx: u32) AblationSlice {
    if (!w.ablation.active) return .{};
    const v: usize = @intCast(visit_idx);
    const active = if (is_mlp) w.ablation.mlp_nonzero[v] else w.ablation.attn_nonzero[v];
    if (!active) return .{};
    const dirs = if (is_mlp) w.ablation.mlp_dirs.? else w.ablation.attn_dirs.?;
    const det_opt = if (is_mlp) w.ablation.mlp_det else w.ablation.attn_det;
    const params = if (is_mlp) w.ablation.mlp_params.? else w.ablation.attn_params.?;
    return .{
        .r = dirs + v * constants.hidden_dim,
        .d = if (det_opt) |det| det + v * constants.hidden_dim else null,
        .p = params + v * 4,
    };
}
