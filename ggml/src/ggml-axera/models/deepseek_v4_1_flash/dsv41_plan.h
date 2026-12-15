// Axera NPU backend: DeepSeek-V4.1-Flash 4-chip TP4+EP4 + CED + DSpark planner and executor (SDK-free, host-testable).
#pragma once

#include "../../core/comm.h"
#include "../../core/dflash_bridge.h"
#include "../../core/multichip_sched.h"

#include <cstdint>
#include <functional>
#include <vector>

namespace axera {

constexpr int DSV41_LAYERS             = 40;
constexpr int DSV41_HIDDEN             = 5120;
constexpr int DSV41_HC_STREAMS         = 4;
constexpr int DSV41_SWA_WINDOW         = 128;
constexpr int DSV41_SWA_RING_SLOTS     = 256;
constexpr int DSV41_PREFILL_WAVE_ROWS  = 2048;
constexpr int DSV41_CED_REPLAY_ROWS    = 2560;
constexpr int DSV41_DSPARK_LAYERS      = 3;
constexpr int DSV41_DSPARK_BLOCK_SIZE  = 5;
constexpr int DSV41_DSPARK_NOISE_ID    = 128799;
constexpr int      DSV41_MAX_SLOTS          = 8;
constexpr uint64_t DSV41_ENGRAM_TABLE_L1    = 384006168ULL;
constexpr uint64_t DSV41_ENGRAM_TABLE_L14   = 384016682ULL;
constexpr int      DSV41_ENGRAM_FEATURES    = 24;  // 3 n-gram orders {2,3,4} x 8 heads

enum class dsv41_layer_mode : uint8_t {
    SWA      = 0,  // layers 0, 1 (ratio 0)
    FULL     = 1,  // layers 2, 8, 14 (ratio 2, write main KV + full Top-512)
    REUSE_R2 = 2,  // layers 3-7, 9-13, 15-19 (ratio 2, reuse KV & Top-512)
    PUBLISH  = 3,  // layer 20 (ratio 1, write main KV + Top-512 + publish 2048 candidate blocks)
    REINDEX  = 4,  // layers 24, 28, 32, 36 (ratio 1, rescore layer-20 candidate blocks)
    REUSE_R1 = 5,  // layers 21-23, 25-27, 29-31, 33-35, 37-39 (ratio 1, reuse L20 KV & latest Top-512)
};

struct dsv41_layer_spec {
    int              layer            = 0;
    dsv41_layer_mode mode             = dsv41_layer_mode::SWA;
    int              ratio            = 0;
    int              kv_source        = -1;
    int              selection_source = -1;
    bool             has_engram       = false;
    bool             is_dspark_tap    = false;  // layers 37, 38, 39
};

dsv41_layer_spec dsv41_describe_layer(int layer);
const char *     dsv41_layer_role_prefix(dsv41_layer_mode mode);

// Exact CED (Compressed Encoder-Decoder) execution plan for a prompt of `n_tokens`.
struct dsv41_ced_plan {
    int  n_tokens      = 0;
    bool use_ced       = false;
    int  enc_waves     = 0;  // waves of <=2048 rows for encoder layers 0..19
    int  dec_waves     = 0;  // waves for decoder layers 20..39
    int  replay_offset = 0;  // starting token index for decoder replay
    int  replay_rows   = 0;  // rows executed by decoder layers 20..39
    uint64_t expected_collectives = 0;  // golden count for comm_group::commit()
};

dsv41_ced_plan dsv41_plan_prefill(int n_tokens, bool enable_ced = true, int replay_rows = DSV41_CED_REPLAY_ROWS);

// Transactional speculative state for one sequence (SWA ring cursor + ratio-2 carry parity + adaptive DSpark gate).
// Mirrors deepseek_v4_1_flash_c4 verification_buffers / commit_verified and avoids mid-request graph topology churn.
struct dsv41_dspark_state {
    int64_t committed_pos     = 0;
    bool    carry_pending     = false;  // odd parity on ratio-2 encoder source layers {2, 8, 14}
    bool    dspark_active     = true;
    int     rounds            = 0;
    int     total_accepted    = 0;
    int     min_gate_rounds   = 10;     // RBA Round 3 lesson (Qwen3_opt_pipeline_1214): >=10 rounds avoids preamble false-kill
    float   close_tau         = 1.6f;   // disable DSpark if rolling accepted/round falls below close_tau
    int32_t ngram_hist[3]     = { 0, 0, 0 };  // per-slot rolling 3-token window for Engram {2,3,4}-grams

    // Commit `accepted` tokens (1..n_verify, anchor included) and update rolling acceptance gate.
    void commit_verify(int accepted, int n_verify);
    // Atomically advances per-slot Engram n-gram history for accepted tokens only (rolls back rejected draft tokens).
    void commit_ngram_tokens(const int32_t * tokens, int accepted);
    void reset(int64_t pos = 0);
};

// 4-chip vocab-sharded argmax reduction (exchanges 8 bytes per row per rank instead of 2.58 MB full logits).
struct vocab_shard_top1 {
    float   val = -1e30f;
    int32_t id  = 0;
};

vocab_shard_top1 dsv41_reduce_vocab_top1(const vocab_shard_top1 * rank_top1, int world);

enum class dsv41_attn_parallel_mode : uint8_t {
    DP4_ALLGATHER = 0,  // Legacy token-sharded DP4 Attention + AllGather (used for L=2048 chunked prefill)
    TP4_ALLREDUCE = 1,  // Real-silicon optimal: head-sharded TP4 Attention (2.11x) + AllReduce (1.6x faster AXCCL)
};

// Callbacks representing per-rank kernel launches (bound to real AXCL/AX_ENGINE kernels on board, or reference ops in host tests).
struct dsv41_step_ops {
    dsv41_attn_parallel_mode attn_mode        = dsv41_attn_parallel_mode::DP4_ALLGATHER;
    // When true (Route-K in-graph NeuLink or AXCCL device-side async comm), skips per-layer
    // host staging allocation and 80 host-thread barriers; each rank fires all 40 layers lock-free.
    bool                     device_side_comm = false;
    // Runs Attention on `rank` for `layer` and `wave`, writing `[local_rows, hidden]` (DP4) or `[rows, hidden]` (TP4) BF16.
    std::function<void(int rank, int layer, int wave, uint16_t * attn_out)> attn;
    // Runs EP4 MoE (96 local experts + TP4 shared + fused attn post-mHC) reading `[rows, hidden]` BF16,
    // writing local partial `[rows, hidden]` BF16 into `moe_partial`.
    std::function<void(int rank, int layer, int wave, const uint16_t * attn_full, uint16_t * moe_partial)> moe;
    // Optional layer-19 -> layer-20 CED global KV projection.
    std::function<void(int rank, int wave)> ced_project;
    // Optional Host Engram async prefetch (dispatched BEFORE Layer 0 to hide L1 behind L0 & L14 behind L0..13).
    std::function<void(int layer)> engram_prefetch;
    // Optional Device Engram OC-4 / Route-K fused apply right before Attention at layers {1, 14}.
    std::function<void(int rank, int layer, int wave)> engram_apply;
    // Optional step-end unified-stream sync (invoked ONCE per 40-layer step; zero per-op host barriers).
    std::function<void(int rank)> sync_rank;
};

// Deduplicated Host Engram table lookup plan for a 1/4/8-concurrency batch.
struct dsv41_engram_coalesced {
    int                   layer       = 1;
    int                   n_tokens    = 0;
    int                   raw_lookups = 0;
    std::vector<uint32_t> unique_rows;  // deduplicated table row IDs to fetch once from Host DRAM/mmap
    std::vector<uint32_t> gather_idx;   // [n_tokens * 24] index into unique_rows
    float dedup_ratio() const {
        return unique_rows.empty() ? 1.0f : (float) raw_lookups / (float) unique_rows.size();
    }
};

// Coalesces 24 n-gram hashes per live token across concurrent slots to eliminate redundant Host lookups.
dsv41_engram_coalesced dsv41_coalesce_engram_hashes(int layer,
                                                    const int32_t * token_ids,
                                                    const int32_t * prev3_per_token,
                                                    int n_tokens,
                                                    const uint8_t * valid_mask = nullptr);

// Executes one 40-layer step (prefill with optional CED + dual-wave overlap, or T=1/4/8 verify/decode)
// across `sched.world()` ranks and asserts exact collective counts via `comm.commit()`.
struct dsv41_run_summary {
    uint64_t collectives_per_rank = 0;
    int      layers_executed      = 0;
    int      waves_executed       = 0;
    bool     used_ced             = false;
};

dsv41_run_summary dsv41_execute_prefill(comm_group & comm,
                                        multichip_scheduler & sched,
                                        const dsv41_ced_plan & plan,
                                        int wave_rows,
                                        int hidden,
                                        const dsv41_step_ops & ops);

dsv41_run_summary dsv41_execute_verify_step(comm_group & comm,
                                            multichip_scheduler & sched,
                                            int n_verify,
                                            int hidden,
                                            const dsv41_step_ops & ops,
                                            bool run_dspark_draft = false);

// --- 4/8-Concurrency DP4-Attention + Merged EP4-MoE + ReduceScatter ---

enum class dsv41_dispatch_mode : uint8_t {
    SP4_SINGLE = 0,  // B == 1: 4 chips cooperate on 1 request (zero single-req regression)
    DP4_1SLOT  = 1,  // 2 <= B <= 4: 1:1 symmetric (1 request/chip, zero Attention duplication)
    DP4_2SLOT  = 2,  // 5 <= B <= 8: 2 requests/chip (intra-chip fused linear + merged MoE + ReduceScatter)
};

const char * dsv41_dispatch_mode_name(dsv41_dispatch_mode mode);
int          dsv41_snap_moe_batch_rows(int rows);
int          dsv41_snap_prefill_moe_rows(int rows);
const char * dsv41_moe_role_for_rows(int rows, bool is_prefill);

struct dsv41_slot_entry {
    bool               active         = false;
    int32_t            seq_id         = -1;
    int                owner_rank     = 0;
    int                kv_page_base   = 0;
    int64_t            ctx_len        = 0;
    uint64_t           affinity_group = 0;
    float              ema_accept     = 3.2f;  // rolling accepted tokens/step for adaptive DSpark width
    dsv41_dspark_state tx;
};

struct dsv41_req_desc {
    int32_t  seq_id         = 0;
    int      n_tokens       = 1;
    int64_t  ctx_len        = 0;
    uint64_t affinity_group = 0;  // topic/prefix hash for expert-overlap co-batching
};

// Topic/prefix-affinity co-batching: picks up to `max_batch` requests prioritizing largest shared
// affinity_group to maximize MoE active-expert overlap across concurrent requests.
std::vector<dsv41_req_desc> dsv41_select_affinity_batch(const std::vector<dsv41_req_desc> & queue, int max_batch);

struct dsv41_batch_plan {
    dsv41_dispatch_mode  mode                = dsv41_dispatch_mode::SP4_SINGLE;
    int                  world               = 1;
    int                  active_reqs         = 0;
    int                  slots_per_rank      = 1;
    int                  slot_width          = 4;
    int                  local_rows_per_rank = 4;
    int                  merged_moe_rows     = 4;
    std::vector<int32_t> rank_slot_seqs;  // [world * slots_per_rank], -1 for empty padded slot
    std::vector<uint8_t> valid_mask;      // [merged_moe_rows], 1 live / 0 padded or gated-down
    uint64_t             expected_collectives = 0;
};

// Production-robust multi-slot pool (B = 1..8):
//  - Weighted context-aware placement prevents two long-context requests colliding on one chip.
//  - Fixed static shapes + valid_mask prevent C2C deadlocks when slots dynamically join/leave or gate down.
//  - Atomic slot release at step boundaries only.
class dsv41_slot_pool {
  public:
    explicit dsv41_slot_pool(int world = 4, int max_slots = DSV41_MAX_SLOTS, int kv_pages_total = 0);

    dsv41_slot_entry & allocate_or_get(int32_t seq_id, int64_t est_ctx_len = 0);
    dsv41_slot_entry * find(int32_t seq_id);
    void               release_seq(int32_t seq_id);

    int     active_count() const;
    int     rank_slot_count(int rank) const;
    int64_t rank_ctx_load(int rank) const;
    int     world() const { return world_; }

    dsv41_batch_plan build_batch_plan(const std::vector<dsv41_req_desc> & reqs, bool run_dspark_draft = true);

    // Adaptive DSpark speculation width (1/3/4/5) driven by per-seq rolling acceptance & load.
    void update_accept_ema(int32_t seq_id, int accepted);
    int  adaptive_dspark_width(int active_reqs) const;

  private:
    int                           world_          = 4;
    int                           max_slots_      = DSV41_MAX_SLOTS;
    int                           pages_per_slot_ = 0;
    std::vector<dsv41_slot_entry> slots_;
};

// Executes one 4/8-concurrency DP4-Attn + AllGather + Merged EP4-MoE + ReduceScatter step.
dsv41_run_summary dsv41_execute_dp4_step(comm_group & comm,
                                         multichip_scheduler & sched,
                                         const dsv41_batch_plan & bp,
                                         int hidden,
                                         const dsv41_step_ops & ops,
                                         bool run_dspark_draft = false);

// Chunked Prefill + Decode interleaving plan (keeps Decode P99 TPOT bounded during concurrent long prompts).
struct dsv41_mixed_step_plan {
    bool is_prefill_chunk = false;
    int  prefill_tokens   = 0;  // 0 for decode step; snapped to 64/128/256/512 for prefill chunk
    int  decode_reqs      = 0;
    int  remaining_prompt = 0;
};

dsv41_mixed_step_plan dsv41_next_mixed_step(int pending_prefill_tokens,
                                            int active_decode_reqs,
                                            int chunk_budget = 128,
                                            int decode_streak = 0);

// Executes one real-silicon optimal TP4-Attention + AllReduce + EP4-MoE + AllReduce step (C=1/4/8 & short prefill).
dsv41_run_summary dsv41_execute_tp4_step(comm_group & comm,
                                         multichip_scheduler & sched,
                                         int rows,
                                         int hidden,
                                         const dsv41_step_ops & ops,
                                         bool run_dspark_draft = false);

// S1: Lossless Tree-DSpark verification (T=8 depth-3 binary tree or T=12 hybrid tree for C=1).
struct dsv41_tree_draft {
    std::vector<int32_t> token_ids;  // [T], slot 0 is root anchor
    std::vector<int32_t> parents;    // [T], parents[0] == -1
};

struct dsv41_tree_verify_result {
    std::vector<int32_t> accepted_nodes;   // verified path indices (root -> terminal matched node)
    std::vector<int32_t> accepted_tokens;  // accepted tokens including bonus token from target
};

dsv41_tree_draft         dsv41_build_binary_draft_tree(int32_t root_token,
                                                       const std::vector<std::pair<int32_t, int32_t>> & branch_top2,
                                                       int max_nodes = 8);
dsv41_tree_verify_result dsv41_verify_draft_tree(const dsv41_tree_draft & tree,
                                                 const std::vector<int32_t> & target_argmax);

}  // namespace axera
