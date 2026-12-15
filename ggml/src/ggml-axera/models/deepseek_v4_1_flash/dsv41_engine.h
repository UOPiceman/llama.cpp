// M1.5/R14 DeepSeek-V4.1-Flash per-rank engine binding (AXCL / HOST_SIM, SDK-free & host-testable).
#pragma once

#include "../../core/axcl_runtime.h"
#include "dsv41_plan.h"

#include <array>
#include <map>
#include <string>
#include <vector>

namespace axera {

struct dsv41_engine_config {
    int                                world        = 1;
    std::string                        dir;
    std::vector<std::string>           rank_dirs;
    std::map<std::string, std::string> role_files;   // role -> axmodel filename
    bool                               prefer_axcl  = true;
    bool                               async_stream = true;   // unified single-stream async (0 mid-step host sync)
    bool                               double_buf   = false;  // A/B device buffer slots for step N/N+1 overlap
    int                                hidden       = DSV41_HIDDEN;
    int                                vocab_size   = 129280;
};

struct dsv41_rank_buffers {
    int       cap_rows = 0;
    mc_buffer residual;      // [rows, 4, hidden] bf16
    mc_buffer attn_local;    // [local_rows, hidden] bf16
    mc_buffer attn_full;     // [rows, hidden] bf16
    mc_buffer moe_partial;   // [rows, hidden] bf16
    mc_buffer valid_mask;    // [rows] u8
    mc_buffer ced_kv;        // [rows, 256] u8
    mc_buffer ced_idx;       // [rows, 64] u8
    mc_buffer dspark_taps;   // [5, 3 * hidden] bf16 (layers 37..39)
    mc_buffer dspark_seed;   // [5, hidden] bf16
    mc_buffer logits_shard;  // [5, vocab / world] fp32
    mc_buffer engram_feat;   // [rows, 6144] bf16 (prefetched via dedicated dma_stream)
    mc_buffer lm_max_val;    // [rows, 4] fp32 (on-chip per-core top-1 value)
    mc_buffer lm_argmax;     // [rows, 4] i32  (on-chip per-core top-1 global token id)
    void *    pinned_engram = nullptr;  // pinned host staging for true async DMA H2D
    size_t    pinned_bytes  = 0;
};

// Direct-mapped Host RAM hot cache for pre-dequantized BF16 Engram rows (256 BF16 = 512 B/entry).
class dsv41_engram_hot_cache {
  public:
    explicit dsv41_engram_hot_cache(size_t capacity_pow2 = 4096, size_t row_elems = 256);

    const uint16_t * lookup(uint64_t key);
    void             insert(uint64_t key, const uint16_t * row_bf16);

    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    double   hit_rate() const {
        const uint64_t tot = hits_ + misses_;
        return tot ? (double) hits_ / (double) tot : 0.0;
    }

  private:
    size_t                mask_      = 0;
    size_t                row_elems_ = 256;
    std::vector<uint64_t> tags_;
    std::vector<uint8_t>  valid_;
    std::vector<uint16_t> data_;
    uint64_t              hits_   = 0;
    uint64_t              misses_ = 0;
};

class dsv41_rank_engine {
  public:
    dsv41_rank_engine() = default;
    ~dsv41_rank_engine();

    dsv41_rank_engine(const dsv41_rank_engine &)             = delete;
    dsv41_rank_engine & operator=(const dsv41_rank_engine &) = delete;

    bool init(const dsv41_engine_config & cfg);
    void release();

    void ensure_buffers(int rows);

    // Toggle active A/B device buffer bank for step N / N+1 overlap (no-op when double_buf == false).
    int  active_buffer_slot() const { return active_slot_; }
    void swap_step_buffers() {
        if (cfg_.double_buf) active_slot_ ^= 1;
    }

    // Upload initial input rows `[rows, hidden]` BF16 to stream 0 of each rank's residual buffer.
    bool upload_input_bf16(const uint16_t * x_bf16, int rows);

    // Download stream 0 of rank 0's residual buffer `[rows, hidden]` BF16.
    bool download_output_bf16(uint16_t * out_bf16, int rows);

    // Build dsv41_step_ops bound to pre-resolved per-rank kernel handles and device buffers.
    dsv41_step_ops make_step_ops(bool is_prefill, int rows, bool in_graph_comm);

    // Build DP4-Attention + Merged EP4-MoE step ops for 4/8-concurrency serving.
    dsv41_step_ops make_dp4_step_ops(const dsv41_batch_plan & bp, bool in_graph_comm);

    // Build real-silicon optimal TP4-Attention + AllReduce + EP4-MoE step ops (zero-alloc O(1) dispatch + Event DMA).
    dsv41_step_ops make_tp4_step_ops(bool is_prefill, int rows, bool in_graph_comm);

    // Overlap Host Engram features upload on dedicated DMA stream (`L0 -> L1`, `L13 -> L14`) + record device event.
    bool prefetch_engram_async(int rank, const uint16_t * feat_bf16, int rows);

    // Run fused or split finish_res + lm_head on `rank` and return local shard top-1 for `row`.
    vocab_shard_top1 run_lm_head_top1(int rank, int rows, int row);

    // Run dspark.seed on `rank` consuming layers 37..39 taps.
    bool run_dspark_seed(int rank);

    mc_device_runtime &       runtime() { return rt_; }
    const mc_device_runtime & runtime() const { return rt_; }
    bool                      has_kernel(int rank, const std::string & role) const;
    int                       loaded_kernel_count(int rank) const;

  private:
    struct resolved_rank_kernels {
        std::array<const mc_kernel_handle *, DSV41_LAYERS> attn_ver_tp4{};
        std::array<const mc_kernel_handle *, DSV41_LAYERS> attn_pre_tp4{};
        std::array<const mc_kernel_handle *, DSV41_LAYERS> attn_ver_dp4{};
        std::array<const mc_kernel_handle *, DSV41_LAYERS> attn_pre_dp4{};
        const mc_kernel_handle *                           dspark_draft  = nullptr;
        const mc_kernel_handle *                           engram_fused  = nullptr;
        const mc_kernel_handle *                           lm_head_fused = nullptr;
        const mc_kernel_handle *                           finish_res    = nullptr;
        const mc_kernel_handle *                           lm_head       = nullptr;
        const mc_kernel_handle *                           ced_project   = nullptr;
        const mc_kernel_handle *                           dspark_seed   = nullptr;
    };

    const mc_kernel_handle * find_kernel(int rank, const std::string & role) const;
    void                     rebuild_dispatch_table();
    std::vector<const mc_kernel_handle *> resolve_moe_kernels(int rows, bool is_prefill) const;
    decltype(dsv41_step_ops::moe)   make_moe_op(int slot, int rows, size_t full_bytes, bool is_prefill,
                                         bool in_graph_comm, bool with_valid_mask, bool tap_dspark);
    dsv41_rank_buffers &     buf(int rank) { return bufs_[active_slot_][rank]; }
    const dsv41_rank_buffers & buf(int rank) const { return bufs_[active_slot_][rank]; }

    dsv41_engine_config                                  cfg_;
    mc_device_runtime                                    rt_;
    std::vector<std::map<std::string, mc_kernel_handle>> kernels_;   // [rank][role]
    std::vector<resolved_rank_kernels>                   resolved_;  // [rank] O(1) flat dispatch table
    std::array<std::vector<dsv41_rank_buffers>, 2>       bufs_;      // [slot 0/1][rank]
    int                                                  active_slot_ = 0;
    bool                                                 ready_       = false;
};

// Zero-mmap positional read for 50 GB+ Engram safetensors shards on 30 GiB RAM hosts.
bool dsv41_pread_file_slice(const std::string & path, uint64_t offset, void * dst, size_t bytes);

}  // namespace axera
