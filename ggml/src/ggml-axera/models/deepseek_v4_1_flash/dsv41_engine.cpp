#include "dsv41_engine.h"

#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace axera {

namespace {

std::string join_path(const std::string & a, const std::string & b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    if (a.back() == '/') return a + b;
    return a + "/" + b;
}

}  // namespace

dsv41_engram_hot_cache::dsv41_engram_hot_cache(size_t capacity_pow2, size_t row_elems)
    : row_elems_(row_elems) {
    size_t cap = 64;
    while (cap < capacity_pow2) cap <<= 1;
    mask_ = cap - 1;
    tags_.assign(cap, 0);
    valid_.assign(cap, 0);
    data_.assign(cap * row_elems_, 0);
}

const uint16_t * dsv41_engram_hot_cache::lookup(uint64_t key) {
    const size_t idx = (size_t) (key * 11400714819323198485ULL) & mask_;
    if (valid_[idx] && tags_[idx] == key) {
        ++hits_;
        return data_.data() + idx * row_elems_;
    }
    ++misses_;
    return nullptr;
}

void dsv41_engram_hot_cache::insert(uint64_t key, const uint16_t * row_bf16) {
    const size_t idx = (size_t) (key * 11400714819323198485ULL) & mask_;
    tags_[idx]  = key;
    valid_[idx] = 1;
    std::memcpy(data_.data() + idx * row_elems_, row_bf16, row_elems_ * sizeof(uint16_t));
}

dsv41_rank_engine::~dsv41_rank_engine() {
    release();
}

bool dsv41_rank_engine::init(const dsv41_engine_config & cfg) {
    release();
    cfg_ = cfg;
    if (cfg_.world <= 0) cfg_.world = 1;
    if (cfg_.hidden <= 0) cfg_.hidden = DSV41_HIDDEN;
    if (cfg_.vocab_size <= 0) cfg_.vocab_size = 129280;

    if (!rt_.init(cfg_.world, cfg_.prefer_axcl && cfg_.world > 1)) {
        return false;
    }

    kernels_.resize(cfg_.world);
    bufs_[0].resize(cfg_.world);
    bufs_[1].resize(cfg_.double_buf ? cfg_.world : 0);
    active_slot_ = 0;

    for (int r = 0; r < cfg_.world; ++r) {
        const std::string rank_dir =
            (r < (int) cfg_.rank_dirs.size() && !cfg_.rank_dirs[r].empty())
                ? join_path(cfg_.dir, cfg_.rank_dirs[r])
                : cfg_.dir;
        for (const auto & [role, file] : cfg_.role_files) {
            mc_kernel_handle h;
            if (rt_.load_kernel(r, role, join_path(rank_dir, file), h)) {
                kernels_[r][role] = std::move(h);
            }
        }
    }

    rebuild_dispatch_table();
    ready_ = true;
    return true;
}

void dsv41_rank_engine::rebuild_dispatch_table() {
    resolved_.assign(cfg_.world, {});
    for (int r = 0; r < cfg_.world; ++r) {
        auto & t = resolved_[r];
        for (int l = 0; l < DSV41_LAYERS; ++l) {
            const std::string pfx = dsv41_layer_role_prefix(dsv41_describe_layer(l).mode);
            const auto * ver4     = find_kernel(r, pfx + "_ver4");
            const auto * pre      = find_kernel(r, pfx + "_pre");
            const auto * vtp4     = find_kernel(r, pfx + "_ver_tp4");
            const auto * ptp4     = find_kernel(r, pfx + "_pre_tp4");
            t.attn_ver_dp4[l]     = ver4;
            t.attn_pre_dp4[l]     = pre;
            t.attn_ver_tp4[l]     = vtp4 ? vtp4 : ver4;
            t.attn_pre_tp4[l]     = ptp4 ? ptp4 : pre;
        }
        t.dspark_draft  = find_kernel(r, "dspark.draft");
        t.engram_fused  = find_kernel(r, "engram_fused");
        if (!t.engram_fused) t.engram_fused = find_kernel(r, "engram");
        t.lm_head_fused = find_kernel(r, "lm_head_fused");
        t.finish_res    = find_kernel(r, "finish_res");
        t.lm_head       = find_kernel(r, "lm_head");
        t.ced_project   = find_kernel(r, "ced_kv_proj");
        t.dspark_seed   = find_kernel(r, "dspark.seed");
    }
}

void dsv41_rank_engine::release() {
    if (!ready_) {
        return;
    }
    for (int r = 0; r < (int) kernels_.size(); ++r) {
        for (auto & [role, h] : kernels_[r]) {
            rt_.unload_kernel(h);
        }
    }
    for (int s = 0; s < 2; ++s) {
        for (auto & b : bufs_[s]) {
            rt_.free(b.residual);
            rt_.free(b.attn_local);
            rt_.free(b.attn_full);
            rt_.free(b.moe_partial);
            rt_.free(b.valid_mask);
            rt_.free(b.ced_kv);
            rt_.free(b.ced_idx);
            rt_.free(b.dspark_taps);
            rt_.free(b.dspark_seed);
            rt_.free(b.logits_shard);
            rt_.free(b.engram_feat);
            rt_.free(b.lm_max_val);
            rt_.free(b.lm_argmax);
            if (b.pinned_engram) {
                rt_.free_pinned_host(b.pinned_engram);
                b.pinned_engram = nullptr;
                b.pinned_bytes  = 0;
            }
            b.cap_rows = 0;
        }
        bufs_[s].clear();
    }
    kernels_.clear();
    resolved_.clear();
    rt_.finalize();
    active_slot_ = 0;
    ready_       = false;
}

void dsv41_rank_engine::ensure_buffers(int rows) {
    if (rows <= 0) return;
    const int    world       = cfg_.world;
    const int    local_rows  = std::max(1, (rows + world - 1) / world);
    const int    vocab_shard = (cfg_.vocab_size + world - 1) / world;
    const size_t h_bytes     = (size_t) cfg_.hidden * sizeof(uint16_t);
    const int    n_slots     = cfg_.double_buf ? 2 : 1;

    for (int s = 0; s < n_slots; ++s) {
        for (int r = 0; r < world; ++r) {
            auto & b = bufs_[s][r];
            if (b.cap_rows >= rows) {
                continue;
            }
            rt_.free(b.residual);
            rt_.free(b.attn_local);
            rt_.free(b.attn_full);
            rt_.free(b.moe_partial);
            rt_.free(b.valid_mask);
            rt_.free(b.ced_kv);
            rt_.free(b.ced_idx);
            rt_.free(b.engram_feat);
            rt_.free(b.lm_max_val);
            rt_.free(b.lm_argmax);
            if (b.pinned_engram) {
                rt_.free_pinned_host(b.pinned_engram);
                b.pinned_engram = nullptr;
                b.pinned_bytes  = 0;
            }

            const size_t eng_bytes = (size_t) rows * 6144u * sizeof(uint16_t);
            b.residual      = rt_.alloc(r, (size_t) rows * DSV41_HC_STREAMS * h_bytes);
            b.attn_local    = rt_.alloc(r, (size_t) local_rows * h_bytes);
            b.attn_full     = rt_.alloc(r, (size_t) rows * h_bytes);
            b.moe_partial   = rt_.alloc(r, (size_t) rows * h_bytes);
            b.valid_mask    = rt_.alloc(r, (size_t) rows);
            b.ced_kv        = rt_.alloc(r, (size_t) rows * 256u);
            b.ced_idx       = rt_.alloc(r, (size_t) rows * 64u);
            b.engram_feat   = rt_.alloc(r, eng_bytes);
            b.lm_max_val    = rt_.alloc(r, (size_t) rows * 4u * sizeof(float));
            b.lm_argmax     = rt_.alloc(r, (size_t) rows * 4u * sizeof(int32_t));
            b.pinned_engram = rt_.alloc_pinned_host(eng_bytes);
            b.pinned_bytes  = eng_bytes;
            b.cap_rows      = rows;

            if (!b.dspark_taps.ptr) {
                b.dspark_taps  = rt_.alloc(r, 5u * 3u * h_bytes);
                b.dspark_seed  = rt_.alloc(r, 5u * h_bytes);
                b.logits_shard = rt_.alloc(r, 5u * (size_t) vocab_shard * sizeof(float));
            }
        }
    }
}

bool dsv41_rank_engine::upload_input_bf16(const uint16_t * x_bf16, int rows) {
    ensure_buffers(rows);
    const size_t bytes = (size_t) rows * (size_t) cfg_.hidden * sizeof(uint16_t);
    for (int r = 0; r < cfg_.world; ++r) {
        if (!rt_.memcpy_h2d(r, buf(r).residual.ptr, x_bf16, bytes)) {
            return false;
        }
    }
    return true;
}

bool dsv41_rank_engine::download_output_bf16(uint16_t * out_bf16, int rows) {
    const size_t bytes = (size_t) rows * (size_t) cfg_.hidden * sizeof(uint16_t);
    return rt_.memcpy_d2h(0, out_bf16, buf(0).residual.ptr, bytes);
}

const mc_kernel_handle * dsv41_rank_engine::find_kernel(int rank, const std::string & role) const {
    if (rank < 0 || rank >= (int) kernels_.size()) return nullptr;
    auto it = kernels_[rank].find(role);
    return it == kernels_[rank].end() ? nullptr : &it->second;
}

bool dsv41_rank_engine::has_kernel(int rank, const std::string & role) const {
    return find_kernel(rank, role) != nullptr;
}

int dsv41_rank_engine::loaded_kernel_count(int rank) const {
    if (rank < 0 || rank >= (int) kernels_.size()) return 0;
    return (int) kernels_[rank].size();
}

std::vector<const mc_kernel_handle *> dsv41_rank_engine::resolve_moe_kernels(int rows, bool is_prefill) const {
    const char * role = dsv41_moe_role_for_rows(rows, is_prefill);
    std::vector<const mc_kernel_handle *> moe_k(cfg_.world, nullptr);
    for (int r = 0; r < cfg_.world; ++r) {
        moe_k[r] = find_kernel(r, role);
        if (!moe_k[r]) moe_k[r] = find_kernel(r, is_prefill ? "moe_pre" : "moe_ver4");
    }
    return moe_k;
}

decltype(dsv41_step_ops::moe) dsv41_rank_engine::make_moe_op(int slot, int rows, size_t full_bytes, bool is_prefill,
                                                      bool in_graph_comm, bool with_valid_mask, bool tap_dspark) {
    auto moe_k = resolve_moe_kernels(rows, is_prefill);
    return [this, slot, moe_k = std::move(moe_k), rows, full_bytes, in_graph_comm, with_valid_mask, tap_dspark](
               int rank, int layer, int /*wave*/, const uint16_t * host_attn_full, uint16_t * host_moe_partial) {
        rt_.bind_thread(rank);
        auto & b = bufs_[slot][rank];
        if (!in_graph_comm && host_attn_full) {
            rt_.memcpy_h2d(rank, b.attn_full.ptr, host_attn_full, full_bytes);
        }
        const mc_kernel_handle * k = (layer >= DSV41_LAYERS) ? resolved_[rank].dspark_draft : moe_k[rank];
        const uint32_t group = (layer >= DSV41_LAYERS) ? (uint32_t) (layer - DSV41_LAYERS) : (uint32_t) layer;
        if (k) {
            const mc_io_tensor in[3] = {
                { b.attn_full.ptr, full_bytes },
                { b.residual.ptr, full_bytes },
                { b.valid_mask.ptr, (size_t) rows },
            };
            const mc_io_tensor out[1] = { { b.moe_partial.ptr, full_bytes } };
            rt_.execute_raw(*k, group, in, with_valid_mask ? 3 : 2, out, 1, cfg_.async_stream);
        }
        if (tap_dspark && layer >= 37 && layer <= 39 && rows <= DSV41_DSPARK_BLOCK_SIZE) {
            const size_t tap_off = (size_t) (layer - 37) * full_bytes;
            rt_.memcpy_d2d(rank, static_cast<uint8_t *>(b.dspark_taps.ptr) + tap_off, b.moe_partial.ptr, full_bytes);
        }
        if (!in_graph_comm && host_moe_partial) {
            rt_.memcpy_d2h(rank, host_moe_partial, b.moe_partial.ptr, full_bytes);
        }
    };
}

dsv41_step_ops dsv41_rank_engine::make_step_ops(bool is_prefill, int rows, bool in_graph_comm) {
    ensure_buffers(rows);
    const int    slot        = active_slot_;
    const size_t h_bytes     = (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t local_bytes = (size_t) std::max(1, (rows + cfg_.world - 1) / cfg_.world) * h_bytes;
    const size_t full_bytes  = (size_t) rows * h_bytes;

    dsv41_step_ops ops;
    ops.attn = [this, slot, is_prefill, local_bytes, in_graph_comm](
                   int rank, int layer, int /*wave*/, uint16_t * host_local_out) {
        rt_.bind_thread(rank);
        auto & b = bufs_[slot][rank];
        const auto & res = resolved_[rank];
        const mc_kernel_handle * k = (layer >= DSV41_LAYERS)
            ? res.dspark_draft
            : (is_prefill ? res.attn_pre_dp4[layer] : res.attn_ver_dp4[layer]);
        const uint32_t group = (layer >= DSV41_LAYERS) ? (uint32_t) (layer - DSV41_LAYERS) : (uint32_t) layer;
        if (k) {
            const mc_io_tensor in[1]  = { { b.residual.ptr, local_bytes } };
            const mc_io_tensor out[1] = { { b.attn_local.ptr, local_bytes } };
            rt_.execute_raw(*k, group, in, 1, out, 1, cfg_.async_stream);
        }
        if (!in_graph_comm && host_local_out) rt_.memcpy_d2h(rank, host_local_out, b.attn_local.ptr, local_bytes);
    };
    ops.moe = make_moe_op(slot, rows, full_bytes, is_prefill, in_graph_comm, /*with_valid_mask=*/false, /*tap_dspark=*/true);
    ops.ced_project = [this, slot](int rank, int wave) {
        rt_.bind_thread(rank);
        auto & b = bufs_[slot][rank];
        if (const mc_kernel_handle * k = resolved_[rank].ced_project) {
            const mc_io_tensor in[1]  = { { b.residual.ptr, b.residual.bytes } };
            const mc_io_tensor out[2] = { { b.ced_kv.ptr, b.ced_kv.bytes }, { b.ced_idx.ptr, b.ced_idx.bytes } };
            rt_.execute_raw(*k, (uint32_t) wave, in, 1, out, 2, cfg_.async_stream);
        }
    };
    if (cfg_.async_stream) ops.sync_rank = [this](int rank) { rt_.sync(rank); };
    return ops;
}

dsv41_step_ops dsv41_rank_engine::make_dp4_step_ops(const dsv41_batch_plan & bp, bool in_graph_comm) {
    const int merged_rows = std::max(1, bp.merged_moe_rows);
    const int local_rows  = std::max(1, bp.local_rows_per_rank);
    ensure_buffers(merged_rows);
    const int slot = active_slot_;
    if (!bp.valid_mask.empty()) {
        for (int r = 0; r < cfg_.world; ++r) {
            rt_.memcpy_h2d(r, bufs_[slot][r].valid_mask.ptr, bp.valid_mask.data(),
                           std::min(bp.valid_mask.size(), bufs_[slot][r].valid_mask.bytes));
        }
    }
    const size_t h_bytes     = (size_t) cfg_.hidden * sizeof(uint16_t);
    const size_t local_bytes = (size_t) local_rows * h_bytes;
    const size_t full_bytes  = (size_t) merged_rows * h_bytes;

    dsv41_step_ops ops;
    ops.attn_mode        = dsv41_attn_parallel_mode::DP4_ALLGATHER;
    ops.device_side_comm = false;
    ops.attn = [this, slot, local_bytes, in_graph_comm](
                   int rank, int layer, int /*wave*/, uint16_t * host_local_out) {
        rt_.bind_thread(rank);
        auto & b = bufs_[slot][rank];
        const auto & res = resolved_[rank];
        const mc_kernel_handle * k = (layer >= DSV41_LAYERS) ? res.dspark_draft : res.attn_ver_dp4[layer];
        const uint32_t group = (layer >= DSV41_LAYERS) ? (uint32_t) (layer - DSV41_LAYERS) : (uint32_t) layer;
        if (k) {
            const mc_io_tensor in[1]  = { { b.residual.ptr, local_bytes } };
            const mc_io_tensor out[1] = { { b.attn_local.ptr, local_bytes } };
            rt_.execute_raw(*k, group, in, 1, out, 1, cfg_.async_stream);
        }
        if (!in_graph_comm && host_local_out) rt_.memcpy_d2h(rank, host_local_out, b.attn_local.ptr, local_bytes);
    };
    ops.moe = make_moe_op(slot, merged_rows, full_bytes, /*is_prefill=*/false, in_graph_comm, /*with_valid_mask=*/true, /*tap_dspark=*/false);
    if (cfg_.async_stream) ops.sync_rank = [this](int rank) { rt_.sync(rank); };
    return ops;
}

dsv41_step_ops dsv41_rank_engine::make_tp4_step_ops(bool is_prefill, int rows, bool in_graph_comm) {
    ensure_buffers(rows);
    const int    slot       = active_slot_;
    const size_t full_bytes = (size_t) rows * (size_t) cfg_.hidden * sizeof(uint16_t);

    dsv41_step_ops ops;
    ops.attn_mode        = dsv41_attn_parallel_mode::TP4_ALLREDUCE;
    ops.device_side_comm = in_graph_comm;
    ops.engram_apply = [this, slot, full_bytes](int rank, int layer, int /*wave*/) {
        rt_.bind_thread(rank);
        rt_.wait_dma_event_on_compute(rank);
        auto & b = bufs_[slot][rank];
        if (const mc_kernel_handle * k = resolved_[rank].engram_fused) {
            const mc_io_tensor in[2]  = { { b.residual.ptr, full_bytes }, { b.engram_feat.ptr, b.engram_feat.bytes } };
            const mc_io_tensor out[1] = { { b.residual.ptr, full_bytes } };
            rt_.execute_raw(*k, (uint32_t) layer, in, 2, out, 1, cfg_.async_stream);
        }
    };
    ops.attn = [this, slot, is_prefill, full_bytes, in_graph_comm](
                   int rank, int layer, int /*wave*/, uint16_t * host_full_out) {
        rt_.bind_thread(rank);
        auto & b = bufs_[slot][rank];
        const auto & res = resolved_[rank];
        const mc_kernel_handle * k = (layer >= DSV41_LAYERS)
            ? res.dspark_draft
            : (is_prefill ? res.attn_pre_tp4[layer] : res.attn_ver_tp4[layer]);
        const uint32_t group = (layer >= DSV41_LAYERS) ? (uint32_t) (layer - DSV41_LAYERS) : (uint32_t) layer;
        if (k) {
            const mc_io_tensor in[1]  = { { b.residual.ptr, full_bytes } };
            const mc_io_tensor out[1] = { { b.attn_full.ptr, full_bytes } };
            rt_.execute_raw(*k, group, in, 1, out, 1, cfg_.async_stream);
        }
        if (!in_graph_comm && host_full_out) rt_.memcpy_d2h(rank, host_full_out, b.attn_full.ptr, full_bytes);
    };
    ops.moe = make_moe_op(slot, rows, full_bytes, is_prefill, in_graph_comm, /*with_valid_mask=*/true, /*tap_dspark=*/false);
    if (cfg_.async_stream) ops.sync_rank = [this](int rank) { rt_.sync(rank); };
    return ops;
}

bool dsv41_rank_engine::prefetch_engram_async(int rank, const uint16_t * feat_bf16, int rows) {
    ensure_buffers(rows);
    auto & b = buf(rank);
    const size_t bytes = (size_t) rows * 6144u * sizeof(uint16_t);
    const void * src = feat_bf16;
    if (b.pinned_engram && b.pinned_bytes >= bytes) {
        std::memcpy(b.pinned_engram, feat_bf16, bytes);
        src = b.pinned_engram;
    }
    if (!rt_.memcpy_h2d_dma(rank, b.engram_feat.ptr, src, bytes)) {
        return false;
    }
    return rt_.record_dma_event(rank);
}

bool dsv41_rank_engine::run_dspark_seed(int rank) {
    const mc_kernel_handle * k = resolved_[rank].dspark_seed;
    if (!k) return true;
    auto & b = buf(rank);
    const mc_io_tensor in[1]  = { { b.dspark_taps.ptr, b.dspark_taps.bytes } };
    const mc_io_tensor out[1] = { { b.dspark_seed.ptr, b.dspark_seed.bytes } };
    return rt_.execute_raw(*k, 0, in, 1, out, 1, false);
}

vocab_shard_top1 dsv41_rank_engine::run_lm_head_top1(int rank, int rows, int row) {
    ensure_buffers(rows);
    auto & b = buf(rank);
    const size_t full_bytes = (size_t) rows * (size_t) cfg_.hidden * sizeof(uint16_t);

    if (const mc_kernel_handle * lm_fused = resolved_[rank].lm_head_fused) {
        const mc_io_tensor in[1] = { { b.residual.ptr, full_bytes } };
        const mc_io_tensor out[2] = {
            { b.lm_max_val.ptr, (size_t) rows * 4u * sizeof(float) },
            { b.lm_argmax.ptr, (size_t) rows * 4u * sizeof(int32_t) },
        };
        rt_.execute_raw(*lm_fused, 0, in, 1, out, 2, false);
        float   vals[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
        int32_t ids[4]  = { 0, 0, 0, 0 };
        const size_t r_idx = (size_t) std::min(row, rows - 1);
        rt_.memcpy_d2h(rank, vals, static_cast<const float *>(b.lm_max_val.ptr) + r_idx * 4u, 4u * sizeof(float));
        rt_.memcpy_d2h(rank, ids, static_cast<const int32_t *>(b.lm_argmax.ptr) + r_idx * 4u, 4u * sizeof(int32_t));
        vocab_shard_top1 best;
        for (int c = 0; c < 4; ++c) {
            if (vals[c] > best.val) {
                best.val = vals[c];
                best.id  = ids[c];
            }
        }
        return best;
    }

    if (const mc_kernel_handle * fin = resolved_[rank].finish_res) {
        const mc_io_tensor in[2]  = { { b.moe_partial.ptr, full_bytes }, { b.residual.ptr, full_bytes } };
        const mc_io_tensor out[1] = { { b.residual.ptr, full_bytes } };
        rt_.execute_raw(*fin, 0, in, 2, out, 1, false);
    }

    const int    vocab_shard = (cfg_.vocab_size + cfg_.world - 1) / cfg_.world;
    const size_t shard_bytes = (size_t) rows * (size_t) vocab_shard * sizeof(float);
    if (const mc_kernel_handle * lm = resolved_[rank].lm_head) {
        const mc_io_tensor in[1]  = { { b.residual.ptr, full_bytes } };
        const mc_io_tensor out[1] = { { b.logits_shard.ptr, shard_bytes } };
        rt_.execute_raw(*lm, 0, in, 1, out, 1, false);
    }

    std::vector<float> host_row(vocab_shard, -1e30f);
    const size_t       row_off = (size_t) std::min(row, rows - 1) * (size_t) vocab_shard * sizeof(float);
    rt_.memcpy_d2h(rank, host_row.data(), static_cast<const uint8_t *>(b.logits_shard.ptr) + row_off,
                   (size_t) vocab_shard * sizeof(float));

    vocab_shard_top1 best;
    best.id = rank * vocab_shard;
    for (int i = 0; i < vocab_shard; ++i) {
        if (host_row[i] > best.val) {
            best.val = host_row[i];
            best.id  = rank * vocab_shard + i;
        }
    }
    return best;
}

bool dsv41_pread_file_slice(const std::string & path, uint64_t offset, void * dst, size_t bytes) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    uint8_t * out = static_cast<uint8_t *>(dst);
    size_t    done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, out + done, bytes - done, (off_t) (offset + done));
        if (n <= 0) {
            ::close(fd);
            return false;
        }
        done += (size_t) n;
    }
    ::close(fd);
    return true;
}

}  // namespace axera
