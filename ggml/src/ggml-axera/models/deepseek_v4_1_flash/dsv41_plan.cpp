// Axera NPU backend: DeepSeek-V4.1-Flash 4-chip TP4+EP4 + CED + DSpark planner and executor.
#include "dsv41_plan.h"

#include <algorithm>
#include <future>
#include <unordered_map>
#include <cassert>
#include <vector>

namespace axera {

dsv41_layer_spec dsv41_describe_layer(int layer) {
    dsv41_layer_spec s;
    s.layer         = layer;
    s.has_engram    = (layer == 1 || layer == 14);
    s.is_dspark_tap = (layer >= 37 && layer <= 39);
    if (layer < 2) {
        s.mode = dsv41_layer_mode::SWA;
        return s;
    }
    if (layer < 20) {
        s.ratio = 2;
        if (layer == 2 || layer == 8 || layer == 14) {
            s.mode             = dsv41_layer_mode::FULL;
            s.kv_source        = layer;
            s.selection_source = layer;
        } else {
            s.mode             = dsv41_layer_mode::REUSE_R2;
            s.kv_source        = layer < 8 ? 2 : (layer < 14 ? 8 : 14);
            s.selection_source = s.kv_source;
        }
        return s;
    }
    s.ratio     = 1;
    s.kv_source = 20;
    if (layer == 20) {
        s.mode             = dsv41_layer_mode::PUBLISH;
        s.selection_source = 20;
    } else if (layer == 24 || layer == 28 || layer == 32 || layer == 36) {
        s.mode             = dsv41_layer_mode::REINDEX;
        s.selection_source = layer;
    } else {
        s.mode             = dsv41_layer_mode::REUSE_R1;
        s.selection_source = layer < 24 ? 20 : (layer < 28 ? 24 : (layer < 32 ? 28 : (layer < 36 ? 32 : 36)));
    }
    return s;
}

const char * dsv41_layer_role_prefix(dsv41_layer_mode mode) {
    switch (mode) {
        case dsv41_layer_mode::SWA:      return "attn_swa";
        case dsv41_layer_mode::FULL:     return "attn_full";
        case dsv41_layer_mode::REUSE_R2: return "attn_reuse_r2";
        case dsv41_layer_mode::PUBLISH:  return "attn_publish";
        case dsv41_layer_mode::REINDEX:  return "attn_reindex";
        case dsv41_layer_mode::REUSE_R1: return "attn_reuse_r1";
    }
    return "attn_swa";
}

dsv41_ced_plan dsv41_plan_prefill(int n_tokens, bool enable_ced, int replay_rows) {
    dsv41_ced_plan p;
    p.n_tokens  = std::max(0, n_tokens);
    p.enc_waves = (p.n_tokens + DSV41_PREFILL_WAVE_ROWS - 1) / DSV41_PREFILL_WAVE_ROWS;
    if (enable_ced && p.n_tokens > replay_rows) {
        p.use_ced       = true;
        p.replay_rows   = replay_rows;
        p.replay_offset = p.n_tokens - replay_rows;
        p.dec_waves     = (p.replay_rows + DSV41_PREFILL_WAVE_ROWS - 1) / DSV41_PREFILL_WAVE_ROWS;
    } else {
        p.use_ced       = false;
        p.replay_rows   = p.n_tokens;
        p.replay_offset = 0;
        p.dec_waves     = p.enc_waves;
    }
    // Each executed (layer, wave) runs 1 Attention AllGather + 1 MoE AllReduce = 2 collectives.
    // CED projection between layer 19 and 20 adds 1 AllGather per encoder wave (when CED active).
    const uint64_t enc_coll = (uint64_t) 20 * (uint64_t) p.enc_waves * 2ULL;
    const uint64_t ced_coll = p.use_ced ? (uint64_t) p.enc_waves : 0ULL;
    const uint64_t dec_coll = (uint64_t) 20 * (uint64_t) p.dec_waves * 2ULL;
    p.expected_collectives  = enc_coll + ced_coll + dec_coll;
    return p;
}

void dsv41_dspark_state::commit_verify(int accepted, int n_verify) {
    assert(accepted >= 1 && accepted <= n_verify);
    committed_pos += accepted;
    carry_pending  = ((committed_pos & 1) != 0);
    if (n_verify > 1) {
        ++rounds;
        total_accepted += accepted;
        if (rounds >= min_gate_rounds) {
            const float avg_tau = (float) total_accepted / (float) rounds;
            if (avg_tau < close_tau) {
                dspark_active = false;
            }
        }
    }
}

void dsv41_dspark_state::commit_ngram_tokens(const int32_t * tokens, int accepted) {
    for (int i = 0; i < accepted; ++i) {
        ngram_hist[0] = ngram_hist[1];
        ngram_hist[1] = ngram_hist[2];
        ngram_hist[2] = tokens[i];
    }
}

void dsv41_dspark_state::reset(int64_t pos) {
    committed_pos  = pos;
    carry_pending  = ((pos & 1) != 0);
    dspark_active  = true;
    rounds         = 0;
    total_accepted = 0;
    ngram_hist[0] = ngram_hist[1] = ngram_hist[2] = 0;
}

static inline uint64_t dsv41_mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}

dsv41_engram_coalesced dsv41_coalesce_engram_hashes(int layer,
                                                    const int32_t * token_ids,
                                                    const int32_t * prev3_per_token,
                                                    int n_tokens,
                                                    const uint8_t * valid_mask) {
    dsv41_engram_coalesced out;
    out.layer    = layer;
    out.n_tokens = n_tokens;
    out.gather_idx.assign((size_t) n_tokens * DSV41_ENGRAM_FEATURES, 0);
    const uint64_t table_n = (layer == 1) ? DSV41_ENGRAM_TABLE_L1 : DSV41_ENGRAM_TABLE_L14;
    std::unordered_map<uint32_t, uint32_t> dedup;
    dedup.reserve((size_t) n_tokens * DSV41_ENGRAM_FEATURES);
    for (int t = 0; t < n_tokens; ++t) {
        if (valid_mask && !valid_mask[t]) continue;
        const int32_t t0 = token_ids[t];
        const int32_t p1 = prev3_per_token[t * 3 + 2];
        const int32_t p2 = prev3_per_token[t * 3 + 1];
        const int32_t p3 = prev3_per_token[t * 3 + 0];
        const uint64_t ng[3] = {
            dsv41_mix64((uint64_t) (uint32_t) p1 ^ ((uint64_t) (uint32_t) t0 << 32)),
            dsv41_mix64((uint64_t) (uint32_t) p2 ^ dsv41_mix64((uint64_t) (uint32_t) p1 ^ ((uint64_t) (uint32_t) t0 << 32))),
            dsv41_mix64((uint64_t) (uint32_t) p3 ^ dsv41_mix64((uint64_t) (uint32_t) p2 ^ dsv41_mix64((uint64_t) (uint32_t) p1 ^ ((uint64_t) (uint32_t) t0 << 32)))),
        };
        for (int ord = 0; ord < 3; ++ord) {
            for (int h = 0; h < 8; ++h) {
                const uint64_t seed = ((uint64_t) layer << 8) | (uint64_t) (ord * 8 + h);
                const uint32_t row  = (uint32_t) (dsv41_mix64(ng[ord] ^ (seed * 0x9e3779b97f4a7c15ULL)) % table_n);
                auto [it, inserted] = dedup.emplace(row, (uint32_t) out.unique_rows.size());
                if (inserted) out.unique_rows.push_back(row);
                out.gather_idx[(size_t) t * DSV41_ENGRAM_FEATURES + (size_t) (ord * 8 + h)] = it->second;
                ++out.raw_lookups;
            }
        }
    }
    return out;
}

vocab_shard_top1 dsv41_reduce_vocab_top1(const vocab_shard_top1 * rank_top1, int world) {
    vocab_shard_top1 best = rank_top1[0];
    for (int r = 1; r < world; ++r) {
        if (rank_top1[r].val > best.val) {
            best = rank_top1[r];
        }
    }
    return best;
}

dsv41_run_summary dsv41_execute_prefill(comm_group & comm,
                                        multichip_scheduler & sched,
                                        const dsv41_ced_plan & plan,
                                        int wave_rows,
                                        int hidden,
                                        const dsv41_step_ops & ops) {
    const int    W          = comm.world();
    const int    local_rows = std::max(1, wave_rows / W);
    const size_t shard_n    = (size_t) local_rows * (size_t) hidden;
    const size_t full_n     = (size_t) W * shard_n;

    // Double-buffered per-rank staging for dual-wave overlap (2 slots per rank).
    std::vector<std::vector<uint16_t>> local_buf((size_t) W * 2, std::vector<uint16_t>(shard_n, 0));
    std::vector<std::vector<uint16_t>> full_buf((size_t) W * 2, std::vector<uint16_t>(full_n, 0));
    std::vector<std::vector<uint16_t>> moe_buf((size_t) W * 2, std::vector<uint16_t>(full_n, 0));

    sched.run_ranks([&](int r) { comm.reset_step_counters(r); });

    auto run_stage_layers = [&](int l_beg, int l_end, int n_waves) {
        for (int l = l_beg; l < l_end; ++l) {
            // Attention stage (overlapped across waves when sched.config().async_overlap && n_waves >= 2)
            sched.run_pipelined_waves(
                n_waves,
                [&](int r, int w) {
                    const size_t slot = (size_t) r * 2 + (size_t) (w & 1);
                    ops.attn(r, l, w, local_buf[slot].data());
                },
                [&](int r, int w) {
                    const size_t slot = (size_t) r * 2 + (size_t) (w & 1);
                    comm.all_gather(r, local_buf[slot].data(), full_buf[slot].data(), shard_n * sizeof(uint16_t));
                });
            // MoE stage
            sched.run_pipelined_waves(
                n_waves,
                [&](int r, int w) {
                    const size_t slot = (size_t) r * 2 + (size_t) (w & 1);
                    ops.moe(r, l, w, full_buf[slot].data(), moe_buf[slot].data());
                },
                [&](int r, int w) {
                    const size_t slot = (size_t) r * 2 + (size_t) (w & 1);
                    comm.all_reduce_sum_bf16(r, moe_buf[slot].data(), full_n);
                });
        }
    };

    // 1. Encoder layers 0..19 across all prompt waves
    run_stage_layers(0, 20, plan.enc_waves);

    // 2. CED layer-19 -> layer-20 global KV projection when prompt exceeds replay window
    if (plan.use_ced) {
        sched.run_ranks([&](int r) {
            for (int w = 0; w < plan.enc_waves; ++w) {
                if (ops.ced_project) ops.ced_project(r, w);
                comm.all_gather(r, local_buf[(size_t) r * 2].data(), full_buf[(size_t) r * 2].data(),
                                shard_n * sizeof(uint16_t));
            }
        });
    }

    // 3. Decoder layers 20..39 across replay waves only (saves 44-47% on long prompts)
    run_stage_layers(20, DSV41_LAYERS, plan.dec_waves);

    sched.run_ranks([&](int r) { comm.commit(r, plan.expected_collectives); });

    return {
        plan.expected_collectives,
        DSV41_LAYERS,
        plan.enc_waves + plan.dec_waves,
        plan.use_ced,
    };
}

dsv41_run_summary dsv41_execute_verify_step(comm_group & comm,
                                            multichip_scheduler & sched,
                                            int n_verify,
                                            int hidden,
                                            const dsv41_step_ops & ops,
                                            bool run_dspark_draft) {
    const int    W          = comm.world();
    const int    local_rows = std::max(1, (n_verify + W - 1) / W);
    const size_t shard_n    = (size_t) local_rows * (size_t) hidden;
    const size_t full_n     = (size_t) W * shard_n;
    const int    n_layers   = DSV41_LAYERS + (run_dspark_draft ? DSV41_DSPARK_LAYERS : 0);
    const uint64_t expected = (uint64_t) n_layers * 2ULL;

    std::vector<std::vector<uint16_t>> local_buf(W, std::vector<uint16_t>(shard_n, 0));
    std::vector<std::vector<uint16_t>> full_buf(W, std::vector<uint16_t>(full_n, 0));
    std::vector<std::vector<uint16_t>> moe_buf(W, std::vector<uint16_t>(full_n, 0));

    // Single persistent SPMD dispatch across all 40 (+3 DSpark) layers eliminates 80x host wakeup overhead.
    sched.run_ranks([&](int r) {
        comm.reset_step_counters(r);
        for (int l = 0; l < n_layers; ++l) {
            if (ops.attn_mode == dsv41_attn_parallel_mode::TP4_ALLREDUCE) {
                ops.attn(r, l, 0, full_buf[r].data());
                comm.all_reduce_sum_bf16(r, full_buf[r].data(), full_n);
            } else {
                ops.attn(r, l, 0, local_buf[r].data());
                comm.all_gather(r, local_buf[r].data(), full_buf[r].data(), shard_n * sizeof(uint16_t));
            }
            ops.moe(r, l, 0, full_buf[r].data(), moe_buf[r].data());
            comm.all_reduce_sum_bf16(r, moe_buf[r].data(), full_n);
        }
        if (ops.sync_rank) ops.sync_rank(r);
        comm.commit(r, expected);
    });

    return { expected, n_layers, 1, false };
}

const char * dsv41_dispatch_mode_name(dsv41_dispatch_mode mode) {
    switch (mode) {
        case dsv41_dispatch_mode::SP4_SINGLE: return "sp4_single";
        case dsv41_dispatch_mode::DP4_1SLOT:  return "dp4_1slot";
        case dsv41_dispatch_mode::DP4_2SLOT:  return "dp4_2slot";
    }
    return "sp4_single";
}

int dsv41_snap_moe_batch_rows(int rows) {
    if (rows <= 4)  return 4;
    if (rows <= 8)  return 8;
    if (rows <= 16) return 16;
    if (rows <= 20) return 20;
    if (rows <= 24) return 24;
    if (rows <= 32) return 32;
    return 40;
}

int dsv41_snap_prefill_moe_rows(int rows) {
    if (rows <= 64)  return 64;
    if (rows <= 128) return 128;
    if (rows <= 256) return 256;
    if (rows <= 512) return 512;
    return DSV41_PREFILL_WAVE_ROWS;
}

const char * dsv41_moe_role_for_rows(int rows, bool is_prefill) {
    if (is_prefill) {
        switch (dsv41_snap_prefill_moe_rows(rows)) {
            case 64:  return "moe_pre64";
            case 128: return "moe_pre128";
            case 256: return "moe_pre256";
            case 512: return "moe_pre512";
            default:  return "moe_pre";
        }
    }
    const int snapped = dsv41_snap_moe_batch_rows(rows);
    switch (snapped) {
        case 4:  return "moe_ver4";
        case 8:  return "moe_batch8";
        case 16: return "moe_batch16";
        case 20: return "moe_batch20";
        case 24: return "moe_batch24";
        case 32: return "moe_batch32";
        default: return "moe_batch40";
    }
}

std::vector<dsv41_req_desc> dsv41_select_affinity_batch(const std::vector<dsv41_req_desc> & queue, int max_batch) {
    if ((int) queue.size() <= max_batch || max_batch <= 0) {
        return queue;
    }
    // Count group sizes; group requests by descending affinity-cluster size (preserving FIFO inside each group).
    std::vector<std::pair<uint64_t, int>> counts;
    for (const auto & r : queue) {
        auto it = std::find_if(counts.begin(), counts.end(),
                               [&](const auto & kv) { return kv.first == r.affinity_group; });
        if (it == counts.end()) counts.push_back({ r.affinity_group, 1 });
        else it->second += 1;
    }
    std::stable_sort(counts.begin(), counts.end(),
                     [](const auto & a, const auto & b) { return a.second > b.second; });

    std::vector<dsv41_req_desc> out;
    out.reserve((size_t) max_batch);
    for (const auto & [grp, _] : counts) {
        for (const auto & r : queue) {
            if (r.affinity_group == grp) {
                out.push_back(r);
                if ((int) out.size() == max_batch) return out;
            }
        }
    }
    return out;
}

dsv41_slot_pool::dsv41_slot_pool(int world, int max_slots, int kv_pages_total)
    : world_(std::max(1, world)),
      max_slots_(std::clamp(max_slots, 1, DSV41_MAX_SLOTS)),
      pages_per_slot_(kv_pages_total > 0 ? std::max(1, kv_pages_total / std::max(1, max_slots_)) : 0),
      slots_((size_t) max_slots_) {
    for (int i = 0; i < max_slots_; ++i) {
        slots_[i].kv_page_base = i * pages_per_slot_;
    }
}

dsv41_slot_entry * dsv41_slot_pool::find(int32_t seq_id) {
    for (auto & s : slots_) {
        if (s.active && s.seq_id == seq_id) return &s;
    }
    return nullptr;
}

int dsv41_slot_pool::active_count() const {
    int n = 0;
    for (const auto & s : slots_) {
        if (s.active) ++n;
    }
    return n;
}

int dsv41_slot_pool::rank_slot_count(int rank) const {
    int n = 0;
    for (const auto & s : slots_) {
        if (s.active && s.owner_rank == rank) ++n;
    }
    return n;
}

int64_t dsv41_slot_pool::rank_ctx_load(int rank) const {
    int64_t sum = 0;
    for (const auto & s : slots_) {
        if (s.active && s.owner_rank == rank) sum += s.ctx_len;
    }
    return sum;
}

dsv41_slot_entry & dsv41_slot_pool::allocate_or_get(int32_t seq_id, int64_t est_ctx_len) {
    if (dsv41_slot_entry * existing = find(seq_id)) {
        if (est_ctx_len > existing->ctx_len) existing->ctx_len = est_ctx_len;
        return *existing;
    }

    // Weighted load-balanced rank placement:
    // Primary key: fewest active slots on rank (ensures 1:1 at B=4 and 2:2:2:2 at B=8).
    // Secondary key: lowest cumulative ctx_len (prevents two 64K requests colliding on one chip).
    int     best_rank  = 0;
    int     best_cnt   = 1 << 30;
    int64_t best_load  = (1LL << 60);
    for (int r = 0; r < world_; ++r) {
        const int     cnt  = rank_slot_count(r);
        const int64_t load = rank_ctx_load(r);
        if (cnt < best_cnt || (cnt == best_cnt && load < best_load)) {
            best_rank = r;
            best_cnt  = cnt;
            best_load = load;
        }
    }

    for (auto & s : slots_) {
        if (!s.active) {
            s.active     = true;
            s.seq_id     = seq_id;
            s.owner_rank = best_rank;
            s.ctx_len    = est_ctx_len;
            s.tx.reset(est_ctx_len);
            return s;
        }
    }
    // Slot table saturated: reuse slot 0 deterministically.
    slots_[0].active     = true;
    slots_[0].seq_id     = seq_id;
    slots_[0].owner_rank = best_rank;
    slots_[0].ctx_len    = est_ctx_len;
    slots_[0].tx.reset(est_ctx_len);
    return slots_[0];
}

void dsv41_slot_pool::release_seq(int32_t seq_id) {
    for (auto & s : slots_) {
        if (s.active && s.seq_id == seq_id) {
            s.active  = false;
            s.seq_id  = -1;
            s.ctx_len = 0;
            s.tx.reset(0);
            return;
        }
    }
}

dsv41_batch_plan dsv41_slot_pool::build_batch_plan(const std::vector<dsv41_req_desc> & reqs, bool run_dspark_draft) {
    dsv41_batch_plan bp;
    bp.world       = world_;
    bp.active_reqs = (int) reqs.size();

    if (reqs.empty()) {
        return bp;
    }

    // Ensure every request in this step has a load-balanced owner rank.
    int max_tok_req = 1;
    for (const auto & r : reqs) {
        auto & slot = allocate_or_get(r.seq_id, r.ctx_len);
        const int eff_tok = slot.tx.dspark_active ? r.n_tokens : 1;
        if (eff_tok > max_tok_req) max_tok_req = eff_tok;
    }

    if (bp.active_reqs == 1 || world_ == 1) {
        bp.mode                = dsv41_dispatch_mode::SP4_SINGLE;
        bp.slots_per_rank      = 1;
        bp.slot_width          = std::min(max_tok_req, DSV41_DSPARK_BLOCK_SIZE);
        bp.local_rows_per_rank = std::max(1, (bp.slot_width + world_ - 1) / world_);
        bp.merged_moe_rows     = dsv41_snap_moe_batch_rows(bp.slot_width);
        bp.rank_slot_seqs.assign((size_t) world_, reqs[0].seq_id);
        bp.valid_mask.assign((size_t) bp.merged_moe_rows, 0);
        for (int t = 0; t < std::min(reqs[0].n_tokens, bp.merged_moe_rows); ++t) bp.valid_mask[t] = 1;
        const int n_layers      = DSV41_LAYERS + (run_dspark_draft ? DSV41_DSPARK_LAYERS : 0);
        bp.expected_collectives = (uint64_t) n_layers * 2ULL;
        return bp;
    }

    // Count max active slots assigned to any single rank in this batch.
    std::vector<std::vector<dsv41_req_desc>> per_rank((size_t) world_);
    int max_per_rank = 1;
    for (const auto & r : reqs) {
        dsv41_slot_entry * slot = find(r.seq_id);
        const int          rk   = slot ? slot->owner_rank : 0;
        per_rank[rk].push_back(r);
        if ((int) per_rank[rk].size() > max_per_rank) max_per_rank = (int) per_rank[rk].size();
    }

    bp.slots_per_rank      = std::min(max_per_rank, 2);
    bp.mode                = (bp.slots_per_rank <= 1) ? dsv41_dispatch_mode::DP4_1SLOT : dsv41_dispatch_mode::DP4_2SLOT;
    bp.slot_width          = std::clamp(max_tok_req, 1, DSV41_DSPARK_BLOCK_SIZE);
    bp.local_rows_per_rank = bp.slots_per_rank * bp.slot_width;
    bp.merged_moe_rows     = dsv41_snap_moe_batch_rows(world_ * bp.local_rows_per_rank);

    bp.rank_slot_seqs.assign((size_t) (world_ * bp.slots_per_rank), -1);
    bp.valid_mask.assign((size_t) bp.merged_moe_rows, 0);

    for (int r = 0; r < world_; ++r) {
        for (int s = 0; s < (int) per_rank[r].size() && s < bp.slots_per_rank; ++s) {
            const auto &       req   = per_rank[r][s];
            dsv41_slot_entry * entry = find(req.seq_id);
            bp.rank_slot_seqs[(size_t) (r * bp.slots_per_rank + s)] = req.seq_id;

            // Ragged verify / independent DSpark gate: gated-down slots keep valid=1 only on anchor row 0.
            const int live = (entry && !entry->tx.dspark_active) ? 1 : std::min(req.n_tokens, bp.slot_width);
            const int base = (r * bp.slots_per_rank + s) * bp.slot_width;
            for (int t = 0; t < live && (base + t) < bp.merged_moe_rows; ++t) {
                bp.valid_mask[(size_t) (base + t)] = 1;
            }
        }
    }

    const int n_layers      = DSV41_LAYERS + (run_dspark_draft ? DSV41_DSPARK_LAYERS : 0);
    bp.expected_collectives = (uint64_t) n_layers * 2ULL;  // 1 AllGather + 1 ReduceScatter per layer
    return bp;
}

void dsv41_slot_pool::update_accept_ema(int32_t seq_id, int accepted) {
    if (auto * e = find(seq_id)) {
        const float clamped = (float) std::max(1, std::min(5, accepted));
        e->ema_accept = 0.7f * e->ema_accept + 0.3f * clamped;
    }
}

int dsv41_slot_pool::adaptive_dspark_width(int active_reqs) const {
    float sum = 0.0f;
    int   cnt = 0;
    for (const auto & s : slots_) {
        if (s.active) {
            sum += s.ema_accept;
            ++cnt;
        }
    }
    const float avg = (cnt > 0) ? (sum / (float) cnt) : 3.2f;
    if (avg < 1.25f) return 1;                             // high-entropy: skip wasted draft verify
    if (avg < 2.0f || (active_reqs >= 8 && avg < 2.5f)) return 3;
    if (avg >= 3.0f && active_reqs <= 8) return 5;         // high-accept: full DSpark-5
    return 4;
}

dsv41_mixed_step_plan dsv41_next_mixed_step(int pending_prefill_tokens,
                                            int active_decode_reqs,
                                            int chunk_budget,
                                            int decode_streak) {
    dsv41_mixed_step_plan p;
    p.decode_reqs = std::max(0, active_decode_reqs);
    if (pending_prefill_tokens <= 0) {
        p.is_prefill_chunk = false;
        return p;
    }
    // Interleave: if decode requests are active and haven't had a turn since last prefill chunk,
    // let 1 decode step run first so Decode TPOT never stalls behind a multi-second prompt.
    if (active_decode_reqs > 0 && decode_streak == 0) {
        p.is_prefill_chunk = false;
        p.remaining_prompt = pending_prefill_tokens;
        return p;
    }
    const int budget   = dsv41_snap_prefill_moe_rows(std::max(64, std::min(chunk_budget, 512)));
    const int take     = std::min(pending_prefill_tokens, budget);
    p.is_prefill_chunk = true;
    p.prefill_tokens   = take;
    p.remaining_prompt = pending_prefill_tokens - take;
    return p;
}

static inline void wait_flag(const std::atomic<bool> & flag) {
    while (!flag.load(std::memory_order_acquire)) std::this_thread::yield();
}

static inline void apply_engram_if_needed(int r, int l, const dsv41_step_ops & ops,
                                          const std::atomic<bool> & l1_done,
                                          const std::atomic<bool> & l14_done) {
    if (l == 1)  wait_flag(l1_done);
    if (l == 14) wait_flag(l14_done);
    if ((l == 1 || l == 14) && ops.engram_apply) ops.engram_apply(r, l, 0);
}

static dsv41_run_summary run_40l_step(
    multichip_scheduler & sched,
    int n_layers,
    const dsv41_step_ops & ops,
    const std::function<void(int, const std::atomic<bool> &, const std::atomic<bool> &)> & host_comm_body) {
    const uint64_t exp = (uint64_t) n_layers * 2ULL;
    std::atomic<bool> eng_l1_done{ !ops.engram_prefetch };
    std::atomic<bool> eng_l14_done{ !ops.engram_prefetch };
    if (ops.engram_prefetch) {
        sched.enqueue_bg([&]() { ops.engram_prefetch(1); eng_l1_done.store(true, std::memory_order_release); });
        sched.enqueue_bg([&]() { ops.engram_prefetch(14); eng_l14_done.store(true, std::memory_order_release); });
    }
    if (ops.device_side_comm) {
        sched.run_ranks([&](int r) {
            for (int l = 0; l < n_layers; ++l) {
                apply_engram_if_needed(r, l, ops, eng_l1_done, eng_l14_done);
                ops.attn(r, l, 0, nullptr);
                ops.moe(r, l, 0, nullptr, nullptr);
            }
            if (ops.sync_rank) ops.sync_rank(r);
        });
    } else {
        sched.run_ranks([&](int r) { host_comm_body(r, eng_l1_done, eng_l14_done); });
    }
    if (ops.engram_prefetch) sched.wait_bg();
    return { exp, n_layers, 1, false };
}

dsv41_run_summary dsv41_execute_dp4_step(comm_group & comm,
                                         multichip_scheduler & sched,
                                         const dsv41_batch_plan & bp,
                                         int hidden,
                                         const dsv41_step_ops & ops,
                                         bool run_dspark_draft) {
    const size_t   local_n  = (size_t) std::max(1, bp.local_rows_per_rank) * (size_t) hidden;
    const size_t   moe_n    = std::max((size_t) comm.world() * local_n, (size_t) bp.merged_moe_rows * (size_t) hidden);
    const int      n_layers = DSV41_LAYERS + (run_dspark_draft ? DSV41_DSPARK_LAYERS : 0);
    const uint64_t exp      = (uint64_t) n_layers * 2ULL;

    return run_40l_step(sched, n_layers, ops, [&](int r, const auto & l1_done, const auto & l14_done) {
        thread_local std::vector<uint16_t> local_in, full_attn, moe_part, local_out;
        if (local_in.size()  < local_n) local_in.assign(local_n, 0);
        if (full_attn.size() < moe_n)   full_attn.assign(moe_n, 0);
        if (moe_part.size()  < moe_n)   moe_part.assign(moe_n, 0);
        if (local_out.size() < local_n) local_out.assign(local_n, 0);
        comm.reset_step_counters(r);
        for (int l = 0; l < n_layers; ++l) {
            apply_engram_if_needed(r, l, ops, l1_done, l14_done);
            ops.attn(r, l, 0, local_in.data());
            comm.all_gather(r, local_in.data(), full_attn.data(), local_n * sizeof(uint16_t));
            ops.moe(r, l, 0, full_attn.data(), moe_part.data());
            comm.reduce_scatter_sum_bf16(r, moe_part.data(), local_out.data(), local_n);
        }
        if (ops.sync_rank) ops.sync_rank(r);
        comm.commit(r, exp);
    });
}

dsv41_run_summary dsv41_execute_tp4_step(comm_group & comm,
                                         multichip_scheduler & sched,
                                         int rows,
                                         int hidden,
                                         const dsv41_step_ops & ops,
                                         bool run_dspark_draft) {
    const size_t   full_n   = (size_t) std::max(1, rows) * (size_t) hidden;
    const int      n_layers = DSV41_LAYERS + (run_dspark_draft ? DSV41_DSPARK_LAYERS : 0);
    const uint64_t exp      = (uint64_t) n_layers * 2ULL;

    return run_40l_step(sched, n_layers, ops, [&](int r, const auto & l1_done, const auto & l14_done) {
        thread_local std::vector<uint16_t> attn_buf, moe_buf;
        if (attn_buf.size() < full_n) attn_buf.assign(full_n, 0);
        if (moe_buf.size()  < full_n) moe_buf.assign(full_n, 0);
        comm.reset_step_counters(r);
        for (int l = 0; l < n_layers; ++l) {
            apply_engram_if_needed(r, l, ops, l1_done, l14_done);
            ops.attn(r, l, 0, attn_buf.data());
            comm.all_reduce_sum_bf16(r, attn_buf.data(), full_n);
            ops.moe(r, l, 0, attn_buf.data(), moe_buf.data());
            comm.all_reduce_sum_bf16(r, moe_buf.data(), full_n);
        }
        if (ops.sync_rank) ops.sync_rank(r);
        comm.commit(r, exp);
    });
}

dsv41_tree_draft dsv41_build_binary_draft_tree(int32_t root_token,
                                               const std::vector<std::pair<int32_t, int32_t>> & branch_top2,
                                               int max_nodes) {
    dsv41_tree_draft t;
    t.token_ids.push_back(root_token);
    t.parents.push_back(-1);
    for (size_t p = 0; p < branch_top2.size() && p < t.token_ids.size() && (int) t.token_ids.size() < max_nodes; ++p) {
        t.token_ids.push_back(branch_top2[p].first);
        t.parents.push_back((int32_t) p);
        if ((int) t.token_ids.size() < max_nodes) {
            t.token_ids.push_back(branch_top2[p].second);
            t.parents.push_back((int32_t) p);
        }
    }
    return t;
}

dsv41_tree_verify_result dsv41_verify_draft_tree(const dsv41_tree_draft & tree,
                                                 const std::vector<int32_t> & target_argmax) {
    dsv41_tree_verify_result res;
    if (tree.token_ids.empty() || target_argmax.size() < tree.token_ids.size()) return res;
    int32_t cur = 0;
    res.accepted_nodes.push_back(0);
    res.accepted_tokens.push_back(tree.token_ids[0]);
    while (true) {
        const int32_t want = target_argmax[(size_t) cur];
        res.accepted_tokens.push_back(want);
        int32_t match = -1;
        for (int32_t i = cur + 1; i < (int32_t) tree.token_ids.size(); ++i) {
            if (tree.parents[(size_t) i] == cur && tree.token_ids[(size_t) i] == want) {
                match = i;
                break;
            }
        }
        if (match < 0) break;
        res.accepted_nodes.push_back(match);
        cur = match;
    }
    return res;
}

}  // namespace axera
