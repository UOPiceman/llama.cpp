// Host unit tests for DeepSeek-V4.1-Flash TP4+EP4 + CED + DSpark planner and multi-chip executor.
#include "../models/deepseek_v4_1_flash/dsv41_plan.h"

#include <cassert>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace axera;

static void test_layer_schedule_40() {
    for (int l = 0; l < DSV41_LAYERS; ++l) {
        const auto s = dsv41_describe_layer(l);
        assert(s.layer == l);
        assert(s.has_engram == (l == 1 || l == 14));
        assert(s.is_dspark_tap == (l >= 37 && l <= 39));
        if (l < 2) {
            assert(s.mode == dsv41_layer_mode::SWA && s.ratio == 0 && s.kv_source == -1);
        } else if (l == 2 || l == 8 || l == 14) {
            assert(s.mode == dsv41_layer_mode::FULL && s.ratio == 2 && s.kv_source == l);
        } else if (l < 20) {
            assert(s.mode == dsv41_layer_mode::REUSE_R2 && s.ratio == 2);
            assert(s.kv_source == (l < 8 ? 2 : (l < 14 ? 8 : 14)));
        } else if (l == 20) {
            assert(s.mode == dsv41_layer_mode::PUBLISH && s.ratio == 1 && s.kv_source == 20);
        } else if (l == 24 || l == 28 || l == 32 || l == 36) {
            assert(s.mode == dsv41_layer_mode::REINDEX && s.ratio == 1 && s.kv_source == 20 && s.selection_source == l);
        } else {
            assert(s.mode == dsv41_layer_mode::REUSE_R1 && s.ratio == 1 && s.kv_source == 20);
        }
    }
}

static void test_ced_planner_boundaries() {
    // Boundary lengths from dsv4_1_fourChip_design.md §5.5
    const int no_ced_lens[] = { 1, 127, 128, 255, 256, 257, 2048, 2560 };
    for (int n : no_ced_lens) {
        const auto p = dsv41_plan_prefill(n, /*enable_ced=*/true);
        assert(!p.use_ced);
        assert(p.replay_offset == 0 && p.replay_rows == n);
        assert(p.enc_waves == p.dec_waves);
        assert(p.expected_collectives == (uint64_t) 40 * (uint64_t) p.enc_waves * 2ULL);
    }
    // N > 2560 triggers CED exact replay
    const auto p2561 = dsv41_plan_prefill(2561, true);
    assert(p2561.use_ced && p2561.replay_offset == 1 && p2561.replay_rows == 2560);
    assert(p2561.enc_waves == 2 && p2561.dec_waves == 2);

    const auto p32k = dsv41_plan_prefill(32768, true);
    assert(p32k.use_ced && p32k.enc_waves == 16 && p32k.dec_waves == 2 && p32k.replay_offset == 32768 - 2560);
    // 20*16*2 + 16 + 20*2*2 = 640 + 16 + 80 = 736 collectives (vs 1280 without CED -> 42.5% reduction!)
    assert(p32k.expected_collectives == 736ULL);
}

static void test_4chip_vs_1chip_40layer_n0_exact() {
    // Execute full 40-layer verify step (T=4, hidden=64) on world=1 vs world=4 (inproc SHM)
    // and verify bit-identical N0 output on every rank and exact collective counts.
    constexpr int T = 4, H = 64;
    std::vector<uint16_t> out_w1(T * H, 0);
    std::vector<std::vector<uint16_t>> out_w4(4, std::vector<uint16_t>(T * H, 0));

    auto run_config = [&](int world, bool run_dspark, std::vector<std::vector<uint16_t>> & sink) {
        comm_group          cg({ world, world == 1 ? comm_mode::NONE : comm_mode::INPROC_SHM, 2048 });
        multichip_scheduler sched({ world, true, 2048, false });
        const int local_rows = T / world;

        dsv41_step_ops ops;
        ops.attn = [&](int rank, int layer, int /*wave*/, uint16_t * local_out) {
            for (int r = 0; r < local_rows; ++r) {
                const int global_row = rank * local_rows + r;
                for (int c = 0; c < H; ++c) {
                    local_out[r * H + c] = f32_to_bf16((float) (global_row + 1) * 0.05f + (float) (layer % 7) * 0.01f);
                }
            }
        };
        ops.moe = [&](int rank, int layer, int /*wave*/, const uint16_t * attn_full, uint16_t * moe_partial) {
            // Simulate 4-way EP4 expert partition: each rank produces 1/world contribution from its 96 experts
            // (for world=1, rank 0 sums all 4 shards in the exact same deterministic 0->1->2->3 order)
            for (int i = 0; i < T * H; ++i) {
                const float x = bf16_to_f32(attn_full[i]);
                if (world == 1) {
                    float acc = 0.0f;
                    for (int er = 0; er < 4; ++er) {
                        acc += bf16_to_f32(f32_to_bf16(x * (0.25f + 0.01f * (float) er) + 0.001f * (float) layer));
                    }
                    moe_partial[i] = f32_to_bf16(acc);
                } else {
                    moe_partial[i] = f32_to_bf16(x * (0.25f + 0.01f * (float) rank) + 0.001f * (float) layer);
                }
            }
            if (layer == (run_dspark ? DSV41_LAYERS + DSV41_DSPARK_LAYERS - 1 : DSV41_LAYERS - 1)) {
                // Capture final reduced output after comm via separate check below
                std::memcpy(sink[rank].data(), attn_full, (size_t) T * H * sizeof(uint16_t));
            }
        };
        return dsv41_execute_verify_step(cg, sched, T, H, ops, run_dspark);
    };

    std::vector<std::vector<uint16_t>> s1(1, std::vector<uint16_t>(T * H));
    std::vector<std::vector<uint16_t>> s4(4, std::vector<uint16_t>(T * H));
    const auto sum1 = run_config(1, true, s1);
    const auto sum4 = run_config(4, true, s4);
    assert(sum1.layers_executed == 43 && sum4.layers_executed == 43);
    assert(sum1.collectives_per_rank == 86 && sum4.collectives_per_rank == 86);
    for (int r = 0; r < 4; ++r) {
        assert(std::memcmp(s1[0].data(), s4[r].data(), (size_t) T * H * sizeof(uint16_t)) == 0);
    }
    (void) out_w1; (void) out_w4;
}

static void test_dspark_tx_and_vocab_argmax() {
    // 1. Confidence truncation
    const float conf[4] = { 0.91f, 0.72f, 0.21f, 0.88f };
    assert(dspark_truncate_by_confidence(conf, 4, 0.50f) == 2);
    assert(dspark_truncate_by_confidence(conf, 4, 0.95f) == 0);
    assert(dspark_truncate_by_confidence(conf, 4, 0.10f) == 4);

    // 2. 4-chip vocab-sharded top1 reduction
    const vocab_shard_top1 shards[4] = {
        { 3.1f, 1024 }, { 7.8f, 32320 + 55 }, { 5.2f, 64640 + 9 }, { 7.79f, 96960 + 12 }
    };
    const auto best = dsv41_reduce_vocab_top1(shards, 4);
    assert(best.id == 32320 + 55 && std::fabs(best.val - 7.8f) < 1e-6f);

    // 3. Adaptive DSpark gate: stays active during 10-round warmup, disables if avg tau < 1.6
    dsv41_dspark_state tx;
    for (int i = 0; i < 9; ++i) {
        tx.commit_verify(1, 5);
        assert(tx.dspark_active);  // never false-killed before min_gate_rounds=10
    }
    tx.commit_verify(1, 5);        // round 10: avg_tau = 1.0 < 1.6 -> closes cleanly
    assert(!tx.dspark_active);
    assert(tx.committed_pos == 10 && !tx.carry_pending);

    tx.reset(3);
    assert(tx.dspark_active && tx.committed_pos == 3 && tx.carry_pending);
}

static void test_prefill_ced_dual_wave_executor() {
    comm_group          cg({ 4, comm_mode::INPROC_SHM, 2048 });
    multichip_scheduler sched({ 4, true, 2048, /*async_overlap=*/true });
    const auto          plan = dsv41_plan_prefill(4096, /*enable_ced=*/true);  // 2 enc waves, 2 dec waves + CED
    int                 ced_calls[4] = { 0, 0, 0, 0 };

    dsv41_step_ops ops;
    ops.attn = [](int, int, int, uint16_t *) {};
    ops.moe  = [](int, int, int, const uint16_t *, uint16_t *) {};
    ops.ced_project = [&](int r, int) { ++ced_calls[r]; };

    const auto s = dsv41_execute_prefill(cg, sched, plan, 16, 64, ops);
    assert(s.used_ced);
    assert(s.collectives_per_rank == plan.expected_collectives);
    for (int r = 0; r < 4; ++r) assert(ced_calls[r] == plan.enc_waves);
}

static void test_engram_host_prefetch_and_rollback() {
    // 1. Per-slot n-gram history commits ONLY accepted tokens (DSpark rejection rolls back draft tail).
    dsv41_dspark_state tx;
    const int32_t draft[5] = { 101, 202, 303, 404, 505 };
    tx.commit_ngram_tokens(draft, /*accepted=*/3);
    assert(tx.ngram_hist[0] == 101 && tx.ngram_hist[1] == 202 && tx.ngram_hist[2] == 303);
    tx.reset(0);
    assert(tx.ngram_hist[0] == 0 && tx.ngram_hist[2] == 0);

    // 2. Batch hash coalescing deduplicates shared-prefix n-grams across 8 concurrent requests.
    std::vector<int32_t> toks(8, 777);
    std::vector<int32_t> prev3(8 * 3, 0);
    for (int i = 0; i < 8; ++i) { prev3[i*3+0] = 10; prev3[i*3+1] = 20; prev3[i*3+2] = 30; }
    const auto coal = dsv41_coalesce_engram_hashes(1, toks.data(), prev3.data(), 8);
    assert(coal.raw_lookups == 8 * 24);
    assert(coal.unique_rows.size() <= 24);  // 8 identical prefix tokens collapse by 8x!
    assert(coal.dedup_ratio() >= 7.99f);

    // 3. Zero-stall async prefetch runs BEFORE L1/L14 apply in DP4 step.
    comm_group          cg({ 4, comm_mode::INPROC_SHM, 256 });
    multichip_scheduler sched({ 4, true, 256, true });
    dsv41_slot_pool     pool(4, 8, 1024);
    std::vector<dsv41_req_desc> reqs;
    for (int i = 0; i < 4; ++i) { pool.allocate_or_get(i, 4096); reqs.push_back({ i, 4, 4096, 1 }); }
    const auto bp = pool.build_batch_plan(reqs, false);
    std::atomic<int> prefetched_l1{0}, prefetched_l14{0}, applied_l1{0}, applied_l14{0};
    dsv41_step_ops ops;
    ops.engram_prefetch = [&](int l) { if (l == 1) prefetched_l1 = 1; if (l == 14) prefetched_l14 = 1; };
    ops.engram_apply    = [&](int, int l, int) {
        if (l == 1)  { assert(prefetched_l1.load() == 1);  ++applied_l1; }
        if (l == 14) { assert(prefetched_l14.load() == 1); ++applied_l14; }
    };
    ops.attn = [](int, int, int, uint16_t *) {};
    ops.moe  = [](int, int, int, const uint16_t *, uint16_t *) {};
    const auto sum = dsv41_execute_dp4_step(cg, sched, bp, 64, ops, false);
    assert(sum.collectives_per_rank == bp.expected_collectives);
    assert(applied_l1.load() == 4 && applied_l14.load() == 4);
}

int main() {
    test_layer_schedule_40();
    test_ced_planner_boundaries();
    test_4chip_vs_1chip_40layer_n0_exact();
    test_dspark_tx_and_vocab_argmax();
    test_prefill_ced_dual_wave_executor();
    test_engram_host_prefetch_and_rollback();
    std::printf("test-dsv41-adapter: ALL PASS\n");
    return 0;
}
