// Host unit tests for M1.5 mc_device_runtime + dsv41_rank_engine (world=1 and world=4, SDK-free).
#include "../core/axcl_runtime.h"
#include "../core/comm.h"
#include "../core/multichip_sched.h"
#include "../models/deepseek_v4_1_flash/dsv41_engine.h"
#include "../models/deepseek_v4_1_flash/dsv41_plan.h"

#include <atomic>
#include <cassert>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace axera;

namespace {

std::map<std::string, std::string> make_19_roles() {
    return {
        { "attn_swa_pre",      "dsv41_attn_swa_pre_w4.axmodel"      },
        { "attn_swa_ver4",     "dsv41_attn_swa_ver4_w4.axmodel"     },
        { "attn_full_pre",     "dsv41_attn_full_pre_w4.axmodel"     },
        { "attn_full_ver4",    "dsv41_attn_full_ver4_w4.axmodel"    },
        { "attn_reuse_r2_pre", "dsv41_attn_reuse_r2_pre_w4.axmodel" },
        { "attn_reuse_r2_ver4","dsv41_attn_reuse_r2_ver4_w4.axmodel"},
        { "attn_publish_pre",  "dsv41_attn_publish_pre_w4.axmodel"  },
        { "attn_publish_ver4", "dsv41_attn_publish_ver4_w4.axmodel" },
        { "attn_reindex_pre",  "dsv41_attn_reindex_pre_w4.axmodel"  },
        { "attn_reindex_ver4", "dsv41_attn_reindex_ver4_w4.axmodel" },
        { "attn_reuse_r1_pre", "dsv41_attn_reuse_r1_pre_w4.axmodel" },
        { "attn_reuse_r1_ver4","dsv41_attn_reuse_r1_ver4_w4.axmodel"},
        { "moe_pre",           "dsv41_moe_pre_w4.axmodel"           },
        { "moe_ver4",          "dsv41_moe_ver4_w4.axmodel"          },
        { "moe_batch8",        "dsv41_moe_batch8_w4.axmodel"        },
        { "moe_batch16",       "dsv41_moe_batch16_w4.axmodel"       },
        { "moe_batch20",       "dsv41_moe_batch20_w4.axmodel"       },
        { "moe_batch24",       "dsv41_moe_batch24_w4.axmodel"       },
        { "moe_batch32",       "dsv41_moe_batch32_w4.axmodel"       },
        { "moe_batch40",       "dsv41_moe_batch40_w4.axmodel"       },
        { "finish_res",        "dsv41_finish_res_w4.axmodel"        },
        { "lm_head",           "dsv41_lm_head_w4.axmodel"           },
        { "ced_kv_proj",       "dsv41_ced_kv_proj_w4.axmodel"       },
        { "dspark.seed",       "dsv41_dspark_seed_w4.axmodel"       },
        { "dspark.draft",      "dsv41_dspark_draft_w4.axmodel"      },
    };
}

void test_mc_runtime_basics() {
    mc_device_runtime rt;
    assert(rt.init(4, /*prefer_axcl=*/false));
    assert(rt.kind() == mc_backend_kind::HOST_SIM);
    assert(rt.world() == 4);

    for (int r = 0; r < 4; ++r) {
        assert(rt.bind_thread(r));
        mc_buffer b0 = rt.alloc(r, 1024);
        mc_buffer b1 = rt.alloc(r, 1024);
        assert(b0.ptr != nullptr && b1.ptr != nullptr);
        assert((reinterpret_cast<uintptr_t>(b0.ptr) % 128u) == 0u);

        std::vector<uint8_t> src(1024, (uint8_t) (0x20 + r));
        std::vector<uint8_t> dst(1024, 0);
        assert(rt.memcpy_h2d(r, b0.ptr, src.data(), 1024));
        assert(rt.memcpy_d2d(r, b1.ptr, b0.ptr, 1024));
        assert(rt.memcpy_d2h(r, dst.data(), b1.ptr, 1024));
        assert(dst == src);

        mc_kernel_handle h;
        assert(rt.load_kernel(r, "moe_ver4", "/fake/rank/moe.axmodel", h));
        assert(h.loaded);
        assert(rt.execute(h, (uint32_t) r, { { b0.ptr, 1024 } }, { { b1.ptr, 1024 } }));
        rt.unload_kernel(h);
        rt.free(b0);
        rt.free(b1);

        const mc_rank_stats st = rt.stats(r);
        assert(st.exec_calls == 1);
        assert(st.bytes_h2d == 1024);
        assert(st.bytes_d2d == 1024);
        assert(st.bytes_d2h == 1024);
    }
    assert(rt.sync_all());
    rt.finalize();
    printf("[PASS] test_mc_runtime_basics\n");
}

void test_dsv41_engine_prefill_ced_and_dspark() {
    constexpr int W      = 4;
    constexpr int HIDDEN = 64;
    constexpr int VOCAB  = 128;

    dsv41_engine_config cfg;
    cfg.world       = W;
    cfg.dir         = "/fake/dsv41";
    cfg.rank_dirs   = { "rank_0", "rank_1", "rank_2", "rank_3" };
    cfg.role_files  = make_19_roles();
    cfg.prefer_axcl = false;
    cfg.hidden      = HIDDEN;
    cfg.vocab_size  = VOCAB;

    dsv41_rank_engine eng;
    assert(eng.init(cfg));
    for (int r = 0; r < W; ++r) {
        assert(eng.loaded_kernel_count(r) == 25);
    }

    // Install deterministic sim hook: lm_head writes peak logit on rank 2, local idx 7 (global id = 2*32 + 7 = 71).
    std::atomic<int> ced_calls{0};
    std::atomic<int> seed_calls{0};
    eng.runtime().set_sim_executor([&](const mc_kernel_handle & k, uint32_t /*group*/,
                                       const std::vector<mc_io_tensor> & ins,
                                       const std::vector<mc_io_tensor> & outs) -> bool {
        if (k.role == "ced_kv_proj") {
            ced_calls.fetch_add(1, std::memory_order_relaxed);
        } else if (k.role == "dspark.seed") {
            seed_calls.fetch_add(1, std::memory_order_relaxed);
        } else if (k.role == "lm_head" && !outs.empty() && outs[0].ptr) {
            float * logits = static_cast<float *>(outs[0].ptr);
            const size_t n = outs[0].bytes / sizeof(float);
            for (size_t i = 0; i < n; ++i) logits[i] = -1.0f;
            const int shard = VOCAB / W;
            // Write unique peak per rank on last row (row 4 of 5).
            const size_t row_off = 4u * (size_t) shard;
            if (row_off + 7 < n) {
                logits[row_off + 7] = (k.rank == 2) ? 9.5f : float(k.rank);
            }
        } else if (!ins.empty() && !outs.empty() && ins[0].ptr && outs[0].ptr) {
            const size_t n = std::min<size_t>(ins[0].bytes, outs[0].bytes);
            if (outs[0].ptr != ins[0].ptr) {
                std::memcpy(outs[0].ptr, ins[0].ptr, n);
            }
        }
        return true;
    });

    comm_group          comm(comm_options{ W, comm_mode::INPROC_SHM, 64 });
    multichip_scheduler sched(sched_config{ W, true, 64, true });

    // 1. CED Prefill (4096 tokens -> enc_waves=2, dec_waves=2, ced_kv_proj=2/rank)
    const dsv41_ced_plan plan = dsv41_plan_prefill(4096, /*enable_ced=*/true, DSV41_CED_REPLAY_ROWS);
    assert(plan.use_ced && plan.enc_waves == 2 && plan.dec_waves == 2);
    {
        const int wave_rows = 16;
        std::vector<uint16_t> x((size_t) wave_rows * HIDDEN, 0x3f80u);
        assert(eng.upload_input_bf16(x.data(), wave_rows));
        dsv41_step_ops ops = eng.make_step_ops(/*is_prefill=*/true, wave_rows, /*in_graph_comm=*/false);
        dsv41_execute_prefill(comm, sched, plan, wave_rows, HIDDEN, ops);
        assert(comm.calls(0) == plan.expected_collectives);
        assert(ced_calls.load() == W * plan.enc_waves);
        // Each rank ran: 2*20*(attn+moe)=80 + 2*ced + 2*20*(attn+moe)=80 = 162 kernel calls
        for (int r = 0; r < W; ++r) {
            assert(eng.runtime().stats(r).exec_calls == 162);
        }
    }

    // 2. DSpark Verify (T=5, run_draft=true) + target taps + seed + 4-chip vocab top1
    {
        constexpr int T = 5;
        std::vector<uint16_t> x((size_t) T * HIDDEN, 0x3f80u);
        assert(eng.upload_input_bf16(x.data(), T));
        dsv41_step_ops ops = eng.make_step_ops(/*is_prefill=*/false, T, /*in_graph_comm=*/false);
        dsv41_execute_verify_step(comm, sched, T, HIDDEN, ops, /*run_dspark_draft=*/true);
        assert(comm.calls(0) == 86);  // 40*2 + 3*2 (step counters reset per step)

        std::vector<vocab_shard_top1> top1(W);
        sched.run_ranks([&](int r) {
            assert(eng.run_dspark_seed(r));
            top1[r] = eng.run_lm_head_top1(r, T, T - 1);
        });
        const vocab_shard_top1 best = dsv41_reduce_vocab_top1(top1.data(), W);
        assert(best.id == 2 * (VOCAB / W) + 7);
        assert(std::fabs(best.val - 9.5f) < 1e-5f);
        assert(seed_calls.load() == W);

        // Per rank: +80 backbone + 6 draft + 1 seed + 1 finish_res + 1 lm_head = +89 -> 251 total
        const uint64_t expected_taps_d2d = 3u * T * HIDDEN * sizeof(uint16_t);
        for (int r = 0; r < W; ++r) {
            const mc_rank_stats st = eng.runtime().stats(r);
            assert(st.exec_calls == 251);
            assert(st.bytes_d2d == expected_taps_d2d);
        }
    }

    assert(eng.runtime().sync_all());
    printf("[PASS] test_dsv41_engine_prefill_ced_and_dspark\n");
}

void test_route_k_zero_host_staging_and_world1_compat() {
    // Route K (in_graph_comm=true) must perform 0 intermediate H2D/D2H during verify layers.
    dsv41_engine_config cfg4;
    cfg4.world       = 4;
    cfg4.role_files  = make_19_roles();
    cfg4.prefer_axcl = false;
    cfg4.hidden      = 64;
    cfg4.vocab_size  = 128;

    dsv41_rank_engine eng4;
    assert(eng4.init(cfg4));
    comm_group          comm4(comm_options{ 4, comm_mode::NEULINK_IN_GRAPH, 64 });
    multichip_scheduler sched4(sched_config{ 4, true, 64, true });
    dsv41_step_ops      ops4 = eng4.make_step_ops(/*is_prefill=*/false, 4, /*in_graph_comm=*/true);
    dsv41_execute_verify_step(comm4, sched4, 4, 64, ops4, false);
    for (int r = 0; r < 4; ++r) {
        const mc_rank_stats st = eng4.runtime().stats(r);
        assert(st.exec_calls == 80);
        assert(st.bytes_h2d == 0);
        assert(st.bytes_d2h == 0);
    }

    // Single-chip world=1 backward compatibility.
    dsv41_engine_config cfg1 = cfg4;
    cfg1.world = 1;
    dsv41_rank_engine eng1;
    assert(eng1.init(cfg1));
    assert(eng1.loaded_kernel_count(0) == 25);
    comm_group          comm1(comm_options{ 1, comm_mode::NONE, 0 });
    multichip_scheduler sched1(sched_config{ 1, false, 0, false });
    dsv41_step_ops      ops1 = eng1.make_step_ops(/*is_prefill=*/false, 4, /*in_graph_comm=*/true);
    dsv41_execute_verify_step(comm1, sched1, 4, 64, ops1, false);
    assert(eng1.runtime().stats(0).exec_calls == 80);
    assert(comm1.calls(0) == 80);

    printf("[PASS] test_route_k_zero_host_staging_and_world1_compat\n");
}

}  // namespace


void test_reduce_scatter_n0_vs_all_reduce() {
    constexpr int    W           = 4;
    constexpr size_t LOCAL_ELEMS = 512;
    constexpr size_t FULL_ELEMS  = W * LOCAL_ELEMS;

    comm_group          comm_ar(comm_options{ W, comm_mode::INPROC_SHM, 64 });
    comm_group          comm_rs(comm_options{ W, comm_mode::INPROC_SHM, 64 });
    multichip_scheduler sched(sched_config{ W, true, 64, false });

    std::vector<std::vector<uint16_t>> ar_buf(W, std::vector<uint16_t>(FULL_ELEMS));
    std::vector<std::vector<uint16_t>> rs_in(W, std::vector<uint16_t>(FULL_ELEMS));
    std::vector<std::vector<uint16_t>> rs_out(W, std::vector<uint16_t>(LOCAL_ELEMS, 0));

    for (int r = 0; r < W; ++r) {
        for (size_t i = 0; i < FULL_ELEMS; ++i) {
            const float val = float((int) ((r * 17 + i * 3) % 31) - 15) * 0.25f;
            uint32_t u = 0;
            std::memcpy(&u, &val, sizeof(u));
            const uint16_t b = (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
            ar_buf[r][i] = b;
            rs_in[r][i]  = b;
        }
    }

    sched.run_ranks([&](int r) {
        comm_ar.all_reduce_sum_bf16(r, ar_buf[r].data(), FULL_ELEMS);
        comm_rs.reduce_scatter_sum_bf16(r, rs_in[r].data(), rs_out[r].data(), LOCAL_ELEMS);
    });

    for (int r = 0; r < W; ++r) {
        for (size_t i = 0; i < LOCAL_ELEMS; ++i) {
            assert(rs_out[r][i] == ar_buf[r][(size_t) r * LOCAL_ELEMS + i]);
        }
        // ReduceScatter moves 4x fewer bytes per chip than full AllReduce.
        assert(comm_rs.total_bytes(r) * 4 == comm_ar.total_bytes(r));
    }
    printf("[PASS] test_reduce_scatter_n0_vs_all_reduce\n");
}

void test_4_and_8_concurrency_dp4_robustness() {
    constexpr int W      = 4;
    constexpr int HIDDEN = 64;

    dsv41_engine_config cfg;
    cfg.world       = W;
    cfg.role_files  = make_19_roles();
    cfg.prefer_axcl = false;
    cfg.hidden      = HIDDEN;
    cfg.vocab_size  = 128;

    dsv41_rank_engine eng;
    assert(eng.init(cfg));

    std::atomic<int> moe16_calls{0};
    std::atomic<int> moe32_calls{0};
    eng.runtime().set_sim_executor([&](const mc_kernel_handle & k, uint32_t,
                                       const std::vector<mc_io_tensor> &,
                                       const std::vector<mc_io_tensor> &) -> bool {
        if (k.role == "moe_batch16") moe16_calls.fetch_add(1, std::memory_order_relaxed);
        if (k.role == "moe_batch32") moe32_calls.fetch_add(1, std::memory_order_relaxed);
        return true;
    });

    comm_group          comm(comm_options{ W, comm_mode::INPROC_SHM, 64 });
    multichip_scheduler sched(sched_config{ W, true, 64, false });
    dsv41_slot_pool     pool(W, DSV41_MAX_SLOTS, 4096);

    // 1. Exact 4-concurrency (B=4, T=4): 1:1 symmetric DP4_1SLOT + moe_batch16 + ReduceScatter
    std::vector<dsv41_req_desc> reqs4 = {
        { 10, 4, 65536 }, { 11, 4, 65536 }, { 12, 4, 2048 }, { 13, 4, 2048 }
    };
    const dsv41_batch_plan bp4 = pool.build_batch_plan(reqs4, /*run_dspark_draft=*/true);
    assert(bp4.mode == dsv41_dispatch_mode::DP4_1SLOT);
    assert(bp4.slots_per_rank == 1 && bp4.merged_moe_rows == 16);
    for (int r = 0; r < W; ++r) assert(pool.rank_slot_count(r) == 1);
    // Two 64K requests must sit on DIFFERENT chips!
    assert(pool.find(10)->owner_rank != pool.find(11)->owner_rank);

    dsv41_step_ops ops4 = eng.make_dp4_step_ops(bp4, /*in_graph_comm=*/false);
    dsv41_execute_dp4_step(comm, sched, bp4, HIDDEN, ops4, /*run_dspark_draft=*/true);
    assert(comm.calls(0) == 86);
    assert(moe16_calls.load() == W * DSV41_LAYERS);

    // 2. Exact 8-concurrency (B=8, T=4): 2:2:2:2 balanced DP4_2SLOT + moe_batch32 + weighted anti-straggler
    std::vector<dsv41_req_desc> reqs8 = reqs4;
    reqs8.push_back({ 14, 4, 65536 });
    reqs8.push_back({ 15, 4, 2048 });
    reqs8.push_back({ 16, 4, 2048 });
    reqs8.push_back({ 17, 4, 2048 });
    const dsv41_batch_plan bp8 = pool.build_batch_plan(reqs8, /*run_dspark_draft=*/true);
    assert(bp8.mode == dsv41_dispatch_mode::DP4_2SLOT);
    assert(bp8.slots_per_rank == 2 && bp8.merged_moe_rows == 32);
    for (int r = 0; r < W; ++r) assert(pool.rank_slot_count(r) == 2);
    // 3rd 64K request (seq 14) must land on a rank that did NOT already have a 64K request!
    assert(pool.find(14)->owner_rank != pool.find(10)->owner_rank);
    assert(pool.find(14)->owner_rank != pool.find(11)->owner_rank);

    dsv41_step_ops ops8 = eng.make_dp4_step_ops(bp8, /*in_graph_comm=*/false);
    dsv41_execute_dp4_step(comm, sched, bp8, HIDDEN, ops8, /*run_dspark_draft=*/true);
    assert(comm.calls(0) == 86);
    assert(moe32_calls.load() == W * DSV41_LAYERS);

    // 3. Dynamic drop 8 -> 5 + ragged verify (seq 12 DSpark gate disabled -> T=1) + empty slots masked valid=0
    pool.release_seq(15);
    pool.release_seq(16);
    pool.release_seq(17);
    pool.find(12)->tx.dspark_active = false;  // gated down to T=1 independently!
    std::vector<dsv41_req_desc> reqs5 = {
        { 10, 4, 65536 }, { 11, 4, 65536 }, { 12, 4, 2048 }, { 13, 4, 2048 }, { 14, 4, 65536 }
    };
    const dsv41_batch_plan bp5 = pool.build_batch_plan(reqs5, /*run_dspark_draft=*/false);
    int live_ones = 0;
    for (uint8_t v : bp5.valid_mask) live_ones += v;
    // 4 DSpark slots x 4 + 1 gated-down slot x 1 = exact 17 live tokens, rest valid=0 (0 wasted MoE experts, 0 deadlocks)
    assert(live_ones == 17);
    dsv41_step_ops ops5 = eng.make_dp4_step_ops(bp5, /*in_graph_comm=*/true);
    dsv41_execute_dp4_step(comm, sched, bp5, HIDDEN, ops5, /*run_dspark_draft=*/false);
    assert(comm.calls(0) == 80);

    // 4. Drop back to B=1 -> seamless automatic switch to SP4_SINGLE (zero single-req regression)
    pool.release_seq(11);
    pool.release_seq(12);
    pool.release_seq(13);
    pool.release_seq(14);
    const dsv41_batch_plan bp1 = pool.build_batch_plan({ { 10, 4, 65536 } }, true);
    assert(bp1.mode == dsv41_dispatch_mode::SP4_SINGLE);

    // 5. Native DSpark T=5 at 4-concurrency (moe_batch20) & 8-concurrency (moe_batch40) + Affinity Batching
    {
        std::atomic<int> moe20_calls{0};
        std::atomic<int> moe40_calls{0};
        eng.runtime().set_sim_executor([&](const mc_kernel_handle & k, uint32_t,
                                           const std::vector<mc_io_tensor> &,
                                           const std::vector<mc_io_tensor> &) -> bool {
            if (k.role == "moe_batch20") moe20_calls.fetch_add(1, std::memory_order_relaxed);
            if (k.role == "moe_batch40") moe40_calls.fetch_add(1, std::memory_order_relaxed);
            return true;
        });

        // 12-request mixed queue (6 code=0xAA, 4 chat=0xBB, 2 math=0xCC) -> affinity selector picks all 6 code + 2 chat!
        std::vector<dsv41_req_desc> q12;
        for (int i = 0; i < 12; ++i) {
            uint64_t grp = (i % 2 == 0) ? 0xAAu : (i < 8 ? 0xBBu : 0xCCu);
            q12.push_back({ 100 + i, 5, 4096, grp });
        }
        auto b8 = dsv41_select_affinity_batch(q12, 8);
        assert(b8.size() == 8);
        int n_code = 0;
        for (const auto & r : b8) if (r.affinity_group == 0xAAu) ++n_code;
        assert(n_code == 6);

        dsv41_slot_pool pool5(W, DSV41_MAX_SLOTS, 4096);
        std::vector<dsv41_req_desc> b4(b8.begin(), b8.begin() + 4);
        auto bp20 = pool5.build_batch_plan(b4, true);
        assert(bp20.slot_width == 5 && bp20.merged_moe_rows == 20);
        dsv41_execute_dp4_step(comm, sched, bp20, HIDDEN, eng.make_dp4_step_ops(bp20, true), true);
        assert(moe20_calls.load() == W * DSV41_LAYERS);

        auto bp40 = pool5.build_batch_plan(b8, true);
        assert(bp40.slot_width == 5 && bp40.merged_moe_rows == 40);
        dsv41_execute_dp4_step(comm, sched, bp40, HIDDEN, eng.make_dp4_step_ops(bp40, true), true);
        assert(moe40_calls.load() == W * DSV41_LAYERS);
    }

    printf("[PASS] test_4_and_8_concurrency_dp4_robustness\n");
}

static void test_r13_async_watermark_tp4_engram_lmhead_pread() {
    // 1. Short-prefill MoE role snapping (eliminates 16x 128->2048 padding)
    assert(dsv41_snap_prefill_moe_rows(32) == 64);
    assert(dsv41_snap_prefill_moe_rows(128) == 128);
    assert(dsv41_snap_prefill_moe_rows(200) == 256);
    assert(dsv41_snap_prefill_moe_rows(512) == 512);
    assert(dsv41_snap_prefill_moe_rows(2048) == DSV41_PREFILL_WAVE_ROWS);
    assert(std::string(dsv41_moe_role_for_rows(128, true)) == "moe_pre128");
    assert(std::string(dsv41_moe_role_for_rows(256, true)) == "moe_pre256");
    assert(std::string(dsv41_moe_role_for_rows(2048, true)) == "moe_pre");

    // 2. Unified async stream + TP4_ALLREDUCE + dedicated DMA Engram prefetch + fused 32B lm_head
    dsv41_engine_config cfg;
    cfg.world        = 4;
    cfg.prefer_axcl  = false;
    cfg.async_stream = true;
    cfg.hidden       = 128;
    cfg.vocab_size   = 1024;
    cfg.role_files   = {
        { "attn_swa_ver_tp4",     "a.axmodel" },
        { "attn_full_ver_tp4",    "a.axmodel" },
        { "attn_reuse_r2_ver_tp4", "a.axmodel" },
        { "attn_reuse_r1_ver_tp4", "a.axmodel" },
        { "attn_publish_ver_tp4", "a.axmodel" },
        { "attn_reindex_ver_tp4", "a.axmodel" },
        { "moe_ver4",             "m.axmodel" },
        { "moe_pre128",           "m128.axmodel" },
        { "engram_fused",         "e.axmodel" },
        { "lm_head_fused",        "lm.axmodel" },
    };

    dsv41_rank_engine eng;
    assert(eng.init(cfg));
    eng.runtime().set_stream_watermark(240);

    // Sim hook writes deterministic per-core top-1 for lm_head_fused (rank 2 core 3 wins with val=9.5, id=777)
    eng.runtime().set_sim_executor([](const mc_kernel_handle & k, uint32_t,
                                      const std::vector<mc_io_tensor> &,
                                      const std::vector<mc_io_tensor> & outputs) -> bool {
        if (k.role == "lm_head_fused" && outputs.size() == 2) {
            auto * mv = static_cast<float *>(outputs[0].ptr);
            auto * id = static_cast<int32_t *>(outputs[1].ptr);
            for (int c = 0; c < 4; ++c) {
                mv[c] = (k.rank == 2 && c == 3) ? 9.5f : (float) (k.rank * 4 + c) * 0.1f;
                id[c] = (k.rank == 2 && c == 3) ? 777 : (k.rank * 256 + c * 64);
            }
        }
        return true;
    });

    comm_group comm({ 4, comm_mode::INPROC_SHM });
    multichip_scheduler sched({ 4, true, 64, false });

    std::vector<uint16_t> eng_feat(4 * 6144, 0x3c00);
    auto ops = eng.make_tp4_step_ops(/*is_prefill=*/false, /*rows=*/4, /*in_graph_comm=*/true);
    assert(ops.attn_mode == dsv41_attn_parallel_mode::TP4_ALLREDUCE);
    ops.engram_prefetch = [&](int /*layer*/) {
        for (int r = 0; r < 4; ++r) {
            assert(eng.prefetch_engram_async(r, eng_feat.data(), 4));
        }
    };

    const auto summary = dsv41_execute_tp4_step(comm, sched, /*rows=*/4, cfg.hidden, ops, /*run_dspark_draft=*/false);
    assert(summary.layers_executed == DSV41_LAYERS);
    assert(summary.collectives_per_rank == 80);  // 40 Attn AllReduces + 40 MoE AllReduces

    for (int r = 0; r < 4; ++r) {
        const auto st = eng.runtime().stats(r);
        // 40 Attn + 40 MoE + 2 Engram = 82 async execs; < 240 watermark -> 0 watermark syncs, 1 step-end sync!
        assert(st.exec_calls == 82);
        assert(st.async_exec_calls == 82);
        assert(st.watermark_syncs == 0);
        assert(st.sync_calls == 1);
        assert(st.bytes_dma_h2d == 2u * 4u * 6144u * sizeof(uint16_t));
    }

    // 3. Fused BF16 LM-Head on-chip Top-1 downloads ONLY 32 bytes/rank (4x fp32 + 4x i32) instead of 129 KB!
    const uint64_t d2h_before = eng.runtime().stats(2).bytes_d2h;
    const auto top1_r2 = eng.run_lm_head_top1(2, /*rows=*/4, /*row=*/0);
    const uint64_t d2h_after = eng.runtime().stats(2).bytes_d2h;
    assert(top1_r2.id == 777);
    assert(top1_r2.val == 9.5f);
    assert(d2h_after - d2h_before == 32u);

    // 4. Watermark auto-guard prevents AXCL stream queue overflow on deep bursts (watermark=50, 120 ops -> 2 auto-syncs)
    eng.runtime().set_stream_watermark(50);
    mc_kernel_handle dummy;
    assert(eng.runtime().load_kernel(0, "wm_test", "w.axmodel", dummy));
    const uint64_t wm_before = eng.runtime().stats(0).watermark_syncs;
    for (int i = 0; i < 120; ++i) {
        assert(eng.runtime().execute(dummy, 0, {}, {}, /*async=*/true));
    }
    assert(eng.runtime().stats(0).watermark_syncs - wm_before == 2);
    eng.runtime().unload_kernel(dummy);

    // 5. Zero-mmap positional pread helper
    const std::string tmp_path = "/tmp/dsv41_pread_test.bin";
    {
        FILE * f = std::fopen(tmp_path.c_str(), "wb");
        assert(f != nullptr);
        const char payload[] = "0123456789ABCDEF_DSV41_ENGRAM";
        std::fwrite(payload, 1, sizeof(payload) - 1, f);
        std::fclose(f);
    }
    char buf[13] = {};
    assert(dsv41_pread_file_slice(tmp_path, 17, buf, 12));
    assert(std::string(buf, 12) == "DSV41_ENGRAM");
    std::remove(tmp_path.c_str());

    eng.release();
    printf("[PASS] test_r13_async_watermark_tp4_engram_lmhead_pread\n");
}

static void test_r14_host_sched_event_doublebuf_chunked_adaptive_lockfree() {
    // 1. Adaptive DSpark width (1 / 3 / 4 / 5) driven by per-seq acceptance EMA & load
    dsv41_slot_pool pool(4, DSV41_MAX_SLOTS, 4096);
    pool.allocate_or_get(10, 2048);
    pool.allocate_or_get(11, 2048);
    for (int i = 0; i < 8; ++i) {
        pool.update_accept_ema(10, 5);
        pool.update_accept_ema(11, 5);
    }
    assert(pool.adaptive_dspark_width(2) == 5);
    for (int i = 0; i < 12; ++i) {
        pool.update_accept_ema(10, 1);
        pool.update_accept_ema(11, 1);
    }
    assert(pool.adaptive_dspark_width(2) == 1);

    // 2. Chunked Prefill + Decode interleaving bounds Decode TPOT under concurrent long prompts
    auto p0 = dsv41_next_mixed_step(/*pending_prefill=*/4096, /*active_decode=*/4, /*chunk_budget=*/128, /*decode_streak=*/0);
    assert(!p0.is_prefill_chunk && p0.remaining_prompt == 4096);  // lets decode run first
    auto p1 = dsv41_next_mixed_step(4096, 4, 128, /*decode_streak=*/1);
    assert(p1.is_prefill_chunk && p1.prefill_tokens == 128 && p1.remaining_prompt == 3968);
    auto p2 = dsv41_next_mixed_step(90, 0, 128, 0);
    assert(p2.is_prefill_chunk && p2.prefill_tokens == 90 && p2.remaining_prompt == 0);

    // 3. Direct-mapped Host Engram BF16 hot cache
    dsv41_engram_hot_cache hcache(256, 16);
    uint16_t row_a[16];
    for (int i = 0; i < 16; ++i) row_a[i] = (uint16_t) (0x3c00 + i);
    assert(hcache.lookup(42ULL) == nullptr);
    hcache.insert(42ULL, row_a);
    const uint16_t * hit = hcache.lookup(42ULL);
    assert(hit != nullptr && hit[7] == (uint16_t) (0x3c00 + 7));
    assert(hcache.hits() == 1 && hcache.misses() == 1);

    // 4. A/B Double Buffering + Device-side Event DMA sync + Lock-Free 40L Device-Comm + CPU Pinning + Persistent BG Worker
    dsv41_engine_config cfg;
    cfg.world        = 4;
    cfg.prefer_axcl  = false;
    cfg.async_stream = true;
    cfg.double_buf   = true;
    cfg.hidden       = 128;
    cfg.vocab_size   = 1024;
    cfg.role_files   = {
        { "attn_swa_ver_tp4",      "a.axmodel" },
        { "attn_full_ver_tp4",     "a.axmodel" },
        { "attn_reuse_r2_ver_tp4", "a.axmodel" },
        { "attn_reuse_r1_ver_tp4", "a.axmodel" },
        { "attn_publish_ver_tp4",  "a.axmodel" },
        { "attn_reindex_ver_tp4",  "a.axmodel" },
        { "moe_ver4",              "m.axmodel" },
        { "engram_fused",          "e.axmodel" },
        { "lm_head_fused",         "lm.axmodel" },
    };

    dsv41_rank_engine eng;
    assert(eng.init(cfg));
    assert(eng.active_buffer_slot() == 0);
    eng.swap_step_buffers();
    assert(eng.active_buffer_slot() == 1);
    eng.swap_step_buffers();
    assert(eng.active_buffer_slot() == 0);

    comm_group comm({ 4, comm_mode::INPROC_SHM });
    sched_config sc;
    sc.world       = 4;
    sc.spin_wait   = true;
    sc.spin_iters  = 2048;
    sc.pin_threads = true;
    multichip_scheduler sched(sc);

    std::vector<uint16_t> eng_feat(4 * 6144, 0x3c00);
    auto ops = eng.make_tp4_step_ops(/*is_prefill=*/false, /*rows=*/4, /*in_graph_comm=*/true);
    assert(ops.device_side_comm);  // P2 lock-free device-side comm enabled automatically when in_graph_comm=true
    ops.engram_prefetch = [&](int /*layer*/) {
        for (int r = 0; r < 4; ++r) {
            assert(eng.prefetch_engram_async(r, eng_feat.data(), 4));
        }
    };

    // Benchmark 20 consecutive steps: verify zero host blocking, event waits == 2/step, pinned allocs > 0
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int ITERS = 20;
    for (int it = 0; it < ITERS; ++it) {
        eng.swap_step_buffers();
        auto step_ops = eng.make_tp4_step_ops(false, 4, true);
        step_ops.engram_prefetch = ops.engram_prefetch;
        auto sum = dsv41_execute_tp4_step(comm, sched, 4, cfg.hidden, step_ops, false);
        assert(sum.layers_executed == DSV41_LAYERS);
    }
    const double us_per_step =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / ITERS;

    for (int r = 0; r < 4; ++r) {
        const auto st = eng.runtime().stats(r);
        assert(st.exec_calls == (uint64_t) ITERS * 82ULL);
        assert(st.async_exec_calls == (uint64_t) ITERS * 82ULL);
        assert(st.event_waits == (uint64_t) ITERS * 2ULL);  // 2 device-side event waits/step (L1 & L14), 0 host DMA syncs!
        assert(st.sync_calls == (uint64_t) ITERS);          // 1 step-end sync per 40L step
    }
    assert(eng.runtime().stats(0).pinned_allocs >= 8u);     // 4 ranks x 2 double-buffer slots

    // Also measure pre-resolved lock-free 40-layer dispatch-only (excluding test prefetch memcpy)
    auto pure_ops = eng.make_tp4_step_ops(false, 4, true);
    const auto t1 = std::chrono::steady_clock::now();
    constexpr int PURE_ITERS = 100;
    for (int it = 0; it < PURE_ITERS; ++it) {
        dsv41_execute_tp4_step(comm, sched, 4, cfg.hidden, pure_ops, false);
    }
    const double pure_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / PURE_ITERS;

    eng.release();
    printf("[PASS] test_r14_host_sched (with_engram_dma=%.1f us/step, lockfree_40L_dispatch=%.1f us/step)\n",
           us_per_step, pure_us);
}

static void test_r15_tree_dspark_and_dual_stream() {
    // 1. S1 Tree-DSpark T=8 lossless binary tree verification (branch follows 2nd child at depth 1 -> 1st child at depth 2)
    auto tree = dsv41_build_binary_draft_tree(
        /*root=*/100,
        { { 101, 102 }, { 201, 202 }, { 301, 302 }, { 401, 402 } },
        /*max_nodes=*/8);
    assert(tree.token_ids.size() == 8);
    assert(tree.parents[0] == -1 && tree.parents[1] == 0 && tree.parents[2] == 0 && tree.parents[5] == 2);
    // Target predicts: node0->102 (matches node2!), node2->301 (matches node5!), node5->999 (bonus!)
    std::vector<int32_t> target(8, 0);
    target[0] = 102;
    target[2] = 301;
    target[5] = 999;
    auto vr = dsv41_verify_draft_tree(tree, target);
    assert(vr.accepted_nodes.size() == 3);
    assert(vr.accepted_nodes[0] == 0 && vr.accepted_nodes[1] == 2 && vr.accepted_nodes[2] == 5);
    assert(vr.accepted_tokens.size() == 4);
    assert(vr.accepted_tokens[0] == 100 && vr.accepted_tokens[1] == 102 &&
           vr.accepted_tokens[2] == 301 && vr.accepted_tokens[3] == 999);

    // 2. S4b Dual-stream prefill wave overlap events (compute_stream <-> comm_stream)
    mc_device_runtime rt;
    assert(rt.init(4, false));
    for (int r = 0; r < 4; ++r) {
        assert(rt.record_compute_event(r));
        assert(rt.wait_compute_on_comm(r));
        assert(rt.record_comm_event(r));
        assert(rt.wait_comm_on_compute(r));
        assert(rt.sync_comm(r));
        assert(rt.stats(r).event_waits == 2u);
    }
    rt.finalize();
    printf("[PASS] test_r15_tree_dspark_and_dual_stream\n");
}

int main() {
    test_mc_runtime_basics();
    test_dsv41_engine_prefill_ced_and_dspark();
    test_route_k_zero_host_staging_and_world1_compat();
    test_reduce_scatter_n0_vs_all_reduce();
    test_4_and_8_concurrency_dp4_robustness();
    test_r13_async_watermark_tp4_engram_lmhead_pread();
    test_r14_host_sched_event_doublebuf_chunked_adaptive_lockfree();
    test_r15_tree_dspark_and_dual_stream();
    return 0;
}
