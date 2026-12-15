// Host unit tests for multi-chip comm_group and multichip_scheduler (single-chip world=1 + 4-chip world=4).
#include "../core/comm.h"
#include "../core/multichip_sched.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace axera;

static void test_world1_identity() {
    comm_group cg({ /*world=*/1, comm_mode::NONE });
    assert(cg.is_single_chip());
    assert(cg.world() == 1);

    uint16_t src[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    uint16_t dst[8] = {};
    cg.all_gather(0, src, dst, sizeof(src));
    assert(std::memcmp(src, dst, sizeof(src)) == 0);

    float f[4] = { 1.5f, -2.25f, 3.75f, 0.5f };
    cg.all_reduce_sum_f32(0, f, 4);
    assert(f[0] == 1.5f && f[1] == -2.25f && f[2] == 3.75f && f[3] == 0.5f);

    int meta = 42;
    cg.broadcast(0, &meta, sizeof(meta), 0);
    assert(meta == 42);
    assert(cg.commit(0, 3, /*abort_on_mismatch=*/false));
    assert(!cg.commit(0, 99, /*abort_on_mismatch=*/false));

    multichip_scheduler sched({ /*world=*/1 });
    int ran = 0;
    sched.run_ranks([&](int r) {
        assert(r == 0);
        ++ran;
    });
    assert(ran == 1);
}

static void test_world4_all_gather_and_all_reduce_deterministic() {
    constexpr int    W = 4;
    constexpr size_t N = 5120;  // DeepSeek-V4.1-Flash hidden size

    comm_group          cg({ W, comm_mode::INPROC_SHM, 4096 });
    multichip_scheduler sched({ W, true, 4096, false });

    // 1. AllGather rank-major layout: each rank owns 1 row of N BF16 (10 KiB)
    std::vector<std::vector<uint16_t>> local_in(W, std::vector<uint16_t>(N));
    std::vector<std::vector<uint16_t>> gathered(W, std::vector<uint16_t>(W * N, 0));
    for (int r = 0; r < W; ++r) {
        for (size_t i = 0; i < N; ++i) {
            local_in[r][i] = f32_to_bf16((float) (r + 1) * 0.25f + (float) (i % 17) * 0.0625f);
        }
    }

    // 2. AllReduce BF16 deterministic chip order (0 -> 1 -> 2 -> 3)
    std::vector<std::vector<uint16_t>> ar_bf16(W, std::vector<uint16_t>(N));
    std::vector<uint16_t>              ref_bf16(N);
    for (int r = 0; r < W; ++r) {
        for (size_t i = 0; i < N; ++i) {
            const float v = ((r == 0 ? 1e3f : (r == 1 ? -1e3f : 0.125f * (float) r))) + (float) (i % 13) * 0.03125f;
            ar_bf16[r][i] = f32_to_bf16(v);
        }
    }
    for (size_t i = 0; i < N; ++i) {
        float acc = 0.0f;
        for (int r = 0; r < W; ++r) {
            acc += bf16_to_f32(ar_bf16[r][i]);
        }
        ref_bf16[i] = f32_to_bf16(acc);
    }

    // 3. AllReduce FP32 deterministic chip order
    std::vector<std::vector<float>> ar_f32(W, std::vector<float>(N));
    std::vector<float>              ref_f32(N, 0.0f);
    for (int r = 0; r < W; ++r) {
        for (size_t i = 0; i < N; ++i) {
            ar_f32[r][i] = (float) (r * 3 - 4) * 0.1f + (float) (i % 29) * 1e-3f;
        }
    }
    for (size_t i = 0; i < N; ++i) {
        float acc = 0.0f;
        for (int r = 0; r < W; ++r) acc += ar_f32[r][i];
        ref_f32[i] = acc;
    }

    // 4. Broadcast control metadata
    std::vector<int32_t> tokens(W, -1);
    tokens[0] = 128799;  // DSpark noise token ID

    sched.run_ranks([&](int rank) {
        cg.all_gather(rank, local_in[rank].data(), gathered[rank].data(), N * sizeof(uint16_t));
        cg.all_reduce_sum_bf16(rank, ar_bf16[rank].data(), N);
        cg.all_reduce_sum_f32(rank, ar_f32[rank].data(), N);
        cg.broadcast(rank, &tokens[rank], sizeof(int32_t), 0);
        assert(cg.commit(rank, 4, false));
    });

    for (int r = 0; r < W; ++r) {
        assert(tokens[r] == 128799);
        for (int src_r = 0; src_r < W; ++src_r) {
            assert(std::memcmp(gathered[r].data() + (size_t) src_r * N, local_in[src_r].data(),
                               N * sizeof(uint16_t)) == 0);
        }
        // N0 bit-identical across all ranks and vs sequential 0->1->2->3 reference
        assert(std::memcmp(ar_bf16[r].data(), ref_bf16.data(), N * sizeof(uint16_t)) == 0);
        assert(std::memcmp(ar_f32[r].data(), ref_f32.data(), N * sizeof(float)) == 0);
    }
}

static void test_pipelined_dual_wave_overlap() {
    constexpr int    W      = 4;
    constexpr int    WAVES  = 8;
    constexpr size_t ELEMS  = 1024;

    comm_group          cg({ W, comm_mode::INPROC_SHM, 2048 });
    multichip_scheduler sched({ W, true, 2048, /*async_overlap=*/true });

    // Double-buffered slots (2 slots per rank)
    std::vector<std::vector<std::vector<uint16_t>>> buf(W, std::vector<std::vector<uint16_t>>(2, std::vector<uint16_t>(ELEMS)));
    std::vector<std::vector<uint16_t>>              out_check(WAVES, std::vector<uint16_t>(ELEMS));

    sched.run_pipelined_waves(
        WAVES,
        [&](int rank, int wave) {
            auto & slot = buf[rank][wave & 1];
            for (size_t i = 0; i < ELEMS; ++i) {
                slot[i] = f32_to_bf16((float) (rank + 1) + (float) wave * 0.5f);
            }
        },
        [&](int rank, int wave) {
            auto & slot = buf[rank][wave & 1];
            cg.all_reduce_sum_bf16(rank, slot.data(), ELEMS);
            if (rank == 0) {
                out_check[wave] = slot;
            }
        });

    for (int wave = 0; wave < WAVES; ++wave) {
        const float expected = (1.0f + 2.0f + 3.0f + 4.0f) + 4.0f * ((float) wave * 0.5f);
        const uint16_t exp_bf16 = f32_to_bf16(expected);
        for (size_t i = 0; i < ELEMS; ++i) {
            assert(out_check[wave][i] == exp_bf16);
        }
    }
}

static void test_route_k_control_plane() {
    constexpr int W = 4;
    comm_group          cg({ W, comm_mode::NEULINK_IN_GRAPH, 2048 });
    multichip_scheduler sched({ W, true, 2048, false });
    assert(cg.in_graph_data_plane());

    std::vector<uint16_t> dummy(64, 0);
    std::vector<int32_t>  step_pos(W, 0);
    step_pos[0] = 4096;

    sched.run_ranks([&](int rank) {
        // Control plane broadcast still syncs all 4 ranks; data-plane AR/AG are no-op on host
        cg.broadcast(rank, &step_pos[rank], sizeof(int32_t), 0);
        for (int l = 0; l < 40; ++l) {
            cg.all_gather(rank, dummy.data(), dummy.data(), 64);
            cg.all_reduce_sum_bf16(rank, dummy.data(), 32);
        }
        assert(cg.commit(rank, 1 + 80, false));
    });
    for (int r = 0; r < W; ++r) assert(step_pos[r] == 4096);
}

int main() {
    test_world1_identity();
    test_world4_all_gather_and_all_reduce_deterministic();
    test_pipelined_dual_wave_overlap();
    test_route_k_control_plane();
    std::printf("test-multichip-comm: ALL PASS\n");
    return 0;
}
