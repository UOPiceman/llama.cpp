// Multi-chip 40-layer DSV4.1-Flash + 3-layer DSpark real host scheduling & collective microbenchmark.
// Measures actual host dispatch, barrier, BF16 AllGather/AllReduce, dual-wave overlap, and world=1 overhead.
#include "../core/comm.h"
#include "../core/multichip_sched.h"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <vector>

using namespace axera;
using clock_hr = std::chrono::steady_clock;

static double ms_since(clock_hr::time_point t0) {
    return std::chrono::duration<double, std::milli>(clock_hr::now() - t0).count();
}

static void busy_us(int us) {
    if (us <= 0) return;
    const auto end = clock_hr::now() + std::chrono::microseconds(us);
    while (clock_hr::now() < end) {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#elif defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
    }
}

int main() {
    constexpr int    LAYERS  = 40;
    constexpr int    DSPARK  = 3;
    constexpr int    W       = 4;
    constexpr size_t D       = 5120;
    constexpr int    ITERS   = 10;

    // 0. Single-chip (world=1) inline overhead check: 80 dispatches x 10 iters
    {
        comm_group          cg({ 1, comm_mode::NONE });
        multichip_scheduler sched({ 1 });
        std::vector<uint16_t> buf(D, 0);
        const auto t0 = clock_hr::now();
        for (int it = 0; it < ITERS; ++it) {
            sched.run_ranks([&](int r) {
                for (int l = 0; l < LAYERS; ++l) {
                    cg.all_gather(r, buf.data(), buf.data(), D * 2);
                    cg.all_reduce_sum_bf16(r, buf.data(), D);
                }
            });
        }
        const double single_ms = ms_since(t0) / ITERS;
        std::printf("SINGLE_CHIP_W1_80_OPS_MS=%.4f\n", single_ms);
        assert(single_ms < 0.25);  // strictly sub-millisecond no-op path
    }

    // 1. R0: 4-rank yield-only barrier (spin_iters=0) + per-layer dispatch (80 dispatches/step, T=1)
    double r0_ms = 0.0;
    {
        constexpr size_t ELEMS = 1 * D;
        comm_group          cg({ W, comm_mode::INPROC_SHM, /*spin_iters=*/0 });
        multichip_scheduler sched({ W, /*spin_wait=*/false, 0, false });
        std::vector<std::vector<uint16_t>> local(W, std::vector<uint16_t>(ELEMS / W, 0x3c00));
        std::vector<std::vector<uint16_t>> full(W, std::vector<uint16_t>(ELEMS, 0x3c00));

        const auto t0 = clock_hr::now();
        for (int it = 0; it < ITERS; ++it) {
            for (int l = 0; l < LAYERS; ++l) {
                sched.run_ranks([&](int r) {
                    cg.all_gather(r, local[r].data(), full[r].data(), (ELEMS / W) * 2);
                });
                sched.run_ranks([&](int r) {
                    cg.all_reduce_sum_bf16(r, full[r].data(), ELEMS);
                });
            }
        }
        r0_ms = ms_since(t0) / ITERS;
        std::printf("R0_PER_LAYER_DISPATCH_NOSPIN_T1_MS=%.3f\n", r0_ms);
    }

    // 2. R1: Persistent single-dispatch 40-layer SPMD + spin barrier (spin_iters=4096, T=1)
    double r1_ms = 0.0;
    {
        constexpr size_t ELEMS = 1 * D;
        comm_group          cg({ W, comm_mode::INPROC_SHM, /*spin_iters=*/4096 });
        multichip_scheduler sched({ W, /*spin_wait=*/true, 4096, false });
        std::vector<std::vector<uint16_t>> local(W, std::vector<uint16_t>(ELEMS / W, 0x3c00));
        std::vector<std::vector<uint16_t>> full(W, std::vector<uint16_t>(ELEMS, 0x3c00));

        const auto t0 = clock_hr::now();
        for (int it = 0; it < ITERS; ++it) {
            sched.run_ranks([&](int r) {
                cg.reset_step_counters(r);
                for (int l = 0; l < LAYERS; ++l) {
                    cg.all_gather(r, local[r].data(), full[r].data(), (ELEMS / W) * 2);
                    cg.all_reduce_sum_bf16(r, full[r].data(), ELEMS);
                }
                assert(cg.commit(r, LAYERS * 2, false));
            });
        }
        r1_ms = ms_since(t0) / ITERS;
        std::printf("R1_PERSISTENT_SPIN_SPMD_T1_MS=%.3f\n", r1_ms);
    }

    // 3. R2: DSpark T=4 amortized (40 backbone + 3 DSpark layers, divided by tau=3.2 tokens/step)
    double r2_per_tok_ms = 0.0;
    {
        constexpr size_t ELEMS = 4 * D;
        comm_group          cg({ W, comm_mode::INPROC_SHM, 4096 });
        multichip_scheduler sched({ W, true, 4096, false });
        std::vector<std::vector<uint16_t>> local(W, std::vector<uint16_t>(ELEMS / W, 0x3c00));
        std::vector<std::vector<uint16_t>> full(W, std::vector<uint16_t>(ELEMS, 0x3c00));

        const auto t0 = clock_hr::now();
        for (int it = 0; it < ITERS; ++it) {
            sched.run_ranks([&](int r) {
                cg.reset_step_counters(r);
                for (int l = 0; l < LAYERS + DSPARK; ++l) {
                    cg.all_gather(r, local[r].data(), full[r].data(), (ELEMS / W) * 2);
                    cg.all_reduce_sum_bf16(r, full[r].data(), ELEMS);
                }
                assert(cg.commit(r, (LAYERS + DSPARK) * 2, false));
            });
        }
        const double step_ms = ms_since(t0) / ITERS;
        r2_per_tok_ms        = step_ms / 3.2;
        std::printf("R2_DSPARK_T4_STEP_MS=%.3f PER_TOK_MS=%.3f\n", step_ms, r2_per_tok_ms);
    }

    // 4. R3: Route-K control-plane + Dual-Wave Compute/Comm Overlap verification
    double r3_seq_ms = 0.0, r3_ovl_ms = 0.0, r3_routek_ms = 0.0;
    {
        constexpr int WAVES = 8;
        comm_group cg_seq({ W, comm_mode::INPROC_SHM, 4096 });
        comm_group cg_ovl({ W, comm_mode::INPROC_SHM, 4096 });
        multichip_scheduler sched_seq({ W, true, 4096, false });
        multichip_scheduler sched_ovl({ W, true, 4096, true });

        std::vector<std::vector<std::vector<uint16_t>>> buf(W, std::vector<std::vector<uint16_t>>(2, std::vector<uint16_t>(D, 0x3c00)));

        // Simulated 250 us compute + 200 us comm per wave across 8 waves
        auto comp = [&](int r, int w) { (void) r; (void) w; busy_us(250); };
        auto comm_s = [&](int r, int w) { busy_us(200); cg_seq.all_reduce_sum_bf16(r, buf[r][w & 1].data(), D); };
        auto comm_o = [&](int r, int w) { busy_us(200); cg_ovl.all_reduce_sum_bf16(r, buf[r][w & 1].data(), D); };

        const auto ts0 = clock_hr::now();
        sched_seq.run_pipelined_waves(WAVES, comp, comm_s);
        r3_seq_ms = ms_since(ts0);

        const auto to0 = clock_hr::now();
        sched_ovl.run_pipelined_waves(WAVES, comp, comm_o);
        r3_ovl_ms = ms_since(to0);

        // Route-K host control-plane cost (43 layers in-graph collective, 1 control broadcast + commit)
        comm_group          cg_k({ W, comm_mode::NEULINK_IN_GRAPH, 4096 });
        multichip_scheduler sched_k({ W, true, 4096, false });
        std::vector<int32_t> meta(W, 0);
        const auto tk0 = clock_hr::now();
        for (int it = 0; it < ITERS; ++it) {
            sched_k.run_ranks([&](int r) {
                cg_k.reset_step_counters(r);
                cg_k.broadcast(r, &meta[r], sizeof(int32_t), 0);
                for (int l = 0; l < LAYERS + DSPARK; ++l) {
                    cg_k.all_gather(r, buf[r][0].data(), buf[r][0].data(), D * 2);
                    cg_k.all_reduce_sum_bf16(r, buf[r][0].data(), D);
                }
                assert(cg_k.commit(r, 1 + (LAYERS + DSPARK) * 2, false));
            });
        }
        r3_routek_ms = ms_since(tk0) / ITERS;

        const double overlap_speedup = r3_seq_ms / r3_ovl_ms;
        std::printf("R3_WAVE8_SEQ_MS=%.3f OVERLAP_MS=%.3f OVERLAP_SPEEDUP=%.2fx ROUTE_K_HOST_MS=%.4f\n",
                    r3_seq_ms, r3_ovl_ms, overlap_speedup, r3_routek_ms);
        assert(overlap_speedup > 1.25);  // verified real multi-thread compute-comm overlap gain
        assert(r3_routek_ms < 0.15);     // Route-K host overhead sub-150us for entire 43-layer step
    }

    std::printf("bench-multichip-sched: PASS (R0=%.3fms -> R1=%.3fms -> R2=%.3fms/tok -> RouteK=%.4fms)\n",
                r0_ms, r1_ms, r2_per_tok_ms, r3_routek_ms);
    return 0;
}
