// Axera NPU backend core: multi-chip collective communication (world=1 identity, in-proc SHM ring, AXCCL/NeuLink).
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace axera {

enum class comm_mode : uint8_t {
    NONE = 0,              // world == 1 single-chip identity path
    INPROC_SHM = 1,        // in-process shared-memory deterministic ring (single-process multi-device / host test)
    AXCCL_RING = 2,        // host-driven AXCCL collective (axCclAllReduce / axCclAllGather / axCclBroadcast)
    NEULINK_HOST_RING = 3, // direct AX_NEULINK physical-address ring C API
    NEULINK_IN_GRAPH = 4,  // Route K: data-plane collectives compiled into AXDSL kernel; host only runs control plane
};

comm_mode parse_comm_mode(const std::string & s);
const char * comm_mode_name(comm_mode m);

struct comm_options {
    int       world      = 1;
    comm_mode mode       = comm_mode::NONE;
    int       spin_iters = 4096;  // spin iterations before yielding in hybrid barrier (0 = yield only)
};

// Deterministic FP32 <-> BF16 conversion (round-to-nearest-even) matching AX8860 / IEEE-754 BF16.
inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float    f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t) ((u >> 16) | 0x0040u);
    }
    const uint32_t round = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) ((u + round) >> 16);
}

// Reusable lock-free hybrid spin/yield barrier for N ranks (zero per-call heap allocation).
class rank_barrier {
  public:
    explicit rank_barrier(int n, int spin_iters = 4096);
    void wait();
    void set_spin_iters(int iters) { spin_iters_ = iters; }

  private:
    const int        n_;
    int              spin_iters_;
    std::atomic<int> arrived_{ 0 };
    std::atomic<int> generation_{ 0 };
};

// Shared multi-rank communicator owned by one multi-chip adapter instance.
// For world == 1, every collective is an inline identity no-op (zero thread/sync overhead).
class comm_group {
  public:
    explicit comm_group(const comm_options & opts);
    ~comm_group();

    comm_group(const comm_group &)             = delete;
    comm_group & operator=(const comm_group &) = delete;

    int       world() const { return opts_.world; }
    comm_mode mode() const { return opts_.mode; }
    bool      is_single_chip() const { return opts_.world <= 1; }
    bool      in_graph_data_plane() const { return opts_.mode == comm_mode::NEULINK_IN_GRAPH; }

    // Rank-major AllGather: each rank contributes `shard_bytes` from `src`; all ranks receive
    // `[world, shard_bytes]` into `dst` (matching deepseek_v4_1_flash_c4 zero-transpose MoE layout).
    void all_gather(int rank, const void * src, void * dst, size_t shard_bytes);

    // Deterministic chip-order (0 -> 1 -> ... -> world-1) SUM AllReduce in BF16 (FP32 accumulation) or FP32.
    // Uses 2-slot ping-pong staging to cut barrier count from 3 -> 2 per AllReduce (N0 bit-exact).
    void all_reduce_sum_bf16(int rank, uint16_t * data, size_t n_elems);
    void all_reduce_sum_f32(int rank, float * data, size_t n_elems);

    // Deterministic 0->1->...->W-1 FP32 ReduceScatter for DP4-Attn + EP4-MoE (4/8 concurrency).
    // `src_full` holds [world * local_elems] BF16; `dst_local` receives rank's reduced [local_elems] slice.
    void reduce_scatter_sum_bf16(int rank, const uint16_t * src_full, uint16_t * dst_local, size_t local_elems);

    // Control-plane & token broadcast from `root` to all ranks.
    void broadcast(int rank, void * data, size_t bytes, int root = 0);

    // Monotonic per-rank collective counter + step-end barrier.
    bool commit(int rank, uint64_t expected_calls, bool abort_on_mismatch = true);
    void reset_step_counters(int rank);

    uint64_t calls(int rank) const { return rank_calls_[rank].load(std::memory_order_relaxed); }
    uint64_t total_bytes(int rank) const { return rank_bytes_[rank].load(std::memory_order_relaxed); }

    void set_spin_iters(int iters) { barrier_.set_spin_iters(iters); }

  private:
    comm_options opts_;
    rank_barrier barrier_;

    // Double-buffered ping-pong slots eliminate the trailing 3rd barrier in AllReduce.
    std::vector<const void *> in_ptrs_;
    std::vector<void *>       out_ptrs_[2];
    std::vector<uint8_t>      scratch_[2];
    std::vector<uint64_t>     ar_seq_;
    std::vector<std::atomic<uint64_t>> rank_calls_;
    std::vector<std::atomic<uint64_t>> rank_bytes_;
};

}  // namespace axera
