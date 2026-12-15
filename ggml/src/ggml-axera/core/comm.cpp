// Axera NPU backend core: multi-chip collective communication implementation.
#include "comm.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace axera {

comm_mode parse_comm_mode(const std::string & s) {
    if (s.empty() || s == "none" || s == "single") return comm_mode::NONE;
    if (s == "inproc" || s == "shm") return comm_mode::INPROC_SHM;
    if (s == "axccl") return comm_mode::AXCCL_RING;
    if (s == "neulink_host" || s == "neulink_ring") return comm_mode::NEULINK_HOST_RING;
    if (s == "neulink_in_graph" || s == "route_k") return comm_mode::NEULINK_IN_GRAPH;
    return comm_mode::INPROC_SHM;
}

const char * comm_mode_name(comm_mode m) {
    switch (m) {
        case comm_mode::NONE:              return "none";
        case comm_mode::INPROC_SHM:        return "inproc_shm";
        case comm_mode::AXCCL_RING:        return "axccl_ring";
        case comm_mode::NEULINK_HOST_RING: return "neulink_host_ring";
        case comm_mode::NEULINK_IN_GRAPH:  return "neulink_in_graph";
    }
    return "unknown";
}

rank_barrier::rank_barrier(int n, int spin_iters) : n_(std::max(1, n)), spin_iters_(spin_iters) {}

void rank_barrier::wait() {
    if (n_ <= 1) return;
    const int gen = generation_.load(std::memory_order_acquire);
    if (arrived_.fetch_add(1, std::memory_order_acq_rel) == n_ - 1) {
        arrived_.store(0, std::memory_order_relaxed);
        generation_.store(gen + 1, std::memory_order_release);
        return;
    }
    int spins = 0;
    while (generation_.load(std::memory_order_acquire) == gen) {
        if (spins < spin_iters_) {
            ++spins;
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#elif defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        } else {
            std::this_thread::yield();
        }
    }
}

comm_group::comm_group(const comm_options & opts)
    : opts_(opts),
      barrier_(opts.world, opts.spin_iters),
      in_ptrs_(std::max(1, opts.world), nullptr),
      ar_seq_(std::max(1, opts.world), 0),
      rank_calls_(std::max(1, opts.world)),
      rank_bytes_(std::max(1, opts.world)) {
    if (opts_.world <= 1) {
        opts_.world = 1;
        opts_.mode  = comm_mode::NONE;
    }
    out_ptrs_[0].assign((size_t) opts_.world, nullptr);
    out_ptrs_[1].assign((size_t) opts_.world, nullptr);
    for (int r = 0; r < opts_.world; ++r) {
        rank_calls_[r].store(0, std::memory_order_relaxed);
        rank_bytes_[r].store(0, std::memory_order_relaxed);
    }
}

comm_group::~comm_group() = default;

void comm_group::all_gather(int rank, const void * src, void * dst, size_t shard_bytes) {
    rank_calls_[rank].fetch_add(1, std::memory_order_relaxed);
    rank_bytes_[rank].fetch_add(shard_bytes * (size_t) opts_.world, std::memory_order_relaxed);
    if (opts_.world == 1) {
        if (dst != src && shard_bytes > 0) std::memcpy(dst, src, shard_bytes);
        return;
    }
    if (opts_.mode == comm_mode::NEULINK_IN_GRAPH) {
        return;
    }
    in_ptrs_[rank] = src;
    barrier_.wait();
    uint8_t * out = static_cast<uint8_t *>(dst);
    for (int r = 0; r < opts_.world; ++r) {
        if (shard_bytes > 0) {
            std::memcpy(out + (size_t) r * shard_bytes, in_ptrs_[r], shard_bytes);
        }
    }
    barrier_.wait();
}

void comm_group::all_reduce_sum_bf16(int rank, uint16_t * data, size_t n_elems) {
    rank_calls_[rank].fetch_add(1, std::memory_order_relaxed);
    rank_bytes_[rank].fetch_add(n_elems * sizeof(uint16_t), std::memory_order_relaxed);
    if (opts_.world == 1 || opts_.mode == comm_mode::NEULINK_IN_GRAPH || n_elems == 0) {
        return;
    }
    // 2-slot ping-pong staging: only 2 barriers per AllReduce (slot^1 protects trailing memcpy).
    const int slot = (int) (ar_seq_[rank]++ & 1ULL);
    out_ptrs_[slot][rank] = data;
    if (rank == 0) {
        const size_t need = n_elems * sizeof(uint16_t);
        if (scratch_[slot].size() < need) scratch_[slot].resize(need);
    }
    barrier_.wait();

    uint16_t *   reduced = reinterpret_cast<uint16_t *>(scratch_[slot].data());
    const size_t chunk   = (n_elems + (size_t) opts_.world - 1) / (size_t) opts_.world;
    const size_t beg     = std::min((size_t) rank * chunk, n_elems);
    const size_t end     = std::min(beg + chunk, n_elems);

    if (opts_.world == 4) {
        const uint16_t * p0 = static_cast<const uint16_t *>(out_ptrs_[slot][0]);
        const uint16_t * p1 = static_cast<const uint16_t *>(out_ptrs_[slot][1]);
        const uint16_t * p2 = static_cast<const uint16_t *>(out_ptrs_[slot][2]);
        const uint16_t * p3 = static_cast<const uint16_t *>(out_ptrs_[slot][3]);
        for (size_t i = beg; i < end; ++i) {
            // Exact deterministic chip order: (((p0 + p1) + p2) + p3) in FP32 -> single BF16 round.
            const float acc = ((bf16_to_f32(p0[i]) + bf16_to_f32(p1[i])) + bf16_to_f32(p2[i])) + bf16_to_f32(p3[i]);
            reduced[i] = f32_to_bf16(acc);
        }
    } else {
        for (size_t i = beg; i < end; ++i) {
            float acc = 0.0f;
            for (int r = 0; r < opts_.world; ++r) {
                acc += bf16_to_f32(static_cast<const uint16_t *>(out_ptrs_[slot][r])[i]);
            }
            reduced[i] = f32_to_bf16(acc);
        }
    }
    barrier_.wait();
    std::memcpy(data, reduced, n_elems * sizeof(uint16_t));
}

void comm_group::all_reduce_sum_f32(int rank, float * data, size_t n_elems) {
    rank_calls_[rank].fetch_add(1, std::memory_order_relaxed);
    rank_bytes_[rank].fetch_add(n_elems * sizeof(float), std::memory_order_relaxed);
    if (opts_.world == 1 || opts_.mode == comm_mode::NEULINK_IN_GRAPH || n_elems == 0) {
        return;
    }
    const int slot = (int) (ar_seq_[rank]++ & 1ULL);
    out_ptrs_[slot][rank] = data;
    if (rank == 0) {
        const size_t need = n_elems * sizeof(float);
        if (scratch_[slot].size() < need) scratch_[slot].resize(need);
    }
    barrier_.wait();

    float *      reduced = reinterpret_cast<float *>(scratch_[slot].data());
    const size_t chunk   = (n_elems + (size_t) opts_.world - 1) / (size_t) opts_.world;
    const size_t beg     = std::min((size_t) rank * chunk, n_elems);
    const size_t end     = std::min(beg + chunk, n_elems);

    if (opts_.world == 4) {
        const float * p0 = static_cast<const float *>(out_ptrs_[slot][0]);
        const float * p1 = static_cast<const float *>(out_ptrs_[slot][1]);
        const float * p2 = static_cast<const float *>(out_ptrs_[slot][2]);
        const float * p3 = static_cast<const float *>(out_ptrs_[slot][3]);
        for (size_t i = beg; i < end; ++i) {
            reduced[i] = ((p0[i] + p1[i]) + p2[i]) + p3[i];
        }
    } else {
        for (size_t i = beg; i < end; ++i) {
            float acc = 0.0f;
            for (int r = 0; r < opts_.world; ++r) {
                acc += static_cast<const float *>(out_ptrs_[slot][r])[i];
            }
            reduced[i] = acc;
        }
    }
    barrier_.wait();
    std::memcpy(data, reduced, n_elems * sizeof(float));
}

void comm_group::reduce_scatter_sum_bf16(int rank, const uint16_t * src_full, uint16_t * dst_local, size_t local_elems) {
    rank_calls_[rank].fetch_add(1, std::memory_order_relaxed);
    rank_bytes_[rank].fetch_add(local_elems * sizeof(uint16_t), std::memory_order_relaxed);
    if (local_elems == 0) {
        return;
    }
    if (opts_.world == 1) {
        if (dst_local != src_full) {
            std::memcpy(dst_local, src_full, local_elems * sizeof(uint16_t));
        }
        return;
    }
    if (opts_.mode == comm_mode::NEULINK_IN_GRAPH) {
        return;
    }
    const int slot = (int) (ar_seq_[rank]++ & 1ULL);
    out_ptrs_[slot][rank] = const_cast<uint16_t *>(src_full);
    barrier_.wait();

    const size_t off = (size_t) rank * local_elems;
    if (opts_.world == 4) {
        const uint16_t * p0 = static_cast<const uint16_t *>(out_ptrs_[slot][0]) + off;
        const uint16_t * p1 = static_cast<const uint16_t *>(out_ptrs_[slot][1]) + off;
        const uint16_t * p2 = static_cast<const uint16_t *>(out_ptrs_[slot][2]) + off;
        const uint16_t * p3 = static_cast<const uint16_t *>(out_ptrs_[slot][3]) + off;
        for (size_t i = 0; i < local_elems; ++i) {
            const float acc = ((bf16_to_f32(p0[i]) + bf16_to_f32(p1[i])) + bf16_to_f32(p2[i])) + bf16_to_f32(p3[i]);
            dst_local[i]    = f32_to_bf16(acc);
        }
    } else {
        for (size_t i = 0; i < local_elems; ++i) {
            float acc = 0.0f;
            for (int r = 0; r < opts_.world; ++r) {
                const uint16_t * pr = static_cast<const uint16_t *>(out_ptrs_[slot][r]) + off;
                acc += bf16_to_f32(pr[i]);
            }
            dst_local[i] = f32_to_bf16(acc);
        }
    }
    barrier_.wait();
}

void comm_group::broadcast(int rank, void * data, size_t bytes, int root) {
    rank_calls_[rank].fetch_add(1, std::memory_order_relaxed);
    rank_bytes_[rank].fetch_add(bytes, std::memory_order_relaxed);
    if (opts_.world == 1 || bytes == 0) return;
    if (rank == root) in_ptrs_[root] = data;
    barrier_.wait();
    if (rank != root) std::memcpy(data, in_ptrs_[root], bytes);
    barrier_.wait();
}

bool comm_group::commit(int rank, uint64_t expected_calls, bool abort_on_mismatch) {
    const uint64_t actual = rank_calls_[rank].load(std::memory_order_relaxed);
    const bool     ok     = (actual == expected_calls);
    if (!ok && abort_on_mismatch) {
        std::fprintf(stderr, "axera comm: rank %d collective count mismatch (got %llu, expected %llu)\n",
                     rank, (unsigned long long) actual, (unsigned long long) expected_calls);
        std::abort();
    }
    barrier_.wait();
    return ok;
}

void comm_group::reset_step_counters(int rank) {
    rank_calls_[rank].store(0, std::memory_order_relaxed);
    rank_bytes_[rank].store(0, std::memory_order_relaxed);
}

}  // namespace axera
