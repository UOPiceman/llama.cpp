// Axera NPU backend core: persistent multi-rank SPMD, CPU-pinned, dual-wave & bg-prefetch scheduler.
// Single-chip (world == 1) executes inline on the caller thread with zero thread/atomic overhead.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace axera {

struct sched_config {
    int              world         = 1;
    bool             spin_wait     = true;
    int              spin_iters    = 2048;   // ~40-80 us hot spin before yield to avoid OS stragglers
    bool             async_overlap = false;  // pre-spawns persistent comm-lane threads for wave overlap
    bool             pin_threads   = false;  // pin rank threads to distinct cores via pthread_setaffinity_np
    std::vector<int> cpu_affinity;           // optional explicit core IDs per rank (overrides 0..world-1)
};

class multichip_scheduler {
  public:
    explicit multichip_scheduler(const sched_config & cfg);
    ~multichip_scheduler();

    multichip_scheduler(const multichip_scheduler &)             = delete;
    multichip_scheduler & operator=(const multichip_scheduler &) = delete;

    int                  world() const { return cfg_.world; }
    const sched_config & config() const { return cfg_; }
    bool is_single_chip() const { return cfg_.world <= 1; }

    // Runs `fn(rank)` across ranks 0..world-1 concurrently (rank 0 on caller thread).
    void run_ranks(const std::function<void(int rank)> & fn);

    // Dual-wave compute/comm pipelining across `n_waves` waves.
    void run_pipelined_waves(int n_waves,
                             const std::function<void(int rank, int wave)> & compute_fn,
                             const std::function<void(int rank, int wave)> & comm_fn);

    // Persistent background prefetch lane (replaces per-step std::async OS thread creation for Engram).
    void enqueue_bg(std::function<void()> fn);
    void wait_bg();

  private:
    struct comm_lane_state {
        std::atomic<uint64_t> job_epoch{ 0 };
        std::atomic<int>      ready_wave{ -1 };
        std::atomic<int>      done_wave{ -1 };
        std::atomic<bool>     job_done{ true };
        int                   n_waves = 0;
        const std::function<void(int, int)> * comm_fn = nullptr;
        std::thread           thread;
    };

    void pin_current_thread(int logical_idx) const;
    void worker_loop(int rank);
    void comm_lane_loop(int rank);
    void bg_worker_loop();

    sched_config                                  cfg_;
    std::vector<std::thread>                      workers_;
    std::vector<std::unique_ptr<comm_lane_state>> comm_lanes_;
    std::atomic<bool>                             stop_{ false };
    std::atomic<uint64_t>                         epoch_{ 0 };
    std::atomic<int>                              done_count_{ 0 };
    const std::function<void(int)> *              active_fn_ = nullptr;

    // Persistent background worker (lazy-started on first enqueue_bg so world=1 stays zero-thread).
    std::mutex                        bg_mu_;
    std::condition_variable           bg_cv_;
    std::condition_variable           bg_done_cv_;
    std::deque<std::function<void()>> bg_queue_;
    int                               bg_inflight_ = 0;
    bool                              bg_stop_     = false;
    std::thread                       bg_thread_;
};

}  // namespace axera
