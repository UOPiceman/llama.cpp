// Axera NPU backend core: persistent multi-rank SPMD, CPU-pinned, dual-wave & bg-prefetch scheduler.
#include "multichip_sched.h"

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace axera {

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

void multichip_scheduler::pin_current_thread(int logical_idx) const {
#if defined(__linux__)
    if (!cfg_.pin_threads && cfg_.cpu_affinity.empty()) return;
    const unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) return;
    const int core = (logical_idx < (int) cfg_.cpu_affinity.size())
        ? cfg_.cpu_affinity[(size_t) logical_idx]
        : (logical_idx % (int) hw);
    if (core < 0 || core >= (int) hw) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void) logical_idx;
#endif
}

multichip_scheduler::multichip_scheduler(const sched_config & cfg) : cfg_(cfg) {
    if (cfg_.world <= 1) {
        cfg_.world = 1;
        return;
    }
    pin_current_thread(0);
    workers_.reserve((size_t) (cfg_.world - 1));
    for (int r = 1; r < cfg_.world; ++r) {
        workers_.emplace_back(&multichip_scheduler::worker_loop, this, r);
    }
    if (cfg_.async_overlap) {
        comm_lanes_.reserve((size_t) cfg_.world);
        for (int r = 0; r < cfg_.world; ++r) {
            comm_lanes_.push_back(std::make_unique<comm_lane_state>());
        }
        for (int r = 0; r < cfg_.world; ++r) {
            comm_lanes_[r]->thread = std::thread(&multichip_scheduler::comm_lane_loop, this, r);
        }
    }
}

multichip_scheduler::~multichip_scheduler() {
    if (bg_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(bg_mu_);
            bg_stop_ = true;
        }
        bg_cv_.notify_one();
        bg_thread_.join();
    }
    if (workers_.empty() && comm_lanes_.empty()) return;
    stop_.store(true, std::memory_order_release);
    epoch_.fetch_add(1, std::memory_order_release);
    for (auto & lane : comm_lanes_) {
        lane->job_epoch.fetch_add(1, std::memory_order_release);
    }
    for (auto & t : workers_) {
        if (t.joinable()) t.join();
    }
    for (auto & lane : comm_lanes_) {
        if (lane->thread.joinable()) lane->thread.join();
    }
}

void multichip_scheduler::worker_loop(int rank) {
    pin_current_thread(rank);
    uint64_t seen = 0;
    while (true) {
        int spins = 0;
        while (epoch_.load(std::memory_order_acquire) == seen) {
            if (cfg_.spin_wait && spins < cfg_.spin_iters) {
                ++spins;
                cpu_relax();
            } else {
                std::this_thread::yield();
            }
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = epoch_.load(std::memory_order_acquire);
        (*active_fn_)(rank);
        done_count_.fetch_add(1, std::memory_order_release);
    }
}

void multichip_scheduler::comm_lane_loop(int rank) {
    pin_current_thread(cfg_.world + rank);
    comm_lane_state & lane = *comm_lanes_[rank];
    uint64_t seen = 0;
    while (true) {
        int spins = 0;
        while (lane.job_epoch.load(std::memory_order_acquire) == seen) {
            if (cfg_.spin_wait && spins < cfg_.spin_iters) {
                ++spins;
                cpu_relax();
            } else {
                std::this_thread::yield();
            }
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = lane.job_epoch.load(std::memory_order_acquire);
        for (int w = 0; w < lane.n_waves; ++w) {
            int wspins = 0;
            while (lane.ready_wave.load(std::memory_order_acquire) < w) {
                if (cfg_.spin_wait && wspins < cfg_.spin_iters) {
                    ++wspins;
                    cpu_relax();
                } else {
                    std::this_thread::yield();
                }
            }
            (*lane.comm_fn)(rank, w);
            lane.done_wave.store(w, std::memory_order_release);
        }
        lane.job_done.store(true, std::memory_order_release);
    }
}

void multichip_scheduler::bg_worker_loop() {
    pin_current_thread(cfg_.world * 2);
    while (true) {
        std::function<void()> task;
        {
            std::unique_lock<std::mutex> lk(bg_mu_);
            bg_cv_.wait(lk, [this] { return bg_stop_ || !bg_queue_.empty(); });
            if (bg_stop_ && bg_queue_.empty()) return;
            task = std::move(bg_queue_.front());
            bg_queue_.pop_front();
        }
        task();
        {
            std::lock_guard<std::mutex> lk(bg_mu_);
            if (--bg_inflight_ == 0 && bg_queue_.empty()) {
                bg_done_cv_.notify_all();
            }
        }
    }
}

void multichip_scheduler::enqueue_bg(std::function<void()> fn) {
    {
        std::lock_guard<std::mutex> lk(bg_mu_);
        if (!bg_thread_.joinable()) {
            bg_thread_ = std::thread(&multichip_scheduler::bg_worker_loop, this);
        }
        bg_queue_.push_back(std::move(fn));
        ++bg_inflight_;
    }
    bg_cv_.notify_one();
}

void multichip_scheduler::wait_bg() {
    std::unique_lock<std::mutex> lk(bg_mu_);
    bg_done_cv_.wait(lk, [this] { return bg_inflight_ == 0 && bg_queue_.empty(); });
}

void multichip_scheduler::run_ranks(const std::function<void(int rank)> & fn) {
    if (cfg_.world == 1) {
        fn(0);
        return;
    }
    active_fn_ = &fn;
    done_count_.store(0, std::memory_order_relaxed);
    epoch_.fetch_add(1, std::memory_order_release);

    fn(0);

    const int need  = cfg_.world - 1;
    int       spins = 0;
    while (done_count_.load(std::memory_order_acquire) < need) {
        if (cfg_.spin_wait && spins < cfg_.spin_iters) {
            ++spins;
            cpu_relax();
        } else {
            std::this_thread::yield();
        }
    }
    active_fn_ = nullptr;
}

void multichip_scheduler::run_pipelined_waves(int n_waves,
                                              const std::function<void(int rank, int wave)> & compute_fn,
                                              const std::function<void(int rank, int wave)> & comm_fn) {
    if (n_waves <= 0) return;
    if (!cfg_.async_overlap || n_waves == 1 || cfg_.world == 1 || comm_lanes_.empty()) {
        run_ranks([&](int r) {
            for (int w = 0; w < n_waves; ++w) {
                compute_fn(r, w);
                comm_fn(r, w);
            }
        });
        return;
    }

    run_ranks([&](int r) {
        comm_lane_state & lane = *comm_lanes_[r];
        lane.n_waves = n_waves;
        lane.comm_fn = &comm_fn;
        lane.ready_wave.store(-1, std::memory_order_relaxed);
        lane.done_wave.store(-1, std::memory_order_relaxed);
        lane.job_done.store(false, std::memory_order_relaxed);
        lane.job_epoch.fetch_add(1, std::memory_order_release);

        for (int w = 0; w < n_waves; ++w) {
            if (w >= 2) {
                int spins = 0;
                while (lane.done_wave.load(std::memory_order_acquire) < (w - 2)) {
                    if (cfg_.spin_wait && spins < cfg_.spin_iters) {
                        ++spins;
                        cpu_relax();
                    } else {
                        std::this_thread::yield();
                    }
                }
            }
            compute_fn(r, w);
            lane.ready_wave.store(w, std::memory_order_release);
        }

        int spins = 0;
        while (!lane.job_done.load(std::memory_order_acquire)) {
            if (cfg_.spin_wait && spins < cfg_.spin_iters) {
                ++spins;
                cpu_relax();
            } else {
                std::this_thread::yield();
            }
        }
    });
}

}  // namespace axera
