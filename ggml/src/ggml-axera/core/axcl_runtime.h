// M1.5 Multi-Chip Device Runtime (AXCL dynamic ABI + HOST_SIM backend).
// Single-chip (world == 1) continues to use AX_ENGINE directly with zero overhead.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace axera {

enum class mc_backend_kind {
    HOST_SIM = 0,  // Host-side simulation (aligned buffers + deterministic hook)
    AXCL     = 1,  // Real multi-chip Axera AXCL runtime (dlopen libaxcl_rt.so)
};

const char * mc_backend_name(mc_backend_kind kind);

struct mc_buffer {
    int    rank  = 0;
    void * ptr   = nullptr;
    size_t bytes = 0;
};

struct mc_io_tensor {
    void *   ptr   = nullptr;
    uint64_t bytes = 0;
};

struct mc_kernel_handle {
    int                      rank       = 0;
    std::string              role;
    std::string              path;
    uint64_t                 model_id   = 0;
    uint64_t                 context_id = 0;
    void *                   io_info    = nullptr;
    void *                   io         = nullptr;
    std::vector<std::string> input_names;
    std::vector<uint64_t>    input_bytes;
    std::vector<std::string> output_names;
    std::vector<uint64_t>    output_bytes;
    bool                     loaded     = false;
};

using mc_sim_exec_fn = std::function<bool(
    const mc_kernel_handle &               k,
    uint32_t                               group,
    const std::vector<mc_io_tensor> &      inputs,
    const std::vector<mc_io_tensor> &      outputs)>;

struct mc_rank_stats {
    uint64_t exec_calls       = 0;
    uint64_t async_exec_calls = 0;
    uint64_t sync_calls       = 0;
    uint64_t watermark_syncs  = 0;
    uint64_t bytes_h2d        = 0;
    uint64_t bytes_dma_h2d    = 0;
    uint64_t bytes_d2h        = 0;
    uint64_t bytes_d2d        = 0;
    uint64_t event_waits      = 0;
    uint64_t pinned_allocs    = 0;
};

class mc_device_runtime {
  public:
    mc_device_runtime();
    ~mc_device_runtime();

    mc_device_runtime(const mc_device_runtime &)             = delete;
    mc_device_runtime & operator=(const mc_device_runtime &) = delete;

    // Initialize runtime for `world` ranks. If `prefer_axcl` is true and libaxcl_rt.so
    // provides >= world devices, uses AXCL; otherwise falls back to HOST_SIM.
    bool init(int world, bool prefer_axcl = true, const std::vector<int32_t> & device_ids = {});
    void finalize();

    mc_backend_kind kind() const { return kind_; }
    int             world() const { return world_; }
    bool            initialized() const { return initialized_; }

    // Bind calling worker thread to rank's AXCL context (no-op in HOST_SIM).
    bool bind_thread(int rank) const;

    // Per-rank device memory management (128-byte aligned in both backends).
    mc_buffer alloc(int rank, size_t bytes);
    void      free(mc_buffer & buf);

    bool memcpy_h2d(int rank, void * dst_dev, const void * src_host, size_t bytes, bool async = false);
    bool memcpy_d2h(int rank, void * dst_host, const void * src_dev, size_t bytes, bool async = false);
    bool memcpy_d2d(int rank, void * dst_dev, const void * src_dev, size_t bytes, bool async = false);
    // Dedicated DMA copy stream + device-side event (0 host blocking between dma_stream and compute stream).
    bool   memcpy_h2d_dma(int rank, void * dst_dev, const void * src_host, size_t bytes);
    bool   sync_dma(int rank);
    bool   record_dma_event(int rank);
    bool   wait_dma_event_on_compute(int rank);

    // S4b: Dedicated comm stream + events for dual-stream long-prefill wave compute/AXCCL overlap.
    void * comm_stream_handle(int rank) const { return ranks_[rank]->comm_stream; }
    bool   record_compute_event(int rank);
    bool   wait_compute_on_comm(int rank);
    bool   record_comm_event(int rank);
    bool   wait_comm_on_compute(int rank);
    bool   sync_comm(int rank);

    // Pinned host memory for true async DMA H2D (axclrtMallocHost on AXCL, 128B aligned on HOST_SIM).
    void * alloc_pinned_host(size_t bytes);
    void   free_pinned_host(void * ptr);

    // Load an .axmodel on `rank` (in HOST_SIM, registers metadata without requiring the file).
    bool load_kernel(int rank, const std::string & role, const std::string & axmodel_path, mc_kernel_handle & out);
    void unload_kernel(mc_kernel_handle & h);

    // Execute kernel on `rank` (async submits to rank's stream).
    bool execute(const mc_kernel_handle &          h,
                 uint32_t                          group,
                 const std::vector<mc_io_tensor> & inputs,
                 const std::vector<mc_io_tensor> & outputs,
                 bool                              async = false);

    // Zero-allocation hot-path execute accepting stack-allocated mc_io_tensor spans.
    bool execute_raw(const mc_kernel_handle & h,
                     uint32_t                 group,
                     const mc_io_tensor *     inputs,
                     size_t                   n_inputs,
                     const mc_io_tensor *     outputs,
                     size_t                   n_outputs,
                     bool                     async = false);

    bool sync(int rank);
    bool sync_all();

    // Watermark-paced async stream guard: auto-syncs only when pending ops reach `watermark`
    // (default 240; 0 disables) so a 40-layer step (~164 ops) runs with 0 mid-step host barriers
    // while preventing AXCL stream ring-buffer overflow (`Task enqueue failed`).
    void     set_stream_watermark(uint32_t watermark) { stream_watermark_ = watermark; }
    uint32_t stream_watermark() const { return stream_watermark_; }
    void *   stream_handle(int rank) const { return ranks_[rank]->stream; }

    void          set_sim_executor(mc_sim_exec_fn fn) { sim_exec_ = std::move(fn); }
    mc_rank_stats stats(int rank) const;

  private:
    struct axcl_api;
    struct rank_ctx {
        int32_t               device_id  = 0;
        void *                context    = nullptr;
        void *                stream     = nullptr;
        void *                dma_stream         = nullptr;
        void *                comm_stream        = nullptr;
        void *                dma_done_event     = nullptr;
        void *                compute_done_event = nullptr;
        void *                comm_done_event    = nullptr;
        std::atomic<uint32_t> pending_ops{0};
        std::atomic<uint64_t> exec_calls{0};
        std::atomic<uint64_t> async_exec_calls{0};
        std::atomic<uint64_t> sync_calls{0};
        std::atomic<uint64_t> watermark_syncs{0};
        std::atomic<uint64_t> bytes_h2d{0};
        std::atomic<uint64_t> bytes_dma_h2d{0};
        std::atomic<uint64_t> bytes_d2h{0};
        std::atomic<uint64_t> bytes_d2d{0};
        std::atomic<uint64_t> event_waits{0};
        std::atomic<uint64_t> pinned_allocs{0};
    };

    bool load_axcl_symbols();
    void destroy_rank(rank_ctx & r, bool reset_dev);
    bool memcpy_impl(int rank, void * dst, const void * src, size_t bytes, bool async, int dir,
                     std::atomic<uint64_t> rank_ctx::* counter);
    bool record_ev(int rank, void * ev, void * stream);
    bool wait_ev(int rank, void * wait_stream, void * ev, void * fallback_stream);

    mc_backend_kind             kind_        = mc_backend_kind::HOST_SIM;
    int                         world_       = 1;
    bool                        initialized_      = false;
    uint32_t                    stream_watermark_ = 240;
    void *                      dl_handle_   = nullptr;
    std::unique_ptr<axcl_api>   api_;
    std::vector<std::unique_ptr<rank_ctx>> ranks_;
    mc_sim_exec_fn              sim_exec_;
};

}  // namespace axera
