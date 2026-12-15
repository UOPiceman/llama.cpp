#include "axcl_runtime.h"

#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

namespace axera {

namespace {

constexpr int32_t kAxclSucc              = 0;
constexpr int32_t kAxclVnpuDisable       = 0;
constexpr int32_t kAxclMallocHugeFirst   = 0;
constexpr int32_t kAxclMemcpyH2D         = 1;
constexpr int32_t kAxclMemcpyD2H         = 2;
constexpr int32_t kAxclMemcpyD2D         = 3;
constexpr size_t  kAlignBytes            = 128;

}  // namespace

const char * mc_backend_name(mc_backend_kind kind) {
    return kind == mc_backend_kind::AXCL ? "axcl" : "host_sim";
}

struct mc_device_runtime::axcl_api {
    int32_t (*init)(const char *)                                                      = nullptr;
    int32_t (*finalize)(void)                                                          = nullptr;
    int32_t (*get_device_count)(uint32_t *)                                            = nullptr;
    int32_t (*set_device)(int32_t)                                                     = nullptr;
    int32_t (*reset_device)(int32_t)                                                   = nullptr;
    int32_t (*enable_peer_access)(int32_t, uint32_t)                                   = nullptr;
    int32_t (*create_context)(void **, int32_t)                                        = nullptr;
    int32_t (*destroy_context)(void *)                                                 = nullptr;
    int32_t (*set_current_context)(void *)                                             = nullptr;
    int32_t (*create_stream)(void **)                                                  = nullptr;
    int32_t (*destroy_stream)(void *)                                                  = nullptr;
    int32_t (*sync_stream)(void *)                                                     = nullptr;
    int32_t (*create_event)(void **)                                                   = nullptr;
    int32_t (*destroy_event)(void *)                                                   = nullptr;
    int32_t (*record_event)(void *, void *)                                            = nullptr;
    int32_t (*stream_wait_event)(void *, void *, uint32_t)                             = nullptr;
    int32_t (*malloc_host)(void **, size_t)                                            = nullptr;
    int32_t (*free_host)(void *)                                                       = nullptr;
    int32_t (*malloc_dev)(void **, size_t, int32_t)                                    = nullptr;
    int32_t (*free_dev)(void *)                                                        = nullptr;
    int32_t (*memcpy_sync)(void *, const void *, size_t, int32_t)                      = nullptr;
    int32_t (*memcpy_async)(void *, const void *, size_t, int32_t, void *)             = nullptr;
    int32_t (*engine_init)(int32_t)                                                    = nullptr;
    int32_t (*engine_finalize)(void)                                                   = nullptr;
    int32_t (*engine_load_file)(const char *, uint64_t *)                              = nullptr;
    int32_t (*engine_unload)(uint64_t)                                                 = nullptr;
    int32_t (*engine_create_ctx)(uint64_t, uint64_t *)                                 = nullptr;
    int32_t (*engine_get_io_info)(uint64_t, void **)                                   = nullptr;
    int32_t (*engine_destroy_io_info)(void *)                                          = nullptr;
    uint32_t (*engine_num_inputs)(void *)                                              = nullptr;
    uint32_t (*engine_num_outputs)(void *)                                             = nullptr;
    const char * (*engine_input_name)(void *, uint32_t)                                = nullptr;
    const char * (*engine_output_name)(void *, uint32_t)                               = nullptr;
    uint64_t (*engine_input_size)(void *, uint32_t, uint32_t)                          = nullptr;
    uint64_t (*engine_output_size)(void *, uint32_t, uint32_t)                         = nullptr;
    int32_t (*engine_create_io)(void *, void **)                                       = nullptr;
    int32_t (*engine_destroy_io)(void *)                                               = nullptr;
    int32_t (*engine_set_in)(void *, uint32_t, const void *, uint64_t)                 = nullptr;
    int32_t (*engine_set_out)(void *, uint32_t, const void *, uint64_t)                = nullptr;
    int32_t (*engine_exec)(uint64_t, uint64_t, uint32_t, void *)                       = nullptr;
    int32_t (*engine_exec_async)(uint64_t, uint64_t, uint32_t, void *, void *)         = nullptr;
};

mc_device_runtime::mc_device_runtime() = default;

mc_device_runtime::~mc_device_runtime() {
    finalize();
}

bool mc_device_runtime::load_axcl_symbols() {
    const char * env_lib = std::getenv("GGML_AXERA_AXCL_LIB");
    const char * lib_name = (env_lib && env_lib[0]) ? env_lib : "libaxcl_rt.so";
    dl_handle_ = dlopen(lib_name, RTLD_LAZY | RTLD_LOCAL);
    if (!dl_handle_) {
        return false;
    }

    auto sym = [&](auto & fn, const char * name) -> bool {
        fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(dl_handle_, name));
        return fn != nullptr;
    };

    api_ = std::make_unique<axcl_api>();
    const bool ok =
        sym(api_->init,                   "axclInit") &&
        sym(api_->finalize,               "axclFinalize") &&
        sym(api_->get_device_count,       "axclrtGetDeviceCount") &&
        sym(api_->set_device,             "axclrtSetDevice") &&
        sym(api_->reset_device,           "axclrtResetDevice") &&
        sym(api_->create_context,         "axclrtCreateContext") &&
        sym(api_->destroy_context,        "axclrtDestroyContext") &&
        sym(api_->set_current_context,    "axclrtSetCurrentContext") &&
        sym(api_->create_stream,          "axclrtCreateStream") &&
        sym(api_->destroy_stream,         "axclrtDestroyStream") &&
        sym(api_->sync_stream,            "axclrtSynchronizeStream") &&
        sym(api_->malloc_dev,             "axclrtMalloc") &&
        sym(api_->free_dev,               "axclrtFree") &&
        sym(api_->memcpy_sync,            "axclrtMemcpy") &&
        sym(api_->memcpy_async,           "axclrtMemcpyAsync") &&
        sym(api_->engine_init,            "axclrtEngineInit") &&
        sym(api_->engine_finalize,        "axclrtEngineFinalize") &&
        sym(api_->engine_load_file,       "axclrtEngineLoadFromFile") &&
        sym(api_->engine_unload,          "axclrtEngineUnload") &&
        sym(api_->engine_create_ctx,      "axclrtEngineCreateContext") &&
        sym(api_->engine_get_io_info,     "axclrtEngineGetIOInfo") &&
        sym(api_->engine_destroy_io_info, "axclrtEngineDestroyIOInfo") &&
        sym(api_->engine_num_inputs,      "axclrtEngineGetNumInputs") &&
        sym(api_->engine_num_outputs,     "axclrtEngineGetNumOutputs") &&
        sym(api_->engine_input_name,      "axclrtEngineGetInputNameByIndex") &&
        sym(api_->engine_output_name,     "axclrtEngineGetOutputNameByIndex") &&
        sym(api_->engine_input_size,      "axclrtEngineGetInputSizeByIndex") &&
        sym(api_->engine_output_size,     "axclrtEngineGetOutputSizeByIndex") &&
        sym(api_->engine_create_io,       "axclrtEngineCreateIO") &&
        sym(api_->engine_destroy_io,      "axclrtEngineDestroyIO") &&
        sym(api_->engine_set_in,          "axclrtEngineSetInputBufferByIndex") &&
        sym(api_->engine_set_out,         "axclrtEngineSetOutputBufferByIndex") &&
        sym(api_->engine_exec,            "axclrtEngineExecute") &&
        sym(api_->engine_exec_async,      "axclrtEngineExecuteAsync");

    // Optional peer-access symbol for ring P2P.
    api_->enable_peer_access =
        reinterpret_cast<int32_t (*)(int32_t, uint32_t)>(dlsym(dl_handle_, "axclrtDeviceEnablePeerAccess"));

    if (!ok) {
        api_.reset();
        dlclose(dl_handle_);
        dl_handle_ = nullptr;
    }
    return ok;
}

bool mc_device_runtime::init(int world, bool prefer_axcl, const std::vector<int32_t> & device_ids) {
    finalize();
    world_ = world > 0 ? world : 1;
    ranks_.clear();
    ranks_.reserve(world_);
    for (int r = 0; r < world_; ++r) {
        auto ctx = std::make_unique<rank_ctx>();
        ctx->device_id = (r < (int) device_ids.size()) ? device_ids[r] : r;
        ranks_.push_back(std::move(ctx));
    }

    if (const char * env_wm = std::getenv("AXERA_STREAM_SYNC_WATERMARK")) {
        const long v = std::strtol(env_wm, nullptr, 10);
        if (v >= 0 && v <= 4096) {
            stream_watermark_ = (uint32_t) v;
        }
    }
    const char * env_backend = std::getenv("GGML_AXERA_MC_BACKEND");
    const bool force_sim = env_backend && std::strcmp(env_backend, "sim") == 0;

    if (prefer_axcl && !force_sim && load_axcl_symbols()) {
        uint32_t dev_count = 0;
        if (api_->init(nullptr) == kAxclSucc &&
            api_->get_device_count(&dev_count) == kAxclSucc &&
            (int) dev_count >= world_) {
            bool ok = true;
            for (int r = 0; r < world_ && ok; ++r) {
                const int32_t dev = ranks_[r]->device_id;
                ok = (api_->set_device(dev) == kAxclSucc) &&
                     (api_->create_context(&ranks_[r]->context, dev) == kAxclSucc) &&
                     (api_->set_current_context(ranks_[r]->context) == kAxclSucc) &&
                     (api_->engine_init(kAxclVnpuDisable) == kAxclSucc) &&
                     (api_->create_stream(&ranks_[r]->stream) == kAxclSucc) &&
                     (api_->create_stream(&ranks_[r]->dma_stream) == kAxclSucc) &&
                     (api_->create_stream(&ranks_[r]->comm_stream) == kAxclSucc);
                if (ok && api_->create_event) {
                    api_->create_event(&ranks_[r]->dma_done_event);
                    api_->create_event(&ranks_[r]->compute_done_event);
                    api_->create_event(&ranks_[r]->comm_done_event);
                }
            }
            if (ok && world_ > 1 && api_->enable_peer_access) {
                for (int r = 0; r < world_; ++r) {
                    api_->set_current_context(ranks_[r]->context);
                    api_->enable_peer_access(ranks_[(r + 1) % world_]->device_id, 0);
                    if (world_ > 2) {
                        api_->enable_peer_access(ranks_[(r + world_ - 1) % world_]->device_id, 0);
                    }
                }
            }
            if (ok) {
                kind_        = mc_backend_kind::AXCL;
                initialized_ = true;
                return true;
            }
            for (auto & r : ranks_) {
                destroy_rank(*r, /*reset_dev=*/false);
            }
            api_->finalize();
        }
        api_.reset();
        dlclose(dl_handle_);
        dl_handle_ = nullptr;
    }

    kind_        = mc_backend_kind::HOST_SIM;
    initialized_ = true;
    return true;
}

void mc_device_runtime::destroy_rank(rank_ctx & r, bool reset_dev) {
    if (r.context) {
        api_->set_current_context(r.context);
        for (void ** ev : { &r.comm_done_event, &r.compute_done_event, &r.dma_done_event }) {
            if (*ev && api_->destroy_event) {
                api_->destroy_event(*ev);
                *ev = nullptr;
            }
        }
        for (void ** st : { &r.comm_stream, &r.dma_stream, &r.stream }) {
            if (*st) {
                api_->destroy_stream(*st);
                *st = nullptr;
            }
        }
        api_->engine_finalize();
        api_->destroy_context(r.context);
        r.context = nullptr;
    }
    if (reset_dev) {
        api_->reset_device(r.device_id);
    }
}

void mc_device_runtime::finalize() {
    if (!initialized_) return;
    if (kind_ == mc_backend_kind::AXCL && api_) {
        for (auto & r : ranks_) {
            destroy_rank(*r, /*reset_dev=*/true);
        }
        api_->finalize();
    }
    api_.reset();
    if (dl_handle_) {
        dlclose(dl_handle_);
        dl_handle_ = nullptr;
    }
    ranks_.clear();
    initialized_ = false;
}

bool mc_device_runtime::bind_thread(int rank) const {
    if (kind_ != mc_backend_kind::AXCL) {
        return true;
    }
    return api_->set_current_context(ranks_[rank]->context) == kAxclSucc;
}

mc_buffer mc_device_runtime::alloc(int rank, size_t bytes) {
    mc_buffer b;
    b.rank  = rank;
    b.bytes = bytes;
    if (bytes == 0) {
        return b;
    }
    if (kind_ == mc_backend_kind::AXCL) {
        bind_thread(rank);
        void * p = nullptr;
        if (api_->malloc_dev(&p, bytes, kAxclMallocHugeFirst) == kAxclSucc) {
            b.ptr = p;
        }
        return b;
    }
    void * p = nullptr;
    const size_t padded = (bytes + kAlignBytes - 1) & ~(kAlignBytes - 1);
    if (posix_memalign(&p, kAlignBytes, padded) == 0) {
        std::memset(p, 0, padded);
        b.ptr = p;
    }
    return b;
}

void mc_device_runtime::free(mc_buffer & buf) {
    if (!buf.ptr) {
        return;
    }
    if (kind_ == mc_backend_kind::AXCL) {
        bind_thread(buf.rank);
        api_->free_dev(buf.ptr);
    } else {
        std::free(buf.ptr);
    }
    buf.ptr   = nullptr;
    buf.bytes = 0;
}

bool mc_device_runtime::memcpy_impl(int rank, void * dst, const void * src, size_t bytes, bool async, int dir,
                                    std::atomic<uint64_t> rank_ctx::* counter) {
    if (bytes == 0) return true;
    (ranks_[rank].get()->*counter).fetch_add(bytes, std::memory_order_relaxed);
    if (kind_ == mc_backend_kind::AXCL) {
        bind_thread(rank);
        return (async ? api_->memcpy_async(dst, src, bytes, dir, ranks_[rank]->stream)
                      : api_->memcpy_sync(dst, src, bytes, dir)) == kAxclSucc;
    }
    std::memcpy(dst, src, bytes);
    return true;
}

bool mc_device_runtime::memcpy_h2d(int rank, void * dst_dev, const void * src_host, size_t bytes, bool async) {
    return memcpy_impl(rank, dst_dev, src_host, bytes, async, kAxclMemcpyH2D, &rank_ctx::bytes_h2d);
}

bool mc_device_runtime::memcpy_d2h(int rank, void * dst_host, const void * src_dev, size_t bytes, bool async) {
    return memcpy_impl(rank, dst_host, src_dev, bytes, async, kAxclMemcpyD2H, &rank_ctx::bytes_d2h);
}

bool mc_device_runtime::memcpy_d2d(int rank, void * dst_dev, const void * src_dev, size_t bytes, bool async) {
    return memcpy_impl(rank, dst_dev, src_dev, bytes, async, kAxclMemcpyD2D, &rank_ctx::bytes_d2d);
}

bool mc_device_runtime::memcpy_h2d_dma(int rank, void * dst_dev, const void * src_host, size_t bytes) {
    if (bytes == 0) return true;
    ranks_[rank]->bytes_dma_h2d.fetch_add(bytes, std::memory_order_relaxed);
    if (kind_ == mc_backend_kind::AXCL) {
        bind_thread(rank);
        return api_->memcpy_async(dst_dev, src_host, bytes, kAxclMemcpyH2D, ranks_[rank]->dma_stream) == kAxclSucc;
    }
    std::memcpy(dst_dev, src_host, bytes);
    return true;
}

bool mc_device_runtime::sync_dma(int rank) {
    if (kind_ != mc_backend_kind::AXCL) return true;
    bind_thread(rank);
    return api_->sync_stream(ranks_[rank]->dma_stream) == kAxclSucc;
}

bool mc_device_runtime::record_ev(int rank, void * ev, void * stream) {
    if (kind_ != mc_backend_kind::AXCL || !ev || !api_->record_event) return true;
    bind_thread(rank);
    return api_->record_event(ev, stream) == kAxclSucc;
}

bool mc_device_runtime::wait_ev(int rank, void * wait_stream, void * ev, void * fallback_stream) {
    ranks_[rank]->event_waits.fetch_add(1, std::memory_order_relaxed);
    if (kind_ != mc_backend_kind::AXCL) return true;
    bind_thread(rank);
    if (ev && api_->stream_wait_event) {
        return api_->stream_wait_event(wait_stream, ev, 0) == kAxclSucc;
    }
    return api_->sync_stream(fallback_stream) == kAxclSucc;
}

bool mc_device_runtime::record_dma_event(int rank) {
    return record_ev(rank, ranks_[rank]->dma_done_event, ranks_[rank]->dma_stream);
}

bool mc_device_runtime::wait_dma_event_on_compute(int rank) {
    auto & rk = *ranks_[rank];
    return wait_ev(rank, rk.stream, rk.dma_done_event, rk.dma_stream);
}

bool mc_device_runtime::record_compute_event(int rank) {
    return record_ev(rank, ranks_[rank]->compute_done_event, ranks_[rank]->stream);
}

bool mc_device_runtime::wait_compute_on_comm(int rank) {
    auto & rk = *ranks_[rank];
    return wait_ev(rank, rk.comm_stream, rk.compute_done_event, rk.stream);
}

bool mc_device_runtime::record_comm_event(int rank) {
    return record_ev(rank, ranks_[rank]->comm_done_event, ranks_[rank]->comm_stream);
}

bool mc_device_runtime::wait_comm_on_compute(int rank) {
    auto & rk = *ranks_[rank];
    return wait_ev(rank, rk.stream, rk.comm_done_event, rk.comm_stream);
}

bool mc_device_runtime::sync_comm(int rank) {
    if (kind_ != mc_backend_kind::AXCL) return true;
    bind_thread(rank);
    return api_->sync_stream(ranks_[rank]->comm_stream) == kAxclSucc;
}

void * mc_device_runtime::alloc_pinned_host(size_t bytes) {
    const size_t aligned = ((bytes == 0 ? kAlignBytes : bytes) + kAlignBytes - 1) & ~(kAlignBytes - 1);
    if (!ranks_.empty()) {
        ranks_[0]->pinned_allocs.fetch_add(1, std::memory_order_relaxed);
    }
    if (kind_ == mc_backend_kind::AXCL && api_ && api_->malloc_host) {
        void * ptr = nullptr;
        if (api_->malloc_host(&ptr, aligned) == kAxclSucc && ptr) {
            return ptr;
        }
    }
    return std::aligned_alloc(kAlignBytes, aligned);
}

void mc_device_runtime::free_pinned_host(void * ptr) {
    if (!ptr) return;
    if (kind_ == mc_backend_kind::AXCL && api_ && api_->free_host) {
        api_->free_host(ptr);
        return;
    }
    std::free(ptr);
}

bool mc_device_runtime::load_kernel(int rank, const std::string & role, const std::string & axmodel_path, mc_kernel_handle & out) {
    out       = {};
    out.rank  = rank;
    out.role  = role;
    out.path  = axmodel_path;

    if (kind_ == mc_backend_kind::HOST_SIM) {
        out.model_id   = (uint64_t(rank + 1) << 32) | uint64_t(std::hash<std::string>{}(role) & 0xffffffffu);
        out.context_id = 1;
        out.loaded     = true;
        return true;
    }

    bind_thread(rank);
    if (api_->engine_load_file(axmodel_path.c_str(), &out.model_id) != kAxclSucc) {
        return false;
    }
    if (api_->engine_create_ctx(out.model_id, &out.context_id) != kAxclSucc ||
        api_->engine_get_io_info(out.model_id, &out.io_info) != kAxclSucc ||
        api_->engine_create_io(out.io_info, &out.io) != kAxclSucc) {
        unload_kernel(out);
        return false;
    }
    const uint32_t nin  = api_->engine_num_inputs(out.io_info);
    const uint32_t nout = api_->engine_num_outputs(out.io_info);
    out.input_names.reserve(nin);
    out.input_bytes.reserve(nin);
    for (uint32_t i = 0; i < nin; ++i) {
        out.input_names.emplace_back(api_->engine_input_name(out.io_info, i));
        out.input_bytes.push_back(api_->engine_input_size(out.io_info, 0, i));
    }
    out.output_names.reserve(nout);
    out.output_bytes.reserve(nout);
    for (uint32_t i = 0; i < nout; ++i) {
        out.output_names.emplace_back(api_->engine_output_name(out.io_info, i));
        out.output_bytes.push_back(api_->engine_output_size(out.io_info, 0, i));
    }
    out.loaded = true;
    return true;
}

void mc_device_runtime::unload_kernel(mc_kernel_handle & h) {
    if (!h.loaded && h.model_id == 0) {
        return;
    }
    if (kind_ == mc_backend_kind::AXCL && api_) {
        bind_thread(h.rank);
        if (h.io) {
            api_->engine_destroy_io(h.io);
        }
        if (h.io_info) {
            api_->engine_destroy_io_info(h.io_info);
        }
        if (h.model_id) {
            api_->engine_unload(h.model_id);
        }
    }
    h = {};
}

bool mc_device_runtime::execute(const mc_kernel_handle &          h,
                                uint32_t                          group,
                                const std::vector<mc_io_tensor> & inputs,
                                const std::vector<mc_io_tensor> & outputs,
                                bool                              async) {
    return execute_raw(h, group, inputs.data(), inputs.size(), outputs.data(), outputs.size(), async);
}

bool mc_device_runtime::execute_raw(const mc_kernel_handle & h,
                                    uint32_t                 group,
                                    const mc_io_tensor *     inputs,
                                    size_t                   n_inputs,
                                    const mc_io_tensor *     outputs,
                                    size_t                   n_outputs,
                                    bool                     async) {
    auto & rk = *ranks_[h.rank];
    rk.exec_calls.fetch_add(1, std::memory_order_relaxed);
    if (async) rk.async_exec_calls.fetch_add(1, std::memory_order_relaxed);

    bool ok = true;
    if (kind_ == mc_backend_kind::HOST_SIM) {
        if (sim_exec_) {
            std::vector<mc_io_tensor> iv(inputs, inputs + n_inputs);
            std::vector<mc_io_tensor> ov(outputs, outputs + n_outputs);
            ok = sim_exec_(h, group, iv, ov);
        } else if (n_inputs > 0 && n_outputs > 0 && inputs[0].ptr && outputs[0].ptr && outputs[0].ptr != inputs[0].ptr) {
            std::memcpy(outputs[0].ptr, inputs[0].ptr, std::min(inputs[0].bytes, outputs[0].bytes));
        }
    } else {
        bind_thread(h.rank);
        for (uint32_t i = 0; i < (uint32_t) n_inputs; ++i) {
            if (api_->engine_set_in(h.io, i, inputs[i].ptr, inputs[i].bytes) != kAxclSucc) return false;
        }
        for (uint32_t i = 0; i < (uint32_t) n_outputs; ++i) {
            if (api_->engine_set_out(h.io, i, outputs[i].ptr, outputs[i].bytes) != kAxclSucc) return false;
        }
        const int32_t rc = async
            ? api_->engine_exec_async(h.model_id, h.context_id, group, h.io, rk.stream)
            : api_->engine_exec(h.model_id, h.context_id, group, h.io);
        ok = (rc == kAxclSucc);
    }

    if (ok && async && stream_watermark_ > 0 &&
        rk.pending_ops.fetch_add(1, std::memory_order_relaxed) + 1 >= stream_watermark_) {
        rk.watermark_syncs.fetch_add(1, std::memory_order_relaxed);
        ok = sync(h.rank);
    }
    return ok;
}

bool mc_device_runtime::sync(int rank) {
    auto & rk = *ranks_[rank];
    rk.pending_ops.store(0, std::memory_order_relaxed);
    rk.sync_calls.fetch_add(1, std::memory_order_relaxed);
    if (kind_ != mc_backend_kind::AXCL) {
        return true;
    }
    bind_thread(rank);
    return api_->sync_stream(rk.stream) == kAxclSucc;
}

bool mc_device_runtime::sync_all() {
    bool ok = true;
    for (int r = 0; r < world_; ++r) {
        ok = sync(r) && ok;
    }
    return ok;
}

mc_rank_stats mc_device_runtime::stats(int rank) const {
    mc_rank_stats s;
    s.exec_calls       = ranks_[rank]->exec_calls.load(std::memory_order_relaxed);
    s.async_exec_calls = ranks_[rank]->async_exec_calls.load(std::memory_order_relaxed);
    s.sync_calls       = ranks_[rank]->sync_calls.load(std::memory_order_relaxed);
    s.watermark_syncs  = ranks_[rank]->watermark_syncs.load(std::memory_order_relaxed);
    s.bytes_h2d        = ranks_[rank]->bytes_h2d.load(std::memory_order_relaxed);
    s.bytes_dma_h2d    = ranks_[rank]->bytes_dma_h2d.load(std::memory_order_relaxed);
    s.bytes_d2h        = ranks_[rank]->bytes_d2h.load(std::memory_order_relaxed);
    s.bytes_d2d        = ranks_[rank]->bytes_d2d.load(std::memory_order_relaxed);
    s.event_waits      = ranks_[rank]->event_waits.load(std::memory_order_relaxed);
    s.pinned_allocs    = ranks_[rank]->pinned_allocs.load(std::memory_order_relaxed);
    return s;
}

}  // namespace axera
