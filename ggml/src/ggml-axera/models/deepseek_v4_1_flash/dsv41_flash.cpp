// Axera NPU backend: DeepSeek-V4.1-Flash model adapter (4xAX8860 TP4+EP4 + CED + DSpark, single-chip compatible).
#include "../model.h"
#include "../../core/comm.h"
#include "../../core/multichip_sched.h"
#include "../../ops/llm.h"
#include "dsv41_engine.h"
#include "dsv41_plan.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace axera {

namespace {

int env_int(const char * name, int fallback) {
    const char * v = std::getenv(name);
    return (v && v[0]) ? std::atoi(v) : fallback;
}

float env_float(const char * name, float fallback) {
    const char * v = std::getenv(name);
    return (v && v[0]) ? std::strtof(v, nullptr) : fallback;
}

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

struct dsv41_flash_model final : model {
    const manifest &                     man;
    graph_names                          names;
    std::unique_ptr<comm_group>          comm;
    std::unique_ptr<multichip_scheduler> sched;
    dsv41_rank_engine                    engine;
    dsv41_dspark_state                   tx;
    std::unique_ptr<dsv41_slot_pool>     slots;
    bool                                 enable_ced         = true;
    bool                                 enable_dspark      = true;
    bool                                 share_verify_index = false;
    float                                moe_prune_ratio    = 0.0f;
    bool                                 ready              = false;

    explicit dsv41_flash_model(const manifest & m) : man(m) {
        const int       world   = std::max(1, m.mc.world);
        const comm_mode mode    = world == 1 ? comm_mode::NONE : parse_comm_mode(m.mc.comm_mode);
        const int       spin    = env_int("GGML_AXERA_SPIN_ITERS", 4096);
        const bool      overlap = env_int("GGML_AXERA_ASYNC_OVERLAP", 1) != 0;

        enable_ced         = env_int("GGML_AXERA_DSV41_CED", 1) != 0 && m.has("ced_kv_proj");
        enable_dspark      = env_int("GGML_AXERA_DSV41_DSPARK", 1) != 0 && m.has("dspark.draft");
        share_verify_index = env_int("GGML_AXERA_ATTN_SHARE_VERIFY_INDEX", 0) != 0;
        moe_prune_ratio    = env_float("GGML_AXERA_MOE_PRUNE_RATIO", 0.0f);

        comm  = std::make_unique<comm_group>(comm_options{ world, mode, spin });
        sched = std::make_unique<multichip_scheduler>(sched_config{ world, spin > 0, spin, overlap });
    }

    void init_once() {
        if (ready) return;
        ready = true;

        dsv41_engine_config cfg;
        cfg.world       = comm->world();
        cfg.dir         = man.dir;
        cfg.rank_dirs   = man.mc.rank_dirs;
        cfg.prefer_axcl = (cfg.world > 1);
        for (const auto & [role, kd] : man.kernels) {
            cfg.role_files[role] = kd.file;
        }
        engine.init(cfg);
        const int max_slots = std::clamp((int) std::max<uint32_t>(1u, axera_n_seq_max()), 1, DSV41_MAX_SLOTS);
        slots = std::make_unique<dsv41_slot_pool>(comm->world(), max_slots, (int) axera_kv_cells());

        GGML_LOG_INFO("axera dsv41: world=%d backend=%s kernels/rank=%d comm=%s max_slots=%d ced=%d dspark=%d share_idx=%d moe_prune=%.2f async_overlap=%d\n",
                      comm->world(), mc_backend_name(engine.runtime().kind()),
                      engine.loaded_kernel_count(0), comm_mode_name(comm->mode()),
                      max_slots, (int) enable_ced, (int) enable_dspark,
                      (int) share_verify_index, moe_prune_ratio, (int) sched->config().async_overlap);
    }

    ggml_status compute(ggml_cgraph * g) override {
        if (!scheduler_llm_graph(g)) return GGML_STATUS_FAILED;
        init_once();

        const auto & tensors = names.of(g);
        auto it_norm0        = tensors.find("attn_norm-0");
        if (it_norm0 == tensors.end()) return GGML_STATUS_FAILED;
        ggml_tensor * x0    = llm_input(g, it_norm0->second);
        const int     n_tok = (int) x0->ne[1];
        if (n_tok <= 0) return GGML_STATUS_FAILED;

        const bool in_graph_comm = (comm->mode() == comm_mode::NEULINK_IN_GRAPH);
        const int  wave_rows     = std::min(n_tok, DSV41_PREFILL_WAVE_ROWS);

        // Stage input activations into per-rank device residual stream 0.
        if (x0->data && (int) x0->ne[0] >= DSV41_HIDDEN) {
            std::vector<uint16_t> x_bf16((size_t) wave_rows * DSV41_HIDDEN);
            if (x0->type == GGML_TYPE_BF16) {
                std::memcpy(x_bf16.data(), x0->data, x_bf16.size() * sizeof(uint16_t));
            } else if (x0->type == GGML_TYPE_F32) {
                const float * src = static_cast<const float *>(x0->data);
                for (size_t i = 0; i < x_bf16.size(); ++i) {
                    x_bf16[i] = f32_to_bf16(src[i]);
                }
            }
            engine.upload_input_bf16(x_bf16.data(), wave_rows);
        }

        std::vector<dsv41_req_desc> batch_reqs;
        if (axera_n_seq_max() > 1) {
            if (const int32_t * sids = axera_ubatch_seq_ids(n_tok)) {
                for (int i = 0; i < n_tok; ++i) {
                    const int32_t sid = sids[i];
                    auto it = std::find_if(batch_reqs.begin(), batch_reqs.end(),
                                           [sid](const dsv41_req_desc & r) { return r.seq_id == sid; });
                    if (it == batch_reqs.end()) {
                        batch_reqs.push_back({ sid, 1, 0 });
                    } else {
                        it->n_tokens += 1;
                    }
                }
            }
        }

        if (batch_reqs.size() >= 2 && comm->world() > 1) {
            const bool             run_draft = enable_dspark && (batch_reqs[0].n_tokens >= 2);
            const dsv41_batch_plan bp        = slots->build_batch_plan(batch_reqs, run_draft);
            dsv41_step_ops         ops       = engine.make_dp4_step_ops(bp, in_graph_comm);
            dsv41_execute_dp4_step(*comm, *sched, bp, DSV41_HIDDEN, ops, run_draft);
            for (const auto & r : batch_reqs) {
                if (auto * entry = slots->find(r.seq_id)) {
                    entry->tx.commit_verify(1, r.n_tokens);
                    entry->ctx_len = entry->tx.committed_pos;
                }
            }
        } else if (n_tok > DSV41_DSPARK_BLOCK_SIZE) {
            const dsv41_ced_plan plan = dsv41_plan_prefill(n_tok, enable_ced, DSV41_CED_REPLAY_ROWS);
            dsv41_step_ops       ops  = engine.make_step_ops(/*is_prefill=*/true, wave_rows, in_graph_comm);
            dsv41_execute_prefill(*comm, *sched, plan, wave_rows, DSV41_HIDDEN, ops);
            tx.committed_pos += n_tok;
            tx.carry_pending  = ((tx.committed_pos & 1) != 0);
        } else {
            const bool     run_draft = enable_dspark && tx.dspark_active && (n_tok == 4 || n_tok == 5);
            dsv41_step_ops ops       = engine.make_step_ops(/*is_prefill=*/false, n_tok, in_graph_comm);
            dsv41_execute_verify_step(*comm, *sched, n_tok, DSV41_HIDDEN, ops, run_draft);

            std::vector<vocab_shard_top1> rank_top1(comm->world());
            sched->run_ranks([&](int rank) {
                if (run_draft) {
                    engine.run_dspark_seed(rank);
                }
                rank_top1[rank] = engine.run_lm_head_top1(rank, n_tok, n_tok - 1);
            });
            const vocab_shard_top1 best = dsv41_reduce_vocab_top1(rank_top1.data(), comm->world());
            (void) best;
            tx.commit_verify(1, n_tok);
        }

        engine.runtime().sync_all();
        return GGML_STATUS_SUCCESS;
    }

    size_t state_size(uint32_t) const override {
        return sizeof(int64_t) * 2 + sizeof(int32_t) * 2;
    }

    size_t state_write(void * dst, size_t size, uint32_t flags) override {
        const size_t need = state_size(flags);
        if (size < need) return 0;
        uint8_t *     out   = static_cast<uint8_t *>(dst);
        const int64_t pos   = tx.committed_pos;
        const int64_t carry = tx.carry_pending ? 1 : 0;
        const int32_t w     = comm->world();
        const int32_t act   = tx.dspark_active ? 1 : 0;
        std::memcpy(out,      &pos,   sizeof(pos));
        std::memcpy(out + 8,  &carry, sizeof(carry));
        std::memcpy(out + 16, &w,     sizeof(w));
        std::memcpy(out + 20, &act,   sizeof(act));
        return need;
    }

    size_t state_read(const void * src, size_t size, uint32_t flags) override {
        const size_t need = state_size(flags);
        if (size < need) return 0;
        const uint8_t * in = static_cast<const uint8_t *>(src);
        int64_t pos = 0, carry = 0;
        int32_t w = 1, act = 1;
        std::memcpy(&pos,   in,      sizeof(pos));
        std::memcpy(&carry, in + 8,  sizeof(carry));
        std::memcpy(&w,     in + 16, sizeof(w));
        std::memcpy(&act,   in + 20, sizeof(act));
        tx.committed_pos = pos;
        tx.carry_pending = (carry != 0);
        tx.dspark_active = (act != 0);
        (void) w;
        return need;
    }

    void state_commit(int64_t n_cells) override {
        tx.committed_pos = n_cells;
        tx.carry_pending = ((n_cells & 1) != 0);
    }
};

}  // namespace

std::shared_ptr<model> make_deepseek_v4_1_flash(const manifest & m) {
    return std::make_shared<dsv41_flash_model>(m);
}

}  // namespace axera
