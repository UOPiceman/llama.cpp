// Axera NPU backend: Unlimited-SVG (DeepSeek-V2-OCR MoE text tower) on AX8860 (4 cores).
//
// Model geometry (baidu/Unlimited-SVG config.json):
//   - 12 layers: layer 0 dense MLP (6848 -> zero-padded to 6912 = 4*1728),
//     layers 1..11 MoE (64 experts, top-6, softmax without renorm, mi=896, ungated 2x shared expert 1792).
//   - hidden_size = 1280, 10 real Q/KV heads zero-padded to 12 Q/KV heads (3/core), head_dim = 128,
//     no QK-norm (q_norm_w = 1/sqrt(128), k_norm_w = 1.0), 1D NeoX RoPE (theta = 10000), vocab = 129280.
//   - Prefill (1024 rows): g0 (dense layer 0, gated by layer0_run) + g1 (1 reusable MoE layer called 11x) +
//     16-row NVFP4 LM head (gated by head_run) + argmax + chunked top-K.
//   - Decode (1 row): all 12 groups (g0 dense + g1..g11 MoE) in one NPU launch + 1-row LM head + argmax + top-K.

#include "../model.h"
#include "../../core/seqstate.h"
#include "../../core/quant.h"
#include "../../ops/ops.h"
#include "../../ops/llm.h"
#include "../../core/argmax_state.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace axera {
namespace {

constexpr int PG           = 256;
constexpr int WP_MAX       = 1024;
constexpr int H            = 1280;
constexpr int HQ           = 12;
constexpr int KVH          = 12;
constexpr int HD           = 128;
constexpr int I_DENSE      = 6912;
constexpr int E            = 64;
constexpr int LAYERS       = 12;
constexpr int KV_HEADROOM  = WP_MAX / PG;  // 4 pages
constexpr int SMALL_BATCH  = 16;           // small batches replay through decode1 to avoid 1024-row padding

using call = npu_call;

struct group_info {
    int         first  = 0;
    int         layers = 0;
    bool        dense  = false;
    std::string pre;  // g<digits>_
};

// Parse g<digits>_ prefix (supports multi-digit groups g10_, g11_, ...)
static int group_of(const std::string & n, size_t * after_prefix = nullptr) {
    if (n.size() < 3 || n[0] != 'g' || !std::isdigit((unsigned char) n[1])) {
        return -1;
    }
    size_t pos = 1;
    int    val = 0;
    while (pos < n.size() && std::isdigit((unsigned char) n[pos])) {
        val = val * 10 + (n[pos] - '0');
        ++pos;
    }
    if (pos >= n.size() || n[pos] != '_') {
        return -1;
    }
    if (after_prefix) {
        *after_prefix = pos + 1;
    }
    return val;
}

// g<digits>_kv<j>: per-layer KV pool input; returns j or -1
static int pool_kv(const std::string & n) {
    size_t rest = 0;
    if (group_of(n, &rest) < 0) {
        return -1;
    }
    if (n.size() <= rest + 2 || n.compare(rest, 2, "kv") != 0 || !std::isdigit((unsigned char) n[rest + 2])) {
        return -1;
    }
    return std::atoi(n.c_str() + rest + 2);
}

static bool starts_with(const std::string & n, const std::string & p) {
    return n.size() >= p.size() && n.compare(0, p.size(), p) == 0;
}

static const io_desc * find_io(const std::vector<io_desc> & v, const std::string & n) {
    for (const io_desc & d : v) {
        if (d.name == n) {
            return &d;
        }
    }
    return nullptr;
}

class unlimited_svg_llm final : public model, public seq_model {
  public:
    explicit unlimited_svg_llm(const manifest & m) : man(m) {}

    ggml_status compute(ggml_cgraph * g) override;
    size_t      state_size(uint32_t flags) const override;
    size_t      state_write(void * dst, size_t size, uint32_t flags) override;
    size_t      state_read(const void * src, size_t size, uint32_t flags) override;
    int         last_state_status() const override { return last_seq_status; }

    seq_caps seq_get_caps() const override {
        return seq_caps{ PG, H, 0, cells, ver8.empty() ? 0 : 8, ver8.empty() ? 0 : 1, true, true };
    }
    void     seq_state_save(uint8_t * dst) override { (void) dst; }
    void     seq_state_load(const uint8_t * src) override { (void) src; }
    bool     seq_run_pages(int64_t c0, int n, const uint16_t * x, const int32_t * p4, int batch0, seq_snap * snap) override;
    bool     seq_run_decode(int64_t c, const uint16_t * x, const int32_t * p4, int batch_row) override;
    bool     seq_run_verify(int64_t c, int n, const uint16_t * x, const int32_t * p4, int batch_row0) override;
    void     seq_rows(int batch_row0, int n, uint16_t * dst) override;

  private:
    const manifest & man;
    std::string      tag = "axera unlimited_svg";
    graph_names      names;
    const void *     bound = nullptr;
    int              L     = 0;
    int64_t          cells = 0;

    int VOCAB       = 0;
    int head_rows_n = 0;
    int wp          = WP_MAX;

    using bmap = std::map<std::string, axera_cmm>;
    bmap                             gbank;
    std::vector<bmap>                chunks;
    bmap                             pre_bf16;
    std::vector<axera_cmm>           KVL;
    std::vector<std::pair<const axera_cmm *, size_t>> kv_layer;
    int                              kv_pages  = 0;
    size_t                           kv_page_b = 0;
    bmap                             io;
    std::map<std::string, uint32_t>  bank_n, bank_dtype, bank_slot;
    std::vector<group_info>          groups;
    std::vector<group_info>          pgroups;
    int                              pre_calls = 1;
    int                              body0     = 1;

    std::vector<call>         pre, pre256, pre64, ver8, dec;
    std::vector<uint16_t>     xbuf;
    std::vector<int32_t>      pbuf;
    const ggml_bf16_t *       batch_rows      = nullptr;
    bool                      inited          = false;
    std::unique_ptr<seqstate> seq;
    int                       last_seq_status = 0;

    int                head_first = 0, head_n = 0;
    std::vector<float> small_logits;
    bool               small_head          = false;
    bool               dec_argmax_ready    = false;
    bool               dec_controls_dirty  = true;

    bool io_name(const std::string & n) const {
        return n == "x" || n == "position_ids" || n == "indptr" || n == "indices" || n == "last_page_len" ||
               n == "cache_location" || n == "head_x" || n == "head_rows" || n == "head_run" ||
               n == "layer0_run" || n == "head_logits" || n == "head_ids" || n == "head_topk_v" ||
               n == "head_topk_i" || n == "head_vmax" || n == "head_sumexp" || n == "valid_tokens" ||
               starts_with(n, "dbg_");
    }

    const ggml_tensor * need(const std::map<std::string, ggml_tensor *> & t, const std::string & n) const {
        auto it = t.find(n);
        if (it == t.end()) {
            GGML_ABORT("%s: %s is not in the graph\n", tag.c_str(), n.c_str());
        }
        return it->second;
    }
    const ggml_tensor * nv_scale(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * w) const {
        std::string       n      = w->name;
        const std::string suffix = ".weight";
        if (n.size() > suffix.size() && n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0) {
            n.replace(n.size() - suffix.size(), suffix.size(), ".scale");
        }
        return need(t, n);
    }
    static const axera_cmm & at(const bmap & bm, const std::string & n) {
        auto it = bm.find(n);
        GGML_ASSERT(it != bm.end());
        return it->second;
    }
    uint8_t * slot(bmap & bm, const std::string & n, int b) const {
        return (uint8_t *) bm.at(n)->vir + (size_t) b * bank_slot.at(n);
    }
    static std::vector<float> f32_of(const ggml_tensor * w) {
        std::vector<float> v((size_t) ggml_nelements(w));
        if (w->type == GGML_TYPE_F32) {
            memcpy(v.data(), w->data, v.size() * sizeof(float));
        } else if (w->type == GGML_TYPE_BF16) {
            ggml_bf16_to_fp32_row((const ggml_bf16_t *) w->data, v.data(), (int64_t) v.size());
        } else {
            ggml_get_type_traits(w->type)->to_float(w->data, v.data(), (int64_t) v.size());
        }
        return v;
    }

    void init(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * rope_node,
              const ggml_tensor * inp_pos);
    void fill_bank(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * rope_node,
                   const ggml_tensor * inp_pos);
    void bind_calls(std::vector<call> & calls, const kernel & k, bool prefill);
    void run_prefill_page(int64_t cell, int rows, const uint16_t * x, const int32_t * p4, int64_t batch_cell0,
                          bool need_head, int tile_rows = WP_MAX);
    void run_decode_row(int64_t cell, const uint16_t * x, const int32_t * p4, bool need_full_logits = false);
    void run_verify8_chunk(int64_t cell, int n, const uint16_t * x, const int32_t * p4);
    void publish_logits(ggml_cgraph * g, ggml_tensor * logits, int T);
    kv_state_format state_format() const;
    cmm_kv_pools    state_pools() const;
};

void unlimited_svg_llm::init(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * rope_node,
                             const ggml_tensor * inp_pos) {
    const kernel & pk = man.get("prefill");
    const kernel & dk = man.get("decode");

    const io_desc * hl  = find_io(dk.desc->in, "head_logits");
    const io_desc * phr = find_io(pk.desc->in, "head_rows");
    const io_desc * cs  = find_io(dk.desc->in, "cos");
    GGML_ASSERT(hl && hl->shape.size() == 2 && phr && cs && cs->shape.size() == 2 && cs->shape[0] > 1);
    VOCAB       = (int) hl->shape[1];
    head_rows_n = (int) (phr->bytes / sizeof(int32_t));

    auto scan_groups = [&](const kernel & k, std::vector<group_info> & out) {
        out.clear();
        int first = 0;
        for (int gi = 0; gi < 32; ++gi) {
            const std::string pre = "g" + std::to_string(gi) + "_";
            const io_desc *   q   = find_io(k.desc->in, pre + "b0_attn_w_q");
            if (!q || q->shape.empty()) {
                break;
            }
            const int n = (int) q->shape[0];
            out.push_back({ first, n, find_io(k.desc->in, pre + "b0_mlp_w_norm") != nullptr, pre });
            first += n;
        }
    };
    scan_groups(pk, pgroups);
    scan_groups(dk, groups);

    int grouped = 0;
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        GGML_ASSERT(groups[gi].layers == 1 && (!groups[gi].dense || gi == 0));
        grouped += groups[gi].layers;
    }
    GGML_ASSERT(grouped == LAYERS);
    GGML_ASSERT(groups[0].dense && pgroups.size() == 2 && pgroups[0].dense && !pgroups[1].dense);
    body0     = 1;
    pre_calls = (int) groups.size() - body0;  // 11 MoE layers

    chunks.clear();
    chunks.resize(groups.size());
    std::vector<std::map<std::string, size_t>> cbytes(groups.size());
    for (const auto & d : dk.desc->in) {
        bank_n[d.name]     = d.bytes;
        bank_dtype[d.name] = d.dtype;
        const int gi       = group_of(d.name);
        bank_slot[d.name]  = gi >= 0 && !d.shape.empty() && d.shape[0] > 0 ? (uint32_t) (d.bytes / d.shape[0]) : d.bytes;
        if (io_name(d.name) || pool_kv(d.name) >= 0) {
            continue;
        }
        if (gi >= 0) {
            cbytes[(size_t) gi][d.name] = std::max(cbytes[(size_t) gi][d.name], d.bytes);
        } else {
            gbank[d.name] = axera_cmm_alloc_bank(d.bytes);
        }
    }
    std::map<std::string, uint32_t> pre_dtype;
    for (int c = 0; c < pre_calls; ++c) {
        for (const auto & d : pk.desc->in) {
            size_t    rest = 0;
            const int pg   = group_of(d.name, &rest);
            if (pg < 0 || io_name(d.name) || pool_kv(d.name) >= 0) {
                continue;
            }
            const int         gi     = pgroups[(size_t) pg].dense ? 0 : body0 + c;
            const std::string mapped = groups[(size_t) gi].pre + d.name.substr(rest);
            auto              it     = cbytes[(size_t) gi].find(mapped);
            if (it != cbytes[(size_t) gi].end()) {
                it->second        = std::max(it->second, d.bytes);
                pre_dtype[mapped] = d.dtype;
            }
        }
    }
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        for (const auto & [name, bytes] : cbytes[gi]) {
            chunks[gi][name] = axera_cmm_alloc_bank(bytes);
        }
    }
    for (const auto & [name, dt] : pre_dtype) {
        if (dt == 9 && bank_dtype.at(name) == 3) {
            pre_bf16[name] = axera_cmm_alloc_bank((size_t) bank_slot.at(name) / sizeof(float) * sizeof(ggml_bf16_t));
        }
    }
    const bool is_bf16  = bank_dtype.count("head_w") && bank_dtype.at("head_w") == 9;
    const bool is_nvfp8 = bank_dtype.count("head_w") && bank_dtype.at("head_w") == 11 &&
                          bank_dtype.count("head_s") && bank_dtype.at("head_s") == 11;
    const bool is_mxfp8 = bank_dtype.count("head_w") && bank_dtype.at("head_w") == 11 && !is_nvfp8;
    GGML_ASSERT(gbank.count("head_w") && gbank.count("head_norm"));
    if (is_mxfp8) {
        GGML_ASSERT(gbank.count("head_s"));
    } else if (!is_bf16) {
        GGML_ASSERT(gbank.count("head_s") && gbank.count("head_s2"));
    }
    GGML_ASSERT(gbank.count("cos") && gbank.count("sin"));

    auto alloc_io = [&](const io_desc & d) {
        auto it = io.find(d.name);
        if (it == io.end() || it->second->size < d.bytes) {
            io[d.name] = axera_cmm_alloc(d.bytes);
        }
    };
    size_t hidden_b = (size_t) WP_MAX * H * sizeof(ggml_bf16_t);
    for (const auto * desc : { pk.desc, dk.desc }) {
        for (const auto & d : desc->in) {
            if (io_name(d.name)) {
                alloc_io(d);
            }
        }
        for (const auto & d : desc->out) {
            if (d.name == "output") {
                hidden_b = std::max(hidden_b, d.bytes);
            } else if (io_name(d.name)) {
                alloc_io(d);
            }
        }
    }
    io["output"]  = axera_cmm_alloc(hidden_b);
    io["hidden2"] = axera_cmm_alloc(hidden_b);

    kv_page_b = (size_t) 2 * PG * KVH * HD * sizeof(ggml_bf16_t);
    kv_layer.clear();
    const io_desc * kv0 = find_io(dk.desc->in, "g0_kv0");
    GGML_ASSERT(kv0);
    const int NP = (int) (kv0->bytes / kv_page_b);
    GGML_ASSERT(NP > KV_HEADROOM && (size_t) NP * kv_page_b == kv0->bytes);
    const int64_t cells_want = axera_kv_cells() > 0 ? axera_kv_cells() : (int64_t) (NP - KV_HEADROOM) * PG;
    kv_pages = std::min(NP, std::max(1, (int) ((cells_want + PG - 1) / PG)) + KV_HEADROOM);
    KVL.clear();
    KVL.reserve(LAYERS);
    for (int il = 0; il < LAYERS; ++il) {
        KVL.push_back(axera_cmm_alloc((size_t) kv_pages * kv_page_b));
        memset(KVL.back()->vir, 0, KVL.back()->size);
        KVL.back()->flush(KVL.back()->vir, KVL.back()->size);
    }
    for (const axera_cmm & c : KVL) {
        kv_layer.push_back({ &c, 0 });
    }
    cells = std::max<int64_t>(1, std::min<int64_t>(cells_want, (int64_t) (kv_pages - KV_HEADROOM) * PG));

    fill_bank(t, rope_node, inp_pos);
    axera_flush_file_pages();

    wp = (int) (io.at("x")->size / (H * sizeof(ggml_bf16_t)));
    GGML_ASSERT(wp == WP_MAX);
    bind_calls(pre, pk, true);
    if (man.has("prefill256")) {
        bind_calls(pre256, man.get("prefill256"), true);
    }
    if (man.has("prefill64")) {
        bind_calls(pre64, man.get("prefill64"), true);
    }
    if (man.has("verify8")) {
        bind_calls(ver8, man.get("verify8"), false);
    }
    bind_calls(dec, dk, false);

    seq = std::make_unique<seqstate>(*this, seq_config_env(1));
    size_t bytes = 0;
    for (const auto & [n, b] : gbank) bytes += b->size;
    for (const auto & c : chunks) {
        for (const auto & [n, b] : c) bytes += b->size;
    }
    GGML_LOG_INFO("%s: %d layers, %d groups, %d prefill calls, KV %d of %d pages, banks %.2f GiB, cells %lld\n",
                  tag.c_str(), LAYERS, (int) groups.size(), pre_calls, kv_pages, NP, bytes / 1073741824.0,
                  (long long) cells);
    {
        axera_cmm & idx = io.at("indices");
        int32_t *   ix  = (int32_t *) idx->vir;
        const int   n_i = (int) (idx->size / sizeof(int32_t));
        for (int i = 0; i < n_i; ++i) ix[i] = i;
        idx->flush();
    }
    inited = true;
}

void unlimited_svg_llm::fill_bank(const std::map<std::string, ggml_tensor *> & t, const ggml_tensor * rope_node,
                                  const ggml_tensor * inp_pos) {
    auto put_f32 = [&](bmap & bm, const std::string & n, int b, const std::vector<float> & v, float scale = 1.0f) {
        auto sl = bank_slot.find(n);
        GGML_ASSERT(sl != bank_slot.end() && v.size() * sizeof(float) <= sl->second);
        float * d = (float *) slot(bm, n, b);
        memset(d, 0, sl->second);
        for (size_t i = 0; i < v.size(); ++i) d[i] = v[i] * scale;
    };
    auto put_bf16 = [&](bmap & bm, const std::string & n, int b, const std::vector<float> & v) {
        auto sl = bank_slot.find(n);
        GGML_ASSERT(sl != bank_slot.end() && v.size() * sizeof(ggml_bf16_t) <= sl->second);
        memset(slot(bm, n, b), 0, sl->second);
        ggml_fp32_to_bf16_row(v.data(), (ggml_bf16_t *) slot(bm, n, b), (int64_t) v.size());
    };
    auto put_norm = [&](bmap & bm, const std::string & n, int b, const std::vector<float> & v) {
        if (bank_dtype.at(n) == 9) {
            put_bf16(bm, n, b, v);
        } else {
            put_f32(bm, n, b, v);
        }
        auto m = pre_bf16.find(n);
        if (m != pre_bf16.end()) {
            ggml_fp32_to_bf16_row(v.data(), (ggml_bf16_t *) m->second->vir + (size_t) b * v.size(),
                                  (int64_t) v.size());
        }
    };
    auto fill_f32 = [&](bmap & bm, const std::string & n, int b, float value) {
        auto sl = bank_slot.find(n);
        GGML_ASSERT(sl != bank_slot.end() && sl->second % sizeof(float) == 0);
        float * d = (float *) slot(bm, n, b);
        std::fill(d, d + sl->second / sizeof(float), value);
    };
    auto fill_zero = [&](bmap & bm, const std::string & n, int b) {
        auto sl = bank_slot.find(n);
        GGML_ASSERT(sl != bank_slot.end());
        memset(slot(bm, n, b), 0, sl->second);
    };

    auto copy_nv_row = [](const ggml_tensor * w, int64_t e, int64_t r, uint8_t * dq, uint8_t * ds) {
        const int64_t   K   = w->ne[0];
        const uint8_t * src = (const uint8_t *) w->data + (size_t) e * w->nb[2] + (size_t) r * w->nb[1];
        for (int64_t g = 0; g < K / 16; ++g) {
            const uint8_t * blk = src + (size_t) (g / 4) * 36;
            ds[g]               = blk[g % 4];
            const uint8_t * bb  = blk + 4 + (size_t) (g % 4) * 8;
            uint8_t *       o   = dq + g * 8;
            for (int j = 0; j < 4; ++j) {
                o[j]     = (uint8_t) ((bb[2 * j] & 0x0f) | ((bb[2 * j + 1] & 0x0f) << 4));
                o[4 + j] = (uint8_t) ((bb[2 * j] >> 4) | (bb[2 * j + 1] & 0xf0));
            }
        }
    };

    // Copy a 2D NVFP4 weight [N_real, K_real] into padded bank [N_pad, K_pad] with zero padding on trailing rows/cols
    auto put_nv_padded = [&](bmap & bm, const std::string & qn, const std::string & sn, const std::string & zn,
                             const ggml_tensor * w, int b, int64_t n_pad, int64_t k_pad) {
        const int64_t K = w->ne[0], N = ggml_nrows(w);
        GGML_ASSERT(w->ne[2] == 1 && K % 64 == 0 && k_pad % 64 == 0 && N <= n_pad && K <= k_pad);
        uint8_t * q = slot(bm, qn, b);
        uint8_t * s = slot(bm, sn, b);
        memset(q, 0, bank_slot.at(qn));
        memset(s, 0, bank_slot.at(sn));
        float s2 = 1.0f;
        if (w->type == GGML_TYPE_NVFP4) {
            if (k_pad == K) {
                axera_copy_nvfp4_slice(w, 0, N, q, (size_t) (k_pad / 2), s, (size_t) (k_pad / 16));
            } else {
                const size_t qrb = (size_t) (k_pad / 2), srb = (size_t) (k_pad / 16);
                axera_host_pool().run(N, [&](int64_t r) {
                    copy_nv_row(w, 0, r, q + (size_t) r * qrb, s + (size_t) r * srb);
                });
            }
            s2 = ((const float *) nv_scale(t, w)->data)[0];
        } else {
            GGML_ASSERT(k_pad == K);
            s2 = axera_quantize_nvfp4_slice(w, 0, N, q, (size_t) (k_pad / 2), s, (size_t) (k_pad / 16));
        }
        fill_f32(bm, zn, b, s2);
    };
    auto put_experts = [&](bmap & bm, const std::string & qn, const std::string & sn, const ggml_tensor * w, int b,
                           int64_t stride, int64_t r0) {
        GGML_ASSERT(w->type == GGML_TYPE_NVFP4 && w->ne[2] == E);
        const int64_t R = w->ne[1], qrb = w->ne[0] / 2, srb = w->ne[0] / 16;
        uint8_t *     q = slot(bm, qn, b), * s = slot(bm, sn, b);
        axera_host_pool().run(E * R, [&](int64_t idx) {
            const int64_t e = idx / R, r = idx % R;
            copy_nv_row(w, e, r, q + (size_t) (e * stride + r0 + r) * qrb, s + (size_t) (e * stride + r0 + r) * srb);
        });
    };
    auto expert_s2 = [&](const ggml_tensor * w, int64_t e) {
        const ggml_tensor * ws = nv_scale(t, w);
        return ((const float *) ws->data)[ggml_nelements(ws) == 1 ? 0 : e];
    };
    auto drop = [&](const std::vector<const ggml_tensor *> & read) {
        if (!axera_keep_pages()) {
            for (const ggml_tensor * w : read) axera_drop_mapped(w);
        }
    };

    // Copy a 2D weight [N_real, K_real] into padded BF16 bank [N_pad, K_pad] with zero padding
    auto put_bf16_padded = [&](bmap & bm, const std::string & wn, const ggml_tensor * w, int b, int64_t n_pad,
                               int64_t k_pad) {
        const int64_t K = w->ne[0], N = ggml_nrows(w);
        GGML_ASSERT(w->ne[2] == 1 && N <= n_pad && K <= k_pad);
        uint8_t * dst = slot(bm, wn, b);
        memset(dst, 0, bank_slot.at(wn));
        const size_t drb = (size_t) k_pad * sizeof(ggml_bf16_t);
        if (w->type == GGML_TYPE_BF16) {
            axera_host_pool().run(N, [&](int64_t r) {
                memcpy(dst + (size_t) r * drb, (const uint8_t *) w->data + (size_t) r * w->nb[1],
                       (size_t) K * sizeof(ggml_bf16_t));
            });
        } else {
            axera_host_pool().run(N, [&](int64_t r) {
                std::vector<float> tmp((size_t) K);
                ggml_get_type_traits(w->type)->to_float((const uint8_t *) w->data + (size_t) r * w->nb[1], tmp.data(),
                                                        K);
                ggml_fp32_to_bf16_row(tmp.data(), (ggml_bf16_t *) (dst + (size_t) r * drb), K);
            });
        }
    };
    auto put_experts_bf16 = [&](bmap & bm, const std::string & wn, const ggml_tensor * w, int b, int64_t stride,
                                int64_t r0) {
        GGML_ASSERT(w->ne[2] == E);
        const int64_t K = w->ne[0], R = w->ne[1];
        uint8_t *     dst = slot(bm, wn, b);
        const size_t  drb = (size_t) K * sizeof(ggml_bf16_t);
        if (w->type == GGML_TYPE_BF16) {
            axera_host_pool().run(E * R, [&](int64_t idx) {
                const int64_t e = idx / R, r = idx % R;
                memcpy(dst + (size_t) (e * stride + r0 + r) * drb,
                       (const uint8_t *) w->data + (size_t) e * w->nb[2] + (size_t) r * w->nb[1], drb);
            });
        } else {
            axera_host_pool().run(E * R, [&](int64_t idx) {
                const int64_t      e = idx / R, r = idx % R;
                std::vector<float> tmp((size_t) K);
                ggml_get_type_traits(w->type)->to_float(
                    (const uint8_t *) w->data + (size_t) e * w->nb[2] + (size_t) r * w->nb[1], tmp.data(), K);
                ggml_fp32_to_bf16_row(tmp.data(),
                                      (ggml_bf16_t *) (dst + (size_t) (e * stride + r0 + r) * drb), K);
            });
        }
    };

    // Unpack one row of GGML_TYPE_MXFP8 (33 bytes per 32 weights: 1B E8M0 scale + 32B E4M3 codes)
    auto copy_mxfp8_row = [](const ggml_tensor * w, int64_t e, int64_t r, uint8_t * dq, uint8_t * ds) {
        const int64_t   K   = w->ne[0];
        const uint8_t * src = (const uint8_t *) w->data + (size_t) e * w->nb[2] + (size_t) r * w->nb[1];
        const int64_t   nb  = K / AXERA_MX_GROUP;
        for (int64_t g = 0; g < nb; ++g) {
            const uint8_t * blk = src + (size_t) g * 33;
            ds[g]               = blk[0];
            memcpy(dq + (size_t) g * AXERA_MX_GROUP, blk + 1, AXERA_MX_GROUP);
        }
    };
    auto put_mxfp8_padded = [&](bmap & bm, const std::string & qn, const std::string & sn,
                                const ggml_tensor * w, int b, int64_t n_pad, int64_t k_pad) {
        const int64_t K = w->ne[0], N = ggml_nrows(w);
        GGML_ASSERT(w->ne[2] == 1 && K % AXERA_MX_GROUP == 0 && k_pad % AXERA_MX_GROUP == 0 && N <= n_pad && K <= k_pad);
        uint8_t * q = slot(bm, qn, b);
        uint8_t * s = slot(bm, sn, b);
        memset(q, 0, bank_slot.at(qn));
        memset(s, 127, bank_slot.at(sn));  // unit E8M0 scale (2^0 = 1.0) on padded rows/cols
        const size_t qrb = (size_t) k_pad;
        const size_t srb = (size_t) (k_pad / AXERA_MX_GROUP);
        if (w->type == GGML_TYPE_MXFP8) {
            axera_host_pool().run(N, [&](int64_t r) {
                copy_mxfp8_row(w, 0, r, q + (size_t) r * qrb, s + (size_t) r * srb);
            });
        } else {
            axera_host_pool().run(N, [&](int64_t r) {
                std::vector<float> tmp((size_t) K);
                ggml_get_type_traits(w->type)->to_float((const uint8_t *) w->data + (size_t) r * w->nb[1], tmp.data(), K);
                axera_quantize_row_mxfp8_f32(tmp.data(), q + (size_t) r * qrb, s + (size_t) r * srb, K);
            });
        }
    };
    auto put_experts_mxfp8 = [&](bmap & bm, const std::string & qn, const std::string & sn,
                                 const ggml_tensor * w, int b, int64_t stride, int64_t r0) {
        GGML_ASSERT(w->ne[2] == E);
        const int64_t K = w->ne[0], R = w->ne[1];
        GGML_ASSERT(K % AXERA_MX_GROUP == 0);
        const size_t qrb = (size_t) K, srb = (size_t) (K / AXERA_MX_GROUP);
        uint8_t *    q   = slot(bm, qn, b);
        uint8_t *    s   = slot(bm, sn, b);
        if (w->type == GGML_TYPE_MXFP8) {
            axera_host_pool().run(E * R, [&](int64_t idx) {
                const int64_t e = idx / R, r = idx % R;
                copy_mxfp8_row(w, e, r, q + (size_t) (e * stride + r0 + r) * qrb,
                               s + (size_t) (e * stride + r0 + r) * srb);
            });
        } else {
            axera_host_pool().run(E * R, [&](int64_t idx) {
                const int64_t e = idx / R, r = idx % R;
                std::vector<float> tmp((size_t) K);
                ggml_get_type_traits(w->type)->to_float(
                    (const uint8_t *) w->data + (size_t) e * w->nb[2] + (size_t) r * w->nb[1], tmp.data(), K);
                axera_quantize_row_mxfp8_f32(tmp.data(), q + (size_t) (e * stride + r0 + r) * qrb,
                                             s + (size_t) (e * stride + r0 + r) * srb, K);
            });
        }
    };

    auto e4m3_to_f32_local = [](uint8_t b) -> float {
        const int   sign = (b >> 7) & 1;
        const int   exp  = (b >> 3) & 15;
        const int   man  = b & 7;
        float       val  = (exp == 0) ? ((float) man * std::ldexp(1.0f, -9))
                                      : ((1.0f + (float) man / 8.0f) * std::ldexp(1.0f, exp - 7));
        return sign ? -val : val;
    };
    auto quantize_row_nvfp8_f32 = [&](const float * src, uint8_t * dq, uint8_t * ds, int64_t K, float s2) {
        const int64_t nb = K / AXERA_MX_GROUP;
        for (int64_t g = 0; g < nb; ++g) {
            const float * blk  = src + g * AXERA_MX_GROUP;
            float         amax = 0.0f;
            for (int i = 0; i < AXERA_MX_GROUP; ++i) amax = std::fmax(amax, std::fabs(blk[i]));
            float sraw = amax / (448.0f * s2);
            if (sraw < std::ldexp(1.0f, -9)) sraw = std::ldexp(1.0f, -9);
            if (sraw > 448.0f) sraw = 448.0f;
            const uint8_t sb  = axera_f32_to_e4m3(sraw);
            ds[g]             = sb;
            const float   den = e4m3_to_f32_local(sb) * s2;
            const float   inv = den > 0.0f ? (1.0f / den) : 0.0f;
            for (int i = 0; i < AXERA_MX_GROUP; ++i) {
                float v = blk[i] * inv;
                if (v > 448.0f) v = 448.0f;
                if (v < -448.0f) v = -448.0f;
                dq[g * AXERA_MX_GROUP + i] = axera_f32_to_e4m3(v);
            }
        }
    };
    auto put_nvfp8_padded = [&](bmap & bm, const std::string & qn, const std::string & sn, const std::string & zn,
                                const ggml_tensor * w, int b, int64_t n_pad, int64_t k_pad) {
        const int64_t K = w->ne[0], N = ggml_nrows(w);
        GGML_ASSERT(w->ne[2] == 1 && K % AXERA_MX_GROUP == 0 && k_pad % AXERA_MX_GROUP == 0 && N <= n_pad && K <= k_pad);
        uint8_t * q = slot(bm, qn, b);
        uint8_t * s = slot(bm, sn, b);
        memset(q, 0, bank_slot.at(qn));
        memset(s, 0, bank_slot.at(sn));
        const size_t qrb = (size_t) k_pad;
        const size_t srb = (size_t) (k_pad / AXERA_MX_GROUP);
        float        s2  = 1.0f;
        if (w->type == GGML_TYPE_NVFP8) {
            axera_host_pool().run(N, [&](int64_t r) {
                copy_mxfp8_row(w, 0, r, q + (size_t) r * qrb, s + (size_t) r * srb);
            });
            s2 = ((const float *) nv_scale(t, w)->data)[0];
        } else {
            std::vector<float> all((size_t) N * (size_t) K);
            axera_host_pool().run(N, [&](int64_t r) {
                ggml_get_type_traits(w->type)->to_float((const uint8_t *) w->data + (size_t) r * w->nb[1],
                                                        all.data() + (size_t) r * K, K);
            });
            float amax = 0.0f;
            for (float v : all) amax = std::fmax(amax, std::fabs(v));
            s2 = std::fmax(amax / (448.0f * 448.0f), 1e-30f);
            axera_host_pool().run(N, [&](int64_t r) {
                quantize_row_nvfp8_f32(all.data() + (size_t) r * K, q + (size_t) r * qrb, s + (size_t) r * srb, K, s2);
            });
        }
        fill_f32(bm, zn, b, s2);
    };
    auto put_experts_nvfp8 = [&](bmap & bm, const std::string & qn, const std::string & sn, const ggml_tensor * w,
                                 int b, int64_t stride, int64_t r0, float * s2_out, int s2_stride, int s2_off) {
        GGML_ASSERT(w->ne[2] == E && w->ne[0] % AXERA_MX_GROUP == 0);
        const int64_t K = w->ne[0], R = w->ne[1], qrb = K, srb = K / AXERA_MX_GROUP;
        uint8_t *     q = slot(bm, qn, b), * s = slot(bm, sn, b);
        if (w->type == GGML_TYPE_NVFP8) {
            axera_host_pool().run(E * R, [&](int64_t idx) {
                const int64_t e = idx / R, r = idx % R;
                copy_mxfp8_row(w, e, r, q + (size_t) (e * stride + r0 + r) * qrb,
                               s + (size_t) (e * stride + r0 + r) * srb);
            });
            for (int64_t e = 0; e < E; ++e) {
                s2_out[e * s2_stride + s2_off] = expert_s2(w, e);
            }
        } else {
            axera_host_pool().run(E, [&](int64_t e) {
                std::vector<float> buf((size_t) R * (size_t) K);
                for (int64_t r = 0; r < R; ++r) {
                    ggml_get_type_traits(w->type)->to_float(
                        (const uint8_t *) w->data + (size_t) e * w->nb[2] + (size_t) r * w->nb[1],
                        buf.data() + (size_t) r * K, K);
                }
                float amax = 0.0f;
                for (float v : buf) amax = std::fmax(amax, std::fabs(v));
                const float s2 = std::fmax(amax / (448.0f * 448.0f), 1e-30f);
                s2_out[e * s2_stride + s2_off] = s2;
                for (int64_t r = 0; r < R; ++r) {
                    quantize_row_nvfp8_f32(buf.data() + (size_t) r * K,
                                           q + (size_t) (e * stride + r0 + r) * qrb,
                                           s + (size_t) (e * stride + r0 + r) * srb, K, s2);
                }
            });
        }
    };

    const bool is_bf16  = bank_dtype.count("head_w") && bank_dtype.at("head_w") == 9;
    const bool is_nvfp8 = bank_dtype.count("head_w") && bank_dtype.at("head_w") == 11 &&
                          bank_dtype.count("head_s") && bank_dtype.at("head_s") == 11;
    const bool is_mxfp8 = bank_dtype.count("head_w") && bank_dtype.at("head_w") == 11 && !is_nvfp8;
    const std::vector<float> q_scale_vec(HD, 1.0f / std::sqrt((float) HD));
    const std::vector<float> k_one_vec(HD, 1.0f);

    for (size_t gi = 0; gi < groups.size(); ++gi) {
        const group_info &               g  = groups[gi];
        bmap &                           bm = chunks[gi];
        const int                        il = g.first;
        std::vector<const ggml_tensor *> read;
        auto W = [&](const char * s) -> const ggml_tensor * {
            const ggml_tensor * w = need(t, "blk." + std::to_string(il) + "." + s);
            axera_page_in(w);
            read.push_back(w);
            return w;
        };

        const std::string pa = g.pre + "b0_attn_";
        put_norm(bm, pa + "w_norm_attn", 0, f32_of(W("attn_norm.weight")));
        put_f32(bm, pa + "w_norm_q", 0, q_scale_vec);
        put_norm(bm, pa + "w_norm_k", 0, k_one_vec);
        if (is_bf16) {
            put_bf16_padded(bm, pa + "w_q", W("attn_q.weight"), 0, HQ * HD, H);
            put_bf16_padded(bm, pa + "w_k", W("attn_k.weight"), 0, KVH * HD, H);
            put_bf16_padded(bm, pa + "w_v", W("attn_v.weight"), 0, KVH * HD, H);
            put_bf16_padded(bm, pa + "w_o", W("attn_output.weight"), 0, H, HQ * HD);
        } else if (is_mxfp8) {
            put_mxfp8_padded(bm, pa + "w_q", pa + "w_scale_q", W("attn_q.weight"), 0, HQ * HD, H);
            put_mxfp8_padded(bm, pa + "w_k", pa + "w_scale_k", W("attn_k.weight"), 0, KVH * HD, H);
            put_mxfp8_padded(bm, pa + "w_v", pa + "w_scale_v", W("attn_v.weight"), 0, KVH * HD, H);
            put_mxfp8_padded(bm, pa + "w_o", pa + "w_scale_o", W("attn_output.weight"), 0, H, HQ * HD);
        } else if (is_nvfp8) {
            put_nvfp8_padded(bm, pa + "w_q", pa + "w_scale_q", pa + "w_scale2_q", W("attn_q.weight"), 0, HQ * HD, H);
            put_nvfp8_padded(bm, pa + "w_k", pa + "w_scale_k", pa + "w_scale2_k", W("attn_k.weight"), 0, KVH * HD, H);
            put_nvfp8_padded(bm, pa + "w_v", pa + "w_scale_v", pa + "w_scale2_v", W("attn_v.weight"), 0, KVH * HD, H);
            put_nvfp8_padded(bm, pa + "w_o", pa + "w_scale_o", pa + "w_scale2_o", W("attn_output.weight"), 0, H, HQ * HD);
        } else {
            put_nv_padded(bm, pa + "w_q", pa + "w_scale_q", pa + "w_scale2_q", W("attn_q.weight"), 0, HQ * HD, H);
            put_nv_padded(bm, pa + "w_k", pa + "w_scale_k", pa + "w_scale2_k", W("attn_k.weight"), 0, KVH * HD, H);
            put_nv_padded(bm, pa + "w_v", pa + "w_scale_v", pa + "w_scale2_v", W("attn_v.weight"), 0, KVH * HD, H);
            put_nv_padded(bm, pa + "w_o", pa + "w_scale_o", pa + "w_scale2_o", W("attn_output.weight"), 0, H, HQ * HD);
            for (const char * c : { "q", "k", "v", "o" }) {
                fill_zero(bm, pa + "w_zeropoint_" + c, 0);
            }
        }

        if (g.dense) {
            const std::string pm = g.pre + "b0_mlp_";
            put_f32(bm, pm + "w_norm", 0, f32_of(W("ffn_norm.weight")));
            if (is_bf16) {
                put_bf16_padded(bm, pm + "w1", W("ffn_gate.weight"), 0, I_DENSE, H);
                put_bf16_padded(bm, pm + "w2", W("ffn_up.weight"), 0, I_DENSE, H);
                put_bf16_padded(bm, pm + "w3", W("ffn_down.weight"), 0, H, I_DENSE);
            } else if (is_mxfp8) {
                put_mxfp8_padded(bm, pm + "w1", pm + "w_scale1", W("ffn_gate.weight"), 0, I_DENSE, H);
                put_mxfp8_padded(bm, pm + "w2", pm + "w_scale2", W("ffn_up.weight"), 0, I_DENSE, H);
                put_mxfp8_padded(bm, pm + "w3", pm + "w_scale3", W("ffn_down.weight"), 0, H, I_DENSE);
            } else if (is_nvfp8) {
                put_nvfp8_padded(bm, pm + "w1", pm + "w_scale1", pm + "w_scale2_1", W("ffn_gate.weight"), 0, I_DENSE, H);
                put_nvfp8_padded(bm, pm + "w2", pm + "w_scale2", pm + "w_scale2_2", W("ffn_up.weight"), 0, I_DENSE, H);
                put_nvfp8_padded(bm, pm + "w3", pm + "w_scale3", pm + "w_scale2_3", W("ffn_down.weight"), 0, H, I_DENSE);
            } else {
                put_nv_padded(bm, pm + "w1", pm + "w_scale1", pm + "w_scale2_1", W("ffn_gate.weight"), 0, I_DENSE, H);
                put_nv_padded(bm, pm + "w2", pm + "w_scale2", pm + "w_scale2_2", W("ffn_up.weight"), 0, I_DENSE, H);
                put_nv_padded(bm, pm + "w3", pm + "w_scale3", pm + "w_scale2_3", W("ffn_down.weight"), 0, H, I_DENSE);
                for (const char * z : { "w_zp_scale1", "w_zp_scale2", "w_zp_scale3", "input_permutation" }) {
                    fill_zero(bm, pm + z, 0);
                }
            }
            drop(read);
            continue;
        }

        const std::string pm = g.pre + "b0_moe_";
        put_f32(bm, pm + "input_norm_w", 0, f32_of(W("ffn_norm.weight")));
        put_bf16(bm, pm + "w_route", 0, f32_of(W("ffn_gate_inp.weight")));
        if (!is_bf16 && !is_mxfp8 && !is_nvfp8) {
            fill_f32(bm, pm + "w_scale_route", 0, 1.0f);
            fill_f32(bm, pm + "w_scale2_route", 0, 1.0f);
        }

        const ggml_tensor * wg = W("ffn_gate_exps.weight");
        const ggml_tensor * wu = W("ffn_up_exps.weight");
        const ggml_tensor * wd = W("ffn_down_exps.weight");
        const int64_t       I  = wg->ne[1];
        GGML_ASSERT(wu->ne[1] == I && wd->ne[1] == H);

        if (is_bf16) {
            put_experts_bf16(bm, pm + "w_gate", wg, 0, 2 * I, 0);
            put_experts_bf16(bm, pm + "w_gate", wu, 0, 2 * I, I);
            put_experts_bf16(bm, pm + "w_down", wd, 0, H, 0);
            put_bf16_padded(bm, pm + "w_shared_expert_mlp_gate", W("ffn_gate_shexp.weight"), 0, 1792, H);
            put_bf16_padded(bm, pm + "w_shared_expert_mlp_up", W("ffn_up_shexp.weight"), 0, 1792, H);
            put_bf16_padded(bm, pm + "w_shared_expert_mlp_down", W("ffn_down_shexp.weight"), 0, H, 1792);
        } else if (is_mxfp8) {
            put_experts_mxfp8(bm, pm + "w_gate", pm + "w_scale_gate", wg, 0, 2 * I, 0);
            put_experts_mxfp8(bm, pm + "w_gate", pm + "w_scale_gate", wu, 0, 2 * I, I);
            put_experts_mxfp8(bm, pm + "w_down", pm + "w_scale_down", wd, 0, H, 0);
            put_mxfp8_padded(bm, pm + "w_shared_expert_mlp_gate", pm + "w_scale_shared_expert_mlp_gate", W("ffn_gate_shexp.weight"), 0, 1792, H);
            put_mxfp8_padded(bm, pm + "w_shared_expert_mlp_up", pm + "w_scale_shared_expert_mlp_up", W("ffn_up_shexp.weight"), 0, 1792, H);
            put_mxfp8_padded(bm, pm + "w_shared_expert_mlp_down", pm + "w_scale_shared_expert_mlp_down", W("ffn_down_shexp.weight"), 0, H, 1792);
        } else if (is_nvfp8) {
            float * s2  = (float *) slot(bm, pm + "w_scale2_gate", 0);
            float * ds2 = (float *) slot(bm, pm + "w_scale2_down", 0);
            put_experts_nvfp8(bm, pm + "w_gate", pm + "w_scale_gate", wg, 0, 2 * I, 0, s2, 2, 0);
            put_experts_nvfp8(bm, pm + "w_gate", pm + "w_scale_gate", wu, 0, 2 * I, I, s2, 2, 1);
            put_experts_nvfp8(bm, pm + "w_down", pm + "w_scale_down", wd, 0, H, 0, ds2, 1, 0);
            put_nvfp8_padded(bm, pm + "w_shared_expert_mlp_gate", pm + "w_scale_shared_expert_mlp_gate", pm + "w_scale2_shared_expert_mlp_gate", W("ffn_gate_shexp.weight"), 0, 1792, H);
            put_nvfp8_padded(bm, pm + "w_shared_expert_mlp_up", pm + "w_scale_shared_expert_mlp_up", pm + "w_scale2_shared_expert_mlp_up", W("ffn_up_shexp.weight"), 0, 1792, H);
            put_nvfp8_padded(bm, pm + "w_shared_expert_mlp_down", pm + "w_scale_shared_expert_mlp_down", pm + "w_scale2_shared_expert_mlp_down", W("ffn_down_shexp.weight"), 0, H, 1792);
        } else {
            const std::string qg = pm + "w_gate", sg = pm + "w_scale_gate", zg = pm + "w_scale2_gate";
            put_experts(bm, qg, sg, wg, 0, 2 * I, 0);
            put_experts(bm, qg, sg, wu, 0, 2 * I, I);
            put_experts(bm, pm + "w_down", pm + "w_scale_down", wd, 0, H, 0);
            float * s2  = (float *) slot(bm, zg, 0);
            float * ds2 = (float *) slot(bm, pm + "w_scale2_down", 0);
            for (int64_t e = 0; e < E; ++e) {
                s2[2 * e]     = expert_s2(wg, e);
                s2[2 * e + 1] = expert_s2(wu, e);
                ds2[e]        = expert_s2(wd, e);
            }

            // Ungated 2x shared expert (intermediate = 1792)
            put_nv_padded(bm, pm + "w_shared_expert_mlp_gate", pm + "w_scale_shared_expert_mlp_gate",
                          pm + "w_scale2_shared_expert_mlp_gate", W("ffn_gate_shexp.weight"), 0, 1792, H);
            put_nv_padded(bm, pm + "w_shared_expert_mlp_up", pm + "w_scale_shared_expert_mlp_up",
                          pm + "w_scale2_shared_expert_mlp_up", W("ffn_up_shexp.weight"), 0, 1792, H);
            put_nv_padded(bm, pm + "w_shared_expert_mlp_down", pm + "w_scale_shared_expert_mlp_down",
                          pm + "w_scale2_shared_expert_mlp_down", W("ffn_down_shexp.weight"), 0, H, 1792);
        }

        drop(read);
    }

    // Final norm and lm_head (BF16 or NVFP4)
    {
        std::vector<const ggml_tensor *> read;
        const ggml_tensor *              nw = need(t, "output_norm.weight");
        const ggml_tensor *              ow = need(t, "output.weight");
        axera_page_in(nw);
        axera_page_in(ow);
        read.push_back(nw);
        read.push_back(ow);
        put_f32(gbank, "head_norm", 0, f32_of(nw));
        if (is_bf16) {
            put_bf16_padded(gbank, "head_w", ow, 0, VOCAB, H);
        } else if (is_mxfp8) {
            put_mxfp8_padded(gbank, "head_w", "head_s", ow, 0, VOCAB, H);
        } else if (is_nvfp8) {
            put_nvfp8_padded(gbank, "head_w", "head_s", "head_s2", ow, 0, VOCAB, H);
        } else {
            put_nv_padded(gbank, "head_w", "head_s", "head_s2", ow, 0, VOCAB, H);
        }
        drop(read);
    }

    // 1D NeoX RoPE table (theta = 10000.0)
    {
        const int          R2         = HD / 2;
        const int64_t      n          = (int64_t) bank_slot.at("cos") / sizeof(float) / R2;
        std::vector<float> inv_freq(R2);
        float              freq_scale = 1.0f;
        if (rope_node) {
            rope rp(rope_node, inp_pos, 0);
            if ((int) rp.inv_freq.size() == R2) {
                inv_freq   = rp.inv_freq;
                freq_scale = rp.freq_scale;
            } else {
                for (int i = 0; i < R2; ++i) inv_freq[i] = std::pow(10000.0f, -2.0f * (float) i / (float) HD);
            }
        } else {
            for (int i = 0; i < R2; ++i) inv_freq[i] = std::pow(10000.0f, -2.0f * (float) i / (float) HD);
        }
        std::vector<float> c((size_t) n * R2), s((size_t) n * R2);
        axera_host_pool().run(n, [&](int64_t q) {
            for (int i = 0; i < R2; ++i) {
                const double th        = (double) q * (double) freq_scale * (double) inv_freq[i];
                c[(size_t) q * R2 + i] = (float) std::cos(th);
                s[(size_t) q * R2 + i] = (float) std::sin(th);
            }
        });
        put_f32(gbank, "cos", 0, c);
        put_f32(gbank, "sin", 0, s);
    }

    for (auto & [n, c] : gbank) c->flush();
    for (auto & c : chunks) {
        for (auto & [n, b] : c) b->flush();
    }
    for (auto & [n, c] : pre_bf16) c->flush();
}

void unlimited_svg_llm::bind_calls(std::vector<call> & calls, const kernel & k, bool prefill) {
    const char * what  = prefill ? "prefill" : "decode";
    const int    count = prefill ? pre_calls : 1;
    calls.assign((size_t) count, {});
    for (int c = 0; c < count; ++c) {
        call &      cl  = calls[c];
        cl.k            = &k;
        axera_cmm & src = !prefill || c == 0 ? io.at("x") : (c % 2 ? io.at("output") : io.at("hidden2"));
        axera_cmm & dst = !prefill || c % 2 == 0 ? io.at("output") : io.at("hidden2");
        cl.in.resize(k.desc->in.size());
        for (size_t i = 0; i < k.desc->in.size(); ++i) {
            const io_desc &   d    = k.desc->in[i];
            const axera_cmm * b    = nullptr;
            size_t            rest = 0;
            const int         pg   = group_of(d.name, &rest);
            if (d.name == "x") {
                b = &src;
            } else if (d.name == "output") {
                b = &dst;
            } else if (io_name(d.name)) {
                auto it = io.find(d.name);
                if (it == io.end()) {
                    GGML_ABORT("%s: %s: no buffer for input %s\n", tag.c_str(), what, d.name.c_str());
                }
                b = &it->second;
            } else if (pg < 0) {
                b = &at(gbank, d.name);
            } else {
                const int         gi     = !prefill ? pg : pgroups[(size_t) pg].dense ? 0 : body0 + c;
                const std::string mapped = groups[(size_t) gi].pre + d.name.substr(rest);
                if (const int j = pool_kv(d.name); j >= 0) {
                    const int layer = groups[(size_t) gi].first + j;
                    GGML_ASSERT(layer < LAYERS);
                    cl.in[i] = axera_io(KVL[(size_t) layer].get(), KVL[(size_t) layer]->vir, d.bytes);
                    continue;
                }
                auto m = (prefill || (d.dtype == 9 && bank_dtype.count(mapped) && bank_dtype.at(mapped) == 3)) ? pre_bf16.find(mapped) : pre_bf16.end();
                b      = m != pre_bf16.end() ? &m->second : &at(chunks[(size_t) gi], mapped);
            }
            cl.in[i] = axera_io(*b, d.bytes);
        }
        cl.out.resize(k.desc->out.size());
        for (size_t i = 0; i < k.desc->out.size(); ++i) {
            const io_desc & d = k.desc->out[i];
            if (d.name == "output") {
                cl.out[i] = axera_io(dst, d.bytes);
            } else {
                auto it = io.find(d.name);
                if (it == io.end()) {
                    GGML_ABORT("%s: %s: no buffer for output %s\n", tag.c_str(), what, d.name.c_str());
                }
                cl.out[i] = axera_io(it->second, d.bytes);
            }
        }
    }
}

void unlimited_svg_llm::run_prefill_page(int64_t cell, int rows, const uint16_t * x, const int32_t * p4,
                                         int64_t batch_cell0, bool need_head, int tile_rows) {
    const int cur_wp = tile_rows;
    auto &    cur_pre = (tile_rows == 64 && !pre64.empty()) ? pre64 : (tile_rows == PG && !pre256.empty()) ? pre256 : pre;
    const char * ktag = (tile_rows == 64 && !pre64.empty()) ? "prefill64" : (tile_rows == PG && !pre256.empty()) ? "prefill256" : "prefill";
    GGML_ASSERT(cell % PG == 0 && rows > 0 && rows <= cur_wp);
    uint16_t * xb = (uint16_t *) io.at("x")->vir;
    axera_host_pool().run(cur_wp, [&](int64_t r) {
        const int64_t s = r < rows ? r : r % rows;
        memcpy(xb + (size_t) r * H, x + (size_t) s * H, (size_t) H * sizeof(uint16_t));
    });
    int32_t * pos = (int32_t *) io.at("position_ids")->vir;
    for (int r = 0; r < cur_wp; ++r) pos[r] = r < rows ? p4[(size_t) r * 4] : (int32_t) (cell + r);

    const int   page = (int) (cell / PG);
    int32_t *   ind  = (int32_t *) io.at("indptr")->vir;
    ind[0]           = 0;
    ind[1]           = page;
    axera_cmm & idx  = io.at("indices");
    GGML_ASSERT((size_t) (page + cur_wp / PG) * sizeof(int32_t) <= idx->size);
    int32_t * ix = (int32_t *) idx->vir;
    const int max_ix = (int) (idx->size / sizeof(int32_t));
    for (int i = 0; i < std::min(max_ix, page + cur_wp / PG + 1); ++i) ix[i] = i;
    *(int32_t *) io.at("last_page_len")->vir = page > 0 ? PG : 0;
    int32_t * cl                             = (int32_t *) io.at("cache_location")->vir;
    cl[0]                                    = page;
    cl[1]                                    = 0;
    *(int32_t *) io.at("valid_tokens")->vir  = rows;

    io.at("x")->flush(io.at("x")->vir, (size_t) cur_wp * H * sizeof(uint16_t));
    io.at("position_ids")->flush(io.at("position_ids")->vir, (size_t) cur_wp * sizeof(int32_t));
    for (const char * n : { "indptr", "indices", "last_page_len", "cache_location", "valid_tokens" }) {
        io.at(n)->flush();
    }

    const int first = std::max(0, std::min(rows, (int) (batch_cell0 - cell)));
    const int want  = rows - first;
    GGML_ASSERT(want > 0 && want <= rows);
    const int   take = std::min(head_rows_n, want);
    const int   hr0  = rows - take;
    int32_t * hrb = (int32_t *) io.at("head_rows")->vir;
    for (int r = 0; r < head_rows_n; ++r) hrb[r] = r < take ? hr0 + r : hr0;
    io.at("head_rows")->flush();

    axera_cmm & hr_cmm = io.at("head_run");
    axera_cmm & l0_cmm = io.at("layer0_run");
    for (int ci = 0; ci < (int) cur_pre.size(); ++ci) {
        *(int32_t *) l0_cmm->vir = ci == 0 ? 1 : 0;
        l0_cmm->flush();
        *(int32_t *) hr_cmm->vir = (need_head && ci + 1 == (int) cur_pre.size()) ? 1 : 0;
        hr_cmm->flush();
        cur_pre[ci].k->run(cur_pre[ci].in, cur_pre[ci].out, ktag);
    }

    dec_controls_dirty = true;
    dec_argmax_ready   = false;
    head_first = (int) (cell + hr0 - batch_cell0);
    head_n     = take;
    small_head = false;
    axera_cmm & hl = io.at("head_logits");
    hl->invalidate(hl->vir, (size_t) head_rows_n * VOCAB * sizeof(float));
}

void unlimited_svg_llm::run_decode_row(int64_t cell, const uint16_t * x, const int32_t * p4, bool need_full_logits) {
    auto put = [&](const char * n, const void * v, size_t bytes) {
        axera_cmm & c = io.at(n);
        memcpy(c->vir, v, bytes);
        c->flush(c->vir, bytes);
    };
    put("x", x, H * sizeof(uint16_t));
    const int32_t p = p4[0];
    put("position_ids", &p, sizeof(p));

    const int     page       = (int) (cell / PG);
    const int     off        = (int) (cell % PG);
    const int     hist_pages = cell == 0 ? 1 : (int) ((cell + PG - 1) / PG);
    const int32_t ind[2]     = { 0, hist_pages };
    const int32_t hist_last  = cell == 0 ? 0 : (int32_t) (cell - (int64_t) (hist_pages - 1) * PG);
    const int32_t loc[2]     = { page, off };
    put("indptr", ind, sizeof(ind));
    put("last_page_len", &hist_last, sizeof(hist_last));
    put("cache_location", loc, sizeof(loc));

    if (dec_controls_dirty) {
        const int32_t zero = 0, one = 1;
        put("head_rows", &zero, sizeof(zero));
        put("head_run", &one, sizeof(one));
        if (io.count("layer0_run")) {
            put("layer0_run", &one, sizeof(one));
        }
        dec_controls_dirty = false;
    }

    GGML_ASSERT(dec.size() == 1);
    dec[0].k->run(dec[0].in, dec[0].out, "decode");
    const bool want_am = !need_full_logits && axera::argmax_wanted() && io.count("head_ids") && io.count("head_vmax");
    if (want_am) {
        io.at("head_ids")->invalidate(io.at("head_ids")->vir, sizeof(int32_t));
        io.at("head_vmax")->invalidate(io.at("head_vmax")->vir, sizeof(float));
        const int32_t aid = *(const int32_t *) io.at("head_ids")->vir;
        const float   av  = *(const float *) io.at("head_vmax")->vir;
        // Detect if decode1 kernel has inline OCM argmax enabled (nonzero vmax or valid nonzero id)
        if (aid >= 0 && aid < VOCAB && (av != 0.0f || aid != 0)) {
            dec_argmax_ready = true;
        } else {
            dec_argmax_ready = false;
            io.at("head_logits")->invalidate(io.at("head_logits")->vir, VOCAB * sizeof(float));
        }
    } else {
        dec_argmax_ready = false;
        io.at("head_logits")->invalidate(io.at("head_logits")->vir, VOCAB * sizeof(float));
    }
    head_first = 0;
    head_n     = 1;
    small_head = false;
}

bool unlimited_svg_llm::seq_run_pages(int64_t c0, int n, const uint16_t * x, const int32_t * p4, int batch0,
                                      seq_snap * snap) {
    const uint16_t * xr = x;
    if (!xr) {
        GGML_ASSERT(batch0 == 0);
        xbuf.resize((size_t) n * H);
        seq_rows(0, n, xbuf.data());
        xr = xbuf.data();
    }
    if (snap) snap->deferred = false;
    if (n < SMALL_BATCH) {
        const int b0 = std::max(0, std::min(n, batch0));
        const int T  = n - b0;
        GGML_ASSERT(T > 0);
        small_logits.resize((size_t) T * VOCAB);
        for (int i = 0; i < n; ++i) {
            run_decode_row(c0 + i, xr + (size_t) i * H, p4 + (size_t) i * 4, /*need_full_logits=*/true);
            if (i >= b0) {
                memcpy(small_logits.data() + (size_t) (i - b0) * VOCAB, io.at("head_logits")->vir,
                       (size_t) VOCAB * sizeof(float));
            }
        }
        head_first = 0;
        head_n     = T;
        small_head = true;
        return true;
    }
    for (int off = 0; off < n; off += wp) {
        const int rows = std::min(wp, n - off);
        const int tile_rows = (rows <= 64 && !pre64.empty()) ? 64 : (rows <= PG && !pre256.empty()) ? PG : wp;
        run_prefill_page(c0 + off, rows, xr + (size_t) off * H, p4 + (size_t) off * 4, c0 + batch0, off + wp >= n, tile_rows);
    }
    return true;
}

bool unlimited_svg_llm::seq_run_decode(int64_t c, const uint16_t * x, const int32_t * p4, int batch_row) {
    GGML_ASSERT(batch_row == 0);
    run_decode_row(c, x, p4);
    return true;
}

void unlimited_svg_llm::run_verify8_chunk(int64_t cell, int n, const uint16_t * x, const int32_t * p4) {
    constexpr int VR = 8;
    GGML_ASSERT(cell > 0 && n >= 1 && n <= VR && (cell % PG) + n <= PG);
    uint16_t * xb = (uint16_t *) io.at("x")->vir;
    int32_t *  pos = (int32_t *) io.at("position_ids")->vir;
    for (int r = 0; r < VR; ++r) {
        const int s = r < n ? r : (n - 1);
        memcpy(xb + (size_t) r * H, x + (size_t) s * H, (size_t) H * sizeof(uint16_t));
        pos[r] = p4[(size_t) s * 4];
    }
    io.at("x")->flush(io.at("x")->vir, (size_t) VR * H * sizeof(uint16_t));
    io.at("position_ids")->flush(io.at("position_ids")->vir, (size_t) VR * sizeof(int32_t));

    const int     page       = (int) (cell / PG);
    const int     off        = (int) (cell % PG);
    const int     hist_pages = (int) ((cell + PG - 1) / PG);
    const int32_t hist_last  = (int32_t) (cell - (int64_t) (hist_pages - 1) * PG);
    const int32_t ind[2]     = { 0, hist_pages };
    const int32_t loc[2]     = { page, off };
    axera_cmm &   idx        = io.at("indices");
    GGML_ASSERT((size_t) (hist_pages + 1) * sizeof(int32_t) <= idx->size);
    int32_t * ix = (int32_t *) idx->vir;
    for (int i = 0; i <= hist_pages; ++i) ix[i] = i;
    idx->flush(idx->vir, (size_t) (hist_pages + 1) * sizeof(int32_t));

    auto put = [&](const char * nm, const void * v, size_t bytes) {
        axera_cmm & cmm = io.at(nm);
        memcpy(cmm->vir, v, bytes);
        cmm->flush(cmm->vir, bytes);
    };
    put("indptr", ind, sizeof(ind));
    put("last_page_len", &hist_last, sizeof(hist_last));
    put("cache_location", loc, sizeof(loc));
    const int32_t vt = n, one = 1;
    put("valid_tokens", &vt, sizeof(vt));
    int32_t hrb[VR];
    for (int r = 0; r < VR; ++r) hrb[r] = r < n ? r : (n - 1);
    put("head_rows", hrb, sizeof(hrb));
    put("head_run", &one, sizeof(one));
    if (io.count("layer0_run")) {
        put("layer0_run", &one, sizeof(one));
    }

    dec_controls_dirty = true;
    dec_argmax_ready = false;
    GGML_ASSERT(ver8.size() == 1);
    ver8[0].k->run(ver8[0].in, ver8[0].out, "verify8");
    axera_cmm & hl = io.at("head_logits");
    hl->invalidate(hl->vir, (size_t) n * VOCAB * sizeof(float));
}

bool unlimited_svg_llm::seq_run_verify(int64_t c, int n, const uint16_t * x, const int32_t * p4, int batch_row0) {
    GGML_ASSERT(n >= 1 && n <= 8 && !ver8.empty());
    if (batch_row0 == 0) {
        small_logits.clear();
        head_first = 0;
        head_n     = 0;
        small_head = false;
    } else if (!small_head && head_n > 0) {
        small_logits.assign((const float *) io.at("head_logits")->vir,
                            (const float *) io.at("head_logits")->vir + (size_t) head_n * VOCAB);
        small_head = true;
    }
    const bool fits_page = ((c % PG) + n <= PG);
    if (fits_page) {
        run_verify8_chunk(c, n, x, p4);
        if (batch_row0 == 0 && !small_head) {
            // Fast zero-copy path for single-chunk verify (T <= 8, 97%+ of steps!)
            head_first = 0;
            head_n     = n;
            small_head = false;
            return true;
        }
        const size_t prev = small_logits.size();
        small_logits.resize(prev + (size_t) n * VOCAB);
        memcpy(small_logits.data() + prev, io.at("head_logits")->vir, (size_t) n * VOCAB * sizeof(float));
        head_n += n;
        small_head = true;
        return true;
    }
    // Page-boundary crossing (only ~2.7% of verify calls): replay cleanly row-by-row via decode1
    if (!small_head && head_n > 0) {
        small_logits.assign((const float *) io.at("head_logits")->vir,
                            (const float *) io.at("head_logits")->vir + (size_t) head_n * VOCAB);
        small_head = true;
    }
    const size_t prev = small_logits.size();
    small_logits.resize(prev + (size_t) n * VOCAB);
    for (int i = 0; i < n; ++i) {
        run_decode_row(c + i, x + (size_t) i * H, p4 + (size_t) i * 4, /*need_full_logits=*/true);
        memcpy(small_logits.data() + prev + (size_t) i * VOCAB, io.at("head_logits")->vir,
               (size_t) VOCAB * sizeof(float));
    }
    head_n += n;
    small_head = true;
    return true;
}

void unlimited_svg_llm::seq_rows(int batch_row0, int n, uint16_t * dst) {
    if (n <= 0) return;
    if (batch_rows) {
        memcpy(dst, batch_rows + (size_t) batch_row0 * H, (size_t) n * H * sizeof(uint16_t));
    } else {
        memset(dst, 0, (size_t) n * H * sizeof(uint16_t));
    }
}

void unlimited_svg_llm::publish_logits(ggml_cgraph * g, ggml_tensor * logits, int T) {
    GGML_ASSERT(logits && logits->type == GGML_TYPE_F32 && logits->ne[0] == VOCAB);
    const int n_out = (int) logits->ne[1];
    if (n_out == 0) {
        return;
    }
    if (n_out > head_n) {
        GGML_ABORT("%s: %d requested logits rows but the page head computed %d (keep -ub <= %d)\n", tag.c_str(), n_out,
                   head_n, head_rows_n);
    }
    ggml_tensor * out_ids = nullptr;
    if (n_out < T) {
        out_ids = names.find("out_ids");
        if (!out_ids || out_ids->type != GGML_TYPE_I32 || out_ids->ne[0] != n_out) {
            out_ids = nullptr;
            for (int i = 0; i < g->n_nodes; ++i) {
                ggml_tensor * n = g->nodes[i];
                if (n->op == GGML_OP_GET_ROWS && n->src[1] && n->src[1]->type == GGML_TYPE_I32 &&
                    n->src[1]->ne[0] == n_out && n->src[0]->ne[1] == T) {
                    out_ids = n->src[1];
                }
            }
        }
    }
    if (n_out < T && !out_ids) {
        GGML_ABORT("%s: %d of %d output rows without row indices\n", tag.c_str(), n_out, T);
    }
    auto *        dctx     = ggml_backend_buffer_is_axera(logits->buffer)
                                 ? (ggml_backend_axera_buffer_context *) logits->buffer->context
                                 : nullptr;
    if (n_out == 1 && !small_head && dec_argmax_ready && axera::argmax_wanted()) {
        const int32_t id  = *(const int32_t *) io.at("head_ids")->vir;
        const float   val = *(const float *) io.at("head_vmax")->vir;
        if (id >= 0 && id < VOCAB && axera::argmax_publish(&id, &val, 1, logits->data, (size_t) logits->nb[1])) {
            float * o = (float *) logits->data;
            o[id]     = val;
            if (dctx) {
                const uintptr_t base = (uintptr_t) dctx->vir;
                const uintptr_t end  = base + dctx->size;
                const uintptr_t cell = (uintptr_t) (o + id);
                const uintptr_t line = std::max(base, cell & ~(uintptr_t) 63);
                const size_t    fl   = std::min<size_t>(64, end - line);
                dctx->flush((void *) line, fl);
                dctx->clean_p     = o;
                dctx->clean_n     = VOCAB * sizeof(float);
                dctx->clean_epoch = axera_graph_epoch;
            }
            output_head::after(g, names);
            return;
        }
        // Fallback if token was suppressed: invalidate full logits now
        io.at("head_logits")->invalidate(io.at("head_logits")->vir, VOCAB * sizeof(float));
    }
    const float * head_src = small_head ? small_logits.data() : (const float *) io.at("head_logits")->vir;
    for (int r = 0; r < n_out; ++r) {
        const int row = out_ids ? ((const int32_t *) out_ids->data)[r] : r;
        if (row < head_first || row >= head_first + head_n) {
            GGML_ABORT("%s: output row %d outside the head's %d..%d\n", tag.c_str(), row, head_first,
                       head_first + head_n - 1);
        }
        float * o = (float *) ((char *) logits->data + (size_t) r * logits->nb[1]);
        memcpy(o, head_src + (size_t) (row - head_first) * VOCAB, VOCAB * sizeof(float));
        if (dctx) {
            dctx->flush(o, VOCAB * sizeof(float));
            dctx->clean_p     = o;
            dctx->clean_n     = VOCAB * sizeof(float);
            dctx->clean_epoch = axera_graph_epoch;
        }
    }
    output_head::after(g, names);
}

ggml_status unlimited_svg_llm::compute(ggml_cgraph * g) {
    const auto &  t       = names.of(g);
    ggml_tensor * norm0   = names.find("attn_norm-0");
    ggml_tensor * logits  = names.find("result_output");
    ggml_tensor * inp_pos = names.find("inp_pos");
    if (!norm0 || !logits || !inp_pos) {
        GGML_LOG_ERROR("%s: a graph of %d nodes that is not the whole model (-ngl 99)\n", tag.c_str(), g->n_nodes);
        return GGML_STATUS_FAILED;
    }
    ggml_tensor *       x0 = llm_input(g, norm0, false);
    const int           T  = (int) x0->ne[1];
    const ggml_tensor * w0 = t.at("blk.0.attn_norm.weight");
    if (bound != w0->data) {
        L = llm_layers(t);
        GGML_ASSERT(L == LAYERS && x0->ne[0] == H);
        init(t, llm_rope_node(g), inp_pos);
        bound = w0->data;
    }
    GGML_ASSERT(x0->ne[0] == H && x0->nb[1] >= (size_t) H * sizeof(float));
    const ggml_tensor * k_idxs = names.find("attn_inp_k_idxs");
    const ggml_tensor * kqm    = names.find("attn_inp_kq_mask");
    GGML_ASSERT(k_idxs && k_idxs->type == GGML_TYPE_I64 && k_idxs->ne[0] == T && kqm);
    const kv_view kv(k_idxs, kqm, cells, PG);
    if (!llm_one_sequence(kv, T, "unlimited_svg")) {
        return GGML_STATUS_FAILED;
    }
    llm_positions(inp_pos, T, pbuf);
    xbuf.resize((size_t) T * H);
    if (T == 1) {
        ggml_fp32_to_bf16_row((const float *) x0->data, (ggml_bf16_t *) xbuf.data(), H);
    } else {
        axera_host_pool().run(T, [&](int64_t r) {
            ggml_fp32_to_bf16_row((const float *) ((const char *) x0->data + (size_t) r * x0->nb[1]),
                                  (ggml_bf16_t *) xbuf.data() + (size_t) r * H, H);
        });
    }
    batch_rows             = (const ggml_bf16_t *) xbuf.data();
    last_seq_status        = 0;
    const int64_t    c0    = kv.cell_of(0);
    const seq_status sst   = seq->feed(c0, T, xbuf.data(), pbuf.data());
    if (sst != SEQ_OK) {
        last_seq_status = (int) llm_seq_log(sst, c0, *seq, "unlimited_svg");
        return GGML_STATUS_FAILED;
    }
    publish_logits(g, logits, T);
    return GGML_STATUS_SUCCESS;
}

kv_state_format unlimited_svg_llm::state_format() const {
    kv_state_format f;
    f.magic   = "USVG1";
    f.version = 1;
    f.page_b  = kv_page_b;
    f.pages   = kv_pages;
    f.pg      = PG;
    f.cells   = cells;
    return f;
}

cmm_kv_pools unlimited_svg_llm::state_pools() const {
    cmm_kv_pools p;
    for (const auto & [c, off] : kv_layer) {
        p.p.push_back({ c, off });
    }
    return p;
}

size_t unlimited_svg_llm::state_size(uint32_t flags) const {
    return !inited ? 0 : kv_state_size(state_format(), state_pools(), *seq, flags & state_flags_partial_only);
}

size_t unlimited_svg_llm::state_write(void * dst, size_t size, uint32_t flags) {
    axera_timer  tw("state write");
    cmm_kv_pools p = state_pools();
    return !inited ? 0 : kv_state_write(state_format(), p, *seq, dst, size, flags & state_flags_partial_only);
}

size_t unlimited_svg_llm::state_read(const void * src, size_t size, uint32_t flags) {
    axera_timer  tr("state read");
    cmm_kv_pools p = state_pools();
    return !inited ? 0 : kv_state_read(state_format(), p, *seq, src, size, flags & state_flags_partial_only);
}

}  // namespace

std::shared_ptr<model> make_unlimited_svg(const manifest & m) {
    return std::make_shared<unlimited_svg_llm>(m);
}

}  // namespace axera
