// Axera NPU backend: Unlimited-SVG DeepEncoder (SAM ViT-B + CLIP-L-14 + Linear Projector) on AX8860 (4 cores).
//
// Runs 2048x2048 global view (128x128 SAM grid -> 32x32=1024 tokens -> 1057 output tokens with 32 newlines + 1 sep)
// almost 100% on the AX8860 4-core NPU using 10 weightless BF16 AXDSL kernels:
//   - vit.sam_patch      (PatchEmbed 16x16 + bicubic pos_128)
//   - vit.sam_win_pack   (on-NPU 128x128 -> 100x16x16 window pack, zero CPU copy)
//   - vit.sam_win        (8 window blocks: 5 calls x 20 windows, post-LN1 pad_zero + decomposed rel_pos + GELU)
//   - vit.sam_win_unpack (on-NPU 100x16x16 -> 128x128 window unpack, zero CPU copy)
//   - vit.sam_glb_pre    (4 global blocks: LN1 + QKV, 4 calls of 4096 rows)
//   - vit.sam_glb_attn   (4 global blocks: 128x128 tiled online softmax with decomposed rel_pos, zero 12.8GB mask)
//   - vit.sam_glb_post   (4 global blocks: OutProj + LN2 + GELU MLP, 4 calls of 4096 rows)
//   - vit.sam_neck       (fused neck.0 1x1 + LN + neck.2 3x3 + LN + net_2 3x3 s2 + net_3 3x3 s2 -> 32x32x1024)
//   - vit.clip_layer     (24 CLIP-L blocks: N=1152 padded tokens with key mask, QuickGELU, LN eps=1e-5)
//   - vit.clip_proj      (2048 -> 1280 multimodal linear projector)

#include "../model.h"
#include "../../ops/ops.h"
#include "ggml-axera.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace axera {
namespace {

constexpr int SAM_LAYERS    = 12;
constexpr int SAM_H         = 768;
constexpr int SAM_HD        = 64;
constexpr int SAM_WP        = 16;
constexpr int SAM_WTOK      = SAM_WP * SAM_WP;  // 256
constexpr int SAM_WIN_N     = 20;
constexpr int SAM_WIN_ALL   = 100;
constexpr int SAM_GLB_CHUNK = 4096;
constexpr int SAM_GH        = 128;
constexpr int SAM_GW        = 128;
constexpr int SAM_NTOK      = SAM_GH * SAM_GW;  // 16384

constexpr int CLIP_LAYERS = 24;
constexpr int CLIP_H      = 1024;
constexpr int CLIP_N      = 1152;
constexpr int CLIP_BC     = 128;
constexpr int CLIP_QB     = 128;
constexpr int PROJ_OUT    = 1280;

static bool is_sam_global(int l) {
    return l == 2 || l == 5 || l == 8 || l == 11;
}

static void to_bf16(const ggml_tensor * w, ggml_bf16_t * dst) {
    const int64_t ne = ggml_nelements(w);
    if (w->type == GGML_TYPE_BF16) {
        memcpy(dst, w->data, (size_t) ne * sizeof(ggml_bf16_t));
    } else if (w->type == GGML_TYPE_F32) {
        ggml_fp32_to_bf16_row((const float *) w->data, dst, ne);
    } else {
        std::vector<float> f((size_t) ne);
        ggml_get_type_traits(w->type)->to_float(w->data, f.data(), ne);
        ggml_fp32_to_bf16_row(f.data(), dst, ne);
    }
    axera_drop_mapped(w);
}

static std::vector<float> to_f32_vec(const ggml_tensor * w) {
    const int64_t      ne = ggml_nelements(w);
    std::vector<float> v((size_t) ne);
    if (w->type == GGML_TYPE_F32) {
        memcpy(v.data(), w->data, (size_t) ne * sizeof(float));
    } else if (w->type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) w->data, v.data(), ne);
    } else {
        ggml_get_type_traits(w->type)->to_float(w->data, v.data(), ne);
    }
    axera_drop_mapped(w);
    return v;
}

static float cubic_w(float x) {
    const float a  = -0.75f;
    const float ax = std::fabs(x);
    if (ax <= 1.0f) {
        return ((a + 2.0f) * ax - (a + 3.0f)) * ax * ax + 1.0f;
    }
    if (ax < 2.0f) {
        return ((a * ax - 5.0f * a) * ax + 8.0f * a) * ax - 4.0f * a;
    }
    return 0.0f;
}

static std::vector<float> bicubic_2d(const float * src, int sh, int sw, int th, int tw, int C) {
    if (sh == th && sw == tw) {
        return std::vector<float>(src, src + (size_t) sh * sw * C);
    }
    std::vector<float> dst((size_t) th * tw * C, 0.0f);
    const float        scale_y = (float) sh / (float) th;
    const float        scale_x = (float) sw / (float) tw;
    axera_host_pool().run(th, [&](int64_t oy) {
        const float fy = ((float) oy + 0.5f) * scale_y - 0.5f;
        const int   iy = (int) std::floor(fy);
        float       wy[4];
        int         sy[4];
        for (int k = 0; k < 4; ++k) {
            wy[k] = cubic_w(fy - (float) (iy - 1 + k));
            sy[k] = std::max(0, std::min(sh - 1, iy - 1 + k));
        }
        for (int ox = 0; ox < tw; ++ox) {
            const float fx = ((float) ox + 0.5f) * scale_x - 0.5f;
            const int   ix = (int) std::floor(fx);
            float       wx[4];
            int         sx[4];
            for (int k = 0; k < 4; ++k) {
                wx[k] = cubic_w(fx - (float) (ix - 1 + k));
                sx[k] = std::max(0, std::min(sw - 1, ix - 1 + k));
            }
            float * out_p = dst.data() + ((size_t) oy * tw + ox) * C;
            for (int ky = 0; ky < 4; ++ky) {
                for (int kx = 0; kx < 4; ++kx) {
                    const float   w     = wy[ky] * wx[kx];
                    const float * src_p = src + ((size_t) sy[ky] * sw + sx[kx]) * C;
                    for (int c = 0; c < C; ++c) {
                        out_p[c] += w * src_p[c];
                    }
                }
            }
        }
    });
    return dst;
}

static std::vector<float> linear_1d(const float * src, int l_src, int l_dst, int D) {
    if (l_src == l_dst) {
        return std::vector<float>(src, src + (size_t) l_src * D);
    }
    std::vector<float> dst((size_t) l_dst * D);
    const float        scale = (float) l_src / (float) l_dst;
    for (int o = 0; o < l_dst; ++o) {
        float f  = std::max(0.0f, std::min((float) (l_src - 1), ((float) o + 0.5f) * scale - 0.5f));
        int   i0 = (int) std::floor(f);
        int   i1 = std::min(l_src - 1, i0 + 1);
        float t  = f - (float) i0;
        for (int d = 0; d < D; ++d) {
            dst[(size_t) o * D + d] = (1.0f - t) * src[(size_t) i0 * D + d] + t * src[(size_t) i1 * D + d];
        }
    }
    return dst;
}

static void layernorm_rows(float * x, int rows, int C, const float * w, const float * b, float eps) {
    axera_host_pool().run(rows, [&](int64_t r) {
        float * p = x + (size_t) r * C;
        double  m = 0.0;
        for (int c = 0; c < C; ++c) m += p[c];
        m /= (double) C;
        double v = 0.0;
        for (int c = 0; c < C; ++c) {
            double d = p[c] - m;
            v += d * d;
        }
        const float inv = (float) (1.0 / std::sqrt(v / (double) C + (double) eps));
        for (int c = 0; c < C; ++c) {
            p[c] = ((float) (p[c] - m)) * inv * w[c] + b[c];
        }
    });
}

struct sam_layer_w {
    axera_cmm ln1_w, ln1_b, w_qkv, b_qkv, rh, rw, w_o, b_o, ln2_w, ln2_b, w_fc1, b_fc1, w_fc2, b_fc2;
};

struct clip_layer_w {
    axera_cmm ln1_w, ln1_b, w_qkv, b_qkv, w_o, b_o, ln2_w, ln2_b, w_fc1, b_fc1, w_fc2, b_fc2;
};

class unlimited_svg_vit final : public model {
  public:
    explicit unlimited_svg_vit(const manifest & m)
        : man(m),
          k_sam_patch(m.get("vit.sam_patch")),
          k_sam_wpack(m.get("vit.sam_win_pack")),
          k_sam_win(m.get("vit.sam_win")),
          k_sam_wunpack(m.get("vit.sam_win_unpack")),
          k_sam_pre(m.get("vit.sam_glb_pre")),
          k_sam_attn(m.get("vit.sam_glb_attn")),
          k_sam_post(m.get("vit.sam_glb_post")),
          k_sam_neck(m.get("vit.sam_neck")),
          k_clip(m.get("vit.clip_layer")),
          k_clip_proj(m.get("vit.clip_proj")) {}

    ggml_status compute(ggml_cgraph * g) override;
    void        prewarm(ggml_cgraph * g) override;

  private:
    const manifest & man;
    const kernel &   k_sam_patch;
    const kernel &   k_sam_wpack;
    const kernel &   k_sam_win;
    const kernel &   k_sam_wunpack;
    const kernel &   k_sam_pre;
    const kernel &   k_sam_attn;
    const kernel &   k_sam_post;
    const kernel &   k_sam_neck;
    const kernel &   k_clip;
    const kernel &   k_clip_proj;

    graph_names  names;
    const void * bound = nullptr;

    // Tiny host-side vectors (CLIP input prep & final tag weaving only)
    std::vector<float> clip_cls, clip_pos_1025, clip_pre_ln_w, clip_pre_ln_b;
    std::vector<float> img_nl, view_sep;

    // NPU CMM weights (PatchEmbed, SAM 12 layers, SAM Neck+Downsample, CLIP 24 layers, Projector)
    axera_cmm                 sam_patch_w, sam_patch_b, sam_pos_128;
    axera_cmm                 neck0_w, neck1_w, neck1_b, neck2_w, neck3_w, neck3_b, net2_w, net3_w;
    axera_cmm                 proj_w_clip, proj_w_sam, proj_b;
    std::vector<sam_layer_w>  sam_w;
    std::vector<clip_layer_w> clip_w;

    // Static NPU masks
    axera_cmm sam_wmask;     // [1, 256] BF16
    axera_cmm sam_pzero[5];  // 5 batches x [20, 256, 1] BF16
    axera_cmm clip_nblk;     // [1] I32 = 9
    axera_cmm clip_kmask;    // [9, 128, 128] BF16

    // Reusable NPU activation scratch CMM buffers
    axera_cmm sw_in, sw_out;                           // [100, 256, 768] BF16
    axera_cmm sg_x, sg_q, sg_k, sg_v, sg_ao, sg_out;   // [16384, 768] BF16 (sg_q/k/v reused by patch & neck!)
    axera_cmm sam_out_cmm, proj_out_cmm;               // [1024, 1024] & [1024, 1280] BF16
    axera_cmm cl_x, cl_out, cl_q, cl_k, cl_v, cl_a;    // [1152, 1024] BF16

    void load_weights(const std::map<std::string, ggml_tensor *> & t);
    static void run_named(const kernel & k, const std::map<std::string, const axera_cmm *> & in_map,
                          const std::map<std::string, const axera_cmm *> & out_map, const char * tag,
                          const std::map<std::string, size_t> & offsets = {});
};

void unlimited_svg_vit::run_named(const kernel & k, const std::map<std::string, const axera_cmm *> & in_map,
                                  const std::map<std::string, const axera_cmm *> & out_map, const char * tag,
                                  const std::map<std::string, size_t> & offsets) {
    std::vector<AX_ENGINE_IO_BUFFER_T> ins(k.desc->in.size()), outs(k.desc->out.size());
    for (size_t i = 0; i < k.desc->in.size(); ++i) {
        const io_desc & d  = k.desc->in[i];
        auto            it = in_map.find(d.name);
        if (it == in_map.end()) {
            GGML_ABORT("axera unlimited_svg_vit: %s missing input %s\n", tag, d.name.c_str());
        }
        auto              oit = offsets.find(d.name);
        size_t            off = oit != offsets.end() ? oit->second : 0;
        const axera_cmm & c   = *it->second;
        ins[i]                = axera_io(c.get(), (char *) c->vir + off, d.bytes);
    }
    for (size_t i = 0; i < k.desc->out.size(); ++i) {
        const io_desc & d  = k.desc->out[i];
        auto            it = out_map.find(d.name);
        if (it == out_map.end()) {
            GGML_ABORT("axera unlimited_svg_vit: %s missing output %s\n", tag, d.name.c_str());
        }
        auto              oit = offsets.find(d.name);
        size_t            off = oit != offsets.end() ? oit->second : 0;
        const axera_cmm & c   = *it->second;
        outs[i]               = axera_io(c.get(), (char *) c->vir + off, d.bytes);
    }
    k.run(ins, outs, tag);
}

void unlimited_svg_vit::load_weights(const std::map<std::string, ggml_tensor *> & t) {
    axera_timer tm("unlimited_svg vit weights (load)");
    auto        need = [&](const std::string & n) -> const ggml_tensor * {
        auto it = t.find(n);
        if (it == t.end()) {
            GGML_ABORT("axera unlimited_svg_vit: missing tensor %s\n", n.c_str());
        }
        return it->second;
    };
    auto make_bf16_cmm = [&](const ggml_tensor * w) -> axera_cmm {
        axera_cmm c = axera_cmm_alloc((size_t) ggml_nelements(w) * sizeof(ggml_bf16_t));
        to_bf16(w, (ggml_bf16_t *) c->vir);
        c->flush();
        return c;
    };
    auto make_bf16_vec_cmm = [&](const std::vector<float> & v) -> axera_cmm {
        axera_cmm c = axera_cmm_alloc(v.size() * sizeof(ggml_bf16_t));
        ggml_fp32_to_bf16_row(v.data(), (ggml_bf16_t *) c->vir, (int64_t) v.size());
        c->flush();
        return c;
    };

    // SAM PatchEmbed + bicubic pos_128 -> CMM BF16
    sam_patch_w = make_bf16_cmm(need("v.sam.patch_embd.weight"));
    sam_patch_b = make_bf16_cmm(need("v.sam.patch_embd.bias"));
    {
        auto raw_pos = to_f32_vec(need("v.sam.pos_embd.weight"));  // [64, 64, 768]
        auto pos128  = bicubic_2d(raw_pos.data(), 64, 64, SAM_GH, SAM_GW, SAM_H);
        sam_pos_128  = make_bf16_vec_cmm(pos128);
    }

    // SAM Neck + Downsample -> CMM BF16 (direct layout match for NDHWC convs!)
    neck0_w = make_bf16_cmm(need("v.sam.neck.0.weight"));
    neck1_w = make_bf16_cmm(need("v.sam.neck.1.weight"));
    neck1_b = make_bf16_cmm(need("v.sam.neck.1.bias"));
    neck2_w = make_bf16_cmm(need("v.sam.neck.2.weight"));
    neck3_w = make_bf16_cmm(need("v.sam.neck.3.weight"));
    neck3_b = make_bf16_cmm(need("v.sam.neck.3.bias"));
    net2_w  = make_bf16_cmm(need("v.sam.net_2.weight"));
    net3_w  = make_bf16_cmm(need("v.sam.net_3.weight"));

    // CLIP input prep + Projector -> CMM BF16 (split [1280, 2048] into w_clip [1280, 1024] + w_sam [1280, 1024])
    clip_cls = to_f32_vec(need("v.class_embd"));
    {
        auto raw_cpos = to_f32_vec(need("v.position_embd.weight"));
        auto interp   = bicubic_2d(raw_cpos.data() + CLIP_H, 16, 16, 32, 32, CLIP_H);
        clip_pos_1025.resize((size_t) 1025 * CLIP_H);
        memcpy(clip_pos_1025.data(), raw_cpos.data(), (size_t) CLIP_H * sizeof(float));
        memcpy(clip_pos_1025.data() + CLIP_H, interp.data(), (size_t) 1024 * CLIP_H * sizeof(float));
    }
    clip_pre_ln_w = to_f32_vec(need("v.pre_ln.weight"));
    clip_pre_ln_b = to_f32_vec(need("v.pre_ln.bias"));
    {
        auto pw = to_f32_vec(need("mm.model.fc.weight"));  // [1280, 2048]
        std::vector<float> wc((size_t) PROJ_OUT * 1024), ws((size_t) PROJ_OUT * 1024);
        for (int o = 0; o < PROJ_OUT; ++o) {
            memcpy(wc.data() + (size_t) o * 1024, pw.data() + (size_t) o * 2048, 1024 * sizeof(float));
            memcpy(ws.data() + (size_t) o * 1024, pw.data() + (size_t) o * 2048 + 1024, 1024 * sizeof(float));
        }
        proj_w_clip = make_bf16_vec_cmm(wc);
        proj_w_sam  = make_bf16_vec_cmm(ws);
    }
    proj_b   = make_bf16_cmm(need("mm.model.fc.bias"));
    img_nl = to_f32_vec(need("v.image_newline"));
    if (auto it = t.find("v.view_seperator"); it != t.end()) {
        view_sep = to_f32_vec(it->second);
    }

    // SAM 12 layers -> CMM BF16
    sam_w.resize(SAM_LAYERS);
    for (int l = 0; l < SAM_LAYERS; ++l) {
        const std::string p = "v.sam.blk." + std::to_string(l) + ".";
        sam_layer_w &     w = sam_w[l];
        w.ln1_w             = make_bf16_cmm(need(p + "pre_ln.weight"));
        w.ln1_b             = make_bf16_cmm(need(p + "pre_ln.bias"));
        w.w_qkv             = make_bf16_cmm(need(p + "attn.qkv.weight"));
        w.b_qkv             = make_bf16_cmm(need(p + "attn.qkv.bias"));
        w.w_o               = make_bf16_cmm(need(p + "attn.out.weight"));
        w.b_o               = make_bf16_cmm(need(p + "attn.out.bias"));
        w.ln2_w             = make_bf16_cmm(need(p + "post_ln.weight"));
        w.ln2_b             = make_bf16_cmm(need(p + "post_ln.bias"));
        w.w_fc1             = make_bf16_cmm(need(p + "mlp.lin1.weight"));
        w.b_fc1             = make_bf16_cmm(need(p + "mlp.lin1.bias"));
        w.w_fc2             = make_bf16_cmm(need(p + "mlp.lin2.weight"));
        w.b_fc2             = make_bf16_cmm(need(p + "mlp.lin2.bias"));

        auto raw_h = to_f32_vec(need(p + "attn.pos_h.weight"));
        auto raw_w = to_f32_vec(need(p + "attn.pos_w.weight"));
        if (!is_sam_global(l)) {
            std::vector<float> rht((size_t) SAM_WP * SAM_WP * SAM_HD, 0.0f);
            std::vector<float> rwt((size_t) SAM_WP * SAM_WP * SAM_HD, 0.0f);
            for (int q = 0; q < 14; ++q) {
                for (int k = 0; k < 14; ++k) {
                    const int idx = q - k + 13;
                    memcpy(rht.data() + ((size_t) q * SAM_WP + k) * SAM_HD, raw_h.data() + (size_t) idx * SAM_HD,
                           SAM_HD * sizeof(float));
                    memcpy(rwt.data() + ((size_t) q * SAM_WP + k) * SAM_HD, raw_w.data() + (size_t) idx * SAM_HD,
                           SAM_HD * sizeof(float));
                }
            }
            w.rh = make_bf16_vec_cmm(rht);
            w.rw = make_bf16_vec_cmm(rwt);
        } else {
            const int          l_src = (int) (raw_h.size() / SAM_HD);
            auto               ih    = linear_1d(raw_h.data(), l_src, 2 * SAM_GH - 1, SAM_HD);
            auto               iw    = linear_1d(raw_w.data(), l_src, 2 * SAM_GW - 1, SAM_HD);
            std::vector<float> rht((size_t) SAM_GH * SAM_GH * SAM_HD);
            std::vector<float> rwt((size_t) SAM_GW * SAM_GW * SAM_HD);
            for (int q = 0; q < SAM_GH; ++q) {
                for (int k = 0; k < SAM_GH; ++k) {
                    const int idx = q - k + (SAM_GH - 1);
                    memcpy(rht.data() + ((size_t) q * SAM_GH + k) * SAM_HD, ih.data() + (size_t) idx * SAM_HD,
                           SAM_HD * sizeof(float));
                    memcpy(rwt.data() + ((size_t) q * SAM_GW + k) * SAM_HD, iw.data() + (size_t) idx * SAM_HD,
                           SAM_HD * sizeof(float));
                }
            }
            w.rh = make_bf16_vec_cmm(rht);
            w.rw = make_bf16_vec_cmm(rwt);
        }
    }

    // CLIP 24 layers -> CMM BF16
    clip_w.resize(CLIP_LAYERS);
    for (int l = 0; l < CLIP_LAYERS; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        clip_layer_w &    w = clip_w[l];
        w.ln1_w             = make_bf16_cmm(need(p + "ln1.weight"));
        w.ln1_b             = make_bf16_cmm(need(p + "ln1.bias"));
        w.w_qkv             = make_bf16_cmm(need(p + "attn_qkv.weight"));
        w.b_qkv             = make_bf16_cmm(need(p + "attn_qkv.bias"));
        w.w_o               = make_bf16_cmm(need(p + "attn_out.weight"));
        w.b_o               = make_bf16_cmm(need(p + "attn_out.bias"));
        w.ln2_w             = make_bf16_cmm(need(p + "ln2.weight"));
        w.ln2_b             = make_bf16_cmm(need(p + "ln2.bias"));
        w.w_fc1             = make_bf16_cmm(need(p + "ffn_up.weight"));
        w.b_fc1             = make_bf16_cmm(need(p + "ffn_up.bias"));
        w.w_fc2             = make_bf16_cmm(need(p + "ffn_down.weight"));
        w.b_fc2             = make_bf16_cmm(need(p + "ffn_down.bias"));
    }

    // Static masks
    {
        std::vector<float> wm(SAM_WTOK, -10000.0f);
        for (int r = 0; r < 14; ++r) {
            for (int c = 0; c < 14; ++c) wm[(size_t) r * SAM_WP + c] = 0.0f;
        }
        sam_wmask = make_bf16_vec_cmm(wm);

        for (int batch = 0; batch < 5; ++batch) {
            std::vector<float> pz((size_t) SAM_WIN_N * SAM_WTOK, 0.0f);
            for (int wi = 0; wi < SAM_WIN_N; ++wi) {
                const int widx = batch * SAM_WIN_N + wi;
                const int wy   = widx / 10;
                const int wx   = widx % 10;
                for (int r = 0; r < 14; ++r) {
                    const int gy = wy * 14 + r;
                    if (gy >= SAM_GH) break;
                    for (int c = 0; c < 14; ++c) {
                        const int gx = wx * 14 + c;
                        if (gx >= SAM_GW) break;
                        pz[(size_t) wi * SAM_WTOK + (size_t) r * SAM_WP + c] = 1.0f;
                    }
                }
            }
            sam_pzero[batch] = make_bf16_vec_cmm(pz);
        }
    }
    {
        clip_nblk = axera_cmm_alloc(sizeof(int32_t));
        *(int32_t *) clip_nblk->vir = CLIP_N / CLIP_BC;  // 9
        clip_nblk->flush();

        const int          nb = CLIP_N / CLIP_BC;
        std::vector<float> km((size_t) nb * CLIP_QB * CLIP_BC, 0.0f);
        for (int idx = 1025; idx < CLIP_N; ++idx) {
            const int b = idx / CLIP_BC;
            const int c = idx % CLIP_BC;
            for (int r = 0; r < CLIP_QB; ++r) {
                km[((size_t) b * CLIP_QB + r) * CLIP_BC + c] = -10000.0f;
            }
        }
        clip_kmask = make_bf16_vec_cmm(km);
    }

    // Scratch activation buffers (all 100 windows fit in sw_in/sw_out so SAM runs with ZERO CPU round-trips!)
    sw_in        = axera_cmm_alloc((size_t) SAM_WIN_ALL * SAM_WTOK * SAM_H * sizeof(ggml_bf16_t));
    sw_out       = axera_cmm_alloc((size_t) SAM_WIN_ALL * SAM_WTOK * SAM_H * sizeof(ggml_bf16_t));
    sg_x         = axera_cmm_alloc((size_t) SAM_NTOK * SAM_H * sizeof(ggml_bf16_t));
    sg_q         = axera_cmm_alloc((size_t) SAM_NTOK * SAM_H * sizeof(ggml_bf16_t));
    sg_k         = axera_cmm_alloc((size_t) SAM_NTOK * SAM_H * sizeof(ggml_bf16_t));
    sg_v         = axera_cmm_alloc((size_t) SAM_NTOK * SAM_H * sizeof(ggml_bf16_t));
    sg_ao        = axera_cmm_alloc((size_t) SAM_NTOK * SAM_H * sizeof(ggml_bf16_t));
    sg_out       = axera_cmm_alloc((size_t) SAM_NTOK * SAM_H * sizeof(ggml_bf16_t));
    sam_out_cmm  = axera_cmm_alloc((size_t) 1024 * CLIP_H * sizeof(ggml_bf16_t));
    proj_out_cmm = axera_cmm_alloc((size_t) 1024 * PROJ_OUT * sizeof(ggml_bf16_t));

    cl_x   = axera_cmm_alloc((size_t) CLIP_N * CLIP_H * sizeof(ggml_bf16_t));
    cl_out = axera_cmm_alloc((size_t) CLIP_N * CLIP_H * sizeof(ggml_bf16_t));
    cl_q   = axera_cmm_alloc((size_t) CLIP_N * CLIP_H * sizeof(ggml_bf16_t));
    cl_k   = axera_cmm_alloc((size_t) CLIP_N * CLIP_H * sizeof(ggml_bf16_t));
    cl_v   = axera_cmm_alloc((size_t) CLIP_N * CLIP_H * sizeof(ggml_bf16_t));
    cl_a   = axera_cmm_alloc((size_t) CLIP_N * CLIP_H * sizeof(ggml_bf16_t));

    axera_flush_file_pages();
}

void unlimited_svg_vit::prewarm(ggml_cgraph * g) {
    const auto &        t  = names.of(g);
    auto                it = t.find("v.sam.patch_embd.weight");
    if (it != t.end() && bound != it->second->data) {
        load_weights(t);
        bound = it->second->data;
    }
}

ggml_status unlimited_svg_vit::compute(ggml_cgraph * g) {
    axera_timer  tm("unlimited_svg vit compute");
    const auto & t = names.of(g);

    ggml_tensor * inp_raw = names.find("inp_raw");
    ggml_tensor * out_t   = names.find("dsocr_output");
    if (!out_t && g->n_nodes > 0) {
        out_t = g->nodes[g->n_nodes - 1];
    }
    GGML_ASSERT(inp_raw && out_t);

    const ggml_tensor * pw = t.at("v.sam.patch_embd.weight");
    if (bound != pw->data) {
        load_weights(t);
        bound = pw->data;
    }
    if (view_sep.empty()) {
        view_sep = to_f32_vec(t.at("v.view_seperator"));
    }

    const int W_img = (int) inp_raw->ne[0];
    const int H_img = (int) inp_raw->ne[1];
    GGML_ASSERT(inp_raw->type == GGML_TYPE_F32 && inp_raw->ne[2] == 3);
    if (W_img != 2048 || H_img != 2048) {
        if (out_t->data) {
            memset(out_t->data, 0, ggml_nbytes(out_t));
        }
        return GGML_STATUS_SUCCESS;
    }

    // 1. Pack 2048x2048 (zero-copy raw_u8 HWC fast path, or CHW FP32 fallback) -> [16384, 768] BF16 patches into sg_q
    {
        axera_timer   tp("vit: sam patch_embed (npu)");
        ggml_bf16_t * dst = (ggml_bf16_t *) sg_q->vir;
        int32_t       n_raw = 0;
        const ggml_axera_raw_frame * raw_frames = ggml_backend_axera_raw_frames(&n_raw);
        if (n_raw == 1 && raw_frames && raw_frames[0].data &&
            raw_frames[0].width == W_img && raw_frames[0].height == H_img) {
            // Precompute exact IEEE-754 LUT matching clip_image_f32::from_u8() + normalize(0.5, 0.5)
            static ggml_bf16_t u8_bf16_lut[256];
            static const bool  lut_ok = [&] {
                float f[256];
                for (int i = 0; i < 256; ++i) {
                    f[i] = ((float) i / 255.0f - 0.5f) / 0.5f;
                }
                ggml_fp32_to_bf16_row(f, u8_bf16_lut, 256);
                return true;
            }();
            (void) lut_ok;
            const uint8_t * rgb = raw_frames[0].data;
            const size_t    row_stride = (size_t) W_img * 3;
            axera_host_pool().run(SAM_GH, [&](int64_t ph) {
                for (int pw_i = 0; pw_i < SAM_GW; ++pw_i) {
                    ggml_bf16_t * out_p = dst + ((size_t) ph * SAM_GW + pw_i) * SAM_H;
                    ggml_bf16_t * p0 = out_p;
                    ggml_bf16_t * p1 = out_p + 256;
                    ggml_bf16_t * p2 = out_p + 512;
                    for (int dy = 0; dy < 16; ++dy) {
                        const uint8_t * s = rgb + (size_t) (ph * 16 + dy) * row_stride + (size_t) pw_i * 16 * 3;
                        const int off = dy * 16;
                        for (int dx = 0; dx < 16; ++dx) {
                            p0[off + dx] = u8_bf16_lut[s[dx * 3 + 0]];
                            p1[off + dx] = u8_bf16_lut[s[dx * 3 + 1]];
                            p2[off + dx] = u8_bf16_lut[s[dx * 3 + 2]];
                        }
                    }
                }
            });
        } else {
            const float * img = (const float *) inp_raw->data;
            const size_t  HW  = (size_t) H_img * W_img;
            axera_host_pool().run(SAM_GH, [&](int64_t ph) {
                float patch[768];
                for (int pw_i = 0; pw_i < SAM_GW; ++pw_i) {
                    for (int c = 0; c < 3; ++c) {
                        const float * plane = img + (size_t) c * HW;
                        for (int dy = 0; dy < 16; ++dy) {
                            const float * rowp = plane + (size_t) (ph * 16 + dy) * W_img + (size_t) pw_i * 16;
                            memcpy(patch + c * 256 + dy * 16, rowp, 16 * sizeof(float));
                        }
                    }
                    ggml_fp32_to_bf16_row(patch, dst + ((size_t) ph * SAM_GW + pw_i) * SAM_H, SAM_H);
                }
            });
        }
        sg_q->flush();
        run_named(k_sam_patch,
                  { { "patches", &sg_q }, { "w_patch", &sam_patch_w }, { "b_patch", &sam_patch_b },
                    { "pos_128", &sam_pos_128 } },
                  { { "out", &sg_x } }, "sam_patch");
    }

    // 2. SAM 12 Transformer Blocks 100% on AX8860 NPU (ZERO CPU copy, consecutive window reuse, 1-call head-major global!)
    axera_cmm * sam_cur = &sg_x;
    axera_cmm * sam_nxt = &sg_out;
    {
        axera_timer  ts("vit: sam 12 blocks (npu)");
        const char * tenv = getenv("GGML_AXERA_TIMING");
        const bool   prof = tenv && atoi(tenv) != 0;
        int64_t      t_pack = 0, t_win = 0, t_unp = 0, t_gpre = 0, t_gattn = 0, t_gpost = 0;
        const size_t win_batch_b = (size_t) SAM_WIN_N * SAM_WTOK * SAM_H * sizeof(ggml_bf16_t);
        axera_cmm *  sw_cur      = &sw_in;
        axera_cmm *  sw_nxt      = &sw_out;
        bool         in_win      = false;
        for (int l = 0; l < SAM_LAYERS; ++l) {
            const sam_layer_w & w = sam_w[l];
            if (!is_sam_global(l)) {
                int64_t t0 = prof ? ggml_time_us() : 0;
                if (!in_win) {
                    run_named(k_sam_wpack, { { "x", sam_cur } }, { { "win_out", sw_cur } }, "sam_win_pack");
                    in_win = true;
                }
                int64_t t1 = prof ? ggml_time_us() : 0;
                for (int batch = 0; batch < 5; ++batch) {
                    const size_t off = (size_t) batch * win_batch_b;
                    run_named(k_sam_win,
                              { { "x", sw_cur }, { "ln1_w", &w.ln1_w }, { "ln1_b", &w.ln1_b },
                                { "pad_zero", &sam_pzero[batch] }, { "w_qkv", &w.w_qkv }, { "b_qkv", &w.b_qkv },
                                { "rh", &w.rh }, { "rw", &w.rw }, { "wmask", &sam_wmask }, { "w_o", &w.w_o },
                                { "b_o", &w.b_o }, { "ln2_w", &w.ln2_w }, { "ln2_b", &w.ln2_b },
                                { "w_fc1", &w.w_fc1 }, { "b_fc1", &w.b_fc1 }, { "w_fc2", &w.w_fc2 },
                                { "b_fc2", &w.b_fc2 } },
                              { { "out", sw_nxt } }, "sam_win", { { "x", off }, { "out", off } });
                }
                std::swap(sw_cur, sw_nxt);
                int64_t t2 = prof ? ggml_time_us() : 0;
                if (l + 1 == SAM_LAYERS || is_sam_global(l + 1)) {
                    run_named(k_sam_wunpack, { { "win_in", sw_cur } }, { { "out", sam_cur } }, "sam_win_unpack");
                    in_win = false;
                }
                if (prof) {
                    int64_t t3 = ggml_time_us();
                    t_pack += t1 - t0;
                    t_win += t2 - t1;
                    t_unp += t3 - t2;
                }
            } else {
                int64_t t0 = prof ? ggml_time_us() : 0;
                run_named(k_sam_pre,
                          { { "x", sam_cur }, { "ln1_w", &w.ln1_w }, { "ln1_b", &w.ln1_b },
                            { "w_qkv", &w.w_qkv }, { "b_qkv", &w.b_qkv } },
                          { { "q_out", &sg_q }, { "k_out", &sg_k }, { "v_out", &sg_v } }, "sam_glb_pre");
                int64_t t1 = prof ? ggml_time_us() : 0;
                run_named(k_sam_attn,
                          { { "q_in", &sg_q }, { "k_in", &sg_k }, { "v_in", &sg_v },
                            { "rh_tbl", &w.rh }, { "rw_tbl", &w.rw } },
                          { { "out", &sg_ao } }, "sam_glb_attn");
                int64_t t2 = prof ? ggml_time_us() : 0;
                run_named(k_sam_post,
                          { { "x", sam_cur }, { "attn", &sg_ao }, { "w_o", &w.w_o }, { "b_o", &w.b_o },
                            { "ln2_w", &w.ln2_w }, { "ln2_b", &w.ln2_b }, { "w_fc1", &w.w_fc1 },
                            { "b_fc1", &w.b_fc1 }, { "w_fc2", &w.w_fc2 }, { "b_fc2", &w.b_fc2 } },
                          { { "out", sam_nxt } }, "sam_glb_post");
                if (prof) {
                    int64_t t3 = ggml_time_us();
                    t_gpre += t1 - t0;
                    t_gattn += t2 - t1;
                    t_gpost += t3 - t2;
                }
                std::swap(sam_cur, sam_nxt);
            }
        }
        if (prof) {
            GGML_LOG_INFO("axera time:   sam breakdown: pack=%.1fms win=%.1fms unpack=%.1fms | glb_pre=%.1fms glb_attn=%.1fms glb_post=%.1fms\n",
                          t_pack / 1000.0, t_win / 1000.0, t_unp / 1000.0, t_gpre / 1000.0, t_gattn / 1000.0, t_gpost / 1000.0);
        }
    }

    // 3. Fused SAM Neck + net_2 + net_3 on AX8860 NPU -> sam_out_cmm [32, 32, 1024] BF16
    {
        axera_timer tn("vit: sam neck+downsample (npu)");
        run_named(k_sam_neck,
                  { { "x", sam_cur }, { "w_n0", &neck0_w }, { "ln1_w", &neck1_w }, { "ln1_b", &neck1_b },
                    { "w_n2", &neck2_w }, { "ln3_w", &neck3_w }, { "ln3_b", &neck3_b },
                    { "w_net2", &net2_w }, { "w_net3", &net3_w },
                    { "n0_buf", &sg_q }, { "n2_buf", &sg_k }, { "d2_buf", &sg_v } },
                  { { "out", &sam_out_cmm } }, "sam_neck");
    }

    // 4. CLIP-L-14 Input Prep ([CLS] + 1024 SAM tokens + bicubic pos_embd -> pre_ln -> pad 1152 BF16)
    {
        axera_timer tp("vit: clip prep (cpu)");
        sam_out_cmm->invalidate();
        const ggml_bf16_t * sam_bf = (const ggml_bf16_t *) sam_out_cmm->vir;
        ggml_bf16_t *       dst_bf = (ggml_bf16_t *) cl_x->vir;
        const float *       lnw    = clip_pre_ln_w.data();
        const float *       lnb    = clip_pre_ln_b.data();
        axera_host_pool().run(1025, [&](int64_t row) {
            float buf[CLIP_H];
            const float * pp = clip_pos_1025.data() + (size_t) row * CLIP_H;
            if (row == 0) {
                for (int c = 0; c < CLIP_H; ++c) buf[c] = clip_cls[c] + pp[c];
            } else {
                ggml_bf16_to_fp32_row(sam_bf + (size_t) (row - 1) * CLIP_H, buf, CLIP_H);
                for (int c = 0; c < CLIP_H; ++c) buf[c] += pp[c];
            }
            double mean = 0.0;
            for (int c = 0; c < CLIP_H; ++c) mean += buf[c];
            mean /= (double) CLIP_H;
            double var = 0.0;
            for (int c = 0; c < CLIP_H; ++c) {
                const double d = buf[c] - mean;
                var += d * d;
            }
            const float inv = (float) (1.0 / std::sqrt(var / (double) CLIP_H + 1e-5));
            for (int c = 0; c < CLIP_H; ++c) buf[c] = ((float) (buf[c] - mean)) * inv * lnw[c] + lnb[c];
            ggml_fp32_to_bf16_row(buf, dst_bf + (size_t) row * CLIP_H, CLIP_H);
        });
        memset(dst_bf + (size_t) 1025 * CLIP_H, 0, (size_t) (CLIP_N - 1025) * CLIP_H * sizeof(ggml_bf16_t));
        cl_x->flush();
    }

    // 5. CLIP-L-14 24 Blocks on AX8860 NPU
    axera_cmm * cl_cur = &cl_x;
    axera_cmm * cl_nxt = &cl_out;
    {
        axera_timer tc("vit: clip 24 blocks (npu)");
        for (int l = 0; l < CLIP_LAYERS; ++l) {
            const clip_layer_w & w = clip_w[l];
            run_named(k_clip,
                      { { "x", cl_cur }, { "ln1_w", &w.ln1_w }, { "ln1_b", &w.ln1_b },
                        { "w_qkv", &w.w_qkv }, { "b_qkv", &w.b_qkv }, { "nblk", &clip_nblk },
                        { "kmask", &clip_kmask }, { "w_o", &w.w_o }, { "b_o", &w.b_o },
                        { "ln2_w", &w.ln2_w }, { "ln2_b", &w.ln2_b }, { "w_fc1", &w.w_fc1 },
                        { "b_fc1", &w.b_fc1 }, { "w_fc2", &w.w_fc2 }, { "b_fc2", &w.b_fc2 },
                        { "q_buf", &cl_q }, { "k_buf", &cl_k }, { "v_buf", &cl_v }, { "attn_buf", &cl_a } },
                      { { "out", cl_nxt } }, "clip_layer");
            std::swap(cl_cur, cl_nxt);
        }
    }

    // 6. Multimodal Projector (2048 -> 1280) on AX8860 NPU + weave 32 image_newline + 1 view_seperator
    {
        axera_timer tpj("vit: projector (npu)");
        run_named(k_clip_proj,
                  { { "clip_out", cl_cur }, { "sam_out", &sam_out_cmm }, { "w_clip", &proj_w_clip },
                    { "w_sam", &proj_w_sam }, { "b_proj", &proj_b } },
                  { { "out", &proj_out_cmm } }, "clip_proj");
        proj_out_cmm->invalidate();

        GGML_ASSERT(out_t->type == GGML_TYPE_F32 && out_t->ne[0] == PROJ_OUT && out_t->ne[1] == 1057);
        const ggml_bf16_t * psrc = (const ggml_bf16_t *) proj_out_cmm->vir;
        float *             dst  = (float *) out_t->data;
        int                 row  = 0;
        for (int gy = 0; gy < 32; ++gy) {
            ggml_bf16_to_fp32_row(psrc + (size_t) gy * 32 * PROJ_OUT, dst + (size_t) row * PROJ_OUT,
                                  (int64_t) 32 * PROJ_OUT);
            row += 32;
            memcpy(dst + (size_t) row * PROJ_OUT, img_nl.data(), PROJ_OUT * sizeof(float));
            ++row;
        }
        memcpy(dst + (size_t) row * PROJ_OUT, view_sep.data(), PROJ_OUT * sizeof(float));
        ++row;
        GGML_ASSERT(row == 1057);

        if (ggml_backend_buffer_is_axera(out_t->buffer)) {
            auto * dctx = (ggml_backend_axera_buffer_context *) out_t->buffer->context;
            dctx->flush(dst, (size_t) 1057 * PROJ_OUT * sizeof(float));
        }
    }
    return GGML_STATUS_SUCCESS;
}

}  // namespace

std::shared_ptr<model> make_unlimited_svg_vit(const manifest & m) {
    return std::make_shared<unlimited_svg_vit>(m);
}

}  // namespace axera

