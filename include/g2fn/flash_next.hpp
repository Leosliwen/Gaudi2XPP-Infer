#pragma once

#include "g2fn/gdn.hpp"
#include "g2fn/graph.hpp"
#include "g2fn/ops.hpp"
#include "g2fn/p2p_comm.hpp"
#include "g2fn/ple_host.hpp"
#include "g2fn/runtime.hpp"
#include "g2fn/weights.hpp"

#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace g2e {

struct FlashNextConfig {
    uint32_t stage = 0;
    uint32_t total_layers = 48;
    uint32_t layer_start = 0;
    uint32_t layer_end = 24;
    uint32_t hidden = 2560;
    uint32_t hc_count = 4;
    uint32_t hc_lowrank = 320;
    uint32_t vocab = 248320;

    // QSA
    uint32_t heads = 16;
    uint32_t kv_heads = 2;
    uint32_t head_dim = 256;
    uint32_t rotary_dim = 64;
    double rope_theta = 10000000.0;
    uint32_t idx_heads = 4;
    uint32_t idx_kv_heads = 1;
    uint32_t idx_head_dim = 128;
    uint32_t idx_budget = 2048;
    uint32_t idx_compress = 4;

    // GDN
    uint32_t lin_k_heads = 16;
    uint32_t lin_v_heads = 32;
    uint32_t lin_k_dim = 128;
    uint32_t lin_v_dim = 128;
    uint32_t conv_kernel = 4;
    bool gdn_gate_sigmoid = true;

    // MoE
    uint32_t num_experts = 512;
    uint32_t top_k = 10;
    uint32_t moe_inter = 640;
    uint32_t sh_inter = 1280;
    bool norm_topk_prob = true;

    // PLE
    int32_t ple_layer_idx = 2;
    uint32_t ple_conv_k = 4;
    uint32_t ple_conv_dilation = 3;

    float eps = 1e-6f;
    bool dense_fp8 = false;
    bool dense_fp8_selective = false;
    std::vector<bool> is_qsa;

    uint32_t hc_hidden() const { return hidden * hc_count; }
    uint32_t conv_dim() const { return 2 * lin_k_heads * lin_k_dim + lin_v_heads * lin_v_dim; }
    uint32_t ple_conv_state_len() const { return (ple_conv_k - 1) * ple_conv_dilation; }

    static FlashNextConfig from_pack(const WeightPack& pack);
};

class FlashNextStage {
public:
    static constexpr uint32_t kPrefillChunk = 4096;
    static constexpr uint32_t kMidChunk2048 = 2048;
    static constexpr uint32_t kMidChunk1024 = 1024;
    static constexpr uint32_t kMidChunk512 = 512;
    static constexpr uint32_t kMidChunk256 = 256;
    static constexpr uint32_t kMidChunk128 = 128;
    static constexpr uint32_t kMidChunk64 = 64;
    static constexpr uint32_t kMidChunk = kMidChunk1024;
    static constexpr uint32_t kSparseBatchR = 16;
    static constexpr uint32_t kMaxCheckpoints = 32;
    static constexpr uint32_t kQsaMaskStride2 = 2080;  // 2080*4 = 8320B, multiple of 128B for S=1 dense bucket 2052
    static constexpr int kNumChunks = 8;               // 1, 64, 128, 256, 512, 1024, 2048, 4096
    static constexpr int kNumPrefillChunks = 7;        // 64, 128, 256, 512, 1024, 2048, 4096
    static constexpr int kNumDensePrefillBuckets = 3;  // KV = 256, 1024, 2176
    static constexpr int kNumBlkBuckets = 7;           // B = 1024, 2048, 4096, 8192, 16384, 32768, 65536
    static constexpr int kNumMegaModes = 3 + kNumBlkBuckets;  // 0..2 dense (128/512/2052), 3..9 sparse (4K..256K)
    static constexpr uint32_t kMaxVerifyT = 4;  // One seed plus up to three draft rows.

    FlashNextStage(const Device& dev, const Stream& stream, const WeightPack& weights,
                   HostPleTable* ple_host, uint32_t max_ctx, bool dynamic = false);

    struct Session {
        std::vector<DeviceBuffer> k, v, index, compressed, conv, conv_alt, ssm, ssm_alt;
        std::vector<int> conv_side, ssm_side;
        DeviceBuffer ple[2];
        int ple_side = 0;
        std::vector<int32_t> ple_ctx;
    };
    void swap_session(Session& session);
    void allocate_session(uint32_t capacity);
    uint64_t prefix_bytes(uint32_t pos) const;
    void transfer_prefix(HostBuffer& host, uint32_t pos, uint32_t checkpoint, bool restore);
    const std::vector<int32_t>& checkpoint_ple(uint32_t slot) const { return cp_ple_ctx_.at(slot); }
    void checkpoint_ple(uint32_t slot, std::vector<int32_t> ctx) { cp_ple_ctx_.at(slot) = std::move(ctx); }

    void reset_state();
    void warmup_recipes();
    void save_checkpoint(uint32_t slot, uint32_t pos);
    void restore_checkpoint(uint32_t slot);

    void forward_stage0(std::span<const int32_t> input_ids, uint32_t pos, uint32_t padded_S = 0);
    int32_t forward_stage1(const DeviceBuffer& p2p_rx_buf, uint64_t rx_off, uint32_t seq_len, uint32_t pos,
                           bool compute_head, float* logits_out = nullptr,
                           uint32_t valid_len = 0, int32_t save_cp_slot = -1);
    // V9: Dedicated T-token (T in [2..4]) speculative verification + zero-copy commit
    void forward_stage0_verify(std::span<const int32_t> input_ids, uint32_t pos);
    void forward_stage1_verify(const DeviceBuffer& p2p_rx_buf, uint64_t rx_off, uint32_t T, uint32_t pos,
                               int32_t* argmax_out);
    void commit_verify(uint32_t T, uint32_t n_acc, std::span<const int32_t> accepted_ids = {});

    const DeviceBuffer& output_hyper() const { return hyper_buf_[cur_hyper_]; }
    const FlashNextConfig& config() const { return cfg_; }
    uint32_t max_context() const { return max_ctx_; }

private:
    const Device& dev_;
    const Stream& stream_;
    const WeightPack& w_;
    HostPleTable* ple_host_;
    FlashNextConfig cfg_;
    uint32_t max_ctx_ = 8192;
    uint32_t max_blk_rows_ = 1024;
    uint32_t kv_rows_ = 4096;
    uint64_t rope_rows_ = 0;
    bool dynamic_ = false;

    // Ping-pong hyper hidden state [kPrefillChunk, 10240] BF16
    DeviceBuffer hyper_buf_[2];
    int cur_hyper_ = 0;

    // Stage-0 input & PLE buffers
    DeviceBuffer tok_ids_dev_;
    DeviceBuffer ple_emb_dev_;
    DeviceBuffer ple_conv_state_[2];
    DeviceBuffer ple_conv_pad_dev_;
    DeviceBuffer gdn_conv_pad_dev_;
    DeviceBuffer gdn_valid_mask_dev_;
    int ple_conv_side_ = 0;

    // Shared layer scratch buffers
    DeviceBuffer hyper_mid_;
    DeviceBuffer mlp_in_;
    DeviceBuffer inj_w_mlp_;
    DeviceBuffer shared_out_;
    DeviceBuffer topk_w_dev_;    // [kPrefillChunk, top_k] F32
    DeviceBuffer topk_idx_dev_;  // [kPrefillChunk, top_k] I32

    // QSA scratch buffers (100% on-device!)
    DeviceBuffer qsa_q_, qsa_k_, qsa_v_, qsa_gate_, qsa_iq_, qsa_ik_, qsa_inj_w_, qsa_attn_out_;
    DeviceBuffer qsa_dec_mask_[3];         // S=1 dense causal F32 masks (128, 512, 2052/2080)
    DeviceBuffer qsa_dense_mask_bf16_[kNumDensePrefillBuckets];  // S>=64 dense causal BF16 masks (256, 1024, 2176)
    DeviceBuffer qsa_top_ids_;             // [kPrefillChunk, 512] I32 (for >32K gather path)
    DeviceBuffer qsa_top_vals_;            // [kPrefillChunk, 512] F32 (for >32K gather path)

    // On-device constant tables (zero-upload runtime metadata)
    DeviceBuffer pos_table_dev_;           // (max_ctx + kPrefillChunk) * 128B, pos_table[p*32] = p
    DeviceBuffer tile_upper_dev_;          // [num_experts, num_experts] F32 upper-triangular 1s

    // Stage-1 head buffers
    DeviceBuffer logits_dev_;
    DeviceBuffer argmax_dev_;

    // RoPE tables [rope_rows_, 32] F32
    DeviceBuffer cos_tab_, sin_tab_;

    // GDN prefill constants + zero_i32 for decode
    std::vector<std::pair<std::string, DeviceBuffer>> gdn_c64_;
    DeviceBuffer zero_i32_;

    // Per-local-layer recurrent / KV / QSA block caches (100% on-device HBM!)
    std::vector<int> layer_slot_;
    std::vector<DeviceBuffer> gdn_conv_, gdn_conv_alt_;
    std::vector<int> gdn_conv_side_;
    std::vector<DeviceBuffer> gdn_ssm_, gdn_ssm_alt_;
    std::vector<int> gdn_ssm_side_;
    std::vector<DeviceBuffer> k_cache_, v_cache_, qsa_ik_cache_;
    std::vector<DeviceBuffer> qsa_blk_k_cache_;  // [max_blk_rows_, 128] BF16 per QSA layer
    std::vector<DeviceBuffer> qsa_k_ln_w_dev_;   // [128] F32 (1 + idx.kn) per QSA layer

    // HBM Prefix Checkpoint pool (GDN conv+ssm + PLE conv state, ~37 MiB/slot)
    std::vector<DeviceBuffer> cp_buf_;
    std::vector<uint32_t> cp_pos_;
    std::vector<std::vector<int32_t>> cp_ple_ctx_;
    uint64_t cp_bytes_ = 0;

    // Fast zero-alloc decode address tables (for S=1)
    struct GdnDecSlots { size_t hyper_in, hyper_out, conv_in, conv_out, ssm_in; };
    struct QsaQkv1Slots { size_t hyper_in, cos, sin, k_out, v_out, ik_out; };
    struct QsaPost1Slots { size_t hyper_in, hyper_out; };
    GdnDecSlots gdn_dec_slots_{};
    QsaQkv1Slots qsa_qkv1_slots_{};
    QsaPost1Slots qsa_post1_slots_{};
    std::vector<std::vector<uint64_t>> gdn_dec_addrs_;
    std::vector<std::vector<uint64_t>> qsa_qkv1_addrs_;
    std::vector<std::vector<uint64_t>> qsa_post1_addrs_;
    bool fast_decode_ready_ = false;
    void build_fast_decode_tables();

    // V8: 24-layer per-stage Decode Megagraph cache (1 synLaunch per card per token!)
    struct MegaDecodeCache {
        bool ready = false;
        std::vector<uint64_t> addrs;
        size_t hyper_in = size_t(-1);
        size_t cur_pos = size_t(-1);
        size_t qsa_mask = size_t(-1);
        size_t ple_conv_in = size_t(-1);
        size_t ple_conv_out = size_t(-1);
        struct GdnDyn { int gslot; size_t conv_in, conv_out, ssm_in; };
        std::vector<GdnDyn> gdn_dyn;
    };
    MegaDecodeCache mega_cache_[kNumMegaModes];
    std::unique_ptr<Recipe> decode_mega_r_[kNumMegaModes];

    // V8.2: 4-layer Hybrid-Block (3xGDN + 1xQSA) Decode Megagraph (6 overlapped launches/card, ~90us upfront!)
    struct Block4Cache {
        bool ready = false;
        struct Inst {
            std::vector<uint64_t> addrs;
            size_t hyper_in = size_t(-1);
            size_t hyper_out = size_t(-1);
            size_t cur_pos = size_t(-1);
            size_t qsa_mask = size_t(-1);
            size_t ple_conv_in = size_t(-1);
            size_t ple_conv_out = size_t(-1);
            struct GdnDyn { int gslot; size_t conv_in, conv_out, ssm_in; };
            std::vector<GdnDyn> gdn_dyn;
        };
        std::vector<Inst> insts;
    };
    bool use_block4_ = false;
    Block4Cache block4_cache_[kNumMegaModes];
    std::unique_ptr<Recipe> block4_ple_r_[kNumMegaModes];
    std::unique_ptr<Recipe> block4_std_r_[kNumMegaModes];

    // Pinned host staging buffers (ONLY token IDs, PLE host lookup, and Stage-1 logits/argmax!)
    HostBuffer host_ids_;
    HostBuffer host_ple_emb_;
    HostBuffer host_logits_;
    HostBuffer host_argmax_;

    // Compiled recipes
    std::unique_ptr<Recipe> embed_r_[kNumChunks];
    std::unique_ptr<Recipe> ple_gpu_r_[kNumChunks];
    std::unique_ptr<Recipe> gdn_decode_full_r_;
    std::unique_ptr<Recipe> gdn_pre_r_[kNumPrefillChunks];
    std::unique_ptr<Recipe> qsa_qkv_r_[kNumChunks];
    std::unique_ptr<Recipe> qsa_pool_blocks_r_[kNumChunks];  // [0]=4 (for S=1), [1]=64, [2]=256, [3]=1024
    std::unique_ptr<Recipe> qsa_attn_1_r_[3];                // S=1 dense (128, 512, 2052)
    std::unique_ptr<Recipe> qsa_dense_sdpa_r_[kNumPrefillChunks][kNumDensePrefillBuckets];
    std::unique_ptr<Recipe> qsa_dec_sparse_r_[kNumBlkBuckets];  // S=1 fused 100% HPU sparse decode (4K..256K)
    std::unique_ptr<Recipe> qsa_sparse_sdpa_r_[kNumPrefillChunks][4];  // S>=64 zero-gather SDPA (4K..32K)
    std::unique_ptr<Recipe> qsa_idx_topk_r_[kNumPrefillChunks][kNumBlkBuckets];  // S>=64 >32K block top-512
    std::array<std::unique_ptr<Recipe>, kNumBlkBuckets> qsa_gather_sparse_attn_r16_;
    std::unique_ptr<Recipe> qsa_post_moe_1_r_;               // S=1 fused QSA post + TPC FP8 MoE
    std::unique_ptr<Recipe> qsa_dec_full_r_[kNumMegaModes];  // V8.3: 1-recipe fused QSA decode (qkv+cache+attn+post+MoE!)
    struct QsaDecFullCache {
        bool ready = false;
        size_t hyper_in = size_t(-1), hyper_out = size_t(-1);
        size_t cur_pos = size_t(-1), qsa_mask = size_t(-1);
        size_t key, value, index, compressed;
        std::vector<std::vector<uint64_t>> addrs;  // [qslot][tensor_idx]
    };
    QsaDecFullCache qsa_dec_full_cache_[kNumMegaModes];
    std::unique_ptr<Recipe> qsa_post_r_[kNumPrefillChunks];
    std::unique_ptr<Recipe> moe_mme_prefill_r_[kNumPrefillChunks];  // 100% HPU FP8 MME MoE + inject!
    std::unique_ptr<Recipe> stage1_head_r_;
    // The verification recipe index is T - 2, since single-row decode has its own graphs.
    static constexpr uint32_t kVerifySizes = kMaxVerifyT - 1;
    std::vector<DeviceBuffer> gdn_ver_qkv_, gdn_ver_decay_, gdn_ver_beta_, gdn_ver_conv_pad_;
    std::vector<int32_t> verify_saved_ple_ctx_;
    std::unique_ptr<Recipe> embed_ver_r_[kVerifySizes];
    std::unique_ptr<Recipe> ple_ver_r_[kVerifySizes];
    std::unique_ptr<Recipe> gdn_ver_full_r_[kVerifySizes];
    std::unique_ptr<Recipe> gdn_commit_t_r_[kVerifySizes];
    std::unique_ptr<Recipe> qsa_ver_full_r_[kVerifySizes][kNumMegaModes];
    std::unique_ptr<Recipe> stage1_head_ver_r_[kVerifySizes];
    struct GdnVerCache {
        bool ready = false;
        size_t hyper_in = size_t(-1), hyper_out = size_t(-1);
        size_t conv_in = size_t(-1), conv_pad = size_t(-1);
        size_t ssm_in = size_t(-1), ssm_out = size_t(-1);
        size_t qkv_stash = size_t(-1), decay_stash = size_t(-1), beta_stash = size_t(-1);
        std::vector<std::vector<uint64_t>> addrs;
    };
    GdnVerCache gdn_ver_cache_[kVerifySizes];
    QsaDecFullCache qsa_ver_full_cache_[kVerifySizes][kNumMegaModes];
    Recipe& get_embed_verify_r(uint32_t T);
    Recipe& get_ple_verify_r(uint32_t T);
    Recipe& get_gdn_verify_full_r(uint32_t T);
    Recipe& get_gdn_commit_t_r(uint32_t T);
    Recipe& get_qsa_verify_full_r(uint32_t T, int mode_idx);
    Recipe& get_stage1_head_verify_r(uint32_t T);
    void ensure_gdn_ver_cache(uint32_t T);
    void ensure_qsa_ver_full_cache(uint32_t T, int mode_idx);
    void run_gdn_verify_full(uint32_t layer, uint32_t T, const DeviceBuffer* rx_in = nullptr, uint64_t rx_off = 0);
    void run_qsa_verify_full(uint32_t layer, uint32_t T, uint32_t pos, const DeviceBuffer* rx_in = nullptr, uint64_t rx_off = 0);

    void run_gdn_decode(uint32_t layer, const DeviceBuffer* rx_in = nullptr, uint64_t rx_off = 0);
    void run_gdn_prefill(uint32_t layer, uint32_t S, uint32_t valid_len,
                         const DeviceBuffer* rx_in = nullptr, uint64_t rx_off = 0);
    void run_qsa_layer(uint32_t layer, uint32_t S, uint32_t pos,
                       const DeviceBuffer* rx_in = nullptr, uint64_t rx_off = 0);
    void run_moe_prefill(uint32_t layer, uint32_t S);

    Recipe& get_embed_r(int cidx);
    Recipe& get_ple_gpu_r(int cidx);
    Recipe& get_gdn_decode_full_r();
    Recipe& get_gdn_pre_r(int s_idx);
    Recipe& get_qsa_qkv_r(int cidx);
    Recipe& get_qsa_pool_blocks_r(int cidx);
    Recipe& get_qsa_attn_1_r(int bidx);
    Recipe& get_qsa_dense_sdpa_r(int s_idx, int dbidx);
    Recipe& get_qsa_dec_sparse_r(int blk_bidx);
    Recipe& get_qsa_sparse_sdpa_r(int s_idx, int blk_bidx);
    Recipe& get_qsa_idx_topk_r(int s_idx, int blk_bidx);
    Recipe& get_qsa_gather_sparse_attn_r16(int blk_bidx);
    Recipe& get_qsa_post_moe_1_r();
    Recipe& get_qsa_decode_full_r(int mode_idx);
    void ensure_qsa_dec_full_cache(int mode_idx);
    void run_qsa_decode_full(uint32_t layer, uint32_t pos, const DeviceBuffer* rx_in = nullptr, uint64_t rx_off = 0);
    Recipe& get_qsa_post_r(int s_idx);
    Recipe& get_moe_mme_prefill_r(int s_idx);
    Recipe& get_stage1_head_r();
    int decode_mega_mode_for(uint32_t pos) const;
    Recipe& get_decode_mega_r(int mode_idx);
    void ensure_mega_cache(int mode_idx);
    void run_decode_mega_stage0(uint32_t pos);
    void run_decode_mega_stage1(const DeviceBuffer& p2p_rx_buf, uint64_t rx_off, uint32_t pos);
    bool check_block4_eligible() const;
    Recipe& get_block4_r(int mode_idx, bool with_embed_ple);
    void ensure_block4_cache(int mode_idx);
    void run_decode_block4_stage0(uint32_t pos);
    void run_decode_block4_stage1(const DeviceBuffer& p2p_rx_buf, uint64_t rx_off, uint32_t pos);

    static int chunk_idx(uint32_t S);
    static int prefill_s_idx(uint32_t S);
    static uint32_t chunk_len(int cidx);
    static uint32_t prefill_len(int s_idx);
    static uint32_t kv_bucket_size(int idx);
    static int kv_bucket_for(uint32_t len);
    static uint32_t dense_prefill_kv_size(int dbidx);
    static int dense_prefill_kv_for(uint32_t len);
    static uint32_t qsa_blk_bucket_size(int blk_bidx);
    static int qsa_blk_bucket_for(uint32_t total_len);
};

class DualCardFlashNext {
public:
    struct Options {
        std::string stage0_pack;
        std::string stage1_pack;
        std::string ple_meta_json;
        std::string pci0 = "0000:02:00.0";
        std::string pci1 = "0000:03:00.0";
        uint32_t max_ctx = 8192;
        bool populate_ple = false;
        bool ple_local_copy = false;
        bool verify_p2p = false;
        bool overlap_prefill = true;
        std::string mtp_pack;
        uint32_t mtp_k = FlashNextStage::kMaxVerifyT - 1;
        uint32_t slots = 1;
        uint64_t host_cache_bytes = 0;
        uint32_t host_cache_min_tokens = 1024;
    };

    static std::unique_ptr<DualCardFlashNext> launch(const Options& opt);
    ~DualCardFlashNext();

    void reset();
    static uint32_t session_capacity(uint32_t tokens);
    void select_session(uint32_t slot);
    void configure_session(uint32_t capacity);
    uint32_t session_match(uint32_t slot, std::span<const int32_t> ids) const;
    void offload_session();
    void discard_session();
    uint64_t host_cache_size() const { return host_cache_used_; }
    uint64_t host_cache_hits() const { return host_cache_hits_; }

    int32_t prefill(std::span<const int32_t> prompt_ids, float* last_logits_out = nullptr,
                    double* out_total_ms = nullptr, double* out_p2p_ms = nullptr,
                    double* out_overlap_ms = nullptr,
                    const std::function<bool()>& should_cancel = {});

    int32_t prefill_cached(std::span<const int32_t> prompt_ids, float* last_logits_out = nullptr,
                           uint32_t* out_cached_tokens = nullptr,
                           double* out_total_ms = nullptr, double* out_p2p_ms = nullptr,
                           double* out_overlap_ms = nullptr,
                           const std::function<bool()>& should_cancel = {});

    void checkpoint_current();
    struct GreedyStep {
        std::array<int32_t, kMaxMtpDraft> accepted_tokens{};
        uint32_t accepted_count = 0;
        int32_t accepted = -1;
        int32_t next = -1;
    };
    GreedyStep decode_greedy(int32_t token_id, uint32_t pos, uint32_t max_drafts,
                             int32_t eos0 = -1, int32_t eos1 = -1);
    GreedyStep decode_greedy(int32_t token_id, uint32_t pos, bool allow_draft) {
        return decode_greedy(token_id, pos, allow_draft ? mtp_k_ : 0u, -1, -1);
    }
    uint32_t mtp_k() const { return mtp_k_; }
    uint64_t draft_attempted() const { return draft_attempted_; }
    uint64_t draft_accepted() const { return draft_accepted_; }
    double draft_overlap_ms() const { return double(draft_overlap_ns_) / 1e6; }

    int32_t decode_step(int32_t token_id, uint32_t pos, float* logits_out = nullptr,
                        double* out_stage0_ms = nullptr, double* out_p2p_ms = nullptr, double* out_stage1_ms = nullptr);

    const FlashNextConfig& config() const { return stage0_->config(); }
    uint32_t vocab_size() const { return stage0_->config().vocab; }
    uint32_t max_context() const { return stage0_->max_context(); }

private:
    DualCardFlashNext() = default;
    int32_t prefill_range(std::span<const int32_t> prompt_ids, uint32_t start_pos,
                          float* last_logits_out, double* out_total_ms,
                          double* out_p2p_ms, double* out_overlap_ms,
                          const std::function<bool()>& should_cancel);
    uint32_t alloc_cp_slot(uint32_t pos);

    bool overlap_prefill_ = true;
    bool mtp_enabled_ = false;
    uint32_t mtp_k_ = FlashNextStage::kMaxVerifyT - 1;
    std::array<int32_t, kMaxMtpDraft> draft_tokens_{};
    uint32_t draft_count_ = 0;
    int32_t draft_seed_ = -1;
    uint64_t draft_attempted_ = 0;
    uint64_t draft_accepted_ = 0;
    int64_t draft_overlap_ns_ = 0;
    std::unique_ptr<Device> dev0_;
    std::unique_ptr<Stream> stream0_;
    std::unique_ptr<WeightPack> pack0_;
    std::unique_ptr<HostPleTable> ple_;
    std::unique_ptr<FlashNextStage> stage0_;
    std::unique_ptr<P2PChannel> p2p_;

    std::vector<int32_t> active_tokens_;
    struct CpEntry {
        uint32_t pos = 0;
        uint32_t slot = 0;
    };
    std::vector<CpEntry> checkpoints_;
    uint32_t next_cp_slot_ = 0;
    struct Session {
        FlashNextStage::Session device;
        std::vector<int32_t> tokens;
        std::vector<CpEntry> checkpoints;
        uint32_t next_checkpoint = 0;
        uint32_t capacity = 0;
        uint32_t prompt_pos = 0;
        std::array<int32_t, kMaxMtpDraft> draft_tokens{};
        uint32_t draft_count = 0;
        int32_t draft_seed = -1;
    };
    struct HostPrefix {
        uint32_t id = 0;
        std::vector<int32_t> tokens, ple;
        HostBuffer data;
        uint64_t bytes = 0;
    };
    std::vector<Session> sessions_;
    uint32_t selected_ = 0, session_rows_ = 0;
    uint32_t prompt_pos_ = 0;
    FlashNextConfig stage1_config_;
    uint32_t host_cache_min_tokens_ = 1024, next_host_id_ = 0;
    uint64_t host_cache_limit_ = 0, host_cache_used_ = 0, host_cache_hits_ = 0;
    std::list<HostPrefix> host_cache_;
};

}  // namespace g2e
