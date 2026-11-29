#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace g2e {

// Host-RAM offloaded 51B-parameter Per-Layer Embedding (Engram / N-gram table) for Qwen4-Exp.
// Directly mmaps ngram_embedding.shard_0..127.weight from the safetensors checkpoint (zero extra disk space)
// and computes exact bigram+trigram splitmix64/XOR hashed lookups into a BF16 [S, 2560] buffer.
class HostPleTable {
public:
    explicit HostPleTable(const std::string& meta_json_path, bool populate_ram = false, int threads = 16,
                          bool local_copy = false);
    ~HostPleTable();
    HostPleTable(const HostPleTable&) = delete;
    HostPleTable& operator=(const HostPleTable&) = delete;

    // Reset sequence context history (to [eos, eos]) before a new request.
    void reset();
    std::vector<int32_t> get_ctx() const { return prev_ctx_; }
    void set_ctx(std::span<const int32_t> ctx) { if (ctx.size() == prev_ctx_.size()) prev_ctx_.assign(ctx.begin(), ctx.end()); }
    void advance_ctx(std::span<const int32_t> input_ids);

    // Lookup S token IDs, updating the internal 2-token rolling history, and write [S, 2560] BF16 into out_bf16.
    void lookup(std::span<const int32_t> input_ids, uint16_t* out_bf16);

    // Pure functional helper (does not mutate context), useful for unit testing against PyTorch.
    void compute_ngram_ids(std::span<const int32_t> prev_ctx, std::span<const int32_t> input_ids,
                           std::vector<int64_t>& out_ids) const;

    uint32_t present_parts() const { return present_parts_; }
    uint32_t total_parts() const { return total_parts_; }
    uint32_t embed_dim() const { return ngram_heads_ * head_dim_; }
    int32_t eos_token_id() const { return eos_token_id_; }
    float weight_scale() const { return weight_scale_; }

private:
    struct MappedShard {
        MappedShard() = default;
        ~MappedShard();
        MappedShard(MappedShard&& other) noexcept;
        MappedShard(const MappedShard&) = delete;
        MappedShard& operator=(const MappedShard&) = delete;

        void* map_base = nullptr;
        size_t map_len = 0;
        const uint8_t* data = nullptr;
        uint64_t rows = 0;
    };

    uint32_t ngram_size_ = 3;
    uint32_t heads_per_ngram_ = 8;
    uint32_t ngram_heads_ = 16;
    uint32_t head_dim_ = 160;
    uint64_t rows_per_part_ = 2500012;
    uint32_t total_parts_ = 128;
    uint32_t present_parts_ = 0;
    int32_t eos_token_id_ = 248044;
    float weight_scale_ = 1.0f;

    std::vector<int64_t> multipliers_;
    std::vector<int64_t> head_vocab_sizes_;
    std::vector<int64_t> head_offsets_;
    std::array<uint16_t, 256> lut_bf16_{};
    std::vector<MappedShard> shards_;
    std::vector<int32_t> prev_ctx_;
};

}  // namespace g2e
