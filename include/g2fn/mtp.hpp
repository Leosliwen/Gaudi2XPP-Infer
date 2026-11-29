#pragma once

#include "g2fn/weights.hpp"

namespace g2e {

// Flash-Next's native draft layer. A row pairs the preceding target/draft
// residual with the current token and predicts the token after it.
class MtpDraft {
public:
    MtpDraft(const Device& dev, const Stream& stream, const WeightPack& draft,
             const WeightPack& target, uint32_t capacity);
    ~MtpDraft();

    // Observe a confirmed cell without running attention, MoE or the LM head.
    void observe(const DeviceBuffer& residual, uint64_t offset, int32_t token);
    void observe_rows(const DeviceBuffer& residual, uint64_t offset, std::span<const int32_t> tokens);
    int32_t predict(const DeviceBuffer& residual, uint64_t offset, int32_t token,
                    float* logits_out = nullptr);
    // Chain k_steps (1..4) draft predictions on-device with zero intermediate host syncs.
    // Leaves MTP KV row count unchanged (rewound to initial size).
    uint32_t predict_chain(const DeviceBuffer& residual, uint64_t offset, int32_t first_token,
                           uint32_t k_steps, int32_t* drafts_out);
    const DeviceBuffer& output_residual() const;
    uint32_t size() const;
    uint32_t capacity() const;
    void rewind(uint32_t rows);
    struct Session {
        DeviceBuffer key, value, residual;
        uint32_t rows = 0, capacity = 0;
    };
    void swap_session(Session& session);
    void allocate_session(uint32_t capacity);
    uint64_t prefix_bytes(uint32_t rows) const;
    void transfer_prefix(HostBuffer& host, uint64_t offset, uint32_t rows, bool restore);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace g2e
