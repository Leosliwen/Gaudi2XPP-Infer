#pragma once

#include "g2fn/runtime.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>

namespace g2e {

enum class P2PCmd : uint32_t {
    NONE = 0,
    STEP = 1,       // Execute Stage 1 forward on activations already pushed via PCIe P2P into rx_buf
    RESET_KV = 2,   // Reset KV / GDN / QSA caches for a new sequence
    SHUTDOWN = 3,   // Clean worker exit
    VERIFY = 4,     // Check the direct DMA payload before inference
    SAVE_CP = 5,    // Save HBM prefix checkpoint (pos = token pos, seq_len = slot)
    RESTORE_CP = 6, // Restore HBM prefix checkpoint (seq_len = slot)
    SELECT_SESSION = 7,
    ALLOCATE_SESSION = 8,
    SAVE_HOST_PREFIX = 9,
    RESTORE_HOST_PREFIX = 10,
    ERASE_HOST_PREFIX = 11,
    VERIFY_MTP = 12,
};

static constexpr uint32_t kMaxVocabLogits = 262144;
static constexpr uint32_t kMaxMtpDraft = 4;

struct P2PRequest {
    P2PCmd cmd = P2PCmd::NONE;
    uint32_t pos = 0;
    uint32_t seq_len = 0;
    uint32_t valid_len = 0;
    uint64_t bytes = 0;
    bool compute_head = false;
    bool need_logits = false;
    int32_t save_cp_slot = -1;  // If >= 0 on STEP, save checkpoint at (pos + seq_len) into this slot
    bool defer_draft = false;
    uint32_t draft_k = 0;
    int32_t eos0 = -1;
    int32_t eos1 = -1;
};

struct P2PResult {
    int32_t token = 0;
    int64_t started_ns = 0;
    int64_t finished_ns = 0;
    int32_t draft_token = -1;
    uint32_t n_acc = 0;
    uint32_t draft_count = 0;
    int32_t accepted_tokens[kMaxMtpDraft] = {};
    int32_t draft_tokens[kMaxMtpDraft] = {};

    double stage_ms() const { return double(finished_ns - started_ns) / 1e6; }
};

// Shared host memory carries commands and optional logits. Activations are copied
// directly from HBM0 to HBM1 using the imported DMA-BUF mapping.
struct alignas(64) P2PMailbox {
    std::atomic<uint64_t> req_seq{0};
    std::atomic<uint64_t> done_seq{0};
    std::atomic<uint64_t> verify_seq{0};
    std::atomic<uint32_t> error_flag{0};
    uint32_t verify_accepted = 0;

    P2PRequest request;
    P2PResult result;
    char error_msg[256] = {};
    int32_t mtp_tokens[4096];

    // Full F32 logits for the last token when need_logits=1 (~1 MiB, written only when sampling/verifying)
    float logits[kMaxVocabLogits];
};

// Manages the 2-process Pipeline Parallel cluster and PCIe P2P dmabuf channel.
class P2PChannel {
public:
    // Must be called BEFORE synInitialize()! Forks into Rank 0 (parent) and Rank 1 (child).
    static std::unique_ptr<P2PChannel> fork_cluster(uint64_t p2p_buf_bytes);
    ~P2PChannel();

    int rank() const { return rank_; }
    uint64_t p2p_buf_bytes() const { return p2p_bytes_; }

    void init_device_channel(const Device& dev);

    const DeviceBuffer& rank1_rx_buffer() const { return *rx_buf_raw_; }
    uint64_t rank1_rx_offset() const { return rx_aligned_offset_; }
    uint64_t rank1_rx_va() const { return rx_aligned_va_; }

    uint64_t rank0_remote_va() const { return remote_rx_va_; }

    // Push activations via P2P DMA on `stream`, sync once, and signal Rank 1.
    double rank0_submit(const Stream& stream, uint64_t local_src_va, const P2PRequest& request,
                        std::span<const int32_t> mtp_tokens = {});
    P2PResult rank0_collect();
    uint32_t rank0_wait_verify();
    void rank0_reset();
    void rank0_save_cp(uint32_t slot, uint32_t pos);
    void rank0_restore_cp(uint32_t slot);
    void rank0_control(const P2PRequest& request, const std::function<void()>& local = {});
    void rank0_shutdown() noexcept;

    P2PRequest rank1_wait_cmd();
    void rank1_signal_verify(uint32_t accepted);
    void rank1_signal_done(P2PResult result = {});
    void rank1_signal_error(const std::string& msg);

    void rank0_verify(const Device& dev, const Stream& stream, uint64_t bytes);
    void rank1_verify(const Device& dev, const Stream& stream, uint64_t bytes);

    P2PMailbox* mailbox() { return mb_; }
    const P2PMailbox* mailbox() const { return mb_; }

private:
    P2PChannel() = default;
    int rank_ = 0;
    pid_t child_pid_ = -1;
    int sock_fd_ = -1;
    P2PMailbox* mb_ = nullptr;
    uint64_t p2p_bytes_ = 0;

    std::unique_ptr<DeviceBuffer> rx_buf_raw_;
    uint64_t rx_aligned_offset_ = 0;
    uint64_t rx_aligned_va_ = 0;
    int exported_dmabuf_fd_ = -1;

    int dev_fd_ = -1;
    int imported_dmabuf_fd_ = -1;
    uint64_t remote_rx_va_ = 0;
    uint64_t last_seq_ = 0;
    uint64_t pending_seq_ = 0;
    bool stopped_ = false;

    void post(const P2PRequest& request);
    void rank0_wait(const std::atomic<uint64_t>& seq);
    void check_worker() const;
    void unmap_peer() noexcept;
};

}  // namespace g2e
