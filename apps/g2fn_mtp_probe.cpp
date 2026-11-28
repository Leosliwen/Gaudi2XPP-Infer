#include "g2fn/flash_next.hpp"
#include "g2fn/mtp.hpp"
#include "g2fn/numeric.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) try {
    if (argc != 4) {
        std::fprintf(stderr, "Usage: %s MTP_G2W STAGE1_G2W PCI_BDF\n", argv[0]);
        return 2;
    }
    const g2e::Device dev(argv[3]);
    const g2e::Stream stream(dev);
    g2e::WeightPack draft(argv[1]), target(argv[2]);
    const auto cfg = g2e::FlashNextConfig::from_pack(target);
    draft.upload(dev, stream);
    target.upload_subset(dev, stream, [](const auto& w) { return w.name.starts_with("lm_head"); });
    g2e::MtpDraft mtp(dev, stream, draft, target, 256);
    const uint64_t bytes = uint64_t(cfg.hc_hidden()) * 2;
    g2e::DeviceBuffer residual(dev, bytes);
    g2e::HostBuffer raw(dev, bytes);
    for (uint32_t i = 0; i < cfg.hc_hidden(); ++i) {
        raw.as<uint16_t>()[i] = g2e::to_bf16(std::sin(float(i) * 0.03125f) * 0.125f);
    }
    stream.upload(raw, 0, residual, 0, bytes);
    stream.synchronize();

    mtp.observe(residual, 0, 42);
    std::vector<float> logits(cfg.vocab), replay(cfg.vocab);
    const auto first = mtp.predict(residual, 0, 128, logits.data());
    if (!std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); }) ||
        first < 0 || uint32_t(first) >= cfg.vocab ||
        logits[first] != *std::max_element(logits.begin(), logits.end())) {
        throw std::runtime_error("MTP scores are invalid");
    }
    const auto second = mtp.predict(mtp.output_residual(), 0, first);
    if (second < 0 || uint32_t(second) >= cfg.vocab) {
        throw std::runtime_error("MTP chained proposal is invalid");
    }
    mtp.rewind(1);
    const auto again = mtp.predict(residual, 0, 128, replay.data());
    if (first != again || std::memcmp(logits.data(), replay.data(), logits.size() * sizeof(float)) != 0) {
        throw std::runtime_error("MTP scores differed after rewinding the rejected suffix");
    }
    std::printf("PASS native MTP, vocab=%u, proposals=%d,%d, byte-identical rewind\n", cfg.vocab, first, second);
} catch (const std::exception& e) {
    std::fprintf(stderr, "MTP probe: %s\n", e.what());
    return 1;
}
