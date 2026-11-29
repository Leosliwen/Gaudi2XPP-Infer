#include "g2fn/flash_next.hpp"
#include "g2fn/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

int32_t sample_logits(const float* logits, uint32_t vocab, float temperature, float top_p, int top_k,
                      std::mt19937_64& rng) {
    if (temperature <= 1e-6f || top_k == 1) {
        return int32_t(std::max_element(logits, logits + vocab) - logits);
    }
    const uint32_t K = (top_k > 0 && uint32_t(top_k) < vocab) ? uint32_t(top_k) : std::min<uint32_t>(vocab, 256);
    std::vector<uint32_t> idx(vocab);
    std::iota(idx.begin(), idx.end(), 0u);
    std::nth_element(idx.begin(), idx.begin() + K, idx.end(),
                     [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
    idx.resize(K);
    std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });

    const float inv_t = 1.0f / temperature;
    const float max_v = logits[idx[0]] * inv_t;
    std::vector<double> probs(K);
    double sum = 0.0;
    for (uint32_t i = 0; i < K; ++i) {
        probs[i] = std::exp(double(logits[idx[i]] * inv_t - max_v));
        sum += probs[i];
    }
    double cum = 0.0;
    uint32_t cut = K;
    for (uint32_t i = 0; i < K; ++i) {
        probs[i] /= sum;
        cum += probs[i];
        if (cum >= top_p && i > 0) { cut = i + 1; break; }
    }
    double r = std::uniform_real_distribution<double>(0.0, cum)(rng);
    double acc = 0.0;
    for (uint32_t i = 0; i < cut; ++i) {
        acc += probs[i];
        if (r <= acc) return int32_t(idx[i]);
    }
    return int32_t(idx[cut - 1]);
}

void usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --model-dir DIR --stage0 PATH --stage1 PATH [--ple-meta PATH]\n"
        "          [--pci0 0000:02:00.0] [--pci1 0000:03:00.0] [--max-ctx 8192]\n"
        "          [--prompt TEXT] [--max-tokens 128] [--temperature 0.0] [--top-p 0.95] [--top-k 20]\n"
        "          [--populate-ple] [--dump-logits PATH] [--raw-prompt]\n"
        "          [--verify-p2p] [--serial-prefill] [--mtp PATH] [--mtp-k 3]\n", prog);
}

}  // namespace

int main(int argc, char** argv) try {
    std::string model_dir;
    g2e::DualCardFlashNext::Options opt;
    std::string prompt = "Explain what Intel Gaudi2 is in 3 sentences.";
    int max_tokens = 128;
    float temperature = 0.0f;
    float top_p = 0.95f;
    int top_k = 20;
    bool raw_prompt = false;
    std::string dump_logits;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= argc) { usage(argv[0]); std::exit(2); }
            return argv[++i];
        };
        if (a == "--model-dir") model_dir = need();
        else if (a == "--stage0") opt.stage0_pack = need();
        else if (a == "--stage1") opt.stage1_pack = need();
        else if (a == "--ple-meta") opt.ple_meta_json = need();
        else if (a == "--pci0") opt.pci0 = need();
        else if (a == "--pci1") opt.pci1 = need();
        else if (a == "--max-ctx") opt.max_ctx = uint32_t(std::stoul(need()));
        else if (a == "--prompt") prompt = need();
        else if (a == "--max-tokens") max_tokens = std::stoi(need());
        else if (a == "--temperature") temperature = std::stof(need());
        else if (a == "--top-p") top_p = std::stof(need());
        else if (a == "--top-k") top_k = std::stoi(need());
        else if (a == "--populate-ple") opt.populate_ple = true;
        else if (a == "--verify-p2p") opt.verify_p2p = true;
        else if (a == "--serial-prefill") opt.overlap_prefill = false;
        else if (a == "--mtp") opt.mtp_pack = need();
        else if (a == "--mtp-k") opt.mtp_k = uint32_t(std::stoul(need()));
        else if (a == "--raw-prompt") raw_prompt = true;
        else if (a == "--dump-logits") dump_logits = need();
        else { usage(argv[0]); return 2; }
    }

    if (model_dir.empty() || opt.stage0_pack.empty() || opt.stage1_pack.empty()) {
        usage(argv[0]);
        return 2;
    }
    if (!opt.mtp_pack.empty() && (temperature > 1e-6f || !dump_logits.empty())) {
        throw std::invalid_argument("--mtp currently requires greedy decoding without --dump-logits");
    }

    g2e::Tokenizer tok(model_dir + "/tokenizer.json");
    std::string rendered = prompt;
    if (!raw_prompt) {
        std::ifstream tf(model_dir + "/chat_template.jinja");
        if (tf) {
            std::string src((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
            g2e::ChatTemplate tmpl(src);
            nlohmann::ordered_json vars;
            vars["messages"] = nlohmann::ordered_json::array({
                {{"role", "user"}, {"content", prompt}}
            });
            vars["add_generation_prompt"] = true;
            vars["enable_thinking"] = false;
            rendered = tmpl.render(vars);
        }
    }

    auto ids = tok.encode(rendered, true);
    if (ids.empty() || ids.size() > opt.max_ctx || max_tokens <= 0 ||
        ids.size() + uint64_t(max_tokens) - 1 > opt.max_ctx) {
        std::fprintf(stderr, "[CLI] Prompt and generation exceed --max-ctx, or token count is zero\n");
        return 2;
    }
    // Fork the rank 1 worker before initializing SynapseAI.
    auto engine = g2e::DualCardFlashNext::launch(opt);
    std::fprintf(stderr, "[CLI] Prompt tokens: %zu, generating up to %d tokens...\n", ids.size(), max_tokens);

    std::vector<float> logits(engine->vocab_size());
    const bool need_logits = (temperature > 1e-6f) || !dump_logits.empty();
    double pref_ms = 0.0, pref_p2p = 0.0, overlap_ms = 0.0;
    int32_t next_tok = engine->prefill(ids, need_logits ? logits.data() : nullptr,
                                       &pref_ms, &pref_p2p, &overlap_ms);

    if (!dump_logits.empty()) {
        std::ofstream out(dump_logits, std::ios::binary);
        out.write(reinterpret_cast<const char*>(logits.data()), std::streamsize(logits.size() * sizeof(float)));
        std::fprintf(stderr, "[CLI] Dumped %zu F32 logits to %s (argmax=%d, val=%.5f)\n",
                     logits.size(), dump_logits.c_str(), next_tok, logits[next_tok]);
    }

    std::mt19937_64 rng(42);
    if (temperature > 1e-6f) {
        next_tok = sample_logits(logits.data(), engine->vocab_size(), temperature, top_p, top_k, rng);
    }

    const int32_t eos0 = tok.token_id("<|im_end|>");
    const int32_t eos1 = tok.token_id("<|endoftext|>");

    g2e::Detokenizer detok(tok, true);
    std::string piece = detok.push(next_tok);
    std::fwrite(piece.data(), 1, piece.size(), stdout);
    std::fflush(stdout);

    double sum_s0 = 0.0, sum_p2p = 0.0, sum_s1 = 0.0;
    uint32_t pos = uint32_t(ids.size());
    int generated = 1;
    const auto t_dec0 = std::chrono::steady_clock::now();

    while (generated < max_tokens) {
        if (next_tok == eos0 || next_tok == eos1) break;
        double s0 = 0, p2p = 0, s1 = 0;
        if (!opt.mtp_pack.empty()) {
            const uint32_t rem = (max_tokens > generated) ? uint32_t(max_tokens - generated - 1) : 0u;
            const auto decoded = engine->decode_greedy(next_tok, pos, rem, eos0, eos1);
            pos += 1u + decoded.accepted_count;
            bool hit_eos = false;
            for (uint32_t i = 0; i < decoded.accepted_count; ++i) {
                const int32_t atok = decoded.accepted_tokens[i];
                ++generated;
                if (atok == eos0 || atok == eos1) { hit_eos = true; break; }
                const auto piece_a = detok.push(atok);
                std::fwrite(piece_a.data(), 1, piece_a.size(), stdout);
            }
            if (hit_eos) { std::fflush(stdout); break; }
            next_tok = decoded.next;
        } else {
            next_tok = engine->decode_step(next_tok, pos++, (temperature > 1e-6f) ? logits.data() : nullptr, &s0, &p2p, &s1);
        }
        if (temperature > 1e-6f) {
            next_tok = sample_logits(logits.data(), engine->vocab_size(), temperature, top_p, top_k, rng);
        }
        sum_s0 += s0; sum_p2p += p2p; sum_s1 += s1;
        generated++;
        if (next_tok == eos0 || next_tok == eos1) break;
        std::string s = detok.push(next_tok);
        std::fwrite(s.data(), 1, s.size(), stdout);
        std::fflush(stdout);
    }
    std::string tail = detok.flush();
    std::fwrite(tail.data(), 1, tail.size(), stdout);
    std::fprintf(stdout, "\n");

    const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
    const int dec_steps = generated - 1;
    if (!opt.mtp_pack.empty()) {
        std::fprintf(stderr, "[MTP] Accepted %llu/%llu proposed tokens, stage overlap=%.2f ms\n",
                     static_cast<unsigned long long>(engine->draft_accepted()),
                     static_cast<unsigned long long>(engine->draft_attempted()), engine->draft_overlap_ms());
    }
    const int dec_divisor = std::max(1, dec_steps);
    std::fprintf(stderr,
        "[PERF] Prefill: %zu tok in %.1f ms (%.1f tok/s, P2P=%.2f ms, stage overlap=%.2f ms)\n"
        "[PERF] Decode : %d tok in %.1f ms (%.2f tok/s | avg Stage0=%.2f ms, P2P=%.3f ms, Stage1=%.2f ms)\n",
        ids.size(), pref_ms, double(ids.size()) * 1000.0 / std::max(pref_ms, 1e-3), pref_p2p, overlap_ms,
        dec_steps, dec_ms, double(dec_steps) * 1000.0 / std::max(dec_ms, 1e-3),
        sum_s0 / dec_divisor, sum_p2p / dec_divisor, sum_s1 / dec_divisor);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "[CLI] %s\n", e.what());
    return 1;
}
