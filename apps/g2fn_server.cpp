#include "g2fn/flash_next.hpp"
#include "g2fn/qwen3_parser.hpp"
#include "g2fn/tokenizer.hpp"

#include <httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;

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
        "          [--host 0.0.0.0] [--port 8000] [--served-model-name NAME]\n"
        "          [--pci0 0000:02:00.0] [--pci1 0000:03:00.0] [--max-ctx 8192] [--populate-ple] [--verify-p2p] [--mtp PATH]\n", prog);
}

}  // namespace

int main(int argc, char** argv) try {
    std::string model_dir;
    std::string host = "0.0.0.0";
    int port = 8000;
    std::string served_name = "Qwen3.8-Flash-Next-FP8";
    g2e::DualCardFlashNext::Options opt;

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
        else if (a == "--host") host = need();
        else if (a == "--port") port = std::stoi(need());
        else if (a == "--served-model-name") served_name = need();
        else if (a == "--pci0") opt.pci0 = need();
        else if (a == "--pci1") opt.pci1 = need();
        else if (a == "--max-ctx") opt.max_ctx = uint32_t(std::stoul(need()));
        else if (a == "--populate-ple") opt.populate_ple = true;
        else if (a == "--verify-p2p") opt.verify_p2p = true;
        else if (a == "--mtp") opt.mtp_pack = need();
        else { usage(argv[0]); return 2; }
    }

    if (model_dir.empty() || opt.stage0_pack.empty() || opt.stage1_pack.empty()) {
        usage(argv[0]);
        return 2;
    }

    auto engine = g2e::DualCardFlashNext::launch(opt);
    g2e::Tokenizer tok(model_dir + "/tokenizer.json");
    std::unique_ptr<g2e::ChatTemplate> tmpl;
    {
        std::ifstream tf(model_dir + "/chat_template.jinja");
        if (tf) {
            std::string src((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
            tmpl = std::make_unique<g2e::ChatTemplate>(src);
        }
    }

    const int32_t eos0 = tok.token_id("<|im_end|>");
    const int32_t eos1 = tok.token_id("<|endoftext|>");
    std::mutex engine_mu;
    std::vector<float> logits(engine->vocab_size());
    const auto log_drafts = [&](uint64_t before_proposed, uint64_t before_accepted) {
        if (opt.mtp_pack.empty()) return;
        std::fprintf(stderr, "[MTP] accepted=%llu proposed=%llu\n",
                     static_cast<unsigned long long>(engine->draft_accepted() - before_accepted),
                     static_cast<unsigned long long>(engine->draft_attempted() - before_proposed));
    };

    httplib::Server svr;

    svr.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        res.set_content("{\"status\":\"ok\"}", "application/json");
    });

    svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        json j = {
            {"object", "list"},
            {"data", json::array({
                {{"id", served_name}, {"object", "model"}, {"created", std::time(nullptr)}, {"owned_by", "gaudiinfer-flashnext"}}
            })}
        };
        res.set_content(j.dump(), "application/json");
    });

    svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        nlohmann::ordered_json body;
        try {
            body = nlohmann::ordered_json::parse(req.body);
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"error", e.what()}}).dump(), "application/json");
            return;
        }

        auto get_bool = [&](const char* k, bool def) {
            return (body.contains(k) && body[k].is_boolean()) ? body[k].get<bool>() : def;
        };
        auto get_int = [&](const char* k, int def) {
            return (body.contains(k) && body[k].is_number()) ? body[k].get<int>() : def;
        };
        auto get_float = [&](const char* k, float def) {
            return (body.contains(k) && body[k].is_number()) ? body[k].get<float>() : def;
        };

        const bool stream = get_bool("stream", false);
        int req_max_tokens = get_int("max_tokens", get_int("max_completion_tokens", 4096));
        if (req_max_tokens <= 0) req_max_tokens = 4096;
        const float temperature = get_float("temperature", opt.mtp_pack.empty() ? 0.6f : 0.0f);
        const float top_p = get_float("top_p", 0.95f);
        const int top_k = get_int("top_k", 20);
        bool enable_thinking = true;
        if (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object() &&
            body["chat_template_kwargs"].contains("enable_thinking") &&
            body["chat_template_kwargs"]["enable_thinking"].is_boolean()) {
            enable_thinking = body["chat_template_kwargs"]["enable_thinking"].get<bool>();
        }
        bool include_usage = false;
        if (body.contains("stream_options") && body["stream_options"].is_object() &&
            body["stream_options"].contains("include_usage") && body["stream_options"]["include_usage"].is_boolean()) {
            include_usage = body["stream_options"]["include_usage"].get<bool>();
        }
        nlohmann::ordered_json tools = (body.contains("tools") && !body["tools"].is_null()) ? body["tools"] : nlohmann::ordered_json();

        // Normalize OpenAI messages (flatten array-of-parts content & handle null content)
        nlohmann::ordered_json messages = body.at("messages");
        for (auto& m : messages) {
            if (!m.contains("content") || m["content"].is_null()) {
                m["content"] = "";
            } else if (m["content"].is_array()) {
                std::string flat;
                for (const auto& part : m["content"]) {
                    if (part.is_object() && part.value("type", "") == "text" && part.contains("text") && part["text"].is_string()) {
                        flat += part["text"].get<std::string>();
                    }
                }
                m["content"] = flat;
            }
            // Normalize tool_calls arguments from JSON string -> object for Qwen chat template if needed
            if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                for (auto& tc : m["tool_calls"]) {
                    if (tc.contains("function") && tc["function"].is_object() &&
                        tc["function"].contains("arguments") && tc["function"]["arguments"].is_string()) {
                        try {
                            tc["function"]["arguments"] = nlohmann::ordered_json::parse(tc["function"]["arguments"].get<std::string>());
                        } catch (...) {}
                    }
                }
            }
        }

        std::string prompt;
        try {
            if (tmpl) {
                nlohmann::ordered_json vars;
                vars["messages"] = messages;
                if (!tools.is_null() && !tools.empty()) vars["tools"] = tools;
                vars["add_generation_prompt"] = true;
                vars["enable_thinking"] = enable_thinking;
                prompt = tmpl->render(vars);
            } else {
                for (const auto& m : messages) prompt += m.value("content", "") + "\n";
            }
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"error", {{"message", std::string("chat_template render failed: ") + e.what()}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
            return;
        }

        const auto ids = tok.encode(prompt, true);
        if (ids.empty() || ids.size() >= engine->max_context()) {
            res.status = 400;
            res.set_content(json({{"error", {{"message", "Prompt tokens (" + std::to_string(ids.size()) + ") exceed server max_ctx (" + std::to_string(engine->max_context()) + ")"}, {"type", "invalid_request_error"}}}}).dump(),
                            "application/json");
            return;
        }
        const int max_tokens = std::min<int>(req_max_tokens, int(engine->max_context() - ids.size()));
        const std::string cid = g2e::random_id("chatcmpl-", 24);
        const int64_t created = std::time(nullptr);

        if (!stream) {
            std::lock_guard lock(engine_mu);
            const auto before_proposed = engine->draft_attempted();
            const auto before_accepted = engine->draft_accepted();
            std::mt19937_64 rng(uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()));
            const bool sampled = (temperature > 1e-6f);
            uint32_t cached_toks = 0;
            double pref_ms = 0.0;
            int32_t next_tok = engine->prefill_cached(ids, sampled ? logits.data() : nullptr, &cached_toks, &pref_ms);
            if (sampled) next_tok = sample_logits(logits.data(), engine->vocab_size(), temperature, top_p, top_k, rng);

            const auto t_dec0 = std::chrono::steady_clock::now();
            g2e::Detokenizer detok(tok, true);
            g2e::Qwen3Parser parser(true, enable_thinking, tools);
            std::string content, reasoning;
            std::vector<g2e::ToolCallOut> tcalls;
            uint32_t pos = uint32_t(ids.size());
            int comp_toks = 0;
            std::string finish = "length";

            auto emit_token = [&](int32_t token) {
                if (token == eos0 || token == eos1) { finish = "stop"; return false; }
                ++comp_toks;
                auto d = parser.feed(detok.push(token), false);
                content += d.content;
                reasoning += d.reasoning;
                tcalls.insert(tcalls.end(), d.tool_calls.begin(), d.tool_calls.end());
                return true;
            };
            while (comp_toks < max_tokens && emit_token(next_tok)) {
                if (comp_toks >= max_tokens || pos >= opt.max_ctx - 1) break;
                if (!sampled && !opt.mtp_pack.empty()) {
                    const bool room = max_tokens - comp_toks >= 2 && opt.max_ctx - pos >= 3;
                    const auto decoded = engine->decode_greedy(next_tok, pos++, room);
                    next_tok = decoded.next;
                    if (decoded.accepted >= 0) {
                        ++pos;
                        if (!emit_token(decoded.accepted)) break;
                    }
                } else {
                    next_tok = engine->decode_step(next_tok, pos++, sampled ? logits.data() : nullptr);
                    if (sampled) next_tok = sample_logits(logits.data(), engine->vocab_size(), temperature, top_p, top_k, rng);
                }
            }
            engine->checkpoint_current();
            log_drafts(before_proposed, before_accepted);
            const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
            const uint32_t new_prompt = uint32_t(ids.size()) - cached_toks;
            std::fprintf(stderr, "[REQ] non-stream prompt=%zu (cached=%u, new=%u) prefill=%.1f ms (%.1f tok/s) | decode=%d tok in %.1f ms (%.1f tok/s)\n",
                         ids.size(), cached_toks, new_prompt, pref_ms, double(new_prompt) * 1000.0 / std::max(pref_ms, 1e-3),
                         comp_toks, dec_ms, double(std::max(comp_toks - 1, 0)) * 1000.0 / std::max(dec_ms, 1e-3));

            auto df = parser.feed(detok.flush(), true);
            content += df.content;
            reasoning += df.reasoning;
            tcalls.insert(tcalls.end(), df.tool_calls.begin(), df.tool_calls.end());
            if (!tcalls.empty()) finish = "tool_calls";

            json msg = {{"role", "assistant"}, {"content", content}};
            if (!reasoning.empty()) msg["reasoning_content"] = reasoning;
            if (!tcalls.empty()) {
                json arr = json::array();
                for (const auto& tc : tcalls) {
                    arr.push_back({{"id", tc.id}, {"type", "function"},
                                   {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}});
                }
                msg["tool_calls"] = arr;
            }
            json resp = {
                {"id", cid}, {"object", "chat.completion"}, {"created", created}, {"model", served_name},
                {"choices", json::array({{{"index", 0}, {"message", msg}, {"finish_reason", finish}}})},
                {"usage", {{"prompt_tokens", ids.size()}, {"completion_tokens", comp_toks},
                           {"total_tokens", ids.size() + comp_toks},
                           {"prompt_tokens_details", {{"cached_tokens", cached_toks}}}}}
            };
            res.set_content(resp.dump(), "application/json");
        } else {
            res.set_header("Cache-Control", "no-cache");
            res.set_header("X-Accel-Buffering", "no");
            res.set_chunked_content_provider("text/event-stream", [&, ids, cid, created, max_tokens, temperature, top_p, top_k, enable_thinking, tools, include_usage](size_t, httplib::DataSink& sink) {
                std::lock_guard lock(engine_mu);
                const auto before_proposed = engine->draft_attempted();
                const auto before_accepted = engine->draft_accepted();
                std::mt19937_64 rng(uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()));
                const bool sampled = (temperature > 1e-6f);
                uint32_t cached_toks = 0;
                double pref_ms = 0.0;
                bool client_gone = false;
                auto check_cancel = [&]() -> bool {
                    if (sink.is_writable && !sink.is_writable()) { client_gone = true; return true; }
                    return false;
                };
                int32_t next_tok = engine->prefill_cached(ids, sampled ? logits.data() : nullptr,
                                                          &cached_toks, &pref_ms, nullptr, nullptr, check_cancel);
                if (client_gone || next_tok < 0) {
                    std::fprintf(stderr, "[REQ] stream client disconnected during prefill (prompt=%zu, cached=%u)\n",
                                 ids.size(), cached_toks);
                    return false;
                }
                if (sampled) next_tok = sample_logits(logits.data(), engine->vocab_size(), temperature, top_p, top_k, rng);

                auto send_chunk = [&](const json& delta, const json& finish_reason) -> bool {
                    json c = {
                        {"id", cid}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", served_name},
                        {"choices", json::array({{{"index", 0}, {"delta", delta}, {"finish_reason", finish_reason}}})}
                    };
                    std::string line = "data: " + c.dump() + "\n\n";
                    if (!sink.write(line.data(), line.size())) { client_gone = true; return false; }
                    return true;
                };

                if (!send_chunk({{"role", "assistant"}}, nullptr)) return false;
                const auto t_dec0 = std::chrono::steady_clock::now();
                g2e::Detokenizer detok(tok, true);
                g2e::Qwen3Parser parser(true, enable_thinking, tools);
                uint32_t pos = uint32_t(ids.size());
                std::string finish = "length";

                auto emit_delta = [&](const g2e::ParserDelta& d) -> bool {
                    if (d.empty()) return true;
                    json dj = json::object();
                    if (!d.reasoning.empty()) dj["reasoning_content"] = d.reasoning;
                    if (!d.content.empty()) dj["content"] = d.content;
                    if (!d.tool_calls.empty()) {
                        json arr = json::array();
                        int idx = 0;
                        for (const auto& tc : d.tool_calls) {
                            arr.push_back({{"index", idx++}, {"id", tc.id}, {"type", "function"},
                                           {"function", {{"name", tc.name}, {"arguments", tc.arguments}}}});
                        }
                        dj["tool_calls"] = arr;
                    }
                    return send_chunk(dj, nullptr);
                };

                int comp_toks = 0;
                auto emit_token = [&](int32_t token) {
                    if (token == eos0 || token == eos1) { finish = "stop"; return false; }
                    ++comp_toks;
                    return emit_delta(parser.feed(detok.push(token), false));
                };
                while (comp_toks < max_tokens && emit_token(next_tok)) {
                    if (comp_toks >= max_tokens || pos >= opt.max_ctx - 1) break;
                    if (sink.is_writable && !sink.is_writable()) { client_gone = true; break; }
                    if (!sampled && !opt.mtp_pack.empty()) {
                        const bool room = max_tokens - comp_toks >= 2 && opt.max_ctx - pos >= 3;
                        const auto decoded = engine->decode_greedy(next_tok, pos++, room);
                        next_tok = decoded.next;
                        if (decoded.accepted >= 0) {
                            ++pos;
                            if (!emit_token(decoded.accepted)) break;
                        }
                    } else {
                        next_tok = engine->decode_step(next_tok, pos++, sampled ? logits.data() : nullptr);
                        if (sampled) next_tok = sample_logits(logits.data(), engine->vocab_size(), temperature, top_p, top_k, rng);
                    }
                }
                engine->checkpoint_current();
                log_drafts(before_proposed, before_accepted);
                const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
                const uint32_t new_prompt = uint32_t(ids.size()) - cached_toks;
                std::fprintf(stderr, "[REQ] stream prompt=%zu (cached=%u, new=%u) prefill=%.1f ms (%.1f tok/s) | decode=%d tok in %.1f ms (%.1f tok/s)%s\n",
                             ids.size(), cached_toks, new_prompt, pref_ms, double(new_prompt) * 1000.0 / std::max(pref_ms, 1e-3),
                             comp_toks, dec_ms, double(std::max(comp_toks - 1, 0)) * 1000.0 / std::max(dec_ms, 1e-3),
                             client_gone ? " [ABORTED]" : "");
                if (client_gone) return false;

                emit_delta(parser.feed(detok.flush(), true));
                if (parser.tool_calls_seen() > 0) finish = "tool_calls";
                send_chunk(json::object(), finish);
                if (include_usage) {
                    json u = {
                        {"id", cid}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", served_name},
                        {"choices", json::array()},
                        {"usage", {{"prompt_tokens", ids.size()}, {"completion_tokens", comp_toks},
                                   {"total_tokens", ids.size() + comp_toks},
                                   {"prompt_tokens_details", {{"cached_tokens", cached_toks}}}}}
                    };
                    std::string uline = "data: " + u.dump() + "\n\n";
                    sink.write(uline.data(), uline.size());
                }
                const std::string done = "data: [DONE]\n\n";
                sink.write(done.data(), done.size());
                sink.done();
                return true;
            });
        }
    });

    std::fprintf(stderr, "[SERVER] GaudiInfer-FlashNext listening on http://%s:%d (model=%s, 2-card PP + PCIe P2P)\n",
                 host.c_str(), port, served_name.c_str());
    svr.listen(host, port);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "[SERVER] %s\n", e.what());
    return 1;
}
