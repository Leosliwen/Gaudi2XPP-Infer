#include "g2fn/ple_host.hpp"
#include "g2fn/numeric.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace g2e {

namespace {
float e4m3fn_to_f32(uint8_t v) {
    const int s = v >> 7;
    const int e = (v >> 3) & 15;
    const int m = v & 7;
    float x = 0.0f;
    if (e == 15 && m == 7) x = 0.0f;  // NaN guard
    else if (e == 0) x = (float(m) / 8.0f) * std::ldexp(1.0f, -6);
    else x = (1.0f + float(m) / 8.0f) * std::ldexp(1.0f, e - 7);
    return s ? -x : x;
}
}  // namespace

HostPleTable::MappedShard::MappedShard(MappedShard&& other) noexcept
    : map_base(std::exchange(other.map_base, nullptr)), map_len(other.map_len),
      data(other.data), rows(other.rows) {}

HostPleTable::MappedShard::~MappedShard() {
    if (map_base) ::munmap(map_base, map_len);
}

HostPleTable::HostPleTable(const std::string& meta_json_path, bool populate_ram, int threads, bool local_copy) {
    std::ifstream in(meta_json_path);
    if (!in) throw std::runtime_error("HostPleTable: cannot open " + meta_json_path);
    const auto j = nlohmann::json::parse(in);

    ngram_size_ = j.at("ngram_size").get<uint32_t>();
    heads_per_ngram_ = j.at("heads_per_ngram").get<uint32_t>();
    if (ngram_size_ < 2 || heads_per_ngram_ == 0 ||
        uint64_t(ngram_size_ - 1) * heads_per_ngram_ > std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("HostPleTable: invalid n-gram dimensions in " + meta_json_path);
    ngram_heads_ = (ngram_size_ - 1) * heads_per_ngram_;
    eos_token_id_ = j.at("eos_token_id").get<int32_t>();
    weight_scale_ = j.at("weight_scale").get<float>();
    multipliers_ = j.at("layer_multipliers").get<std::vector<int64_t>>();
    head_vocab_sizes_ = j.at("ngram_heads_vocab_sizes").get<std::vector<int64_t>>();
    head_offsets_ = j.at("ngram_heads_offsets").get<std::vector<int64_t>>();
    total_parts_ = j.at("split_ngram_parts").get<uint32_t>();
    if (!std::isfinite(weight_scale_) || weight_scale_ <= 0 || multipliers_.size() != ngram_size_ ||
        head_vocab_sizes_.size() != ngram_heads_ || head_offsets_.size() != ngram_heads_ ||
        std::any_of(head_vocab_sizes_.begin(), head_vocab_sizes_.end(), [](int64_t v) { return v <= 0; }) ||
        std::any_of(head_offsets_.begin(), head_offsets_.end(), [](int64_t v) { return v < 0; }))
        throw std::runtime_error("HostPleTable: invalid hash or scale metadata in " + meta_json_path);

    // Exact BF16 lookup table for F8_E4M3 * weight_scale (matching PyTorch dequantize to BF16)
    for (int v = 0; v < 256; ++v) {
        const float val = e4m3fn_to_f32(uint8_t(v)) * weight_scale_;
        lut_bf16_[v] = to_bf16(val);
    }

    const long page_sz = sysconf(_SC_PAGESIZE);
    const auto& shard_list = j.at("shards");
    if (page_sz <= 0)
        throw std::runtime_error("HostPleTable: failed to read the system page size");
    if (total_parts_ == 0 || !shard_list.is_array() || shard_list.size() != total_parts_)
        throw std::runtime_error("HostPleTable: incomplete PLE shard metadata in " + meta_json_path);
    shards_.resize(total_parts_);

    for (const auto& s : shard_list) {
        const uint32_t part = s.at("part").get<uint32_t>();
        const std::string path = s.at("path").get<std::string>();
        if (part >= total_parts_ || shards_[part].data)
            throw std::runtime_error("HostPleTable: invalid or duplicate PLE shard " + std::to_string(part));
        if (!s.value("present", false))
            throw std::runtime_error("HostPleTable: missing PLE shard " + std::to_string(part) + ": " + path);

        const uint64_t rows = s.at("rows").get<uint64_t>();
        const uint32_t dim = s.at("dim").get<uint32_t>();
        const uint64_t file_off = s.at("file_offset").get<uint64_t>();
        const uint64_t nbytes = s.at("bytes").get<uint64_t>();
        if (rows == 0 || dim == 0 || rows > std::numeric_limits<uint64_t>::max() / dim ||
            nbytes != rows * dim || uint64_t(ngram_heads_) * dim > std::numeric_limits<uint32_t>::max() ||
            (present_parts_ != 0 && (rows != rows_per_part_ || dim != head_dim_)))
            throw std::runtime_error("HostPleTable: invalid PLE shard shape in " + path);

        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0)
            throw std::runtime_error("HostPleTable: cannot open " + path + ": " + std::strerror(errno));
        struct stat st {};
        if (::fstat(fd, &st) < 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
            file_off > static_cast<uint64_t>(st.st_size) ||
            nbytes > static_cast<uint64_t>(st.st_size) - file_off) {
            ::close(fd);
            throw std::runtime_error("HostPleTable: PLE shard extent exceeds file bounds in " + path);
        }
        const uint64_t aligned_off = (file_off / uint64_t(page_sz)) * uint64_t(page_sz);
        const uint64_t delta = file_off - aligned_off;
        const size_t map_len = size_t(delta + nbytes);
        void* base = ::mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, off_t(aligned_off));
        const int map_error = errno;
        ::close(fd);
        if (base == MAP_FAILED)
            throw std::runtime_error("HostPleTable: mmap failed for " + path + ": " + std::strerror(map_error));
        ::madvise(base, map_len, local_copy ? MADV_SEQUENTIAL : MADV_RANDOM);
        shards_[part].map_base = base;
        shards_[part].map_len = map_len;
        shards_[part].data = static_cast<const uint8_t*>(base) + delta;
        shards_[part].rows = rows;
        rows_per_part_ = rows;
        head_dim_ = dim;
        present_parts_++;
    }

    if (populate_ram || local_copy) {
        const auto t0 = std::chrono::steady_clock::now();
        const int nthr = std::max(1, std::min(threads, int(present_parts_)));
        std::atomic<bool> failed = false;
        std::vector<std::jthread> pool;
        for (int tid = 0; tid < nthr; ++tid) {
            pool.emplace_back([&, tid] {
                volatile uint64_t sink = 0;
                for (uint32_t p = uint32_t(tid); p < total_parts_; p += uint32_t(nthr)) {
                    auto& shard = shards_[p];
                    if (local_copy) {
                        const size_t bytes = shard.rows * head_dim_;
                        void* mem = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                        if (mem == MAP_FAILED) {
                            failed = true;
                            continue;
                        }
                        ::madvise(mem, bytes, MADV_HUGEPAGE);
                        ::madvise(mem, bytes, MADV_DONTDUMP);
                        std::memcpy(mem, shard.data, bytes);
                        if (::mprotect(mem, bytes, PROT_READ) != 0) {
                            ::munmap(mem, bytes);
                            failed = true;
                            continue;
                        }
                        ::munmap(shard.map_base, shard.map_len);
                        shard.map_base = mem;
                        shard.map_len = bytes;
                        shard.data = static_cast<const uint8_t*>(mem);
                        continue;
                    }
                    const uint8_t* ptr = static_cast<const uint8_t*>(shards_[p].map_base);
                    const size_t len = shards_[p].map_len;
                    for (size_t off = 0; off < len; off += size_t(page_sz)) sink += ptr[off];
                }
                (void)sink;
            });
        }
        for (auto& t : pool) t.join();
        if (failed) throw std::runtime_error("PLE: could not create local resident copy");
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[PLE] %s %u/%u shards (%.2f GiB) in %.2fs\n",
                     local_copy ? "Copied to NUMA-bound anonymous RAM" : "Pre-faulted into Host RAM",
                     present_parts_, total_parts_,
                     double(present_parts_) * double(rows_per_part_ * head_dim_) / double(1ull << 30), sec);
    } else {
        std::fprintf(stderr, "[PLE] Mapped %u/%u shards (mmap on-demand, scale=%.8f)\n",
                     present_parts_, total_parts_, weight_scale_);
    }
    reset();
}

HostPleTable::~HostPleTable() = default;

void HostPleTable::reset() {
    prev_ctx_.assign(ngram_size_ - 1, eos_token_id_);
}

void HostPleTable::compute_ngram_ids(std::span<const int32_t> prev_ctx, std::span<const int32_t> input_ids,
                                     std::vector<int64_t>& out_ids) const {
    const size_t ctx_len = ngram_size_ - 1;
    const size_t S = input_ids.size();
    const size_t T = ctx_len + S;
    std::vector<int64_t> hist(T);
    for (size_t i = 0; i < ctx_len; ++i) hist[i] = (i < prev_ctx.size()) ? int64_t(prev_ctx[i]) : int64_t(eos_token_id_);
    for (size_t i = 0; i < S; ++i) hist[ctx_len + i] = int64_t(input_ids[i]);

    // Exact _shift_right_ignore_eos for shift = 0 .. ngram_size-1
    // previous_eos[t] = max index j < t where hist[j] == eos_token_id, or -1
    std::vector<int64_t> prev_eos(T, -1);
    int64_t last_eos = -1;
    for (size_t t = 0; t < T; ++t) {
        prev_eos[t] = last_eos;
        if (hist[t] == int64_t(eos_token_id_)) last_eos = int64_t(t);
    }

    auto shifted = [&](size_t shift, size_t t) -> int64_t {
        if (shift == 0) return hist[t];
        const int64_t seg_start = prev_eos[t] + 1;
        const int64_t pos_in_seg = int64_t(t) - seg_start;
        if (int64_t(t) >= int64_t(shift) && pos_in_seg >= int64_t(shift)) {
            return hist[t - shift];
        }
        return int64_t(eos_token_id_);
    };

    out_ids.resize(S * ngram_heads_);
    for (size_t i = 0; i < S; ++i) {
        const size_t t = ctx_len + i;
        const uint64_t m0 = uint64_t(shifted(0, t)) * uint64_t(multipliers_[0]);
        for (uint32_t ngram = 2; ngram <= ngram_size_; ++ngram) {
            uint64_t mixed = m0;
            for (uint32_t pos = 1; pos < ngram; ++pos) {
                mixed ^= uint64_t(shifted(pos, t)) * uint64_t(multipliers_[pos]);
            }
            // Note: all token_ids >= 0 and multipliers_ * vocab < 2^63, so signed int64 == uint64 (non-negative).
            const uint32_t h0 = (ngram - 2) * heads_per_ngram_;
            for (uint32_t h = 0; h < heads_per_ngram_; ++h) {
                const uint32_t gh = h0 + h;
                const int64_t rem = int64_t(mixed % uint64_t(head_vocab_sizes_[gh]));
                out_ids[i * ngram_heads_ + gh] = rem + head_offsets_[gh];
            }
        }
    }
}

void HostPleTable::advance_ctx(std::span<const int32_t> input_ids) {
    const size_t S = input_ids.size();
    if (S == 0) return;
    const size_t ctx_len = ngram_size_ - 1;
    if (S >= ctx_len) {
        for (size_t i = 0; i < ctx_len; ++i) prev_ctx_[i] = input_ids[S - ctx_len + i];
    } else {
        std::vector<int32_t> next(ctx_len);
        for (size_t i = 0; i < ctx_len - S; ++i) next[i] = prev_ctx_[i + S];
        for (size_t i = 0; i < S; ++i) next[ctx_len - S + i] = input_ids[i];
        prev_ctx_ = std::move(next);
    }
}

void HostPleTable::lookup(std::span<const int32_t> input_ids, uint16_t* out_bf16) {
    const size_t S = input_ids.size();
    if (S == 0) return;

    std::vector<int64_t> ids;
    compute_ngram_ids(prev_ctx_, input_ids, ids);

    // Update rolling prev_ctx_ (length = ngram_size_ - 1 = 2)
    const size_t ctx_len = ngram_size_ - 1;
    if (S >= ctx_len) {
        for (size_t i = 0; i < ctx_len; ++i) prev_ctx_[i] = input_ids[S - ctx_len + i];
    } else {
        std::vector<int32_t> next(ctx_len);
        for (size_t i = 0; i < ctx_len - S; ++i) next[i] = prev_ctx_[i + S];
        for (size_t i = 0; i < S; ++i) next[ctx_len - S + i] = input_ids[i];
        prev_ctx_ = std::move(next);
    }

    const uint32_t D = head_dim_;
    const uint32_t H = ngram_heads_;
    #pragma omp parallel for schedule(static) if(S >= 16)
    for (int64_t ii = 0; ii < int64_t(S); ++ii) {
        const size_t i = size_t(ii);
        uint16_t* row_out = out_bf16 + i * (H * D);
        for (uint32_t h = 0; h < H; ++h) {
            const uint64_t gid = uint64_t(ids[i * H + h]);
            const uint64_t part = gid / rows_per_part_;
            const uint64_t lrow = gid % rows_per_part_;
            uint16_t* dst = row_out + h * D;
            if (part >= total_parts_ || lrow >= shards_[part].rows)
                throw std::runtime_error("HostPleTable: hashed row is outside the PLE shards");
            const uint8_t* src = shards_[part].data + lrow * D;
            for (uint32_t d = 0; d < D; ++d) dst[d] = lut_bf16_[src[d]];
        }
    }
}

}  // namespace g2e
