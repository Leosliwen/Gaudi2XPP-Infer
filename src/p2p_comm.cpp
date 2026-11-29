#include "g2fn/p2p_comm.hpp"

#include <drm/habanalabs_accel.h>
#include <hlthunk.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <stdexcept>
#include <system_error>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <signal.h>
#include <sys/prctl.h>
#include <unistd.h>

namespace g2e {

namespace {
void send_fd_scm(int sock, int fd) {
    char dummy = 'P';
    struct iovec iov{&dummy, 1};
    char cmsg_buf[CMSG_SPACE(sizeof(int))] = {};
    struct msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf;
    msg.msg_controllen = sizeof(cmsg_buf);
    struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(cmsg), &fd, sizeof(int));
    if (::sendmsg(sock, &msg, MSG_NOSIGNAL) != 1) {
        throw std::system_error(errno, std::generic_category(), "P2P sendmsg(SCM_RIGHTS)");
    }
}

int recv_fd_scm(int sock) {
    char dummy = 0;
    struct iovec iov{&dummy, 1};
    char cmsg_buf[CMSG_SPACE(sizeof(int))] = {};
    struct msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf;
    msg.msg_controllen = sizeof(cmsg_buf);
    const auto n = ::recvmsg(sock, &msg, MSG_CMSG_CLOEXEC);
    if (n < 0) throw std::system_error(errno, std::generic_category(), "P2P recvmsg(SCM_RIGHTS)");
    if (n == 0) throw std::runtime_error("P2P worker exited before sending DMA-BUF");
    struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    if (!cmsg || cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS ||
        cmsg->cmsg_len != CMSG_LEN(sizeof(int)) || (msg.msg_flags & MSG_CTRUNC)) {
        throw std::runtime_error("P2P recvmsg: invalid DMA-BUF message");
    }
    int fd = -1;
    std::memcpy(&fd, CMSG_DATA(cmsg), sizeof(int));
    return fd;
}

uint64_t map_dmabuf_va(int dev_fd, int dmabuf_fd, uint64_t size) {
    union hl_mem_args args{};
    args.in.op = HL_MEM_OP_REG_DMABUF_FD;
    args.in.reg_dmabuf_fd.fd = uint64_t(dmabuf_fd);
    args.in.reg_dmabuf_fd.length = size;
    if (::ioctl(dev_fd, DRM_IOCTL_HL_MEMORY, &args) != 0) {
        throw std::system_error(errno, std::generic_category(), "P2P HL_MEM_OP_REG_DMABUF_FD");
    }
    return args.out.device_virt_addr;
}
}  // namespace

std::unique_ptr<P2PChannel> P2PChannel::fork_cluster(uint64_t p2p_buf_bytes) {
    auto ch = std::unique_ptr<P2PChannel>(new P2PChannel());
    ch->p2p_bytes_ = (p2p_buf_bytes + 4095ULL) & ~4095ULL;

    void* mem = ::mmap(nullptr, sizeof(P2PMailbox), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) throw std::runtime_error("P2P mmap shared mailbox failed");
    ch->mb_ = new (mem) P2PMailbox();

    int sv[2] = {-1, -1};
    if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) != 0) throw std::runtime_error("P2P socketpair failed");

    const pid_t parent = ::getpid();
    const pid_t pid = ::fork();
    if (pid < 0) {
        const int err = errno;
        ::close(sv[0]);
        ::close(sv[1]);
        throw std::system_error(err, std::generic_category(), "P2P fork");
    }
    if (pid == 0) {
        if (::prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || ::getppid() != parent) ::_exit(1);
        ::close(sv[0]);
        ch->rank_ = 1;
        ch->sock_fd_ = sv[1];
    } else {
        ::close(sv[1]);
        ch->rank_ = 0;
        ch->child_pid_ = pid;
        ch->sock_fd_ = sv[0];
    }
    return ch;
}

P2PChannel::~P2PChannel() {
    if (rank_ == 0) {
        rank0_shutdown();
        if (child_pid_ > 0) {
            if (!stopped_) ::kill(child_pid_, SIGKILL);
            int status = 0;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            for (;;) {
                const pid_t rc = ::waitpid(child_pid_, &status, WNOHANG);
                if (rc == child_pid_ || (rc < 0 && errno != EINTR)) break;
                if (std::chrono::steady_clock::now() >= deadline) {
                    ::kill(child_pid_, SIGKILL);
                    while (::waitpid(child_pid_, &status, 0) < 0 && errno == EINTR) {}
                    break;
                }
                ::usleep(1000);
            }
        }
    }
    if (exported_dmabuf_fd_ >= 0) ::close(exported_dmabuf_fd_);
    rx_buf_raw_.reset();
    if (sock_fd_ >= 0) ::close(sock_fd_);
    if (mb_) ::munmap(mb_, sizeof(P2PMailbox));
}

void P2PChannel::unmap_peer() noexcept {
    if (remote_rx_va_ && dev_fd_ >= 0) {
        const int status = hlthunk_memory_unmap(dev_fd_, remote_rx_va_);
        if (status != 0) std::fprintf(stderr, "[P2P Rank0] Peer DMA-BUF unmap returned %d\n", status);
        remote_rx_va_ = 0;
    }
    if (imported_dmabuf_fd_ >= 0) {
        ::close(imported_dmabuf_fd_);
        imported_dmabuf_fd_ = -1;
    }
}

void P2PChannel::check_worker() const {
    if (mb_->error_flag.load(std::memory_order_acquire)) {
        throw std::runtime_error(std::string("P2P Rank1 error: ") + mb_->error_msg);
    }
    pollfd end{sock_fd_, 0, 0};
    if (::poll(&end, 1, 0) > 0 && (end.revents & (POLLHUP | POLLERR | POLLNVAL))) {
        // Check the mailbox again after observing socket teardown.
        if (mb_->error_flag.load(std::memory_order_acquire)) {
            throw std::runtime_error(std::string("P2P Rank1 error: ") + mb_->error_msg);
        }
        throw std::runtime_error("P2P Rank1 process exited");
    }
}

void P2PChannel::init_device_channel(const Device& dev) {
    dev_fd_ = dev.fd();
    if (rank_ == 1) {
        const uint64_t alloc_base = dev.global_hbm_alloc_base();
        if (!alloc_base) throw std::runtime_error("P2P Rank1: global_hbm_alloc_base is 0");
        rx_buf_raw_ = std::make_unique<DeviceBuffer>(dev, p2p_bytes_ + 4096ULL);
        const uint64_t raw_va = rx_buf_raw_->address();
        rx_aligned_va_ = (raw_va + 4095ULL) & ~4095ULL;
        rx_aligned_offset_ = rx_aligned_va_ - raw_va;
        if (rx_aligned_va_ < alloc_base) throw std::runtime_error("P2P Rank1: rx_va < global_hbm_alloc_base");
        exported_dmabuf_fd_ = hlthunk_device_mapped_memory_export_dmabuf_fd(
            dev_fd_, alloc_base, p2p_bytes_, rx_aligned_va_ - alloc_base, O_RDWR | O_CLOEXEC);
        if (exported_dmabuf_fd_ < 0) {
            throw std::runtime_error("P2P Rank1: export_dmabuf_fd failed rc=" + std::to_string(exported_dmabuf_fd_));
        }
        send_fd_scm(sock_fd_, exported_dmabuf_fd_);
        std::fprintf(stderr, "[P2P Rank1] Exported %.2f MiB HBM rx_va=0x%lx (off=0x%lx, dmabuf_fd=%d)\n",
                     double(p2p_bytes_) / (1 << 20), (unsigned long)rx_aligned_va_,
                     (unsigned long)(rx_aligned_va_ - alloc_base), exported_dmabuf_fd_);
    } else {
        pollfd msg{sock_fd_, POLLIN, 0};
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(10);
        for (;;) {
            const int rc = ::poll(&msg, 1, 100);
            if (rc < 0 && errno != EINTR) {
                throw std::system_error(errno, std::generic_category(), "P2P poll DMA-BUF");
            }
            check_worker();
            if (rc > 0 && (msg.revents & POLLIN)) break;
            if (std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error("P2P Rank1 DMA-BUF startup timed out");
            }
        }
        imported_dmabuf_fd_ = recv_fd_scm(sock_fd_);
        remote_rx_va_ = map_dmabuf_va(dev_fd_, imported_dmabuf_fd_, p2p_bytes_);
        if (!remote_rx_va_) throw std::runtime_error("P2P Rank0: map_dmabuf_va returned 0");
        std::fprintf(stderr, "[P2P Rank0] Mapped peer Card1 HBM dmabuf -> remote_va=0x%lx (%.2f MiB, PCIe P2P ready)\n",
                     (unsigned long)remote_rx_va_, double(p2p_bytes_) / (1 << 20));
    }
}

void P2PChannel::post(const P2PRequest& request) {
    if (pending_seq_) throw std::logic_error("P2P rank0 already has a request in flight");
    check_worker();
    mb_->request = request;
    pending_seq_ = mb_->req_seq.fetch_add(1, std::memory_order_release) + 1;
}

double P2PChannel::rank0_submit(const Stream& stream, uint64_t local_src_va, const P2PRequest& request,
                              std::span<const int32_t> mtp_tokens) {
    if (pending_seq_) throw std::logic_error("P2P peer buffer still in use");
    if (request.bytes == 0 || request.bytes > p2p_bytes_) {
        throw std::out_of_range("P2P transfer size exceeds peer buffer bounds");
    }
    if (!remote_rx_va_) throw std::runtime_error("P2P peer buffer is not mapped");
    check_worker();
    const auto start = std::chrono::steady_clock::now();
    stream.p2p_push(local_src_va, remote_rx_va_, request.bytes);
    stream.synchronize();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    if (mtp_tokens.size() > std::size(mb_->mtp_tokens)) throw std::out_of_range("PP MTP token metadata overflow");
    if (!mtp_tokens.empty()) std::memcpy(mb_->mtp_tokens, mtp_tokens.data(), mtp_tokens.size_bytes());
    post(request);
    return ms;
}

void P2PChannel::rank0_wait(const std::atomic<uint64_t>& seq) {
    if (!pending_seq_) throw std::logic_error("P2P rank0 has no pending request");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(5);
    uint32_t spins = 0;
    while (seq.load(std::memory_order_acquire) < pending_seq_) {
        if (mb_->error_flag.load(std::memory_order_acquire)) {
            pending_seq_ = 0;
            throw std::runtime_error(std::string("P2P Rank1 error: ") + mb_->error_msg);
        }
        if (++spins > 50000) {
            check_worker();
            if (std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error("P2P Rank1 request timed out");
            }
            ::usleep(20);
        }
    }
}

uint32_t P2PChannel::rank0_wait_verify() {
    rank0_wait(mb_->verify_seq);
    return mb_->verify_accepted;
}

P2PResult P2PChannel::rank0_collect() {
    rank0_wait(mb_->done_seq);
    pending_seq_ = 0;
    if (mb_->error_flag.load(std::memory_order_acquire)) {
        throw std::runtime_error(std::string("P2P Rank1 error: ") + mb_->error_msg);
    }
    return mb_->result;
}

void P2PChannel::rank0_reset() {
    if (pending_seq_) rank0_collect();
    post({.cmd = P2PCmd::RESET_KV});
    rank0_collect();
}

void P2PChannel::rank0_save_cp(uint32_t slot, uint32_t pos) {
    if (pending_seq_) rank0_collect();
    post({.cmd = P2PCmd::SAVE_CP, .pos = pos, .seq_len = slot});
    rank0_collect();
}

void P2PChannel::rank0_restore_cp(uint32_t slot) {
    if (pending_seq_) rank0_collect();
    post({.cmd = P2PCmd::RESTORE_CP, .seq_len = slot});
    rank0_collect();
}

void P2PChannel::rank0_control(const P2PRequest& request, const std::function<void()>& local) {
    if (pending_seq_) rank0_collect();
    post(request);
    try {
        if (local) local();
    } catch (...) {
        rank0_collect();
        throw;
    }
    rank0_collect();
}

void P2PChannel::rank0_shutdown() noexcept {
    if (!remote_rx_va_) {
        unmap_peer();
        return;
    }
    try {
        if (pending_seq_) rank0_collect();
        unmap_peer();
        post({.cmd = P2PCmd::SHUTDOWN});
        rank0_collect();
        stopped_ = true;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[P2P Rank0] Worker shutdown: %s\n", e.what());
        unmap_peer();
    }
}

P2PRequest P2PChannel::rank1_wait_cmd() {
    const uint64_t want = last_seq_ + 1;
    uint32_t spins = 0;
    while (mb_->req_seq.load(std::memory_order_acquire) < want) {
        if (++spins > 50000) ::usleep(20);
    }
    last_seq_ = want;
    return mb_->request;
}

void P2PChannel::rank1_signal_verify(uint32_t accepted) {
    mb_->verify_accepted = accepted;
    mb_->verify_seq.store(last_seq_, std::memory_order_release);
}

void P2PChannel::rank1_signal_done(P2PResult result) {
    mb_->result = result;
    mb_->done_seq.store(last_seq_, std::memory_order_release);
}

namespace {
uint8_t test_byte(uint64_t i, uint64_t bytes) {
    return static_cast<uint8_t>((i * 73) ^ (i >> 8) ^ (bytes >> 10) ^ 0x5a);
}
}  // namespace

void P2PChannel::rank0_verify(const Device& dev, const Stream& stream, uint64_t bytes) {
    HostBuffer input(dev, bytes);
    DeviceBuffer src(dev, bytes);
    auto* data = input.as<uint8_t>();
    for (uint64_t i = 0; i < bytes; ++i) data[i] = test_byte(i, bytes);
    stream.upload(input, 0, src, 0, bytes);
    stream.synchronize();
    const double ms = rank0_submit(stream, src.address(), {.cmd = P2PCmd::VERIFY, .bytes = bytes});
    rank0_collect();
    std::fprintf(stderr, "[P2P VERIFY] %llu bytes HBM0 -> HBM1, exact match, copy %.3f ms\n",
                 static_cast<unsigned long long>(bytes), ms);
}

void P2PChannel::rank1_verify(const Device& dev, const Stream& stream, uint64_t bytes) {
    if (bytes == 0 || bytes > p2p_bytes_) throw std::out_of_range("P2P verify size out of bounds");
    HostBuffer result(dev, bytes);
    stream.download(*rx_buf_raw_, rx_aligned_offset_, result, 0, bytes);
    stream.synchronize();
    const auto* data = result.as<uint8_t>();
    for (uint64_t i = 0; i < bytes; ++i) {
        if (data[i] != test_byte(i, bytes)) {
            throw std::runtime_error("P2P verification failed at byte " + std::to_string(i));
        }
    }
    rank1_signal_done();
}

void P2PChannel::rank1_signal_error(const std::string& msg) {
    std::snprintf(mb_->error_msg, sizeof(mb_->error_msg), "%s", msg.c_str());
    mb_->error_flag.store(1, std::memory_order_release);
    mb_->done_seq.store(last_seq_, std::memory_order_release);
}

}  // namespace g2e
