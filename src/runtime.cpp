#include "g2fn/runtime.hpp"

#include "gaudi2_direct/hcl/scal.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace g2e {

void check(synStatus status, const char* operation) {
    if (status == synSuccess) return;
    char description[256] = {};
    (void)synStatusGetBriefDescription(status, description, sizeof(description));
    throw std::runtime_error(std::string(operation) + ": " + description + " (Synapse status " +
                             std::to_string(status) + ")");
}

uint64_t dtype_bytes(DType type) {
    switch (type) {
        case DType::F32: case DType::I32: return 4;
        case DType::BF16: case DType::F16: case DType::I16: return 2;
        case DType::F8: case DType::I8: case DType::U8: return 1;
        case DType::I64: return 8;
    }
    throw std::invalid_argument("unknown dtype");
}

synDataType sdk_type(DType type) {
    switch (type) {
        case DType::F32: return syn_type_single;
        case DType::BF16: return syn_type_bf16;
        case DType::F16: return syn_type_fp16;
        case DType::F8: return syn_type_fp8_143;
        case DType::I32: return syn_type_int32;
        case DType::I64: return syn_type_int64;
        case DType::I16: return syn_type_int16;
        case DType::I8: return syn_type_int8;
        case DType::U8: return syn_type_uint8;
    }
    throw std::invalid_argument("unknown dtype");
}

const char* dtype_name(DType type) {
    switch (type) {
        case DType::F32: return "f32"; case DType::BF16: return "bf16"; case DType::F16: return "f16";
        case DType::F8: return "f8"; case DType::I32: return "i32"; case DType::I64: return "i64";
        case DType::I16: return "i16"; case DType::I8: return "i8"; case DType::U8: return "u8";
    }
    return "?";
}

namespace {
std::mutex lifecycle_mutex;
bool acquired = false;
void cleanup(synStatus status, const char* operation) noexcept {
    if (status != synSuccess) std::fprintf(stderr, "g2fn: cleanup %s failed (status %d)\n", operation, status);
}
void default_kernel_path() {
    std::string path;
    const char* existing = std::getenv("GC_KERNEL_PATH");
    path = existing && *existing ? existing : "/usr/lib/habanalabs/libtpc_kernels.so";
#ifdef G2E_TPC_LIB
    const char* override_lib = std::getenv("G2E_TPC_LIB");
    const std::string ours = override_lib ? override_lib : G2E_TPC_LIB;
    if (!ours.empty() && path.find(ours) == std::string::npos) path += ":" + ours;
#endif
    setenv("GC_KERNEL_PATH", path.c_str(), 1);
}
}  // namespace

namespace detail {
struct DeviceState {
    synDeviceId id = 0;
    int fd = -1;
    uint64_t global_hbm_alloc_base = 0;
    std::string pci_bus_id;

    explicit DeviceState(const std::string& pci_id) {
        std::lock_guard lock(lifecycle_mutex);
        if (acquired) throw std::logic_error("g2fn: one Device per process; copy the existing Device");
        default_kernel_path();
        check(synInitialize(), "synInitialize");
        try {
            if (!pci_id.empty()) {
                check(synDeviceAcquire(&id, pci_id.c_str()), "synDeviceAcquire(pci)");
                pci_bus_id = pci_id;
            } else {
                check(synDeviceAcquireByDeviceType(&id, synDeviceGaudi2), "synDeviceAcquireByDeviceType(Gaudi2)");
                char bus[64] = {};
                if (synDeviceGetPCIBusId(bus, sizeof(bus), id) == synSuccess) pci_bus_id = bus;
            }
            synDeviceInfoV2 info{};
            check(synDeviceGetInfoV2(id, &info), "synDeviceGetInfoV2");
            fd = int(info.fd);
            scal_handle_t scal = nullptr;
            if (scal_get_handle_from_fd(fd, &scal) == SCAL_SUCCESS && scal) {
                scal_pool_handle_t pool = nullptr;
                if (scal_get_pool_handle_by_name(scal, "global_hbm", &pool) == SCAL_SUCCESS && pool) {
                    scal_memory_pool_infoV2 pi{};
                    if (scal_pool_get_infoV2(pool, &pi) == SCAL_SUCCESS) {
                        global_hbm_alloc_base = pi.device_base_allocated_address;
                    }
                }
            }
        } catch (...) {
            cleanup(synDestroy(), "synDestroy");
            throw;
        }
        acquired = true;
    }
    ~DeviceState() {
        std::lock_guard lock(lifecycle_mutex);
        cleanup(synDeviceSynchronize(id), "synDeviceSynchronize");
        cleanup(synDeviceRelease(id), "synDeviceRelease");
        cleanup(synDestroy(), "synDestroy");
        acquired = false;
    }
};
}  // namespace detail

Device::Device(const std::string& pci_bus_id) : state_(std::make_shared<detail::DeviceState>(pci_bus_id)) {}
synDeviceId Device::id() const { return state_->id; }
int Device::fd() const { return state_->fd; }
uint64_t Device::global_hbm_alloc_base() const { return state_->global_hbm_alloc_base; }
const std::string& Device::pci_bus_id() const { return state_->pci_bus_id; }

DeviceInfo Device::info() const {
    DeviceInfo value;
    value.id = state_->id;
    value.fd = state_->fd;
    value.global_hbm_alloc_base = state_->global_hbm_alloc_base;
    value.pci_bus_id = state_->pci_bus_id;
    char name[256] = {}, driver[256] = {};
    check(synDeviceGetName(name, sizeof(name), state_->id), "synDeviceGetName");
    check(synDriverGetVersion(driver, sizeof(driver)), "synDriverGetVersion");
    check(synDeviceGetMemoryInfo(state_->id, &value.free_bytes, &value.total_bytes), "synDeviceGetMemoryInfo");
    value.name = name;
    value.driver = driver;
    return value;
}
void Device::synchronize() const { check(synDeviceSynchronize(state_->id), "synDeviceSynchronize"); }

namespace {
std::atomic<uint64_t> g_live{0}, g_peak{0};
}
DeviceMemory device_memory() { return {g_live.load(), g_peak.load()}; }

DeviceBuffer::DeviceBuffer(const Device& device, uint64_t bytes) : state_(device.state()), bytes_(bytes) {
    if (bytes) check(synDeviceMalloc(state_->id, bytes, 0, 0, &address_), "synDeviceMalloc");
    const uint64_t now = g_live += bytes;
    for (uint64_t p = g_peak.load(); now > p && !g_peak.compare_exchange_weak(p, now);) {}
}
DeviceBuffer::~DeviceBuffer() { reset(); }
void DeviceBuffer::reset() noexcept {
    if (address_) {
        cleanup(synDeviceFree(state_->id, address_, 0), "synDeviceFree");
        g_live -= bytes_;
        address_ = 0;
        bytes_ = 0;
    }
    state_.reset();
}
DeviceBuffer::DeviceBuffer(DeviceBuffer&& o) noexcept : state_(std::move(o.state_)), address_(o.address_), bytes_(o.bytes_) {
    o.address_ = 0; o.bytes_ = 0;
}
DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& o) noexcept {
    if (this != &o) { reset(); state_ = std::move(o.state_); address_ = o.address_; bytes_ = o.bytes_; o.address_ = 0; o.bytes_ = 0; }
    return *this;
}

HostBuffer::HostBuffer(const Device& device, uint64_t bytes) : state_(device.state()), bytes_(bytes) {
    if (bytes) check(synHostMalloc(state_->id, bytes, 0, &data_), "synHostMalloc");
}
HostBuffer::~HostBuffer() { reset(); }
void HostBuffer::reset() noexcept {
    if (data_) {
        cleanup(synHostFree(state_->id, data_, 0), "synHostFree");
        data_ = nullptr;
        bytes_ = 0;
    }
    state_.reset();
}
HostBuffer::HostBuffer(HostBuffer&& o) noexcept : state_(std::move(o.state_)), data_(o.data_), bytes_(o.bytes_) {
    o.data_ = nullptr; o.bytes_ = 0;
}
HostBuffer& HostBuffer::operator=(HostBuffer&& o) noexcept {
    if (this != &o) { reset(); state_ = std::move(o.state_); data_ = o.data_; bytes_ = o.bytes_; o.data_ = nullptr; o.bytes_ = 0; }
    return *this;
}

Stream::Stream(const Device& device) : state_(device.state()) {
    check(synStreamCreateGeneric(&handle_, state_->id, 0), "synStreamCreateGeneric");
}
Stream::~Stream() {
    if (handle_) cleanup(synStreamDestroy(handle_), "synStreamDestroy");
}
void Stream::synchronize() const { check(synStreamSynchronize(handle_), "synStreamSynchronize"); }
void Stream::wait(const Event& event) const { check(synStreamWaitEvent(handle_, event.handle(), 0), "synStreamWaitEvent"); }

void Stream::upload(const HostBuffer& src, uint64_t src_offset, const DeviceBuffer& dst, uint64_t dst_offset,
                    uint64_t bytes) const {
    if (bytes == 0) return;
    if (src_offset + bytes > src.size() || dst_offset + bytes > dst.size())
        throw std::out_of_range("g2fn stream upload out of bounds");
    check(synMemCopyAsync(handle_, reinterpret_cast<uint64_t>(src.data()) + src_offset, bytes,
                          dst.address() + dst_offset, HOST_TO_DRAM), "synMemCopyAsync(H2D)");
}
void Stream::download(const DeviceBuffer& src, uint64_t src_offset, const HostBuffer& dst, uint64_t dst_offset,
                      uint64_t bytes) const {
    if (bytes == 0) return;
    if (src_offset + bytes > src.size() || dst_offset + bytes > dst.size())
        throw std::out_of_range("g2fn stream download out of bounds");
    check(synMemCopyAsync(handle_, src.address() + src_offset, bytes,
                          reinterpret_cast<uint64_t>(dst.data()) + dst_offset, DRAM_TO_HOST), "synMemCopyAsync(D2H)");
}
void Stream::copy(const DeviceBuffer& src, uint64_t src_offset, const DeviceBuffer& dst, uint64_t dst_offset,
                  uint64_t bytes) const {
    if (bytes == 0) return;
    if (src_offset + bytes > src.size() || dst_offset + bytes > dst.size())
        throw std::out_of_range("g2fn stream copy out of bounds");
    check(synMemCopyAsync(handle_, src.address() + src_offset, bytes,
                          dst.address() + dst_offset, DRAM_TO_DRAM), "synMemCopyAsync(D2D)");
}
void Stream::p2p_push(uint64_t local_src_va, uint64_t remote_dst_va, uint64_t bytes) const {
    if (bytes == 0) return;
    check(synMemCopyAsync(handle_, local_src_va, bytes, remote_dst_va, DRAM_TO_DRAM), "synMemCopyAsync(P2P)");
}
void Stream::zero(const DeviceBuffer& dst, uint64_t offset, uint64_t bytes) const {
    if (bytes == 0) return;
    if (offset + bytes > dst.size()) throw std::out_of_range("g2fn stream zero out of bounds");
    check(synMemsetD8Async(dst.address() + offset, 0, bytes, handle_), "synMemsetD8Async");
}

Event::Event(const Device& device) : state_(device.state()) {
    check(synEventCreate(&handle_, state_->id, 0), "synEventCreate");
}
Event::~Event() {
    if (handle_) cleanup(synEventDestroy(handle_), "synEventDestroy");
}
void Event::record(const Stream& stream) {
    check(synEventRecord(handle_, stream.handle()), "synEventRecord");
    recorded_ = true;
}
void Event::synchronize() const { check(synEventSynchronize(handle_), "synEventSynchronize"); }
bool Event::ready() const {
    const synStatus s = synEventQuery(handle_);
    if (s == synSuccess) return true;
    if (s == synBusy) return false;
    check(s, "synEventQuery");
    return false;
}
double Event::elapsed_ms(const Event& start, const Event& end) {
    uint64_t ns = 0;
    check(synEventElapsedTime(&ns, start.handle_, end.handle_), "synEventElapsedTime");
    return double(ns) * 1e-6;
}

}  // namespace g2e
