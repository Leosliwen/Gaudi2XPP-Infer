#pragma once

#include <synapse_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace g2e {

enum class DType { F32, BF16, F16, F8, I32, I64, I16, I8, U8 };

uint64_t dtype_bytes(DType type);
synDataType sdk_type(DType type);
const char* dtype_name(DType type);
void check(synStatus status, const char* operation);

struct DeviceInfo {
    synDeviceId id = 0;
    int fd = -1;
    uint64_t global_hbm_alloc_base = 0;
    std::string pci_bus_id;
    std::string name;
    std::string driver;
    uint64_t free_bytes = 0, total_bytes = 0;
};

namespace detail {
struct DeviceState;
}

class Device {
public:
    // If pci_bus_id is non-empty (e.g. "0000:02:00.0"), acquires that specific Gaudi2 card.
    explicit Device(const std::string& pci_bus_id = "");
    synDeviceId id() const;
    int fd() const;
    uint64_t global_hbm_alloc_base() const;
    const std::string& pci_bus_id() const;
    DeviceInfo info() const;
    void synchronize() const;
    const std::shared_ptr<detail::DeviceState>& state() const { return state_; }
private:
    std::shared_ptr<detail::DeviceState> state_;
};

struct DeviceMemory { uint64_t live = 0, peak = 0; };
DeviceMemory device_memory();

class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(const Device& device, uint64_t bytes);
    ~DeviceBuffer();
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

    uint64_t address() const { return address_; }
    uint64_t size() const { return bytes_; }
    explicit operator bool() const { return address_ != 0; }
    void reset() noexcept;
    const std::shared_ptr<detail::DeviceState>& state() const { return state_; }
private:
    std::shared_ptr<detail::DeviceState> state_;
    uint64_t address_ = 0;
    uint64_t bytes_ = 0;
};

class HostBuffer {
public:
    HostBuffer() = default;
    HostBuffer(const Device& device, uint64_t bytes);
    ~HostBuffer();
    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;
    HostBuffer(HostBuffer&& other) noexcept;
    HostBuffer& operator=(HostBuffer&& other) noexcept;

    void* data() const { return data_; }
    template <class T> T* as() const { return static_cast<T*>(data_); }
    uint64_t size() const { return bytes_; }
    explicit operator bool() const { return data_ != nullptr; }
    void reset() noexcept;
private:
    std::shared_ptr<detail::DeviceState> state_;
    void* data_ = nullptr;
    uint64_t bytes_ = 0;
};

class Event;
class Stream {
public:
    explicit Stream(const Device& device);
    ~Stream();
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    void synchronize() const;
    void wait(const Event& event) const;
    void upload(const HostBuffer& src, uint64_t src_offset, const DeviceBuffer& dst, uint64_t dst_offset,
                uint64_t bytes) const;
    void download(const DeviceBuffer& src, uint64_t src_offset, const HostBuffer& dst, uint64_t dst_offset,
                  uint64_t bytes) const;
    void copy(const DeviceBuffer& src, uint64_t src_offset, const DeviceBuffer& dst, uint64_t dst_offset,
              uint64_t bytes) const;
    // Direct PCIe P2P DMA write from local HBM VA to peer's dmabuf-mapped remote device VA.
    void p2p_push(uint64_t local_src_va, uint64_t remote_dst_va, uint64_t bytes) const;
    void zero(const DeviceBuffer& dst, uint64_t offset, uint64_t bytes) const;
    synStreamHandle handle() const { return handle_; }
    const std::shared_ptr<detail::DeviceState>& state() const { return state_; }
private:
    std::shared_ptr<detail::DeviceState> state_;
    synStreamHandle handle_ = nullptr;
};

class Event {
public:
    explicit Event(const Device& device);
    ~Event();
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    void record(const Stream& stream);
    void synchronize() const;
    bool ready() const;
    bool recorded() const { return recorded_; }
    static double elapsed_ms(const Event& start, const Event& end);
    synEventHandle handle() const { return handle_; }
private:
    std::shared_ptr<detail::DeviceState> state_;
    synEventHandle handle_ = nullptr;
    bool recorded_ = false;
};

}  // namespace g2e
