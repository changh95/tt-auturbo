// SPDX-License-Identifier: Apache-2.0
// Zero-tt-metal Blackhole p150 host runtime (adapted from Apache-2.0 tt-lab).
#include "auturbo_device.h"
#include "third_party/mmio_fence.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#include "third_party/ioctl.h"
#pragma GCC diagnostic pop

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace auturbo {

namespace {

constexpr uint64_t bar0_tlb_cfg = 0x1FC00000u;
constexpr uint64_t window_bytes = 2ull << 20;
constexpr uint64_t reg_window_base = 0xFFA00000ull;
constexpr uint32_t bar4_first_tlb = 202u;
constexpr uint64_t bar4_window_bytes = 4ull << 30;
constexpr uint32_t brisc_soft_reset_bit = 0x800u;
constexpr uint32_t all_riscv_reset_bits = 0x47800u;
constexpr uint32_t soft_reset_addr = 0xFFB121B0u;
constexpr uint32_t pcie_coord = 19u | (24u << 6);

// BAR0 2 MiB TLB 201 is reserved exclusively for KMD kernel_tlb (ARC hwmon telemetry).
constexpr uint32_t reg_window = 200u;
static_assert(reg_window < 201u && reg_window >= AT_MAX_TILES, "TLB 201 reserved for KMD");

constexpr uint64_t host_bytes = AT_HOST_DMA_BYTES; // 2 MiB DMA buffer: [0..64) status, [64..1M) output, [1M..2M) input
constexpr uint64_t host_out_offset = 64ull;
constexpr uint64_t host_in_offset = AT_HOST_DMA_IN_OFFSET;
constexpr uint64_t sim_host_physical = 0x900000000000ull;
constexpr uint32_t sim_poll_clocks = 256u;

uint64_t sim_clock_budget() {
    const char *v = std::getenv("AUTURBO_SIM_CLOCKS");
    return (v && *v) ? std::strtoull(v, nullptr, 0) : (1ull << 27);
}

uint32_t dram_coord(uint32_t channel) {
    static constexpr uint32_t coords[8] = {
        17u | (12u << 6), 17u | (15u << 6), 17u | (18u << 6), 17u | (21u << 6),
        18u | (12u << 6), 18u | (15u << 6), 18u | (18u << 6), 18u | (21u << 6),
    };
    return coords[channel % 8u];
}

double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void write_fault_marker(const std::string &why) {
    const char *path = std::getenv("DEVRUN_FAULT_FILE");
    if (!path || !*path) {
        return;
    }
    FILE *f = std::fopen(path, "a");
    if (f) {
        std::fprintf(f, "tt-auturbo device fault: %s\n", why.c_str());
        std::fclose(f);
    }
}

void copy_to_wc(volatile uint8_t *dst, const void *src, size_t size) {
    const auto *s = static_cast<const uint8_t *>(src);
#if defined(__AVX2__)
    while (size && ((uintptr_t(dst)) & 31u)) {
        *dst++ = *s++;
        --size;
    }
    if (size >= 32u && ((uintptr_t(dst)) & 63u) != 0u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s));
        _mm256_stream_si256(reinterpret_cast<__m256i *>(const_cast<uint8_t *>(dst)), v);
        dst += 32;
        s += 32;
        size -= 32u;
    }
    while (size >= 64u) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s + 32));
        auto *d = const_cast<uint8_t *>(dst);
        _mm256_stream_si256(reinterpret_cast<__m256i *>(d), v0);
        _mm256_stream_si256(reinterpret_cast<__m256i *>(d + 32), v1);
        dst += 64;
        s += 64;
        size -= 64u;
    }
    while (size >= 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s));
        _mm256_stream_si256(reinterpret_cast<__m256i *>(const_cast<uint8_t *>(dst)), v);
        dst += 32;
        s += 32;
        size -= 32u;
    }
#endif
    while (size--) {
        *dst++ = *s++;
    }
    fence_after_mmio_write();
}

void copy_from_wc(void *dst, const volatile uint8_t *src, size_t size) {
    auto *d = static_cast<uint8_t *>(dst);
    fence_before_mmio_read();
#if defined(__AVX2__)
    while (size && ((uintptr_t(src)) & 31u)) {
        if (size >= 4u && ((uintptr_t(src)) & 3u) == 0u) {
            const uint32_t v = *reinterpret_cast<const volatile uint32_t *>(src);
            std::memcpy(d, &v, 4u);
            src += 4;
            d += 4;
            size -= 4u;
        } else {
            *d++ = *src++;
            --size;
        }
    }
    if (size >= 32u && ((uintptr_t(src)) & 63u) != 0u) {
        const __m256i v = _mm256_stream_load_si256(
            reinterpret_cast<const __m256i *>(const_cast<const uint8_t *>(src)));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d), v);
        src += 32;
        d += 32;
        size -= 32u;
    }
    while (size >= 128u) {
        const auto *s = const_cast<const uint8_t *>(src);
        const __m256i v0 = _mm256_stream_load_si256(reinterpret_cast<const __m256i *>(s));
        const __m256i v1 = _mm256_stream_load_si256(reinterpret_cast<const __m256i *>(s + 32));
        const __m256i v2 = _mm256_stream_load_si256(reinterpret_cast<const __m256i *>(s + 64));
        const __m256i v3 = _mm256_stream_load_si256(reinterpret_cast<const __m256i *>(s + 96));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + 32), v1);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + 64), v2);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + 96), v3);
        src += 128;
        d += 128;
        size -= 128u;
    }
    while (size >= 64u) {
        const auto *s = const_cast<const uint8_t *>(src);
        const __m256i v0 = _mm256_stream_load_si256(reinterpret_cast<const __m256i *>(s));
        const __m256i v1 = _mm256_stream_load_si256(reinterpret_cast<const __m256i *>(s + 32));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d), v0);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d + 32), v1);
        src += 64;
        d += 64;
        size -= 64u;
    }
    while (size >= 32u) {
        const __m256i v = _mm256_stream_load_si256(
            reinterpret_cast<const __m256i *>(const_cast<const uint8_t *>(src)));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(d), v);
        src += 32;
        d += 32;
        size -= 32u;
    }
#endif
    while (size >= 4u && ((uintptr_t(src)) & 3u) == 0u) {
        const uint32_t v = *reinterpret_cast<const volatile uint32_t *>(src);
        std::memcpy(d, &v, 4u);
        src += 4;
        d += 4;
        size -= 4u;
    }
    while (size--) {
        *d++ = *src++;
    }
#if defined(__AVX2__)
    _mm_lfence();
#endif
    fence_after_mmio_read();
}

struct Bus {
    uint64_t bar0 = 0;
    uint64_t bar4 = 0;
    uint64_t clocks = 0;
    std::string dead;
    virtual ~Bus() = default;

    void rd(uint64_t paddr, void *dst, uint32_t bytes) {
        refuse_if_dead();
        do_rd(paddr, dst, bytes);
    }
    void wr(uint64_t paddr, const void *src, uint32_t bytes) {
        refuse_if_dead();
        do_wr(paddr, src, bytes);
    }
    void clock(uint32_t n) {
        refuse_if_dead();
        do_clock(n);
    }
    void refuse_if_dead() const {
        if (!dead.empty()) {
            throw DeviceFailed("device access refused after failure (" + dead + "); reset required");
        }
    }
    virtual void do_rd(uint64_t paddr, void *dst, uint32_t bytes) = 0;
    virtual void do_wr(uint64_t paddr, const void *src, uint32_t bytes) = 0;
    virtual void do_clock(uint32_t n) = 0;
    virtual bool simulated() const = 0;
};

struct SiliconBus final : Bus {
    uint8_t *map0 = nullptr;
    size_t size0 = 0;
    uint8_t *map4 = nullptr;
    size_t size4 = 0;

    SiliconBus() { bar4 = 1ull << 40; }
    ~SiliconBus() override {
        if (map0) munmap(map0, size0);
        if (map4) munmap(map4, size4);
    }
    volatile uint8_t *at(uint64_t paddr, uint32_t bytes, bool *wc) const {
        if (paddr >= bar4 && paddr - bar4 <= size4 && bytes <= size4 - (paddr - bar4)) {
            *wc = true;
            return map4 + (paddr - bar4);
        }
        if (paddr < size0 && bytes <= size0 - paddr) {
            *wc = false;
            return map0 + paddr;
        }
        throw std::runtime_error("BAR access outside mappings");
    }
    void do_rd(uint64_t paddr, void *dst, uint32_t bytes) override {
        bool wc = false;
        const volatile uint8_t *p = at(paddr, bytes, &wc);
        if (wc) {
            copy_from_wc(dst, p, bytes);
            return;
        }
        const volatile auto *s = reinterpret_cast<const volatile uint32_t *>(p);
        fence_before_mmio_read();
        auto *d = static_cast<uint32_t *>(dst);
        for (uint32_t i = 0; i < bytes / 4u; ++i) d[i] = s[i];
        fence_after_mmio_read();
    }
    void do_wr(uint64_t paddr, const void *src, uint32_t bytes) override {
        bool wc = false;
        volatile uint8_t *p = at(paddr, bytes, &wc);
        if (wc) {
            copy_to_wc(p, src, bytes);
            return;
        }
        const auto *s = static_cast<const uint32_t *>(src);
        auto *d = reinterpret_cast<volatile uint32_t *>(p);
        for (uint32_t i = 0; i < bytes / 4u; ++i) d[i] = s[i];
        fence_after_mmio_write();
    }
    void do_clock(uint32_t) override {}
    bool simulated() const override { return false; }
};

struct SimBus;
SimBus *current_sim = nullptr;

struct SimBus final : Bus {
    void *handle = nullptr;
    void (*init)() = nullptr;
    void (*exit)() = nullptr;
    uint32_t (*config_rd32)(uint32_t, uint32_t) = nullptr;
    void (*mem_rd)(uint64_t, void *, uint32_t) = nullptr;
    void (*mem_wr)(uint64_t, const void *, uint32_t) = nullptr;
    void (*set_dma)(void (*)(uint64_t, void *, uint32_t), void (*)(uint64_t, const void *, uint32_t)) = nullptr;
    void (*step)(uint32_t) = nullptr;
    bool running = false;
    uint8_t *host = nullptr;

    template <class T> void symbol(T &dst, const char *name) {
        dst = reinterpret_cast<T>(dlsym(handle, name));
        if (!dst) {
            throw std::runtime_error(std::string("libttsim has no ") + name);
        }
    }
    static void dma_rd(uint64_t paddr, void *dst, uint32_t bytes) {
        if (!current_sim || !current_sim->host || paddr < sim_host_physical || bytes > host_bytes ||
            paddr - sim_host_physical > host_bytes - bytes) {
            std::fprintf(stderr, "ttsim: host DMA read outside buffer: 0x%llx (%u B)\n",
                         static_cast<unsigned long long>(paddr), bytes);
            std::abort();
        }
        std::memcpy(dst, current_sim->host + (paddr - sim_host_physical), bytes);
    }
    static void dma_wr(uint64_t paddr, const void *src, uint32_t bytes) {
        if (!current_sim || !current_sim->host || paddr < sim_host_physical || bytes > host_bytes ||
            paddr - sim_host_physical > host_bytes - bytes) {
            std::fprintf(stderr, "ttsim: host DMA write outside buffer: 0x%llx (%u B)\n",
                         static_cast<unsigned long long>(paddr), bytes);
            std::abort();
        }
        std::memcpy(current_sim->host + (paddr - sim_host_physical), src, bytes);
    }
    explicit SimBus(const std::string &path) {
        if (current_sim) throw std::runtime_error("one simulated device per process");
        handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!handle) throw std::runtime_error("cannot load " + path + ": " + dlerror());
        symbol(init, "libttsim_init");
        symbol(exit, "libttsim_exit");
        symbol(config_rd32, "libttsim_pci_config_rd32");
        symbol(mem_rd, "libttsim_pci_mem_rd_bytes");
        symbol(mem_wr, "libttsim_pci_mem_wr_bytes");
        symbol(set_dma, "libttsim_set_pci_dma_mem_callbacks");
        symbol(step, "libttsim_clock");
        set_dma(dma_rd, dma_wr);
        current_sim = this;
        init();
        running = true;
        if (config_rd32(0, 0) != 0xB1401E52u) {
            throw std::runtime_error("simulator is not a Blackhole");
        }
        const auto bar = [&](uint32_t offset) {
            return (uint64_t(config_rd32(0, offset + 4u)) << 32) | (config_rd32(0, offset) & ~0xFu);
        };
        bar0 = bar(0x10u);
        bar4 = bar(0x20u);
    }
    ~SimBus() override {
        if (running) exit();
        current_sim = nullptr;
    }
    void do_rd(uint64_t paddr, void *dst, uint32_t bytes) override { mem_rd(paddr, dst, bytes); }
    void do_wr(uint64_t paddr, const void *src, uint32_t bytes) override { mem_wr(paddr, src, bytes); }
    void do_clock(uint32_t n) override {
        step(n);
        clocks += n;
    }
    bool simulated() const override { return true; }
};

} // namespace

struct Device::Impl {
    std::unique_ptr<Bus> bus;
    int fd = -1;
    uint8_t *host = nullptr;
    uint64_t host_physical = 0;

    void write32(uint64_t offset, uint32_t v) { bus->wr(bus->bar0 + offset, &v, 4u); }
    uint32_t read32(uint64_t offset) {
        uint32_t v = 0u;
        bus->rd(bus->bar0 + offset, &v, 4u);
        return v;
    }
    void tlb2m(uint32_t window, uint32_t coord, uint64_t local) {
        if (window >= 201u) throw std::logic_error("refusing BAR0 2 MiB TLB >= 201 (reserved for KMD)");
        const uint64_t cfg = bar0_tlb_cfg + uint64_t(window) * 12u;
        const uint64_t bits = local >> 21;
        write32(cfg + 0u, uint32_t(bits));
        write32(cfg + 4u, uint32_t(bits >> 32) | (coord << 11));
        write32(cfg + 8u, 0u);
    }
    void tlb4g(uint32_t window, uint32_t coord) {
        const uint64_t cfg = bar0_tlb_cfg + uint64_t(bar4_first_tlb + window) * 12u;
        write32(cfg + 0u, 0u);
        write32(cfg + 4u, coord);
        write32(cfg + 8u, 0u);
    }
    uint64_t l1(size_t tile, uint32_t addr) const { return uint64_t(tile) * window_bytes + addr; }
    void write_l1(size_t tile, uint32_t addr, const void *data, size_t bytes) {
        if ((addr | bytes) & 3u) throw std::runtime_error("unaligned L1 write");
        if (bytes) bus->wr(bus->bar0 + l1(tile, addr), data, uint32_t(bytes));
    }
    void read_l1(size_t tile, uint32_t addr, void *data, size_t bytes) {
        if ((addr | bytes) & 3u) throw std::runtime_error("unaligned L1 read");
        if (bytes) bus->rd(bus->bar0 + l1(tile, addr), data, uint32_t(bytes));
    }
    uint32_t read_l1_u32(size_t tile, uint32_t addr) { return read32(l1(tile, addr)); }
    void write_reg(uint32_t coord, uint32_t addr, uint32_t v) {
        tlb2m(reg_window, coord, reg_window_base);
        write32(uint64_t(reg_window) * window_bytes + (addr - reg_window_base), v);
        (void)read32(uint64_t(reg_window) * window_bytes + (addr - reg_window_base));
    }
    uint32_t read_reg(uint32_t coord, uint32_t addr) {
        tlb2m(reg_window, coord, reg_window_base);
        return read32(uint64_t(reg_window) * window_bytes + (addr - reg_window_base));
    }
    uint64_t dram(uint32_t channel, uint64_t offset) const {
        return bus->bar4 + uint64_t(channel) * bar4_window_bytes + offset;
    }
};

Device::Device(uint32_t id, const std::string &sim_path, uint32_t active_tiles)
    : id_(id), active_tiles_(active_tiles), impl_(std::make_unique<Impl>()) {
    Impl &d = *impl_;
    if (!sim_path.empty()) {
        auto bus = std::make_unique<SimBus>(sim_path);
        void *p = mmap(nullptr, host_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) throw std::runtime_error("cannot map simulated host DMA buffer");
        d.host = static_cast<uint8_t *>(p);
        d.host_physical = sim_host_physical;
        bus->host = d.host;
        d.bus = std::move(bus);
    } else {
        const std::string path = "/dev/tenstorrent/" + std::to_string(id);
        d.fd = open(path.c_str(), O_RDWR | O_CLOEXEC | O_APPEND | O_EXCL | O_NONBLOCK);
        if (d.fd < 0) throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
        tenstorrent_get_device_info info{};
        info.in.output_size_bytes = sizeof(info.out);
        if (ioctl(d.fd, TENSTORRENT_IOCTL_GET_DEVICE_INFO, &info) != 0 ||
            info.out.vendor_id != 0x1e52 || info.out.device_id != 0xb140) {
            throw std::runtime_error("not a Blackhole device");
        }
        tenstorrent_power_state power{};
        power.argsz = sizeof(power);
        power.validity = TT_POWER_VALIDITY(4, 0);
        power.power_flags = TT_POWER_FLAG_MAX_AI_CLK | TT_POWER_FLAG_MRISC_PHY_WAKEUP |
                            TT_POWER_FLAG_TENSIX_ENABLE | TT_POWER_FLAG_L2CPU_ENABLE;
        if (ioctl(d.fd, TENSTORRENT_IOCTL_SET_POWER_STATE, &power) != 0) {
            throw std::runtime_error("SET_POWER_STATE failed");
        }
        constexpr uint32_t mapping_count = 8;
        alignas(tenstorrent_mapping) unsigned char
            storage[sizeof(tenstorrent_query_mappings_in) + mapping_count * sizeof(tenstorrent_mapping)] = {};
        auto *query = reinterpret_cast<tenstorrent_query_mappings *>(storage);
        auto *maps = reinterpret_cast<tenstorrent_mapping *>(storage + sizeof(tenstorrent_query_mappings_in));
        query->in.output_mapping_count = mapping_count;
        if (ioctl(d.fd, TENSTORRENT_IOCTL_QUERY_MAPPINGS, query) != 0) {
            throw std::runtime_error("QUERY_MAPPINGS failed");
        }
        auto bus = std::make_unique<SiliconBus>();
        for (uint32_t i = 0; i < mapping_count; ++i) {
            if (maps[i].mapping_id == TENSTORRENT_MAPPING_RESOURCE0_UC) {
                void *p = mmap(nullptr, maps[i].mapping_size, PROT_READ | PROT_WRITE, MAP_SHARED, d.fd,
                               off_t(maps[i].mapping_base));
                if (p == MAP_FAILED) throw std::runtime_error("cannot map BAR0");
                bus->map0 = static_cast<uint8_t *>(p);
                bus->size0 = maps[i].mapping_size;
            } else if (maps[i].mapping_id == TENSTORRENT_MAPPING_RESOURCE2_WC) {
                void *p = mmap(nullptr, maps[i].mapping_size, PROT_READ | PROT_WRITE, MAP_SHARED, d.fd,
                               off_t(maps[i].mapping_base));
                if (p == MAP_FAILED) throw std::runtime_error("cannot map BAR4");
                bus->map4 = static_cast<uint8_t *>(p);
                bus->size4 = maps[i].mapping_size;
            }
        }
        if (!bus->map0 || !bus->map4 || bus->size4 < 8 * bar4_window_bytes) {
            throw std::runtime_error("missing BAR mappings");
        }
        d.bus = std::move(bus);

        // Allocate physically contiguous host DMA buffer via KMD ALLOCATE_DMA_BUF.
        // Falls back cleanly to PIN_PAGES or BAR0 polling if unavailable.
        tenstorrent_allocate_dma_buf dbuf{};
        dbuf.in.requested_size = uint32_t(host_bytes);
        dbuf.in.buf_index = 0u;
        dbuf.in.flags = 0u;
        if (ioctl(d.fd, TENSTORRENT_IOCTL_ALLOCATE_DMA_BUF, &dbuf) == 0 &&
            dbuf.out.physical_address != 0u && dbuf.out.physical_address + host_bytes < (1ull << 58)) {
            void *hp = mmap(nullptr, dbuf.out.size, PROT_READ | PROT_WRITE, MAP_SHARED, d.fd,
                            off_t(dbuf.out.mapping_offset));
            if (hp != MAP_FAILED) {
                std::memset(hp, 0, dbuf.out.size);
                d.host = static_cast<uint8_t *>(hp);
                d.host_physical = dbuf.out.physical_address;
            }
        }
        if (!d.host) {
            void *hp = mmap(nullptr, host_bytes, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
            if (hp != MAP_FAILED) {
                std::memset(hp, 0, host_bytes);
                tenstorrent_pin_pages pin{};
                pin.in.output_size_bytes = sizeof(pin.out);
                pin.in.virtual_address = uint64_t(uintptr_t(hp));
                pin.in.size = host_bytes;
                if (ioctl(d.fd, TENSTORRENT_IOCTL_PIN_PAGES, &pin) == 0 &&
                    pin.out.physical_address != 0u && pin.out.physical_address < (1ull << 58)) {
                    d.host = static_cast<uint8_t *>(hp);
                    d.host_physical = pin.out.physical_address;
                } else {
                    munmap(hp, host_bytes);
                }
            }
        }
    }

    // Dynamic Blackhole harvesting discovery via coordinate translation registers.
    const uint32_t probe_coord = 1u | (2u << 6);
    const auto reg = [&](uint32_t offset) { return d.read_reg(probe_coord, 0xFFB20000u + offset); };
    if (!(reg(0x100u) & (1u << 14))) {
        throw std::runtime_error("NoC coordinate translation is not enabled");
    }
    const uint32_t harvested = reg(0x108u);
    const uint32_t rows_off = reg(0x110u);
    const auto translated_x = [&](uint32_t x) { return (reg(0x118u + (x / 6u) * 4u) >> ((x % 6u) * 5u)) & 31u; };

    std::vector<uint32_t> usable;
    std::array<uint32_t, 64> physical_of = {};
    for (uint32_t y = 2u; y <= 11u; ++y) {
        for (uint32_t x : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 10u, 11u, 12u, 13u, 14u, 15u, 16u}) {
            const uint32_t phys = translated_x(x);
            physical_of[x] = phys;
            const bool skip = phys < 1u || phys > 16u || phys == 8u || phys == 9u ||
                              (harvested & (1u << phys)) || (rows_off & (1u << y));
            if (!skip) usable.push_back(x | (y << 6));
        }
    }
    if (usable.empty() || usable.size() > AT_MAX_TILES) {
        throw std::runtime_error("unexpected usable tile count: " + std::to_string(usable.size()));
    }

    std::vector<uint32_t> xs, ys;
    for (uint32_t c : usable) {
        xs.push_back(c & 63u);
        ys.push_back(c >> 6);
    }
    std::sort(xs.begin(), xs.end());
    xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
    std::sort(ys.begin(), ys.end());
    ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
    grid_rows_ = uint32_t(ys.size());
    grid_cols_ = uint32_t(xs.size());

    coords_.clear();
    for (uint32_t y : ys) {
        for (uint32_t x : xs) {
            const uint32_t c = x | (y << 6);
            if (std::find(usable.begin(), usable.end(), c) != usable.end()) {
                coords_.push_back(c);
            }
        }
    }

    // Build safe multicast rectangles covering the usable tile grid.
    const auto rect = [&](uint32_t x0, uint32_t x1) {
        uint32_t dests = 0u;
        for (uint32_t c : coords_) {
            const uint32_t x = c & 63u, y = c >> 6;
            dests += (x >= x0 && x <= x1 && y >= ys.front() && y <= ys.back() && c != coords_.front()) ? 1u : 0u;
        }
        const uint32_t coord = (x0 << 12) | (ys.front() << 18) | x1 | (ys.back() << 6);
        return std::make_pair(coord, dests);
    };
    for (size_t i = 0; i < xs.size();) {
        size_t j = i + 1;
        while (j < xs.size() && xs[j] == xs[j - 1] + 1u && physical_of[xs[j]] == physical_of[xs[j - 1]] + 1u) {
            ++j;
        }
        mcast_safe_.push_back(rect(xs[i], xs[j - 1]));
        i = j;
    }
    const uint32_t p0 = physical_of[xs.front()], p1 = physical_of[xs.back()];
    bool full_ok = p0 < p1;
    for (uint32_t p = p0; p <= p1 && full_ok; ++p) {
        bool used = false;
        for (uint32_t x : xs) used = used || (physical_of[x] == p);
        full_ok = used || ((harvested & (1u << p)) != 0u);
    }
    if (full_ok) mcast_full_.push_back(rect(xs.front(), xs.back()));
    use_full_mcast_ = full_ok;

    for (uint32_t c : coords_) d.write_reg(c, soft_reset_addr, all_riscv_reset_bits);
    for (size_t t = 0; t < coords_.size(); ++t) d.tlb2m(uint32_t(t), coords_[t], 0u);
    for (uint32_t ch = 0u; ch < AT_DRAM_CHANNELS; ++ch) d.tlb4g(ch, dram_coord(ch));

    const size_t ntiles = coords_.size();
    cfgs_.assign(ntiles, AuturboConfig{});
    const auto &mrects = use_full_mcast_ ? mcast_full_ : mcast_safe_;
    // Build compact active-subgrid multicast rectangles covering only active rows [0 .. active_rows-1].
    const uint32_t active_rows = std::min(grid_rows_, (active_tiles_ + grid_cols_ - 1u) / grid_cols_);
    std::vector<std::pair<uint32_t, uint32_t>> active_mrects;
    const uint32_t ay_lo = ys.front();
    const uint32_t ay_hi = ys[active_rows - 1u];
    const auto rect_rows = [&](uint32_t x0, uint32_t x1) {
        uint32_t dests = 0u;
        for (uint32_t c : coords_) {
            const uint32_t x = c & 63u, y = c >> 6;
            dests += (x >= x0 && x <= x1 && y >= ay_lo && y <= ay_hi && c != coords_.front()) ? 1u : 0u;
        }
        const uint32_t coord = (x0 << 12) | (ay_lo << 18) | x1 | (ay_hi << 6);
        return std::make_pair(coord, dests);
    };
    if (use_full_mcast_) {
        active_mrects.push_back(rect_rows(xs.front(), xs.back()));
    } else {
        for (size_t i = 0; i < xs.size();) {
            size_t j = i + 1;
            while (j < xs.size() && xs[j] == xs[j - 1] + 1u && physical_of[xs[j]] == physical_of[xs[j - 1]] + 1u) {
                ++j;
            }
            active_mrects.push_back(rect_rows(xs[i], xs[j - 1]));
            i = j;
        }
    }

    for (size_t t = 0; t < ntiles; ++t) {
        AuturboConfig &pc = cfgs_[t];
        pc.tile_idx = uint32_t(t);
        pc.num_tiles = uint32_t(ntiles);
        pc.active_tiles = active_tiles_;
        pc.my_coord = coords_[t];
        pc.root_coord = coords_[0];
        pc.grid_rows = grid_rows_;
        pc.grid_cols = grid_cols_;
        pc.row = uint32_t(std::lower_bound(ys.begin(), ys.end(), coords_[t] >> 6) - ys.begin());
        pc.col = uint32_t(std::lower_bound(xs.begin(), xs.end(), coords_[t] & 63u) - xs.begin());
        pc.mcast_count = uint32_t(mrects.size());
        for (size_t r = 0; r < mrects.size() && r < AT_MCAST_MAX_RECTS; ++r) {
            pc.mcast_rects[r][0] = mrects[r].first;
            pc.mcast_rects[r][1] = mrects[r].second;
        }
        pc.active_mcast_count = uint32_t(active_mrects.size());
        for (size_t r = 0; r < active_mrects.size() && r < AT_MCAST_MAX_RECTS; ++r) {
            pc.active_mcast_rects[r][0] = active_mrects[r].first;
            pc.active_mcast_rects[r][1] = active_mrects[r].second;
        }
        // Per-row zero-wrap NoC 1 topology: rightmost active tile in row r leads -X 1D mcast to col 0..row_tiles-2.
        const uint32_t row_idx = pc.row;
        const uint32_t row_start = row_idx * grid_cols_;
        const uint32_t active_cap = std::min(active_tiles_, uint32_t(ntiles));
        const uint32_t row_end = std::min(active_cap, (row_idx + 1u) * grid_cols_);
        pc.active_rows = active_rows;
        if (t < active_cap && row_end > row_start) {
            pc.row_tiles = row_end - row_start;
            pc.row_leader_tile = row_end - 1u;
            pc.row_leader_coord = coords_[pc.row_leader_tile];
            std::vector<std::pair<uint32_t, uint32_t>> rrects;
            const uint32_t ry = ys[row_idx];
            const auto row_rect = [&](uint32_t x0, uint32_t x1) {
                uint32_t dests = 0u;
                for (uint32_t ti = row_start; ti < row_end; ++ti) {
                    const uint32_t c = coords_[ti];
                    const uint32_t x = c & 63u, y = c >> 6;
                    if (x >= x0 && x <= x1 && y == ry && c != pc.row_leader_coord) {
                        ++dests;
                    }
                }
                const uint32_t coord = (x0 << 12) | (ry << 18) | x1 | (ry << 6);
                return std::make_pair(coord, dests);
            };
            if (pc.row_tiles > 1u) {
                if (use_full_mcast_ && pc.row_tiles == grid_cols_) {
                    rrects.push_back(row_rect(xs[0], xs[grid_cols_ - 1u]));
                } else {
                    for (uint32_t i = 0u; i < pc.row_tiles;) {
                        uint32_t j = i + 1u;
                        while (j < pc.row_tiles && xs[j] == xs[j - 1u] + 1u &&
                               physical_of[xs[j]] == physical_of[xs[j - 1u]] + 1u) {
                            ++j;
                        }
                        auto rr = row_rect(xs[i], xs[j - 1u]);
                        if (rr.second > 0u) {
                            rrects.push_back(rr);
                        }
                        i = j;
                    }
                }
            }
            if (rrects.size() <= 4u) {
                pc.row_mcast_count = uint32_t(rrects.size());
                for (size_t ri = 0; ri < rrects.size(); ++ri) {
                    pc.row_mcast_rects[ri][0] = rrects[ri].first;
                    pc.row_mcast_rects[ri][1] = rrects[ri].second;
                }
            } else {
                pc.row_mcast_count = 0u;
            }
        } else {
            pc.row_tiles = 0u;
            pc.row_mcast_count = 0u;
            pc.row_leader_tile = 0u;
            pc.row_leader_coord = coords_[0];
        }
        // Per-pair-of-rows (2 rows = 2*grid_cols tiles, e.g. 5x24) zero-wrap NoC 1 topology.
        const uint32_t active_pairs = ((active_rows & 1u) == 0u && active_cap == active_rows * grid_cols_)
                                          ? (active_rows >> 1)
                                          : 0u;
        pc.active_pairs = active_pairs;
        if (active_pairs > 0u && t < active_cap) {
            const uint32_t pair_idx = row_idx >> 1;
            const uint32_t r0 = pair_idx << 1;
            const uint32_t r1 = r0 + 1u;
            const uint32_t p_start = r0 * grid_cols_;
            const uint32_t p_end = (r1 + 1u) * grid_cols_;
            pc.pair_tiles = p_end - p_start;
            pc.pair_leader_tile = p_end - 1u;
            pc.pair_leader_coord = coords_[pc.pair_leader_tile];
            std::vector<std::pair<uint32_t, uint32_t>> prects;
            const auto pair_rect = [&](uint32_t x0, uint32_t x1, uint32_t y0, uint32_t y1) {
                uint32_t dests = 0u;
                for (uint32_t ti = p_start; ti < p_end; ++ti) {
                    const uint32_t c = coords_[ti];
                    const uint32_t x = c & 63u, y = c >> 6;
                    if (x >= x0 && x <= x1 && y >= y0 && y <= y1 && c != pc.pair_leader_coord) {
                        ++dests;
                    }
                }
                const uint32_t coord = (x0 << 12) | (y0 << 18) | x1 | (y1 << 6);
                return std::make_pair(coord, dests);
            };
            const bool y_contig = (ys[r1] == ys[r0] + 1u);
            if (use_full_mcast_ && y_contig) {
                auto pr = pair_rect(xs[0], xs[grid_cols_ - 1u], ys[r0], ys[r1]);
                if (pr.second > 0u) prects.push_back(pr);
            } else if (y_contig) {
                for (uint32_t i = 0u; i < grid_cols_;) {
                    uint32_t j = i + 1u;
                    while (j < grid_cols_ && xs[j] == xs[j - 1u] + 1u &&
                           physical_of[xs[j]] == physical_of[xs[j - 1u]] + 1u) {
                        ++j;
                    }
                    auto pr = pair_rect(xs[i], xs[j - 1u], ys[r0], ys[r1]);
                    if (pr.second > 0u) prects.push_back(pr);
                    i = j;
                }
            }
            if (prects.size() <= 4u) {
                pc.pair_mcast_count = uint32_t(prects.size());
                for (size_t ri = 0; ri < prects.size(); ++ri) {
                    pc.pair_mcast_rects[ri][0] = prects[ri].first;
                    pc.pair_mcast_rects[ri][1] = prects[ri].second;
                }
            } else {
                pc.pair_mcast_count = 0u;
            }
        } else {
            pc.pair_tiles = 0u;
            pc.pair_mcast_count = 0u;
            pc.pair_leader_tile = 0u;
            pc.pair_leader_coord = coords_[0];
        }
        pc.pcie_coord = pcie_coord;
        pc.host_out_lo = uint32_t(d.host_physical);
        pc.host_out_hi = uint32_t(d.host_physical >> 32);
        // Nearest physical DRAM endpoint selection on NoC 0 (directional +Y response hops mod 12),
        // keeping dram_noc1 strictly disjoint (ep1 = 2 - cmfw).
        static constexpr uint32_t dram_ep_phys_y[4][3] = {
            {0u, 1u, 11u},  // ch 0, 4: y_tr 12, 13, 14
            {2u, 10u, 3u},  // ch 1, 5: y_tr 15, 16, 17
            {9u, 4u, 8u},   // ch 2, 6: y_tr 18, 19, 20
            {5u, 7u, 6u},   // ch 3, 7: y_tr 21, 22, 23
        };
        const uint32_t tile_phys_y = coords_[t] >> 6;
        for (uint32_t ch = 0u; ch < AT_DRAM_CHANNELS; ++ch) {
            const uint32_t cmfw = (ch >= 1u && ch <= 3u) ? 0u : 2u;
            const uint32_t hops_1 = (tile_phys_y + 12u - dram_ep_phys_y[ch % 4u][1u]) % 12u;
            const uint32_t hops_c = (tile_phys_y + 12u - dram_ep_phys_y[ch % 4u][cmfw]) % 12u;
            const uint32_t ep0 = (hops_1 < hops_c)
                                     ? 1u
                                     : ((hops_c < hops_1) ? cmfw : (((pc.row + pc.col + ch) & 1u) ? 1u : cmfw));
            const uint32_t ep1 = 2u - cmfw;
            pc.dram_noc0[ch] = (17u + ch / 4u) | ((12u + 3u * (ch % 4u) + ep0) << 6);
            pc.dram_noc1[ch] = (17u + ch / 4u) | ((12u + 3u * (ch % 4u) + ep1) << 6);
        }
    }
    std::fprintf(stderr, "[tt-auturbo] opened %s: %ux%u = %zu usable Tensix tiles (active=%u, harvest=0x%x, host_dma=%s)\n",
                 sim_path.empty() ? ("/dev/tenstorrent/" + std::to_string(id_)).c_str() : sim_path.c_str(),
                 grid_rows_, grid_cols_, ntiles, active_tiles_, harvested,
                 d.host_physical ? "pinned" : "bar0-poll");
}

Device::~Device() {
    if (impl_ && impl_->bus && impl_->bus->dead.empty()) {
        if (booted_) {
            try { park(); } catch (...) {}
        }
        try {
            for (uint32_t c : coords_) impl_->write_reg(c, soft_reset_addr, all_riscv_reset_bits);
        } catch (...) {}
    }
    if (impl_) {
        if (impl_->host) munmap(impl_->host, host_bytes);
        if (impl_->fd >= 0) close(impl_->fd);
    }
}

bool Device::simulated() const { return impl_->bus->simulated(); }

bool Device::dma_enabled() const { return impl_->host != nullptr && impl_->host_physical != 0u; }

void Device::write_l1(size_t tile, uint32_t addr, const void *data, size_t bytes) {
    impl_->write_l1(tile, addr, data, bytes);
}

void Device::read_l1(size_t tile, uint32_t addr, void *data, size_t bytes) {
    impl_->read_l1(tile, addr, data, bytes);
}

void Device::write_dram(uint32_t channel, uint64_t offset, const void *data, size_t bytes) {
    constexpr size_t chunk = 64ull << 20;
    for (size_t done = 0; done < bytes; done += chunk) {
        impl_->bus->wr(impl_->dram(channel, offset + done), static_cast<const uint8_t *>(data) + done,
                       uint32_t(std::min(chunk, bytes - done)));
    }
}

void Device::read_dram(uint32_t channel, uint64_t offset, void *data, size_t bytes) {
    if ((offset | bytes) & 3u) throw std::runtime_error("unaligned DRAM read");
    constexpr size_t chunk = 64ull << 20;
    for (size_t done = 0; done < bytes; done += chunk) {
        impl_->bus->rd(impl_->dram(channel, offset + done), static_cast<uint8_t *>(data) + done,
                       uint32_t(std::min(chunk, bytes - done)));
    }
}

void Device::print_first_failures() {
    Impl &d = *impl_;
    std::vector<uint32_t> w(AT_MAX_TILES * (AT_FAIL_SLOT_BYTES / 4u), 0u);
    d.read_l1(0, AT_FAIL_SLOTS_ADDR, w.data(), w.size() * 4u);
    for (size_t t = 0; t < coords_.size(); ++t) {
        uint32_t *slot = &w[t * (AT_FAIL_SLOT_BYTES / 4u)];
        if (!slot[0]) {
            const uint32_t local_err = d.read_l1_u32(t, AT_FAIL_STAGE_ADDR);
            if (local_err) d.read_l1(t, AT_FAIL_STAGE_ADDR, slot, AT_FAIL_SLOT_BYTES);
        }
        if (slot[0]) {
            std::fprintf(stderr, "  fail tile %zu: code=0x%08x op=%u wp=0x%x seq=%u d=%x/%x/%x/%x\n",
                         t, slot[0], slot[2], slot[3], slot[4], slot[6], slot[7], slot[8], slot[9]);
        }
    }
}

[[noreturn]] void Device::fail(const std::string &why) {
    if (!impl_->bus->simulated()) write_fault_marker(why);
    impl_->bus->dead = why;
    throw DeviceFailed(why);
}

void Device::boot(const uint8_t *brisc_img, size_t brisc_sz,
                  const uint8_t *t0_img, size_t t0_sz,
                  const uint8_t *t1_img, size_t t1_sz,
                  const uint8_t *t2_img, size_t t2_sz,
                  const uint8_t *ncrisc_img, size_t ncrisc_sz) {
    Impl &d = *impl_;
    const size_t ntiles = coords_.size();
    std::vector<uint32_t> zero_ctrl((AT_SHARED_ADDR - AT_CMD_ADDR) / 4u, 0u);
    std::vector<uint32_t> coords_buf(AT_MAX_TILES, 0u);
    for (size_t t = 0; t < ntiles; ++t) coords_buf[t] = coords_[t];

    auto pad4 = [](const uint8_t *img, size_t sz) {
        std::vector<uint8_t> v((sz + 3u) & ~size_t(3u), 0u);
        if (img && sz) std::memcpy(v.data(), img, sz);
        return v;
    };
    const auto b_v = pad4(brisc_img, brisc_sz);
    const auto t0_v = pad4(t0_img, t0_sz);
    const auto t1_v = pad4(t1_img, t1_sz);
    const auto t2_v = pad4(t2_img, t2_sz);
    const auto nc_v = pad4(ncrisc_img, ncrisc_sz);

    for (size_t t = 0; t < ntiles; ++t) {
        d.write_reg(coords_[t], soft_reset_addr, all_riscv_reset_bits);
        d.write_l1(t, 0u, b_v.data(), AT_L1_ARC_SCRATCH_ADDR);
        const uint32_t after = AT_L1_ARC_SCRATCH_ADDR + AT_L1_ARC_SCRATCH_SIZE;
        d.write_l1(t, after, b_v.data() + after, b_v.size() - after);
        if (!nc_v.empty()) {
            d.write_l1(t, AT_NCRISC_ADDR, nc_v.data(), nc_v.size());
        }
        d.write_l1(t, AT_TRISC0_ADDR, t0_v.data(), t0_v.size());
        d.write_l1(t, AT_TRISC1_ADDR, t1_v.data(), t1_v.size());
        d.write_l1(t, AT_TRISC2_ADDR, t2_v.data(), t2_v.size());
        d.write_l1(t, AT_CONFIG_ADDR, &cfgs_[t], sizeof(AuturboConfig));
        d.write_l1(t, AT_COORDS_ADDR, coords_buf.data(), coords_buf.size() * 4u);
        d.write_l1(t, AT_CMD_ADDR, zero_ctrl.data(), zero_ctrl.size() * 4u);
    }

    for (size_t t = 0; t < ntiles; ++t) {
        (void)d.read_l1_u32(t, AT_CMD_ADDR);
        d.write_reg(coords_[t], soft_reset_addr, all_riscv_reset_bits & ~brisc_soft_reset_bit);
    }

    const double deadline = now_seconds() + 10.0;
    const uint64_t c0 = d.bus->clocks;
    for (;;) {
        const uint32_t st = d.read_l1_u32(0, AT_STATUS_ADDR);
        const uint32_t err = d.read_l1_u32(0, AT_ERROR_ADDR);
        if (err) {
            print_first_failures();
            char msg[64];
            std::snprintf(msg, sizeof(msg), "boot error 0x%08x", err);
            fail(msg);
        }
        if (st == AT_BOOT_MAGIC) break;
        if (d.bus->simulated() ? (d.bus->clocks - c0 > sim_clock_budget()) : (now_seconds() > deadline)) {
            print_first_failures();
            fail("boot timeout");
        }
        d.bus->clock(sim_poll_clocks);
    }
    booted_ = true;
}

AuturboStatus Device::run_cmd(AuturboCmd cmd, double timeout_s) {
    Impl &d = *impl_;
    cmd.seq = ++cmd_seq_;
    // Write payload words [4..63] before writing seq at offset 0.
    d.write_l1(0, AT_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u, sizeof(AuturboCmd) - 4u);
    d.write_l1(0, AT_CMD_ADDR, &cmd.seq, 4u);

    const double deadline = now_seconds() + timeout_s;
    const uint64_t c0 = d.bus->clocks;
    uint32_t poll_iter = 0u;
    for (;;) {
        const uint32_t done_seq = d.read_l1_u32(0, AT_STATUS_ADDR);
        if (done_seq == cmd.seq || (cmd.op == AT_OP_PARK && done_seq == AT_PARK_MAGIC)) {
            AuturboStatus st{};
            d.read_l1(0, AT_STATUS_ADDR, &st, sizeof(AuturboStatus));
            const uint32_t err = d.read_l1_u32(0, AT_ERROR_ADDR);
            if (err || st.error_word) {
                print_first_failures();
                char msg[96];
                std::snprintf(msg, sizeof(msg), "op %u failed: err=0x%08x status_err=0x%08x",
                              cmd.op, err, st.error_word);
                fail(msg);
            }
            return st;
        }
        if ((++poll_iter & 63u) == 0u) {
            const uint32_t err = d.read_l1_u32(0, AT_ERROR_ADDR);
            if (err) {
                print_first_failures();
                char msg[96];
                std::snprintf(msg, sizeof(msg), "op %u failed: err=0x%08x", cmd.op, err);
                fail(msg);
            }
            if (d.bus->simulated() ? (d.bus->clocks - c0 > sim_clock_budget()) : (now_seconds() > deadline)) {
                print_first_failures();
                fail("command timeout op=" + std::to_string(cmd.op));
            }
        }
        d.bus->clock(sim_poll_clocks);
    }
}

AuturboStatus Device::ping(uint32_t token) {
    AuturboCmd cmd{};
    cmd.op = AT_OP_PING;
    cmd.arg0 = token;
    AuturboStatus st = run_cmd(cmd, 10.0);
    if (st.ping_echo != (token ^ 0xA7005A5Au) || st.tiles_verified != coords_.size()) {
        fail("ping verification failed: tiles_verified=" + std::to_string(st.tiles_verified));
    }
    return st;
}

AuturboStatus Device::run_model(double timeout_s) {
    AuturboCmd cmd{};
    cmd.op = AT_OP_RUN_MODEL;
    return run_cmd(cmd, timeout_s);
}

AuturboStatus Device::run_model_dram(uint32_t loop_count, double timeout_s) {
    Impl &d = *impl_;
    const uint32_t loops = (loop_count > 0u) ? loop_count : 1u;
    if (!dma_enabled()) {
        AuturboCmd cmd{};
        cmd.op = AT_OP_RUN_MODEL;
        cmd.arg0 = 0u;
        cmd.arg1 = loops;
        return run_cmd(cmd, timeout_s);
    }

    auto *host_st = reinterpret_cast<volatile AuturboStatus *>(d.host);
    host_st->done_seq = 0u;
    std::atomic_thread_fence(std::memory_order_release);

    AuturboCmd cmd{};
    cmd.op = AT_OP_RUN_MODEL;
    cmd.arg0 = 0u;
    cmd.arg1 = loops;
    cmd.seq = ++cmd_seq_;
    d.write_l1(0, AT_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u, 12u);
    d.write_l1(0, AT_CMD_ADDR, &cmd.seq, 4u);

    const double deadline = now_seconds() + timeout_s;
    const uint64_t c0 = d.bus->clocks;
    uint32_t poll_iter = 0u;
    for (;;) {
        if (host_st->done_seq == cmd.seq) {
            std::atomic_thread_fence(std::memory_order_acquire);
            AuturboStatus st{};
            std::memcpy(&st, d.host, sizeof(AuturboStatus));
            if (st.error_word) {
                print_first_failures();
                fail("run_model_dram DMA status error");
            }
            return st;
        }
        if (d.bus->simulated()) {
            d.bus->clock(sim_poll_clocks);
            if ((++poll_iter & 63u) == 0u) {
                const uint32_t err = d.read_l1_u32(0, AT_ERROR_ADDR);
                if (err) { print_first_failures(); fail("run_model_dram sim error"); }
                if (d.bus->clocks - c0 > sim_clock_budget()) { print_first_failures(); fail("run_model_dram sim timeout"); }
            }
        } else {
            if ((++poll_iter & 0xFFFFu) == 0u) {
                const uint32_t err = d.read_l1_u32(0, AT_ERROR_ADDR);
                if (err) { print_first_failures(); fail("run_model_dram silicon error"); }
                if (now_seconds() > deadline) { print_first_failures(); fail("run_model_dram silicon timeout"); }
            }
        }
    }
}

AuturboStatus Device::run_model_io(uint32_t in_l1_addr, const void *in_buf, size_t in_bytes,
                                     uint32_t out_l1_addr, void *out_buf, size_t out_bytes, double timeout_s) {
    Impl &d = *impl_;
    const bool use_dma = dma_enabled() && (out_bytes + host_out_offset <= host_in_offset) &&
                         (host_in_offset + in_bytes <= host_bytes);
    if (!use_dma) {
        if (in_buf && in_bytes) {
            write_l1(0, in_l1_addr, in_buf, in_bytes);
        }
        AuturboStatus st = run_model(timeout_s);
        if (out_buf && out_bytes) {
            read_l1(0, out_l1_addr, out_buf, out_bytes);
        }
        return st;
    }

    // Zero-BAR0 I/O path: write input to contiguous DMA RAM, fire cmd, poll local host RAM.
    if (in_buf && in_bytes) {
        std::memcpy(d.host + host_in_offset, in_buf, in_bytes);
    }
    auto *host_st = reinterpret_cast<volatile AuturboStatus *>(d.host);
    host_st->done_seq = 0u;
    std::atomic_thread_fence(std::memory_order_release);

    AuturboCmd cmd{};
    cmd.op = AT_OP_RUN_MODEL;
    cmd.arg0 = 1u;  // Tile 0 DMA-reads input from host_dma + host_in_offset.
    cmd.seq = ++cmd_seq_;
    d.write_l1(0, AT_CMD_ADDR + 4u, reinterpret_cast<const uint8_t *>(&cmd) + 4u, 8u);
    d.write_l1(0, AT_CMD_ADDR, &cmd.seq, 4u);

    const double deadline = now_seconds() + timeout_s;
    const uint64_t c0 = d.bus->clocks;
    uint32_t poll_iter = 0u;
    for (;;) {
        if (host_st->done_seq == cmd.seq) {
            std::atomic_thread_fence(std::memory_order_acquire);
            AuturboStatus st{};
            std::memcpy(&st, d.host, sizeof(AuturboStatus));
            if (st.error_word) {
                print_first_failures();
                fail("run_model_io DMA status error");
            }
            if (out_buf && out_bytes) {
                std::memcpy(out_buf, d.host + host_out_offset, out_bytes);
            }
            return st;
        }
        if (d.bus->simulated()) {
            d.bus->clock(sim_poll_clocks);
            if ((++poll_iter & 63u) == 0u) {
                const uint32_t err = d.read_l1_u32(0, AT_ERROR_ADDR);
                if (err) { print_first_failures(); fail("run_model_io sim error"); }
                if (d.bus->clocks - c0 > sim_clock_budget()) { print_first_failures(); fail("run_model_io sim timeout"); }
            }
        } else {
            if ((++poll_iter & 0xFFFFu) == 0u) {
                const uint32_t err = d.read_l1_u32(0, AT_ERROR_ADDR);
                if (err) { print_first_failures(); fail("run_model_io silicon error"); }
                if (now_seconds() > deadline) { print_first_failures(); fail("run_model_io silicon timeout"); }
            }
        }
    }
}

AuturboStatus Device::run_model_into(uint32_t out_l1_addr, void *out_buf, size_t out_bytes, double timeout_s) {
    return run_model_io(0u, nullptr, 0u, out_l1_addr, out_buf, out_bytes, timeout_s);
}

void Device::park() {
    if (!booted_) return;
    AuturboCmd cmd{};
    cmd.op = AT_OP_PARK;
    (void)run_cmd(cmd, 5.0);
    booted_ = false;
}

} // namespace auturbo
