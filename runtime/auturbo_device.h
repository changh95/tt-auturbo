// SPDX-License-Identifier: Apache-2.0
// Zero-tt-metal Blackhole p150 host runtime supporting both ttsim/ttsim-race (`--sim`)
// and real Blackhole silicon (`/dev/tenstorrent/<id>`).
#pragma once

#include "auturbo_fw_abi.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace auturbo {

struct DeviceFailed : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class Device {
  public:
    Device(uint32_t id, const std::string &sim_path, uint32_t active_tiles);
    ~Device();
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;

    size_t tiles() const { return coords_.size(); }
    uint32_t grid_rows() const { return grid_rows_; }
    uint32_t grid_cols() const { return grid_cols_; }
    bool simulated() const;
    bool dma_enabled() const;

    void boot(const uint8_t *brisc_img, size_t brisc_sz,
              const uint8_t *t0_img, size_t t0_sz,
              const uint8_t *t1_img, size_t t1_sz,
              const uint8_t *t2_img, size_t t2_sz,
              const uint8_t *ncrisc_img = nullptr, size_t ncrisc_sz = 0);
    AuturboStatus ping(uint32_t token = 0x13572468u);
    AuturboStatus run_model(double timeout_s = 30.0);
    AuturboStatus run_model_dram(uint32_t loop_count = 1u, double timeout_s = 60.0);
    AuturboStatus run_model_io(uint32_t in_l1_addr, const void *in_buf, size_t in_bytes,
                               uint32_t out_l1_addr, void *out_buf, size_t out_bytes, double timeout_s = 30.0);
    AuturboStatus run_model_into(uint32_t out_l1_addr, void *out_buf, size_t out_bytes, double timeout_s = 30.0);
    void park();

    void write_l1(size_t tile, uint32_t addr, const void *data, size_t bytes);
    void read_l1(size_t tile, uint32_t addr, void *data, size_t bytes);
    void write_dram(uint32_t channel, uint64_t offset, const void *data, size_t bytes);
    void read_dram(uint32_t channel, uint64_t offset, void *data, size_t bytes);

  private:
    struct Impl;
    uint32_t id_ = 0;
    uint32_t active_tiles_ = 1;
    uint32_t grid_rows_ = 0;
    uint32_t grid_cols_ = 0;
    uint32_t cmd_seq_ = 0;
    bool booted_ = false;
    std::vector<uint32_t> coords_;
    std::vector<std::pair<uint32_t, uint32_t>> mcast_safe_;
    std::vector<std::pair<uint32_t, uint32_t>> mcast_full_;
    bool use_full_mcast_ = false;
    std::vector<AuturboConfig> cfgs_;
    std::unique_ptr<Impl> impl_;

    AuturboStatus run_cmd(AuturboCmd cmd, double timeout_s);
    void print_first_failures();
    [[noreturn]] void fail(const std::string &why);
};

} // namespace auturbo
