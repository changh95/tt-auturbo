# Read-site audit allowlist for `ncrisc_auturbo.cpp`

Every NoC0 DRAM read in `ncrisc_auturbo.cpp` passes through `ncrisc_dram_read`, which snapshots `NIU_MST_RD_RESP_RECEIVED` on NoC0 (`NOC0_BASE`) per call, issues SYS-1419 tail-safe chunks via `noc_read_async_id(0u, ...)`, and immediately follows `noc_wait_outstanding_id(0u)` with Blackhole Design (A) `noc_reads_landed(0x60u, reads_issued)` (`NOC0_BASE + NIU_MST_RD_RESP_RECEIVED`). Therefore this allowlist intentionally contains zero unguarded or deferred read sites.

| site | class | reason |
|---|---|---|
