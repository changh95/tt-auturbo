# Read-site audit allowlist for `ncrisc_auturbo.cpp`

Every NoC1 DRAM read in `ncrisc_auturbo.cpp` passes through `ncrisc_dram_read`, which immediately follows `noc_wait_outstanding_id(0u)` with Blackhole Design (A) `noc_reads_landed(0x60u, reads_issued)` (`AT_NOC1_BASE + NIU_MST_RD_RESP_RECEIVED`). Therefore this allowlist intentionally contains zero unguarded or deferred read sites.

| site | class | reason |
|---|---|---|
