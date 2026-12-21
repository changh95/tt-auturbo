# Read-site audit allowlist for `brisc_auturbo.cpp`

Every NoC read in `brisc_auturbo.cpp` passes through `at_noc_read`, which immediately follows `noc_wait_outstanding_id(0u)` with Blackhole Design (A) `noc_reads_landed(site)` (`NIU_MST_RD_RESP_RECEIVED`). Therefore this allowlist intentionally contains zero unguarded or deferred read sites.

| site | class | reason |
|---|---|---|
