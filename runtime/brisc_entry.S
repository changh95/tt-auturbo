// SPDX-License-Identifier: Apache-2.0
// Blackhole BRISC entry preamble with mandatory RISCV_IC_INVALIDATE (0xFFEF02E4).

.section .text.boot, "ax"
.global _start
.extern brisc_main

_start:
    j start

.section .text
start:
    li   sp, 0xFFB02000
    li   t0, 0xFFEF02E4
    li   t1, 0x1F
    sw   t1, 0(t0)
    fence
    j    start_fresh
    .balign 64
start_fresh:
    la t0, __bss_start
    la t1, __bss_end
1:
    bgeu t0, t1, 2f
    sw zero, 0(t0)
    addi t0, t0, 4
    j 1b
2:
    call brisc_main
loop:
    j loop
