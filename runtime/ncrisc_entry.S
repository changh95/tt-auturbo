// SPDX-License-Identifier: Apache-2.0
// Blackhole NCRISC entry preamble: sets 8 KiB local SRAM stack and hardens CSR 0x7c0 (bits 3 + 18).

.section .text.entry, "ax"
.global _start
.extern ncrisc_main

_start:
    li sp, 0xFFB02000
    csrrsi zero, 0x7c0, 0x2
    lui    t1, 0x40
    fence
    csrrs  zero, 0x7c0, t1
    csrrci zero, 0x7c0, 0x2
    fence
    csrrsi zero, 0x7c0, 0x8
    fence
    call ncrisc_main
loop:
    j loop
