// SPDX-License-Identifier: Apache-2.0
// Blackhole TRISC0/1/2 entry preamble: disables store gathering (CSR 0x7c0 bit 18) and L1 dcache (bit 3).

.section .text.entry, "ax"
.global _start
.extern trisc_main

_start:
    li sp, 0xFFB01000
    csrrsi zero, 0x7c0, 0x2
    lui    t1, 0x40
    fence
    csrrs  zero, 0x7c0, t1
    csrrci zero, 0x7c0, 0x2
    fence
    csrrsi zero, 0x7c0, 0x8
    fence
    call trisc_main
loop:
    j loop
