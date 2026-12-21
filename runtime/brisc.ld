/* SPDX-License-Identifier: Apache-2.0 */

ENTRY(_start)

SECTIONS
{
    . = 0;
    .text : {
        KEEP(*(.text.boot))
        boot_end = .;
        /* Preserve Blackhole low L1 layout: boot jump at 0 and ARC scratch [0x10, 0x20). */
        . = 0x20;
        *(.text*)
    }
    ASSERT(boot_end <= 4, "brisc_auturbo boot code exceeds 4 B")
    .rodata : {
        *(.rodata*)
        *(.srodata*)
    }
    .data : {
        *(.data*)
        *(.sdata*)
    }
    .bss : {
        __bss_start = .;
        *(.bss*)
        *(.sbss*)
        *(.scommon)
        *(COMMON)
        . = ALIGN(4);
        __bss_end = .;
    }
    ASSERT(. <= 0x18000, "brisc_auturbo image overlaps AT_NCRISC_ADDR (0x18000)")
}
