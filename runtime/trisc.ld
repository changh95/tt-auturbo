/* SPDX-License-Identifier: Apache-2.0 */

ENTRY(_start)

SECTIONS
{
    . = trisc_base;
    .text : {
        *(.text.entry)
        *(.text*)
    }
    .rodata : {
        *(.rodata*)
        *(.srodata*)
    }
    .data : {
        *(.data*)
        *(.sdata*)
    }
    .bss : {
        *(.bss*)
        *(.sbss*)
        *(.scommon)
        *(COMMON)
    }
    ASSERT(SIZEOF(.bss) == 0, "trisc_auturbo must have zero .bss")
    ASSERT(. <= trisc_base + trisc_bytes - 32, "trisc_auturbo image overlaps its 32 B mailbox")
}
