/* SPDX-License-Identifier: Apache-2.0 */

ENTRY(_start)

SECTIONS
{
    . = ncrisc_base;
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
    ASSERT(SIZEOF(.bss) == 0, "ncrisc_auturbo must have zero .bss")
    ASSERT(. <= ncrisc_base + ncrisc_bytes - 32, "ncrisc_auturbo image overlaps its 32 B mailbox")
}
