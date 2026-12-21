#!/usr/bin/env python3
"""Build check (rules.py, every BRISC image): the wait bounds live in the tp register (brisc_qwen4.cpp q4_waits; set
once at boot by calibrate_waits). A write to tp anywhere else (a thread_local, a library, hand-written asm) would
silently change every wait's bound, so the build fails if any instruction outside calibrate_waits writes tp.
Usage: check_tp.py OBJDUMP IMAGE.elf"""
import re, subprocess, sys

ALLOWED = ('calibrate_waits',)
# Mnemonics whose first operand is a source, not a destination.
SOURCE_FIRST = re.compile(r'^(s[bhwd]|fs[wd]|b\w*|j|jr|ret|fence\S*|ebreak|ecall|nop|ttc?\w*|sfp\w*)$')

def main():
    objdump, elf = sys.argv[1], sys.argv[2]
    out = subprocess.run([objdump, '-d', '-C', '--no-show-raw-insn', elf], capture_output=True, text=True, check=True).stdout
    func, bad, writes = '?', [], 0
    for line in out.splitlines():
        m = re.match(r'^[0-9a-f]+ <(.+)>:$', line)
        if m:
            func = m.group(1)
            continue
        m = re.match(r'^\s+([0-9a-f]+):\s+(\S+)\s+([^#]*)', line)
        if not m:
            continue
        op, args = m.group(2), m.group(3).strip()
        first = args.split(',')[0].strip() if args else ''
        if first != 'tp' or SOURCE_FIRST.match(op):
            continue
        writes += 1
        if not any(a in func for a in ALLOWED):
            bad.append(f'  {m.group(1)}: {op} {args}   in {func}')
    if bad:
        sys.stderr.write(f'ERROR: {elf}: tp is written outside calibrate_waits (the wait bounds would change):\n' +
                         '\n'.join(bad) + '\n')
        sys.exit(1)
    if writes == 0:
        sys.stderr.write(f'ERROR: {elf}: no write to tp at all (calibrate_waits missing or renamed?)\n')
        sys.exit(1)
    print(f'{elf}: tp written only in calibrate_waits ({writes} instruction(s))')

main()
