#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""A firmware compile-and-link with a complete depfile (standard library only).

Usage: python3 tools/fwdeps.py DEPFILE TARGET -- COMPILER ARGS...
       python3 tools/fwdeps.py --self-test

GCC writes a single dependency file when one command compiles and links several sources (-MMD / -MF), and it holds only
the LAST source's headers (the firmware rules link brisc_entry.S, brisc_qwen4.cpp and, on the layer-major branch,
trisc_images.S in one command: their headers went untracked unless listed by hand in rules.py). This runs the command
unchanged, then each source (an argument ending in .c, .cc, .cpp, .S or .s) through the same compiler and flags with
-MM -MT TARGET, and writes one rule, TARGET: every source's headers in order, to DEPFILE (atomically, after the build
succeeded). The command's own -MMD / -MD / -MF options are refused (they would write a second, partial file).
"""

import os
import shlex
import subprocess
import sys
import tempfile

SOURCES = ('.c', '.cc', '.cpp', '.S', '.s')


def deps_of(text):
    """The dependencies of make rules (continuations joined; every rule's targets dropped)."""
    out = []
    for rule in text.replace('\\\n', ' ').splitlines():
        if ':' not in rule:
            continue
        _, _, rest = rule.partition(': ')
        out += shlex.split(rest) if '\\' in rest else rest.split()
    return out


def run(depfile, target, cmd):
    if any(a in ('-MMD', '-MD', '-MF', '-M', '-MM') for a in cmd):
        sys.exit('fwdeps: the command writes its own dependencies (-MMD / -MD / -MF): drop them')
    rc = subprocess.run(cmd).returncode
    if rc:
        return rc
    sources = [a for i, a in enumerate(cmd[1:], 1) if not a.startswith('-') and a.endswith(SOURCES)
               and cmd[i - 1] not in ('-o', '-MT', '-MQ', '-include', '-x')]
    base = []
    skip = False
    for i, a in enumerate(cmd):
        if skip:
            skip = False
            continue
        if a == '-o':
            skip = True
            continue
        if i and a in sources:
            continue
        base.append(a)
    deps = []
    for src in sources:
        p = subprocess.run(base + ['-MM', '-MT', target, src], capture_output=True, text=True)
        if p.returncode:
            sys.stderr.write(p.stderr)
            return p.returncode
        for d in deps_of(p.stdout):
            if d not in deps:
                deps.append(d)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(depfile) or '.', prefix='.fwdeps.')
    with os.fdopen(fd, 'w') as f:
        f.write(target + ': ' + ' \\\n '.join(deps) + '\n')
    os.replace(tmp, depfile)
    return 0


def self_test():
    """Two sources, each with its own header: plain -MMD keeps only the last one's; fwdeps keeps both."""
    cxx = os.environ.get('CXX', 'c++')
    with tempfile.TemporaryDirectory() as d:
        for name, text in (('a.h', '#define A 1\n'), ('b.h', '#define B 2\n'),
                           ('one.cpp', '#include "a.h"\nint one() { return A; }\n'),
                           ('two.cpp', '#include "b.h"\nint two() { return B; }\nint main() { return 0; }\n')):
            with open(os.path.join(d, name), 'w') as f:
                f.write(text)
        exe, plain, ours = (os.path.join(d, x) for x in ('x', 'plain.d', 'ours.d'))
        srcs = [os.path.join(d, 'one.cpp'), os.path.join(d, 'two.cpp')]
        subprocess.run([cxx, '-MMD', '-MF', plain, '-o', exe, *srcs], check=True)
        plain_deps = deps_of(open(plain).read())
        assert run(ours, exe, [cxx, '-o', exe, *srcs]) == 0
        ours_text = open(ours).read()
        ours_deps = deps_of(ours_text)
        assert ours_text.startswith(exe + ': '), ours_text
        a_h, b_h = os.path.join(d, 'a.h'), os.path.join(d, 'b.h')
        assert b_h in plain_deps and a_h not in plain_deps, ('the compiler no longer drops earlier sources?', plain_deps)
        assert a_h in ours_deps and b_h in ours_deps and srcs[0] in ours_deps and srcs[1] in ours_deps, ours_deps
        assert deps_of('t: x y \\\n z\nt: w\n') == ['x', 'y', 'z', 'w']
    print('fwdeps self-test: ok (plain -MMD keeps only the last source\'s headers; fwdeps keeps every source\'s)')
    return 0


def main():
    if sys.argv[1:] == ['--self-test']:
        return self_test()
    if len(sys.argv) < 5 or sys.argv[3] != '--':
        sys.exit(__doc__)
    return run(sys.argv[1], sys.argv[2], sys.argv[4:])


if __name__ == '__main__':
    sys.exit(main())
