#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The BRISC stack budget (rules.py runs it on every BRISC image before its .bin): the deepest call chain from ROOT in
GCC's -fcallgraph-info=su call graph (FILE.ci) must fit BUDGET bytes. The build also fails on what the graph cannot
bound: recursion, a function whose stack is not static (dynamic or bounded allocation), and a call to a function without
a node (an external or indirect call). The BRISC stack is all of its 8 KB of local memory (brisc_entry.S sets sp to
0xFFB02000 and every section is in L1); below it there is no memory, so an overflow is undefined behaviour rather than
a fault. The firmware's stack canary (brisc_qwen4.cpp) is the run-time backstop.

Usage: check_stack.py FILE.ci ROOT BUDGET  (prints one line; exit 1 on a failure)"""
import re
import sys


def main():
    path, root, budget = sys.argv[1], sys.argv[2], int(sys.argv[3])
    text = open(path).read()
    usage, kind, name_of, edges = {}, {}, {}, {}
    for m in re.finditer(r'node:\s*\{\s*title:\s*"([^"]+)"\s*label:\s*"([^"]*)"', text):
        title, label = m.group(1), m.group(2)
        parts = label.split('\\n')
        name_of[title] = parts[0]
        for p in parts:
            mm = re.match(r'(\d+) bytes \(([a-z,]+)\)', p)
            if mm:
                usage[title], kind[title] = int(mm.group(1)), mm.group(2)
    for m in re.finditer(r'edge:\s*\{\s*sourcename:\s*"([^"]+)"\s*targetname:\s*"([^"]+)"', text):
        edges.setdefault(m.group(1), set()).add(m.group(2))
    roots = [t for t, n in name_of.items() if re.search(r'\b%s\(' % re.escape(root), n)]
    if len(roots) != 1:
        print(f'{path}: {len(roots)} nodes named {root}: cannot check the stack')
        return 1
    problems, memo = [], {}

    def deepest(t, path_):
        if t in path_:
            problems.append('recursion: ' + ' > '.join(name_of.get(x, x) for x in path_ + (t,)))
            return 0, []
        if t not in usage:
            problems.append(f'no stack size for {name_of.get(t, t)} (an external or indirect call)')
            return 0, []
        if kind[t] != 'static':
            problems.append(f'{name_of[t]}: {kind[t]} stack')
        if t in memo:
            return memo[t]
        best, chain = 0, []
        for c in sorted(edges.get(t, ())):
            d, ch = deepest(c, path_ + (t,))
            if d > best:
                best, chain = d, ch
        memo[t] = (usage[t] + best, [t] + chain)
        return memo[t]

    depth, chain = deepest(roots[0], ())
    names = ' > '.join(f'{name_of[t].split("(")[0].split()[-1]} {usage[t]}' for t in chain)
    if depth > budget:
        problems.append(f'the deepest chain is {depth} bytes, over the {budget}-byte budget')
    print(f'{path}: deepest stack chain {depth} of {budget} bytes ({names})' +
          ('' if not problems else '; FAILED: ' + '; '.join(sorted(set(problems)))))
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
