#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Build check (rules.py): every BRISC NoC read is guarded against the RD_RESP lag, or allowlisted with a reason.

On Blackhole a read's transaction ID can go idle (NIU_MST_REQS_OUTSTANDING_ID == 0) before the whole read response is
in L1 (2026-12-05, the fast prefill's race). The firmware's guard is noc_reads_landed(site): it waits until
NIU_MST_RD_RESP_RECEIVED has caught up with every read issued (q4_reads_issued). This check lists every read site of
the BRISC firmware and requires, for each, either that guard on its path or an entry in the allowlist
(tools/read_sites.md, a markdown table: the audit's read-site list) with a class and a reason. The build fails on any
unguarded, unlisted site, on an allowlist entry that matches no site (stale), and on an entry for a guarded site.

Usage: check_reads.py ROOT_SOURCE ALLOWLIST.md [--depfile FILE --target NAME]   (prints the site table; exit 1 on errors)
       check_reads.py --dual-noc ROOT_SOURCE ALLOWLIST.md [--depfile FILE --target NAME]
       check_reads.py --dual-noc ELF_OR_DIS [ELF_OR_DIS ...] [--objdump OBJDUMP] [--allowlist ALLOW.md]
       check_reads.py --self-test

Method (source level, standard library only):
- Sources: ROOT_SOURCE and every header it includes with #include "..." that exists next to it, recursively. Comments,
  strings and character literals are blanked first. Every #if branch is checked (the test image's code too).
- Functions: definitions at file, namespace, extern "C" and struct scope (member functions as Struct::name). Lambdas
  and nested blocks belong to the enclosing function.
- Read sites: every call of an ISSUE primitive (noc_read_async_id: the ID is argument 0; read_strip: argument 4),
  except inside the primitives themselves, and every call of a CONDITIONAL wrapper (pf_read: the ID is argument 4; the
  call is guarded when its argument 5 is literally `true`, because pf_read then waits and calls noc_reads_landed: the
  check verifies that its body still does). Any other function that issues reads (a wrapper such as noc_read,
  root_dram, root_dram_side) is checked at its own read sites, so its callers inherit its status: one guard inside a
  wrapper covers every caller, and an unguarded wrapper is reported once, at the wrapper.
- Guarded: after the site, in the site's block or an enclosing block of the same function, the first
  noc_wait_outstanding_id(ID) with the site's ID (textually, ignoring spaces and literal suffixes) is followed by
  noc_reads_landed(...), at once or after further ID waits only; or noc_reads_landed(...) comes first. A wait or guard inside a block the site
  is not in (an if / loop that may not run) does not count.
- Otherwise the site is UNGUARDED (its ID wait exists but no guard follows it) or DEFERRED (no matching wait after it
  in the function: the wait is in another function or a later loop iteration) and needs an allowlist entry.
- Also reported: any NoC read command issued outside noc_read_async_id (NOC_READ_CMD_BUF triggered elsewhere: always an
  error, since q4_reads_issued would miss it), and every direct read of the per-ID outstanding counters outside
  noc_wait_outstanding_id (another way to decide that reads finished): those need allowlist entries too.

What it cannot see: a use of the data between the site and its guard (the guard must follow the first ID wait, the
point where the code itself treats the data as ready, so such a use would be a use before that wait); function
pointers (the firmware has none on these paths); a read issued through a macro (the raw-trigger rule fails the build).
The allowlist's reasons cover what the structure cannot: which consumer the data has and why the site is safe.

Site keys (stable across line moves): FUNCTION/CALLEE/ID#N, N counting that callee and ID in the function in source
order; raw counter reads: FUNCTION/OUTSTANDING#N. Allowlist classes: U (consumed by the Tensix: unpacker / FPU /
packer), B (read by the BRISC), D (deferred: the consumer waits elsewhere, named in the reason), W (a write or
throttle counter, not a read completion), T (test image only), G (guarded elsewhere: the reason starts with
`guarded in FUNCTION` or `guarded in FUNCTION as ID` (a rotating buffer's ID as that wait names it), and the check
verifies that FUNCTION has a noc_wait_outstanding_id with that ID followed by noc_reads_landed). F (forwarded by the NoC) is never accepted: a forwarded read must be guarded.
"""

import os
import re
import shutil
import subprocess
import sys

ISSUE = {'noc_read_async_id': 0, 'read_strip': 4}  # primitive -> the ID's argument index
CONDITIONAL = {'pf_read': (4, 5)}  # wrapper -> (ID argument, wait argument: `true` means guarded inside)
WAIT, GUARD = 'noc_wait_outstanding_id', 'noc_reads_landed'
CLASSES = {'U', 'B', 'D', 'W', 'T', 'G'}
KEYWORDS = {'if', 'for', 'while', 'switch', 'return', 'sizeof', 'alignof', 'decltype', 'static_assert', 'case'}

# Dual-NoC Blackhole hardware MMIO constants (NoC 0 = 0xFFB20000, NoC 1 = 0xFFB30000).
NOC0_BASE = 0xFFB20000
NOC1_BASE = 0xFFB30000
NOC_READ_CMD_CTRL_OFF = 0x040
NOC_RD_RESP_RECEIVED_OFF = 0x208
NOC_OUTSTANDING_ID_LO_OFF = 0x240
NOC_OUTSTANDING_ID_HI_OFF = 0x27C

NOC_BASES = {0: NOC0_BASE, 1: NOC1_BASE}
NOC_READ_TRIGGERS = {NOC0_BASE + NOC_READ_CMD_CTRL_OFF: 0, NOC1_BASE + NOC_READ_CMD_CTRL_OFF: 1}
NOC_RD_RESP_ADDRS = {NOC0_BASE + NOC_RD_RESP_RECEIVED_OFF: 0, NOC1_BASE + NOC_RD_RESP_RECEIVED_OFF: 1}

DUAL_ISSUE = {
    'noc_read_async_id': (0, 0),
    'noc0_read_async_id': (0, 0),
    'read_strip': (4, 0),
    'noc1_read_async_id': (0, 1),
    'read_strip_noc1': (4, 1),
}
DUAL_CONDITIONAL = {
    'pf_read': (4, 5, 0),
    'pf_read_noc1': (4, 5, 1),
}
DUAL_WAIT = {
    'noc_wait_outstanding_id': 0,
    'noc0_wait_outstanding_id': 0,
    'noc1_wait_outstanding_id': 1,
}
DUAL_GUARD = {
    'noc_reads_landed': 0,
    'noc0_reads_landed': 0,
    'noc1_reads_landed': 1,
}


def blank(text):
    """Comments, strings and character literals replaced by spaces (newlines kept, so offsets keep their lines)."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith('//', i):
            j = text.find('\n', i)
            j = n if j < 0 else j
            out.append(' ' * (j - i))
            i = j
        elif text.startswith('/*', i):
            j = text.find('*/', i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r'[^\n]', ' ', text[i:j]))
            i = j
        elif c in '"\'':
            j = i + 1
            while j < n and text[j] != c:
                j += 2 if text[j] == '\\' else 1
            j = min(j + 1, n)
            out.append(' ' * (j - i))
            i = j
        else:
            out.append(c)
            i += 1
    return ''.join(out)


def sources(root):
    """ROOT and the headers it includes with quotes (recursively, only those next to it), in inclusion order."""
    base, seen, order = os.path.dirname(root), set(), []

    def visit(path):
        if path in seen:
            return
        seen.add(path)
        order.append(path)
        with open(path, encoding='utf-8') as f:
            text = blank_preprocessor_strings(f.read())
        for m in re.finditer(r'^\s*#\s*include\s+"([^"]+)"', text, re.M):
            inc = os.path.join(base, m.group(1))
            if os.path.exists(inc):
                visit(inc)

    visit(root)
    return order


def blank_preprocessor_strings(text):
    """The text with comments removed but #include strings kept (for the include scan only)."""
    return re.sub(r'/\*.*?\*/', lambda m: re.sub(r'[^\n]', ' ', m.group(0)), re.sub(r'//[^\n]*', '', text), flags=re.S)


TOKEN = re.compile(r'[A-Za-z_]\w*|0[xX][0-9a-fA-F]+[uUlL]*|\d+[uUlL]*|::|->|\[\[|\]\]|#[^\n]*|\S')


def tokens(text):
    """(kind, text, offset) tokens; preprocessor lines become one 'pp' token each."""
    out = []
    for m in TOKEN.finditer(text):
        t = m.group(0)
        out.append(('pp' if t.startswith('#') else 'id' if re.match(r'[A-Za-z_]', t) else 'p', t, m.start()))
    return out


def match(toks, i, open_, close):
    """The index of the token closing the group opened at toks[i]."""
    depth = 0
    for j in range(i, len(toks)):
        if toks[j][1] == open_:
            depth += 1
        elif toks[j][1] == close:
            depth -= 1
            if depth == 0:
                return j
    raise ValueError(f'unbalanced {open_} at offset {toks[i][2]}')


def functions(toks):
    """(name, body_open, body_close) for every function definition (file / namespace / extern "C" / struct scope)."""
    found = []

    def scope(lo, hi, prefix):
        head_start, i = lo, lo
        while i < hi:
            k, t, _ = toks[i]
            if k == 'pp':
                head_start = i + 1
            elif t in (';', '}'):
                head_start = i + 1
            elif t == '{':
                head = [x[1] for x in toks[head_start:i] if x[0] != 'pp']
                close = match(toks, i, '{', '}')
                kind, name = classify(head, toks, head_start, i)
                if kind == 'scope':
                    scope(i + 1, close, prefix)
                elif kind == 'struct':
                    scope(i + 1, close, prefix + name + '::')
                elif kind == 'function':
                    found.append((prefix + name, i, close))
                i, head_start = close, close + 1
            i += 1

    scope(0, len(toks), '')
    return found


def classify(head, toks, start, brace):
    """What a `{` at declaration scope opens: ('scope'|'struct'|'function'|'skip', name)."""
    if not head:
        return 'skip', ''
    if 'namespace' in head or head == ['extern']:
        return 'scope', ''
    plain = strip_groups(head)
    depth = 0
    for t in plain:  # an initializer (`x = {...}`), not a default argument inside the parameter list
        depth += (t == '(') - (t == ')')
        if t == '=' and depth == 0:
            return 'skip', ''
    if plain and plain[0] == 'template':
        plain = plain[1:]
    for kw in ('struct', 'class', 'union'):
        if kw in plain and ')' not in plain:
            idx = plain.index(kw)
            name = plain[idx + 1] if idx + 1 < len(plain) and re.match(r'\w', plain[idx + 1]) else ''
            return 'struct', name
    if 'enum' in plain:
        return 'skip', ''
    # The parameter list: the last ')' before the brace (after it only qualifiers or a trailing return type).
    j = brace - 1
    while j >= start and toks[j][1] != ')':
        if toks[j][1] in (';', '{', '}'):
            return 'skip', ''
        j -= 1
    if j < start:
        return 'skip', ''
    depth, k = 0, j
    while k >= start:
        if toks[k][1] == ')':
            depth += 1
        elif toks[k][1] == '(':
            depth -= 1
            if depth == 0:
                break
        k -= 1
    if k <= start or toks[k - 1][0] != 'id' or toks[k - 1][1] in KEYWORDS | {'__attribute__', 'alignas'}:
        return 'skip', ''
    return 'function', toks[k - 1][1]


def strip_groups(head):
    """The head without [[...]], __attribute__((...)) and template <...> argument groups."""
    out, i = [], 0
    while i < len(head):
        t = head[i]
        if t == '[[':
            while i < len(head) and head[i] != ']]':
                i += 1
        elif t == '__attribute__' and i + 1 < len(head) and head[i + 1] == '(':
            depth = 0
            i += 1
            while i < len(head):
                depth += head[i] == '('
                depth -= head[i] == ')'
                if depth == 0:
                    break
                i += 1
        elif t == '<' and out and out[-1] == 'template':
            depth = 0
            while i < len(head):
                depth += head[i] == '<'
                depth -= head[i] == '>'
                if depth == 0:
                    break
                i += 1
        else:
            out.append(t)
        i += 1
    return out


def args_of(toks, open_):
    """The argument texts of the call whose '(' is toks[open_] (spaces removed), and the index of its ')'."""
    close = match(toks, open_, '(', ')')
    args, cur, depth = [], [], 0
    for k in range(open_ + 1, close):
        t = toks[k][1]
        if t in '([{':
            depth += 1
        elif t in ')]}':
            depth -= 1
        if t == ',' and depth == 0:
            args.append(''.join(cur))
            cur = []
        else:
            cur.append(t)
    args.append(''.join(cur))
    return [norm(a) for a in args], close


def norm(expr):
    """An ID expression for comparison: no spaces, integer literal suffixes dropped."""
    return re.sub(r'\b(0[xX][0-9a-fA-F]+|\d+)[uUlL]+\b', r'\1', expr.replace(' ', ''))


def block_chain(toks, lo, hi):
    """For each token index in (lo, hi): the innermost enclosing '{' index, and each '{' index's parent '{'."""
    inner, parent, stack = {}, {}, [lo]
    for i in range(lo + 1, hi):
        t = toks[i][1]
        if t == '{':
            parent[i] = stack[-1]
            stack.append(i)
        inner[i] = stack[-1]
        if t == '}':
            stack.pop()
    return inner, parent


def ancestors(b, parent):
    out = [b]
    while b in parent:
        b = parent[b]
        out.append(b)
    return out


def next_statement(toks, i, hi):
    """The index of the first token after the ';' that ends the statement containing toks[i]."""
    depth = 0
    for k in range(i, hi):
        t = toks[k][1]
        if t == '(':
            depth += 1
        elif t == ')':
            depth -= 1
        elif t == ';' and depth == 0:
            return k + 1
    return hi


def after_waits(toks, i, hi, inner):
    """The first statement after the ID wait at toks[i] and any ID waits straight after it (same block)."""
    n = next_statement(toks, i, hi)
    while n + 1 < hi and toks[n][1] == WAIT and toks[n + 1][1] == '(' and inner.get(n) == inner.get(i):
        n = next_statement(toks, n, hi)
    return n


def analyse(paths, guarded_waits=None):
    """Every read site: dicts with key, file, line, func, callee, id, status, detail. guarded_waits (if given) gets
    {function: {ID of every noc_wait_outstanding_id followed at once by noc_reads_landed}}."""
    sites, problems = [], []
    guarded_waits = {} if guarded_waits is None else guarded_waits
    for path in paths:
        with open(path, encoding='utf-8') as f:
            raw = f.read()
        text = blank(raw)
        toks = tokens(text)
        line_of = lambda off: raw.count('\n', 0, off) + 1
        for name, lo, hi in functions(toks):
            short = name.split('::')[-1]
            inner, parent = block_chain(toks, lo, hi)
            counts = {}
            for i in range(lo + 1, hi):
                if toks[i][1] == WAIT and i + 1 < hi and toks[i + 1][1] == '(':
                    a, _ = args_of(toks, i + 1)
                    n = after_waits(toks, i, hi, inner)
                    if n < hi and toks[n][1] == GUARD and inner.get(n) == inner.get(i):
                        guarded_waits.setdefault(name, set()).add(a[0])
            for i in range(lo + 1, hi):
                k, t, off = toks[i]
                if k != 'id' or i + 1 >= hi or toks[i + 1][1] != '(' or (i > 0 and toks[i - 1][1] in ('.', '->')):
                    continue
                if t in ('noc_trigger', 'noc_fire_cmd'):
                    a, _ = args_of(toks, i + 1)
                    if a and a[0] == 'NOC_READ_CMD_BUF' and short != 'noc_read_async_id':
                        problems.append(f'{os.path.basename(path)}:{line_of(off)}: {name}: a NoC read is triggered '
                                        f'outside noc_read_async_id (q4_reads_issued would not count it)')
                    continue
                if t == 'noc_rd' and short != WAIT:
                    a, _ = args_of(toks, i + 1)
                    if a and 'NOC_MST_REQS_OUTSTANDING_ID0' in a[0]:
                        key = f'{name}/OUTSTANDING'
                        counts[key] = counts.get(key, 0) + 1
                        sites.append(dict(key=f'{key}#{counts[key]}', file=os.path.basename(path), line=line_of(off),
                                          func=name, callee='noc_rd', id='-', status='COUNTER',
                                          detail='reads a per-ID outstanding counter directly'))
                    continue
                if t in ISSUE and short not in ISSUE and short not in CONDITIONAL:
                    a, close = args_of(toks, i + 1)
                    idx = ISSUE[t]
                elif t in CONDITIONAL and short not in CONDITIONAL:
                    a, close = args_of(toks, i + 1)
                    idx, wait_idx = CONDITIONAL[t]
                    if len(a) > wait_idx and a[wait_idx] == 'true':
                        ident = a[idx] if len(a) > idx else '?'
                        key = f'{name}/{t}/{ident}'
                        counts[key] = counts.get(key, 0) + 1
                        sites.append(dict(key=f'{key}#{counts[key]}', file=os.path.basename(path), line=line_of(off),
                                          func=name, callee=t, id=ident, status='GUARDED',
                                          detail=f'{t}(..., true) waits and guards inside'))
                        continue
                else:
                    continue
                ident = a[idx] if len(a) > idx else '?'
                key = f'{name}/{t}/{ident}'
                counts[key] = counts.get(key, 0) + 1
                status, detail = guard_of(toks, i, close, hi, ident, inner, parent, line_of)
                sites.append(dict(key=f'{key}#{counts[key]}', file=os.path.basename(path), line=line_of(off),
                                  func=name, callee=t, id=ident, status=status, detail=detail))
        # The conditional wrappers' contract: guarded inside when asked to wait.
        for name, lo, hi in functions(toks):
            if name in CONDITIONAL:
                body = ' '.join(x[1] for x in toks[lo:hi + 1])
                if not re.search(rf'\b{WAIT}\s*\(.*?\)\s*;\s*{GUARD}\s*\(', body):
                    problems.append(f'{os.path.basename(path)}: {name}: its wait path no longer calls {GUARD} right '
                                    f'after {WAIT} (CONDITIONAL contract)')
    return sites, problems


def guard_of(toks, site, close, hi, ident, inner, parent, line_of):
    """(status, detail) of the read site at toks[site] (its call closes at toks[close])."""
    chain = set(ancestors(inner.get(site, -1), parent))
    for k in range(close + 1, hi):
        if toks[k][0] != 'id' or k + 1 >= hi or toks[k + 1][1] != '(' or inner.get(k) not in chain:
            continue
        if toks[k][1] == GUARD:
            a, _ = args_of(toks, k + 1)
            return 'GUARDED', f'{GUARD}({a[0]}) at line {line_of(toks[k][2])}'
        if toks[k][1] == WAIT:
            a, _ = args_of(toks, k + 1)
            if a[0] != ident:
                continue
            n = after_waits(toks, k, hi, inner)
            if n < hi and toks[n][1] == GUARD and inner.get(n) == inner.get(k):
                g, _ = args_of(toks, n + 1)
                return 'GUARDED', f'{WAIT}({ident}) then {GUARD}({g[0]}) at line {line_of(toks[n][2])}'
            return 'UNGUARDED', f'{WAIT}({ident}) at line {line_of(toks[k][2])} has no {GUARD} after it'
    return 'DEFERRED', f'no {WAIT}({ident}) after it in this function (the wait is elsewhere)'


def allowlist(path):
    """{key: (class, reason)} from the markdown table rows `| key | class | reason |` (backticks optional)."""
    entries, errors = {}, []
    with open(path, encoding='utf-8') as f:
        for n, line in enumerate(f, 1):
            cells = [c.strip().strip('`') for c in line.strip().strip('|').split('|')]
            if not line.lstrip().startswith('|') or len(cells) < 3 or '/' not in cells[0] or cells[0] == 'key':
                continue
            key, cls, reason = cells[0], cells[1], cells[2]
            if cls not in CLASSES:
                errors.append(f'{path}:{n}: {key}: class {cls!r} is not one of {sorted(CLASSES)} (F: guard it instead)')
            elif not reason:
                errors.append(f'{path}:{n}: {key}: no reason')
            elif key in entries:
                errors.append(f'{path}:{n}: {key}: listed twice')
            else:
                entries[key] = (cls, reason)
    return entries, errors


def check(root, allow_path):
    paths = sources(root)
    guarded_waits = {}
    sites, errors = analyse(paths, guarded_waits)
    allowed, aerrors = allowlist(allow_path)
    errors += aerrors
    for s in sites:
        entry = allowed.get(s['key'])
        if entry and entry[0] == 'G':
            m = re.match(r'guarded in ((?:\w+::)*\w+)(?: as (\S+?))?[:;,.]?(?:\s|$)', entry[1])
            wid = norm(m.group(2)) if m and m.group(2) else s['id']  # (`as ID`: a rotating buffer's later name)
            if not m or wid not in guarded_waits.get(m.group(1), set()):
                errors.append(f"{s['file']}:{s['line']}: {s['key']}: class G, but "
                              f"{m.group(1) if m else '(no `guarded in FUNCTION`)'} has no {WAIT}({wid}) "
                              f"followed by {GUARD}")
                del allowed[s['key']]
                s['status'] += ' (G entry not verified)'
    keys = {s['key'] for s in sites}
    for s in sites:
        if s['status'] == 'GUARDED':
            if s['key'] in allowed:
                errors.append(f"{s['file']}:{s['line']}: {s['key']}: guarded, but listed in {allow_path} (remove it)")
        elif s['key'] in allowed:
            s['status'] = f"ALLOWED {allowed[s['key']][0]}"
        else:
            errors.append(f"{s['file']}:{s['line']}: {s['key']}: {s['status']}: {s['detail']}")
    for key in sorted(set(allowed) - keys):
        errors.append(f'{allow_path}: {key}: matches no read site (stale entry)')
    return paths, sites, errors


def report(sites):
    width = max((len(s['key']) for s in sites), default=10)
    lines = [f"{s['key']:<{width}}  {s['status']:<10}  {s['file']}:{s['line']}  {s['detail']}" for s in sites]
    counts = {}
    for s in sites:
        counts[s['status']] = counts.get(s['status'], 0) + 1
    return '\n'.join(lines) + '\n' + ', '.join(f'{v} {k}' for k, v in sorted(counts.items())) + '\n'


def _guard_body_noc_errors(path, name, body_toks, expected_noc):
    """Verify a guard function body accesses RD_RESP_RECEIVED on expected_noc (not the opposite NoC)."""
    body = ' '.join(body_toks)
    noc0_markers = ('NOC0_BASE', '0xFFB20000', '0xffb20000', 'noc_rd', 'noc0_rd')
    noc1_markers = ('AT_NOC1_BASE', 'NOC1_BASE', '0xFFB30000', '0xffb30000', 'noc1_rd')
    has_n0 = any(m in body for m in noc0_markers)
    has_n1 = any(m in body for m in noc1_markers)
    has_resp = 'RD_RESP_RECEIVED' in body or '0x208' in body or '520' in body
    errs = []
    if not has_resp:
        errs.append(f'{os.path.basename(path)}: {name}: guard body does not read NIU_MST_RD_RESP_RECEIVED')
    if expected_noc == 0 and (has_n1 or not has_n0):
        errs.append(
            f'{os.path.basename(path)}: {name}: cross-NoC guard mismatch (U): '
            f'NoC 0 guard must read NoC 0 (0xFFB20000) RD_RESP_RECEIVED, not NoC 1 (0xFFB30000)'
        )
    if expected_noc == 1 and (has_n0 or not has_n1):
        errs.append(
            f'{os.path.basename(path)}: {name}: cross-NoC guard mismatch (U): '
            f'NoC 1 guard must read NoC 1 (0xFFB30000) RD_RESP_RECEIVED, not NoC 0 (0xFFB20000)'
        )
    return errs


def _after_waits_dual(toks, i, hi, inner, noc):
    """First statement after a NoC-matching ID wait at toks[i] and consecutive matching ID waits."""
    n = next_statement(toks, i, hi)
    while (
        n + 1 < hi
        and toks[n][1] in DUAL_WAIT
        and DUAL_WAIT[toks[n][1]] == noc
        and toks[n + 1][1] == '('
        and inner.get(n) == inner.get(i)
    ):
        n = next_statement(toks, n, hi)
    return n


def _guard_of_dual(toks, site, close, hi, ident, noc, inner, parent, line_of):
    """Dual-NoC source-level guard analysis: a NoC `noc` read requires a matching NoC `noc` guard."""
    chain = set(ancestors(inner.get(site, -1), parent))
    other = 1 - noc
    wrong_noc_line = None
    for k in range(close + 1, hi):
        if toks[k][0] != 'id' or k + 1 >= hi or toks[k + 1][1] != '(' or inner.get(k) not in chain:
            continue
        t = toks[k][1]
        if t in DUAL_GUARD:
            gnoc = DUAL_GUARD[t]
            a, _ = args_of(toks, k + 1)
            arg0 = a[0] if a else ''
            if gnoc == noc:
                return 'GUARDED', f'NoC{noc}: {t}({arg0}) at line {line_of(toks[k][2])}'
            if wrong_noc_line is None:
                wrong_noc_line = (t, line_of(toks[k][2]))
        if t in DUAL_WAIT:
            wnoc = DUAL_WAIT[t]
            a, _ = args_of(toks, k + 1)
            if not a or a[0] != ident:
                continue
            if wnoc != noc:
                return (
                    'UNGUARDED',
                    f'cross-NoC guard mismatch (U): NoC{noc} read waited on NoC{wnoc} {t}({ident}) '
                    f'at line {line_of(toks[k][2])}',
                )
            n = _after_waits_dual(toks, k, hi, inner, noc)
            if n < hi and toks[n][1] in DUAL_GUARD and inner.get(n) == inner.get(k):
                gnoc = DUAL_GUARD[toks[n][1]]
                g, _ = args_of(toks, n + 1)
                g0 = g[0] if g else ''
                if gnoc == noc:
                    return (
                        'GUARDED',
                        f'NoC{noc}: {t}({ident}) then {toks[n][1]}({g0}) at line {line_of(toks[n][2])}',
                    )
                return (
                    'UNGUARDED',
                    f'cross-NoC guard mismatch (U): NoC{noc} read followed by NoC{gnoc} {toks[n][1]}({g0}) '
                    f'at line {line_of(toks[n][2])}',
                )
            return 'UNGUARDED', f'NoC{noc}: {t}({ident}) at line {line_of(toks[k][2])} has no NoC{noc} guard after it'
    if wrong_noc_line is not None:
        wt, wline = wrong_noc_line
        return (
            'UNGUARDED',
            f'cross-NoC guard mismatch (U): NoC{noc} read guarded only by NoC{other} {wt} at line {wline}',
        )
    return 'DEFERRED', f'NoC{noc}: no matching wait({ident}) after read in this function'


def analyse_dual_noc_source(paths, guarded_waits=None):
    """Dual-NoC source-level analysis separating NoC 0 (0xFFB20000) and NoC 1 (0xFFB30000)."""
    sites, problems = [], []
    guarded_waits = {} if guarded_waits is None else guarded_waits
    for path in paths:
        with open(path, encoding='utf-8') as f:
            raw = f.read()
        text = blank(raw)
        toks = tokens(text)
        line_of = lambda off: raw.count('\n', 0, off) + 1
        for name, lo, hi in functions(toks):
            short = name.split('::')[-1]
            if short in DUAL_GUARD:
                body_toks = [x[1] for x in toks[lo:hi + 1]]
                problems.extend(_guard_body_noc_errors(path, name, body_toks, DUAL_GUARD[short]))
            inner, parent = block_chain(toks, lo, hi)
            counts = {}
            for i in range(lo + 1, hi):
                t = toks[i][1]
                if t in DUAL_WAIT and i + 1 < hi and toks[i + 1][1] == '(':
                    wnoc = DUAL_WAIT[t]
                    a, _ = args_of(toks, i + 1)
                    n = _after_waits_dual(toks, i, hi, inner, wnoc)
                    if n < hi and toks[n][1] in DUAL_GUARD and DUAL_GUARD[toks[n][1]] == wnoc and inner.get(n) == inner.get(i):
                        guarded_waits.setdefault((name, wnoc), set()).add(a[0])
            for i in range(lo + 1, hi):
                k, t, off = toks[i]
                if k != 'id' or i + 1 >= hi or toks[i + 1][1] != '(' or (i > 0 and toks[i - 1][1] in ('.', '->')):
                    continue
                if t in ('noc_trigger', 'noc_fire_cmd', 'noc1_trigger', 'noc1_fire_cmd'):
                    tnoc = 1 if t.startswith('noc1_') else 0
                    allowed_issuer = 'noc1_read_async_id' if tnoc == 1 else 'noc_read_async_id'
                    a, _ = args_of(toks, i + 1)
                    if a and a[0] == 'NOC_READ_CMD_BUF' and short not in (allowed_issuer, 'noc0_read_async_id'):
                        problems.append(
                            f'{os.path.basename(path)}:{line_of(off)}: {name}: NoC{tnoc} read triggered '
                            f'outside {allowed_issuer}'
                        )
                    continue
                if t in ('noc_rd', 'noc0_rd', 'noc1_rd') and short not in DUAL_WAIT:
                    rnoc = 1 if t == 'noc1_rd' else 0
                    a, _ = args_of(toks, i + 1)
                    if a and 'NOC_MST_REQS_OUTSTANDING_ID0' in a[0]:
                        key = f'{name}/OUTSTANDING_NOC{rnoc}'
                        counts[key] = counts.get(key, 0) + 1
                        sites.append(dict(
                            key=f'{key}#{counts[key]}', file=os.path.basename(path), line=line_of(off),
                            func=name, callee=t, id='-', noc=rnoc, status='COUNTER',
                            detail=f'NoC{rnoc}: reads per-ID outstanding counter directly',
                        ))
                    continue
                if t in DUAL_ISSUE and short not in DUAL_ISSUE and short not in DUAL_CONDITIONAL:
                    a, close = args_of(toks, i + 1)
                    idx, noc = DUAL_ISSUE[t]
                elif t in DUAL_CONDITIONAL and short not in DUAL_CONDITIONAL:
                    a, close = args_of(toks, i + 1)
                    idx, wait_idx, noc = DUAL_CONDITIONAL[t]
                    if len(a) > wait_idx and a[wait_idx] == 'true':
                        ident = a[idx] if len(a) > idx else '?'
                        key = f'{name}/{t}/{ident}'
                        counts[key] = counts.get(key, 0) + 1
                        sites.append(dict(
                            key=f'{key}#{counts[key]}', file=os.path.basename(path), line=line_of(off),
                            func=name, callee=t, id=ident, noc=noc, status='GUARDED',
                            detail=f'NoC{noc}: {t}(..., true) waits and guards inside',
                        ))
                        continue
                else:
                    continue
                ident = a[idx] if len(a) > idx else '?'
                key = f'{name}/{t}/{ident}'
                counts[key] = counts.get(key, 0) + 1
                status, detail = _guard_of_dual(toks, i, close, hi, ident, noc, inner, parent, line_of)
                sites.append(dict(
                    key=f'{key}#{counts[key]}', file=os.path.basename(path), line=line_of(off),
                    func=name, callee=t, id=ident, noc=noc, status=status, detail=detail,
                ))
    return sites, problems


def check_dual_noc_source(root, allow_path):
    """Run Dual-NoC source-level verification against an allowlist."""
    paths = sources(root)
    guarded_waits = {}
    sites, errors = analyse_dual_noc_source(paths, guarded_waits)
    allowed, aerrors = allowlist(allow_path)
    errors += aerrors
    for s in sites:
        entry = allowed.get(s['key'])
        if entry and entry[0] == 'G':
            m = re.match(r'guarded in ((?:\w+::)*\w+)(?: as (\S+?))?[:;,.]?(?:\s|$)', entry[1])
            wid = norm(m.group(2)) if m and m.group(2) else s['id']
            noc = s.get('noc', 0)
            if not m or wid not in guarded_waits.get((m.group(1), noc), set()):
                errors.append(
                    f"{s['file']}:{s['line']}: {s['key']}: class G, but "
                    f"{m.group(1) if m else '(no `guarded in FUNCTION`)'} has no NoC{noc} wait({wid}) "
                    f"followed by NoC{noc} landing guard"
                )
                del allowed[s['key']]
                s['status'] += ' (G entry not verified)'
    keys = {s['key'] for s in sites}
    for s in sites:
        if s['status'] == 'GUARDED':
            if s['key'] in allowed:
                errors.append(f"{s['file']}:{s['line']}: {s['key']}: guarded, but listed in {allow_path} (remove it)")
        elif s['key'] in allowed:
            s['status'] = f"ALLOWED {allowed[s['key']][0]}"
        else:
            errors.append(f"{s['file']}:{s['line']}: {s['key']}: {s['status']}: {s['detail']}")
    for key in sorted(set(allowed) - keys):
        errors.append(f'{allow_path}: {key}: matches no read site (stale entry)')
    return paths, sites, errors


# ---------------------------------------------------------------------------
# Dual-NoC RISC-V ELF / Disassembly CFG Verifier
# ---------------------------------------------------------------------------

_RV_COND_BRANCHES = frozenset({
    'beq', 'bne', 'blt', 'bge', 'bltu', 'bgeu',
    'beqz', 'bnez', 'blez', 'bgez', 'bltz', 'bgtz',
    'bgt', 'ble', 'bgtu', 'bleu', 'c.beqz', 'c.bnez',
})
_RV_NO_RD_OPS = frozenset({
    'sw', 'sh', 'sb', 'sd', 'fsw', 'fsd', 'c.sw', 'c.swsp',
    'j', 'jr', 'ret', 'fence', 'fence.i', 'nop', 'ebreak', 'ecall', 'wfi',
}) | _RV_COND_BRANCHES
_RV_CALLER_SAVED = (
    'ra', 't0', 't1', 't2', 't3', 't4', 't5', 't6',
    'a0', 'a1', 'a2', 'a3', 'a4', 'a5', 'a6', 'a7',
)
_RV_NORETURN_SUBSTRS = ('wait_timeout', 'wait_failed', 'abort', '__assert', '_exit')
_MEM_OPERAND_RE = re.compile(r'^(-?(?:0[xX][0-9a-fA-F]+|\d+))\((\w+)\)$')
_OBJDUMP_FUNC_RE = re.compile(r'^[0-9a-fA-F]+\s+<([^>]+)>:\s*$')
_OBJDUMP_INSN_RE = re.compile(r'^\s+([0-9a-fA-F]+):\s+(?:[0-9a-fA-F]{4,8}\s+)?([a-zA-Z][\w.]*)(?:\s+(.*))?$')
_ASM_LABEL_RE = re.compile(r'^([A-Za-z_.][\w.$]*):\s*(?:#.*)?$')
_ASM_INSN_RE = re.compile(r'^\s+([a-zA-Z][\w.]*)(?:\s+(.*))?$')
_HEX_COMMENT_RE = re.compile(r'#\s*(?:0[xX])?([0-9a-fA-F]{6,8})\b')
_SYM_TARGET_RE = re.compile(r'<([^>+]+)(?:\+0x[0-9a-fA-F]+)?>')


def _parse_int(tok):
    t = tok.strip()
    if t.startswith(('-0x', '-0X')):
        return -int(t[3:], 16)
    if t.startswith(('0x', '0X')):
        return int(t[2:], 16)
    return int(t, 10)


def find_objdump(explicit=None):
    """Locate Blackhole SFPI riscv-tt-elf-objdump binary."""
    candidates = []
    if explicit:
        candidates.append(explicit)
    sfpi = os.environ.get('SFPI_PATH', '/opt/tenstorrent/sfpi')
    candidates.append(os.path.join(sfpi, 'compiler/bin/riscv-tt-elf-objdump'))
    candidates.append('/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-objdump')
    which_od = shutil.which('riscv-tt-elf-objdump')
    if which_od:
        candidates.append(which_od)
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    raise FileNotFoundError(
        'riscv-tt-elf-objdump not found; set SFPI_PATH or pass --objdump PATH'
    )


def _split_operands(code_part):
    """Split comma-separated operands without splitting commas inside demangled `<symbol(...)>`."""
    out, cur, depth = [], [], 0
    for ch in code_part:
        if ch == '<':
            depth += 1
            cur.append(ch)
        elif ch == '>':
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == ',' and depth == 0:
            tok = ''.join(cur).strip()
            if tok:
                out.append(tok)
            cur = []
        else:
            cur.append(ch)
    tok = ''.join(cur).strip()
    if tok:
        out.append(tok)
    return out


def _parse_disassembly_functions(dis_text):
    """Parse objdump -d output OR synthetic RISC-V assembly into per-function instruction tables."""
    funcs = []
    cur = None
    synth_pc = 0
    pending_labels = []

    def start_func(name):
        nonlocal cur, synth_pc, pending_labels
        cur = {'name': name, 'insns': [], 'pc_to_idx': {}, 'label_to_idx': {}}
        funcs.append(cur)
        synth_pc = 0
        pending_labels = []

    for lineno, raw_line in enumerate(dis_text.splitlines(), 1):
        line = raw_line.rstrip()
        if not line:
            continue
        m_fn = _OBJDUMP_FUNC_RE.match(line)
        if m_fn:
            start_func(m_fn.group(1))
            continue
        m_ins = _OBJDUMP_INSN_RE.match(line)
        if m_ins:
            if cur is None:
                start_func('<anonymous>')
            pc = int(m_ins.group(1), 16)
            op = m_ins.group(2).lower()
            rest = m_ins.group(3) or ''
            code_part, _, comment = rest.partition('#')
            ops = _split_operands(code_part) if code_part.strip() else []
            comment_addr = None
            mc = _HEX_COMMENT_RE.search('#' + comment) if comment else None
            if mc:
                comment_addr = int(mc.group(1), 16)
            idx = len(cur['insns'])
            cur['pc_to_idx'][pc] = idx
            for lbl in pending_labels:
                cur['label_to_idx'][lbl] = idx
            pending_labels = []
            cur['insns'].append({
                'pc': pc, 'line': lineno, 'op': op, 'ops': ops,
                'raw_rest': rest, 'comment_addr': comment_addr,
            })
            continue
        m_lbl = _ASM_LABEL_RE.match(line)
        if m_lbl:
            lbl = m_lbl.group(1)
            if lbl.startswith('.') or lbl.startswith('L'):
                if cur is None:
                    start_func('<anonymous>')
                pending_labels.append(lbl)
            else:
                start_func(lbl)
            continue
        stripped = line.lstrip()
        if stripped.startswith(('.', '#', ';', '/')) or 'file format' in line or 'Disassembly of section' in line:
            continue
        m_asm = _ASM_INSN_RE.match(line)
        if m_asm:
            if cur is None:
                start_func('<anonymous>')
            op = m_asm.group(1).lower()
            rest = m_asm.group(2) or ''
            code_part, _, comment = rest.partition('#')
            ops = _split_operands(code_part) if code_part.strip() else []
            comment_addr = None
            mc = _HEX_COMMENT_RE.search('#' + comment) if comment else None
            if mc:
                comment_addr = int(mc.group(1), 16)
            idx = len(cur['insns'])
            pc = synth_pc
            synth_pc += 4
            cur['pc_to_idx'][pc] = idx
            for lbl in pending_labels:
                cur['label_to_idx'][lbl] = idx
            pending_labels = []
            cur['insns'].append({
                'pc': pc, 'line': lineno, 'op': op, 'ops': ops,
                'raw_rest': rest, 'comment_addr': comment_addr,
            })
    return [f for f in funcs if f['insns']]


def _resolve_target(tok, func):
    """Resolve a branch/jump target token to (intra_idx_or_None, target_symbol_or_None)."""
    sym = None
    ms = _SYM_TARGET_RE.search(tok)
    if ms:
        sym = ms.group(1).strip()
    head = tok.split('<', 1)[0].strip()
    if head in func['label_to_idx']:
        return func['label_to_idx'][head], sym
    try:
        pc = int(head, 16)
        if pc in func['pc_to_idx']:
            return func['pc_to_idx'][pc], sym
    except ValueError:
        pass
    if sym is None and head:
        sym = head
    return None, sym


def _is_noreturn_symbol(sym):
    if not sym:
        return False
    return any(sub in sym for sub in _RV_NORETURN_SUBSTRS)


def _build_func_cfg_and_mmio(func):
    """Build instruction CFG and propagate constant registers to resolve NoC0/NoC1 MMIO addresses."""
    insns = func['insns']
    n = len(insns)
    succ = [[] for _ in range(n)]
    preds = [[] for _ in range(n)]
    exits = set()
    calls = {}       # idx -> callee symbol
    tail_calls = {}  # idx -> callee symbol

    for i, ins in enumerate(insns):
        op = ins['op']
        ops = ins['ops']
        if op == 'ret' or (op == 'jr' and ops and ops[0] == 'ra') or (
            op == 'jalr' and len(ops) >= 2 and ops[0] in ('zero', 'x0') and 'ra' in ops[1]
        ):
            exits.add(i)
            continue
        if op in _RV_COND_BRANCHES:
            if i + 1 < n:
                succ[i].append(i + 1)
            if ops:
                tidx, _ = _resolve_target(ops[-1], func)
                if tidx is not None and tidx not in succ[i]:
                    succ[i].append(tidx)
            continue
        if op == 'j' or (op == 'jal' and len(ops) == 2 and ops[0] in ('zero', 'x0')):
            tidx, sym = _resolve_target(ops[-1], func) if ops else (None, None)
            if tidx is not None:
                succ[i].append(tidx)
            else:
                if sym:
                    tail_calls[i] = sym
                if not _is_noreturn_symbol(sym):
                    exits.add(i)
            continue
        if op in ('jal', 'call', 'jalr'):
            sym = None
            if ops:
                _, sym = _resolve_target(ops[-1], func)
            if sym:
                calls[i] = sym
            if not _is_noreturn_symbol(sym) and i + 1 < n:
                succ[i].append(i + 1)
            continue
        if i + 1 < n:
            succ[i].append(i + 1)

    for i in range(n):
        for s in succ[i]:
            preds[s].append(i)

    # Fixed-point constant register propagation over CFG.
    in_states = [None] * n
    out_states = [None] * n

    def transfer(state, ins):
        st = dict(state)
        op = ins['op']
        ops = ins['ops']
        if op == 'lui' and len(ops) == 2:
            rd = ops[0]
            if rd not in ('zero', 'x0'):
                try:
                    st[rd] = (_parse_int(ops[1]) << 12) & 0xFFFFFFFF
                except ValueError:
                    st[rd] = None
            return st
        if op == 'li' and len(ops) == 2:
            rd = ops[0]
            if rd not in ('zero', 'x0'):
                try:
                    st[rd] = _parse_int(ops[1]) & 0xFFFFFFFF
                except ValueError:
                    st[rd] = None
            return st
        if op == 'mv' and len(ops) == 2:
            rd, rs1 = ops[0], ops[1]
            if rd not in ('zero', 'x0'):
                st[rd] = 0 if rs1 in ('zero', 'x0') else st.get(rs1, None)
            return st
        if op == 'addi' and len(ops) == 3:
            rd, rs1 = ops[0], ops[1]
            if rd not in ('zero', 'x0'):
                base = 0 if rs1 in ('zero', 'x0') else st.get(rs1, None)
                if base is not None:
                    try:
                        st[rd] = (base + _parse_int(ops[2])) & 0xFFFFFFFF
                    except ValueError:
                        st[rd] = None
                else:
                    st[rd] = None
            return st
        if op in ('jal', 'call', 'jalr'):
            for r in _RV_CALLER_SAVED:
                st[r] = None
            return st
        if op in _RV_NO_RD_OPS or op.startswith(('tt', 'sfp')):
            return st
        if ops:
            rd = ops[0]
            if rd not in ('zero', 'x0') and '(' not in rd:
                st[rd] = None
        return st

    def meet(states):
        if not states:
            return {}
        keys = set()
        for s in states:
            keys.update(s.keys())
        merged = {}
        for k in keys:
            vals = [s.get(k, None) for s in states]
            if any(v is None for v in vals):
                merged[k] = None
            else:
                first = vals[0]
                merged[k] = first if all(v == first for v in vals) else None
        return merged

    worklist = [0]
    in_wl = {0}
    while worklist:
        i = worklist.pop(0)
        in_wl.discard(i)
        pred_outs = [out_states[p] for p in preds[i] if out_states[p] is not None]
        new_in = meet(pred_outs) if pred_outs else {}
        if in_states[i] == new_in and out_states[i] is not None:
            continue
        in_states[i] = new_in
        new_out = transfer(new_in, insns[i])
        if out_states[i] != new_out:
            out_states[i] = new_out
            for s in succ[i]:
                if s not in in_wl:
                    worklist.append(s)
                    in_wl.add(s)

    # Resolve effective MMIO addresses for lw/sw instructions.
    read_issues = []       # (idx, noc, eff_addr)
    rd_resp_loads = {0: set(), 1: set()}
    outstanding_loads = {0: set(), 1: set()}

    for i, ins in enumerate(insns):
        op = ins['op']
        ops = ins['ops']
        if op not in ('sw', 'lw') or len(ops) < 2:
            continue
        mm = _MEM_OPERAND_RE.match(ops[1])
        if not mm:
            continue
        imm = _parse_int(mm.group(1))
        rs1 = mm.group(2)
        st = in_states[i] or {}
        base = 0 if rs1 in ('zero', 'x0') else st.get(rs1, None)
        eff = ((base + imm) & 0xFFFFFFFF) if base is not None else None
        if eff is None and ins['comment_addr'] is not None:
            ca = ins['comment_addr']
            if NOC0_BASE <= ca <= NOC1_BASE + 0xFFFF:
                eff = ca
        if eff is None:
            continue
        if op == 'sw' and eff in NOC_READ_TRIGGERS:
            read_issues.append((i, NOC_READ_TRIGGERS[eff], eff))
        elif op == 'lw' and eff in NOC_RD_RESP_ADDRS:
            rd_resp_loads[NOC_RD_RESP_ADDRS[eff]].add(i)
        elif op == 'lw':
            for noc_id, base_addr in NOC_BASES.items():
                if base_addr + NOC_OUTSTANDING_ID_LO_OFF <= eff <= base_addr + NOC_OUTSTANDING_ID_HI_OFF:
                    outstanding_loads[noc_id].add(i)

    # Identify pure-poll Design (A) landing guards: lw of NOC{k}_RD_RESP_RECEIVED on a CFG cycle
    # that does not pass through any read-issue instruction.
    all_issue_idxs = {idx for idx, _, _ in read_issues}

    def on_pure_poll_cycle(node):
        seen = set()
        stack = list(succ[node])
        while stack:
            cur_n = stack.pop()
            if cur_n == node:
                return True
            if cur_n in seen or cur_n in all_issue_idxs:
                continue
            seen.add(cur_n)
            stack.extend(succ[cur_n])
        return False

    guards = {
        0: {g for g in rd_resp_loads[0] if on_pure_poll_cycle(g)},
        1: {g for g in rd_resp_loads[1] if on_pure_poll_cycle(g)},
    }
    outstanding_polls = {
        0: {g for g in outstanding_loads[0] if on_pure_poll_cycle(g)},
        1: {g for g in outstanding_loads[1] if on_pure_poll_cycle(g)},
    }

    return {
        'name': func['name'],
        'insns': insns,
        'succ': succ,
        'exits': exits,
        'calls': calls,
        'tail_calls': tail_calls,
        'read_issues': read_issues,
        'guards': guards,
        'outstanding_polls': outstanding_polls,
    }


def _can_reach_exit(start_nodes, succ, exits, blocked):
    seen = set()
    stack = list(start_nodes)
    while stack:
        v = stack.pop()
        if v in seen or v in blocked:
            continue
        seen.add(v)
        if v in exits:
            return True
        stack.extend(succ[v])
    return False


def _reachable_in(start_nodes, succ, targets, blocked):
    """Return subset of `targets` reachable from `start_nodes` without passing through `blocked`."""
    found = set()
    seen = set()
    stack = list(start_nodes)
    while stack:
        v = stack.pop()
        if v in targets:
            found.add(v)
        if v in seen or v in blocked:
            continue
        seen.add(v)
        stack.extend(succ[v])
    return found


def _short_func_name(fname):
    """Extract readable function name from a demangled C++ symbol."""
    clean = fname.replace('(anonymous namespace)::', '')
    return clean.split('(', 1)[0].strip() or fname


def check_dual_noc_disassembly(dis_text, source_name='<disasm>', allow_path=None):
    """Verify NoC 0 (0xFFB20000) and NoC 1 (0xFFB30000) read-issue vs RD_RESP_RECEIVED guards in disassembly."""
    funcs = _parse_disassembly_functions(dis_text)
    cfgs = [_build_func_cfg_and_mmio(f) for f in funcs]

    # Identify helper functions that unconditionally guarantee a NoC 0 or NoC 1 Design (A) landing guard.
    helper_guards = {0: set(), 1: set()}
    for c in cfgs:
        for noc in (0, 1):
            if c['guards'][noc] and c['exits'] and not _can_reach_exit([0], c['succ'], c['exits'], c['guards'][noc]):
                helper_guards[noc].add(c['name'])
                short_name = _short_func_name(c['name']).split('::')[-1]
                helper_guards[noc].add(short_name)

    def _matches_helper(sym, noc):
        if not sym:
            return False
        if sym in helper_guards[noc]:
            return True
        short_sym = _short_func_name(sym).split('::')[-1]
        return short_sym in helper_guards[noc]

    allowed, errors = ({}, [])
    if allow_path:
        allowed, aerrors = allowlist(allow_path)
        errors.extend(aerrors)

    sites = []
    for c in cfgs:
        if not c['read_issues']:
            continue
        eff_guards = {0: set(c['guards'][0]), 1: set(c['guards'][1])}
        for idx, sym in c['calls'].items():
            for noc in (0, 1):
                if _matches_helper(sym, noc):
                    eff_guards[noc].add(idx)
        for idx, sym in c['tail_calls'].items():
            for noc in (0, 1):
                if _matches_helper(sym, noc):
                    eff_guards[noc].add(idx)

        counts = {}
        fname = c['name']
        short_fn = _short_func_name(fname)
        for idx, noc, trigger_addr in c['read_issues']:
            other = 1 - noc
            pc = c['insns'][idx]['pc']
            lineno = c['insns'][idx]['line']
            key_base = f'{short_fn}/NOC{noc}_READ'
            counts[key_base] = counts.get(key_base, 0) + 1
            key = f'{key_base}#{counts[key_base]}'

            succ_nodes = c['succ'][idx]
            if c['exits']:
                unguarded = _can_reach_exit(succ_nodes, c['succ'], c['exits'], eff_guards[noc])
            else:
                unguarded = not bool(_reachable_in(succ_nodes, c['succ'], eff_guards[noc], set()))

            want_resp = NOC_BASES[noc] + NOC_RD_RESP_RECEIVED_OFF
            other_resp = NOC_BASES[other] + NOC_RD_RESP_RECEIVED_OFF

            if not unguarded:
                hit_guards = sorted(_reachable_in(succ_nodes, c['succ'], eff_guards[noc], set()))
                g_desc = ', '.join(f"0x{c['insns'][g]['pc']:x}" for g in hit_guards[:3]) or 'guard'
                site = dict(
                    key=key, file=os.path.basename(source_name), line=lineno,
                    func=fname, callee=f'sw@0x{pc:x}', id=f'noc{noc}', noc=noc,
                    status='GUARDED',
                    detail=f'NoC{noc} read (0x{trigger_addr:08X}) guarded by NoC{noc} RD_RESP_RECEIVED '
                           f'(0x{want_resp:08X}) at {g_desc}',
                )
            else:
                other_hits = _reachable_in(succ_nodes, c['succ'], eff_guards[other], eff_guards[noc])
                other_blocks = bool(eff_guards[other]) and (
                    not _can_reach_exit(succ_nodes, c['succ'], c['exits'], eff_guards[noc] | eff_guards[other])
                    if c['exits'] else bool(other_hits)
                )
                out_hits = _reachable_in(succ_nodes, c['succ'], c['outstanding_polls'][noc], eff_guards[noc])
                if other_blocks or other_hits:
                    og = sorted(other_hits)
                    og_desc = f" at 0x{c['insns'][og[0]]['pc']:x}" if og else ''
                    detail = (
                        f'cross-NoC guard mismatch (U): NoC{noc} read (0x{trigger_addr:08X}) guarded only by '
                        f'NoC{other} RD_RESP_RECEIVED (0x{other_resp:08X}){og_desc}, '
                        f'missing NoC{noc} RD_RESP_RECEIVED (0x{want_resp:08X})'
                    )
                elif out_hits:
                    detail = (
                        f'NoC{noc} read (0x{trigger_addr:08X}) waits on OUTSTANDING_ID without '
                        f'NoC{noc} Design (A) RD_RESP_RECEIVED (0x{want_resp:08X}) landing guard (U)'
                    )
                else:
                    detail = (
                        f'NoC{noc} read (0x{trigger_addr:08X}) has no NoC{noc} Design (A) '
                        f'RD_RESP_RECEIVED (0x{want_resp:08X}) landing guard before return (U)'
                    )
                site = dict(
                    key=key, file=os.path.basename(source_name), line=lineno,
                    func=fname, callee=f'sw@0x{pc:x}', id=f'noc{noc}', noc=noc,
                    status='UNGUARDED', detail=detail,
                )

            if site['status'] == 'GUARDED':
                if site['key'] in allowed:
                    errors.append(
                        f"{site['file']}:{site['line']}: {site['key']}: guarded, but listed in {allow_path} (remove it)"
                    )
            elif site['key'] in allowed:
                site['status'] = f"ALLOWED {allowed[site['key']][0]}"
            else:
                errors.append(f"{site['file']}:{site['line']}: {site['key']}: UNGUARDED (U): {site['detail']}")
            sites.append(site)

    return sites, errors


def check_dual_noc_elf(elf_path, objdump=None, allow_path=None):
    """Disassemble a RISC-V ELF and run Dual-NoC NoC0/NoC1 Design (A) landing-guard verification."""
    od = find_objdump(objdump)
    res = subprocess.run(
        [od, '-d', '-C', '--no-show-raw-insn', str(elf_path)],
        capture_output=True, text=True, check=True,
    )
    return check_dual_noc_disassembly(res.stdout, source_name=str(elf_path), allow_path=allow_path)


def _is_elf_file(path):
    if str(path).endswith('.elf'):
        return True
    try:
        with open(path, 'rb') as f:
            return f.read(4) == b'\x7fELF'
    except OSError:
        return False


def _self_test_dual_noc():
    """Verify Dual-NoC source and ELF/disassembly checks, including cross-NoC guard mismatch detection."""
    import tempfile

    ok = True
    # 1. Synthetic disassembly check covering NoC0 good, NoC1 good, NoC0->NoC1 mismatch,
    #    NoC1->NoC0 mismatch, and missing Design (A) guard (OUTSTANDING_ID only).
    synth_dis = r'''
00001000 <good_noc0_read>:
    1000: lui a5,0xffb20
    1004: lw a7,520(a5) # ffb20208
    1008: li t0,1
    100c: sw t0,64(a5)
    1010: lw a4,520(a5) # ffb20208
    1014: sub a4,a4,a7
    1018: bltz a4,1010 <good_noc0_read+0x10>
    101c: ret

00001100 <good_noc1_read>:
    1100: lui a5,0xffb30
    1104: lw a7,520(a5) # ffb30208
    1108: li t0,1
    110c: sw t0,64(a5)
    1110: lw a4,520(a5) # ffb30208
    1114: sub a4,a4,a7
    1118: bltz a4,1110 <good_noc1_read+0x10>
    111c: ret

00001200 <bad_cross_noc0_to_noc1>:
    1200: lui a5,0xffb20
    1204: lui a6,0xffb30
    1208: li t0,1
    120c: sw t0,64(a5)
    1210: lw a4,520(a6) # ffb30208
    1214: sub a4,a4,a7
    1218: bltz a4,1210 <bad_cross_noc0_to_noc1+0x10>
    121c: ret

00001300 <bad_cross_noc1_to_noc0>:
    1300: lui a5,0xffb30
    1304: lui a6,0xffb20
    1308: li t0,1
    130c: sw t0,64(a5)
    1310: lw a4,520(a6) # ffb20208
    1314: sub a4,a4,a7
    1318: bltz a4,1310 <bad_cross_noc1_to_noc0+0x10>
    131c: ret

00001400 <bad_outstanding_only_noc0>:
    1400: lui a5,0xffb20
    1404: li t0,1
    1408: sw t0,64(a5)
    140c: lw a4,576(a5) # ffb20240
    1410: bnez a4,140c <bad_outstanding_only_noc0+0xc>
    1414: ret
'''
    sites, errs = check_dual_noc_disassembly(synth_dis, source_name='synth.dis')
    by_key = {s['key']: s for s in sites}
    expected = {
        'good_noc0_read/NOC0_READ#1': 'GUARDED',
        'good_noc1_read/NOC1_READ#1': 'GUARDED',
        'bad_cross_noc0_to_noc1/NOC0_READ#1': 'UNGUARDED',
        'bad_cross_noc1_to_noc0/NOC1_READ#1': 'UNGUARDED',
        'bad_outstanding_only_noc0/NOC0_READ#1': 'UNGUARDED',
    }
    for k, want_st in expected.items():
        got_st = by_key.get(k, {}).get('status', 'missing')
        if got_st != want_st:
            print(f'dual-noc self-test: {k}: got {got_st}, expected {want_st}')
            ok = False
    for frag in ('bad_cross_noc0_to_noc1', 'bad_cross_noc1_to_noc0', 'cross-NoC guard mismatch', 'OUTSTANDING_ID'):
        if not any(frag in e for e in errs):
            print(f'dual-noc self-test: missing expected error fragment {frag!r}: {errs}')
            ok = False

    # 2. Source-level Dual-NoC cross-guard check.
    src_dual = r'''
static void noc_reads_landed(uint32_t s) { while (noc_rd(NOC_RD_RESP_RECEIVED) < 1) {} }
static void noc1_reads_landed(uint32_t s) { while (noc1_rd(NOC_RD_RESP_RECEIVED) < 1) {} }
static void ok0(void) { noc_read_async_id(0u, 1, 2, 3, 4); noc_wait_outstanding_id(0u); noc_reads_landed(1u); }
static void ok1(void) { noc1_read_async_id(0u, 1, 2, 3, 4); noc1_wait_outstanding_id(0u); noc1_reads_landed(1u); }
static void bad_mix(void) { noc_read_async_id(0u, 1, 2, 3, 4); noc_wait_outstanding_id(0u); noc1_reads_landed(1u); }
'''
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, 'dual.cpp')
        allow = os.path.join(d, 'allow.md')
        with open(root, 'w') as f:
            f.write(src_dual)
        with open(allow, 'w') as f:
            f.write('| key | class | reason |\n|---|---|---|\n')
        _, s_sites, s_errs = check_dual_noc_source(root, allow)
    s_by_key = {s['key']: s['status'] for s in s_sites}
    if (
        s_by_key.get('ok0/noc_read_async_id/0#1') != 'GUARDED'
        or s_by_key.get('ok1/noc1_read_async_id/0#1') != 'GUARDED'
        or s_by_key.get('bad_mix/noc_read_async_id/0#1') != 'UNGUARDED'
        or not any('cross-NoC guard mismatch' in e for e in s_errs)
    ):
        print(f'dual-noc source self-test failed: sites={s_by_key} errs={s_errs}')
        ok = False
    return ok


def self_test():
    import tempfile
    src = r'''
static void read_strip(uint32_t c, uint32_t a, uint32_t b, uint32_t d, uint32_t id) { noc_read_async_id(id, c, a, d, b); }
Q4_PF_HOT void pf_read(uint32_t c, uint32_t s, uint32_t d, uint32_t b, uint32_t id, bool wait) {
    read_strip(c, s, b, d, id);
    if (wait) { noc_wait_outstanding_id(id); noc_reads_landed(2u); }
}
static void good(void) { read_strip(1, 2, 3, 4, 0u); noc_wait_outstanding_id(0); noc_reads_landed(7u); }
static void bad(void) { read_strip(1, 2, 3, 4, 0u); noc_wait_outstanding_id(0u); use(); /* "noc_reads_landed(" */ }
static void cond(bool x) { read_strip(1, 2, 3, 4, 1u); if (x) { noc_wait_outstanding_id(1u); noc_reads_landed(3u); } }
static void deferred(void) { for (int s = 0; s < 2; ++s) { read_strip(1, 2, 3, 4, s & 1u); } }
static void outer(void) { for (int s = 0; s < 2; ++s) { read_strip(1, 2, 3, 4, 2u); } noc_wait_outstanding_id(2u);
    noc_reads_landed(4u); }
static void wrapped(void) { pf_read(1, 2, 3, 4, 0u, true); pf_read(1, 2, 3, 4, 5u, false); noc_wait_outstanding_id(5u); }
namespace { struct Ops { void run() { read_strip(1, 2, 3, 4, 6u); } }; }
static void two(void) { read_strip(1, 2, 3, 4, 0u); read_strip(1, 2, 3, 4, 1u); noc_wait_outstanding_id(0u);
    noc_wait_outstanding_id(1u); noc_reads_landed(6u); }
static void issue_g(void) { read_strip(1, 2, 3, 4, 3u); }
static void wait_g(void) { noc_wait_outstanding_id(3u); noc_reads_landed(5u); }
static void rot(void) { for (int b = 0; b < 2; ++b) { noc_wait_outstanding_id(buf); noc_reads_landed(7u);
    read_strip(1, 2, 3, 4, buf ^ 1u); } }
static void issue_bad_g(void) { read_strip(1, 2, 3, 4, 8u); }
static void raw(void) { noc_trigger(NOC_READ_CMD_BUF); x = noc_rd(NOC_COUNTER_BASE + NOC_MST_REQS_OUTSTANDING_ID0 * 4); }
'''
    want = {'good/read_strip/0#1': 'GUARDED', 'bad/read_strip/0#1': 'UNGUARDED', 'cond/read_strip/1#1': 'DEFERRED',
            'deferred/read_strip/s&1#1': 'DEFERRED', 'outer/read_strip/2#1': 'GUARDED',
            'wrapped/pf_read/0#1': 'GUARDED', 'wrapped/pf_read/5#1': 'UNGUARDED', 'Ops::run/read_strip/6#1': 'DEFERRED',
            'raw/OUTSTANDING#1': 'COUNTER', 'issue_g/read_strip/3#1': 'ALLOWED G',
            'two/read_strip/0#1': 'GUARDED', 'two/read_strip/1#1': 'GUARDED',
            'rot/read_strip/buf^1#1': 'ALLOWED G'}
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, 'fw.cpp')
        with open(root, 'w') as f:
            f.write(src)
        allow = os.path.join(d, 'allow.md')
        with open(allow, 'w') as f:
            f.write('| key | class | reason |\n|---|---|---|\n| `deferred/read_strip/s&1#1` | U | test |\n'
                    '| `stale/read_strip/0#1` | U | gone |\n| `good/read_strip/0#1` | U | guarded |\n'
                    '| `bad/read_strip/0#1` | F | forwarded |\n| `issue_g/read_strip/3#1` | G | guarded in wait_g |\n'
                    '| `issue_bad_g/read_strip/8#1` | G | guarded in wait_g |\n'
                    '| `rot/read_strip/buf^1#1` | G | guarded in rot as buf: the next iteration |\n')
        _, sites, errors = check(root, allow)
    got = {s['key']: s['status'] for s in sites}
    ok = True
    for key, status in want.items():
        g = got.get(key, 'missing')
        if not (g == status or (status == 'DEFERRED' and g == 'ALLOWED U' and key.startswith('deferred'))):
            print(f'self-test: {key}: {g}, expected {status}')
            ok = False
    for frag in ('stale entry', 'guarded, but listed', "class 'F'", 'outside noc_read_async_id', 'raw/OUTSTANDING#1',
                 'bad/read_strip/0#1: UNGUARDED', 'issue_bad_g/read_strip/8#1: class G, but wait_g'):
        if not any(frag in e for e in errors):
            print(f'self-test: no error mentioning {frag!r}: {errors}')
            ok = False
    ok = _self_test_dual_noc() and ok
    print('check_reads self-test: ' + ('OK' if ok else 'FAILED'))
    return ok


def main():
    argv = sys.argv[1:]
    if argv == ['--self-test']:
        sys.exit(0 if self_test() else 1)
    dual_noc = False
    if '--dual-noc' in argv:
        dual_noc = True
        argv.remove('--dual-noc')
    depfile = target = objdump = allow_opt = None
    if '--depfile' in argv:
        i = argv.index('--depfile')
        depfile = argv[i + 1]
        del argv[i:i + 2]
    if '--target' in argv:
        i = argv.index('--target')
        target = argv[i + 1]
        del argv[i:i + 2]
    if '--objdump' in argv:
        i = argv.index('--objdump')
        objdump = argv[i + 1]
        del argv[i:i + 2]
    if '--allowlist' in argv:
        i = argv.index('--allowlist')
        allow_opt = argv[i + 1]
        del argv[i:i + 2]

    if dual_noc:
        if not argv:
            sys.stderr.write(__doc__)
            sys.exit(2)
        # Source-level Dual-NoC mode when invoked as `--dual-noc ROOT_SOURCE ALLOWLIST.md`.
        if len(argv) == 2 and argv[0].endswith(('.c', '.cc', '.cpp', '.cxx', '.h', '.hpp')) and argv[1].endswith('.md'):
            root, allow_path = argv
            paths, sites, errors = check_dual_noc_source(root, allow_path)
            sys.stdout.write(report(sites))
            if errors:
                sys.stderr.write(
                    f'ERROR: {len(errors)} Dual-NoC read site problem(s) (tools/check_reads.py --dual-noc):\n'
                    + '\n'.join('  ' + e for e in errors) + '\n'
                )
                sys.exit(1)
            if depfile:
                tmp = depfile + '.tmp'
                with open(tmp, 'w') as f:
                    f.write(f"{target or depfile}: {' '.join(paths + [allow_path])}\n")
                os.replace(tmp, depfile)
            return

        # ELF / disassembly Dual-NoC mode.
        all_sites, all_errors = [], []
        for item in argv:
            if _is_elf_file(item):
                s, e = check_dual_noc_elf(item, objdump=objdump, allow_path=allow_opt)
            else:
                with open(item, encoding='utf-8') as f:
                    dis_text = f.read()
                s, e = check_dual_noc_disassembly(dis_text, source_name=item, allow_path=allow_opt)
            all_sites.extend(s)
            all_errors.extend(e)
        sys.stdout.write(report(all_sites))
        if all_errors:
            sys.stderr.write(
                f'ERROR: {len(all_errors)} Dual-NoC ELF/disasm read site problem(s) (tools/check_reads.py --dual-noc):\n'
                + '\n'.join('  ' + e for e in all_errors) + '\n'
            )
            sys.exit(1)
        return

    if len(argv) != 2:
        sys.stderr.write(__doc__)
        sys.exit(2)
    root, allow_path = argv
    paths, sites, errors = check(root, allow_path)
    sys.stdout.write(report(sites))
    if errors:
        sys.stderr.write(f'ERROR: {len(errors)} NoC read site problem(s) (tools/check_reads.py; guard with '
                         f'noc_reads_landed or list in {allow_path} with a reason):\n' +
                         '\n'.join('  ' + e for e in errors) + '\n')
        sys.exit(1)
    if depfile:
        tmp = depfile + '.tmp'
        with open(tmp, 'w') as f:
            f.write(f"{target or depfile}: {' '.join(paths + [allow_path])}\n")
        os.replace(tmp, depfile)


if __name__ == '__main__':
    main()
