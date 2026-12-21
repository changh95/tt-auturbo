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
import sys

ISSUE = {'noc_read_async_id': 0, 'read_strip': 4}  # primitive -> the ID's argument index
CONDITIONAL = {'pf_read': (4, 5)}  # wrapper -> (ID argument, wait argument: `true` means guarded inside)
WAIT, GUARD = 'noc_wait_outstanding_id', 'noc_reads_landed'
CLASSES = {'U', 'B', 'D', 'W', 'T', 'G'}
KEYWORDS = {'if', 'for', 'while', 'switch', 'return', 'sizeof', 'alignof', 'decltype', 'static_assert', 'case'}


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
    print('check_reads self-test: ' + ('OK' if ok else 'FAILED'))
    return ok


def main():
    argv = sys.argv[1:]
    if argv == ['--self-test']:
        sys.exit(0 if self_test() else 1)
    depfile = target = None
    if '--depfile' in argv:
        i = argv.index('--depfile')
        depfile = argv[i + 1]
        del argv[i:i + 2]
    if '--target' in argv:
        i = argv.index('--target')
        target = argv[i + 1]
        del argv[i:i + 2]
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


main()
