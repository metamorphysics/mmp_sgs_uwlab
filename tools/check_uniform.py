#!/usr/bin/env python3
"""Looks in CUDA machine code for uniform registers (one a warp) that one branch overwrites while threads of the same warp,
in the other branch, still need the old value: what nvcc 13.4 does in some large kernels.
   check_uniform.py file.o|file.a|dump.sass ...      prints each place; exit code 1 if there is any"""
import os, re, subprocess, sys
from collections import defaultdict

INS = re.compile(r'\s*/\*([0-9a-f]+)\*/\s+(.*?);')
GUARD = re.compile(r'^@(!?)(U?P\w+)\s+')
NODST = re.compile(r'^(ST|BRA|BRX|JMP|RET|CALL|EXIT|BSYNC|BSSY|NOP|WARPSYNC|BREAK|BMOV|USTORE|KILL|BPT|UST)')

def regs(tok, wide):
    m = re.search(r'\bUR(\d+)\b', tok)
    return {int(m[1]) + k for k in range(wide)} if m else set()

def parse(text):
    """-> guard, op, uniform registers written, read"""
    g = GUARD.match(text); body = text[g.end():] if g else text
    op, _, rest = body.partition(' ')
    args = [a.strip() for a in rest.split(',')]
    wide = 4 if '.128' in op else 2 if ('.64' in op or 'WIDE' in op or op.startswith(('UIMAD.WIDE', 'UMOV.64'))) else 1
    w, r = set(), set()
    first = None
    if (op.startswith('U') or op.startswith(('R2UR', 'S2UR', 'CS2UR', 'LDCU'))) and not NODST.match(op):
        for i, a in enumerate(args):           # the first argument that is a uniform register, after predicates
            if re.match(r'^UP\w+$|^UPT$', a): continue
            if re.match(r'^UR\d+', a): first = i
            break
        if first is not None: w = regs(args[first], wide)
    for i, a in enumerate(args):
        if i != first:
            for m in re.finditer(r'\bUR(\d+)\b', a):
                r |= {int(m[1]) + k for k in range(2 if ('.64' in a or '.64' in op or 'WIDE' in op or 'c[' in a) else 1)}
    return (g[2] if g else None), op, w, r, args

def functions(ins):
    at = {a: i for i, (a, _) in enumerate(ins)}
    entry = {0}
    for _, t in ins:
        m = re.search(r'CALL\.REL\S*\s+(0x[0-9a-f]+)', t)
        if m and int(m[1], 16) in at: entry.add(at[int(m[1], 16)])
    e = sorted(entry); return at, list(zip(e, e[1:] + [len(ins)]))

def check(name, ins):
    P = [parse(t) for _, t in ins]; at, F = functions(ins); start = {f[0]: k for k, f in enumerate(F)}
    writes = [set() for _ in F]; callees = [set() for _ in F]
    for k, (a, b) in enumerate(F):
        for i in range(a, b):
            writes[k] |= P[i][2]
            m = re.search(r'0x[0-9a-f]+', ins[i][1]) if P[i][1].startswith('CALL.REL') else None
            if m and int(m[0], 16) in at: callees[k].add(start[at[int(m[0], 16)]])
    for _ in F:
        for k in range(len(F)):
            for c in callees[k]: writes[k] |= writes[c]
    found = []
    for k, (a, b) in enumerate(F):
        lead = {a}
        succ = {}
        for i in range(a, b):
            g, op, _, _, args = P[i]
            if op.startswith('BRA'):
                m = re.search(r'0x[0-9a-f]+', ins[i][1]); t = at.get(int(m[0], 16)) if m else None
                always = g in (None, 'PT') and not (args and re.match(r'!?U?P\d', args[0]))
                s = [] if always else [i + 1]
                if t is not None and a <= t < b: s.append(t); lead.add(t)
                succ[i] = s; lead.add(i + 1)
            elif op.startswith(('EXIT', 'RET')):
                succ[i] = [] if g in (None, 'PT') else [i + 1]; lead.add(i + 1)
        L = sorted(x for x in lead if x < b); idx = {x: n for n, x in enumerate(L)}; n = len(L); ends = L[1:] + [b]
        S = [[idx[x] for x in succ.get(e - 1, [e] if e < b else []) if x in idx] for e in ends]
        use, de, wr = [], [], []
        for x, e in zip(L, ends):
            u, d, w = set(), set(), {}
            for i in range(x, e):
                g, op, W, R, _ = P[i]
                u |= R - d
                if op.startswith('CALL.REL'):
                    m = re.search(r'0x[0-9a-f]+', ins[i][1]); c = start.get(at.get(int(m[0], 16)), None)
                    for q in (writes[c] if c is not None else ()): w.setdefault(q, i)
                for q in W: w.setdefault(q, i)
                if g is None: d |= W
            use.append(u); de.append(d); wr.append(w)
        live = [set() for _ in L]; change = True
        while change:
            change = False
            for v in range(n - 1, -1, -1):
                out = set().union(*[live[s] for s in S[v]]) if S[v] else set()
                x = use[v] | (out - de[v])
                if x != live[v]: live[v] = x; change = True
        # immediate postdominators, by bit sets
        full = (1 << (n + 1)) - 1; pd = [full] * n + [1 << n]; change = True
        while change:
            change = False
            for v in range(n - 1, -1, -1):
                x = full
                for s in (S[v] or [n]): x &= pd[s]
                x |= 1 << v
                if x != pd[v]: pd[v] = x; change = True
        def reach(v, stop):
            seen, todo = set(), [v]
            while todo:
                q = todo.pop()
                if q in seen or q == stop: continue
                seen.add(q); todo += S[q]
            return seen
        for v in range(n):
            i = ends[v] - 1
            g, op, _, _, args = P[i]
            if len(S[v]) < 2 or S[v][0] == S[v][1] or not op.startswith('BRA') or '.U' in op: continue
            if (g or '').startswith('UP') or (args and re.match(r'!?UP\d', args[0])): continue
            cand = pd[v] & ~(1 << v); stop = max((q for q in range(n + 1) if cand >> q & 1), key=lambda q: bin(pd[q]).count('1'))
            sides = [reach(s, stop) for s in S[v]]
            for p in (0, 1):
                here, there = sides[p] - sides[1 - p], S[v][1 - p]
                if there == stop: continue
                # needed on the other side before the threads meet again
                for q in here:
                    for ur, j in wr[q].items():
                        if ur in live[there]: found.append((ur, ins[i][0], ins[j][0], ins[j][1], ins[L[there]][0]))
    seen = {}
    for f in found: seen.setdefault((f[0], f[2]), f)
    print(f'{name}: {len(ins)} instructions, {len(F)} functions, {len(seen)} suspicious writes')
    for ur, br, j, t, o in sorted(seen.values(), key=lambda f: f[2])[:6]:
        print(f'   UR{ur}: written at {j:#x} ({t.strip()}) while the threads that went to {o:#x} at {br:#x} need it')
    return len(seen)

bad = 0
for path in sys.argv[1:]:
    text = open(path).read() if path.endswith(('.txt', '.sass')) else subprocess.run(
        [os.environ.get('CUOBJDUMP', 'cuobjdump'), '-sass', path], check=True, capture_output=True, text=True).stdout
    part = re.split(r'\n\s*Function : ', text)
    for p in part[1:]:
        name, _, code = p.partition('\n')
        ins = [(int(m[1], 16), m[2]) for m in map(INS.match, code.split('\n')) if m]
        if ins: bad += check(subprocess.run(['c++filt', name.strip()], capture_output=True, text=True).stdout.strip()[:90], ins)
sys.exit(bad > 0)
