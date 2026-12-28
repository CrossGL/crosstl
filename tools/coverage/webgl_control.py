"""Exact host checks for WebGL loops, branches and parameter passing."""

from array import array
from functools import lru_cache

# Capture mutable state alongside the scalar. Both shaders must expose the same
# branch and writeback values even when an error cancels out of the final sum.
_WITNESSES = {
    "conditional-side-effect": "float(k), r, s",
    "loop-condition-call": "float(k), acc, 3.0",
    "condition-assignment": "float(k), float(m), float(t)",
    "loop-counter-write": "float(n), acc, 3.0",
    "out-parameter": "a, b, 3.0",
    "inout-parameter": "a, 2.0, 3.0",
    "void-return": "x, y, 3.0",
    "out-parameter-forwarding": "a, b, 3.0",
    "inout-argument-lvalues": "values[0], values[1], values[2]",
    "aggregate-inout-parameter": "p.a, values[1], values[2]",
    "array-parameter": "values[0], values[1], values[2]",
    "value-parameter-mutation": "x, v.y, float(n)",
    "matrix-parameter": "m[1][1], n[1][1], 3.0",
    "struct-conditional": "r.a, s.b, q.b",
}


def witnesses(name):
    return _WITNESSES.get(name, "1.0, 2.0, 3.0")


def _pick(k):
    if k % 4 == 3 and k > 8:
        return 64
    return (1, 2 * k, k + 4, k + 4)[k % 4]


def _conditional(k):
    # Exactly one of bump and leap runs before the second condition.
    j = k + (16 if k % 2 else 1)
    r = 2 * j if k % 2 else j
    s = 0.5
    if j > 20:
        j += 16
        s = 2 * j
    return r + 64 * j + 4096 * s, j, r, s


def _branches(k, f):
    case = k % 4
    u = (k - 8) % (1 << 32)
    switch = {0: 3, 7: 2, 8: 1, 15: 4}.get(k, (u % 5) * 8)
    nested = (5 + (k // 4 % 2), (32, 56, 48, 32)[k // 4], 64, 64)[case]
    a = (f, 2 * f, 3, -f)[k // 4]
    b = 3 if k < 2 else 2 if k < 10 else 1
    c = 4 if k > 6 else 5 + f
    return {
        "if-else": 1 if f > 0 else 2,
        "switch": (1, 3)[k] if k < 2 else 2,
        "conditional-expression": max(f, 0),
        "switch-fallthrough": (3, 2, 4, 4)[case],
        "vector-conditional": 16 * f + 1 if k > 7 else 32 + 4 * f,
        "chained-conditional": a + 10 * b + 256 * c,
        "nested-switch": nested + f,
        "unsigned-switch": switch + f,
        "conditional-side-effect": _conditional(k),
        "switch-return": _pick(k) + 128 * _pick(k + 1),
        "switch-default-position": {2: 2, 5: 4, 8: 4, 3: 8}.get(k, 1) + 16 * (k - 3),
        "switch-case-scope": (2 * f, 3 + 5 * k, 4 * k + 0.5, 4 * k + 0.5)[case],
        "default-only-switch": 1 + 2 * k + 32 * bool(case),
    }


def _switch_in_loop(k, f):
    # Compose the six affine updates. Case 1 skips the trailing half.
    acc = 0
    for j in range(k, k + 6):
        acc = (acc + 1.5, acc, acc + f + 0.5, 2 * acc + 0.5)[j % 4]
    return acc


def _loop_condition(k):
    # Count the final failed advance() test and the for-loop initializer.
    tests = (44 - k) // 5
    start = k + 5 * (tests + 1)
    calls = (64 - start) // 5
    acc = tests - 1 + 32 * (calls - 1)
    end = start + 5 * calls
    return acc + 4096 * end, end, acc, 3


def _conditions(k):
    lim = k % 8
    stride = 3 + lim % 2
    iterations = 19 // stride
    t = 20 - stride * (iterations + 1)
    n = 2 * lim + 64 * iterations
    r = 6 + (k >= 8)
    total = n + (lim + 1) * 512 + (k + 1) * 8192 + r * 262144 - 2097152 + t * 4194304
    return total, lim + 1, -1, t


def _loops(k, f):
    j = k % 4
    n = 6 + j
    lim = k % 8
    count = (20 - k) // 3 + 1
    first = 2 * count
    rounds = (200 - first) // 64 + 1
    skipped = 3 * lim + 3
    total = sum(range(12)) - skipped
    attempts = 6 + 4 - j
    steps = (12 - lim) // 3
    end = lim + 3 * steps
    quarters = int(4 * (f + 4))
    cycle = (
        2 * (k // 4) + 1,
        128 + 3 * (k // 3 + 1),
        512 + 4 * ((k + 1) // 2),
        512 + 4 * ((k + 1) // 2),
    )[j]
    return {
        "for-loop": f * k,
        "while-loop": f * k,
        "do-while-loop": f * max(k, 1),
        "break": f * min(k, 8),
        "continue": f * (7 if k < 8 else 8),
        "loop-return": f + k if k < 8 else -1,
        "nested-loop": (
            f + sum(4 * a + b for a in range(4) for b in range(a + 1) if b != j)
        ),
        "switch-in-loop": _switch_in_loop(k, f),
        "do-while-continue": 10 + 0.5 * (1 + j) + f,
        "multi-variable-loop": (
            f + sum(15 * a + n for a in range((n + 1) // 2) if a != 1)
        ),
        "loop-in-switch": f + cycle,
        "infinite-loop": first + 64 * rounds + (k + 3 * count) * 1024,
        "loop-condition-call": _loop_condition(k),
        "for-loop-variants": steps + 64 + 640 + 3072 + end * 16384 + 4 * 262144,
        "loop-counter-write": (total + attempts * 128, attempts, total, 3),
        "unreachable-statement": (min(k, 8) + 1) // 2 + 16 * min(f, 1),
        "float-loop-counter": quarters * (quarters - 1) / 8 + 320 + quarters * 1024,
        "empty-statement": k * 65 + 32 * (k < 8),
        "condition-assignment": _conditions(k),
        "unsigned-countdown": (j + 1) * (j + 2) // 2 + 16 * lim + 15 * 1024 + 3 * 16384,
    }


def _lvalues(k, f):
    # The final copy may overwrite the very same element the first call grew.
    j = k % 3
    values = [1, 2, 3]
    values[j] = 2 * values[j] + 1
    values[2 - j] = 2 * f
    total = sum(x * 16**i for i, x in enumerate(values))
    total += f * 4096 + 2 * 65536 + (2 * k + 1) * 1048576
    return total, *values


def _parameters(k, f):
    lim = k % 8
    a, b = 2 * (f + 1), k
    x = 9 if k > 9 else 2 * k
    y = (0, 2, 4, 2)[k % 4]
    v = 2 * f + 4 + (0.5 + 2 * f) * ((lim + 1) // 2) * 16 - lim % 2
    total = v + (f + 6 + lim * 32) * 256
    p, q = (f, 1), (2, k)
    r = p if k > 7 else q
    s = p if k % 2 else q
    selected = r[0] + r[1] * 16 + s[0] * 256 + (s[1] + 4) * 4096 + k * 65536
    j = k % 3
    pick = j + k / 4 + 2 * (k - j) + (2 - j + k / 4) * 0.5
    return {
        "out-parameter": (3 * f, f, 2 * f, 3),
        "inout-parameter": (f + 1, f + 1, 2, 3),
        "array-parameter": ((3 * k + 6) * 10 + k, k, k + 1, k + 2),
        "struct-return": 9 * f,
        "struct-parameter": (2 * f + k) * 10 + f,
        "void-return": (x + 32 * y, x, y, 3),
        "inout-argument-lvalues": _lvalues(k, f),
        "aggregate-inout-parameter": (
            f + 1 + 3 * 16 + 256 + 2 * k * 4096 + (5 + f) * 65536,
            f + 1,
            2 * k,
            5 + f,
        ),
        "out-parameter-forwarding": (a + 0.5 + 32 * (b + a), a + 0.5, 2 * (b + a), 3),
        "value-parameter-mutation": (total, f, 0.5, lim),
        "matrix-parameter": (2 * k + 32 + 10 * 256 + 3 * 4096, 3, 10, 3),
        "struct-conditional": (selected, r[0], s[1] + 4, k),
        "const-parameter": 2 * lim + 1 + 3 * k + (4 * k + 0.5) * 64,
        "struct-array-parameter": pick * 16 + k / 4,
    }


def _values(k):
    f = ((5 * k) % 16) * 0.5 - 3.75
    return {
        **_branches(k, f),
        **_loops(k, f),
        **_parameters(k, f),
        "function-call": 2 * f,
        "function-overloading": 2 * f + 4 * k,
        "block-scope": 3200 + f,
        "nested-call": 3 * f + 3 + 2 * k,
        "forward-declaration": 4 * (f + k),
        "global-shadowing": 2 * k + 4 * (k % 4 + 1) + 8 * 64 + 2 * 4096,
        "intrinsic-name": (
            f * 0.5 + 1 + (2 * f - 1) * 16 + (f + 0.25) * 256 + f * f * 4096
        ),
        "sibling-redeclaration": (
            17 * k + 1 + 512 + 5 * 1024 + (2 if k > 7 else 4) * 8192
        ),
        # The shared short-circuit inputs repeat every six lanes. Two paths
        # leave the initial value alone, including a zero denominator.
        "short-circuit-logic": (1, 2, 2, -99, -99, 2)[k % 6],
    }


@lru_cache(maxsize=1)
def results():
    """Each input gets one RGBA32F pixel with the result and any witnesses."""
    rows = [_values(k) for k in range(16)]
    values = {}
    for name in rows[0]:
        words = array("f")
        for row in rows:
            item = row[name]
            words.extend(item if name in _WITNESSES else (item, 1, 2, 3))
        values[name] = words.tolist()
    return values
