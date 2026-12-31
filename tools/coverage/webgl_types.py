"""Host results for WebGL value types, indexing and aggregate copies."""

# Capture values whose packing might otherwise hide a changed lane. In the
# swizzle probe, the scalar alone uses only constant components of v.
WITNESSES = {
    "swizzle": "v.x, v.wzyx.w, v.xy.x",
    "swizzle-assignment": "v.x, v.y, v.z",
    "array-copy": "a[0], b[0], b[3]",
    "struct-copy": "a.a, b.a, b.b",
    "struct-array-copy": "a[j].b, b[j].b, b[0].a",
    "struct-array-member": "b.v[0], b.v[1], b.v[2]",
    # The scalar sum skips three components on some inputs and may hide
    # low bits in the others. Return each skipped component directly,
    # reserving a value outside the sample range for a bad packed one.
    "vector-array": (
        "pts[0].x == fin[i] ? pts[1].x : 16777216.0, "
        "pts[1].y == float(iin[i] + 100 * int(iin[i] - iin[i] / 3 * 3 == 1))"
        " ? pts[0].y : 16777216.0, "
        "pts[2].x == fin[i] + 2.0 ? pts[2].y : 16777216.0"
    ),
    "vector-dynamic-index": "v.y, v.z, v.w",
    "matrix-indexing": "c.x, c.y, m[0][0]",
    "matrix-array": "ms[0][0][0], ms[0][1][1], ms[1][1][1]",
    "matrix-resize": "b[2][2], c[3][3], n[1][2]",
    "struct-matrix-member": "b.m[0][0], c.m[0][0], c.m[1][1]",
    "global-variable": "before, counter, 3.0",
    "global-array": "table[0], table[1], table[2]",
    "nested-member-assignment": "b.items[0].pos.y, b.items[0].w[1], b.items[1].w[0]",
}


def _arrays(k, f):
    j = k % 4
    t = k % 3
    bins = [1, 2, 3]
    bins[t] = f
    table = [0, 1, 2, 3.5]
    table[j] += f
    total = sum(item * 16**index for index, item in enumerate(table))
    pts = f + 10 * (k + 100 * (t == 1)) + (f + 2) * 1024 + k * t + 100
    weights = (0.125, 0.25, 0.5, 1)
    return {
        "array": j * f,
        "array-initializer": (1 << j) + k,
        "array-copy": (11 * k + 12, k, 9, k + 3),
        "struct-array-member": (bins[0] * 64 + bins[1] * 8 + bins[2] + k * 512, *bins),
        "constant-array": weights[j] * f + weights[3 - j] * 16,
        "vector-array": (pts, f + 1, 100 * (t == 0), 2 * k + 100 * (t == 2)),
        "bool-array": ((k & 2) == 0) + 2 * bool(k & 4) + 4 * bool(k & 9) + 8 * k,
        "global-array": (total, *table[:3]),
        "constant-array-size": (k + 3) * (1 + 7 * 32) + (k + j) * (k % 8) * 8192,
        "array-return": f + 2 * f * 16 + (f + 1) * 256 + (2, 4, 3)[t] * 4096,
        "zero-initializer": k * 64.5 + (4096 << t),
    }


def _matrices(k, f):
    odd = k % 2
    # Each matrix is stored by column. Double one and replace the other
    # matrix's bottom-right entry, then read back both copies.
    a, b, c, d, e, g = (k, 1, 4, 4, 10, 2 * k) if odd else (2 * k, 2, 6, 2, 5, 4)
    matrices = a + b * 32 + c * 128 + d * 1024 + e * 8192 + g * 131072
    col = (2, 3) if odd else (k, 1)
    diagonal = 2 * (k + 3)
    basis = 2 * k + 4 * 16 + diagonal * 256 + 0.5 * 4096 + diagonal * 8192
    resize = f + 2 + 3 * 4 + 4 * 8 + 8 * 16 + 512 + 8 * 4096 + 5 * 8192 + 65536
    return {
        "matrix-indexing": (210 + col[0] + col[1] * 0.5, *col, k),
        "matrix-from-vectors": 120 + k,
        "matrix-column-assignment": 1 + 10 * k + 100 * f + 5000,
        "non-square-matrix": k + 6 + 12 * 16 + (k + 5) * 256 + 17 * 4096 + 5 * 65536,
        "diagonal-matrix": k * (1 + 4096) + (k + 2) * 65536,
        "matrix-array": (matrices, a, c, g),
        "struct-matrix-member": (basis, 2 * k, 0.5, diagonal),
        "constant-matrix": 2.125 * k + 1.25 * k * 16 + 4 * 256 + (-1, 1.5)[odd] * 4096,
        "matrix-resize": (resize, 1, 1, 5),
    }


def _vectors(k, f):
    j = k % 4
    v = [1, 2, 4, 8]
    v[j] = f
    dynamic = 100 * f + 10 * v[(j + 1) % 4] + v[0]
    dx, dy = (1, 3) if k % 2 else (2, k)
    offsets = ((0.5, 1), (-1, 2), (1.5, -0.5), (2, 3))
    x, y = offsets[j]
    a, b = offsets[3 - j]
    return {
        "swizzle": (4, f, f, f),
        "swizzle-assignment": (3071 + 100 * k, 3, k + 0.5, 2),
        "vector-constructor": f * 1000 + 100 + 20 + f + (f + 1) * 0.5,
        "vector-dynamic-index": (dynamic, *v[1:]),
        "expression-swizzle": (
            6 + 2 * 16 + 3 * 256 + (k + 3) * 4096 + dx * 65536 + dy * 1048576
        ),
        "vector-conversion": (
            k
            - 5 * 16
            + int(f * 4) * 256
            - 2 * 4096
            + 15 * 65536
            + ((k != 0) + 2) * 1048576
        ),
        "color-swizzle": f + 2 + k * 16 + 2 * 256 + 5 * 4096 + 65536,
        "constant-vector-array": x + b * 0.5 + (y + a * 0.5) * 16 + k * 64,
        "vector-truncation": f + 8 + 48 + (k + 80) * 64 + (2 * k + 7 * 32) * 8192,
        "bool-vector-conversion": (f != 0) + 4 * (k != 0) + 16 * (f > 1) + 32,
    }


def _structures(k, f):
    # The index selects one position to update, but the other item's
    # array supplies the second write. Verify both arrays independently.
    y, z, u, v = (2, 2 * k, 11, 4) if k % 2 else (2 * k, 3, 5, 9)
    bag = y + 32 * z + 1024 * u + 16384 * v + 262144 + 3 * 4194304
    x = k % 8
    copy = 0.5 + 16 * f + 7 * 256 + (7 if k % 3 == 2 else f) * 65536
    return {
        "struct": f + 1,
        "array-of-structs": f + 2,
        "nested-struct": k * 3 + 2,
        "struct-constructor": f + 2 * 10 + 3 * f * 100,
        "struct-copy": (10 * f + 11, f, 9, 2),
        "struct-vector-member": (
            k
            + 6 * 16
            + 2 * k * 128
            + 3 * 4096
            + 3 * 16384
            + 7 * 65536
            + (k % 4) * 1048576
        ),
        "nested-member-assignment": (bag, y, u, v),
        "struct-array-copy": (copy, f, 7, 0),
        "local-struct": (k + 4) * (1 + 2 * 64) + k * 4096,
        "constant-struct": 0.5 + k / 4 + 32 + 128 + 2 * k * 4096,
        "call-result-access": (
            2 * x
            + (x + 3) * 32
            + (x + 1) * 1024
            + (x + k % 3) * 32768
            + (x + 4) * 1048576
        ),
    }


def values(k, f):
    j = k % 4
    x = k % 8
    return {
        **_arrays(k, f),
        **_matrices(k, f),
        **_vectors(k, f),
        **_structures(k, f),
        "global-variable": (10 * (2 * f + 1) + 1, 1, 2 * f + 1, 3),
        "numeric-literals": 41 + (37 * k % 256) * 64 + 100.75 * 4,
        "multiple-declarators": f * 4 + 2 + (k + 1) * 64,
        "const-local": f * 3 + k * 2,
        "deferred-initialization": (f if k > 7 else 2) + (k + 2) * 16,
        "integer-literal-limits": 127 - 8 * 256 + 15 * 4096 + 65536 + (k - 16) * 131072,
        "global-constant": f * 2,
        "octal-literal": 15 + (8 + k) * 32 + x * 9 * 1024,
        "literal-suffixes": 25 + (7 + k) * 32 + k * 0.25 * 1024,
        "constant-expression": f * 3.5 + f * 7 * 16 + 10 * 256,
        "reserved-identifier": 2 * k + (3 * x + 1) * 32,
        "reserved-member-name": 3 * x + (3 * j + 1) * 32,
        "reserved-type-name": 2 * x + (3 + j) * 32,
        "reserved-global-name": 2 * f + (32 + 1024 if k % 2 else 16 + 4 * 1024),
    }
