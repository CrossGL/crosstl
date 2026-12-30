"""Physical std140 contracts and independent WebGL uniform-block results."""

import struct
from functools import lru_cache


# Field name, WebGL type, word offset, element count, array stride, matrix
# stride and row-major flag. The worker compares every field with reflection
# before uploading bytes. All offsets and strides here are in 32-bit words.
def _mat(kind="FLOAT_MAT3", *, row=False, count=1):
    return ("m[0]" if count > 1 else "m", kind, 0, count, 8 if count > 1 else 0, 4, row)


def _light(name, base):
    return [
        (f"{name}.color", "FLOAT_VEC4", base),
        (f"{name}.dir", "FLOAT_VEC4", base + 4),
    ]


def _scalars(prefix, kind="FLOAT"):
    return [(prefix + str(j), kind, j) for j in range(4)]


_LAYOUTS = {
    # ANGLE reports the extent through the last member, including array
    # strides but excluding tail padding after a trailing scalar.
    "uniform-buffer": (1, [("scale", "FLOAT", 0)]),
    "uniform-in-helper": (1, [("scale", "FLOAT", 0)]),
    "uniform-members": (4, _scalars("w")),
    "uniform-vector": (4, [("v", "FLOAT_VEC4", 0)]),
    "uniform-vector-packing": (4, [("a", "FLOAT_VEC3", 0), ("b", "FLOAT", 3)]),
    "uniform-array": (16, [("w[0]", "FLOAT", 0, 4, 4)]),
    "uniform-vector-array": (8, [("v[0]", "FLOAT_VEC4", 0, 2, 4)]),
    "uniform-std140-array": (9, [("e[0]", "FLOAT", 0, 2, 4), ("d", "FLOAT", 8)]),
    "uniform-struct": (12, [*_light("light", 0), ("tint", "FLOAT_VEC4", 8)]),
    "uniform-struct-copy": (12, [("tint", "FLOAT_VEC4", 0), *_light("light", 4)]),
    "uniform-struct-array": (16, [*_light("lights[0]", 0), *_light("lights[1]", 8)]),
    "uniform-integer": (4, _scalars("n", "INT")),
    "uniform-unsigned": (4, _scalars("u", "UNSIGNED_INT")),
    "uniform-integer-vector": (
        8,
        [("iv", "INT_VEC4", 0), ("uv", "UNSIGNED_INT_VEC4", 4)],
    ),
    "uniform-matrix": (16, [_mat("FLOAT_MAT4")]),
    "uniform-matrix2": (8, [_mat("FLOAT_MAT2")]),
    "uniform-matrix3": (16, [_mat(), ("v", "FLOAT_VEC4", 12)]),
    "uniform-non-square-matrix": (12, [_mat("FLOAT_MAT2x3"), ("v", "FLOAT_VEC4", 8)]),
    "uniform-row-major-matrix": (16, [_mat(row=True), ("v", "FLOAT_VEC4", 12)]),
    "uniform-row-major-non-square": (
        16,
        [_mat("FLOAT_MAT2x3", row=True), ("v", "FLOAT_VEC4", 12)],
    ),
    "uniform-row-major-array": (16, [_mat("FLOAT_MAT2", row=True, count=2)]),
    "uniform-bool": (
        4,
        [("b0", "BOOL", 0), ("x", "FLOAT", 1), ("b1", "BOOL", 2), ("y", "FLOAT", 3)],
    ),
    "uniform-bool-vector": (
        8,
        [
            ("f", "BOOL_VEC4", 0),
            ("g", "BOOL_VEC2", 4),
            ("h", "BOOL", 6),
            ("s", "FLOAT", 7),
        ],
    ),
    "uniform-std140-vector": (
        12,
        [
            ("a", "FLOAT", 0),
            ("b", "FLOAT_VEC3", 4),
            ("c", "FLOAT", 7),
            ("d", "FLOAT", 8),
            ("g", "FLOAT_VEC2", 10),
        ],
    ),
    "uniform-cbuffer-vector": (
        8,
        [
            ("a", "FLOAT", 0),
            ("b0", "FLOAT", 1),
            ("b1", "FLOAT", 2),
            ("b2", "FLOAT", 3),
            ("c", "FLOAT", 4),
            ("d", "FLOAT", 5),
            ("g", "FLOAT_VEC2", 6),
        ],
    ),
    "uniform-metal-vector": (
        8,
        [
            ("a", "FLOAT_VEC3", 0),
            ("pad0", "FLOAT", 3),
            ("b", "FLOAT", 4),
            ("c", "FLOAT", 5),
            ("g", "FLOAT_VEC2", 6),
        ],
    ),
}

NAMES = frozenset(_LAYOUTS)


def inputs(name):
    if name == "uniform-in-helper":
        return ["iin"]
    if name in {
        "uniform-array",
        "uniform-vector-array",
        "uniform-struct-array",
        "uniform-row-major-array",
    }:
        return ["fin", "iin"]
    return ["fin"]


def _weighted(values):
    return sum(value * (1 << i) for i, value in enumerate(values))


def _matrix(name, w, k):
    if name == "uniform-row-major-array":
        j = (k % 2) * 8
        x = w[j] - w[j + 1] * 0.5
        y = w[j + 4] - w[j + 5] * 0.5
        u = w[8] * 0.5 + w[12] * 2
        v = w[9] * 0.5 + w[13] * 2
        return x + 2 * y + 4 * u - v + 8 * w[1]
    if name == "uniform-matrix":
        rows = [w[r::4] for r in range(4)]
        return _weighted(a - b * 0.5 + 2 * c + d * 0.25 for a, b, c, d in rows) + w[6]
    if name == "uniform-matrix2":
        return w[0] - w[4] * 0.5 + 2 * (w[1] - w[5] * 0.5) + 4 * w[4]
    cols = 2 if "non-square" in name else 3
    row_major = "row-major" in name
    v = w[-4:]
    m = [
        [w[4 * r + c if row_major else 4 * c + r] for c in range(cols)]
        for r in range(3)
    ]
    result = _weighted(sum(a * b for a, b in zip(row, v)) for row in m)
    if cols == 2:
        return result + 8 * sum(m[r][1] * v[r] for r in range(3)) + m[2][1] * v[3]
    if row_major:
        result += 8 * sum(m[r][0] * v[r] for r in range(3))
    return result + m[1][2] * v[3]


def _float_result(name, w, k, f):
    if name == "uniform-in-helper":
        return (k * w[0] + 1) * 2
    if name == "uniform-buffer":
        return f * w[0]
    a, b, c, d = w[:4]
    if name == "uniform-members":
        return f * a + b * c - d
    if name == "uniform-vector-packing":
        return (f + a) * b - c * d
    if name == "uniform-vector":
        return f * _weighted(w)
    if name == "uniform-array":
        return f * (a + w[4] - w[8] * w[12] + w[4 * (k % 4)])
    if name == "uniform-std140-array":
        return f * (a + 2 * w[4] - 4 * w[8])
    if name == "uniform-vector-array":
        j = 4 * (k % 2)
        return f * (_weighted(w[j : j + 4]) + w[4 - j] - w[7 - j])
    if name == "uniform-struct":
        return f * (a + 2 * b + 4 * w[6] + 8 * w[7] + w[8] - w[11])
    if name == "uniform-struct-copy":
        return f * (w[4] + 2 * b + 9 * w[9] + w[7])
    if name == "uniform-struct-array":
        j = 8 * (k % 2)
        return f * (w[j] + 2 * w[13 - j] + 4 * w[j + 7] + 8 * w[10])
    if name == "uniform-std140-vector":
        return f * (a + 2 * _weighted(w[4:8]) - w[8] + w[10] * 0.5 + w[11] * 0.25)
    if name == "uniform-cbuffer-vector":
        return f * (_weighted(w[:5]) - w[5] + w[6] * 0.5 + w[7] * 0.25)
    if name == "uniform-metal-vector":
        return f * (_weighted(w[:3]) + 8 * w[4] + 16 * w[5] + w[6] * 0.5 + w[7] * 0.25)
    return f * _matrix(name, w, k)


def _draw(name, k):
    return sample(name, k, k, ((5 * k) % 16) * 0.5 - 3.75)


def sample(name, k, lane, f):
    """Pack upload k and evaluate its result for a given input lane."""
    size = _LAYOUTS[name][0]
    w = tuple(((13 * i + 17 * k) % 31 - 15) * 0.25 for i in range(size))
    if name == "uniform-bool":
        a, b = k & 1, (k >> 1) & 1
        x, y = w[1], w[3]
        return (
            struct.pack("<IfIf", a, x, b, y),
            f * (x if a else y) + (1 if b and not a else y * 2) + 4 * b,
        )
    if name == "uniform-bool-vector":
        x, y, z, t, g, h, j = tuple((k & i).bit_count() % 2 for i in range(1, 8))
        s = w[7]
        return (
            struct.pack("<7If", x, y, z, t, g, h, j, s),
            f * (s if x else 1) + (2 if g else 16) + 4 * t * h + 8 * j * s,
        )
    if name in ("uniform-integer", "uniform-integer-vector", "uniform-unsigned"):
        signed = ((k - 8) << 20, (3 - k) << 23, (k + 1) << 22, (k - 10) * 1000000)
        unsigned = (k << 20, (k + 160) << 24, 0x73412345 + 33 * k, (127 - k) << 24)
        if name == "uniform-integer":
            a, b, c, d = signed
            return struct.pack("<4i", *signed), f * (
                (a >> 20) + (b >> 20) - (c >> 22) + int(d / 1000000)
            )
        if name == "uniform-unsigned":
            a, b, c, d = unsigned
            return struct.pack("<4I", *unsigned), f * (
                (b >> 20) - (a >> 20) + c % 1000 + (d >> 24)
            )
        return struct.pack("<4i4I", *signed, *unsigned), f * (
            (signed[0] >> 20)
            + (signed[1] >> 20)
            + (signed[3] >> 24)
            + (unsigned[1] >> 24)
            - (unsigned[2] >> 24)
        )
    return struct.pack(f"<{size}f", *w), _float_result(name, w, lane, f)


@lru_cache(maxsize=len(NAMES))
def _rows(name):
    return [_draw(name, k) for k in range(16)]


def expected(name):
    return [component for _, value in _rows(name) for component in (value, 1, 2, 3)]


def parameters(name, direction):
    size, fields = _LAYOUTS[name]
    # The generator uses uvec4 registers for these alternate source layouts.
    # Only the translation may use them, and the exact byte size is unchanged.
    registers = (direction == "input" and name == "uniform-row-major-array") or (
        direction == "output"
        and name in {"uniform-cbuffer-vector", "uniform-metal-vector"}
    )
    return {
        "size": size,
        "fields": fields,
        "registers": registers,
        "rows": [struct.unpack(f"<{size}I", data) for data, _ in _rows(name)],
    }
