"""The complex numbers of ``cuComplex.h``, as CUDA source.

The HIP importer writes the simple functions of ``hip_complex.h`` itself and takes the others from here. A ``cuFloatComplex`` is a ``float2`` whose ``x`` is the real part, and each function has one short definition, which
:mod:`.library_functions` reads with the program. Division and the absolute value scale their operands, as the headers
do, so that no square leaves the range of the type.
"""

from __future__ import annotations

__all__ = ["COMPLEX_TYPES", "complex_definition"]

COMPLEX_TYPES = {
    "cuComplex": "float2",
    "cuFloatComplex": "float2",
    "cuDoubleComplex": "double2",
}
_TWO = "{V} a, {V} b"
# Name after ``cu`` -> result, parameters and body.
_FUNCTIONS = {
    "Creal": ("{T}", "{V} a", "return a.x;"),
    "Cimag": ("{T}", "{V} a", "return a.y;"),
    "Conj": ("{V}", "{V} a", "return make_{V}(a.x, -a.y);"),
    "Cadd": ("{V}", _TWO, "return make_{V}(a.x + b.x, a.y + b.y);"),
    "Csub": ("{V}", _TWO, "return make_{V}(a.x - b.x, a.y - b.y);"),
    "Cmul": (
        "{V}",
        _TWO,
        "return make_{V}(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);",
    ),
    "Cfma": (
        "{V}",
        "{V} a, {V} b, {V} c",
        "return make_{V}(a.x * b.x + c.x - a.y * b.y, a.x * b.y + c.y + a.y * b.x);",
    ),
    "Cdiv": (
        "{V}",
        _TWO,
        "{T} s = {ONE} / (fabs{S}(b.x) + fabs{S}(b.y)); {T} ar = a.x * s; {T} ai = a.y * s; {T} br = b.x * s; "
        "{T} bi = b.y * s; s = {ONE} / (br * br + bi * bi); "
        "return make_{V}((ar * br + ai * bi) * s, (ai * br - ar * bi) * s);",
    ),
    "Cabs": (
        "{T}",
        "{V} a",
        "{T} v = fmax{S}(fabs{S}(a.x), fabs{S}(a.y)); {T} w = fmin{S}(fabs{S}(a.x), fabs{S}(a.y)); {T} t = w / v; "
        "return v == {ZERO} || isinf(v) ? v + w : v * sqrt{S}({ONE} + t * t);",
    ),
    "Csqabs": ("{T}", "{V} a", "return a.x * a.x + a.y * a.y;"),
}
_FLOAT = {"T": "float", "V": "float2", "S": "f", "ONE": "1.0f", "ZERO": "0.0f"}
_DOUBLE = {"T": "double", "V": "double2", "S": "", "ONE": "1.0", "ZERO": "0.0"}
_WRITTEN_BY_THE_HIP_IMPORTER = frozenset(
    "hipCrealf hipCreal hipCimagf hipCimag hipCaddf hipCadd hipCsubf hipCsub hipCmulf".split()
)
_CONVERSIONS = {
    "ComplexFloatToDouble": ("double2", "float2 a", "return make_double2(a.x, a.y);"),
    "ComplexDoubleToFloat": (
        "float2",
        "double2 a",
        "return make_float2((float)a.x, (float)a.y);",
    ),
}


def complex_definition(name):
    """The CUDA source of the function ``name`` of the complex number headers, or ``None``."""
    for type_name, vector in COMPLEX_TYPES.items():
        if name == f"make_{type_name}":
            scalar = vector[:-1]
            return (
                f"static __device__ {vector} {name}({scalar} r, {scalar} i) "
                f"{{ return make_{vector}(r, i); }}\n"
            )
    rest = name.removeprefix("cu").removeprefix("hip")
    if rest == name or name in _WRITTEN_BY_THE_HIP_IMPORTER:
        return None
    if rest in _CONVERSIONS:
        result, parameters, body = _CONVERSIONS[rest]
        return f"static __device__ {result} {name}({parameters}) {{ {body} }}\n"
    kinds = _DOUBLE
    if rest not in _FUNCTIONS and rest.endswith("f"):
        kinds, rest = _FLOAT, rest[:-1]
    if rest not in _FUNCTIONS:
        return None
    result, parameters, body = (part.format(**kinds) for part in _FUNCTIONS[rest])
    return f"static __device__ {result} {name}({parameters}) {{ {body} }}\n"
