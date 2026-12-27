"""OpenCL C library calls CrossGL can express directly when targeting OpenCL C.

Keep the names exact and local to this target. A spelling such as native_sin cannot be sent
to an unrelated generator as an implicitly declared function.
"""

# OpenCL C 3.0, sections 6.15.2 and 6.15.5. Both accuracy classes take float, including half_*.
_REDUCED_PRECISION = (
    "cos divide exp exp2 exp10 log log2 log10 powr recip rsqrt sin sqrt tan"
)
APPROXIMATE_MATH = {
    f"{prefix}_{op}": 2 if op in {"divide", "powr", "distance"} else 1
    for prefix, operations in (
        ("native", _REDUCED_PRECISION),
        ("half", _REDUCED_PRECISION),
        ("fast", "distance length normalize"),
    )
    for op in operations.split()
}
OPENCL_MATH = {
    **APPROXIMATE_MATH,
    "fract": 2,
    "lgamma_r": 2,
    "maxmag": 2,
    "minmag": 2,
    "nan": 1,
    "pown": 2,
    "rootn": 2,
    "sincos": 2,
}


# (lanes, half storage, alignment to vector size) for the OpenCL C 6.15.7 overloads
# whose vectors fit a CrossGL value. An aligned three-vector occupies four elements.
VECTOR_MEMORY = {}
for _op in ("vload", "vstore"):
    _modes = ("",) if _op == "vload" else ("", "_rte", "_rtn", "_rtp", "_rtz")
    for _width in (1, 2, 3, 4):
        if _width > 1:
            VECTOR_MEMORY[f"{_op}{_width}"] = (_width, False, False)
        for _suffix in _modes:
            _tail = "_half" + (str(_width) if _width > 1 else "") + _suffix
            VECTOR_MEMORY[_op + _tail] = (_width, True, False)
            if _width > 1:
                VECTOR_MEMORY[_op + "a" + _tail] = (_width, True, True)
# OpenCL C 6.15.6 returns signed masks from comparisons, including for double vectors.
OPENCL_COMPARISONS = frozenset(
    "isequal isnotequal isgreater isgreaterequal isless islessequal islessgreater".split()
)
OPENCL_FUNCTIONS = (
    frozenset(OPENCL_MATH)
    | frozenset(VECTOR_MEMORY)
    | OPENCL_COMPARISONS
    | {"bitselect", "select"}
)
