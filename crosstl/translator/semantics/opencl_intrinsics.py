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
