"""How OpenCL C output discharges the rules a CrossGL program carries from its source language.

A program imported from a language with defined semantics where others leave the result undefined carries that
language's rule families (``#pragma cgl_rules(...)``, :mod:`..semantics.rule_table`); each target either computes the
rule natively or evaluates a CrossGL helper. OpenCL C 3.0 is based on C99:

- signed overflow is undefined (C99 6.5p5), integer division by zero gives no defined value, and a float-to-integer
  conversion of NaN or of an out-of-range value is implementation-defined unless it is a ``_sat`` conversion
  (section 6.4.3.3), so ``wrap``, ``udiv_zero``, ``convert_sat`` and ``ftoi_nan`` take the helpers;
- floating-point operations are IEEE 754 unless the program is built with ``-cl-fast-relaxed-math`` or
  ``-cl-unsafe-math-optimizations`` (section 5.8.4.2 of the OpenCL 3.0 API), so ``fp_ieee`` is native;
- ``round`` rounds halfway cases away from zero (section 6.15.2), so ``round_away`` is native;
- ``sin`` and ``cos`` are bounded at 4 ulp (section 7.4, single-precision table), more than the 2 ulp ``libm`` asks,
  so ``libm`` takes the helpers.

The entries are registered with the rule table when the OpenCL C generator is imported.
"""

from __future__ import annotations

from ..semantics.rule_table import (
    CONVERT_SAT,
    FP_IEEE,
    FTOI_NAN,
    LIBM,
    ROUND_AWAY,
    TARGET_ENTRIES,
    UDIV_ZERO,
    WRAP,
    TargetEntry,
)

__all__ = ["OPENCL_RULE_ENTRIES"]

_TARGET = "opencl"
OPENCL_RULE_ENTRIES = {
    (WRAP, _TARGET): TargetEntry(
        "polyfill",
        "OpenCL C 3.0 is based on C99, whose signed overflow is undefined (C99 6.5p5)",
    ),
    (UDIV_ZERO, _TARGET): TargetEntry(
        "polyfill",
        "OpenCL C 3.0 leaves the value of an integer division by zero unspecified",
    ),
    (CONVERT_SAT, _TARGET): TargetEntry(
        "polyfill",
        "OpenCL C 3.0 section 6.4.3.3: an out-of-range float-to-integer conversion is implementation-defined "
        "unless it is a _sat conversion",
    ),
    (FTOI_NAN, _TARGET): TargetEntry(
        "polyfill",
        "OpenCL C 3.0 section 6.4.3.3: converting a NaN to an integer type is implementation-defined unless it is "
        "a _sat conversion",
    ),
    (FP_IEEE, _TARGET): TargetEntry(
        "native",
        "OpenCL C compiles IEEE 754 arithmetic unless the program is built with -cl-fast-relaxed-math or "
        "-cl-unsafe-math-optimizations",
        configuration="clBuildProgram without -cl-fast-relaxed-math or -cl-unsafe-math-optimizations",
    ),
    (ROUND_AWAY, _TARGET): TargetEntry(
        "native",
        "OpenCL C 3.0 section 6.15.2: round returns the integral value nearest to x, rounding halfway cases away "
        "from zero",
    ),
    (LIBM, _TARGET): TargetEntry(
        "polyfill",
        "OpenCL C 3.0 section 7.4 bounds sin and cos at 4 ulp; the helper evaluates the function in 32-bit "
        "integer arithmetic (libm_trig.py)",
    ),
}
for _key, _entry in OPENCL_RULE_ENTRIES.items():
    TARGET_ENTRIES.setdefault(_key, _entry)
