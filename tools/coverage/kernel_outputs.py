"""Prove the loss of a scalar output in a simple CUDA, HIP or Mojo kernel."""

from __future__ import annotations

import re

# CUDA and HIP round trips pass the buffers as arguments. Direct CrossGL
# output can instead expose module-scope device pointer symbols.
_CPP = re.compile(
    r"^(?:extern +)?__global__ void \w+\(([^()]*)\)\s*\{([^{}]*)\}\s*\Z", re.M
)
_POINTER = re.compile(r"(?:(?:unsigned )?int|float|uint)\* ([ifu]in|outp)")
_DIRECTIVE = re.compile(
    r"#include <(?:cuda_runtime\.h|cuda_fp16\.h|device_launch_parameters\.h|cstdint|"
    r"hip/(?:hip_runtime|hip_runtime_api|math_functions|device_functions|hip_fp16)\.h)>"
    r"|#ifndef __HIP_CPU_RT__|#endif"
)
_MOJO = re.compile(r"^def \w+\(([^()\n]*)\) -> None:\n(.*)\Z", re.M | re.S)
_ARGUMENT = re.compile(
    r"([ifu]in|outp): UnsafePointer\[(?:U?Int|Float)32, MutAnyOrigin\]"
)
_IMPORT = re.compile(r"from (?:std\.(?:math|bit)|max\.gpu) import \*")
_READ = re.compile(r"\b[ifu]in\[(?:i|\(i \+ \d+u\)|Int\((?:i|\(i \+ \d+\))\))\]")
_LOCAL = re.compile(
    r"(?:(?:(?:unsigned )?(?:int|long long)|float|double|uint|u?int64_t) \w+|"
    r"var \w+(?:: \w+)?) = [\w (),.+*/<>-]+;?"
)
_CALL = re.compile(r"\b(\w+)\s*\(")
_CASTS = {
    "Int",
    "Int32",
    "UInt32",
    "Float32",
    "float",
    "double",
    "int",
    "uint",
    "int64_t",
    "uint64_t",
}


def _inputs(prefix: list[str], args: str, mojo: bool) -> set[str] | None:
    if mojo:
        if not all(_IMPORT.fullmatch(line) for line in prefix):
            return None
        pointer = _ARGUMENT
    else:
        globals_ = [line for line in prefix if not _DIRECTIVE.fullmatch(line)]
        if globals_:
            if args or not all(
                line.startswith("__device__ ") and line.endswith(";")
                for line in globals_
            ):
                return None
            args = ", ".join(line.removeprefix("__device__ ")[:-1] for line in globals_)
        pointer = _POINTER
    bindings = list(pointer.finditer(args))
    # A new or renamed slot may receive the result instead.
    if ", ".join(match[0] for match in bindings) != args:
        return None
    names = {match[1] for match in bindings}
    return names - {"outp"} if len(names) == len(bindings) else None


def candidate(language: str, code: str) -> bool:
    """Leave kernels with both a declaration and a possible use alone."""
    return language in ("cuda", "hip", "mojo") and code.count("outp") < 2


def dropped(language: str, code: str, probe: str) -> bool:
    """A single entry retains the inputs but only initializes private values."""
    mojo = language == "mojo"
    entry = (_MOJO if mojo else _CPP).search(code)
    if not entry:
        return False
    inputs = set(re.findall(r"\b([ifu]in)\[", probe))
    prefix = [line for line in code[: entry.start()].splitlines() if line.strip()]
    if not inputs or _inputs(prefix, entry[1], mojo) != inputs:
        return False

    # Keep only simple scalar initializers. A helper or alias could perform
    # the store on its own, so allow just the known inputs and probe calls.
    # The only extra subscripts in Mojo read the global thread index.
    body = _READ.sub("value", entry[2])
    if mojo:
        body = body.replace("SIMD[DType.uint32, 4]", "").replace(
            "global_idx_uint[0]", "index"
        )
    if re.search(r"\b(?:[ifu]in|outp)\b|\+\+|--", body):
        return False
    if set(_CALL.findall(body)) - _CASTS - set(_CALL.findall(probe)):
        return False
    return bool(body.strip()) and all(
        _LOCAL.fullmatch(line.strip()) for line in body.splitlines() if line.strip()
    )
