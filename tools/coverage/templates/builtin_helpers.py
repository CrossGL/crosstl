"""Probes that read a compute built-in in a helper function: ``<name>-in-helper`` for each built-in of
:data:`BUILTINS`.

A compute built-in is read in the kernel (:mod:`.glsl`, :mod:`.subgroups` and each language's own table) or in a
function it calls. Both probes add that value to the input at the invocation index. This keeps binding 0 live even
when an optimizer strips unused buffers, and gives invocations distinct results for a uniform built-in.

A built-in that is a global variable or a call in the language (GLSL's
``gl_WorkGroupSize``, CUDA's ``blockDim``, Slang's ``WorkgroupSize()``) is read in the helper itself; one that is an
entry-point parameter (an HLSL system value, a Metal attribute, a WGSL or Rust built-in) is passed to the helper, as
the language requires. So the probe of a language whose built-ins are entry-point parameters checks that CrossTL
passes the built-ins a CrossGL helper reads, and the CrossGL probe, which reads them in the helper, is the same for
every target. Each probe is derived from the built-in's own (:func:`builtin_probes`), so a built-in a language lacks
(:data:`.ABSENT`) has no helper probe either.
"""

from __future__ import annotations

import re
from dataclasses import replace

from .base import ABSENT, Template
from .subgroups import NAMES as SUBGROUP_NAMES

BUILTINS = (
    "local-invocation-id",
    "workgroup-id",
    "local-invocation-index",
    "num-workgroups",
    *SUBGROUP_NAMES,
)
NAMES = tuple(f"{name}-in-helper" for name in BUILTINS)

HELPER = "builtin_value"

# The statement every built-in's probe ends with, which stores the value it computes.
_STORE = re.compile(r"outp\[i\] = (?P<value>.+?);?")
# A parameter's attribute: an HLSL semantic, a Metal attribute, a WGSL built-in or a rust-gpu attribute.
_SEMANTIC = re.compile(r"\s*:\s*SV_\w+$|\s*\[\[[^\]]*\]\]$")
_ATTRIBUTE = re.compile(r"^(?:@builtin\(\w+\)|#\[spirv\(\w+\)\])\s*")


def _c(device: str = "") -> tuple:
    """C-family syntax: ``device`` precedes the helper (CUDA's and HIP's ``__device__``)."""

    def helper(params: list[str], lines: list[str], value: str) -> str:
        typed = ", ".join(_SEMANTIC.sub("", p) for p in params)
        inner = "".join(f"    {line}\n" for line in lines)
        return f"{device}float {HELPER}({typed}) {{\n{inner}    return {value};\n}}"

    def name(param: str) -> str:
        return _SEMANTIC.sub("", param).split()[-1]

    return helper, name, ";"


def _named(result: str, tail: str) -> tuple:
    """WGSL's and Rust's syntax, whose parameters are ``name: type``: ``tail`` returns the value."""

    def helper(params: list[str], lines: list[str], value: str) -> str:
        typed = ", ".join(_ATTRIBUTE.sub("", p) for p in params)
        inner = "".join(f"    {line}\n" for line in lines)
        return (
            f"fn {HELPER}({typed}) -> {result} {{\n{inner}    {tail.format(value)}\n}}"
        )

    def name(param: str) -> str:
        return _ATTRIBUTE.sub("", param).split(":")[0].strip()

    return helper, name, ";"


def _mojo() -> tuple:
    def helper(params: list[str], lines: list[str], value: str) -> str:
        inner = "".join(f"    {line}\n" for line in lines)
        return (
            f"def {HELPER}({', '.join(params)}) -> Float32:\n{inner}    return {value}"
        )

    return helper, lambda param: param.split(":")[0].strip(), ""


_SYNTAX = {
    "crossgl": _c(),
    "glsl": _c(),
    "gles": _c(),
    "hlsl": _c(),
    "slang": _c(),
    "metal": _c(),
    "opencl": _c(),
    "cuda": _c("__device__ "),
    "hip": _c("__device__ "),
    "wgsl": _named("f32", "return {};"),
    "rust": _named("f32", "{}"),
    "mojo": _mojo(),
}


def builtin_probes(
    templates: dict[str, Template], language: str
) -> dict[str, Template]:
    """Derive the direct and helper probes from each built-in's template. Keep the input read and output store
    in the kernel so the helper has only the parameters needed to compute the built-in.
    """
    if language not in _SYNTAX:
        return {name: ABSENT for name in NAMES} if language == "webgl" else {}
    helper, name, end = _SYNTAX[language]
    derived = {}
    for builtin in BUILTINS:
        template = templates.get(builtin)
        if template is None:
            continue
        if template is ABSENT:
            derived[f"{builtin}-in-helper"] = ABSENT
            continue
        *lines, store = template.body.split("\n")
        stored = _STORE.fullmatch(store)
        if not stored or template.program or template.output:
            raise ValueError(f"{language} {builtin}: not a probe that stores one value")
        params = (
            [p.strip() for p in template.params.split(",")] if template.params else []
        )
        declarations = "\n\n".join(
            part
            for part in (template.declarations, helper(params, lines, stored["value"]))
            if part
        )
        arguments = ", ".join(name(p) for p in params)
        derived[builtin] = replace(
            template,
            body="\n".join([*lines, f"outp[i] = fin[i] + {stored['value']}{end}"]),
        )
        derived[f"{builtin}-in-helper"] = replace(
            template,
            body=f"outp[i] = fin[i] + {HELPER}({arguments}){end}",
            declarations=declarations,
        )
    return derived
