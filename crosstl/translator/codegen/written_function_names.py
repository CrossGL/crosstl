"""Built-in functions the HLSL, Metal, CUDA, HIP and Mojo generators may call by name, and the refusal of the rest.

The importers carry the built-in functions of the languages they read into the IR as plain calls
(:data:`~crosstl.translator.semantics.builtin_function_names.BUILTIN_FUNCTION_NAMES`), and each generator lowers the
ones it knows. A call a generator had no lowering for was written as it stands: Metal output called HLSL's ``lit``,
``msad4``, ``InterlockedAdd`` and ``GetDimensions``, GLSL's ``EmitVertex`` and CUDA's ``acosf``, and HLSL output
called MSL's ``absdiff`` and ``simd_sum``, GLSL's ``EmitVertex`` and C++'s ``alignof``. DXC and the Metal compiler
reject each of those as an undeclared identifier; a target that declared a function of the same name with another
meaning would have accepted it silently.

A generator also asks for the spelling of calls it never writes (a call a later lowering replaces, or an
intermediate it discards), so the refusal is decided on the output, as
:func:`~.written_type_names.refuse_written_foreign_types` decides it for types. :func:`written_foreign_call_names`
lists each unqualified call in the rendered program whose callee is a built-in function of a language the importers
read, is not a function the target defines and is not a function, macro or type the program declares;
:func:`refuse_written_foreign_calls` refuses each of them.

The target sets are the free functions of the specification inventories (``tests/conformance/inventory/data``), as
:mod:`~crosstl.translator.semantics.builtin_function_names` holds them, plus the operators that read as calls. An
object method (HLSL's ``Sample``, MSL's ``sample``) is called through its object, so a free call to one is refused.

- HLSL: the intrinsics DXC declares as free functions, and ``sizeof``, an operator of HLSL 2021. A ray payload
  field's access qualifiers (`` : read(caller, closesthit) : write(miss)``) are not calls
  (:data:`HLSL_PAYLOAD_ACCESS_QUALIFIER`).
- CUDA and HIP: the device library and runtime functions of the CUDA Math API and runtime headers, which HIP
  mirrors, the warp intrinsics, and the C++ operators ``sizeof`` and ``alignof``.
- MSL: the Metal standard library functions, ``as_type``, the ``max_anisotropy`` and ``lod_clamp`` sampler
  constructor arguments, and the C++14 operators ``sizeof`` and ``alignof`` ([expr.sizeof], [expr.alignof]).
"""

from __future__ import annotations

import re

from ..semantics.builtin_function_names import (
    BUILTIN_FUNCTION_NAMES,
    CUDA_FUNCTION_NAMES,
    HLSL_INTRINSIC_FUNCTION_NAMES,
    METAL_LIBRARY_FUNCTION_NAMES,
    RESERVED_NAME_PREFIX,
)
from ..semantics.hlsl_ray_payloads import PAYLOAD_STAGES
from ..semantics.sampler_states import SAMPLER_STATE_CALL_ARGUMENTS
from .lowering_refusals import refuse_unsupported

__all__ = [
    "CUDA_CALLABLE_FUNCTION_NAMES",
    "CUDA_TEMPLATED_CALLABLE_FUNCTION_NAMES",
    "HLSL_CALLABLE_FUNCTION_NAMES",
    "HLSL_PAYLOAD_ACCESS_QUALIFIER",
    "METAL_CALLABLE_FUNCTION_NAMES",
    "MOJO_CALLABLE_FUNCTION_NAMES",
    "MOJO_NON_CALLS",
    "refuse_written_foreign_calls",
    "written_foreign_call_names",
]

HLSL_CALLABLE_FUNCTION_NAMES = HLSL_INTRINSIC_FUNCTION_NAMES | frozenset({"sizeof"})
# CUDA and HIP: the device library and runtime functions ``cuda_runtime.h`` and ``hip/hip_runtime.h`` declare, with
# the warp intrinsics (:data:`~crosstl.translator.semantics.builtin_function_names.CUDA_FUNCTION_NAMES`), and the C++
# operators ``sizeof`` and ``alignof`` ([expr.sizeof], [expr.alignof]). ``tex1D<T>``, ``tex2D<T>`` and ``tex3D<T>``
# are function templates in ``texture_indirect_functions.h`` whose bare names collide with HLSL's non-templated
# sampler intrinsics ``tex1D(s, u)``, ``tex2D(s, uv)`` and ``tex3D(s, uvw)``.
CUDA_CALLABLE_FUNCTION_NAMES = CUDA_FUNCTION_NAMES | frozenset({"sizeof", "alignof"})
CUDA_TEMPLATED_CALLABLE_FUNCTION_NAMES = frozenset({"tex1D", "tex2D", "tex3D"})
METAL_CALLABLE_FUNCTION_NAMES = (
    METAL_LIBRARY_FUNCTION_NAMES
    | frozenset(SAMPLER_STATE_CALL_ARGUMENTS)
    | frozenset({"as_type", "sizeof", "alignof"})
)

# Mojo: the output imports ``math`` and ``gpu`` whole (``from math import *``, ``from gpu import *``) and, when it
# reinterprets bits, ``memory.bitcast``, and the ``std.bit`` functions it calls. The callable built-in functions are
# the free functions of the Mojo standard library's ``math`` module, the prelude's built-in functions (``abs``,
# ``min``, ``max``, ``round``, ``pow``, ``divmod``, ``len``, ``range``, ``print``, ``any``, ``all``), ``gpu.barrier``,
# ``memory.bitcast`` and the ``std.bit`` counts and reversal. Every other
# helper the generator writes (``dot_product``, ``lerp``, ``_crossgl_saturate_f32``) is a function the output
# declares with ``fn``.
MOJO_CALLABLE_FUNCTION_NAMES = frozenset("""
    acos acosh align_down align_up asin asinh atan atan2 atanh cbrt ceil ceildiv clamp copysign cos cosh erf erfc
    exp exp2 expm1 factorial floor fma frexp gamma gcd hypot iota isclose isqrt j0 j1 lcm ldexp lgamma log log10
    log1p log2 logb modf recip remainder rsqrt scalb sin sinh sqrt tan tanh trunc ulp y0 y1
    abs all any divmod len max min pow print range round
    barrier bitcast
    pop_count bit_reverse count_leading_zeros count_trailing_zeros
    """.split())
# A Mojo comment runs from ``#`` to the end of the line (string literals are blanked first), and a keyword operator
# or statement keyword followed by a parenthesis (``a and (b)``, ``not (c)``, ``return (d)``) is not a call.
MOJO_COMMENT = re.compile(r"#[^\n]*")
MOJO_KEYWORD = re.compile(
    r"\b(?:and|or|not|in|is|if|elif|else|while|for|return|raise|assert|del|yield|await|with)\b"
)
MOJO_NON_CALLS = (MOJO_COMMENT, MOJO_KEYWORD)

_PAYLOAD_STAGE = "|".join(PAYLOAD_STAGES)
# A ray payload field's access qualifier, which follows a colon like a semantic and lists payload stages
# (DirectX Raytracing specification, "Payload access qualifiers"): `float3 color : read(caller) : write(miss);`.
HLSL_PAYLOAD_ACCESS_QUALIFIER = re.compile(
    rf":\s*(?:read|write)\s*\(\s*(?:(?:{_PAYLOAD_STAGE})(?:\s*,\s*(?:{_PAYLOAD_STAGE}))*)?\s*\)"
)

# Comments, string and character literals and C++11 attributes (``[[buffer(0)]]``, ``[[texture(1)]]``), blanked
# before the output is searched: an attribute argument list is not a call.
_NON_CODE = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'|\[\[.*?\]\]"
    r"|\b__attribute__[ \t]*\(\((?:[^()]|\([^()]*\))*\)\)",
    re.S,
)
_INTERNAL_HELPER_PREFIXES = ("__cgl_", "__crossgl_")
_VALUE_DECLARATION = re.compile(
    r"\b([A-Za-z_]\w*)(?:<[^;{}()]*>)?[&*]*[ \t]+([A-Za-z_]\w*)[ \t]*(?=[,)=])"
)
_PREPROCESSOR_LINE = re.compile(r"^[ \t]*#[^\n]*", re.M)
_DEFINE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)", re.M)
_TYPE_DECLARATIONS = (
    re.compile(
        r"\b(?:struct|class|union|enum|typename)\s+(?:class\s+|struct\s+)?([A-Za-z_]\w*)"
    ),
    re.compile(r"\busing\s+([A-Za-z_]\w*)\s*="),
    re.compile(r"\btypedef\b[^;{}]*?\b([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)*;"),
)
# An unqualified call: an identifier, not after ``.``, ``->`` or ``::``, optionally with explicit template arguments,
# followed by an argument list. Templated calls are located by walking backwards from ``>(`` so relational ``<`` and
# ``>`` expressions in large generated shaders never trigger regex backtracking.
_PLAIN_CALL = re.compile(r"(?<![\w.:])(?<!->)([A-Za-z_]\w*)[ \t]*\(")
_TEMPLATED_CALL_CLOSE = re.compile(r"(?<![-=])>[ \t]*\(")
# Words that may stand before a call at the start of a statement without making it a declaration.
_STATEMENT_WORDS = frozenset(
    {"return", "else", "do", "case", "default", "goto", "throw", "co_return", "new"}
)
# A word of a declaration's prefix: a qualifier, a possibly qualified or templated type, a pointer or reference
# mark, or an attribute in brackets (HLSL's ``[numthreads(8, 8, 1)]``) or underscores (``__launch_bounds__(64)``).
_DECLARATION_WORD = re.compile(
    r"\[[^\[\]]*\]|__[a-z_]+__\([^()]*\)|template[ \t]*<[^;{}]*>|[A-Za-z_][\w:]*(?:<[^;{}]*>)?[&*]*|[&*]+"
)


def _iter_templated_calls(body: str):
    """Yield ``(name_start, name)`` for each unqualified ``name<...>(`` call in ``body``."""
    for match in _TEMPLATED_CALL_CLOSE.finditer(body):
        gt_pos = match.start()
        depth = 1
        idx = gt_pos - 1
        lt_pos = -1
        while idx >= 0:
            ch = body[idx]
            if ch == ">":
                if idx > 0 and body[idx - 1] in "-=":
                    break
                depth += 1
            elif ch == "<":
                if (idx > 0 and body[idx - 1] == "<") or (
                    idx + 1 <= gt_pos and body[idx + 1] == "="
                ):
                    break
                depth -= 1
                if depth == 0:
                    lt_pos = idx
                    break
            elif ch in "();{}=":
                break
            elif ch in "&|" and idx > 0 and body[idx - 1] == ch:
                break
            idx -= 1
        if lt_pos <= 0:
            continue
        ident_end = lt_pos
        while ident_end > 0 and body[ident_end - 1] in " \t":
            ident_end -= 1
        ident_start = ident_end
        while ident_start > 0 and (
            body[ident_start - 1].isalnum() or body[ident_start - 1] == "_"
        ):
            ident_start -= 1
        if ident_start == ident_end or body[ident_start].isdigit():
            continue
        if ident_start > 0 and body[ident_start - 1] in ".:":
            continue
        if ident_start > 1 and body[ident_start - 2 : ident_start] == "->":
            continue
        yield ident_start, body[ident_start:ident_end]


def _blank(match: re.Match[str]) -> str:
    span = match.group(0)
    newlines = span.count("\n")
    return " " + "\n" * newlines if newlines else " "


def _code_text(code):
    return _NON_CODE.sub(_blank, code)


def _is_declaration_prefix(prefix):
    """Whether ``prefix``, the text of a line before ``name(``, makes the line a declaration of ``name``."""
    words = []
    position = 0
    prefix = prefix.strip()
    while position < len(prefix):
        if prefix[position] in " \t":
            position += 1
            continue
        match = _DECLARATION_WORD.match(prefix, position)
        if match is None:
            return False
        words.append(match.group(0))
        position = match.end()
    if not words or words[0] in _STATEMENT_WORDS:
        return False
    return not all(word.startswith("[") for word in words)


def _declared_names(text, names):
    """The members of ``names`` that ``text`` declares as a function, a macro or a type."""
    if not names:
        return set()
    declared = set(_DEFINE.findall(text)) & names
    body = _PREPROCESSOR_LINE.sub("", text)
    for pattern in _TYPE_DECLARATIONS:
        declared.update(name for name in pattern.findall(body) if name in names)
    remaining = names - declared
    if not remaining:
        return declared
    alternation = "|".join(
        sorted((re.escape(name) for name in remaining), key=len, reverse=True)
    )
    candidate_plain = re.compile(rf"(?<![\w.:])(?<!->)({alternation})[ \t]*\(")
    for match in candidate_plain.finditer(body):
        name = match.group(1)
        if name in declared:
            continue
        line_start = body.rfind("\n", 0, match.start()) + 1
        if _is_declaration_prefix(body[line_start : match.start()]):
            declared.add(name)
    if len(declared) < len(names) and ">" in body:
        for name_start, name in _iter_templated_calls(body):
            if name not in names or name in declared:
                continue
            line_start = body.rfind("\n", 0, name_start) + 1
            if _is_declaration_prefix(body[line_start:name_start]):
                declared.add(name)
    if len(declared) < len(names):
        for match in _VALUE_DECLARATION.finditer(body):
            prefix_word, name = match.group(1), match.group(2)
            if name in names and prefix_word not in _STATEMENT_WORDS:
                declared.add(name)
    return declared


def _is_refused_callee(name, callable_names, refuse_reserved):
    if name in callable_names:
        return False
    if name in BUILTIN_FUNCTION_NAMES:
        return True
    return (
        refuse_reserved
        and name.startswith(RESERVED_NAME_PREFIX)
        and not name.startswith(_INTERNAL_HELPER_PREFIXES)
    )


def written_foreign_call_names(
    code,
    callable_names,
    non_calls=(),
    templated_callable_names=(),
    *,
    refuse_reserved=False,
):
    """The built-in (and optionally reserved-name) functions ``code`` calls unqualified that neither the target nor
    the program defines, sorted.

    ``callable_names`` is the set of built-in functions the target defines, ``templated_callable_names`` the additional
    built-in function templates the target defines only with explicit template arguments, and ``non_calls`` the
    patterns of the target's syntax that read as a call but are not one. When ``refuse_reserved`` is true, any
    unqualified call to an undeclared ``__``-prefixed identifier outside ``callable_names`` is reported as well,
    catching calls that :mod:`~crosstl.translator.semantics.declared_functions` left for target lowering. A call in a
    comment, a string literal, a preprocessor line or an attribute, a method or qualified call (``tex.Sample(...)``,
    ``metal::fast::sin(...)``) and a call to a function, macro or type the output declares is not refused.
    """
    if not isinstance(code, str) or "(" not in code:
        return []
    text = _code_text(code)
    for pattern in non_calls:
        if pattern is HLSL_PAYLOAD_ACCESS_QUALIFIER and ":" not in text:
            continue
        text = pattern.sub(_blank, text)
    body = _PREPROCESSOR_LINE.sub("", text) if "#" in text else text
    plain_names = set(_PLAIN_CALL.findall(body))
    if not refuse_reserved:
        called = (plain_names & BUILTIN_FUNCTION_NAMES) - callable_names
    else:
        called = {
            name
            for name in plain_names
            if _is_refused_callee(name, callable_names, refuse_reserved)
        }
    if ">" in body:
        for _, name in _iter_templated_calls(body):
            if name not in templated_callable_names and _is_refused_callee(
                name, callable_names, refuse_reserved
            ):
                called.add(name)
    if not called:
        return []
    return sorted(called - _declared_names(text, frozenset(called)))


def refuse_written_foreign_calls(
    code,
    callable_names,
    target_label,
    non_calls=(),
    templated_callable_names=(),
    *,
    refuse_reserved=False,
):
    """Refuse, in the rendering in progress, each foreign or undeclared reserved-name function ``code`` still calls."""
    for name in written_foreign_call_names(
        code,
        callable_names,
        non_calls,
        templated_callable_names,
        refuse_reserved=refuse_reserved,
    ):
        if name in BUILTIN_FUNCTION_NAMES:
            detail = (
                f"call to '{name}', a built-in function of another shading language that {target_label} does not "
                "define and the program does not declare"
            )
        else:
            detail = (
                f"call to '{name}', an undeclared reserved-name function that {target_label} does not "
                "define and the program does not declare"
            )
        refuse_unsupported(
            target_label,
            "function",
            detail,
            name,
        )
