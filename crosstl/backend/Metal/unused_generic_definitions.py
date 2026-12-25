"""Generic definitions that CrossGL cannot spell but no emitted code uses.

A function template body can name a type through an expression of its parameters::

    template <typename T>
    vec<T, 2> twiddle(int k, int p) {
        using phase_T = decltype(M_PI_F * T(0));   // [dcl.type.decltype], dependent on T
        ...
    }

Each instantiation spells ``phase_T``, because ``T`` is bound and the ``decltype`` folds to a built-in type, but the
generic CrossGL function cannot: CrossGL declares a type, not an expression. The importer still renders the generic
definition of every template it keeps, so a template whose every call reaches a concrete instantiation (a call from a
member of a class template instance, for example) was refused for a definition nothing calls
(:class:`.generic_local_aliases.MetalLocalTypeAliasResolutionError`).

The same holds for ``if constexpr (bits == 4)`` in a body whose template parameter ``bits`` has no value: only an
instantiation can select the branch (:class:`.crossgl_codegen.support.MetalConstexprBranchLoweringError`). It holds
too for ``Tile<T>::frag_type::add(a, b)``, whose owner only an instantiation names
(:class:`.static_member_calls.MetalDependentMemberCallRefusal`), and for ``typename Trait<T>::type`` of a trait with
specializations (:class:`.crossgl_codegen.support.MetalStructAliasResolutionError`).

``precise::sqrt(x)`` of a value whose type is a parameter is refused as well, because whether ``T`` is a floating-point
type is not known. So is any other construct whose translation depends on the arguments, which is why every typed
refusal in the generic definition of a function template is treated alike.

The refusal is deferred instead. If the rendered program names the generic definition anywhere, the deferred error is
raised, so a generic call never loses its callee; the definition of another overload is no use. Only a definition no emitted code names is left out; an unused
definition has no effect on the program ([basic.def.odr]: a function that is not odr-used needs no definition).

Only free functions with an ordinary identifier as their name are deferred. An operator or a member function can be
used without being named (``a * b``, a constructor, a conversion), so its refusal is never deferred.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from .generic_local_aliases import MetalLocalTypeAliasResolutionError

__all__ = [
    "STAGE_QUALIFIERS",
    "raise_referenced_deferred_definitions",
    "render_generic_definition",
]

_PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_OPENING_RE = re.compile(r"\s*\(")
_BODY_RE = re.compile(r"\s*(?:@\w+(?:\([^()]*\))?\s*)*\{")
STAGE_QUALIFIERS = frozenset(
    {"vertex", "fragment", "kernel", "mesh", "object", "visible", "intersection"}
)


def _type_parameter_names(converter: Any, function: Any) -> list[str]:
    value_names = set(converter.value_template_parameter_names(function))
    return [
        name
        for name in converter.unbound_template_parameter_names(function)
        if name not in value_names
    ]


def _deferrable_name(converter: Any, function: Any, error: Exception) -> str | None:
    """The CrossGL name of ``function`` when its refusal may wait for a use, else ``None``."""

    name = getattr(function, "name", None)
    if not isinstance(name, str) or not _PLAIN_NAME.fullmatch(name):
        return None
    if name.startswith("operator") or getattr(function, "method_qualifiers", None):
        return None
    if getattr(function, "qualifier", None) in STAGE_QUALIFIERS:
        return None
    if not isinstance(error, MetalLocalTypeAliasResolutionError):
        if not converter.unbound_template_parameter_names(function):
            return None
    elif not _type_parameter_names(converter, function):
        return None
    output = converter.sanitize_identifier(converter.function_output_name(function))
    if not isinstance(output, str) or not _PLAIN_NAME.fullmatch(output):
        return None
    return output


def render_generic_definition(
    converter: Any, function: Any, render: Callable[[], str]
) -> str:
    """Render the generic definition of ``function``, deferring what only an instantiation can spell.

    When ``render`` raises one of the refusals the module describes for a deferrable free function template, the
    error is recorded on ``converter.deferred_generic_definition_errors`` and nothing is emitted.
    """

    try:
        return render()
    except ValueError as error:
        # Only a typed refusal says that a construct cannot be carried; any other error is a fault.
        if getattr(error, "project_diagnostic_code", None) is None:
            raise
        name = _deferrable_name(converter, function, error)
        if name is None:
            raise
        deferred = converter.__dict__.setdefault(
            "deferred_generic_definition_errors", []
        )
        deferred.append((name, error))
        return ""


def _hidden_spans(name: str, code: str) -> list[tuple[int, int]]:
    """Where a local variable of a function hides the function ``name`` ([basic.scope.hiding])."""

    spans = []
    declaration_re = re.compile(
        rf"(?<![A-Za-z0-9_])(?!(?:return|else|case)\b)[A-Za-z_]\w*(?:<[^;{{}}()]*>)?\s+{re.escape(name)}\s*(?=[=;])"
    )
    for declaration in declaration_re.finditer(code):
        depth = 0
        for brace in re.finditer(r"[{}]", code[declaration.end() :]):
            depth += 1 if brace.group(0) == "{" else -1
            if depth < 0:
                end = declaration.end() + brace.start()
                spans.append((declaration.start(), end))
                break
    return spans


def _uses(name: str, code: str) -> bool:
    """Whether ``code`` names the function ``name`` other than to define an overload of it."""

    hidden = _hidden_spans(name, code)
    for match in re.finditer(
        rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", code
    ):
        if any(start <= match.start() < end for start, end in hidden):
            continue
        opening = _OPENING_RE.match(code, match.end())
        if opening is None:
            return True
        depth = 0
        for parenthesis in re.finditer(r"[()]", code[opening.end() - 1 :]):
            depth += 1 if parenthesis.group(0) == "(" else -1
            if depth == 0:
                break
        closing = opening.end() + parenthesis.start()
        if depth or _BODY_RE.match(code, closing) is None:
            return True
    return False


def raise_referenced_deferred_definitions(
    converter: Any, code: str, has_entry_point: bool
) -> None:
    """Raise the first deferred error whose generic definition ``code`` names.

    Without an entry point the source is a library, whose templates its includers instantiate. Leaving out a template
    that only an instantiation decides would lose content, so that refusal is raised too.
    """

    for name, error in getattr(converter, "deferred_generic_definition_errors", ()):
        undecided = not isinstance(error, MetalLocalTypeAliasResolutionError)
        if (undecided and not has_entry_point) or _uses(name, code):
            raise error
