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

A signature that names the global scope, ``::metal::enable_if_t<::metal::is_integral_v<T>, T> min(T a, T b)``, has no
CrossGL spelling either (:class:`MetalGenericSignatureRefusal`).

The refusal is deferred instead. If the rendered program names the generic definition anywhere, the deferred error is
raised, so a generic call never loses its callee; the definition of another overload is no use. Only a definition no emitted code names is left out; an unused
definition has no effect on the program ([basic.def.odr]: a function that is not odr-used needs no definition).

Only free functions with an ordinary identifier as their name are deferred. An operator or a member function can be
used without being named (``a * b``, a constructor, a conversion), so its refusal is never deferred.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from crosstl.translator.diagnostics import CODE_PREFIX
from crosstl.translator.refusals import MetalSourceRefusal

from .generic_local_aliases import MetalLocalTypeAliasResolutionError

__all__ = [
    "MetalGenericSignatureRefusal",
    "STAGE_QUALIFIERS",
    "render_generic_definition",
    "without_deferred_definitions",
]


class MetalGenericSignatureRefusal(MetalSourceRefusal):
    """A generic function whose signature is decided by an expression that CrossGL cannot spell."""

    code = f"{CODE_PREFIX}metal-generic-signature-unsupported"
    project_diagnostic_code = "project.translate.metal-generic-signature"
    missing_capabilities = ("metal.dependent-signature",)


# CrossGL has no name that starts at the global scope.
_GLOBAL_SCOPE_RE = re.compile(r"(?<![\w>])::\s*[A-Za-z_]")
_PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_STOPS = re.compile(r"[\[\](){}<>,]")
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


def _with_spellable_signature(converter: Any, function: Any, code: str) -> str:
    signature = code.partition("{")[0]
    if _GLOBAL_SCOPE_RE.search(
        signature
    ) and converter.unbound_template_parameter_names(function):
        raise MetalGenericSignatureRefusal(
            f"Metal input cannot carry the generic function '{getattr(function, 'name', '')}': its signature "
            f"'{' '.join(signature.split())}' depends on an expression that CrossGL cannot spell; call it with "
            "arguments whose types are known, or instantiate it with explicit template arguments"
        )
    return code


def render_generic_definition(
    converter: Any, function: Any, render: Callable[[], str]
) -> str:
    """Render the generic definition of ``function``, deferring what only an instantiation can spell.

    When ``render`` raises one of the refusals the module describes for a deferrable free function template, the
    error is recorded on ``converter.deferred_generic_definition_errors`` and nothing is emitted.
    """

    try:
        code = _with_spellable_signature(converter, function, render())
        if code.strip() and converter.unbound_template_parameter_names(function):
            name = converter.function_output_name(function)
            converter.__dict__.setdefault("rendered_generic_definitions", []).append(
                (converter.sanitize_identifier(name), code)
            )
        return code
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
        deferred.append((name, error, _argument_counts(function)))
        return ""


def _argument_counts(function: Any) -> range:
    """The numbers of arguments that a call of ``function`` can have ([over.match.viable])."""

    parameters = list(getattr(function, "params", None) or ())
    required = len(parameters)
    for parameter in reversed(parameters):
        if getattr(parameter, "default_value", None) is None:
            break
        required -= 1
    return range(required, len(parameters) + 1)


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


def _may_pass(arguments: str, counts: range) -> bool:
    """Whether ``arguments`` can be a number of them in ``counts``, where ``a < b, c > d`` can be one or two."""

    if not arguments.strip():
        return 0 in counts
    depth = angles = 0
    separate = nested = 1
    for symbol in _STOPS.findall(arguments):
        if symbol in "([{":
            depth += 1
        elif symbol in ")]}":
            depth -= 1
        elif depth == 0 and symbol == "<":
            angles += 1
        elif depth == 0 and symbol == ">":
            angles -= angles > 0
        elif depth == 0 and symbol == ",":
            separate += 1
            nested += angles == 0
    return any(nested <= count <= separate for count in counts)


def _uses(name: str, code: str, counts: range | None = None) -> bool:
    """Whether ``code`` names the function ``name`` other than to define an overload of it.

    A call with a number of arguments outside ``counts`` calls another overload.
    """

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
        if depth:
            return True
        if _BODY_RE.match(code, closing) is not None:
            continue
        if counts is None or _may_pass(code[opening.end() : closing - 1], counts):
            return True
    return False


def without_deferred_definitions(
    converter: Any, code: str, has_entry_point: bool
) -> str:
    """``code`` without the unused generic definitions that name a deferred one.

    Raises the first deferred error whose generic definition the rest of ``code`` names. A generic function that calls
    a deferred one is no use of it when nothing names that function either.

    Without an entry point the source is a library, whose templates its includers instantiate. Leaving out a template
    that only an instantiation decides would lose content, so that refusal is raised too.
    """

    deferred = getattr(converter, "deferred_generic_definition_errors", ())
    for name, error, counts in deferred:
        if has_entry_point or isinstance(error, MetalLocalTypeAliasResolutionError):
            if _uses(name, code, counts):
                break
        else:
            raise error
    else:
        return code

    dropped = {name for name, _error, _counts in deferred}
    generics = list(getattr(converter, "rendered_generic_definitions", ()))
    changed = has_entry_point
    while changed:
        changed = False
        for name, text in generics:
            if (
                text in code
                and any(_uses(other, text) for other in dropped)
                and not _uses(name, code.replace(text, ""))
            ):
                code = code.replace(text, "")
                dropped.add(name)
                changed = True
    for name, error, counts in deferred:
        if _uses(name, code, counts):
            raise error
    return code
