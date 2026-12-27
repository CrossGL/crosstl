"""Filtered texture lookups through a comparison sampler, which WGSL output refuses.

WGSL defines ``textureSample``, ``textureSampleLevel``, ``textureSampleGrad`` and ``textureSampleBias`` only with a
filtering ``sampler`` (WGSL section 17.7). A ``sampler_comparison`` is accepted only by the ``textureSampleCompare``
and ``textureSampleCompareLevel`` built-ins on depth textures. When a combined ``sampler2D`` is paired with an explicit
``comparison_sampler``, standard sampling functions cannot be lowered. The WGSL emitter refuses these lookups with
:class:`WGSLComparisonSamplerUnsupportedError` rather than write a call that naga rejects.

Rust has one ``Sampler`` type for both uses, and Metal and Vulkan GLSL one ``sampler``.
:func:`declare_comparison_samplers` declares a ``sampler`` that only depth comparisons use, in the function that
declares it or in the ones it is passed to, as a ``comparison_sampler``.
"""

from __future__ import annotations

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..semantics.hub_types import call_name, iter_functions

__all__ = ["WGSLComparisonSamplerUnsupportedError", "declare_comparison_samplers"]


class WGSLComparisonSamplerUnsupportedError(TranslationDiagnostic):
    """A regular texture lookup paired with a comparison sampler, which no WGSL sample built-in accepts."""

    def __init__(self, function_name, texture, builtin_name, sampler_name, reason=None):
        self.function_name = function_name
        self.texture = texture
        self.builtin_name = builtin_name
        self.sampler_name = sampler_name
        self.missing_capabilities = ("wgsl.comparison-sampler",)
        if reason is None:
            message = (
                f"WGSL target cannot lower {function_name}() on {texture}: "
                f"{builtin_name} takes a sampler, but {sampler_name} is a comparison sampler"
            )
        else:
            message = (
                f"WGSL target cannot lower {function_name}() on {texture}: {reason}"
            )
        super().__init__(
            message,
            target="wgsl",
            code=f"{CODE_PREFIX}wgsl-comparison-sampler-unsupported",
        )


def _is_comparison(name):
    return name.startswith(("textureCompare", "textureGatherCompare"))


def _is_plain_sampler(node, field):
    return getattr(getattr(node, field, None), "name", None) == "sampler"


def declare_comparison_samplers(program) -> None:
    """Declare each ``sampler`` of ``program`` that only comparisons use as a ``comparison_sampler``, in place."""
    if not isinstance(program, A.ShaderNode):
        return
    functions = list(iter_functions(program))
    by_name = {}
    for function in functions:
        by_name.setdefault(function.name, []).append(function)
    # Every declaration has the uses of its name: a function's own parameters hide the module's names.
    variables = {
        node.name: node
        for node in program.walk()
        if isinstance(node, A.VariableNode) and _is_plain_sampler(node, "var_type")
    }
    uses, passed = {}, []
    for function in functions:
        parameters = {
            node.name: node if _is_plain_sampler(node, "param_type") else None
            for node in function.parameters or []
        }
        for node in function.walk():
            if not isinstance(node, A.FunctionCallNode):
                continue
            name = call_name(node)
            for index, argument in enumerate(node.arguments or []):
                if isinstance(argument, A.ArrayAccessNode):
                    argument = argument.array_expr
                read = getattr(argument, "name", None)
                if not isinstance(read, str):
                    continue
                declaration = parameters.get(read, variables.get(read))
                if declaration is None:
                    continue
                if name not in by_name:
                    uses.setdefault(id(declaration), set()).add(_is_comparison(name))
                    continue
                for callee in by_name[name]:
                    if index < len(callee.parameters or []):
                        passed.append((declaration, callee.parameters[index]))
    changed = True
    while changed:
        changed = False
        for declaration, parameter in passed:
            known = uses.setdefault(id(declaration), set())
            found = uses.get(id(parameter), set())
            changed = changed or not found <= known
            known |= found
    declarations = [(node, "var_type") for node in variables.values()]
    declarations += [
        (node, "param_type")
        for function in functions
        for node in function.parameters or []
        if _is_plain_sampler(node, "param_type")
    ]
    for node, field in declarations:
        if uses.get(id(node)) == {True}:
            setattr(node, field, A.NamedType("comparison_sampler"))
