"""The spacing and winding of a domain shader whose hull shader is in another file.

HLSL states ``[partitioning(...)]`` and ``[outputtopology(...)]`` on the hull shader. GLSL states them on the
evaluation shader, so a domain shader translated without its hull lacks them and OpenGL output refuses it. The
converter options ``domain_partitioning`` and ``domain_output_topology`` supply the hull's two values;
:func:`state_domain_modes` writes them on the domain entry points as the attributes a hull carries, which HLSL also
accepts there. A program that holds a hull shader takes them from it, so the options leave it as it is.
"""

from crosstl.translator.refusals import DirectXSourceRefusal

from .DirectxAst import AttributeNode, FunctionNode

__all__ = ["DOMAIN_MODES", "check_domain_mode", "state_domain_modes"]

# Attribute name -> converter option and the values HLSL has for it.
DOMAIN_MODES = {
    "partitioning": (
        "domain_partitioning",
        ("integer", "fractional_even", "fractional_odd", "pow2"),
    ),
    "outputtopology": (
        "domain_output_topology",
        ("point", "line", "triangle_cw", "triangle_ccw"),
    ),
}


def check_domain_mode(attribute, value):
    """``value`` of the option for ``attribute``, refusing one that HLSL does not have."""
    option, values = DOMAIN_MODES[attribute]
    if value is not None and value not in values:
        raise DirectXSourceRefusal(
            f"{option} must be one of {', '.join(values)}, got {value!r}"
        )
    return value


def _attribute_names(function):
    return {
        str(getattr(attribute, "name", "")).lower()
        for attribute in getattr(function, "attributes", None) or []
    }


def state_domain_modes(ast, modes):
    """Give each domain entry point of ``ast`` the ``modes`` (attribute name -> value) it does not state, in place."""
    functions = [
        function
        for function in getattr(ast, "functions", None) or []
        if isinstance(function, FunctionNode)
    ]
    if any("patchconstantfunc" in _attribute_names(f) for f in functions):
        return
    for function in functions:
        names = _attribute_names(function)
        if "domain" not in names:
            continue
        for name, value in modes.items():
            if value is not None and name not in names:
                function.attributes.append(AttributeNode(name, [f'"{value}"']))
