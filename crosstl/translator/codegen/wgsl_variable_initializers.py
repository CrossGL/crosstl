"""Initializers of WGSL module-scope variables outside the ``private`` address space.

WGSL lets only a ``private`` (or ``function``) variable take an initializer: "If the address space is ``storage``,
``uniform``, ``workgroup`` or ``handle``, the variable must not have an initializer" (WGSL, "Variable and Value
Declarations", ``var`` declarations). The generator used to drop such an initializer and declare the bare buffer,
so the shader read whatever the host bound instead of the value the source wrote.

CrossGL's own ``var<uniform>`` with an initializer, which the CUDA and HIP importers write for an initialized
``__constant__`` variable, holds that value in every invocation and nothing writes it. The shared semantics
(:mod:`crosstl.translator.semantics.uniform_variables`) make it the program constant ``const T x = init;`` for the
targets that rewrite ``var<uniform>``; WGSL keeps ``var<uniform>`` as written, so the same reading is applied here:
the variable becomes a WGSL ``const``, and it takes no binding.

Every other initialized buffer variable has no WGSL spelling and is refused:

* a GLSL-style ``uniform T x = init;`` is a default the host may replace (GLSL 4.60 section 4.3.5); WebGPU has no
  default buffer contents, the reason the SPIR-V generator refuses it too;
* a ``storage`` buffer has no initial contents a shader declaration could give it.
"""

from ..refusals import WGSLRefusal

__all__ = ["becomes_constant", "initialized_buffer_variable_declaration"]


def _is_uniform_address_space_variable(node) -> bool:
    if not getattr(node, "is_var_address_space", False):
        return False
    qualifiers = [
        str(qualifier).lower()
        for qualifier in (
            getattr(node, "address_space_qualifiers", None)
            or getattr(node, "qualifiers", None)
            or []
        )
    ]
    return qualifiers == ["uniform"]


def becomes_constant(node):
    """Whether the module variable ``node`` is written as a ``const``, which has no binding."""
    return getattr(
        node, "initial_value", None
    ) is not None and _is_uniform_address_space_variable(node)


def initialized_buffer_variable_declaration(codegen, node, address_space):
    """The WGSL declaration of an initialized ``uniform`` or ``storage`` variable, or ``None``.

    ``None`` means ``node`` has no initializer or lives in another address space. A CrossGL ``var<uniform>``
    becomes a ``const``; any other initialized buffer variable raises :class:`WGSLRefusal`.
    """
    if getattr(node, "initial_value", None) is None or address_space not in {
        "uniform",
        "storage",
    }:
        return None
    if address_space == "uniform" and becomes_constant(node):
        value = codegen.generate_module_scope_value(node.initial_value, node.var_type)
        name = codegen.module_identifier_name(node.name)
        type_name = codegen.type_name_string(node.var_type)
        return f"const {name}: {type_name} = {value};"
    if address_space == "uniform":
        reason = (
            "a uniform initializer is a default the host may replace, and WebGPU buffers have no "
            "default contents"
        )
    else:
        reason = "a storage buffer has no initial contents a declaration can give it"
    raise WGSLRefusal(
        f"WGSL {address_space} variable '{node.name}' cannot take an initializer: WGSL allows "
        f"one only in the private and function address spaces, and {reason}"
    )
