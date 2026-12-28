"""Slang's loose shader parameters, gathered into the constant buffers slangc gives them.

A module variable without ``static`` is a shader parameter the host sets, with or without the word ``uniform``. The
numbers and device addresses share one constant buffer, which slangc binds first (Slang User's Guide, "Global Shader
Parameters"). Vulkan puts the ``uniform`` values of an entry point in a push constant block.
CrossGL writes such a variable as a private one that nothing sets, so :func:`gather_loose_uniforms` declares the two
blocks.
"""

from __future__ import annotations

import re

from .slang_descriptor_handles import handle_element
from .slang_object_nodes import generic_parameters_of, nodes_below, rename
from .slang_pointers import pointee
from .slang_type_names import split_generic, strip_array, vector_parts
from .SlangAst import AssignmentNode, StructNode, VariableNode

__all__ = ["gather_loose_uniforms"]

_NUMBER = re.compile(
    r"(?:bool|half|float|double|int|uint|(?:u?int|float)(?:8|16|32|64)_t)(?:[1-4](?:x[1-4])?)?"
)
_QUALIFIERS = frozenset(
    {
        "uniform",
        "const",
        "public",
        "internal",
        "private",
        "precise",
        "row_major",
        "column_major",
    }
)


class _Types:
    def __init__(self, ast):
        self.structs = {item.name: item for item in ast.structs}
        self.enums = {item.name for item in getattr(ast, "enums", None) or []}
        self.aliases = {
            item.new_type: item.original_type
            for item in getattr(ast, "typedefs", None) or []
        }

    def fits_block(self, name, seen=()):
        """Whether a constant buffer can store the value, including a 64-bit device address."""
        name = strip_array(name)
        if name in self.aliases and name not in seen:
            return self.fits_block(self.aliases[name], (*seen, name))
        if _NUMBER.fullmatch(name) or vector_parts(name) or name in self.enums:
            return True
        base, arguments = split_generic(name)
        if handle_element(name) is not None or pointee(name) is not None:
            return True
        if arguments and base in ("matrix", "Array"):
            return self.fits_block(arguments[0], seen)
        if arguments and base == "Tuple":
            return all(self.fits_block(item, seen) for item in arguments)
        if arguments:
            return self._instance_fits_block(name, base, arguments, seen)
        struct = self.structs.get(name)
        if struct is None or getattr(struct, "generic_parameters", None):
            return False
        return self._members_fit_block(struct, name, seen, {})

    def _instance_fits_block(self, name, base, arguments, seen):
        """:meth:`fits_block` for a generic structure with its arguments, such as ``Pair<float, 2>``."""
        struct = self.structs.get(base)
        names = [item.name for item in generic_parameters_of(struct)] if struct else []
        if not names or len(names) != len(arguments):
            return False
        return self._members_fit_block(struct, name, seen, dict(zip(names, arguments)))

    def _members_fit_block(self, struct, name, seen, replaced):
        if name in seen:
            return False

        def written(vtype):
            text = str(vtype)
            for parameter, argument in replaced.items():
                text = re.sub(rf"\b{re.escape(parameter)}\b", argument, text)
            return text

        return bool(struct.members) and all(
            self.fits_block(written(member.vtype), (*seen, name))
            for member in struct.members
            if not getattr(member, "is_property", False)
            and "static" not in (member.qualifiers or [])
        )


def _is_loose(node, types, needs_uniform):
    if not isinstance(node, VariableNode) or getattr(node, "value", None) is not None:
        return False
    qualifiers = {str(item).strip().lower() for item in node.qualifiers or []}
    if handle_element(strip_array(node.vtype)) is not None:
        # No stage has a handle as an input, so an entry point's is a uniform without the word.
        qualifiers.add("uniform")
    if qualifiers - _QUALIFIERS or (needs_uniform and "uniform" not in qualifiers):
        return False
    if any(
        getattr(node, field, None)
        for field in ("register", "registers", "semantic", "attributes")
    ):
        return False
    return types.fits_block(node.vtype)


def _block(name, variables, preceding, attributes=()):
    for variable in variables:
        variable.qualifiers = [
            item
            for item in variable.qualifiers or []
            if str(item).strip().lower() in ("row_major", "column_major")
        ]
    block = StructNode(name, variables, attributes=list(attributes))
    block.qualifiers = []
    block.buffer_kind = "cbuffer"
    block.preceding_variables = preceding
    return block


def _unique(name, names):
    candidate, count = name, 1
    while candidate in names:
        count += 1
        candidate = f"{name}_{count}"
    names.add(candidate)
    return candidate


def gather_loose_uniforms(ast, is_entry) -> None:
    """Declare the loose parameters of ``ast`` as constant buffers; ``is_entry`` tells an entry point."""
    types = _Types(ast)
    names = {
        *types.structs,
        *(function.name for function in ast.functions),
        *(block.name for block in ast.cbuffers),
        *(
            (item.left if isinstance(item, AssignmentNode) else item).name
            for item in ast.global_vars
        ),
    }
    loose = [
        (index, item)
        for index, item in enumerate(ast.global_vars)
        if _is_loose(item, types, needs_uniform=False)
    ]
    if loose:
        for block in ast.cbuffers:
            before = getattr(block, "preceding_variables", None)
            if before is not None:
                block.preceding_variables = before - sum(
                    index < before for index, _ in loose
                )
        for index, _ in reversed(loose):
            del ast.global_vars[index]
        ast.cbuffers.insert(
            0, _block(_unique("GlobalParams", names), [item for _, item in loose], 0)
        )
    names.update(member.name for block in ast.cbuffers for member in block.members)
    for function in ast.functions:
        if not is_entry(function):
            continue
        passed = [
            item
            for item in function.params
            if _is_loose(item, types, needs_uniform=True)
        ]
        if not passed:
            continue
        function.params = [item for item in function.params if item not in passed]
        local = {
            item.name
            for item in nodes_below(function.body)
            if isinstance(item, VariableNode) and item.vtype
        }
        for item in passed:
            name = _unique(item.name, names | local)
            names.add(name)
            if name != item.name:
                rename(function.body, item.name, name)
                item.name = name
        ast.cbuffers.append(
            _block(
                _unique("EntryPointParams", names),
                passed,
                len(ast.global_vars),
                [{"name": "vk::push_constant", "arguments": []}],
            )
        )
