"""Slang output for the resources an entry point takes as parameters and binds by number.

A Metal entry point numbers its resources in the parameter list (``device float* out [[buffer(1)]]``), and CrossGL
allows ``@ binding(1)`` on a parameter as well. Slang lays out the parameters of an entry point itself, in declaration
order: slangc ignores ``[[vk::binding]]`` and ``register`` there (warning E38010), so the numbers were lost and a kernel
that lists its output first read the output buffer as its input. A program that binds its resources by number therefore
declares them at module scope, where Slang takes the numbers.

The Vulkan binding follows the rule of the SPIR-V output (:mod:`.spirv_argument_tables`): MSL has one table of indices
for each of buffers, textures and samplers and Vulkan has one for all, so the resources are placed in table order, then
by index, and each keeps its index when no other resource of its pipeline has that binding, or takes the next free one.
The D3D register follows the HLSL output: the index within the register class, or the next free register.
"""

from __future__ import annotations

from types import SimpleNamespace

from ..ast import ReferenceType
from ..semantics.opaque_structs import _is_opaque
from .binding_ranges import BindingRanges
from .entry_resources import EntryResources, separate_entry_resources
from .spirv_argument_tables import ARGUMENT_TABLE_ORDER

__all__ = ["SlangEntryBindings"]

_MODULE_ANNOTATION = "slang_module_resource"
_NUMBERED = frozenset({*ARGUMENT_TABLE_ORDER, "binding", "register"})
_MARKER = "/*__CROSSTL_SLANG_ENTRY_RESOURCES__*/\n"


def _attribute(node, names):
    """The first attribute of ``node`` with one of ``names`` and an argument, or ``None``."""
    for attribute in getattr(node, "attributes", None) or []:
        name = str(getattr(attribute, "name", "") or "").lower()
        if name in names and getattr(attribute, "arguments", None):
            return attribute
    return None


def _is_resource(node) -> bool:
    """Whether a parameter or a stage's variable names a resource, which has a slot."""
    if _attribute(node, _NUMBERED) is not None:
        return True
    declared = getattr(node, "param_type", None) or getattr(node, "var_type", None)
    if isinstance(declared, ReferenceType):
        return str(declared.address_space or "").lower() == "constant"
    while getattr(declared, "element_type", None) is not None:
        declared = declared.element_type
    return _is_opaque(getattr(declared, "generic_type", None) or declared)


class SlangEntryBindings:
    """The entry-point parameters one program declares at module scope, and their slots."""

    def __init__(self, codegen):
        self.codegen = codegen
        self.resources = EntryResources(None)
        self.declarations = {}

    def separate(self, ast):
        """``ast``, or a copy, in which every resource of every entry point has a name of its own."""
        ast, self.resources = separate_entry_resources(
            ast, self._entries, lambda node: node.get_annotation(_MODULE_ANNOTATION)
        )
        return ast

    def _entries(self, ast):
        stages = [
            (self.codegen.get_stage_name(stage_type), stage)
            for stage_type, stage in (getattr(ast, "stages", None) or {}).items()
        ]
        stages += [
            (stage_name, SimpleNamespace(entry_point=function))
            for function in getattr(ast, "functions", None) or []
            for stage_name in [self.codegen.get_function_stage(function)]
            if stage_name is not None
        ]
        for _stage_name, stage in stages:
            parameters = getattr(stage.entry_point, "parameters", None) or []
            found = [node for node in parameters if _is_resource(node)]
            if all(_attribute(node, _NUMBERED) is None for node in found):
                found = []
            found += filter(_is_resource, getattr(stage, "local_variables", None) or [])
            for node in found:
                node.add_annotation(_MODULE_ANNOTATION, True)
        return stages

    # -- slots ----------------------------------------------------------------------------------------------

    def parameters(self, ast):
        """The parameters declared at module scope, one list for each entry point."""
        entries = [
            getattr(stage, "entry_point", None)
            for stage in (getattr(ast, "stages", None) or {}).values()
        ]
        entries += getattr(ast, "functions", None) or []
        for entry in entries:
            nodes = [
                node
                for node in getattr(entry, "parameters", None) or []
                if self.at_module_scope(node)
            ]
            if nodes:
                yield nodes
        blocks = [
            block
            for block in getattr(ast, "cbuffers", None) or []
            if _attribute(block, ARGUMENT_TABLE_ORDER) is not None
        ]
        if blocks:
            yield blocks

    @staticmethod
    def at_module_scope(node) -> bool:
        """Whether the parameter ``node`` is declared at module scope."""
        get_annotation = getattr(node, "get_annotation", None)
        return get_annotation is not None and bool(get_annotation(_MODULE_ANNOTATION))

    def table_index(self, node):
        """``(table order, index)`` of an MSL index, ``None`` for a resource without a number."""
        attribute = _attribute(node, ARGUMENT_TABLE_ORDER)
        if attribute is None:
            return None
        index = self.codegen.binding_index_value(attribute.arguments[0])
        if index is None:
            return None
        return ARGUMENT_TABLE_ORDER[str(attribute.name).lower()], index

    def place(self, ast) -> dict:
        """``{id(node): (set, binding)}`` for the parameters that have no Vulkan binding of their own.

        Called when the bindings written at module scope are reserved; reserves the ones it gives.
        """
        codegen = self.codegen
        slots, by_name = {}, {}
        for nodes in self.parameters(ast):
            claims = []
            for order, node in enumerate(nodes):
                if _attribute(node, {"binding", "register"}) is None:
                    index = self.table_index(node)
                    claims.append((index is None, index or (0, 0), order, node))
            for *_rank, (_table, slot), _order, node in sorted(
                claims, key=lambda claim: claim[:3]
            ):
                if node.name not in by_name:
                    descriptor_set = codegen.explicit_slang_resource_set(node)[0] or 0
                    used = codegen.slang_used_vk_bindings.setdefault(
                        descriptor_set, BindingRanges()
                    )
                    while any(
                        self.resources.meet(node.name, name)
                        for _start, _end, name in used.overlapping(slot, slot)
                    ):
                        slot += 1
                    codegen.reserve_slang_vk_binding_range(
                        descriptor_set, slot, 1, node.name
                    )
                    by_name[node.name] = (descriptor_set, slot)
                slots[id(node)] = by_name[node.name]
        return slots

    # -- declarations ---------------------------------------------------------------------------------------

    def declare(self, node, declaration, type_name) -> bool:
        """Declare the parameter ``node`` at module scope; ``False`` when it stays a parameter."""
        if not self.at_module_scope(node):
            return False
        if node.name not in self.declarations:
            self.declarations[node.name] = (
                self.codegen.apply_slang_resource_binding_decorations(
                    declaration, node, type_name, auto_assign=True
                )
            )
        return True

    def marker(self) -> str:
        """The place of the declarations, which are written while the entry points are generated."""
        return _MARKER

    def write(self, code) -> str:
        """``code`` with the declarations in place of the marker."""
        text = "".join(f"{text};\n" for text in self.declarations.values())
        return code.replace(_MARKER, text and text + "\n", 1)
