"""Structure parameters of an entry point that the entry also uses as a whole.

The importer writes the structure parameters of a vertex or fragment entry point with ``out`` structures as one
parameter per member, and names those where the source reads or writes ``o.member``. An entry that uses the whole
structure, as in ``o = make(i)`` or ``fill(o)``, keeps it as a local: the members the entry receives are copied into it
first, and the members it returns are copied out wherever the entry returns.
"""

from __future__ import annotations

from ..common_ast import MemberAccessNode, VariableNode

__all__ = ["HLSLStageStructParameterMixin", "whole_value_names"]

_NOT_VALUES = frozenset(
    {"member", "operator", "op", "vtype", "target_type", "semantic"}
)


def whole_value_names(body):
    """The names that ``body`` uses other than as the object of a member access.

    The parser writes a plain name in an expression as a string or as a ``VariableNode``.
    """
    names, seen, stack = set(), set(), [body]
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            names.add(node)
        elif isinstance(node, (list, tuple, set)):
            stack.extend(node)
        elif isinstance(node, dict):
            stack.extend(node.values())
        elif hasattr(node, "__dict__") and id(node) not in seen:
            seen.add(id(node))
            is_member = isinstance(node, MemberAccessNode)
            for field, value in vars(node).items():
                if field in _NOT_VALUES or (field == "name" and isinstance(value, str)):
                    continue
                if (
                    is_member
                    and value is node.object
                    and isinstance(value, (str, VariableNode))
                ):
                    continue
                stack.append(value)
            if isinstance(node, VariableNode):
                names.add(node.name)
    return names


class HLSLStageStructParameterMixin:
    """Members of ``HLSLToCrossGLConverter`` that keep whole structure parameters as locals."""

    def split_whole_stage_structs(self, func, member_aliases):
        """Take the parameters used as a whole out of ``member_aliases``; returns ``[(param, {member: alias})]``."""
        parameters = {name for name, _member in member_aliases}
        if not parameters:
            return []
        whole = parameters & whole_value_names(func.body)
        kept = []
        for param in func.params:
            if param.name not in whole:
                continue
            members = {
                member: alias
                for (name, member), alias in member_aliases.items()
                if name == param.name
            }
            for member in members:
                del member_aliases[(param.name, member)]
            kept.append((param, members))
        return kept

    def begin_stage_struct_locals(self, structs, indent):
        """Declare the locals of ``structs`` and set the copies that each return makes; returns the declarations."""
        prefix = "    " * indent
        code, copies = "", []
        for param, members in structs:
            self.record_variable_type(param)
            local = self.render_identifier(param.name)
            code += f"{prefix}{self.map_type(param.vtype)} {local};\n"
            directions = {str(item).lower() for item in param.qualifiers or []}
            for member, alias in members.items():
                field = f"{local}.{self.render_identifier(member)}"
                alias = self.render_identifier(alias)
                if "out" not in directions:
                    code += f"{prefix}{field} = {alias};\n"
                if directions & {"out", "inout"}:
                    copies.append(f"{alias} = {field};")
        self.current_stage_struct_copies = copies
        return code

    def stage_struct_return(self, value, indent):
        """The ``return`` of ``value`` (rendered, or ``None``), after the copies into the entry's outputs."""
        prefix = "    " * indent
        copies = getattr(self, "current_stage_struct_copies", None) or []
        if not copies or value is None:
            return f"\n{prefix}".join(
                [*copies, "return;" if value is None else f"return {value};"]
            )
        result = "crossgl_stage_result"
        declared = (
            f"{self.map_type(self.current_function_return_type)} {result} = {value};"
        )
        return f"\n{prefix}".join([declared, *copies, f"return {result};"])

    def end_stage_struct_locals(self, body, indent):
        """The copies that end a body without a final ``return``."""
        copies = getattr(self, "current_stage_struct_copies", None) or []
        self.current_stage_struct_copies = []
        if not copies or (body and type(body[-1]).__name__ == "ReturnNode"):
            return ""
        return "".join(f"{'    ' * indent}{copy}\n" for copy in copies)
