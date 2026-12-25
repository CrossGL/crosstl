"""Rust unions as the structures with overlapping members that CrossGL marks ``@union_layout``.

A field of a ``union`` starts at its first byte, so writing one and reading another reinterprets the bytes. CrossGL writes
such a type as a structure marked ``@union_layout(size, alignment, little_endian, rust)``, whose members carry their size and
alignment (:mod:`crosstl.translator.codegen.union_layout`). ``Bits { f: x }`` sets one field, which a function of the program
does: ``Bits_from_f(x)``.

``union`` is an ordinary identifier in Rust except in front of an item, so :func:`mark_unions` finds the declarations in the
token stream and gives them the token of ``struct``, whose grammar they share.
"""

from .import_tables import CROSSGL_RESERVED_IDENTIFIERS


def mark_unions(tokens):
    """``tokens`` with ``struct`` for ``union`` in front of each union declaration, and the positions of these."""
    positions = {
        index
        for index, ((kind, text), (name, _), (opening, _)) in enumerate(
            zip(tokens, tokens[1:], tokens[2:])
        )
        if kind == "IDENTIFIER"
        and text == "union"
        and name == "IDENTIFIER"
        and opening in ("LBRACE", "LESS_THAN", "WHERE")
    }
    if not positions:
        return tokens, positions
    return [
        ("STRUCT", "struct") if index in positions else token
        for index, token in enumerate(tokens)
    ], positions


class RustUnionMixin:
    """The union declarations and values of ``RustToCrossGLConverter``."""

    def reset_unions(self, ast):
        self.unions = {
            struct.name: {member.name: member.vtype for member in struct.members}
            for struct in ast.structs
            if getattr(struct, "is_union", False)
        }
        self.union_constructors = {}

    def union_attributes(self, struct):
        """The layout attribute of ``struct`` and those of its members by name; both empty for a structure."""
        if struct.name not in self.unions:
            return "", {}
        whole, reason = self.record_layouts.cuda_layout(struct.name)
        members = {}
        for member in struct.members:
            layout, issue = self.record_layouts.cuda_layout(
                self.planned_type(member.vtype)
            )
            reason = reason or issue
            if layout is not None:
                size, alignment = layout
                members[member.name] = f"@union_member_layout(0, {size}, {alignment}) "
        if whole is None or reason:
            self.refuse_import(f"union '{struct.name}': {reason}", placeholder="0")
            return "", {}
        size, alignment = whole
        return f"@union_layout({size}, {alignment}, little_endian, rust) ", members

    def format_union_value(self, struct_name, expr):
        """The call that makes ``Bits { f: x }``, or ``None`` when ``struct_name`` is no union."""
        fields = self.unions.get(struct_name)
        if fields is None or len(expr.fields) != 1:
            return None
        field, value = expr.fields[0]
        function = self.union_constructors.get((struct_name, field))
        if function is None:
            function = f"{struct_name}_from_{field}"
            while (
                function in self.user_function_names
                or function in CROSSGL_RESERVED_IDENTIFIERS
            ):
                function += "_"
            self.union_constructors[struct_name, field] = function
        return f"{function}({self.generate_expression(value)})"

    def generate_union_constructors(self):
        """The functions of the union values the program makes."""
        code = ""
        for (struct_name, field), function in self.union_constructors.items():
            parameter = self.format_typed_declarator(
                self.unions[struct_name][field], "value"
            )
            code += (
                f"    {struct_name} {function}({parameter}) {{\n"
                f"        {struct_name} made;\n"
                f"        made.{field} = value;\n"
                "        return made;\n    }\n\n"
            )
        return code
