"""Rust locals that hold a mutable reference, ``let p = &mut place;``, imported as names for the place.

CrossGL has no reference locals, and copying the place into a local would drop every write through ``p``. While
``p`` lives, Rust's borrow rules forbid any other access to the place (The Rust Reference, "References"), so the
importer writes ``place`` wherever the function uses ``p`` or ``*p``. An index inside the place is evaluated once,
when the reference is taken, so the importer copies each index that is not a literal into a new local at that point;
a later change to the variables it reads does not move the reference. A place that is not a variable, its fields and
its elements, such as a function's result, is refused. A glam matrix's ``col_mut`` is a borrow of a column.
"""

from __future__ import annotations

import re

from ..common_ast import ArrayAccessNode, FunctionCallNode, MemberAccessNode
from .RustAst import DereferenceNode, ReferenceNode

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_INTEGER_LITERAL = re.compile(r"^\d(?:_?\d)*(?:[iu](?:8|16|32|64|size))?$")


class _BorrowedPlace(str):
    """A name alias that denotes an existing Rust place, unlike a renamed value local."""


class RustReferenceLocalMixin:
    """Members of ``RustToCrossGLConverter`` for ``let`` bindings of ``&mut`` places."""

    def is_borrowed_name(self, node):
        return isinstance(node, str) and isinstance(
            self.resolve_name_alias(node), _BorrowedPlace
        )

    def mutable_reference_target(self, stmt):
        """The place a local borrows, including the mutable column reference returned by glam."""
        if not isinstance(stmt.name, str) or not _IDENTIFIER.match(stmt.name):
            return None
        value = stmt.value
        if self.is_borrowed_name(value):
            # Moving the reference into a second binding keeps it attached to the same place.
            return value
        if isinstance(value, ReferenceNode) and value.is_mutable:
            return value.expression
        if (
            isinstance(value, FunctionCallNode)
            and isinstance(value.name, MemberAccessNode)
            and value.name.member == "col_mut"
            and len(value.args) == 1
        ):
            receiver = value.name.object
            kind = self.infer_value_type(receiver)
            if self.infer_glam_library_method_type("col_mut", kind, value.args):
                return ArrayAccessNode(receiver, value.args[0])
        return None

    def generate_mutable_reference_let(self, stmt, target, indent):
        """Bind ``stmt.name`` to the place it borrows and return the copies of the place's indices."""
        copies = []
        place = self._reference_place(target, indent, copies)
        if place is None:
            return self.refuse_import(
                f"'{stmt.name}' borrows a value that is not a variable, a field or an element; "
                "CrossGL has no reference locals"
            )
        if self.local_aliasing_enabled():
            self._hide_local(stmt.name)
        self.current_name_alias_scope()[stmt.name] = _BorrowedPlace(place)
        return "".join(copies)

    def _reference_place(self, node, indent, copies):
        """The CrossGL spelling of the place ``node`` names, with its non-literal indices copied into ``copies``."""
        if isinstance(node, DereferenceNode):
            return self._reference_place(node.expression, indent, copies)
        if isinstance(node, str):
            if _IDENTIFIER.match(node) is None:
                return None
            return self.generate_expression(node)
        if isinstance(node, MemberAccessNode):
            if getattr(node, "operator", ".") not in {".", None}:
                return None
            base = self._reference_place(node.object, indent, copies)
            if base is None or not isinstance(node.member, str):
                return None
            return f"{base}.{node.member}"
        if isinstance(node, ArrayAccessNode):
            base = self._reference_place(node.array, indent, copies)
            if base is None:
                return None
            index = node.index
            if isinstance(index, str) and _INTEGER_LITERAL.match(index):
                return f"{base}[{self.generate_expression(index)}]"
            self.reference_index_counter = (
                getattr(self, "reference_index_counter", 0) + 1
            )
            name = f"crosstl_ref_index{self.reference_index_counter}"
            if self.local_aliasing_enabled():
                name = self.local_alias(name, self.local_binding_name_scopes[-1])
                self.block_local_names[-1].add(name)
            copies.append(
                f"{'    ' * indent}let {name} = {self.generate_expression(index)};\n"
            )
            return f"{base}[{name}]"
        return None
