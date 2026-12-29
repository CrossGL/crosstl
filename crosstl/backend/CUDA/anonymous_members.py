"""Unions and structures without a name inside a CUDA or HIP structure.

``struct Block { union { float d[4]; half2 ds[4]; }; char qs[128]; };`` has a union whose members are used as members of
``Block`` ([class.union.anon]). llama.cpp keeps the scales of its quantized blocks that way. CrossGL has no such members,
so the union gets a name and a member of its own:

.. code-block:: c++

    union Block_cgl_union0_type { float d[4]; half2 ds[4]; };
    struct Block { Block_cgl_union0_type cgl_union0; char qs[128]; };

:func:`name_anonymous_members` writes that before parsing, for each union and for a structure that is in a union or holds
one. A structure without a name directly in another structure keeps its form: the parser puts its members into the outer
one. :func:`reach_anonymous_members` spells ``block.d[i]`` as ``block.cgl_union0.d[i]`` once member functions are functions
that name their object. Until then the readers of types find ``d`` through :func:`.record_types.with_anonymous_members`.
"""

from __future__ import annotations

from ..common_ast import (
    AssignmentNode,
    CastNode,
    FunctionCallNode,
    FunctionNode,
    InitializerListNode,
    MemberAccessNode,
    ReturnNode,
    StructNode,
    UnaryOpNode,
    VariableNode,
)
from .member_definitions import Tokens
from .record_types import ANONYMOUS_PREFIXES, type_words, walk

__all__ = ["name_anonymous_members", "reach_anonymous_members"]

_KEYWORDS = ("struct", "class", "union")


def name_anonymous_members(tokens, value, lexed):
    """``tokens`` with a name and a member for each union without one, and for the structures it is made of."""
    source = Tokens(tokens, value)
    text, after = source.text, {}
    owners, count = [], 0
    for index, item in enumerate(text):
        if item == "{":
            owners.append(_keyword_of(text, index))
        elif item == "}" and owners:
            owners.pop()
        if (
            item != "{"
            or len(owners) < 2
            or owners[-1] is None
            or owners[-2] is None
            or text[index - 1] not in (*_KEYWORDS, ")", "]")
        ):
            continue
        keyword, closed = owners[-1], source.closing(index)
        if closed is None or text[closed : closed + 1] != [";"]:
            continue
        if (
            keyword != "union"
            and owners[-2] != "union"
            and "union" not in (text[index:closed])
        ):
            continue
        name = f"cgl_{'union' if keyword == 'union' else 'struct'}{count}"
        while name in text or f"{name}_type" in text:
            name += "_"
        count += 1
        after[source.at[index] - 1] = lexed(f"{name}_type")
        after[source.at[closed - 1]] = lexed(name)
    if not after:
        return tokens
    return [
        item
        for index, token in enumerate(tokens)
        for item in (token, *after.get(index, ()))
    ]


def _keyword_of(text, opened):
    """The keyword of the structure whose body starts at ``opened``, or ``None`` for another brace."""
    at = opened - 1
    while at >= 0 and text[at] not in (";", "{", "}", "="):
        if text[at] in _KEYWORDS and text[at - 1 : at] not in (["<"], [","], ["enum"]):
            return text[at]
        at -= 1
    return None


def reach_anonymous_members(program, types, refuse, language="CUDA"):
    """Name the unnamed member in the uses of what it holds; ``types`` is a ``TypeReader`` for ``program``."""
    # The HIP parser keeps all declarations in one list.
    items = [
        item
        for name in ("structs", "functions", "kernels", "statements")
        for item in getattr(program, name, None) or []
    ]
    records = {str(item.name): item for item in items if isinstance(item, StructNode)}
    own = {
        name: {
            str(member.name): str(member.vtype)
            for member in record.members or []
            if isinstance(member, VariableNode)
            and "static" not in (getattr(member, "qualifiers", None) or [])
        }
        for name, record in records.items()
    }
    if not any(
        name.startswith(ANONYMOUS_PREFIXES)
        for fields in own.values()
        for name in fields
    ):
        return
    aliases = {
        str(item.name): str(item.alias_type)
        for item in [*items, *(getattr(program, "typedefs", None) or [])]
        if hasattr(item, "alias_type")
    }
    reach = _Reach(aliases, types, refuse, own, language)
    for function in items:
        if isinstance(function, FunctionNode) and function.body is not None:
            reach.run(function)


class _Reach:
    def __init__(self, aliases, types, refuse, own, language):
        self.types, self.refuse, self.own = types, refuse, own
        self.aliases, self.language = aliases, language
        self.paths = {name: dict(self.places(name)) for name in own}
        self.promoted = {name for paths in self.paths.values() for name in paths}

    def places(self, record):
        """``(name, path)`` of each member of ``record`` that is in an unnamed one; the path names what holds it."""
        for holder, vtype in self.own.get(record, {}).items():
            if not holder.startswith(ANONYMOUS_PREFIXES):
                continue
            inner = type_words(vtype)
            for name in self.own.get(inner, {}):
                if not name.startswith(ANONYMOUS_PREFIXES):
                    yield name, (holder,)
            for name, path in self.places(inner):
                yield name, (holder, *path)

    def record_of(self, vtype):
        """The structure that ``vtype`` names or points to, or ``None``."""
        name = type_words(str(vtype or "").split("[")[0]).replace("*", " ").strip()
        for _level in range(8):
            if name not in self.aliases:
                break
            name = type_words(self.aliases[name])
        return name if name in self.own else None

    def run(self, function):
        self.function = function
        nodes = [*walk(function.body)]
        for node in nodes:
            self.initializers(node)
            self.member_pointers(node)
        uses = [
            node
            for node in nodes
            if isinstance(node, MemberAccessNode) and str(node.member) in self.promoted
        ]
        # The types of all objects are read before any use changes.
        found = [(node, self.path(node)) for node in uses]
        for node, path in found:
            for holder in path:
                node.object = MemberAccessNode(node.object, holder, node.is_pointer)
                node.is_pointer = False

    def path(self, node):
        name = str(node.member)
        vtype = self.types.type_of(node.object, self.function)
        record = self.record_of(vtype)
        if vtype is not None:
            return self.paths.get(record, {}).get(name, ())
        paths = {paths[name] for paths in self.paths.values() if name in paths}
        if len(paths) == 1 and not any(
            name in fields and record not in self.holders()
            for record, fields in self.own.items()
        ):
            return paths.pop()
        self.refuse(
            f"{self.language} member '{name}' in function '{self.function.name}' may be one of an unnamed union, of an object "
            "whose type is not known"
        )
        return ()

    def holders(self):
        """The structures that are the type of an unnamed member."""
        return {
            type_words(vtype)
            for fields in self.own.values()
            for name, vtype in fields.items()
            if name.startswith(ANONYMOUS_PREFIXES)
        }

    def member_pointers(self, node):
        """Refuse ``&Block::d``: the member is one of another structure now, and so the type of the pointer differs."""
        if not isinstance(node, UnaryOpNode) or node.op != "&":
            return
        if not isinstance(node.operand, str):
            return
        owner, scoped, name = node.operand.rpartition("::")
        if scoped and name.strip() in self.paths.get(self.record_of(owner), {}):
            self.refuse(
                f"{self.language} function '{self.function.name}' takes a pointer to '{node.operand}', a member of an "
                "unnamed union"
            )

    # Initializers ------------------------------------------------------------------------------------------------
    def initializers(self, node):
        """Give the value of a list that initializes the first member of an unnamed union a list of its own."""
        if isinstance(node, VariableNode):
            self.fill(node.value, str(node.vtype))
        elif isinstance(node, ReturnNode):
            self.fill(node.value, str(self.function.return_type))
        elif isinstance(node, AssignmentNode):
            if isinstance(node.right, InitializerListNode):
                self.fill(node.right, self.types.type_of(node.left, self.function))
        elif isinstance(node, CastNode):
            self.fill(node.expression, str(node.target_type))
        elif isinstance(node, FunctionCallNode) and isinstance(node.name, str):
            if node.args and self.record_of(node.name) is not None:
                values = InitializerListNode(list(node.args))
                self.fill(values, node.name)
                node.args = values.elements

    def fill(self, values, vtype):
        if not isinstance(values, InitializerListNode) or not values.elements:
            return
        text = str(vtype or "")
        if "[" in text:
            head, _, tail = text.partition("[")
            for item in values.elements:
                self.fill(item, head + tail.partition("]")[2])
            return
        record = self.record_of(text)
        if record is None or "*" in text:
            return
        members = list(self.own[record].items())
        for index, (name, inner) in enumerate(members[: len(values.elements)]):
            item = values.elements[index]
            if name.startswith(ANONYMOUS_PREFIXES) and not isinstance(
                item, InitializerListNode
            ):
                first = next(iter(self.own.get(type_words(inner), {}).values()), "")
                if "[" in first or self.record_of(first) is not None:
                    # Without braces the array or structure takes as many of the values as it has members.
                    self.refuse(
                        f"{self.language} function '{self.function.name}' initializes the unnamed union of '{record}' without "
                        "braces"
                    )
                    return
                values.elements[index] = InitializerListNode([item])
            else:
                self.fill(item, inner)
