"""Slang values of an interface type, such as ``IShape s = circle;``, written as tagged structures.

CrossGL has no interfaces. The value becomes a structure with the number of the type it holds and one member for each
structure of the module that conforms to the interface, and each method of the interface becomes one that calls the
method of the member in use::

    struct IShape { int kind_; Circle Circle_value; Box Box_value;
        float area() { if (kind_ == 0) { return Circle_value.area(); } return Box_value.area(); } }

``IShape s = circle;`` then calls ``IShape_from_Circle``, ``s is Circle`` compares the number and ``s as Circle`` is an
``Optional<Circle>``. slangc stores such a value in a buffer as a type number and a block of bytes the host fills in,
which this form does not reproduce, so a resource that holds one is refused.
"""

from __future__ import annotations

import copy
import re

from .slang_object_nodes import (
    ObjectProblem,
    generic_parameters_of,
    is_static,
    nodes_below,
    plain_function,
    texts,
)
from .slang_type_names import split_generic, strip_array
from .SlangAst import BinaryOpNode, FunctionCallNode, MemberAccessNode, VariableNode

__all__ = ["InterfaceValues", "uses_interface_values"]

KIND = "kind_"


def _parsed(text):
    from .SlangLexer import SlangLexer
    from .SlangParser import SlangParser

    return SlangParser(SlangLexer(text).tokenize()).parse()


def uses_interface_values(ast, declarations) -> bool:
    """Whether a variable, parameter or result of the module has the type of one of its interfaces."""
    names = {
        item.name
        for item in getattr(ast, "interfaces", None) or []
        if not getattr(item, "generic_parameters", None)
    }
    return bool(names) and any(
        strip_array(str(getattr(node, field, None) or "")).strip() in names
        for node in nodes_below(declarations)
        for field in ("vtype", "return_type")
    )


class InterfaceValues:
    """Methods of the importer in :mod:`.slang_object_import`."""

    def is_interface_value(self, kind):
        struct = self.struct_of(kind) if kind else None
        return struct is not None and hasattr(struct, "held_types")

    def called_with_interfaces(self):
        """The generic functions of the module called with an interface as an explicit generic argument."""
        calls = {
            str(node.name)
            for node in nodes_below([self.ast.functions, self.ast.structs])
            if isinstance(node, FunctionCallNode) and "<" in str(node.name)
        }
        return {
            base
            for base, arguments in map(split_generic, sorted(calls))
            if set(arguments or []) & set(self.interfaces)
        }

    def declare_interface_value(self, name):
        """The structure for values of the interface ``name``, made where a type first names it."""
        interface = self.interfaces[name]
        if getattr(interface, "generic_parameters", None):
            raise ObjectProblem(f"a value of the generic interface '{name}'")
        self.make_generic_conformers(name)
        held = [
            struct
            for struct in self.structs.values()
            if not hasattr(struct, "held_types")
            and self.conforms(getattr(struct, "conformances", None) or [], name)
        ]
        if not held and self.is_library():
            # Another module declares the structures; the name stays, and no target takes it alone.
            return
        if not held:
            raise ObjectProblem(
                f"a value of the interface '{name}', to which no structure of the module without generic "
                "parameters conforms"
            )
        methods, properties = self.interface_members(name)
        struct = self.dispatching_struct(name, held, methods, properties)
        struct.held_types = [item.name for item in held]
        self.structs[name] = struct
        for item in held:
            self.write_struct(item)
        if any(self.holds_interface(item.name, name, set()) for item in held):
            raise ObjectProblem(
                f"the interface '{name}', whose values can hold one another"
            )
        self.write_struct(struct)

    def make_generic_conformers(self, name):
        """Make the copies of generic structures that the module names and that conform to the interface ``name``."""
        conforming = [
            struct
            for struct in self.generic_structs.values()
            if self.conforms(getattr(struct, "conformances", None) or [], name)
            or self.conforms(
                getattr(struct, "conformances", None) or [],
                self.generic_interface(name),
            )
        ]
        if not conforming:
            return
        spelled = re.compile(
            rf"(?<![\w.:])(?:{'|'.join(re.escape(item.name) for item in conforming)})<[^<>]*>"
        )
        parameters = {
            item.name
            for node in nodes_below([self.ast.functions, self.ast.structs])
            for item in generic_parameters_of(node)
        }
        for text in sorted(texts([vars(self.ast)], set())):
            for found in spelled.findall(text):
                if not parameters & set(re.findall(r"[A-Za-z_]\w*", found)):
                    self.lower_type(found)

    def generic_interface(self, name):
        """The generic interface that the interface ``name`` is a copy of, or ``None``."""
        for spelling, made in self.ast.interface_copies.items():
            if made == name:
                return split_generic(spelling)[0]
        return None

    def interface_members(self, name):
        """The methods and properties a value of the interface ``name`` has, those of its bases included."""
        methods, properties, waiting, seen = [], [], [name], set()
        while waiting:
            interface = self.interfaces.get(split_generic(waiting.pop())[0])
            if interface is None or interface.name in seen:
                continue
            seen.add(interface.name)
            if getattr(interface, "generic_parameters", None):
                continue
            waiting.extend(getattr(interface, "conformances", None) or [])
            own = {"This"} | {
                getattr(item, "name", str(item))
                for item in getattr(interface, "associated_types", None) or []
            }
            for method in interface.methods:
                signature = {
                    word
                    for text in texts([method.return_type, method.params], set())
                    for word in str(text).replace("<", " ").replace(">", " ").split()
                }
                if (
                    not is_static(method)
                    and method.name != "__init"
                    and str(method.name).isidentifier()
                    and not getattr(method, "is_subscript", False)
                    and not signature & own
                ):
                    methods.append(method)
            properties.extend(
                item
                for item in getattr(interface, "properties", None) or []
                if not is_static(item) and str(item.vtype) not in own
            )
        return methods, properties

    def dispatching_struct(self, name, held, methods, properties):
        def dispatch(statement):
            """``statement`` for the value in use, as the text of a body."""
            *first, last = (statement(f"{item.name}_value") for item in held)
            chosen = [
                f"if ({KIND} == {index}) {{ {text} }}"
                for index, text in enumerate(first)
            ]
            nested = f"{{ {last} }}"
            for text in reversed(chosen):
                nested = f"{{ {text} else {nested} }}"
            return nested[1:-1]

        fields = [f"int {KIND};", *(f"{item.name} {item.name}_value;" for item in held)]
        bodies = []
        for method in methods:
            passed = ", ".join(item.name for item in method.params)
            result = "" if method.return_type == "void" else "return "
            bodies.append(
                dispatch(
                    lambda value, m=method, p=passed, r=result: f"{r}{value}.{m.name}({p});"
                )
            )
        for item in properties:
            bodies.append(dispatch(lambda value, p=item: f"return {value}.{p.name};"))
            bodies.append(
                dispatch(lambda value, p=item: f"{value}.{p.name} = newValue;")
            )
        written = [
            f"void body{index}() {{ {body} }}" for index, body in enumerate(bodies)
        ]
        struct = _parsed(f"struct {name} {{ {' '.join(fields + written)} }}").structs[0]
        parsed = iter([method.body for method in struct.methods])
        struct.methods = []
        for method in methods:
            made = copy.deepcopy(method)
            made.body, made.is_declaration = next(parsed), False
            struct.methods.append(made)
        for item in properties:
            made = copy.deepcopy(item)
            get, put = next(parsed), next(parsed)
            made.is_property = True
            made.property_accessors = {
                kind: get if kind == "get" else put
                for kind in dict(item.property_accessors or {"get": None})
            }
            struct.members.append(made)
        struct.conformances = [name]
        return struct

    def holds_interface(self, kind, name, seen):
        """Whether a value of the type ``kind`` contains one of the interface ``name``, or any when that is ``None``."""
        struct = self.struct_of(strip_array(str(kind)).strip())
        if struct is None or struct.name in seen:
            return False
        if struct.name == name or name is None and hasattr(struct, "held_types"):
            return True
        seen.add(struct.name)
        return any(
            self.holds_interface(member.vtype, name, seen)
            for member in struct.members
            if not is_static(member)
        )

    def dynamic_object(self, node):
        """Pack a known conformer's typed payload into the existing interface value.

        The host assigns type numbers at link time. The only unambiguous local
        case is a single concrete implementation at zero with its own payload.
        Multiple implementations and arbitrary bytes need the host's mapping.
        """
        _, arguments = split_generic(str(node.name))
        if (
            not arguments
            or len(arguments) > 2
            or len(node.args) != 2
            or not isinstance(node.args[0], str)
            or node.args[0] not in {"0", "0u", "0U"}
        ):
            raise ObjectProblem(
                "a dynamic object without a known type ID and a typed payload"
            )
        interface = self.lower_type(arguments[0])
        target = self.struct_of(interface)
        if (
            target is None
            or not hasattr(target, "held_types")
            or len(target.held_types) != 1
        ):
            raise ObjectProblem(
                f"a dynamic object without one implementation of '{interface}'"
            )
        value = self.expression(node.args[1])
        kind = self.resolved(self.type_of(value))
        if kind != target.held_types[0] or (
            len(arguments) == 2 and self.lower_type(arguments[1]) != kind
        ):
            raise ObjectProblem(
                f"a dynamic object with a different payload for '{interface}'"
            )
        return self.interface_value(value, interface)

    def interface_value(self, node, expected):
        """``node`` as a value of the interface ``expected``."""
        kind = self.resolved(self.type_of(node))
        target = self.struct_of(expected)
        if kind == target.name:
            return node
        if kind not in target.held_types and not self.is_interface_value(kind):
            raise ObjectProblem(
                f"a value of the type '{kind or 'unknown'}' for the interface '{target.name}'"
            )
        converters = target.__dict__.setdefault("converters", {})
        if kind not in converters:
            converters[kind] = self.converter(target, kind)
        return FunctionCallNode(converters[kind], [node])

    def converter(self, target, kind):
        """The function that makes a ``target`` of a ``kind``, a structure or another interface."""
        shared = (
            [kind]
            if kind in target.held_types
            else [
                item
                for item in self.struct_of(kind).held_types
                if item in target.held_types
            ]
        )
        lines = [f"{target.name} made;"]
        for item in shared:
            source = "value" if item == kind else f"value.{item}_value"
            store = f"made.{KIND} = {target.held_types.index(item)}; made.{item}_value = {source};"
            if item != kind:
                index = self.struct_of(kind).held_types.index(item)
                store = f"if (value.{KIND} == {index}) {{ {store} }}"
            lines.append(store)
        lines.append("return made;")
        body = _parsed(f"void made() {{ {' '.join(lines)} }}").functions[0].body
        name = self.unique(f"{target.name}_from_{kind}")
        function = plain_function(
            target.name, name, [VariableNode(kind, "value")], body
        )
        function.attributes = []
        self.functions.setdefault(name, []).append(function)
        self.written_functions.append(function)
        self.pending.append((self.lower_function, function))
        return name

    def held_type_test(self, node):
        """``value is S`` and ``value as S`` for a value of an interface type, or ``None`` for another one."""
        kind = self.type_of(node.left)
        if not self.is_interface_value(kind):
            return None
        struct = self.struct_of(kind)
        wanted = self.resolved(getattr(node.right, "name", None) or str(node.right))
        if wanted not in struct.held_types:
            raise ObjectProblem(f"'{node.op} {wanted}' on a value of '{struct.name}'")
        value = self.expression(node.left)
        index = str(struct.held_types.index(wanted))
        test = BinaryOpNode(MemberAccessNode(value, KIND), "==", index)
        if node.op == "is":
            return test
        return FunctionCallNode(
            self.lower_type(f"Optional<{wanted}>"),
            [test, MemberAccessNode(copy.deepcopy(value), f"{wanted}_value")],
        )

    def refuse_interface_resources(self):
        """Refuse a resource whose layout holds an interface value."""
        blocks = [member for block in self.ast.cbuffers for member in block.members]
        for item in [*self.ast.global_vars, *blocks]:
            variable = getattr(item, "left", item)
            _, arguments = split_generic(str(variable.vtype))
            for kind in [str(variable.vtype), *(arguments or [])]:
                if not is_static(variable) and self.holds_interface(kind, None, set()):
                    raise ObjectProblem(
                        f"the resource '{variable.name}' with a value of an interface type, whose bytes the host "
                        "writes in slangc's own form"
                    )
