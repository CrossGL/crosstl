"""What one function does with the argument buffers it can name, for :mod:`.metal_argument_buffers`.

A function can refer to an argument buffer through a parameter, a reference
(``device Slot& slot = slots[i];``), a pointer to one element (``constant Slot* p = &slots[i];``),
a copy (``Slot slot = slots[i];``) or a local resource handle (``texture2d<float> t = slots[i].tex;``).
References and handles are replaced by what they name, with the index they were bound with.
A copy keeps its data, which the function can change without changing the buffer, and its
resources are those of the element it copied.
"""

from __future__ import annotations

from .. import ast as A
from .argument_buffer_places import Places
from .hub_types import call_name
from .local_references import replace_references
from .opaque_structs import _is_opaque, _literal_int
from .rewrite import call, child_slots, clone, get_child, is_pure, set_child

__all__ = ["FunctionRewriter"]

_NON_UNIFORM = "NonUniformResourceIndex"


def _as_int(expr):
    return expr if isinstance(expr, A.LiteralNode) else call("int", [expr])


def _uniform(index):
    """``index`` without the marker that it may differ between threads."""
    if isinstance(index, A.FunctionCallNode) and call_name(index) == _NON_UNIFORM:
        return index.arguments[0]
    return index


def _index(array, index):
    node = A.ArrayAccessNode(array, index)
    node.array, node.index = node.array_expr, node.index_expr
    return node


def _element_index(array, index):
    """Index a flattened resource array by the argument-buffer element a shader selected.

    MSL lets any thread select any element of an argument-buffer array, so the index need not be dynamically
    uniform; the flattened descriptor array is indexed through ``NonUniformResourceIndex`` unless it is a literal,
    and targets without the qualifier strip it later (:mod:`.non_uniform_indices`).
    """
    index = _uniform(index)
    if not isinstance(index, A.LiteralNode):
        index = call(_NON_UNIFORM, [index])
    return _index(array, index)


def _dereferenced(node):
    """The pointer read by *p, p->member or p[0], if any."""
    if isinstance(node, A.UnaryOpNode) and node.operator == "*":
        return node.operand
    if isinstance(node, A.PointerAccessNode):
        return node.pointer_expr
    if (
        isinstance(node, A.ArrayAccessNode)
        and isinstance(node.index_expr, A.LiteralNode)
        and _literal_int(node.index_expr) == 0
    ):
        return node.array_expr
    return None


def _element_references(body, pointers):
    """Treat a pointer used only to access one record as a reference to it.

    Keep the original pointer if it can move or escape, or if another
    declaration shares its name. Otherwise the reference binder can capture
    the index once, even when selecting the record has side effects.
    """
    reads = {name: [] for name in pointers}
    for parent in body.walk():
        if (
            isinstance(parent, A.VariableNode)
            and pointers.get(parent.name) is not parent
        ):
            pointers.pop(parent.name, None)
        if not pointers:
            return
        dereferenced = _dereferenced(parent)
        for field, key in child_slots(parent):
            child = get_child(parent, field, key)
            if isinstance(child, A.IdentifierNode):
                if child is not dereferenced:
                    pointers.pop(child.name, None)
                continue
            pointer = _dereferenced(child)
            if isinstance(pointer, A.IdentifierNode) and pointer.name in pointers:
                reads[pointer.name].append((parent, field, key, pointer))

    for name, node in pointers.items():
        pointer = node.var_type
        node.var_type = node.vtype = A.ReferenceType(
            pointer.pointee_type,
            is_mutable=pointer.is_mutable,
            address_space=pointer.address_space,
        )
        node.initial_value = node.initial_value.operand
        for parent, field, key, value in reads[name]:
            read = get_child(parent, field, key)
            if isinstance(read, A.PointerAccessNode):
                value = A.MemberAccessNode(value, read.member)
            set_child(parent, field, key, value)


class FunctionRewriter:
    """Rewrites the body of ``function``, where ``names`` has the :class:`Place` of each argument-buffer parameter.

    ``helper`` is the record of a function that is not an entry point, which takes the buffers it uses from its caller.
    """

    def __init__(self, flattener, function, names, helper=None):
        self.flattener, self.function, self.helper = flattener, function, helper
        self.structs = flattener.structs
        self.names = dict(names)
        self.places = Places(self.structs, self.names)
        self.read_whole = (
            set()
        )  # The expressions that copy the data of a struct, or pass it to a function.

    def refuse(self, detail, node=None):
        self.flattener.refuse(detail, node)

    def run(self):
        body = self.function.body
        self._prepare_locals(body)
        parameters = dict(self.names)
        references = []
        self._name_locals(body, references)
        self.names.clear()
        self.names.update(parameters)
        if references:
            replace_references(
                self.flattener.program,
                self.flattener.target,
                self.function,
                references,
            )
        self._record_copies(body)
        self._visit_children(body)

    def _prepare_locals(self, body):
        pointers = {}
        for node in body.walk():
            if isinstance(node, A.VariableNode) and node.name in self.names:
                self.refuse(
                    f"local '{node.name}' shadows argument buffer '{node.name}'", node
                )

            if (
                isinstance(node, A.VariableNode)
                and isinstance(node.var_type, A.PointerType)
                and isinstance(node.initial_value, A.UnaryOpNode)
                and node.initial_value.operator == "&"
            ):
                place = self.places.place(node.initial_value.operand)
                if (
                    place
                    and not place.pending
                    and self.places.struct(place) == self.structs.holds(node.var_type)
                ):
                    pointers[node.name] = node
        if pointers:
            for parameter in self.function.parameters or ():
                pointers.pop(parameter.name, None)
            for variable in self.flattener.program.global_variables or ():
                pointers.pop(getattr(variable, "name", None), None)
            _element_references(body, pointers)

    # Local names -----------------------------------------------------------------------------------------------

    def _name_locals(self, node, references):
        """Turn the local names below ``node`` for parts of argument buffers into ``references``."""
        for value in list(vars(node).values()):
            if isinstance(value, list) and any(
                isinstance(item, A.VariableNode) for item in value
            ):
                value[:] = [
                    statement
                    for item in value
                    for statement in self._named(item, references)
                ]
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            if isinstance(child, A.ASTNode):
                self._name_locals(child, references)

    def _named(self, node, references):
        """The statements that replace ``node``: a declaration of a local name, or any other statement."""
        value = getattr(node, "initial_value", None)
        if not isinstance(node, A.VariableNode) or value is None:
            return [node]
        declared = node.var_type
        place = self.places.place(value)
        if place is not None and not place.pending:
            if isinstance(declared, A.ReferenceType):
                references.append(node)
            elif self.structs.holds(declared) and self._reads_changing(value):
                name = self.flattener.unique(f"{node.name}_source")
                source = A.VariableNode(name, A.ReferenceType(declared), value)
                references.append(source)
                node.initial_value = A.IdentifierNode(name)
                self.names[node.name] = place
                return [source, node]
            self.names[node.name] = place
            return [node]
        leaf = self.places.leaf(value)
        if leaf is None:
            return [node]
        if isinstance(declared, A.ReferenceType):
            references.append(node)
        elif isinstance(declared, A.PointerType) or _is_opaque(declared):
            if not self._is_assigned(node.name):
                node.var_type = node.vtype = A.ReferenceType(declared)
                references.append(node)
        return [node]

    @staticmethod
    def _reads_changing(value):
        """Whether evaluating ``value`` again later could select another element."""
        return any(
            isinstance(node, (A.ArrayAccessNode, A.FunctionCallNode))
            and not all(
                isinstance(part, A.LiteralNode)
                for part in (
                    [node.index_expr]
                    if isinstance(node, A.ArrayAccessNode)
                    else (node.arguments or [])[1:]
                )
            )
            for node in (value, *value.walk())
        )

    def _is_assigned(self, name):
        for node in self.function.body.walk():
            target = None
            if isinstance(node, A.AssignmentNode):
                target = node.target
            elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--", "&"):
                target = node.operand
            if isinstance(target, A.IdentifierNode) and target.name == name:
                return True
        return False

    def _record_copies(self, body):
        """Name the resources of the elements that local structs copy."""
        declared = {}
        for node in body.walk():
            if isinstance(node, A.VariableNode):
                declared.setdefault(node.name, []).append(node)
        for node in body.walk():
            if not isinstance(node, A.VariableNode) or node.initial_value is None:
                continue
            struct = self.structs.holds(node.var_type)
            place = self.places.place(node.initial_value) if struct else None
            if place is None or place.pending:
                continue
            if len(declared[node.name]) > 1:
                self.refuse(
                    f"local '{node.name}' and another local of that name copy an argument buffer",
                    node,
                )
            self.names[node.name] = place
            self.read_whole.add(id(node.initial_value))
            self.flattener.typed.append((node, "var_type", struct))
        self._drop_empty_copies(body)

    def _drop_empty_copies(self, node):
        for value in list(vars(node).values()):
            if isinstance(value, list) and any(
                isinstance(item, A.VariableNode) for item in value
            ):
                value[:] = [item for item in value if not self._is_empty_copy(item)]
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            if isinstance(child, A.ASTNode):
                self._drop_empty_copies(child)

    def _is_empty_copy(self, node):
        if not isinstance(node, A.VariableNode) or node.name not in self.names:
            return False
        return not self.structs.has_data(self.structs.holds(node.var_type))

    # Expressions -----------------------------------------------------------------------------------------------

    def _visit_children(self, node):
        for field, key in list(child_slots(node)):
            self._visit(node, field, key)

    def _visit(self, parent, field, key):
        node = get_child(parent, field, key)
        if not isinstance(node, A.ASTNode):
            return
        self._check_write(node)
        if isinstance(node, A.ArrayAccessNode):
            outer = self.places.leaf(node.array_expr)
            if outer and outer.resource.path in outer.origin.offsets:
                child = self._record(outer, node)
                set_child(parent, field, key, child)
                self._visit_children(child)
                return
        leaf = self.places.leaf(node)
        if leaf is not None:
            resource = self._resource(leaf, node)
            set_child(parent, field, key, resource)
            self._visit_children(resource)
            return
        if self.places.is_data(node):
            self._visit_indices(node)
            return
        if self.places.place(node) is not None:
            if id(node) not in self.read_whole:
                origin = self.places.place(node).origin
                self.refuse(
                    f"argument buffer '{origin.name}' of struct {origin.struct} is used other than by selecting "
                    "one of its members, copying an element or passing it to a function of the program",
                    node,
                )
            self._visit_indices(node)
            return
        if isinstance(node, A.FunctionCallNode):
            self._pass_places(node)
        self._visit_children(node)

    def _visit_indices(self, node):
        """Visit the index expressions of ``node``, which selects a part of an argument buffer that stays."""
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            if self.places.place(child) is not None:
                self._visit_indices(child)
            else:
                self._visit(node, field, key)

    def _check_write(self, node):
        """Refuse a write to a resource or pointer member; writing through a pointer member is data."""
        if isinstance(node, A.FunctionCallNode) and call_name(node) == "buffer_store":
            place = self.places.place(node.arguments[0])
            if place is not None:
                self._refuse_encoding(place.origin, "an element", node)
            return
        if isinstance(node, A.AssignmentNode):
            target = node.target
        elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
            target = node.operand
        else:
            return
        selected = target
        while selected is not None:
            leaf = self.places.leaf(selected)
            if leaf is not None:
                if selected is target or not leaf.resource.is_pointer:
                    member = f"member '{'.'.join(leaf.resource.path)}'"
                    self._refuse_encoding(leaf.origin, member, node)
                return
            place = self.places.place(selected) if selected is target else None
            if place is not None:
                self._refuse_encoding(place.origin, "a whole struct", node)
            selected = getattr(
                selected, "array_expr", getattr(selected, "object_expr", None)
            )

    def _refuse_encoding(self, origin, written, node):
        self.refuse(
            f"the shader writes {written} of argument buffer '{origin.name}'", node
        )

    def _record(self, outer, node):
        """Turn a selection through a record pointer into one index into the flat child buffer."""
        origin, path = outer.origin, outer.resource.path
        if self.helper or len(outer.indices) != 1:
            self.refuse(
                f"select records through '{origin.flat[path]}' in the entry point", node
            )
        parent = _uniform(outer.indices[0])
        index = _uniform(node.index_expr)
        if not is_pure(parent) or not is_pure(index):
            self.refuse(
                f"selection through '{origin.flat[path]}' has a changing index", node
            )
        start = _index(A.IdentifierNode(origin.offsets[path]), clone(parent))
        at = A.BinaryOpNode(start, "+", call("uint", [index]))
        return _index(A.IdentifierNode(origin.flat[path]), at)

    def _resource(self, leaf, node):
        """The variable, parameter or element of an array of resources that ``leaf`` is."""
        origin, resource = leaf.origin, leaf.resource
        if resource.path in origin.offsets:
            self.refuse(
                f"pointer '{origin.flat[resource.path]}' must select a record", node
            )
        if origin.is_parameter(resource):
            return A.IdentifierNode(self.buffer(origin, resource.path))
        array = A.IdentifierNode(origin.flat[resource.path])
        indices = [clone(index) for index in leaf.indices]
        if not origin.is_flat(resource):
            for index in indices:
                select = _element_index if resource.is_pointer else _index
                array = select(array, index)
            return array
        sizes = [None] * origin.depth + [*resource.outer, *resource.sizes]
        if len(indices) != len(sizes):
            self.refuse(
                f"member '{'.'.join(resource.path)}' of argument buffer '{origin.name}' is used as a whole array",
                node,
            )
        total = _uniform(indices[0])
        for size, index in zip(sizes[1:], indices[1:]):
            length = A.LiteralNode(_literal_int(size), A.PrimitiveType("int"))
            scaled = A.BinaryOpNode(_as_int(total), "*", length)
            total = A.BinaryOpNode(scaled, "+", _as_int(_uniform(index)))
        return _element_index(array, total)

    def buffer(self, origin, path):
        """The parameter of this function that is the buffer at ``path`` of ``origin``."""
        if self.helper is None:
            return origin.flat[path]
        buffers = self.helper.buffers
        if (origin, path) not in buffers:
            buffers[origin, path] = self.flattener.unique(f"{origin.flat[path]}_buffer")
        return buffers[origin, path]

    # Calls -----------------------------------------------------------------------------------------------------

    def _pass_places(self, node):
        """Pass the data, the indices and the buffers of the parts of argument buffers that a call has as arguments."""
        if call_name(node) == "buffer_load":
            return
        places = {}
        for position, argument in enumerate(node.arguments or []):
            place = self.places.place(argument)
            if place is not None:
                places[position] = (self.places.struct(place), place)
        if not places:
            return
        helper = self.flattener.helper(node, places)
        arguments = []
        for position, argument in enumerate(node.arguments):
            if position not in places:
                arguments.append(argument)
                continue
            if position not in helper.dropped:
                self.read_whole.add(id(argument))
                arguments.append(argument)
            for index in places[position][1].indices:
                if not is_pure(index):
                    self.refuse(
                        f"an index of argument buffer '{places[position][1].origin.name}' that has an effect is "
                        f"passed to function '{helper.function.name}'",
                        node,
                    )
                arguments.append(_as_int(clone(_uniform(index))))
        for origin, path in helper.buffers:
            arguments.append(A.IdentifierNode(self.buffer(origin, path)))
        name = A.IdentifierNode(helper.function.name)
        node.function = node.name = name
        node.arguments = node.args = arguments
