"""Local arrays of pointers into one buffer, as arrays of the offsets the pointers have in it.

A kernel that reads several rows keeps a pointer to each:

.. code-block:: c

    device const float* rows[8];                                    int rows_at[8];
    rows[j] = (device const float*)(src + offsets[j]);              rows_at[j] = int(offsets[j]);
    sum += rows[j][i];                                              sum += ((device const float*)(src + rows_at[j]))[i];

:mod:`.memory_pointers` then writes the pointer that is left as the memory it points into and an index. Where elements
are added after the cast too (``(device const float*)(src + a) + b``) the offsets are the pairs ``ivec2(a, b)``.

The buffer is a parameter, or a pointer variable that keeps its first value. An array that is copied from another one, as
a structure that holds it is, is that array.

A helper that takes the array (``device const float* const rows[8]``) takes the buffer and the offsets in its place, if
all its calls pass arrays into memory of one type. An array whose elements point into different variables, or that is
used as a whole in another way, stays as it is.
"""

from __future__ import annotations

import copy

from .. import ast as A
from ..codegen.generic_pointer_spaces import function_body_nodes, program_function_nodes
from .compute_entry_values import _global_names, _unique
from .hub_types import call_name, type_from_node
from .memory_places import is_zero_literal, literal_int
from .pointer_array_sources import name_pointer_array_sources
from .rewrite import call, child_slots, get_child, is_pure, set_child

__all__ = ["index_pointer_arrays", "is_pointer_array"]


def is_pointer_array(declared):
    """Whether ``declared`` is an array of pointers, or an array of such arrays."""
    return isinstance(declared, A.ArrayType) and isinstance(
        _element(declared), A.PointerType
    )


def _element(declared):
    while isinstance(declared, A.ArrayType):
        declared = declared.element_type
    return declared


def _sizes(declared):
    sizes = []
    while isinstance(declared, A.ArrayType):
        sizes.append(declared.size)
        declared = declared.element_type
    return sizes


def _declares_pointer_array(function):
    """Check the same parameters and locals that copy joining and _Function can use."""
    if not isinstance(getattr(function, "body", None), A.BlockNode):
        return False
    if any(is_pointer_array(p.param_type) for p in function.parameters or ()):
        return True
    return any(
        isinstance(node, A.VariableNode) and is_pointer_array(node.var_type)
        for node in function_body_nodes(function)
    )


def index_pointer_arrays(program):
    """Write the local pointer arrays of ``program`` that point into one buffer each as offsets."""
    functions = program_function_nodes(program)
    if not any(_declares_pointer_array(function) for function in functions):
        return
    name_pointer_array_sources(functions)
    stored = _stored_parameters(functions)
    for function in functions:
        if isinstance(getattr(function, "body", None), A.BlockNode):
            _join_copies(function, stored)
    functions = [_Function(function, stored) for function in functions]
    if not any(function.arrays for function in functions):
        return
    _settle(functions)
    global_names = _global_names(program)
    for function in functions:
        taken = global_names | function.names
        for array in function.arrays.values():
            array.offsets = _unique(f"{array.name}_at", taken)
            if not array.local:
                array.base = A.IdentifierNode(_unique(f"{array.name}_from", taken))
    for function in functions:
        if function.arrays:
            function.write()


def _written_names(nodes):
    """The variables that ``nodes`` assign or step."""
    written = set()
    for node in nodes:
        target = None
        if isinstance(node, A.AssignmentNode):
            target = node.target
        elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--", "&"):
            target = node.operand
        if isinstance(target, A.IdentifierNode):
            written.add(target.name)
    return written


def _blocks_of(node, blocks=()):
    """The variables that ``node`` declares, each with the blocks around it."""
    if isinstance(node, A.VariableNode):
        yield node, blocks
    if isinstance(node, (A.BlockNode, A.ForNode)):
        blocks = (*blocks, id(node))
    for field, key in child_slots(node):
        child = get_child(node, field, key)
        if isinstance(child, A.ASTNode):
            yield from _blocks_of(child, blocks)


def _stored_parameters(functions):
    """``(function, position)`` of the parameters that hold an array of pointers which the function changes."""
    stored, changed = set(), True
    while changed:
        changed = False
        for function in functions:
            if not isinstance(getattr(function, "body", None), A.BlockNode):
                continue
            stores = _stores(list(function_body_nodes(function)), stored)
            for position, parameter in enumerate(function.parameters or []):
                key = *_key(function), position
                if key not in stored and parameter.name in stores:
                    if is_pointer_array(parameter.param_type):
                        stored.add(key)
                        changed = True
    return stored


def _key(function):
    """What tells ``function`` from its overloads: they may share its name."""
    return function.name, len(function.parameters or [])


def _call_key(node):
    return call_name(node), len(node.arguments or [])


def _stores(nodes, stored):
    """Variable -> position of the last of ``nodes`` that may change it or one of its elements."""
    stores = {}
    for position, node in enumerate(nodes):
        if isinstance(node, A.AssignmentNode):
            stores[_place(node.target)[0]] = position
        elif isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--", "&"):
            stores[_place(node.operand)[0]] = position
        elif isinstance(node, A.FunctionCallNode):
            for index, argument in enumerate(node.arguments or []):
                if (*_call_key(node), index) in stored:
                    stores[_place(argument)[0]] = position
    return stores


def _join_copies(function, stored):
    """Read an array of pointers that is copied from another one from that one, where both never differ."""
    blocks = {id(node): around for node, around in _blocks_of(function.body)}
    joined = True
    while joined:
        joined = False
        nodes = list(function_body_nodes(function))
        declared = {}
        for position, node in enumerate(nodes):
            if isinstance(node, A.VariableNode):
                declared.setdefault(node.name, []).append(node)
        for position, node in enumerate(nodes):
            if not isinstance(node, A.VariableNode) or not is_pointer_array(
                node.var_type
            ):
                continue
            source = getattr(node.initial_value, "name", None)
            if not len(declared[node.name]) == len(declared.get(source, ())) == 1:
                continue
            (origin,) = declared[source]
            stores = _stores(nodes, stored)
            later = any(
                isinstance(other, A.IdentifierNode)
                and other.name == source
                and other is not node.initial_value
                for other in nodes[position:]
            )
            same = node.name not in stores and stores.get(source, -1) < position
            if not same and (later or blocks[id(node)] != blocks[id(origin)]):
                continue
            _drop_declarations(function.body, {node.name})
            for other in nodes:
                if isinstance(other, A.IdentifierNode) and other.name == node.name:
                    other.name = other.identifier = source
            joined = True
            break


def _drop_declarations(node, names):
    for field, key in list(child_slots(node)):
        child = get_child(node, field, key)
        if isinstance(child, A.VariableNode) and child.name in names:
            continue
        if isinstance(child, A.ASTNode):
            _drop_declarations(child, names)
    if isinstance(node, A.BlockNode):
        node.statements = [
            statement
            for statement in node.statements or []
            if not (isinstance(statement, A.VariableNode) and statement.name in names)
        ]


def _place(node):
    """``(name, brackets)`` of ``name[i][j]``; the name is ``None`` for anything else."""
    brackets = 0
    while isinstance(node, A.ArrayAccessNode):
        node, brackets = node.array_expr, brackets + 1
    return (node.name if isinstance(node, A.IdentifierNode) else None), brackets


def _terms(value):
    """``value`` without the integers added to it, and their sum or ``None``."""
    terms = []
    while isinstance(value, A.BinaryOpNode) and value.operator in ("+", "-"):
        terms.append((value.operator, value.right))
        value = value.left
    total = None
    for operator, term in reversed(terms):
        term = call("int", [term])
        if total is not None:
            total = A.BinaryOpNode(total, operator, term)
        else:
            total = term if operator == "+" else A.UnaryOpNode("-", term)
    return value, total


def _unit(pointer):
    """The bytes of the scalars or vectors that the type ``pointer`` points to, or ``None``."""
    pointee = type_from_node(pointer.pointee_type) if pointer else None
    if pointee is None or pointee.kind == "b" or pointee.lanes == 3:
        return None
    return pointee.bits // 8 * pointee.lanes


def _within(base, offset, fixed):
    """``((cast)(root + inner)) + offset`` as an offset from ``root``, in the elements that ``root`` points to."""
    while isinstance(base, A.PointerReinterpretNode):
        root, inner = _terms(base.expression)
        if inner is None:
            break
        if isinstance(root, A.PointerReinterpretNode):
            below = root.target_type
        elif isinstance(root, A.IdentifierNode) and root.name in fixed:
            below = _buffer_pointer(fixed[root.name])
        else:
            break
        size, unit = _unit(base.target_type), _unit(below)
        if not size or not unit or size % unit:
            break
        if offset is not None:
            if size != unit:
                scale = A.LiteralNode(size // unit, A.PrimitiveType("int"))
                offset = A.BinaryOpNode(offset, "*", scale)
            inner = A.BinaryOpNode(inner, "+", offset)
        base, offset = root, inner
    return base, offset


def _split(value, fixed):
    """``(cast, base, offset, step)`` of a pointer ``(cast)(base + offset) + step``, or ``None``."""
    cast, (base, offset), step = None, _terms(value), None
    if isinstance(base, A.PointerReinterpretNode):
        cast, step = base.target_type, offset
        base, offset = _within(*_terms(base.expression), fixed)
    root = base.expression if isinstance(base, A.PointerReinterpretNode) else base
    if not isinstance(root, A.IdentifierNode) or root.name not in fixed:
        return None
    return cast, base, offset, step


def _buffer_pointer(declared):
    """The pointer that a parameter of the type ``declared`` stands for, or ``None``."""
    if isinstance(declared, A.NamedType) and len(declared.generic_args) == 1:
        if declared.name in ("StructuredBuffer", "RWStructuredBuffer"):
            pointee = declared.generic_args[0]
            return A.PointerType(pointee, declared.name.startswith("RW"), "device")
    return declared if isinstance(declared, A.PointerType) else None


class _Function:
    """A function, and the arrays of pointers it declares or takes and only uses element by element."""

    def __init__(self, function, stored):
        self.function, self.name = function, function.name
        self.stored = stored
        self.parameters = list(function.parameters or [])
        self.arrays, self.calls = {}, []
        self.has_body = isinstance(getattr(function, "body", None), A.BlockNode)
        self.names = {parameter.name for parameter in self.parameters}
        if not self.has_body:
            return
        nodes = self.nodes = list(function_body_nodes(function))
        self.names |= {getattr(node, "name", None) for node in nodes}
        self.calls = [
            node
            for node in nodes
            if isinstance(node, A.FunctionCallNode) and isinstance(node.arguments, list)
        ]
        declared = [node for node in nodes if isinstance(node, A.VariableNode)]
        names = [node.name for node in declared]
        changed = _written_names(nodes)
        written = changed | set(names)
        self.fixed = {
            parameter.name: parameter.param_type
            for parameter in self.parameters
            if parameter.name not in written
        }
        self.blocks = {id(node): blocks for node, blocks in _blocks_of(function.body)}
        #: The pointer variables that keep their first value, with their places among ``nodes``.
        self.pointers = {
            node.name: (position, node)
            for position, node in enumerate(nodes)
            if isinstance(node, A.VariableNode)
            and isinstance(node.var_type, A.PointerType)
            and node.initial_value is not None
            and names.count(node.name) == 1
            and node.name not in changed
        }
        found = [
            _Array(self, node, node.var_type, True)
            for node in declared
            if is_pointer_array(node.var_type) and names.count(node.name) == 1
        ] + [
            _Array(self, parameter, parameter.param_type, False)
            for parameter in self.parameters
            if parameter.name in self.fixed and is_pointer_array(parameter.param_type)
        ]
        self.arrays = {array.name: array for array in found if array.read()}

    def passed(self, node):
        """``(position, array)`` for the arrays that the call ``node`` passes as a whole."""
        for position, argument in enumerate(node.arguments):
            if isinstance(argument, A.IdentifierNode) and argument.name in self.arrays:
                yield position, self.arrays[argument.name]

    def write(self):
        for array in self.arrays.values():
            array.write_values()
        self._rewrite(self.function.body)
        for node in self.calls:
            arrays = dict(self.passed(node))
            if arrays:
                node.arguments[:] = [
                    given
                    for position, argument in enumerate(node.arguments)
                    for given in (
                        [
                            copy.deepcopy(arrays[position].base),
                            A.IdentifierNode(arrays[position].offsets),
                        ]
                        if position in arrays
                        else [argument]
                    )
                ]
        self.function.parameters[:] = [
            given
            for parameter in self.parameters
            for given in (
                self.arrays[parameter.name].parameters()
                if parameter.name in self.arrays
                else [parameter]
            )
        ]

    def _array_of(self, node, below=0):
        """The array that ``node`` is an element of, or a subscript of an element for ``below`` 1."""
        name, brackets = _place(node)
        array = self.arrays.get(name)
        return array if array and brackets == array.depth + below else None

    def _rewrite(self, node):
        array = self._array_of(node, 1)
        if array and array.cast is None and not array.pairs:
            array.subscript(node)
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            if not isinstance(child, A.ASTNode):
                continue
            array = self._array_of(child)
            self._rewrite(child)
            if array:
                array.rename(child)
                if id(child) not in array.targets:
                    set_child(node, field, key, array.pointer(child))
                elif array.pairs and node in array.updates:
                    set_child(node, field, key, A.MemberAccessNode(child, "y"))


class _Array:
    """An array of pointers ``(cast)(base + offset) + step`` that share ``cast`` and ``base``."""

    def __init__(self, owner, declaration, declared, local):
        self.owner, self.declaration, self.local = owner, declaration, local
        self.name, self.declared = declaration.name, declared
        self.sizes = _sizes(declared)
        self.depth = len(self.sizes)
        self.stores, self.pointers, self.targets = [], [], set()
        self.relative = []
        self.updates = []
        self.cast = self.base = self.memory = self.offsets = None
        self.known = self.pairs = False

    def read(self):
        """Whether every use of the array can be written with offsets."""
        nodes, name = self.owner.nodes, self.name
        mentions = sum(
            isinstance(node, A.IdentifierNode) and node.name == name for node in nodes
        )
        place = (name, self.depth)
        elements = [
            node
            for node in nodes
            if isinstance(node, A.ArrayAccessNode) and _place(node) == place
        ]
        self.passes = [
            (node, position)
            for node in self.owner.calls
            for position, argument in enumerate(node.arguments)
            if isinstance(argument, A.IdentifierNode) and argument.name == name
        ]
        changed = any(
            isinstance(node, A.UnaryOpNode)
            and node.operator in ("&", "++", "--")
            and _place(node.operand) == place
            for node in nodes
        )
        if changed or mentions != len(elements) + len(self.passes):
            return False
        stores = [
            node
            for node in nodes
            if isinstance(node, A.AssignmentNode) and _place(node.target) == place
        ]
        # ``p[k] += n`` moves an element within its buffer.
        self.updates = [node for node in stores if node.operator in ("+=", "-=")]
        self.stores = [node for node in stores if node not in self.updates]
        self.repeatable = all(is_pure(element) for element in elements)
        if not self.local:
            return not self.stores
        return None not in self.sizes and self._read_pointers()

    def _read_pointers(self):
        if self.declaration.initial_value is not None or not self.stores:
            return False
        fixed = {**self.owner.fixed, **self._variables()}
        # ``p[k] = p[k - 1] + n`` points where another element does, and ``n`` elements further.
        place = (self.name, self.depth)
        self.relative = [
            store for store in self.stores if _place(_terms(store.value)[0]) == place
        ]
        own = [store for store in self.stores if store not in self.relative]
        self.pointers = [_split(store.value, fixed) for store in own]
        if (
            not own
            or None in self.pointers
            or any(store.operator != "=" for store in self.stores)
        ):
            return False
        first = repr(self.pointers[0][:2])
        if any(repr(pointer[:2]) != first for pointer in self.pointers[1:]):
            return False
        self.cast, self.base = self.pointers[0][:2]
        if self.relative and (
            self.cast is not None or any(step for *_pointer, step in self.pointers)
        ):
            return False
        self.stores = [*own, *self.relative]
        for store in self.relative:
            element, offset = _terms(store.value)
            if offset is not None:
                offset = A.BinaryOpNode(element, "+", offset)
            self.pointers.append((None, self.base, offset or element, None))
        if (
            self.cast is not None
            and not self.passes
            and all(offset is None for _cast, _base, offset, _step in self.pointers)
        ):
            self.base = A.PointerReinterpretNode(self.base, self.cast)
            self.pointers = [
                (None, self.base, step, None)
                for _cast, _base, _offset, step in self.pointers
            ]
            self.cast = None
        self.memory = (
            self.base.target_type
            if isinstance(self.base, A.PointerReinterpretNode)
            else _buffer_pointer(fixed[self.base.name])
        )
        self.known = True
        self.pairs = any(step is not None for *_pointer, step in self.pointers)
        self.pairs |= bool(self.updates) and self.cast is not None
        return self.repeatable or not self.pairs

    def _variables(self):
        """The types of the pointer variables that are in scope wherever the array is used, and keep their values."""
        blocks = self.owner.blocks[id(self.declaration)]
        first = min(
            position
            for position, node in enumerate(self.owner.nodes)
            if isinstance(node, A.IdentifierNode) and node.name == self.name
        )
        return {
            name: node.var_type
            for name, (position, node) in self.owner.pointers.items()
            if position < first
            and blocks[: len(self.owner.blocks[id(node)])]
            == self.owner.blocks[id(node)]
        }

    def form(self):
        """What the arrays that calls pass for one parameter have to share."""
        sizes = [
            repr(s) if literal_int(s) is None else literal_int(s) for s in self.sizes
        ]
        return repr(self.cast), repr(self.memory), sizes

    def take_form(self, source):
        self.cast, self.memory, self.known = source.cast, source.memory, True
        self.pairs |= bool(self.updates) and self.cast is not None
        if literal_int(self.sizes[0]) is None:
            self.sizes = (
                source.sizes
            )  # A parameter is a pointer to the array, whatever size it names.

    def write_values(self):
        """Write the declaration of a local array and the stores."""
        self.targets = {id(store.target) for store in (*self.stores, *self.updates)}
        self.targets |= {id(_terms(store.value)[0]) for store in self.relative}
        for update in self.updates:
            set_child(update, "value", None, call("int", [update.value]))
        for store, (_cast, _base, offset, step) in zip(self.stores, self.pointers):
            zero = A.LiteralNode(0, A.PrimitiveType("int"))
            value = offset or zero
            if self.pairs:
                value = call("ivec2", [value, step or copy.copy(zero)])
            set_child(store, "value", None, value)
        if self.local:
            self.declaration.name = self.offsets
            set_child(self.declaration, "var_type", None, self._offsets_type())
            self.declaration.qualifiers, self.declaration.is_mutable = [], True

    def _offsets_type(self):
        declared = A.PrimitiveType("int")
        if self.pairs:
            declared = A.VectorType(declared, 2)
        for size in reversed(self.sizes):
            declared = A.ArrayType(declared, size)
        return declared

    def parameters(self):
        """The parameters for the memory the array points into and its offsets."""
        pointer = copy.deepcopy(_element(self.declared))
        pointer.pointee_type = copy.deepcopy(self.memory.pointee_type)
        qualifiers = [
            qualifier
            for qualifier in self.declaration.qualifiers
            if str(qualifier).lower() not in ("inout", "out", "in")
        ]
        position = self.owner.parameters.index(self.declaration)
        moved = (*_key(self.owner), position) in self.owner.stored
        return [
            A.ParameterNode(self.base.name, pointer, qualifiers=qualifiers),
            A.ParameterNode(
                self.offsets,
                self._offsets_type(),
                qualifiers=["inout"] if moved else [],
            ),
        ]

    def rename(self, element):
        while isinstance(element.array_expr, A.ArrayAccessNode):
            element = element.array_expr
        set_child(element, "array_expr", None, A.IdentifierNode(self.offsets))

    def pointer(self, element):
        """The pointer that ``element`` of the offsets stands for."""
        offset, step = element, None
        if self.pairs:
            offset = A.MemberAccessNode(element, "x")
            step = A.MemberAccessNode(copy.deepcopy(element), "y")
        pointer = A.BinaryOpNode(copy.deepcopy(self.base), "+", offset)
        if self.cast is not None:
            pointer = A.PointerReinterpretNode(pointer, copy.deepcopy(self.cast))
        return pointer if step is None else A.BinaryOpNode(pointer, "+", step)

    def subscript(self, node):
        """Write ``pointers[k][i]`` as ``base[offsets[k] + int(i)]``: a generator cannot subscript a sum."""
        self.rename(node.array_expr)
        place = node.array_expr
        if not is_zero_literal(node.index_expr):
            place = A.BinaryOpNode(place, "+", call("int", [node.index_expr]))
        set_child(node, "array_expr", None, copy.deepcopy(self.base))
        set_child(node, "index_expr", None, place)


def _settle(functions):
    """Keep the arrays that every function they reach can take as offsets, and give the parameters their form."""
    by_key = {}
    for function in functions:
        by_key.setdefault(_key(function), []).append(function)
    callers = {}
    for function in functions:
        for node in function.calls:
            callers.setdefault(_call_key(node), []).append((function, node))

    def given(array):
        """The arrays that the calls pass for the parameter ``array``; ``None`` for anything else."""
        position = array.owner.parameters.index(array.declaration)
        return [
            dict(function.passed(node)).get(position)
            for function, node in callers.get(_key(array.owner), [])
        ]

    def taken(array):
        """The parameters that ``array`` is passed for; ``None`` for one that stays an array of pointers."""
        for node, position in array.passes:
            named = by_key.get(_call_key(node), [])
            parameters = named[0].parameters if len(named) == 1 else []
            if position >= len(parameters):
                yield None
            else:
                yield named[0].arrays.get(parameters[position].name)

    def stays(array):
        targets = list(taken(array))
        if None in targets or (array.passes and array.known and array.memory is None):
            return True
        if array.pairs and not array.repeatable:
            return True
        if array.local:
            return False
        sources = given(array)
        known = [source for source in sources if source and source.known]
        if known and not array.known:
            array.take_form(known[0])
        forms = [source.form() for source in known]
        return (
            not sources
            or None in sources
            or len(by_key[_key(array.owner)]) != 1
            or (array.known and any(form != array.form() for form in forms))
        )

    changed = True
    while changed:
        changed = False
        for function in functions:
            for array in list(function.arrays.values()):
                before = array.known
                if stays(array):
                    del function.arrays[array.name]
                    changed = True
                    continue
                linked = [*taken(array), *(() if array.local else given(array))]
                if not array.pairs and any(other.pairs for other in linked):
                    array.pairs = changed = True
                changed |= array.known != before
        if not changed:
            for function in functions:
                for array in list(function.arrays.values()):
                    if not array.known:
                        del function.arrays[array.name]
                        changed = True
