"""Subgroup matrices (MSL's ``simdgroup_matrix``) as ordinary values, for targets without such a type.

The elements of a ``CooperativeMatrix<T, R, C, subgroup>`` are spread over the lanes of a subgroup in a way the program
cannot know, and every operation on one is executed by all lanes of the subgroup with the same arguments (MSL 4,
section 2.4). A program that never asks for the elements one lane holds therefore gives the same results when each
lane has a matrix of its own. Here a matrix becomes a structure with an array of its elements, by row, and every
operation a loop over them::

    simdgroup_load(b, src, stride);                   for (e = 0; e < 64; e += 1)
                                                          b.elements[e] = src[e / 8 * stride + e % 8];
    simdgroup_multiply_accumulate(c, a, b, c);        for (e = lane; e < 64; e += lanes)
                                                          c.elements[e] += dot(row e / 8 of a, column e % 8 of b);
    simdgroup_store(c, dst, stride);                  for (e = lane; e < 64; e += lanes)
                                                          dst[e / 8 * stride + e % 8] = c.elements[e];

The work is still shared. A lane reads every element of a matrix only when it multiplies with the matrix, passes it
to a function or copies it to such a matrix. Of any other matrix it computes the elements that it also stores: one of
every ``lanes``, the number of active lanes, starting at the lane's position among them. A product then takes each
lane ``R * C * K / lanes`` multiplications, as on Metal, for any subgroup size.

Sums of products are computed in ``float`` and rounded once to the element type of the result.

The elements that GLSL and SPIR-V give a lane, ``cooperative_matrix_lane_element``, are then all elements of the matrix.
That is one of the distributions a driver may choose, except that they lie in every lane: a sum over the lanes would
count each one several times, so a program that computes one is refused.

The pass leaves a program alone when the target has these matrices itself, when it reads the elements of one lane
(``cooperative_matrix_element``, which :mod:`.lane_matrices` writes), and when a type names the lane mapping, the use
or the layout that a target's own lowering needs. The generators then translate or refuse it as before.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field

from .. import ast as A
from ..codegen.ast_walk import walk_ast_values
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .declaration_scopes import ScopedRenamer, _repeats, declared_names, read_names
from .hub_types import call_name
from .memory_places import literal_int
from .returned_pointers import inline_pointer_functions
from .rewrite import child_slot_list, clone, get_child, is_pure, set_child
from .scoped_walk import parameter_type, program_stages

__all__ = [
    "SUBGROUP_MATRIX_NODES",
    "Matrices",
    "MatrixFunction",
    "SubgroupMatrixUnsupportedError",
    "follow_matrix_pointers",
    "is_native",
    "keep_native_matrices",
    "lower_subgroup_matrices",
    "matrices_can_be_written",
    "matrix_functions",
    "reads_lanes",
    "statements_of",
]

# The nodes that hold a subgroup matrix type or an operation on one.
SUBGROUP_MATRIX_NODES = frozenset({"CooperativeMatrixOpNode", "CooperativeMatrixType"})

# The target profiles whose generator declares the matrices themselves.
_NATIVE_PROFILES = frozenset(
    {"vulkan-khr-cooperative-matrix", "vulkan-cooperative-matrix"}
)
_NATIVE = "native_subgroup_matrices"
# The targets whose generator can write matrices with a named lane mapping, for software subgroups.
_FRAGMENT_TARGETS = frozenset({"directx", "opengl"})

_PREFIX = "cgl_matrix_"
_ELEMENTWISE = {
    "elementwise_add": "+",
    "elementwise_subtract": "-",
    "elementwise_multiply": "*",
    "elementwise_divide": "/",
}
# The operations that only this pass translates: no generator has a form of its own for them.
_ONLY_LOWERED = frozenset(
    {"elementwise_divide", "scale", "convert", "lane_element", "lane_length"}
)
# Parts of the names of the wave operations whose result counts equal values of several lanes more than once.
_COUNTING = ("Sum", "Product", "CountBits", "BitXor")
# The sizes of Metal's own matrices, which hold no integers.
_METAL_SIZES = frozenset({(4, 4), (8, 8)})
_INTEGERS = frozenset(
    {"int", "uint"}
    | {f"{sign}{bits}" for sign in "iu" for bits in (8, 16, 64)}
    | {f"{sign}int{bits}_t" for sign in ("", "u") for bits in (8, 16, 32, 64)}
)
_NARROW_FLOATS = frozenset(
    {"half", "float16", "float16_t", "bfloat", "bfloat16", "bfloat16_t"}
)


class SubgroupMatrixUnsupportedError(TranslationDiagnostic):
    """A subgroup matrix operation that has no form as a loop over the matrix's elements."""

    def __init__(self, detail, target):
        self.missing_capabilities = (f"{target}.subgroup-matrix",)
        super().__init__(
            detail, target=target, code=f"{CODE_PREFIX}subgroup-matrix-unsupported"
        )


@dataclass
class _Operation:
    """One operation of a function: the empty ``block`` in its place, and what the block has to compute.

    ``matrices`` are the operands ``A``, ``B`` and ``C`` that the operation has, and ``arguments`` the other ones.
    """

    name: str
    block: A.BlockNode
    result: object = None
    matrices: dict = field(default_factory=dict)
    arguments: list = field(default_factory=list)


@functools.lru_cache(maxsize=256)
def _template(text):
    from ..source_registry import SOURCE_REGISTRY, register_default_sources

    register_default_sources()
    source = "shader cgl_template { void body() { " + text + " } }"
    return SOURCE_REGISTRY.get("cgl").parse(source).functions[0].body


def statements_of(text, operands=None):
    """The statements of ``text``, in which ``$name`` is a name no program has, or the expression ``operands`` gives."""
    body = clone(_template(text.replace("$", _PREFIX)))
    names = {_PREFIX + name: node for name, node in (operands or {}).items()}

    def fill(node):
        for name, key in child_slot_list(node):
            child = get_child(node, name, key)
            if isinstance(child, A.IdentifierNode) and child.name in names:
                set_child(node, name, key, clone(names[child.name]))
            else:
                fill(child)

    fill(body)
    return body.statements


def _name(node):
    return str(getattr(node, "name", node))


def matrix_of(declared):
    """The subgroup matrix that a value of the type ``declared`` is or is an array of."""
    while isinstance(declared, (A.ArrayType, A.ReferenceType)):
        declared = (
            declared.element_type
            if isinstance(declared, A.ArrayType)
            else declared.referenced_type
        )
    return declared if isinstance(declared, A.CooperativeMatrixType) else None


def _root_node(node):
    """The variable that the lvalue ``node`` is a part of, or ``None``."""
    while isinstance(node, (A.ArrayAccessNode, A.MemberAccessNode)):
        node = (
            node.array_expr if isinstance(node, A.ArrayAccessNode) else node.object_expr
        )
    return node if isinstance(node, A.IdentifierNode) else None


def _root(node):
    """The name of the variable that the lvalue ``node`` is a part of, or ``None``."""
    return getattr(_root_node(node), "name", None)


def _operations_in(node):
    return any(
        isinstance(value, A.CooperativeMatrixOpNode) for value in walk_ast_values(node)
    )


def reads_lanes(program):
    """Whether ``program`` reads or writes the elements of a matrix that one lane holds."""
    return any(
        isinstance(value, A.CooperativeMatrixOpNode) and value.operation == "element"
        for value in walk_ast_values(program)
    )


def matrices_can_be_written(program, target, mappings=None):
    """Whether ``program`` uses subgroup matrices, all of them of a kind that ordinary values can stand for.

    A type may name the lanes that hold the elements, by one of ``mappings`` if they are given, unless ``target`` has
    a lowering of its own for the types of a project that names the mapping.
    """
    used = False
    for value in walk_ast_values(program):
        if isinstance(value, A.CooperativeMatrixType):
            used = True
            unspecified = value.UNSPECIFIED_FRAGMENT_CONTRACT
            if (
                value.scope != "subgroup"
                or value.layout != unspecified
                or (value.use != unspecified and value.spirv_variant != "KHR")
                or literal_int(value.rows) is None
                or literal_int(value.cols) is None
            ):
                return False
            lanes = (
                value.fragment_layout,
                value.subgroup_size,
                value.elements_per_lane,
                value.fragment_mapping,
            )
            if any(field is not None for field in lanes) and (
                (target in _FRAGMENT_TARGETS and value.fragment_mapping is not None)
                or value.fragment_layout != "metal_thread_elements"
                or (mappings is not None and value.fragment_mapping not in mappings)
            ):
                return False
    return used


class Matrices:
    """Rewrites the functions of one program."""

    def __init__(self, program, target):
        self.program, self.target = program, target
        self.functions = {
            function.name: function.return_type
            for function in matrix_functions(program)
        }
        self.members = {
            struct.name: {m.name: m.member_type for m in struct.members}
            for struct in program.structs or []
            if hasattr(struct, "members")
        }
        self.globals = {
            variable.name: variable.var_type
            for variable in program.global_variables or []
            if getattr(variable, "name", None)
        }
        self.structures = {}

    def refuse(self, detail):
        raise SubgroupMatrixUnsupportedError(detail, self.target)

    def separate(self, function, renamer):
        """Give a matrix, and any variable that shares its name with one of another type, a name of its own."""
        types = {parameter.name: {None} for parameter in function.parameters or []}
        for node in walk_ast_values(function.body):
            if isinstance(node, A.VariableNode):
                matrix = matrix_of(node.var_type) is not None
                types.setdefault(node.name, set()).add(
                    node if matrix else str(node.var_type)
                )
        renamer.is_renamed = _repeats(
            {name for name, declared in types.items() if len(declared) > 1},
            [parameter.name for parameter in function.parameters or []],
        )
        renamer.statements(function.body.statements or [], {})

    def structure(self, matrix):
        """The name of the structure that stands for ``matrix``."""
        rows, columns = literal_int(matrix.rows), literal_int(matrix.cols)
        element = _name(matrix.element_type)
        name = f"{_PREFIX}{element}_{rows}x{columns}"
        self.structures.setdefault(name, (matrix.element_type, rows * columns))
        return name

    def refuse_counted_elements(self):
        """Refuse a sum over the lanes beside elements of one lane, which it would count once for each lane."""
        operations = {
            node.operation
            for node in walk_ast_values(self.program)
            if isinstance(node, (A.CooperativeMatrixOpNode, A.WaveOpNode))
        }
        counting = [
            name
            for name in sorted(operations)
            if any(part in name for part in _COUNTING)
        ]
        if "lane_element" in operations and counting:
            self.refuse(
                f"the elements that one lane holds of a matrix, in a program with {counting[0]}"
            )

    def representation(self, matrix):
        """The type of the value that stands for ``matrix``."""
        return A.NamedType(self.structure(matrix))

    def run(self):
        self.refuse_counted_elements()
        renamer = ScopedRenamer(
            read_names(self.program) | declared_names(self.program), None
        )
        for function in matrix_functions(self.program):
            if _operations_in(function.body):
                self.separate(function, renamer)
                self.rewrite(function)
        self.replace_types()
        for name, (element, count) in self.structures.items():
            member = A.StructMemberNode("elements", A.ArrayType(element, count))
            self.program.structs.append(A.StructNode(name, [member]))

    def rewrite(self, function):
        MatrixFunction(self, function).run()

    def replace_types(self):
        replaced = {}

        def replace(declared):
            if id(declared) in replaced:
                return replaced[id(declared)][1]
            new = declared
            if isinstance(declared, A.CooperativeMatrixType):
                new = self.representation(declared)
            elif matrix_of(declared) is not None:
                new = clone(declared)
                inner = (
                    "element_type"
                    if isinstance(declared, A.ArrayType)
                    else "referenced_type"
                )
                setattr(new, inner, replace(getattr(declared, inner)))
            # The old type is kept, so that its id is not used again.
            replaced[id(declared)] = (declared, new)
            return new

        for node in walk_ast_values(self.program):
            if isinstance(node, A.ASTNode) and not isinstance(node, A.TypeNode):
                for name, value in list(vars(node).items()):
                    if isinstance(value, A.TypeNode):
                        setattr(node, name, replace(value))


def matrix_functions(program):
    """Every function of ``program`` once: the module's, then those of each stage."""
    found = list(program.functions or [])
    for stage in program_stages(program):
        found.extend(getattr(stage, "local_functions", None) or [])
        found.append(getattr(stage, "entry_point", None))
    unique = {id(f): f for f in found if isinstance(f, A.FunctionNode)}
    return list(unique.values())


class MatrixFunction:
    """Rewrites one function: takes its operations out, decides which matrices a lane needs whole, writes the loops."""

    def __init__(self, matrices, function):
        self.matrices, self.function = matrices, function
        self.refuse = matrices.refuse
        self.operations, self.copies, self.copied = [], [], set()
        self.temporaries = 0
        self.types = dict(matrices.globals)
        for parameter in function.parameters or []:
            self.types[parameter.name] = parameter_type(parameter)
        self.locals = set()
        for node in walk_ast_values(function.body):
            if isinstance(node, A.VariableNode):
                self.types[node.name] = node.var_type
                if matrix_of(node.var_type) is not None:
                    self.locals.add(node.name)
        self.locals -= {parameter.name for parameter in function.parameters or []}

    def replace_lane_elements(self, node):
        """Write the elements a lane holds as those of its matrix, which are all of them, and their number likewise."""
        for name, key in child_slot_list(node):
            child = get_child(node, name, key)
            self.replace_lane_elements(child)
            if not isinstance(child, A.CooperativeMatrixOpNode):
                continue
            if child.operation == "lane_length":
                _, rows, columns = self.matrix(child.arguments[0])
                number = A.LiteralNode(rows * columns, A.PrimitiveType("int"))
                set_child(node, name, key, number)
            elif child.operation == "lane_element":
                matrix, index = child.arguments
                elements = A.MemberAccessNode(matrix, "elements")
                set_child(node, name, key, A.ArrayAccessNode(elements, index))

    def run(self):
        self.replace_lane_elements(self.function.body)
        self.take_out(self.function.body)
        if not self.operations:
            return
        whole = self.whole_matrices()
        shares = False
        for operation in self.operations:
            shared = operation.name == "store" or (
                _root(operation.result) in self.locals
                and _root(operation.result) not in whole
            )
            shares = shares or shared
            operation.block.statements[:] = self.loops(operation, shared)
        if shares:
            self.function.body.statements[:0] = statements_of(
                "uint $lanes = WaveActiveSum(1u); uint $lane = WavePrefixSum(1u);"
            )

    # Taking the operations out of the statements

    def take_out(self, node):
        """Replace every matrix operation under ``node`` with an empty block and an entry in ``operations``."""
        statements = getattr(node, "statements", None)
        if isinstance(statements, list):
            statements[:] = [new for old in statements for new in self.statement(old)]
            return
        for name, key in child_slot_list(node):
            child = get_child(node, name, key)
            if isinstance(child, (A.StatementNode, A.CaseNode, A.MatchArmNode)):
                new = self.statement(child)
                if len(new) != 1 or new[0] is not child:
                    if name in ("init", "update"):
                        self.refuse(
                            "a subgroup matrix operation in the header of a loop"
                        )
                    set_child(node, name, key, A.BlockNode(new))
            elif _operations_in(child):
                self.refuse("a subgroup matrix operation in the header of a statement")

    def statement(self, node):
        """The statements that take the place of ``node``."""
        inner = node.expression if isinstance(node, A.ExpressionStatementNode) else node
        if isinstance(inner, A.VariableNode):
            value = inner.initial_value
        elif isinstance(inner, A.AssignmentNode):
            value = inner.value
        elif isinstance(inner, (A.ReturnNode, A.ExpressionNode)):
            value = inner
        else:
            self.take_out(node)
            return [node]
        if not _operations_in(inner):
            self.record_copy(inner, value)
            return [node]
        before = []
        if isinstance(inner, A.CooperativeMatrixOpNode):
            block = self.operation(inner, None, before)
            return [*before, block]
        if isinstance(value, A.CooperativeMatrixOpNode) and not isinstance(
            inner, A.ReturnNode
        ):
            if isinstance(inner, A.VariableNode):
                for name, held in list(vars(inner).items()):
                    if held is value:
                        setattr(inner, name, None)
                if matrix_of(inner.var_type) is None:
                    inner.var_type = inner.vtype = value.result_type
                    self.types[inner.name] = value.result_type
                    self.locals.add(inner.name)
                inner.qualifiers = [q for q in inner.qualifiers if q != "const"]
                inner.is_mutable = True
                result = A.IdentifierNode(inner.name)
                block = self.operation(value, result, before)
                return [*before, node, block]
            if inner.operator != "=":
                self.refuse(f"'{inner.operator}' on a subgroup matrix")
            block = self.operation(value, inner.target, before)
            return [*before, block]
        self.hoist(inner, before)
        return [*before, node]

    def record_copy(self, node, value):
        """Note ``a = b`` and ``T a = b`` of matrices, which need no more of ``b`` than is needed of ``a``."""
        if isinstance(node, A.VariableNode):
            target = A.IdentifierNode(node.name)
        elif isinstance(node, A.AssignmentNode) and node.operator == "=":
            target = node.target
        else:
            return
        if _root(target) in self.locals and _root(value) in self.locals:
            self.copies.append((_root(target), _root(value)))
            self.copied |= {id(_root_node(target)), id(_root_node(value))}

    def hoist(self, node, before):
        """Compute the matrix operations inside the expression ``node`` in ``before``, into variables of their own."""
        for name, key in child_slot_list(node):
            child = get_child(node, name, key)
            if not _operations_in(child):
                continue
            conditional = (
                isinstance(node, A.TernaryOpNode) and child is not node.condition
            )
            if conditional or (
                isinstance(node, A.BinaryOpNode) and node.operator in ("&&", "||")
            ):
                self.refuse("a subgroup matrix operation that only some values need")
            if isinstance(child, A.CooperativeMatrixOpNode):
                set_child(node, name, key, self.computed(child, before))
            else:
                self.hoist(child, before)

    def computed(self, operation, before):
        """A variable that holds the result of ``operation``, which ``before`` computes."""
        if operation.result_type is None:
            self.refuse(
                f"the type of the matrix that '{operation.operation}' gives is not known here"
            )
        name = f"{_PREFIX}value_{self.temporaries}"
        self.temporaries += 1
        self.types[name] = operation.result_type
        self.locals.add(name)
        block = self.operation(operation, A.IdentifierNode(name), before)
        before.append(A.VariableNode(name, operation.result_type))
        before.append(block)
        return A.IdentifierNode(name)

    def operation(self, node, result, before):
        """Note the operation ``node``, which writes ``result``, and return the block that will compute it."""
        name, arguments = node.operation, list(node.arguments)
        if name in ("load", "store"):
            if _is_value_load(node):
                arguments.insert(0, result)
            if len(arguments) < 2:
                self.refuse(f"a subgroup matrix {name} without a pointer")
            if name == "store":
                arguments[0], arguments[1] = arguments[1], arguments[0]
            result, arguments = arguments[0], arguments[1:]
        elif name == "multiply_accumulate" and len(arguments) == 4:
            result, arguments = arguments[0], arguments[1:]
        if result is None:
            self.refuse(f"the result of a subgroup matrix {name} is not used")
        block = A.BlockNode([])
        operation = _Operation(name, block, self.variable(result, before))
        if name == "scale":
            operation.matrices["A"] = self.variable(arguments[0], before)
            operation.arguments = arguments[1:]
        elif name in ("load", "store", "fill", "diagonal"):
            operation.arguments = arguments
            if any(_operations_in(argument) for argument in arguments):
                self.refuse(
                    f"a subgroup matrix operation inside the arguments of a {name}"
                )
        else:
            for letter, argument in zip("ABC", arguments):
                operation.matrices[letter] = self.variable(argument, before)
        self.operations.append(operation)
        return block

    def variable(self, node, before):
        """``node`` as an expression that every step of a loop can read: a part of a variable, or a copy."""
        if isinstance(node, A.CooperativeMatrixOpNode):
            return self.computed(node, before)
        if _root(node) is not None and is_pure(node):
            return node
        declared = self.type_of(node)
        name = f"{_PREFIX}value_{self.temporaries}"
        self.temporaries += 1
        self.types[name] = declared
        before.append(A.VariableNode(name, declared, node))
        return A.IdentifierNode(name)

    # Which matrices a lane needs whole

    def whole_matrices(self):
        """The variables of which each lane needs every element.

        These are the factors of products, the matrices that a function, a structure or a return statement takes, and
        those that such a matrix is computed from element by element.
        """
        whole = {
            node.name
            for node in walk_ast_values(self.function.body)
            if isinstance(node, A.IdentifierNode)
            and node.name in self.locals
            and id(node) not in self.copied
        }
        needs = list(self.copies)
        for operation in self.operations:
            result = _root(operation.result)
            for letter, matrix in operation.matrices.items():
                product = operation.name in ("multiply", "multiply_accumulate")
                if product and letter in "AB":
                    whole.add(_root(matrix))
                elif result in self.locals:
                    needs.append((result, _root(matrix)))
                else:
                    whole.add(_root(matrix))
        while True:
            added = {source for target, source in needs if target in whole} - whole
            if not added:
                return whole
            whole |= added

    def type_of(self, node):
        """The type of the matrix expression ``node``."""
        declared = None
        if isinstance(node, A.IdentifierNode):
            declared = self.types.get(node.name)
        elif isinstance(node, A.ArrayAccessNode):
            declared = _unreferenced(self.type_of(node.array_expr))
            declared = getattr(declared, "element_type", None)
        elif isinstance(node, A.MemberAccessNode):
            owner = _unreferenced(self.type_of(node.object_expr))
            declared = self.matrices.members.get(_name(owner), {}).get(node.member)
        elif isinstance(node, A.FunctionCallNode):
            declared = self.matrices.functions.get(call_name(node))
        if declared is None:
            self.refuse("a subgroup matrix whose type is not known here")
        return declared

    def is_matrix(self, node):
        """Whether the expression ``node`` is a matrix. One whose type is not known here is not."""
        if isinstance(node, A.CooperativeMatrixOpNode):
            return node.operation not in ("element", "lane_element", "lane_length")
        try:
            return matrix_of(self.type_of(node)) is not None
        except SubgroupMatrixUnsupportedError:
            return False

    def matrix(self, node):
        """The element type, the rows and the columns of the matrix ``node``."""
        matrix = matrix_of(self.type_of(node))
        if matrix is None:
            self.refuse("a subgroup matrix operation on a value of another type")
        return (
            _name(matrix.element_type),
            literal_int(matrix.rows),
            literal_int(matrix.cols),
        )

    # Writing the loops

    def loops(self, operation, shared):
        """The statements that compute ``operation``: the lane's share of the elements, or every element."""
        element, rows, columns = self.matrix(operation.result)
        start, step = ("$lane", "$lanes") if shared else ("0u", "1u")
        head = f"for (uint $e = {start}; $e < {rows * columns}u; $e += {step})"
        row, column = f"$e / {columns}u", f"$e % {columns}u"
        operands = {"D": operation.result, **operation.matrices}
        name = operation.name
        if name in ("load", "store"):
            return self.transfer(operation, head, row, column)
        if name in ("fill", "diagonal"):
            operands["V"] = operation.arguments[0]
            value = "$value"
            if name == "diagonal":
                value = f"({row} == {column}) ? $value : {element}(0)"
            text = f"{element} $value = {element}($V); {head} {{ $D.elements[$e] = {value}; }}"
            return statements_of(text, operands)
        if name == "negate":
            return statements_of(
                f"{head} {{ $D.elements[$e] = -$A.elements[$e]; }}", operands
            )
        if name == "scale":
            operands["V"] = operation.arguments[0]
            text = f"{element} $value = {element}($V); {head} {{ $D.elements[$e] = {element}($A.elements[$e] * $value); }}"
            return statements_of(text, operands)
        if name == "convert":
            return statements_of(
                f"{head} {{ $D.elements[$e] = {element}($A.elements[$e]); }}", operands
            )
        if name in _ELEMENTWISE:
            text = f"{element}($A.elements[$e] {_ELEMENTWISE[name]} $B.elements[$e])"
            return statements_of(f"{head} {{ $D.elements[$e] = {text}; }}", operands)
        return self.product(operation, head, row, column, operands)

    def product(self, operation, head, row, column, operands):
        element, rows, columns = self.matrix(operation.result)
        _, _, inner = self.matrix(operation.matrices["A"])
        total = "float" if element in _NARROW_FLOATS else element

        def read(letter, index):
            value = f"${letter}.elements[{index}]"
            same = self.matrix(operands[letter])[0] == total
            return value if same else f"{total}({value})"

        start = read("C", "$e") if "C" in operands else f"{total}(0)"
        summed = "$sum" if element == total else f"{element}($sum)"
        target, after = "$D", ""
        factors = {_root(operation.matrices[letter]) for letter in "AB"}
        if _root(operation.result) in factors:
            # The factors are read until the last element of the result is computed.
            target, after = "$product", "$D = $product;"
        text = f"""
            {head} {{
                uint $row = {row} * {inner}u;
                uint $column = {column};
                {total} $sum = {start};
                for (uint $k = 0u; $k < {inner}u; $k += 1u) {{
                    $sum += {read("A", "$row + $k")} * {read("B", f"$k * {columns}u + $column")};
                }}
                {target}.elements[$e] = {summed};
            }}
            {after}"""
        statements = statements_of(text, operands)
        if after:
            declared = matrix_of(self.type_of(operation.result))
            statements.insert(0, A.VariableNode(f"{_PREFIX}product", declared))
        return statements

    def transfer(self, operation, head, row, column):
        """The loop of a load or a store."""
        text, place, operands = self.memory(operation)
        declared, element = place(row, column)
        step = f"$D.elements[$e] = {element};"
        if operation.name == "store":
            step = f"{element} = $D.elements[$e];"
        return statements_of(f"{text} {head} {{ {declared} {step} }}", operands)

    def memory(self, operation):
        """The memory of a load or a store: element ``(r, c)`` is at ``r * stride + c``, or ``c * stride + r``.

        A matrix origin ``(x, y)`` moves it to ``(y + r) * stride + x + c``. Gives the statements that come first, a
        function from ``r`` and ``c`` to the declaration an element needs and the element, and their operands.
        """
        _, _, columns = self.matrix(operation.result)
        pointer, *rest = operation.arguments
        stride, origin, transposed = (*rest, None, None, None)[:3]
        operands = {"D": operation.result}
        base, offset, inner = self.address(pointer)
        operands["S"] = base
        text, along = "", "@row * $stride + @column"
        position = along
        crosswise = "@column * $stride + @row"
        if transposed is not None:
            literal = getattr(transposed, "value", None)
            if literal is True:
                position = crosswise
            elif literal is not False:
                operands["T"] = transposed
                text += "bool $transposed = $T;"
                position = f"($transposed ? {crosswise} : {position})"
        if origin is not None and not _is_zero(origin):
            if position != along:
                self.refuse(
                    f"a transposed subgroup matrix {operation.name} at a matrix origin other than zero; add the "
                    "offset to the pointer"
                )
            operands["X"], operands["Y"] = self.components(origin)
            text += "uint $left = uint($X); uint $top = uint($Y);"
            position = "($top + @row) * $stride + $left + @column"
        length = columns if stride is None else literal_int(stride)
        if length is None:
            operands["N"] = stride
            text += "uint $stride = uint($N);"
        else:
            position = position.replace("$stride", f"{length}u")
        if offset is not None:
            operands["O"] = offset
            text += "uint $offset = uint($O);"
            position = f"$offset + {position}"

        def place(row, column):
            index = position.replace("@row", row).replace("@column", column)
            if inner is None:
                return "", f"$S[{index}]"
            return f"uint $at = {index};", f"$S[$at / {inner}u][$at % {inner}u]"

        return text, place, operands

    def components(self, origin):
        """The column and the row of the matrix origin ``origin``."""
        while True:
            arguments = getattr(origin, "arguments", None) or []
            if isinstance(origin, A.CastNode):
                origin = origin.expression
            elif len(arguments) == 1:
                origin = arguments[0]
            else:
                break
        if len(arguments) == 2:
            return tuple(arguments)
        if isinstance(origin, A.LiteralNode):
            return origin, origin
        declared = self.types.get(getattr(origin, "name", None))
        if not isinstance(_unreferenced(declared), A.VectorType):
            self.refuse(
                "a subgroup matrix origin that is not a pair of values or a variable"
            )
        return tuple(A.MemberAccessNode(origin, name) for name in "xy")

    def address(self, pointer):
        """The memory that ``pointer`` points into, the index it points at and, in an array of arrays, their extent."""
        offset = None
        while isinstance(pointer, A.BinaryOpNode) and pointer.operator in ("+", "-"):
            base, moved = pointer.left, pointer.right
            if (
                pointer.operator == "+"
                and self.is_pointer(moved)
                and not self.is_pointer(base)
            ):
                base, moved = moved, base
            if offset is not None:
                offset = (
                    A.BinaryOpNode(moved, "+", offset)
                    if pointer.operator == "+"
                    else A.BinaryOpNode(offset, "-", moved)
                )
            elif pointer.operator == "+":
                offset = moved
            else:
                offset = A.UnaryOpNode("-", moved)
            pointer = base
        inner = None
        if (
            isinstance(pointer, A.UnaryOpNode)
            and pointer.operator == "&"
            and isinstance(pointer.operand, A.ArrayAccessNode)
        ):
            place = pointer.operand
            pointer, index = place.array_expr, place.index_expr
            if isinstance(pointer, A.ArrayAccessNode):
                rows = _unreferenced(self.type_of(pointer.array_expr))
                row = _unreferenced(getattr(rows, "element_type", None))
                inner = literal_int(getattr(row, "size", None))
                if isinstance(row, A.ArrayType) and inner is None:
                    self.refuse(
                        "a subgroup matrix in an array of arrays of unknown extent"
                    )
                if inner is not None:
                    index = A.BinaryOpNode(
                        A.BinaryOpNode(
                            pointer.index_expr,
                            "*",
                            A.LiteralNode(inner, A.PrimitiveType("int")),
                        ),
                        "+",
                        index,
                    )
                    pointer = pointer.array_expr
            offset = index if offset is None else A.BinaryOpNode(index, "+", offset)
        reached = pointer
        while isinstance(reached, A.PointerReinterpretNode):
            reached = reached.expression
        if not is_pure(reached):
            self.refuse(
                "a subgroup matrix behind a pointer that its own expression changes"
            )
        return pointer, offset, inner

    def is_pointer(self, node):
        name = _root(node)
        declared = self.types.get(name) if name else None
        return isinstance(
            _unreferenced(declared), (A.PointerType, A.ArrayType)
        ) or bool(getattr(declared, "generic_args", None))


def _unreferenced(declared):
    while isinstance(declared, A.ReferenceType):
        declared = declared.referenced_type
    return declared


def _is_zero(node):
    """Whether ``node`` is ``0`` or a vector of zeros."""
    if isinstance(node, A.LiteralNode):
        return literal_int(node) == 0
    if isinstance(node, A.CastNode):
        return _is_zero(node.expression)
    arguments = getattr(node, "arguments", None)
    return bool(arguments) and all(_is_zero(argument) for argument in arguments)


def _store_results(program):
    """Give each operation that Metal has only with the matrix it writes that form.

    These are the products of two component types, ``simdgroup_multiply(d, a, b)``, since MSL's ``*`` needs one type,
    the loads and ``simdgroup_multiply_accumulate(d, a, b, c)``.
    """

    def is_mixed(node):
        return isinstance(node, A.CooperativeMatrixOpNode) and (
            _is_value_form(node)
            or node.operation == "multiply"
            and node.has_mixed_component_types()
        )

    for owner in list(walk_ast_values(program)):
        statements = getattr(owner, "statements", None)
        if not isinstance(statements, list):
            continue
        written = []
        for node in statements:
            inner = (
                node.expression if isinstance(node, A.ExpressionStatementNode) else node
            )
            if isinstance(inner, A.AssignmentNode) and is_mixed(inner.value):
                target, product = inner.target, inner.value
            elif isinstance(inner, A.VariableNode) and is_mixed(inner.initial_value):
                target, product = A.IdentifierNode(inner.name), inner.initial_value
                inner.initial_value = None
                inner.qualifiers = [q for q in inner.qualifiers if q != "const"]
                written.append(node)
            else:
                written.append(node)
                continue
            product.arguments.insert(0, target)
            if product.operation == "load":
                product.result_type = None
            written.append(A.ExpressionStatementNode(product))
        statements[:] = written


def _is_value_load(node):
    """Whether ``node`` is a load written as the value it reads, ``cooperative_matrix_load<T>(memory, stride)``."""
    return node.operation == "load" and node.result_type is not None


def _is_value_form(node):
    """Whether ``node`` is a load or an accumulation written as the value it computes."""
    accumulates = node.operation == "multiply_accumulate" and len(node.arguments) == 3
    return accumulates or _is_value_load(node)


def _needs_lowering(program, target):
    """Whether a target with matrices of its own lacks a type or an operation of ``program``."""
    for value in walk_ast_values(program):
        if isinstance(value, A.CooperativeMatrixOpNode):
            if value.operation in _ONLY_LOWERED or _is_value_form(value):
                return True
        elif target == "metal" and isinstance(value, A.CooperativeMatrixType):
            size = literal_int(value.rows), literal_int(value.cols)
            if None not in size and size not in _METAL_SIZES:
                return True
            if literal_int(value.rows) and _name(value.element_type) in _INTEGERS:
                return True
    return False


def keep_native_matrices(program, backend) -> None:
    """Leave the matrices of ``program`` to the generator where the requested ``backend`` profile has them."""
    if str(backend).strip().lower().replace("_", "-") in _NATIVE_PROFILES:
        program.annotations[_NATIVE] = True


def is_native(program) -> bool:
    """Whether the generator declares the matrices of ``program`` itself."""
    return bool(program.annotations.get(_NATIVE))


def follow_matrix_pointers(program, target) -> None:
    """Replace the calls that return the pointer of a load or a store, as in ``simdgroup_load(m, &at(p, i), n)``."""
    if target != "metal" and any(
        isinstance(value, A.CooperativeMatrixOpNode)
        and value.operation in ("load", "store")
        and not all(is_pure(argument) for argument in value.arguments)
        for value in walk_ast_values(program)
    ):
        inline_pointer_functions(program, target)


def lower_subgroup_matrices(program, target) -> None:
    """Write the subgroup matrices of ``program`` as structures that hold every element."""
    native = target == "metal" or is_native(program)
    if native:
        _store_results(program)
    if (native and not _needs_lowering(program, target)) or reads_lanes(program):
        return
    if matrices_can_be_written(program, target):
        Matrices(program, target).run()
    elif not is_native(program):
        from .warp_matrices import lower_warp_matrices

        lower_warp_matrices(program, target)
