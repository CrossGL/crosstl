"""Cooperative vectors (Slang's ``CoopVec<T, N>``) as ordinary values, for every target.

A cooperative vector is a vector of any length that one invocation owns: small neural networks multiply matrices in
buffers with them. Its hardware form, ``SPV_NV_cooperative_vector``, is a faster way to compute the same values
(``GLSL_NV_cooperative_vector``, "Overview"), so a loop over the elements computes them everywhere::

    CoopVec<float, 16> h = coopVecMatMulAdd<float, 16>(        CooperativeVector_float_16 h =
        x, CoopVecComponentType.Float32,                           cgl_vector_product_0(x, w, b, 64u);
        weights, w, CoopVecComponentType.Float16,
        weights, b, CoopVecComponentType.Float16,
        CoopVecMatrixLayout.RowMajor, false, 64);
    h = max(h, CoopVec<float, 16>(0.0));                       h = cgl_vector_max_float_16(h, ...);
    outp[0] = h[3];                                            outp[0] = h.values[3];

The rules are those of the extension: an input is converted, with rounding and saturation, to the component type the
product reads it as; sums of ``half`` values are computed in ``float`` and rounded once; every addition of
``coopVecOuterProductAccumulate`` and ``coopVecReduceSumAccumulate`` is atomic.

The layouts ``InferencingOptimal`` and ``TrainingOptimal`` name an order of the elements that only a driver with the
extension knows. A program that reads such a matrix is refused, and so are the 8-bit floating-point formats.

Generic functions of vectors are copied for the types and the lengths that their calls pass.
"""

from __future__ import annotations

import re

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from . import cooperative_vector_helpers as helpers
from .cooperative_vector_functions import (
    COMPARING_FUNCTIONS,
    COMPARISONS,
    ELEMENTWISE,
    OPERATORS,
    PREDICATES,
    REDUCTIONS,
    REINTERPRETATIONS,
)
from .cooperative_vector_helpers import PREFIX, Memory, Product, Vector
from .hub_types import TypeScope, element_type_node
from .implicit_lod import _span
from .lane_reads import parse_helper_function
from .memory_places import literal_int
from .narrow_generic_calls import (
    _Binding,
    _binding_from_value,
    explicit_call_parts,
    instantiate,
)
from .rewrite import (
    call,
    child_slot_list,
    clone,
    get_child,
    is_pure,
    replace_identifier,
    set_child,
)
from .scoped_walk import program_stages

__all__ = ["CooperativeVectorUnsupportedError", "lower_cooperative_vectors"]

_TYPE = "CoopVec"
_BYTE_BUFFERS = frozenset({"ByteAddressBuffer", "RWByteAddressBuffer"})
_ENUMERATIONS = frozenset({"CoopVecComponentType", "CoopVecMatrixLayout"})
# Stands in front of the name of a buffer in the source of a function until the function is parsed.
_BUFFER = "cgl_buffer_named_"
_LAYOUTS = {"RowMajor": False, "ColumnMajor": True}
_PRODUCTS = {
    "coopVecMatMul": (False, False),
    "coopVecMatMulPacked": (False, True),
    "coopVecMatMulAdd": (True, False),
    "coopVecMatMulAddPacked": (True, True),
}
# The methods that add a product to their vector, and the function that computes it.
_ACCUMULATING = {
    "matMulAccum": "coopVecMatMul",
    "matMulAccumPacked": "coopVecMatMulPacked",
    "matMulAddAccum": "coopVecMatMulAdd",
    "matMulAddAccumPacked": "coopVecMatMulAddPacked",
}
_LOADS = frozenset({"coopVecLoad", "coopVecLoadCoherent", "coopVecLoadGroupshared"})
_ARITHMETIC_METHODS = {"add": "+", "sub": "-", "mul": "*", "div": "/", "mod": "%"}


class CooperativeVectorUnsupportedError(TranslationDiagnostic):
    """A cooperative vector operation whose values no loop over the elements can give."""

    def __init__(self, detail, target, node=None):
        self.missing_capabilities = (f"{target}.cooperative-vector",)
        super().__init__(
            detail,
            target=target,
            code=f"{CODE_PREFIX}cooperative-vector-unsupported",
            span=_span(getattr(node, "source_location", None)),
        )


def _type_name(node):
    return str(getattr(node, "name", None) or "")


def _type_nodes(node, seen=None):
    """Every type written in or below ``node``."""
    seen = set() if seen is None else seen
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _type_nodes(item, seen)
        return
    if isinstance(node, dict):
        yield from _type_nodes(list(node.values()), seen)
        return
    if not isinstance(node, A.ASTNode) or id(node) in seen:
        return
    seen.add(id(node))
    if isinstance(node, A.TypeNode):
        yield node
    for field, value in vars(node).items():
        if field not in ("parent", "source_location"):
            yield from _type_nodes(value, seen)


def _names_vectors(node):
    """Whether ``node`` writes the type or one of the functions of cooperative vectors."""
    if any(_type_name(found) == _TYPE for found in _type_nodes(node)):
        return True
    return any(
        isinstance(found, A.IdentifierNode)
        and str(found.name).startswith((f"{_TYPE}<", "coopVec"))
        for found in node.walk()
    )


class _Lowering:
    """Rewrites the functions of ``program``; ``types`` holds the type of every expression made here, by its id."""

    def __init__(self, program, target):
        self.program = program
        self.target = target
        self.scope = TypeScope(program)
        self.structs = {}
        self.helpers = {}
        self.made = {}
        self.types = {}
        self.kept = []
        self.returns = None
        self.stage = None
        self.functions = {}
        self.copies = {}
        self.globals = {}
        self.constants = {}
        self.methods = {}
        self.aliases = {}
        for variable in getattr(program, "global_variables", None) or []:
            if getattr(variable, "is_type_alias", False):
                self.aliases[variable.name] = variable.var_type
            elif getattr(variable, "name", None) is not None:
                self.scope.declare(variable.name, variable.var_type)
                self.globals[variable.name] = variable.var_type
                self.constants[variable.name] = variable.initial_value
        for constant in getattr(program, "constants", None) or []:
            if getattr(constant, "const_type", None) is not None:
                self.scope.declare(constant.name, constant.const_type)
                self.constants[constant.name] = constant.value
        for cbuffer in getattr(program, "cbuffers", None) or []:
            self.scope.declare_cbuffer(cbuffer)

    def refuse(self, detail, node=None):
        raise CooperativeVectorUnsupportedError(
            f"cooperative vectors: {detail}", self.target, node
        )

    # The program

    def run(self):
        program = self.program
        lists = [program.functions]
        structs = list(program.structs or [])
        for stage in program_stages(program):
            if getattr(stage, "local_functions", None):
                lists.append(stage.local_functions)
            structs += getattr(stage, "local_structs", None) or []
        for functions in lists:
            for function in functions:
                self.functions.setdefault(function.name, []).append(function)
        for struct in structs:
            for method in getattr(struct, "methods", None) or []:
                self.methods.setdefault((struct.name, method.name), []).append(method)
        for function in list(program.functions):
            if not function.generic_params:
                self.function(function, None)
        for stage in program_stages(program):
            for function in [
                *(getattr(stage, "local_functions", None) or []),
                getattr(stage, "entry_point", None),
            ]:
                if isinstance(function, A.FunctionNode) and not function.generic_params:
                    self.function(function, stage)
        for struct in structs:
            for method in getattr(struct, "methods", None) or []:
                if not method.generic_params:
                    self.function(method, None, struct)
        for functions in lists:
            functions[:] = [
                function
                for function in functions
                if not (function.generic_params and _names_vectors(function))
            ]
        self.declare_types()

    def declare_types(self):
        """Replace the type of vectors by the structures, and declare those with the functions made here."""
        for node in _type_nodes(self.program):
            vector = self.vector(node)
            if vector is not None and _type_name(node) == _TYPE:
                node.name = vector.struct
                node.generic_args = []
        self.program.global_variables = [
            variable
            for variable in self.program.global_variables or []
            if not getattr(variable, "is_type_alias", False)
            or _type_name(variable.var_type) not in _ENUMERATIONS
        ]
        self.program.structs[:0] = list(self.structs.values())
        self.program.functions[:0] = [
            function for function, stage in self.helpers.values() if stage is None
        ]
        for stage in program_stages(self.program):
            own = [
                function for function, home in self.helpers.values() if home is stage
            ]
            if own:
                stage.local_functions = [*own, *(stage.local_functions or [])]

    def function(self, function, stage, struct=None):
        if function.body is None or id(function) in self.made:
            return
        self.made[id(function)] = function
        scope, returns, outer = self.scope, self.returns, self.stage
        self.stage = stage
        scope.push()
        if stage is not None:
            for variable in getattr(stage, "local_variables", None) or []:
                if getattr(variable, "name", None) is not None:
                    scope.declare(variable.name, variable.var_type)
        if struct is not None:
            for name, declared in (scope.structs.get(struct.name) or {}).items():
                scope.declare(name, declared)
            scope.declare("this", A.NamedType(struct.name))
        scope.push()
        for parameter in function.parameters or []:
            scope.declare(parameter.name, parameter.param_type)
        self.returns = self.vector(function.return_type)
        self.rewrite(function.body)
        self.returns, self.stage = returns, outer
        scope.pop()
        scope.pop()

    # Types

    def count(self, node):
        """The integer constant ``node``."""
        value = literal_int(node)
        if value is None and isinstance(node, (A.NamedType, A.IdentifierNode)):
            initial = self.constants.get(_type_name(node))
            value = self.count(initial) if initial is not None else None
        if value is None and isinstance(node, A.BinaryOpNode):
            left, right = self.count(node.left), self.count(node.right)
            if left is not None and right is not None and node.op in ("+", "-", "*"):
                value = {"+": left + right, "-": left - right, "*": left * right}[
                    node.op
                ]
        return value

    def vector(self, declared):
        """The :class:`Vector` that the type ``declared`` is, or ``None``."""
        declared = self.aliases.get(_type_name(declared), declared)
        if _type_name(declared) != _TYPE:
            return None
        arguments = getattr(declared, "generic_args", None) or []
        if len(arguments) != 2:
            self.refuse(f"'{_TYPE}' takes an element type and a length", declared)
        return self.vector_of(_type_name(arguments[0]), self.count(arguments[1]))

    def vector_of(self, element, count):
        if (
            (element != "bool" and helpers.component_of(element) is None)
            or not count
            or count < 1
        ):
            self.refuse(f"'{_TYPE}<{element}, {count}>' is not a type of a known size")
        vector = Vector(element, count)
        if vector.struct not in self.structs:
            values = A.ArrayType(A.PrimitiveType(element), count)
            self.structs[vector.struct] = A.StructNode(
                vector.struct, [A.StructMemberNode("values", values)]
            )
        return vector

    def spelled_vector(self, name):
        """The vector that the callee ``CoopVec<float, 4>`` names."""
        if name in self.aliases:
            return self.vector(self.aliases[name])
        head, arguments = _spelled(name)
        if head != _TYPE or len(arguments) != 2:
            return None
        return self.vector_of(arguments[0], self.spelled_count(arguments[1]))

    def spelled_count(self, text):
        value = literal_int(text)
        return self.count(A.IdentifierNode(text)) if value is None else value

    def type_of(self, node):
        """The type of ``node`` as far as vectors need it, or ``None``."""
        if id(node) in self.types:
            return self.types[id(node)]
        if isinstance(node, A.ArrayAccessNode):
            owner = self.type_of(node.array_expr)
            return element_type_node(owner) if owner is not None else None
        if isinstance(node, A.MemberAccessNode):
            owner = self.type_of(node.object_expr)
            return (self.scope.structs.get(_type_name(owner)) or {}).get(node.member)
        if isinstance(node, A.FunctionCallNode):
            return getattr(self.called(node), "return_type", None)
        if isinstance(node, A.TernaryOpNode):
            return self.type_of(node.true_expr) or self.type_of(node.false_expr)
        if isinstance(node, A.AssignmentNode):
            return self.type_of(node.target)
        return self.scope.node_type(node)

    def kind(self, node):
        """The :class:`Vector` that the expression ``node`` is, or ``None``."""
        return self.vector(self.type_of(node))

    def called(self, node):
        """The one function of the program that ``node`` calls, or ``None``."""
        callee = node.function
        if isinstance(callee, A.MemberAccessNode):
            owner = _type_name(self.type_of(callee.object_expr))
            found = self.methods.get((owner, callee.member)) or []
        else:
            found = self.functions.get(_type_name(callee)) or []
        found = [f for f in found if len(f.parameters or []) == len(node.arguments)]
        return found[0] if len(found) == 1 else None

    def typed(self, node, vector):
        """``node``, noted as an expression of the type ``vector``."""
        declared = A.NamedType(
            _TYPE, [A.PrimitiveType(vector.element), _number(vector.count)]
        )
        self.types[id(node)] = declared
        self.kept.append(node)
        return node

    # Walking

    def rewrite(self, node):
        """Rewrite what is below ``node``, and return what stands in its place."""
        if node is None or isinstance(node, (A.FunctionNode, A.StructNode)):
            return node
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scope.push()
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            new = self.rewrite(child)
            if new is not child:
                set_child(node, field, key, new)
        if scoped:
            self.scope.pop()
        return self.visit(node)

    def visit(self, node):
        if isinstance(node, A.VariableNode):
            self.declaration(node)
        elif isinstance(node, A.ReturnNode) and self.returns is not None:
            if node.value is not None:
                node.value = self.converted(node.value, self.returns)
        elif isinstance(node, A.AssignmentNode):
            return self.assignment(node)
        elif isinstance(node, A.BinaryOpNode):
            return self.binary(node)
        elif isinstance(node, A.UnaryOpNode):
            vector = self.kind(node.operand)
            if vector is not None:
                return self.unary(node, vector)
        elif isinstance(node, A.ArrayAccessNode):
            vector = self.kind(node.array_expr)
            if vector is not None:
                if getattr(node.array_expr, "slang_coherent_vector", None):
                    # Index the load directly, without copying all its lanes.
                    node.array_expr.slang_coherent_lane = True
                    element = node
                else:
                    values = A.MemberAccessNode(node.array_expr, "values")
                    element = A.ArrayAccessNode(values, node.index_expr)
                self.types[id(element)] = A.PrimitiveType(vector.element)
                self.kept.append(element)
                return element
        elif isinstance(node, A.TernaryOpNode):
            if self.kind(node.condition) is not None:
                return self.chosen(
                    node.condition, node.true_expr, node.false_expr, node
                )
        elif isinstance(node, A.CastNode):
            vector = self.vector(node.target_type)
            if vector is not None:
                return self.converted(node.expression, vector)
        elif isinstance(node, A.FunctionCallNode):
            return self.call(node)
        return node

    def declaration(self, node):
        declared = node.var_type
        if declared is None or _type_name(declared) in ("auto", "var", "let"):
            found = self.type_of(node.initial_value) if node.initial_value else None
            if self.vector(found) is not None:
                declared = clone(found)
                node.var_type = declared
                if hasattr(node, "vtype"):
                    node.vtype = declared
            else:
                declared = found or declared
        vector = self.vector(declared)
        if vector is not None and node.initial_value is not None:
            node.initial_value = self.converted(node.initial_value, vector)
        self.scope.declare(node.name, declared)

    def assignment(self, node):
        vector = self.kind(node.target)
        if vector is None:
            return node
        operator = node.operator.rstrip("=")
        value = node.value
        if operator:
            if not is_pure(node.target):
                self.refuse(f"'{node.operator}' on a vector with side effects", node)
            value = self.binary(
                A.BinaryOpNode(clone_typed(self, node.target), operator, value)
            )
        return A.AssignmentNode(node.target, self.converted(value, vector), "=")

    def binary(self, node):
        vector = self.kind(node.left) or self.kind(node.right)
        if vector is None:
            return node
        operator = node.operator
        parts = [node.left, node.right]
        if operator in COMPARISONS:
            if operator in ("&&", "||"):
                vector = Vector("bool", vector.count)
                parts = [self.boolean(part) for part in parts]
            form = ("ab", f"a {operator} b")
            result = Vector("bool", vector.count)
            return self.elementwise(COMPARISONS[operator], vector, parts, form, result)
        if operator not in OPERATORS:
            self.refuse(f"the operator '{operator}'", node)
        return self.elementwise(
            OPERATORS[operator], vector, parts, ("ab", f"a {operator} b")
        )

    def unary(self, node, vector):
        operator, operands = node.operator, [node.operand]
        if operator == "+":
            return node.operand
        if operator == "-":
            return self.elementwise("negate", vector, operands, ("a", "-a"))
        if operator == "~":
            return self.elementwise("invert", vector, operands, ("a", "~a"))
        if operator == "!":
            operands = [self.boolean(node.operand)]
            return self.elementwise(
                "not", Vector("bool", vector.count), operands, PREDICATES["not"]
            )
        return self.refuse(f"the operator '{operator}'", node)

    def boolean(self, node):
        """``node`` with elements of ``bool``, where it is a vector."""
        found = self.kind(node)
        if found is None or found.element == "bool":
            return node
        return self.converted(node, self.vector_of("bool", found.count))

    def chosen(self, mask, first, second, node):
        """The elements of ``first`` where those of ``mask`` hold, and those of ``second`` elsewhere."""
        vector = self.kind(first) or self.kind(second)
        if vector is None or vector.count != self.kind(mask).count:
            self.refuse(
                "a choice between values that are no vectors of its length", node
            )
        mask, places = self.boolean(mask), [first, second]
        parameters = [(self.kind(mask).struct, "m")]
        values, suffix = [], ""
        for letter, place in zip("ab", places):
            other = self.kind(place)
            if other is not None and other != vector:
                self.refuse("a choice between vectors of two types", node)
            parameters.append((vector.struct if other else vector.element, letter))
            values.append(f"{letter}.values[i]" if other else letter)
            suffix += "v" if other else "s"
        made = self.helper(
            f"select_{vector.element}_{vector.count}"
            + ("" if suffix == "vv" else f"_{suffix}"),
            helpers.elementwise,
            vector,
            parameters,
            f"m.values[i] ? {values[0]} : {values[1]}",
        )
        return self.typed(call(made, [mask, *places]), vector)

    def function_call(self, name, vector, arguments, node):
        """The call of the built-in function ``name``, one of whose ``arguments`` is a ``vector``."""
        if name == "select" and len(arguments) == 3 and self.kind(arguments[2]):
            return self.chosen(arguments[2], arguments[1], arguments[0], node)
        if name == "mix" and len(arguments) == 3:
            mask = self.kind(arguments[2])
            if mask is not None and mask.element == "bool":
                return self.chosen(arguments[2], arguments[1], arguments[0], node)
        if name in COMPARING_FUNCTIONS and len(arguments) == 2:
            left, right = arguments
            return self.binary(A.BinaryOpNode(left, COMPARING_FUNCTIONS[name], right))
        if name in REINTERPRETATIONS and len(arguments) == 1:
            result = self.vector_of(REINTERPRETATIONS[name], vector.count)
            if vector.component not in ("Float32", "SignedInt32", "UnsignedInt32"):
                self.refuse(f"'{name}' of elements of '{vector.element}'", node)
            if vector.is_float == result.is_float:
                return self.converted(arguments[0], result)
            source = vector.element if result.is_float else "float"
            other = "float" if result.is_float else result.element
            bits = f"{source}BitsTo{other.capitalize()}(a)"
            made = f"{name}_{source}"
            return self.elementwise(made, vector, arguments, ("a", bits), result)
        if name in REDUCTIONS and len(arguments) == len(REDUCTIONS[name][0]):
            return self.reduction(name, vector, arguments, node)
        forms = PREDICATES if name in PREDICATES else ELEMENTWISE
        if name not in forms or len(forms[name][0]) != len(arguments):
            self.refuse(f"the function '{name}'", node)
        result = Vector("bool", vector.count) if forms is PREDICATES else None
        return self.elementwise(name, vector, arguments, forms[name], result)

    def reduction(self, name, vector, arguments, node):
        """The call of ``name``, which joins the elements of its vectors into one value."""
        letters, start, step = REDUCTIONS[name]
        if any(self.kind(argument) != vector for argument in arguments):
            self.refuse(f"'{name}' of values that are not vectors of one type", node)
        element = vector.sum_type if name == "dot" else "bool"
        for letter in letters:
            step = _replace_word(step, letter, f"{element}({letter}.values[i])")
        result = vector.element if name == "dot" else "bool"
        made = self.helper(
            f"{name}_{vector.element}_{vector.count}",
            _reduction,
            vector,
            letters,
            (element, result),
            _with_type(start, element),
            _with_type(step, element),
        )
        value = call(made, arguments)
        self.types[id(value)] = A.PrimitiveType(result)
        self.kept.append(value)
        return value

    # The operations

    def stage_name(self):
        stages = list(program_stages(self.program))
        return f"stage{next(i for i, s in enumerate(stages) if s is self.stage)}"

    def names(self):
        """The names of the variables that functions made here would hide."""
        own = getattr(self.stage, "local_variables", None) or []
        return {*self.globals, *(getattr(variable, "name", None) for variable in own)}

    def helper(self, name, source, *arguments, own=False):
        """The name of the function that ``source`` writes; ``name`` says what it does.

        ``own`` says that it names a variable of the stage at hand, so it belongs to the stage.
        """
        name = PREFIX + name
        if name not in self.helpers:
            text = _with_buffers(source(name, *arguments), self.names())
            function = parse_helper_function(text)
            self.helpers[name] = (function, self.stage if own else None)
        return name

    def elementwise(self, name, vector, arguments, form, result=None):
        """A call that computes ``form`` for each element; an argument that is no vector stands for all elements.

        ``result`` is the type of the value, where it is not ``vector``.
        """
        result = vector if result is None else self.vector_of(*result.parts)
        letters, value = form
        parameters, passed = [], ""
        for letter, argument in zip(letters, arguments):
            other = self.kind(argument)
            if other is not None and other != vector:
                self.refuse(f"'{name}' of vectors of two types", argument)
            passed += "v" if other is not None else "s"
            parameters.append(
                (vector.struct if other is not None else vector.element, letter)
            )
        for declared, letter in parameters:
            if declared == vector.struct:
                value = _with_element(value, letter)
        value = _with_type(value, vector.element)
        suffix = "" if "s" not in passed else f"_{passed}"
        made = self.helper(
            f"{name}_{vector.element}_{vector.count}{suffix}",
            helpers.elementwise,
            result,
            parameters,
            f"{result.element}({value})",
        )
        return self.typed(call(made, list(arguments)), result)

    def converted(self, node, vector):
        """``node`` as a value of the type ``vector``: a vector of other elements, a scalar for all, or a list."""
        found = self.kind(node)
        if found == vector:
            return node
        if isinstance(node, A.ArrayLiteralNode):
            return self.construct(vector, list(node.elements), node)
        return self.construct(vector, [node], node)

    def construct(self, vector, arguments, node):
        name = f"{vector.element}_{vector.count}"
        found = self.kind(arguments[0]) if len(arguments) == 1 else None
        if found == vector:
            return arguments[0]
        if found is not None:
            if found.count != vector.count:
                self.refuse("a vector made of a vector of another length", node)
            made = self.helper(
                f"convert_{found.element}_{name}",
                helpers.elementwise,
                vector,
                [(found.struct, "a")],
                f"{vector.element}(a.values[i])",
            )
        elif len(arguments) <= 1:
            made = self.helper(
                f"fill_{name}",
                helpers.elementwise,
                vector,
                [(vector.element, "a")],
                "a",
            )
            arguments = arguments or [_zero(vector)]
        elif len(arguments) != vector.count:
            self.refuse(f"{len(arguments)} values for a vector of {vector.count}", node)
        else:
            made = self.helper(f"make_{name}", _constructor, vector)
        arguments = [
            (
                argument
                if self.kind(argument) is not None
                else call(vector.element, [argument])
            )
            for argument in arguments
        ]
        return self.typed(call(made, arguments), vector)

    def call(self, node):
        callee, arguments = node.function, list(node.arguments or [])
        if isinstance(callee, A.MemberAccessNode):
            owner = callee.object_expr
            vector = self.spelled_vector(_type_name(owner))
            if vector is not None:
                return self.static_call(callee.member, vector, arguments, node)
            vector = self.kind(owner)
            if vector is not None:
                return self.method(callee.member, vector, owner, arguments, node)
            return node
        name = str(getattr(callee, "name", callee))
        vector = self.spelled_vector(name)
        if vector is not None:
            return self.construct(vector, arguments, node)
        name, explicit = explicit_call_parts(node)
        explicit = [_spelling(argument) for argument in explicit]
        if name not in self.functions:
            if name in _PRODUCTS:
                return self.product(name, explicit, arguments, node)
            if name in _LOADS:
                return self.load(name, explicit, arguments, node)
            if name == "coopVecOuterProductAccumulate":
                return self.outer_product(arguments, node)
            if name == "coopVecStore":
                return self.store(
                    self.kind(arguments[0]), arguments[0], arguments[1:], node
                )
            if name == "coopVecReduceSumAccumulate":
                return self.sum_into(arguments, node)
            vectors = [found for found in map(self.kind, arguments) if found]
            if vectors:
                return self.function_call(name, vectors[0], arguments, node)
            return node
        return self.generic_call(name, explicit, arguments, node)

    def static_call(self, name, vector, arguments, node):
        if name == "replicate":
            return self.construct(vector, arguments, node)
        if name in ("load", "loadCoherent", "loadAny"):
            return self.loaded(vector, arguments, node)
        return self.refuse(f"the function '{name}' of the type", node)

    def method(self, name, vector, owner, arguments, node):
        if name == "getCount":
            return _number(vector.count)
        if name == "neg":
            return self.elementwise("negate", vector, [owner], ("a", "-a"))
        if name in _ARITHMETIC_METHODS:
            return self.binary(
                A.BinaryOpNode(owner, _ARITHMETIC_METHODS[name], arguments[0])
            )
        if name in ("fill", "copyFrom"):
            return A.AssignmentNode(owner, self.construct(vector, arguments, node), "=")
        if name in ("store", "storeCoherent", "storeAny"):
            return self.store(vector, owner, arguments, node)
        if name in _ACCUMULATING:
            explicit = [vector.element, str(vector.count)]
            product = self.product(_ACCUMULATING[name], explicit, arguments, node)
            added = A.BinaryOpNode(clone_typed(self, owner), "+", product)
            return A.AssignmentNode(owner, self.binary(added), "=")
        return self.refuse(f"the method '{name}'", node)

    # Memory

    def memory(self, node):
        """The buffer ``node``, or the one whose first element ``&node[0]`` names, as a :class:`Memory`.

        Functions made here name a buffer that all functions see, and take any other one as a parameter.
        """
        if isinstance(node, A.UnaryOpNode) and node.operator == "&":
            place = node.operand
            if isinstance(place, A.ArrayAccessNode):
                if literal_int(place.index_expr) == 0:
                    node = place.array_expr
        declared = self.type_of(node)
        root, path = _place(node)
        if root is None or declared is None:
            self.refuse("memory that is not a named buffer", node)
        kind = _type_name(declared)
        element = None
        if kind not in _BYTE_BUFFERS:
            held = _type_name(element_type_node(declared))
            element = helpers.component_of(held)
            if element is None:
                self.refuse(f"memory with elements of '{held or declared}'", node)
        name = _BUFFER + root.name + path
        key = root.name + _word(path.replace("[0]", ""))
        own = {
            variable.name: variable.var_type
            for variable in getattr(self.stage, "local_variables", None) or []
            if getattr(variable, "name", None) is not None
        }
        found = self.scope.lookup(root.name)
        if found is not None and own.get(root.name) is found:
            return Memory(f"{self.stage_name()}_{key}", name, None, True, element)
        if found is not None and self.globals.get(root.name) is found:
            return Memory(key, name, None, False, element)
        if element is not None:
            self.refuse(
                f"'{root.name}{path}', a parameter that is not a byte address buffer",
                node,
            )
        return Memory(kind, "memory", kind)

    def loaded(self, vector, arguments, node):
        """The vector in the memory ``arguments[0]``, from the byte ``arguments[1]`` on."""
        memory = self.memory(arguments[0])
        read = self.reader(memory, vector.component)
        _, size = helpers.COMPONENTS[vector.component]
        value = f"{read}({memory.argument()}o + i * {size}u)"
        made = self.helper(
            f"load_{memory.key}_{vector.element}_{vector.count}",
            _loader,
            vector,
            memory,
            f"{vector.element}({value})",
            own=memory.own,
        )
        return self.typed(
            call(made, [*self.passed(memory, arguments[0]), _offset(arguments[1:])]),
            vector,
        )

    def load(self, name, explicit, arguments, node):
        element = None
        if len(explicit) > 1:
            element = explicit[1]
        elif arguments:
            element = _type_name(element_type_node(self.type_of(arguments[0])))
        if not explicit or not element:
            self.refuse(f"'{name}' without a length and an element type", node)
        vector = self.vector_of(element, self.spelled_count(explicit[0]))
        if self.target == "slang" and name == "coopVecLoadCoherent":
            # Scalar loads lose the memory scope and the visibility of this read.
            node.slang_coherent_vector = vector
            return self.typed(node, vector)
        return self.loaded(vector, arguments, node)

    def store(self, vector, owner, arguments, node):
        memory = self.memory(arguments[0])
        _, size = helpers.COMPONENTS[vector.component]
        write = self.writer(memory, vector.component)
        value = "v.values[i]"
        if size < 8:
            value = f"{'float' if vector.is_float else 'uint'}({value})"
        made = self.helper(
            f"store_{memory.key}_{vector.element}_{vector.count}",
            _storer,
            vector,
            memory,
            f"{write}({memory.argument()}o + i * {size}u, {value});",
            own=memory.own,
        )
        return call(
            made, [*self.passed(memory, arguments[0]), _offset(arguments[1:]), owner]
        )

    @staticmethod
    def passed(memory, node):
        return [node] if memory.declared else []

    def reader(self, memory, component):
        return self.helper(
            f"read_{memory.key}_{component}",
            helpers.read_component,
            memory,
            component,
            own=memory.own,
        )

    def writer(self, memory, component):
        return self.helper(
            f"write_{memory.key}_{component}",
            helpers.write_component,
            memory,
            component,
            own=memory.own,
        )

    # Products

    def constant(self, node, names, what):
        """Which of the enumeration members ``names`` the constant argument ``node`` is."""
        name = getattr(node, "member", None) or _type_name(node).rpartition("::")[2]
        if name not in names:
            self.refuse(f"{what} '{name or 'that is no constant'}'", node)
        return name

    def by_column(self, node):
        return _LAYOUTS[self.constant(node, _LAYOUTS, "the matrix layout")]

    def truth(self, node):
        value = getattr(node, "value", None)
        text = str(value).lower()
        if not isinstance(node, A.LiteralNode) or text not in ("true", "false"):
            self.refuse("a transposition that is no literal", node)
        return text == "true"

    def product(self, name, explicit, arguments, node):
        has_bias, packed = _PRODUCTS[name]
        expected = 8 + 3 * has_bias + packed
        if len(arguments) != expected or len(explicit) < 2:
            self.refuse(f"'{name}' with {len(arguments)} arguments", node)
        vector = self.kind(arguments[0])
        if vector is None:
            self.refuse(f"the input of '{name}' is no vector", node)
        result = self.vector_of(explicit[0], self.spelled_count(explicit[1]))
        interpretation = getattr(arguments[1], "member", None) or ""
        packing = 4 if interpretation.endswith("8Packed") else 1
        component = interpretation[: -len("Packed")] if packing > 1 else interpretation
        if component not in helpers.COMPONENTS:
            self.refuse(f"an input read as '{component}'", node)
        rest = arguments[2:]
        columns = self.count(rest.pop(0)) if packed else vector.count * packing
        if columns is None or columns > vector.count * packing:
            self.refuse(f"'{name}' of more columns than the input has values", node)
        matrix, offset, matrix_type = rest[:3]
        layout, transposed, stride = rest[-3:]
        memory = self.memory(matrix)
        kind = "the component type"
        matrix_type = self.constant(matrix_type, helpers.COMPONENTS, kind)
        plan = Product(
            result=result,
            input=vector,
            input_component=component,
            packing=packing,
            columns=columns,
            matrix=memory,
            matrix_component=matrix_type,
            read=self.reader(memory, matrix_type),
            by_column=self.by_column(layout) != self.truth(transposed),
        )
        passed = [arguments[0], *self.passed(memory, matrix), _offset([offset])]
        parts = [result.struct, vector.struct, interpretation, columns, memory.key]
        parts += [matrix_type, "columns" if plan.by_column else "rows"]
        if has_bias:
            plan.bias = self.memory(rest[3])
            plan.bias_component = self.constant(rest[5], helpers.COMPONENTS, kind)
            plan.read_bias = self.reader(plan.bias, plan.bias_component)
            if plan.bias.declared:
                plan.bias = Memory(plan.bias.key, "biases", plan.bias.declared)
            passed += [*self.passed(plan.bias, rest[3]), _offset([rest[4]])]
            parts += [plan.bias.key, plan.bias_component]
        made = self.numbered(
            "product",
            tuple(parts),
            helpers.product,
            plan,
            own=memory.own or (has_bias and plan.bias.own),
        )
        return self.typed(call(made, [*passed, _offset([stride])]), result)

    def numbered(self, name, key, source, *arguments, own=False):
        """The function for ``key``, which has too many parts for a name."""
        number = self.copies.setdefault((name, key), len(self.copies))
        return self.helper(f"{name}_{number}", source, *arguments, own=own)

    def adder(self, memory, component, node):
        if helpers.COMPONENTS[component][1] == 8:
            self.refuse(f"an atomic addition to '{component}' memory", node)
        if not memory.is_words:
            self.refuse(
                "an atomic addition to memory that has no 32-bit integers", node
            )
        return self.helper(
            f"add_{memory.key}_{component}",
            helpers.add_component,
            memory,
            component,
            own=memory.own,
        )

    def outer_product(self, arguments, node):
        if len(arguments) != 7:
            self.refuse(f"an outer product with {len(arguments)} arguments", node)
        left, right, matrix, offset, stride, layout, component = arguments
        memory = self.memory(matrix)
        component = self.constant(component, helpers.COMPONENTS, "the component type")
        add = self.adder(memory, component, node)
        vectors = self.kind(left), self.kind(right)
        if None in vectors:
            self.refuse("an outer product of something else than vectors", node)
        by_column = self.by_column(layout)
        key = (*(vector.struct for vector in vectors), memory.key, component, by_column)
        made = self.numbered(
            "outer_product",
            key,
            _outer,
            vectors,
            memory,
            component,
            add,
            by_column,
            own=memory.own,
        )
        passed = [left, right, *self.passed(memory, matrix)]
        return call(made, [*passed, _offset([offset]), _offset([stride])])

    def sum_into(self, arguments, node):
        vector = self.kind(arguments[0])
        if vector is None or len(arguments) not in (2, 3):
            self.refuse("a sum of something else than a vector", node)
        memory = self.memory(arguments[1])
        add = self.adder(memory, vector.component, node)
        _, size = helpers.COMPONENTS[vector.component]
        value = f"{'float' if vector.is_float else 'uint'}(v.values[i])"
        step = f"{add}({memory.argument()}o + i * {size}u, {value});"
        name = f"sum_{memory.key}_{vector.element}_{vector.count}"
        made = self.helper(name, _storer, vector, memory, step, own=memory.own)
        offset = _offset(arguments[2:])
        return call(made, [*self.passed(memory, arguments[1]), offset, arguments[0]])

    # Generic functions

    def generic_call(self, name, explicit, arguments, node):
        """Call a copy of the generic function ``name`` for the vectors that ``arguments`` are."""
        found = [
            function
            for function in self.functions[name]
            if len(function.parameters or []) == len(arguments)
        ]
        if len(found) != 1:
            return node
        function = found[0]
        if not function.generic_params or not _names_vectors(function):
            for index, parameter in enumerate(function.parameters or []):
                vector = self.vector(parameter.param_type)
                if vector is not None and not function.generic_params:
                    set_child(
                        node,
                        "arguments",
                        index,
                        self.converted(arguments[index], vector),
                    )
            return node
        names = [_type_name(p) or str(p) for p in function.generic_params]
        bound = {
            parameter: _bound(argument) for parameter, argument in zip(names, explicit)
        }
        for parameter, argument in zip(function.parameters, arguments):
            self.bind(parameter.param_type, argument, names, bound)
        missing = [parameter for parameter in names if parameter not in bound]
        if missing:
            self.refuse(f"'{name}' is called without a value for {missing}", node)
        key = tuple(bound[parameter].spelling for parameter in names)
        copy = self.copies.get((name, key))
        if copy is None:
            copy = instantiate(function, f"{name}_{'_'.join(map(_word, key))}", bound)
            for parameter, value in bound.items():
                if isinstance(value.node, A.LiteralNode):
                    replace_identifier(copy.body, parameter, value.node)
            self.copies[name, key] = copy
            self.functions.setdefault(copy.name, []).append(copy)
            stages = [None, *program_stages(self.program)]
            for stage in stages:
                functions = (
                    self.program.functions
                    if stage is None
                    else stage.local_functions or []
                )
                if any(other is function for other in functions):
                    functions.append(copy)
                    self.function(copy, stage)
        return self.result(call(copy.name, arguments), copy)

    def result(self, node, function):
        self.types[id(node)] = function.return_type
        self.kept.append(node)
        return node

    def bind(self, declared, argument, names, bound):
        """Bind the generic parameters that ``declared`` names to what ``argument`` has in their place."""
        name = _type_name(declared)
        if name == _TYPE:
            vector = self.kind(argument)
            if vector is None:
                return
            parts = (vector.element, str(vector.count))
            for item, value in zip(declared.generic_args, parts):
                if _type_name(item) in names:
                    bound.setdefault(_type_name(item), _bound(value))
        elif name in names and name not in bound:
            value = _binding_from_value(self.scope.infer(argument))
            if value is not None:
                bound[name] = value


def clone_typed(lowering, node):
    """A copy of ``node`` whose parts have the types they were given."""
    copy = clone(node)
    for old, new in zip([node, *node.walk()], [copy, *copy.walk()]):
        if id(old) in lowering.types:
            lowering.types[id(new)] = lowering.types[id(old)]
            lowering.kept.append(new)
    return copy


def _place(node):
    """The variable that ``node`` is a part of at a fixed place, and the text of the way to the part."""
    if isinstance(node, A.IdentifierNode):
        return node, ""
    if isinstance(node, A.MemberAccessNode):
        root, path = _place(node.object_expr)
        return root, f"{path}.{node.member}"
    if isinstance(node, A.ArrayAccessNode):
        index = literal_int(node.index_expr)
        if index is not None:
            root, path = _place(node.array_expr)
            return root, f"{path}[{index}]"
    return None, ""


def _bound(text):
    """The binding of a generic parameter to the type or the number ``text``."""
    number = literal_int(text)
    if number is not None:
        return _Binding(None, _number(number), str(number))
    return _Binding(None, A.PrimitiveType(text), text)


def _spelling(argument):
    if isinstance(argument, str):
        return argument
    number = literal_int(argument)
    return _type_name(argument) if number is None else str(number)


def _spelled(name):
    head, bracket, tail = str(name).partition("<")
    if not bracket or not tail.endswith(">"):
        return head, []
    return head.strip(), [part.strip() for part in tail[:-1].split(",")]


def _word(text):
    return "".join(letter if letter.isalnum() else "_" for letter in text)


def _number(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


def _zero(vector):
    return call(vector.element, [_number(0)])


def _offset(arguments):
    """The first of ``arguments`` as an unsigned number, or zero."""
    return call("uint", [arguments[0] if arguments else _number(0)])


def _with_element(value, letter):
    """``value`` with the parameter ``letter`` replaced by its element ``i``."""
    return _replace_word(value, letter, f"{letter}.values[i]")


def _with_buffers(text, taken):
    """``text`` with the names of its buffers; a parameter or variable with a name in ``taken`` gets another one."""
    for name in taken.intersection(re.findall(r"(?<!\.)\b\w+", text)):
        text = re.sub(rf"(?<![.\w]){name}\b", f"{name}_1", text)
    return re.sub(rf"\b{_BUFFER}(\w+)", r"\1", text)


def _with_type(value, element):
    return _replace_word(value, "T", element)


def _replace_word(text, word, new):
    return re.sub(rf"\b{word}\b", new, text)


def _reduction(name, vector, letters, types, start, step):
    element, result = types
    parameters = ", ".join(f"{vector.struct} {letter}" for letter in letters)
    return (
        f"{result} {name}({parameters}) {{ {element} r = {start}; "
        f"{helpers.loop(vector.count, f'r = {step};')} return {result}(r); }}"
    )


def _constructor(name, vector):
    count = range(vector.count)
    parameters = ", ".join(f"{vector.element} v{index}" for index in count)
    stores = " ".join(f"r.values[{index}] = v{index};" for index in count)
    return f"{vector.struct} {name}({parameters}) {{ {vector.struct} r; {stores} return r; }}"


def _loader(name, vector, memory, value):
    step = helpers.loop(vector.count, f"r.values[i] = {value};")
    return f"{vector.struct} {name}({memory.parameter()}uint o) {{ {vector.struct} r; {step} return r; }}"


def _storer(name, vector, memory, step):
    return f"void {name}({memory.parameter()}uint o, {vector.struct} v) {{ {helpers.loop(vector.count, step)} }}"


def _outer(name, vectors, memory, component, add, by_column):
    left, right = vectors
    kind, size = helpers.COMPONENTS[component]
    major, minor = ("j", "i") if by_column else ("i", "j")
    value = f"{left.sum_type}(a.values[i]) * {left.sum_type}(b.values[j])"
    if kind != "float":
        value = f"uint({value})"
    step = (
        f"{add}({memory.argument()}o + {major} * stride + {minor} * {size}u, {value});"
    )
    loops = helpers.loop(left.count, helpers.loop(right.count, step, "j"))
    return (
        f"void {name}({left.struct} a, {right.struct} b, {memory.parameter()}uint o, uint stride) "
        f"{{ {loops} }}"
    )


def lower_cooperative_vectors(program, target) -> bool:
    """Write the cooperative vectors of ``program`` as structures with an array; returns whether there were any."""
    if not _names_vectors(program):
        return False
    _Lowering(program, target).run()
    return True
