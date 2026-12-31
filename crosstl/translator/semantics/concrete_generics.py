"""The concrete functions and structures of generic ones, for the targets that take no generic result or option.

:class:`ConcreteLowering` lowers a program as :class:`~.match_statements.Lowering` does and makes the generic parts of
it concrete on the way: a call of ``wrap<T>`` with a ``float`` calls a copy of the function in which ``T`` is
``float``, which is lowered in its turn, and ``Result<float, int>`` becomes the structure ``Result_float_int``. The
SPIR-V and Slang generators specialize generic functions and structures themselves, but not from the types this pass
finds: that of ``Result::Ok(x)`` in a function that returns ``Result<T, int>``. OpenCL C output has neither generics
nor a specializer, so there every generic program is lowered this way.
"""

from __future__ import annotations

import copy
import re

from .. import ast as A
from ..explicit_specializations import explicit_specializations
from .binding_constants import _ConstantTable, _Unresolved
from .declared_types import _nodes
from .hub_types import iter_functions
from .match_statements import Lowering, bind_type, spelling

__all__ = ["ConcreteLowering"]

_MAX_COPIES = 256
_SKIPPED = frozenset({"parent", "source_location", "annotations"})
_MATRIX_NAMES = {"double": "dmat", "f64": "dmat", "float": "mat", "f32": "mat"}
_VECTOR_NAMES = {"float": "vec", "int": "ivec", "uint": "uvec", "bool": "bvec"}


def _parsed_type(text):
    """The type node of a CrossGL type spelling, or ``None``."""
    from ..lexer import Lexer
    from ..parser import Parser

    try:
        return Parser(Lexer(f"{text} x;").tokens).parse_type()
    except Exception:
        return None  # not a type


def _arguments(name):
    """``(base, [type arguments])`` of a callee such as ``wrap<float, vec2>``."""
    base, separator, rest = name.partition("<")
    if not separator or not rest.endswith(">"):
        return name, []
    parsed = _parsed_type(f"_crosstl_probe<{rest}")
    return base, list(getattr(parsed, "generic_args", None) or [])


def _replace_types(node, rewrite, seen):
    """``node`` with each type in it passed through ``rewrite``."""
    if isinstance(node, list):
        node[:] = [_replace_types(item, rewrite, seen) for item in node]
        return node
    if isinstance(node, tuple):
        return tuple(_replace_types(item, rewrite, seen) for item in node)
    if isinstance(node, dict):
        for key, item in node.items():
            node[key] = _replace_types(item, rewrite, seen)
        return node
    if not isinstance(node, A.ASTNode) or id(node) in seen:
        return node
    replaced = rewrite(node)
    if replaced is not node:
        return replaced
    seen.add(id(node))
    for field, item in list(vars(node).items()):
        if field not in _SKIPPED and isinstance(item, (A.ASTNode, list, tuple, dict)):
            setattr(node, field, _replace_types(item, rewrite, seen))
    return node


def _same_types(spellings, types):
    """Whether the arguments of an ``@explicit_specialization`` are the types of a call."""
    return len(spellings) == len(types) and all(
        repr(_parsed_type(str(text))) == repr(_parsed_type(spelling(item)))
        for text, item in zip(spellings, types)
    )


def _callee_name(declared):
    """The name that constructs a value of the type ``declared``."""
    if isinstance(declared, A.VectorType):
        prefix = _VECTOR_NAMES.get(spelling(declared.element_type))
        if prefix is not None:
            return f"{prefix}{declared.size}"
    return spelling(declared)


class ConcreteLowering(Lowering):
    def __init__(self, *arguments):
        super().__init__(*arguments)
        self.copies = {}
        self.pending = []
        self.kept = set()
        self.constants = _ConstantTable(self.program)
        self.specialized = explicit_specializations(iter_functions(self.program))

    def run_program(self):
        functions = self.program.functions
        self.program.functions = [
            item
            for item in functions or []
            if not getattr(item, "generic_params", None)
        ]
        super().run_program()
        while self.pending:
            function = self.pending.pop(0)
            self.run(function)
            self.program.functions.append(function)
        for function in functions or []:
            if function.name in self.kept:
                # Its call names no type this pass can tell; the generator may.
                self.run(function)
                self.program.functions.append(function)
        self.name_structures()

    def value(self, expr, expected=None):
        result = super().value(expr, expected)
        if isinstance(result, A.FunctionCallNode):
            declared = self.constructed_structure(result, expected)
            if declared is not None:
                return A.ConstructorNode(declared, result.arguments)
        if isinstance(result, A.FunctionCallNode) and result is expr:
            name = str(getattr(result.function, "name", ""))
            base, given = _arguments(name)
            generic = [
                item
                for item in self.functions.get(base, ())
                if getattr(item, "generic_params", None)
            ]
            if generic and (given or not self.has_own_overload(base, result.arguments)):
                concrete = self.concrete_function(generic, given, result.arguments)
                if concrete is None:
                    self.kept.add(base)
                else:
                    result.function = result.name = A.IdentifierNode(concrete)
        return result

    def constructed_structure(self, call, expected):
        """The type that ``Box<vec2>(...)`` or ``Box(...)`` constructs, ``None`` when it is not a generic structure.

        A call without type arguments takes them from where the value goes, or from the values of the members.
        """
        base, given = _arguments(str(getattr(call.function, "name", "")))
        struct = self.structs.get(base)
        names = [item.name for item in getattr(struct, "generic_params", None) or []]
        if not names:
            return None
        if not given and getattr(expected, "name", None) == base:
            given = getattr(expected, "generic_args", None) or []
        bound = dict(zip(names, given))
        for member, argument in zip(struct.members or [], call.arguments):
            bind_type(member.member_type, self.type_of(argument), names, bound)
        types = [self.value_argument(bound.get(name)) for name in names]
        if any(item is None for item in types):
            return None
        return A.NamedType(base, types)

    def type_of(self, expr):
        """The type of ``expr``, also of an element of a ``ptr<T>``."""
        place = None
        if isinstance(expr, A.ArrayAccessNode):
            place = expr.array_expr
        elif isinstance(expr, A.UnaryOpNode) and expr.operator == "*":
            place = expr.operand
        declared = None if place is None else self.type_of(place)
        if getattr(declared, "name", None) == "ptr" and declared.generic_args:
            return declared.generic_args[0]
        return super().type_of(expr)

    def has_own_overload(self, name, arguments):
        """Whether a function that is not generic takes exactly the types of ``arguments``."""
        types = [self.type_of(argument) for argument in arguments]
        return any(
            len(function.parameters or []) == len(types)
            and all(
                given is not None and spelling(parameter.param_type) == spelling(given)
                for parameter, given in zip(function.parameters, types)
            )
            for function in self.functions.get(name, ())
            if not getattr(function, "generic_params", None)
        )

    def concrete_function(self, functions, given, arguments):
        """The name of the copy of the one of ``functions`` that a call takes, or ``None``."""
        functions = [
            item for item in functions if len(item.parameters or []) == len(arguments)
        ]
        if len(functions) != 1:
            return None
        function = functions[0]
        names = [item.name for item in function.generic_params]
        bound = dict(zip(names, given))
        for parameter, argument in zip(function.parameters, arguments):
            bind_type(parameter.param_type, self.type_of(argument), names, bound)
        types = [bound.get(name) for name in names]
        types = [self.value_argument(item) for item in types]
        if any(item is None or self.is_open(item) for item in types):
            return None
        bound = dict(zip(names, types))
        for special, primary, arguments in self.specialized:
            if primary == function.name and _same_types(arguments, types):
                return special.name
        key = (id(function), tuple(map(spelling, types)))
        if key not in self.copies:
            if len(self.copies) >= _MAX_COPIES:
                self.refuse(f"'{function.name}', which needs over {_MAX_COPIES} copies")
            name = self.unused_name("_".join([function.name, *key[1]]))
            self.copies[key] = name
            clone = self.concrete_copy(function, name, bound)
            self.functions[name] = [clone]
            self.pending.append(clone)
        return self.copies[key]

    def value_argument(self, argument):
        """The number a value argument such as ``N + 1`` is, ``None`` when it is not known, or the type given."""
        if isinstance(argument, A.LiteralNode):
            return argument
        name = str(getattr(argument, "name", ""))
        if isinstance(argument, A.NamedType) and not argument.generic_args:
            if name not in self.constants.entries:
                return argument
            argument = A.IdentifierNode(name)
        if not isinstance(argument, A.ExpressionNode):
            return argument
        return self.constant(argument)

    def constant(self, expression):
        try:
            value = self.constants.evaluate(expression)
        except _Unresolved:
            return None
        return A.LiteralNode(value, A.PrimitiveType("int"))

    def concrete_copy(self, node, name, bound):
        """:func:`_instance`, with the array sizes that its parameters decide as numbers."""
        sized = [
            index
            for index, item in enumerate(_array_types(node))
            if any(
                isinstance(part, A.IdentifierNode) and part.name in bound
                for part in _nodes(item.size)
            )
        ]
        clone = _instance(node, name, bound)
        arrays = _array_types(clone) if sized else []
        for index in sized:
            size = self.constant(arrays[index].size)
            if size is not None:
                arrays[index].size = size
        return clone

    def is_open(self, declared):
        """Whether ``declared`` names a type parameter of the function being lowered."""
        return declared.name in self.parameters if hasattr(declared, "name") else False

    def unused_name(self, spelled):
        name = re.sub(r"\W+", "_", spelled).strip("_")
        while name in self.functions or name in self.structs:
            name += "_"
        return name

    def zero(self, declared):
        """Zero in the form every target takes: ``0.0``, ``vec2(0.0)``, ``[0, 0]``, ``P(0, 0.0)``."""
        if isinstance(declared, A.MatrixType):
            prefix = _MATRIX_NAMES.get(spelling(declared.element_type))
            if prefix is not None:
                shape = f"{declared.cols}x{declared.rows}"
                return A.FunctionCallNode(
                    A.IdentifierNode(f"{prefix}{shape}"),
                    [self.zero(declared.element_type)],
                )
        if isinstance(declared, (A.VectorType, A.MatrixType)):
            return A.ConstructorNode(declared, [self.zero(declared.element_type)])
        if isinstance(declared, A.ArrayType):
            size = getattr(declared.size, "value", declared.size)
            if not isinstance(size, int):
                self.refuse(f"a variant that carries '{spelling(declared)}'")
            return A.ArrayLiteralNode(
                [self.zero(declared.element_type) for _index in range(size)]
            )
        name = str(getattr(declared, "name", ""))
        struct = self.structs.get(name)
        if struct is not None:
            return A.ConstructorNode(
                declared,
                [
                    self.zero(self.member_type(declared, member.name))
                    for member in struct.members
                ],
            )
        if name == "bool":
            return A.LiteralNode(False, A.PrimitiveType("bool"))
        if name in ("int", "uint") or name in self.plain:
            number = A.PrimitiveType("uint" if name == "uint" else "int")
            return A.LiteralNode(0, number)
        if name == "float":
            return A.LiteralNode(0.0, A.PrimitiveType("float"))
        parsed = _parsed_type(name)
        if isinstance(parsed, (A.VectorType, A.MatrixType)):
            return self.zero(parsed)
        return A.FunctionCallNode(
            A.IdentifierNode(name), [A.LiteralNode(0, A.PrimitiveType("int"))]
        )

    def name_structures(self):
        """Declare the structure of each instance of a generic one, and name it wherever the program does."""
        made, declared = {}, []

        def rewrite(node):
            if not isinstance(node, A.NamedType) or not node.generic_args:
                return node
            struct = self.structs.get(node.name)
            if struct is None or not getattr(struct, "generic_params", None):
                return node
            key = spelling(node)
            if key not in made:
                made[key] = self.unused_name(key)
                names = [item.name for item in struct.generic_params]
                instance = self.concrete_copy(
                    struct, made[key], dict(zip(names, node.generic_args))
                )
                self.structs[made[key]] = instance
                _replace_types(instance.members, rewrite, set())
                declared.append(instance)
            return A.NamedType(made[key])

        seen = set()
        owners = [self.program, *(self.program.stages or {}).values()]
        for owner in owners:
            for field in ("structs", "local_structs"):
                structs = getattr(owner, field, None)
                if structs:
                    structs[:] = [
                        item
                        for item in structs
                        if not getattr(item, "generic_params", None)
                        or not isinstance(item, A.StructNode)
                    ]
        _replace_types(self.program, rewrite, seen)
        self.program.structs = [*(self.program.structs or []), *declared]


def _array_types(node):
    """The array types with a computed size in ``node``, in a stable order."""
    return [
        item
        for item in _nodes(node)
        if isinstance(item, A.ArrayType) and isinstance(item.size, A.ASTNode)
    ]


def _instance(node, name, bound):
    """A copy of the generic ``node`` called ``name`` with the types ``bound`` in place of its parameters."""
    clone = copy.deepcopy(
        node,
        (
            {id(getattr(node, "parent", None)): node.parent}
            if getattr(node, "parent", None) is not None
            else {}
        ),
    )
    clone.name, clone.generic_params = name, []
    parameter = re.compile(rf"\b(?:{'|'.join(map(re.escape, bound))})\b")

    def rewrite(item):
        if isinstance(item, (A.NamedType, A.PrimitiveType, A.GenericType)):
            if item.name in bound and not getattr(item, "generic_args", None):
                return copy.deepcopy(bound[item.name])
        elif isinstance(item, A.IdentifierNode):
            argument = bound.get(item.name)
            if isinstance(argument, A.ExpressionNode):
                return copy.deepcopy(argument)
            if argument is not None:
                return A.IdentifierNode(_callee_name(argument))
            base, separator, rest = str(item.name).partition("<")
            if separator and rest.endswith(">"):
                # The explicit arguments of a call, as in ``scale<T, N + 1>(x)``.
                given = parameter.sub(lambda name: spelling(bound[name[0]]), rest)
                written = f"{base}<{given}"
                if base in ("vec2", "vec3", "vec4"):
                    # ``vec2<T>(a, b)`` constructs a ``uvec2``.
                    written = _callee_name(_parsed_type(written))
                return A.IdentifierNode(written)
        return item

    return _replace_types(clone, rewrite, set())
