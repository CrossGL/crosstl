"""Calls of Mojo's standard library and of MAX's GPU library, and the rules that write them in CrossGL.

Mojo writes a library call in several ways, which the parser reads as different nodes::

    pop_count(x)                          # a function of std.bit
    warp.shuffle_up(x, 1)                 # a function of the module max.gpu.primitives.warp
    rotate_bits_left[shift=3](x)          # compile-time parameters in brackets
    Atomic.fetch_add[ordering=o](p, 1)    # a static method
    v.cast[DType.int32]()                 # a method of a value

:func:`library_call` reads each as one :class:`LibraryCall`, named ``pop_count``, ``warp.shuffle_up``,
``Atomic.fetch_add`` or ``.cast``. The rule modules (``mojo_bit_functions``, ``mojo_math_functions``,
``mojo_group_functions``, ``mojo_simd_methods``, ``mojo_atomics``) map such a name to a function that takes the
converter and the call and returns the call's CrossGL text and type. A rule that finds an operand it has no CrossGL
form for refuses the call by name; a rule returns ``None`` when the call is not the library's after all.

A function the program declares, and a method of a structure it declares, always wins over a library name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from crosstl.translator.refusals import MojoSyntaxError

from .math_constants import scalar_limit
from .mojo_atomics import atomic_statement
from .mojo_value_types import is_pure_value

__all__ = ["LibraryCall", "MojoLibraryCalls", "library_call"]

_PARAMETERIZED_NAME = re.compile(r"^(?P<name>[A-Za-z_][\w.]*)\[(?P<parameters>.*)\]$")
# Modules whose functions the rules name with their module, since their short names are Python-like builtins.
_QUALIFYING_MODULES = {"warp", "block", "Atomic"}


@dataclass(frozen=True)
class LibraryCall:
    """One library call: its rule name, the value a method is called on, its compile-time and its run-time arguments.

    ``parameters`` and ``arguments`` hold AST nodes, positional ones in a tuple and keyword ones in a dict.
    """

    name: str
    receiver: object
    parameters: tuple
    named_parameters: dict
    arguments: tuple
    named_arguments: dict

    @property
    def spelling(self) -> str:
        return self.name.lstrip(".")

    def argument(self, index, name):
        """The run-time argument at ``index`` or passed as ``name=``, else ``None``."""
        if index < len(self.arguments):
            return self.arguments[index]
        return self.named_arguments.get(name)

    def parameter(self, index, name):
        """The compile-time parameter at ``index`` or passed as ``name=``, else ``None``."""
        if index is not None and index < len(self.parameters):
            return self.parameters[index]
        return self.named_parameters.get(name)


def _bind_keyword(named, name, value):
    # Two bindings cannot be collapsed into one, particularly when an
    # expression in the earlier argument has side effects.
    if name in named:
        raise MojoSyntaxError(f"Repeated Mojo keyword argument '{name}'")
    named[name] = value


def _split_named(nodes):
    positional, named = [], {}
    for node in nodes:
        if type(node).__name__ == "AssignmentNode" and node.operator == "=":
            _bind_keyword(named, node.left.name, node.right)
        else:
            positional.append(node)
    return tuple(positional), named


def _dotted_name(node):
    """``a.b.c`` of a member access on a name, else ``None``."""
    parts = []
    while type(node).__name__ == "MemberAccessNode":
        parts.append(node.member)
        node = node.object
    if type(node).__name__ != "VariableNode" or not isinstance(node.name, str):
        return None
    return ".".join([node.name, *reversed(parts)])


def _text_parameters(text):
    """The parameters of a call the parser kept as type text, ``inf[dtype=DType.float32]``, as positional and named."""
    positional, named, depth, start = [], {}, 0, 0
    pieces = []
    for index, char in enumerate(text):
        depth += {"[": 1, "(": 1, "]": -1, ")": -1}.get(char, 0)
        if char == "," and depth == 0:
            pieces.append(text[start:index])
            start = index + 1
    pieces.append(text[start:])
    for piece in pieces:
        name, equals, value = piece.partition("=")
        if equals and name.strip().isidentifier():
            _bind_keyword(named, name.strip(), value.strip())
        elif piece.strip():
            positional.append(piece.strip())
    return tuple(positional), named


def library_call(converter, node) -> LibraryCall | None:
    """``node`` as a call the rules may know, or ``None`` when it calls something of the program's own."""
    kind = type(node).__name__
    parameters, named_parameters, receiver = (), {}, None
    if kind == "FunctionCallNode":
        name = node.name
        if not isinstance(name, str) or converter.is_user_defined_function(name):
            return None
    elif kind == "VectorConstructorNode":
        match = _PARAMETERIZED_NAME.match(str(node.type_name).strip())
        if match is None:
            return None
        name = match.group("name")
        if converter.is_user_defined_function(name):
            return None
        parameters, named_parameters = _text_parameters(match.group("parameters"))
    elif kind in {"CallNode", "MethodCallNode"}:
        if kind == "CallNode":
            callee = node.callee
            if type(callee).__name__ == "ArrayAccessNode":
                index = callee.index
                parameters, named_parameters = _split_named(
                    index.elements if type(index).__name__ == "TupleNode" else [index]
                )
                callee = callee.array
        else:
            callee = None
        name = _dotted_name(callee) if callee is not None else None
        method = node.method if callee is None else getattr(callee, "member", None)
        owner = node.object if callee is None else getattr(callee, "object", None)
        if callee is None:
            prefix = _dotted_name(owner)
            name = f"{prefix}.{method}" if prefix else None
        root = name.split(".")[0] if name else None
        if name is None or (method and converter.is_scoped_value_name(root)):
            if method is None:
                return None
            name, receiver = f".{method}", owner
        elif method is None and converter.is_user_defined_function(name):
            return None
    else:
        return None
    if receiver is None:
        name = converter.library_name(name)
    arguments, named_arguments = _split_named(node.args or [])
    return LibraryCall(
        name, receiver, parameters, named_parameters, arguments, named_arguments
    )


class _LeftAsWritten(Exception):
    """A library call without a CrossGL form in a program whose calls the importer copies."""


def declared_names(converter, statement, lines):
    """``(name, type)`` of the local that ``statement`` declares through the CrossGL ``lines``."""
    kind = type(statement).__name__
    if kind == "VariableDeclarationNode":
        name = statement.name
    elif kind == "AssignmentNode" and converter.is_implicit_assignment_declaration(
        statement
    ):
        name = statement.left.name
    else:
        return []
    for line in lines:
        words = line.split(" = ")[0].split()
        if len(words) == 2 and words[1] == converter.map_identifier_name(name):
            return [(name, words[0])]
    return [(name, None)]


class MojoLibraryCalls:
    """Writes library calls and library values through the rules in ``LIBRARY_RULES`` and ``LIBRARY_VALUES``."""

    LIBRARY_RULES: dict = {}
    LIBRARY_VALUES: dict = {}
    math_constants: dict = {}

    def reset_library_calls(self, ast):
        self._library_results = {}
        self.temporary_count = 0
        self.program_functions = {
            node.name: node
            for node in getattr(ast, "functions", None) or []
            if type(node).__name__ == "FunctionNode"
        }
        self.library_imports = {}
        self.library_functions = {}
        for node in getattr(ast, "includes", None) or []:
            module = getattr(node, "module_name", None) or getattr(node, "module", None)
            if not isinstance(module, str):
                continue
            if getattr(node, "items", None):
                for item in node.items:
                    imported, alias = self.split_import_item_alias(item)
                    if imported and imported != "*":
                        self.library_imports[alias or imported] = f"{module}.{imported}"
            elif getattr(node, "alias", None):
                self.library_imports[node.alias] = module

    def library_name(self, name):
        """The rule name of the dotted source ``name``: its last part, with its module's when that is a namespace."""
        root, _, rest = name.partition(".")
        path = f"{root}.{rest}" if rest else root
        if root in self.library_imports:
            path = self.library_imports[root] + path[len(root) :]
        parts = path.split(".")
        if len(parts) > 1 and parts[-2] in _QUALIFYING_MODULES:
            return ".".join(parts[-2:])
        return parts[-1]

    def library_call_value(self, node):
        """The CrossGL ``(text, type)`` of the library call ``node``, or ``None`` when no rule knows it.

        The result is kept, since a call's type is asked for before its text is written: a refused operand is then
        reported once.
        """
        key = id(node)
        if key not in self._library_results:
            call = library_call(self, node)
            rule = self.LIBRARY_RULES.get(call.name) if call else None
            try:
                self._library_results[key] = rule(self, call) if rule else None
            except _LeftAsWritten:
                self._library_results[key] = None
        return self._library_results[key]

    def library_call(self, node):
        """``node`` as a :class:`LibraryCall`, or ``None`` for another expression."""
        return library_call(self, node)

    def library_call_text(self, node):
        """The CrossGL text of the library call ``node``, or ``None`` when no rule knows it."""
        value = self.library_call_value(node)
        if value is None:
            return None
        text, kind = value
        if isinstance(kind, tuple):
            return self.refuse_import(
                f"the Mojo call '{library_call(self, node).spelling}(...)' returns a Tuple, and CrossGL has none: "
                "only one of its elements can be read",
                placeholder="0",
            )
        return text

    def library_tuple_element(self, node):
        """The CrossGL text of ``call[0]`` for a library call that returns a Tuple, else ``None``."""
        value = self.library_call_value(node.array)
        index = str(node.index)
        if (
            value is None
            or not isinstance(value[1], tuple)
            or not index.isdigit()
            or int(index) >= len(value[0])
        ):
            return None
        return value[0][int(index)]

    def library_statements(self, statement):
        """The CrossGL statements of ``statement`` when a library call in it is not one CrossGL expression.

        ``None`` means the importer writes it as any other statement. ``_ = call`` is the call alone.
        """
        try:
            lines = atomic_statement(self, statement)
        except _LeftAsWritten:
            return None
        if lines is not None:
            for name, kind in declared_names(self, statement, lines):
                self.add_scoped_value_name(name)
                self.remember_value_type(name, kind)
            return lines
        discarded = (
            type(statement).__name__ == "AssignmentNode"
            and statement.operator == "="
            and getattr(statement.left, "name", None) == "_"
        )
        text = self.library_call_text(statement.right if discarded else statement)
        if text is None:
            return None
        return [text] if text else []

    def library_function(self, stem, write):
        """The name of a CrossGL function the output declares; ``write(name)`` is its text on the first call."""
        if stem not in self.library_functions:
            name = stem
            while name in self.user_function_names:
                name += "_"
            self.library_functions[stem] = (name, write(name))
        return self.library_functions[stem][0]

    def with_library_functions(self, code):
        """``code`` with the functions that library calls need before its first declaration."""
        start = "shader main {\n"
        texts = "".join(text for _, text in self.library_functions.values())
        return code.replace(start, start + texts, 1)

    def temporary_name(self, stem):
        """A name for a value the importer keeps, which no name of the program has."""
        self.temporary_count += 1
        return f"mojo_{stem}_{self.temporary_count}"

    def compile_time_integer(self, node):
        """The value of an integer literal, or of a ``comptime`` name that holds one, else ``None``."""
        if type(node).__name__ == "UnaryOpNode" and node.op in {"-", "+"}:
            value = self.compile_time_integer(node.operand)
            return None if value is None else (-value if node.op == "-" else value)
        if isinstance(node, bool):
            return None
        if isinstance(node, int):
            return node
        if isinstance(node, str) and self.is_integer_literal(node):
            return int(node.replace("_", ""), 0)
        return None

    def compile_time_bool(self, node, default):
        """The value of a ``True`` or ``False`` literal, ``default`` without a node, else ``None``."""
        if node is None:
            return default
        return {"true": True, "false": False}.get(
            str(getattr(node, "name", node)).lower()
        )

    def compile_time_dtype(self, node):
        """The CrossGL scalar type a ``DType`` parameter names, else ``None``."""
        if type(node).__name__ == "TupleNode" or node is None:
            return None
        text = node if isinstance(node, str) else _dotted_name(node)
        return self.resolve_mojo_dtype_type(text) if text else None

    def is_warp_size(self, node):
        value = self.library_value(node) if node is not None else None
        return value is not None and value is self.LIBRARY_VALUES["WARP_SIZE"]

    def combining_operation(self, name):
        """``sum``, ``product``, ``max`` or ``min`` for a function that returns that of its two parameters."""
        function = self.program_functions.get(name)
        body = getattr(function, "body", None) or []
        if function is None or len(body) != 1 or len(function.params) != 2:
            return None
        value = getattr(body[0], "value", None)
        names = {parameter.name for parameter in function.params}
        if type(body[0]).__name__ != "ReturnNode" or value is None:
            return None
        if type(value).__name__ == "BinaryOpNode":
            operation = {"+": "sum", "*": "product"}.get(value.op)
            operands = [value.left, value.right]
        elif type(value).__name__ == "FunctionCallNode":
            operation = value.name if value.name in {"max", "min"} else None
            operands = value.args or []
            if self.is_user_defined_function(value.name):
                return None
        else:
            return None
        if {getattr(operand, "name", None) for operand in operands} != names:
            return None
        return operation if len(operands) == 2 else None

    def library_value(self, node):
        """The CrossGL ``(text, type)`` of a library value such as ``WARP_SIZE`` or ``warp.WARP_SIZE``, else ``None``."""
        limit = scalar_limit(self, node)
        if limit is not None:
            return limit
        name = _dotted_name(node)
        if name is None or self.is_scoped_value_name(name.split(".")[0]):
            return None
        if name in self.math_constants:
            return self.math_constants[name]
        return self.LIBRARY_VALUES.get(name.split(".")[-1])

    def refuse_library_call(self, call, reason):
        """Refuse ``call`` by its source name; the placeholder lets the import reach the program's other refusals.

        A program that is not made of pointer kernels may hold host code beside its kernels, which no target
        compiles, so a call without a CrossGL form stays as it is there.
        """
        if not self.pointer_kernel_program:
            raise _LeftAsWritten(call.spelling)
        return (
            self.refuse_import(
                f"the Mojo call '{call.spelling}(...)' has no CrossGL form in the importer: {reason}",
                placeholder="0",
            ),
            None,
        )

    def repeatable(self, *nodes) -> bool:
        """Whether every operand may be written more than once in the CrossGL form."""
        return all(is_pure_value(node) for node in nodes)
