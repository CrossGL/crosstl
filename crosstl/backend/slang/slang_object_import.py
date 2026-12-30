"""Slang's structure members with code of their own, written as plain structures and functions.

CrossGL structures hold data and member functions. A Slang structure also gives its members default values and
declares constructors (``__init``), properties, subscripts, operators and generic parameters, and an ``extension``
adds more of them to it afterwards. :func:`import_objects` rewrites the syntax tree of a module that uses one of those
before it is written as CrossGL:

- ``P p = {7};`` lists every member, with the default value of each one the source leaves out, and ``S(9, 1)`` calls
  the function ``S_init`` made of the constructor. ``P p;`` stays without a value, as slangc leaves it, unless ``P``
  declares a constructor without parameters.
- ``s.half`` calls the property's getter and ``s.half = 7`` its setter; ``s[3]`` does so for a ``__subscript``.
- ``a + b`` calls the ``operator+`` that takes their types.
- A generic structure, and a generic function that works on one or calls the members of an interface, becomes one
  concrete copy for each set of arguments. ``Optional<T>`` and ``Tuple<T, U>`` are such structures.
- The methods of an ``extension`` join their structure. Those of a built-in type become functions that take it.
- ``Atomic<T>`` is its element, and its methods are the atomic functions.

What has no such form is refused by name.
"""

from __future__ import annotations

import copy
import re

from .slang_atomic_type_import import (
    ATOMIC_METHODS,
    atomic_call,
    atomic_element,
)
from .slang_byte_address_import import ByteAddressImport
from .slang_derivatives import DERIVATIVE_NAMES, Derivatives
from .slang_descriptor_handles import DescriptorHandles, uses_handles
from .slang_expression_types import ExpressionTypes
from .slang_function_values import FunctionValues
from .slang_generic_copies import GenericCopies, needs_values
from .slang_generic_interfaces import name_interface_copies
from .slang_inheritance import Inheritance, inherits
from .slang_interface_values import InterfaceValues, uses_interface_values
from .slang_member_types import member_aliases
from .slang_object_nodes import (
    SKIPPED_FIELDS,
    ObjectProblem,
    generic_parameters_of,
    is_static,
    map_texts,
    node_name,
    plain_function,
    reference,
    rename,
    texts,
)
from .slang_object_statements import StatementImport
from .slang_object_structures import StructureImport
from .slang_object_values import ValueImport
from .slang_pointers import pointee
from .slang_type_names import (
    array_element,
    array_length,
    split_generic,
    substitute,
    type_identifier,
    vector_parts,
)
from .slang_type_queries import TYPE_QUERIES, type_query
from .slang_value_lists import needs_member_values
from .SlangAst import (
    ArrayAccessNode,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    CallNode,
    CastNode,
    FunctionCallNode,
    FunctionNode,
    GenericConstraintNode,
    InitializerListNode,
    MemberAccessNode,
    MethodCallNode,
    ReturnNode,
    StructNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
    VectorConstructorNode,
)

__all__ = ["import_objects"]

_OPERATORS = {
    "+": "add",
    "-": "subtract",
    "*": "multiply",
    "/": "divide",
    "%": "remainder",
    "&": "and",
    "|": "or",
    "^": "xor",
    "<<": "shift_left",
    ">>": "shift_right",
    "==": "equal",
    "!=": "not_equal",
    "<": "less",
    ">": "greater",
    "<=": "less_equal",
    ">=": "greater_equal",
    "&&": "both",
    "||": "either",
}
_UNARY_OPERATORS = {"-": "negate", "+": "plus", "!": "not", "~": "invert"}
_SCALAR = re.compile(
    r"bool|half|float|double|int|uint|(?:u?int|float|bfloat)(?:8|16|32|64)_t|size_t|usize_t"
)


_POINTER = re.compile(r"\w>?\s*\*+$|\bPtr<")


def import_objects(ast, target=None) -> None:
    """Rewrite the structures of ``ast`` in place; leaves a module alone that uses none of the forms above."""
    name_interface_copies(ast)
    if _uses_objects(ast):
        _Importer(ast, target).run()


def _items(ast, kind, field):
    """The declarations of ``kind`` in ``ast.field`` and among its exports."""
    found = [item for item in getattr(ast, field, None) or [] if isinstance(item, kind)]
    exported = [getattr(item, "item", None) for item in getattr(ast, "exports", [])]
    return found + [item for item in exported if isinstance(item, kind)]


def _methods(structs):
    for struct in structs:
        yield from getattr(struct, "methods", None) or []
        yield from _methods(getattr(struct, "structs", None) or [])


def _uses_objects(ast) -> bool:
    structs = _items(ast, StructNode, "structs")
    if inherits(structs) or uses_handles(ast):
        return True
    for struct in structs:
        if getattr(struct, "buffer_kind", None):
            continue
        if getattr(struct, "generic_parameters", None):
            return True
        for method in getattr(struct, "methods", None) or []:
            if method.name == "__init" or not str(method.name).isidentifier():
                return True
            if getattr(method, "generic_parameters", None):
                return True
        if any(
            getattr(member, "is_property", False)
            or getattr(member, "value", None) is not None
            or is_static(member)
            for member in struct.members
        ):
            return True
    if getattr(ast, "extensions", None):
        return True
    if any(
        needs_values(ast, function)
        for function in _items(ast, FunctionNode, "functions")
    ):
        return True
    if any(
        str(function.name).startswith("operator")
        and not str(function.name).isidentifier()
        for function in _items(ast, FunctionNode, "functions")
    ):
        return True
    interfaces = getattr(ast, "interfaces", None) or []
    if interfaces and any(
        getattr(function, "generic_parameters", None)
        for function in _items(ast, FunctionNode, "functions")
    ):
        return True
    if any(
        not getattr(method, "is_declaration", False)
        for interface in interfaces
        for method in interface.methods
    ):
        return True
    wanted = re.compile(
        r"\bA(?:tomic|rray)<|\bOptional<|\bTuple<|^makeTuple$|^lambda$|^getCount$|\bI(?:Mutating)?Func<|^\w+DataLayout$|"
        rf"^(?:{'|'.join(TYPE_QUERIES)})(?:<|$)"
    )
    typed_access = re.compile(r"(?:Load|Store)(?:Aligned)?(?:<|$)")
    declarations = [
        ast.structs,
        ast.global_vars,
        ast.cbuffers,
        ast.functions,
        getattr(ast, "typedefs", None) or [],
        getattr(ast, "exports", None) or [],
    ]
    if uses_interface_values(ast, declarations) or needs_member_values(
        structs, declarations
    ):
        return True
    found = set(texts(declarations, set()))
    if any(_POINTER.search(text) or DERIVATIVE_NAMES.search(text) for text in found):
        return True
    if any(
        getattr(function, "generic_parameters", None)
        and (
            "each " in str(function.generic_parameters)
            or "static_assert" in set(texts(function.body, set()))
        )
        for function in _items(ast, FunctionNode, "functions")
    ):
        return True
    return any(wanted.search(text) for text in found) or (
        any("ByteAddressBuffer" in text for text in found)
        and any(typed_access.match(text) for text in found)
    )


class _Importer(
    DescriptorHandles,
    GenericCopies,
    ByteAddressImport,
    InterfaceValues,
    StructureImport,
    StatementImport,
    FunctionValues,
    Inheritance,
    Derivatives,
    ValueImport,
    ExpressionTypes,
):
    def __init__(self, ast, target=None):
        self.ast = ast
        self.target = target
        self.structs = {}
        self.generic_structs = {}
        self.instances = {}  # concrete name -> (generic name, arguments)
        self.tuple_structs = {}  # tuple arity -> generated generic struct name
        self.tuple_concats = {}  # tuple type pair -> function combining their members
        self.functions = {}
        self.generic_functions = {}
        self.interfaces = {
            item.name: item for item in getattr(ast, "interfaces", None) or []
        }
        self.enums = {item.name: item for item in getattr(ast, "enums", None) or []}
        self.aliases = {
            item.new_type if item.new_type != item.name else item.name: item
            for item in getattr(ast, "typedefs", None) or []
        }
        self.generic_aliases = {
            split_generic(name)[0]: item
            for name, item in self.aliases.items()
            if "<" in str(name)
        }
        self.operators = {}
        self.builtin_methods = {}
        self.written_structs = []
        self.written_functions = []
        self.pending = []
        self.scopes = [{}]
        self.receiver = None
        self.return_type = None
        self.lowered = set()
        self.before = None
        self.after = None
        self.temporaries = 0
        self.names = set()
        self.replaced_functions = set()
        self.kept_alive = []
        self.statics = []
        self.special_extensions = {}  # generic structure -> (arguments, extension)
        self.in_copy = False
        self.differentials = {}  # structure -> the type of its differential
        self.derived = {}  # (mode, function) -> the derivative
        self.unfilled = {}  # derivatives without a body yet
        self.derivatives_of = None
        self.derivative_sources = {}
        self.free_methods = {}
        self.lambdas = {}  # function -> the names of the values it captures

    # ------------------------------------------------------------ declarations

    def run(self):
        ast = self.ast
        self.has_handles = uses_handles(ast)
        structs = _items(ast, StructNode, "structs")
        self.names.update(
            text for text in texts([vars(ast)], set()) if text.isidentifier()
        )
        self.name_callable_parameters(
            [
                *_items(ast, FunctionNode, "functions"),
                *_methods([*structs, *(getattr(ast, "extensions", None) or [])]),
            ]
        )
        self.embed_bases(structs)
        for struct in structs:
            self.declare_struct(struct)
        self.merge_extensions()
        self.collect_functions()
        for name in self.called_with_interfaces():
            for function in self.generic_functions.get(name, []):
                # ``use<IShape>(circle)`` converts its arguments, which takes a function of concrete types.
                function.needs_copies = True
                self.replaced_functions.add(id(function))
        for functions in self.generic_functions.values():
            for function in functions:
                self.needs_copies(function)
        for variable in ast.global_vars:
            declared = (
                variable.left if isinstance(variable, AssignmentNode) else variable
            )
            self.declare(declared)
        for block in ast.cbuffers:
            for member in block.members:
                self.declare(member)
        original = list(ast.structs)
        for struct in original:
            if struct.name not in self.generic_structs:
                self.write_struct(struct)
        for struct in structs:
            if struct not in original and struct.name not in self.generic_structs:
                self.lower_members(struct)
                self.pending.append((self.lower_struct_methods, struct))
        for node in ast.cbuffers:
            self.lower_members(node)
        for alias in ast.typedefs:
            if alias in self.generic_aliases.values():
                continue
            alias.original_type = self.lower_type(alias.original_type)
            if hasattr(alias, "target_type"):
                alias.target_type = self.lower_type(alias.target_type)
        ast.global_vars[:] = [self.lower_global(item) for item in ast.global_vars]
        for function in [
            item
            for items in self.functions.values()
            for item in items
            if not getattr(item, "is_declaration", False)
        ]:
            self.pending.append((self.lower_function, function))
        while self.pending or self.unfilled:
            if not self.pending:
                self.fill_derivatives()
                continue
            work, argument = self.pending.pop(0)
            work(argument)
        self.drop_detached([*self.written_functions, *ast.functions])
        for struct in ast.structs:
            self.drop_detached(getattr(struct, "methods", None) or [])
        self.refuse_interface_resources()
        if self.is_library():
            # Nothing here calls the generic declarations, so another module may: they stay as they are.
            used = {name for name, _ in self.instances.values()}
            self.written_structs += [
                struct
                for name, struct in self.generic_structs.items()
                if name not in used and struct in ast.structs
            ]
            self.replaced_functions = {
                id(function)
                for functions in self.generic_functions.values()
                for function in functions
                if getattr(function, "copies", None)
            }
        else:
            ast.typedefs[:] = [
                item
                for item in ast.typedefs
                if item not in self.generic_aliases.values()
            ]
        ast.structs[:] = self.written_structs
        ast.global_vars[:] = [*self.statics, *ast.global_vars]
        kept = [
            function
            for function in ast.functions
            if id(function) not in self.replaced_functions
        ]
        ast.functions[:] = [*self.written_functions, *kept]
        for struct in ast.structs:
            self.strip_struct(struct)
        self.finish_types(ast)

    def is_library(self):
        """Whether the module has no entry point."""
        return not any(
            getattr(function, "qualifier", None)
            or any(
                str(attribute.get("name", "")).lower() in ("shader", "numthreads")
                for attribute in getattr(function, "attributes", None) or []
                if isinstance(attribute, dict)
            )
            for function in _items(self.ast, FunctionNode, "functions")
        )

    def declare_struct(self, struct):
        for nested in getattr(struct, "structs", None) or []:
            self.declare_struct(nested)
        if getattr(struct, "is_forward_declaration", False):
            return
        table = (
            self.generic_structs
            if getattr(struct, "generic_parameters", None)
            else self.structs
        )
        table[struct.name] = struct
        self.add_interface_methods(struct)

    def add_interface_methods(self, struct):
        """Copy the interface methods with a body that ``struct`` does not declare itself."""
        own = {method.name for method in getattr(struct, "methods", None) or []}
        own |= getattr(struct, "inherited_methods", set())
        waiting = list(getattr(struct, "conformances", None) or [])
        seen = set()
        while waiting:
            name, arguments = split_generic(waiting.pop())
            interface = self.interfaces.get(name)
            if interface is None or name in seen:
                continue
            seen.add(name)
            waiting.extend(getattr(interface, "conformances", None) or [])
            parameters = [item.name for item in generic_parameters_of(interface)]
            if len(parameters) != len(arguments or []):
                continue
            for method in interface.methods:
                if getattr(method, "is_declaration", False) or method.name in own:
                    continue
                own.add(method.name)
                named = {
                    "This": struct.name,
                    **member_aliases(struct),
                    **dict(zip(parameters, arguments or [])),
                }
                struct.methods.append(self.substituted(method, named))

    def merge_extensions(self):
        kept = []
        for extension in getattr(self.ast, "extensions", None) or []:
            base, arguments = split_generic(extension.extended_type)
            struct = self.structs.get(base) if arguments is None else None
            if struct is None and arguments is not None:
                generic = self.generic_structs.get(base)
                own = [item.name for item in generic_parameters_of(extension)]
                if generic is not None and own == arguments:
                    names = [item.name for item in generic_parameters_of(generic)]
                    bounds = [
                        GenericConstraintNode(item.name, bound)
                        for item in generic_parameters_of(extension)
                        for bound in item.bounds
                    ]
                    extension.generic_constraints = [
                        *(getattr(extension, "generic_constraints", None) or []),
                        *bounds,
                    ]
                    extension = self.substituted(extension, dict(zip(own, names)))
                    struct = generic
                    for method in extension.methods or []:
                        # Which copies of the structure have the method (``instance``).
                        method.requirements = copy.deepcopy(
                            extension.generic_constraints
                        )
            if (
                struct is None
                and arguments is not None
                and base in self.generic_structs
                and not own
            ):
                # ``extension Pair<int, 2>`` belongs to the copies with these arguments alone.
                self.special_extensions.setdefault(base, []).append(
                    ([self.resolved(item) for item in arguments], extension)
                )
                continue
            if struct is not None:
                struct.methods.extend(extension.methods or [])
                struct.members.extend(getattr(extension, "members", None) or [])
                struct.members.extend(getattr(extension, "properties", None) or [])
                struct.conformances = [
                    *(getattr(struct, "conformances", None) or []),
                    *(extension.conformances or []),
                ]
                self.add_interface_methods(struct)
                continue
            if (
                _SCALAR.fullmatch(extension.extended_type)
                or vector_parts(extension.extended_type)
                or base in self.enums
            ) and not getattr(extension, "generic_parameters", None):
                self.declare_builtin_methods(extension)
                continue
            kept.append(extension)
        if getattr(self.ast, "extensions", None):
            self.ast.extensions[:] = kept

    def declare_builtin_methods(self, extension):
        """Functions that take the value, for the methods an extension gives a built-in type."""
        owner = extension.extended_type = "".join(
            vector_parts(extension.extended_type) or [extension.extended_type]
        )
        if getattr(extension, "properties", None):
            raise ObjectProblem(f"a property of the built-in type '{owner}'")
        for method in extension.methods or []:
            if getattr(method, "is_declaration", False):
                continue
            if not str(method.name).isidentifier() or method.name == "__init":
                raise ObjectProblem(f"'{method.name}' in an extension of '{owner}'")
            free = copy.deepcopy(method)
            free.name = self.unique(f"{type_identifier(owner, [])}_{method.name}")
            if not is_static(method):
                mutating = any(
                    str(item.get("name", "")).lower() == "mutating"
                    for item in method.attributes or []
                )
                receiver = VariableNode(
                    owner, "receiver_", qualifiers=["inout"] if mutating else []
                )
                free.params = [receiver, *free.params]
                rename(free.body, "this", "receiver_")
            free.qualifiers = [item for item in free.qualifiers if item != "static"]
            free.attributes = []
            self.builtin_methods[owner, method.name] = free
            self.functions.setdefault(free.name, []).append(free)
            self.written_functions.append(free)

    def collect_functions(self):
        for function in _items(self.ast, FunctionNode, "functions"):
            name = str(function.name)
            symbol = name[len("operator") :].strip()
            if name.startswith("operator") and symbol and not symbol[0].isalnum():
                if symbol[0] != "_":
                    self.declare_operator(function, symbol)
            if getattr(function, "generic_parameters", None):
                self.generic_functions.setdefault(function.name, []).append(function)
            else:
                self.functions.setdefault(function.name, []).append(function)

    def declare_operator(self, function, symbol):
        table = _UNARY_OPERATORS if len(function.params) == 1 else _OPERATORS
        if symbol not in table:
            raise ObjectProblem(f"operator '{symbol}' with a definition of its own")
        key = symbol, len(function.params)
        function.name = self.operators.get(key) or self.unique(
            f"operator_{table[symbol]}"
        )
        self.operators[key] = function.name

    def unique(self, name):
        candidate, count = name, 1
        while candidate in self.names:
            count += 1
            candidate = f"{name}_{count}"
        self.names.add(candidate)
        return candidate

    # ------------------------------------------------------------ expressions

    def expression(self, node, expected=None):
        """``node`` rewritten, converted to the ``expected`` type where Slang converts it by itself."""
        return self.coerced(self.rewritten(node, expected), expected)

    def rewritten(self, node, expected=None):
        if isinstance(node, list):
            return [self.expression(item) for item in node]
        if not isinstance(node, ASTNode) or id(node) in self.lowered:
            return node
        if getattr(node, "is_finished", False):
            return node
        if self.has_handles:
            node = self.open_operands(node)
        if isinstance(node, (CallNode, FunctionCallNode, MethodCallNode)):
            made = self.derivative_call(node, expected)
            if made is not None:
                return self.made(made) if isinstance(made, ASTNode) else made
        handler = {
            ArrayAccessNode: self.read_path,
            AssignmentNode: self.nested_assignment,
            BinaryOpNode: self.binary,
            CastNode: self.cast,
            FunctionCallNode: self.call,
            InitializerListNode: self.listed,
            MemberAccessNode: self.read_path,
            MethodCallNode: self.method_call,
            TernaryOpNode: self.choice,
            UnaryOpNode: self.unary,
            VariableNode: self.name,
            VectorConstructorNode: self.vector,
        }.get(type(node))
        if handler is None:
            made = self.children(node)
        elif handler in (self.listed, self.call, self.choice, self.cast):
            made = handler(node, expected)
        else:
            made = handler(node)
        if isinstance(made, ASTNode):
            # A copy put in two places is walked once in each.
            self.made(made)
        return made

    def made(self, node):
        """Mark a node written here as finished, so that a later walk leaves it alone."""
        self.lowered.add(id(node))
        self.kept_alive.append(node)
        return node

    def children(self, node):
        for field, value in list(vars(node).items()):
            if field in SKIPPED_FIELDS:
                continue
            if isinstance(value, ASTNode):
                setattr(node, field, self.child(field, value))
            elif isinstance(value, list):
                if field in ("body", "statements", "if_body", "else_body"):
                    self.statements(value)
                elif value and field in ("default_case", "default"):
                    self.statements(value)
                else:
                    value[:] = [
                        self.expression(item) if isinstance(item, ASTNode) else item
                        for item in value
                    ]
            elif isinstance(value, str) and field in (
                "target_type",
                "type_name",
                "vector_type",
                "vtype",
            ):
                setattr(node, field, self.lower_type(value))
        return node

    def child(self, field, value):
        if field in ("body", "if_body", "else_body"):
            return self.block(value)
        return self.expression(value)

    def name(self, node):
        if node.vtype:
            # A parameter of a function expression.
            node.vtype = self.lower_type(node.vtype)
            self.declare(node)
            return node
        found = self.accessor(node)
        if found is not None:
            return self.read_accessor(*found)
        base = self.named_base(node.name)
        if base is not None:
            return self.read_path(MemberAccessNode(base, node.name))
        if "::" in node.name:
            head, _, rest = node.name.rpartition("::")
            static = self.static_name(self.struct_of(head), rest)
            node.name = static or f"{self.lower_type(head)}::{rest}"
        elif self.receiver is not None and not any(
            node.name in scope for scope in self.scopes[1:]
        ):
            node.name = self.static_name(self.receiver, node.name) or node.name
        return node

    def accessor(self, node):
        """``(object, accessor, indices)`` when ``node`` names a property or subscript of a structure."""
        if isinstance(node, VariableNode) and not node.vtype and self.receiver:
            if any(node.name in scope for scope in self.scopes[1:]):
                return None
            base = self.named_base(node.name)
            if base is not None:
                return self.accessor(MemberAccessNode(base, node.name))
            found = self.declare_accessors(self.receiver).get(node.name)
            return (reference("this"), found, []) if found else None
        if isinstance(node, MemberAccessNode):
            self.name_pair_member(node)
            self.through_base(node)
            kind = self.type_of(node.object)
            struct = self.struct_of(self.container_element(kind))
            if struct is None:
                return None
            found = self.declare_accessors(struct).get(node.member)
            owner = UnaryOpNode("*", node.object) if pointee(kind) else node.object
            return (owner, found, []) if found else None
        if isinstance(node, ArrayAccessNode):
            struct = self.struct_of(self.type_of(node.array))
            if struct is None:
                return None
            indices = getattr(node.index, "expressions", None) or [node.index]
            indices = [item for item in indices if item is not None]
            found = self.declare_accessors(struct).get(("[]", len(indices)))
            return (node.array, found, list(indices)) if found else None
        return None

    def read_path(self, node):
        found = self.accessor(node)
        if found is not None:
            return self.read_accessor(*found)
        if isinstance(node, MemberAccessNode):
            struct = self.type_name_of(node.object)
            owner = self.struct_of(struct or self.type_of(node.object))
            static = self.static_name(owner, node.member)
            if static:
                return reference(static)
            if struct:
                node.object = reference(struct)
                return node
            node.object = self.expression(node.object)
            return node
        node.array = self.expression(node.array)
        node.index = self.expression(node.index)
        return node

    def type_name_of(self, node):
        """The structure ``node`` names, for a static member such as ``Pair<int, float>.count``."""
        if not isinstance(node, VariableNode) or node.vtype:
            return None
        if self.lookup(node.name) is not None:
            return None
        return self.struct_of(node.name) and self.resolved(node.name)

    def nested_assignment(self, node):
        if atomic_element(self.type_of(node.left)) is not None:
            raise ObjectProblem("an atomic update whose value is used at once")
        made = self.assignment(node)
        if len(made) != 1 or not isinstance(made[0], AssignmentNode):
            raise ObjectProblem("a write through a property inside an expression")
        return made[0]

    def unary(self, node):
        if node.op.endswith(("INCREMENT", "DECREMENT")):
            element = atomic_element(self.type_of(node.operand))
            if element is not None:
                raise ObjectProblem("an atomic update whose value is used at once")
            if self.accessor(node.operand) is not None:
                raise ObjectProblem("a write through a property inside an expression")
        made = self.operator_call(node.op, [node.operand])
        if made is not None:
            return made
        node.operand = self.expression(node.operand)
        return node

    def binary(self, node):
        if node.op in ("is", "as"):
            made = self.held_type_test(node)
            if made is not None:
                return made
        if node.op == "is":
            tested = self.type_test(node)
            if tested is not None:
                return tested
            kind = self.type_of(node.left)
            wanted = self.resolved(node_name(node.right) or str(node.right))
            if kind is None or self.struct_of(kind) is None:
                raise ObjectProblem("'is' on a value whose type is not known")
            return "true" if kind == wanted else "false"
        for value, other in ((node.left, node.right), (node.right, node.left)):
            if self.is_none(value) and node.op in ("==", "!="):
                present = MemberAccessNode(self.expression(other), "hasValue")
                return present if node.op == "!=" else UnaryOpNode("!", present)
        made = self.operator_call(node.op, [node.left, node.right])
        if made is not None:
            return made
        node.left = self.expression(node.left)
        node.right = self.expression(node.right)
        return node

    def type_test(self, node):
        """``T is I`` once ``T`` is a type and ``I`` an interface of the module."""
        wanted = node_name(node.right) or str(node.right)
        name = node_name(node.left) or str(node.left)
        if self.lookup(name) is None:
            conforms = self.built_in_conforms(name, wanted)
            if conforms is not None:
                return "true" if conforms else "false"
        if (
            split_generic(wanted)[0] not in self.interfaces
            or self.lookup(name) is not None
        ):
            return None
        struct = self.struct_of(name)
        own = getattr(struct, "conformances", None) or []
        return "true" if self.conforms(own, split_generic(wanted)[0]) else "false"

    def operator_call(self, operator, operands):
        """A call of the module's operator for these operands, or ``None`` when the built-in one applies."""
        name = self.operators.get((operator, len(operands)))
        if name is None:
            return None
        types = [self.type_of(operand) for operand in operands]
        generic = self.generic_functions.get(name, [])
        for function in [*self.functions.get(name, []), *generic]:
            wanted = [self.generic_member_type(item) for item in function.params]
            if function in generic:
                values = self.call_values(function, None, types)
                if values is None or any(
                    substitute(item, values) != self.generic_spelling(kind, item)
                    for item, kind in zip(wanted, types)
                    if kind is not None
                ):
                    continue
                name = self.function_copy(function, values, None).name
                self.replaced_functions.add(id(function))
                break
            matches = [
                kind is not None and self.resolved(item) == kind
                for item, kind in zip(wanted, types)
            ]
            structured = [
                self.struct_of(item) is not None and not matched
                for item, matched in zip(wanted, matches)
            ]
            if any(matches) and not any(structured):
                if all(matches) or any(
                    self.struct_of(item) is not None for item in wanted
                ):
                    break
        else:
            return None
        return FunctionCallNode(name, [self.expression(item) for item in operands])

    def cast(self, node, expected=None):
        kind = self.resolved(node.target_type)
        node.target_type = self.lower_type(node.target_type)
        if str(node.expression) == "0" and self.needs_construction(kind):
            return self.default_value(kind)
        if self.struct_of(kind) is not None and str(node.expression) != "0":
            found = self.type_of(node.expression)
            if found is not None and self.struct_of(found) is None:
                return self.from_list(kind, [node.expression])
        node.expression = self.expression(node.expression)
        return node

    def choice(self, node, expected=None):
        node.condition = self.expression(node.condition)
        kind = expected
        if kind is None and self.is_none(node.true_expr):
            kind = self.type_of(node.false_expr)
        elif kind is None and self.is_none(node.false_expr):
            kind = self.type_of(node.true_expr)
        kind = kind if self.is_optional(kind) or self.is_interface_value(kind) else None
        node.true_expr = self.expression(node.true_expr, kind)
        node.false_expr = self.expression(node.false_expr, kind)
        return node

    def vector(self, node):
        node.args = [self.expression(item) for item in node.args]
        return node

    def listed(self, node, expected=None):
        if expected is None:
            node.elements = [self.expression(item) for item in node.elements]
            return node
        elements = list(node.elements)
        if (
            len(elements) == 1
            and self.struct_of(expected) is not None
            and self.type_of(elements[0]) == self.resolved(expected)
        ):
            # ``{ value }`` around a value of the structure itself is that value.
            return self.expression(elements[0])
        if (
            not self.needs_construction(expected)
            and not self.holds_objects(expected)
            and self.fills_in_order(expected, elements)
        ):
            element = array_element(expected)
            node.elements = [self.expression(item, element) for item in elements]
            return node
        return self.from_list(expected, elements)

    def holds_objects(self, kind):
        element = array_element(kind)
        if element is not None:
            return self.holds_objects(element)
        return (
            self.is_optional(kind)
            or self.base_member(self.struct_of(kind)) is not None
            or self.holds_interface(kind, None, set())
        )

    # ------------------------------------------------------------ calls

    def call(self, node, expected=None):
        if isinstance(node.name, ASTNode):
            node.name = self.expression(node.name)
            node.args = [self.expression(item) for item in node.args]
            return node
        name = str(node.name)
        known = type_query(self, node)
        if known is not None:
            return known
        if name == "concat":
            joined = self.tuple_concat_types(node)
            if joined is not None:
                return self.tuple_concat(node, *joined)
        if name == "makeTuple" and name not in self.functions:
            return self.tuple_value(node, expected)
        variable = self.lookup(name)
        function = self.pass_captured(node)
        if function is not None:
            node.args = self.arguments(node.args, function)
            return node
        if variable is not None:
            struct = self.struct_of(variable)
            if struct is not None and (
                self.has_method(struct, "operator()")
                or getattr(struct, "call_operator", None)
            ):
                return self.method_call(
                    MethodCallNode(reference(name), "operator()", node.args)
                )
        if "::" in name:
            head, _, method = name.rpartition("::")
            struct = self.struct_of(head)
            if struct is not None:
                return self.method_call(
                    MethodCallNode(reference(self.resolved(head)), method, node.args)
                )
        struct = self.struct_of(name) if variable is None else None
        if struct is not None:
            return self.construction(struct, node)
        base = self.named_base(name)
        if base is not None:
            return self.method_call(MethodCallNode(base, name, node.args))
        if self.receiver is not None and self.has_method(
            self.receiver, split_generic(name)[0]
        ):
            made = self.copy_call(name, node.args, self.receiver)
            node.name = made.name if made is not None else name
            node.args = self.arguments(node.args, self.find_method(self.receiver, node))
            return node
        if (
            name.startswith("createDynamicObject<")
            and "createDynamicObject" not in self.generic_functions
            and "createDynamicObject" not in self.functions
        ):
            return self.dynamic_object(node)
        if split_generic(name)[0] in self.generic_functions:
            made = self.copy_call(name, node.args)
            if made is not None:
                node.name = made.name
                node.args = self.arguments(node.args, made)
                return node
        if self.has_handles:
            handled = self.typed_handle_call(node)
            if handled is not None:
                return handled
        node.name = self.lower_generic_call(name)
        node.args = self.arguments(node.args, self.called(node))
        return node

    def lower_generic_call(self, name):
        base, arguments = split_generic(name)
        if arguments is None:
            return name
        return f"{base}<{', '.join(self.lower_type(item) for item in arguments)}>"

    def called(self, node):
        """The one function of the module a call can mean, or ``None``."""
        found = [
            function
            for function in self.functions.get(str(node.name), [])
            if len(function.params) >= len(node.args)
        ]
        return found[0] if len(found) == 1 else None

    def arguments(self, values, function):
        if function is None:
            return [self.expression(item) for item in values]
        written = []
        for value, parameter in zip(values, function.params):
            qualifiers = set(parameter.qualifiers or [])
            if qualifiers & {"out", "inout"} and self.accessor(value) is not None:
                raise ObjectProblem(
                    f"a property passed to the '{parameter.name}' parameter of '{function.name}', which writes it"
                )
            written.append(
                self.expression(value, self.resolved(self.member_type(parameter)))
            )
        return written

    def construction(self, struct, node):
        """``S(...)`` with the constructor or the default members it needs."""
        arguments = list(node.args)
        if self.original_constructors(struct) and not (
            len(arguments) == 1 and self.type_of(arguments[0]) == struct.name
        ):
            return self.initialized(struct.name, arguments)
        node.name = struct.name
        fields = self.fields(struct)
        if len(arguments) < len(fields) and (
            not arguments
            or self.type_of(arguments[0]) not in (None, struct.name)
            or self.needs_construction(struct.name)
            and self.type_of(arguments[0]) != struct.name
        ):
            return self.from_list(struct.name, arguments)
        node.args = [
            self.expression(item, self.member_type(member))
            for item, member in zip(arguments, fields)
        ]
        return node

    def tuple_concat(self, node, kinds, result):
        # Slang's core.meta.slang expands each tuple into the result. Pass the two tuple
        # values to a helper so an expression producing several members runs only once.
        if kinds not in self.tuple_concats:
            name = self.unique("crossgl_concat")
            params = [
                VariableNode(kind, side) for kind, side in zip(kinds, ("left", "right"))
            ]
            values = [
                MemberAccessNode(reference(param.name), member.name)
                for param in params
                for member in self.structs[param.vtype].members
            ]
            body = [ReturnNode(FunctionCallNode(result, values))]
            helper = plain_function(result, name, params, body)
            self.functions[name] = [helper]
            self.written_functions.append(helper)
            self.tuple_concats[kinds] = name
        return FunctionCallNode(
            self.tuple_concats[kinds],
            [self.expression(arg, kind) for arg, kind in zip(node.args, kinds)],
        )

    def tuple_value(self, node, expected):
        kind = self.resolved(expected) if expected else None
        if kind is None:
            kind = self.type_of(node)
        struct = self.struct_of(kind)
        if struct is None:
            raise ObjectProblem("a tuple whose types could not be found")
        return FunctionCallNode(
            struct.name,
            [
                self.expression(item, self.member_type(member))
                for item, member in zip(node.args, struct.members)
            ],
        )

    def has_method(self, struct, name):
        return any(
            method.name == name for method in getattr(struct, "methods", None) or []
        )

    def find_method(self, struct, node):
        name = node.method if isinstance(node, MethodCallNode) else node.name
        found = [
            method
            for method in struct.methods
            if method.name == name and len(method.params) >= len(node.args)
        ]
        return found[0] if len(found) == 1 else None

    def method_call(self, node):
        self.through_base(node)
        kind = self.type_of(node.object)
        access = self.byte_address_method(node)
        if access is not None:
            load = access[0] == "Load"
            return (self.typed_load if load else self.nested_store)(node, access[1])
        element = atomic_element(kind)
        method = str(node.method)
        if element is not None and method in ATOMIC_METHODS:
            return atomic_call(
                method, self.expression(node.object), node.args, element, self
            )
        if method == "getCount" and not node.args and kind:
            length = array_length(kind)
            if length:
                return length if length.isdigit() else reference(length)
        type_name = self.type_name_of(node.object)
        struct = self.struct_of(type_name or self.container_element(kind))
        if struct is not None:
            for path, base in self.bases(struct) if type_name else ():
                if not self.declares(struct, method) and self.declares(base, method):
                    struct, type_name = base, base.name
            if method == "operator()":
                self.rename_call_operators(struct)
                node.method = method = struct.call_operator
            made = self.copy_call(method, node.args, struct)
            if made is not None:
                node.method = made.name
            node.args = self.arguments(node.args, self.find_method(struct, node))
            if type_name:
                return FunctionCallNode(f"{type_name}::{node.method}", node.args)
            node.object = self.expression(node.object)
            if pointee(kind):
                node.object = UnaryOpNode("*", node.object)
            return node
        free = self.builtin_methods.get((kind or node_name(node.object), method))
        if free is not None:
            values = (
                node.args
                if len(free.params) == len(node.args)
                else [node.object, *node.args]
            )
            return FunctionCallNode(free.name, self.arguments(values, free))
        node.object = self.expression(node.object)
        node.args = [self.expression(item) for item in node.args]
        return node

    def rename_call_operators(self, struct):
        if getattr(struct, "call_operator", None):
            return
        struct.call_operator = self.unique("invoke")
        for method in struct.methods:
            if method.name == "operator()":
                method.name = struct.call_operator

    # ------------------------------------------------------------ the end

    def finish_types(self, ast):
        """Spell the element of each ``Atomic<T>`` left in a declaration."""

        def plain(text):
            while "Atomic<" in text:
                made = re.sub(r"\bAtomic<\s*([\w]+)\s*>", r"\1", text)
                if made == text:
                    break
                text = made
            return text

        self.store_handles(ast)
        map_texts(ast, plain, set())
        for struct in ast.structs:
            struct.members = [*struct.members]
