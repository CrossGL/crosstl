"""Concrete copies of generic Slang structures and functions, one for each set of generic arguments."""

from __future__ import annotations

import copy
import itertools
import re

from .slang_function_values import callable_bounds
from .slang_generic_arguments import joined_type
from .slang_generic_interfaces import interface_spelling
from .slang_member_types import alias_target
from .slang_object_nodes import (
    GenericParameter,
    ObjectProblem,
    Substitution,
    generic_parameters_of,
    map_texts,
    nodes_below,
    texts,
)
from .slang_object_values import (
    OPTIONAL,
)
from .slang_packs import Packs, flat, pack_call_values, structure_values
from .slang_pointers import pointee, pointer_text
from .slang_type_names import (
    evaluated,
    literal_type,
    split_generic,
    strip_array,
    substitute,
    type_identifier,
    unify,
    vector_parts,
)
from .slang_type_queries import TYPE_QUERIES, mark_sizes_of_parameters
from .SlangAst import (
    AssignmentNode,
    BlockNode,
    StructNode,
    VariableNode,
)

__all__ = ["GenericCopies", "needs_values"]

_MAX_COPIES = 256


# ``Owner.Element``, ``Pair<int, float>.First`` or ``Owner::Element[4]``.
_MEMBER_TYPE = re.compile(r"(\w+(?:<.*>)?)\s*(?:\.|::)\s*(\w+)((?:\[[^\]]*\])*)")
_FLOATS = frozenset({"double", "float", "float16_t", "float32_t", "float64_t", "half"})
_SIGNED = frozenset({"int", "int8_t", "int16_t", "int32_t", "int64_t", "intptr_t"})
_UNSIGNED = frozenset({f"u{name}" for name in _SIGNED})
_INTEGERS = _SIGNED | _UNSIGNED
# The scalars that conform to each interface of Slang's core module; their vectors do as well.
_BUILTIN_INTERFACES = {
    "IArithmetic": _INTEGERS | _FLOATS,
    "IComparable": _INTEGERS | _FLOATS,
    "IFloat": _FLOATS,
    "IInteger": _INTEGERS,
    "ILogical": _INTEGERS | {"bool"},
    "__BuiltinArithmeticType": _INTEGERS | _FLOATS,
    "__BuiltinFloatingPointType": _FLOATS,
    "__BuiltinIntegerType": _INTEGERS,
    "__BuiltinLogicalType": _INTEGERS | {"bool"},
    "__BuiltinSignedArithmeticType": _SIGNED | _FLOATS,
}


def _one_component(name):
    """``vector<float, 1>`` for ``float``; other types stay."""
    return f"vector<{name}, 1>" if name in _INTEGERS | _FLOATS | {"bool"} else name


def split_member(text):
    head, _, member = text.replace("::", ".").rpartition(".")
    return head, member


def _sized_by_parameters(function):
    """Whether a value parameter is the length of a vector or matrix, as ``N`` in ``vector<T, N>``."""
    values = "|".join(
        item.name for item in generic_parameters_of(function) if item.is_value
    )
    if not values:
        return False
    sized = re.compile(rf"\b(?:vector|matrix)<[^;]*,\s*(?:{values})\b")
    written = [function.return_type, function.params, function.body]
    return any(sized.search(text) for text in texts(written, set()))


def _moves_bytes_of_parameters(function):
    """Whether a byte-address access has the type of a parameter, as ``Load<T>(i)`` and ``Store(i, v)`` may."""
    names = "|".join(
        item.name for item in generic_parameters_of(function) if not item.is_value
    )
    if not names:
        return False
    moved = re.compile(rf"(?:Load|Store)\w*<.*\b(?:{names})\b.*>|Store")
    return any(moved.fullmatch(text) for text in texts([function.body], set()))


def needs_values(ast, function):
    """Whether only a copy says what ``function`` means: CrossGL has no enumerations as generic values, no defaults of
    values, no vectors of a generic length, no byte-address accesses of a generic type and no built-in interfaces in a
    ``where`` clause or after ``is``.
    """
    if _sized_by_parameters(function) or _moves_bytes_of_parameters(function):
        return True
    if any(
        item.is_value and item.default is not None
        for item in generic_parameters_of(function)
    ):
        return True
    enums = {item.name for item in getattr(ast, "enums", None) or []}
    if generic_parameters_of(function) and any(
        getattr(node, "op", None) == "is" for node in nodes_below(function.body)
    ):
        return True
    return any(
        item.is_value and enums.intersection(item.bounds)
        for item in generic_parameters_of(function)
    ) or any(
        getattr(item, "relation", None) in (":", "optional")
        for item in getattr(function, "generic_constraints", None) or []
    )


class GenericCopies:
    """Methods of the importer in :mod:`.slang_object_import`."""

    # ------------------------------------------------------------ types

    def generic_values(self, node, arguments):
        """``{parameter: argument}`` with the defaults filled in, or ``None`` for a wrong count."""
        parameters = generic_parameters_of(node)
        if any(item.variadic for item in parameters):
            return structure_values(self, node, arguments)
        values = {}
        for index, parameter in enumerate(parameters):
            if index < len(arguments):
                values[parameter.name] = arguments[index]
            elif parameter.default is not None:
                values[parameter.name] = substitute(parameter.default, values)
            else:
                return None
            if parameter.is_value:
                values[parameter.name] = self.constant_value(values[parameter.name])
            elif evaluated(values[parameter.name], lambda name: None) is not None:
                raise ObjectProblem(
                    f"the value '{values[parameter.name]}' for the type parameter '{parameter.name}'"
                )
        return values if len(arguments) <= len(parameters) else None

    def constant_value(self, text):
        """A generic value argument as one literal or name, so that it can stand anywhere its parameter does."""
        text = str(text).strip()
        if split_member(text)[0] in self.enums:
            return "::".join(split_member(text))
        if literal_type(text) or text.isidentifier() or re.fullmatch(r"[\w:.]+", text):
            return text
        value = evaluated(text, self.constant)
        if value is None:
            raise ObjectProblem(f"the generic argument '{text}'")
        return str(value).lower()

    def lower_type(self, name):
        """``name`` with every generic structure of the module replaced by its concrete copy."""
        if not isinstance(name, str):
            return name
        element = pointee(name)
        if element is not None:
            return f"{self.lower_type(element)}*"
        member = _MEMBER_TYPE.fullmatch(name.strip())
        if member is not None:
            # ``T.Element`` once ``T`` is a structure of the module.
            struct = self.struct_of(member[1])
            target = alias_target(struct, member[2]) if struct is not None else None
            if target is None and member[2] == "Differential":
                target = self.differential(member[1])
            if target is not None:
                return self.lower_type(target + member[3])
        if "<" not in name:
            head = strip_array(name)
            if head in self.interfaces and head not in self.structs:
                self.declare_interface_value(head)
            if head in self.aliases:
                # An alias of a generic structure stands for the concrete copy, whose methods calls look up.
                made = self.resolved(head)
                if made in self.instances:
                    return made + name[len(head) :]
            return name
        text = name.strip()
        if text.endswith("]") and not text.endswith(">"):
            depth = 0
            for index, character in enumerate(text):
                depth += {"<": 1, ">": -1}.get(character, 0)
                if character == "[" and depth == 0:
                    return self.lower_type(text[:index]) + text[index:]
            return name
        base, arguments = split_generic(text)
        if arguments is None:
            return name
        arguments = [self.lower_type(argument) for argument in arguments]
        alias = self.generic_aliases.get(base)
        if alias is not None:
            parameters = [
                GenericParameter(item)
                for item in split_generic(
                    next(key for key, item in self.aliases.items() if item is alias)
                )[1]
            ]
            names = [item.name for item in parameters]
            if len(names) != len(arguments):
                raise ObjectProblem(f"'{name}' with these generic arguments")
            return self.lower_type(
                substitute(alias.original_type, dict(zip(names, arguments)))
            )
        if base == "Array" and len(arguments) == 2:
            element, size = arguments
            inner = strip_array(element)
            return f"{inner}[{size}]{element[len(inner) :]}"
        if base == "Tuple":
            base = self.declare_tuple(len(arguments))
        elif base == OPTIONAL and base not in self.generic_structs:
            self.declare_builtin_struct(
                OPTIONAL, "<T>", [("bool", "hasValue"), ("T", "value")]
            )
        self.declare_pairs(base)
        struct = self.generic_structs.get(base)
        if struct is None:
            return f"{base}<{', '.join(arguments)}>"
        return self.instance(struct, arguments)

    def declare_tuple(self, count):
        if count in self.tuple_structs:
            return self.tuple_structs[count]
        # A user can declare Tuple2<T, U> independently of Slang's Tuple<T, U>.
        generic = self.unique(f"Tuple{count}")
        names = [f"T{index}" for index in range(count)]
        self.declare_builtin_struct(
            generic,
            f"<{', '.join(names)}>",
            [(name, f"_{index}") for index, name in enumerate(names)],
        )
        self.tuple_structs[count] = generic
        return generic

    def declare_builtin_struct(self, name, parameters, members):
        if name in self.generic_structs or name in self.structs:
            return
        struct = StructNode(name, [VariableNode(kind, item) for kind, item in members])
        for field in ("methods", "typedefs", "enums", "structs", "conformances"):
            setattr(struct, field, [])
        struct.generic_parameters = parameters
        struct.generic_constraints = []
        struct.qualifiers = []
        struct.variable_declarations = []
        struct.is_forward_declaration = False
        self.generic_structs[name] = struct

    def instance(self, struct, arguments):
        """The name of the concrete copy of ``struct`` for ``arguments``, made when it does not exist yet."""
        values = self.generic_values(struct, arguments)
        if values is None:
            raise ObjectProblem(
                f"'{struct.name}<{', '.join(arguments)}>' with these generic arguments"
            )
        arguments = flat(values.values())
        for name, made in self.instances.items():
            if made == (struct.name, arguments):
                return name
        if len(self.instances) >= _MAX_COPIES:
            raise ObjectProblem(f"more than {_MAX_COPIES} copies of generic structures")
        name = self.unique(type_identifier(struct.name, arguments))
        self.instances[name] = (struct.name, arguments)
        made = self.substituted(struct, values)
        # The bare name in the body is the copy itself; ``Pair<T, U>`` finds it by its arguments.
        bare = re.compile(rf"(?<![\w:]){re.escape(struct.name)}(?![\w<])")
        map_texts(made, lambda text: bare.sub(name, text), set())
        made.name = name
        made.generic_parameters = None
        made.generic_parameters_from_prefix = False
        made.generic_constraints = []
        made.methods = [
            method for method in made.methods if self.copy_has_method(method)
        ]
        for wanted, extension in self.special_extensions.get(struct.name, []):
            if list(arguments) == wanted:
                made.methods.extend(copy.deepcopy(extension.methods or []))
                made.conformances = [
                    *(getattr(made, "conformances", None) or []),
                    *(extension.conformances or []),
                ]
                self.add_interface_methods(made)
        self.structs[name] = made
        self.write_struct(made)
        return name

    def copy_has_method(self, method):
        """Whether a copy of a structure has the method, which an extension may give to some types alone."""
        return all(
            self.satisfies(str(item.parameter), str(item.constraint_type))
            for item in getattr(method, "requirements", None) or []
        )

    def built_in_conforms(self, name, bound):
        """Whether the number type ``name`` conforms to ``bound``, or ``None`` when that is no interface of Slang's."""
        scalars = _BUILTIN_INTERFACES.get(split_generic(bound)[0])
        if scalars is None or bound in self.interfaces:
            return None
        name = self.resolved(name)
        parts = vector_parts(name)
        name = parts[0] if parts else name
        return name in scalars if name in _INTEGERS | _FLOATS | {"bool"} else None

    def satisfies(self, name, bound):
        """Whether the concrete type ``name`` conforms to ``bound``, an interface of the program or of Slang."""
        bound = split_generic(bound)[0]
        struct = self.struct_of(name)
        if struct is not None:
            return self.conforms(getattr(struct, "conformances", None) or [], bound)
        scalars = _BUILTIN_INTERFACES.get(bound)
        if scalars is None:
            raise ObjectProblem(f"the constraint '{name} : {bound}' of an extension")
        parts = vector_parts(name)
        return (parts[0] if parts else name) in scalars

    def substituted(self, node, values):
        """A copy of ``node`` with the generic parameters in ``values`` replaced."""
        made = copy.deepcopy(node)
        mark_sizes_of_parameters(made, values)
        packs = {
            name: value for name, value in values.items() if isinstance(value, tuple)
        }
        if packs:
            if isinstance(made, StructNode):
                Packs(packs).structure(made)
            else:
                Packs(packs).function(made)
            values = {
                name: value for name, value in values.items() if name not in packs
            }
        return Substitution(values).apply(made)

    def resolved(self, name):
        """``name`` without the aliases the module declares, and generic structures made concrete."""
        for _ in range(16):
            alias = self.aliases.get(name)
            if alias is None:
                break
            name = alias.original_type
        return self.lower_type(name)

    def struct_of(self, name):
        return self.structs.get(self.resolved(name)) if name else None

    # ------------------------------------------------------------ functions

    def needs_copies(self, function):
        """Whether calls of the generic ``function`` go to concrete copies made here."""
        if getattr(function, "needs_copies", None) is None:
            bounds = [
                split_generic(bound)[0]
                for parameter in generic_parameters_of(function)
                for bound in parameter.bounds
            ] + [
                split_generic(getattr(item, "constraint_type", ""))[0]
                for item in getattr(function, "generic_constraints", None) or []
            ]
            wanted = {
                *self.generic_structs,
                OPTIONAL,
                "Tuple",
                "sizeof",
                "dzero",
                "dadd",
                *TYPE_QUERIES,
            }
            if generic_parameters_of(function):
                # A generic argument decides the assertion.
                wanted.add("static_assert")
            function.needs_copies = (
                needs_values(self.ast, function)
                or any(
                    item.variadic or callable_bounds(item)
                    for item in generic_parameters_of(function)
                )
                or any(
                    name in self.interfaces or pointee(name)
                    for name in (
                        *bounds,
                        function.return_type,
                        *(str(item.vtype) for item in function.params),
                    )
                )
                or any(
                    word in wanted
                    for text in texts(
                        [function.return_type, function.params, function.body], set()
                    )
                    for word in re.findall(r"\w+", text)
                )
            )
            if function.needs_copies:
                self.replaced_functions.add(id(function))
        return function.needs_copies

    def copy_call(self, name, arguments, receiver=None):
        """``(function name, copy)`` for a call of the generic function ``name``, or ``None`` when it stays as is."""
        base, explicit = split_generic(name)
        candidates = (
            self.generic_functions.get(base, [])
            if receiver is None
            else [
                method
                for method in receiver.methods
                if method.name == base and getattr(method, "generic_parameters", None)
            ]
        )
        candidates = [
            item
            for item in candidates
            if not getattr(item, "is_declaration", False)
            and (receiver is not None or self.needs_copies(item))
        ]
        if not candidates:
            return None
        arguments[:] = self.passed_functions(arguments)
        types = [
            self.function_argument(argument) or self.type_of(argument)
            for argument in arguments
        ]
        tried = [types]
        if receiver is not None or len(self.generic_functions[base]) == len(candidates):
            # A ``float1`` is read as ``float``, so a parameter ``vector<T, N>`` may take a number as its last choice.
            tried.append([_one_component(actual) for actual in types])
        for types, function in itertools.product(tried, candidates):
            values = self.call_values(function, explicit, types)
            if values is not None:
                made = self.function_copy(function, values, receiver)
                if made.callables:
                    arguments[:] = self.captured_arguments(arguments)
                return made
        if receiver is None and base in self.functions:
            return None
        raise ObjectProblem(
            f"the call of the generic function '{base}', whose generic arguments could not be found"
        )

    def call_values(self, function, explicit, types):
        parameters = generic_parameters_of(function)
        if any(item.variadic for item in parameters):
            return pack_call_values(self, function, explicit, types)
        names = [item.name for item in parameters]
        found = dict(
            zip(names, (self.resolved(item) for item in explicit or []), strict=False)
        )
        required = [item for item in function.params if item.value is None]
        if not len(required) <= len(types) <= len(function.params):
            return None
        for parameter, actual in zip(function.params, types):
            if actual is None:
                continue
            wanted = self.generic_member_type(parameter)
            unify(
                pointer_text(wanted),
                self.generic_spelling(actual, wanted),
                names,
                found,
            )
        for name in names:
            joined = joined_type(
                actual
                for parameter, actual in zip(function.params, types)
                if actual is not None and str(parameter.vtype) == name
            )
            if joined is not None and name not in names[: len(explicit or [])]:
                found[name] = joined
        if not self.match_callables(parameters, names, found):
            return None
        for parameter in parameters:
            if parameter.name not in found and parameter.default is not None:
                found[parameter.name] = substitute(parameter.default, found)
        if any(name not in found for name in names):
            return None
        for parameter in parameters:
            if parameter.is_value:
                found[parameter.name] = self.constant_value(found[parameter.name])
        for parameter in parameters:
            struct = self.struct_of(found[parameter.name])
            if struct is None:
                continue
            conforms = {
                split_generic(item)[0]
                for item in getattr(struct, "conformances", None) or []
            }
            wanted = {split_generic(bound)[0] for bound in parameter.bounds}
            if not any(
                self.conforms(conforms, bound)
                for bound in wanted
                if bound in self.interfaces
            ) and wanted & set(self.interfaces):
                return None
        return {name: found[name] for name in names}

    def conforms(self, declared, bound):
        waiting, seen = list(declared), set()
        while waiting:
            spelled = waiting.pop()
            name = split_generic(spelled)[0]
            made = self.ast.interface_copies.get(interface_spelling(spelled))
            if bound in (name, made):
                return True
            if name in seen or name not in self.interfaces:
                continue
            seen.add(name)
            waiting.extend(getattr(self.interfaces[name], "conformances", None) or [])
        return False

    def generic_member_type(self, variable):
        return super().member_type(variable)

    def generic_spelling(self, name, pattern):
        """The concrete type ``name`` as the generic one ``pattern`` spells it: ``Pair_int_float`` as ``Pair<int, float>``."""
        made = self.instances.get(name)
        if made is None or "<" not in pattern:
            return name
        base = split_generic(pattern)[0]
        generic, arguments = made
        if base == "Tuple" and self.tuple_structs.get(len(arguments)) == generic:
            generic = "Tuple"
        return f"{generic}<{', '.join(arguments)}>"

    def function_copy(self, function, values, receiver):
        key = tuple(values.values())
        copies = function.__dict__.setdefault("copies", {})
        if key not in copies:
            if len(copies) >= _MAX_COPIES:
                raise ObjectProblem(
                    f"more than {_MAX_COPIES} copies of '{function.name}'"
                )
            made = self.substituted(function, values)
            made.copies = {}
            made.is_copy = True
            self.mark_differentials(function, made)
            self.take_captured(made)
            made.name = self.unique(type_identifier(function.name, flat(key)))
            made.generic_parameters = None
            made.generic_constraints = []
            made.is_generic = False
            copies[key] = made
            made.return_type = self.lower_type(made.return_type)
            for parameter in made.params:
                parameter.vtype = self.lower_type(parameter.vtype)
            if receiver is None:
                self.functions.setdefault(made.name, []).append(made)
                self.written_functions.append(made)
                self.pending.append((self.lower_function, made))
            else:
                receiver.methods.append(made)
                self.pending.append(
                    (lambda item: self.lower_method(receiver, item), made)
                )
        return copies[key]

    def lower_function(self, function):
        if id(function) in self.lowered or getattr(function, "is_declaration", False):
            return
        self.lowered.add(id(function))
        function.return_type = self.lower_type(function.return_type)
        saved = self.scopes, self.return_type, self.in_copy
        self.in_copy = getattr(function, "is_copy", False)
        self.scopes = [self.scopes[0], {}]
        self.return_type = function.return_type
        self.scopes[-1].update(getattr(function, "callables", None) or {})
        for parameter in function.params:
            parameter.vtype = self.lower_type(parameter.vtype)
            if parameter.value is not None:
                parameter.value = self.expression(
                    parameter.value, self.member_type(parameter)
                )
            self.declare(parameter)
        if isinstance(function.body, list):
            self.statements(function.body)
        elif isinstance(function.body, BlockNode):
            self.statements(function.body.statements)
        self.scopes, self.return_type, self.in_copy = saved

    def lower_global(self, item):
        if not isinstance(item, AssignmentNode):
            item.vtype = self.lower_type(item.vtype)
            return item
        item.left.vtype = self.lower_type(item.left.vtype)
        item.right = self.expression(item.right, self.member_type(item.left))
        return item
