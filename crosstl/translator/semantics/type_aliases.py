"""Type aliases: every use of a ``typedef`` name becomes the type it names.

CrossGL reads ``typedef float real;`` as a declaration (a :class:`~crosstl.translator.ast.VariableNode` with
``is_type_alias``) at program scope, in a stage, or in a block. An alias has no run-time state and no identity of
its own: a value of type ``real`` is a ``float``. :func:`resolve_type_aliases` therefore writes the aliased type in
place of the alias wherever it names a type (declarations, parameters, return types, structure members, generic
arguments, the element type of a vector such as ``vec2<real>``), turns a constructor or cast through the alias
(``real(x)``, ``(real)x``, ``vec2<real>(x)``) into one through the aliased type, and drops the alias declarations. An
alias of an alias resolves to the type at the end of the chain.

The MSL generator can declare a program-scope alias itself, so Metal output keeps the aliases of pointers, functions
and generic types. All others are resolved there too, because the passes choose conversions by the type of an operand:
``typedef ushort T; T a;`` computes ``a - 5`` in ``int``. Every other generator then reads no alias at all.
A block alias is visible from its declaration to the end of its block, and a variable, parameter or structure of the
same name hides it, as in C. Two forms cannot be resolved faithfully and are refused with
:class:`TypeAliasUnsupportedError`: an alias carrying a qualifier or attribute (``typedef const float cf;``), whose
meaning would have to move onto each declaration, and a constructor call through an alias of a type CrossGL has no
constructor spelling for (a pointer, a resource, a generic type). An alias of a type that is not a scalar, used as a
vector's element type (``vec2<pair>`` for ``typedef vec2 pair;``), is refused with the same error.
"""

from __future__ import annotations

import re
from copy import deepcopy

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .builtin_type_names import vector_type_name
from .hub_types import type_from_node
from .sizeof_values import is_sizeof_call, operand_spelling

__all__ = [
    "TypeAliasUnsupportedError",
    "resolve_program_alias_types",
    "resolve_type_aliases",
    "type_constructor_name",
]

# The targets whose generators declare program-scope aliases themselves.
NATIVE_PROGRAM_ALIAS_TARGETS = frozenset({"metal"})
# CrossGL output keeps the program as written.
_CARRYING = frozenset({"cgl", "crossgl", ""})
_SKIPPED_FIELDS = frozenset({"parent", "annotations", "source_location"})
# String-valued fields that hold a type's name rather than a declared name.
_TYPE_NAME_FIELDS = frozenset(
    {
        "var_type",
        "param_type",
        "return_type",
        "const_type",
        "member_type",
        "constructor_type",
        "type_name",
        "target_type",
        "element_type",
        "vtype",
    }
)
_RESOURCE = re.compile(
    r"(?:[iu]?(?:sampler|texture|image|texelbuffer)\w*|(?:RW)?Texture\w+|RasterizerOrderedTexture\w+)"
)
_VECTOR_PREFIX = {"float": "", "int": "i", "uint": "u", "bool": "b", "double": "d"}
_MATRIX_PREFIX = {"float": "", "double": "d"}
# A vector constructor's callee with its element type, ``vec2<real>``.
_VECTOR_CALLEE = re.compile(r"^((?:vec|ivec|uvec|bvec|dvec)[234])<\s*(\w+)\s*>$")
# A vector type and a plain name among a call's type arguments, as the parser spells them. A name after a dot is a
# member, not a type.
_VECTOR_ELEMENT = re.compile(r"\bvec([234])<\s*(\w+)\s*>")
_TYPE_ARGUMENT_NAME = re.compile(r"(?<![\w.])[A-Za-z_]\w*")
_ELEMENT_SCALARS = frozenset(
    {
        "float",
        "double",
        "half",
        "int",
        "uint",
        "bool",
        "f16",
        "f32",
        "f64",
        "i8",
        "i16",
        "i32",
        "i64",
        "u8",
        "u16",
        "u32",
        "u64",
    }
)
# The element type the parser writes for each scalar spelling in ``vec2<...>`` (``vector_element_type_from_generic``):
# ``f32``, ``f64``, ``i32`` and ``u32`` become ``float``, ``double``, ``int`` and ``uint``, and the others are kept.
_PARSED_ELEMENT_NAMES = {
    **{name: name for name in _ELEMENT_SCALARS},
    "f32": "float",
    "f64": "double",
    "i32": "int",
    "u32": "uint",
}


class TypeAliasUnsupportedError(TranslationDiagnostic):
    """A type alias whose uses cannot be rewritten as the type it names."""

    def __init__(self, message, target):
        super().__init__(
            message,
            target=target,
            code=f"{CODE_PREFIX}type-alias-unsupported",
        )


def type_constructor_name(type_value):
    """The CrossGL name a constructor call of ``type_value`` takes (``float``, ``vec3``, ``Pair``, ``float[4]``).

    Returns ``None`` for a type CrossGL constructs under no plain name: a pointer, a reference, a function type or
    a type with generic arguments, except a matrix (``matrix<bfloat,4,4>``).
    """
    if isinstance(type_value, str):
        return type_value.strip() or None
    if isinstance(type_value, A.PrimitiveType):
        return type_value.name
    if isinstance(type_value, A.NamedType):
        if type_value.name == "matrix" and len(type_value.generic_args) == 3:
            return matrix_type_text(type_value)
        return None if type_value.generic_args else type_value.name
    if isinstance(type_value, A.VectorType):
        element = _scalar_name(type_value.element_type)
        prefix = _VECTOR_PREFIX.get(element)
        if prefix is None or not isinstance(type_value.size, int):
            return None
        return f"{prefix}vec{type_value.size}"
    if isinstance(type_value, A.MatrixType):
        element = _scalar_name(type_value.element_type)
        prefix = _MATRIX_PREFIX.get(element)
        if prefix is None:
            return None
        cols, rows = type_value.cols, type_value.rows
        shape = f"{cols}" if cols == rows else f"{cols}x{rows}"
        return f"{prefix}mat{shape}"
    if isinstance(type_value, A.ArrayType):
        element = type_constructor_name(type_value.element_type)
        size = _array_size(type_value.size)
        if element is None or size is None:
            return None
        return f"{element}[{size}]"
    return None


def matrix_type_text(type_value):
    """``matrix<bfloat,4,4>``, a matrix type that CrossGL has no name for."""
    arguments = (
        argument.value if isinstance(argument, A.LiteralNode) else argument.name
        for argument in type_value.generic_args
    )
    return f"matrix<{','.join(map(str, arguments))}>"


def _scalar_name(type_value):
    if isinstance(type_value, A.PrimitiveType):
        return type_value.name
    if isinstance(type_value, str):
        return type_value
    return None


def _array_size(size):
    if size is None:
        return ""
    if isinstance(size, int) and not isinstance(size, bool):
        return str(size)
    if isinstance(size, A.LiteralNode):
        value = size.value
        if isinstance(value, int) and not isinstance(value, bool):
            return str(value)
        if isinstance(value, str) and value.isdigit():
            return value
        return None
    if isinstance(size, A.IdentifierNode) and isinstance(size.name, str):
        return size.name
    return None


def _is_alias(node):
    return isinstance(node, A.VariableNode) and bool(
        getattr(node, "is_type_alias", False)
    )


def _alias_name(type_value):
    """The name a type node refers to when it could be an alias: a plain name without generic arguments."""
    if isinstance(type_value, A.NamedType) and not type_value.generic_args:
        return type_value.name
    return None


def _callee_name(call):
    function = call.function
    if isinstance(function, str):
        return function
    if isinstance(function, A.IdentifierNode) and isinstance(function.name, str):
        return function.name
    return None


def _children(node):
    """``(field, value)`` for each field of ``node`` holding a node or a list of nodes."""
    for field, value in list(vars(node).items()):
        if field in _SKIPPED_FIELDS:
            continue
        if isinstance(value, (A.ASTNode, list)):
            yield field, value
        elif isinstance(value, dict) and not isinstance(value, A.StageMap):
            yield field, value


# Statement lists: an alias or a declaration in one changes the scope of the items after it.
_STATEMENT_FIELDS = frozenset({"statements", "body", "init"})
# Fields of a function or ``for`` loop where a parameter or header declaration hides an alias.
_BODY_FIELDS = frozenset({"body", "condition", "update", "increment"})


class _Resolver:
    """Walks the program once, each node under the aliases in scope there (name to resolved type)."""

    def __init__(self, target):
        self.target = target
        self.visited = set()
        self.dropped = 0
        # Program-scope aliases a generator declares itself; a vector's element type cannot name one.
        self.kept_aliases = {}

    def declare(self, alias, env):
        """Resolve ``alias``'s own type under ``env``; returns the scope that follows the declaration."""
        self.visited.add(id(alias))
        if (
            alias.qualifiers
            or alias.attributes
            or getattr(alias, "resource_qualifiers", None)
        ):
            raise TypeAliasUnsupportedError(
                f"type alias '{alias.name}' carries a qualifier or attribute, which would have to move onto every "
                "declaration that names it",
                self.target,
            )
        aliased = self.type_replacement(alias.var_type, env)
        if aliased is None:
            aliased = alias.var_type
            self.walk_fields(alias, env)
        self.dropped += 1
        scope = {name: value for name, value in env.items() if name != alias.name}
        if _alias_name(aliased) != alias.name:
            # ``typedef struct S S;`` names the structure itself and changes nothing.
            scope[alias.name] = aliased
        return scope

    def declarations(self, items, env):
        """Resolve and remove the aliases of a declaration list, in order; returns the scope after them."""
        kept = []
        for item in items:
            if _is_alias(item):
                env = self.declare(item, env)
            else:
                kept.append(item)
        items[:] = kept
        return env

    def node(self, node, env):
        if not isinstance(node, A.ASTNode) or id(node) in self.visited:
            return
        self.visited.add(id(node))
        self.walk_fields(node, env)

    def walk_fields(self, node, env):
        elements = {**self.kept_aliases, **env}
        if elements:
            self.vector_element(node, elements)
            if isinstance(node, A.FunctionCallNode):
                self.type_arguments(node, elements)
        if env:
            self.rename_strings(node, env)
            if isinstance(node, A.FunctionCallNode):
                self.call(node, env)
        body_env = self.hidden_by_header(node, env)
        for field, value in _children(node):
            scope = body_env if field in _BODY_FIELDS else env
            if isinstance(value, list):
                self.sequence(node, field, value, scope)
            elif isinstance(value, dict):
                for key, item in list(value.items()):
                    replacement = self.type_replacement(item, scope)
                    if replacement is not None:
                        value[key] = replacement
                    else:
                        self.node(item, scope)
            else:
                replacement = self.type_replacement(value, scope)
                if replacement is not None:
                    self.replace(node, value, replacement)
                else:
                    self.node(value, scope)

    def vector_element(self, node, aliases):
        """Write the scalar an alias names as a vector's element type, in ``vec2<real>`` and ``vec2<real>(x)``."""
        if isinstance(node, A.VectorType):
            element = node.element_type
            name = getattr(element, "name", None)
            if isinstance(element, (A.PrimitiveType, A.NamedType)) and name in aliases:
                scalar = self.element_scalar(name, aliases)
                node.element_type = A.PrimitiveType(_PARSED_ELEMENT_NAMES[scalar])
        elif isinstance(node, A.FunctionCallNode) and isinstance(
            node.function, A.IdentifierNode
        ):
            match = _VECTOR_CALLEE.match(str(node.function.name))
            if match and match.group(2) in aliases:
                spelled = self.vector_spelling(
                    match.group(1)[-1], match.group(2), aliases
                )
                node.function.name = spelled
                node.function.identifier = spelled

    def type_arguments(self, call, aliases):
        """Write the types that aliases name among a call's type arguments, ``pick<real>(x)``, kept in the callee's name."""
        function = call.function
        name = _callee_name(call)
        if not isinstance(function, A.IdentifierNode) or not name.endswith(">"):
            return
        base, separator, arguments = name.partition("<")
        if not separator or _VECTOR_CALLEE.match(name):
            return
        arguments = _VECTOR_ELEMENT.sub(
            lambda match: self.vector_spelling(*match.groups(), aliases), arguments
        )
        arguments = _TYPE_ARGUMENT_NAME.sub(
            lambda match: self.argument_spelling(match.group(), aliases), arguments
        )
        function.name = function.identifier = f"{base}<{arguments}"

    def vector_spelling(self, lanes, element, aliases):
        if element not in aliases:
            return f"vec{lanes}<{element}>"
        scalar = _PARSED_ELEMENT_NAMES[self.element_scalar(element, aliases)]
        return vector_type_name(scalar, lanes)

    @staticmethod
    def argument_spelling(name, aliases):
        if name not in aliases:
            return name
        return type_constructor_name(aliases[name]) or name

    def element_scalar(self, name, aliases):
        scalar = _scalar_name(aliases[name])
        if scalar not in _ELEMENT_SCALARS:
            raise TypeAliasUnsupportedError(
                f"type alias '{name}' is used as a vector's element type but does not name a scalar type",
                self.target,
            )
        return scalar

    @staticmethod
    def hidden_by_header(node, env):
        """The scope of a function or ``for`` body: without the names its parameters or header declare."""
        if not env:
            return env
        declared = []
        if isinstance(node, A.FunctionNode):
            declared = list(getattr(node, "parameters", None) or [])
        elif isinstance(node, A.ForNode):
            init = getattr(node, "init", None)
            declared = init if isinstance(init, list) else [init]
        names = {
            item.name
            for item in declared
            if isinstance(item, (A.VariableNode, A.ParameterNode))
            and not _is_alias(item)
            and item.name in env
        }
        if not names:
            return env
        return {name: value for name, value in env.items() if name not in names}

    def sequence(self, owner, field, items, env):
        """Visit a list in order; in a statement list, aliases and hiding declarations scope the items after them."""
        statements = field in _STATEMENT_FIELDS
        scope = env
        kept = []
        for item in items:
            if statements and _is_alias(item):
                scope = self.declare(item, scope)
                continue
            replacement = self.type_replacement(item, scope)
            if replacement is not None:
                self.replace(owner, item, replacement, lists=False)
                kept.append(replacement)
                continue
            kept.append(item)
            self.node(item, scope)
            if statements and self.hides(item, scope):
                scope = {
                    name: value for name, value in scope.items() if name != item.name
                }
        if len(kept) != len(items) or any(a is not b for a, b in zip(kept, items)):
            items[:] = kept

    @staticmethod
    def hides(item, env):
        return (
            isinstance(item, (A.VariableNode, A.StructNode))
            and not _is_alias(item)
            and getattr(item, "name", None) in env
        )

    @staticmethod
    def type_replacement(value, env):
        name = _alias_name(value)
        if name is None or name not in env:
            return None
        return deepcopy(env[name])

    @staticmethod
    def replace(node, old, new, lists=True):
        """Replace ``old`` in every field of ``node`` that holds it, legacy alias fields included."""
        for field, value in list(vars(node).items()):
            if field in _SKIPPED_FIELDS:
                continue
            if value is old:
                setattr(node, field, new)
            elif lists and isinstance(value, list):
                for position, item in enumerate(value):
                    if item is old:
                        value[position] = new

    def rename_strings(self, node, env):
        for field in _TYPE_NAME_FIELDS:
            value = getattr(node, field, None)
            if isinstance(value, str) and value in env:
                spelled = type_constructor_name(env[value])
                setattr(
                    node,
                    field,
                    spelled if spelled is not None else deepcopy(env[value]),
                )

    def call(self, node, env):
        name = _callee_name(node)
        if name in env:
            spelled = self.constructor(name, env)
            if isinstance(node.function, A.IdentifierNode):
                node.function.name = spelled
                node.function.identifier = spelled
            else:
                for field in ("function", "name"):
                    if getattr(node, field, None) == name:
                        setattr(node, field, spelled)
        # A type operand, ``sizeof(real)`` or ``sizeof(real[4])``, or a template argument before the others,
        # ``pick(real, x)``.
        for operand in node.arguments or []:
            while isinstance(operand, A.ArrayAccessNode):
                operand = operand.array_expr
            if isinstance(operand, A.IdentifierNode) and operand.name in env:
                if is_sizeof_call(node):
                    # Any spelling names a type there, also one without a constructor (``vec2<bfloat16>``).
                    spelled = operand_spelling(env[operand.name])
                else:
                    spelled = self.constructor(operand.name, env)
                operand.name = spelled
                operand.identifier = spelled

    def constructor(self, name, env):
        spelled = type_constructor_name(env[name])
        if spelled is None:
            raise TypeAliasUnsupportedError(
                f"type alias '{name}' names a type CrossGL has no constructor name for, so '{name}(...)' cannot be "
                "written through the aliased type",
                self.target,
            )
        return spelled


def _stages(program):
    stages = getattr(program, "stages", None) or {}
    return list(stages.values()) if isinstance(stages, dict) else list(stages)


def _declares_alias(program):
    seen = set()
    pending = [program, *_stages(program)]
    while pending:
        node = pending.pop()
        if not isinstance(node, A.ASTNode) or id(node) in seen:
            continue
        seen.add(id(node))
        if _is_alias(node):
            return True
        for _, value in _children(node):
            if isinstance(value, dict):
                pending.extend(value.values())
            elif isinstance(value, list):
                pending.extend(value)
            else:
                pending.append(value)
    return False


def _resolve_alias_chains(resolver, variables):
    """Keep program-scope aliases, each naming the type at the end of its chain (``typedef real3 point;``)."""
    chain = {}
    for alias in variables:
        if not _is_alias(alias):
            continue
        if alias.qualifiers or alias.attributes:
            # The generator declares a qualified alias as written.
            resolver.visited.add(id(alias))
            continue
        dropped = resolver.dropped
        chain = resolver.declare(alias, chain)
        resolver.dropped = dropped
        aliased = chain.get(alias.name)
        if aliased is not None and aliased is not alias.var_type:
            resolver.replace(alias, alias.var_type, aliased)
    resolver.kept_aliases = chain


def _is_resource(type_node):
    return _RESOURCE.fullmatch(str(getattr(type_node, "name", "") or "")) is not None


def _take_value_aliases(program, resolver, variables):
    """Drop the aliases of numbers, vectors, matrices, structures, arrays and resources; returns what each names.

    A pass that looks up the type of an operand has to find the type itself. These languages also write an array's
    extents behind the declared name, so no generator can put the alias of an array in the place of a member's type,
    and the generators tell what to do with a texture or sampler from the name of its type. The generator itself checks
    the fields that ``Alias { second: b, first: a }`` names.
    """
    declared = {structure.name for structure in getattr(program, "structs", None) or []}
    by_field = {
        str(getattr(node.constructor_type, "name", node.constructor_type))
        for node in program.walk()
        if isinstance(node, A.ConstructorNode) and node.named_arguments
    }
    env = {}
    for alias in list(variables):
        if not _is_alias(alias) or alias.qualifiers or alias.attributes:
            continue
        named = alias.var_type
        if (
            isinstance(named, (A.ArrayType, A.MatrixType))
            or _is_resource(named)
            or type_from_node(named) is not None
            or (isinstance(named, A.NamedType) and named.name in declared)
            and not named.generic_args
            and alias.name not in by_field
        ):
            env = resolver.declare(alias, env)
            variables.remove(alias)
    return env


def resolve_program_alias_types(program) -> dict:
    """The type each remaining program-scope alias names, by the alias's name.

    :func:`resolve_type_aliases` keeps these aliases for the targets of :data:`NATIVE_PROGRAM_ALIAS_TARGETS` and
    points each at the end of its chain, so one lookup finds the type.
    """
    return {
        alias.name: alias.var_type
        for alias in getattr(program, "global_variables", None) or []
        if _is_alias(alias)
    }


def resolve_type_aliases(program, target, keep=True) -> int:
    """Write the aliased type for every use of a type alias and drop the aliases; returns how many were dropped.

    For Metal output the program-scope aliases stay for the generator to declare, unless ``keep`` is false.
    """
    if not isinstance(program, A.ShaderNode):
        return 0
    target = str(target or "").lower()
    if target in _CARRYING or not _declares_alias(program):
        return 0
    resolver = _Resolver(target)
    variables = getattr(program, "global_variables", None)
    env = {}
    if keep and target in NATIVE_PROGRAM_ALIAS_TARGETS:
        _resolve_alias_chains(resolver, variables or [])
        env = _take_value_aliases(program, resolver, variables or [])
    elif variables:
        env = resolver.declarations(variables, env)
    resolver.node(program, env)
    for stage in _stages(program):
        stage_env = resolver.declarations(stage.local_variables, env)
        resolver.node(stage, stage_env)
    return resolver.dropped
