"""Undeclared type names: a CrossGL program that names a type it never declares is refused.

A type written as a plain name (``Foo v;``, ``Foo(1.0)``, ``(Foo)x``) is a CrossGL built-in or a structure,
enumeration, type alias, constant block or generic parameter the program declares. Any other name has no meaning, and
the generators would copy it into the target verbatim, where it is at best a compile error and at worst a different
type of the same spelling. :func:`refuse_undeclared_types` raises :class:`UndeclaredTypeError` for the first such
name, so the translation fails with a typed diagnostic instead.

The element type of a vector (``foo`` in ``vec2<foo>``, and in the constructor and cast of one) is checked the same
way. A declared one that is no scalar, such as a structure or another vector, is refused with
:class:`VectorElementTypeError`; :mod:`.type_aliases` checks an element type that is a type alias.

Only plain names in code a stage entry can reach are checked (every function of a program without entries), and
trait bounds of generic parameters are not types. Neither is ``SAMPLER_FEEDBACK_MIN_MIP`` or
``SAMPLER_FEEDBACK_MIP_REGION_USED`` as the argument of a sampler feedback texture (``FeedbackTexture2D<KIND>``): any
other argument there is still read as a type, and :mod:`.feedback_textures` refuses one that is not a kind. Names
with generic arguments (``Texture2D<float4>``), namespace or member qualifiers
(``metal::texture2d``, ``Outer.Inner``) and parenthesised parts are resource or library spellings the generators
resolve themselves. The template argument of ``RayQuery<FLAGS>`` is a ray flag value, not a type (DXR, "RayQuery"),
and the generators check it themselves. The Metal, HLSL and GLSL generators emit a generic structure only as the
instantiations the program names (``Box<int>``), so for those targets a generic structure live code never names is
not read either: an importer keeps the template next to the specializations it materialized, and member aliases of
the template (``using complex_T = vec<scalar_T, 2>;``) have no CrossGL declaration.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar

from .. import ast as A
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from ..stage_utils import STAGE_QUALIFIER_NAMES, normalize_stage_name
from .builtin_type_names import BUILTIN_TYPE_NAMES, SCALAR_TYPE_NAMES
from .feedback_textures import FEEDBACK_TEXTURE_TYPES, is_sampler_feedback_kind
from .scoped_walk import program_stages
from .slang_traversal import TRAVERSAL_KIND

__all__ = [
    "SingleLineMatrixError",
    "UndeclaredTypeError",
    "VectorElementTypeError",
    "dead_function_ids",
    "declared_type_names",
    "entry_dropped_function_ids",
    "refuse_undeclared_types",
    "undeclared_type_uses",
]

_PLAIN_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# The annotations the kernel-parameter lowering puts on a hoisted resource: the name of the entry it belongs to, or the
# names of those that share it.
ENTRY_ARGUMENT_ANNOTATION = "entry_argument"
SHARED_ENTRY_ARGUMENT_ANNOTATION = "shared_entry_argument"
# ``id(program) -> (program, dead function ids)`` inside :func:`shared_dead_functions`, ``None`` outside it.
_DEAD_FUNCTIONS: ContextVar[dict | None] = ContextVar(
    "crosstl_shared_dead_functions", default=None
)
_BOOLEAN_LITERALS = frozenset({"true", "false"})
# The sizes of an array type argument, ``[2]`` in ``pick<foo[2]>``.
_ARRAY_SUFFIXES = re.compile(r"(?:\s*\[[^\[\]]*\])+\Z")
# The callee of a vector constructor or cast that keeps its element type, ``vec2<foo>``.
_VECTOR_CALLEE = re.compile(r"vec[234]<\s*([A-Za-z_][A-Za-z0-9_]*)\s*>")
# Built-in types whose template arguments are values or tags (``intersection_function_table<instancing>``), not types.
VALUE_TEMPLATE_TYPES = frozenset({"RayQuery", "intersection_function_table"})
# Targets whose generators emit a generic structure only through the instantiations the program names.
INSTANTIATING_TARGETS = frozenset(
    {
        "metal",
        "directx",
        "hlsl",
        "dx11",
        "dx12",
        "d3d11",
        "d3d12",
        "opengl",
        "glsl",
        "webgl",
    }
)


class UndeclaredTypeError(TranslationDiagnostic):
    """A type name the program neither declares nor CrossGL defines."""

    def __init__(self, target, name, *, source_location=None):
        self.source_location = source_location
        self.type_name = name
        super().__init__(
            f"type '{name}' is not declared: it is neither a CrossGL built-in type nor a structure, "
            "enumeration, type alias or generic parameter of the program",
            target=target,
            code=f"{CODE_PREFIX}undeclared-type",
        )


class VectorElementTypeError(TranslationDiagnostic):
    """A vector whose element type is declared but is no scalar type."""

    def __init__(self, target, name, *, source_location=None):
        self.source_location = source_location
        self.type_name = name
        super().__init__(
            f"a vector cannot hold '{name}' values: its element type must be a scalar type",
            target=target,
            code=f"{CODE_PREFIX}vector-element-type",
        )


class SingleLineMatrixError(TranslationDiagnostic):
    """A matrix of one row or one column for a target whose matrices have at least two of both."""

    def __init__(self, target, name, *, source_location=None):
        self.source_location = source_location
        self.type_name = name
        super().__init__(
            f"'{name}' has a single row or column, and {target} has matrices of two to four rows and columns only: "
            "declare a vector",
            target=target,
            code=f"{CODE_PREFIX}single-line-matrix",
        )


# HLSL and Slang have ``matrix<float, 1, 3>``, and CrossGL output keeps the program as written.
_SINGLE_LINE_MATRIX_TARGETS = frozenset(
    {"", "cgl", "crossgl", "directx", "hlsl", "slang"}
)
_CHILD_FIELD_EXCLUSIONS = frozenset({"parent", "annotations", "source_location"})


def _child_list(node):
    """A new list of ``node``'s children, type nodes included and repeated aliases not removed."""
    children = []
    kinds = A.FIELD_KINDS
    node_type = A.ASTNode
    exclusions = _CHILD_FIELD_EXCLUSIONS
    for field, value in node.__dict__.items():
        if value is None or field in exclusions:
            continue
        # A type or callee can be a node even if its Python value is false.
        value_type = type(value)
        if value_type is str or (value_type is list and not value):
            continue
        kind = kinds.get(value_type)
        if kind is None:
            kind = A.field_kind(value)
        if kind == A.FIELD_LEAF or kind == A.FIELD_SET:
            continue
        if kind == A.FIELD_NODE:
            children.append(value)
        elif kind == A.FIELD_STAGES:
            children.extend(value.values())
        elif kind == A.FIELD_LIST or kind == A.FIELD_TUPLE:
            for item in value:
                if isinstance(item, node_type):
                    children.append(item)
        else:
            for item in value.values():
                if isinstance(item, node_type):
                    children.append(item)
    return children


def _children(node):
    return iter(_child_list(node))


class _SharedWalks:
    def __init__(self):
        self.children = {}
        # Keep at most one complete order and the latest filtered one.
        # Subtree walks share child lists only.
        self.orders = {}


_CHILD_LISTS = ContextVar("crosstl_shared_child_lists", default=None)


@contextmanager
def shared_child_lists():
    """Share children and complete walks across the declaration checks on an unchanged program."""
    token = _CHILD_LISTS.set(_SharedWalks())
    try:
        yield
    finally:
        _CHILD_LISTS.reset(token)


def _nodes(program, skip=frozenset(), children_of=None):
    """Every node reachable from ``program``, type nodes included, each once, in a stable order.

    The nodes whose ids are in ``skip`` are left out with everything below them. Only walks with a ``children_of``
    cache or inside :func:`shared_child_lists` keep child lists for a second pass over an unchanged program.
    """
    if children_of is None:
        children_of = _CHILD_LISTS.get()
    orders = None
    shared = isinstance(children_of, _SharedWalks)
    if shared:
        if isinstance(program, A.ShaderNode):
            orders = children_of.orders
            skip = frozenset(skip)
            known = orders.get(bool(skip))
            if known is not None:
                if known[0] is program and known[1] == skip:
                    yield from known[2]
                    return
                # Release the old order before allocating a new visited set.
                del orders[bool(skip)], known
        children_of = children_of.children
    # A rewrite can detach a visited node. Keep the node alive so its id cannot be reused during this walk.
    seen = dict.fromkeys(skip)
    stack = [program]
    while stack:
        node = stack.pop()
        node_id = id(node)
        if node_id in seen:
            continue
        seen[node_id] = node
        yield node
        children = children_of.get(node_id) if children_of is not None else None
        if children is None:
            children = _child_list(node)
            children.reverse()
            if children_of is not None:
                # Shared snapshots are never edited. Compact the many empty
                # and single-child lists without changing explicit list caches.
                children_of[node_id] = tuple(children) if shared else children
        stack.extend(children)
    if orders is not None:
        # Only an exhausted traversal can serve the next check. The dictionary
        # already has the visit order, apart from the excluded ids at its head.
        for excluded in skip:
            del seen[excluded]
        orders[bool(skip)] = program, skip, tuple(seen.values())


def _short(name):
    return str(name).rsplit("::", 1)[-1].rsplit(".", 1)[-1]


def _is_value_argument(node, argument):
    """Whether ``argument`` of the generic type ``node`` is a value rather than a type."""
    if node.name in VALUE_TEMPLATE_TYPES:
        return True
    return node.name in FEEDBACK_TEXTURE_TYPES and is_sampler_feedback_kind(argument)


def _add_declared_type_name(node, names):
    """Add the type name ``node`` declares, if any, to ``names``."""
    name = getattr(node, "name", None)
    if not isinstance(name, str) or not name:
        return
    if isinstance(
        node, (A.StructNode, A.EnumNode, A.GenericParameterNode, A.BufferNode)
    ):
        names.update((name, _short(name)))
    elif isinstance(node, A.GenericType):
        names.add(name)
    elif isinstance(node, A.VariableNode) and getattr(node, "is_type_alias", False):
        names.update((name, _short(name)))


def declared_type_names(program) -> frozenset:
    """The type names ``program`` declares: structures, constant blocks, enumerations, aliases, generic parameters."""
    names = set()
    for node in _nodes(program):
        _add_declared_type_name(node, names)
    return frozenset(names)


def _function_lists(program):
    yield getattr(program, "functions", None) or []
    for stage in (getattr(program, "stages", None) or {}).values():
        yield getattr(stage, "local_functions", None) or []


def _referenced_names(node, skip):
    """The identifier and callee names used under ``node``, not descending into the nodes in ``skip``.

    A name with type arguments, ``pick<f32>``, counts as the name of its generic function too.
    """
    names = set()
    for child in _nodes(node, skip):
        if isinstance(child, A.IdentifierNode) and isinstance(child.name, str):
            names.add(child.name)
        elif isinstance(child, A.FunctionCallNode) and isinstance(child.function, str):
            names.add(child.function)
    return names | {name.split("<", 1)[0] for name in names if "<" in name}


def _dead_functions(program, function_entries=False, selected=None):
    """Ids of the functions no stage entry reaches; none when there is no entry.

    A function is live when it is a stage's entry point, or when a live function, a stage or a module-level
    declaration names it, and an explicit specialization is live when its primary is. The undeclared-name refusal
    passes read every function regardless, because no generator drops a plain function or an explicit
    specialization no stage entry reaches; only the
    passes that specifically model reachability consume this. A program without a stage entry is a library, so
    every function is live. With ``function_entries``, a module-level function with a stage qualifier or attribute
    (``@compute fn k``, the form the CUDA, HIP and OpenCL C importers write) is an entry as well. With ``selected``,
    the name or names a translation writes, only the matching entries are roots, when there are any.
    Inside :func:`shared_dead_functions` the answer is computed once per program.
    """
    cache = _DEAD_FUNCTIONS.get()
    if cache is None:
        return _find_dead_functions(program, function_entries, selected)
    key = (id(program), function_entries, selected)
    entry = cache.get(key)
    if entry is None or entry[0] is not program:
        found = _find_dead_functions(program, function_entries, selected)
        entry = (program, frozenset(found))
        cache[key] = entry
    return set(entry[1])


@contextmanager
def shared_dead_functions():
    """Compute :func:`_dead_functions` once per program for the passes run inside this block.

    Only passes that leave every function, its body and the stage entries unchanged may run inside it: the refusal
    passes that read the program and record what they find.
    """
    token = _DEAD_FUNCTIONS.set({})
    try:
        yield
    finally:
        _DEAD_FUNCTIONS.reset(token)


def _is_function_form_entry(function) -> bool:
    """Whether a module-level function is a stage entry by its own stage qualifier or attribute."""
    names = list(getattr(function, "qualifiers", None) or [])[:1]
    names.extend(
        getattr(attribute, "name", attribute)
        for attribute in getattr(function, "attributes", None) or []
    )
    return any(
        isinstance(name, str) and normalize_stage_name(name) in STAGE_QUALIFIER_NAMES
        for name in names
    )


def _find_dead_functions(program, function_entries=False, selected=None):
    """:func:`_dead_functions`, computed."""
    helpers = {}
    # A call to a generic primary is routed by the generators to its explicit
    # specializations, so those specializations are written even though no call
    # names them directly. Track primary name -> explicit specializations.
    specializations = {}
    for functions in _function_lists(program):
        for function in functions:
            if isinstance(function, A.FunctionNode) and isinstance(function.name, str):
                helpers.setdefault(function.name, []).append(function)
                spec = (getattr(function, "annotations", None) or {}).get(
                    "explicit_specialization"
                )
                if isinstance(spec, tuple) and spec and isinstance(spec[0], str):
                    specializations.setdefault(spec[0], []).append(function)
    entry_functions = [
        stage.entry_point
        for stage in (getattr(program, "stages", None) or {}).values()
        if isinstance(getattr(stage, "entry_point", None), A.FunctionNode)
    ]
    if function_entries:
        entry_functions.extend(
            function
            for function in getattr(program, "functions", None) or []
            if isinstance(function, A.FunctionNode)
            and _is_function_form_entry(function)
        )
    if not entry_functions:
        return set()
    if isinstance(selected, tuple):
        names = set(selected)
        chosen = [function for function in entry_functions if function.name in names]
    else:
        chosen = [function for function in entry_functions if function.name == selected]
    # The other entries are dropped from the artifact like any function the chosen entry does not reach.
    unchosen = (
        {id(function) for function in entry_functions} - {id(f) for f in chosen}
        if chosen
        else set()
    )
    if chosen:
        entry_functions = chosen
    entry_ids = {id(function) for function in entry_functions}
    every = {id(function) for group in helpers.values() for function in group}
    skip = (every - entry_ids) | unchosen
    live = set()
    pending = []
    seen = set()

    def activate(function):
        fid = id(function)
        if fid in live:
            return
        live.add(fid)
        pending.extend(sorted(_referenced_names(function, skip - {fid})))
        # A specialization counts as reached when its primary does.
        for specialization in specializations.get(function.name, []):
            activate(specialization)

    for function in entry_functions:
        activate(function)
    # activate already read the entries. Only names outside functions remain.
    pending.extend(sorted(_referenced_names(program, skip | entry_ids)))
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        for function in helpers.get(name, []):
            activate(function)
    return (every - live) | unchosen


def dead_function_ids(program) -> set:
    """Ids of the functions no stage entry reaches, which the generators drop; none when there is no entry."""
    return _dead_functions(program)


def entry_dropped_function_ids(program, entry_point=None) -> set:
    """Ids of the functions a translation of ``program`` never writes, which the undeclared-name checks skip.

    A whole-program translation (``entry_point`` is ``None``) writes every plain function and explicit
    specialization, so none is skipped. A translation that selects one entry writes only the functions that entry
    reaches (``entry_scoped_ast`` of the DirectX, Metal, OpenGL and SPIR-V generators, the only ones that select
    entries, each of which also drops the program's other entries), so the other entries and the functions only they
    reach are skipped: importers leave a call they cannot resolve in such a body unchanged, because no entry
    evaluates it. A module-level function with a stage attribute is an entry here too: the OpenGL generator selects
    such entries without moving them into stages, and drops the host code of a CUDA file that none of them calls.
    The module-scope resources the CUDA, HIP and OpenCL C kernel lowering hoists out of another entry's parameters
    (annotated ``entry_argument`` with that entry's name: buffers, and the blocks of its scalar parameters) are
    dropped with it, so their ids are included as well. ``entry_point`` may also be a sequence of names, for a
    program each of whose artifacts writes one of those entries (:func:`crosstl.translate_entries`): then only what
    every artifact drops is skipped.
    """
    if entry_point is None:
        return set()
    if isinstance(entry_point, (list, tuple)):
        if not entry_point:
            return set()
        if not all(isinstance(name, str) for name in entry_point):
            dropped = [
                entry_dropped_function_ids(program, name) for name in entry_point
            ]
            return set.intersection(*dropped)
        # The intersection of the dropped functions is the complement of the
        # union of live functions. Walk the graph from all selected roots once.
        selected = tuple(name.strip() for name in entry_point)
        requested = set(selected)
    else:
        selected = entry_point.strip() if isinstance(entry_point, str) else entry_point
        requested = {selected}
    entry_names = {
        stage.entry_point.name
        for stage in (getattr(program, "stages", None) or {}).values()
        if isinstance(getattr(stage, "entry_point", None), A.FunctionNode)
    } | {
        function.name
        for function in getattr(program, "functions", None) or []
        if isinstance(function, A.FunctionNode) and _is_function_form_entry(function)
    }
    if not requested <= entry_names:
        # A selection matching no entry keeps all entries and their arguments.
        # Its dropped set is already the intersection.
        return _dead_functions(program, function_entries=True, selected=())
    dropped = _dead_functions(program, function_entries=True, selected=selected)
    for variable in (getattr(program, "global_variables", None) or []) + (
        getattr(program, "cbuffers", None) or []
    ):
        get = getattr(variable, "get_annotation", None)
        if not callable(get):
            continue
        owner = get(ENTRY_ARGUMENT_ANNOTATION)
        owners = {owner} if owner else {*get(SHARED_ENTRY_ARGUMENT_ANNOTATION, ())}
        if owners and owners <= entry_names and owners.isdisjoint(requested):
            dropped.add(id(variable))
    return dropped


def _type_references(node, skip):
    """The base names of the types and callees named under ``node``, not descending into the nodes in ``skip``."""
    names = set()
    for child in _nodes(node, skip):
        if isinstance(child, A.NamedType):
            name = child.name
        elif isinstance(child, A.FunctionCallNode):
            name = child.function
        else:
            continue
        if isinstance(name, str):
            base = name.split("<", 1)[0].strip()
            names.update((base, _short(base)))
    return names


def _uninstantiated_templates(program, skip):
    """Ids of the generic structures that no live code names, directly or through another named template."""
    templates = {}
    for node in _nodes(program, skip):
        if (
            isinstance(node, A.StructNode)
            and getattr(node, "generic_params", None)
            and isinstance(node.name, str)
        ):
            templates.setdefault(node.name, []).append(node)
    every = {id(template) for group in templates.values() for template in group}
    if not every:
        return set()
    hidden = set(skip) | every
    live = set()
    pending = sorted(_type_references(program, hidden))
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        for template in templates.get(name, []):
            if id(template) in live:
                continue
            live.add(id(template))
            pending.extend(sorted(_type_references(template, hidden - {id(template)})))
    return every - live


def _generic_function_names(program):
    """The names of the program's generic functions, whose explicit type arguments are types."""
    return {
        function.name
        for functions in _function_lists(program)
        for function in functions
        if isinstance(function, A.FunctionNode)
        and isinstance(function.name, str)
        and getattr(function, "generic_params", None)
    }


def _is_declared_value(node):
    return (
        isinstance(node, (A.ConstantNode, A.VariableNode, A.ParameterNode))
        and isinstance(node.name, str)
        and not getattr(node, "is_type_alias", False)
    )


def _declared_value_names(program):
    """The names ``program`` declares as values: constants, variables and parameters.

    A generic call may pass one as an explicit argument, as in ``scaled<float, K>(x)`` for ``const int K``, which WGSL
    output substitutes into the specialization. Such a name is declared, so it is not an undeclared type.
    """
    return frozenset(node.name for node in _nodes(program) if _is_declared_value(node))


def _type_use_context(program, children_of=None):
    """What :func:`undeclared_type_uses` reads from the whole program, gathered in one walk.

    It is the declared type names (:func:`declared_type_names`); the ids of trait bounds (``generic<T: Numeric +
    Copy>``), which constrain a parameter and are not types any generator emits; the ids of the template arguments
    that are values, such as ``RayQuery<RAY_FLAG_FORCE_OPAQUE>``'s ray flags, which the generators check themselves,
    and a feedback texture's sampler feedback kind; and the declared value names (:func:`_declared_value_names`).
    """
    names, bounds, values, value_names = set(), set(), set(), set()
    for node in _nodes(program, children_of=children_of):
        _add_declared_type_name(node, names)
        if isinstance(node, A.GenericParameterNode):
            bounds.update(id(bound) for bound in node.constraints)
        if isinstance(node, A.NamedType):
            values.update(
                id(argument)
                for argument in node.generic_args
                if _is_value_argument(node, argument)
            )
        if _is_declared_value(node):
            value_names.add(node.name)
    return frozenset(names), bounds, values, frozenset(value_names)


def _call_type_argument_names(call, generic_functions):
    """The plain names among the explicit type arguments of ``call``, such as ``foo`` in ``pick<foo>(x)`` or
    ``pick<foo[2]>(a)``.

    The parser keeps a call's type arguments in the callee name. Only calls of the program's own generic functions
    are read: the arguments of built-in calls, such as ``subgroup_broadcast_const<_, 0>``, may be values.
    """
    callee = call.function
    name = callee.name if isinstance(callee, A.IdentifierNode) else callee
    if not isinstance(name, str) or "<" not in name or not name.endswith(">"):
        return []
    base, arguments = name[:-1].split("<", 1)
    if base.strip() not in generic_functions:
        return []
    names, depth, start = [], 0, 0
    for index, character in enumerate(arguments):
        if character in "<[(":
            depth += 1
        elif character in ">])":
            depth -= 1
        elif character == "," and depth == 0:
            names.append(arguments[start:index].strip())
            start = index + 1
    names.append(arguments[start:].strip())
    # An array type argument, such as ``foo[2]``, uses its element type.
    names = [_ARRAY_SUFFIXES.sub("", name) for name in names]
    # A vector type argument, such as ``vec2<foo>``, uses its element type.
    names = [_VECTOR_CALLEE.sub(r"\1", name) for name in names]
    # ``true`` and ``false`` are the values of a ``bool`` generic parameter, as in ``pick<float, true>(a, b)``.
    return [
        name
        for name in names
        if _PLAIN_NAME.fullmatch(name) and name not in _BOOLEAN_LITERALS
    ]


def _vector_element_name(node):
    """The plain element type name of a vector type, or of the constructor or cast of one; ``None`` otherwise."""
    if isinstance(node, A.VectorType):
        # ``vec2<foo>``: the parser keeps an element type it does not know as a primitive of that name.
        element = node.element_type
        name = element.name if isinstance(element, A.PrimitiveType) else None
        return name if isinstance(name, str) and _PLAIN_NAME.fullmatch(name) else None
    if isinstance(node, A.FunctionCallNode):
        callee = node.function
        name = callee.name if isinstance(callee, A.IdentifierNode) else callee
        match = _VECTOR_CALLEE.fullmatch(name) if isinstance(name, str) else None
        return match.group(1) if match else None
    return None


def _non_scalar_type_names(program):
    """The type names that a vector cannot hold: other built-in types, and the program's structures and enumerations."""
    names = set(BUILTIN_TYPE_NAMES - SCALAR_TYPE_NAMES - {"Self"})
    others = set()
    for node in _nodes(program):
        name = getattr(node, "name", None)
        if isinstance(node, (A.StructNode, A.EnumNode)):
            names.add(name)
        elif isinstance(node, A.GenericParameterNode) or (
            isinstance(node, A.VariableNode) and getattr(node, "is_type_alias", False)
        ):
            others.add(name)
    return names - others


def undeclared_type_uses(program, target=None, entry_point=None):
    """The first list of :func:`_refused_type_uses`."""
    return _refused_type_uses(program, target, entry_point)[0]


def _refused_type_uses(program, target, entry_point):
    """The undeclared type names of ``program``, and the declared or built-in vector element types that are no scalars.

    The first list holds ``(name, node)`` for each plain type name in ``program`` that is neither declared nor built in.

    Every function body is read: no generator drops a plain function or an explicit specialization no stage entry
    reaches, so an undeclared type in such a function reaches the generated output and is refused here the same way. The
    generic functions no code calls are read too, for every target — the Rust generator writes even those, and
    for the others the type pass prefers the single read-everything shape the plain functions impose. For a
    ``target`` in :data:`INSTANTIATING_TARGETS`, the generic structures nothing names are not read either,
    because those generators never emit them. A translation that selects ``entry_point`` skips the functions no
    stage entry reaches (:func:`entry_dropped_function_ids`).
    """
    children_of = _CHILD_LISTS.get()
    children_of = {} if children_of is None else children_of
    declared, bounds, values, declared_values = _type_use_context(program, children_of)
    if target == "slang":
        declared |= {TRAVERSAL_KIND}
    if target == "opencl":
        declared = declared | {
            "event_t",
            "reserve_id_t",
            "clk_event_t",
            "queue_t",
            "ndrange_t",
            "opencl_read_pipe",
            "opencl_write_pipe",
        }
    uses = []
    elements = []
    lined = str(target or "").lower() not in _SINGLE_LINE_MATRIX_TARGETS
    skip = bounds | values | entry_dropped_function_ids(program, entry_point)
    if str(target or "").lower() in INSTANTIATING_TARGETS:
        skip |= _uninstantiated_templates(program, skip)
    generic_functions = _generic_function_names(program)
    if target == "slang":
        # Tuple<T, ...> constructors also have explicit type arguments.
        generic_functions.add("Tuple")
    value_names = declared_values if generic_functions else frozenset()
    for node in _nodes(program, skip, children_of):
        element = _vector_element_name(node)
        if element is not None:
            if element not in declared and element not in BUILTIN_TYPE_NAMES:
                uses.append((element, node))
            elif element not in SCALAR_TYPE_NAMES:
                elements.append((element, node))
            continue
        if isinstance(node, A.FunctionCallNode):
            uses.extend(
                (name, node)
                for name in _call_type_argument_names(node, generic_functions)
                if name not in declared
                and name not in BUILTIN_TYPE_NAMES
                and name not in value_names
            )
            continue
        if lined and _is_single_line_matrix(node) and "matrix" not in declared:
            arguments = (
                str(getattr(item, "name", None) or getattr(item, "value", item))
                for item in node.generic_args
            )
            raise SingleLineMatrixError(
                target,
                f"matrix<{', '.join(arguments)}>",
                source_location=getattr(node, "source_location", None),
            )
        if not isinstance(node, A.NamedType) or node.generic_args:
            continue
        name = node.name
        if not isinstance(name, str) or not _PLAIN_NAME.fullmatch(name):
            continue
        if name in declared or name in BUILTIN_TYPE_NAMES:
            continue
        uses.append((name, node))
    if elements:
        refused = _non_scalar_type_names(program)
        elements = [(name, node) for name, node in elements if name in refused]
    return uses, elements


def _is_single_line_matrix(node):
    return (
        isinstance(node, A.NamedType)
        and node.name == "matrix"
        and any(getattr(item, "value", None) == 1 for item in node.generic_args or [])
    )


def _drop_open_templates(program, undeclared):
    """Remove the generic structures that nothing names and whose text names an undeclared type.

    ``using C = vec<typename Traits<A>::S, 2>`` in a Metal structure template depends on its parameters, so only its
    instances have the type. Returns whether any structure was removed.
    """
    unused = _uninstantiated_templates(program, set())
    names = {id(node) for _, node in undeclared}
    dropped = False
    for owner in (program, *program_stages(program)) if unused else ():
        for field in ("structs", "local_structs"):
            structs = getattr(owner, field, None)
            if not structs:
                continue
            kept = [
                struct
                for struct in structs
                if id(struct) not in unused
                or not any(id(node) in names for node in _nodes(struct, set()))
            ]
            if len(kept) < len(structs):
                dropped = True
                structs[:] = kept
                shared = _CHILD_LISTS.get()
                if shared is not None:
                    shared.children.pop(id(owner), None)
                    # No walk started before the removal can supply a new order.
                    shared.orders = {}
    return dropped


def refuse_undeclared_types(program, target, entry_point=None):
    """Raise for the first type name in ``program`` that is not declared, or that a vector holds and is no scalar."""
    undeclared, elements = _refused_type_uses(program, target, entry_point)
    if undeclared and _drop_open_templates(program, undeclared):
        undeclared, elements = _refused_type_uses(program, target, entry_point)
    for error, uses in (
        (UndeclaredTypeError, undeclared),
        (VectorElementTypeError, elements),
    ):
        for name, node in uses:
            raise error(
                target, name, source_location=getattr(node, "source_location", None)
            )
