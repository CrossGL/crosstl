"""OpenGL combined image samplers for textures that CrossGL samples through explicit samplers.

CrossGL keeps a texture and the sampler state it is filtered with apart, as HLSL (``Texture2D`` + ``SamplerState``),
MSL (``texture2d`` + ``sampler``) and Vulkan GLSL (``texture2D`` + ``sampler``) do: ``texture(t, s, P)``. OpenGL GLSL
has no separate sampler objects in the language; a ``sampler2D`` uniform names a texture unit, and the host binds one
texture and one sampler object to that unit (OpenGL 4.6 section 8.2, "Sampler Objects"). GLSL output therefore drops
the explicit sampler and samples the texture's uniform, which is faithful only while every texture is filtered by
one sampler state. A texture read through two samplers (``albedo.Sample(pointSampler, uv)`` and
``albedo.Sample(linearSampler, uv)``) collapsed into two identical samples.

:func:`lower_combined_sampler_pairs` gives each distinct (texture, sampler state) pair of such a texture its own
combined uniform, as SPIRV-Cross does for its GLSL output: the texture's uniform and binding keep the pair of a
combined texture's own sampler state, or else the pair its first non-comparison use names, and every other pair is a copy declared after all other declarations,
without explicit binding attributes, so the emitter assigns it a free unit and leaves every other unit in place. A comparison pair also takes the shadow sampler type, since a
depth comparison needs ``sampler2DShadow`` while a plain sample of the same texture needs ``sampler2D``. Separate
texture types (``texture2D``) become the combined type of their pair, because OpenGL GLSL has none.

The pairs reach a texture through helper functions as well: a texture parameter takes the pair its body (and its
callees) sample it with, and each call site passes the uniform of that pair. A parameter that the body samples
through more than one sampler state becomes one parameter per pair, and a module texture that a helper samples through
its own sampler parameter becomes a parameter too when the callers pass different samplers.

A texture sampled through an element of a sampler array chosen at run time (``texture(t, s[i], P)``, as HLSL
``t.Sample(s[i], uv)``) takes an array of combined uniforms, ``t_s[N]``, whose element ``k`` the host binds to the
texture with sampler ``k``; the read becomes ``texture(t_s[i], P)``. The index stays dynamically uniform, as HLSL and
Vulkan require of a sampler index without ``NonUniformResourceIndex``, which OpenGL 4.0 and later accept for sampler
arrays; the GLSL ES emitter selects the element with constant indices. The copy of a texture
array has an array per sampler, ``t_s[N][M]``, or ``t_s[N * M]`` in WebGL, whose GLSL ES 3.00 has
arrays of one dimension only (section 4.1.9): element ``i * M + k`` is texture ``k`` with sampler ``i``. A helper that selects the sampler of its texture parameter from a module
array has no such form and is refused.
A sampler array indexed through ``nonuniformEXT`` keeps its separate Vulkan GLSL form, which the emitter preserves for
descriptor indexing.

The returned records list every pair of each split texture, in the ``// crosstl-combined-samplers:`` artifact
header, so a host can bind the same texture with each sampler object to the units of those uniforms.
"""

from __future__ import annotations

import json
from copy import copy, deepcopy

from ..artifact_contracts import (
    COMBINED_SAMPLER_PREFIX,
    with_artifact_contract_header,
)
from ..ast import (
    FIELD_KINDS,
    FIELD_LEAF,
    ArrayAccessNode,
    ArrayType,
    AssignmentNode,
    ASTNode,
    BinaryOpNode,
    FunctionCallNode,
    IdentifierNode,
    LiteralNode,
    NamedType,
    ParameterNode,
    PrimitiveType,
    UnaryOpNode,
)
from ..semantics.rewrite import call
from .depth_texture_copies import (
    copy_function_of_mixed_textures,
    has_mixed_textures,
)
from .image_access_contracts import (
    TEXTURE_COMPARE_INTRINSIC_NAMES,
    TEXTURE_GATHER_COMPARE_INTRINSIC_NAMES,
    TEXTURE_IMPLICIT_SAMPLER_INTRINSIC_NAMES,
    TEXTURE_QUERY_LOD_INTRINSIC_NAMES,
    TEXTURE_TEXEL_FETCH_INTRINSIC_NAMES,
)
from .lowering_refusals import refuse_unsupported

# Annotation of a lowered AST: every pair, for records that name the uniforms a sampler state reaches.
COMBINED_SAMPLER_PAIRS = "combined_sampler_pairs"

__all__ = [
    "COMBINED_SAMPLER_PAIRS",
    "canonicalize_separate_textures",
    "combined_texture_type",
    "lower_combined_sampler_pairs",
    "with_combined_sampler_header",
]

_SEPARATE_TO_COMBINED = {
    "texture1D": "sampler1D",
    "texture1DArray": "sampler1DArray",
    "texture2D": "sampler2D",
    "texture2DArray": "sampler2DArray",
    "texture3D": "sampler3D",
    "textureCube": "samplerCube",
    "textureCubeArray": "samplerCubeArray",
    "texture2DMS": "sampler2DMS",
    "texture2DMSArray": "sampler2DMSArray",
    "textureBuffer": "samplerBuffer",
}
_SEPARATE_TO_COMBINED.update(
    {
        f"{prefix}{separate}": f"{prefix}{combined}"
        for prefix in ("i", "u")
        for separate, combined in list(_SEPARATE_TO_COMBINED.items())
    }
)
# Separate depth textures (MSL ``depth2d``, an HLSL ``Texture2D`` only ever depth-compared) are the combined shadow
# types of the same image.
_SEPARATE_TO_COMBINED.update(
    {
        f"texture{shape}Shadow": f"sampler{shape}Shadow"
        for shape in ("1D", "1DArray", "2D", "2DArray", "Cube", "CubeArray")
    }
)
_SHADOW_OF = {
    "sampler1D": "sampler1DShadow",
    "sampler1DArray": "sampler1DArrayShadow",
    "sampler2D": "sampler2DShadow",
    "sampler2DArray": "sampler2DArrayShadow",
    "samplerCube": "samplerCubeShadow",
    "samplerCubeArray": "samplerCubeArrayShadow",
}
_PLAIN_OF = {shadow: plain for plain, shadow in _SHADOW_OF.items()}
_FILTERABLE = (
    set(_SEPARATE_TO_COMBINED)
    | set(_SEPARATE_TO_COMBINED.values())
    | set(_PLAIN_OF)
    | {"sampler3D"}
)
_SAMPLER_TYPES = {
    "sampler",
    "comparison_sampler",
    "SamplerState",
    "SamplerComparisonState",
}
_COMPARE_OPS = (
    TEXTURE_COMPARE_INTRINSIC_NAMES
    | TEXTURE_GATHER_COMPARE_INTRINSIC_NAMES
    | {"textureGatherCompareOffsets"}
)
_FILTERED_OPS = TEXTURE_IMPLICIT_SAMPLER_INTRINSIC_NAMES | _COMPARE_OPS
_FETCH_OPS = TEXTURE_TEXEL_FETCH_INTRINSIC_NAMES
_BINDING_ATTRIBUTES = {"binding", "register", "texture", "sampler", "set", "space"}

# Sampler-state sources besides declared samplers: a combined texture's own state, and a texel fetch, which reads
# no sampler state but needs a non-shadow type.
_OWN = ("own",)
_FETCH = ("fetch",)
_DYNAMIC = ("dynamic",)
_PARALLEL = "elementwise"
_SELECTED = "selected"


def combined_texture_type(name):
    """The combined type (``sampler2D``) of the separate texture type ``name`` (``texture2D``); others as they are."""
    if name in _SEPARATE_TO_COMBINED:
        return _SEPARATE_TO_COMBINED[name]
    # Combined samplers, images and buffers have no separate form.
    return name


def _type_of(node):
    return getattr(node, "var_type", None) or getattr(
        node, "param_type", getattr(node, "vtype", None)
    )


def _literal_size(type_node):
    size = getattr(type_node.size, "value", type_node.size)
    return size if isinstance(size, int) and not isinstance(size, bool) else None


def _base_type_name(type_node):
    while isinstance(type_node, ArrayType):
        type_node = type_node.element_type
    if isinstance(type_node, NamedType):
        return type_node.name
    if type_node is None:
        return ""
    text = getattr(type_node, "name", None) or str(type_node)
    return str(text).split("[", 1)[0].split("<", 1)[0].strip()


def _with_base_type(type_node, base_name):
    if isinstance(type_node, ArrayType):
        updated = copy(type_node)
        updated.element_type = _with_base_type(type_node.element_type, base_name)
        return updated
    if isinstance(type_node, NamedType):
        return NamedType(base_name, list(type_node.generic_args))
    text = str(type_node)
    return base_name + text[len(text.split("[", 1)[0]) :]


def _set_type(node, type_node):
    for attribute in ("var_type", "param_type", "vtype"):
        if hasattr(node, attribute):
            setattr(node, attribute, type_node)


def _sampler_array_size(resource):
    """The element count of a one-dimensional sized sampler array, or ``None``."""
    type_node = _type_of(resource.node)
    if not isinstance(type_node, ArrayType) or isinstance(
        type_node.element_type, ArrayType
    ):
        return None
    size = type_node.size
    if isinstance(size, int):
        return size if size > 0 else None
    literal = _literal_index(size) if isinstance(size, ASTNode) else None
    return literal if literal and literal > 0 else None


def _is_selected(key):
    source = key[0]
    return (
        len(source) == 2 and isinstance(source[0], _Resource) and source[1] == _SELECTED
    )


def _call_name(call):
    function = getattr(call, "function", None)
    if isinstance(function, IdentifierNode):
        return function.name
    return function if isinstance(function, str) else None


def _walk(root):
    """Every AST node under ``root`` in source order, each once."""
    seen = set()
    stack = [root]
    while stack:
        value = stack.pop()
        if isinstance(value, (list, tuple)):
            stack.extend(reversed(value))
            continue
        if isinstance(value, dict):
            stack.extend(reversed(list(value.values())))
            continue
        if not isinstance(value, ASTNode) or id(value) in seen:
            continue
        seen.add(id(value))
        yield value
        # Leave unknown field types on the stack. Known scalar leaves and
        # metadata facts cannot contain a texture declaration or a call.
        for key, child in reversed(vars(value).items()):
            if key != "parent" and FIELD_KINDS.get(type(child)) != FIELD_LEAF:
                stack.append(child)


def _uses_nonuniform(expression):
    return any(
        isinstance(node, FunctionCallNode) and _call_name(node) == "nonuniformEXT"
        for node in _walk(expression)
    )


def _signature(value):
    """A structural key of an expression, so two spellings of one index compare equal."""
    if isinstance(value, (list, tuple)):
        return tuple(_signature(item) for item in value)
    if not isinstance(value, ASTNode):
        return repr(value)
    return (type(value).__name__,) + tuple(
        (key, _signature(child))
        for key, child in sorted(vars(value).items())
        if key not in {"parent", "source_location", "annotations"}
    )


def _repeatable(expression):
    """Whether an operand can be evaluated twice: it calls nothing and writes nothing."""
    return not any(
        isinstance(node, (FunctionCallNode, AssignmentNode))
        or isinstance(node, UnaryOpNode)
        and str(node.operator) not in {"+", "-", "!", "~"}
        for node in _walk(expression)
    )


def _is_unsized(type_node):
    while isinstance(type_node, ArrayType):
        if type_node.size is None:
            return True
        type_node = type_node.element_type
    return False


def _literal_index(expression):
    if isinstance(expression, LiteralNode) and isinstance(expression.value, int):
        return expression.value
    try:
        return int(str(getattr(expression, "value", None)))
    except (TypeError, ValueError):
        return None


class _Resource:
    """A texture or sampler declaration: a module or stage variable, an entry parameter, or a helper parameter."""

    def __init__(self, node, kind, container=None, function=None):
        self.node = node
        self.name = node.name
        self.kind = kind  # "texture" or "sampler"
        self.container = container  # list holding the declaration, for roots
        self.function = function  # helper function owning a parameter
        self.is_root = function is None
        self.base_type = _base_type_name(_type_of(node))
        self.keys = []  # distinct (sampler source, shadow) pairs, first use first
        self.sites = []  # (key, operand list, slot) of each read through this resource
        self.site_ids = set()
        self.preserved = False
        self.reaching = []  # sampler parameters: the sampler sources callers bind
        self.arguments = []  # texture parameters: the resources callers pass
        self.selected_indices = (
            {}
        )  # (id(operands), slot) -> sampler index of a run-time selection

    @property
    def is_shadow_type(self):
        return self.base_type in _PLAIN_OF

    @property
    def image_type(self):
        """The combined, non-shadow type of the texture's image."""
        combined = self.base_type
        if combined in _SEPARATE_TO_COMBINED:
            combined = _SEPARATE_TO_COMBINED[combined]
        if combined in _PLAIN_OF:
            combined = _PLAIN_OF[combined]
        return combined

    @property
    def is_multisample_type(self):
        return "MS" in str(self.base_type or "")

    def add_key(self, key):
        if key not in self.keys:
            self.keys.append(key)

    def add_site(self, key, operands, slot):
        identity = (key, id(operands), slot)
        if identity in self.site_ids:
            return False
        self.site_ids.add(identity)
        self.sites.append((key, operands, slot))
        self.add_key(key)
        return True


class _Lowering:
    def __init__(self, ast, target):
        self.ast = ast
        self.target = target
        self.functions = []
        self.function_ids = set()
        self.scopes = {}  # id(function) -> {name: _Resource}
        self.by_name = {}
        self.calls = []  # (caller, call, callee)
        self.records = []
        # Every (uniform, texture, sampler) pair, also of textures that keep one uniform.
        self.pairs = []
        self.taken_names = set()
        self.site_calls = (
            {}
        )  # id(call.args) -> call, to keep a call's ``arguments`` alias in step

    def refuse(self, detail):
        refuse_unsupported(self.target, "explicit sampler", detail, None)

    # Collection -------------------------------------------------------------------------------------------------

    def classify(self, node):
        base = _base_type_name(_type_of(node))
        if base in _SAMPLER_TYPES:
            return "sampler"
        if base in _FILTERABLE:
            return "texture"
        return None

    def resources(self, nodes, container, function=None):
        scope = {}
        for node in nodes or []:
            kind = self.classify(node)
            if kind and getattr(node, "name", None):
                scope[node.name] = _Resource(node, kind, container, function)
        return scope

    def collect(self):
        module = self.resources(self.ast.global_variables, self.ast.global_variables)
        entries = []
        for stage in getattr(self.ast, "stages", {}).values():
            stage_scope = dict(module)
            stage_scope.update(
                self.resources(stage.local_variables, stage.local_variables)
            )
            if stage.entry_point is not None:
                entries.append((stage.entry_point, stage_scope))
            for function in stage.local_functions or []:
                self.add_function(function, stage_scope, entry=False)
        for function in self.ast.functions or []:
            self.add_function(function, module, entry=False)
        for function, scope in entries:
            self.add_function(function, scope, entry=True)

    def collect_taken_names(self):
        """Only splitting a combined texture can introduce a name that must avoid locals."""
        for node in _walk(self.ast):
            name = getattr(node, "name", None)
            if isinstance(name, str):
                self.taken_names.add(name)

    def add_function(self, function, outer_scope, entry):
        if id(function) in self.function_ids:
            return
        self.function_ids.add(id(function))
        self.functions.append(function)
        scope = dict(outer_scope)
        parameters = function.parameters
        if entry:
            # Entry parameters are bound by the host like module resources.
            scope.update(self.resources(parameters, parameters))
        else:
            scope.update(self.resources(parameters, None, function))
        self.scopes[id(function)] = scope
        self.by_name.setdefault(function.name, []).append(function)

    def has_separate_resources(self):
        """Whether any sampler or separate texture is declared: otherwise every texture samples its own state."""
        return any(
            resource.kind == "sampler" or resource.base_type in _SEPARATE_TO_COMBINED
            for scope in self.scopes.values()
            for resource in scope.values()
        )

    def resolve(self, function, expression):
        """The resource an operand names, with a sampler-array element index, or ``None``."""
        index = None
        if isinstance(expression, ArrayAccessNode):
            index = expression.index_expr
            expression = expression.array_expr
        if not isinstance(expression, IdentifierNode):
            return None, None
        return self.scopes[id(function)].get(expression.name), index

    # Analysis ---------------------------------------------------------------------------------------------------

    def sampler_source(self, function, operand, texture_operand=None, selectable=False):
        """The sampler state an operand names; ``selectable`` admits a root sampler array element chosen at run time."""
        resource, index = self.resolve(function, operand)
        if resource is None or resource.kind != "sampler":
            return None
        if _uses_nonuniform(operand):
            return "preserved"
        if index is None:
            return (resource,)
        if (
            isinstance(texture_operand, ArrayAccessNode)
            and isinstance(operand, ArrayAccessNode)
            and _signature(texture_operand.index_expr) == _signature(index)
        ):
            # ``texture(t[i], s[i], P)``: element i of the textures is filtered by element i of the samplers,
            # which a host expresses by binding sampler i to the unit of texture i.
            return (resource, _PARALLEL)
        literal = _literal_index(index)
        if literal is not None:
            return (resource, literal)
        if (
            selectable
            and resource.is_root
            and _sampler_array_size(resource) is not None
        ):
            # ``texture(t, s[i], P)``: one combined uniform per element of ``s``, indexed by ``i``.
            return (resource, _SELECTED)
        return _DYNAMIC

    def scan(self):
        # Every sampling operation and helper argument resolves through these
        # scopes. Without a texture, no call can contribute a pair or a retype.
        if not self.texture_resources():
            return
        for function in self.functions:
            for call in _walk(function.body):
                if not isinstance(call, FunctionCallNode):
                    continue
                name = _call_name(call)
                args = call.args
                self.site_calls[id(args)] = call
                if name in _FILTERED_OPS or name in _FETCH_OPS:
                    self.scan_texture_operation(function, call, name, args)
                elif name in self.by_name:
                    callees = [
                        callee
                        for callee in self.by_name[name]
                        if len(callee.parameters) == len(args)
                    ]
                    accepting = [
                        callee
                        for callee in callees
                        if all(
                            self.accepts(callee, parameter, function, argument)
                            for parameter, argument in zip(callee.parameters, args)
                        )
                    ]
                    self.calls += [
                        (function, call, callee) for callee in accepting or callees
                    ]

    def accepts(self, callee, parameter, caller, argument):
        """Whether an overload's parameter can take the texture or sampler that a call passes."""
        declared = self.scopes[id(callee)].get(parameter.name)
        passed, _index = self.resolve(caller, argument)
        if declared is None or passed is None:
            return True
        return declared.kind == passed.kind and (
            declared.kind == "sampler" or declared.image_type == passed.image_type
        )

    def scan_texture_operation(self, function, call, name, args):
        if not args:
            return
        texture, _ = self.resolve(function, args[0])
        if texture is None or texture.kind != "texture":
            return
        sampler = (
            self.sampler_source(function, args[1], args[0], selectable=True)
            if len(args) > 1
            else None
        )
        if sampler == "preserved" or (sampler is None and _uses_nonuniform(args[0])):
            texture.preserved = True
            return
        if name in _FETCH_OPS:
            key = (_FETCH, False)
        elif texture.is_multisample_type:
            # A multisample texture has no sampler state to pair with: the target refuses the filtered operation.
            return
        elif sampler is None:
            # The texture's own sampler state: its declared type already says whether it compares.
            key = (_OWN, texture.is_shadow_type)
        elif name in TEXTURE_QUERY_LOD_INTRINSIC_NAMES:
            # A level-of-detail query reads the sampler's filters and LOD clamps and accepts either type.
            key = (sampler, None)
        else:
            key = (sampler, name in _COMPARE_OPS)
        if _is_selected(key):
            texture.selected_indices[id(call.args), 0] = args[1].index_expr
        texture.add_site(key, call.args, 0)

    def propagate(self):
        """Carry each helper parameter's pairs to the operands its callers pass, until nothing changes."""
        changed = True
        while changed:
            changed = False
            for caller, call, callee in self.calls:
                callee_scope = self.scopes[id(callee)]
                for index, parameter in enumerate(callee.parameters):
                    resource = callee_scope.get(parameter.name)
                    if resource is None or resource.kind != "texture":
                        continue
                    changed |= self.propagate_parameter(
                        caller, call, callee, index, resource
                    )

    def propagate_parameter(self, caller, call, callee, index, parameter):
        argument = call.args[index]
        texture, _ = self.resolve(caller, argument)
        if texture is None or texture.kind != "texture":
            return False
        changed = False
        if texture not in parameter.arguments:
            parameter.arguments.append(texture)
        if parameter.preserved and not texture.preserved:
            texture.preserved = True
            changed = True
        for key in parameter.keys:
            mapped = self.map_key(caller, call, callee, key, argument)
            if _is_selected(mapped) and mapped != key:
                position = self.sampler_position(callee, key[0][0])
                texture.selected_indices[id(call.args), index] = call.args[
                    position
                ].index_expr
            changed |= texture.add_site(mapped, call.args, index)
        return changed

    def bind_sampler_parameters(self):
        """Record, for each helper sampler parameter, the sampler sources its callers pass."""
        changed = True
        while changed:
            changed = False
            for caller, call, callee in self.calls:
                callee_scope = self.scopes[id(callee)]
                for index, parameter in enumerate(callee.parameters):
                    resource = callee_scope.get(parameter.name)
                    if resource is None or resource.kind != "sampler":
                        continue
                    source = self.sampler_source(caller, call.args[index])
                    if source in (None, "preserved"):
                        sources = [_DYNAMIC]
                    elif source[0] is not _DYNAMIC[0] and not source[0].is_root:
                        sources = list(source[0].reaching)
                    else:
                        sources = [source]
                    for item in sources:
                        if item not in resource.reaching:
                            resource.reaching.append(item)
                            changed = True

    def root_sampler_key(self, key):
        """A root texture's pair with a helper's sampler parameter, as the one sampler its callers bind."""
        source, shadow = key
        if source in (_OWN, _FETCH, _DYNAMIC) or source[0].is_root:
            return key
        reaching = source[0].reaching
        if not reaching:
            # No call binds the parameter: the helper never runs with this texture.
            return None
        if len(reaching) > 1 and _DYNAMIC not in reaching:
            return (("several", source[0]), shadow)
        if len(reaching) != 1 or reaching[0] == _DYNAMIC:
            return (_DYNAMIC, shadow)
        bound = reaching[0]
        if len(source) == 2:
            bound = (bound[0], source[1]) if len(bound) == 1 else _DYNAMIC
        return (bound, shadow)

    @staticmethod
    def sampler_position(callee, sampler):
        return next(
            index
            for index, parameter in enumerate(callee.parameters)
            if parameter.name == sampler.name
        )

    def map_key(self, caller, call, callee, key, texture_operand):
        source, shadow = key
        if len(source) == 2 and isinstance(source[0], _Resource):
            resource, literal = source
        elif len(source) == 1 and isinstance(source[0], _Resource):
            resource, literal = source[0], None
        else:
            return key
        if resource.is_root:
            return key
        if resource.function is not callee:
            return (_DYNAMIC, shadow)
        mapped = self.sampler_source(
            caller,
            call.args[self.sampler_position(callee, resource)],
            texture_operand,
            selectable=literal is None,
        )
        if mapped in (None, "preserved"):
            return (_DYNAMIC, shadow)
        if literal is not None:
            if len(mapped) != 1:
                return (_DYNAMIC, shadow)
            mapped = (mapped[0], literal)
        return (mapped, shadow)

    # Native texture types ---------------------------------------------------------------------------------------

    # Parameters per pair ----------------------------------------------------------------------------------------

    def split_parameters(self):
        """Give helpers one texture parameter per pair where they need several; whether anything changed.

        A module texture that a helper samples through its own sampler parameter becomes a parameter as well, when the
        callers pass different samplers. Callers are analyzed again afterwards, as their operands now have more pairs.
        """
        changed = False
        for texture in self.texture_resources():
            if texture.preserved:
                continue
            changed |= (
                self.pass_module_texture(texture)
                if texture.is_root
                else self.split_texture_parameter(texture)
            )
        return changed

    def pass_module_texture(self, texture):
        if _is_unsized(_type_of(texture.node)):
            return False
        sites = {}
        for key, operands, slot in texture.sites:
            source = key[0]
            if source in (_OWN, _FETCH, _DYNAMIC) or source[0].is_root:
                continue
            bound = self.root_sampler_key(key)
            if bound is None or (bound[0] != _DYNAMIC and bound[0][0] != "several"):
                continue
            sites.setdefault(id(source[0]), (source[0], []))[1].append((operands, slot))
        changed = False
        for sampler, operands in sites.values():
            calls = self.calls_to(sampler.function)
            if calls is None or any(
                self.scopes[id(caller)].get(texture.name) is not texture
                for caller, _call in calls
            ):
                continue
            name = self.variant_name(texture, ((sampler,), False))
            self.add_parameter(
                sampler.function, texture, name, calls, IdentifierNode(texture.name)
            )
            for arguments, slot in operands:
                self.rename_operand(arguments, slot, name)
            changed = True
        return changed

    def split_texture_parameter(self, texture):
        self.normalize_keys(texture)
        filtered = [key for key in texture.keys if key[0] != _FETCH]
        if any(key[0] == _DYNAMIC or _is_selected(key) for key in filtered):
            return False
        plain = [key for key in filtered if not key[1]]
        groups = [[key] for key in filtered]
        if (_FETCH, False) in texture.keys:
            # A texel fetch reads any non-shadow uniform of the texture.
            home = groups[filtered.index(plain[0])] if plain else []
            home.append((_FETCH, False))
            if not plain:
                groups.append(home)
        calls = self.calls_to(texture.function)
        if len(groups) < 2 or calls is None:
            return False
        slots = [(id(operands), slot) for _key, operands, slot in texture.sites]
        if len(set(slots)) != len(slots):
            # A callee still needs several pairs of the operand: it is split first.
            return False
        position = self.sampler_position(texture.function, texture)
        if not all(_repeatable(call.args[position]) for _caller, call in calls):
            return False
        for group in groups[1:]:
            name = self.variant_name(texture, group[0])
            self.add_parameter(texture.function, texture, name, calls, position)
            for key, operands, slot in texture.sites:
                if key in group:
                    self.rename_operand(operands, slot, name)
        return True

    def calls_to(self, function):
        """Every ``(caller, call)`` of ``function``, or ``None`` where another overload could be meant."""
        calls = [
            (caller, call) for caller, call, callee in self.calls if callee is function
        ]
        ids = {id(call) for _caller, call in calls}
        if any(
            id(call) in ids and callee is not function
            for _caller, call, callee in self.calls
        ):
            return None
        return calls

    def add_parameter(self, function, texture, name, calls, argument):
        """Append a parameter like ``texture``; calls pass ``argument``, a node or the position of one to repeat."""
        function.parameters.append(
            ParameterNode(name=name, param_type=deepcopy(_type_of(texture.node)))
        )
        for _caller, call in calls:
            value = call.args[argument] if isinstance(argument, int) else argument
            arguments = getattr(call, "arguments", None)
            call.args.append(deepcopy(value))
            if isinstance(arguments, list) and arguments is not call.args:
                arguments.append(call.args[-1])

    def rename_operand(self, operands, slot, name):
        self.rename_site(operands, slot, name)
        arguments = getattr(self.site_calls.get(id(operands)), "arguments", None)
        if isinstance(arguments, list) and arguments is not operands:
            arguments[slot] = operands[slot]

    def texture_resources(self):
        resources, seen = [], set()
        for function in self.functions:
            for resource in self.scopes[id(function)].values():
                if resource.kind == "texture" and id(resource) not in seen:
                    seen.add(id(resource))
                    resources.append(resource)
        for scope in self.scopes.values():
            for resource in scope.values():
                if resource.kind == "texture" and id(resource) not in seen:
                    seen.add(id(resource))
                    resources.append(resource)
        return resources

    @staticmethod
    def compares(resource):
        return any(key[1] and key[0] != _FETCH for key in resource.keys)

    @staticmethod
    def shadow_capable(base):
        return base in _SHADOW_OF

    def read_as_plain(self, retypes):
        """Spell the depth textures of ``retypes`` that a use without a comparison reads as colour textures.

        A texture that is passed on has the type of the parameters it reaches, in both directions.
        """
        depth = {resource for resource, base in retypes.items() if base in _PLAIN_OF}
        plain = {r for r in depth if not all(key[1] for key in r.keys)}
        links = [(r, a) for r in retypes for a in r.arguments if a in retypes]
        plain |= retypes.keys() - depth
        changed = True
        while changed:
            changed = False
            for pair in links:
                if (pair[0] in plain) != (pair[1] in plain):
                    plain.update(pair)
                    changed = True
        for resource in depth & plain:
            retypes[resource] = _PLAIN_OF[retypes[resource]]

    def texture_retypes(self, depth_for_compares, plain_for_reads=False):
        """``{resource: combined base type}`` for every texture whose spelling changes."""
        retypes = {}
        resources = self.texture_resources()
        for resource in resources:
            if resource.base_type not in _SEPARATE_TO_COMBINED:
                continue
            sampled = [key for key in resource.keys if key[0] != _FETCH]
            base = _SEPARATE_TO_COMBINED[resource.base_type]
            if (
                sampled
                and all(key[1] for key in sampled)
                and len(sampled) == len(resource.keys)
                and self.shadow_capable(base)
            ):
                base = _SHADOW_OF[base]
            retypes[resource] = base
        if plain_for_reads:
            self.read_as_plain(retypes)
        if not depth_for_compares:
            return retypes
        depth = {}
        for resource in resources:
            base = retypes.get(resource, resource.base_type)
            if resource.is_root and self.compares(resource):
                depth[id(resource)] = self.shadow_capable(base) or base in _PLAIN_OF
                if not depth[id(resource)]:
                    self.refuse(
                        f"texture {self.resource_label(resource)} of type {resource.base_type} is "
                        "depth-compared, which needs a depth texture type"
                    )
        for resource in resources:
            base = retypes.get(resource, resource.base_type)
            wants_depth = (
                depth.get(id(resource))
                if resource.is_root
                else self.parameter_depth(resource, depth, ())
            )
            if wants_depth and self.shadow_capable(base):
                retypes[resource] = _SHADOW_OF[base]
        return retypes

    def parameter_depth(self, parameter, depth, visiting):
        """Whether the textures callers pass to a helper parameter are depth textures; refuses a mix."""
        if id(parameter) in visiting:
            return False
        kinds = set()
        for argument in parameter.arguments:
            if argument.is_root:
                kinds.add(
                    bool(depth.get(id(argument))) or argument.base_type in _PLAIN_OF
                )
            else:
                kinds.add(
                    self.parameter_depth(argument, depth, visiting + (id(parameter),))
                )
        if self.compares(parameter):
            kinds.add(True)
        if len(kinds) > 1 and not getattr(parameter, "refused_mix", False):
            parameter.refused_mix = True
            self.refuse(
                f"texture {self.resource_label(parameter)} receives both depth and colour textures; "
                "one parameter type cannot take both, so the target needs a copy of the function per texture type"
            )
        return True in kinds

    # Lowering ---------------------------------------------------------------------------------------------------

    def resource_label(self, resource):
        if resource.is_root:
            return f"'{resource.name}'"
        return f"parameter '{resource.name}' of '{resource.function.name}'"

    def lower(self):
        textures = []
        seen = set()
        for function in self.functions:
            for resource in self.scopes[id(function)].values():
                if resource.kind == "texture" and id(resource) not in seen:
                    seen.add(id(resource))
                    textures.append(resource)
        for resource in textures:
            if not resource.preserved:
                self.lower_texture(resource)
        return self.ast

    def normalize_keys(self, resource):
        """Resolve sampler parameters of root textures and give LOD queries the pair of their sampler."""
        sites = [
            (self.root_sampler_key(key) if resource.is_root else key, operands, slot)
            for key, operands, slot in resource.sites
        ]
        sites = [site for site in sites if site[0] is not None]
        typed = [key for key, _operands, _slot in sites if key[1] is not None]

        def settle(key):
            if key[1] is not None:
                return key
            match = next((item for item in typed if item[0] == key[0]), None)
            return match or (key[0], resource.is_shadow_type)

        resource.sites = [
            (settle(key), operands, slot) for key, operands, slot in sites
        ]
        resource.keys = []
        for key, _operands, _slot in resource.sites:
            resource.add_key(key)

    def lower_texture(self, resource):
        self.normalize_keys(resource)
        filtered = [key for key in resource.keys if key[0] != _FETCH]
        several = [source[1] for source, _ in filtered if source[0] == "several"]
        if several:
            parameter = several[0]
            self.refuse(
                f"texture {self.resource_label(resource)} is sampled through sampler parameter "
                f"'{parameter.name}' of '{parameter.function.name}', which its callers bind to several "
                "samplers; OpenGL needs a specialized copy of the function per sampler"
            )
            return
        if any(source == _DYNAMIC for source, _shadow in filtered) or any(
            _is_selected(key)
            and not (
                resource.is_root
                and all(
                    (id(operands), slot) in resource.selected_indices
                    for site_key, operands, slot in resource.sites
                    if site_key == key
                )
            )
            for key in filtered
        ):
            self.refuse(
                f"texture {self.resource_label(resource)} is sampled through a sampler selected at run time; "
                "OpenGL binds one sampler state to each texture unit"
            )
            return
        variants = self.variant_keys(resource, filtered)
        if variants is None:
            return
        if resource.is_root:
            self.lower_root(resource, variants)
        else:
            self.retype(resource.node, resource, variants[0][1])

    def variant_keys(self, resource, filtered):
        """``[(key, shadow)]`` per uniform the texture needs; the first keeps the declaration."""
        needs_fetch = any(key[0] == _FETCH for key in resource.keys)
        plain = [key for key in filtered if not key[1]]
        shadow = [key for key in filtered if key[1]]
        if not resource.is_root:
            if len(filtered) > 1:
                self.refuse(
                    f"texture {self.resource_label(resource)} is sampled through {len(filtered)} sampler "
                    "states; OpenGL needs one combined sampler parameter per pair"
                )
                return None
            if filtered and filtered[0][1] and needs_fetch:
                self.refuse(
                    f"texture {self.resource_label(resource)} is both depth-compared and texel-fetched; "
                    "OpenGL needs a shadow and a non-shadow sampler parameter"
                )
                return None
            key = filtered[0] if filtered else (_FETCH, False)
            return [(key, key[1])]
        # The declaration's own sampler state stays on its uniform; explicit pairs follow in first-use order, and
        # pairs with a sampler selected at run time (arrays of combined uniforms) after those.
        ordered = sorted(
            plain + shadow, key=lambda key: (key[0] != _OWN, _is_selected(key))
        )
        if not ordered:
            return [((_FETCH, False), False)]
        if (not plain and needs_fetch) or _is_selected(ordered[0]):
            # The declaration stays a single non-shadow uniform, for texel fetches or bound without a sampler.
            ordered.insert(0, (_FETCH, False))
        return [(key, key[1]) for key in ordered]

    def combined_type(self, resource, shadow):
        """The combined GLSL type of a texture read through a plain or (``shadow``) a comparison sampler."""
        base = resource.base_type
        if base in _SEPARATE_TO_COMBINED:
            base = _SEPARATE_TO_COMBINED[base]
        plain = _PLAIN_OF[base] if base in _PLAIN_OF else base
        if not shadow:
            return plain
        if plain in _SHADOW_OF:
            return _SHADOW_OF[plain]
        self.refuse(
            f"texture {self.resource_label(resource)} of type {resource.base_type} cannot take a depth "
            "comparison in GLSL"
        )
        return None

    def retype(self, node, resource, shadow):
        if resource.base_type not in _SEPARATE_TO_COMBINED and not any(
            key[0] not in (_OWN, _FETCH) for key in resource.keys
        ):
            # Sampled only through its own state (or fetched): the declaration is the source's.
            return
        base = self.combined_type(resource, shadow)
        if base is not None and base != _base_type_name(_type_of(node)):
            _set_type(node, _with_base_type(_type_of(node), base))

    def lower_root(self, resource, variants):
        names = {variants[0][0]: resource.name}
        primary_key = variants[0][0]
        for key, shadow in variants[1:]:
            names[key] = self.variant_name(resource, key)
            clone = deepcopy(resource.node)
            clone.name = names[key]
            clone.attributes = [
                attribute
                for attribute in getattr(clone, "attributes", []) or []
                if str(getattr(attribute, "name", "")).lower()
                not in _BINDING_ATTRIBUTES
            ]
            self.retype(clone, resource, shadow)
            if _is_selected(key):
                # Element i of the copy is the texture combined with element i of the sampler array.
                sampler_type = _type_of(key[0][0].node)
                _set_type(clone, self.selected_type(_type_of(clone), sampler_type))
            # After every declaration, so that the units the emitter assigns to the source's resources stay put.
            resource.container.append(clone)
        self.retype(resource.node, resource, variants[0][1])
        for key, operands, slot in resource.sites:
            name = names.get(key, names[primary_key])
            if _is_selected(key):
                index = deepcopy(resource.selected_indices[id(operands), slot])
                operands[slot] = self.selected_element(
                    resource, name, index, operands[slot]
                )
            else:
                self.rename_site(operands, slot, name)
            call = self.site_calls.get(id(operands))
            arguments = getattr(call, "arguments", None)
            if isinstance(arguments, list) and arguments is not operands:
                arguments[slot] = operands[slot]
        for key, shadow in variants:
            record = self.record(resource, key, names[key], shadow)
            self.pairs.append(record)
            if len(variants) > 1:
                self.records.append(record)

    def selected_type(self, texture_type, sampler_type):
        """The type of the pairs of a texture, or of an array of textures, with every element of a sampler array."""
        inner = self.flat_extent(texture_type)
        if inner is None:
            return ArrayType(texture_type, deepcopy(sampler_type.size))
        return ArrayType(texture_type.element_type, inner * _literal_size(sampler_type))

    def selected_element(self, resource, name, index, operand):
        """The pair of the texture ``operand`` with element ``index`` of the sampler array."""
        if not isinstance(operand, ArrayAccessNode):
            return ArrayAccessNode(IdentifierNode(name), index)
        inner = self.flat_extent(_type_of(resource.node))
        if inner is None:
            # The copy of a texture array holds one array per sampler.
            return ArrayAccessNode(
                ArrayAccessNode(IdentifierNode(name), index), operand.index_expr
            )
        first = BinaryOpNode(
            call("int", [index]), "*", LiteralNode(inner, PrimitiveType("int"))
        )
        return ArrayAccessNode(
            IdentifierNode(name),
            BinaryOpNode(first, "+", call("int", [operand.index_expr])),
        )

    def flat_extent(self, texture_type):
        """The size of an array of textures whose pairs share one dimension, as GLSL ES 3.00 needs, or ``None``."""
        if self.target != "WebGL" or not isinstance(texture_type, ArrayType):
            return None
        return _literal_size(texture_type)

    def variant_name(self, resource, key):
        source, shadow = key
        if source in (_OWN, _FETCH):
            suffix = source[0]
        else:
            suffix = source[0].name
            if len(source) == 2 and source[1] not in (_PARALLEL, _SELECTED):
                suffix = f"{suffix}_{source[1]}"
        base = f"{resource.name}_{suffix}"
        if shadow:
            base = f"{base}_shadow" if f"{base}" in self.taken_names else base
        name = base
        counter = 2
        while name in self.taken_names:
            name = f"{base}_{counter}"
            counter += 1
        self.taken_names.add(name)
        return name

    @staticmethod
    def rename_site(arguments, slot, name):
        operand = arguments[slot]
        if isinstance(operand, ArrayAccessNode):
            replacement = copy(operand)
            replacement.array_expr = replacement.array = IdentifierNode(name)
            arguments[slot] = replacement
        elif isinstance(operand, IdentifierNode) and operand.name != name:
            arguments[slot] = IdentifierNode(name)

    @staticmethod
    def record(resource, key, name, shadow):
        source = key[0]
        record = {"uniform": name, "texture": resource.name, "shadow": bool(shadow)}
        if source == _FETCH:
            record["sampler"] = None
        elif source == _OWN:
            record["sampler"] = resource.name
        else:
            record["sampler"] = source[0].name
            if len(source) == 2 and source[1] == _PARALLEL:
                record["elementwise"] = True
            elif len(source) == 2 and source[1] == _SELECTED:
                # The uniform is an array: element i is the texture bound with element i of the samplers.
                record["samplerArray"] = True
            elif len(source) == 2:
                record["samplerIndex"] = source[1]
        return record


def lower_combined_sampler_pairs(ast, target):
    """Return ``(ast, records)``: ``ast`` with one combined uniform per (texture, sampler state) pair.

    ``target`` is the label refusals are reported under (``"OpenGL"``, ``"WebGL"``). The caller's AST is not
    mutated. ``records`` describe the uniforms of every texture that was split, for
    :func:`with_combined_sampler_header`.
    """
    if not isinstance(ast, ASTNode) or not hasattr(ast, "global_variables"):
        return ast, []
    survey = _Lowering(ast, target)
    survey.collect()
    if not survey.has_separate_resources():
        if not _has_separate_types(ast, _MEMBER_TYPE):
            return ast, []
        ast = deepcopy(ast)
        _combine_remaining_separate_types(ast, _MEMBER_TYPE)
        return ast, []
    ast = deepcopy(ast)
    while True:
        lowering = _Lowering(ast, target)
        lowering.collect()
        lowering.collect_taken_names()
        lowering.scan()
        lowering.propagate()
        lowering.bind_sampler_parameters()
        if not lowering.split_parameters():
            break
    lowered = lowering.lower()
    # Struct members are not resources the pairing tracks: a member texture is declared combined, and its
    # explicit samplers are dropped at the use sites as for any combined texture.
    _combine_remaining_separate_types(lowered, _MEMBER_TYPE)
    annotations = getattr(lowered, "annotations", None)
    if isinstance(annotations, dict):
        annotations[COMBINED_SAMPLER_PAIRS] = list(lowering.pairs)
    return lowered, lowering.records


def _surveyed(ast, target):
    survey = _Lowering(ast, target)
    survey.collect()
    survey.scan()
    survey.propagate()
    return survey


def canonicalize_separate_textures(
    ast, target=None, depth_for_compares=False, plain_for_reads=False
):
    """Return ``ast`` with separate texture types spelled as the combined CrossGL type of the same image.

    HLSL and MSL textures are separate objects whatever CrossGL spelling they come from: ``sampler2D`` with
    explicit samplers is how the HLSL and MSL importers write ``Texture2D`` and ``texture2d``. A ``texture2D``
    (Vulkan GLSL, SPIR-V) therefore emits as the same native texture, and as the depth texture (``sampler2DShadow``)
    when every sample of it is a depth comparison, as the HLSL importer infers.

    ``depth_for_compares`` (MSL, whose ``sample_compare`` exists only on ``depth2d`` and friends) also declares a
    colour texture that any operation depth-compares as the depth texture, with its helper parameters; plain reads
    of it widen the scalar depth back to ``(d, 0, 0, 1)``. A function whose parameter receives both depth and colour
    textures gets a copy for the depth textures.

    ``plain_for_reads`` (Slang, whose ``Texture2D`` has the comparisons too) declares a depth texture that is also
    sampled, gathered or fetched without a comparison as the colour texture, whose reads return four components.
    The caller's AST is not mutated.
    """
    if not isinstance(ast, ASTNode) or not hasattr(ast, "global_variables"):
        return ast
    survey = _surveyed(ast, target)
    if depth_for_compares and has_mixed_textures(survey):
        ast = deepcopy(ast)
        while copy_function_of_mixed_textures(_surveyed(ast, target)):
            pass
        survey = _surveyed(ast, target)
    retypes = survey.texture_retypes(depth_for_compares, plain_for_reads)
    if not retypes and not _has_separate_types(ast):
        return ast
    lowering = _surveyed(deepcopy(ast), target)
    retypes = lowering.texture_retypes(depth_for_compares, plain_for_reads)
    for resource, base in retypes.items():
        _set_type(resource.node, _with_base_type(_type_of(resource.node), base))
    _combine_remaining_separate_types(lowering.ast)
    return lowering.ast


_TYPE_ATTRIBUTES = ("var_type", "param_type", "member_type", "return_type")
_MEMBER_TYPE = ("member_type",)


def _has_separate_types(ast, attributes=_TYPE_ATTRIBUTES):
    return any(
        _base_type_name(getattr(node, attribute, None)) in _SEPARATE_TO_COMBINED
        for node in _walk(ast)
        for attribute in attributes
        if getattr(node, attribute, None) is not None
    )


def separate_texture_names(ast):
    """The names ``ast`` declares with a separate texture type (``texture2D``, not ``sampler2D``)."""
    return {
        node.name
        for node in _walk(ast)
        if getattr(node, "name", None)
        and any(
            _base_type_name(getattr(node, attribute, None)) in _SEPARATE_TO_COMBINED
            for attribute in _TYPE_ATTRIBUTES
        )
    }


def _combine_remaining_separate_types(ast, attributes=_TYPE_ATTRIBUTES):
    """Spell every separate texture type the survey does not track (struct members, locals, results) as combined.

    A struct member's or a local's texture is the same native texture as a module resource of its type; the depth
    variant (``texture2DShadow``) already says whether it is a depth texture.
    """
    for node in _walk(ast):
        for attribute in attributes:
            type_node = getattr(node, attribute, None)
            if type_node is None:
                continue
            base = _base_type_name(type_node)
            if base in _SEPARATE_TO_COMBINED:
                setattr(
                    node,
                    attribute,
                    _with_base_type(type_node, _SEPARATE_TO_COMBINED[base]),
                )


def with_combined_sampler_header(source, records):
    """Prefix the artifact with the combined-sampler pairs a host binds, when any texture was split.

    GLSL ES (WebGL 2) requires ``#version`` before any comment (GLSL ES 3.00 section 3.4), so an ES artifact
    carries no header; its pairs still follow the ``<texture>_<sampler>`` naming.
    """
    if not records:
        return source
    first_line = source.lstrip("\n").split("\n", 1)[0].split("//", 1)[0].split()
    if first_line[:1] == ["#version"] and first_line[-1:] == ["es"]:
        return source
    payload = {"schemaVersion": 1, "pairs": records}
    header = COMBINED_SAMPLER_PREFIX + json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    )
    return with_artifact_contract_header(source, header)
