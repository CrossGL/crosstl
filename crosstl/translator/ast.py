"""Canonical CrossGL abstract syntax tree node definitions."""

from copy import deepcopy
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Union

from .ast_copy import node_deepcopy
from .cooperative_matrix import (
    get_cooperative_matrix_fragment_mapping,
    has_cooperative_matrix_fragment_mapping,
)
from .refusals import CrossGLRefusal


class ASTNode:
    """Base class for all AST nodes with common functionality."""

    def __init__(self, source_location=None, annotations=None):
        self.source_location = source_location
        self.annotations = annotations or {}
        self.parent = None

    # The same copy as ``copy.deepcopy``'s default protocol, built directly (:mod:`.ast_copy`).
    __deepcopy__ = node_deepcopy

    def accept(self, visitor):
        """Dispatch this node to a visitor method named for its class."""
        method_name = f"visit_{self.__class__.__name__}"
        method = getattr(visitor, method_name, visitor.generic_visit)
        return method(self)

    def add_annotation(self, key: str, value: Any):
        """Attach backend or analysis metadata to this node."""
        self.annotations[key] = value

    def get_annotation(self, key: str, default=None):
        """Return an annotation value, or a default when it is absent."""
        return self.annotations.get(key, default)

    def child_nodes(self):
        """Yield direct structural AST children, excluding metadata backlinks.

        Several nodes keep one child under two field names (``ArrayAccessNode.array`` and ``array_expr``,
        ``AssignmentNode.target`` and ``left``). Such a child is yielded once, so a visitor that acts on every child
        does not evaluate it twice: ``vals[k++]`` increments ``k`` once.
        """
        # The children are collected eagerly into one list: nested ``yield from``
        # generators made every child pass through one frame per container level,
        # and this method runs for every node of every structural walk.
        return iter(_child_node_list(self))

    def walk(self):
        """Yield this node and all structural descendants once."""
        visited = set()
        stack = [self]

        while stack:
            node = stack.pop()
            node_id = id(node)
            if node_id in visited:
                continue
            visited.add(node_id)
            yield node

            children = _child_node_list(node)
            if children:
                children.reverse()
                stack.extend(children)

    def bind_parent_links(self, parent=None):
        """Set parent links for this structural subtree and return ``self``."""
        visited = set()
        stack = [(self, parent)]

        while stack:
            node, parent_node = stack.pop()
            node_id = id(node)
            if node_id in visited:
                continue
            visited.add(node_id)
            node.parent = parent_node

            children = list(node.child_nodes())
            stack.extend((child, node) for child in reversed(children))

        return self


AST_CHILD_FIELD_EXCLUSIONS = frozenset({"annotations", "parent", "source_location"})


_AST_CHILD_CONTAINERS = (list, tuple, dict, set)


# How a structural walk treats a field value, decided once per concrete type. The walks run for every node of
# every rule pass and generator, and one dictionary lookup on ``type(value)`` replaces a chain of ``isinstance``
# checks. A value's kind depends only on the classes of its type, so the answer for one value holds for every
# value of that type.
FIELD_LEAF = 0
FIELD_NODE = 1
FIELD_LIST = 2
FIELD_STAGES = 3
FIELD_DICT = 4
FIELD_TUPLE = 5
FIELD_SET = 6
FIELD_KINDS = {
    type(None): FIELD_LEAF,
    str: FIELD_LEAF,
    int: FIELD_LEAF,
    bool: FIELD_LEAF,
}


class NodeFacts(dict):
    """What an analysis found out about a node, such as the range of each variable there, kept in one of its fields.

    It holds names and numbers and no nodes, so the walks over a program pass it by.
    """

    __slots__ = ()

    def __deepcopy__(self, memo):
        return NodeFacts(self)


FIELD_KINDS[NodeFacts] = FIELD_LEAF


def field_kind(value):
    """The structural kind (``FIELD_*``) of a field value, cached per type in :data:`FIELD_KINDS`.

    The checks run in this order, so a ``StageMap`` is a stage map rather than a dictionary.
    """
    value_type = type(value)
    kind = FIELD_KINDS.get(value_type)
    if kind is not None:
        return kind
    if isinstance(value, ASTNode):
        kind = FIELD_NODE
    elif isinstance(value, list):
        kind = FIELD_LIST
    elif isinstance(value, StageMap):
        kind = FIELD_STAGES
    elif isinstance(value, dict):
        kind = FIELD_DICT
    elif isinstance(value, tuple):
        kind = FIELD_TUPLE
    elif isinstance(value, set):
        kind = FIELD_SET
    else:
        kind = FIELD_LEAF
    FIELD_KINDS[value_type] = kind
    return kind


def _child_node_list(node):
    """A new list of ``node``'s direct structural children, in :meth:`ASTNode.child_nodes` order."""
    children = []
    # Unary and binary nodes account for most walks. Retain their fields
    # by identity, and record ids only for additional distinct fields.
    first = second = None
    yielded = None
    kinds = FIELD_KINDS
    # Each node can gain or lose fields. Read its current items in order without
    # building a layout tuple or retaining field names after the walk.
    exclusions = AST_CHILD_FIELD_EXCLUSIONS
    for field_name, value in node.__dict__.items():
        if value is None or field_name in exclusions:
            continue
        # Expressions and container subclasses need not have a Python
        # truth value. Only skip known scalar text and empty plain lists.
        value_type = type(value)
        if value_type is str or (value_type is list and not value):
            continue
        kind = kinds.get(value_type)
        if kind is None:
            kind = field_kind(value)
        if kind == FIELD_LEAF:
            continue
        if first is None:
            first = value
        elif value is first:
            continue
        elif second is None:
            second = value
        elif value is second:
            continue
        else:
            value_id = id(value)
            if yielded is None:
                yielded = set()
            elif value_id in yielded:
                continue
            yielded.add(value_id)
        if kind == FIELD_NODE:
            children.append(value)
        elif kind == FIELD_LIST or kind == FIELD_TUPLE:
            for item in value:
                if isinstance(item, ASTNode):
                    children.append(item)
                elif isinstance(item, _AST_CHILD_CONTAINERS):
                    _append_ast_child_nodes(item, children)
        else:
            _append_ast_child_nodes(value, children)
    return children


def _append_ast_child_nodes(value, children):
    """Append the ASTNode children of a nested structural field value, in order."""
    if isinstance(value, ASTNode):
        children.append(value)
        return
    if not isinstance(value, _AST_CHILD_CONTAINERS):
        return

    # Track the active path only. The same list in two siblings must still
    # contribute its children twice, in the order of the original iterators.
    stack = [(value, _container_items(value))]
    active = {id(value)}
    while stack:
        container, items = stack[-1]
        for item in items:
            if isinstance(item, ASTNode):
                children.append(item)
            elif isinstance(item, _AST_CHILD_CONTAINERS):
                if id(item) in active:
                    raise RecursionError("cycle in AST child containers")
                active.add(id(item))
                stack.append((item, _container_items(item)))
                break
        else:
            active.remove(id(container))
            stack.pop()


def _container_items(value):
    return iter(value.values() if isinstance(value, dict) else value)


def iter_ast_child_nodes(value):
    """Yield ASTNode children from a nested structural field value."""
    children = []
    _append_ast_child_nodes(value, children)
    return iter(children)


class TypeNode(ASTNode):
    """Base class for all type representations."""


class ResourceMemoryQualifierNode(ASTNode):
    """A resource-memory qualifier with an optional visibility scope."""

    def __init__(self, kind: str, scope: Optional[str] = None, **kwargs):
        super().__init__(**kwargs)
        self.kind = str(kind).lower()
        self.scope = str(scope).lower() if scope is not None else None

    @property
    def name(self):
        """Expose the qualifier kind through the common metadata name API."""
        return self.kind

    def __str__(self):
        if self.scope is not None:
            return f"{self.kind}({self.scope})"
        return self.kind

    def __repr__(self):
        return (
            "ResourceMemoryQualifierNode(" f"kind={self.kind!r}, scope={self.scope!r})"
        )


class PrimitiveType(TypeNode):
    """Primitive types (int, float, bool, etc.)."""

    def __init__(self, name: str, size_bits: Optional[int] = None, **kwargs):
        super().__init__(**kwargs)
        self.name = name
        self.size_bits = size_bits

    def __repr__(self):
        return f"PrimitiveType(name={self.name}, size_bits={self.size_bits})"


class VectorType(TypeNode):
    """Vector types (vec2, vec3, vec4, float3, etc.)."""

    def __init__(self, element_type: TypeNode, size: int, **kwargs):
        super().__init__(**kwargs)
        self.element_type = element_type
        self.size = size

    def __repr__(self):
        return f"VectorType(element_type={self.element_type}, size={self.size})"


class MatrixType(TypeNode):
    """Matrix types (mat4, float4x4, etc.)."""

    def __init__(self, element_type: TypeNode, rows: int, cols: int, **kwargs):
        super().__init__(**kwargs)
        self.element_type = element_type
        self.rows = rows
        self.cols = cols

    def __repr__(self):
        return f"MatrixType(element_type={self.element_type}, rows={self.rows}, cols={self.cols})"


class CooperativeMatrixType(TypeNode):
    """A matrix value distributed across an execution scope."""

    UNSPECIFIED_FRAGMENT_CONTRACT = "unspecified"
    COMPLETE_FRAGMENT_LAYOUTS = frozenset({"dense", "metal_thread_elements"})

    def __init__(
        self,
        element_type: TypeNode,
        rows: Union[int, ASTNode],
        cols: Union[int, ASTNode],
        scope: str = "subgroup",
        use: str = "unspecified",
        layout: str = "unspecified",
        fragment_layout: Optional[str] = None,
        subgroup_size: Optional[Union[int, ASTNode]] = None,
        elements_per_lane: Optional[Union[int, ASTNode]] = None,
        fragment_provenance: Optional[str] = None,
        fragment_mapping: Optional[str] = None,
        fragment_mapping_provenance: Optional[str] = None,
        spirv_variant: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.element_type = element_type
        self.rows = rows
        self.cols = cols
        self.scope = scope
        self.use = use
        self.layout = layout
        self.fragment_layout = (
            None
            if fragment_layout == self.UNSPECIFIED_FRAGMENT_CONTRACT
            else fragment_layout
        )
        self.subgroup_size = subgroup_size
        self.elements_per_lane = elements_per_lane
        self.fragment_provenance = (
            None
            if fragment_provenance == self.UNSPECIFIED_FRAGMENT_CONTRACT
            else fragment_provenance
        )
        self.fragment_mapping = (
            None
            if fragment_mapping == self.UNSPECIFIED_FRAGMENT_CONTRACT
            else fragment_mapping
        )
        self.fragment_mapping_provenance = (
            None
            if fragment_mapping_provenance == self.UNSPECIFIED_FRAGMENT_CONTRACT
            else fragment_mapping_provenance
        )

        self._validate_fragment_contract()

        # Generic aliases keep legacy generators able to preserve the contract.
        if spirv_variant not in (None, "KHR", "NV"):
            raise CrossGLRefusal(
                f"Unknown SPIR-V cooperative matrix variant {spirv_variant!r}"
            )
        if spirv_variant == "NV" and use != "unspecified":
            raise CrossGLRefusal("SPIR-V NV cooperative matrices have no use operand")
        self.spirv_variant = spirv_variant
        prefix = f"spirv_{spirv_variant.lower()}::" if spirv_variant else ""
        self.name = prefix + "CooperativeMatrix"
        self.generic_args = [element_type, rows, cols, scope, use, layout]
        fragment_contract = [
            self.fragment_layout or self.UNSPECIFIED_FRAGMENT_CONTRACT,
            (
                subgroup_size
                if subgroup_size is not None
                else self.UNSPECIFIED_FRAGMENT_CONTRACT
            ),
            (
                elements_per_lane
                if elements_per_lane is not None
                else self.UNSPECIFIED_FRAGMENT_CONTRACT
            ),
            self.fragment_provenance or self.UNSPECIFIED_FRAGMENT_CONTRACT,
            self.fragment_mapping or self.UNSPECIFIED_FRAGMENT_CONTRACT,
            self.fragment_mapping_provenance or self.UNSPECIFIED_FRAGMENT_CONTRACT,
        ]
        while (
            fragment_contract
            and fragment_contract[-1] == self.UNSPECIFIED_FRAGMENT_CONTRACT
        ):
            fragment_contract.pop()
        self.generic_args.extend(fragment_contract)

    def _validate_fragment_contract(self):
        """Reject inconsistent fully concrete dense fragment contracts."""
        for name, value in (
            ("subgroup_size", self.subgroup_size),
            ("elements_per_lane", self.elements_per_lane),
        ):
            if isinstance(value, bool) or (type(value) is int and value <= 0):
                raise CrossGLRefusal(
                    f"CooperativeMatrix {name} must be a positive integer, "
                    f"got {value}"
                )

        if (
            self.fragment_mapping_provenance is not None
            and self.fragment_mapping is None
        ):
            raise CrossGLRefusal(
                "CooperativeMatrix fragment_mapping_provenance requires a "
                "fragment_mapping"
            )
        if self.fragment_mapping is not None and self.fragment_layout is None:
            raise CrossGLRefusal(
                "CooperativeMatrix fragment_mapping requires a fragment_layout"
            )

        dimensions = (
            self.rows,
            self.cols,
            self.subgroup_size,
            self.elements_per_lane,
        )
        if not all(type(value) is int for value in dimensions):
            return

        if (
            self.fragment_layout is not None
            and self.fragment_layout.lower() in self.COMPLETE_FRAGMENT_LAYOUTS
        ):
            matrix_elements = self.rows * self.cols
            distributed_elements = self.subgroup_size * self.elements_per_lane
            if matrix_elements != distributed_elements:
                raise CrossGLRefusal(
                    f"CooperativeMatrix {self.fragment_layout} fragment layout is "
                    "inconsistent: "
                    f"rows={self.rows} * columns={self.cols} produces "
                    f"{matrix_elements} matrix elements, but "
                    f"subgroup_size={self.subgroup_size} * "
                    f"elements_per_lane={self.elements_per_lane} produces "
                    f"{distributed_elements} distributed elements"
                )

        if (
            self.fragment_mapping is None
            or not has_cooperative_matrix_fragment_mapping(self.fragment_mapping)
        ):
            return

        mapping = get_cooperative_matrix_fragment_mapping(
            self.fragment_mapping,
            self.rows,
            self.cols,
            self.subgroup_size,
            self.elements_per_lane,
        )
        if mapping is None:
            raise CrossGLRefusal(
                f"CooperativeMatrix fragment mapping '{self.fragment_mapping}' has "
                "no registered contract for "
                f"rows={self.rows}, columns={self.cols}, "
                f"subgroup_size={self.subgroup_size}, "
                f"elements_per_lane={self.elements_per_lane}"
            )

    def __repr__(self):
        return (
            "CooperativeMatrixType("
            f"element_type={self.element_type}, rows={self.rows}, cols={self.cols}, "
            f"scope={self.scope!r}, use={self.use!r}, layout={self.layout!r}, "
            f"fragment_layout={self.fragment_layout!r}, "
            f"subgroup_size={self.subgroup_size}, "
            f"elements_per_lane={self.elements_per_lane}, "
            f"fragment_provenance={self.fragment_provenance!r}, "
            f"fragment_mapping={self.fragment_mapping!r}, "
            f"fragment_mapping_provenance="
            f"{self.fragment_mapping_provenance!r}, spirv_variant={self.spirv_variant!r})"
        )


class ArrayType(TypeNode):
    """Array types with static or dynamic sizing."""

    def __init__(
        self,
        element_type: TypeNode,
        size: Optional[Union[int, ASTNode]] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.element_type = element_type
        self.size = size  # None for dynamic arrays, int or expression for static

    def __repr__(self):
        return f"ArrayType(element_type={self.element_type}, size={self.size})"


class PointerType(TypeNode):
    """Pointer types for languages that support them."""

    def __init__(
        self,
        pointee_type: TypeNode,
        is_mutable: bool = True,
        address_space: Optional[str] = None,
        access_mode: Optional[str] = None,
        resource_qualifiers: List[ResourceMemoryQualifierNode] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.pointee_type = pointee_type
        self.is_mutable = is_mutable
        self.address_space = address_space
        self.access_mode = access_mode
        self.resource_qualifiers = resource_qualifiers or []

    def __repr__(self):
        return (
            "PointerType("
            f"pointee_type={self.pointee_type}, is_mutable={self.is_mutable}, "
            f"address_space={self.address_space!r}, access_mode={self.access_mode!r}, "
            f"resource_qualifiers={self.resource_qualifiers!r})"
        )


class ReferenceType(TypeNode):
    """Reference types for languages like Rust."""

    def __init__(
        self,
        referenced_type: TypeNode,
        is_mutable: bool = False,
        address_space: Optional[str] = None,
        access_mode: Optional[str] = None,
        resource_qualifiers: List[ResourceMemoryQualifierNode] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.referenced_type = referenced_type
        self.is_mutable = is_mutable
        self.address_space = address_space
        self.access_mode = access_mode
        self.resource_qualifiers = resource_qualifiers or []

    def __repr__(self):
        return (
            "ReferenceType("
            f"referenced_type={self.referenced_type}, is_mutable={self.is_mutable}, "
            f"address_space={self.address_space!r}, access_mode={self.access_mode!r}, "
            f"resource_qualifiers={self.resource_qualifiers!r})"
        )


class FunctionType(TypeNode):
    """Function pointer/reference types."""

    def __init__(self, return_type: TypeNode, param_types: List[TypeNode], **kwargs):
        super().__init__(**kwargs)
        self.return_type = return_type
        self.param_types = param_types

    def __repr__(self):
        return f"FunctionType(return_type={self.return_type}, param_types={self.param_types})"


class GenericType(TypeNode):
    """Generic/template type parameters."""

    def __init__(self, name: str, constraints: List[TypeNode] = None, **kwargs):
        super().__init__(**kwargs)
        self.name = name
        self.constraints = constraints or []

    def __repr__(self):
        return f"GenericType(name={self.name}, constraints={self.constraints})"


class NamedType(TypeNode):
    """User-defined types (structs, enums, etc.)."""

    def __init__(self, name: str, generic_args: List[TypeNode] = None, **kwargs):
        super().__init__(**kwargs)
        self.name = name
        self.generic_args = generic_args or []

    def __repr__(self):
        return f"NamedType(name={self.name}, generic_args={self.generic_args})"


class ShaderStage(Enum):
    """Shader pipeline stages."""

    VERTEX = "vertex"
    FRAGMENT = "fragment"
    GEOMETRY = "geometry"
    TASK = "task"
    AMPLIFICATION = "amplification"
    OBJECT = "object"
    MESH = "mesh"
    TESSELLATION_CONTROL = "tessellation_control"
    TESSELLATION_EVALUATION = "tessellation_evaluation"
    COMPUTE = "compute"
    RAY_GENERATION = "ray_generation"
    RAY_INTERSECTION = "ray_intersection"
    RAY_CLOSEST_HIT = "ray_closest_hit"
    RAY_MISS = "ray_miss"
    RAY_ANY_HIT = "ray_any_hit"
    RAY_CALLABLE = "ray_callable"
    NODE = "node"


class ExecutionModel(Enum):
    """Different execution models supported."""

    GRAPHICS_PIPELINE = "graphics_pipeline"
    COMPUTE_KERNEL = "compute_kernel"
    RAY_TRACING = "ray_tracing"
    GENERAL_PURPOSE = "general_purpose"


class ShaderNode(ASTNode):
    """Root node representing a complete shader program."""

    def __init__(
        self,
        name: str,
        execution_model: ExecutionModel,
        stages: Dict[ShaderStage, "StageNode"] = None,
        structs: List["StructNode"] = None,
        functions: List["FunctionNode"] = None,
        global_variables: List["VariableNode"] = None,
        constants: List["ConstantNode"] = None,
        cbuffers: List["StructNode"] = None,
        imports: List["ImportNode"] = None,
        preprocessors: List["PreprocessorNode"] = None,
        static_assertions: List["StaticAssertNode"] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.name = name
        self.execution_model = execution_model
        self.stages = StageMap(stages)
        self.structs = structs or []
        self.functions = functions or []
        self.global_variables = global_variables or []
        self.constants = constants or []
        self.cbuffers = cbuffers or []
        self.imports = imports or []
        self.preprocessors = preprocessors or []
        # Shader-, stage- and structure-scope static_assert declarations, in source order.
        self.static_assertions = static_assertions or []

    def __repr__(self):
        return f"ShaderNode(name={self.name}, execution_model={self.execution_model})"


class StageNode(ASTNode):
    """Individual shader stage (vertex, fragment, compute, etc.)."""

    def __init__(
        self,
        stage: ShaderStage,
        entry_point: "FunctionNode",
        local_variables: List["VariableNode"] = None,
        local_functions: List["FunctionNode"] = None,
        local_structs: List["StructNode"] = None,
        execution_config: Dict[str, Any] = None,
        layout_qualifiers: List["LayoutQualifierNode"] = None,
        local_cbuffers: List["StructNode"] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.stage = stage
        self.entry_point = entry_point
        self.local_variables = local_variables or []
        self.local_functions = local_functions or []
        self.local_structs = local_structs or []
        self.local_cbuffers = local_cbuffers or []
        self.execution_config = execution_config or {}
        self.layout_qualifiers = layout_qualifiers or []

    def __repr__(self):
        return f"StageNode(stage={self.stage}, entry_point={self.entry_point.name})"


class StageMap(dict):
    """Dictionary-compatible stage collection that preserves duplicate entries."""

    def __init__(self, stages=None):
        dict.__init__(self)
        self._stage_lists = {}
        if stages:
            self.update(stages)

    def __setitem__(self, key, value):
        self._stage_lists[key] = [value]
        dict.__setitem__(self, key, value)

    def append(self, key, value):
        if key in self._stage_lists:
            self._stage_lists[key].append(value)
            return
        self._stage_lists[key] = [value]
        dict.__setitem__(self, key, value)

    def update(self, other=None, **kwargs):
        if other is not None:
            items = other.items() if hasattr(other, "items") else other
            for key, value in items:
                if isinstance(value, (list, tuple)):
                    for stage in value:
                        self.append(key, stage)
                else:
                    self.append(key, value)
        for key, value in kwargs.items():
            self.append(key, value)

    def items(self):
        for key in dict.__iter__(self):
            for stage in self._stage_lists.get(key, [dict.__getitem__(self, key)]):
                yield key, stage

    def values(self):
        for _key, stage in self.items():
            yield stage

    def all_for_stage(self, key):
        return list(self._stage_lists.get(key, []))

    def stage_at(self, key, index):
        """Read one current slot without copying the other entries of this stage."""
        return self._stage_lists.get(key, [])[index]

    def replace_stage(self, key, index, value):
        """Replace the ``index``-th stage declared for ``key``; ``map[key]`` stays the first one."""
        entries = self._stage_lists[key]
        entries[index] = value
        if index == 0:
            dict.__setitem__(self, key, value)

    def copy(self):
        return StageMap(self)

    def __reduce__(self):
        # Initialize the stage lists before a worker restores any dictionary
        # items. The instance state then restores the full duplicate lists.
        return type(self), (), vars(self), None, iter(dict.items(self))

    def __deepcopy__(self, memo):
        result = StageMap()
        memo[id(self)] = result
        for key, stage in self.items():
            result.append(deepcopy(key, memo), deepcopy(stage, memo))
        return result


class ImportNode(ASTNode):
    """Import/include statements."""

    def __init__(
        self, path: str, alias: Optional[str] = None, items: List[str] = None, **kwargs
    ):
        super().__init__(**kwargs)
        self.path = path
        self.alias = alias
        self.items = items

    def __repr__(self):
        return f"ImportNode(path={self.path}, alias={self.alias}, items={self.items})"


class PreprocessorNode(ASTNode):
    """Preprocessor directives (e.g. #version, #include)."""

    def __init__(self, directive: str, content: str = "", **kwargs):
        super().__init__(**kwargs)
        self.directive = directive
        self.content = content

    def __repr__(self):
        return f"PreprocessorNode(directive={self.directive}, content={self.content})"


class StructNode(ASTNode):
    """Struct/class declarations."""

    def __init__(
        self,
        name: str,
        members: List["StructMemberNode"],
        generic_params: List["GenericParameterNode"] = None,
        attributes: List["AttributeNode"] = None,
        inheritance: List[NamedType] = None,
        visibility: str = "public",
        methods: List["FunctionNode"] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.name = name
        self.members = members
        self.generic_params = generic_params or []
        self.attributes = attributes or []
        self.inheritance = inheritance or []
        self.visibility = visibility
        # Member functions; the struct_methods rule pass lowers them to free functions.
        self.methods = methods or []

    def __repr__(self):
        return f"StructNode(name={self.name}, members={len(self.members)})"


class StructMemberNode(ASTNode):
    """Individual struct member."""

    def __init__(
        self,
        name: Optional[str],
        member_type: TypeNode,
        default_value: Optional["ExpressionNode"] = None,
        attributes: List["AttributeNode"] = None,
        resource_qualifiers: List[ResourceMemoryQualifierNode] = None,
        visibility: str = "public",
        bit_width: Optional["ExpressionNode"] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.name = name
        self.member_type = member_type
        self.default_value = default_value
        self.attributes = attributes or []
        self.resource_qualifiers = resource_qualifiers or []
        self.visibility = visibility
        # The width of a bit-field; only a bit-field may have no name.
        self.bit_width = bit_width

    def __repr__(self):
        return f"StructMemberNode(name={self.name}, member_type={self.member_type})"


class EnumNode(ASTNode):
    """Enumeration declarations."""

    def __init__(
        self,
        name: str,
        variants: List["EnumVariantNode"],
        underlying_type: Optional[TypeNode] = None,
        attributes: List["AttributeNode"] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.name = name
        self.variants = variants
        self.underlying_type = underlying_type
        self.attributes = attributes or []

    def __repr__(self):
        return f"EnumNode(name={self.name}, variants={len(self.variants)})"


class EnumVariantNode(ASTNode):
    """Individual enum variant."""

    def __init__(
        self,
        name: str,
        value: Optional["ExpressionNode"] = None,
        fields: List[TypeNode] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.name = name
        self.value = value
        self.fields = fields or []

    def __repr__(self):
        return f"EnumVariantNode(name={self.name})"


class FunctionNode(ASTNode):
    """Function declarations."""

    def __init__(
        self,
        name: str,
        return_type: TypeNode,
        parameters: List["ParameterNode"],
        body: Optional["BlockNode"] = None,
        generic_params: List["GenericParameterNode"] = None,
        attributes: List["AttributeNode"] = None,
        visibility: str = "public",
        qualifiers: List[str] = None,
        is_unsafe: bool = False,
        is_async: bool = False,
        linkage: str = "external",
        is_inline: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.name = name
        self.return_type = return_type
        self.parameters = parameters
        self.body = body
        self.generic_params = generic_params or []
        self.attributes = attributes or []
        self.visibility = visibility
        self.qualifiers = qualifiers or []
        self.is_unsafe = is_unsafe
        self.is_async = is_async
        # Linkage does not select a shader stage.
        self.linkage = linkage
        self.is_inline = is_inline

    def __repr__(self):
        return f"FunctionNode(name={self.name}, return_type={self.return_type})"


class ParameterNode(ASTNode):
    """Function parameter."""

    def __init__(
        self,
        name: str,
        param_type: TypeNode,
        default_value: Optional["ExpressionNode"] = None,
        attributes: List["AttributeNode"] = None,
        qualifiers: List[str] = None,
        resource_qualifiers: List[ResourceMemoryQualifierNode] = None,
        is_mutable: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.name = name
        self.param_type = param_type
        self.default_value = default_value
        self.attributes = attributes or []
        self.qualifiers = qualifiers or []
        self.resource_qualifiers = resource_qualifiers or []
        self.is_mutable = is_mutable

    def __repr__(self):
        return f"ParameterNode(name={self.name}, param_type={self.param_type})"


class VariableNode(ASTNode):
    """Variable declarations."""

    def __init__(
        self,
        name: str,
        var_type: TypeNode,
        initial_value: Optional["ExpressionNode"] = None,
        attributes: List["AttributeNode"] = None,
        qualifiers: List[str] = None,
        resource_qualifiers: List[ResourceMemoryQualifierNode] = None,
        is_mutable: bool = True,
        is_type_alias: bool = False,
        visibility: str = "private",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.name = name
        self.var_type = var_type
        self.initial_value = initial_value
        self.attributes = attributes or []
        self.qualifiers = qualifiers or []
        self.resource_qualifiers = resource_qualifiers or []
        self.is_mutable = is_mutable
        self.is_type_alias = is_type_alias
        self.visibility = visibility

        # Legacy aliases
        self.vtype = var_type
        self.semantic = self.get_semantic_from_attributes()

    def get_semantic_from_attributes(self):
        """Return the legacy semantic name derived from variable attributes."""
        for attr in self.attributes:
            if attr.name in ["position", "color", "texcoord", "normal"]:
                return attr.name
        return None

    def __repr__(self):
        return f"VariableNode(name={self.name}, var_type={self.var_type})"


class ConstantNode(ASTNode):
    """Compile-time constants."""

    def __init__(
        self,
        name: str,
        const_type: TypeNode,
        value: "ExpressionNode",
        attributes: List["AttributeNode"] = None,
        visibility: str = "public",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.name = name
        self.const_type = const_type
        self.value = value
        self.attributes = attributes or []
        self.visibility = visibility

    def __repr__(self):
        return f"ConstantNode(name={self.name}, const_type={self.const_type})"


class GenericParameterNode(ASTNode):
    """Generic/template parameter."""

    def __init__(
        self,
        name: str,
        constraints: List[TypeNode] = None,
        default_type: Optional[TypeNode] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.name = name
        self.constraints = constraints or []
        self.default_type = default_type

    def __repr__(self):
        return f"GenericParameterNode(name={self.name})"


class AttributeNode(ASTNode):
    """Attributes/annotations/decorators."""

    def __init__(self, name: str, arguments: List["ExpressionNode"] = None, **kwargs):
        super().__init__(**kwargs)
        self.name = name
        self.arguments = arguments or []

    def __repr__(self):
        return f"AttributeNode(name={self.name})"


class LayoutQualifierNode(ASTNode):
    """Stage-level ``layout(...) in/out`` qualifier metadata."""

    def __init__(
        self,
        entries: List[AttributeNode] = None,
        direction: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.entries = entries or []
        self.direction = direction

    def __repr__(self):
        return f"LayoutQualifierNode(direction={self.direction}, entries={len(self.entries)})"


class StatementNode(ASTNode):
    """Base class for all statements."""

    def __init__(self, attributes: List["AttributeNode"] = None, **kwargs):
        super().__init__(**kwargs)
        self.attributes = attributes or []


class BlockNode(StatementNode):
    """Block of statements."""

    def __init__(self, statements: List[StatementNode], **kwargs):
        super().__init__(**kwargs)
        self.statements = statements

    def __repr__(self):
        return f"BlockNode(statements={len(self.statements)})"


class ExpressionStatementNode(StatementNode):
    """Expression used as a statement."""

    def __init__(
        self,
        expression: "ExpressionNode",
        is_tail_expression: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.expression = expression
        self.is_tail_expression = is_tail_expression

    def __repr__(self):
        return f"ExpressionStatementNode(expression={self.expression})"


class AssignmentNode(StatementNode):
    """Assignment operations."""

    def __init__(
        self,
        target: "ExpressionNode",
        value: "ExpressionNode",
        operator: str = "=",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.target = target
        self.value = value
        self.operator = operator

        # Legacy aliases
        self.left = target
        self.right = value

    def __repr__(self):
        return f"AssignmentNode(target={self.target}, operator={self.operator}, value={self.value})"


class IfNode(StatementNode):
    """Conditional statements."""

    def __init__(
        self,
        condition: "ExpressionNode",
        then_branch: StatementNode,
        else_branch: Optional[StatementNode] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.condition = condition
        self.then_branch = then_branch
        self.else_branch = else_branch

        # Legacy aliases
        self.if_condition = condition
        self.if_body = then_branch
        self.else_if_conditions = []
        self.else_if_bodies = []
        self.else_body = else_branch

    def __repr__(self):
        return f"IfNode(condition={self.condition})"


class ForNode(StatementNode):
    """For loop statements."""

    def __init__(
        self,
        init: Optional[StatementNode],
        condition: Optional["ExpressionNode"],
        update: Optional["ExpressionNode"],
        body: StatementNode,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.init = init
        self.condition = condition
        self.update = update
        self.body = body

    def __repr__(self):
        return f"ForNode(condition={self.condition})"


class ForInNode(StatementNode):
    """For-in loop (Rust, Python style)."""

    def __init__(
        self,
        pattern: str,
        iterable: "ExpressionNode",
        body: StatementNode,
        binding_type=None,
        binding_qualifiers=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.pattern = pattern
        self.iterable = iterable
        self.body = body
        self.binding_type = binding_type
        self.binding_qualifiers = list(binding_qualifiers or [])

    def __repr__(self):
        return f"ForInNode(pattern={self.pattern})"


class WhileNode(StatementNode):
    """While loop statements."""

    def __init__(self, condition: "ExpressionNode", body: StatementNode, **kwargs):
        super().__init__(**kwargs)
        self.condition = condition
        self.body = body

    def __repr__(self):
        return f"WhileNode(condition={self.condition})"


class DoWhileNode(StatementNode):
    """Do-while loop statements."""

    def __init__(self, body: StatementNode, condition: "ExpressionNode", **kwargs):
        super().__init__(**kwargs)
        self.body = body
        self.condition = condition

    def __repr__(self):
        return f"DoWhileNode(condition={self.condition})"


class LoopNode(StatementNode):
    """Infinite loop (Rust style)."""

    def __init__(self, body: StatementNode, label: Optional[str] = None, **kwargs):
        super().__init__(**kwargs)
        self.body = body
        self.label = label

    def __repr__(self):
        return f"LoopNode(label={self.label})"


class MatchNode(StatementNode):
    """Pattern matching (Rust, functional languages)."""

    def __init__(
        self, expression: "ExpressionNode", arms: List["MatchArmNode"], **kwargs
    ):
        super().__init__(**kwargs)
        self.expression = expression
        self.arms = arms

    def __repr__(self):
        return f"MatchNode(arms={len(self.arms)})"


class MatchArmNode(ASTNode):
    """Pattern matching arm."""

    def __init__(
        self,
        pattern: "PatternNode",
        guard: Optional["ExpressionNode"],
        body: StatementNode,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.pattern = pattern
        self.guard = guard
        self.body = body

    def __repr__(self):
        return f"MatchArmNode(pattern={self.pattern})"


class SwitchNode(StatementNode):
    """Switch statements."""

    def __init__(
        self,
        expression: "ExpressionNode",
        cases: List["CaseNode"],
        default_case: Optional[StatementNode] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.expression = expression
        self.cases = cases
        self.default_case = default_case

    def __repr__(self):
        return f"SwitchNode(cases={len(self.cases)})"


class CaseNode(ASTNode):
    """Switch case."""

    def __init__(
        self, value: "ExpressionNode", statements: List[StatementNode], **kwargs
    ):
        super().__init__(**kwargs)
        self.value = value
        self.statements = statements

    def __repr__(self):
        return f"CaseNode(value={self.value})"


class ReturnNode(StatementNode):
    """Return statements."""

    def __init__(self, value: Optional["ExpressionNode"] = None, **kwargs):
        super().__init__(**kwargs)
        self.value = value

    def __repr__(self):
        return f"ReturnNode(value={self.value})"


class StaticAssertNode(StatementNode):
    """``static_assert(condition[, message])``: a constant condition checked at translation time.

    It declares nothing and has no run-time effect. One written in a block is a statement; the parser collects one
    at shader, stage or structure scope in ``ShaderNode.static_assertions``. ``message`` is the text of the string
    literal, or None. :mod:`.semantics.static_assertions` checks and removes every one before code generation.
    One declared in a generic structure records that structure's name as ``template`` and its type parameters as
    ``generic_params``; :mod:`.semantics.template_assertions` handles those whose condition names a parameter.
    """

    def __init__(
        self,
        condition: "ExpressionNode",
        message: Optional[str] = None,
        template: Optional[str] = None,
        generic_params: Sequence[str] = (),
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.condition = condition
        self.message = message
        self.template = template
        self.generic_params = tuple(generic_params)

    def __repr__(self):
        return f"StaticAssertNode(condition={self.condition}, message={self.message!r})"


class BreakNode(StatementNode):
    """Break statements."""

    def __init__(self, label: Optional[str] = None, **kwargs):
        super().__init__(**kwargs)
        self.label = label

    def __repr__(self):
        return f"BreakNode(label={self.label})"


class ContinueNode(StatementNode):
    """Continue statements."""

    def __init__(self, label: Optional[str] = None, **kwargs):
        super().__init__(**kwargs)
        self.label = label

    def __repr__(self):
        return f"ContinueNode(label={self.label})"


class ExpressionNode(ASTNode):
    """Base class for all expressions."""

    def __init__(self, expression_type: Optional[TypeNode] = None, **kwargs):
        super().__init__(**kwargs)
        self.expression_type = expression_type

        # These legacy aliases are read by old code generators.
        self.vtype = expression_type
        self.name = getattr(self, "identifier", None)
        self.semantic = None


# Annotation on a floating ``LiteralNode`` written with a suffix (``"f"`` for ``0.1f``, a binary32 value). An
# unsuffixed floating literal denotes its exact decimal value, rounded once to the type its context requires, so
# ``x * 0.1`` with a ``double`` ``x`` multiplies by the binary64 value nearest 0.1 (as in C, HLSL and WGSL).
FLOAT_LITERAL_SUFFIX = "float_literal_suffix"


class LiteralNode(ExpressionNode):
    """Literal values."""

    def __init__(self, value: Any, literal_type: TypeNode, **kwargs):
        super().__init__(literal_type, **kwargs)
        self.value = value
        self.literal_type = literal_type

    def __repr__(self):
        return f"LiteralNode(value={self.value}, literal_type={self.literal_type})"


class IdentifierNode(ExpressionNode):
    """Variable/function identifiers."""

    def __init__(self, name: str, **kwargs):
        super().__init__(**kwargs)
        self.identifier = name
        self.name = name

    def __repr__(self):
        return f"IdentifierNode(name={self.identifier})"


class RangeNode(ExpressionNode):
    """Integer range expression."""

    def __init__(
        self,
        start: ExpressionNode,
        end: ExpressionNode,
        inclusive: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.start = start
        self.end = end
        self.inclusive = inclusive

    def __repr__(self):
        operator = "..=" if self.inclusive else ".."
        return f"RangeNode(start={self.start}, operator={operator}, end={self.end})"


class BinaryOpNode(ExpressionNode):
    """Binary operations."""

    def __init__(
        self, left: ExpressionNode, operator: str, right: ExpressionNode, **kwargs
    ):
        super().__init__(**kwargs)
        self.left = left
        self.operator = operator
        self.right = right
        self.op = operator

    def __repr__(self):
        return f"BinaryOpNode(left={self.left}, operator={self.operator}, right={self.right})"


class UnaryOpNode(ExpressionNode):
    """Unary operations."""

    def __init__(
        self, operator: str, operand: ExpressionNode, is_postfix: bool = False, **kwargs
    ):
        super().__init__(**kwargs)
        self.operator = operator
        self.operand = operand
        self.is_postfix = is_postfix
        self.op = operator

    def __repr__(self):
        return f"UnaryOpNode(operator={self.operator}, operand={self.operand}, is_postfix={self.is_postfix})"


class TernaryOpNode(ExpressionNode):
    """Ternary conditional operator."""

    def __init__(
        self,
        condition: ExpressionNode,
        true_expr: ExpressionNode,
        false_expr: ExpressionNode,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.condition = condition
        self.true_expr = true_expr
        self.false_expr = false_expr

    def __repr__(self):
        return f"TernaryOpNode(condition={self.condition}, true_expr={self.true_expr}, false_expr={self.false_expr})"


class FunctionCallNode(ExpressionNode):
    """Function calls."""

    def __init__(
        self,
        function: ExpressionNode,
        arguments: List[ExpressionNode],
        generic_args: Optional[List[Union[TypeNode, ExpressionNode]]] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.function = function
        self.arguments = arguments
        self.generic_suffix_present = generic_args is not None
        self.generic_args = list(generic_args) if generic_args is not None else []

        # These legacy aliases are read by old code generators.
        self.name = function
        self.args = arguments

    @property
    def args(self) -> List[ExpressionNode]:
        """``arguments`` itself: a pass that replaces the list must not leave the old one here."""
        return self.arguments

    @args.setter
    def args(self, arguments: List[ExpressionNode]) -> None:
        self.arguments = arguments

    def __repr__(self):
        return f"FunctionCallNode(function={self.function}, arguments={len(self.arguments)})"


class MemberAccessNode(ExpressionNode):
    """Member access (dot operator)."""

    def __init__(self, object_expr: ExpressionNode, member: str, **kwargs):
        super().__init__(**kwargs)
        self.object_expr = object_expr
        self.member = member

        self.object = object_expr

    def __repr__(self):
        return f"MemberAccessNode(object={self.object_expr}, member={self.member})"


class PointerAccessNode(ExpressionNode):
    """Pointer member access (arrow operator)."""

    def __init__(self, pointer_expr: ExpressionNode, member: str, **kwargs):
        super().__init__(**kwargs)
        self.pointer_expr = pointer_expr
        self.member = member

    def __repr__(self):
        return f"PointerAccessNode(pointer={self.pointer_expr}, member={self.member})"


class ArrayAccessNode(ExpressionNode):
    """Array indexing."""

    def __init__(
        self, array_expr: ExpressionNode, index_expr: ExpressionNode, **kwargs
    ):
        super().__init__(**kwargs)
        self.array_expr = array_expr
        self.index_expr = index_expr

        self.array = array_expr
        self.index = index_expr

    def __repr__(self):
        return f"ArrayAccessNode(array={self.array_expr}, index={self.index_expr})"


class ArrayLiteralNode(ExpressionNode):
    """Array literal expression such as {1, 2, 3}."""

    def __init__(self, elements: List[ExpressionNode], **kwargs):
        super().__init__(**kwargs)
        self.elements = elements

    def __repr__(self):
        return f"ArrayLiteralNode(elements={len(self.elements)})"


class CommaExpressionNode(ExpressionNode):
    """Comma expression ``(a, b)``: evaluates its operands left to right, and its value is the last one's."""

    def __init__(self, expressions: List[ExpressionNode], **kwargs):
        super().__init__(**kwargs)
        self.expressions = expressions

    def __repr__(self):
        return f"CommaExpressionNode(expressions={len(self.expressions)})"


class SwizzleNode(ExpressionNode):
    """Vector swizzling (vec.xyz, vec.xxyy, etc.)."""

    def __init__(self, vector_expr: ExpressionNode, components: str, **kwargs):
        super().__init__(**kwargs)
        self.vector_expr = vector_expr
        self.components = components

    def __repr__(self):
        return f"SwizzleNode(vector={self.vector_expr}, components={self.components})"


class CastNode(ExpressionNode):
    """Type casting."""

    def __init__(self, expression: ExpressionNode, target_type: TypeNode, **kwargs):
        super().__init__(target_type, **kwargs)
        self.expression = expression
        self.target_type = target_type

    def __repr__(self):
        return f"CastNode(expression={self.expression}, target_type={self.target_type})"


class PointerReinterpretNode(ExpressionNode):
    """Alias a pointer's backing storage through a different element type."""

    def __init__(self, expression: ExpressionNode, target_type: PointerType, **kwargs):
        super().__init__(target_type, **kwargs)
        self.expression = expression
        self.target_type = target_type

    def __repr__(self):
        return (
            "PointerReinterpretNode("
            f"expression={self.expression}, target_type={self.target_type})"
        )


class ConstructorNode(ExpressionNode):
    """Type constructors (vec3(1,2,3), MyStruct{field: value})."""

    def __init__(
        self,
        constructor_type: TypeNode,
        arguments: List[ExpressionNode],
        named_arguments: Dict[str, ExpressionNode] = None,
        **kwargs,
    ):
        super().__init__(constructor_type, **kwargs)
        self.constructor_type = constructor_type
        self.arguments = arguments
        self.named_arguments = named_arguments or {}

    def __repr__(self):
        return f"ConstructorNode(constructor_type={self.constructor_type}, arguments={len(self.arguments)})"


class LambdaNode(ExpressionNode):
    """Lambda/closure expressions."""

    def __init__(
        self,
        parameters: List[ParameterNode],
        body: Union[ExpressionNode, BlockNode],
        captures: List[str] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.parameters = parameters
        self.body = body
        self.captures = captures or []

    def __repr__(self):
        return f"LambdaNode(parameters={len(self.parameters)})"


class PatternNode(ASTNode):
    """Base class for patterns in pattern matching."""


class WildcardPatternNode(PatternNode):
    """Wildcard pattern (_)."""

    def __repr__(self):
        return "WildcardPatternNode()"


class IdentifierPatternNode(PatternNode):
    """Identifier pattern (variable binding)."""

    def __init__(self, name: str, **kwargs):
        super().__init__(**kwargs)
        self.name = name

    def __repr__(self):
        return f"IdentifierPatternNode(name={self.name})"


class LiteralPatternNode(PatternNode):
    """Literal pattern."""

    def __init__(self, literal: LiteralNode, **kwargs):
        super().__init__(**kwargs)
        self.literal = literal

    def __repr__(self):
        return f"LiteralPatternNode(literal={self.literal})"


class ConstructorPatternNode(PatternNode):
    """Tuple-like enum or constructor pattern."""

    def __init__(self, type_name: str, arguments: List[PatternNode], **kwargs):
        super().__init__(**kwargs)
        self.type_name = type_name
        self.arguments = arguments

    def __repr__(self):
        return f"ConstructorPatternNode(type_name={self.type_name})"


class StructPatternNode(PatternNode):
    """Struct destructuring pattern."""

    def __init__(
        self,
        type_name: str,
        field_patterns: Dict[str, PatternNode],
        has_rest: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.type_name = type_name
        self.field_patterns = field_patterns
        self.has_rest = has_rest

    def __repr__(self):
        return f"StructPatternNode(type_name={self.type_name})"


class TextureNode(ExpressionNode):
    """Texture sampling operations."""

    def __init__(
        self,
        texture_expr: ExpressionNode,
        sampler_expr: ExpressionNode,
        coordinates: ExpressionNode,
        level: Optional[ExpressionNode] = None,
        offset: Optional[ExpressionNode] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.texture_expr = texture_expr
        self.sampler_expr = sampler_expr
        self.coordinates = coordinates
        self.level = level
        self.offset = offset

    def __repr__(self):
        return (
            f"TextureNode(texture={self.texture_expr}, coordinates={self.coordinates})"
        )


class TextureOpNode(ExpressionNode):
    """Extended texture operations (Sample, Load, Gather, etc.)."""

    def __init__(
        self,
        operation: str,
        texture_expr: ExpressionNode,
        arguments: List[ExpressionNode],
        sampler_expr: Optional[ExpressionNode] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.operation = operation
        self.texture_expr = texture_expr
        self.sampler_expr = sampler_expr
        self.arguments = arguments

    def __repr__(self):
        return f"TextureOpNode(operation={self.operation}, texture={self.texture_expr})"


class AtomicOpNode(ExpressionNode):
    """Atomic operations for GPU computing."""

    def __init__(
        self,
        operation: str,
        target: ExpressionNode,
        arguments: List[ExpressionNode],
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.operation = operation
        self.target = target
        self.arguments = arguments

    def __repr__(self):
        return f"AtomicOpNode(operation={self.operation}, target={self.target})"


class SyncNode(StatementNode):
    """Synchronization operations."""

    def __init__(
        self, sync_type: str, arguments: List[ExpressionNode] = None, **kwargs
    ):
        super().__init__(**kwargs)
        self.sync_type = sync_type
        self.arguments = arguments or []

    def __repr__(self):
        return f"SyncNode(sync_type={self.sync_type})"


class BuiltinVariableNode(ExpressionNode):
    """Built-in variables (gl_Position, threadIdx, etc.)."""

    def __init__(self, builtin_name: str, component: Optional[str] = None, **kwargs):
        super().__init__(**kwargs)
        self.builtin_name = builtin_name
        self.component = component

    def __repr__(self):
        return f"BuiltinVariableNode(builtin_name={self.builtin_name}, component={self.component})"


class BufferNode(ASTNode):
    """Buffer resource declarations."""

    def __init__(
        self,
        name: str,
        buffer_type: TypeNode,
        binding: Optional[int] = None,
        set_: Optional[int] = None,
        access: str = "read_write",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.name = name
        self.buffer_type = buffer_type
        self.binding = binding
        self.set = set_
        self.access = access

    def __repr__(self):
        return f"BufferNode(name={self.name}, buffer_type={self.buffer_type})"


class TextureResourceNode(ASTNode):
    """Texture resource declarations."""

    def __init__(
        self,
        name: str,
        texture_type: str,
        format: Optional[str] = None,
        binding: Optional[int] = None,
        set_: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.name = name
        self.texture_type = texture_type
        self.format = format
        self.binding = binding
        self.set = set_

    def __repr__(self):
        return (
            f"TextureResourceNode(name={self.name}, texture_type={self.texture_type})"
        )


class SamplerNode(ASTNode):
    """Sampler resource declarations."""

    def __init__(
        self,
        name: str,
        filter_mode: str = "linear",
        address_mode: str = "clamp",
        binding: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.name = name
        self.filter_mode = filter_mode
        self.address_mode = address_mode
        self.binding = binding

    def __repr__(self):
        return f"SamplerNode(name={self.name})"


class BufferOpNode(ExpressionNode):
    """Buffer operations like Load/Store/Append/Consume."""

    def __init__(
        self,
        operation: str,
        buffer_expr: ExpressionNode,
        arguments: List[ExpressionNode],
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.operation = operation
        self.buffer_expr = buffer_expr
        self.arguments = arguments

    def __repr__(self):
        return f"BufferOpNode(operation={self.operation}, buffer={self.buffer_expr})"


class WaveOpNode(ExpressionNode):
    """Wave/subgroup operations."""

    def __init__(self, operation: str, arguments: List[ExpressionNode], **kwargs):
        super().__init__(**kwargs)
        self.operation = operation
        self.arguments = arguments

    def __repr__(self):
        return f"WaveOpNode(operation={self.operation})"


class CooperativeMatrixOpNode(ExpressionNode):
    """An operation on a subgroup- or workgroup-distributed matrix value."""

    SUPPORTED_OPERATIONS = frozenset(
        {
            "element",
            "fill",
            "diagonal",
            "load",
            "store",
            "multiply",
            "multiply_accumulate",
            "elementwise_add",
            "elementwise_subtract",
            "elementwise_multiply",
            "elementwise_divide",
            "negate",
            "scale",
            "convert",
            "lane_element",
            "lane_length",
        }
    )

    def __init__(
        self,
        operation: str,
        arguments: List[ExpressionNode],
        result_type: Optional[CooperativeMatrixType] = None,
        expression_type: Optional[TypeNode] = None,
        **kwargs,
    ):
        if operation not in self.SUPPORTED_OPERATIONS:
            raise CrossGLRefusal(
                f"Unsupported cooperative matrix operation: {operation}"
            )
        resolved_expression_type = (
            expression_type if expression_type is not None else result_type
        )
        super().__init__(expression_type=resolved_expression_type, **kwargs)
        self.operation = operation
        self.arguments = arguments
        self.result_type = result_type
        # The component types of a product's two factors, and whether the result
        # has that of the variable it is stored in.
        self.factor_types = ()
        self.result_is_given = False

        # Keep the common call-node alias available to existing visitors.
        self.args = arguments

    @property
    def args(self) -> List[ExpressionNode]:
        return self.arguments

    @args.setter
    def args(self, arguments: List[ExpressionNode]) -> None:
        self.arguments = arguments

    def has_mixed_component_types(self) -> bool:
        """Whether a product and its factors have more than one component type."""
        types = [self.result_type.element_type, *self.factor_types]
        return len({str(getattr(kind, "name", kind)) for kind in types}) > 1

    def set_result_contract(self, result_type: CooperativeMatrixType):
        """Set the matrix result contract and its expression-type aliases."""
        self.result_type = result_type
        self.set_expression_type(result_type)

    def set_expression_type(self, expression_type: TypeNode):
        """Set the expression type while retaining legacy visitor aliases."""
        self.expression_type = expression_type
        self.vtype = expression_type

    def __repr__(self):
        return (
            "CooperativeMatrixOpNode("
            f"operation={self.operation}, arguments={len(self.arguments)})"
        )


class RayTracingOpNode(ExpressionNode):
    """Raytracing intrinsics like TraceRay, ReportHit, etc."""

    def __init__(self, operation: str, arguments: List[ExpressionNode], **kwargs):
        super().__init__(**kwargs)
        self.operation = operation
        self.arguments = arguments

    def __repr__(self):
        return f"RayTracingOpNode(operation={self.operation})"


class RayQueryOpNode(ExpressionNode):
    """RayQuery method calls."""

    def __init__(
        self,
        operation: str,
        query_expr: ExpressionNode,
        arguments: List[ExpressionNode],
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.operation = operation
        self.query_expr = query_expr
        self.arguments = arguments

    def __repr__(self):
        return f"RayQueryOpNode(operation={self.operation}, query={self.query_expr})"


class MeshOpNode(ExpressionNode):
    """Mesh/task shader intrinsics (SetMeshOutputCounts, DispatchMesh)."""

    def __init__(self, operation: str, arguments: List[ExpressionNode], **kwargs):
        super().__init__(**kwargs)
        self.operation = operation
        self.arguments = arguments

    def __repr__(self):
        return f"MeshOpNode(operation={self.operation})"


CbufferNode = StructNode
VectorConstructorNode = ConstructorNode


def create_legacy_shader_node(structs, functions, global_variables, cbuffers):
    """Create a root shader node for legacy tests and backend adapters."""
    cbuffer_nodes = cbuffers or []
    return ShaderNode(
        name="LegacyShader",
        execution_model=ExecutionModel.GRAPHICS_PIPELINE,
        structs=structs or [],
        functions=functions or [],
        global_variables=global_variables or [],
        cbuffers=cbuffer_nodes,
    )


class ArrayNode(VariableNode):
    """Legacy array node for backward compatibility."""

    def __init__(self, element_type, name, size=None, semantic=None, **kwargs):
        array_type = ArrayType(element_type, size)
        super().__init__(name, array_type, **kwargs)
        self.element_type = element_type
        self.size = size
        if semantic:
            self.attributes.append(AttributeNode(semantic))
        self.vtype = f"{element_type}[]" if size is None else f"{element_type}[{size}]"
