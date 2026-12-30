"""Pass binary64 data through Metal kernels with proven uses.

Metal has no double type. A scalar can still travel from an eight-byte
buffer slot or kernel argument to another slot unchanged, even when it
holds a signed zero or a NaN payload. Check every use before changing any
declaration. Leave unsupported casts and arithmetic to the usual diagnostic.
"""

from __future__ import annotations

from collections import Counter
from copy import copy
from math import copysign

from .. import ast as A
from .hub_types import call_name, element_type_node, iter_functions, type_from_node
from .metal_double_arithmetic import OPERATIONS, combine_double_words
from .metal_double_calls import drop_unused_double_overloads
from .metal_double_comparisons import COMPARISONS, compare_double_words
from .metal_double_conversions import (
    UNSIGNED64_NAMES,
    conversion_operand,
    convert_double_words,
)
from .metal_double_minmax import EXTREMA, select_double_words
from .scoped_walk import ScopedWalker, parameter_type

__all__ = ["copy_double_words"]

_VALUE = "value"
_BUFFER = "buffer"
_STORE = "store"
_ARITHMETIC = "arithmetic"
_INDEX_PRODUCT = "index_product"
_FLOAT_CASTS = {"float", "f32"}
_WIDENING_BUILTINS = {"findMSB", "clz", "crosstl_findMSB_uint"}
_BUFFERS = {"ptr", "StructuredBuffer", "RWStructuredBuffer"}


def _double(node):
    return isinstance(node, A.PrimitiveType) and node.name in {"f64", "double"}


def _kind(declared):
    if _double(declared):
        return _VALUE
    if (
        isinstance(declared, A.ArrayType)
        and declared.size is None
        and _double(declared.element_type)
    ):
        return _BUFFER
    if isinstance(declared, A.NamedType) and declared.name in _BUFFERS:
        if len(declared.generic_args) == 1 and _double(declared.generic_args[0]):
            return _BUFFER
    return None


def _zero_bits(operand):
    """Only floating-point negation can turn a literal zero into negative zero."""
    negative = False
    if isinstance(operand, A.UnaryOpNode) and operand.op in {"+", "-"}:
        negative = operand.op == "-"
        operand = operand.operand
    if not isinstance(operand, A.LiteralNode) or operand.value != 0:
        return None
    if isinstance(operand.value, int) and not isinstance(operand.value, bool):
        return 0
    if isinstance(operand.value, float):
        sign = copysign(1.0, operand.value) < 0
        return 1 << 63 if negative != sign else 0
    return None


class _NotACopy(Exception):
    pass


class _Copies(ScopedWalker):
    """Propagate a word from a declared name through subscript and selection."""

    def __init__(self, program, source_backend, forwarders):
        super().__init__(program)
        self.source_backend = source_backend
        self.scaled_indices = {}
        self.zero_stores = {}
        self.kinds = {}
        self.signatures = {}
        self.function_names = set()
        self.declarations = []
        self.types = set()
        self.stores = 0
        self.comparisons = {}
        self.arithmetic = {}
        self.local_indices = {}
        self.pending_indices = {}
        self.saved_indices = []
        self.extrema = {}
        self.seed_types = {}
        self.updated = {}
        self.forwarders = forwarders
        self.word_returns = {id(node) for node in forwarders.values()}
        self.conversions = {}

    def record(self, node, field, *, local=False):
        declared = getattr(node, field, None)
        kind = _kind(declared)
        if kind is None:
            return False
        if local:
            initial = node.initial_value
            if (
                kind == _VALUE
                and node.is_mutable
                and not node.qualifiers
                and not node.resource_qualifiers
                and isinstance(initial, A.LiteralNode)
                and type(initial.value) is int
                and initial.value == 0
            ):
                # An integer zero has the same bits as binary64 positive zero.
                # Give each candidate its own type for lexical lookup, even
                # when declarations share a type node in the incoming tree.
                local = copy(declared)
                self.seed_types[id(node)] = local
                self.updated[id(local)] = False
            elif self.kind(initial) != kind:
                raise _NotACopy
        elif (
            getattr(node, "default_value", None) is not None
            or getattr(node, "initial_value", None) is not None
        ):
            raise _NotACopy
        scalar = declared if kind == _VALUE else element_type_node(declared)
        self.types.add(id(scalar))
        self.declarations.append((node, field, declared))
        return True

    def collect(self):
        for variable in self.program.global_variables or []:
            if _kind(getattr(variable, "var_type", None)) == _BUFFER:
                self.record(variable, "var_type")
        for block in self.program.cbuffers or []:
            if (block.annotations or {}).get("entry_argument"):
                for member in block.members:
                    self.record(member, "member_type")
        functions = [
            f for f in iter_functions(self.program) if isinstance(f, A.FunctionNode)
        ]
        names = Counter(f.name for f in functions)
        self.function_names.update(names)
        for function in functions:
            params = function.parameters or []
            signature = [_kind(parameter_type(p)) for p in params]
            if not any(signature):
                continue
            if names[function.name] != 1 or function.body is None:
                raise _NotACopy
            self.signatures[function.name] = signature
            if function.name in self.forwarders:
                if not self.record(function, "return_type"):
                    raise _NotACopy
            for parameter in params:
                self.record(parameter, "param_type")

    def kind(self, node):
        return self.kinds.get(id(node))

    def is_scalar_call(self, node, names, arity=1):
        # The CUDA and HIP readers also write scalar casts as calls.
        # A user function or a local of the same name has no such proof.
        if not isinstance(node, A.FunctionCallNode):
            return False
        name = call_name(node)
        return (
            name in names
            and len(node.arguments) == arity
            and not node.generic_suffix_present
            and name not in self.function_names
            and name not in self.scope.structs
            and not self.scope.is_declared(name)
        )

    def visit(self, node):
        if isinstance(node, A.IdentifierNode):
            kind = _kind(self.scope.node_type(node))
            if kind is not None:
                self.kinds[id(node)] = kind
            return
        if isinstance(node, A.MemberAccessNode) and _kind(self.scope.node_type(node)):
            raise _NotACopy
        if isinstance(node, A.FunctionCallNode):
            name = call_name(node)
            signature = self.signatures.get(name)
            if signature is not None:
                if signature != [self.kind(arg) for arg in node.arguments]:
                    raise _NotACopy
                if name in self.forwarders:
                    self.kinds[id(node)] = _VALUE
                return
        if isinstance(node, A.BlockNode) and self.pending_indices:
            saves = {}
            for statement in node.statements:
                store = statement
                if isinstance(statement, A.ExpressionStatementNode):
                    if statement.is_tail_expression:
                        continue
                    store = statement.expression
                index_type = self.pending_indices.pop(id(store), None)
                if index_type is not None:
                    saves[id(statement)] = (store, index_type)
            if saves:
                self.saved_indices.append((node, saves))
        if not any(self.kind(child) for child in node.child_nodes()):
            return
        if (
            self.is_scalar_call(node, EXTREMA, 2)
            and isinstance(node.function, A.IdentifierNode)
            and all(self.kind(arg) == _VALUE for arg in node.arguments)
        ):
            self.extrema[id(node)] = node
            self.kinds[id(node)] = _VALUE
            return
        if isinstance(node, A.ReturnNode) and id(node) in self.word_returns:
            if id(node.value) not in self.extrema:
                raise _NotACopy
            return
        if self.is_scalar_call(node, UNSIGNED64_NAMES):
            if self.kind(node.arguments[0]) != _INDEX_PRODUCT:
                raise _NotACopy
            self.scaled_indices[id(node)] = node
            return
        if self.is_scalar_call(node, _FLOAT_CASTS):
            load = node.arguments[0]
            if (
                self.kind(load) == _VALUE
                and isinstance(load, A.ArrayAccessNode)
                and "asfloat" not in self.function_names
            ):
                self.conversions[id(node)] = (node, (False, "float"))
                return
            raise _NotACopy
        if isinstance(node, A.ArrayAccessNode):
            if self.kind(node.array_expr) == _BUFFER and not self.kind(node.index_expr):
                self.kinds[id(node)] = _VALUE
                return
        if isinstance(node, A.BinaryOpNode):
            left, right = self.kind(node.left), self.kind(node.right)
            # CUDA rounds a converted uint64 index, then the product.
            # Only an immediate uint64 cast may consume this temporary.
            if (
                self.source_backend == "cuda"
                and node.operator == "*"
                and left is None
                and right == _VALUE
                and isinstance(node.left, A.IdentifierNode)
                and isinstance(node.right, (A.IdentifierNode, A.ArrayAccessNode))
                and self.function_names.isdisjoint(_WIDENING_BUILTINS)
            ):
                declared = self.scope.node_type(node.left)
                if (
                    isinstance(declared, A.PrimitiveType)
                    and declared.name in UNSIGNED64_NAMES
                ):
                    self.kinds[id(node)] = _INDEX_PRODUCT
                    return
            if (
                node.operator in OPERATIONS
                and left == right == _VALUE
                and isinstance(node.left, A.IdentifierNode)
                and isinstance(node.right, A.IdentifierNode)
                and self.function_names.isdisjoint(_WIDENING_BUILTINS)
            ):
                # Both operands are already materialized. Only a direct store
                # may consume this result, so no conversion or surrounding
                # expression can change its rounding or fuse operations.
                self.kinds[id(node)] = _ARITHMETIC
                return
            if node.operator in COMPARISONS and left == right == _VALUE:
                self.comparisons[id(node)] = node
                return
            if node.operator in {"+", "-"} and left == _BUFFER and right is None:
                offset = self.scope.infer(node.right)
                if (
                    offset is not None
                    and offset.kind in {"i", "u"}
                    and offset.lanes == 1
                ):
                    self.kinds[id(node)] = _BUFFER
                    return
        if isinstance(node, A.TernaryOpNode):
            if (
                not self.kind(node.condition)
                and self.kind(node.true_expr) == self.kind(node.false_expr) == _VALUE
            ):
                self.kinds[id(node)] = _VALUE
                return
        if isinstance(node, A.AssignmentNode):
            target, source = self.kind(node.target), self.kind(node.value)
            if node.operator in {"+=", "-="} and target == source == _VALUE:
                if not self.function_names.isdisjoint(_WIDENING_BUILTINS):
                    raise _NotACopy
                self.private_index(node.value)
                self.pending_indices[id(node)] = self.private_index(node.target)
                self.arithmetic[id(node)] = node
            elif node.operator != "=":
                raise _NotACopy
            elif isinstance(node.target, A.IdentifierNode):
                if target != _VALUE or source != _VALUE:
                    raise _NotACopy
                self.accumulate(node.target, node.value)
            elif not isinstance(node.target, A.ArrayAccessNode):
                raise _NotACopy
            elif target == _VALUE and source == _ARITHMETIC:
                self.arithmetic[id(node)] = node
            elif target == _VALUE and self.is_scalar_call(
                node.value, {"double", "f64"}
            ):
                bits = _zero_bits(node.value.arguments[0])
                if bits is None:
                    raise _NotACopy
                self.zero_stores[id(node)] = (node, bits)
            elif target != _VALUE or source != _VALUE:
                conversion = self.conversion(node, target, source)
                if conversion is None:
                    raise _NotACopy
                self.conversions[id(node)] = (node, conversion)
            self.kinds[id(node)] = _STORE
            self.stores += 1
            return
        # An assignment used as a value can still undergo a conversion.
        if (
            isinstance(node, A.ExpressionStatementNode)
            and self.kind(node.expression) == _STORE
        ):
            return
        if isinstance(node, A.BlockNode) and all(
            self.kind(child) in {None, _STORE} for child in node.statements
        ):
            return
        raise _NotACopy

    def declare(self, node):
        if id(node) in self.seed_types:
            self.scope.declare(node.name, self.seed_types[id(node)])
            return
        # Only named, materialized local indices are eligible. Keep a
        # distinct binding even if two declarations share a type object.
        if (
            isinstance(node.var_type, A.PrimitiveType)
            and node.initial_value is not None
            and not node.qualifiers
            and not node.resource_qualifiers
        ):
            scalar = type_from_node(node.var_type)
            if scalar is not None and scalar.kind in {"i", "u"} and scalar.lanes == 1:
                local = copy(node.var_type)
                self.local_indices[id(local)] = local
                self.scope.declare(node.name, local)
                return
        super().declare(node)

    def private_index(self, access):
        if (
            not isinstance(access, A.ArrayAccessNode)
            or not isinstance(access.array_expr, A.IdentifierNode)
            or not isinstance(access.index_expr, A.IdentifierNode)
        ):
            raise _NotACopy
        index = self.scope.lookup(access.index_expr.name)
        if id(index) not in self.local_indices:
            raise _NotACopy
        return index

    def accumulate(self, target, value):
        """Permit a first load and same-local extrema updates in a reduction."""
        local = self.scope.lookup(target.name)
        if id(local) not in self.updated:
            raise _NotACopy
        if isinstance(value, A.ArrayAccessNode):
            return
        if not isinstance(value, A.FunctionCallNode) or (
            id(value) not in self.extrema and call_name(value) not in self.forwarders
        ):
            raise _NotACopy
        previous, other = value.arguments
        if isinstance(previous, A.ArrayAccessNode):
            previous, other = other, previous
        if not (
            isinstance(previous, A.IdentifierNode)
            and self.scope.lookup(previous.name) is local
            and isinstance(other, A.ArrayAccessNode)
        ):
            raise _NotACopy
        self.updated[id(local)] = True

    def conversion(self, node, target, source):
        # Keep implicit conversions to a single load and store. CUDA's
        # half-to-float intrinsic can also wrap a helper returning float
        # (e.g. an E4M3 decoder) in an explicit single-precision cast.
        if target == _VALUE and source is None:
            widen = True
            if self.is_scalar_call(node.value, _FLOAT_CASTS):
                operand = node.value.arguments[0]
                if not isinstance(operand, A.FunctionCallNode):
                    return None
                result = self.scope.functions.get(call_name(operand))
                if not isinstance(result, A.PrimitiveType) or result.name not in {
                    "float",
                    "f32",
                }:
                    return None
                scalar = "float"
            else:
                scalar = conversion_operand(self.scope, node.value, self.source_backend)
        elif (
            target is None
            and source == _VALUE
            and isinstance(node.value, A.ArrayAccessNode)
        ):
            widen = False
            scalar = conversion_operand(self.scope, node.target, self.source_backend)
        else:
            return None
        if scalar is None:
            return None
        # Metal resolves user functions before the builtins used by the
        # conversion helpers. Do not call a user overload by accident.
        if widen and not self.function_names.isdisjoint(_WIDENING_BUILTINS):
            return None
        if (
            scalar == "float"
            and ("asuint" if widen else "asfloat") in self.function_names
        ):
            return None
        if scalar in {"half", "bfloat16"} and "as_type" in self.function_names:
            return None
        return widen, scalar

    def visit_declaration(self, node):
        if not self.record(node, "var_type", local=True):
            self.visit(node)

    def rewrite(self):
        for store, bits in self.zero_stores.values():
            store.value = A.LiteralNode(bits, A.PrimitiveType("uint64_t"))
        for node, field, declared in self.declarations:
            word = A.PrimitiveType("uint64_t")
            if _kind(declared) == _BUFFER:
                wrapper = copy(declared)
                if isinstance(wrapper, A.ArrayType):
                    wrapper.element_type = word
                else:
                    wrapper.generic_args = [word]
                word = wrapper
            setattr(node, field, word)
            if isinstance(node, A.VariableNode):
                node.vtype = word
                if id(node) in self.seed_types:
                    node.initial_value = A.LiteralNode(0, word)


def copy_double_words(program, source_backend):
    """Use unsigned 64-bit storage for proven operations."""
    if not isinstance(program, A.ShaderNode):
        return
    forwarders = drop_unused_double_overloads(program)
    doubles = {id(node) for node in program.walk() if _double(node)}
    if not doubles:
        return
    check = _Copies(program, source_backend, forwarders or {})
    try:
        check.collect()
        check.run_program()
        # All double types need proof. A zero-initialized local must
        # participate in at least one validated minimum or maximum.
        if (
            check.types != doubles
            or check.pending_indices
            or not all(check.updated.values())
        ):
            raise _NotACopy
    except _NotACopy:
        # Another entry in the translation unit may require unsupported
        # arithmetic. Only retry after entry selection drops unreachable code.
        program.metal_double_retry_source = source_backend
        return
    if check.stores or check.comparisons or check.conversions or check.scaled_indices:
        check.rewrite()
        combine_double_words(program, check.arithmetic, check.saved_indices)
        compare_double_words(program, check.comparisons)
        select_double_words(program, check.extrema)
        convert_double_words(
            program, check.conversions, source_backend, check.scaled_indices
        )
