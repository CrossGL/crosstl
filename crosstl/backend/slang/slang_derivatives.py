"""Slang's automatic differentiation: ``fwd_diff(f)`` and ``bwd_diff(f)`` as functions of the module.

A ``DifferentialPair<T>`` becomes a structure of a value ``p`` and its differential ``d``. ``fwd_diff(f)`` gets a function
that takes and returns pairs (:mod:`.slang_forward_derivative`), ``bwd_diff(f)`` one that runs ``f`` and then its
statements in reverse (:mod:`.slang_backward_derivative`)::

    [Differentiable] float f(float x) { return x * x; }     DifferentialPair_float f_fwd(DifferentialPair_float dpx);
                                                            void f_bwd(inout DifferentialPair_float dpx, float dResult);

Both work on the bodies this importer has rewritten, so generics, properties and operators need no rules of their own.
"""

from __future__ import annotations

import copy
import re

from .slang_derivative_rules import SOURCES
from .slang_member_types import alias_target
from .slang_object_nodes import (
    ObjectProblem,
    generic_parameters_of,
    is_static,
    node_name,
    nodes_below,
    plain_function,
    reference,
)
from .slang_type_names import (
    array_element,
    split_generic,
    strip_array,
    vector_parts,
)
from .SlangAst import (
    ASTNode,
    CallNode,
    CastNode,
    FunctionCallNode,
    InitializerListNode,
    MemberAccessNode,
    MethodCallNode,
    ReturnNode,
    StructNode,
    VariableNode,
)

__all__ = ["DERIVATIVE_NAMES", "Derivatives"]

PAIR = "DifferentialPair"
_POINTER_PAIR = "DifferentialPtrPair"
_MODES = {
    "fwd_diff": "fwd",
    "__fwd_diff": "fwd",
    "bwd_diff": "bwd",
    "__bwd_diff": "bwd",
}
DERIVATIVE_NAMES = re.compile(
    r"^(?:(?:__)?(?:fwd|bwd)_diff|diffPair|detach|dzero|dadd)$|\bDifferential(?:Ptr)?Pair\b|\.Differential\b"
)
_REAL = re.compile(r"(?:half|float|double|float(?:16|32|64)_t)(?:[1-4](?:x[1-4])?)?")
_CONFORMS = frozenset({"IDifferentiable", "IDifferentiablePtrType"})
_DIFFERENTIABLE_BOUNDS = frozenset(
    {"IFloat", "__BuiltinFloatingPointType", "__BuiltinRealType"}
)
_MARKS = frozenset(
    {"differentiable", "forwarddifferentiable", "backwarddifferentiable"}
)


def attribute_target(function, wanted):
    """``g`` of ``[ForwardDerivative(g)]`` on ``function``, or ``None``."""
    for item in getattr(function, "attributes", None) or []:
        if isinstance(item, dict) and str(item.get("name", "")).lower() == wanted:
            arguments = item.get("arguments") or [None]
            return node_name(arguments[0]) or str(arguments[0])
    return None


def has_mark(function, names):
    return any(
        isinstance(item, dict) and str(item.get("name", "")).lower() in names
        for item in getattr(function, "attributes", None) or []
    )


class Derivatives:
    """Methods of the importer in :mod:`.slang_object_import`."""

    # ------------------------------------------------------------ types

    def differential(self, kind):
        """The type of the differential of a ``kind``, or ``None`` for a type without one."""
        if not kind:
            return None
        kind = self.resolved(kind)
        if _REAL.fullmatch(kind):
            return kind
        parts = vector_parts(kind)
        if parts:
            return kind if _REAL.fullmatch(parts[0]) else None
        if split_generic(kind)[0] == "matrix":
            return kind if _REAL.fullmatch(split_generic(kind)[1][0]) else None
        if array_element(kind) is not None:
            base = strip_array(kind)
            made = self.differential(base)
            return None if made is None else made + kind[len(base) :]
        struct = self.struct_of(kind)
        if struct is None:
            return None
        if struct.name in self.differentials:
            return self.differentials[struct.name]
        made = self.instances.get(struct.name)
        if made is not None and made[0] == PAIR:
            return self.pair_type(self.differential(made[1][0]))
        bounds = getattr(struct, "conformances", None) or []
        if not any(self.conforms(bounds, item) for item in _CONFORMS):
            return None
        written = alias_target(struct, "Differential")
        if written is not None:
            self.differentials[struct.name] = self.resolved(written)
            return self.differentials[struct.name]
        # A structure whose members all have a differential is its own.
        self.differentials[struct.name] = struct.name
        fields = self.fields(struct)
        kinds = [self.differential(self.member_type(item)) for item in fields]
        if all(
            made is not None and made == self.resolved(self.member_type(item))
            for made, item in zip(kinds, fields)
        ):
            return struct.name
        return self.differential_struct(struct, fields)

    def differential_struct(self, struct, fields):
        """``S_Differential`` with the members of ``S`` that have a differential."""
        name = self.unique(f"{struct.name}_Differential")
        self.differentials[struct.name] = self.differentials[name] = name
        made = StructNode(name, [])
        for field in ("methods", "typedefs", "enums", "structs"):
            setattr(made, field, [])
        made.conformances = ["IDifferentiable"]
        made.qualifiers, made.variable_declarations = [], []
        made.generic_constraints, made.generic_parameters = [], None
        made.is_forward_declaration = False
        for item in fields:
            kind = self.differential(self.member_type(item))
            if kind is not None and "no_diff" not in (item.qualifiers or []):
                made.members.append(VariableNode(kind, item.name))
        self.structs[name] = made
        self.write_struct(made)
        return name

    def pair_type(self, kind):
        return self.lower_type(f"{PAIR}<{kind}>")

    def pair_parts(self, kind):
        """``T`` when ``kind`` is a ``DifferentialPair<T>``."""
        made = self.instances.get(self.resolved(kind) or "")
        return made[1][0] if made is not None and made[0] == PAIR else None

    def name_pair_member(self, node):
        """``pair.v`` is another name of ``pair.p``."""
        if node.member == "v" and self.pair_parts(self.type_of(node.object)):
            node.member = "p"

    def declare_pairs(self, base):
        if base in (PAIR, _POINTER_PAIR) and base not in self.generic_structs:
            self.declare_builtin_struct(
                base, "<T>", [("T", "p"), ("T.Differential", "d")]
            )

    def zero_differential(self, kind):
        """The zero of the differential type ``kind``, as a node nothing rewrites again."""
        if _REAL.fullmatch(kind):
            made = "0.0" if kind == "float" else CastNode(kind, "0.0")
        elif array_element(kind) is not None:
            element = array_element(kind)
            made = InitializerListNode(
                [self.zero_differential(element) for _ in range(self.count(kind))]
            )
        else:
            struct = self.struct_of(kind)
            made = FunctionCallNode(
                struct.name,
                [
                    self.zero_differential(self.resolved(self.member_type(item)))
                    for item in self.fields(struct)
                ],
            )
        return self.made(made) if isinstance(made, ASTNode) else made

    # ------------------------------------------------------------ calls

    def derivative_call(self, node, expected=None):
        """``fwd_diff(f)(...)``, ``diffPair(...)`` and ``T.dzero()`` rewritten, or ``None`` for any other node."""
        if isinstance(node, CallNode):
            function = self.derivative_function(node.callee)
            if function is None:
                return None
            return FunctionCallNode(function.name, self.arguments(node.args, function))
        if isinstance(node, MethodCallNode):
            return self.differential_method(node)
        if node.name == "diffPair" and "diffPair" not in self.functions:
            kind = self.type_of(node.args[0])
            if self.differential(kind) is None:
                raise ObjectProblem("a 'diffPair' of a value without a differential")
            values = [self.expression(item) for item in node.args]
            if len(values) == 1:
                values.append(self.zero_differential(self.differential(kind)))
            return FunctionCallNode(self.pair_type(kind), values)
        if node.name == "detach" and "detach" not in self.functions:
            # The call stays until the derivatives are made.
            node.args = [self.expression(item) for item in node.args]
            return node
        return None

    def derivative_function(self, callee):
        """The function ``fwd_diff(f)`` stands for."""
        if isinstance(callee, VariableNode) and not callee.vtype:
            base, explicit = split_generic(callee.name)
            if explicit is not None:
                for generic in self.generic_functions.get(base, []):
                    values = self.call_values(
                        generic, explicit, [None] * len(generic.params)
                    )
                    if values is not None:
                        return self.function_copy(generic, values, None)
            found = self.functions.get(callee.name) or []
            if len(found) != 1:
                raise ObjectProblem(f"the derivative of '{callee.name}'")
            return found[0]
        if isinstance(callee, FunctionCallNode) and callee.name in _MODES:
            (inner,) = callee.args
            return self.derivative(_MODES[callee.name], self.derivative_function(inner))
        return None

    def derivative_type(self, node):
        """The type of a node :meth:`derivative_call` rewrites."""
        if isinstance(node, CallNode):
            function = self.derivative_function(node.callee)
            return None if function is None else self.resolved(function.return_type)
        if node.name == "diffPair" and "diffPair" not in self.functions:
            return self.pair_type(self.type_of(node.args[0]))
        if node.name == "detach" and "detach" not in self.functions:
            return self.type_of(node.args[0])
        return None

    def differential_method(self, node):
        """``T.dzero()`` and ``T.dadd(a, b)`` of a type whose members slangc writes itself."""
        made = None
        if node.method in ("dzero", "dadd"):
            made = self.differential_method_type(node)
        if made is None:
            return None
        if node.method == "dzero":
            return self.zero_differential(made)
        first, second = (self.expression(item) for item in node.args)
        return self.sum_of(made, first, second)

    def differential_method_type(self, node):
        if (
            not isinstance(node.object, VariableNode)
            or self.lookup(node.object.name) is not None
        ):
            return None
        struct = self.struct_of(node.object.name)
        if struct is not None and self.has_method(struct, node.method):
            return None
        return self.differential(node.object.name)

    def sum_of(self, kind, first, second):
        """``first + second`` for two differentials; a structure is summed member by member."""
        from .SlangAst import BinaryOpNode

        struct = self.struct_of(kind)
        if struct is None:
            if array_element(kind) is not None:
                raise ObjectProblem("a sum of two arrays of differentials")
            return BinaryOpNode(first, "+", second)
        return FunctionCallNode(
            struct.name,
            [
                self.sum_of(
                    self.resolved(self.member_type(item)),
                    MemberAccessNode(copy.deepcopy(first), item.name),
                    MemberAccessNode(copy.deepcopy(second), item.name),
                )
                for item in self.fields(struct)
            ],
        )

    # ------------------------------------------------------------ functions

    def written_derivatives(self):
        """``{(attribute, function): derivative}`` from ``[ForwardDerivativeOf(f)]`` and its like."""
        if self.derivatives_of is None:
            self.derivatives_of = {}
            for functions in list(self.functions.values()):
                for function in functions:
                    for name in (
                        "forwardderivative",
                        "backwardderivative",
                        "primalsubstitute",
                    ):
                        target = attribute_target(function, f"{name}of")
                        if target is not None:
                            self.derivatives_of[name, target] = function.name
        return self.derivatives_of

    def written_derivative(self, attribute, function):
        name = attribute_target(function, attribute) or self.written_derivatives().get(
            (attribute, function.name)
        )
        found = self.functions.get(name) if name else None
        return found[0] if found else None

    def is_differentiable(self, function):
        return (
            getattr(function, "is_derivative", False)
            or has_mark(function, _MARKS)
            or any(
                self.written_derivative(item, function) is not None
                for item in (
                    "forwardderivative",
                    "backwardderivative",
                    "primalsubstitute",
                )
            )
        )

    def mark_differentials(self, function, made):
        """A parameter of a generic type has a differential where the bounds of the type say so."""
        plain = {
            item.name
            for item in generic_parameters_of(function)
            if not any(
                split_generic(bound)[0] in _DIFFERENTIABLE_BOUNDS
                or self.conforms([bound], "IDifferentiable")
                for bound in item.bounds
            )
        }
        for parameter, copied in zip(function.params, made.params):
            copied.has_no_differential = str(parameter.vtype) in plain

    def has_differential(self, parameter):
        return (
            "no_diff" not in (parameter.qualifiers or [])
            and not getattr(parameter, "has_no_differential", False)
            and self.differential(self.member_type(parameter)) is not None
        )

    def derivative(self, mode, function):
        """The function that computes ``function`` with its derivative; its body is written once all others are."""
        substitute = self.written_derivative("primalsubstitute", function)
        if substitute is not None:
            return self.derivative(mode, substitute)
        if has_mark(function, {"treatasdifferentiable"}):
            return self.derivative(mode, self.constant_function(function))
        written = self.written_derivative(
            "forwardderivative" if mode == "fwd" else "backwardderivative", function
        )
        if written is not None:
            return written
        key = mode, id(function)
        if key not in self.derived:
            made = plain_function(
                "void", self.unique(f"{function.name}_{mode}"), [], []
            )
            self.kept_alive.append(function)
            made.is_derivative = True
            self.derived[key] = made
            (self.forward_signature if mode == "fwd" else self.backward_signature)(
                function, made
            )
            self.functions[made.name] = [made]
            self.lowered.add(id(made))
            self.unfilled[id(made)] = mode, function, made
        return self.derived[key]

    def constant_function(self, function):
        """A differentiable function that calls ``function``, whose derivative is zero."""
        key = "constant", id(function)
        if key not in self.derived:
            self.kept_alive.append(function)
            call = FunctionCallNode(
                function.name, [reference(item.name) for item in function.params]
            )
            is_void = self.resolved(function.return_type) == "void"
            made = plain_function(
                function.return_type,
                self.unique(f"{function.name}_constant"),
                copy.deepcopy(function.params),
                [call if is_void else ReturnNode(call)],
            )
            self.functions[made.name] = [made]
            self.derived[key] = made
        return self.derived[key]

    def forward_signature(self, function, made):
        for parameter in function.params:
            copied = copy.deepcopy(parameter)
            if self.has_differential(parameter):
                copied.vtype = self.pair_type(self.member_type(parameter))
                copied.array_sizes = []
            made.params.append(copied)
        kind = self.resolved(function.return_type)
        differentiable = self.differential(kind) is not None and "no_diff" not in (
            function.qualifiers or []
        )
        made.return_type = self.pair_type(kind) if differentiable else kind

    def backward_signature(self, function, made):
        for parameter in function.params:
            copied = copy.deepcopy(parameter)
            qualifiers = set(parameter.qualifiers or [])
            kind = self.member_type(parameter)
            if self.has_differential(parameter):
                copied.array_sizes = []
                if "out" in qualifiers:
                    copied.vtype = self.differential(kind)
                    copied.qualifiers = []
                    copied.name = f"d_{parameter.name}"
                else:
                    copied.vtype = self.pair_type(kind)
                    copied.qualifiers = ["inout"]
            elif "out" in qualifiers:
                continue
            elif "inout" in qualifiers:
                copied.qualifiers = []
            made.params.append(copied)
        kind = self.differential(function.return_type)
        if kind is not None:
            made.params.append(VariableNode(kind, "dResult"))

    def fill_derivatives(self):
        """Write the bodies that are still missing, those of functions others are derived from first."""
        while self.unfilled:
            mode, function, made = next(iter(self.unfilled.values()))
            while id(function) in self.unfilled:
                mode, function, made = self.unfilled[id(function)]
            del self.unfilled[id(made)]
            if getattr(function, "is_declaration", False):
                raise ObjectProblem(
                    f"the derivative of '{function.name}', which has no body"
                )
            if mode == "fwd":
                from .slang_forward_derivative import forward_body as body
            else:
                from .slang_backward_derivative import backward_body as body
            made.body = body(self, function, made)
            self.written_functions.append(made)
            if self.pending:
                return

    def source_function(self, name, kind):
        """The function whose derivative the built-in ``name`` has for an argument of type ``kind``."""
        if name == "determinant":
            name = f"determinant{re.search(r'[1-4](?=x)', kind)[0]}"
        text = SOURCES.get(name)
        if text is None:
            return None
        key = name, kind
        if key not in self.derivative_sources:
            from .SlangLexer import SlangLexer
            from .SlangParser import SlangParser

            scalar = re.match(r"[a-z]+(?:\d+_t)?", kind)[0]
            text = re.sub(r"\bT\b", kind, re.sub(r"\bS\b", scalar, text))
            (made,) = (
                SlangParser(SlangLexer(text, preprocess=False).tokenize())
                .parse()
                .functions
            )
            made.name = self.unique(f"{name}_{kind}")
            made.is_derivative = True
            made.qualifiers = []
            self.functions[made.name] = [made]
            self.lower_function(made)
            self.derivative_sources[key] = made
        return self.derivative_sources[key]

    def free_method(self, struct, method):
        """The method as a function that takes its object, which only derivatives use."""
        key = struct.name, id(method)
        if key in self.free_methods:
            return self.free_methods[key]
        made = copy.deepcopy(method)
        made.name = self.unique(f"{struct.name}_{method.name}")
        self.functions[made.name] = [made]
        self.free_methods[key] = made
        self.lowered.add(id(made))
        if is_static(method):
            return made
        owner = "self_"
        mutating = has_mark(method, {"mutating"})
        parameter = VariableNode(struct.name, owner)
        parameter.qualifiers = ["inout"] if mutating else []
        if has_mark(method, {"nodiffthis"}):
            parameter.qualifiers.append("no_diff")
        local = {item.name for item in made.params} | {
            item.name
            for item in nodes_below(made.body)
            if isinstance(item, VariableNode) and item.vtype
        }
        fields = {item.name for item in struct.members if not is_static(item)} - local

        def rewritten(node):
            if isinstance(node, list):
                return [rewritten(item) for item in node]
            if not isinstance(node, ASTNode):
                return node
            if isinstance(node, VariableNode) and not node.vtype:
                if node.name == "this":
                    return reference(owner)
                if node.name in fields:
                    return MemberAccessNode(reference(owner), node.name)
                return node
            for field, value in list(vars(node).items()):
                if isinstance(value, (ASTNode, list)):
                    setattr(node, field, rewritten(value))
            if isinstance(node, FunctionCallNode) and self.has_method(
                struct, str(node.name)
            ):
                return MethodCallNode(reference(owner), node.name, node.args)
            return node

        made.body = rewritten(made.body)
        made.params.insert(0, parameter)
        return made

    def drop_detached(self, functions):
        """``detach(x)`` is ``x`` once every derivative is written."""

        def rewritten(node):
            for field, value in list(vars(node).items()):
                if isinstance(value, ASTNode):
                    setattr(node, field, plain(value))
                elif isinstance(value, list):
                    value[:] = [
                        plain(item) if isinstance(item, ASTNode) else item
                        for item in value
                    ]

        def plain(node):
            while (
                isinstance(node, FunctionCallNode)
                and node.name == "detach"
                and "detach" not in self.functions
            ):
                node = node.args[0]
            if isinstance(node, ASTNode) and id(node) not in seen:
                seen.add(id(node))
                rewritten(node)
            return node

        seen = set()
        for function in functions:
            plain(function)
