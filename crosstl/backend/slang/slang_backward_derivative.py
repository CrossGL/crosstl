"""The backward mode of Slang's automatic differentiation.

The function runs once and keeps the values its derivatives need. Then its steps run in reverse, and each adds its
part of the derivative to what it read::

    float y = sin(x) * k;        float t = sin(x);  float y = t * k;
                                 d_t += d_y * k;    d_k += d_y * t;    d_x += d_t * cos(x);

:mod:`.slang_backward_steps` finds the steps, :mod:`.slang_backward_rules` has the rule of each operation.
"""

from __future__ import annotations

import copy

from .slang_backward_rules import Rules
from .slang_backward_steps import (
    Call,
    Choice,
    Declare,
    Effect,
    Loop,
    Place,
    Steps,
    Store,
    Value,
    Variable,
)
from .slang_derivative_rules import names_in
from .slang_derivative_scope import root_of
from .slang_object_nodes import nodes_below, reference
from .slang_type_names import strip_array
from .SlangAst import (
    ArrayAccessNode,
    AssignmentNode,
    BinaryOpNode,
    BreakNode,
    CastNode,
    ForNode,
    FunctionCallNode,
    IfNode,
    InitializerListNode,
    MemberAccessNode,
    MethodCallNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
)

__all__ = ["backward_body"]

# Values that are written out again where they are used.
_REPEATED = frozenset({"constant", "view", "same"})
_PURE = frozenset({"binary", "negate", "builtin", "build", "choose"})


def backward_body(importer, function, made):
    steps = Steps(importer, function, made)
    try:
        return _Backward(steps).build()
    finally:
        steps.close()


def member(node, name):
    return MemberAccessNode(copy.deepcopy(node), name)


class _Backward(Rules):
    """Writes the forward and the reverse sweep of the steps."""

    def __init__(self, steps):
        self.steps = steps
        self.importer = steps.importer
        self.function = steps.function
        self.made = steps.made
        self.fresh = steps.fresh
        self.adjoints = {}  # id of a value or variable -> name of its differential
        self.outs = {}  # id of a block -> the reverse statements written for it so far
        self.block = None
        self.kept = {}  # id -> values the reverse sweep reads
        self.live = set()
        self.trips = {}
        self.pairs = {}
        self.shares = {}  # id of a value -> how many steps add to its differential
        self.unchanged = set()  # differentials nothing writes after the first read

    # ------------------------------------------------------------ the whole body

    def build(self):
        result = self.steps.steps()
        self.name_pairs()
        self.count_shares(self.steps.top)
        backward = self.reverse(self.steps.top, lambda: self.seed(result))
        self.find_live()
        before = self.parameters()
        hoisted, forward = self.hoisted(), self.forward(self.steps.top)
        return [*before, *hoisted, *forward, *backward, *self.finish()]

    def name_pairs(self):
        """Name the pair of each parameter and remember which parameter of the derivative it is."""
        rest = list(self.made.params)
        for parameter in self.function.params:
            qualifiers = set(parameter.qualifiers or [])
            found = self.steps.known[parameter.name]
            if "out" in qualifiers:
                if found.is_active:
                    own = rest.pop(0)
                    self.adjoints[id(found)] = own.name
                continue
            own = rest.pop(0)
            if self.importer.has_differential(parameter):
                own.name = self.fresh(f"dp_{parameter.name}")
                self.pairs[id(found)] = own.name

    def count_shares(self, block):
        def shared(item):
            if isinstance(item, Place):
                item = item.root
            if isinstance(item, Value):
                self.shares[id(item)] = self.shares.get(id(item), 0) + 1
                if item.op in ("view", "same"):
                    shared(item.args[0])

        for step in block:
            if isinstance(step, Value):
                if step.op not in ("view", "same"):
                    for item in step.args:
                        shared(item)
            elif isinstance(step, Store):
                shared(step.value)
            elif isinstance(step, Call):
                for value, _ in step.arguments:
                    shared(value)
            elif isinstance(step, Choice):
                self.count_shares(step.first)
                self.count_shares(step.second)
            elif isinstance(step, Loop):
                self.count_shares(step.body)

    def seed(self, result):
        """Where the reverse sweep starts: the differentials of what the function wrote."""
        for parameter in self.function.params:
            if "inout" in (parameter.qualifiers or []):
                found = self.steps.known[parameter.name]
                if id(found) in self.pairs:
                    name = self.adjoint_name(found)
                    self.out.append(
                        AssignmentNode(
                            VariableNode(self.differential(found.kind), name),
                            member(reference(self.pairs[id(found)]), "d"),
                        )
                    )
        if isinstance(result, Variable) and result.is_active:
            self.adjoints[id(result)] = "dResult"
        elif isinstance(result, Value) and result.is_active:
            if result.op in ("view", "same", "parameter"):
                self.contribute(result, reference("dResult"), result.kind)
            else:
                self.adjoints[id(result)] = "dResult"
                self.unchanged.add("dResult")

    def parameters(self):
        made = []
        for parameter in self.function.params:
            found = self.steps.known[parameter.name]
            pair = self.pairs.get(id(found))
            if id(found) not in self.live:
                continue
            variable = VariableNode(found.kind, parameter.name)
            if "out" in (parameter.qualifiers or []):
                made.append(variable)
            elif pair is not None:
                made.append(AssignmentNode(variable, member(reference(pair), "p")))
        return made

    def finish(self):
        made = []
        for parameter in self.function.params:
            found = self.steps.known[parameter.name]
            pair = self.pairs.get(id(found))
            if pair is not None:
                name = self.adjoints.get(id(found))
                made.append(
                    AssignmentNode(
                        member(reference(pair), "d"),
                        self.zero(found.kind) if name is None else reference(name),
                    )
                )
        return made

    # ------------------------------------------------------------ values the reverse sweep reads

    def saved(self, value):
        """``value`` as the reverse sweep reads it."""
        if isinstance(value, str):
            return value
        if value.op == "constant":
            for name in names_in(value.node):
                self.keep(self.steps.known[name])
            return copy.deepcopy(value.node)
        if value.op == "same" and self.kind_of(value.args[0]) == value.kind:
            return self.saved(value.args[0])
        if value.op == "view":
            return self.path(value.args[0], self.saved)
        self.keep(value)
        loops = value.block.loops
        if not loops:
            return reference(value.name)
        return self.slot(value, loops)

    def keep(self, value):
        self.kept[id(value)] = value

    def slot(self, value, loops):
        index = None
        for loop in loops:
            count = reference(loop.count)
            index = (
                count
                if index is None
                else BinaryOpNode(BinaryOpNode(index, "*", str(loop.limit)), "+", count)
            )
        if not hasattr(value, "slots"):
            value.slots = self.fresh(f"{value.name}_kept")
        return ArrayAccessNode(reference(value.slots), index)

    def path(self, place, use):
        """The path of ``place``; ``use`` writes the values in it."""
        root = place.root
        node = reference(root.name) if isinstance(root, Variable) else use(root)
        return self.walked(node, place.steps, use)

    def walked(self, node, steps, use):
        for step in steps:
            node = (
                ArrayAccessNode(node, use(step[0]))
                if isinstance(step, list)
                else MemberAccessNode(node, step)
            )
        return node

    def hoisted(self):
        """Variables for the kept values of inner blocks: arrays with one element per iteration in a loop."""
        made = []
        for value in self.kept.values():
            if value.block is self.steps.top or value.op == "parameter":
                continue
            loops = value.block.loops
            if not loops:
                made.append(VariableNode(value.kind, value.name))
                continue
            count = 1
            for loop in loops:
                count *= loop.limit
            base = strip_array(value.kind)
            kind = f"{base}[{count}]{value.kind[len(base):]}"
            made.append(VariableNode(kind, value.slots))
        return made

    # ------------------------------------------------------------ what the forward sweep must compute

    def find_live(self):
        for value in list(self.kept.values()):
            self.need(value)
        count = None
        while count != len(self.live):
            count = len(self.live)
            self.live_steps(self.steps.top)
        self.uses = {}
        self.count_uses(self.steps.top)

    def need(self, item):
        if isinstance(item, Place):
            self.need(item.root)
            for step in item.steps:
                if isinstance(step, list):
                    self.need(step[0])
        elif isinstance(item, (Value, Variable)) and id(item) not in self.live:
            self.live.add(id(item))
            if isinstance(item, Value):
                for argument in item.args:
                    self.need(argument)
                if item.node is not None and item.op in ("opaque", "constant"):
                    self.need_names(item.node)

    def need_names(self, node):
        for name in names_in(node):
            found = self.steps.known.get(name)
            if found is not None:
                found.is_named = True
                self.need(found)

    def live_steps(self, block):
        """Whether anything in ``block`` runs; marks what those steps read."""
        any_live = False
        for step in block:
            alive = False
            if isinstance(step, Value):
                alive = id(step) in self.live
                if step.op == "opaque" and any(
                    id(item.root) in self.live for item in step.detail or []
                ):
                    alive = True
                if step.op == "opaque" and not alive and self.has_effects(step.node):
                    alive = True
                if alive:
                    self.need(step)
            elif isinstance(step, Store):
                alive = id(step.place.root) in self.live
                if alive:
                    self.need(step.place)
                    self.need(step.value)
            elif isinstance(step, Effect):
                alive = True
                self.need_names(step.node)
            elif isinstance(step, Call):
                alive = (
                    step.result is not None
                    and id(step.result) in self.live
                    or any(
                        place is not None and id(place.root) in self.live
                        for _, place in step.arguments
                    )
                    or self.has_effects(step.node)
                )
                if alive:
                    for value, place in step.arguments:
                        self.need(value if place is None else place)
            elif isinstance(step, Choice):
                first, second = self.live_steps(step.first), self.live_steps(
                    step.second
                )
                alive = first or second
                if alive:
                    self.need(step.condition)
            elif isinstance(step, Loop):
                alive = self.live_steps(step.body) or id(step) in self.trips
                if alive and step.condition is not None:
                    self.need_names(step.condition)
            step_is_live = getattr(step, "is_live", False) or alive
            step.is_live = step_is_live
            any_live = any_live or alive and not isinstance(step, Declare)
        return any_live

    def has_effects(self, node, seen=None):
        """Whether calls in ``node`` write memory of the module."""
        seen = set() if seen is None else seen
        for item in nodes_below(node):
            if isinstance(item, MethodCallNode):
                if str(item.method).startswith(("Store", "Append", "Interlocked")):
                    return True
                functions = self.importer.functions.get(str(item.method), [])
            elif isinstance(item, FunctionCallNode):
                if str(item.name).startswith(("Interlocked", "Atomic")):
                    return True
                functions = self.importer.functions.get(str(item.name), [])
            else:
                continue
            for function in functions:
                if id(function) in seen:
                    continue
                seen.add(id(function))
                local = {item.name for item in function.params} | {
                    item.name
                    for item in nodes_below(function.body)
                    if isinstance(item, VariableNode) and item.vtype
                }
                for inner in nodes_below(function.body):
                    if isinstance(inner, AssignmentNode):
                        root = root_of(inner.left)
                        if not getattr(inner.left, "vtype", None) and (
                            root is None or root.name not in local
                        ):
                            return True
                if self.has_effects(function.body, seen):
                    return True
        return False

    def count_uses(self, block):
        def used(item, times=1):
            if isinstance(item, Place):
                used(item.root)
                for step in item.steps:
                    if isinstance(step, list):
                        used(step[0])
            elif isinstance(item, Value):
                if item.op in _REPEATED:
                    # Its own arguments are written wherever it is.
                    for argument in item.args:
                        used(argument, times)
                if item.block is not self.block:
                    times += 1
                self.uses[id(item)] = self.uses.get(id(item), 0) + times

        saved, self.block = self.block, block
        for step in block:
            if not step.is_live:
                continue
            if isinstance(step, Value) and step.op not in _REPEATED:
                for argument in step.args:
                    used(argument)
            elif isinstance(step, Store):
                used(step.place)
                used(step.value)
            elif isinstance(step, Call):
                for value, place in step.arguments:
                    used(value if place is None else place)
            elif isinstance(step, Choice):
                used(step.condition)
                self.count_uses(step.first)
                self.count_uses(step.second)
            elif isinstance(step, Loop):
                self.count_uses(step.body)
        self.block = saved

    # ------------------------------------------------------------ the forward sweep

    def use(self, value):
        """``value`` as the forward sweep reads it."""
        if isinstance(value, str):
            return value
        if self.is_inlined(value):
            return self.computed(value)
        return reference(value.name)

    def is_inlined(self, value):
        if getattr(value, "is_named", False):
            return False
        if value.op in _REPEATED:
            return True
        return (
            value.op in _PURE
            and id(value) not in self.kept
            and self.uses.get(id(value), 0) == 1
        )

    def computed(self, value):
        op, args = value.op, value.args
        if op in ("opaque", "constant"):
            return copy.deepcopy(value.node)
        if op in ("read", "view"):
            return self.path(args[0], self.use)
        if op == "same":
            made = self.use(args[0])
            if self.kind_of(args[0]) != value.kind and not isinstance(made, str):
                return CastNode(value.kind, made)
            return made
        if op == "negate":
            return UnaryOpNode("-", self.use(args[0]))
        if op == "binary":
            return BinaryOpNode(self.use(args[0]), value.detail, self.use(args[1]))
        made = [self.use(item) for item in args]
        if op == "builtin":
            return FunctionCallNode(value.detail, made)
        if op == "choose":
            return TernaryOpNode(*made)
        node = copy.copy(value.node)
        if isinstance(node, CastNode):
            node.expression = made[0]
        elif isinstance(node, InitializerListNode):
            node.elements = made
        else:
            node.args = made
        return node

    def forward(self, block):
        out = []
        for step in block:
            if not step.is_live:
                if isinstance(step, Declare) and id(step.variable) in self.live:
                    out.append(VariableNode(step.variable.kind, step.variable.name))
                continue
            if isinstance(step, Value):
                if not self.is_inlined(step):
                    self.give(step, self.computed(step), out)
            elif isinstance(step, Store):
                out.append(
                    AssignmentNode(
                        self.path(step.place, self.use), self.use(step.value)
                    )
                )
            elif isinstance(step, Effect):
                out.append(copy.deepcopy(step.node))
            elif isinstance(step, Call):
                node = self.call_node(step)
                if step.result is not None and id(step.result) in self.live:
                    self.give(step.result, node, out)
                else:
                    out.append(node)
            elif isinstance(step, Choice):
                first, second = self.forward(step.first), self.forward(step.second)
                condition = self.use(step.condition)
                if not first:
                    condition, first, second = UnaryOpNode("!", condition), second, []
                out.append(IfNode(condition, first, second or None))
            elif isinstance(step, Loop):
                self.forward_loop(step, out)
        return out

    def give(self, value, node, out):
        """Write the statements that compute ``value``."""
        is_kept = id(value) in self.kept
        loops = value.block.loops
        if is_kept and not loops and value.block is not self.steps.top:
            out.append(AssignmentNode(reference(value.name), node))
            return
        out.append(AssignmentNode(VariableNode(value.kind, value.name), node))
        if is_kept and loops:
            out.append(AssignmentNode(self.slot(value, loops), reference(value.name)))

    def call_node(self, step):
        made = [
            self.use(value) if place is None else self.path(place, self.use)
            for value, place in step.arguments
        ]
        node = copy.copy(step.node)
        if isinstance(node, MethodCallNode):
            node.object, node.args = made[0], made[1:]
        else:
            node.args = made
        return node

    def forward_loop(self, step, out):
        trips = self.trips.get(id(step))
        count = reference(step.count)
        body = []
        if step.condition is not None:
            body.append(
                IfNode(
                    UnaryOpNode("!", copy.deepcopy(step.condition)), [BreakNode()], None
                )
            )
        body.extend(self.forward(step.body))
        if trips is not None:
            # The number of iterations so far; the last one counts.
            loops = trips.block.loops
            hoisted = trips.block is not self.steps.top and not loops
            out.append(
                AssignmentNode(
                    (
                        reference(trips.name)
                        if hoisted
                        else VariableNode("int", trips.name)
                    ),
                    "0",
                )
            )
            body.append(
                AssignmentNode(
                    reference(trips.name), BinaryOpNode(copy.deepcopy(count), "+", "1")
                )
            )
        out.append(self.counted(step, "0", ("<", str(step.limit)), "INC", body))
        if trips is not None and trips.block.loops:
            out.append(
                AssignmentNode(
                    self.slot(trips, trips.block.loops), reference(trips.name)
                )
            )

    def counted(self, step, start, test, direction, body):
        made = ForNode(
            AssignmentNode(VariableNode("int", step.count), start),
            BinaryOpNode(reference(step.count), *test),
            UnaryOpNode(f"POST_{direction}REMENT", reference(step.count)),
            body,
        )
        made.max_iters = str(step.limit)
        return made

    # ------------------------------------------------------------ the reverse sweep

    @property
    def out(self):
        return self.outs[id(self.block)]

    def reverse(self, block, before=None):
        saved, self.block = self.block, block
        self.outs[id(block)] = made = []
        if before is not None:
            before()
        for step in reversed(block):
            self.reverse_step(step)
        self.block = saved
        return made

    def reverse_step(self, step):
        if isinstance(step, Value):
            for place in step.detail if step.op == "opaque" and step.detail else ():
                self.clear(place)
            name = self.adjoints.get(id(step))
            if name is not None:
                self.rule(step, reference(name))
        elif isinstance(step, Store):
            path = self.adjoint_path(step.place, only_declared=True)
            if path is not None:
                self.contribute(step.value, copy.deepcopy(path), step.place.kind)
                self.clear(step.place)
        elif isinstance(step, Effect):
            for place in step.written:
                self.clear(place)
        elif isinstance(step, Call):
            self.reverse_call(step)
        elif isinstance(step, Choice):
            first, second = self.reverse(step.first), self.reverse(step.second)
            if first or second:
                condition = self.saved(step.condition)
                if not first:
                    condition, first, second = UnaryOpNode("!", condition), second, []
                self.out.append(IfNode(condition, first, second or None))
        elif isinstance(step, Loop):
            self.reverse_loop(step)

    def reverse_loop(self, step):
        for variable in self.carried(step.body):
            # An iteration may add to what the one before it, which runs later, reads.
            self.adjoint(variable)
        body = self.reverse(step.body)
        if not body:
            return
        trips = Value("count", self.fresh("count"), "int")
        trips.block = self.block
        self.trips[id(step)] = trips
        count = self.saved(trips)
        self.out.append(
            self.counted(step, BinaryOpNode(count, "-", "1"), (">=", "0"), "DEC", body)
        )

    def carried(self, block):
        """The variables from outside that ``block`` both writes and reads."""
        written, read = {}, set()

        def places(steps):
            for step in steps:
                if isinstance(step, Store):
                    yield step.place, True
                elif isinstance(step, Value) and step.op == "read":
                    yield step.args[0], False
                elif isinstance(step, Call):
                    for value, place in step.arguments:
                        if place is not None:
                            yield place, True
                            yield place, False
                elif isinstance(step, Choice):
                    yield from places(step.first)
                    yield from places(step.second)
                elif isinstance(step, Loop):
                    yield from places(step.body)

        inner = []
        waiting = [block]
        while waiting:
            for step in (item := waiting.pop()):
                if isinstance(step, Choice):
                    waiting.extend([step.first, step.second])
                elif isinstance(step, Loop):
                    waiting.append(step.body)
            inner.append(id(item))
        for place, is_write in places(block):
            root = place.root
            if (
                isinstance(root, Variable)
                and root.is_active
                and id(root.block) not in inner
            ):
                if is_write:
                    written[id(root)] = root
                else:
                    read.add(id(root))
        return [root for key, root in written.items() if key in read]

    def reverse_call(self, step):
        function = step.function
        result = step.result and self.adjoints.get(id(step.result))
        reaches = result is not None or any(
            place is not None and self.adjoint_path(place, only_declared=True)
            for _, place in step.arguments
        )
        if not reaches and not self.runs_always(function):
            return
        derivative = self.importer.derivative("bwd", function)
        arguments, after = [], []
        for parameter, (value, place) in zip(function.params, step.arguments):
            qualifiers = set(parameter.qualifiers or [])
            kind = self.importer.resolved(self.importer.member_type(parameter))
            if not self.importer.has_differential(parameter):
                if "out" not in qualifiers:
                    arguments.append(self.saved(value))
                continue
            seed = self.zero(kind)
            if place is not None:
                path = self.adjoint_path(place, only_declared=True)
                if path is not None:
                    seed = self.hold(path, self.differential(kind), always=True)
                    self.clear(place)
            if "out" in qualifiers:
                arguments.append(seed)
                continue
            pair_kind = self.importer.pair_type(kind)
            name = self.fresh("pair")
            self.steps.declare(name, pair_kind)
            primal = self.saved(value)
            if self.kind_of(value) != kind and not isinstance(primal, str):
                primal = CastNode(kind, primal)
            self.out.append(
                AssignmentNode(
                    VariableNode(pair_kind, name),
                    FunctionCallNode(pair_kind, [primal, seed]),
                )
            )
            arguments.append(reference(name))
            after.append((value if place is None else place, name, kind))
        kind = self.importer.resolved(function.return_type)
        if self.importer.differential(kind) is not None and len(arguments) < len(
            derivative.params
        ):
            arguments.append(self.zero(kind) if result is None else reference(result))
        self.out.append(FunctionCallNode(derivative.name, arguments))
        for target, name, kind in after:
            self.contribute(target, member(reference(name), "d"), kind)

    def runs_always(self, function, seen=None):
        """Whether a derivative the program wrote itself runs below ``function``: it may do more than return."""
        seen = set() if seen is None else seen
        if id(function) in seen:
            return False
        seen.add(id(function))
        if self.importer.written_derivative("backwardderivative", function):
            return True
        return any(
            self.runs_always(found, seen)
            for item in nodes_below(function.body)
            if isinstance(item, FunctionCallNode)
            for found in self.importer.functions.get(str(item.name), [])
        )
