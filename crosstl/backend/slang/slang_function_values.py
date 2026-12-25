"""Slang functions that are values: ``(int x) => x * c``, a parameter ``IFunc<int, int> f`` and ``functype (int) -> int f``.

CrossGL calls functions by name only. A function expression becomes a function that also takes the values it captures,
and a function with such a parameter gets a copy for each function a call passes::

    int apply<F : IFunc<int, int>>(F f, int x) { return f(x); }      int f_1(int c, int x) { return x * c; }
    int y = apply((int x) => x * c, 4);                              int apply_f_1(int c, int x) { return f_1(c, x); }
                                                                     int y = apply_f_1(c, 4);
"""

from __future__ import annotations

from .slang_object_nodes import (
    ObjectProblem,
    nodes_below,
    plain_function,
    reference,
)
from .slang_type_names import split_generic, unify
from .SlangAst import (
    AssignmentNode,
    BlockNode,
    FunctionCallNode,
    ReturnNode,
    VariableNode,
)

__all__ = ["FunctionValues", "callable_bounds", "is_lambda"]

# The "type" of a variable that stands for a function, followed by the function's name.
_MARK = "lambda:"
_INTERFACES = frozenset(
    {"IFunc", "IMutatingFunc", "IDifferentiableFunc", "IDifferentiableMutatingFunc"}
)


def is_lambda(node):
    return isinstance(node, FunctionCallNode) and node.name == "lambda" and node.args


def callable_bounds(parameter):
    """The ``IFunc<R, A...>`` among the bounds of a generic parameter."""
    return [item for item in parameter.bounds if split_generic(item)[0] in _INTERFACES]


class FunctionValues:
    """Methods of the importer in :mod:`.slang_object_import`."""

    def name_callable_parameters(self, functions):
        """Give each parameter ``IFunc<R, A> f`` a generic type of its own, so that each call makes a copy."""
        for function in functions:
            added = []
            for parameter in function.params:
                alias = self.aliases.get(str(parameter.vtype))
                bound = str(alias.original_type if alias else parameter.vtype)
                if split_generic(bound)[0] in _INTERFACES:
                    name = self.unique(f"Function{len(added)}")
                    added.append(f"{name} : {bound}")
                    parameter.vtype = name
            if added:
                written = str(getattr(function, "generic_parameters", None) or "<>")
                own = written[1:-1].strip()
                function.generic_parameters = (
                    f"<{', '.join([*([own] if own else []), *added])}>"
                )
                function.is_generic = True

    def pass_captured(self, node):
        """Call the function a function value stands for, with the values it captured."""
        variable = str(self.lookup(node.name))
        if not variable.startswith(_MARK):
            return None
        node.name = variable.partition(":")[2]
        node.args = [
            *(reference(item) for item in self.lambdas.get(node.name, ())),
            *node.args,
        ]
        return self.functions[node.name][0]

    def function_value(self, variable, node):
        """``let f = (int x) => x * c;`` as a function that also takes the values it captures."""
        parameters = [*node.args[:-1]]
        body = node.args[-1]
        if isinstance(body, str) and body.startswith("{"):
            body = self.parsed_block(body)
        if isinstance(body, VariableNode) and body.vtype:
            raise ObjectProblem("a function expression with this body")
        inner = [
            item
            for item in nodes_below(body)
            if isinstance(item, VariableNode) and item.vtype
        ]
        own = {parameter.name for parameter in (*parameters, *inner)}
        made, captured = [], {}
        for item in list(nodes_below(body)):
            if isinstance(item, FunctionCallNode) and isinstance(item.name, str):
                self.pass_captured(item)
        for item in nodes_below(body):
            if not isinstance(item, VariableNode) or item.name in own:
                continue
            if item.name == "this":
                raise ObjectProblem("a function expression that names its object")
            kind = next(
                (
                    scope[item.name]
                    for scope in reversed(self.scopes[1:])
                    if item.name in scope
                ),
                None,
            ) or next(
                (
                    self.member_type(member)
                    for member in getattr(self.receiver, "members", None) or []
                    if member.name == item.name
                ),
                None,
            )
            if kind is None:
                continue
            if item.name not in captured:
                # The function keeps the value the variable or member has here.
                kept = VariableNode(kind, self.temporary())
                made.append(AssignmentNode(kept, reference(item.name)))
                self.declare(kept)
                captured[item.name] = kept
            item.name = captured[item.name].name
        values = [VariableNode(kept.vtype, kept.name) for kept in captured.values()]
        self.scopes.append({})
        for parameter in (*values, *parameters, *inner):
            self.declare(parameter)
        kind = self.result_type(body)
        self.scopes.pop()
        if kind is None:
            raise ObjectProblem("a function expression whose result type is not known")
        function = plain_function(
            kind,
            self.unique(variable.name),
            [*values, *parameters],
            (
                body.statements
                if isinstance(body, BlockNode)
                else [body if kind == "void" else ReturnNode(body)]
            ),
        )
        self.functions[function.name] = [function]
        self.written_functions.append(function)
        self.pending.append((self.lower_function, function))
        self.lambdas[function.name] = [kept.name for kept in values]
        self.scopes[-1][variable.name] = f"{_MARK}{function.name}"
        return made

    def parsed_block(self, text):
        from .SlangLexer import SlangLexer
        from .SlangParser import SlangParser

        tokens = SlangLexer(text, preprocess=False).tokenize()
        return BlockNode(SlangParser(tokens).parse_block())

    def result_type(self, body):
        if not isinstance(body, BlockNode):
            return self.type_of(body)
        values = [
            item.value for item in nodes_below(body) if isinstance(item, ReturnNode)
        ]
        if all(value is None for value in values):
            return "void"
        kinds = {self.type_of(value) for value in values}
        return kinds.pop() if len(kinds) == 1 else None

    # ------------------------------------------------------------ passed functions

    def passed_functions(self, arguments):
        """``arguments`` with each function expression declared in front of the statement."""
        made = []
        for item in arguments:
            if is_lambda(item):
                if self.before is None:
                    raise ObjectProblem("a function expression outside a statement")
                name = self.temporary()
                self.before.extend(self.function_value(VariableNode("", name), item))
                item = reference(name)
            made.append(item)
        return made

    def function_argument(self, node):
        """``lambda:name`` for an argument that is a function of the module, else ``None``."""
        if not isinstance(node, VariableNode) or node.vtype:
            return None
        found = self.lookup(node.name)
        if found is not None:
            return found if str(found).startswith(_MARK) else None
        functions = self.functions.get(node.name)
        if not functions:
            return None
        if len(functions) > 1:
            raise ObjectProblem(f"the overloaded function '{node.name}' as an argument")
        return f"{_MARK}{node.name}"

    def signature(self, name):
        """``IFunc<R, A...>`` as the function or structure ``name`` fulfils it, or ``None``."""
        if str(name).startswith(_MARK):
            name = name.partition(":")[2]
            function = self.functions[name][0]
            own = function.params[len(self.lambdas.get(name, ())) :]
            types = [function.return_type, *(self.member_type(item) for item in own)]
            return f"IFunc<{', '.join(map(str, types))}>"
        struct = self.struct_of(name)
        for item in getattr(struct, "conformances", None) or []:
            if split_generic(item)[0] in _INTERFACES:
                return item
        return None

    def match_callables(self, parameters, names, found):
        """Find generic arguments from the signatures of the functions a call passes."""
        for parameter in parameters:
            passed = found.get(parameter.name)
            for bound in callable_bounds(parameter) if passed else ():
                signature = self.signature(passed)
                if signature is None:
                    return False
                wanted = split_generic(bound)[1]
                given = split_generic(signature)[1]
                if len(wanted) != len(given):
                    return False
                for left, right in zip(wanted, given):
                    unify(left, right, names, found)
        return True

    def take_captured(self, function):
        """Replace each parameter of a copy that stands for a function by the values the function captured."""
        made = []
        function.callables = {}
        for parameter in function.params:
            kind = str(parameter.vtype)
            if not kind.startswith(_MARK):
                made.append(parameter)
                continue
            name = kind.partition(":")[2]
            function.callables[parameter.name] = kind
            captured = len(self.lambdas.get(name, ()))
            made.extend(
                VariableNode(item.vtype, item.name)
                for item in self.functions[name][0].params[:captured]
            )
        function.params[:] = made

    def captured_arguments(self, arguments):
        """The arguments of a call of such a copy."""
        made = []
        for item in arguments:
            passed = self.function_argument(item)
            if passed is None:
                made.append(item)
                continue
            name = passed.partition(":")[2]
            made.extend(reference(kept) for kept in self.lambdas.get(name, ()))
        return made
