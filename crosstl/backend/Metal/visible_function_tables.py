"""Lower calls through Metal visible function tables with definitions in this unit.

The host supplies one uint per table slot, indexing the visible definitions
of the requested signature in source order. An ordinary helper takes the
selected index and the call arguments by value, so the slot expression and
all arguments are evaluated just once. Unlinked tables remain opaque.
"""

from __future__ import annotations

import re
from copy import deepcopy

from ..import_refusals import MetalImportRefused
from .external_functions import iterate_nodes
from .MetalAst import (
    ArrayAccessNode,
    BinaryOpNode,
    CallableTypeAliasNode,
    CallNode,
    FunctionCallNode,
    FunctionNode,
    IfNode,
    ReturnNode,
    VariableNode,
)

_TABLE = re.compile(r"visible_function_table<(\w+)>")


def _signature(result, parameters):
    # The pointee's address space and constness are part of the type. Top-level
    # const on a value parameter does not change a function's signature.
    shape = []
    for param in parameters:
        if getattr(param, "array_sizes", None) or getattr(
            param, "is_function_pointer", False
        ):
            return None
        shape.append(
            (param.vtype, tuple(sorted(getattr(param, "pointee_qualifiers", ()) or ())))
        )
    return result, tuple(shape)


def _definitions(ast):
    by_type = {}
    for fn in ast.functions:
        if any(
            getattr(attr, "name", None) == "visible" for attr in fn.attributes or ()
        ):
            signature = _signature(fn.return_type, fn.params)
            if signature is not None:
                by_type.setdefault(signature, []).append(fn)
    return by_type


def _fresh(used, name):
    candidate = name
    i = 0
    while candidate in used:
        i += 1
        candidate = f"{name}_{i}"
    used.add(candidate)
    return candidate


def _dispatcher(name, alias, definitions, used):
    local_names = used.copy()
    selection = _fresh(local_names, "cgl_selector")
    selector = VariableNode("uint", selection, array_sizes=[], pointee_qualifiers=[])
    params = deepcopy(alias.parameters)
    for i, p in enumerate(params):
        p.name = _fresh(local_names, f"cgl_argument_{i}")
    body = []
    for i, target in enumerate(definitions):
        # Linked callbacks are ordinary functions. "visible" would otherwise
        # be emitted as a return semantic, even on functions returning void.
        target.attributes = [
            attr
            for attr in target.attributes
            if getattr(attr, "name", None) != "visible"
        ]
        invoke = FunctionCallNode(
            target.name, [VariableNode("", p.name) for p in params]
        )
        statements = (
            [invoke, ReturnNode()]
            if alias.return_type == "void"
            else [ReturnNode(invoke)]
        )
        if i == len(definitions) - 1:
            # The host must supply valid selectors, including for a single target.
            body.extend(statements)
        else:
            match = BinaryOpNode(VariableNode("", selection), "==", f"{i}u")
            body.append(IfNode(if_chain=[(match, statements)]))
    return FunctionNode(alias.return_type, name, [selector, *params], body)


def _forwarded(call, position, alias, destinations):
    choices = destinations.get((call.name, len(call.args)), ())
    return choices and all(params[position] == alias for params in choices)


def _rewrite(fn, tables, destinations, helpers):
    consumed = set()
    for node in iterate_nodes(fn.body):
        if isinstance(node, CallNode) and isinstance(node.callee, ArrayAccessNode):
            access = node.callee
            table = access.array
            if not isinstance(table, VariableNode) or table.name not in tables:
                continue
            helper = helpers[tables[table.name]]
            if len(node.args) + 1 != len(helper.params):
                raise MetalImportRefused(
                    [
                        f"wrong number of arguments for visible function table '{table.name}' in '{fn.name}'"
                    ]
                )
            consumed.add(id(table))
            arguments = [access, *node.args]
            del node.callee
            node.__class__ = FunctionCallNode
            node.__init__(helper.name, arguments)
        elif isinstance(node, FunctionCallNode):
            for i, arg in enumerate(node.args):
                if (
                    isinstance(arg, VariableNode)
                    and arg.name in tables
                    and _forwarded(node, i, tables[arg.name], destinations)
                ):
                    consumed.add(id(arg))
        elif isinstance(node, VariableNode) and node.name in tables:
            # iterate_nodes visits a call before its callee and arguments.
            if node.vtype or id(node) not in consumed:
                raise MetalImportRefused(
                    [
                        f"visible function table '{node.name}' in '{fn.name}' may only be called through a slot or forwarded to a matching table parameter"
                    ]
                )


def lower_visible_function_tables(ast):
    """Turn locally linked tables into read-only selector buffers at the same bindings."""
    definitions = _definitions(ast)
    if not definitions:
        return
    linked = {}
    for alias in getattr(ast, "typedefs", ()) or ():
        if (
            isinstance(alias, CallableTypeAliasNode)
            and alias.is_function_type
            and not alias.indirection
        ):
            targets = definitions.get(_signature(alias.return_type, alias.parameters))
            if targets:
                linked[alias.name] = (alias, targets)
    if not linked:
        return
    destinations = {}
    callers = []
    for fn in ast.functions:
        params = []
        tables = {}
        for param in fn.params:
            match = (
                _TABLE.fullmatch(param.vtype) if isinstance(param.vtype, str) else None
            )
            key = match[1] if match and match[1] in linked else None
            params.append(key)
            if key:
                tables[param.name] = key
                param.vtype = "uint*"
                param.qualifiers = ["device", "const"]
                param.pointee_qualifiers = ["device", "const"]
        destinations.setdefault((fn.name, len(fn.params)), []).append(params)
        if tables:
            callers.append((fn, tables))
    if not callers:
        return
    used = {
        node.name
        for node in iterate_nodes(ast)
        if isinstance(getattr(node, "name", None), str)
    }
    helpers = {}
    for fn, tables in callers:
        for key in tables.values():
            if key not in helpers:
                name = _fresh(used, f"cgl_visible_{key}")
                helpers[key] = _dispatcher(name, *linked[key], used)
        _rewrite(fn, tables, destinations, helpers)
    ast.functions[:0] = helpers.values()
