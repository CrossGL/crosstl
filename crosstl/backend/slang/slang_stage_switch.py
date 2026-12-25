"""Slang's ``__stage_switch``, which keeps one arm for the stage that runs it.

slangc makes a copy of the function for each stage that calls it. So does this step when the entry points of a module
have different stages; a module with one stage keeps its functions.
"""

from __future__ import annotations

import copy

from ..import_refusals import SlangImportRefused
from .slang_object_nodes import nodes_below
from .SlangAst import ASTNode, FunctionCallNode

__all__ = ["StageSwitchNode", "resolve_stage_switches"]

# The labels that name each stage besides its own name.
_LABELS = {
    "amplification": {"task"},
    "anyhit": {"any_hit"},
    "closesthit": {"closest_hit"},
    "domain": {"tesseval"},
    "fragment": {"pixel"},
    "hull": {"tesscontrol"},
    "pixel": {"fragment"},
}


class StageSwitchNode(ASTNode):
    """``arms`` lists ``(labels, statements)``; an arm that cannot be read has ``None`` for its statements."""

    def __init__(self, arms):
        self.arms = arms

    def __repr__(self):
        return f"StageSwitchNode(arms={self.arms})"


def _refuse(problem):
    raise SlangImportRefused([problem])


def _arm(switch, stage):
    names = {stage, *_LABELS.get(stage, ())}
    for wanted in (names, {"default"}):
        for labels, body in switch.arms:
            if wanted & set(labels):
                if body is None:
                    _refuse(f"the arm of __stage_switch for the stage '{stage}'")
                return body
    return _refuse(f"__stage_switch has no arm for the stage '{stage}' and no default")


def _resolve(node, stage, seen):
    """Replace each switch below ``node`` by the statements of its arm for ``stage``."""
    if id(node) in seen:
        return
    seen.add(id(node))
    if isinstance(node, list):
        while any(isinstance(item, StageSwitchNode) for item in node):
            node[:] = [
                made
                for item in node
                for made in (
                    _arm(item, stage) if isinstance(item, StageSwitchNode) else [item]
                )
            ]
    items = vars(node).values() if isinstance(node, ASTNode) else node
    for item in list(items):
        if isinstance(item, (ASTNode, list, tuple)):
            _resolve(item, stage, seen)


def _switches(node):
    """Whether a statement below ``node`` depends on the stage; the arms are lists in tuples."""
    return any(isinstance(item, StageSwitchNode) for item in nodes_below(node))


def _called(node):
    """The names of the functions ``node`` calls."""
    return {
        str(item.name).partition("<")[0]
        for item in nodes_below(node)
        if isinstance(item, FunctionCallNode) and isinstance(item.name, str)
    }


def _stage(function):
    stage = getattr(function, "qualifier", None)
    return (
        str(stage).lower()
        if stage
        else "compute" if getattr(function, "numthreads", None) else None
    )


def resolve_stage_switches(ast) -> None:
    """Replace the stage switches of a module, copying the functions that more than one stage uses."""
    functions = ast.functions
    methods = [
        method
        for holder in (*ast.structs, *(getattr(ast, "extensions", None) or []))
        for method in getattr(holder, "methods", None) or []
    ]
    if not any(_switches(item.body) for item in [*functions, *methods]):
        return
    entries = [(item, _stage(item)) for item in functions if _stage(item)]
    stages = list(dict.fromkeys(stage for _, stage in entries))
    if not stages:
        _refuse("__stage_switch in a module without an entry point")
    if len(stages) == 1:
        for item in [*functions, *methods]:
            _resolve(item.body, stages[0], set())
        return
    if any(_switches(item.body) for item in methods):
        _refuse("__stage_switch in a method that more than one stage may call")
    entry_ids = {id(item) for item, _ in entries}
    helpers = [item for item in functions if id(item) not in entry_ids]
    # Every function that reaches a switch depends on the stage.
    dependent = {item.name for item in helpers if _switches(item.body)}
    while True:
        more = {item.name for item in helpers if _called(item.body) & dependent}
        if more <= dependent:
            break
        dependent |= more
    for item in methods:
        if _called(item.body) & dependent:
            _refuse("a method that calls a function with a __stage_switch")
    taken = {item.name for item in functions}
    made = []
    for stage in stages:
        names = {}
        for name in sorted(dependent):
            names[name] = f"{name}_{stage}"
            while names[name] in taken:
                names[name] += "_"
        own = [copy.deepcopy(item) for item in helpers if item.name in dependent]
        for item in (*own, *(item for item, its in entries if its == stage)):
            _resolve(item.body, stage, set())
            for call in nodes_below(item.body):
                if isinstance(call, FunctionCallNode) and isinstance(call.name, str):
                    base, mark, rest = call.name.partition("<")
                    if base in names:
                        call.name = names[base] + mark + rest
        for item in own:
            item.name = names[item.name]
        made.extend(own)
    functions[:] = [
        *made,
        *(
            item
            for item in functions
            if id(item) in entry_ids or item.name not in dependent
        ),
    ]
