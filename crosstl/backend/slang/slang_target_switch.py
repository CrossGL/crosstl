"""Slang's ``__target_switch``, which keeps one arm for the target the program is compiled for.

slangc takes the arm that names the target, or the ``default`` arm (Slang User's Guide, "Capabilities"). CrossGL is
written for every target, so an import whose target is unknown takes ``default``, and without one the arm that all the
labels share. A program with neither has no meaning for such a target and is refused; its function used to lose the
whole statement and return nothing.

The parser keeps the arms in a :class:`TargetSwitchNode`, and :func:`resolve_target_switches` puts the statements of
the arm in its place before anything else reads the program. An arm the parser cannot read, such as one of
``spirv_asm``, counts as missing.
"""

from __future__ import annotations

from ..common_ast import ASTNode
from ..import_refusals import SlangImportRefused

__all__ = ["TargetSwitchNode", "resolve_target_switches"]

# The capability names that select an arm for each CrossTL target, best first.
_CAPABILITIES = {
    "cuda": ("cuda",),
    "directx": ("hlsl",),
    "hip": ("cuda",),
    "hlsl": ("hlsl",),
    "metal": ("metal",),
    "opengl": ("glsl",),
    "spirv": ("spirv",),
    "vulkan": ("spirv",),
    "webgl": ("glsl",),
    "wgsl": ("wgsl",),
}


class TargetSwitchNode(ASTNode):
    """``arms`` lists ``(labels, statements)``; an arm that cannot be read has ``None`` for its statements."""

    def __init__(self, arms):
        self.arms = arms

    def __repr__(self):
        return f"TargetSwitchNode(arms={self.arms})"


def _chosen_arm(switch, target):
    arms = [(labels, body) for labels, body in switch.arms if body is not None]
    for name in _CAPABILITIES.get(target, ()):
        exact = [body for labels, body in arms if name in labels]
        # ``spirv_1_4`` names the same target at a version.
        versions = [
            body
            for labels, body in arms
            if any(str(label).startswith(f"{name}_") for label in labels)
        ]
        if exact or versions:
            return (exact or versions)[0]
    for labels, body in arms:
        if "default" in labels:
            return body
    if len(switch.arms) == 1 and arms:
        return arms[0][1]
    named = ", ".join(label for labels, _body in switch.arms for label in labels)
    raise SlangImportRefused(
        [
            f"__target_switch has no arm for {target or 'every target'} that CrossGL can hold (its arms: "
            f"{named or 'none'}) and no default arm"
        ]
    )


def resolve_target_switches(node, target=None, seen=None):
    """Replace each ``__target_switch`` below ``node`` by the statements of its arm for ``target``."""
    seen = set() if seen is None else seen
    if id(node) in seen:
        return
    seen.add(id(node))
    if isinstance(node, list):
        index = 0
        while index < len(node):
            if isinstance(node[index], TargetSwitchNode):
                node[index : index + 1] = _chosen_arm(node[index], target)
                continue
            resolve_target_switches(node[index], target, seen)
            index += 1
    elif isinstance(node, tuple):
        for item in node:
            resolve_target_switches(item, target, seen)
    elif isinstance(node, dict):
        for item in node.values():
            resolve_target_switches(item, target, seen)
    elif isinstance(node, ASTNode):
        for value in list(vars(node).values()):
            if isinstance(value, (ASTNode, dict, list, tuple)):
                resolve_target_switches(value, target, seen)
