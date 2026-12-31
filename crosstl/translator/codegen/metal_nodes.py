"""Visit the Metal program's declarations and references in stack order."""

_SCALARS = (str, int, float, bool)
_SEQUENCES = (list, tuple, set)


def iter_metal_nodes(root):
    """Yield each object with fields once, excluding parent links and annotations."""
    seen = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if node is None or isinstance(node, _SCALARS):
            continue
        if isinstance(node, _SEQUENCES):
            stack.extend(node)
            continue
        if isinstance(node, dict):
            stack.extend(node.values())
            continue
        node_id = id(node)
        if node_id in seen or not hasattr(node, "__dict__"):
            continue
        seen.add(node_id)
        yield node
        # Read fields after yielding so the caller can still edit this node.
        # Avoid pushing each name, flag and unset field just to pop it again.
        for key, value in vars(node).items():
            if (
                value is not None
                and type(value) not in _SCALARS
                and key not in {"parent", "annotations"}
            ):
                stack.append(value)
