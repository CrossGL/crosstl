"""Updating GLSL integer bounds across branches and member writes."""


def merge_intervals(left, right):
    """Keep bounds available on both paths and widen them to include either."""
    merged = {}
    for name in left.keys() & right.keys():
        a, b = left[name], right[name]
        # Copies of the incoming environment share unchanged, immutable pairs.
        if a is b and type(a) is tuple and len(a) == 2:
            merged[name] = a
        else:
            merged[name] = (min(a[0], b[0]), max(a[1], b[1]))
    return merged


def discard_overlapping_intervals(intervals, targets):
    """Invalidate each target, its enclosing records and its own descendants."""
    # A write to a.b removes a, but it must not remove the sibling a.c.
    for target in targets:
        intervals.pop(target, None)
        while "." in target:
            target = target.rsplit(".", 1)[0]
            intervals.pop(target, None)
    if intervals:
        prefixes = tuple(f"{target}." for target in targets)
        for name in tuple(intervals):
            if name.startswith(prefixes):
                del intervals[name]
