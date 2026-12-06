"""Source types of the nodes of one GLSL expression, each computed once while it is generated.

Generating a binary operator asks for the source types of both operands and of the operator itself, and
each answer walks the whole subtree below it. An expression of n nodes therefore cost O(n^2) type walks:
a 120-term sum spent seconds in ``glsl_source_expression_type``. While one expression is generated the
declarations that type its nodes stay put, so ``glsl_expression_type_scope`` keeps each node's type for
the duration of the outermost scope and drops everything when that scope ends. A query made outside any
scope opens one for its own duration, and a type computed under swapped local-declaration tables (helper
bodies and stage-member rewrites install their own) is kept apart from one computed under the caller's
tables.
"""

from contextlib import contextmanager


class _ExpressionTypeCache:
    __slots__ = ("depth", "entries")

    def __init__(self):
        self.depth = 0
        self.entries = {}


def _expression_type_cache(generator):
    cache = generator.__dict__.get("_glsl_expression_type_cache")
    if cache is None:
        cache = generator._glsl_expression_type_cache = _ExpressionTypeCache()
    return cache


@contextmanager
def glsl_expression_type_scope(generator):
    """Keep source-expression types until the outermost scope around one expression ends."""
    cache = _expression_type_cache(generator)
    cache.depth += 1
    try:
        yield
    finally:
        cache.depth -= 1
        if cache.depth == 0:
            cache.entries.clear()


def cached_glsl_source_expression_type(generator, expression, compute):
    """Return ``compute(expression)``, memoised for ``expression`` inside an open scope.

    A query made outside any scope is a scope of its own: typing a call such as ``max(a, max(b, ...))``
    asks for the type of each argument more than once per level, which was exponential in the nesting
    depth, so every node below the queried one is typed once per query.
    """
    if expression is None or isinstance(expression, (str, int, float)):
        return compute(expression)
    cache = _expression_type_cache(generator)
    if cache.depth == 0:
        with glsl_expression_type_scope(generator):
            return _cached_type(generator, cache, expression, compute)
    return _cached_type(generator, cache, expression, compute)


def _cached_type(generator, cache, expression, compute):
    local_types = getattr(generator, "local_variable_types", None)
    local_source_types = getattr(generator, "local_variable_source_types", None)
    entry = cache.entries.get(id(expression))
    # The entry holds the node and both tables, so none of their ids can be reused while it lives.
    if (
        entry is not None
        and entry[0] is expression
        and entry[1] is local_types
        and entry[2] is local_source_types
    ):
        return entry[3]
    result = compute(expression)
    cache.entries[id(expression)] = (
        expression,
        local_types,
        local_source_types,
        result,
    )
    return result
