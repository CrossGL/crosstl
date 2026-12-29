"""Which overloads of a method an object selects by its ``const`` and its address space.

``thread float& at(int i) thread`` and ``float at(int i) const thread`` are a usual pair, and ``device float& at(int i)
device`` a usual third: a ``const`` object takes a ``const`` overload only and each object one of its own address space
([over.match.funcs.general]/4), and an object that may change prefers the overload without ``const``
([over.ics.rank]/3.2.6). So the object can decide between a method that returns a reference, which is written as the
object that it names, and one that returns a value, which stays a function.
"""

from __future__ import annotations

__all__ = [
    "RECEIVER_SUFFIX",
    "argument_count",
    "names_by_receiver",
    "overloads_for_object",
]

# In the names of the free functions made of overloads that only their object tells apart.
RECEIVER_SUFFIX = "__metal_receiver_"


def names_by_receiver(methods):
    """The names of the methods with overloads that only their object tells apart."""
    return {method.name for method in methods if RECEIVER_SUFFIX in method.free_name}


def argument_count(preprocessor, code, arg_open):
    """How many arguments the call with the parenthesis at ``arg_open`` has; ``None`` when nothing closes it."""
    arg_close = preprocessor._find_matching_delimiter(code, arg_open, "(", ")")
    if arg_close is None:
        return None
    arguments = preprocessor._split_top_level_commas(code[arg_open + 1 : arg_close])
    return sum(bool(argument.strip()) for argument in arguments)


def overloads_for_object(preprocessor, struct, name, count, receiver):
    """The methods ``name`` of ``struct`` that a call with ``count`` arguments on an object prefers.

    ``receiver`` is the contract of the object, or ``None`` when its declaration is unknown: no overload is known to
    take such an object.
    """
    if receiver is None:
        return []
    ranked = [
        (preprocessor._receiver_candidate_preference_rank(method, receiver), method)
        for method in struct.methods
        if method.name == name
        and not method.is_static
        and preprocessor._method_accepts_arguments(method, count)
        and not preprocessor._receiver_candidate_mismatches(method, receiver)
    ]
    best = min((rank for rank, _method in ranked), default=None)
    return [method for rank, method in ranked if rank == best]
