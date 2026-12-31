"""Cooperative-group parameters of CUDA and HIP functions, and the tile queries that read a tile's parent.

A ``cooperative_groups::thread_block`` names the block of the calling thread, and a ``thread_block_tile<N>`` one of
the ``N``-thread tiles that ``tiled_partition<N>`` cuts from a block or from a larger tile, in thread-rank order
(CUDA C++ Programming Guide, "Cooperative Groups"; the HIP API mirrors it). Neither handle holds state a callee could
not rebuild: every thread of a call gets the block it runs in, and a tile of ``N`` threads is always the run of ``N``
consecutive ranks that holds the caller, because each tile size divides its parent's. CrossGL has no group types, so
:class:`GroupParameters` leaves such parameters out of an imported function and the matching arguments out of each
call, and the callee reads the group from the invocation built-ins as a local ``this_thread_block()`` handle does.

Only parameters of these two kinds are left out, by value or by reference, and a tile only when its size is a
literal: a template parameter for the size is deduced from the argument, which must then stay. Any other group (``thread_group``,
``coalesced_group``, ``grid_group``, a cluster) keeps its parameter, whose type no target declares, so the
translation fails closed. Overloads of one name and arity that disagree on which parameters are groups keep them all.
An argument in a left-out position must name a group of the parameter's kind, and a tile argument one cut from the
block or from an in-block tile; any other argument is refused.

A tile passed as a parameter does not say which group it was cut from, so its ``meta_group_rank()`` and
``meta_group_size()`` are refused; :func:`tile_meta_group` answers them for a tile whose parent the program shows.
"""

from __future__ import annotations

from ...translator.integer_literals import IntegerLiteralError, integer_literal_parts

__all__ = [
    "GroupParameters",
    "IMPLICIT_GROUP_KINDS",
    "literal_tile_size",
    "tile_in_block",
    "tile_meta_group",
]

# The group kinds a callee can rebuild from the invocation built-ins.
IMPLICIT_GROUP_KINDS = frozenset({"thread_block", "thread_block_tile"})


def _parameter_name_and_type(param):
    """The name and declared type of a CUDA ``VariableNode`` parameter or a HIP parameter dictionary."""
    if isinstance(param, dict):
        return param.get("name", ""), param.get("type", "")
    return getattr(param, "name", ""), getattr(param, "vtype", "")


def _function_nodes(root):
    """Every function definition reachable through the ``functions``, ``kernels`` and ``statements`` lists."""
    found = []
    seen = set()

    def collect(current):
        if current is None or id(current) in seen:
            return
        if isinstance(current, (list, tuple)):
            for item in current:
                collect(item)
            return
        seen.add(id(current))
        if (
            isinstance(getattr(current, "name", None), str)
            and getattr(current, "body", None) is not None
            and isinstance(getattr(current, "params", None), list)
        ):
            found.append(current)
        for field in ("functions", "kernels", "statements"):
            collect(getattr(current, field, None))

    collect(root)
    return found


def _call_base_name(name):
    """``f`` for a call named ``f``, ``::f`` or ``f<T>``."""
    if not isinstance(name, str):
        return None
    name = name[2:] if name.startswith("::") else name
    return name.split("<", 1)[0].strip()


def literal_tile_size(argument):
    """Compare tile types by their C++ integer value. Preserve template parameters."""
    try:
        digits, _ = integer_literal_parts(argument, legacy_octal=True)
    except IntegerLiteralError:
        return argument
    return str(int(digits, 0))


def tile_in_block(metadata):
    """Whether a tile's threads are known to be ``tile_size`` consecutive thread ranks of the block.

    True for a tile cut from the block, from such a tile, or received as a parameter: a ``thread_block_tile`` can
    only be cut from one of those.
    """
    return bool(metadata.get("tile_size")) and (
        metadata.get("parent_kind") == "thread_block" or bool(metadata.get("in_block"))
    )


def tile_meta_group(metadata, member, block_size):
    """``meta_group_rank()`` or ``meta_group_size()`` of a tile, or ``None`` when the program does not show its parent.

    ``block_size`` is the CrossGL expression of the block's thread count. A tile of ``N`` cut from the block is tile
    ``rank / N`` of ``ceil(size / N)``; one cut from an in-block tile of ``P`` is tile ``(rank % P) / N`` of
    ``P / N``.
    """
    tile = metadata.get("tile_size")
    if metadata.get("kind") != "thread_block_tile" or not tile:
        return None
    if metadata.get("parent_kind") == "thread_block":
        if member == "meta_group_rank":
            return f"(gl_LocalInvocationIndex / ({tile}))"
        if member == "meta_group_size":
            return f"(({block_size} + (({tile}) - 1)) / ({tile}))"
        return None
    parent_tile = metadata.get("parent_tile_size")
    if metadata.get("parent_kind") == "thread_block_tile" and parent_tile:
        if member == "meta_group_rank":
            return f"((gl_LocalInvocationIndex % ({parent_tile})) / ({tile}))"
        if member == "meta_group_size":
            return f"(({parent_tile}) / ({tile}))"
    return None


class GroupParameters:
    """Which parameters of each function of a program are block or tile handles, and the calls that pass them.

    ``metadata_from_type`` is the importer's reading of a declared type as group metadata (``None`` for any other
    type), with ``kind`` and, for a tile, ``tile_size``.
    """

    def __init__(self, root, metadata_from_type):
        self._metadata_from_type = metadata_from_type
        self._by_function = {}
        candidates = {}
        for function in _function_nodes(root):
            groups = {}
            for index, param in enumerate(function.params):
                metadata = self._implicit_metadata(_parameter_name_and_type(param)[1])
                if metadata is not None:
                    groups[index] = metadata
            key = (function.name, len(function.params))
            candidates.setdefault(key, []).append((function, groups))
        self._by_call = {}
        for key, entries in candidates.items():
            shapes = {
                tuple(sorted((i, m["kind"]) for i, m in groups.items()))
                for _, groups in entries
            }
            if len(shapes) != 1 or not entries[0][1]:
                continue
            self._by_call[key] = entries[0][1]
            for function, groups in entries:
                self._by_function[id(function)] = groups

    def _implicit_metadata(self, type_name):
        metadata = self._metadata_from_type(type_name) if type_name else None
        if metadata is None or metadata.get("kind") not in IMPLICIT_GROUP_KINDS:
            return None
        if metadata["kind"] == "thread_block_tile":
            # A tile size that is a template parameter is deduced from the argument, so the argument stays.
            if not str(metadata.get("tile_size") or "").isdigit():
                return None
            return {**metadata, "in_block": True}
        return dict(metadata)

    def dropped(self, function):
        """Parameter index -> group metadata of the parameters ``function`` leaves out."""
        return self._by_function.get(id(function), {})

    def call_arguments(self, name, args, resolve):
        """The arguments of a call of ``name`` without its group arguments, with the refusals of mismatched ones.

        Returns ``None`` when no parameter of the callee is left out. ``resolve`` reads an argument expression as
        group metadata or ``None``.
        """
        base = _call_base_name(name)
        groups = self._by_call.get((base, len(args))) if base else None
        if not groups:
            return None
        refusals = []
        for index, metadata in sorted(groups.items()):
            argument = resolve(args[index])
            if argument is None or argument.get("kind") != metadata["kind"]:
                refusals.append(
                    f"argument {index + 1} of '{base}' must be a cooperative_groups {metadata['kind']}, which "
                    "CrossGL reads from the invocation built-ins; this argument names no such group"
                )
            elif metadata["kind"] == "thread_block_tile" and str(
                argument.get("tile_size")
            ) != str(metadata.get("tile_size")):
                refusals.append(
                    f"argument {index + 1} of '{base}' is a tile of {argument.get('tile_size')} threads, but the "
                    f"parameter is a thread_block_tile<{metadata.get('tile_size')}>"
                )
            elif metadata["kind"] == "thread_block_tile" and not tile_in_block(
                argument
            ):
                # The callee reads its lanes as consecutive block ranks, which a tile of another group may not be.
                refusals.append(
                    f"argument {index + 1} of '{base}' is a tile that the program does not show was cut from the "
                    "thread block, so its threads need not be consecutive thread ranks"
                )
        kept = [arg for index, arg in enumerate(args) if index not in groups]
        return kept, refusals
