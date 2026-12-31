"""Index possible GLSL writes for one function's control-flow analysis."""

from ..ast import (
    AssignmentNode,
    BlockNode,
    FunctionCallNode,
    IdentifierNode,
    UnaryOpNode,
)


def parameter_write_query(generator):
    """Look up the writes to an out or inout parameter during one interval proof."""
    # All call sites see the same overload bodies. Keep the summary in
    # parameter coordinates so each call maps it to its own arguments.
    summaries = {}

    def writes(function, parameter):
        key = id(function)
        if key not in summaries:
            by_name = {}
            for target in generator.glsl_function_mutated_interval_keys(function):
                name = target.partition(".")[0]
                by_name.setdefault(name, []).append(target)
            summaries[key] = by_name
        return summaries[key].get(parameter, ())

    return writes


def loop_write_query(
    generator,
    lexical,
    call_candidates,
    target_interval_keys,
    call_argument_mutation_keys,
):
    """Build a query for interval keys a subtree may write, optionally for one declaration."""
    # Loop proofs ask about all writes and then about individual counters.
    # Keep the possible targets, never the interval facts or the decision
    # that a write reaches a particular declaration.
    block_writes = {}
    target_bindings = {}

    def mutation_interval_keys(value, declaration=None):
        sites = []

        def relevant(target):
            if declaration is None:
                return True
            references = target_bindings.get(id(target))
            if references is None:
                references = {
                    (child.name, lexical["reference_bindings"].get(id(child)))
                    for child in generator.walk_ast(target)
                    if isinstance(child, IdentifierNode)
                }
                target_bindings[id(target)] = references
            name = lexical["declarations"][declaration]["node"].name
            return (name, declaration) in references or (name, None) in references

        def collect(node):
            if node is None or isinstance(node, (str, int, float, bool)):
                return
            if isinstance(node, dict):
                for child in node.values():
                    collect(child)
                return
            if isinstance(node, (list, tuple, set)):
                for child in node:
                    collect(child)
                return
            if isinstance(node, BlockNode):
                saved = block_writes.get(id(node))
                if saved is not None:
                    writes, start, end = saved
                    sites.extend(writes[start:end])
                    return
                # Nested blocks share a single list of sites. Store the
                # span, not a copy of every inner block at every depth.
                start = len(sites)
                for child in node.child_nodes():
                    collect(child)
                block_writes[id(node)] = (sites, start, len(sites))
                return
            if isinstance(node, AssignmentNode):
                target = getattr(
                    node,
                    "target",
                    getattr(node, "left", None),
                )
                sites.append((target, None, None))
            elif isinstance(node, UnaryOpNode) and (
                generator.map_operator(node.op) in {"++", "--"}
                or node.op in {
                    "PRE_INCREMENT",
                    "PRE_DECREMENT",
                    "POST_INCREMENT",
                    "POST_DECREMENT",
                }
            ):
                sites.append((node.operand, None, None))
            elif isinstance(node, FunctionCallNode):
                candidates = call_candidates(node)
                if candidates:
                    for index, argument in enumerate(node.arguments or ()):
                        sites.append((argument, candidates, index))
            if hasattr(node, "child_nodes"):
                for child in node.child_nodes():
                    collect(child)
                return
            if hasattr(node, "__dict__"):
                for field, child in vars(node).items():
                    if field not in {
                        "annotations",
                        "parent",
                        "source_location",
                        "_glsl_control_flow_intervals",
                    }:
                        collect(child)

        collect(value)
        mutated = set()
        for target, candidates, index in sites:
            if not relevant(target):
                continue
            if candidates is None:
                mutated.update(target_interval_keys(target))
            else:
                mutated.update(call_argument_mutation_keys(candidates, index, target))
        return mutated

    return mutation_interval_keys
