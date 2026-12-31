"""Buffer indices on the parameters of functions that are not entry points."""

_BINDINGS = {"buffer", "threadgroup"}
_ENTRY_ATTRIBUTES = {"intersection", "visible", "stitchable"}


def drop_helper_buffer_indices(ast) -> None:
    """Drop ``[[buffer(n)]]`` and ``[[threadgroup(n)]]`` from the parameters of functions that another function calls.

    The index binds an argument of an entry point (Metal Shading Language, section 5.2.1). Metal accepts it on another
    function and ignores it: that parameter is a pointer, which the caller may have moved into its buffer.
    """
    for function in ast.functions:
        attributes = {
            str(getattr(attribute, "name", "")).lower()
            for attribute in getattr(function, "attributes", None) or []
        }
        if getattr(function, "qualifier", None) or attributes & _ENTRY_ATTRIBUTES:
            continue
        for parameter in getattr(function, "params", None) or []:
            kept = [
                attribute
                for attribute in getattr(parameter, "attributes", None) or []
                if str(getattr(attribute, "name", "")).lower() not in _BINDINGS
            ]
            if len(kept) != len(getattr(parameter, "attributes", None) or []):
                parameter.attributes = kept
