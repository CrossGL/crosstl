"""Slang's ``Ptr<T, access, space>``, which is ``T*`` in device memory unless the space says otherwise."""

from ..import_refusals import SlangImportRefused

__all__ = [
    "converted_value",
    "is_pointer_type",
    "pointee",
    "pointer_element",
    "pointer_text",
    "pointer_to",
]


def is_pointer_type(name) -> bool:
    """Whether ``name`` is spelled as an instance of Slang's generic pointer type."""
    text = str(name).replace(" ", "")
    return text.startswith("Ptr<") and text.endswith(">")


def pointer_element(name) -> str:
    """The type a ``Ptr<T, ...>`` points at."""
    text = str(name).strip()
    body = text[text.index("<") + 1 : text.rindex(">")]
    arguments, depth = [""], 0
    for letter in body:
        depth += (letter == "<") - (letter == ">")
        if letter == "," and not depth:
            arguments.append("")
        else:
            arguments[-1] += letter
    space = arguments[2].strip() if len(arguments) > 2 else "AddressSpace.Device"
    if space.rpartition(".")[2] != "Device":
        raise SlangImportRefused(
            [f"{text} points into {space}; only device memory has addresses in CrossGL"]
        )
    return arguments[0].strip()


def pointee(name):
    """``T`` for ``T*`` and ``Ptr<T>``, else ``None``."""
    text = str(name or "").strip()
    if text.endswith("*"):
        return text[:-1].strip()
    return pointer_element(text) if is_pointer_type(text) else None


def pointer_text(name) -> str:
    """``name`` with ``Ptr<T>`` spelled ``T*``."""
    element = pointee(name)
    return str(name) if element is None else f"{pointer_text(element)}*"


def pointer_to(type_name) -> str:
    """The CrossGL text of a pointer to ``type_name``; ``**`` would be CrossGL's power operator."""
    return f"{type_name} *" if type_name.endswith("*") else f"{type_name}*"


def converted_value(type_name, value) -> str:
    """The CrossGL text of ``value`` converted to ``type_name``: a pointer type is written as a C cast."""
    if type_name.endswith("*"):
        return f"(({type_name})({value}))"
    return f"{type_name}({value})"
