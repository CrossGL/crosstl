"""Declared types of Metal locals that use the ``auto`` placeholder.

A placeholder takes its type from the initializer ([dcl.type.auto.deduct]):

* ``auto x = e`` has the type of ``e``;
* ``auto* p = e`` requires ``e`` to be a pointer and has its type;
* ``const auto* p = e`` has the pointer type of ``e`` with a const pointee;
* ``device auto* p = e`` has the pointer type of ``e``, which must be in that address space;
* ``const auto x = e`` and ``constexpr auto x = e`` have the type of ``e``,
  const-qualified (a pointer or reference initializer is left un-typed).

* ``auto& x = e`` names an object of the type of ``e``.

Any other placeholder spelling or an initializer whose type is unknown gives the bare
placeholder ``auto``. That records the local as declared but un-typed, so it
still shadows outer bindings while template argument deduction from it fails
closed instead of binding a parameter to ``auto``.
"""

import re
from dataclasses import replace

from .receiver_overloads import names_by_receiver

_ADDRESS_SPACE_RE = re.compile(r"\b(?:constant|device|thread|threadgroup)\b")
_QUALIFIERS_RE = re.compile(r"\b(?:const|constant|device|thread|threadgroup)\b")
_REFERENCE_PLACEHOLDER_RE = re.compile(r"(?:const\s+)?auto\s*&")
_POINTER_PLACEHOLDER_RE = re.compile(r"(?P<const>const\s+)?auto\s*\*")


def is_auto_placeholder(type_text):
    """Whether a declared type spelling uses the ``auto`` placeholder."""
    return re.search(r"(?<![A-Za-z0-9_])auto(?![A-Za-z0-9_])", type_text) is not None


def deduced_auto_type(type_text, initializer_type):
    """Type of a local declared ``type_text`` with an initializer typed as given."""
    spelling = " ".join(type_text.split())
    # `static` is a storage class, and `constexpr` makes the object const without changing the deduced type.
    const_object = re.search(r"\bconstexpr\b", spelling) is not None
    spelling = " ".join(re.sub(r"\b(?:constexpr|static)\b", " ", spelling).split())
    if spelling in {"const auto", "auto const"}:
        const_object = True
        spelling = "auto"
    if spelling == "auto":
        if not initializer_type:
            return "auto"
        if const_object:
            value_type = re.sub(r"^\s*const\s+", "", " ".join(initializer_type.split()))
            if re.search(r"[*&]", value_type):
                return "auto"
            return f"const {value_type}"
        return initializer_type
    spaces = _ADDRESS_SPACE_RE.findall(spelling)
    unplaced = " ".join(_ADDRESS_SPACE_RE.sub(" ", spelling).split())
    if _REFERENCE_PLACEHOLDER_RE.fullmatch(unplaced) is not None:
        named = initializer_type or ""
        return "auto" if re.search(r"[*&\[]", named) or not named else named
    if spaces and spaces != _ADDRESS_SPACE_RE.findall(initializer_type or ""):
        return "auto"
    spelling = unplaced
    pointer = _POINTER_PLACEHOLDER_RE.fullmatch(spelling)
    if pointer is None or not initializer_type:
        return "auto"
    pointer_type = " ".join(initializer_type.split())
    if not pointer_type.endswith("*") or pointer_type.count("*") != 1:
        return "auto"
    if pointer.group("const") and not re.search(r"\bconst\b", pointer_type):
        pointer_type = f"const {pointer_type}"
    return pointer_type


def record_deduced_pointer(
    preprocessor, name, declaration, pointer_type, buffer_types, receiver_types
):
    """Record the deduced type of ``device auto* message = &messages[0];`` where subscripts and members look it up.

    ``declaration`` spans the declaration up to the name. Its buffer entry, made before the initializer was typed, has
    the element type ``auto``; ``message->text`` needs an entry among the structure receivers.
    """
    start, end = declaration
    element = preprocessor._normalize_inferred_type(pointer_type[:-1])
    if not element or element.endswith("*"):
        return
    entries = buffer_types.get(name, [])
    for index, (position, declared) in enumerate(entries):
        if start <= position <= end and is_auto_placeholder(
            getattr(declared, "element_type", "")
        ):
            spelling = preprocessor._normalize_known_address_space_pointer_type(
                pointer_type
            )
            entries[index] = (position, type(declared)(element, spelling))
    if receiver_types is not None:
        receivers = receiver_types.setdefault(name, [])
        receivers.append((start, f"{element}*"))
        receivers.sort(key=lambda item: item[0])


def deduce_receiver_types(preprocessor, code, structs, local_types):
    """Name the structure of each ``auto`` object whose methods need its declaration.

    A method that returns a reference, and overloads that only their object tells apart, are selected by the declared
    type of the object. ``local_types`` has the types that the initializers gave.
    """
    selected = {
        struct.name
        for struct in structs
        if names_by_receiver(struct.methods)
        or any(map(preprocessor._method_returns_lvalue_reference, struct.methods))
    }
    if not selected or "auto" not in code:
        return
    for name, declarations in preprocessor._find_receiver_declarations(code).items():
        for index, declaration in enumerate(declarations):
            if declaration.declared_type != "auto":
                continue
            deduced = str(
                preprocessor._resolve_declared_type_at(
                    local_types, name, declaration.declaration_end
                )
                or ""
            )
            structure = _QUALIFIERS_RE.sub(" ", deduced.rstrip("* ")).strip()
            if structure not in selected or deduced.count("*") > 1:
                continue
            pointer = "*" in deduced and "*" not in declaration.raw_type_text
            declarations[index] = replace(
                declaration,
                declared_type=structure,
                raw_type_text=re.sub(
                    r"\bauto\b",
                    structure + ("*" if pointer else ""),
                    declaration.raw_type_text,
                ),
            )
            preprocessor._source_analysis(code).receiver_sweeps.pop(name, None)
