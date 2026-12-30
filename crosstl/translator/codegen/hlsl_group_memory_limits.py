"""``[GroupSharedLimit(n)]`` for HLSL entry points that need more group memory than every Direct3D device has.

Direct3D 12 guarantees 32 KiB of ``groupshared`` memory to a compute, amplification or node shader and 28 KiB to a mesh
shader, and DXC refuses a shader that uses more. Metal, Vulkan and CUDA devices often have more: MLX's attention
kernel for heads of 192 values holds 40 KiB. Shader Model 6.10 lets an entry point state a larger limit, which the
device then has to offer (``MaxGroupSharedMemoryPerGroup``)::

    [GroupSharedLimit(40576)]
    [numthreads(1024, 1, 1)]

:func:`state_group_memory_limits` adds the attribute to the entry points of a finished HLSL program whose group
memory is over the limit. It works on the text, since the lowering of a stage adds arrays of its own, such as the
tables of software subgroups. DXC counts the members of a structure one by one, without padding, and leaves out those
that no entry point uses, so the sum of all members is never too small.
"""

from __future__ import annotations

import re

__all__ = ["state_group_memory_limits"]

_COMPUTE_LIMIT = 32 * 1024
_MESH_LIMIT = 28 * 1024

_COMMENTS = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_NAME = re.compile(r"[A-Za-z_]\w*")
_DECLARATION = re.compile(
    r"^[ \t]*(?:\w+[ \t]+)*?groupshared[ \t]+(?P<type>[^;{}=()]+?)[ \t]+(?P<name>[A-Za-z_]\w*)[ \t]*"
    r"(?P<extents>(?:\[[^\]\n]*\][ \t]*)*);",
    re.MULTILINE,
)
_MEMBER = re.compile(
    r"(?P<type>[^;{}=()\[\]:]+?)\s+(?P<name>[A-Za-z_]\w*)\s*(?P<extents>(?:\[[^\]]*\]\s*)*)(?::[^;{}]*)?;"
)
_STRUCTURE = re.compile(r"\bstruct\s+(?P<name>[A-Za-z_]\w*)\s*\{(?P<body>[^{}]*)\}")
_CONSTANT = re.compile(
    r"\bstatic\s+const\s+u?int\s+(?P<name>[A-Za-z_]\w*)\s*=\s*(?P<value>\d+)[uU]?\s*;"
)
_NUMBER = re.compile(
    r"(?P<name>bool|u?int(?:16|32|64)?(?:_t)?|dword|float(?:16|32|64)?(?:_t)?|double|half"
    r"|min(?:10|16)float|min(?:12|16)u?int)(?P<rows>[1-4])?(?:x(?P<columns>[1-4]))?"
)
_MODIFIERS = re.compile(
    r"\b(?:row_major|column_major|precise|const|static|volatile|globallycoherent|snorm|unorm)\b"
)
_ENTRY = re.compile(r"^[ \t]*\[numthreads\(", re.MULTILINE)
_BLOCK = re.compile(r"[{}]")


def _count(extents, constants):
    """The number of elements that the array suffix ``extents`` names, 0 where only the host knows it."""
    count = 1
    for extent in re.findall(r"\[([^\]]*)\]", extents):
        text = extent.strip().rstrip("uU")
        count *= int(text) if text.isdigit() else constants.get(text, 0)
    return count


class _Sizes:
    """The bytes that DXC counts for the types of a program."""

    def __init__(self, code):
        self._constants = {
            match["name"]: int(match["value"]) for match in _CONSTANT.finditer(code)
        }
        self._members = {
            match["name"]: match["body"] for match in _STRUCTURE.finditer(code)
        }
        self._known: dict[str, int] = {}

    def of(self, name, extents):
        name = " ".join(_MODIFIERS.sub(" ", name).split())
        return self._one(name) * _count(extents, self._constants)

    def _one(self, name):
        number = _NUMBER.fullmatch(name)
        if number is not None:
            kind = number["name"]
            width = 4
            if "64" in kind or kind == "double":
                width = 8
            elif "16_t" in kind:
                width = 2
            return width * int(number["rows"] or 1) * int(number["columns"] or 1)
        if name not in self._known:
            # A structure cannot hold itself, and a name that is no structure of the program counts for nothing.
            self._known[name] = 0
            self._known[name] = sum(
                self.of(member["type"], member["extents"])
                for member in _MEMBER.finditer(self._members.get(name, ""))
            )
        return self._known[name]


def _declared_name(header):
    """The name of the function or structure whose declaration ends ``header``, None for another block."""
    structure = re.search(r"\bstruct\s+([A-Za-z_]\w*)\s*(?::[^;{}]*)?$", header)
    if structure is not None:
        return structure[1]
    depth = 0
    for match in reversed(list(re.finditer(r"[()]", header))):
        depth += 1 if match[0] == ")" else -1
        if depth == 0:
            name = re.search(r"([A-Za-z_]\w*)\s*$", header[: match.start()])
            rest = header[match.start() :]
            return name[1] if name is not None and ";" not in rest else None
    return None


def _functions(code):
    """The bodies of the functions of ``code`` by name, overloads joined, and where each body starts."""
    bodies: dict[str, str] = {}
    starts: list[tuple[int, str]] = []
    depth, start, header = 0, 0, 0
    for match in _BLOCK.finditer(code):
        if match[0] == "{":
            if depth == 0:
                start = match.start()
            depth += 1
            continue
        depth -= 1
        if depth:
            continue
        name = _declared_name(code[header:start])
        if name is not None:
            bodies[name] = bodies.get(name, "") + code[start : match.end()]
            starts.append((start, name))
        header = match.end()
    return bodies, starts


def _reached(name, bodies):
    """The names that the function ``name`` and the functions it calls mention."""
    seen, names, waiting = {name}, set(), [name]
    while waiting:
        found = set(_NAME.findall(bodies[waiting.pop()]))
        names |= found
        for callee in found & bodies.keys() - seen:
            seen.add(callee)
            waiting.append(callee)
    return names


def state_group_memory_limits(code: str) -> str:
    """``code`` with the group memory of each entry point stated that needs more than Direct3D's least limit."""
    if "groupshared" not in code:
        return code
    text = _COMMENTS.sub(lambda match: re.sub(r"[^\n]", " ", match[0]), code)
    sizes = _Sizes(text)
    memory = {
        match["name"]: sizes.of(match["type"], match["extents"])
        for match in _DECLARATION.finditer(text)
    }
    if sum(memory.values()) <= _MESH_LIMIT:
        return code
    bodies, starts = _functions(text)
    parts, end = [], 0
    for match in _ENTRY.finditer(text):
        start, name = next(
            (item for item in starts if item[0] > match.start()), (None, None)
        )
        if name is None:
            continue
        names = _reached(name, bodies)
        used = sum(size for variable, size in memory.items() if variable in names)
        attributes = text[text.rfind("}", 0, match.start()) + 1 : start]
        mesh = "[outputtopology(" in attributes or '"mesh"' in attributes
        if used > (_MESH_LIMIT if mesh else _COMPUTE_LIMIT):
            parts.append(code[end : match.start()])
            parts.append(f"[GroupSharedLimit({(used + 3) // 4 * 4})]\n")
            end = match.start()
    return "".join([*parts, code[end:]])
