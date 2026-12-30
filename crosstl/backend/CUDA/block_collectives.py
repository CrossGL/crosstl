"""``BlockScan`` and ``BlockReduce`` of NVIDIA's CUB and AMD's hipCUB, as functions that need no library.

An object of these classes only holds a reference to its ``TempStorage``, which the program places in shared memory. So
the tokens of a program that uses them are rewritten before they are read::

    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage temp;       __shared__ cgl_block_storage<int, (256)> temp;
    Scan(temp).ExclusiveSum(count, before);           cgl_block_exclusive_sum<int, (256)>(&(temp), count, before);

The storage has a slot for each thread and one for each 32 threads. Threads are numbered as CUB does, ``x`` first. A
program may use one storage for several calls in a row: no thread writes a slot that another may still be reading.

The methods for arrays of several values for each thread and operators other than ``Sum``, ``Max`` and ``Min`` of the
library are refused by name. Its other classes are refused where the program makes an object.
"""

from __future__ import annotations

from ...translator.diagnostics import CODE_PREFIX, TranslationDiagnostic
from .block_scans import _HEADERS, _INTS, _SUMS

__all__ = ["BlockCollectiveError", "block_collective_tokens"]

_LIBRARIES = frozenset({"cub", "hipcub"})
_CLASSES = frozenset({"BlockScan", "BlockReduce"})
_OPERATORS = {
    "Sum": ("sum", "({a}) + ({b})"),
    "Max": ("max", "({b}) > ({a}) ? ({b}) : ({a})"),
    "Min": ("min", "({b}) < ({a}) ? ({b}) : ({a})"),
}
_OPEN = {"(": ")", "[": "]", "{": "}"}
# What :mod:`.block_scans` has no form of.
_OTHER_FORMS = frozenset({"hipcub", "BlockReduce", "ExclusiveScan", "InclusiveScan"})

_STORAGE = """
template <typename T, int N> struct cgl_block_storage { T values[N]; T totals[(N + 31) / 32]; };
"""
_START = """
  const int cgl_lane = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  storage->values[cgl_lane] = input;
  __syncthreads();
"""


class BlockCollectiveError(TranslationDiagnostic):
    default_code = CODE_PREFIX + "block-collective"
    default_capability = "cuda.block-collectives"


def _refuse(reason):
    raise BlockCollectiveError(f"CrossGL has no form of {reason}")


def _definition(name, operator, exclusive, initial, total):
    """The function ``name``; ``exclusive`` is None for a reduction."""

    def fold(a, b):
        return _OPERATORS[operator][1].format(a=a, b=b)

    head = f"{'T' if exclusive is None else 'void'} {name}(cgl_block_storage<T, N>* storage, T input"
    head += "" if exclusive is None else ", T& output"
    head += (", T initial" if initial else "") + (", T& total" if total else "")
    if initial:
        first = "initial"
    elif exclusive and operator == "Sum":
        first = "T()"
    else:
        # The first thread has no value before its own: CUB leaves what it gets open.
        first = "cgl_lane > 0 ? storage->values[0] : input" if exclusive else "input"
    lines = [
        f"T cgl_part = {first}, cgl_all = input;",
        "for (int i = cgl_lane / 32 * 32; i < cgl_lane; ++i) {",
        f"  cgl_part = {fold('cgl_part', 'storage->values[i]')};",
        f"  cgl_all = {fold('cgl_all', 'storage->values[i]')};",
        "}",
        "if (cgl_lane % 32 == 31 || cgl_lane == N - 1) storage->totals[cgl_lane / 32] = cgl_all;",
        "__syncthreads();",
    ]
    if exclusive is not None:
        lines += [
            "for (int i = 0; i < cgl_lane / 32; ++i)",
            f"  cgl_part = {fold('cgl_part', 'storage->totals[i]')};",
            "output = cgl_part;",
        ]
    if exclusive is None or total:
        lines += [
            "cgl_all = storage->totals[0];",
            "for (int i = 1; i < (N + 31) / 32; ++i)",
            f"  cgl_all = {fold('cgl_all', 'storage->totals[i]')};",
            "return cgl_all;" if exclusive is None else "total = cgl_all;",
        ]
    body = "".join(f"  {line}\n" for line in lines)
    return (
        f"template <typename T, int N> static __device__ {head}) {{{_START}{body}}}\n"
    )


class _Rewriter:
    def __init__(self, tokens, value, tokenize):
        self.tokens, self.value, self.tokenize = tokens, value, tokenize
        self.text = [value(token) for token in tokens]
        self.out = []
        # For each open block, the names it declares: a class with its arguments, or an object with its storage.
        self.scopes = [{}]
        self.definitions = {}
        # Where the declaration of the current function starts, and for each open block whether a function holds it.
        self.start, self.inside = 0, [False]

    def is_at(self, index, *texts):
        return tuple(self.text[index : index + len(texts)]) == texts

    def lookup(self, name):
        return next((s[name] for s in reversed(self.scopes) if name in s), None)

    def closing(self, index):
        """The index of the bracket that closes the one at ``index``."""
        depth = 0
        for position in range(index, len(self.text)):
            if self.text[position] in _OPEN:
                depth += 1
            elif self.text[position] in _OPEN.values():
                depth -= 1
                if not depth:
                    return position
        _refuse("a program with an open bracket")

    def split(self, start, stop, angles=False):
        """The tokens from ``start`` to ``stop`` between the commas on their own level."""
        parts, position = [[]], start
        depth = 0
        while position < stop:
            text = self.text[position]
            if text in _OPEN:
                end = self.closing(position) + 1
                parts[-1] += self.tokens[position:end]
                position = end
                continue
            if angles and text in ("<", ">", ">>"):
                depth += {"<": 1, ">": -1, ">>": -2}[text]
            if text == "," and not depth:
                parts.append([])
            else:
                parts[-1].append(self.tokens[position])
            position += 1
        return [part for part in parts if part]

    def class_at(self, index):
        """The class spelled at ``index`` as ``(name, element tokens, count tokens)`` and the index after it."""
        text = self.text[index]
        if index and self.text[index - 1] in (".", "->", "::"):
            return None
        found = self.lookup(text)
        if found is not None and found[0] in _CLASSES:
            return found, index + 1
        if text not in _LIBRARIES or not self.is_at(index + 1, "::"):
            return None
        name = self.text[index + 2]
        if not self.is_at(index + 3, "<"):
            return None
        end = index + 4
        depth = 1
        while depth > 0:
            if end >= len(self.text) or self.text[end] == ">>" and depth == 1:
                _refuse(f"the arguments of '{text}::{name}' as they are written")
            depth += {"<": 1, ">": -1, ">>": -2}.get(self.text[end], 0)
            end += 1
        if name not in _CLASSES:
            if self.text[end] in ("(", "{") or self.text[end + 1] in ("(", "{"):
                _refuse(f"'{text}::{name}'")
            return None
        arguments = self.split(index + 4, end - 1, angles=True)
        if self.text[end - 1] == ">>":
            arguments[-1].append(*self.tokenize(">"))
        if len(arguments) < 2:
            _refuse(f"'{text}::{name}' without a number of threads")
        # T, BlockDimX, the algorithm, BlockDimY, BlockDimZ
        count = self.tokenize("(")
        for position, extent in enumerate([arguments[1], *arguments[3:5]]):
            count += [*self.tokenize("* (" if position else "("), *extent]
            count += self.tokenize(")")
        return (name, arguments[0], [*count, *self.tokenize(")")]), end

    def arguments(self, found):
        return [
            *self.tokenize("<"),
            *found[1],
            *self.tokenize(","),
            *found[2],
            *self.tokenize(">"),
        ]

    def declares_alias(self, index):
        """Read ``using Name = Class;`` or ``typedef Class Name;``; returns the index after it."""
        using = self.text[index] == "using" and self.is_at(index + 2, "=")
        if not using and self.text[index] != "typedef":
            return None
        start = index + (3 if using else 1)
        start += self.is_at(start, "typename")
        read = self.class_at(start)
        if read is None:
            return None
        found, end = read
        name = self.text[index + 1 if using else end]
        end += not using
        if not self.is_at(end, ";"):
            return None
        self.scopes[-1][name] = found
        return end + 1

    def operator(self, tokens):
        """The operator that ``tokens`` make, as ``Sum`` for ``cub::Sum()``."""
        text = [self.value(token) for token in tokens]
        if (
            len(text) == 5
            and text[0] in _LIBRARIES
            and text[1] == "::"
            and text[2] in _OPERATORS
            and "".join(text[3:]) in ("()", "{}")
        ):
            return text[2]
        return None

    def is_indexed(self, name, stop):
        """Whether the function that is read has ``name[...]`` before ``stop``, so ``name`` is no single value."""
        return any(
            self.text[position] == name
            and (self.is_at(position + 1, "[") or self.is_at(position + 1, ")", "["))
            for position in range(self.start, stop)
        )

    def call(self, found, storage, index):
        """Write the method call whose name is at ``index``; returns the index after it."""
        method = self.text[index]
        if not self.is_at(index + 1, "("):
            _refuse(f"'{found[0]}::{method}' as it is used")
        end = self.closing(index + 1)
        arguments = self.split(index + 2, end)
        operators = [self.operator(argument) for argument in arguments]
        exclusive, operator, initial = None, "Sum", False
        known = method == "Sum" and found[0] == "BlockReduce" and len(arguments) == 1
        if found[0] == "BlockScan":
            exclusive = method.startswith("Exclusive")
            if method in ("ExclusiveSum", "InclusiveSum"):
                known = len(arguments) in (2, 3)
                total = len(arguments) == 3
            elif method in ("ExclusiveScan", "InclusiveScan"):
                place = next((i for i, item in enumerate(operators) if item), None)
                known = place in (2, 3) and len(arguments) - place in (1, 2)
                if known:
                    operator, initial = operators[place], place == 3
                    total = len(arguments) - place == 2
                    del arguments[place]
        elif method == "Reduce" and len(arguments) == 2 and operators[1]:
            known, operator = True, operators[1]
            del arguments[1]
        if not known:
            _refuse(f"this call of '{found[0]}::{method}'")
        if exclusive is None:
            total = False
        kind = {None: "reduce", True: "exclusive", False: "inclusive"}[exclusive]
        name = f"cgl_block_{kind}_{_OPERATORS[operator][0]}"
        name += ("_from" if initial else "") + ("_total" if total else "")
        self.definitions[name] = _definition(name, operator, exclusive, initial, total)
        self.out += [*self.tokenize(name), *self.arguments(found)]
        self.out += [*self.tokenize("(&("), *storage, *self.tokenize(")")]
        for argument in arguments:
            if len(argument) == 1 and self.is_indexed(self.value(argument[0]), end):
                _refuse(f"'{found[0]}::{method}' for arrays of values")
            self.out += [*self.tokenize(","), *argument]
        self.out += self.tokenize(")")
        return end + 1

    def use(self, found, index):
        """Write what follows a class at ``index``: its storage type, an object or a call of a temporary one."""
        if self.is_at(index, "::", "TempStorage"):
            if self.out and self.value(self.out[-1]) == "typename":
                self.out.pop()
            self.out += [*self.tokenize("cgl_block_storage"), *self.arguments(found)]
            return index + 2
        named = self.text[index] not in _OPEN
        name = self.text[index] if named else None
        index += named
        if self.text[index] not in ("(", "{"):
            _refuse(f"'{found[0]}' as it is used")
        end = self.closing(index)
        storage = self.split(index + 1, end)
        if len(storage) != 1:
            _refuse(f"a '{found[0]}' without storage of the program's own")
        if named and self.is_at(end + 1, ";"):
            self.scopes[-1][name] = ("object", found, storage[0])
            return end + 2
        if named or not self.is_at(end + 1, "."):
            _refuse(f"'{found[0]}' as it is used")
        return self.call(found, storage[0], end + 2)

    def run(self):
        index = 0
        while index < len(self.tokens):
            text = self.text[index]
            after = self.declares_alias(index)
            if after is None:
                read = self.class_at(index)
                if read is not None:
                    after = self.use(*read)
            if after is None and text not in (".", "->", "::"):
                found = self.lookup(text)
                if (
                    found is not None
                    and found[0] == "object"
                    and self.is_at(index + 1, ".")
                    and self.text[index - 1] not in (".", "->", "::")
                ):
                    after = self.call(found[1], found[2], index + 2)
            if after is not None:
                index = after
                continue
            if text == "{":
                self.scopes.append({})
                self.inside.append(self.inside[-1] or self.text[index - 1] == ")")
            elif text == "}" and len(self.scopes) > 1:
                self.scopes.pop()
                self.inside.pop()
            if text in (";", "{", "}") and not self.inside[-1]:
                self.start = index
            self.out.append(self.tokens[index])
            index += 1
        library = self.tokenize(_STORAGE + "".join(self.definitions.values()))
        return [*library, *self.out]


def block_collective_tokens(tokens, value, tokenize):
    """``tokens`` of a program without the block-wide classes of CUB and hipCUB."""
    text = [value(token) for token in tokens]
    uses = any(
        first in _LIBRARIES and second == "::" and third[:1].isupper()
        for first, second, third in zip(text, text[1:], text[2:])
    )
    if not uses or _sums_integers(text):
        return tokens
    return _Rewriter(tokens, value, tokenize).run()


def _sums_integers(text):
    """Whether the program only scans sums of 32-bit integers, which :mod:`.block_scans` writes as one operation."""
    names_library = any(header in str(word) for word in text for header in _HEADERS)
    if not names_library or not _OTHER_FORMS.isdisjoint(text):
        return False
    for index, word in enumerate(text):
        if word in _LIBRARIES and text[index + 1 : index + 3] != ["::", "BlockScan"]:
            if text[index + 1] == "::" and text[index + 2][:1].isupper():
                return False
        elif word == "BlockScan" and text[index - 1] == "::":
            if text[index + 1] != "<" or ">" not in text[index:]:
                return False
            kind = " ".join(text[index + 2 : text.index(">", index)]).split(" , ")
            if kind[0] not in _INTS:
                return False
        elif word in _SUMS and text[index + 1] == "(":
            depth = commas = 0
            for item in text[index + 1 :]:
                depth += (item in _OPEN) - (item in _OPEN.values())
                commas += item == "," and depth == 1
                if not depth:
                    break
            if commas != 1:
                return False
    return True
