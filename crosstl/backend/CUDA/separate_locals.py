"""Names of their own for locals of one function that share a name, and for template parameters.

The CUDA and HIP importers look the variables of a function up by name when they need a type, the length of an array or
the variables that a lambda captured. ``{ float t[5]; } { float t[4]; for (auto& v : t) v += 1; }`` lost the writes to
the second array, and in ``int M = 2; auto g = [&](int x) { return x + M; }; { int M = 7; o[0] = g(1); }`` the call passed the
inner ``M``. :func:`separated_locals` gives such a local a name of its own when it has another length or storage than
the first one of its name, when a lambda reads one of them, or when the function also reads a global of that name. In a
program with templates, structures or lambdas, another type is a reason as well: they are chosen by the types of names.

A type parameter ``T`` of a template that hides a structure ``T`` of the program gets another name as well.
"""

from __future__ import annotations

from bisect import bisect_right

__all__ = ["separated_locals"]

_STORAGE = frozenset("static constexpr const volatile register mutable".split())


def separated_locals(program) -> dict:
    """The new text of each token, by its index, that names such a local or template parameter.

    ``program`` is a :class:`TokenScopes`.
    """
    renamed = {}
    functions = _functions(program)
    starts = [start for start, _end in functions]
    for name, offsets in list(program.offsets.items()):
        declared = {}
        for offset in offsets:
            if _is_local(program, offset):
                function = (
                    functions[bisect_right(starts, offset) - 1] if starts else (0, 0)
                )
                if function[0] <= offset < function[1]:
                    declared.setdefault(function, []).append(offset)
        for (start, end), places in declared.items():
            uses = [offset for offset in offsets if start <= offset < end]
            _Names(program, name, uses, places).separate(renamed)
    for template, header_end, end in program.headers:
        _read_type_parameters(program, template, header_end, end, renamed)
    return {program.scan.significant[offset]: text for offset, text in renamed.items()}


def _functions(program):
    """The offsets of each function body with its parameters, in order."""
    found = []
    for brace, end in sorted(program.closes.items()):
        if program.words[brace] != "{" or program.is_scope(brace):
            continue
        around = program.around[brace]
        if around is not None and not program.is_scope(around):
            continue
        start = brace - 1
        while start >= 0 and program.words[start] not in (";", "}", "{"):
            start = program.before(start)
        found.append((start + 1, end + 1))
    return found


def _is_local(program, offset) -> bool:
    """Whether a function declares the name at ``offset`` there."""
    return (
        not program.is_member(offset)
        and program.around[offset] is not None
        and not program.is_scope(program.around[offset])
        and program.declares(offset)
        and program.visibility(offset)[2] is None
    )


class _Names:
    """The locals ``name`` that one function declares at ``places``, and all its ``uses`` of the name."""

    def __init__(self, program, name, uses, places):
        self.program, self.name = program, name
        self.uses = [
            offset
            for offset in uses
            if not program.is_member(offset)
            and program.word(offset - 1) != "goto"
            and program.word(offset + 1) != "::"
            and not program.is_elaborated(offset)
        ]
        # The qualifier of ``n::K`` is dropped, and an unscoped enumerator is a global constant.
        self.reads_member = any(
            program.word(offset - 1) == "::" for offset in uses
        ) and program.is_namespace_member(name)
        # ``extern int x;`` in a block names the global ``x``.
        externs = [place for place in places if "extern" in self.specifiers(place)[1]]
        self.places = [place for place in places if place not in externs]
        self.ranges = [program.visibility(place)[:2] for place in self.places]
        # The parser refuses one that stands in the scope of a local, and tells ``struct C {}; int C;`` apart itself.
        self.refused = any(
            self.declaration(place) is not None for place in externs
        ) or any(map(program.names_type, places))

    def declaration(self, offset):
        """The declaration that the name at ``offset`` stands for, or ``None`` for one outside the function."""
        if offset in self.places:
            return offset
        visible = [
            (start, place)
            for (start, end), place in zip(self.ranges, self.places)
            if start <= offset < end
        ]
        return max(visible)[1] if visible else None

    def separate(self, renamed) -> None:
        program = self.program
        if self.refused:
            return
        declarations = {offset: self.declaration(offset) for offset in self.uses}
        reads_global = (
            None in declarations.values()
            and program.declares_global(self.name)
            and not program.is_enumerator(self.name)
        )
        if reads_global or self.reads_member:
            chosen = self.places
        elif len(self.places) == 1:
            return
        elif self.differ() or self.in_lambda(declarations):
            # The first one may be a parameter of a kernel, whose name the host knows.
            chosen = self.places[1:]
        else:
            return
        texts = {place: program.numbered(self.name) for place in chosen}
        for offset, place in declarations.items():
            if place in texts:
                renamed[offset] = texts[place]

    def differ(self) -> bool:
        """Whether two of the locals differ in length or storage, or in type where the program chooses by types."""
        program = self.program
        by_type = program.headers or program.records or program.lambdas
        described = self.declared_type if by_type else self.extents
        return (
            len(
                {
                    ("static" in self.specifiers(place)[1], described(place))
                    for place in self.places
                }
            )
            > 1
        )

    def in_lambda(self, declarations) -> bool:
        """Whether a lambda reads one of the locals that it does not declare itself."""
        for offset, place in declarations.items():
            for start, end in self.program.lambdas:
                if start <= offset < end and not start <= place < end:
                    return True
        return False

    def specifiers(self, place):
        """The offset in front of the declaration of the name at ``place``, and the words between the two."""
        program = self.program
        start = place - 1
        while start >= 0 and program.words[start] not in (";", "{", "}", "(", ","):
            start = program.before(start)
        return start, program.words[start + 1 : place]

    def declared_type(self, place):
        """The words of the type and the extents of the variable declared at ``place``."""
        program = self.program
        start, words = self.specifiers(place)
        words = [word for word in words if word not in _STORAGE]
        if "auto" in words and program.word(place + 1) == ":":
            # ``for (auto x : a)``: the elements of one array have one type.
            words += program.words[place + 1 : program.close(program.around[place])]
            if len(words) - words.index(":") == 2 and program.is_single(words[-1]):
                return tuple(words)
        if (
            program.word(start) == ","
            or "auto" in words
            or words in (["*"], ["&"], ["&&"])
        ):
            return place
        return (*words, *self.extents(place))

    def extents(self, place):
        """The words of the lengths behind the name at ``place``, as in ``float t[4]``."""
        end = place + 1
        while self.program.word(end) == "[":
            end = self.program.close(end) + 1
        return tuple(self.program.words[place + 1 : end])


def _read_type_parameters(program, template, header_end, end, renamed) -> None:
    """Rename the type parameters of the template at ``template`` that hide a structure of the program."""
    for offset in range(template + 2, header_end):
        name = program.word(offset)
        if (
            program.word(offset - 1) not in ("typename", "class")
            or name not in program.record_names
        ):
            continue
        text = program.unused(f"{name}_")
        for used in program.offsets[name]:
            if template < used < end and not program.is_member(used):
                renamed[used] = text
