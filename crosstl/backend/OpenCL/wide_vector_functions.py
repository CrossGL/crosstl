"""The structures and functions that stand for OpenCL C's vectors of 8 and 16 components, as OpenCL C source.

No other language has such vectors. ``float8`` is written as ``cgl_float8``, a structure of two ``float4`` halves, and
``float16`` as one of two ``cgl_float8`` halves, so ``.lo`` and ``.hi`` are members and every quarter stays a vector
of the target. An operation on whole vectors is a call of a function that applies it to both halves.
:class:`WideFunctions` collects the definitions that a program needs, each after the ones it uses.
"""

from __future__ import annotations

__all__ = ["SCALAR_BYTES", "WideFunctions"]

SCALAR_BYTES = {
    "char": 1,
    "uchar": 1,
    "short": 2,
    "ushort": 2,
    "half": 2,
    "int": 4,
    "uint": 4,
    "float": 4,
    "long": 8,
    "ulong": 8,
    "double": 8,
}
_LETTERS = "xyzw"


def component(text, lanes, index):
    """The place of component ``index`` of the vector ``text``, which has ``lanes`` of them."""
    while lanes > 4:
        lanes //= 2
        text += ".lo" if index < lanes else ".hi"
        index %= lanes
    return text if lanes == 1 else f"{text}.{_LETTERS[index]}"


class WideFunctions:
    """The definitions of the wide types and functions in use, in :attr:`sources` by name."""

    def __init__(self):
        self.sources = {}

    def spelled(self, scalar, lanes):
        """The type's name in the rewritten program; a wide one gets its definition."""
        if lanes <= 4:
            return scalar if lanes == 1 else f"{scalar}{lanes}"
        name = f"cgl_{scalar}{lanes}"
        if name not in self.sources:
            half = self.spelled(scalar, lanes // 2)
            self.sources[name] = f"typedef struct {{ {half} lo; {half} hi; }} {name};"
        return name

    def _define(self, name, result, operands, body):
        parameters = ", ".join(
            f"{self.spelled(*operand)} {_operand(place)}"
            for place, operand in enumerate(operands)
        )
        kind = self.spelled(*result)
        if name not in self.sources:
            self.sources[name] = f"{kind} {name}({parameters}) {{ {body} }}"
        return name

    @staticmethod
    def _name(key, operands):
        return "_".join(
            ["cgl", key, *(f"{s}{n if n > 1 else ''}" for s, n in operands)]
        )

    def componentwise(self, key, operands, result, form):
        """A function that applies ``form`` to the halves of its wide operands; numbers and halves of 4 stay whole.

        ``form`` is OpenCL C on vectors of 4 with a ``{place}`` for each operand.
        """
        scalar, lanes = result
        name = self._name(key, operands)
        if name in self.sources:
            return name
        halved = [(s, n // 2 if n > 4 else n) for s, n in operands]
        if lanes > 8:
            inner = self.componentwise(key, halved, (scalar, lanes // 2), form)
            form = f"{inner}({', '.join(f'{{{i}}}' for i in range(len(operands)))})"
        kind = self.spelled(scalar, lanes)
        body = f"{kind} r;"
        for half in ("lo", "hi"):
            texts = [
                f"{_operand(place)}.{half}" if n > 4 else _operand(place)
                for place, (_s, n) in enumerate(operands)
            ]
            body += f" r.{half} = {form.format(*texts)};"
        return self._define(name, result, operands, body + " return r;")

    def writing(self, function, operands, written):
        """``function``, which writes a vector of the type ``written`` through its last argument, for both halves."""
        name = self._name(function, operands)
        if name in self.sources:
            return name
        (scalar, lanes), half = operands[0], operands[0][1] // 2
        inner = (
            function
            if lanes == 8
            else self.writing(
                function, [(s, half) for s, _n in operands], (written[0], half)
            )
        )
        kind = self.spelled(scalar, lanes)
        parameters = ", ".join(
            f"{kind} {_operand(place)}" for place in range(len(operands))
        )
        body = f"{kind} r; {self.spelled(written[0], half)} part;"
        for side in ("lo", "hi"):
            texts = ", ".join(
                f"{_operand(place)}.{side}" for place in range(len(operands))
            )
            body += f" r.{side} = {inner}({texts}, &part); (*to).{side} = part;"
        self.sources[name] = f"{kind} {name}({parameters}, {self.spelled(*written)}* to) {{ {body} return r; }}"
        return name

    def reduction(self, key, scalar, lanes, joined):
        """``any`` or ``all``: ``key`` of both halves, combined with the operator ``joined``."""
        inner = key if lanes == 8 else self.reduction(key, scalar, lanes // 2, joined)
        return self._define(
            self._name(key, [(scalar, lanes)]),
            ("int", 1),
            [(scalar, lanes)],
            f"return ({inner}(a.lo) != 0 {joined} {inner}(a.hi) != 0) ? 1 : 0;",
        )

    def make(self, scalar, lanes, parts):
        """A constructor from vectors with ``parts`` components each, or from one number."""
        operands = [(scalar, count) for count in parts]
        name = self._name(f"make{lanes}", operands)
        if name in self.sources:
            return name
        kind = self.spelled(scalar, lanes)
        if parts == [lanes // 2] * 2:
            halves = [_operand(0), _operand(1)]
        elif parts == [1]:
            halves = [
                (
                    f"({scalar}4)(a)"
                    if lanes == 8
                    else f"{self.make(scalar, lanes // 2, parts)}(a)"
                )
            ] * 2
        else:
            texts = [
                component(_operand(place), count, index)
                for place, count in enumerate(parts)
                for index in range(count)
            ]
            quarters = [
                f"({scalar}4)({', '.join(texts[at : at + 4])})"
                for at in range(0, lanes, 4)
            ]
            halves = quarters
            if lanes == 16:
                pair = self.make(scalar, 8, [4, 4])
                halves = [
                    f"{pair}({quarters[at]}, {quarters[at + 1]})" for at in (0, 2)
                ]
        body = f"{kind} r; r.lo = {halves[0]}; r.hi = {halves[1]}; return r;"
        return self._define(name, (scalar, lanes), operands, body)

    def subscript(self, scalar, lanes):
        """A function that reads the component of a wide vector that a number selects."""
        half = lanes // 2
        halves = [
            (
                f"a.{side}[b & 3]"
                if half == 4
                else f"{self.subscript(scalar, half)}(a.{side}, b)"
            )
            for side in ("hi", "lo")
        ]
        return self._define(
            self._name("at", [(scalar, lanes)]),
            (scalar, 1),
            [(scalar, lanes), ("int", 1)],
            f"return (b & {half}) != 0 ? {halves[0]} : {halves[1]};",
        )

    def selection(self, scalar, lanes, indices):
        """A function that reads the components ``indices`` of a wide vector."""
        name = self._name(f"get{_digits(indices)}", [(scalar, lanes)])
        count = len(indices)
        texts = [component("a", lanes, index) for index in indices]
        kind = (
            f"({scalar}{count})"
            if count <= 4
            else self.make(scalar, count, [1] * count)
        )
        return self._define(
            name,
            (scalar, count),
            [(scalar, lanes)],
            f"return {kind}({', '.join(texts)});",
        )

    def replacement(self, scalar, lanes, indices):
        """A function that returns a wide vector with its components ``indices`` replaced."""
        count = len(indices)
        operands = [(scalar, lanes), (scalar, count)]
        name = self._name(f"set{_digits(indices)}", operands)
        body = " ".join(
            f"{component('r', lanes, index)} = {component('b', count, place)};"
            for place, index in enumerate(indices)
        )
        kind = self.spelled(scalar, lanes)
        return self._define(
            name, (scalar, lanes), operands, f"{kind} r = a; {body} return r;"
        )

    def bitcast(self, target, source):
        """``as_type`` between vectors of one size, at least one of them wide, or ``None``."""
        (scalar, lanes), (_from, count) = target, source
        if SCALAR_BYTES[scalar] * lanes != SCALAR_BYTES[_from] * count or count == 1:
            return None
        if lanes == 1:
            return None
        if lanes <= 4 and count <= 4:
            return f"as_{scalar}{lanes}"
        half_target, half_source = (scalar, lanes // 2), (_from, count // 2)
        if lanes == 2 or count == 2:
            inner = self.bitcast_of_half(half_target, half_source)
        else:
            inner = self.bitcast(half_target, half_source)
        if inner is None:
            return None
        kind = self.spelled(scalar, lanes)
        halves = {2: ("x", "y"), 4: ("xy", "zw")}.get(count, ("lo", "hi"))
        low, high = (f"{inner}(a.{half})" for half in halves)
        if lanes > 4:
            body = f"{kind} r; r.lo = {low}; r.hi = {high}; return r;"
        else:
            body = f"return ({kind})({low}, {high});"
        return self._define(
            self._name(f"as_{scalar}{lanes}", [source]), target, [source], body
        )

    def bitcast_of_half(self, target, source):
        """The bit cast where one side is a single number, which has a name of its own when the other is narrow."""
        (scalar, lanes), (_from, count) = target, source
        if max(lanes, count) > 4:
            return None
        return f"as_{scalar}{lanes if lanes > 1 else ''}"


def _operand(place):
    return "abcdefghijklmnopq"[place]


def _digits(indices):
    return "".join(f"{index:x}" for index in indices)
